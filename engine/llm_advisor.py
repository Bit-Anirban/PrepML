# engine/llm_advisor.py
"""
Optional online layer: asks an LLM (Claude, OpenAI, Gemini or Groq) to review
the offline Autopilot plan, using the user's own API key.

Design rules:
  * Strictly optional - PrepML is fully functional offline. If the SDK, the
    key or the network is missing, callers get an LLMAdvisorError and simply
    keep the offline plan.
  * Bring-your-own-key, never stored: the key is an explicit argument, used for
    one request and never written to disk, logs, session files or exported code.
    Environment variables are deliberately ignored (the user must paste a key),
    and each provider's official endpoint is pinned so a stray *_BASE_URL
    environment variable can't redirect the key somewhere else.
  * The AI only *reviews*: it can switch offline steps on/off and propose extra
    steps, but only from the same closed action vocabulary, and every proposal
    is validated against the real columns before it can run.
  * Privacy: only column names and aggregate statistics are sent by default.
    Sample cell values are included only if the user opts in.
"""
import copy
import json

import pandas as pd

from engine.autopilot import (ACTIONS, IMPUTE_STRATEGIES, SCALE_METHODS, TRANSFORM_METHODS,
                              Recommendation, describe, sort_plan)
from engine.profiler import profile_dataset

# One entry per provider. Gemini and Groq expose OpenAI-compatible endpoints,
# so a single `openai` SDK covers three of the four.
PROVIDERS = {
    "Gemini (Google)": {
        "sdk": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.8-flash", "free_tier": True,
        "key_url": "https://aistudio.google.com/apikey", "key_hint": "AIza...",
    },
    "Groq": {
        "sdk": "openai", "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b", "free_tier": True,
        "key_url": "https://console.groq.com/keys", "key_hint": "gsk_...",
    },
    "Claude (Anthropic)": {
        "sdk": "anthropic", "base_url": "https://api.anthropic.com",
        "model": "claude-opus-5-5", "free_tier": False,
        "key_url": "https://console.anthropic.com/settings/keys", "key_hint": "sk-ant-...",
    },
    "OpenAI": {
        "sdk": "openai", "base_url": "https://api.openai.com/v1",
        "model": "gpt-6-astra", "free_tier": False,
        "key_url": "https://platform.openai.com/api-keys", "key_hint": "sk-...",
    },
}
REQUEST_TIMEOUT = 180.0
NO_COLUMN_ACTIONS = {"remove_duplicates", "standardize_names"}
MAX_ADDITIONS = 12

SYSTEM_PROMPT = """You are a senior data scientist reviewing an automatically generated data-cleaning plan for a tabular ML dataset.

You receive a statistical profile of every column (no raw data unless sample values are included), the prediction target, and the plan produced by a rule-based engine. Rule engines are good at statistics but blind to meaning, so focus on what only domain understanding can catch, for example:
- numeric codes that are really categories (zip codes, ids, ordinal classes like 1/2/3) and should not be transformed or scaled
- impossible values hinting at disguised missing data (age 0, negative prices, 9999 sentinels)
- features that are probably recorded after the outcome (target leakage)
- columns whose missingness is itself meaningful
- steps that are harmful for this specific task

For every plan step, decide whether it should be applied (`apply`) and add a short comment only when you disagree or have something useful to add (otherwise an empty string).
Propose extra steps in `additions` only when clearly valuable, using only the allowed actions and only column names that exist in the profile. Use "" for fields that don't apply to an action: `strategy` is for impute, `method` for transform/scale, `fill_value` is the value for a Custom Fill impute or the comma-separated tokens for replace_placeholders (e.g. "0,9999"). Steps that change the *meaning* of the data are better described in `insights` than applied.
Keep every text field short (one or two sentences).
Respond with a single JSON object matching the required schema, and nothing else."""


class LLMAdvisorError(Exception):
    """Raised when the online review can't be produced; the offline plan is unaffected."""


def required_package(provider: str) -> str:
    return PROVIDERS[provider]["sdk"]


def is_available(provider: str = "Claude (Anthropic)") -> bool:
    """Whether the SDK this provider needs is installed."""
    try:
        __import__(required_package(provider))
        return True
    except ImportError:
        return False


def _redact(message: str, api_key: str) -> str:
    """Belt and braces: make sure the key can never surface in an error shown in the UI."""
    message = str(message)
    if api_key:
        message = message.replace(api_key, "***")
        if len(api_key) > 8:  # some APIs echo a partially masked key, e.g. "sk-abc...wxyz"
            message = message.replace(api_key[:6], "***").replace(api_key[-4:], "***")
    return message[:300]


def _review_schema() -> dict:
    addable = [a for a in ACTIONS]
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "apply": {"type": "boolean"},
                        "comment": {"type": "string"},
                    },
                    "required": ["id", "apply", "comment"],
                    "additionalProperties": False,
                },
            },
            "additions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": addable},
                        "columns": {"type": "array", "items": {"type": "string"}},
                        "strategy": {"type": "string", "enum": IMPUTE_STRATEGIES + [""]},
                        "method": {"type": "string", "enum": TRANSFORM_METHODS + SCALE_METHODS + [""]},
                        "fill_value": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["action", "columns", "strategy", "method", "fill_value", "reason"],
                    "additionalProperties": False,
                },
            },
            "insights": {"type": "array", "items": {"type": "string"}},
            "feature_ideas": {"type": "array", "items": {"type": "string"}},
            "recommended_model": {"type": "string"},
        },
        "required": ["summary", "decisions", "additions", "insights", "feature_ideas", "recommended_model"],
        "additionalProperties": False,
    }


def _round(v):
    return round(v, 4) if isinstance(v, float) else v


def build_payload(df: pd.DataFrame, target, plan: list, insights: list, share_samples: bool = False) -> dict:
    """The exact (and only) information sent to the model."""
    profile = profile_dataset(df)
    columns = []
    for col, p in profile.items():
        entry = {k: _round(v) for k, v in p.items() if v is not None and v != [] and k != "column"}
        entry["name"] = str(col)
        if share_samples:
            entry["sample_values"] = [str(v)[:40] for v in df[col].dropna().drop_duplicates().head(5)]
        columns.append(entry)
    return {
        "n_rows": int(len(df)),
        "target": None if target is None else str(target),
        "columns": columns,
        "plan": [{"id": r.id, "step": describe(r), "action": r.action, "columns": [str(c) for c in r.columns],
                  "params": r.params, "enabled_by_default": r.enabled, "reason": r.reason} for r in plan],
        "offline_insights": insights,
        "allowed_actions": {a: v["label"] for a, v in ACTIONS.items()},
    }


def _friendly_error(sdk, e: Exception, provider: str, api_key: str, model: str) -> "LLMAdvisorError":
    """Maps SDK exceptions (both SDKs share these names) to short, key-free messages."""
    if isinstance(e, sdk.AuthenticationError):
        return LLMAdvisorError(f"{provider} rejected the API key - double-check it.")
    if isinstance(e, sdk.PermissionDeniedError):
        return LLMAdvisorError(f"This {provider} key doesn't have access to model `{model}`.")
    if isinstance(e, sdk.NotFoundError):
        return LLMAdvisorError(f"Model `{model}` wasn't found on {provider} - change it under 'Advanced'.")
    if isinstance(e, sdk.RateLimitError):
        return LLMAdvisorError(f"Rate limited / out of quota on {provider} - wait a minute and retry.")
    if isinstance(e, sdk.APIConnectionError):
        return LLMAdvisorError(f"Couldn't reach {provider} (offline?). The offline plan works without it.")
    if isinstance(e, sdk.APIStatusError):
        if e.status_code == 400 and "api key" in str(e.message).lower():  # Gemini reports bad keys as a 400
            return LLMAdvisorError(f"{provider} rejected the API key - double-check it.")
        return LLMAdvisorError(f"{provider} API error {e.status_code}: {_redact(e.message, api_key)}")
    # Anything unexpected still must not leak the key into the UI
    return LLMAdvisorError(f"Unexpected error from {provider}: {_redact(e, api_key)}")


def _client(sdk, cfg, api_key):
    # Explicit api_key -> the SDK ignores credential env vars; pinned base_url -> *_BASE_URL env vars can't redirect the key
    cls = sdk.Anthropic if cfg["sdk"] == "anthropic" else sdk.OpenAI
    return cls(api_key=api_key, base_url=cfg["base_url"], timeout=REQUEST_TIMEOUT, max_retries=2)


def _load(provider: str, api_key: str):
    if provider not in PROVIDERS:
        raise LLMAdvisorError(f"Unknown provider '{provider}'.")
    api_key = (api_key or "").strip()
    if not api_key:
        raise LLMAdvisorError("Please paste your API key - PrepML never uses a saved or environment key.")
    cfg = PROVIDERS[provider]
    try:
        sdk = __import__(cfg["sdk"])
    except ImportError:
        raise LLMAdvisorError(f"The `{cfg['sdk']}` package isn't installed. Run `pip install {cfg['sdk']}` to use {provider}.") from None
    return cfg, sdk, api_key


def verify_key(provider: str, api_key: str) -> str:
    """Checks a key with the provider's free model-listing endpoint (no tokens spent).
    Returns a short success message; raises LLMAdvisorError otherwise."""
    cfg, sdk, api_key = _load(provider, api_key)
    try:
        _client(sdk, cfg, api_key).models.list()
    except Exception as e:
        raise _friendly_error(sdk, e, provider, api_key, cfg["model"]) from None
    return f"Key works - connected to {provider}."


def _call_anthropic(sdk, cfg, api_key, model, user_msg) -> str:
    client = _client(sdk, cfg, api_key)
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        # If the primary model declines, the API transparently retries on a fallback model
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _review_schema()}},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    if response.stop_reason == "refusal":
        raise LLMAdvisorError("The model declined to review this dataset.")
    if response.stop_reason == "max_tokens":
        raise LLMAdvisorError("The review was cut off (dataset too wide?). Try again or use the offline plan.")
    # If a fallback happened, only the text after the last switch point is the final answer
    blocks = list(response.content)
    last_fallback = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
    return "".join(b.text for b in blocks[last_fallback + 1:] if b.type == "text")


def _call_openai_compatible(sdk, cfg, api_key, model, user_msg) -> str:
    client = _client(sdk, cfg, api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "plan_review", "strict": True, "schema": _review_schema()}},
    )
    choice = response.choices[0]
    if getattr(choice.message, "refusal", None):
        raise LLMAdvisorError("The model declined to review this dataset.")
    if choice.finish_reason == "length":
        raise LLMAdvisorError("The review was cut off (dataset too wide?). Try again or use the offline plan.")
    return choice.message.content or ""


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):  # some models wrap JSON in a markdown fence despite instructions
        text = text.strip("`").removeprefix("json").strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _normalize_review(raw: dict) -> dict:
    """Coerces the response into the expected shape. Providers without strict schema
    enforcement can drift (missing keys, wrong types) - drift is dropped, never trusted."""
    def text(v):
        return v.strip() if isinstance(v, str) else ""

    def strings(v):
        return [s.strip() for s in v if isinstance(s, str) and s.strip()] if isinstance(v, list) else []

    decisions = [{"id": str(d.get("id")), "apply": bool(d.get("apply")), "comment": text(d.get("comment"))}
                 for d in raw.get("decisions", []) if isinstance(d, dict) and "id" in d and isinstance(d.get("apply"), bool)]
    additions = [{"action": text(a.get("action")), "columns": strings(a.get("columns")),
                  "strategy": text(a.get("strategy")), "method": text(a.get("method")),
                  "fill_value": text(a.get("fill_value")), "reason": text(a.get("reason"))}
                 for a in raw.get("additions", []) if isinstance(a, dict)]
    return {"summary": text(raw.get("summary")), "decisions": decisions, "additions": additions,
            "insights": strings(raw.get("insights")), "feature_ideas": strings(raw.get("feature_ideas")),
            "recommended_model": text(raw.get("recommended_model"))}


def review_plan(df: pd.DataFrame, target, plan: list, insights: list, provider: str, api_key: str,
                model: str = None, share_samples: bool = False) -> dict:
    """Asks the chosen provider to review the plan with the user's own key.

    The key is only passed to the provider's SDK for this one request - it is not
    stored, logged or returned. Raises LLMAdvisorError on any failure.
    """
    cfg, sdk, api_key = _load(provider, api_key)
    model = (model or "").strip() or cfg["model"]

    payload = build_payload(df, target, plan, insights, share_samples)
    user_msg = "Review this cleaning plan.\n\n" + json.dumps(payload, default=str)
    call = _call_anthropic if cfg["sdk"] == "anthropic" else _call_openai_compatible

    try:
        text = call(sdk, cfg, api_key, model, user_msg)
    except LLMAdvisorError:
        raise
    except Exception as e:
        # `from None` drops the original exception (and the request details it carries)
        # so nothing key-related can reach a traceback
        raise _friendly_error(sdk, e, provider, api_key, model) from None

    try:
        review = _normalize_review(_parse_json(text))
    except (ValueError, json.JSONDecodeError):
        raise LLMAdvisorError(f"{provider} returned malformed output - try again or try another provider.") from None
    review["provider"], review["model"] = provider, model
    return review


def merge_review(plan: list, review: dict, valid_columns) -> dict:
    """Applies an AI review to a copy of the plan, validating every addition.

    Returns {"plan": merged plan, "rejected": [(addition, why), ...]}.
    """
    merged = copy.deepcopy(plan)
    by_id = {r.id: r for r in merged}
    for d in review.get("decisions", []):
        rec = by_id.get(d.get("id"))
        if rec is None:
            continue
        rec.enabled = bool(d.get("apply", rec.enabled))
        rec.note = d.get("comment", "")

    valid_columns = set(map(str, valid_columns))
    existing = {(r.action, tuple(map(str, r.columns))) for r in merged}
    rejected = []
    for add in review.get("additions", [])[:MAX_ADDITIONS]:
        action, cols = add.get("action"), [str(c) for c in add.get("columns", [])]
        if action not in ACTIONS:
            rejected.append((add, "unknown action")); continue
        if action not in NO_COLUMN_ACTIONS:
            if not cols:
                rejected.append((add, "no columns given")); continue
            unknown = [c for c in cols if c not in valid_columns]
            if unknown:
                rejected.append((add, f"unknown column(s) {unknown}")); continue
        else:
            cols = []
        params = {}
        if action == "impute":
            if add.get("strategy") not in IMPUTE_STRATEGIES:
                rejected.append((add, "missing/invalid imputation strategy")); continue
            params["strategy"] = add["strategy"]
            if add["strategy"] == "Custom Fill":
                if not add.get("fill_value"):
                    rejected.append((add, "custom fill without a value")); continue
                params["fill_value"] = add["fill_value"]
        elif action == "transform":
            if add.get("method") not in TRANSFORM_METHODS:
                rejected.append((add, "invalid transform method")); continue
            params["method"] = add["method"]
        elif action == "scale":
            if add.get("method") not in SCALE_METHODS:
                rejected.append((add, "invalid scaling method")); continue
            params["method"] = add["method"]
        elif action == "parse_datetime":
            params["extract"] = True
        elif action == "replace_placeholders":
            if not add.get("fill_value"):
                rejected.append((add, "no placeholder token given (expected in fill_value)")); continue
            params["tokens"] = [t.strip() for t in add["fill_value"].split(",")]

        # Single-column actions are expanded one step per column
        groups = [cols] if action in NO_COLUMN_ACTIONS | {"drop_columns", "scale"} else [[c] for c in cols]
        for group in groups:
            key = (action, tuple(group))
            if key in existing:
                continue
            existing.add(key)
            merged.append(Recommendation(action, group, dict(params), reason=add.get("reason", ""),
                                         confidence="medium", enabled=True, source="ai",
                                         id=f"ai{len(merged) + 1}"))
    return {"plan": sort_plan(merged), "rejected": rejected}
