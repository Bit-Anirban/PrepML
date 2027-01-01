import json
import runpy
import sys
import types

import numpy as np
import pandas as pd
import pytest

from engine.core2 import DataCleanerEngine
from engine.profiler import profile_dataset, guess_target, readiness_score
from engine.advisor import build_plan
from engine.autopilot import Recommendation, run_plan
from engine.model_benchmark import benchmark_models
from engine import llm_advisor
from engine.sample_data import make_demo_dataset


# ==========================================
# FIXTURES
# ==========================================
def make_messy(n=400, seed=0):
    return make_demo_dataset(n, seed)


@pytest.fixture
def messy():
    return make_messy()


def _actions(plan, action):
    return {c for r in plan if r.action == action for c in r.columns}


# ==========================================
# PROFILER
# ==========================================
def test_semantic_types(messy):
    prof = profile_dataset(messy)
    assert prof["CustomerId"]["semantic"] == "id"
    assert prof["Customer Name"]["semantic"] == "identifier_text"
    assert prof["AnnualIncome"]["semantic"] == "numeric_text"
    assert prof["signup_date"]["semantic"] == "datetime_text"
    assert prof["is_member"]["semantic"] == "boolean_text"
    assert prof["city"]["semantic"] == "high_cardinality"
    assert prof["country"]["semantic"] == "constant"
    assert prof["plan"]["placeholders"] == ["?"]


def test_guess_target(messy):
    assert guess_target(messy) == "churned"
    assert guess_target(pd.DataFrame({"a": [1], "b": [2]})) == "b"   # falls back to last column
    assert guess_target(pd.DataFrame({"a": [1]})) is None


# ==========================================
# ADVISOR / PLAN
# ==========================================
def test_plan_covers_every_problem(messy):
    res = build_plan(messy, "churned")
    plan = res["plan"]
    assert any(r.action == "remove_duplicates" for r in plan)
    assert _actions(plan, "replace_placeholders") == {"plan"}
    assert _actions(plan, "to_numeric") == {"AnnualIncome"}
    assert _actions(plan, "parse_datetime") == {"signup_date"}
    assert _actions(plan, "map_boolean") == {"is_member"}
    assert {"CustomerId", "Customer Name", "country", "signup_date"} <= _actions(plan, "drop_columns")
    assert _actions(plan, "frequency_encode") == {"city"}
    assert "Age" in _actions(plan, "cap_outliers")          # symmetric + a few wild values -> cap, not transform
    assert "AnnualIncome" in _actions(plan, "transform")   # genuinely long-tailed -> log
    assert res["after"]["score"] > res["before"]["score"]


def test_leakage_flagged_but_off_by_default(messy):
    plan = build_plan(messy, "churned")["plan"]
    leak = [r for r in plan if r.action == "drop_columns" and r.columns == ["refund_flag"]]
    assert leak and "leakage" in leak[0].reason.lower()
    assert leak[0].enabled is False


def test_duplicates_without_id_are_only_suggested():
    # No ID column: identical rows may be distinct entities, so removal is opt-in
    df = pd.DataFrame({"a": [1.0, 1.0, 2.0, 3.0] * 10, "b": ["x", "x", "y", "z"] * 10})
    dedup = [r for r in build_plan(df)["plan"] if r.action == "remove_duplicates"]
    assert dedup and dedup[0].enabled is False and dedup[0].confidence == "low"


def test_target_is_never_touched(messy):
    plan = build_plan(messy, "churned")["plan"]
    assert all("churned" not in r.columns for r in plan)


def test_real_run_matches_preview_and_is_idempotent(messy):
    res = build_plan(messy, "churned")
    engine = DataCleanerEngine(messy, "messy.csv")
    report = run_plan(engine, res["plan"])
    assert all(r["Status"].startswith("✅") for r in report)
    pd.testing.assert_frame_equal(engine.clean_df, res["preview"])
    # A second pass over the cleaned data should find nothing left to do
    second = build_plan(engine.clean_df, res["target_after"])["plan"]
    assert [r for r in second if r.enabled] == []


def test_exported_code_reproduces_cleaned_data(messy, tmp_path):
    csv = tmp_path / "messy.csv"
    messy.to_csv(csv, index=False)
    raw = pd.read_csv(csv)
    engine = DataCleanerEngine(raw, csv.as_posix())
    run_plan(engine, build_plan(raw, "churned")["plan"])
    script = tmp_path / "pipeline.py"
    script.write_text(engine.get_generated_code(), encoding="utf-8")
    exported = runpy.run_path(str(script))["df"]
    pd.testing.assert_frame_equal(exported.reset_index(drop=True), engine.clean_df.reset_index(drop=True), check_dtype=False)


def test_failed_step_does_not_abort_run(messy):
    engine = DataCleanerEngine(messy)
    plan = [Recommendation("impute", ["does_not_exist"], {"strategy": "Fill with Mean"}),   # column gone -> skipped
            Recommendation("impute", ["Age"], {"strategy": "Fill with Magic"}),            # invalid -> failed
            Recommendation("impute", ["plan"], {"strategy": "Fill with Mean"}),            # not numeric -> skipped
            Recommendation("remove_duplicates")]
    report = run_plan(engine, plan)
    status = {(r["Step"], r["Columns"]): r["Status"][:1] for r in report}
    assert status[("Remove duplicate rows", "(all)")] == "✅"
    assert status[("Fill missing values (Fill with Mean)", "does_not_exist")] == "⏭"
    assert status[("Fill missing values (Fill with Magic)", "Age")] == "❌"
    assert status[("Fill missing values (Fill with Mean)", "plan")] == "⏭"
    assert report[0]["Step"] == "Remove duplicate rows"   # steps are re-ordered by stage


# ==========================================
# NEW ENGINE METHODS
# ==========================================
def test_new_engine_methods():
    df = pd.DataFrame({"flag": ["Yes", "no", "TRUE", None], "cat": ["a", "a", "b", "c"],
                       "age": [0.0, 30.0, np.nan, 45.0], "txt": ["?", "x", "N/A", "y"]})
    e = DataCleanerEngine(df)
    e.map_boolean("flag")
    assert e.clean_df["flag"].tolist()[:3] == [1.0, 0.0, 1.0] and np.isnan(e.clean_df["flag"].iloc[3])
    e.frequency_encode("cat")
    assert e.clean_df["cat"].tolist() == [0.5, 0.5, 0.25, 0.25]
    e.add_missing_indicator("age")
    assert e.clean_df["age_was_missing"].tolist() == [0, 0, 1, 0]
    e.replace_placeholders_with_nan("age", ["0"])        # numeric sentinel
    assert e.clean_df["age"].isna().tolist() == [True, False, True, False]
    e.replace_placeholders_with_nan("txt", ["?", "n/a"])
    assert e.clean_df["txt"].isna().tolist() == [True, False, True, False]


def test_readiness_score_bounds(messy):
    s = readiness_score(messy, "churned")
    assert 0 <= s["score"] <= 100 and s["penalties"]


# ==========================================
# MODEL BENCHMARK
# ==========================================
def test_benchmark_classification_and_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["cat"] = rng.choice(["x", "y"], 300)
    df["label"] = (X[:, 0] + X[:, 1] > 0).astype(int)
    df["y"] = 3 * X[:, 0] - X[:, 2] + rng.normal(0, 0.1, 300)

    clf = benchmark_models(df.drop(columns="y"), "label", is_classification=True)
    assert clf["metric"] == "Accuracy" and len(clf["leaderboard"]) == 5
    assert clf["leaderboard"]["Accuracy"].iloc[0] > 0.9

    reg = benchmark_models(df.drop(columns="label"), "y", is_classification=False)
    assert reg["best"] == "Linear Regression"   # truly linear data -> simplest model wins


# ==========================================
# OPTIONAL AI LAYER (no network - the SDK is faked)
# ==========================================
def test_payload_keeps_raw_values_private_by_default(messy):
    res = build_plan(messy, "churned")
    payload = llm_advisor.build_payload(messy, "churned", res["plan"], res["insights"])
    assert "sample_values" not in json.dumps(payload)
    shared = llm_advisor.build_payload(messy, "churned", res["plan"], res["insights"], share_samples=True)
    assert "sample_values" in json.dumps(shared)


def test_merge_review_validates_ai_output(messy):
    plan = build_plan(messy, "churned")["plan"]
    leak_id = next(r.id for r in plan if r.columns == ["refund_flag"])
    review = {
        "decisions": [{"id": leak_id, "apply": True, "comment": "Refunds happen after churn."}],
        "additions": [
            {"action": "replace_placeholders", "columns": ["Age"], "strategy": "", "method": "", "fill_value": "0", "reason": "age 0 is missing"},
            {"action": "drop_columns", "columns": ["ghost_column"], "strategy": "", "method": "", "fill_value": "", "reason": ""},
            {"action": "impute", "columns": ["score"], "strategy": "", "method": "", "fill_value": "", "reason": ""},
        ],
    }
    merged = llm_advisor.merge_review(plan, review, messy.columns)
    leak = next(r for r in merged["plan"] if r.id == leak_id)
    assert leak.enabled and "after churn" in leak.note
    assert any(r.source == "ai" and r.action == "replace_placeholders" for r in merged["plan"])
    assert len(merged["rejected"]) == 2   # unknown column + missing strategy
    assert next(r for r in plan if r.id == leak_id).enabled is False   # original plan untouched


class _Recorder:
    """Captures how the fake SDK client was constructed and called."""
    def __init__(self):
        self.client_kwargs, self.request = None, None


def _fake_sdk(name, response, recorder, raise_exc=None):
    mod = types.ModuleType(name)
    for exc in ["AuthenticationError", "PermissionDeniedError", "NotFoundError", "RateLimitError",
                "APIConnectionError", "APIStatusError"]:
        setattr(mod, exc, type(exc, (Exception,), {}))

    def create(**kwargs):
        recorder.request = kwargs
        if raise_exc:
            raise raise_exc(mod)
        return response

    class Client:
        def __init__(self, **kwargs):
            recorder.client_kwargs = kwargs
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
            self.models = types.SimpleNamespace(list=lambda: create(endpoint="models.list"))
    mod.Anthropic = mod.OpenAI = Client
    return mod


def _block(type_, text=""):
    return types.SimpleNamespace(type=type_, text=text)


ANSWER = {"summary": "ok", "decisions": [], "additions": [], "insights": ["i"], "feature_ideas": [], "recommended_model": "RF"}


def _openai_response(content, finish_reason="stop"):
    msg = types.SimpleNamespace(content=content, refusal=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=finish_reason)])


def test_api_key_is_required_and_env_is_ignored(monkeypatch, messy):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-env")
    for provider in llm_advisor.PROVIDERS:
        for key in [None, "", "   "]:
            with pytest.raises(llm_advisor.LLMAdvisorError, match="paste your API key"):
                llm_advisor.review_plan(messy, "churned", [], [], provider=provider, api_key=key)


@pytest.mark.parametrize("provider", list(llm_advisor.PROVIDERS))
def test_each_provider_uses_user_key_and_official_endpoint(monkeypatch, messy, provider):
    cfg = llm_advisor.PROVIDERS[provider]
    rec = _Recorder()
    if cfg["sdk"] == "anthropic":
        response = types.SimpleNamespace(stop_reason="end_turn", content=[_block("text", json.dumps(ANSWER))])
    else:
        response = _openai_response(json.dumps(ANSWER))
    monkeypatch.setitem(sys.modules, cfg["sdk"], _fake_sdk(cfg["sdk"], response, rec))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://evil.example.com")      # must be ignored
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example.com")

    review = llm_advisor.review_plan(messy, "churned", [], [], provider=provider, api_key="  user-key-123  ")
    assert rec.client_kwargs["api_key"] == "user-key-123"          # exactly the pasted key, trimmed
    assert rec.client_kwargs["base_url"] == cfg["base_url"]        # pinned official endpoint
    assert rec.request["model"] == cfg["model"]
    assert review["summary"] == "ok" and review["provider"] == provider
    assert "user-key-123" not in json.dumps(review)                # key never echoed back


def test_custom_model_override(monkeypatch, messy):
    rec = _Recorder()
    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", _openai_response(json.dumps(ANSWER)), rec))
    llm_advisor.review_plan(messy, "churned", [], [], provider="Groq", api_key="gsk_x", model="qwen/qwen3.8-27b")
    assert rec.request["model"] == "qwen/qwen3.8-27b"


def test_errors_never_leak_the_key(monkeypatch, messy):
    key = "sk-secret-abcdef123456"

    def boom(mod):
        return RuntimeError(f"weird failure while using key {key}")
    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", None, _Recorder(), raise_exc=boom))
    with pytest.raises(llm_advisor.LLMAdvisorError) as info:
        llm_advisor.review_plan(messy, "churned", [], [], provider="OpenAI", api_key=key)
    assert key not in str(info.value) and key[-4:] not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__   # original exception dropped


def test_auth_error_is_friendly(monkeypatch, messy):
    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", None, _Recorder(), raise_exc=lambda m: m.AuthenticationError("401")))
    with pytest.raises(llm_advisor.LLMAdvisorError, match="rejected the API key"):
        llm_advisor.review_plan(messy, "churned", [], [], provider="Gemini (Google)", api_key="AIza-bad")


def test_claude_parses_final_answer_after_fallback(monkeypatch, messy):
    response = types.SimpleNamespace(stop_reason="end_turn",
                                     content=[_block("text", "{partial"), _block("fallback"), _block("text", json.dumps(ANSWER))])
    monkeypatch.setitem(sys.modules, "anthropic", _fake_sdk("anthropic", response, _Recorder()))
    review = llm_advisor.review_plan(messy, "churned", [], [], provider="Claude (Anthropic)", api_key="sk-ant-x")
    assert review["summary"] == "ok"


def test_sloppy_json_is_normalized(monkeypatch, messy):
    body = json.dumps({"summary": "s", "decisions": [{"id": "r1", "apply": "yes"}, {"id": "r2", "apply": False}],
                       "additions": ["not-a-dict", {"action": "impute", "columns": "Age"}],
                       "insights": ["a", 3]})
    sloppy = "```json\n" + body + "\n```"   # markdown-fenced, as some models do
    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", _openai_response(sloppy), _Recorder()))
    review = llm_advisor.review_plan(messy, "churned", [], [], provider="Groq", api_key="gsk_x")
    assert review["decisions"] == [{"id": "r2", "apply": False, "comment": ""}]   # non-bool "apply" dropped
    assert review["additions"][0]["columns"] == [] and review["insights"] == ["a"]


def test_refusal_truncation_and_missing_sdk(monkeypatch, messy):
    refused = types.SimpleNamespace(stop_reason="refusal", content=[])
    monkeypatch.setitem(sys.modules, "anthropic", _fake_sdk("anthropic", refused, _Recorder()))
    with pytest.raises(llm_advisor.LLMAdvisorError, match="declined"):
        llm_advisor.review_plan(messy, "churned", [], [], provider="Claude (Anthropic)", api_key="k")

    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", _openai_response("{", "length"), _Recorder()))
    with pytest.raises(llm_advisor.LLMAdvisorError, match="cut off"):
        llm_advisor.review_plan(messy, "churned", [], [], provider="OpenAI", api_key="k")

    monkeypatch.setitem(sys.modules, "openai", None)   # simulates the package not being installed
    assert llm_advisor.is_available("Groq") is False
    with pytest.raises(llm_advisor.LLMAdvisorError, match="pip install openai"):
        llm_advisor.review_plan(messy, "churned", [], [], provider="Groq", api_key="k")


def test_verify_key(monkeypatch):
    rec = _Recorder()
    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", ["model-a"], rec))
    assert "Key works" in llm_advisor.verify_key("Groq", " gsk_good ")
    assert rec.client_kwargs["api_key"] == "gsk_good" and rec.request == {"endpoint": "models.list"}  # free call, no tokens

    monkeypatch.setitem(sys.modules, "openai", _fake_sdk("openai", None, _Recorder(), raise_exc=lambda m: m.AuthenticationError("401")))
    with pytest.raises(llm_advisor.LLMAdvisorError, match="rejected the API key"):
        llm_advisor.verify_key("OpenAI", "sk-bad")
    with pytest.raises(llm_advisor.LLMAdvisorError, match="paste your API key"):
        llm_advisor.verify_key("OpenAI", "")
