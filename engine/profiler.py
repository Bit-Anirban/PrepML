# engine/profiler.py
"""
Semantic dataset profiling - fully offline.

Goes one level deeper than dtypes: figures out what each column *means*
(an ID, a number stored as text, a yes/no flag, a date string, free text,
a high-cardinality category...) so the advisor can pick the right fix.
"""
import re
import warnings

import numpy as np
import pandas as pd

# Values people use instead of leaving a cell empty. "missing"/"unknown" are left out on
# purpose: they're often deliberate categories (and Autopilot itself fills with "Missing").
PLACEHOLDER_TOKENS = ["?", "na", "n/a", "nan", "none", "null", "-", "--", ""]

# Currency, thousands separators, percentages, accounting negatives: "$1,200.50", "(12.3)", "45%"
NUMERIC_TEXT_RE = re.compile(r"^\s*[\(\-+]?\s*[$€£¥₹]?\s*[\-+]?(\d{1,3}(,\d{3})+|\d+)?(\.\d+)?\s*%?\s*\)?\s*$")
BOOLEAN_TOKENS = {"yes", "no", "y", "n", "true", "false", "t", "f"}
DATE_HINT_RE = re.compile(r"\d{1,4}[-/.:]\d{1,2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec", re.IGNORECASE)

# Common names for the column people are trying to predict
TARGET_NAME_HINTS = [
    "target", "label", "class", "y", "outcome", "output", "result", "survived", "churn", "churned",
    "default", "fraud", "is_fraud", "price", "saleprice", "sale_price", "salary", "income", "diagnosis",
    "species", "quality", "rating", "score", "response", "status",
]

SAMPLE_SIZE = 2000


def _non_null_str_sample(s: pd.Series) -> pd.Series:
    vals = s.dropna()
    if len(vals) > SAMPLE_SIZE:
        vals = vals.sample(SAMPLE_SIZE, random_state=0)
    return vals.astype(str).str.strip()


def robust_skew(s: pd.Series) -> float:
    """Skew of the 1st-99th percentile body: tells a genuinely long-tailed column
    (needs a transform) apart from a symmetric one with a few wild points (needs capping)."""
    s = s.dropna()
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    body = s[(s >= lo) & (s <= hi)]
    return round(float(body.skew()), 3) if len(body) > 2 and body.nunique() > 1 else 0.0


def is_id_name(name: str) -> bool:
    lower = str(name).strip().lower()
    return (
        lower in {"id", "index", "uuid", "guid", "key", "unnamed: 0", "unnamed:0", "row", "row_id", "rowid"}
        or lower.endswith("_id") or lower.endswith(" id")
        or bool(re.search(r"[a-z]Id$", str(name)))  # camelCase: PassengerId, customerId
    )


def find_placeholders(s: pd.Series) -> list:
    """Placeholder tokens that appear in an object column (e.g. '?' in the Adult dataset)."""
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return []
    sample = _non_null_str_sample(s).str.lower()
    if sample.empty:
        return []
    found = [tok for tok in PLACEHOLDER_TOKENS if (sample == tok).any()]
    # Only treat them as placeholders if the column has other, real values too
    if found and sample.isin(found).mean() < 0.95:
        return found
    return []


def _semantic_type(s: pd.Series, n_rows: int) -> str:
    non_null = s.dropna()
    nunique = non_null.nunique()

    if nunique <= 1:
        return "constant"
    if pd.api.types.is_bool_dtype(s):
        return "binary"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"

    if pd.api.types.is_numeric_dtype(s):
        if nunique == 2:
            return "binary"
        unique_ratio = nunique / max(len(non_null), 1)
        if is_id_name(s.name) and unique_ratio > 0.95:
            return "id"
        # A perfectly sequential integer column is a row counter, whatever it's called
        if (len(non_null) > 20 and unique_ratio == 1.0 and pd.api.types.is_integer_dtype(s)
                and non_null.is_monotonic_increasing and (non_null.diff().dropna() == 1).all()):
            return "id"
        return "numeric"

    # --- object / string / category columns ---
    sample = _non_null_str_sample(s)
    if sample.empty:
        return "constant"
    real = sample[~sample.str.lower().isin(PLACEHOLDER_TOKENS)]
    if real.empty:
        return "constant"

    lowered = set(real.str.lower().unique())
    if lowered <= BOOLEAN_TOKENS and len(lowered) == 2:
        return "boolean_text"
    if real.str.match(NUMERIC_TEXT_RE).mean() >= 0.9 and real.str.contains(r"\d").mean() >= 0.9:
        return "numeric_text"
    if real.str.contains(DATE_HINT_RE).mean() >= 0.9:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(real, errors="coerce")
        if parsed.notna().mean() >= 0.9:
            return "datetime_text"
    if nunique == 2:
        return "binary"

    unique_ratio = nunique / max(len(non_null), 1)
    avg_len = real.str.len().mean()
    avg_words = real.str.split().str.len().mean()
    if avg_len >= 40 and avg_words >= 5:
        return "text"
    if unique_ratio > 0.9 and n_rows > 20:
        return "id" if is_id_name(s.name) else "identifier_text"
    if nunique > 15:
        return "high_cardinality"
    return "categorical"


def profile_column(s: pd.Series, n_rows: int) -> dict:
    non_null = s.dropna()
    nunique = int(non_null.nunique())
    info = {
        "column": s.name,
        "dtype": str(s.dtype),
        "semantic": _semantic_type(s, n_rows),
        "missing_pct": round(float(s.isna().mean() * 100), 2) if n_rows else 0.0,
        "nunique": nunique,
        "unique_ratio": round(nunique / max(len(non_null), 1), 4),
        "top_freq_ratio": round(float(non_null.value_counts(normalize=True).iloc[0]), 4) if nunique else 1.0,
        "placeholders": find_placeholders(s),
        "skew": None, "robust_skew": None, "outlier_pct": None, "extreme_pct": None, "min": None, "max": None, "mean": None, "std": None,
    }
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and nunique > 2:
        q1, q3 = non_null.quantile(0.25), non_null.quantile(0.75)
        iqr = q3 - q1
        tol = 1e-9 * (abs(q1) + abs(q3) + iqr)  # values sitting exactly on a capped bound aren't outliers
        outliers = ((non_null < q1 - 1.5 * iqr - tol) | (non_null > q3 + 1.5 * iqr + tol)).mean() if iqr > 0 else 0.0
        # Beyond 3×IQR ("far out" in Tukey's terms) - rare in real distributions, usually data errors
        extreme = ((non_null < q1 - 3 * iqr - tol) | (non_null > q3 + 3 * iqr + tol)).mean() if iqr > 0 else 0.0
        info.update({
            "skew": round(float(non_null.skew()), 3) if len(non_null) > 2 else 0.0,
            "robust_skew": robust_skew(non_null),
            "outlier_pct": round(float(outliers * 100), 2),
            "extreme_pct": round(float(extreme * 100), 2),
            "min": float(non_null.min()), "max": float(non_null.max()),
            "mean": float(non_null.mean()), "std": float(non_null.std()) if len(non_null) > 1 else 0.0,
        })
    return info


def profile_dataset(df: pd.DataFrame) -> dict:
    """Returns {column_name: column_profile} for every column."""
    n_rows = len(df)
    profile = {}
    for col in df.columns:
        info = profile_column(df[col], n_rows)
        flag = f"{col}_was_missing"
        if flag in df.columns and info["skew"] is not None and df[flag].isin([0, 1]).all() and df[flag].eq(1).any():
            # Imputed cells pile up on one value and distort shape stats -
            # the missing-flag column says exactly which ones to leave out
            real = profile_column(df.loc[df[flag] == 0, col], n_rows)
            for key in ["skew", "robust_skew", "outlier_pct", "extreme_pct"]:
                info[key] = real[key]
        profile[col] = info
    return profile


def guess_target(df: pd.DataFrame):
    """Best guess at the prediction target: a well-known target name, else the last column."""
    if df.shape[1] < 2:
        return None
    normalized = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for hint in TARGET_NAME_HINTS:
        key = re.sub(r"[^a-z0-9]", "", hint)
        if key in normalized:
            return normalized[key]
    return df.columns[-1]


def readiness_score(df: pd.DataFrame, target=None, profile: dict = None) -> dict:
    """A 0-100 'how ML-ready is this data' score with an explainable breakdown."""
    profile = profile or profile_dataset(df)
    n_cells = max(df.size, 1)
    feats = {c: p for c, p in profile.items() if c != target}
    penalties = {}

    missing_pct = df.isna().sum().sum() / n_cells * 100
    penalties["Missing values"] = min(30.0, missing_pct * 1.5)

    dup_pct = df.duplicated().mean() * 100 if len(df) else 0.0
    penalties["Duplicate rows"] = min(10.0, dup_pct * 2)

    wrong_type = sum(p["semantic"] in {"numeric_text", "boolean_text", "datetime_text"} or bool(p["placeholders"]) for p in feats.values())
    penalties["Wrongly typed columns"] = min(20.0, wrong_type * 5.0)

    useless = sum(p["semantic"] in {"constant", "id", "identifier_text", "text", "datetime"} for p in feats.values())
    penalties["Useless / unusable columns"] = min(15.0, useless * 5.0)

    raw_cats = sum(p["semantic"] in {"high_cardinality"} for p in feats.values())
    penalties["Unencoded high-cardinality categories"] = min(10.0, raw_cats * 5.0)

    skewed = sum(p["robust_skew"] is not None and abs(p["robust_skew"]) > 1 for p in feats.values())
    penalties["Highly skewed features"] = min(10.0, skewed * 2.0)

    # Only continuous features that aren't already in [0, 1] count towards the scale check
    stds = [p["std"] for p in feats.values()
            if p["std"] and p["nunique"] > 10 and not (p["min"] >= -1e-9 and p["max"] <= 1 + 1e-9)]
    penalties["Unscaled feature ranges"] = 5.0 if len(stds) > 1 and max(stds) / max(min(stds), 1e-9) > 100 else 0.0

    penalties = {k: round(float(v), 1) for k, v in penalties.items() if v > 0}
    return {"score": int(round(max(0.0, 100 - sum(penalties.values())))), "penalties": penalties}
