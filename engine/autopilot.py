# engine/autopilot.py
"""
Executes a cleaning plan against a DataCleanerEngine.

Every step goes through the engine's own methods, so the audit log (and the
"Export Code" tab) stays a faithful, re-runnable record of what Autopilot did.
"""
from dataclasses import dataclass, field

import pandas as pd

from engine.scaler2 import apply_scaling, apply_transform


@dataclass
class Recommendation:
    action: str
    columns: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    reason: str = ""
    confidence: str = "medium"   # high | medium | low
    enabled: bool = True
    source: str = "rules"        # rules | ai
    note: str = ""               # extra commentary (e.g. from the AI reviewer)
    id: str = ""


# ==========================================================
# ACTION VOCABULARY
# ==========================================================
# The closed set of things Autopilot can do. Both the offline advisor and the
# optional AI reviewer can only emit these, so nothing arbitrary ever runs.
# Stage order matters: e.g. text -> numeric must happen before imputation.

ACTIONS = {
    "remove_duplicates":    {"stage": 1,  "label": "Remove duplicate rows"},
    "replace_placeholders": {"stage": 1,  "label": "Placeholders -> NaN"},
    "to_numeric":           {"stage": 2,  "label": "Text -> numeric"},
    "map_boolean":          {"stage": 2,  "label": "Yes/No -> 1/0"},
    "parse_datetime":       {"stage": 2,  "label": "Parse dates (+Y/M/D)"},
    "drop_columns":         {"stage": 3,  "label": "Drop column(s)"},
    "drop_missing_target":  {"stage": 4,  "label": "Drop rows missing target"},
    # Skew/outliers are judged on real values only - before imputation adds an artificial spike
    "transform":            {"stage": 5,  "label": "Fix skew"},
    "cap_outliers":         {"stage": 6,  "label": "Cap outliers (IQR)"},
    "missing_indicator":    {"stage": 7,  "label": "Add missing-flag column"},
    "impute":               {"stage": 8,  "label": "Fill missing values"},
    "frequency_encode":     {"stage": 9,  "label": "Frequency-encode category"},
    "scale":                {"stage": 10, "label": "Scale features"},
    "standardize_names":    {"stage": 11, "label": "snake_case column names"},
}

IMPUTE_STRATEGIES = ["Fill with Mean", "Fill with Median", "Fill with Mode", "Custom Fill"]
TRANSFORM_METHODS = ["Log", "Yeo-Johnson", "Box-Cox"]
SCALE_METHODS = ["Standardization (Z-Score)", "Min-Max Normalization (0 to 1)"]


class SkipStep(Exception):
    """A step whose preconditions no longer hold (e.g. a column was already dropped)."""


def sort_plan(plan: list) -> list:
    """Stable sort by stage, so steps added later (e.g. by the AI) land in the right place."""
    return sorted(plan, key=lambda r: ACTIONS.get(r.action, {"stage": 99})["stage"])


def describe(rec: Recommendation) -> str:
    label = ACTIONS.get(rec.action, {}).get("label", rec.action)
    method = rec.params.get("strategy") or rec.params.get("method")
    return f"{label} ({method})" if method else label


def _require_columns(engine, cols: list) -> list:
    missing = [c for c in cols if c not in engine.clean_df.columns]
    if missing:
        raise SkipStep(f"column(s) no longer exist: {missing}")
    return cols


def _require_numeric(engine, col: str):
    if not pd.api.types.is_numeric_dtype(engine.clean_df[col]):
        raise SkipStep(f"'{col}' is not numeric (was an earlier conversion step skipped?)")


def execute(engine, rec: Recommendation) -> str:
    """Applies one recommendation. Returns a human-readable detail string."""
    a, cols, p = rec.action, list(rec.columns), rec.params
    df = engine.clean_df

    if a == "remove_duplicates":
        before = len(df)
        engine.remove_duplicates()
        return f"removed {before - len(engine.clean_df)} rows"

    if a == "standardize_names":
        before = list(engine.clean_df.columns)
        after = [standardized_name(c) for c in before]
        if len(set(after)) != len(after):
            raise SkipStep("renaming would create duplicate column names")
        if after == before:
            raise SkipStep("names already clean")
        engine.standardize_column_names()
        return f"renamed {sum(o != n for o, n in zip(before, after))} columns"

    if a == "drop_columns":
        present = [c for c in cols if c in df.columns]
        if not present:
            raise SkipStep("columns already gone")
        engine.drop_columns(present)
        return f"dropped {present}"

    _require_columns(engine, cols)

    if a == "replace_placeholders":
        col = cols[0]
        before = engine.clean_df[col].isna().sum()
        engine.replace_placeholders_with_nan(col, p.get("tokens", []))
        return f"{engine.clean_df[col].isna().sum() - before} cells marked missing"

    if a == "to_numeric":
        col = cols[0]
        if pd.api.types.is_numeric_dtype(df[col]):
            raise SkipStep("already numeric")
        engine.clean_string_to_numeric(col)
        return f"converted, {engine.clean_df[col].isna().sum()} NaN after conversion"

    if a == "map_boolean":
        if pd.api.types.is_numeric_dtype(df[cols[0]]):
            raise SkipStep("already numeric")
        engine.map_boolean(cols[0])
        return "mapped to 1/0"

    if a == "parse_datetime":
        if pd.api.types.is_datetime64_any_dtype(df[cols[0]]):
            raise SkipStep("already datetime")
        engine.parse_datetime(cols[0], extract=p.get("extract", True))
        return "parsed" + (" and extracted year/month/day" if p.get("extract", True) else "")

    if a == "drop_missing_target":
        before = len(df)
        engine.handle_missing(cols[0], "Drop Missing Rows")
        return f"dropped {before - len(engine.clean_df)} rows"

    if a == "missing_indicator":
        if not df[cols[0]].isna().any():
            raise SkipStep("no missing values left")
        engine.add_missing_indicator(cols[0])
        return f"added '{cols[0]}_was_missing'"

    if a == "impute":
        col, strategy = cols[0], p.get("strategy", "Fill with Mode")
        if strategy not in IMPUTE_STRATEGIES:
            raise ValueError(f"unknown strategy {strategy}")
        n_missing = df[col].isna().sum()
        if n_missing == 0:
            raise SkipStep("no missing values left")
        if strategy in ("Fill with Mean", "Fill with Median"):
            _require_numeric(engine, col)
        engine.handle_missing(col, strategy, p.get("fill_value"))
        return f"filled {n_missing} cells"

    if a == "frequency_encode":
        if pd.api.types.is_numeric_dtype(df[cols[0]]):
            raise SkipStep("already numeric")
        engine.frequency_encode(cols[0])
        return "encoded"

    if a == "cap_outliers":
        _require_numeric(engine, cols[0])
        n = engine.get_outlier_info(cols[0])["outlier_count"]
        if n == 0:
            raise SkipStep("no outliers left")
        engine.cap_outliers_iqr(cols[0])
        return f"capped {n} values"

    if a == "transform":
        method = p.get("method", "Yeo-Johnson")
        if method not in TRANSFORM_METHODS:
            raise ValueError(f"unknown method {method}")
        _require_numeric(engine, cols[0])
        if method == "Log" and (df[cols[0]] < 0).any():
            method = "Yeo-Johnson"  # log1p is undefined below -1; fall back safely
        apply_transform(engine, cols[0], method)
        return f"applied {method}"

    if a == "scale":
        method = p.get("method", SCALE_METHODS[0])
        if method not in SCALE_METHODS:
            raise ValueError(f"unknown method {method}")
        done = []
        for col in cols:
            if pd.api.types.is_numeric_dtype(engine.clean_df[col]):
                apply_scaling(engine, col, method)
                done.append(col)
        if not done:
            raise SkipStep("no numeric columns to scale")
        return f"scaled {len(done)} column(s)"

    raise ValueError(f"unknown action '{a}'")


def run_plan(engine, plan: list, only_enabled: bool = True) -> list:
    """Runs the plan step by step. A failing step is reported and skipped,
    never aborting the whole run."""
    report = []
    for rec in sort_plan(plan):
        if only_enabled and not rec.enabled:
            continue
        row = {"Step": describe(rec), "Columns": ", ".join(map(str, rec.columns)) or "(all)", "Source": rec.source}
        try:
            row.update(Status="✅ Applied", Detail=execute(engine, rec))
        except SkipStep as e:
            row.update(Status="⏭️ Skipped", Detail=str(e))
        except Exception as e:
            row.update(Status="❌ Failed", Detail=str(e))
        report.append(row)
    return report


def standardized_name(name: str) -> str:
    """Mirrors DataCleanerEngine.standardize_column_names for a single name."""
    return (pd.Index([str(name)])
            .str.replace(r'([a-z0-9])([A-Z])', r'\1_\2', regex=True).str.lower()
            .str.replace(r'\s+', '_', regex=True).str.replace(r'[^a-z0-9_]', '', regex=True))[0]
