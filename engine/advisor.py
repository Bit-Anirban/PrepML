# engine/advisor.py
"""
Offline, rule-based cleaning advisor - the "brain" of Autopilot.

The plan is built stage by stage on a scratch copy of the data: each stage
re-profiles the data *as it will look after the previous stages*, proposes
steps, and rehearses them on the scratch copy. So e.g. a "$1,200" column is
first converted to numeric and only then gets a median-fill recommendation.
"""
import numpy as np
import pandas as pd

from engine.core2 import DataCleanerEngine
from engine.profiler import profile_dataset, readiness_score, robust_skew
from engine.autopilot import Recommendation, run_plan, standardized_name

HIGH_MISSING_DROP = 60.0      # % missing above which a feature is dropped
INDICATOR_MIN_MISSING = 10.0  # % missing above which a "was_missing" flag is worth keeping
CAT_MISSING_AS_LABEL = 10.0   # % missing above which categories get an explicit "Missing" label
SKEW_THRESHOLD = 1.0
MAX_CORR_COLS = 60            # cap for the pairwise redundancy check


def _is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _features(df: pd.DataFrame, target) -> list:
    return [c for c in df.columns if c != target]


# ==========================================================
# STAGES
# ==========================================================

def _stage_structure(df, target, prof):
    recs = []
    dups = int(df.duplicated().sum())
    if dups:
        has_id = any(p["semantic"] in {"id", "identifier_text"} for p in prof.values())
        if has_id:
            # Identical even in the ID column -> the same record was entered twice
            recs.append(Recommendation("remove_duplicates", reason=f"{dups} rows ({dups / len(df):.1%}) are exact copies, ID included - the same record entered twice. They bias training and leak between train/test.", confidence="high"))
        else:
            # Without an ID we can't tell repeated records from distinct entities that look alike
            recs.append(Recommendation("remove_duplicates", reason=f"{dups} identical rows ({dups / len(df):.1%}). With no ID column these may be distinct entities that happen to look alike - remove only if they're true repeats.", confidence="low", enabled=False))
    for col, p in prof.items():
        if p["placeholders"]:
            shown = ", ".join(repr(t) for t in p["placeholders"])
            recs.append(Recommendation("replace_placeholders", [col], {"tokens": p["placeholders"]},
                                       reason=f"Contains placeholder values {shown} that are really missing data.", confidence="high"))
    return recs


def _stage_types(df, target, prof):
    recs = []
    for col, p in prof.items():
        if p["semantic"] == "numeric_text":
            recs.append(Recommendation("to_numeric", [col], reason="Numbers stored as text (currency symbols, commas or % signs).", confidence="high"))
        elif p["semantic"] == "boolean_text" and col != target:
            recs.append(Recommendation("map_boolean", [col], reason="Yes/No style text - models need it as 1/0.", confidence="high"))
        elif p["semantic"] == "datetime_text" and col != target:
            recs.append(Recommendation("parse_datetime", [col], {"extract": True}, reason="Date strings - extracting year/month/day makes them usable as features.", confidence="high"))
    return recs


def _leakage_candidates(df, target, skip):
    """Features that predict the target almost perfectly - usually a sign the
    feature was recorded *after* the outcome (e.g. 'refund_issued' for 'fraud')."""
    if target is None or target not in df.columns:
        return []
    out = []
    t = df[target]
    target_is_num = _is_num(t) and t.nunique() > 10
    for col in _features(df, target):
        if col in skip:
            continue
        s = df[col]
        pair = pd.concat([s, t], axis=1).dropna()
        if len(pair) < 30 or s.nunique() < 2:
            continue
        try:
            if target_is_num and _is_num(s) and s.nunique() > 10:
                r = pair.iloc[:, 0].corr(pair.iloc[:, 1])
                if abs(r) >= 0.98:
                    out.append((col, f"correlation with target is {r:.3f}"))
            elif not target_is_num and s.nunique() <= min(50, len(pair) * 0.5):
                purity = pair.groupby(pair.columns[0])[pair.columns[1]].agg(lambda x: x.value_counts(normalize=True).iloc[0])
                weights = pair.iloc[:, 0].value_counts(normalize=True)
                weighted = float((purity * weights.reindex(purity.index)).sum())
                baseline = float(t.value_counts(normalize=True).iloc[0])
                if weighted >= 0.995 and baseline < 0.95:
                    out.append((col, "each of its values maps to a single target class"))
        except Exception:
            continue
    return out


def _redundant_pairs(df, target, skip):
    num = [c for c in _features(df, target) if c not in skip and _is_num(df[c]) and df[c].nunique() > 2][:MAX_CORR_COLS]
    if len(num) < 2:
        return []
    corr = df[num].corr().abs()
    target_corr = None
    if target is not None and target in df.columns and _is_num(df[target]):
        target_corr = df[num].corrwith(df[target]).abs()
    out, dropped = [], set()
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if a in dropped or b in dropped or pd.isna(corr.loc[a, b]) or corr.loc[a, b] < 0.95:
                continue
            # Keep whichever of the pair is more related to the target
            drop = b
            if target_corr is not None and target_corr.get(b, 0) > target_corr.get(a, 0):
                drop = a
            keep = a if drop == b else b
            dropped.add(drop)
            out.append((drop, keep, corr.loc[a, b]))
    return out


def _stage_prune(df, target, prof):
    recs, dropping = [], set()

    def drop(col, reason, confidence="high", enabled=True):
        dropping.add(col)
        recs.append(Recommendation("drop_columns", [col], reason=reason, confidence=confidence, enabled=enabled))

    for col, p in prof.items():
        if col == target:
            continue
        sem = p["semantic"]
        if sem == "constant":
            drop(col, "Only one distinct value - carries no information.")
        elif sem == "id":
            drop(col, "Row identifier (unique per row) - memorisable noise, not a pattern.")
        elif p["missing_pct"] > HIGH_MISSING_DROP:
            drop(col, f"{p['missing_pct']}% missing - too sparse to impute reliably.", "high" if p["missing_pct"] > 80 else "medium")
        elif sem == "identifier_text":
            drop(col, f"{p['unique_ratio']:.0%} of values are unique (names, codes...) - nothing generalisable to learn.", "medium")
        elif sem == "text":
            drop(col, "Free-form text - not usable without NLP feature extraction (consider TF-IDF/embeddings later).", "medium")
        elif sem == "datetime":
            extracted = f"{col}_year" in df.columns
            drop(col, "Raw datetime can't be fed to models" + ("; year/month/day were already extracted." if extracted else "."), "high" if extracted else "medium")
        elif p["top_freq_ratio"] >= 0.99:
            drop(col, f"Quasi-constant: one value covers {p['top_freq_ratio']:.1%} of rows.", "low", enabled=False)

    for col, why in _leakage_candidates(df, target, dropping):
        drop(col, f"⚠️ Possible target leakage - {why}. Verify it's known *before* the outcome; drop if not.", "low", enabled=False)
    for col, keep, r in _redundant_pairs(df, target, dropping):
        drop(col, f"Redundant: {r:.2f} correlated with '{keep}'. Harmless for tree models, hurts linear ones.", "low", enabled=False)
    return recs


def _stage_target(df, target, prof):
    if target is not None and target in df.columns and df[target].isna().any():
        n = int(df[target].isna().sum())
        return [Recommendation("drop_missing_target", [target], reason=f"{n} rows have no target value - they can't be used for supervised training.", confidence="high")]
    return []


def _stage_missing_indicators(df, target, prof):
    recs = []
    for col, p in prof.items():
        if col != target and _is_num(df[col]) and INDICATOR_MIN_MISSING <= p["missing_pct"] <= HIGH_MISSING_DROP:
            recs.append(Recommendation("missing_indicator", [col], reason=f"{p['missing_pct']}% missing - the *fact* it's missing is often predictive, so keep a flag before filling.", confidence="medium"))
    return recs


def _stage_impute(df, target, prof):
    recs = []
    for col, p in prof.items():
        if col == target or p["missing_pct"] == 0 or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if _is_num(df[col]):
            if p["nunique"] <= 2:
                recs.append(Recommendation("impute", [col], {"strategy": "Fill with Mode"}, reason="Binary flag - fill with the most common value.", confidence="high"))
            elif (p["skew"] is not None and abs(p["skew"]) > SKEW_THRESHOLD) or (p["outlier_pct"] or 0) > 0:
                recs.append(Recommendation("impute", [col], {"strategy": "Fill with Median"}, reason=f"Skewed or has outliers (skew {p['skew']}, {p['outlier_pct']}% outliers) - the median is robust where the mean gets dragged.", confidence="high"))
            else:
                recs.append(Recommendation("impute", [col], {"strategy": "Fill with Mean"}, reason=f"Roughly symmetric (skew {p['skew']}) - the mean is a fair fill.", confidence="high"))
        elif p["missing_pct"] >= CAT_MISSING_AS_LABEL:
            recs.append(Recommendation("impute", [col], {"strategy": "Custom Fill", "fill_value": "Missing"}, reason=f"{p['missing_pct']}% missing - an explicit 'Missing' category preserves that signal instead of inflating the mode.", confidence="medium"))
        else:
            recs.append(Recommendation("impute", [col], {"strategy": "Fill with Mode"}, reason=f"Only {p['missing_pct']}% missing - the most frequent category is a safe fill.", confidence="high"))
    return recs


def _stage_encode(df, target, prof):
    return [Recommendation("frequency_encode", [col], reason=f"{p['nunique']} categories - one-hot encoding would add {p['nunique']} columns; frequency encoding keeps it to one.", confidence="medium")
            for col, p in prof.items() if col != target and p["semantic"] == "high_cardinality"]


def _numeric_features(df, target, prof):
    return [c for c, p in prof.items() if c != target and _is_num(df[c]) and p["nunique"] > 10 and p["skew"] is not None]


def _stage_transform(df, target, prof):
    recs = []
    for col in _numeric_features(df, target, prof):
        p = prof[col]
        # [0, 1]-bounded columns (rates, frequency encodings) are left alone - log1p barely moves them
        unit_bounded = p["min"] >= -1e-9 and p["max"] <= 1 + 1e-9
        if abs(p["robust_skew"]) > SKEW_THRESHOLD and not unit_bounded:
            # Prefer the simple, interpretable log - but only if it actually fixes the skew
            # (log1p barely bends small values); otherwise Yeo-Johnson fits the optimal power
            log_skew = robust_skew(np.log1p(df[col])) if p["min"] >= 0 else None
            if log_skew is not None and abs(log_skew) <= SKEW_THRESHOLD:
                recs.append(Recommendation("transform", [col], {"method": "Log"}, reason=f"Right-skewed long tail (skew {p['robust_skew']} -> {log_skew} after log1p).", confidence="medium"))
            else:
                recs.append(Recommendation("transform", [col], {"method": "Yeo-Johnson"}, reason=f"Skewed (skew {p['robust_skew']}) and log doesn't fix it - Yeo-Johnson fits the best power transform.", confidence="medium"))
    return recs


def _stage_outliers(df, target, prof):
    recs = []
    for col in _numeric_features(df, target, prof):
        p = prof[col]
        # Symmetric body + a few far-out points (beyond 3×IQR, usually errors) -> cap at 1.5×IQR.
        # Ordinary tail values are left alone, and a genuinely long tail is the transform stage's job.
        if 0 < p["extreme_pct"] <= 5 and abs(p["robust_skew"]) <= SKEW_THRESHOLD:
            n_extreme = round(p["extreme_pct"] / 100 * (len(df) - df[col].isna().sum()))
            recs.append(Recommendation("cap_outliers", [col], reason=f"{n_extreme} far-out value(s) beyond 3×IQR (likely entry errors) on an otherwise symmetric distribution - capping limits their pull.", confidence="medium"))
    return recs


def _stage_scale(df, target, prof):
    zscore, minmax = [], []
    for col in _numeric_features(df, target, prof):
        p = prof[col]
        already_std = abs(p["mean"]) < 0.05 and abs(p["std"] - 1) < 0.1
        already_unit = p["min"] >= -1e-9 and p["max"] <= 1 + 1e-9
        if already_std or already_unit:
            continue
        if p["outlier_pct"] == 0 and abs(p["robust_skew"]) < 0.5:
            minmax.append(col)
        else:
            zscore.append(col)
    note = " Only matters for distance/gradient models (KNN, linear, SVM, neural nets) - tree models ignore scale."
    recs = []
    if zscore:
        recs.append(Recommendation("scale", zscore, {"method": "Standardization (Z-Score)"}, reason="Features on different scales; Z-score is robust to the remaining spread." + note, confidence="medium"))
    if minmax:
        recs.append(Recommendation("scale", minmax, {"method": "Min-Max Normalization (0 to 1)"}, reason="Evenly spread, outlier-free features - Min-Max keeps them bounded in [0, 1]." + note, confidence="medium"))
    return recs


def _stage_names(df, target, prof):
    after = [standardized_name(c) for c in df.columns]
    if after != list(df.columns) and len(set(after)) == len(after):
        return [Recommendation("standardize_names", reason="Mixed-case / spaced names - snake_case avoids typos and quoting issues in code.", confidence="medium")]
    return []


STAGES = [_stage_structure, _stage_types, _stage_prune, _stage_target, _stage_transform, _stage_outliers,
          _stage_missing_indicators, _stage_impute, _stage_encode, _stage_scale, _stage_names]


# ==========================================================
# INSIGHTS (advice that isn't a cleaning step)
# ==========================================================

def build_insights(df: pd.DataFrame, target) -> list:
    insights = []
    n_rows, n_cols = df.shape
    if target is None or target not in df.columns:
        insights.append("No target selected - plan covers generic cleaning only. Pick a target to unlock leakage checks and model advice.")
        return insights

    t = df[target].dropna()
    info = DataCleanerEngine(df[[target]]).detect_target_type(target)
    task = "Regression" if info["type"] == "Numerical" else f"{info['subtype']} classification"
    insights.append(f"🎯 **Task:** {task} on `{target}` ({n_rows:,} rows × {n_cols - 1} features).")

    if info["type"] == "Categorical" and len(t):
        shares = t.value_counts(normalize=True)
        if shares.iloc[-1] < 0.2:
            insights.append(f"⚖️ **Imbalanced classes** - smallest class is {shares.iloc[-1]:.1%}. Use a stratified split, `class_weight='balanced'`, and judge with F1 / ROC-AUC rather than accuracy.")
    elif info["type"] == "Numerical" and len(t) > 2 and abs(t.skew()) > 1:
        insights.append(f"📈 **Skewed target** (skew {t.skew():.2f}) - consider training on `np.log1p(y)` and inverting predictions with `np.expm1`.")

    if n_rows < 500:
        insights.append("🔬 **Small dataset** - prefer simple/regularised models and cross-validation over a single train/test split.")
    if n_cols - 1 > max(n_rows / 10, 50):
        insights.append("📐 **Wide dataset** (many features per row) - use regularisation or feature selection to avoid overfitting.")
    insights.append("🛡️ Exported code fits scalers on the full dataset. For a strictly leak-free evaluation, fit them inside a scikit-learn `Pipeline` on the training split only.")
    return insights


# ==========================================================
# PUBLIC API
# ==========================================================

def build_plan(df: pd.DataFrame, target=None) -> dict:
    """Builds an ordered, explained cleaning plan and rehearses it on a copy.

    Returns:
        plan      - list[Recommendation]
        insights  - list[str]
        before / after - readiness_score() dicts (after = data once the default plan runs)
        preview   - the rehearsed cleaned DataFrame
        target_after - target column name after the plan (names may be standardised)
    """
    scratch = DataCleanerEngine(df, file_name="autopilot_preview.csv")
    plan = []
    for stage in STAGES:
        current_target = target if target in scratch.clean_df.columns else None
        recs = stage(scratch.clean_df, current_target, profile_dataset(scratch.clean_df))
        for rec in recs:
            rec.id = f"r{len(plan) + 1}"
            plan.append(rec)
        run_plan(scratch, recs)  # rehearse so the next stage sees the effect

    target_after = None
    if target is not None:
        target_after = standardized_name(target) if any(r.action == "standardize_names" and r.enabled for r in plan) else target
        if target_after not in scratch.clean_df.columns:
            target_after = None

    return {
        "plan": plan,
        "insights": build_insights(df, target),
        "before": readiness_score(df, target),
        "after": readiness_score(scratch.clean_df, target_after),
        "preview": scratch.clean_df,
        "target_after": target_after,
    }
