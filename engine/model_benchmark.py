# engine/model_benchmark.py
"""
Offline model leaderboard: quickly cross-validates a few baseline models on the
current data so the model recommendation is measured, not guessed.

Every model gets its own leak-free sklearn Pipeline (impute -> scale -> one-hot
fitted inside each CV fold), so it works on any state of the data - cleaned or not.
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_ROWS = 5000            # sample cap so the benchmark stays interactive
MAX_CATEGORIES = 50        # categorical columns with more levels are skipped (see frequency encoding)

# Best sklearn model -> closest option in the ML Quickstart tab
QUICKSTART_EQUIVALENT = {
    "Gradient Boosting (HistGB)": "LightGBM",
}


def _models(is_classification: bool, random_state: int) -> dict:
    from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    if is_classification:
        return {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Random Forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=random_state),
            "Gradient Boosting (HistGB)": HistGradientBoostingClassifier(random_state=random_state),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Naive Bayes": GaussianNB(),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=random_state),
        "Gradient Boosting (HistGB)": HistGradientBoostingRegressor(random_state=random_state),
        "K-Nearest Neighbors": KNeighborsRegressor(),
    }


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False))]), cat_cols),
    ])


def benchmark_models(df: pd.DataFrame, target: str, is_classification: bool,
                     cv: int = 3, max_rows: int = MAX_ROWS, random_state: int = 42) -> dict:
    """Cross-validates baseline models and returns a ranked leaderboard.

    Returns dict with: leaderboard (DataFrame), best, quickstart_model, metric,
    n_rows, dropped_columns, notes.
    """
    data = df.dropna(subset=[target])
    notes = []
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=random_state)
        notes.append(f"Benchmarked on a random sample of {max_rows:,} rows.")

    X = data.drop(columns=[target])
    y = data[target]

    # Columns no model can consume directly
    unusable = [c for c in X.columns
                if pd.api.types.is_datetime64_any_dtype(X[c])
                or (not pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > MAX_CATEGORIES)
                or X[c].isna().all()]
    X = X.drop(columns=unusable)
    if unusable:
        notes.append(f"Ignored {len(unusable)} unusable column(s): {unusable}.")
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns left to train on.")
    # Mixed-type object columns (e.g. numbers and strings) confuse the encoder
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(str).where(X[c].notna())

    if is_classification:
        y = y.astype(str)
        counts = y.value_counts()
        if len(counts) < 2:
            raise ValueError("Target has a single class - nothing to classify.")
        minority_share = counts.iloc[-1] / len(y)
        # Accuracy is misleading on imbalanced data - use macro F1 there
        metric, metric_label = ("f1_macro", "F1 (macro)") if minority_share < 0.2 else ("accuracy", "Accuracy")
        splitter = (StratifiedKFold(cv, shuffle=True, random_state=random_state) if counts.min() >= cv
                    else KFold(cv, shuffle=True, random_state=random_state))
        scoring = {"primary": metric, "balanced_accuracy": "balanced_accuracy"}
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression target must be numeric.")
        metric, metric_label = "r2", "R²"
        splitter = KFold(cv, shuffle=True, random_state=random_state)
        scoring = {"primary": "r2", "rmse": "neg_root_mean_squared_error"}

    rows = []
    for name, model in _models(is_classification, random_state).items():
        pipe = Pipeline([("prep", _preprocessor(X)), ("model", model)])
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = cross_validate(pipe, X, y, cv=splitter, scoring=scoring, error_score="raise")
        except Exception as e:
            rows.append({"Model": name, metric_label: np.nan, "± Std": np.nan, "Secondary": "-", "Fit Time (s)": np.nan, "Error": str(e)[:120]})
            continue
        primary = res["test_primary"]
        if is_classification:
            secondary = f"Balanced acc: {res['test_balanced_accuracy'].mean():.3f}"
        else:
            secondary = f"RMSE: {-res['test_rmse'].mean():.4g}"
        rows.append({"Model": name, metric_label: round(primary.mean(), 4), "± Std": round(primary.std(), 4),
                     "Secondary": secondary, "Fit Time (s)": round(time.perf_counter() - start, 2), "Error": ""})

    board = pd.DataFrame(rows).sort_values(metric_label, ascending=False, na_position="last").reset_index(drop=True)
    if board[metric_label].isna().all():
        raise ValueError("Every model failed: " + "; ".join(board["Error"].unique()))
    best = board.loc[0, "Model"]
    if board.loc[0, metric_label] >= 0.99:
        notes.insert(0, "⚠️ Near-perfect score - real data rarely allows this. Check for target leakage "
                        "(a feature recorded after the outcome) before trusting it.")

    # Near-tie -> prefer the simpler/faster model (Occam's razor)
    simple_order = ["Logistic Regression", "Linear Regression", "Naive Bayes", "K-Nearest Neighbors", "Random Forest", "Gradient Boosting (HistGB)"]
    top_score = board.loc[0, metric_label]
    ties = board[board[metric_label] >= top_score - 0.005]["Model"].tolist()
    simplest = min(ties, key=lambda m: simple_order.index(m) if m in simple_order else 99)
    if simplest != best:
        notes.append(f"'{simplest}' is within 0.005 of '{best}' - recommending the simpler model.")
        best = simplest

    if board["Error"].eq("").all():
        board = board.drop(columns="Error")
    return {
        "leaderboard": board,
        "best": best,
        "quickstart_model": QUICKSTART_EQUIVALENT.get(best, best),
        "metric": metric_label,
        "n_rows": len(X),
        "notes": notes,
    }
