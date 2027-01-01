# engine/sample_data.py
"""
A built-in demo dataset - generated locally, so "Try the demo" works fully offline.

It's a deliberately messy customer-churn table containing one of every common
data problem, so every Autopilot feature has something to find.
"""
import numpy as np
import pandas as pd

DEMO_FILE_NAME = "demo_customer_churn.csv"


def make_demo_dataset(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "CustomerId": np.arange(1000, 1000 + n),                                    # row ID
        "Customer Name": [f"Person {i}" for i in range(n)],                         # unique text
        "Age": rng.normal(40, 12, n).round(),                                       # missing + typos
        "AnnualIncome": [f"${v:,.2f}" for v in rng.lognormal(10, 0.8, n)],          # number as text, skewed
        "signup_date": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),  # date as text
        "is_member": rng.choice(["Yes", "No"], n),                                  # yes/no text
        "city": rng.choice([f"City{i}" for i in range(40)], n),                     # high cardinality
        "plan": rng.choice(["basic", "pro", "?"], n, p=[.6, .3, .1]),               # "?" placeholder
        "country": ["IN"] * n,                                                      # constant
        "score": rng.normal(50, 10, n),
    })
    df.loc[rng.choice(n, 40, replace=False), "Age"] = np.nan
    df.loc[[5, 9], "Age"] = [250, -40]                                              # entry errors
    df["churned"] = (rng.random(n) < 0.15).astype(int)                              # imbalanced target
    df["refund_flag"] = df["churned"].map({1: "R", 0: "N"})                         # target leakage
    return pd.concat([df, df.iloc[:5]], ignore_index=True)                          # duplicate rows
