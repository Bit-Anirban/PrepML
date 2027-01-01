import pandas as pd
import streamlit as st

from engine.sample_data import DEMO_FILE_NAME, make_demo_dataset

HERO = """
<div class="pm-hero">
  <span class="pm-pill">🔒 Runs 100% locally · AI optional</span>
  <h1>From messy CSV to <span class="pm-grad">model&#8209;ready data</span> in one click.</h1>
  <p>PrepML profiles every column, explains what's wrong, builds a safe cleaning plan, runs it,
     and tells you which model to start with - then hands you the exact Python code it ran.</p>
  <div class="pm-stats">
    <div class="pm-stat"><b>14</b><span>automatic fixes</span></div>
    <div class="pm-stat"><b>Up to 5</b><span>models benchmarked</span></div>
    <div class="pm-stat"><b>100%</b><span>offline by default</span></div>
  </div>
</div>
"""

FEATURES = [
    ("🤖", "Autopilot", "One click turns raw data into a clean, model-ready table - in a safe, explained order."),
    ("🔎", "Smart diagnosis", "Spots IDs, numbers stored as text, hidden “?” missing values, date strings, skew, outliers and target leakage."),
    ("🏆", "Model leaderboard", "Cross-validates up to 5 baseline models and recommends the best one for your task."),
    ("🧾", "Reproducible code", "Every step is logged as plain pandas / scikit-learn code you can copy into a notebook."),
    ("✨", "AI second opinion", "Optionally let Gemini, Groq, Claude or OpenAI review the plan with your own key."),
    ("🛡️", "Private by design", "No backend, no database. Your data and API key never get stored anywhere."),
]

STEPS = [
    ("Load", "Upload a CSV, paste a URL, or try the demo."),
    ("Review", "See the readiness score and an explained, editable plan."),
    ("Run", "Apply it in one click - undo anytime with Reset."),
    ("Ship", "Grab the cleaned CSV, the code, and the best model."),
]


def _cards() -> str:
    cards = "".join(f'<div class="pm-card"><div class="pm-ico">{i}</div><h4>{t}</h4><p>{d}</p></div>' for i, t, d in FEATURES)
    return f'<div class="pm-grid">{cards}</div>'


def _steps() -> str:
    steps = "".join(f'<div class="pm-step"><div class="pm-num">{n}</div><div><b>{t}</b><span>{d}</span></div></div>'
                    for n, (t, d) in enumerate(STEPS, 1))
    return f'<div class="pm-steps">{steps}</div>'


def render(load_dataset):
    """Landing page shown before any data is loaded. `load_dataset(df, name, source_id)` loads data."""
    st.html(HERO)

    c_upload, c_demo = st.columns([1.6, 1], gap="medium")
    with c_upload:
        with st.container(border=True):
            st.markdown("**📂 Start with your data**")
            file = st.file_uploader("Upload a CSV file", type=["csv"], key="landing_upload", label_visibility="collapsed")
            if file is not None:
                try:
                    load_dataset(pd.read_csv(file), file.name, ("file", file.name, file.size))
                    st.rerun()
                except Exception as e:
                    st.error(f"Couldn't read that file: {e}")
            st.caption("CSV up to 200 MB. Or paste a public CSV URL in the sidebar.")
    with c_demo:
        with st.container(border=True):
            st.markdown("**🧪 No data handy?**")
            st.caption("Load a messy customer-churn table with every common problem baked in, and watch Autopilot fix it.")
            if st.button("Try the demo dataset", type="primary", width="stretch"):
                load_dataset(make_demo_dataset(), DEMO_FILE_NAME, ("demo",))
                st.rerun()

    st.html('<div class="pm-h2">What PrepML does for you</div>' + _cards())
    st.html('<div class="pm-h2">How it works</div>' + _steps())
