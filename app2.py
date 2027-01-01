import html
import warnings
import pandas as pd
import streamlit as st

# (Adjust to 'engine.core' if you renamed your file to core.py)
from engine.core2 import DataCleanerEngine
from engine.sample_data import DEMO_FILE_NAME, make_demo_dataset

from components import ui_cleaning, ui_analysis, ui_autopilot, ui_ai_settings, ui_landing, ui_theme

warnings.filterwarnings("ignore", category=RuntimeWarning, module="pandas.io.formats.style")

# ==========================================
# 1. PAGE SETUP
# ==========================================
st.set_page_config(page_title="PrepML Studio", page_icon="🧹", layout="wide")
ui_theme.inject()

if "engine" not in st.session_state:
    st.session_state.engine = None
if "loaded_source" not in st.session_state:
    st.session_state.loaded_source = None


def clear_autopilot_state():
    """Autopilot results belong to one dataset - drop them when the data is swapped or cleared.
    (The AI key is deliberately kept: it's set up independently of the data.)"""
    for key in ["ap_cache", "ap_ai", "ap_report", "ap_bench", "ap_target", "recommended_model"]:
        st.session_state.pop(key, None)


def load_dataset(df: pd.DataFrame, name: str, source_id: tuple):
    st.session_state.engine = DataCleanerEngine(df, file_name=name)
    st.session_state.loaded_source = source_id
    clear_autopilot_state()


# ==========================================
# 2. SIDEBAR
# ==========================================
with st.sidebar:
    st.html('<div class="pm-brand"><div class="pm-logo">🧹</div><div class="pm-brand-name">PrepML Studio</div></div>'
            '<div class="pm-brand-tag">No-code data cleaning &amp; preprocessing for ML.</div>')

    ui_theme.section("Data")
    source = st.segmented_control("Data source", ["Upload", "URL", "Demo"], default="Upload",
                                  label_visibility="collapsed", key="data_source") or "Upload"

    if source == "Upload":
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"], label_visibility="collapsed")
        # Load whenever there's a new file selected (different from what's already loaded),
        # rather than only when no engine exists yet - so swapping files just works.
        if uploaded_file is not None and st.session_state.loaded_source != ("file", uploaded_file.name, uploaded_file.size):
            try:
                load_dataset(pd.read_csv(uploaded_file), uploaded_file.name, ("file", uploaded_file.name, uploaded_file.size))
                st.toast("File loaded!", icon="✅")
            except Exception as e:
                st.error(f"Error loading file: {e}")

    elif source == "URL":
        csv_url = st.text_input("Public CSV URL", placeholder="https://example.com/data.csv", label_visibility="collapsed")
        # We use a button so it doesn't try to download on every single keystroke
        if st.button("Fetch data", type="primary", width="stretch", disabled=not csv_url):
            try:
                extracted_name = csv_url.split("/")[-1] if "/" in csv_url else "url_data.csv"
                load_dataset(pd.read_csv(csv_url), extracted_name, ("url", csv_url))
                st.toast("Data loaded from URL!", icon="✅")
            except Exception as e:
                st.error(f"Failed to load URL. Make sure it points directly to a raw CSV file. Error: {e}")

    else:
        st.caption("A messy customer-churn table with every common data problem - generated locally.")
        if st.button("Load demo dataset", type="primary", width="stretch"):
            load_dataset(make_demo_dataset(), DEMO_FILE_NAME, ("demo",))
            st.toast("Demo dataset loaded!", icon="🧪")

    if st.session_state.engine is not None:
        c1, c2 = st.columns(2)
        if c1.button("↺ Reset", width="stretch", help="Undo every change since the data was loaded"):
            st.session_state.engine.reset_data()
            clear_autopilot_state()
            st.rerun()
        if c2.button("🗑️ Clear", width="stretch", help="Unload this dataset"):
            st.session_state.engine = None
            st.session_state.loaded_source = None
            clear_autopilot_state()
            st.rerun()

    ui_theme.section("AI")
    ui_ai_settings.render_sidebar()

# ==========================================
# 3. LANDING PAGE (no data yet)
# ==========================================
if st.session_state.engine is None:
    ui_landing.render(load_dataset)
    st.stop()

# ==========================================
# 4. DASHBOARD TABS
# ==========================================
engine: DataCleanerEngine = st.session_state.engine
df = engine.clean_df

missing_pct = df.isna().mean().mean() * 100 if df.size else 0.0
n_numeric = len(engine.get_numerical_columns())
st.html(
    f'<div class="pm-dataset"><span class="pm-file">📄 {html.escape(engine.file_name)}</span>'
    f'<span class="pm-chip">{df.shape[0]:,} rows</span><span class="pm-chip">{df.shape[1]} columns</span>'
    f'<span class="pm-chip">{missing_pct:.1f}% missing</span>'
    f'<span class="pm-chip">{n_numeric} numeric · {df.shape[1] - n_numeric} other</span></div>'
)

tab_auto, tab_profile, tab_prune, tab_clean, tab_scale, tab_target, tab_ml, tab_export = st.tabs([
    "🤖 Autopilot", "🩺 Data Health", "✂️ Smart Pruner", "🧽 Cleaning Studio", "📏 Scaling Studio",
    "🎯 Target Dependency", "🚀 ML Quickstart", "🧾 Export Code"
])

# ==========================================
# 5. RENDER UI COMPONENTS
# ==========================================
# Autopilot: profile -> plan -> clean -> benchmark, in one place
ui_autopilot.render(engine, tab_auto)

# Pass the relevant tabs to the Cleaning UI file
ui_cleaning.render(engine, tab_profile, tab_prune, tab_clean, tab_scale)

# Pass the relevant tabs to the Analysis UI file
ui_analysis.render(engine, tab_target, tab_ml, tab_export)
