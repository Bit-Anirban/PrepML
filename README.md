# PrepML

PrepML is a Streamlit-based data cleaning and analysis workspace designed to help users inspect, clean, scale, and prepare tabular datasets for machine learning. It combines data diagnostics, interactive cleaning tools, feature scaling guidance, target dependency analysis, and exportable code generation.

## Key Features

- **🤖 Autopilot** - one click profiles the data, builds an explained cleaning plan, runs it, and benchmarks models (fully offline)
- Optional **AI Review** - Gemini, Groq, Claude or OpenAI double-checks the plan with domain knowledge (online, opt-in, bring your own key - never stored)
- Interactive CSV upload or URL loading
- Dataset profiling with missing values, duplicates, data types, and column diagnostics
- Smart pruning recommendations for columns with high missingness
- Data cleaning tools for missing value handling, duplicate removal, column normalization, and string-to-numeric conversion
- Scaling recommendations and in-place scaling support using scikit-learn transformers
- Automatic target type detection and adaptive target dependency analysis
- ML quickstart code generation for classification and regression tasks
- Exportable audit log / generated code from the cleaning session

## Autopilot: How the Smart Pipeline Works

Autopilot (the first tab) turns the manual tools into an automatic, explainable pipeline:

1. **Semantic profiling** (`engine/profiler.py`) - goes beyond dtypes to detect what each column *is*: IDs and row counters, numbers stored as text (`"$1,200"`, `"45%"`), yes/no strings, date strings, placeholder values (`"?"`, `"N/A"`), free text, high-cardinality categories, skew (robust to a few wild values) and outliers.
2. **Target auto-detection** - guesses the prediction column from common names (`target`, `label`, `price`, `churn`, ...), falling back to the last column.
3. **Rule-based plan** (`engine/advisor.py`) - proposes ordered steps, each with a reason and a confidence level. The plan is *rehearsed* stage by stage on a scratch copy, so each decision sees the data as it will really be (e.g. a currency column is converted to numeric *before* its fill strategy is chosen). Risky steps (possible target leakage, redundant features, duplicates with no ID column to prove they're repeats) are suggested but **off by default**.
4. **ML-Readiness score** - a 0-100 score with a breakdown, shown before and after the plan.
5. **Safe execution** (`engine/autopilot.py`) - runs only the ticked steps, through the same engine methods as the manual tools, so **Export Code** stays a faithful, re-runnable script. A failing step is reported and skipped; it never aborts the run.
6. **Model leaderboard** (`engine/model_benchmark.py`) - cross-validates baseline models in leak-free scikit-learn pipelines, uses F1 instead of accuracy on imbalanced data, warns on suspiciously perfect scores (likely leakage), prefers the simpler model on a near-tie, and preselects the winner in ML Quickstart.

### Optional: AI Review (online, bring your own key)

`engine/llm_advisor.py` lets an LLM review the offline plan to catch what statistics can't (e.g. *"age = 0 is really missing"*, *"zip code is a category, don't scale it"*, *"refund_issued is recorded after churn - leakage"*).

| Provider | Default model | Free tier | Get a key | Package |
|---|---|---|---|---|
| Gemini (Google) | `gemini-3.8-flash` | ✅ | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `openai` |
| Groq | `openai/gpt-oss-120b` | ✅ | [console.groq.com/keys](https://console.groq.com/keys) | `openai` |
| Claude (Anthropic) | `claude-opus-5-5` | - | [console.anthropic.com](https://console.anthropic.com/settings/keys) | `anthropic` |
| OpenAI | `gpt-6-astra` | - | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) | `openai` |

Gemini and Groq expose OpenAI-compatible APIs, so the `openai` package covers three providers (both SDKs are in `requirements.txt`). The model can be changed under **Advanced & privacy** if a provider renames its models.

**Your API key stays private:**
- **Required, never assumed** - paste a key in the sidebar's **✨ AI Assistant** panel (any time, even before loading data) and click **Verify** for an instant check that costs no tokens. Environment variables and saved credentials are deliberately ignored.
- **Never stored** - PrepML has no database or separate backend. The key is never written to disk, logs, or the exported code; it lives only in memory for your browser session and is gone when you close the tab or click **Forget** (switching provider also drops it).
- **Only goes to the provider you picked** - each provider's official HTTPS endpoint is pinned in code, so a stray `*_BASE_URL` environment variable can't redirect your key elsewhere.
- **Never shown back** - error messages are scrubbed of the key before they're displayed.
- **Your data stays minimal** - only column names and aggregate statistics are sent; sample values are shared only if you opt in.
- **Constrained** - the AI can only toggle steps or add steps from the same closed action list; every suggestion is validated against the real columns before it can run. If anything fails, the app keeps the offline plan.

> Note: Streamlit runs your Python code on whichever machine serves the app. Run locally (`streamlit run app2.py`), that's your own computer. If you deploy PrepML publicly, the key passes through that server's memory for the request (still never saved), so only deploy on hosting you trust.

## Project Structure

- `app2.py`: Streamlit frontend for the data cleaning app
- `engine/profiler.py`: Semantic column profiling, target guessing, ML-readiness score
- `engine/advisor.py`: Offline rule-based cleaning planner (the Autopilot "brain")
- `engine/autopilot.py`: Action vocabulary and safe plan executor
- `engine/model_benchmark.py`: Offline cross-validated model leaderboard
- `engine/llm_advisor.py`: Optional online plan review (Gemini, Groq, Claude, OpenAI) with your own API key
- `components/ui_autopilot.py`: Streamlit UI for the Autopilot tab
- `components/ui_landing.py`: Landing page shown before data is loaded
- `components/ui_ai_settings.py`: Sidebar AI Assistant panel (provider, key, verify, forget)
- `components/ui_theme.py`: Shared styling (works in light and dark mode)
- `engine/sample_data.py`: Built-in offline demo dataset
- `.streamlit/config.toml`: Theme accent, minimal toolbar, usage telemetry off
- `engine/core2.py`: Core data cleaning engine, diagnostics, pruning, and target analysis
- `engine/scaler2.py`: Scaling recommendation and scaling application logic
- `engine/ml_templates.py`: Machine learning template generation and model param specifications
- `components/ui_analysis.py`: Streamlit UI components for analysis and modeling workflows
- `components/ui_cleaning.py`: Streamlit UI components for cleaning and scaling workflows
- `test/test_core.py`: Pytest coverage for engine behavior and audit log generation
- `test/test_autopilot.py`: Pytest coverage for profiling, planning, execution, exported-code reproducibility, benchmarking and the AI layer (SDK mocked, no network)

## Installation

1. Create and activate a Python virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install project dependencies

```bash
pip install -r requirements.txt
```

3. Launch the Streamlit app

```bash
streamlit run app2.py
```

## Usage

1. Open the app in your browser after Streamlit starts.
2. Upload a CSV file or paste a direct CSV URL.
3. Or click **Try the demo dataset** on the landing page to see everything in action (works offline).
4. Open the **🤖 Autopilot** tab, check the detected target, review the plan, and click **Run Autopilot** - or explore the manual tabs.
5. *(Optional)* Paste a free Gemini or Groq key in the sidebar's **✨ AI Assistant** panel for an AI second opinion on the plan.
4. Use cleaning tools to drop columns, fill missing values, convert strings to numeric, and normalize data.
5. Review scaling recommendations and apply scaling where appropriate.
6. Inspect target dependency analysis to identify strong predictors.
7. Export generated code from the session audit log for reuse.

## Testing

Run tests with:

```bash
pytest
```

## Dependencies

The main dependencies are:

- `pandas`
- `numpy`
- `scipy`
- `streamlit`
- `scikit-learn`
- `pytest`
- `openai` and/or `anthropic` *(optional - only for the online AI Review)*

## Notes

- `xgboost` and `lightgbm` are referenced in model generation templates; install them if you plan to use the ML quickstart feature.
- The app currently uses a file-based Streamlit frontend and Python engine modules for core cleaning logic.
- The `requirements.txt` file includes version bounds for compatibility with Python 3.11+ and modern pandas/scikit-learn releases.
