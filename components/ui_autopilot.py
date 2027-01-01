import pandas as pd
import streamlit as st

from engine.advisor import build_plan
from engine.autopilot import describe, run_plan, standardized_name
from engine.model_benchmark import benchmark_models
from engine.profiler import guess_target
from engine import llm_advisor
from components import ui_ai_settings

NO_TARGET = "(none - just clean the data)"
CONFIDENCE_BADGE = {"high": "🟢 High", "medium": "🟡 Medium", "low": "⚪ Low"}


def _plan_key(engine, target):
    """Changes whenever the data changes (every engine action is logged), so the plan auto-refreshes."""
    return (id(engine), len(engine.audit_log), engine.clean_df.shape, tuple(map(str, engine.clean_df.columns)), str(target))


def _get_plan(engine, target):
    key = _plan_key(engine, target)
    cache = st.session_state.get("ap_cache")
    if not cache or cache["key"] != key:
        with st.spinner("Profiling columns and rehearsing the plan..."):
            cache = {"key": key, "result": build_plan(engine.clean_df, target)}
        st.session_state.ap_cache = cache
    return key, cache["result"]


def _plan_table(plan):
    table = pd.DataFrame([{
        "Apply": r.enabled,
        "Step": describe(r),
        "Columns": ", ".join(map(str, r.columns)) or "(all)",
        "Why": r.reason,
        "Confidence": CONFIDENCE_BADGE.get(r.confidence, r.confidence),
        "Source": "✨ AI" if r.source == "ai" else "Rules",
        "AI note": r.note,
    } for r in plan])
    # Source / AI note only mean something once an AI review is merged in
    if (table["Source"] == "Rules").all() and not table["AI note"].any():
        table = table.drop(columns=["Source", "AI note"])
    return table


def _run_benchmark(engine, target):
    is_clf = engine.detect_target_type(target)["type"] == "Categorical"
    with st.spinner("Cross-validating baseline models..."):
        bench = benchmark_models(engine.clean_df, target, is_clf)
    st.session_state.ap_bench = bench
    st.session_state.recommended_model = bench["quickstart_model"]


def _step(n, title, subtitle=""):
    sub = f"<span>{subtitle}</span>" if subtitle else ""
    st.html(f'<div class="pm-step" style="margin:.2rem 0 .6rem"><div class="pm-num">{n}</div>'
            f'<div><b style="font-size:1.08rem">{title}</b>{sub}</div></div>')


def _render_ai_review(engine, target, plan_key, result):
    settings = ui_ai_settings.get_settings()
    provider, short = settings["provider"], settings["provider"].split(" (")[0]
    with st.container(border=True):
        _step("✨", "AI second opinion", "Optional - an LLM reviews the plan with domain sense "
              "(e.g. 'age = 0 is really missing', 'zip code is a category, don't scale it').")
        if not settings["api_key"]:
            st.info("Add your API key in the sidebar under **✨ AI Assistant** to unlock this. "
                    "Gemini and Groq have free tiers. The rule-based plan below works fully offline without it.", icon="🔑")
        else:
            st.caption(f"Using **{provider}** · `{settings['model']}`. The AI can only switch steps on/off or add steps from "
                       "the same safe action list - every suggestion is validated before it can run.")
            if st.button(f"✨ Ask {short} to review this plan", type="primary"):
                try:
                    with st.spinner(f"{short} is reviewing the plan..."):
                        review = llm_advisor.review_plan(engine.clean_df, target, result["plan"], result["insights"],
                                                         provider=provider, api_key=settings["api_key"],
                                                         model=settings["model"], share_samples=settings["share_samples"])
                    valid_cols = set(engine.clean_df.columns) | set(result["preview"].columns)
                    merged = llm_advisor.merge_review(result["plan"], review, valid_cols)
                    st.session_state.ap_ai = {"key": plan_key, "review": review, **merged}
                except llm_advisor.LLMAdvisorError as e:
                    st.error(f"{e} Continuing with the offline plan.")

        ai = st.session_state.get("ap_ai")
        if ai and ai["key"] == plan_key:
            review = ai["review"]
            changed = sum(r.source == "ai" for r in ai["plan"]) + sum(1 for d in review.get("decisions", []) if d.get("comment"))
            st.success(f"**{review.get('provider', '')}** ({review.get('model', '')}): {review.get('summary', '')}")
            st.caption(f"{changed} change(s)/comment(s) merged into the plan below - look for ✨ AI and the *AI note* column.")
            c1, c2 = st.columns(2)
            with c1:
                if review.get("insights"):
                    st.markdown("**Domain insights**\n" + "\n".join(f"- {i}" for i in review["insights"]))
                if review.get("recommended_model"):
                    st.markdown(f"**Model suggestion:** {review['recommended_model']}")
            with c2:
                if review.get("feature_ideas"):
                    st.markdown("**Feature engineering ideas**\n" + "\n".join(f"- {i}" for i in review["feature_ideas"]))
            b1, b2 = st.columns([1, 3])
            if ai["rejected"]:
                with b2.popover(f"{len(ai['rejected'])} AI suggestion(s) rejected by validation"):
                    for add, why in ai["rejected"]:
                        st.write(f"`{add.get('action')}` {add.get('columns')}: {why}")
            if b1.button("Discard AI review"):
                st.session_state.pop("ap_ai", None)
                st.rerun()


def render(engine, tab_autopilot):
    with tab_autopilot:
        st.caption("Profiles every column, builds an explained cleaning plan, runs it, and benchmarks models - fully offline. "
                   "Every step lands in **Export Code**; use **↺ Reset** in the sidebar to undo.")

        # --- 1. Target + diagnosis ---
        with st.container(border=True):
            _step(1, "Diagnosis", "Pick what you want to predict - everything else adapts to it.")
            cols = engine.get_all_columns()
            options = [NO_TARGET] + cols
            remembered = st.session_state.get("ap_target")
            default = remembered if remembered in cols else guess_target(engine.clean_df)
            c_target, c_metrics = st.columns([1, 2], gap="large")
            with c_target:
                choice = st.selectbox("Target column (auto-detected)", options,
                                      index=options.index(default) if default in options else 0)
            target = None if choice == NO_TARGET else choice
            st.session_state.ap_target = target

            plan_key, result = _get_plan(engine, target)
            ai = st.session_state.get("ap_ai")
            plan = ai["plan"] if ai and ai["key"] == plan_key else result["plan"]

            before, after = result["before"]["score"], result["after"]["score"]
            with c_metrics:
                m1, m2, m3 = st.columns(3)
                m1.metric("ML-Readiness now", f"{before}/100")
                m2.metric("After this plan", f"{after}/100", delta=after - before if plan else None)
                m3.metric("Steps switched on", f"{sum(r.enabled for r in plan)} of {len(plan)}")

            for insight in result["insights"]:
                st.markdown(f"- {insight}")
            if result["before"]["penalties"]:
                with st.expander("What's lowering the score?"):
                    st.dataframe(pd.DataFrame(result["before"]["penalties"].items(), columns=["Issue", "Points lost"]),
                                 hide_index=True, width="stretch")

        _render_ai_review(engine, target, plan_key, result)

        # --- 2. Plan ---
        with st.container(border=True):
            _step(2, "Review the cleaning plan", "Runs top to bottom in a safe order: types → pruning → skew → outliers "
                  "→ missing values → encoding → scaling. Untick anything you disagree with.")
            if not plan:
                st.success("✅ Nothing left to fix - this data is ready for modelling.")
            else:
                table = _plan_table(plan)
                edited = st.data_editor(
                    table, hide_index=True, width="stretch",
                    disabled=[c for c in table.columns if c != "Apply"],
                    column_config={"Apply": st.column_config.CheckboxColumn(width="small"),
                                   "Why": st.column_config.TextColumn(width="large")},
                    key=f"ap_editor_{abs(hash(plan_key))}_{'ai' if plan is not result['plan'] else 'rules'}",
                )
                for rec, apply in zip(plan, edited["Apply"]):
                    rec.enabled = bool(apply)
                st.caption("⚪ Low-confidence steps (possible leakage, redundant features...) are off by default - "
                           "read their reason and opt in if it applies.")
                with st.expander("👀 Preview the data after this plan"):
                    st.dataframe(result["preview"].head(15), width="stretch")

            # --- 3. Run ---
            c1, c2 = st.columns([1, 1], vertical_alignment="center")
            with c1:
                do_bench = st.toggle("Benchmark models afterwards", value=target is not None, disabled=target is None)
            with c2:
                run = st.button("🚀 Run Autopilot", type="primary", width="stretch",
                                disabled=not any(r.enabled for r in plan) and not do_bench)

        if run:
            report = run_plan(engine, plan) if plan else []
            st.session_state.ap_report = report
            st.session_state.pop("ap_ai", None)
            new_target = target
            if target is not None and target not in engine.clean_df.columns:
                new_target = standardized_name(target)  # names were standardised
            st.session_state.ap_target = new_target if new_target in engine.clean_df.columns else None
            if do_bench and st.session_state.ap_target:
                try:
                    _run_benchmark(engine, st.session_state.ap_target)
                except ValueError as e:
                    st.session_state.ap_bench = {"error": str(e)}
            st.rerun()

        # --- 4. Results ---
        report = st.session_state.get("ap_report")
        bench = st.session_state.get("ap_bench")
        if report or bench or target is not None:
            with st.container(border=True):
                _step(3, "Results", "What ran, and which model to start with.")
                if report:
                    applied = sum(r["Status"].startswith("✅") for r in report)
                    st.markdown(f"**Last run:** {applied}/{len(report)} steps applied")
                    st.dataframe(pd.DataFrame(report), hide_index=True, width="stretch")

                if target is not None and not run:
                    if st.button("📊 Benchmark models on current data"):
                        try:
                            _run_benchmark(engine, target)
                        except ValueError as e:
                            st.session_state.ap_bench = {"error": str(e)}
                        bench = st.session_state.get("ap_bench")

                if bench:
                    st.markdown("**Model leaderboard** · 3-fold cross-validation")
                    if "error" in bench:
                        st.warning(f"Benchmark skipped: {bench['error']}")
                    else:
                        for note in bench["notes"]:
                            st.caption(note)
                        st.dataframe(bench["leaderboard"], hide_index=True, width="stretch")
                        tip = "" if bench["quickstart_model"] == bench["best"] else f" (→ **{bench['quickstart_model']}** in ML Quickstart, a faster boosted-tree library)"
                        st.success(f"🏆 Recommended model: **{bench['best']}**{tip} - scored by {bench['metric']} on {bench['n_rows']:,} rows. "
                                   "It's preselected in the ML Quickstart tab.")
