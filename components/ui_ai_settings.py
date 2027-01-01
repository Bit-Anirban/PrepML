"""
Sidebar "AI Assistant" panel: pick a provider and paste your own API key.

The key lives only in this browser session's memory (Streamlit session state);
it's never written to disk, logs or exported code, and Forget / closing the tab drops it.
"""
import streamlit as st

from engine import llm_advisor

KEY = "ap_api_key"


def _forget_key():
    """Widget callback: drop the key (and its verification status) from session memory."""
    st.session_state.pop(KEY, None)
    st.session_state.pop("ai_key_status", None)


def _key_changed():
    st.session_state.pop("ai_key_status", None)


def _verify():
    provider, key = st.session_state.get("ap_provider"), st.session_state.get(KEY, "")
    try:
        st.session_state.ai_key_status = {"ok": True, "msg": llm_advisor.verify_key(provider, key)}
    except llm_advisor.LLMAdvisorError as e:
        st.session_state.ai_key_status = {"ok": False, "msg": str(e)}


def get_settings() -> dict:
    """Current AI settings for other components. `api_key` is '' when none is set."""
    provider = st.session_state.get("ap_provider", next(iter(llm_advisor.PROVIDERS)))
    cfg = llm_advisor.PROVIDERS[provider]
    return {
        "provider": provider,
        "api_key": (st.session_state.get(KEY) or "").strip(),
        "model": (st.session_state.get(f"ap_model_{provider}") or cfg["model"]).strip(),
        "share_samples": bool(st.session_state.get("ap_share", False)),
    }


def _status_html(state: str, text: str) -> str:
    return f'<div class="pm-status"><span class="pm-dot {state}"></span>{text}</div>'


def render_sidebar():
    with st.container(border=True):
        st.markdown("**✨ AI Assistant** · optional")
        settings = get_settings()
        status = st.session_state.get("ai_key_status")
        if not settings["api_key"]:
            st.html(_status_html("off", "Offline mode - rules only"))
        elif status and status["ok"]:
            st.html(_status_html("on", f"Connected · {settings['provider']}"))
        else:
            st.html(_status_html("ready", "Key added (not verified yet)"))

        provider = st.selectbox(
            "Provider", list(llm_advisor.PROVIDERS), key="ap_provider",
            format_func=lambda n: f"{n} · free tier" if llm_advisor.PROVIDERS[n]["free_tier"] else n,
            on_change=_forget_key,  # a key for one provider is useless for another
        )
        cfg = llm_advisor.PROVIDERS[provider]

        api_key = st.text_input("API key", type="password", key=KEY, placeholder=f"Paste key ({cfg['key_hint']})",
                                autocomplete="off", on_change=_key_changed,
                                help="Used only for requests you trigger. Never saved anywhere.")
        st.caption(f"No key? [Get a {'free ' if cfg['free_tier'] else ''}{provider.split(' (')[0]} key ↗]({cfg['key_url']})")

        if not llm_advisor.is_available(provider):
            pkg = llm_advisor.required_package(provider)
            st.warning(f"Install the `{pkg}` package to use {provider}: `pip install {pkg}`")

        c1, c2 = st.columns(2)
        c1.button("Verify", on_click=_verify, width="stretch", disabled=not api_key.strip(), type="primary")
        c2.button("Forget", on_click=_forget_key, width="stretch", disabled=not api_key)

        if status:
            (st.success if status["ok"] else st.error)(status["msg"], icon="✅" if status["ok"] else "⚠️")

        with st.expander("Advanced & privacy"):
            st.text_input("Model", value=cfg["model"], key=f"ap_model_{provider}",
                          help="Change this if the provider renames or retires the default model.")
            st.checkbox("Share 5 sample values per column", value=False, key="ap_share",
                        help="Off: only column names and statistics are sent - never your rows.")
            st.caption(f"🔒 Your key is sent only to the official {provider} API over HTTPS. PrepML has no "
                       "database or backend of its own and never writes the key to disk, logs or exported "
                       "code - it lives in this browser session's memory and is gone when you close the tab "
                       "or click *Forget*.")
