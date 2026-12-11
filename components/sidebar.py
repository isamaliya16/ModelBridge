"""Left panel: tool selection, model selection, generation settings and provider status."""
from __future__ import annotations

import streamlit as st

from components.connections import reload_keys
from components.model_selector import render_multi_picker, render_single_picker
from components.pages import BY_NAME, PAGES, Page
from components.settings_panel import render_settings_panel
from components.state import Selection
from config.provider_config import PROVIDERS


def _provider_status() -> None:
    ss = st.session_state
    with st.expander("Provider status", expanded=not any(ss.connected.values())):
        for pid, spec in PROVIDERS.items():
            info = ss.conn_info.get(pid, {})
            state = info.get("state")
            if state == "ready":
                st.markdown(f"🟢 **{spec.label}** · {info['models']} models")
            elif state == "missing":
                st.markdown(f"⚪ **{spec.label}** · no key (set `{spec.env_var}`)")
            else:
                st.markdown(f"🔴 **{spec.label}** · {info.get('error', 'not connected')}")
        st.button("Reload API keys", on_click=reload_keys, icon=":material/refresh:", use_container_width=True)
        st.caption("Keys are set in `config/api_keys.py` or `.env`, not here.")


def render_sidebar() -> tuple[Page, Selection]:
    sel = Selection()
    with st.sidebar:
        st.markdown('<div class="brand-side">Multi-LLM Playground</div>', unsafe_allow_html=True)
        st.caption("Tools")
        names = [p.name for p in PAGES]
        if st.session_state.get("nav") not in names:
            st.session_state.nav = names[0]
        page = BY_NAME[st.radio("Tools", names, key="nav", label_visibility="collapsed")]
        if page.selector:
            st.divider()
            st.caption("Model")
            if page.selector == "single":
                picked = render_single_picker()
                if picked:
                    sel.provider, sel.model, sel.mlist = picked
            else:
                sel.compare = render_multi_picker()
            render_settings_panel(sel.model if page.selector == "single" else None)
        st.divider()
        _provider_status()
    return page, sel
