"""Page chrome: CSS injection and the title bar."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from config.provider_config import PROVIDERS

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def inject_styles() -> None:
    css = "".join((ASSETS / f).read_text(encoding="utf-8") for f in ("styles.css", "animations.css"))
    if st.session_state.get("focus_mode"):  # full-width chat: hide the left panel and title bar
        css += '[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],.app-title{display:none!important}'
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_header() -> None:
    connected = st.session_state.get("connected", {})
    pills = "".join(f'<span class="pill {"ok" if connected.get(pid) else ""}"><i></i>{spec.label}</span>'
                    for pid, spec in PROVIDERS.items())
    st.markdown(f'<div class="app-title"><div><h1>Multi-LLM Playground</h1>'
                f'<p>Explore, Compare and Interact with AI Models</p></div><div class="pills">{pills}</div></div>',
                unsafe_allow_html=True)


def warn_if_dark_theme() -> None:
    """If the app was launched without its config (dark OS theme), say how to fix it instead of looking broken."""
    try:
        if st.context.theme.type == "dark":
            st.warning("The app is showing in dark mode, but it is designed for the light theme. Start it with "
                       "`python run.py` (or run `streamlit run app.py` from inside the project folder), "
                       "or choose Light under ⋮ → Settings → Theme.")
    except Exception:  # older Streamlit versions have no st.context.theme
        pass
