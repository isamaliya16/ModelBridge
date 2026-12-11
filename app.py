"""Multi-LLM Playground: entry point. Run with `python run.py` or `streamlit run app.py` from this folder."""
import streamlit as st

st.set_page_config(page_title="Multi-LLM Playground", page_icon="🔷", layout="wide", initial_sidebar_state="expanded")

from components.connections import auto_connect_once  # noqa: E402
from components.header import inject_styles, render_header, warn_if_dark_theme  # noqa: E402
from components.pages import render_page  # noqa: E402
from components.setup_guide import render_setup_guide  # noqa: E402
from components.sidebar import render_sidebar  # noqa: E402
from components.state import get_ctx, init_state  # noqa: E402
from utils.security import install_log_redaction  # noqa: E402


def main() -> None:
    install_log_redaction()
    get_ctx()
    init_state()
    auto_connect_once()
    inject_styles()
    page, sel = render_sidebar()   # left panel: tools, model selection, settings
    render_header()
    warn_if_dark_theme()
    # Pages that need a model show a setup guide until at least one provider has a working key.
    if page.selector and not any(st.session_state.connected.values()):
        render_setup_guide()
    else:
        render_page(page, sel)     # main area: request / response


main()
