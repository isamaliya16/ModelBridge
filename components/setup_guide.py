"""Shown instead of the chat when no provider has a usable key: tells the user exactly what to edit."""
from __future__ import annotations

import streamlit as st

from components.connections import reload_keys
from config.provider_config import PROVIDERS


def render_setup_guide() -> None:
    info = st.session_state.conn_info
    st.subheader("Add an API key to get started")
    st.write("No provider is connected yet. Keys are set in code, not in this app. Choose one option, save, "
             "then click **Reload API keys** below (or restart the app).")
    env_lines = "\n".join(f"{s.env_var}=your-key-here" for s in PROVIDERS.values())
    st.markdown("**Option A (recommended): create a file named `.env` next to `app.py`**")
    st.code(env_lines, language="bash")
    st.markdown("**Option B: paste the key into `config/api_keys.py`**")
    st.code('MANUAL_KEYS = {\n    "openai": "your-openai-key",\n    "gemini": "your-gemini-key",\n    "groq":   "your-groq-key",\n}', language="python")
    st.caption("Use only the providers you need; empty ones are skipped.")
    rejected = [(PROVIDERS[p].label, i["error"]) for p, i in info.items() if i.get("state") == "error"]
    for label, msg in rejected:
        st.error(f"{label}: {msg}")
    st.button("Reload API keys", type="primary", icon=":material/refresh:", on_click=reload_keys)
