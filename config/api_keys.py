
from __future__ import annotations

import os
import re

from config.provider_config import PROVIDERS

# ---- Option B: paste keys here (leave "" to use the .env file instead) ------------------------------------
MANUAL_KEYS: dict[str, str] = {    
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY"),
    GCP_API_KEY = os.getenv("GCP_API_KEY"),
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
}


# ----------------------------------------------------------------------------------------------------------


def _clean(raw: str | None) -> str | None:
    key = (raw or "").strip().strip("\"'")
    return key if len(key) >= 8 and not re.search(r"\s", key) else None


def get_api_key(provider_id: str) -> tuple[str | None, str | None]:
    """Return ``(key, where_it_came_from)``; ``(None, None)`` when no key is configured."""
    key = _clean(MANUAL_KEYS.get(provider_id))
    if key:
        return key, "config/api_keys.py"
    env_var = PROVIDERS[provider_id].env_var
    key = _clean(os.environ.get(env_var))
    if key:
        return key, ".env / environment"
    try:
        import streamlit as st

        key = _clean(str(st.secrets.get(env_var, "") or ""))
        if key:
            return key, ".streamlit/secrets.toml"
    except Exception:  # no secrets file configured
        pass
    return None, None
