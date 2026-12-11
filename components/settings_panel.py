"""Generation settings for the left panel. Only settings the selected model supports are shown."""
from __future__ import annotations

import streamlit as st

from config.provider_config import DEFAULT_PARAMS
from providers.base_provider import GenerationParams, ModelInfo


def current_params() -> GenerationParams:
    return GenerationParams(**st.session_state.params)


def _restore_defaults() -> None:
    ss = st.session_state
    ss.params = dict(DEFAULT_PARAMS)
    for k in [k for k in ss if str(k).startswith("w_p_")]:
        del ss[k]
    st.toast("Settings restored to defaults", icon="↩️")


def _sync(name: str) -> None:
    st.session_state.params[name] = st.session_state[f"w_p_{name}"]


def render_settings_panel(model: ModelInfo | None = None) -> None:
    """``model`` None (Compare page) shows every control; unsupported ones are skipped per model at send time."""
    p = st.session_state.params
    has = (lambda cap: True) if model is None else model.supports
    with st.expander("Generation settings"):
        if has("temperature"):
            st.slider("Temperature", 0.0, 2.0, float(p["temperature"]), 0.05, key="w_p_temperature",
                      on_change=_sync, args=("temperature",), help="Higher values give more varied output.")
        if has("top_p"):
            st.slider("Top-P", 0.0, 1.0, float(p["top_p"]), 0.01, key="w_p_top_p", on_change=_sync,
                      args=("top_p",), help="Nucleus sampling threshold.")
        cap = model.max_output_tokens if model and model.max_output_tokens else 65536
        st.number_input("Max output tokens", 16, cap, min(int(p["max_tokens"]), cap), 64, key="w_p_max_tokens",
                        on_change=_sync, args=("max_tokens",),
                        help="Reasoning models also count their hidden thinking tokens against this limit.")
        if has("frequency_penalty"):
            st.slider("Frequency penalty", -2.0, 2.0, float(p["frequency_penalty"]), 0.1, key="w_p_frequency_penalty",
                      on_change=_sync, args=("frequency_penalty",))
        if has("presence_penalty"):
            st.slider("Presence penalty", -2.0, 2.0, float(p["presence_penalty"]), 0.1, key="w_p_presence_penalty",
                      on_change=_sync, args=("presence_penalty",))
        streaming_ok = model is None or model.supports_streaming
        st.toggle("Stream response", value=bool(p["stream"]) and streaming_ok, key="w_p_stream", on_change=_sync,
                  args=("stream",), disabled=not streaming_ok,
                  help=None if streaming_ok else "This model does not support streaming.")
        st.text_area("System instructions", value=p["system_prompt"], key="w_p_system_prompt", height=90,
                     on_change=_sync, args=("system_prompt",), placeholder="Optional: role, tone or rules for every reply.",
                     help=None if (model is None or model.supports("system_prompt")) else
                     "This model has no system role; the text is added to your first message.")
        if model:
            hidden = [n for n, c in (("temperature", "temperature"), ("top-p", "top_p"),
                                     ("frequency penalty", "frequency_penalty"), ("presence penalty", "presence_penalty"))
                      if not model.supports(c)]
            if hidden:
                st.caption("Not supported by this model, so not sent: " + ", ".join(hidden) + ".")
        st.button("Restore defaults", on_click=_restore_defaults, use_container_width=True)
