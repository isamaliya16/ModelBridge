"""Prompt library and favourite models."""
from __future__ import annotations

import streamlit as st

from components.state import get_ctx
from config.provider_config import PROVIDERS


def _save() -> None:
    ss = st.session_state
    title, body = ss.get("lib_title", "").strip(), ss.get("lib_body", "").strip()
    if not title or not body:
        st.toast("Give the prompt a title and some text", icon="⚠️")
        return
    get_ctx().library.add_prompt(title, body)
    ss.lib_title = ss.lib_body = ""
    st.toast("Prompt saved", icon="📚")


def _use(content: str) -> None:
    ss = st.session_state
    ss.draft = ss.w_prompt = content
    ss.nav = "Playground"


def render_library(sel=None) -> None:
    ctx = get_ctx()
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("##### Saved prompts")
        prompts = ctx.library.prompts()
        if not prompts:
            st.info("Nothing saved yet. Add a reusable prompt on the right.")
        for p in prompts:
            with st.container(border=True):
                st.markdown(f"**{p['title']}**")
                st.caption(p["content"][:200] + ("…" if len(p["content"]) > 200 else ""))
                c1, c2, _ = st.columns([1, 1, 4])
                c1.button("Use", key=f"use_{p['id']}", on_click=_use, args=(p["content"],))
                c2.button("Delete", key=f"delp_{p['id']}", on_click=ctx.library.delete_prompt, args=(p["id"],))
    with right:
        st.markdown("##### Add a prompt")
        st.text_input("Title", key="lib_title")
        st.text_area("Prompt text", key="lib_body", height=160)
        st.button("Save prompt", type="primary", on_click=_save)
        st.markdown("##### Favorite models")
        favs = sorted(ctx.library.favorites())
        if not favs:
            st.caption("Star a model in the Playground to pin it to the top of its list.")
        for pid, mid in favs:
            f1, f2 = st.columns([4, 1], vertical_alignment="center")
            f1.markdown(f"{PROVIDERS.get(pid).label if pid in PROVIDERS else pid} · `{mid}`")
            f2.button("", icon=":material/close:", key=f"unfav_{pid}_{mid}", help="Remove",
                      on_click=ctx.library.toggle_favorite, args=(pid, mid))
