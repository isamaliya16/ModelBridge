"""Conversation history: open, rename, delete and export."""
from __future__ import annotations

import streamlit as st

from components.state import get_ctx
from utils.helpers import conversation_to_json, conversation_to_markdown, fmt_ts


def _open(cid: int) -> None:
    st.session_state.conversation_id = cid
    st.session_state.nav = "Playground"


def _new() -> None:
    st.session_state.conversation_id = None
    st.session_state.nav = "Playground"


def _rename(cid: int) -> None:
    get_ctx().conversations.rename(cid, st.session_state.get(f"ren_{cid}", ""))
    st.toast("Conversation renamed", icon="✏️")


def _delete(cid: int) -> None:
    ss = st.session_state
    get_ctx().conversations.delete(cid)
    if ss.conversation_id == cid:
        ss.conversation_id = None
    st.toast("Conversation deleted", icon="🗑️")


def render_conversations(sel=None) -> None:
    ctx, ss = get_ctx(), st.session_state
    st.button("New chat", icon=":material/add:", type="primary", on_click=_new)
    convs = ctx.conversations.list()
    if not convs:
        st.info("No saved conversations yet. Send a prompt in the Playground and it will appear here.")
        return
    for c in convs:
        active = c["id"] == ss.conversation_id
        with st.container(border=True):
            h1, h2 = st.columns([3, 5], vertical_alignment="center")
            h1.markdown(f"**{c['title']}**" + ("  ·  _current_" if active else ""))
            h1.caption(f"{c['message_count']} messages · updated {fmt_ts(c['updated_at'])}")
            with h2:
                b = st.columns(4)
                b[0].button("Open", icon=":material/open_in_new:", key=f"open_{c['id']}",
                            on_click=_open, args=(c["id"],), use_container_width=True)
                with b[1].popover("Rename", icon=":material/edit:", use_container_width=True):
                    st.text_input("Title", value=c["title"], key=f"ren_{c['id']}")
                    st.button("Save", key=f"rens_{c['id']}", on_click=_rename, args=(c["id"],))
                with b[2].popover("Export", icon=":material/download:", use_container_width=True):
                    msgs = ctx.conversations.messages(c["id"])
                    st.download_button("Markdown", conversation_to_markdown(c, msgs), f"conversation_{c['id']}.md",
                                       "text/markdown", key=f"xm_{c['id']}")
                    st.download_button("JSON", conversation_to_json(c, msgs), f"conversation_{c['id']}.json",
                                       "application/json", key=f"xj_{c['id']}")
                with b[3].popover("Delete", icon=":material/delete:", use_container_width=True):
                    st.write("Delete this conversation permanently?")
                    st.button("Delete", key=f"del_{c['id']}", type="primary", on_click=_delete, args=(c["id"],))
