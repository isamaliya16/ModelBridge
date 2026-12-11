"""The Playground page: chat history, prompt box, streaming generation."""
from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from components.settings_panel import current_params
from components.state import Selection, flash, get_ctx, show_flashes
from config.provider_config import PROMPT_TEMPLATES, PROVIDERS
from services.chat_service import ChatRun, ChatService
from utils.helpers import (conversation_to_json, conversation_to_markdown, extension_for, extract_code_blocks, fmt_ms,
                           title_from_prompt)

LOADER = '<div class="typing" role="status" aria-label="Generating response"><span></span><span></span><span></span></div>'


def copy_button(text: str) -> None:
    """Clipboard button styled to match Streamlit's own buttons (runs in a small iframe)."""
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(f"""<style>html,body{{margin:0;font-family:"Source Sans","Source Sans Pro",system-ui,sans-serif}}
button{{width:100%;height:40px;font:600 15px "Source Sans","Source Sans Pro",system-ui,sans-serif;color:#263445;background:#fff;
border:1px solid rgba(49,51,63,.2);border-radius:8px;cursor:pointer;transition:border-color .2s,color .2s}}
button:hover{{border-color:#7AAACE}}</style><button id="b" type="button">Copy</button><script>
const t={payload},b=document.getElementById('b');b.onclick=async()=>{{let ok=false;
try{{await navigator.clipboard.writeText(t);ok=true}}catch(e){{const a=document.createElement('textarea');a.value=t;
document.body.appendChild(a);a.select();try{{ok=document.execCommand('copy')}}catch(e){{}}a.remove()}}
b.textContent=ok?'Copied ✓':'Copy failed';setTimeout(()=>b.textContent='Copy',1600)}};</script>""", height=42)


# ---- callbacks (run before the script body on the next rerun) -----------------------------------------------
def _set_draft() -> None:
    st.session_state.draft = st.session_state.get("w_prompt", "")


def _on_send() -> None:
    ss = st.session_state
    ss.pending = {"type": "send", "text": ss.get("w_prompt", "").strip()}


def _on_regenerate() -> None:
    ss = st.session_state
    if ss.conversation_id:
        get_ctx().conversations.delete_last_assistant_message(ss.conversation_id)
        ss.pending = {"type": "regen"}


def _clear_prompt() -> None:
    st.session_state.draft = ""
    st.session_state.w_prompt = ""


def _apply_template() -> None:
    ss = st.session_state
    choice = ss.get("w_template")
    if choice:
        lib = {f"Library · {p['title']}": p["content"] for p in get_ctx().library.prompts()}
        text = PROMPT_TEMPLATES.get(choice) or lib.get(choice, "")
        ss.draft = ss.w_prompt = text
        ss.w_template = None


def _new_chat() -> None:
    st.session_state.conversation_id = None


def _clear_conversation() -> None:
    cid = st.session_state.conversation_id
    if cid:
        get_ctx().conversations.clear_messages(cid)
        st.toast("Conversation cleared", icon="🧹")


# ---- rendering ---------------------------------------------------------------------------------------
def _meta_line(r: dict) -> str:
    bits = [f"{PROVIDERS.get(r['provider'], None).label if r.get('provider') in PROVIDERS else r.get('provider') or ''}",
            r.get("model") or "", fmt_ms(r.get("latency_ms"))]
    if r.get("total_tokens") is not None:
        label = "provider-reported" if r.get("usage_source") == "provider" else "estimated"
        bits.append(f"{r['prompt_tokens']} in / {r['completion_tokens']} out tokens ({label})")
    if (r.get("finish_reason") or "").lower() in {"length", "max_tokens"}:
        bits.append("stopped at the output-token limit")
    return " · ".join(b for b in bits if b)


def _render_message(r: dict, is_last: bool) -> None:
    with st.chat_message(r["role"]):
        st.markdown(r["content"])
        if r["role"] != "assistant":
            return
        st.caption(_meta_line(r))
        cols = st.columns([1, 1.4, 1.6, 2.6], vertical_alignment="center")
        with cols[0]:
            copy_button(r["content"])
        with cols[1].popover("Download", icon=":material/download:", use_container_width=True):
            st.download_button("Markdown (.md)", r["content"], f"response_{r['id']}.md", "text/markdown",
                               key=f"dlm_{r['id']}", use_container_width=True)
            st.download_button("Text (.txt)", r["content"], f"response_{r['id']}.txt", "text/plain",
                               key=f"dlt_{r['id']}", use_container_width=True)
            for i, (lang, code) in enumerate(extract_code_blocks(r["content"]), 1):
                ext = extension_for(lang)
                st.download_button(f"Code snippet {i} (.{ext})", code, f"snippet_{r['id']}_{i}.{ext}",
                                   key=f"code_{r['id']}_{i}", use_container_width=True)
        if is_last:
            cols[2].button("Regenerate", key=f"regen_{r['id']}", icon=":material/refresh:", on_click=_on_regenerate,
                           use_container_width=True)


def _generate(ctx, chat_area, provider, model, params, conv_id: int, send_text: str | None) -> None:
    ss = st.session_state
    rows = ctx.conversations.messages(conv_id)
    messages = ChatService.build_messages(rows)
    prompt_text = (params.system_prompt + "\n" if params.system_prompt else "") + "\n".join(m.content for m in messages)
    run = ChatRun()
    with chat_area:
        if send_text:
            with st.chat_message("user"):
                st.markdown(send_text)
        with st.chat_message("assistant"):
            status, body = st.empty(), st.empty()
            body.markdown(LOADER, unsafe_allow_html=True)

            def on_retry(attempt, delay, err):
                status.caption(f"⏳ {err.user_message} Retrying in {delay:.0f}s (attempt {attempt + 1}).")

            acc = ""
            for piece in ctx.chat.iter_chat(provider, model, messages, params, run, on_retry):
                acc += piece
                body.markdown(acc + " ▌")
            status.empty()
            body.markdown(acc) if acc else body.empty()
    ctx.chat.finish(run, provider=provider, model=model, params=params, prompt_text=prompt_text,
                    conversation_id=conv_id)
    if run.error:
        flash("error", f"{PROVIDERS[provider.id].label} · {model.id}: {run.error.user_message}", run.error.detail)
    else:
        ctx.library.touch_recent(provider.id, model.id)
        st.toast(f"Response generated in {fmt_ms(run.latency_ms)}", icon="✅")
    if send_text:
        ss._clear_prompt = True  # applied at the top of the next run (widget state can't change after it is drawn)
    st.rerun()


def render_playground(sel: Selection) -> None:
    ss, ctx = st.session_state, get_ctx()
    provider, model, mlist = sel.provider, sel.model, sel.mlist
    if ss.pop("_clear_prompt", False):
        ss.draft = ss.w_prompt = ""
    show_flashes()
    params = current_params()

    cid = ss.conversation_id
    conv = ctx.conversations.get(cid) if cid else None
    if cid and not conv:
        ss.conversation_id = cid = None
    rows = ctx.conversations.messages(cid) if cid else []

    # --- toolbar ---
    t1, t2, t3, t4, t5 = st.columns([3.2, 1.3, 1.3, 1.2, 1.5], vertical_alignment="center")
    t1.markdown(f"**{conv['title'] if conv else 'New chat'}**")
    if provider and model:
        t1.caption(f"{PROVIDERS[provider.id].label} · {model.id}")
    else:
        t1.caption("Choose a provider and model in the left panel")
    t2.button("New chat", icon=":material/add:", on_click=_new_chat, use_container_width=True)
    with t3.popover("Export", icon=":material/download:", disabled=not rows, use_container_width=True):
        if conv:
            st.download_button("Markdown (.md)", conversation_to_markdown(conv, rows), "conversation.md",
                               "text/markdown", key="exp_md", use_container_width=True)
            st.download_button("JSON (.json)", conversation_to_json(conv, rows), "conversation.json",
                               "application/json", key="exp_json", use_container_width=True)
    with t4.popover("Clear", icon=":material/delete_sweep:", disabled=not rows, use_container_width=True):
        st.write("Delete every message in this conversation?")
        st.button("Yes, clear it", on_click=_clear_conversation, type="primary")
    t5.toggle("Focus mode", key="focus_mode", help="Hide the left panel and title to focus on the chat")

    # --- conversation ---
    chat_area = st.container()
    with chat_area:
        if not rows:
            st.markdown("<div class='empty-note'>Write a prompt below. The response streams in here as it is generated.</div>",
                        unsafe_allow_html=True)
        for i, r in enumerate(rows):
            _render_message(r, is_last=i == len(rows) - 1)
        if rows and rows[-1]["role"] == "user":
            st.warning("The last prompt has no saved response (the request failed or was interrupted).")
            st.button("Retry", icon=":material/refresh:", on_click=lambda: ss.__setitem__("pending", {"type": "regen"}))

    # --- prompt ---
    st.text_area("Prompt", value=ss.draft, key="w_prompt", height=130, on_change=_set_draft,
                 placeholder="Ask a question or give an instruction. Press Ctrl+Enter or the button to send.",
                 label_visibility="collapsed")
    b1, b2, b3 = st.columns([1.6, 1.3, 2.4], vertical_alignment="center")
    b1.button("Generate", type="primary", icon=":material/send:", on_click=_on_send, use_container_width=True)
    b2.button("Clear prompt", on_click=_clear_prompt, use_container_width=True)
    templates = list(PROMPT_TEMPLATES) + [f"Library · {p['title']}" for p in ctx.library.prompts()]
    b3.selectbox("Template", templates, index=None, placeholder="Insert a template", key="w_template",
                 on_change=_apply_template, label_visibility="collapsed")

    pending = ss.pop("pending", None)
    if not pending:
        return
    text = pending.get("text") if pending["type"] == "send" else None
    err = ChatService.validate_request(provider, model, mlist, text)
    if err:
        st.error(err.user_message)
        return
    if pending["type"] == "send":
        if not ss.conversation_id:
            ss.conversation_id = ctx.conversations.create(title_from_prompt(text))
        ctx.conversations.add_message(ss.conversation_id, "user", text)
    elif not ss.conversation_id:
        return
    _generate(ctx, chat_area, provider, model, params, ss.conversation_id, text)
