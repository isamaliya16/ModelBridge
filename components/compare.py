"""Multi-model comparison: one prompt, many models, concurrent requests with isolated failures."""
from __future__ import annotations

import streamlit as st

from components.chat_interface import LOADER
from components.settings_panel import current_params
from components.state import Selection, get_ctx
from providers.base_provider import ChatMessage
from services.chat_service import ChatService, CompareJob
from utils.helpers import fmt_ms


def _card(slot, item: dict) -> None:
    with slot.container(border=True):
        st.markdown(f"**{item['label']}**")
        if item["status"] == "running":
            st.markdown('<span class="badge run">Running</span>', unsafe_allow_html=True)
            st.markdown(LOADER, unsafe_allow_html=True)
        elif item["status"] == "error":
            st.markdown('<span class="badge err">Failed</span>', unsafe_allow_html=True)
            st.error(item["error"])
            if item.get("detail"):
                with st.expander("Technical details"):
                    st.code(item["detail"], language=None, wrap_lines=True)
        else:
            st.markdown('<span class="badge ok">Done</span>', unsafe_allow_html=True)
            st.markdown(item["text"])
            st.caption(f"{fmt_ms(item['latency_ms'])} · {item['tokens']} · {len(item['text']):,} characters"
                       + (f" · {item['retries']} retr{'y' if item['retries'] == 1 else 'ies'}" if item["retries"] else ""))
            st.download_button("Download .md", item["text"], "comparison_response.md", "text/markdown",
                               key=f"cmpdl_{item['label']}")


def _tokens(usage, source) -> str:
    if not usage or usage.total_tokens is None:
        return "tokens n/a"
    return f"{usage.prompt_tokens} in / {usage.completion_tokens} out tokens ({'provider-reported' if source == 'provider' else 'estimated'})"


def _grid(n: int):
    slots = []
    for start in range(0, n, 2):
        cols = st.columns(min(2, n - start))
        slots += [c.empty() for c in cols]  # placeholders, so each card is replaced in place when its result arrives
    return slots


def render_compare(sel: Selection) -> None:
    ss, ctx = st.session_state, get_ctx()
    chosen = sel.compare
    st.markdown("Send one prompt to several models at once and compare the answers, speed and token usage. "
                "Pick the models in the left panel.")
    st.text_area("Prompt", value=ss.cmp_prompt, key="w_cmp_prompt", height=130,
                 on_change=lambda: ss.__setitem__("cmp_prompt", ss.w_cmp_prompt),
                 placeholder="The same prompt is sent to every selected model.")
    run_it = st.button("Run comparison", type="primary", icon=":material/compare_arrows:",
                       disabled=len(chosen) < 2, help="Select at least two models in the left panel" if len(chosen) < 2 else None)
    if len(chosen) < 2:
        st.caption(f"{len(chosen)} model(s) selected. Choose at least two in the left panel.")
    prompt, params = ss.get("w_cmp_prompt", ""), current_params()
    params.stream = False  # comparisons are collected, not streamed

    if run_it:
        if not prompt.strip():
            st.error("Enter a prompt before running a comparison.")
            return
        jobs = [CompareJob(provider, model, [ChatMessage("user", prompt)], params) for provider, model, _ in chosen]
        items = [{"label": label, "status": "running"} for *_, label in chosen]
        slots = _grid(len(jobs))
        for slot, item in zip(slots, items):
            _card(slot, item)
        for idx, run in ctx.chat.compare(jobs):
            job, item = jobs[idx], items[idx]
            usage, source = ctx.chat.finish(run, provider=job.provider, model=job.model, params=job.params,
                                            prompt_text=(params.system_prompt + "\n" if params.system_prompt else "") + prompt,
                                            mode="compare")
            if run.error:
                item.update(status="error", error=run.error.user_message, detail=run.error.detail,
                            latency_ms=run.latency_ms)
            else:
                item.update(status="done", text=run.text, latency_ms=run.latency_ms, retries=run.retries,
                            tokens=_tokens(usage, source))
            _card(slots[idx], item)
        ss.cmp_results = items
        done = sum(i["status"] == "done" for i in items)
        st.toast(f"Comparison finished · {done}/{len(items)} succeeded", icon="✅" if done == len(items) else "⚠️")
        return

    if ss.cmp_results:
        st.markdown("##### Results")
        slots = _grid(len(ss.cmp_results))
        for slot, item in zip(slots, ss.cmp_results):
            _card(slot, item)
