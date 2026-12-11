"""Model pickers for the left panel (live model discovery, favorites, recents)."""
from __future__ import annotations

import streamlit as st

from components.state import get_ctx
from config.provider_config import PROVIDERS
from providers.base_provider import ModelInfo
from utils.helpers import fmt_int


def _jump(pid: str, model_id: str) -> None:
    ss = st.session_state
    ss.sel_provider, ss.sel_model, ss._last_pid = pid, model_id, pid
    ss.pop("w_provider", None)
    ss.pop(f"w_model_{pid}", None)
    ss.pop("w_recent", None)


def _refresh(pid: str) -> None:
    ss, ctx = st.session_state, get_ctx()
    provider = ss.providers.get(pid)
    if not provider:
        return
    old = ss.models_cache.get(pid)
    before = {m.id for m in old.models} if old else set()
    result = ctx.models.get(provider, ss.models_cache, force=True)
    if result.source == "fallback" or result.error:
        st.toast("Could not refresh the model list; showing the last known models.", icon="⚠️")
        return
    after = {m.id for m in result.models}
    msg = f"Model list refreshed · {len(after)} models"
    msg += f" · {len(after - before)} new" if after - before else ""
    msg += f" · {len(before - after)} removed" if before - after else ""
    st.toast(msg, icon="🔄")


def _toggle_fav(pid: str, model_id: str) -> None:
    now_fav = get_ctx().library.toggle_favorite(pid, model_id)
    st.toast("Added to favorites" if now_fav else "Removed from favorites", icon="⭐")


def describe(model: ModelInfo) -> str:
    yes = lambda b: "yes" if b else "no"  # noqa: E731
    return (f"**ID:** `{model.id}`  \n**Name:** {model.name}  \n"
            f"**Context window:** {fmt_int(model.context_window)}  \n**Max output:** {fmt_int(model.max_output_tokens)}  \n"
            f"**Streaming:** {yes(model.supports_streaming)}  \n"
            f"**Temperature / Top-p:** {yes(model.supports('temperature'))} / {yes(model.supports('top_p'))}  \n"
            f"**Penalties:** {yes(model.supports('frequency_penalty'))}  \n"
            f"**System prompt:** {yes(model.supports('system_prompt'))}")


def render_single_picker():
    """Provider + model selectors. Returns (provider, model, model_list) or None."""
    ss, ctx = st.session_state, get_ctx()
    pids = list(PROVIDERS)
    if ss.sel_provider not in pids:
        ss.sel_provider = pids[0]
    label = lambda p: f"{PROVIDERS[p].label}  {'●' if ss.connected.get(p) else '○'}"  # noqa: E731
    by_label = {label(p): p for p in pids}
    if ss.get("w_provider") in by_label:  # the user's latest choice
        ss.sel_provider = by_label[ss.w_provider]
    ss.w_provider = label(ss.sel_provider)  # refresh the status dot
    st.selectbox("Provider", list(by_label), key="w_provider")
    pid = ss.sel_provider
    if ss.get("_last_pid") != pid:  # provider switched: start from that provider's default model
        ss.sel_model, ss._last_pid = None, pid
    if not ss.connected.get(pid):
        st.caption(f"{PROVIDERS[pid].label} has no working key. See Provider status below.")
        return None
    provider = ss.providers[pid]

    mlist = ctx.models.get(provider, ss.models_cache)
    if mlist.error and not mlist.models:
        st.error(mlist.error.user_message)
        return None
    if mlist.source == "fallback":
        st.warning("Live model discovery is unavailable, so the fallback list is shown. "
                   f"Reason: {mlist.error.user_message if mlist.error else 'unknown'}")
    favs = ctx.library.favorites()
    ordered = sorted(mlist.models, key=lambda m: ((pid, m.id) not in favs, m.deprecated))
    if not ordered:
        st.warning("The provider returned no usable chat models for this key.")
        return None
    ids = [m.id for m in ordered]
    by_id = {m.id: m for m in ordered}
    fmt = lambda i: f"{'★ ' if (pid, i) in favs else ''}{i}{'  (deprecated)' if by_id[i].deprecated else ''}"  # noqa: E731
    by_model_label = {fmt(i): i for i in ids}
    key = f"w_model_{pid}"
    if ss.get(key) in by_model_label:
        ss.sel_model = by_model_label[ss[key]]
    if ss.sel_model not in by_id:
        if ss.sel_model:
            st.toast(f"'{ss.sel_model}' is no longer available; switched to another model.", icon="⚠️")
        ss.sel_model = ids[0]
    ss[key] = fmt(ss.sel_model)
    st.selectbox("Model", list(by_model_label), key=key)
    model = by_id[ss.sel_model]

    b1, b2 = st.columns(2)
    b1.button("Refresh", icon=":material/refresh:", key="btn_refresh", help="Reload the model list from the provider",
              on_click=_refresh, args=(pid,), use_container_width=True)
    is_fav = (pid, model.id) in favs
    b2.button("Favorite", icon=":material/star:" if is_fav else ":material/star_outline:", key="btn_fav",
              help="Pin this model to the top of the list", on_click=_toggle_fav, args=(pid, model.id),
              use_container_width=True)
    recents = [r for r in ctx.library.recents() if ss.connected.get(r[0])]
    if recents:
        opts = [f"{PROVIDERS[p].label} · {m}" for p, m in recents]
        pick = st.selectbox("Recent models", opts, index=None, placeholder="Jump to a recent model", key="w_recent")
        if pick:
            _jump(*recents[opts.index(pick)])
            st.rerun()
    with st.expander("Model details"):
        st.markdown(describe(model))
        if model.description:
            st.caption(model.description)
        if model.notes:
            st.caption(model.notes)
        st.caption("Source: " + ("live provider API" if model.source == "api" else "configured fallback list"))
    return provider, model, mlist


def render_multi_picker() -> list[tuple]:
    """Multi-select for the Compare page. Returns [(provider, model, label)]."""
    ss = st.session_state
    options: dict[str, tuple] = {}
    for pid, spec in PROVIDERS.items():
        mlist = ss.models_cache.get(pid)
        if ss.connected.get(pid) and mlist:
            for m in mlist.models:
                options[f"{spec.label} · {m.id}"] = (ss.providers[pid], m)
    if not options:
        st.caption("Connect a provider to choose models.")
        return []
    ss.cmp_models = [o for o in ss.cmp_models if o in options]
    if "w_cmp_models" in ss:  # drop models that disappeared (e.g. after a key reload)
        ss.w_cmp_models = [o for o in ss.w_cmp_models if o in options]
    st.multiselect("Models to compare", list(options), default=ss.cmp_models, key="w_cmp_models", max_selections=9,
                   placeholder="Choose two or more models",
                   on_change=lambda: ss.__setitem__("cmp_models", ss.w_cmp_models))
    return [(*options[label], label) for label in ss.get("w_cmp_models", ss.cmp_models) if label in options]
