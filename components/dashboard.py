"""Usage metrics and provider diagnostics."""
from __future__ import annotations

import platform
import time
from importlib import metadata

import pandas as pd
import streamlit as st

from components.connections import reload_keys
from components.state import get_ctx
from config.provider_config import PROVIDERS
from utils.error_handler import ProviderError, from_exception
from utils.helpers import fmt_ms, fmt_ts
from config.api_keys import get_api_key


def render_usage(sel=None) -> None:
    ctx = get_ctx()
    data = ctx.usage.summary()
    t = data["totals"]
    if not t["total"]:
        st.info("No requests recorded yet. Usage appears here after you generate a response.")
        return
    m = st.columns(4)
    m[0].metric("Total requests", t["total"])
    m[1].metric("Successful", t["success"])
    m[2].metric("Failed", t["failed"])
    m[3].metric("Avg. response time", fmt_ms(t["avg_latency_ms"]))

    st.markdown("##### Token usage")
    prov, est = t["tokens"].get("provider"), t["tokens"].get("estimated")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Provider-reported**")
        if prov:
            st.write(f"{prov['prompt']:,} prompt · {prov['completion']:,} completion · **{prov['total']:,} total**")
        else:
            st.caption("No provider-reported usage yet.")
        st.caption("Exact counts returned by the provider's API.")
    with c2, st.container(border=True):
        st.markdown("**Estimated**")
        if est:
            st.write(f"{est['prompt']:,} prompt · {est['completion']:,} completion · **{est['total']:,} total**")
        else:
            st.caption("No estimated usage.")
        st.caption("Approximation (about 4 characters per token), used only when the provider reports nothing. Not billing data.")

    def table(rows, cols):
        names = {"provider": "Provider", "model": "Model", "requests": "Requests", "success": "OK", "failed": "Failed",
                 "avg_latency_ms": "Avg latency (ms)", "tokens_reported": "Tokens (provider-reported)",
                 "tokens_estimated": "Tokens (estimated)"}
        df = pd.DataFrame(rows)[cols]
        df["provider"] = df["provider"].map(lambda p: PROVIDERS[p].label if p in PROVIDERS else p)
        for c in cols:
            if c not in ("provider", "model"):
                df[c] = df[c].map(lambda v: "–" if pd.isna(v) else f"{v:,.0f}")
        return df.rename(columns=names).set_index(names[cols[0]])

    st.markdown("##### By provider")
    bp = data["by_provider"]
    st.table(table(bp, ["provider", "requests", "success", "failed", "avg_latency_ms", "tokens_reported", "tokens_estimated"]))
    st.bar_chart(pd.DataFrame(bp).set_index("provider")[["success", "failed"]], height=220)
    st.markdown("##### By model")
    st.table(table(data["by_model"], ["provider", "model", "requests", "success", "failed", "avg_latency_ms",
                                          "tokens_reported", "tokens_estimated"]))
    with st.expander("Recent requests"):
        rec = pd.DataFrame(data["recent"])[["created_at", "provider", "model", "mode", "status", "error_kind", "latency_ms", "usage_source", "total_tokens"]]
        rec["created_at"] = rec["created_at"].map(fmt_ts)
        st.table(rec.fillna("–").set_index("created_at"))
    with st.popover("Clear usage log"):
        st.write("Delete all recorded request metrics? Conversations are not affected.")
        st.button("Clear log", type="primary", on_click=ctx.usage_repo.clear)


def _run_diagnostics() -> None:
    ss = st.session_state
    results = {}
    for pid, provider in ss.providers.items():
        if not ss.connected.get(pid):
            continue
        t0 = time.perf_counter()
        try:
            n = provider.validate()
            results[pid] = {"ok": True, "detail": f"{n} models listed", "ms": (time.perf_counter() - t0) * 1000}
        except Exception as exc:
            err = exc if isinstance(exc, ProviderError) else from_exception(pid, exc)
            results[pid] = {"ok": False, "detail": err.user_message, "ms": (time.perf_counter() - t0) * 1000}
    ss.diag = results
    ss.diag_at = time.time()


def render_diagnostics(sel=None) -> None:
    ss = st.session_state
    st.markdown("Check credentials and connectivity for each provider. A model listing is used, so no tokens are spent.")
    c1, c2, _ = st.columns([1.3, 1.3, 3])
    c1.button("Run diagnostics", type="primary", icon=":material/stethoscope:", on_click=_run_diagnostics, use_container_width=True)
    c2.button("Reload API keys", icon=":material/refresh:", on_click=reload_keys, use_container_width=True)
    rows = []
    for pid, spec in PROVIDERS.items():
        info, key_src = ss.conn_info.get(pid, {}), get_api_key(pid)[1]
        diag = ss.diag.get(pid)
        mlist = ss.models_cache.get(pid)
        rows.append({
            "Provider": spec.label,
            "Connected": "yes" if ss.connected.get(pid) else "no",
            "Key found in": info.get("source") or key_src or "no key configured",
            "Models": str(len(mlist.models)) if mlist else None,
            "Model source": (mlist.source if mlist else None),
            "Last check": (f"{'OK' if diag['ok'] else 'FAILED'} · {diag['detail']} · {fmt_ms(diag['ms'])}" if diag else
                           (f"connected in {fmt_ms(info['latency_ms'])}" if info.get("latency_ms") else "not run")),
        })
    st.table(pd.DataFrame(rows).fillna("–").astype(str).set_index("Provider"))
    with st.expander("Environment"):
        versions = {}
        for pkg in ("streamlit", "openai", "google-genai", "groq"):
            try:
                versions[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                versions[pkg] = "not installed"
        st.write({"python": platform.python_version(), **versions, "database": str(get_ctx().settings.db_path)})
