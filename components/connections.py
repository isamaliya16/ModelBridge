"""Connects to every provider that has a key in config/api_keys.py (or .env). No UI for entering keys."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import streamlit as st

from components.state import get_ctx
from config.api_keys import get_api_key
from config.provider_config import PROVIDERS
from providers.base_provider import BaseProvider
from services.api_service import build_provider
from services.model_service import ModelList
from utils.error_handler import ProviderError, from_exception


@dataclass
class ConnectResult:
    pid: str
    provider: BaseProvider | None = None
    mlist: ModelList | None = None
    source: str = ""
    latency_ms: float = 0.0
    missing: bool = False
    error: str = ""
    detail: str = ""


def _attempt(pid: str, key: str | None, source: str | None, timeout: float, models) -> ConnectResult:
    """Pure function (no Streamlit state) so it can run in a worker thread."""
    if not key:
        return ConnectResult(pid, missing=True)
    provider, t0 = None, time.perf_counter()
    try:
        provider = build_provider(pid, key, timeout)
        mlist = models.fetch(provider)  # listing models is the credential check; it costs no tokens
        return ConnectResult(pid, provider, mlist, source or "", (time.perf_counter() - t0) * 1000)
    except Exception as exc:
        err = exc if isinstance(exc, ProviderError) else from_exception(pid, exc)
        if provider:
            provider.close()
        return ConnectResult(pid, error=err.user_message, detail=err.detail)


def connect_all() -> None:
    """(Re)read all keys and connect. Safe to call again after editing .env or api_keys.py."""
    ss, ctx = st.session_state, get_ctx()
    keys = {pid: get_api_key(pid) for pid in PROVIDERS}
    with ThreadPoolExecutor(max_workers=len(PROVIDERS)) as pool:
        futures = {pid: pool.submit(_attempt, pid, k, src, ctx.settings.request_timeout, ctx.models)
                   for pid, (k, src) in keys.items()}
        results = {pid: f.result() for pid, f in futures.items()}
    for pid, r in results.items():
        old = ss.providers.pop(pid, None)
        if old:
            old.close()
        ss.models_cache.pop(pid, None)
        ss.connected[pid] = r.provider is not None
        if r.provider:
            ss.providers[pid], ss.models_cache[pid] = r.provider, r.mlist
        ss.conn_info[pid] = {"state": "ready" if r.provider else ("missing" if r.missing else "error"),
                             "models": len(r.mlist.models) if r.mlist else 0, "latency_ms": r.latency_ms,
                             "source": r.source, "error": r.error, "detail": r.detail,
                             "env_var": PROVIDERS[pid].env_var}


def auto_connect_once() -> None:
    ss = st.session_state
    if not ss.get("_booted"):
        ss._booted = True
        with st.spinner("Connecting to providers…"):
            connect_all()


def reload_keys() -> None:
    """Button callback."""
    connect_all()
    ready = sum(1 for v in st.session_state.connected.values() if v)
    st.toast(f"Keys reloaded · {ready} of {len(PROVIDERS)} providers ready", icon="🔄")
