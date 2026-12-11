"""Application context (no secrets) and per-session state."""
from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from config.provider_config import DEFAULT_PARAMS
from config.settings import Settings, get_settings
from database.conversation_repository import ConversationRepository
from database.db import Database
from database.library_repository import LibraryRepository
from database.usage_repository import UsageRepository
from providers.base_provider import BaseProvider, ModelInfo
from services.chat_service import ChatService
from services.model_service import ModelList, ModelService
from services.usage_service import UsageService


@dataclass
class AppContext:
    settings: Settings
    conversations: ConversationRepository
    usage_repo: UsageRepository
    library: LibraryRepository
    usage: UsageService
    models: ModelService
    chat: ChatService


@dataclass
class Selection:
    """What the user picked in the left panel this run; passed to the page being rendered."""
    provider: BaseProvider | None = None
    model: ModelInfo | None = None
    mlist: ModelList | None = None
    compare: list[tuple[BaseProvider, ModelInfo, str]] = field(default_factory=list)


@st.cache_resource(show_spinner=False)
def get_ctx() -> AppContext:
    """Shared, credential-free services. API keys live only in each user's session_state."""
    s = get_settings()
    db = Database(s.db_path)
    conv, usage_repo = ConversationRepository(db), UsageRepository(db)
    usage = UsageService(usage_repo)
    return AppContext(s, conv, usage_repo, LibraryRepository(db), usage,
                      ModelService(s.model_cache_ttl, s.max_attempts, s.retry_base_delay),
                      ChatService(conv, usage, s))


def init_state() -> None:
    ss = st.session_state
    defaults = {"providers": {}, "connected": {}, "conn_info": {}, "models_cache": {}, "params": dict(DEFAULT_PARAMS),
                "conversation_id": None, "flashes": [], "sel_provider": "openai", "sel_model": None, "draft": "",
                "cmp_models": [], "cmp_prompt": "", "cmp_results": None, "diag": {}}
    for k, v in defaults.items():
        ss.setdefault(k, v)


def flash(kind: str, message: str, detail: str = "") -> None:
    st.session_state.flashes.append((kind, message, detail))


def show_flashes() -> None:
    ss = st.session_state
    items, ss.flashes = ss.flashes, []
    for kind, message, detail in items:
        getattr(st, kind)(message)
        if detail:
            with st.expander("Technical details"):
                st.code(detail, language=None, wrap_lines=True)
