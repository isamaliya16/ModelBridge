"""Application settings loaded from environment variables (and .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _num(name: str, default: float, cast=float):
    try:
        return cast(os.environ.get(name, default))
    except (TypeError, ValueError):
        return cast(default)


@dataclass(frozen=True)
class Settings:
    db_path: Path
    request_timeout: float
    max_attempts: int
    retry_base_delay: float
    model_cache_ttl: int
    compare_workers: int


def get_settings() -> Settings:
    raw_db = os.environ.get("PLAYGROUND_DB_PATH", "data/playground.db")
    db_path = Path(raw_db)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path
    return Settings(
        db_path=db_path,
        request_timeout=_num("REQUEST_TIMEOUT", 60.0),
        max_attempts=max(1, _num("MAX_RETRIES", 3, int)),
        retry_base_delay=_num("RETRY_BASE_DELAY", 1.0),
        model_cache_ttl=_num("MODEL_CACHE_TTL", 600, int),
        compare_workers=max(1, _num("COMPARE_WORKERS", 6, int)),
    )
