"""SQLite connection management. One short-lived connection per operation: safe across Streamlit reruns/threads."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
    content TEXT NOT NULL,
    provider TEXT, model TEXT,
    latency_ms REAL,
    prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
    usage_source TEXT,
    finish_reason TEXT,
    params_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    provider TEXT NOT NULL, model TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'chat',
    status TEXT NOT NULL CHECK (status IN ('success','error')),
    error_kind TEXT,
    latency_ms REAL,
    prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
    usage_source TEXT
);
CREATE TABLE IF NOT EXISTS prompts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS favorite_models (
    provider TEXT NOT NULL, model TEXT NOT NULL, PRIMARY KEY (provider, model)
);
CREATE TABLE IF NOT EXISTS recent_models (
    provider TEXT NOT NULL, model TEXT NOT NULL, used_at TEXT NOT NULL, PRIMARY KEY (provider, model)
);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
