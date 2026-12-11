"""Conversations and messages."""
from __future__ import annotations

import json
from typing import Any

from database.db import Database
from utils.helpers import utcnow


class ConversationRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, title: str = "New chat") -> int:
        now = utcnow()
        with self.db.connection() as c:
            return c.execute("INSERT INTO conversations(title, created_at, updated_at) VALUES (?,?,?)",
                             (title, now, now)).lastrowid

    def list(self) -> list[dict]:
        with self.db.connection() as c:
            rows = c.execute("""SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS message_count
                                FROM conversations c ORDER BY c.updated_at DESC, c.id DESC""").fetchall()
        return [dict(r) for r in rows]

    def get(self, conv_id: int) -> dict | None:
        with self.db.connection() as c:
            row = c.execute("SELECT * FROM conversations WHERE id=?", (conv_id,)).fetchone()
        return dict(row) if row else None

    def rename(self, conv_id: int, title: str) -> None:
        title = title.strip()
        if title:
            with self.db.connection() as c:
                c.execute("UPDATE conversations SET title=? WHERE id=?", (title[:120], conv_id))

    def delete(self, conv_id: int) -> None:
        with self.db.connection() as c:
            c.execute("DELETE FROM conversations WHERE id=?", (conv_id,))

    def add_message(self, conv_id: int, role: str, content: str, *, provider: str | None = None,
                    model: str | None = None, latency_ms: float | None = None, usage: Any = None,
                    usage_source: str | None = None, finish_reason: str | None = None,
                    params: dict | None = None) -> int:
        now = utcnow()
        p, o, t = (getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
                   getattr(usage, "total_tokens", None)) if usage else (None, None, None)
        with self.db.connection() as c:
            mid = c.execute(
                """INSERT INTO messages(conversation_id, role, content, provider, model, latency_ms, prompt_tokens,
                   completion_tokens, total_tokens, usage_source, finish_reason, params_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (conv_id, role, content, provider, model, latency_ms, p, o, t, usage_source, finish_reason,
                 json.dumps(params) if params else None, now)).lastrowid
            c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, conv_id))
        return mid

    def messages(self, conv_id: int) -> list[dict]:
        with self.db.connection() as c:
            rows = c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conv_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_last_assistant_message(self, conv_id: int) -> bool:
        """Delete the newest message only if it is an assistant reply (used by Regenerate)."""
        with self.db.connection() as c:
            row = c.execute("SELECT id, role FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 1",
                            (conv_id,)).fetchone()
            if row and row["role"] == "assistant":
                c.execute("DELETE FROM messages WHERE id=?", (row["id"],))
                return True
        return False

    def clear_messages(self, conv_id: int) -> None:
        with self.db.connection() as c:
            c.execute("DELETE FROM messages WHERE conversation_id=?", (conv_id,))
