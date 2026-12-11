"""Prompt library, favourite models and recently used models."""
from __future__ import annotations

from database.db import Database
from utils.helpers import utcnow


class LibraryRepository:
    def __init__(self, db: Database):
        self.db = db

    # prompts
    def add_prompt(self, title: str, content: str) -> int:
        with self.db.connection() as c:
            return c.execute("INSERT INTO prompts(title, content, created_at) VALUES (?,?,?)",
                             (title.strip()[:100], content, utcnow())).lastrowid

    def prompts(self) -> list[dict]:
        with self.db.connection() as c:
            return [dict(r) for r in c.execute("SELECT * FROM prompts ORDER BY id DESC")]

    def delete_prompt(self, prompt_id: int) -> None:
        with self.db.connection() as c:
            c.execute("DELETE FROM prompts WHERE id=?", (prompt_id,))

    # favourites
    def favorites(self) -> set[tuple[str, str]]:
        with self.db.connection() as c:
            return {(r["provider"], r["model"]) for r in c.execute("SELECT * FROM favorite_models")}

    def toggle_favorite(self, provider: str, model: str) -> bool:
        """Returns True if the model is now a favourite."""
        with self.db.connection() as c:
            exists = c.execute("SELECT 1 FROM favorite_models WHERE provider=? AND model=?", (provider, model)).fetchone()
            if exists:
                c.execute("DELETE FROM favorite_models WHERE provider=? AND model=?", (provider, model))
                return False
            c.execute("INSERT INTO favorite_models(provider, model) VALUES (?,?)", (provider, model))
            return True

    # recents
    def touch_recent(self, provider: str, model: str) -> None:
        with self.db.connection() as c:
            c.execute("INSERT INTO recent_models(provider, model, used_at) VALUES (?,?,?) "
                      "ON CONFLICT(provider, model) DO UPDATE SET used_at=excluded.used_at", (provider, model, utcnow()))

    def recents(self, limit: int = 6) -> list[tuple[str, str]]:
        with self.db.connection() as c:
            rows = c.execute("SELECT provider, model FROM recent_models ORDER BY used_at DESC LIMIT ?", (limit,))
            return [(r["provider"], r["model"]) for r in rows]
