"""Request log used for the usage dashboard. Stores metadata only, never prompts or keys."""
from __future__ import annotations

from database.db import Database
from utils.helpers import utcnow


class UsageRepository:
    def __init__(self, db: Database):
        self.db = db

    def log(self, *, provider: str, model: str, mode: str, status: str, error_kind: str | None,
            latency_ms: float | None, prompt_tokens: int | None, completion_tokens: int | None,
            total_tokens: int | None, usage_source: str | None) -> None:
        with self.db.connection() as c:
            c.execute("""INSERT INTO requests(created_at, provider, model, mode, status, error_kind, latency_ms,
                         prompt_tokens, completion_tokens, total_tokens, usage_source) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                      (utcnow(), provider, model, mode, status, error_kind, latency_ms, prompt_tokens,
                       completion_tokens, total_tokens, usage_source))

    def totals(self) -> dict:
        with self.db.connection() as c:
            row = c.execute("""SELECT COUNT(*) AS total,
                SUM(status='success') AS success, SUM(status='error') AS failed,
                AVG(CASE WHEN status='success' THEN latency_ms END) AS avg_latency_ms FROM requests""").fetchone()
            tok = c.execute("""SELECT usage_source AS source, SUM(prompt_tokens) AS prompt,
                SUM(completion_tokens) AS completion, SUM(total_tokens) AS total
                FROM requests WHERE usage_source IS NOT NULL GROUP BY usage_source""").fetchall()
        out = {k: (row[k] or 0) for k in ("total", "success", "failed")}
        out["avg_latency_ms"] = row["avg_latency_ms"]
        out["tokens"] = {r["source"]: {"prompt": r["prompt"] or 0, "completion": r["completion"] or 0,
                                       "total": r["total"] or 0} for r in tok}
        return out

    def grouped(self, by_model: bool) -> list[dict]:
        cols = "provider, model" if by_model else "provider"
        with self.db.connection() as c:
            rows = c.execute(f"""SELECT {cols}, COUNT(*) AS requests, SUM(status='success') AS success,
                SUM(status='error') AS failed, AVG(CASE WHEN status='success' THEN latency_ms END) AS avg_latency_ms,
                SUM(CASE WHEN usage_source='provider' THEN total_tokens END) AS tokens_reported,
                SUM(CASE WHEN usage_source='estimated' THEN total_tokens END) AS tokens_estimated
                FROM requests GROUP BY {cols} ORDER BY requests DESC""").fetchall()
        return [dict(r) for r in rows]

    def recent(self, limit: int = 50) -> list[dict]:
        with self.db.connection() as c:
            rows = c.execute("SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def clear(self) -> None:
        with self.db.connection() as c:
            c.execute("DELETE FROM requests")
