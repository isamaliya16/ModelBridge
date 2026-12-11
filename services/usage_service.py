"""Records every request. Provider-reported tokens and local estimates are stored separately."""
from __future__ import annotations

from database.usage_repository import UsageRepository
from providers.base_provider import Usage
from utils.helpers import estimate_tokens


class UsageService:
    def __init__(self, repo: UsageRepository):
        self.repo = repo

    def record(self, *, provider: str, model: str, mode: str, status: str, latency_ms: float | None,
               usage: Usage | None = None, prompt_text: str = "", completion_text: str = "",
               error_kind: str | None = None) -> tuple[Usage | None, str | None]:
        """Returns the usage + source ('provider' | 'estimated' | None) that was stored."""
        stored: Usage | None = None
        source: str | None = None
        if status == "success":
            if usage and usage.reported:
                stored, source = usage, "provider"
            else:
                p, c = estimate_tokens(prompt_text), estimate_tokens(completion_text)
                stored, source = Usage(p, c, p + c), "estimated"
        self.repo.log(provider=provider, model=model, mode=mode, status=status, error_kind=error_kind,
                      latency_ms=latency_ms, prompt_tokens=getattr(stored, "prompt_tokens", None),
                      completion_tokens=getattr(stored, "completion_tokens", None),
                      total_tokens=getattr(stored, "total_tokens", None), usage_source=source)
        return stored, source

    def summary(self) -> dict:
        return {"totals": self.repo.totals(), "by_provider": self.repo.grouped(False),
                "by_model": self.repo.grouped(True), "recent": self.repo.recent()}
