"""Dynamic model discovery with a per-session TTL cache (credentials never enter a shared cache)."""
from __future__ import annotations

import time
from dataclasses import dataclass

from config.provider_config import fallback_models_for
from providers.base_provider import BaseProvider, ModelInfo
from services.api_service import call_with_retry
from utils.error_handler import ErrorKind, ProviderError

FALLBACK_RETRY_SECONDS = 60


@dataclass
class ModelList:
    models: list[ModelInfo]
    source: str  # "api" | "fallback"
    fetched_at: float
    error: ProviderError | None = None

    def find(self, model_id: str | None) -> ModelInfo | None:
        return next((m for m in self.models if m.id == model_id), None)


class ModelService:
    def __init__(self, ttl: int = 600, max_attempts: int = 3, base_delay: float = 1.0):
        self.ttl, self.max_attempts, self.base_delay = ttl, max_attempts, base_delay

    def fetch(self, provider: BaseProvider) -> ModelList:
        """Live discovery. Raises ProviderError (used when connecting, so a bad key is never 'connected')."""
        models = call_with_retry(provider.list_models, provider=provider.id, max_attempts=self.max_attempts,
                                 base_delay=self.base_delay)
        return ModelList(models, "api", time.time())

    def get(self, provider: BaseProvider, cache: dict, *, force: bool = False) -> ModelList:
        entry: ModelList | None = cache.get(provider.id)
        if entry and not force:
            age = time.time() - entry.fetched_at
            if age < (self.ttl if entry.source == "api" else FALLBACK_RETRY_SECONDS):
                return entry
        try:
            result = self.fetch(provider)
        except ProviderError as err:
            if err.kind in (ErrorKind.AUTH, ErrorKind.PERMISSION):
                result = ModelList([], "api", time.time(), err)  # a fallback list would be unusable anyway
            else:
                fallback = [provider.fallback_model(m) for m in fallback_models_for(provider.id)]
                result = ModelList(fallback, "fallback", time.time(), err)
        cache[provider.id] = result
        return result
