"""Orchestrates a generation: validation, retry, streaming, usage logging and persistence."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable, Iterator

from config.settings import Settings
from database.conversation_repository import ConversationRepository
from providers.base_provider import BaseProvider, ChatMessage, GenerationParams, ModelInfo, Usage
from services.api_service import OnRetry, call_with_retry, stream_with_retry
from services.model_service import ModelList
from services.usage_service import UsageService
from utils.error_handler import ErrorKind, ProviderError, from_exception

_LIMIT_REASONS = {"length", "max_tokens"}


@dataclass
class ChatRun:
    text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    latency_ms: float = 0.0
    first_token_ms: float | None = None
    retries: int = 0
    error: ProviderError | None = None

    @property
    def truncated(self) -> bool:
        return (self.finish_reason or "").lower() in _LIMIT_REASONS


@dataclass
class CompareJob:
    provider: BaseProvider
    model: ModelInfo
    messages: list[ChatMessage]
    params: GenerationParams


class ChatService:
    def __init__(self, conversations: ConversationRepository, usage: UsageService, settings: Settings):
        self.conversations, self.usage, self.settings = conversations, usage, settings
        self._retry = dict(max_attempts=settings.max_attempts, base_delay=settings.retry_base_delay)

    # -- validation ---------------------------------------------------------------------------
    @staticmethod
    def validate_request(provider: BaseProvider | None, model: ModelInfo | None, models: ModelList | None,
                         prompt: str | None) -> ProviderError | None:
        if provider is None:
            return ProviderError(ErrorKind.NOT_CONNECTED)
        if prompt is not None and not prompt.strip():
            return ProviderError(ErrorKind.EMPTY_PROMPT)
        if model is None or (models and models.source == "api" and models.find(model.id) is None):
            return ProviderError(ErrorKind.MODEL_NOT_FOUND, "Selected model is not in the provider's model list.")
        return None

    @staticmethod
    def build_messages(rows: list[dict]) -> list[ChatMessage]:
        return [ChatMessage(r["role"], r["content"]) for r in rows if r["role"] in ("user", "assistant")]

    # -- generation ---------------------------------------------------------------------------
    def iter_chat(self, provider: BaseProvider, model: ModelInfo, messages: list[ChatMessage],
                  params: GenerationParams, run: ChatRun, on_retry: OnRetry | None = None) -> Iterator[str]:
        """Yields text pieces; the outcome (usage, latency, error) is written into ``run``."""
        start = time.perf_counter()

        def count_retry(attempt, delay, err):
            run.retries += 1
            if on_retry:
                on_retry(attempt, delay, err)

        try:
            eff = params.for_model(model)
            if eff.stream:
                gen = stream_with_retry(lambda: provider.stream(messages, model, params), provider=provider.id,
                                        on_retry=count_retry, **self._retry)
                for chunk in gen:
                    if chunk.usage:
                        run.usage = chunk.usage
                    if chunk.finish_reason:
                        run.finish_reason = chunk.finish_reason
                    if chunk.text:
                        if run.first_token_ms is None:
                            run.first_token_ms = (time.perf_counter() - start) * 1000
                        run.text += chunk.text
                        yield chunk.text
            else:
                result = call_with_retry(lambda: provider.generate(messages, model, params), provider=provider.id,
                                         on_retry=count_retry, **self._retry)
                run.text, run.usage, run.finish_reason = result.text, result.usage, result.finish_reason
                if run.text:
                    yield run.text
            if not run.text.strip():
                hint = ("The output-token limit was reached before any text was produced; raise 'Maximum output "
                        "tokens' (reasoning models count thinking tokens)." if run.truncated else
                        f"Finish reason: {run.finish_reason or 'unknown'} (the response may have been filtered).")
                raise ProviderError(ErrorKind.EMPTY_RESPONSE, hint=hint, provider=provider.id)
        except Exception as exc:
            run.error = from_exception(provider.id, exc)
        finally:
            run.latency_ms = (time.perf_counter() - start) * 1000

    def finish(self, run: ChatRun, *, provider: BaseProvider, model: ModelInfo, params: GenerationParams,
               prompt_text: str, mode: str = "chat", conversation_id: int | None = None
               ) -> tuple[Usage | None, str | None]:
        """Log usage and, on success, persist the assistant reply. Returns (usage, source)."""
        ok = run.error is None
        usage, source = self.usage.record(
            provider=provider.id, model=model.id, mode=mode, status="success" if ok else "error",
            latency_ms=run.latency_ms, usage=run.usage, prompt_text=prompt_text, completion_text=run.text,
            error_kind=None if ok else run.error.kind.value)
        if ok and conversation_id is not None:
            self.conversations.add_message(conversation_id, "assistant", run.text, provider=provider.id,
                                           model=model.id, latency_ms=run.latency_ms, usage=usage,
                                           usage_source=source, finish_reason=run.finish_reason,
                                           params=asdict(params.for_model(model)))
        return usage, source

    # -- comparison ---------------------------------------------------------------------------
    @staticmethod
    def _run_job(job: CompareJob, retry_kwargs: dict) -> ChatRun:
        run, start = ChatRun(), time.perf_counter()

        def count(attempt, delay, err):
            run.retries += 1

        try:
            res = call_with_retry(lambda: job.provider.generate(job.messages, job.model, job.params),
                                  provider=job.provider.id, on_retry=count, **retry_kwargs)
            run.text, run.usage, run.finish_reason = res.text, res.usage, res.finish_reason
            if not run.text.strip():
                raise ProviderError(ErrorKind.EMPTY_RESPONSE, hint=f"Finish reason: {run.finish_reason or 'unknown'}.",
                                    provider=job.provider.id)
        except Exception as exc:
            run.error = from_exception(job.provider.id, exc)
        run.latency_ms = (time.perf_counter() - start) * 1000
        return run

    def compare(self, jobs: list[CompareJob]) -> Iterator[tuple[int, ChatRun]]:
        """Runs all jobs concurrently; failures are isolated per job. Yields (index, run) as each finishes."""
        with ThreadPoolExecutor(max_workers=min(len(jobs), self.settings.compare_workers) or 1) as pool:
            futures = {pool.submit(self._run_job, j, self._retry): i for i, j in enumerate(jobs)}
            for fut in as_completed(futures):
                yield futures[fut], fut.result()
