"""Provider construction and the single, central retry mechanism (exponential backoff + jitter)."""
from __future__ import annotations

import random
import time
from typing import Callable, Iterator, TypeVar

import providers as registry
from providers.base_provider import BaseProvider
from utils.error_handler import ErrorKind, ProviderError, from_exception

T = TypeVar("T")
OnRetry = Callable[[int, float, ProviderError], None]


def build_provider(provider_id: str, api_key: str, timeout: float = 60.0) -> BaseProvider:
    cls = registry.PROVIDER_CLASSES.get(provider_id)
    if cls is None:
        raise ProviderError(ErrorKind.UNKNOWN, f"Unknown provider '{provider_id}'")
    return cls(api_key, timeout=timeout)


def _plan_retry(exc: Exception, provider: str, attempt: int, max_attempts: int, base_delay: float,
                max_delay: float, retry_after_cap: float) -> tuple[ProviderError, float | None]:
    """Return (error, delay). delay is None when the error must be raised, not retried."""
    err = from_exception(provider, exc)
    if not err.retryable or attempt >= max_attempts:
        return err, None
    if err.retry_after and err.retry_after > retry_after_cap:
        return err, None  # e.g. a daily limit: waiting would only stall the UI
    delay = err.retry_after or min(max_delay, base_delay * 2 ** (attempt - 1))
    return err, delay + random.uniform(0, 0.25 * delay)


def call_with_retry(fn: Callable[[], T], *, provider: str = "", max_attempts: int = 3, base_delay: float = 1.0,
                    max_delay: float = 20.0, retry_after_cap: float = 30.0, sleep: Callable[[float], None] = time.sleep,
                    on_retry: OnRetry | None = None) -> T:
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:
            err, delay = _plan_retry(exc, provider, attempt, max_attempts, base_delay, max_delay, retry_after_cap)
            if delay is None:
                if err is exc:
                    raise
                raise err from exc
            if on_retry:
                on_retry(attempt, delay, err)
            sleep(delay)


def stream_with_retry(factory: Callable[[], Iterator[T]], *, provider: str = "", max_attempts: int = 3,
                      base_delay: float = 1.0, max_delay: float = 20.0, retry_after_cap: float = 30.0,
                      sleep: Callable[[float], None] = time.sleep, on_retry: OnRetry | None = None) -> Iterator[T]:
    """Retries only while nothing has been yielded yet; a mid-stream failure is raised, never replayed."""
    attempt = 0
    while True:
        attempt += 1
        started = False
        try:
            for item in factory():
                started = True
                yield item
            return
        except Exception as exc:
            err, delay = _plan_retry(exc, provider, attempt, max_attempts, base_delay, max_delay, retry_after_cap)
            if started or delay is None:
                if err is exc:
                    raise
                raise err from exc
            if on_retry:
                on_retry(attempt, delay, err)
            sleep(delay)
