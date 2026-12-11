"""Provider-agnostic error model. Raw SDK exceptions are translated into ProviderError."""
from __future__ import annotations

import re
from enum import Enum
from typing import Any

from utils.security import redact


class ErrorKind(str, Enum):
    AUTH = "auth"
    PERMISSION = "permission"
    RATE_LIMIT = "rate_limit"
    QUOTA = "quota"
    MODEL_NOT_FOUND = "model_not_found"
    UNSUPPORTED_PARAM = "unsupported_parameter"
    BAD_REQUEST = "bad_request"
    NETWORK = "network"
    TIMEOUT = "timeout"
    SERVER = "server"
    EMPTY_PROMPT = "empty_prompt"
    EMPTY_RESPONSE = "empty_response"
    NOT_CONNECTED = "not_connected"
    UNKNOWN = "unknown"


RETRYABLE_KINDS = frozenset({ErrorKind.RATE_LIMIT, ErrorKind.NETWORK, ErrorKind.TIMEOUT, ErrorKind.SERVER})

_MESSAGES = {
    ErrorKind.AUTH: "The API key was rejected. Check that it is correct, active and belongs to this provider.",
    ErrorKind.PERMISSION: "This key is not allowed to perform that request (permission denied or region/project restriction).",
    ErrorKind.RATE_LIMIT: "Rate limit reached. Wait a moment and try again, or choose a different model.",
    ErrorKind.QUOTA: "The account has no remaining credits or quota. Add billing or credits with the provider.",
    ErrorKind.MODEL_NOT_FOUND: "That model is unavailable for this key (not found, retired or not enabled). Refresh the model list and pick another.",
    ErrorKind.UNSUPPORTED_PARAM: "The model rejected one of the generation settings. Restore defaults or turn off the setting named in the details.",
    ErrorKind.BAD_REQUEST: "The provider rejected the request as invalid.",
    ErrorKind.NETWORK: "Could not reach the provider. Check your internet connection and try again.",
    ErrorKind.TIMEOUT: "The request timed out before the provider answered.",
    ErrorKind.SERVER: "The provider had a temporary problem on its side.",
    ErrorKind.EMPTY_PROMPT: "Enter a prompt before generating a response.",
    ErrorKind.EMPTY_RESPONSE: "The model returned no text.",
    ErrorKind.NOT_CONNECTED: "This provider is not connected. Add and validate its API key in the sidebar.",
    ErrorKind.UNKNOWN: "Something unexpected went wrong while talking to the provider.",
}


class ProviderError(Exception):
    """A user-presentable provider failure."""

    def __init__(self, kind: ErrorKind, detail: str = "", *, provider: str = "", status_code: int | None = None,
                 retry_after: float | None = None, hint: str = ""):
        self.kind = kind
        self.detail = redact(detail or "")[:1200]
        self.provider = provider
        self.status_code = status_code
        self.retry_after = retry_after
        self.hint = hint
        super().__init__(f"{kind.value}: {self.detail}")

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS

    @property
    def user_message(self) -> str:
        text = _MESSAGES[self.kind]
        if self.hint:
            text = f"{text} {self.hint}"
        if self.kind is ErrorKind.RATE_LIMIT and self.retry_after:
            text += f" (Provider suggests waiting about {self.retry_after:.0f}s.)"
        return text


def _retry_after(exc: Any) -> float | None:
    try:
        headers = exc.response.headers
        value = headers.get("retry-after") or headers.get("Retry-After")
        return float(value) if value is not None else None
    except Exception:
        return None


def from_status(provider: str, status: int | None, message: str = "", code: str | None = None,
                retry_after: float | None = None) -> ProviderError:
    low, code_l = (message or "").lower(), (code or "").lower()
    kw = dict(provider=provider, status_code=status, retry_after=retry_after)
    if status == 401:
        return ProviderError(ErrorKind.AUTH, message, **kw)
    if status == 402 or code_l in {"insufficient_quota", "billing_not_active"}:
        return ProviderError(ErrorKind.QUOTA, message, **kw)
    if status == 403:
        return ProviderError(ErrorKind.PERMISSION, message, **kw)
    if status == 404:
        return ProviderError(ErrorKind.MODEL_NOT_FOUND, message, **kw)
    if status == 429:
        return ProviderError(ErrorKind.RATE_LIMIT, message, **kw)
    if status in (400, 422):
        if "api key" in low and re.search(r"invalid|not valid|expired|incorrect|missing", low):
            return ProviderError(ErrorKind.AUTH, message, **kw)
        if "model" in low and re.search(r"not found|does not exist|decommission|deprecat|no longer|not available", low):
            return ProviderError(ErrorKind.MODEL_NOT_FOUND, message, **kw)
        if re.search(r"unsupported|not supported|unrecognized|unknown (parameter|field|name)|does not support|only the default|not enabled", low):
            return ProviderError(ErrorKind.UNSUPPORTED_PARAM, message, **kw)
        return ProviderError(ErrorKind.BAD_REQUEST, message, **kw)
    if status == 408:
        return ProviderError(ErrorKind.TIMEOUT, message, **kw)
    if status is not None and status >= 500:
        return ProviderError(ErrorKind.SERVER, message, **kw)
    return ProviderError(ErrorKind.UNKNOWN, message, **kw)


def from_exception(provider: str, exc: BaseException) -> ProviderError:
    """Translate any SDK/network exception into a ProviderError (duck-typed, SDK-agnostic)."""
    if isinstance(exc, ProviderError):
        return exc
    # Class-name checks (over the whole MRO) keep this independent of which HTTP library an SDK uses
    # (httpx, httpx2, requests, aiohttp ...).
    mro = {c.__name__ for c in type(exc).__mro__}
    name = type(exc).__name__
    if mro & {"TimeoutException", "TimeoutError", "APITimeoutError", "Timeout", "ReadTimeout", "ConnectTimeout"}:
        return ProviderError(ErrorKind.TIMEOUT, str(exc), provider=provider)
    if mro & {"TransportError", "NetworkError", "ConnectionError", "APIConnectionError", "ConnectError"}:
        return ProviderError(ErrorKind.NETWORK, str(exc), provider=provider)

    status = getattr(exc, "status_code", None)
    code = getattr(exc, "code", None)
    if isinstance(code, int) and status is None:  # google-genai: .code is the HTTP status
        status, code = code, None
    if not isinstance(code, str):
        code = None
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and isinstance(err.get("code"), str):
            code = code or err["code"]
    message = getattr(exc, "message", None) or str(exc)
    if isinstance(status, int):
        return from_status(provider, status, message, code, _retry_after(exc))
    return ProviderError(ErrorKind.UNKNOWN, f"{name}: {message}", provider=provider)
