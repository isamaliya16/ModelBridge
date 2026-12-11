"""Credential handling helpers. Keys are never logged, rendered or cached globally."""
from __future__ import annotations

import logging
import re
from typing import Iterable

_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}"),
)
_QUERY_KEY = re.compile(r"(?i)((?:api[_-]?key|key)=)[^&\s\"']+")
_installed = False


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Remove anything that looks like an API key from ``text``."""
    if not text:
        return text
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[redacted]")
    for pattern in _PATTERNS:
        text = pattern.sub("[redacted]", text)
    return _QUERY_KEY.sub(r"\1[redacted]", text)


def install_log_redaction() -> None:
    """Scrub key-like strings from every log record created in this process."""
    global _installed
    if _installed:
        return
    previous = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        try:
            record.msg = redact(record.getMessage())
            record.args = None
        except Exception:  # never let logging break the app
            pass
        return record

    logging.setLogRecordFactory(factory)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    _installed = True
