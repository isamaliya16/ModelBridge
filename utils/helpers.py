"""Small, dependency-free helpers."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone

_FENCE = re.compile(r"```([\w+#.\-]*)[ \t]*\n(.*?)```", re.DOTALL)
_EXT = {"python": "py", "py": "py", "javascript": "js", "js": "js", "typescript": "ts", "ts": "ts", "tsx": "tsx",
        "jsx": "jsx", "html": "html", "css": "css", "json": "json", "bash": "sh", "sh": "sh", "shell": "sh",
        "sql": "sql", "java": "java", "c": "c", "cpp": "cpp", "c++": "cpp", "csharp": "cs", "go": "go",
        "rust": "rs", "ruby": "rb", "php": "php", "yaml": "yml", "yml": "yml", "markdown": "md", "md": "md",
        "xml": "xml", "kotlin": "kt", "swift": "swift", "r": "r", "toml": "toml"}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt_ts(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return iso


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "n/a"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


def fmt_int(n: int | None, unknown: str = "not reported") -> str:
    return unknown if n is None else f"{n:,}"


def estimate_tokens(text: str) -> int:
    """Rough estimate (~4 characters per token). Always labelled 'estimated' in the UI."""
    return math.ceil(len(text) / 4) if text else 0


def title_from_prompt(prompt: str, limit: int = 48) -> str:
    one_line = " ".join(prompt.split())
    return (one_line[: limit - 1] + "…") if len(one_line) > limit else (one_line or "New chat")


def extract_code_blocks(markdown: str) -> list[tuple[str, str]]:
    return [(m.group(1).lower(), m.group(2).rstrip("\n")) for m in _FENCE.finditer(markdown or "")]


def extension_for(lang: str) -> str:
    return _EXT.get(lang.lower(), "txt")


def conversation_to_markdown(conv: dict, messages: list[dict]) -> str:
    lines = [f"# {conv['title']}", "", f"_Exported {fmt_ts(utcnow())}_", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else f"{m.get('provider') or 'Assistant'} · {m.get('model') or ''}"
        lines += [f"## {who}", "", m["content"], ""]
    return "\n".join(lines)


def conversation_to_json(conv: dict, messages: list[dict]) -> str:
    return json.dumps({"conversation": conv, "messages": messages}, indent=2, ensure_ascii=False, default=str)
