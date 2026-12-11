"""Page registry. To add a page: write a `render(sel)` function and add one line to PAGES."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Page:
    name: str
    module: str
    func: str
    selector: str | None = None  # None | "single" (one model in the sidebar) | "multi" (several models)


PAGES: tuple[Page, ...] = (
    Page("Playground", "components.chat_interface", "render_playground", "single"),
    Page("Compare", "components.compare", "render_compare", "multi"),
    Page("Conversations", "components.conversations", "render_conversations"),
    Page("Library", "components.library", "render_library"),
    Page("Usage", "components.dashboard", "render_usage"),
    Page("Diagnostics", "components.dashboard", "render_diagnostics"),
)
BY_NAME = {p.name: p for p in PAGES}


def render_page(page: Page, sel) -> None:
    # Imported lazily so only the visible page is loaded.
    getattr(import_module(page.module), page.func)(sel)
