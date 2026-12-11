"""Static provider metadata, defaults and prompt templates (no model lists are authoritative here)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    env_var: str
    key_url: str
    key_hint: str
    # Used ONLY when live model discovery is unavailable. Override with FALLBACK_MODELS_<ID>.
    fallback_models: tuple[str, ...]


PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec("openai", "OpenAI", "OPENAI_API_KEY", "https://platform.openai.com/api-keys",
                           "sk-…", ("gpt-4o-mini", "gpt-4o")),
    "gemini": ProviderSpec("gemini", "Google Gemini", "GEMINI_API_KEY", "https://aistudio.google.com/apikey",
                           "AIza…", ("gemini-2.5-flash", "gemini-2.5-pro")),
    "groq": ProviderSpec("groq", "Groq", "GROQ_API_KEY", "https://console.groq.com/keys",
                         "gsk_…", ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")),
}


def fallback_models_for(provider_id: str) -> tuple[str, ...]:
    override = os.environ.get(f"FALLBACK_MODELS_{provider_id.upper()}", "")
    items = tuple(m.strip() for m in override.split(",") if m.strip())
    return items or PROVIDERS[provider_id].fallback_models


DEFAULT_PARAMS = {
    "temperature": 0.7,
    "top_p": 1.0,
    "max_tokens": 2048,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "stream": True,
    "system_prompt": "",
}

PROMPT_TEMPLATES: dict[str, str] = {
    "Explain simply": "Explain the following topic as if I were new to it, then give two concrete examples:\n\n",
    "Code review": "Review the following code for bugs, readability and performance. List issues by severity and suggest fixes:\n\n",
    "Summarize": "Summarize the following text in five bullet points and one sentence of takeaway:\n\n",
    "Compare options": "Compare the following options in a table (pros, cons, best for) and recommend one:\n\n",
    "Write tests": "Write thorough unit tests for the following code, covering edge cases:\n\n",
}
