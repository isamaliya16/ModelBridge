from __future__ import annotations

import re
from typing import Any

from groq import Groq

from providers.base_provider import CAP_FREQ, CAP_MAX_TOKENS, CAP_PRES, CAP_SYSTEM, CAP_TEMPERATURE, CAP_TOP_P, ModelInfo
from providers.openai_compat import OpenAICompatProvider

_EXCLUDE = re.compile(r"whisper|tts|playai|orpheus|guard|embed")


class GroqProvider(OpenAICompatProvider):
    id = "groq"
    label = "Groq"

    def _create_client(self, api_key: str, timeout: float, http_client: Any):
        return Groq(api_key=api_key, timeout=timeout, max_retries=0, http_client=http_client)

    def capabilities_for(self, model_id: str):
        # Groq documents penalties as unsupported on most models, so they are not exposed.
        caps = {CAP_TEMPERATURE: True, CAP_TOP_P: True, CAP_FREQ: False, CAP_PRES: False, CAP_SYSTEM: True,
                CAP_MAX_TOKENS: True}
        return caps, True, "Frequency/presence penalties are not exposed for Groq."

    def list_models(self) -> list[ModelInfo]:
        with self._errors():
            raw = list(self._client.models.list().data)
        out = []
        for m in sorted(raw, key=lambda x: getattr(x, "created", 0) or 0, reverse=True):
            if _EXCLUDE.search(m.id):
                continue
            extra = getattr(m, "model_extra", None) or {}
            caps, streaming, note = self.capabilities_for(m.id)
            max_out = getattr(m, "max_completion_tokens", None) or extra.get("max_completion_tokens")
            active = getattr(m, "active", True)
            out.append(ModelInfo(m.id, m.id, self.id, context_window=getattr(m, "context_window", None),
                                 max_output_tokens=max_out, supports_streaming=streaming, capabilities=caps,
                                 description=f"Owned by {getattr(m, 'owned_by', 'unknown')}", notes=note,
                                 deprecated=active is False))
        return out
