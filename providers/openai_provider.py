from __future__ import annotations

import re
from typing import Any

from openai import OpenAI

from providers.base_provider import (CAP_FREQ, CAP_MAX_TOKENS, CAP_PRES, CAP_SYSTEM, CAP_TEMPERATURE, CAP_TOP_P,
                                     ModelInfo)
from providers.openai_compat import OpenAICompatProvider

_EXCLUDE = re.compile(r"embed|whisper|tts|dall-e|image|audio|realtime|transcribe|moderation|davinci|babbage|instruct|"
                      r"search|codex|computer-use|sora|-pro\b|deep-research|speech|vision-preview")
_CHAT = re.compile(r"^(ft:)?(gpt-|chatgpt-|o\d)")


class OpenAIProvider(OpenAICompatProvider):
    id = "openai"
    label = "OpenAI"
    request_stream_usage = True

    def _create_client(self, api_key: str, timeout: float, http_client: Any):
        # max_retries=0: retries are handled once, centrally, by services.api_service
        return OpenAI(api_key=api_key, timeout=timeout, max_retries=0, http_client=http_client)

    def capabilities_for(self, model_id: str):
        base = model_id.split(":")[1] if model_id.startswith("ft:") and ":" in model_id else model_id
        reasoning = bool(re.match(r"^(o\d|gpt-5)", base)) and "chat" not in base
        legacy_reasoning = base.startswith(("o1-mini", "o1-preview"))
        caps = {CAP_TEMPERATURE: not reasoning, CAP_TOP_P: not reasoning, CAP_FREQ: not reasoning,
                CAP_PRES: not reasoning, CAP_SYSTEM: not legacy_reasoning, CAP_MAX_TOKENS: True}
        note = ("Reasoning model: sampling settings are not supported; the token limit includes reasoning tokens. "
                if reasoning else "") + "Capabilities are inferred from the model ID (OpenAI's list API does not report them)."
        return caps, not base.startswith("o1-preview"), note

    def list_models(self) -> list[ModelInfo]:
        with self._errors():
            raw = list(self._client.models.list())
        out = []
        for m in sorted(raw, key=lambda x: getattr(x, "created", 0) or 0, reverse=True):
            if not _CHAT.match(m.id) or _EXCLUDE.search(m.id):
                continue
            caps, streaming, note = self.capabilities_for(m.id)
            out.append(ModelInfo(m.id, m.id, self.id, supports_streaming=streaming, capabilities=caps,
                                 description=f"Owned by {getattr(m, 'owned_by', 'unknown')}", notes=note))
        return out
