from __future__ import annotations

import re
from typing import Any, Iterator

from google import genai
from google.genai import types

from providers.base_provider import (CAP_FREQ, CAP_MAX_TOKENS, CAP_PRES, CAP_SYSTEM, CAP_TEMPERATURE, CAP_TOP_P,
                                     BaseProvider, ChatMessage, GenerationParams, GenerationResult, ModelInfo,
                                     StreamChunk, Usage)

_EXCLUDE = re.compile(r"tts|image|live|audio|embedding|robotics|computer-use|imagen|veo|aqa|learnlm")


def _usage(meta: Any) -> Usage | None:
    if meta is None:
        return None
    prompt = getattr(meta, "prompt_token_count", None)
    total = getattr(meta, "total_token_count", None)
    completion = getattr(meta, "candidates_token_count", None)
    if total is not None and prompt is not None:  # include "thinking" tokens in the completion side
        completion = total - prompt
    u = Usage(prompt, completion, total)
    return u if u.reported else None


class GeminiProvider(BaseProvider):
    id = "gemini"
    label = "Google Gemini"

    def _create_client(self, api_key: str, timeout: float, http_client: Any):
        opts = types.HttpOptions(timeout=int(timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1),
                                 httpx_client=http_client)
        return genai.Client(api_key=api_key, http_options=opts)

    def capabilities_for(self, model_id: str):
        gemma = "gemma" in model_id
        caps = {CAP_TEMPERATURE: True, CAP_TOP_P: True, CAP_MAX_TOKENS: True, CAP_SYSTEM: not gemma,
                CAP_FREQ: False, CAP_PRES: False}
        return caps, True, "Penalty settings are not exposed because Gemini support varies by model."

    def list_models(self) -> list[ModelInfo]:
        with self._errors():
            raw = list(self._client.models.list(config={"page_size": 100}))
        out = []
        for m in raw:
            actions = m.supported_actions or []
            mid = (m.name or "").removeprefix("models/")
            if "generateContent" not in actions or _EXCLUDE.search(mid):
                continue
            caps, streaming, note = self.capabilities_for(mid)
            out.append(ModelInfo(mid, m.display_name or mid, self.id, context_window=m.input_token_limit,
                                 max_output_tokens=m.output_token_limit, supports_streaming=streaming,
                                 capabilities=caps, description=(m.description or "")[:240], notes=note))
        return sorted(out, key=lambda x: x.id)

    def _request(self, messages: list[ChatMessage], model: ModelInfo, params: GenerationParams):
        p = params.for_model(model)
        msgs = messages
        if params.system_prompt and not model.supports(CAP_SYSTEM):
            msgs = self._fold_system(messages, params.system_prompt)
        contents = [types.Content(role="user" if m.role == "user" else "model",
                                  parts=[types.Part.from_text(text=m.content)]) for m in msgs]
        cfg = types.GenerateContentConfig(system_instruction=p.system_prompt or None, temperature=p.temperature,
                                          top_p=p.top_p, max_output_tokens=p.max_tokens)
        return dict(model=model.id, contents=contents, config=cfg)

    @staticmethod
    def _finish(resp: Any) -> str | None:
        cands = getattr(resp, "candidates", None) or []
        reason = getattr(cands[0], "finish_reason", None) if cands else None
        if reason is None:
            fb = getattr(resp, "prompt_feedback", None)
            reason = getattr(fb, "block_reason", None)
        return getattr(reason, "name", None) or (str(reason) if reason else None)

    @staticmethod
    def _text(resp: Any) -> str:
        cands = getattr(resp, "candidates", None) or []
        parts = getattr(getattr(cands[0], "content", None), "parts", None) or [] if cands else []
        return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))

    def generate(self, messages, model, params) -> GenerationResult:
        req = self._request(messages, model, params)
        with self._errors():
            resp = self._client.models.generate_content(**req)
        return GenerationResult(self._text(resp), _usage(resp.usage_metadata), self._finish(resp))

    def stream(self, messages, model, params) -> Iterator[StreamChunk]:
        req = self._request(messages, model, params)
        with self._errors():
            for chunk in self._client.models.generate_content_stream(**req):
                text, usage, finish = self._text(chunk), _usage(chunk.usage_metadata), self._finish(chunk)
                if text or usage or finish:
                    yield StreamChunk(text, usage, finish)
