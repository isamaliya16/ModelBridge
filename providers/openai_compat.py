"""Shared implementation for providers that speak the OpenAI Chat Completions protocol (OpenAI, Groq)."""
from __future__ import annotations

from typing import Any, ClassVar, Iterator

from providers.base_provider import (CAP_FREQ, CAP_PRES, CAP_SYSTEM, CAP_TEMPERATURE, CAP_TOP_P, BaseProvider,
                                     ChatMessage, GenerationParams, GenerationResult, ModelInfo, StreamChunk, Usage)


def _usage(obj: Any) -> Usage | None:
    if obj is None:
        return None
    u = Usage(getattr(obj, "prompt_tokens", None), getattr(obj, "completion_tokens", None),
              getattr(obj, "total_tokens", None))
    return u if u.reported else None


class OpenAICompatProvider(BaseProvider):
    request_stream_usage: ClassVar[bool] = False

    def _payload(self, messages: list[ChatMessage], model: ModelInfo, params: GenerationParams) -> dict:
        p = params.for_model(model)
        msgs = messages
        sys_msgs: list[dict] = []
        if p.system_prompt:
            sys_msgs = [{"role": "system", "content": p.system_prompt}]
        elif params.system_prompt and not model.supports(CAP_SYSTEM):
            msgs = self._fold_system(messages, params.system_prompt)
        body: dict[str, Any] = {"model": model.id,
                                "messages": sys_msgs + [{"role": m.role, "content": m.content} for m in msgs]}
        if p.temperature is not None:
            body["temperature"] = p.temperature
        if p.top_p is not None:
            body["top_p"] = p.top_p
        if p.max_tokens is not None:
            body["max_completion_tokens"] = p.max_tokens
        if p.frequency_penalty:
            body["frequency_penalty"] = p.frequency_penalty
        if p.presence_penalty:
            body["presence_penalty"] = p.presence_penalty
        return body

    def generate(self, messages, model, params) -> GenerationResult:
        body = self._payload(messages, model, params)
        with self._errors():
            resp = self._client.chat.completions.create(**body)
        choice = resp.choices[0] if resp.choices else None
        text = (choice.message.content or "") if choice else ""
        return GenerationResult(text, _usage(getattr(resp, "usage", None)), getattr(choice, "finish_reason", None))

    def stream(self, messages, model, params) -> Iterator[StreamChunk]:
        body = self._payload(messages, model, params)
        body["stream"] = True
        if self.request_stream_usage:
            body["stream_options"] = {"include_usage": True}
        with self._errors():
            events = self._client.chat.completions.create(**body)
            for ev in events:
                usage = _usage(getattr(ev, "usage", None)) or _usage(getattr(getattr(ev, "x_groq", None), "usage", None))
                choice = ev.choices[0] if getattr(ev, "choices", None) else None
                delta = (getattr(choice.delta, "content", None) or "") if choice else ""
                finish = getattr(choice, "finish_reason", None) if choice else None
                if delta or usage or finish:
                    yield StreamChunk(delta, usage, finish)
