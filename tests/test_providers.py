"""Exercises the REAL OpenAI/Groq/Gemini SDKs against a simulated HTTP transport (no network, no keys)."""
import json

import httpx
import pytest

from providers.base_provider import ChatMessage, GenerationParams
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.openai_provider import OpenAIProvider
from utils.error_handler import ErrorKind, ProviderError

MSGS = [ChatMessage("user", "hi")]


def sse(events):
    return "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events).encode()


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def oa_completion(text="Hello", usage=True):
    d = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
    if usage:
        d["usage"] = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    return d


def oa_chunks(parts, usage_key="usage"):
    ev = [{"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
           "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in parts]
    ev.append({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    last = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
            "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}}
    return ev + [last, "[DONE]"]


# ---------------- OpenAI ----------------
def make_openai(handler):
    return OpenAIProvider("test-key-123456", http_client=client(handler))


def test_openai_lists_only_chat_models_and_infers_caps():
    def h(req):
        assert req.url.path.endswith("/models")
        ids = ["gpt-4o-mini", "text-embedding-3-small", "o3-mini", "whisper-1", "dall-e-3", "gpt-4o-audio-preview"]
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": i, "object": "model", "created": n, "owned_by": "openai"} for n, i in enumerate(ids)]})
    models = {m.id: m for m in make_openai(h).list_models()}
    assert set(models) == {"gpt-4o-mini", "o3-mini"}
    assert models["gpt-4o-mini"].supports("temperature")
    assert not models["o3-mini"].supports("temperature")


def test_openai_generate_omits_unsupported_params_for_reasoning_model():
    seen = {}
    def h(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=oa_completion())
    p = make_openai(h)
    m = p.fallback_model("o3-mini")
    res = p.generate(MSGS, m, GenerationParams(temperature=0.2, top_p=0.5, frequency_penalty=1, max_tokens=50, system_prompt="be brief"))
    assert res.text == "Hello" and res.usage.total_tokens == 5
    assert "temperature" not in seen and "top_p" not in seen and "frequency_penalty" not in seen
    assert seen["max_completion_tokens"] == 50
    assert seen["messages"][0] == {"role": "system", "content": "be brief"}


def test_openai_stream_collects_text_and_usage():
    def h(req):
        body = json.loads(req.content)
        assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
        return httpx.Response(200, content=sse(oa_chunks(["Hel", "lo"])), headers={"content-type": "text/event-stream"})
    p = make_openai(h)
    chunks = list(p.stream(MSGS, p.fallback_model("gpt-4o-mini"), GenerationParams()))
    assert "".join(c.text for c in chunks) == "Hello"
    assert [c.usage.total_tokens for c in chunks if c.usage] == [10]


@pytest.mark.parametrize("status,body,kind", [
    (401, {"error": {"message": "Incorrect API key provided: sk-abcdef1234567890", "code": "invalid_api_key"}}, ErrorKind.AUTH),
    (429, {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}, ErrorKind.QUOTA),
    (429, {"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}}, ErrorKind.RATE_LIMIT),
    (404, {"error": {"message": "The model `x` does not exist", "code": "model_not_found"}}, ErrorKind.MODEL_NOT_FOUND),
    (400, {"error": {"message": "Unsupported parameter: 'temperature' is not supported with this model."}}, ErrorKind.UNSUPPORTED_PARAM),
    (500, {"error": {"message": "server error"}}, ErrorKind.SERVER),
])
def test_openai_error_mapping(status, body, kind):
    p = make_openai(lambda req: httpx.Response(status, json=body))
    with pytest.raises(ProviderError) as ei:
        p.generate(MSGS, p.fallback_model("gpt-4o-mini"), GenerationParams())
    assert ei.value.kind == kind
    assert "sk-abcdef" not in ei.value.detail  # keys are scrubbed from messages


def test_network_error_and_timeout_mapping():
    def boom(req): raise httpx.ConnectError("no route")
    def slow(req): raise httpx.ReadTimeout("slow")
    for h, kind in ((boom, ErrorKind.NETWORK), (slow, ErrorKind.TIMEOUT)):
        p = make_openai(h)
        with pytest.raises(ProviderError) as ei:
            p.list_models()
        assert ei.value.kind == kind and ei.value.retryable


# ---------------- Groq ----------------
def make_groq(handler):
    return GroqProvider("gsk_test_123456", http_client=client(handler))


def test_groq_lists_filters_and_flags_inactive():
    def h(req):
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "llama-3.3-70b-versatile", "object": "model", "created": 2, "owned_by": "Meta", "active": True, "context_window": 131072},
            {"id": "whisper-large-v3", "object": "model", "created": 1, "owned_by": "OpenAI", "active": True, "context_window": 448},
            {"id": "old-model", "object": "model", "created": 0, "owned_by": "X", "active": False, "context_window": 8192}]})
    models = {m.id: m for m in make_groq(h).list_models()}
    assert set(models) == {"llama-3.3-70b-versatile", "old-model"}
    assert models["llama-3.3-70b-versatile"].context_window == 131072
    assert models["old-model"].deprecated and not models["llama-3.3-70b-versatile"].deprecated
    assert not models["old-model"].supports("frequency_penalty")


def test_groq_stream_reads_x_groq_usage_and_skips_stream_options():
    def h(req):
        body = json.loads(req.content)
        assert "stream_options" not in body and "frequency_penalty" not in body
        ev = oa_chunks(["A", "B"])[:-2]
        ev.append({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "x_groq": {"usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}})
        return httpx.Response(200, content=sse(ev + ["[DONE]"]), headers={"content-type": "text/event-stream"})
    p = make_groq(h)
    chunks = list(p.stream(MSGS, p.fallback_model("llama-3.3-70b-versatile"), GenerationParams(frequency_penalty=1.0)))
    assert "".join(c.text for c in chunks) == "AB"
    assert any(c.usage and c.usage.total_tokens == 3 for c in chunks)


def test_groq_auth_error():
    p = make_groq(lambda r: httpx.Response(401, json={"error": {"message": "Invalid API Key", "type": "invalid_request_error", "code": "invalid_api_key"}}))
    with pytest.raises(ProviderError) as ei:
        p.validate()
    assert ei.value.kind == ErrorKind.AUTH


# ---------------- Gemini ----------------
def make_gemini(handler):
    return GeminiProvider("AIzaFakeKey1234567890abcdef", http_client=client(handler))


def gem_resp(text, usage=True):
    d = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}
    if usage:
        d["usageMetadata"] = {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 12, "thoughtsTokenCount": 4}
    return d


def test_gemini_lists_only_generate_content_models():
    def h(req):
        return httpx.Response(200, json={"models": [
            {"name": "models/gemini-2.5-flash", "displayName": "Gemini 2.5 Flash", "inputTokenLimit": 1048576,
             "outputTokenLimit": 65536, "supportedGenerationMethods": ["generateContent", "countTokens"]},
            {"name": "models/text-embedding-004", "displayName": "Emb", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-2.5-flash-preview-tts", "displayName": "TTS", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemma-3-27b-it", "displayName": "Gemma", "inputTokenLimit": 131072, "outputTokenLimit": 8192,
             "supportedGenerationMethods": ["generateContent"]}]})
    models = {m.id: m for m in make_gemini(h).list_models()}
    assert set(models) == {"gemini-2.5-flash", "gemma-3-27b-it"}
    f = models["gemini-2.5-flash"]
    assert (f.name, f.context_window, f.max_output_tokens) == ("Gemini 2.5 Flash", 1048576, 65536)
    assert not models["gemma-3-27b-it"].supports("system_prompt")


def test_gemini_generate_payload_and_usage():
    seen = {}
    def h(req):
        seen.update(json.loads(req.content)); seen["path"] = req.url.path
        assert req.headers.get("x-goog-api-key") and "key=" not in str(req.url)
        return httpx.Response(200, json=gem_resp("Hi there"))
    p = make_gemini(h)
    res = p.generate([ChatMessage("user", "a"), ChatMessage("assistant", "b"), ChatMessage("user", "c")],
                     p.fallback_model("gemini-2.5-flash"), GenerationParams(max_tokens=77, system_prompt="sys"))
    assert res.text == "Hi there" and res.finish_reason == "STOP"
    assert res.usage.prompt_tokens == 5 and res.usage.total_tokens == 12 and res.usage.completion_tokens == 7  # includes thinking tokens
    assert seen["path"].endswith("models/gemini-2.5-flash:generateContent")
    assert [c["role"] for c in seen["contents"]] == ["user", "model", "user"]
    assert seen["generationConfig"]["maxOutputTokens"] == 77
    assert seen["systemInstruction"]["parts"][0]["text"] == "sys"
    assert "frequencyPenalty" not in seen["generationConfig"]


def test_gemini_gemma_folds_system_prompt():
    seen = {}
    def h(req):
        seen.update(json.loads(req.content)); return httpx.Response(200, json=gem_resp("ok"))
    p = make_gemini(h)
    p.generate(MSGS, p.fallback_model("gemma-3-27b-it"), GenerationParams(system_prompt="SYS"))
    assert "systemInstruction" not in seen
    assert seen["contents"][0]["parts"][0]["text"].startswith("SYS")


def test_gemini_stream():
    def h(req):
        assert req.url.path.endswith(":streamGenerateContent")
        return httpx.Response(200, content=sse([gem_resp("Hel", False), gem_resp("lo")]), headers={"content-type": "text/event-stream"})
    p = make_gemini(h)
    chunks = list(p.stream(MSGS, p.fallback_model("gemini-2.5-flash"), GenerationParams()))
    assert "".join(c.text for c in chunks) == "Hello"
    assert chunks[-1].usage.total_tokens == 12


@pytest.mark.parametrize("status,msg,kind", [
    (400, "API key not valid. Please pass a valid API key.", ErrorKind.AUTH),
    (429, "Resource has been exhausted (e.g. check quota).", ErrorKind.RATE_LIMIT),
    (404, "models/foo is not found for API version v1beta", ErrorKind.MODEL_NOT_FOUND),
    (503, "The model is overloaded.", ErrorKind.SERVER),
    (403, "Permission denied", ErrorKind.PERMISSION),
])
def test_gemini_error_mapping(status, msg, kind):
    p = make_gemini(lambda r: httpx.Response(status, json={"error": {"code": status, "message": msg, "status": "X"}}))
    with pytest.raises(ProviderError) as ei:
        p.generate(MSGS, p.fallback_model("gemini-2.5-flash"), GenerationParams())
    assert ei.value.kind == kind
