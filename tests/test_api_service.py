import pytest

from config.settings import get_settings
from providers.base_provider import ChatMessage, GenerationParams, GenerationResult, ModelInfo, StreamChunk, Usage
from services.api_service import call_with_retry, stream_with_retry
from services.chat_service import ChatRun, ChatService
from services.model_service import ModelService
from utils.error_handler import ErrorKind, ProviderError
from utils.security import redact


def err(kind, **kw):
    return ProviderError(kind, "x", **kw)


def test_retries_then_succeeds_with_exponential_delays():
    calls, delays = [], []
    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise err(ErrorKind.SERVER)
        return "ok"
    assert call_with_retry(fn, base_delay=1.0, sleep=delays.append) == "ok"
    assert len(calls) == 3 and 1.0 <= delays[0] < 1.3 and 2.0 <= delays[1] < 2.6


@pytest.mark.parametrize("kind", [ErrorKind.AUTH, ErrorKind.QUOTA, ErrorKind.MODEL_NOT_FOUND, ErrorKind.UNSUPPORTED_PARAM,
                                  ErrorKind.BAD_REQUEST, ErrorKind.PERMISSION])
def test_non_retryable_errors_are_not_retried(kind):
    calls = []
    def fn():
        calls.append(1); raise err(kind)
    with pytest.raises(ProviderError):
        call_with_retry(fn, sleep=lambda s: None)
    assert len(calls) == 1


def test_gives_up_after_max_attempts():
    calls = []
    def fn():
        calls.append(1); raise err(ErrorKind.RATE_LIMIT)
    with pytest.raises(ProviderError) as ei:
        call_with_retry(fn, max_attempts=3, sleep=lambda s: None)
    assert len(calls) == 3 and ei.value.kind == ErrorKind.RATE_LIMIT


def test_long_retry_after_is_not_waited_out():
    calls = []
    def fn():
        calls.append(1); raise err(ErrorKind.RATE_LIMIT, retry_after=3600)
    with pytest.raises(ProviderError):
        call_with_retry(fn, sleep=lambda s: pytest.fail("must not sleep"))
    assert len(calls) == 1


def test_stream_retry_only_before_first_chunk():
    n = {"i": 0}
    def factory():
        n["i"] += 1
        if n["i"] == 1:
            raise err(ErrorKind.NETWORK)
        yield "a"; yield "b"
    assert list(stream_with_retry(factory, sleep=lambda s: None)) == ["a", "b"] and n["i"] == 2

    def mid_fail():
        yield "a"; raise err(ErrorKind.NETWORK)
    got = []
    with pytest.raises(ProviderError):
        for x in stream_with_retry(mid_fail, sleep=lambda s: None):
            got.append(x)
    assert got == ["a"]  # not replayed (would duplicate text)


# ---- chat service with a fake provider ----
class Fake:
    id, label = "fake", "Fake"
    def __init__(self, behaviour): self.behaviour = behaviour
    def generate(self, m, model, p): return self.behaviour()
    def stream(self, m, model, p):
        r = self.behaviour()
        yield StreamChunk(r.text[:2]); yield StreamChunk(r.text[2:], r.usage, "stop")


MODEL = ModelInfo("fm", "fm", "fake", capabilities={"temperature": True, "max_tokens": True, "system_prompt": True})


@pytest.fixture
def chat(tmp_path, monkeypatch):
    from database.conversation_repository import ConversationRepository
    from database.db import Database
    from database.usage_repository import UsageRepository
    from services.usage_service import UsageService
    monkeypatch.setenv("RETRY_BASE_DELAY", "0")
    db = Database(tmp_path / "t.db")
    s = get_settings()
    return ChatService(ConversationRepository(db), UsageService(UsageRepository(db)), s), db


@pytest.mark.parametrize("stream", [True, False])
def test_chat_success_persists_and_logs(chat, stream):
    svc, db = chat
    prov = Fake(lambda: GenerationResult("hello", Usage(3, 2, 5), "stop"))
    cid = svc.conversations.create("t")
    run = ChatRun()
    text = "".join(svc.iter_chat(prov, MODEL, [ChatMessage("user", "hi")], GenerationParams(stream=stream), run))
    assert text == "hello" and run.error is None
    svc.finish(run, provider=prov, model=MODEL, params=GenerationParams(), prompt_text="hi", conversation_id=cid)
    msg = svc.conversations.messages(cid)[0]
    assert (msg["content"], msg["total_tokens"], msg["usage_source"]) == ("hello", 5, "provider")
    t = svc.usage.summary()["totals"]
    assert t["success"] == 1 and t["tokens"]["provider"]["total"] == 5


def test_missing_usage_is_labelled_estimated(chat):
    svc, _ = chat
    prov = Fake(lambda: GenerationResult("x" * 40, None, "stop"))
    run = ChatRun()
    list(svc.iter_chat(prov, MODEL, [ChatMessage("user", "hi")], GenerationParams(stream=False), run))
    svc.finish(run, provider=prov, model=MODEL, params=GenerationParams(), prompt_text="y" * 8)
    t = svc.usage.summary()["totals"]["tokens"]
    assert "provider" not in t and t["estimated"] == {"prompt": 2, "completion": 10, "total": 12}


def test_failure_is_captured_not_raised_and_not_saved(chat):
    svc, _ = chat
    def boom(): raise ProviderError(ErrorKind.AUTH, "bad key")
    prov, cid, run = Fake(boom), svc.conversations.create(), ChatRun()
    assert list(svc.iter_chat(prov, MODEL, [], GenerationParams(stream=False), run)) == []
    assert run.error.kind == ErrorKind.AUTH
    svc.finish(run, provider=prov, model=MODEL, params=GenerationParams(), prompt_text="p", conversation_id=cid)
    assert svc.conversations.messages(cid) == []
    assert svc.usage.summary()["totals"]["failed"] == 1


def test_empty_response_reports_token_limit_hint(chat):
    svc, _ = chat
    prov, run = Fake(lambda: GenerationResult("", None, "length")), ChatRun()
    list(svc.iter_chat(prov, MODEL, [], GenerationParams(stream=False), run))
    assert run.error.kind == ErrorKind.EMPTY_RESPONSE and "output-token limit" in run.error.user_message


def test_compare_isolates_failures(chat):
    svc, _ = chat
    from services.chat_service import CompareJob
    def boom(): raise ProviderError(ErrorKind.QUOTA, "no credit")
    jobs = [CompareJob(Fake(lambda: GenerationResult("ok", None, "stop")), MODEL, [], GenerationParams()),
            CompareJob(Fake(boom), MODEL, [], GenerationParams())]
    res = dict(svc.compare(jobs))
    assert res[0].error is None and res[0].text == "ok" and res[1].error.kind == ErrorKind.QUOTA


def test_validate_request():
    v = ChatService.validate_request
    assert v(None, MODEL, None, "hi").kind == ErrorKind.NOT_CONNECTED
    assert v(Fake(None), MODEL, None, "  ").kind == ErrorKind.EMPTY_PROMPT
    assert v(Fake(None), None, None, "hi").kind == ErrorKind.MODEL_NOT_FOUND
    assert v(Fake(None), MODEL, None, "hi") is None


def test_model_service_fallback_only_on_non_auth_failures():
    class P:
        id = "openai"
        def __init__(self, e): self.e = e
        def list_models(self): raise self.e
        def fallback_model(self, mid): return ModelInfo(mid, mid, "openai", source="fallback")
    svc = ModelService(max_attempts=1)
    net = svc.get(P(err(ErrorKind.NETWORK)), {})
    assert net.source == "fallback" and net.models and net.error.kind == ErrorKind.NETWORK
    auth = svc.get(P(err(ErrorKind.AUTH)), {})
    assert auth.models == [] and auth.error.kind == ErrorKind.AUTH


def test_redaction():
    s = redact("fail sk-abcdefghijkl1234 and AIzaSyA1234567890abcdefghij and gsk_abcdefgh1234 ?key=SECRET1&x=1")
    assert "abcdefghijkl" not in s and "AIza" not in s and "gsk_" not in s and "SECRET1" not in s


def test_network_errors_classified_regardless_of_http_library():
    from utils.error_handler import from_exception

    class TransportError(Exception): ...      # mimics httpx / httpx2 hierarchies
    class ConnectError(TransportError): ...
    class ReadTimeout(Exception): ...
    ReadTimeout.__name__ = "TimeoutException"
    assert from_exception("p", ConnectError("dns")).kind == ErrorKind.NETWORK
    assert from_exception("p", ReadTimeout("slow")).kind == ErrorKind.TIMEOUT
