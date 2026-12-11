"""Drives the real Streamlit app headlessly. Providers are swapped for fakes so no network is needed."""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import providers
from providers.base_provider import (BaseProvider, GenerationResult, ModelInfo, StreamChunk, Usage)
from utils.error_handler import ErrorKind, ProviderError

from pathlib import Path
APP = Path(__file__).resolve().parent.parent / "app.py"
CAPS = {"temperature": True, "top_p": True, "max_tokens": True, "system_prompt": True}


def make_fake(pid, label, fail_generate=False):
    class Fake(BaseProvider):
        id, calls = pid, []
        def _create_client(self, key, timeout, http): 
            if key.startswith("bad"):
                self.bad = True
            return None
        def capabilities_for(self, m): return CAPS, True, ""
        def list_models(self):
            if getattr(self, "bad", False):
                raise ProviderError(ErrorKind.AUTH, "invalid key")
            return [ModelInfo("m-one", "M One", pid, 1000, 500, True, CAPS), ModelInfo("m-two", "M Two", pid, capabilities=CAPS)]
        def generate(self, msgs, model, params):
            if fail_generate:
                raise ProviderError(ErrorKind.QUOTA, "no credits")
            return GenerationResult(f"{pid}:{model.id}:answer", Usage(5, 7, 12), "stop")
        def stream(self, msgs, model, params):
            Fake.calls.append([m.content for m in msgs])
            yield StreamChunk("Hello ")
            yield StreamChunk("```python\nprint(1)\n```", Usage(5, 7, 12), "stop")
    Fake.label = label
    return Fake


ALL_KEYS = {"OPENAI_API_KEY": "test-key-openai-1", "GEMINI_API_KEY": "test-key-gemini-1", "GROQ_API_KEY": "test-key-groq-123"}


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    """Factory: start the app with the given provider keys configured the way a user would (env / .env)."""
    def _make(keys=None):
        keys = ALL_KEYS if keys is None else keys
        monkeypatch.setenv("PLAYGROUND_DB_PATH", str(tmp_path / "app.db"))
        for v in ALL_KEYS:
            monkeypatch.delenv(v, raising=False)
        for k, v in keys.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setitem(providers.PROVIDER_CLASSES, "openai", make_fake("openai", "OpenAI"))
        monkeypatch.setitem(providers.PROVIDER_CLASSES, "gemini", make_fake("gemini", "Gemini"))
        monkeypatch.setitem(providers.PROVIDER_CLASSES, "groq", make_fake("groq", "Groq", fail_generate=True))
        st.cache_resource.clear()
        at = AppTest.from_file(str(APP), default_timeout=30)
        at.run()
        assert not at.exception, at.exception
        return at
    return _make


@pytest.fixture
def app(make_app):
    return make_app()


def generate(at, text):
    at.text_area(key="w_prompt").set_value(text)
    [b for b in at.button if b.label == "Generate"][0].click().run()
    assert not at.exception, at.exception


def goto(at, page):
    at.sidebar.radio(key="nav").set_value(page).run()
    assert not at.exception, (page, at.exception)


def test_keys_from_environment_connect_automatically_without_any_key_ui(app):
    assert all(app.session_state.connected.get(p) for p in ("openai", "gemini", "groq"))
    assert not app.sidebar.text_input and not [t for t in app.text_input if "key" in (t.label or "").lower()]
    assert app.sidebar.selectbox(key="w_model_openai").options == ["m-one", "m-two"]
    assert app.session_state.conn_info["openai"]["source"] == ".env / environment"


def test_manual_keys_in_python_file_take_priority(make_app, monkeypatch):
    from config import api_keys
    monkeypatch.setitem(api_keys.MANUAL_KEYS, "gemini", "manual-key-gemini-1")
    at = make_app({"OPENAI_API_KEY": "test-key-openai-1"})
    assert at.session_state.connected["gemini"]
    assert at.session_state.conn_info["gemini"]["source"] == "config/api_keys.py"
    assert not at.session_state.connected["groq"]


def test_no_keys_shows_setup_guide_not_chat(make_app):
    at = make_app({})
    assert not any(at.session_state.connected.values())
    assert any("Add an API key" in s.value for s in at.subheader)
    assert any("OPENAI_API_KEY" in c.value for c in at.code) and any("MANUAL_KEYS" in c.value for c in at.code)
    assert all(t.key != "w_prompt" for t in at.text_area)


def test_rejected_key_gives_friendly_message(make_app):
    at = make_app({"OPENAI_API_KEY": "bad-key-123456"})
    assert not at.session_state.connected["openai"]
    assert at.session_state.conn_info["openai"]["state"] == "error"
    assert any("rejected" in e.value for e in at.error)
    assert "bad-key" not in "".join(e.value for e in at.error)


def test_reload_keys_picks_up_a_newly_added_key(make_app, monkeypatch):
    at = make_app({"OPENAI_API_KEY": "test-key-openai-1"})
    assert not at.session_state.connected["groq"]
    monkeypatch.setenv("GROQ_API_KEY", "test-key-groq-123")
    [b for b in at.sidebar.button if b.label == "Reload API keys"][0].click().run()
    assert not at.exception and at.session_state.connected["groq"]


def test_empty_prompt_is_blocked(app):
    generate(app, "   ")
    assert any("Enter a prompt" in e.value for e in app.error)
    assert app.session_state.conversation_id is None


def test_full_chat_flow_persists_and_regenerates(app):
    generate(app, "first question")
    msgs = app.chat_message
    assert [m.name for m in msgs] == ["user", "assistant"]
    assert "Hello" in msgs[1].markdown[0].value
    cid = app.session_state.conversation_id
    assert cid and app.text_area(key="w_prompt").value == ""  # prompt cleared after sending
    app.run()
    assert len(app.chat_message) == 2  # history survives reruns
    generate(app, "second question")
    assert len(app.chat_message) == 4
    from components.state import get_ctx
    ctx = get_ctx()
    rows = ctx.conversations.messages(cid)
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"]
    assert rows[1]["usage_source"] == "provider" and rows[1]["total_tokens"] == 12 and rows[1]["model"] == "m-one"
    [b for b in app.button if b.label == "Regenerate"][0].click().run()
    assert not app.exception
    rows = ctx.conversations.messages(cid)
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"]
    assert ctx.usage.summary()["totals"]["success"] == 3


def test_failure_shows_friendly_error_and_logs_failed_request(app):
    app.sidebar.selectbox(key="w_provider").select("Groq  ●").run()
    app.session_state.params["stream"] = False
    app.run()
    generate(app, "hello")
    assert any("credits" in e.value or "quota" in e.value for e in app.error)
    from components.state import get_ctx
    assert get_ctx().usage.summary()["totals"]["failed"] == 1
    assert not [m for m in app.chat_message if m.name == "assistant"]


def test_every_page_loads_and_settings_persist_across_pages(app):
    app.sidebar.slider(key="w_p_temperature").set_value(1.3).run()
    for page in ("Compare", "Conversations", "Library", "Usage", "Diagnostics", "Playground"):
        goto(app, page)
    assert app.session_state.params["temperature"] == 1.3


def test_compare_runs_models_independently(app):
    goto(app, "Compare")
    app.sidebar.multiselect(key="w_cmp_models").set_value(["OpenAI · m-one", "Groq · m-one"]).run()
    app.text_area(key="w_cmp_prompt").set_value("compare me")
    [b for b in app.button if b.label == "Run comparison"][0].click().run()
    assert not app.exception, app.exception
    res = {i["label"]: i for i in app.session_state.cmp_results}
    assert res["OpenAI · m-one"]["status"] == "done" and "openai:m-one:answer" in res["OpenAI · m-one"]["text"]
    assert res["Groq · m-one"]["status"] == "error"   # one failing model does not break the other
    assert "provider-reported" in res["OpenAI · m-one"]["tokens"]


def test_usage_page_after_a_request(app):
    generate(app, "hi")
    goto(app, "Usage")
    assert any("Total requests" in m.label for m in app.metric)
