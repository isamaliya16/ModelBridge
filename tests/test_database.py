from database.conversation_repository import ConversationRepository
from database.db import Database
from database.library_repository import LibraryRepository
from database.usage_repository import UsageRepository
from providers.base_provider import Usage


def test_conversation_lifecycle_and_persistence(tmp_path):
    path = tmp_path / "c.db"
    repo = ConversationRepository(Database(path))
    cid = repo.create("First")
    repo.add_message(cid, "user", "hello")
    repo.add_message(cid, "assistant", "hi", provider="openai", model="gpt", latency_ms=12.5,
                     usage=Usage(1, 2, 3), usage_source="provider", params={"temperature": 0.5})
    # a brand-new Database object over the same file still sees the data (survives restarts)
    repo2 = ConversationRepository(Database(path))
    msgs = repo2.messages(cid)
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["total_tokens"] == 3
    assert repo2.list()[0]["message_count"] == 2
    repo2.rename(cid, "Renamed")
    assert repo2.get(cid)["title"] == "Renamed"
    assert repo2.delete_last_assistant_message(cid) is True
    assert repo2.delete_last_assistant_message(cid) is False  # last is now the user turn
    repo2.clear_messages(cid)
    assert repo2.messages(cid) == []
    repo2.delete(cid)
    assert repo2.get(cid) is None


def test_delete_conversation_cascades_messages(tmp_path):
    db = Database(tmp_path / "c.db")
    repo = ConversationRepository(db)
    cid = repo.create()
    repo.add_message(cid, "user", "x")
    repo.delete(cid)
    with db.connection() as c:
        assert c.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_usage_aggregation_separates_sources(tmp_path):
    repo = UsageRepository(Database(tmp_path / "u.db"))
    base = dict(mode="chat", error_kind=None)
    repo.log(provider="openai", model="a", status="success", latency_ms=100, prompt_tokens=1, completion_tokens=2, total_tokens=3, usage_source="provider", **base)
    repo.log(provider="openai", model="a", status="success", latency_ms=300, prompt_tokens=4, completion_tokens=4, total_tokens=8, usage_source="estimated", **base)
    repo.log(provider="groq", model="b", status="error", latency_ms=5, prompt_tokens=None, completion_tokens=None, total_tokens=None, usage_source=None, mode="chat", error_kind="auth")
    t = repo.totals()
    assert (t["total"], t["success"], t["failed"]) == (3, 2, 1) and t["avg_latency_ms"] == 200
    assert t["tokens"]["provider"]["total"] == 3 and t["tokens"]["estimated"]["total"] == 8
    by_model = {r["model"]: r for r in repo.grouped(True)}
    assert by_model["a"]["tokens_reported"] == 3 and by_model["a"]["tokens_estimated"] == 8
    repo.clear()
    assert repo.totals()["total"] == 0


def test_library_prompts_favorites_recents(tmp_path):
    lib = LibraryRepository(Database(tmp_path / "l.db"))
    pid = lib.add_prompt("T", "body")
    assert lib.prompts()[0]["content"] == "body"
    lib.delete_prompt(pid)
    assert lib.prompts() == []
    assert lib.toggle_favorite("openai", "m") is True and ("openai", "m") in lib.favorites()
    assert lib.toggle_favorite("openai", "m") is False
    lib.touch_recent("openai", "m1"); lib.touch_recent("groq", "m2"); lib.touch_recent("openai", "m1")
    assert lib.recents()[0] == ("openai", "m1") and len(lib.recents()) == 2
