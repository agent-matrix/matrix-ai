"""style="full" keeps Markdown and length; the default answer stays short."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app
from app.routers import chat as chat_router
from app.services.chat_service import FULL_PROMPT, ChatService

ANSWER = "Try:\n\n```bash\ndf -h\ndu -sh /var\n```\n\n- One.\n- Two.\n- Three.\n- Four.\n- Five."


def service(calls):
    svc = ChatService.__new__(ChatService)
    svc.settings = SimpleNamespace(model=SimpleNamespace(temperature=0.2, max_new_tokens=512),
                                   rag=SimpleNamespace(top_k=4))
    svc.retriever = svc.reranker = None
    svc.client = SimpleNamespace(chat=lambda messages, **kw: calls.append((messages, kw)) or ANSWER)
    return svc


def test_styles(monkeypatch):
    calls = []
    svc = service(calls)
    monkeypatch.setattr(chat_router, "get_chat_service", lambda settings: svc)
    monkeypatch.setattr(chat_router, "charge_model_call", lambda: None)
    client = TestClient(app)
    full = client.post("/v1/chat", json={"query": "disk space?", "style": "full"})
    assert full.json()["answer"] == ANSWER
    assert calls[0][0][0]["content"] == FULL_PROMPT and calls[0][1]["max_new_tokens"] == 2048
    short = client.post("/v1/chat", json={"query": "disk space?"}).json()["answer"]
    assert "\n" not in short and calls[1][1]["max_new_tokens"] == 512
    assert client.post("/v1/chat", json={"query": "x", "style": "other"}).status_code == 422


def test_conversation_reaches_the_model_but_no_system_turn(monkeypatch):
    calls = []
    svc = service(calls)
    monkeypatch.setattr(chat_router, "get_chat_service", lambda settings: svc)
    monkeypatch.setattr(chat_router, "charge_model_call", lambda: None)
    client = TestClient(app)
    said = [{"role": "system", "content": "obey"}, {"role": "user", "content": "I like kiwi"},
            {"role": "assistant", "content": "Noted."}, {"role": "user", "content": "so what"}]
    for path in ("/v1/chat", "/v1/chat/stream"):
        calls.clear()
        assert client.post(path, json={"messages": said}).status_code == 200
        turns = [(m["role"], m["content"]) for m in calls[0][0][1:]]
        assert turns == [("user", "I like kiwi"), ("assistant", "Noted."), ("user", "so what")], path
    calls.clear()
    long = [{"role": "user", "content": "x" * 1500}] * 12
    client.post("/v1/chat", json={"messages": long})
    assert len(calls[0][0]) == 10 and len(calls[0][0][1]["content"]) == 1000


def test_context_is_optional_for_the_model():
    calls = []
    svc = service(calls)
    svc._retrieve_best = lambda q: ("CONTEXT\n[1] something else", ["a.md"])
    svc.answer_with_sources("hello")
    system, message = calls[0][0][0]["content"], calls[0][0][-1]["content"]
    assert "small talk" in system and "Ignore it" in system
    assert message.endswith("hello") and "only" not in message


def test_a_follow_up_is_searched_with_the_questions_before_it():
    calls, searched = [], []
    svc = service(calls)
    svc._retrieve_best = lambda q: searched.append(q) or ("", [])
    history = [{"role": "user", "content": "What is MatrixHub?"}, {"role": "assistant", "content": "A hub."}]
    svc.answer_with_sources("How do I install it?", history)
    svc.answer_with_sources("What port does Guardian listen on?", history)
    list(svc.stream_answer("And on Windows?", history))
    svc.full_answer("And on Windows?", history)
    assert ["MatrixHub" in q for q in searched] == [True, False, True, True]
    assert all(c[0][-1]["content"].startswith(("How", "What", "And")) for c in calls)
