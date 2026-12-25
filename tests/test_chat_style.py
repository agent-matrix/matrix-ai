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
