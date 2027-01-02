"""No gateway, grants, deployment, provider requests or model downloads."""

import json
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.deps import get_settings
from app.routers import chat, deliberate
from app.services import grounding

GOAL = {"goal": "Check voice", "capabilities": ["voice.read"]}
PICK = {"entity_id": "voice-id", "capability": "voice.read", "uncertainty": 0.2}


def profile(term):
    return dict(
        term=term,
        capability=f"{term}.read",
        runtime="python-3.12",
        proof_ref=f"proof:{term}",
        verifier="independent-reader",
        criterion="Exact response",
        release=dict(
            publisher="io.example",
            product_id=term,
            version="1.0.0",
            transport="stdio",
            artifact_digest="sha256:" + "a" * 64,
        ),
    )


def hit(term):
    spec = profile(term)
    return dict(
        id=term + "-id",
        version="1.0.0",
        type="mcp_server",
        capabilities=[spec["capability"]],
        evidence=dict(
            status="verified",
            release=spec["release"],
            proof_ref=spec["proof_ref"],
            runtime=spec["runtime"],
            checked_at="2025-01-01T00:00:00Z",
            expires_at="2100-01-01T00:00:00Z",
        ),
    )


@pytest.fixture
def service(monkeypatch):
    cfg = Settings(
        matrixhub={
            "base_url": "https://catalog.invalid",
            "read_profiles": [profile("voice"), profile("github")],
        }
    )
    api = FastAPI()
    api.include_router(chat.router, prefix="/v1")
    api.include_router(deliberate.router, prefix="/v2")
    api.dependency_overrides[get_settings] = lambda: cfg
    monkeypatch.setattr(deliberate, "get_settings", lambda: cfg)
    monkeypatch.setattr(deliberate, "charge_model_call", lambda: None)
    monkeypatch.setattr(chat, "charge_model_call", lambda: None)
    monkeypatch.setattr(
        chat, "get_chat_service", Mock(side_effect=AssertionError("unexpected fallback"))
    )
    hub = Mock(spec_set=["get"])
    hub.get = AsyncMock(return_value={"items": [hit("voice")]})
    model = AsyncMock(return_value=json.dumps({"candidates": [PICK]}))
    monkeypatch.setattr(grounding, "MatrixHubClient", lambda settings: hub)
    monkeypatch.setattr(grounding.MatrixLLMClient, "chat", model)
    return TestClient(api), hub.get, model, cfg


def test_filter_before_rank_and_link_proof(service):
    client, get, model, _ = service
    model.return_value = json.dumps(
        {"candidates": [dict(PICK, entity_id="other", uncertainty=0), PICK]}
    )
    bad = dict(hit("voice"), id="other", score_final=1)
    bad["evidence"]["status"] = "stale"
    get.return_value = {"items": [bad, hit("voice")]}
    response = client.post("/v2/deliberate", json=GOAL)
    assert response.status_code == 200
    result = response.json()
    plan = result["selected"]
    assert plan["steps"][0]["capability"] == "voice.read"
    assert plan["steps"][0]["verifiers"] == ["independent-reader"]
    assert "evidence" not in plan and "evidence" not in plan["steps"][0]
    assert "other" not in model.await_args.args[0][-1]["content"]
    link = result["evidence_by_plan"][plan["plan_id"]]["s1"]
    assert (
        link["proof_ref"] == "proof:voice"
        and link["revision"] == link["release"]["artifact_digest"]
    )
    assert link["expires_at"] and get.await_count == 2


@pytest.mark.parametrize(
    "proposal",
    [
        {"entity_id": "invented"},
        {"capability": "unknown.read"},
        {"step": "install"},
        {"uncertainty": -1},
        {"prerequisites": ["secret"]},
        {"risk": "high"},
    ],
)
def test_model_cannot_add_authority(service, proposal):
    client, _, model, _ = service
    model.return_value = json.dumps({"candidates": [{**PICK, **proposal}]})
    result = client.post("/v2/deliberate", json=GOAL)
    assert result.status_code == 422 and "selected" not in result.json()


@pytest.mark.parametrize(
    "change",
    [
        {"status": "failed"},
        {"status": "untested"},
        {"status": "uncertain"},
        {"status": "stale"},
        {"expires_at": "2025-01-01T00:00:00Z"},
        {"checked_at": "2099-01-01T00:00:00Z"},
        {"expires_at": "2099-01-01"},
        {"runtime": "other"},
        {"proof_ref": "proof:invented"},
        {"release": dict(profile("voice")["release"], transport="sse")},
        {"release": dict(profile("voice")["release"], artifact_digest="sha256:" + "c" * 64)},
    ],
)
def test_current_approved_exact_match_only(service, change):
    client, get, model, _ = service
    get.return_value["items"][0]["evidence"].update(change)
    response = client.post("/v2/deliberate", json=GOAL)
    assert response.json()["detail"]["code"] == "no_current_proof"
    model.assert_not_awaited()


def test_unresolved_and_ambiguous(service):
    client, get, model, _ = service
    for extra, code in [
        ({"context": [{"requires": ["auth"]}]}, "unresolved_prerequisites"),
        ({"capabilities": []}, "unsupported_capability"),
        ({"goal": "voice and github"}, "ambiguous_capability"),
        ({"goal": "maps"}, "unsupported_capability"),
    ]:
        assert (
            client.post("/v2/deliberate", json={**GOAL, **extra}).json()["detail"]["code"] == code
        )
    assert "single capability" in client.get("/v1/chat?query=voice+github").json()["answer"]
    get.assert_not_awaited()
    model.assert_not_awaited()


def test_chat_and_stream_only_send_fixed_query(service):
    client, get, model, _ = service
    for term in ("voice", "github"):
        get.return_value = {"items": [hit(term)]}
        req = {"query": f"Which server is best for {term}? private text"}
        payload = client.post("/v1/chat", json=req).json()
        assert set(payload) == {"answer", "sources"}
        assert f"io.example/{term}" in payload["answer"]
        assert payload["sources"] == [f"https://catalog.invalid/catalog/entities/{term}-id"]
        stream = client.post("/v1/chat/stream", json=req)
        assert payload["answer"] in stream.text and "[DONE]" in stream.text
        target = urlsplit(get.await_args.args[0])
        assert target.path == "/catalog/search"
        assert parse_qs(target.query)["q"] == [term] and "private" not in target.query
    model.assert_not_awaited()


def test_empty_timeout_and_withdrawal(service):
    client, get, model, _ = service
    get.side_effect = [get.return_value, {"items": []}]
    assert client.post("/v2/deliberate", json=GOAL).json()["detail"]["code"] == "no_result"
    get.side_effect = None
    get.return_value = {"items": []}
    assert not client.get("/v1/chat?query=voice").json()["sources"]
    get.side_effect = TimeoutError("secret details")
    response = client.post("/v2/deliberate", json=GOAL)
    assert (
        response.status_code == 503 and response.json()["detail"]["code"] == "catalog_unavailable"
    )
    chat_result = client.get("/v1/chat?query=voice").json()
    assert "unavailable" in chat_result["answer"] and not chat_result["sources"]
    assert model.await_count == 1


def test_model_outage_never_selects_first_capability(service):
    client, _, model, _ = service
    model.side_effect = RuntimeError("secret")
    response = client.post("/v2/deliberate", json=GOAL)
    assert response.status_code == 503 and response.json()["detail"]["code"] == "model_unavailable"


def test_legacy_shape_with_profiles_unset(service):
    client, get, model, cfg = service
    cfg.matrixhub.read_profiles = None
    model.return_value = json.dumps({"candidates": [{"steps": [{"capability": "voice.read"}]}]})
    result = client.post("/v2/deliberate", json=GOAL).json()
    assert set(result) == {"selected", "candidates", "selection_reason"}
    get.assert_not_awaited()


def test_http_matrix_ai_accepts_strict_plan(service, monkeypatch):
    transport = pytest.importorskip("matrix_os.adapters.http")
    client, get, _, _ = service

    def send(url, payload, **_kwargs):
        assert url == "http://ai/v2/deliberate"
        response = client.post("/v2/deliberate", json=payload)
        assert response.status_code == 200
        return response.json()

    monkeypatch.setattr(transport, "post_json", send)
    plan = transport.HttpMatrixAI("ai", "http://ai").plan(**GOAL)
    assert plan["steps"][0]["capability"] == "voice.read"
    assert get.await_count == 2


def test_replacement_during_inference_does_not_inherit_the_selection(service):
    client, get, _, _ = service
    replacement = dict(hit("voice"), id="new")
    get.side_effect = [get.return_value, {"items": [replacement]}]
    response = client.post("/v2/deliberate", json=GOAL)
    assert response.status_code == 422 and response.json()["detail"]["code"] == "evidence_changed"


def test_empty_profiles_stop_selection(service):
    client, get, model, cfg = service
    cfg.matrixhub.read_profiles = []
    assert client.post("/v2/deliberate", json=GOAL).status_code == 422
    assert not client.post("/v1/chat", json={"query": "which MCP server?"}).json()["sources"]
    model.assert_not_awaited()
    get.assert_not_awaited()
