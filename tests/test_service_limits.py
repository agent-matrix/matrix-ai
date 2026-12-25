"""The limits that keep the public service up: they were silently off."""
from __future__ import annotations

import json
import time
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app import middleware, ui
from app.core.rate_limit import RateLimiter
from app.core.redact import redact
from app.main import create_app
from app.routers import chat as chat_router


class FakeService:
    fail = False

    def answer_with_sources(self, query, history=()):
        if self.fail:
            raise RuntimeError("secret upstream detail")
        return "ok", []

    def stream_answer(self, query, history=()):
        yield "Hel"
        yield "lo"
        if self.fail:
            raise RuntimeError("secret upstream detail")


@pytest.fixture
def service(monkeypatch):
    svc = FakeService()
    monkeypatch.setattr(chat_router, "get_chat_service", lambda settings: svc)
    monkeypatch.setattr(middleware, "_rate_limiter", RateLimiter())
    return svc


@pytest.fixture
def client(service):
    return TestClient(create_app())  # not entered: no knowledge-base build


def ask(client, ip="198.51.100.1", **body):
    return client.post("/v1/chat", json=body or {"query": "hi"}, headers={"X-Forwarded-For": ip})


def test_responses_carry_trace_id_and_open_cors_without_credentials(client):
    r = client.get("/healthz", headers={"Origin": "https://example.org"})
    assert r.status_code == 200 and r.headers["x-trace-id"]
    assert r.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-credentials" not in r.headers


def test_one_client_is_limited_but_health_is_not(client):
    codes = [ask(client).status_code for _ in range(61)]
    assert codes == [200] * 60 + [429]
    assert ask(client, ip="198.51.100.2").status_code == 200
    assert {client.get("/healthz").status_code for _ in range(70)} == {200}


def test_faking_addresses_does_not_pass_the_total_limit(client):
    codes = [ask(client, ip=f"203.0.113.{i}").status_code for i in range(125)]
    assert codes.count(200) == 120 and codes[120:] == [429] * 5


def test_refused_requests_do_not_use_up_the_total_limit(client):
    for i in range(130):
        ip = {"X-Forwarded-For": f"203.0.113.{i}"}
        assert client.delete("/v1/chat", headers=ip).status_code == 405
        assert client.post("/v2/deliberate", json={}, headers=ip).status_code == 422
        assert client.post("/v1/chat/stream", json={}, headers=ip).status_code == 422
    assert ask(client).status_code == 200


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/v1/chat?query=hi", None), ("POST", "/v1/chat", {"query": "hi"}),
    ("GET", "/v1/chat/stream?query=hi", None), ("POST", "/v1/chat/stream", {"query": "hi"}),
    ("POST", "/v1/plan", {"context": {"app_id": "x"}, "constraints": {}}),
    ("POST", "/v2/deliberate", {"goal": "x"})])
def test_every_model_endpoint_counts_towards_the_total(client, method, path, body):
    for _ in range(120):
        middleware._rate_limiter.allow("*", "models", 120)
    r = client.request(method, path, json=body)
    assert r.status_code == 429 and r.headers["retry-after"] == "60"


def test_a_crafted_host_header_does_not_pass_the_limit(client):
    codes = [client.post("/v1/chat", json={"query": "hi"}, headers={"Host": "x/healthz?"}).status_code
             for _ in range(61)]
    assert codes == [200] * 60 + [429]


def test_other_sites_can_read_a_429_and_preflights_are_free(client):
    site = {"Origin": "https://example.org"}
    preflight = {**site, "Access-Control-Request-Method": "POST"}
    assert {client.options("/v1/chat", headers=preflight).status_code for _ in range(70)} == {200}
    r = [client.post("/v1/chat", json={"query": "hi"}, headers=site) for _ in range(61)][-1]
    assert r.status_code == 429 and r.headers["access-control-allow-origin"] == "*"
    assert "Retry-After" in r.headers["access-control-expose-headers"]


def test_the_dev_form_counts_for_its_visitor_and_hides_internal_urls(client, monkeypatch):
    real, app = httpx.AsyncClient, client.app
    monkeypatch.setattr(ui.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1)), **kw))

    def submit(ip):
        return client.post("/dev", data={"payload": "{}"}, headers={"X-Forwarded-For": ip}).text

    for ip in ("127.0.0.1", "198.51.100.9"):
        for _ in range(60):
            middleware._rate_limiter.allow(ip, "/v1/plan", 60)
    assert "Field required" in submit("198.51.100.5")
    limited = submit("198.51.100.9")
    assert "Too many requests" in limited and "http://127.0.0.1" not in limited


def test_old_windows_are_dropped():
    limiter = RateLimiter()
    with patch("app.core.rate_limit.time.time", return_value=6000.0):
        for i in range(500):
            limiter.allow(str(i), "/x", 1)
        assert not limiter.allow("1", "/x", 1)
    with patch("app.core.rate_limit.time.time", return_value=6060.0):
        assert limiter.allow("1", "/x", 1)
    assert len(limiter._counts) == 1


def test_large_bodies_are_refused_with_and_without_a_length(client):
    big = b'{"query": "' + b"x" * 70_000 + b'"}'
    assert client.post("/v1/chat", content=big).status_code == 413
    assert client.post("/v1/chat", content=(big[i:i + 9000] for i in range(0, len(big), 9000))).status_code == 413


def test_long_fields_are_refused(client):
    assert ask(client, query="x" * 4000).status_code == 200
    assert ask(client, query="x" * 4001).status_code == 422
    assert client.get("/v1/chat", params={"query": "x" * 4001}).status_code == 422
    plan = {"context": {"app_id": "x" * 30_000}, "constraints": {}}
    assert client.post("/v1/plan", json=plan).status_code == 422


def test_redaction_is_fast_and_still_redacts():
    for text in ("x" * 100_000, "a." * 50_000, "a@" * 50_000, "a@" + "b." * 50_000, "bearer " * 14_000):
        started = time.perf_counter()
        redact(text)
        assert time.perf_counter() - started < 1.0, text[:4]
    assert redact("mail jane.doe+x@mail.example.co.uk now") == "mail [REDACTED_EMAIL] now"
    assert "doe@" not in redact("j" * 90 + "doe@example.com")
    assert redact("Bearer abc.def") == "[REDACTED_TOKEN]"


def test_stream_arrives_uncompressed_and_ends(client):
    r = client.post("/v1/chat/stream", json={"query": "hi"}, headers={"Accept-Encoding": "gzip"})
    assert r.headers["content-encoding"] == "identity"
    assert '{"delta": "Hel"}' in r.text and r.text.rstrip().endswith("[DONE]")
    # Clients take every data line for a part of the answer.
    data = [line[5:].strip() for line in r.text.splitlines() if line.startswith("data:")]
    assert data.pop() == "[DONE]"
    assert [json.loads(d) for d in data] == [{"delta": "Hel"}, {"delta": "lo"}]


def test_provider_errors_are_not_shown_to_visitors(client, service):
    service.fail = True
    r = ask(client)
    assert r.status_code == 502 and "secret" not in r.text
    r = client.post("/v1/chat/stream", json={"query": "hi"})
    assert "secret" not in r.text and "error" in r.text and "[DONE]" not in r.text
