"""Langfuse tracing: real SDK against a loopback OTLP collector.

Checks that model calls and API requests are traced with operational fields
only (no prompt or answer text), that health checks are not traced, and that
nothing is sent when Langfuse keys are absent.
"""
from __future__ import annotations

import gzip
import importlib.util
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.skipif(not importlib.util.find_spec("langfuse"), reason="langfuse not installed")


@pytest.fixture(scope="module")
def collector():
    # One collector for the module: the Langfuse SDK keeps one client per
    # process (get_client), bound to the first endpoint it was configured with.
    received: list[bytes] = []

    class Sink(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Sink)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    yield url, received
    httpd.shutdown()
    httpd.server_close()


def _langfuse_env(url):
    return patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "pk-lf-local", "LANGFUSE_SECRET_KEY": "sk-lf-local",
                                   "LANGFUSE_BASE_URL": url, "LANGFUSE_HOST": url})


def _flushed(received, needle: bytes, timeout=10.0) -> bytes:
    from app.core import tracing

    deadline = time.time() + timeout
    while time.time() < deadline:
        tracing.flush()
        data = b"".join(received)
        if needle in data:
            return data
        time.sleep(0.2)
    return b"".join(received)


class _Fake:
    def candidates(self):
        from app.core.inference.model_catalog import Choice

        return [Choice(self.model)]


class _Fail(_Fake):
    name, model = "flaky", "flaky-model-1"

    def chat(self, *a, **k):
        raise TimeoutError("fixture_secret_error_text")


class _Ok(_Fake):
    name, model = "steady", "steady-model-2"

    def chat(self, choice, messages, temperature, max_new_tokens, stream):
        return "fixture_secret_answer"


def test_cascade_traces_operational_fields_only(collector):
    url, received = collector
    from app.core import tracing
    from app.core.inference.providers import MultiProviderChat

    with _langfuse_env(url):
        tracing.reset()
        chain = MultiProviderChat.__new__(MultiProviderChat)
        chain.providers, chain.temperature, chain.max_new_tokens = [_Fail(), _Ok()], 0.2, 64
        out = chain.chat([{"role": "user", "content": "fixture_secret_question"}], stream=False)
        assert out == "fixture_secret_answer"
        data = _flushed(received, b"llm.steady")
    tracing.reset()
    for name in (b"llm.cascade", b"llm.flaky", b"llm.steady", b"steady-model-2", b"TimeoutError"):
        assert name in data, name
    for private in (b"fixture_secret_question", b"fixture_secret_answer", b"fixture_secret_error_text"):
        assert private not in data, private


def test_requests_traced_health_not(collector):
    url, received = collector
    from fastapi.testclient import TestClient

    from app.core import tracing

    with _langfuse_env(url):
        tracing.reset()
        from app.main import create_app

        client = TestClient(create_app())  # no lifespan: no KB build
        client.get("/healthz")
        client.get("/")
        client.get("/chat")
        client.post("/v1/chat", json={})
        client.get("/v1/fixture_secret_path?q=fixture_secret_query")
        client.get("/v1/chat/fixture_secret_path_2")
        data = _flushed(received, b"Matrix AI chat")
    tracing.reset()
    assert b"unmatched" not in data   # bots that try unknown addresses are no AI activity
    assert b"fixture_secret_path" not in data
    assert b"matrix-ai" in data  # tag
    assert b"fixture_secret_query" not in data  # never the query string
    assert b"/healthz" not in data
    assert b"GET /chat" not in data and b"GET /" + b"\x12" not in data   # page visits
    assert b"Matrix AI chat" in data and b"Text is not stored" in data


def test_no_keys_no_tracing(collector):
    url, received = collector
    from app.core import tracing

    before = len(received)

    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGFUSE_")}
    with patch.dict(os.environ, env, clear=True):
        tracing.reset()
        assert tracing.client() is None
        with tracing.observe("llm.anything", "generation") as fields:
            fields["ok"] = True
        tracing.flush()
    tracing.reset()
    time.sleep(0.5)
    assert b"llm.anything" not in b"".join(received[before:])


class _Stream(_Fake):
    def __init__(self, name, chunks, fail_after=None):
        self.name, self.model, self._chunks, self._fail = name, name + "-model", chunks, fail_after

    def chat(self, choice, messages, temperature, max_new_tokens, stream):
        def gen():
            for i, c in enumerate(self._chunks):
                if self._fail is not None and i == self._fail:
                    raise ValueError("fixture_secret_stream_error")
                yield c
        return gen()


def _chain(*providers):
    from app.core.inference.providers import MultiProviderChat

    chain = MultiProviderChat.__new__(MultiProviderChat)
    chain.providers, chain.temperature, chain.max_new_tokens = list(providers), 0.2, 64
    return chain


def _spans(data: bytes):
    """Decode exported OTLP protobuf into {span name: attributes dict}."""
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    out = {}
    for blob in data:
        req = ExportTraceServiceRequest()
        try:
            req.ParseFromString(blob)
        except Exception:
            continue
        for rs in req.resource_spans:
            for ss in rs.scope_spans:
                for sp in ss.spans:
                    out[sp.name] = {a.key: a.value.string_value or a.value.int_value or a.value.bool_value
                                    for a in sp.attributes}
    return out


def test_stream_outcome_recorded_when_stream_ends(collector):
    url, received = collector
    from app.core import tracing

    before = len(received)
    with _langfuse_env(url):
        tracing.reset()
        ok = list(_chain(_Stream("streamok", ["fixture_secret_", "chunk"])).chat(
            [{"role": "user", "content": "fixture_secret_question"}], stream=True))
        assert ok == ["fixture_secret_", "chunk"]
        it = _chain(_Stream("streambad", ["a", "b", "c"], fail_after=1)).chat([], stream=True)
        assert next(it) == "a"
        with pytest.raises(ValueError):
            next(it)
        cancelled = _chain(_Stream("streamcut", ["x", "y", "z"])).chat([], stream=True)
        assert next(cancelled) == "x"
        cancelled.close()                      # client disconnected
        _flushed(received, b"llm.streamcut")
        time.sleep(0.5)
        tracing.flush()
    tracing.reset()
    blobs = received[before:]
    data = b"".join(blobs)
    spans = _spans(blobs)
    def meta(name, key):
        return spans[name].get(f"langfuse.observation.metadata.{key}")
    assert meta("llm.streamok", "ok") in ("true", True)
    assert meta("llm.streambad", "ok") in ("false", False)
    assert meta("llm.streambad", "error_type") == "ValueError"
    assert meta("llm.streamcut", "error_type") == "Cancelled"
    for private in (b"fixture_secret_question", b"fixture_secret_chunk", b"fixture_secret_stream_error"):
        assert private not in data, private


def test_third_party_spans_never_exported(collector):
    url, received = collector
    from opentelemetry import trace as ot

    from app.core import tracing

    before = len(received)
    with _langfuse_env(url):
        tracing.reset()
        lf = tracing.client()
        assert lf is not None
        # The global provider is not ours: auto-instrumentation can't use it.
        with tracing.observe("llm.own_span"):
            foreign = ot.get_tracer("opentelemetry.instrumentation.groq")
            with foreign.start_as_current_span("chat fixture") as sp:
                sp.set_attribute("gen_ai.prompt", "fixture_secret_prompt")
                sp.set_attribute("gen_ai.completion", "fixture_secret_completion")
                sp.record_exception(ValueError("fixture_secret_exception"))
        data = _flushed(received, b"llm.own_span")
    tracing.reset()
    data = b"".join(received[before:])
    assert b"llm.own_span" in data
    for private in (b"fixture_secret_prompt", b"fixture_secret_completion", b"fixture_secret_exception",
                    b"opentelemetry.instrumentation.groq"):
        assert private not in data, private


def test_stream_closed_or_dropped_before_first_chunk_is_ended(collector):
    import gc

    url, received = collector
    from app.core import tracing

    before = len(received)
    with _langfuse_env(url):
        tracing.reset()
        never = _chain(_Stream("streamnever", ["a", "b"])).chat([], stream=True)
        never.close()                                   # closed before any next()
        dropped = _chain(_Stream("streamdropped", ["a", "b"])).chat([], stream=True)
        del dropped                                     # never consumed, then discarded
        gc.collect()
        _flushed(received, b"llm.streamdropped")
        time.sleep(0.5)
        tracing.flush()
    tracing.reset()
    spans = _spans(received[before:])

    def meta(name, key):
        return spans[name].get(f"langfuse.observation.metadata.{key}")
    assert meta("llm.streamnever", "error_type") == "Cancelled"
    assert meta("llm.streamdropped", "error_type") == "Incomplete"
    assert sum(1 for n in spans if n == "llm.cascade") >= 1


@pytest.mark.parametrize("stored", ["true", ""])
def test_question_and_answer_only_when_asked_for(collector, monkeypatch, stored):
    url, received = collector
    from fastapi.testclient import TestClient

    from app.core import tracing
    from app.routers import chat as router

    class Service:
        def answer_with_sources(self, q, history=()):
            return "fixture_answer_one", []

        def stream_answer(self, q, history=()):
            yield "fixture_"
            yield "answer_two"

    monkeypatch.setenv("LANGFUSE_STORE_TEXT", stored)
    monkeypatch.setattr(router, "get_chat_service", lambda settings: Service())
    monkeypatch.setattr(router, "charge_model_call", lambda: None)
    before = len(received)
    with _langfuse_env(url):
        tracing.reset()
        from app.main import create_app

        client = TestClient(create_app())
        client.post("/v1/chat", json={"query": "fixture_question_one, write to me@example.org"})
        assert "answer_two" in client.post("/v1/chat/stream", json={"query": "fixture_question_two"}).text
        client.post("/v1/chat", json={"query": "fixture_dashboard"}, headers={"User-Agent": "matrix-os-dashboard/1.0"})
        assert ("are saved" in client.get("/chat").text) is bool(stored)
        _flushed(received, b"fixture_answer_two" if stored else b"Text is not stored", 5)
        time.sleep(0.5)
        tracing.flush()
    tracing.reset()
    data = b"".join(received[before:])
    for text in (b"fixture_question_one", b"fixture_answer_one", b"fixture_question_two", b"fixture_answer_two"):
        assert (text in data) is bool(stored), text
    assert b"me@example.org" not in data and b"fixture_dashboard" not in data


def test_keys_and_addresses_are_removed(monkeypatch):
    from app.core import tracing

    monkeypatch.setenv("LANGFUSE_STORE_TEXT", "true")
    for secret in ("hf_" + "a1" * 15, "sk-lf-" + "b2" * 10, "ghp_" + "c3" * 12, "me.you@example.org", "+39 333 123 4567",
                   "4111 1111 1111 1111", "d4" * 20):
        assert secret not in tracing.shown(f"use {secret} please"), secret
    assert "kiwi" not in tracing.shown("my password is kiwi, thanks") + tracing.shown("password=kiwi") + tracing.shown("API_KEY=kiwi99") + tracing.shown("postgres://u:kiwi@h/db")
    assert "kiwi" not in tracing.shown("-----BEGIN RSA PRIVATE KEY-----\nkiwi")
    for plain in ("How do I install matrix-cli 0.1.8 on Python 3.12?", "Is port 8080 open on 129.0.0.1?",
                  "What does mcp-io-github-acme-weather-server do?", "How do I create an API key?", "My token is refused", "Released on 2026-12-25 10:30"):
        assert tracing.shown(plain) == plain
    assert len(tracing.shown("word " * 9000)) == 4000
