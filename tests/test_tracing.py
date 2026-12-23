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


class _Fail:
    name, model = "flaky", "flaky-model-1"

    def chat(self, *a, **k):
        raise TimeoutError("fixture_secret_error_text")


class _Ok:
    name, model = "steady", "steady-model-2"

    def chat(self, messages, temperature, max_new_tokens, stream):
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
        client.get("/v1/fixture-missing-route?q=fixture_secret_query")
        data = _flushed(received, b"/v1/fixture-missing-route")
    tracing.reset()
    assert b"GET /v1/fixture-missing-route" in data
    assert b"matrix-ai" in data  # tag
    assert b"fixture_secret_query" not in data  # never the query string
    assert b"/healthz" not in data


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
