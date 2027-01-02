"""The real provider SDKs and the real cascade against a local fake provider.

The Gemini call used arguments its SDK rejects and nobody noticed, because no
test ever made one.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.inference import model_catalog, providers
from app.core.inference.model_catalog import CATALOGS, ModelCatalog
from app.core.inference.providers import MultiProviderChat, ProviderError
from app.services.matrixllm_client import MatrixLLMClient

MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]


class Fake(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.seen: list[tuple[str, dict]] = []
        self.answers: dict[str, object] = {}  # provider or model -> text, status code, (status, message), raw events or "hang"
        self.models = {"groq": ["small-8b", "big-120b", "whisper-large-v3"],
                       "gemini": ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-9-pro", "gemini-9.9-flash-preview"],
                       "router": ["org/best-30b", "org/other-9b"], "matrixllm": ["local-7b", "local-70b"]}
        self.strict_groq = False  # refuse the reasoning option, as some models do


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        name = "gemini" if self.path.startswith("/v1beta") else self.path.split("/")[1]
        self.server.seen.append((name, "list"))
        ids = self.server.models[name]
        if ids is None:
            return self._send(500, b"{}", "application/json")
        if name == "gemini":
            out = {"models": [{"name": f"models/{i}", "supportedGenerationMethods": ["generateContent"]} for i in ids]}
        else:
            host = {"provider": "cheap", "status": "live", "pricing": {"output": 0.2},
                    "supported_parameters": ["reasoning_effort"]}
            dear = {"provider": "dear", "status": "live", "pricing": {"output": 9}}
            out = {"object": "list", "data": [
                {"id": i, "object": "model", "created": n, "owned_by": "x", "providers": [dear, host],
                 "reasoning": {"supported_efforts": ["low"]}} for n, i in enumerate(ids)]}
        self._send(200, json.dumps(out).encode(), "application/json")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = "gemini" if "generateContent" in self.path else self.path.split("/")[1]
        model = body.get("model") or self.path.rsplit("/", 1)[1].split(":")[0]
        self.server.seen.append((name, {**body, "model": model}))
        if name == "groq" and self.server.strict_groq and "reasoning_effort" in body:
            return self._send(400, b'{"error": {"message": "reasoning_effort is not supported"}}', "application/json")
        answer = self.server.answers.get(model, self.server.answers.get(name, 500))
        if answer == "hang":
            threading.Event().wait(5)
            return
        if isinstance(answer, int):
            return self._send(answer, b'{"error": {"message": "secret upstream detail"}}', "application/json")
        if isinstance(answer, tuple):
            return self._send(answer[0], json.dumps({"error": {"message": answer[1]}}).encode(), "application/json")
        if isinstance(answer, bytes):
            return self._send(200, answer, "text/event-stream" if body.get("stream") else "application/json")
        usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        if name == "gemini":
            out = {"candidates": [{"content": {"role": "model", "parts": [{"text": answer}]}}],
                   "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7, "totalTokenCount": 18}}
        elif body.get("stream"):
            parts = [{"choices": [{"index": 0, "delta": {"content": c}}]} for c in answer]
            parts.append({"choices": [], **({"x_groq": {"usage": usage}} if name == "groq" else {"usage": usage})})  # usage-only last chunk
            text = "".join(f"data: {json.dumps(p, ensure_ascii=False)}\n\n" for p in parts) + "data: [DONE]\n\n"
            return self._send(200, text.encode(), "text/event-stream")
        else:
            out = {"choices": [{"index": 0, "message": {"role": "assistant", "content": answer}}], "usage": usage}
        self._send(200, json.dumps(out).encode(), "application/json")

    def _send(self, status, data, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def fake(monkeypatch):
    server = Fake()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    for key in ("GROQ_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN"):
        monkeypatch.setenv(key, "x")
    monkeypatch.setenv("GROQ_BASE_URL", f"{base}/groq")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(providers.HfRouterProvider, "BASE_URL", f"{base}/router/v1/chat/completions")
    monkeypatch.setattr(providers.HfRouterProvider, "MODELS_URL", f"{base}/router/models")
    monkeypatch.setenv("MATRIX_LLM_BASE_URL", f"{base}/matrixllm")
    monkeypatch.delenv("MATRIX_LLM_MODEL", raising=False)
    for name in CATALOGS:
        monkeypatch.setitem(CATALOGS, name, ModelCatalog(name))
    yield server
    server.shutdown()
    server.server_close()


def called(fake):
    return [body["model"] for _, body in fake.seen if body != "list"]


def ask(order, stream=False, **model):
    out = MultiProviderChat(Settings(provider_order=order, model=model)).chat(MESSAGES, stream=stream)
    return out if isinstance(out, str) else "".join(out)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["groq", "gemini", "router"])
def test_tokens_are_traced(fake, monkeypatch, name, stream):
    sent = []
    monkeypatch.setattr(providers.tracing, "_apply", lambda _span, kind, fields: sent.append((kind, dict(fields))))
    fake.answers[name] = "Ciao"
    ask([name], stream)
    assert [f["usage"] for kind, f in sent if kind == "generation"] == [{"input": 11, "output": 7, "total": 18}]
    assert providers._usage.get() is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["groq", "gemini", "router"])
def test_each_provider_answers(fake, name, stream):
    fake.answers[name] = "Ciao, è pronto"
    assert ask([name], stream) == "Ciao, è pronto"
    assert called(fake) == [{"groq": "big-120b", "gemini": "gemini-3.8-flash", "router": "org/best-30b:cheap"}[name]]
    body = fake.seen[-1][1]
    if name == "gemini":
        assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."
        assert body["generationConfig"] == {"temperature": 0.2, "maxOutputTokens": 1024}
        assert [c["role"] for c in body["contents"]] == ["user"]
    else:
        assert body["reasoning_effort"] == "low"
        assert body["max_tokens"] == 1024


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("bad", [400, ""])
def test_failed_or_empty_answers_move_on(fake, bad, stream):
    fake.answers.update({"groq": bad, "gemini": bad, "router": bad, "org/other-9b:cheap": "from the router"})
    if bad:  # a refused request is the provider's answer, not one model's
        fake.answers["router"] = 404
    assert ask(["groq", "gemini", "router"], stream) == "from the router"
    assert {name for name, _ in fake.seen} == {"groq", "gemini", "router"}


@pytest.mark.parametrize("name", ["groq", "gemini", "router"])
def test_a_stalled_provider_is_given_up(fake, monkeypatch, name):
    monkeypatch.setattr(providers, "TIMEOUT_S", 0.3)
    fake.answers[name] = "hang"
    with pytest.raises(ProviderError):
        ask([name], False)


@pytest.mark.parametrize("status", [403, 404, 429])
def test_an_unusable_model_is_replaced_and_left_out(fake, monkeypatch, status):
    fake.answers.update({"big-120b": status, "small-8b": "small"})
    assert ask(["groq"]) == "small"
    assert ask(["groq"]) == "small"
    assert called(fake) == ["big-120b", "small-8b", "small-8b"]
    monkeypatch.setattr(model_catalog.time, "monotonic", lambda: 1e9)  # much later it is tried again
    fake.answers["big-120b"] = "big"
    assert ask(["groq"]) == "big"


def later(monkeypatch, seconds):
    real = time.monotonic
    monkeypatch.setattr(model_catalog.time, "monotonic", lambda: real() + seconds)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("bad", [500, 502, 503, 504, "hang"])
def test_a_failing_router_host_is_replaced_and_left_out(fake, monkeypatch, bad, stream):
    monkeypatch.setattr(providers, "TIMEOUT_S", 0.3)
    fake.answers.update({"org/best-30b:cheap": bad, "org/other-9b:cheap": "other"})
    assert [ask(["router"], stream), ask(["router"], stream)] == ["other", "other"]
    assert called(fake) == ["org/best-30b:cheap", "org/other-9b:cheap", "org/other-9b:cheap"]
    later(monkeypatch, 61)
    fake.answers["org/best-30b:cheap"] = "best"
    assert ask(["router"], stream) == "best"


def test_slow_failures_do_not_add_up(fake, monkeypatch):
    monkeypatch.setattr(providers, "DEADLINE_S", 0.0)
    fake.answers["router"] = 500
    fake.answers["gemini"] = "next provider"
    assert ask(["router", "gemini"]) == "next provider"
    assert called(fake) == ["org/best-30b:cheap", "gemini-3.8-flash"]


@pytest.mark.parametrize("status, back", [(429, True), (404, False)])
def test_a_rate_limit_leaves_a_model_out_for_a_minute_only(fake, monkeypatch, status, back):
    fake.answers["groq"] = status
    with pytest.raises(ProviderError):
        ask(["groq"])
    fake.answers["groq"] = "ok"
    later(monkeypatch, 61)
    if back:
        assert ask(["groq"]) == "ok"
    else:
        with pytest.raises(ProviderError):
            ask(["groq"])


def test_matrixllm_tries_a_rate_limited_model_again_after_a_minute(fake, monkeypatch):
    fake.answers["matrixllm"] = 429
    with pytest.raises(Exception, match="429"):
        asyncio.run(MatrixLLMClient().chat(MESSAGES))
    fake.answers["matrixllm"] = "ok"
    later(monkeypatch, 61)
    assert asyncio.run(MatrixLLMClient().chat(MESSAGES)) == "ok"


@pytest.mark.parametrize("error", [{"message": "overloaded", "code": 503}, "overloaded"])
def test_an_error_inside_a_router_stream_is_reported(fake, error):
    failed = f"data: {json.dumps({'error': error})}\n\n".encode()
    text = b'data: {"choices": [{"delta": {"content": "The first"}}]}\n\n'
    fake.answers.update({"org/best-30b:cheap": text + failed, "org/other-9b:cheap": "other"})
    with pytest.raises(ProviderError, match="overloaded"):
        ask(["router"], True)
    fake.answers["org/best-30b:cheap"] = failed  # nothing shown yet: the next model answers
    assert ask(["router"], True) == "other"


def test_an_error_inside_a_plain_router_answer_moves_on(fake):
    fake.answers.update({"org/best-30b:cheap": b'{"error": "overloaded"}', "org/other-9b:cheap": "other"})
    assert ask(["router"]) == "other"


@pytest.mark.parametrize("stream", [False, True])
def test_only_whitespace_is_no_answer(fake, stream):
    fake.answers.update({"big-120b": "\n\n", "small-8b": "real"})
    assert ask(["groq"], stream) == "real"


def test_a_too_long_question_does_not_leave_the_model_out(fake):
    fake.answers["router"] = (400, "This model's maximum context length is 32768 tokens")
    with pytest.raises(ProviderError):
        ask(["router"])
    assert called(fake) == ["org/best-30b:cheap", "org/other-9b:cheap"]
    fake.answers["router"] = "ok"
    assert ask(["router"]) == "ok"
    assert called(fake)[-1] == "org/best-30b:cheap"


def test_a_slow_list_refresh_blocks_only_one_caller():
    catalog, release, loading = ModelCatalog("x"), threading.Event(), threading.Event()
    old, new = [model_catalog.Choice("old")], [model_catalog.Choice("new")]
    assert catalog.candidates(lambda: old) == old
    catalog._due = 0

    def slow():
        loading.set()
        release.wait(5)
        return new

    with ThreadPoolExecutor(2) as pool:
        refreshing = pool.submit(catalog.candidates, slow)
        assert loading.wait(2)
        try:
            other = pool.submit(catalog.candidates, slow).result(timeout=2)
        finally:
            release.set()
        assert other == old and refreshing.result() == new


def test_the_first_list_is_loaded_once_for_all_callers():
    catalog, loads = ModelCatalog("x"), []

    def slow():
        loads.append(1)
        time.sleep(0.2)
        return [model_catalog.Choice("a")]

    with ThreadPoolExecutor(4) as pool:
        assert {len(r) for r in pool.map(lambda _: catalog.candidates(slow), range(4))} == {1}
    assert len(loads) == 1


def test_a_name_without_a_size_ranks_in_the_middle():
    ranked = model_catalog.rank_open_models({"id": i} for i in ["tiny-1b", "unsized", "big-120b"])
    assert [c.id for c in ranked] == ["big-120b", "unsized", "tiny-1b"]


def test_the_cheapest_host_counts_the_input_price():
    def host(name, **pricing):
        return {"provider": name, "status": "live", "pricing": pricing}
    hosts = [host("a", input=0.11, output=0.10), host("b", input=0.02, output=0.10), host("c", output=0.09)]
    assert model_catalog.rank_router([{"id": "m", "providers": hosts}], 1.0)[0].id == "m:b"
    hosts.append({**host("free", input=5, output=5), "is_free": True})
    assert model_catalog.rank_router([{"id": "m", "providers": hosts}], 1.0)[0].id == "m:free"


def test_new_models_are_picked_up_without_a_release(fake, monkeypatch):
    fake.answers["groq"] = "ok"
    ask(["groq"])
    fake.models["groq"] = ["small-8b", "newer-400b"]
    ask(["groq"])
    monkeypatch.setattr(model_catalog, "TTL_S", 0)
    CATALOGS["groq"]._due = 0
    ask(["groq"])
    assert called(fake) == ["big-120b", "big-120b", "newer-400b"]
    assert [b for _, b in fake.seen].count("list") == 2


def test_a_failing_list_keeps_the_last_good_one(fake):
    fake.answers["groq"] = "ok"
    ask(["groq"])
    fake.models["groq"] = None
    CATALOGS["groq"]._due = 0
    assert ask(["groq"]) == "ok"


def test_without_any_list_the_next_provider_answers(fake):
    fake.models["groq"] = None
    fake.answers["gemini"] = "ok"
    assert ask(["groq", "gemini"]) == "ok"


def test_a_retired_pin_does_not_stop_the_service(fake):
    fake.answers.update({"my-pin": 404, "groq": "ok"})
    assert ask(["groq"], groq_model="my-pin") == "ok"
    assert called(fake) == ["my-pin", "big-120b"]


def test_reasoning_option_is_learned_per_model(fake):
    fake.strict_groq = True
    fake.answers["groq"] = "ok"
    ask(["groq"]), ask(["groq"])
    assert ["reasoning_effort" in b for _, b in fake.seen if b != "list"] == [True, False, False]


@pytest.mark.parametrize("stream", [False, True])
def test_thinking_is_not_shown(fake, stream):
    fake.answers["groq"] = "<think>secret plan</think>\n\nVisible"
    assert ask(["groq"], stream) == "Visible"


def test_premium_and_price_limits(fake):
    fake.answers.update(gemini="ok", router="ok")
    CATALOGS["gemini"]._due = 0
    assert ask(["gemini"], allow_premium=True) == "ok"
    assert called(fake) == ["gemini-9-pro"]
    with pytest.raises(ProviderError):
        ask(["router"], max_price=0.1)


def test_matrixllm_uses_the_best_listed_model(fake):
    fake.answers.update({"local-70b": 404, "local-7b": "ok"})
    assert asyncio.run(MatrixLLMClient().chat(MESSAGES)) == "ok"
    assert called(fake) == ["local-70b", "local-7b"]


def test_no_model_name_is_written_down():
    names = re.compile(r"gpt-oss|gemini-\d|llama-?\d|deepseek|qwen|zephyr|mistral-|claude-|gpt-\d", re.I)
    root = Path(__file__).resolve().parents[1]
    files = [*root.glob("app/**/*.py"), *root.glob("configs/*.yaml"), root / "configs/.env.example", root / "README.md"]
    found = [f"{f.relative_to(root)}: {m.group()}" for f in files for m in names.finditer(f.read_text(encoding="utf-8"))]
    assert found == []
