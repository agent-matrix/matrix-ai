# app/core/inference/providers.py
from __future__ import annotations

"""
Provider layer for multi-backend LLM chat with a production-ready cascade:

GROQ → Gemini → Hugging Face Inference Router

- No model is named here: each provider's current models come ranked from
  app/core/inference/model_catalog.py, and the best usable one answers.

- Each provider implements a common .chat(...) interface that returns either:
    * str (non-stream), or
    * Generator[str, None, None] (streaming text chunks)

- MultiProviderChat orchestrates providers in a user-configurable order (Settings.provider_order)
  and returns the first successful response.

- Robustness:
    * .env + logging are loaded via app.bootstrap import side-effect
    * Every call has a timeout; a failed one moves on to the next model or provider
    * Provider initialization gracefully skips when keys/SDKs are missing
    * Streaming uses SSE for HF Router; Groq uses SDK streaming; Gemini yields one chunk
"""

from typing import Any, Dict, Generator, Iterable, Iterator, List, Optional, Tuple, Union
from contextvars import ContextVar
import json
import logging
import os
import time

# Ensure .env + logging configured even if imported directly
import app.bootstrap  # noqa: F401

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.core import tracing

# Optional SDKs; handled gracefully if absent
try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None  # type: ignore

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover
    genai = None  # type: ignore
    genai_types = None  # type: ignore

from app.core.config import Settings
from app.core.inference.model_catalog import (
    CATALOGS, SHORT_SKIP_S, SKIP_S, Choice, rank_gemini, rank_open_models, rank_router)

logger = logging.getLogger(__name__)

# One provider call may take this long before the cascade moves on.
TIMEOUT_S = 20.0
# Models tried per provider for one question.
MAX_MODELS = 3
# After this long, each remaining provider gets one attempt only.
DEADLINE_S = 30.0

Message = Dict[str, str]  # {"role": "system|user|assistant", "content": "..."}


# ---------- Errors ----------
class ProviderError(RuntimeError):
    """Raised for provider-specific configuration/runtime errors."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def model_unusable(self) -> bool:
        """Retired, not in the plan or out of quota: leave the model out for a while."""
        return self.status in (403, 404, 410, 429) or (
            self.status == 400 and "model" in str(self).lower() and not self._too_long)

    @property
    def _too_long(self) -> bool:
        """This question exceeds the model's context; the model itself is fine."""
        return self.status == 400 and "context" in str(self).lower()

    @property
    def other_model_may_work(self) -> bool:
        return self.model_unusable or self._too_long or self.status in (413, 503)


class EmptyAnswer(ProviderError):
    """The model answered without any text."""

    other_model_may_work = True


def _wrap(name: str, e: Exception) -> ProviderError:
    status = getattr(e, "status_code", None) or getattr(e, "code", None)
    return ProviderError(f"{name} error: {e}", status if isinstance(status, int) else None)


# ---------- Helpers ----------
def _ensure_messages(msgs: Iterable[Message]) -> List[Message]:
    """
    Normalize incoming messages to a strict [{"role": str, "content": str}, ...] list.
    """
    out: List[Message] = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        out.append({"role": role, "content": content})
    return out


# Where the running call puts the token counts that its provider reports.
_usage: ContextVar[Optional[Dict[str, int]]] = ContextVar("matrix_ai_usage", default=None)


def _note_usage(sink: Optional[Dict[str, int]], usage: Any) -> None:
    """Keep the token counts of an answer, for tracing. Never raises."""
    if sink is None or not usage:
        return
    for key, names in (("input", ("prompt_tokens", "prompt_token_count")),
                       ("output", ("completion_tokens", "candidates_token_count")),
                       ("total", ("total_tokens", "total_token_count"))):
        for name in names:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                sink[key] = value


def _without_thinking(chunks: Iterable[str]) -> Generator[str, None, None]:
    """Drop a leading <think>…</think> block, which some open models put in
    front of the answer."""
    try:
        held, state = "", "start"
        for chunk in chunks:
            if state == "answer":
                yield chunk
                continue
            held += chunk
            if state == "start":
                text = held.lstrip()
                if "<think>".startswith(text[:7]) and len(text) < 7:
                    continue  # may still become the tag
                state = "thinking" if text.startswith("<think>") else "answer"
            if state == "thinking":
                if "</think>" not in held:
                    continue
                held, state = held.split("</think>", 1)[1], "gap"
            if state == "gap":  # blank lines between the reasoning and the answer
                held = held.lstrip()
                state = "answer" if held else "gap"
            if held:
                yield held
                held = ""
        if held.strip() and state == "start":
            yield held
    finally:
        close = getattr(chunks, "close", None)
        if close:
            close()  # release the provider's connection


def _requests_session_with_retries(
    total: int = 3,
    backoff: float = 0.3,
    status_forcelist: Optional[List[int]] = None,
    timeout: float = 60.0,
) -> requests.Session:
    """
    Return a requests.Session configured with retries, connection pooling, and default timeouts.
    """
    status_forcelist = status_forcelist or [408, 429, 500, 502, 503, 504]
    retry = Retry(
        total=total,
        read=total,
        connect=total,
        backoff_factor=backoff,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    # Store default timeout on session via a patched request method
    session.request = _patch_request_with_timeout(session.request, timeout)  # type: ignore
    return session


def _patch_request_with_timeout(fn, timeout: float):
    def wrapper(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout
        return fn(method, url, **kwargs)

    return wrapper


# ---------- GROQ ----------
class GroqProvider:
    """
    Groq Chat Completions (OpenAI-compatible).
    Requires:
        - env: GROQ_API_KEY
        - package: groq
    """
    name = "groq"

    def __init__(self, pinned: Optional[str] = None):
        self.pinned = pinned
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ProviderError("GROQ_API_KEY is not set")
        if Groq is None:
            raise ProviderError("groq SDK not installed; add 'groq' to requirements.txt and pip install.")
        # SDK reads key from env
        self.client = Groq(timeout=TIMEOUT_S, max_retries=0)  # the cascade is the retry

    def candidates(self) -> List[Choice]:
        return CATALOGS[self.name].candidates(
            lambda: rank_open_models(m.model_dump() for m in self.client.models.list().data), [self.pinned])

    def _create(self, choice: Choice, **request: Any) -> Any:
        """Ask for little reasoning. The list does not say which models take
        that option, so try it once per model and remember the answer."""
        if choice.effort is not False:
            try:
                done = self.client.chat.completions.create(model=choice.id, reasoning_effort="low", **request)
                CATALOGS[self.name].learn_effort(choice.id, True)
                return done
            except Exception as e:
                if getattr(e, "status_code", None) != 400 or "reasoning" not in str(e).lower():
                    raise
                CATALOGS[self.name].learn_effort(choice.id, False)
        return self.client.chat.completions.create(model=choice.id, **request)

    def chat(
        self,
        choice: Choice,
        messages: Iterable[Message],
        temperature: float,
        max_new_tokens: int,
        stream: bool,
    ) -> Union[str, Generator[str, None, None]]:
        msgs, sink = _ensure_messages(messages), _usage.get()
        try:
            completion = self._create(
                choice,
                messages=msgs,
                temperature=float(temperature),
                max_tokens=int(max_new_tokens),
                top_p=1,
                stream=bool(stream),
            )
            if stream:
                def gen():
                    try:
                        for chunk in completion:
                            # The last chunk may carry usage only, with no choices.
                            _note_usage(sink, getattr(chunk, "usage", None)
                                        or getattr(getattr(chunk, "x_groq", None), "usage", None))
                            part = chunk.choices[0].delta.content if chunk.choices else None
                            if part:
                                yield part
                    finally:
                        completion.close()
                return gen()
            else:
                # Non-streaming: return final message content
                _note_usage(sink, getattr(completion, "usage", None))
                return completion.choices[0].message.content or ""
        except Exception as e:
            raise _wrap("GROQ", e) from e


# ---------- GEMINI ----------
class GeminiProvider:
    """
    Google Gemini via google-genai.
    Requires:
        - env: GOOGLE_API_KEY
        - package: google-genai

    Role mapping:
        - system → system_instruction (joined)
        - user   → role 'user'
        - assistant → role 'model'
    """
    name = "gemini"

    def __init__(self, pinned: Optional[str] = None, premium: bool = False):
        self.pinned, self.premium = pinned, premium
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ProviderError("GOOGLE_API_KEY is not set")
        if genai is None:
            raise ProviderError("google-genai SDK not installed; add 'google-genai' to requirements.txt and pip install.")
        # Without a timeout a stalled call would hold its worker thread forever.
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=genai_types.HttpOptions(timeout=int(TIMEOUT_S * 1000)),  # milliseconds
        )

    def candidates(self) -> List[Choice]:
        return CATALOGS[self.name].candidates(
            lambda: rank_gemini(self.client.models.list(config={"page_size": 200}), self.premium), [self.pinned])

    @staticmethod
    def _split_system_and_messages(msgs: List[Message]) -> tuple[str, List[dict]]:
        system_parts: List[str] = []
        contents: List[dict] = []
        for m in msgs:
            role = m.get("role", "user")
            text = m.get("content", "")
            if role == "system":
                system_parts.append(text)
            else:
                mapped = "user" if role == "user" else "model"
                contents.append({"role": mapped, "parts": [{"text": text}]})
        return ("\n".join(system_parts).strip(), contents)

    def chat(
        self,
        choice: Choice,
        messages: Iterable[Message],
        temperature: float,
        max_new_tokens: int,
        stream: bool,
    ) -> Union[str, Generator[str, None, None]]:
        msgs = _ensure_messages(messages)
        system_instruction, contents = self._split_system_and_messages(msgs)
        try:
            resp = self.client.models.generate_content(
                model=choice.id,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_instruction or None,
                    temperature=float(temperature),
                    max_output_tokens=int(max_new_tokens),
                ),
            )
            text = getattr(resp, "text", "") or ""
            _note_usage(_usage.get(), getattr(resp, "usage_metadata", None))

            if stream:
                # Fake streaming for API parity: one chunk
                def gen():
                    yield text
                return gen()
            return text
        except Exception as e:
            raise _wrap("Gemini", e) from e


# ---------- HF Inference Router ----------
class HfRouterProvider:
    """
    Hugging Face Inference Router (OpenAI-like /v1/chat/completions).
    A model may carry a host tag, e.g. "org/model:host".

    Requires:
        - env: HF_TOKEN
        - package: requests
    """
    name = "router"
    BASE_URL = "https://router.huggingface.co/v1/chat/completions"

    MODELS_URL = "https://router.huggingface.co/v1/models"

    def __init__(self, pinned: Iterable[Optional[str]] = (), provider_tag: Optional[str] = None,
                 max_price: float = 1.0):
        self.pinned = [f"{m}:{provider_tag}" if provider_tag and ":" not in m else m for m in pinned if m]
        self.max_price = max_price
        self.token = os.getenv("HF_TOKEN")
        if not self.token:
            raise ProviderError("HF_TOKEN is not set")
        self.session = _requests_session_with_retries(total=0, timeout=TIMEOUT_S)  # the cascade is the retry

    def candidates(self) -> List[Choice]:
        def load() -> List[Choice]:
            r = self.session.get(self.MODELS_URL)
            r.raise_for_status()
            return rank_router(r.json()["data"], self.max_price)
        return CATALOGS[self.name].candidates(load, self.pinned)

    def _sse_stream(self, resp: requests.Response,
                    sink: Optional[Dict[str, int]] = None) -> Generator[str, None, None]:
        try:
            with resp:
                resp.encoding = "utf-8"  # event streams are UTF-8; requests would guess Latin-1
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    data = raw[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except ValueError:
                        continue
                    self._raise_reported_error(event)
                    _note_usage(sink, event.get("usage") if isinstance(event, dict) else None)
                    try:
                        content = event["choices"][0].get("delta", {}).get("content")
                    except Exception:
                        continue
                    if content:
                        yield content
        except requests.RequestException as e:
            raise ProviderError(f"HF Router connection error: {e}", 504) from e

    @staticmethod
    def _raise_reported_error(obj: Any) -> None:
        """A host can fail after the router has already answered 200."""
        error = obj.get("error") if isinstance(obj, dict) else None
        if error:
            detail = error if isinstance(error, dict) else {"message": error}
            code = detail.get("code")
            raise ProviderError(f"HF Router error: {str(detail.get('message') or detail)[:300]}",
                                code if isinstance(code, int) else 502)

    def _post(self, **kwargs: Any) -> requests.Response:
        try:
            return self.session.post(self.BASE_URL, **kwargs)
        except requests.RequestException as e:
            raise ProviderError(f"HF Router connection error: {e}", 504) from e

    def _call_router(
        self,
        choice: Choice,
        messages: List[Message],
        temperature: float,
        max_new_tokens: int,
        stream: bool,
    ) -> Union[str, Generator[str, None, None]]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": choice.id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_new_tokens),
            "stream": bool(stream),
            **({"reasoning_effort": "low"} if choice.effort else {}),
        }
        if stream:
            r = self._post(headers=headers, json=payload, stream=True)
            if r.status_code >= 400:
                detail = r.text[:300]
                r.close()
                raise ProviderError(f"HF Router HTTP {r.status_code}: {detail}", r.status_code)
            return self._sse_stream(r, _usage.get())  # closes the response when it ends
        else:
            r = self._post(headers=headers, json=payload)
            if r.status_code >= 400:
                raise ProviderError(f"HF Router HTTP {r.status_code}: {r.text[:300]}", r.status_code)
            try:
                obj = r.json()
                self._raise_reported_error(obj)
                _note_usage(_usage.get(), obj.get("usage"))
                return obj["choices"][0]["message"]["content"] or ""
            except ProviderError:
                raise
            except Exception as e:
                raise ProviderError(f"HF Router response parsing error: {e}", 502) from e

    def chat(
        self,
        choice: Choice,
        messages: Iterable[Message],
        temperature: float,
        max_new_tokens: int,
        stream: bool,
    ) -> Union[str, Generator[str, None, None]]:
        msgs = _ensure_messages(messages)
        return self._call_router(choice, msgs, temperature, max_new_tokens, stream)


# ---------- Orchestrator ----------
class MultiProviderChat:
    """
    Tries providers in configured order, and up to MAX_MODELS of each
    provider's models, best first. First success wins.
    Skips misconfigured providers (missing key or SDK).
    """
    def __init__(self, settings: Settings):
        m = settings.model
        order = [p.strip().lower() for p in settings.provider_order]
        self.providers: List[Any] = []

        for p in order:
            try:
                if p == "groq":
                    self.providers.append(GroqProvider(m.groq_model))
                elif p == "gemini":
                    self.providers.append(GeminiProvider(m.gemini_model, m.allow_premium))
                elif p == "router":
                    self.providers.append(HfRouterProvider([m.name, m.fallback], m.provider, m.max_price))
                else:
                    logger.warning("Unknown provider '%s' in provider_order; skipping.", p)
            except ProviderError as e:
                logger.warning("Provider '%s' not available: %s (will skip)", p, e)
                continue

        if not self.providers:
            raise ProviderError("No providers are configured/available")

        self.temperature = m.temperature
        self.max_new_tokens = m.max_new_tokens

    def chat(
        self,
        messages: Iterable[Message],
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        stream: bool = True,
    ) -> Union[str, Generator[str, None, None]]:
        temp = float(self.temperature if temperature is None else temperature)
        mx = int(self.max_new_tokens if max_new_tokens is None else max_new_tokens)
        last_err: Optional[Exception] = None
        outcome: Dict[str, Any] = {}
        msgs = list(messages)
        if stream:
            return self._chat_stream(msgs, temp, mx)

        # Operational fields only (see app/core/tracing.py): no prompt or answer text.
        with tracing.observe("llm.cascade") as cascade:
            cascade.update(providers=[getattr(p, "name", p.__class__.__name__) for p in self.providers],
                           stream=False, messages=len(msgs))
            attempt = 0
            for provider, choice in self._attempts(outcome):
                attempt += 1
                t0 = time.time()
                with tracing.observe(f"llm.{provider.name}", "generation", model=choice.id) as gen:
                    gen.update(provider=provider.name, attempt=attempt, stream=False,
                               temperature=temp, max_new_tokens=mx, usage=(sink := {}))
                    counting = _usage.set(sink)
                    try:
                        answer = "".join(_without_thinking([provider.chat(choice, msgs, temp, mx, False)]))
                        if not answer.strip():
                            raise EmptyAnswer(f"{choice.id} returned an empty answer")
                    except Exception as e:
                        gen.update(ok=False, error_type=type(e).__name__, level="ERROR",
                                   latency_ms=round((time.time() - t0) * 1000))
                        outcome["error"] = last_err = e
                        continue
                    finally:
                        _usage.reset(counting)
                    gen.update(ok=True, latency_ms=round((time.time() - t0) * 1000), output_chars=len(answer))
                logger.info("%s answered with %s in %.2fs", provider.name, choice.id, time.time() - t0)
                cascade.update(provider=provider.name, attempts=attempt, ok=True)
                return answer
            cascade.update(attempts=attempt, ok=False, level="ERROR",
                           error_type=type(last_err).__name__ if last_err else None)

        raise ProviderError(f"All providers failed. Last error: {last_err}")

    def _attempts(self, outcome: Dict[str, Any]) -> Iterator[Tuple[Any, Choice]]:
        """Models to try, in order. The caller stops at the first success and
        reports each failure in ``outcome["error"]``, which decides whether
        another model of the same provider is worth trying."""
        started = time.monotonic()
        for provider in self.providers:
            choices = provider.candidates()[:MAX_MODELS]
            if not choices:
                logger.warning("Provider '%s' has no usable model right now", provider.name)
            for choice in choices:
                yield provider, choice
                error = outcome.pop("error", None)
                logger.warning("%s failed with %s: %s", provider.name, choice.id, error)
                status = getattr(error, "status", None)
                # Each router model has its own host; elsewhere all share one.
                host_failed = provider.name == "router" and status in (500, 502, 503, 504)
                if host_failed or status == 429:
                    CATALOGS[provider.name].skip(choice.id, SHORT_SKIP_S)
                elif getattr(error, "model_unusable", False):
                    CATALOGS[provider.name].skip(choice.id, SKIP_S)
                if not (host_failed or getattr(error, "other_model_may_work", False)):
                    break  # the provider itself is the problem
                if time.monotonic() - started > DEADLINE_S:
                    break

    def _chat_stream(self, msgs: List[Message], temp: float, mx: int):
        """Streaming cascade. The trace stays open until the stream ends, so a
        stream that fails or is cancelled midway is recorded as such, not as
        a success at the moment the generator was created."""
        last_err: Optional[Exception] = None
        outcome: Dict[str, Any] = {}
        cascade = tracing.start("llm.cascade")
        cascade.update(providers=[getattr(p, "name", p.__class__.__name__) for p in self.providers],
                       stream=True, messages=len(msgs))
        attempt = 0
        for provider, choice in self._attempts(outcome):
            attempt += 1
            t0 = time.time()
            gen = cascade.child(f"llm.{provider.name}", "generation", model=choice.id)
            gen.update(provider=provider.name, attempt=attempt, stream=True,
                       temperature=temp, max_new_tokens=mx, usage=(sink := {}))   # filled until the stream ends
            counting = _usage.set(sink)
            try:
                result = provider.chat(choice, msgs, temp, mx, True)
                chunks = _without_thinking([result] if isinstance(result, str) else result)
                # Wait for the first text: a stream that breaks or ends before
                # it can still fall through to the next model.
                first = next((c for c in chunks if c), None)
                if first is None:
                    raise EmptyAnswer(f"{choice.id} returned an empty stream")
            except Exception as e:
                gen.update(ok=False, error_type=type(e).__name__, level="ERROR",
                           latency_ms=round((time.time() - t0) * 1000))
                gen.end()
                outcome["error"] = last_err = e
                continue
            finally:
                _usage.reset(counting)
            logger.info("%s started streaming with %s in %.2fs", provider.name, choice.id, time.time() - t0)
            cascade.update(provider=provider.name, attempts=attempt)
            return _TracedStream(first, chunks, gen, cascade, t0)
        cascade.update(attempts=attempt, ok=False, level="ERROR",
                       error_type=type(last_err).__name__ if last_err else None)
        cascade.end()
        raise ProviderError(f"All providers failed. Last error: {last_err}")


class _TracedStream:
    """Iterator over the provider's chunks that records the outcome when the
    stream ends: exhausted (ok), failed (error class) or closed early
    (Cancelled), including a stream closed or dropped before its first
    chunk, which a plain generator's ``finally`` would never see."""

    def __init__(self, first: str, rest: Iterator[str], gen: "tracing.Observation",
                 cascade: "tracing.Observation", t0: float) -> None:
        self._first: Optional[str] = first
        self._it = rest
        self._gen, self._cascade, self._t0 = gen, cascade, t0
        self._chars, self._done = 0, False

    def __iter__(self) -> "_TracedStream":
        return self

    def __next__(self) -> str:
        if self._done:
            raise StopIteration
        try:
            if self._first is not None:
                chunk, self._first = self._first, None
            else:
                chunk = next(self._it)
        except StopIteration:
            self._finish({"ok": True})
            raise
        except Exception as e:
            self._finish({"ok": False, "error_type": type(e).__name__, "level": "ERROR"})
            raise
        if isinstance(chunk, str):
            self._chars += len(chunk)
        return chunk

    def close(self) -> None:
        """The consumer stopped reading (client disconnected)."""
        if not self._done:
            self._finish({"ok": False, "error_type": "Cancelled", "level": "WARNING"})
        close = getattr(self._it, "close", None)
        if close:
            close()

    def __del__(self) -> None:
        if not self._done:
            try:
                self._finish({"ok": False, "error_type": "Incomplete", "level": "WARNING"})
            except Exception:
                pass

    def _finish(self, outcome: Dict[str, Any]) -> None:
        if self._done:
            return
        self._done = True
        self._gen.update(output_chars=self._chars,
                         latency_ms=round((time.time() - self._t0) * 1000), **outcome)
        self._gen.end()
        self._cascade.update(**outcome)
        self._cascade.end()


__all__ = [
    "ProviderError",
    "GroqProvider",
    "GeminiProvider",
    "HfRouterProvider",
    "MultiProviderChat",
]
