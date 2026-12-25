"""Optional Langfuse tracing for matrix-ai.

Off unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (and the
langfuse package is installed); then every request and every model call is
sent to Langfuse (LANGFUSE_BASE_URL, e.g. https://cloud.langfuse.com for EU).

Privacy, same rule as widget_server: only operational fields are traced
(route, provider, model, latency, token usage, error class, sizes). Prompts,
answers and error messages are never sent. Tracing can never break a request:
every SDK call is guarded.
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

log = logging.getLogger(__name__)

TAG = "matrix-ai"
NOT_STORED = "Text is not stored"   # shown in Langfuse in place of question and answer
_client: Any = None
_initialized = False
_lock = threading.Lock()


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def client() -> Any:
    """The Langfuse client, or None when tracing is off or unavailable."""
    global _client, _initialized
    if _initialized:
        return _client
    with _lock:
        if not _initialized:
            if enabled():
                try:
                    # Shown as the service in Langfuse; override with OTEL_SERVICE_NAME.
                    os.environ.setdefault("OTEL_SERVICE_NAME", TAG)
                    from langfuse import Langfuse
                    from langfuse.span_filter import is_langfuse_span
                    from opentelemetry.sdk.trace import TracerProvider

                    # A private TracerProvider (never the global one) and a
                    # strict filter: only spans this module creates are
                    # exported. Third-party OpenTelemetry instrumentation
                    # (e.g. opentelemetry.instrumentation.groq, which records
                    # prompts and completions) can never reach Langfuse.
                    _client = Langfuse(tracer_provider=TracerProvider(),
                                       should_export_span=is_langfuse_span)
                except Exception:
                    log.warning("Langfuse unavailable; tracing disabled")
                    _client = None
            _initialized = True
    return _client


def reset() -> None:
    """Forget the client (tests, or after changing the environment)."""
    global _client, _initialized
    # No shutdown here: the SDK shares one resource manager per public key,
    # and shutting it down would stop the workers a new client reuses.
    with _lock:
        _client, _initialized = None, False


def _apply(span: Any, kind: str, fields: dict[str, Any]) -> None:
    """Send collected fields: usage/level/name as such, the rest as metadata."""
    if span is None:
        return
    try:
        update: dict[str, Any] = {}
        usage = fields.pop("usage", None)
        level = fields.pop("level", None)
        name = fields.pop("name", None)
        for key in ("input", "output"):
            if key in fields:
                update[key] = fields.pop(key)
        if usage and kind == "generation":
            update["usage_details"] = usage
        if level:
            update["level"] = level
        if name:
            update["name"] = name
        update["metadata"] = fields
        span.update(**update)
    except Exception:
        log.warning("Trace update unavailable")


class Observation:
    """A manually ended observation, for work that outlives a ``with`` block
    (a streamed answer). Collect fields with ``update``; ``end`` sends them.
    Every method is a no-op when tracing is off, and never raises."""

    def __init__(self, span: Any, kind: str) -> None:
        self._span, self._kind, self._done = span, kind, False
        self.fields: dict[str, Any] = {}

    def update(self, **fields: Any) -> None:
        self.fields.update(fields)

    def child(self, name: str, kind: str = "span", *, model: str | None = None) -> Observation:
        span = None
        if self._span is not None:
            try:
                kwargs: dict[str, Any] = {"name": name, "as_type": kind}
                if model and kind == "generation":
                    kwargs["model"] = model
                span = self._span.start_observation(**kwargs)
            except Exception:
                log.warning("Trace initialization unavailable")
        return Observation(span, kind)

    def end(self) -> None:
        if self._done:
            return
        self._done = True
        _apply(self._span, self._kind, dict(self.fields))
        if self._span is not None:
            try:
                self._span.end()
            except Exception:
                log.warning("Trace close unavailable")


def start(name: str, kind: str = "span", *, model: str | None = None) -> Observation:
    """Start an observation under the current one; call ``end()`` when done."""
    lf = client()
    span = None
    if lf is not None:
        try:
            kwargs: dict[str, Any] = {"name": name, "as_type": kind}
            if model and kind == "generation":
                kwargs["model"] = model
            span = lf.start_observation(**kwargs)
        except Exception:
            log.warning("Trace initialization unavailable")
    return Observation(span, kind)


@contextmanager
def observe(name: str, kind: str = "span", *, model: str | None = None,
            tags: list | None = None) -> Iterator[dict[str, Any]]:
    """Trace a block. Yields a dict: put operational fields in it.

    The special keys ``usage`` (dict of token counts) and ``level``
    ("ERROR"/"WARNING") are sent as Langfuse usage and level; everything
    else goes to metadata.
    """
    lf = client()
    stack = ExitStack()
    span = None
    fields: dict[str, Any] = {}
    try:
        if lf is not None:
            kwargs: dict[str, Any] = {"name": name, "as_type": kind}
            if model and kind == "generation":
                kwargs["model"] = model
            span = stack.enter_context(lf.start_as_current_observation(**kwargs))
            if tags:
                from langfuse import propagate_attributes

                stack.enter_context(propagate_attributes(tags=list(tags)))
    except Exception:
        log.warning("Trace initialization unavailable")
        span = None
    try:
        yield fields
    finally:
        try:
            _apply(span, kind, fields)
        finally:
            try:
                stack.close()
            except Exception:
                log.warning("Trace close unavailable")


def flush() -> None:
    lf = _client
    if lf is not None:
        try:
            lf.flush()
        except Exception:
            log.warning("Trace flush unavailable")
