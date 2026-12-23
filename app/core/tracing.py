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
                    from langfuse import get_client

                    _client = get_client()
                except Exception:
                    log.warning("Langfuse unavailable; tracing disabled")
                    _client = None
            _initialized = True
    return _client


def reset() -> None:
    """Forget the client (tests, or after changing the environment)."""
    global _client, _initialized
    with _lock:
        _client, _initialized = None, False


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
            if span is not None:
                update: dict[str, Any] = {}
                usage = fields.pop("usage", None)
                level = fields.pop("level", None)
                if usage and kind == "generation":
                    update["usage_details"] = usage
                if level:
                    update["level"] = level
                update["metadata"] = fields
                span.update(**update)
        except Exception:
            log.warning("Trace update unavailable")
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
