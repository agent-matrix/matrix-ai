"""Which model to call: asked from each provider, never written in the code.

Providers retire models every few months, and a fixed name then takes the
service down. Each provider's own list is read at run time, ranked, and kept
for an hour. A model that turns out to be unusable (retired, not in the plan,
out of quota) is skipped for a while and the next one is used.

No provider publishes a quality score, so "best" follows these rules:

* open models on one host (Groq, MatrixLLM): the largest, then the newest;
* Gemini: the highest version of the Flash class; other classes are paid-only
  or cost far more, and join only with ALLOW_PREMIUM_MODELS=true;
* Hugging Face Router: the router's own order, within MODEL_MAX_PRICE.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

TTL_S = 3600.0
RETRY_S = 60.0  # after a failed refresh
SKIP_S = 900.0  # how long an unusable model is left out
SHORT_SKIP_S = 60.0  # after a rate limit or a failing host, which soon pass

# Models that do not hold a conversation.
_NOT_CHAT = re.compile(
    r"whisper|tts|speech|audio|voice|orpheus|guard|moderation|embed|rerank|ocr|image|vision-only|video|"
    r"live|robotics|compound|computer-use|customtools|transcri|translat|classif|reward", re.I)
_UNSTABLE = re.compile(r"preview|\bexp\b|experimental|alpha|beta", re.I)
_SIZE = re.compile(r"(?<![a-z0-9.])(?:(\d+)x)?(\d+(?:\.\d+)?)b(?![a-z0-9])", re.I)


@dataclass(frozen=True)
class Choice:
    """A model to call, and whether it accepts a reasoning effort (None: unknown)."""

    id: str
    effort: Optional[bool] = None


def _size(model_id: str) -> float:
    """Billions of parameters according to the name. A name that does not
    say ranks as medium: above the tiny models, below the large ones."""
    return max((float(n) * int(x or 1) for x, n in _SIZE.findall(model_id)), default=30.0)


def rank_open_models(models: Iterable[Dict[str, Any]]) -> List[Choice]:
    """An OpenAI-style model list: largest first, then newest."""
    usable = [m for m in models if m.get("id") and m.get("active", True)
              and not _NOT_CHAT.search(m["id"]) and not _UNSTABLE.search(m["id"])]
    usable.sort(key=lambda m: (_size(m["id"]), m.get("created") or 0), reverse=True)
    return [Choice(m["id"]) for m in usable]


def rank_gemini(models: Iterable[Any], premium: bool = False) -> List[Choice]:
    ranked = []
    for m in models:
        mid = (m.name or "").rsplit("/", 1)[-1]
        if "generateContent" not in (m.supported_actions or []) or not mid.startswith("gemini-"):
            continue
        if _NOT_CHAT.search(mid) or _UNSTABLE.search(mid) or mid.endswith("latest"):
            continue
        if not premium and "flash" not in mid:
            continue
        version = re.match(r"gemini-(\d+(?:\.\d+)?)", mid)
        number = tuple(int(n) for n in version.group(1).split(".")) if version else (0,)
        # Same version: the full model before its "lite", the undated name before a snapshot.
        ranked.append((number, "lite" not in mid, -len(mid), mid))
    return [Choice(r[-1]) for r in sorted(ranked, reverse=True)]


def rank_router(models: Iterable[Dict[str, Any]], max_price: float) -> List[Choice]:
    """Keeps the router's order. Each model is tied to its cheapest reliable
    host, because the router would otherwise pick one that may cost more."""
    out = []
    for m in models:
        mid = m.get("id") or ""
        if not mid or _NOT_CHAT.search(mid) or _UNSTABLE.search(mid):
            continue
        if "text" not in ((m.get("architecture") or {}).get("output_modalities") or ["text"]):
            continue
        hosts = []
        for p in m.get("providers") or []:
            pricing = p.get("pricing") or {}
            price = 0.0 if p.get("is_free") else pricing.get("output")
            uptime = p.get("uptime_last_day_percent")
            if p.get("status") == "live" and price is not None and price <= max_price and (uptime is None or uptime >= 95):
                paid_input = 0.0 if p.get("is_free") else pricing.get("input")
                # A question sends far more tokens than it gets back.
                blended = 0.8 * (price if paid_input is None else paid_input) + 0.2 * price
                hosts.append((blended, price, p["provider"],
                              "reasoning_effort" in (p.get("supported_parameters") or [])))
        if hosts:
            *_, host, effort = min(hosts)
            efforts = (m.get("reasoning") or {}).get("supported_efforts") or []
            out.append(Choice(f"{mid}:{host}", effort and "low" in efforts))
    return out


class ModelCatalog:
    """One provider's ranked models, refreshed hourly and shared by all threads."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._lock = threading.Lock()  # never held during a network call
        self._first_load = threading.Lock()
        self._choices: List[Choice] = []
        self._due = 0.0
        self._skip: Dict[str, float] = {}
        self._effort: Dict[str, bool] = {}

    def candidates(self, load: Callable[[], List[Choice]], pinned: Iterable[Optional[str]] = ()) -> List[Choice]:
        """Best first. Pinned names come before the provider's list, which
        still follows them, so a retired pin does not stop the service."""
        self._refresh_if_due(load)
        with self._lock:
            now = time.monotonic()
            wanted = [Choice(p) for p in pinned if p]
            wanted += [c for c in self._choices if c.id not in {w.id for w in wanted}]
            return [Choice(c.id, self._effort.get(c.id, c.effort)) for c in wanted
                    if self._skip.get(c.id, 0.0) <= now]

    def _refresh_if_due(self, load: Callable[[], List[Choice]]) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._due:
                return
            have_list = bool(self._choices)
            if have_list:
                # This thread refreshes; the others keep using the old list.
                self._due = now + RETRY_S
        if have_list:
            return self._refresh(load)
        with self._first_load:  # without a list, everyone waits for the first one
            with self._lock:
                if time.monotonic() < self._due:
                    return  # another thread just tried
            self._refresh(load)

    def _refresh(self, load: Callable[[], List[Choice]]) -> None:
        try:
            choices = load()
            if not choices:
                raise ValueError("no usable model in the list")
        except Exception as e:
            # Keep using the last good list.
            with self._lock:
                self._due = time.monotonic() + RETRY_S
            logger.warning("%s: model list not refreshed: %s", self.name, e)
            return
        with self._lock:
            if not self._choices or choices[0] != self._choices[0]:
                logger.info("%s: best model is now %s (of %d)", self.name, choices[0].id, len(choices))
            self._choices, self._due = choices, time.monotonic() + TTL_S

    def skip(self, model: str, seconds: float = SKIP_S) -> None:
        with self._lock:
            self._skip[model] = time.monotonic() + seconds

    def learn_effort(self, model: str, accepted: bool) -> None:
        with self._lock:
            self._effort[model] = accepted


CATALOGS: Dict[str, ModelCatalog] = {n: ModelCatalog(n) for n in ("groq", "gemini", "router", "matrixllm")}
