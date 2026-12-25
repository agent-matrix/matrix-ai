from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, List

import httpx

from app.core import tracing
from app.core.inference.model_catalog import CATALOGS, SHORT_SKIP_S, SKIP_S, Choice, rank_open_models


class MatrixLLMClient:
    """OpenAI-compatible MatrixLLM boundary.

    matrix-ai no longer needs provider-specific routing for v2 deliberation.
    MatrixLLM lists its models; the best usable one is asked unless
    MATRIX_LLM_MODEL pins another.
    """

    def __init__(self) -> None:
        self.base_url = os.getenv("MATRIX_LLM_BASE_URL", "http://localhost:11435/v1").rstrip("/")
        self.api_key = os.getenv("MATRIX_LLM_API_KEY", "")
        self.pinned = os.getenv("MATRIX_LLM_MODEL") or None
        self.timeout = float(os.getenv("MATRIX_LLM_TIMEOUT", "60"))

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _load(self) -> List[Choice]:
        response = httpx.get(f"{self.base_url}/models", headers=self._headers(), timeout=10)
        response.raise_for_status()
        return rank_open_models(response.json()["data"])

    async def chat(self, messages: List[Dict[str, str]], *, temperature: float = 0.2) -> str:
        catalog = CATALOGS["matrixllm"]
        choices = await asyncio.to_thread(catalog.candidates, self._load, [self.pinned])
        if not choices:
            raise RuntimeError("MatrixLLM offers no usable model")
        for choice in choices[:3]:
            try:
                return await self._ask(choice.id, messages, temperature)
            except httpx.HTTPStatusError as exc:
                error = exc
                if exc.response.status_code not in (403, 404, 410, 429):
                    break
                catalog.skip(choice.id, SHORT_SKIP_S if exc.response.status_code == 429 else SKIP_S)
        raise error

    async def _ask(self, model: str, messages: List[Dict[str, str]], temperature: float) -> str:
        headers = self._headers()
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        t0 = time.time()
        with tracing.observe("llm.matrixllm", "generation", model=model) as gen:
            gen.update(provider="matrixllm", temperature=temperature, messages=len(messages))
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                    gen["status_code"] = response.status_code
                    response.raise_for_status()
                    data = response.json()
            except Exception as exc:
                gen.update(ok=False, error_type=type(exc).__name__, level="ERROR",
                           latency_ms=round((time.time() - t0) * 1000))
                raise
            usage = data.get("usage") or {}
            if usage:
                gen["usage"] = {k: int(v) for k, v in {
                    "input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
                    "total": usage.get("total_tokens")}.items() if isinstance(v, (int, float))}
            content = str(data["choices"][0]["message"]["content"])
            gen.update(ok=True, latency_ms=round((time.time() - t0) * 1000), output_chars=len(content))
        return content
