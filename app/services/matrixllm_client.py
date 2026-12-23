from __future__ import annotations

import os
import time
from typing import Any, Dict, List

import httpx

from app.core import tracing


class MatrixLLMClient:
    """OpenAI-compatible MatrixLLM boundary.

    matrix-ai no longer needs provider-specific routing for v2 deliberation.
    MatrixLLM owns provider/model selection and failover.
    """

    def __init__(self) -> None:
        self.base_url = os.getenv("MATRIX_LLM_BASE_URL", "http://localhost:11435/v1").rstrip("/")
        self.api_key = os.getenv("MATRIX_LLM_API_KEY", "")
        self.model = os.getenv("MATRIX_LLM_MODEL", "deepseek-r1")
        self.timeout = float(os.getenv("MATRIX_LLM_TIMEOUT", "60"))

    async def chat(self, messages: List[Dict[str, str]], *, temperature: float = 0.2) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        t0 = time.time()
        with tracing.observe("llm.matrixllm", "generation", model=self.model) as gen:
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
