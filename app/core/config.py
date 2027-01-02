from __future__ import annotations

import os
from typing import List, Optional

import yaml
from pydantic import AliasChoices, AnyHttpUrl, BaseModel, Field

from .catalog_scope import ReadProfile


class ModelCfg(BaseModel):
    # Models are chosen at run time (app/core/inference/model_catalog.py).
    # A name here is an optional pin that is tried before the chosen ones.
    name: Optional[str] = None       # HF Router
    fallback: Optional[str] = None   # HF Router, second pin
    provider: Optional[str] = None   # HF Router host added to the pins
    groq_model: Optional[str] = None
    gemini_model: Optional[str] = None

    allow_premium: bool = False  # Gemini classes above Flash
    max_price: float = 1.0       # HF Router, USD per million output tokens

    max_new_tokens: int = 1024  # includes the tokens a model spends on reasoning
    temperature: float = 0.2

class LimitsCfg(BaseModel):
    rate_per_min: int = 60
    # All clients together: a client can fake its address, not this count.
    total_model_calls_per_min: int = 120
    cache_size: int = 256

class RagCfg(BaseModel):
    index_dataset: Optional[str] = None
    top_k: int = 4

class MatrixHubCfg(BaseModel):
    # None preserves the legacy routes. An explicit empty list fails closed.
    read_profiles: list[ReadProfile] | None = Field(default=None, max_length=32)
    base_url: AnyHttpUrl = "https://api.matrixhub.io"
    # Optional token (admin endpoints are NOT expected to be used by matrix-ai)
    token: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MATRIX_HUB_TOKEN", "MATRIX_TOKEN", "API_TOKEN"),
        description="Bearer token if ever required (read-only usage preferred)",
    )

class SecurityCfg(BaseModel):
    admin_token: Optional[str] = None

class Settings(BaseModel):
    model: ModelCfg = ModelCfg()
    limits: LimitsCfg = LimitsCfg()
    rag: RagCfg = RagCfg()
    matrixhub: MatrixHubCfg = MatrixHubCfg()
    security: SecurityCfg = SecurityCfg()

    # New
    provider_order: List[str] = ["groq", "gemini", "router"]  # cascade order
    chat_backend: str = "multi"   # was "router"; "multi" enables cascade
    chat_stream: bool = True

    @staticmethod
    def load() -> "Settings":
        path = os.getenv("SETTINGS_FILE", "configs/settings.yaml")
        data = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

        settings = Settings.model_validate(data)

        # Existing env overrides
        if "MODEL_NAME" in os.environ:
            settings.model.name = os.environ["MODEL_NAME"]
        if "MODEL_FALLBACK" in os.environ:
            settings.model.fallback = os.environ["MODEL_FALLBACK"]
        if "MODEL_PROVIDER" in os.environ:
            settings.model.provider = os.environ["MODEL_PROVIDER"]
        if "ADMIN_TOKEN" in os.environ:
            settings.security.admin_token = os.environ["ADMIN_TOKEN"]
        if "RATE_LIMITS" in os.environ:
            settings.limits.rate_per_min = int(os.environ["RATE_LIMITS"])
        if "MODEL_CALLS_PER_MIN" in os.environ:
            settings.limits.total_model_calls_per_min = int(os.environ["MODEL_CALLS_PER_MIN"])
        if "HF_CHAT_BACKEND" in os.environ:
            settings.chat_backend = os.environ["HF_CHAT_BACKEND"].strip().lower()
        if "CHAT_STREAM" in os.environ:
            settings.chat_stream = os.environ["CHAT_STREAM"].lower() in ("1","true","yes","on")

        # New env overrides
        if "GROQ_MODEL" in os.environ:
            settings.model.groq_model = os.environ["GROQ_MODEL"]
        if "GEMINI_MODEL" in os.environ:
            settings.model.gemini_model = os.environ["GEMINI_MODEL"]
        if "ALLOW_PREMIUM_MODELS" in os.environ:
            settings.model.allow_premium = os.environ["ALLOW_PREMIUM_MODELS"].lower() in ("1", "true", "yes", "on")
        if "MODEL_MAX_PRICE" in os.environ:
            settings.model.max_price = float(os.environ["MODEL_MAX_PRICE"])
        if "PROVIDER_ORDER" in os.environ:
            settings.provider_order = [p.strip().lower() for p in os.environ["PROVIDER_ORDER"].split(",") if p.strip()]

        # Matrix Hub token (ecosystem-standard names)
        for env_name in ("MATRIX_HUB_TOKEN", "MATRIX_TOKEN", "API_TOKEN"):
            if env_name in os.environ:
                settings.matrixhub.token = os.environ[env_name]
                break

        # Default to cascade
        if settings.chat_backend not in ("multi", "router"):
            settings.chat_backend = "multi"

        return settings
