"""Live check of each provider with real keys; skipped where a key is missing."""
import os

import pytest

from app.core.config import Settings
from app.core.inference.providers import MultiProviderChat

# Read before other tests replace the keys with fake ones.
KEYS = {name: os.getenv(key) for name, key in
        (("groq", "GROQ_API_KEY"), ("gemini", "GOOGLE_API_KEY"), ("router", "HF_TOKEN"))}


@pytest.mark.parametrize("name", KEYS)
def test_live_answer(name):
    if not KEYS[name]:
        pytest.skip(f"no key for {name}")
    assert MultiProviderChat(Settings(provider_order=[name])).chat(
        [{"role": "user", "content": "Reply with one short sentence."}], stream=False).strip()
