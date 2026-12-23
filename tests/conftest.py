"""Shared pytest fixture preventing .env provider keys or hook flags from leaking into offline unit tests."""

import pytest

from gateway.auth import clear_auth_cache
from gateway.prompts import clear_prompt_cache
from shared.config import get_settings
from shared.embeddings import clear_embed_cache


@pytest.fixture(autouse=True)
def _isolate_test_env(monkeypatch: pytest.MonkeyPatch):
    """Ensure unit tests never inherit real .env provider keys or live eval/admin flags."""
    for var in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "ADMIN_TOKEN",
        "EVAL_RUNNER_KEY",
        "AGENT_API_KEY",
    ):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "false")
    clear_auth_cache()
    clear_embed_cache()
    clear_prompt_cache()
    get_settings.cache_clear()
    yield
    clear_auth_cache()
    clear_embed_cache()
    clear_prompt_cache()
    get_settings.cache_clear()
