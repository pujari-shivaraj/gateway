"""Loads and validates environment configuration via pydantic-settings plus resilience config constants."""

from dataclasses import dataclass
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ResilienceConfig:
    """Centralized circuit breaker, retry, and EWMA latency constants (Step 5)."""

    breaker_failure_threshold: int = 5
    breaker_window_seconds: float = 30.0
    breaker_open_seconds: float = 30.0
    breaker_cache_ttl_seconds: float = 2.0
    retry_max_retries: int = 1
    retry_base_delay_seconds: float = 0.2
    retry_max_retry_after_seconds: float = 2.0
    latency_sync_interval_seconds: float = 10.0
    latency_ewma_alpha: float = 0.3


RESILIENCE_CONFIG = ResilienceConfig()


@dataclass(frozen=True)
class GuardrailConfig:
    """Centralized PII, blocked-topic similarity, and embedding client constants (Step 7)."""

    blocked_topic_similarity_threshold: float = 0.80
    embed_timeout_seconds: float = 0.8
    embed_dimensions: int = 768
    embed_cache_max_entries: int = 500


GUARDRAIL_CONFIG = GuardrailConfig()


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/tomato"
    REDIS_URL: str = "redis://localhost:6379/0"

    GROQ_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""

    GROQ_MODELS: str = "openai/gpt-oss-120b,openai/gpt-oss-20b"
    GEMINI_MODELS: str = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    OPENROUTER_MODELS: str = (
        "nvidia/nemotron-3.5-lightning:free,nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    )
    GEMINI_EMBED_MODEL: str = "gemini-embedding-001"

    USD_INR_RATE: float = 85.0
    EVAL_HOOKS_ENABLED: bool = False
    ADMIN_TOKEN: str = ""
    GATEWAY_URL: str = "http://localhost:8000"
    CONTROL_URL: str = "http://localhost:8001"
    EVAL_RUNNER_KEY: str = ""
    AGENT_API_KEY: str = ""
    MOCK_DELAY_MS: int = 500
    PORT: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance validated from the current environment."""
    return Settings()
