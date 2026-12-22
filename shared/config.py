"""Loads and validates environment configuration via pydantic-settings; read at startup and shared by hot-path and control-plane modules."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    MOCK_DELAY_MS: int = 500
    PORT: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance validated from the current environment."""
    return Settings()
