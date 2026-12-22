"""Provider interface and ProviderError abstraction (on the gateway hot path)."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


def is_retryable_status(status: int) -> bool:
    """Return True for 429 rate limits and 5xx server errors; False for other 4xx."""
    return status == 429 or status >= 500


class ProviderError(Exception):
    """Normalized upstream provider error carrying HTTP status and retry metadata."""

    def __init__(
        self,
        status: int,
        retryable: bool,
        message: str,
        retry_after: float | None = None,
        provider: str = "",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.message = message
        self.retry_after = retry_after
        self.provider = provider


class Provider(ABC):
    """Abstract interface implemented by all upstream LLM adapters."""

    name: str

    @abstractmethod
    async def complete(self, body: dict[str, Any], model: str) -> dict[str, Any]:
        """Execute a non-streaming chat completion request and return OpenAI-shaped JSON."""

    @abstractmethod
    def stream(self, body: dict[str, Any], model: str) -> AsyncIterator[dict[str, Any]]:
        """Stream parsed SSE chunk dicts for a chat completion request."""
