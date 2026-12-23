"""Retry, exponential backoff with jitter, circuit breaker skipping, fallback, and chaos handling (hot path)."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
import random
import time
from typing import Any

from gateway.errors import GatewayError
from gateway.providers.base import Provider, ProviderError
from shared.breaker import CircuitBreaker
from shared.config import RESILIENCE_CONFIG, ResilienceConfig


@dataclass
class FallbackResult:
    """Outcome of executing a completion or opening a stream across fallback candidates."""

    provider_name: str
    model_id: str
    is_probe: bool
    response: dict[str, Any] | None = None
    first_chunk: dict[str, Any] | None = None
    stream_iter: AsyncIterator[dict[str, Any]] | None = None
    provider_ms: float | None = None


def parse_chaos_header(header_value: str | None, *, enabled: bool) -> set[str]:
    """Parse X-Tomato-Chaos: fail-provider=<name>[,<name>] when eval hooks are enabled."""
    if not enabled or not header_value:
        return set()
    failed: set[str] = set()
    for part in header_value.split(";"):
        key, sep, val = part.strip().partition("=")
        if not sep or key.strip().lower() != "fail-provider":
            continue
        for item in val.split(","):
            name = item.strip().lower()
            if name:
                failed.add(name)
    return failed


def compute_retry_delay(
    attempt: int,
    retry_after: float | None,
    *,
    base_delay: float = 0.2,
    max_retry_after: float = 2.0,
    jitter_fn: Callable[[], float] | None = None,
) -> float:
    """Compute retry sleep seconds: honour Retry-After (<= 2s) or 200ms * 2^attempt + jitter."""
    if retry_after is not None:
        return min(max(0.0, retry_after), max_retry_after)
    jitter = jitter_fn() if jitter_fn is not None else random.uniform(0.0, 0.05)
    return base_delay * (2**attempt) + max(0.0, jitter)


def map_provider_error_to_gateway(exc: ProviderError) -> GatewayError:
    """Convert a ProviderError into an OpenAI-shaped GatewayError."""
    if exc.status == 429:
        return GatewayError(429, exc.message, "rate_limit_error", "upstream_rate_limit")
    if 400 <= exc.status < 500:
        return GatewayError(exc.status, exc.message, "invalid_request_error", "upstream_bad_request")
    return GatewayError(502, exc.message, "api_error", "upstream_error")


async def _attempt_candidate(
    provider: Provider,
    body: dict[str, Any],
    model_id: str,
    *,
    stream: bool,
) -> FallbackResult:
    """Run one non-stream or stream pre-first-byte attempt on a single provider/model."""
    t0 = time.monotonic()
    if stream:
        stream_iter = provider.stream(body, model_id)
        first_chunk = await anext(stream_iter, None)
        return FallbackResult(
            provider_name=provider.name,
            model_id=model_id,
            is_probe=False,
            first_chunk=first_chunk,
            stream_iter=stream_iter,
            provider_ms=(time.monotonic() - t0) * 1000.0,
        )
    response = await provider.complete(body, model_id)
    return FallbackResult(
        provider_name=provider.name,
        model_id=model_id,
        is_probe=False,
        response=response,
        provider_ms=(time.monotonic() - t0) * 1000.0,
    )


async def call_with_fallback(
    ctx: Any,
    body: dict[str, Any],
    candidate_list: list[tuple[str, str]],
    *,
    breaker: CircuitBreaker,
    provider_factory: Callable[[str], Provider],
    chaos_providers: set[str] | None = None,
    config: ResilienceConfig | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> FallbackResult:
    """Try ordered candidates with circuit breaker checks, 1x retry + backoff, chaos, and fallback."""
    cfg = config or RESILIENCE_CONFIG
    chaos = chaos_providers or set()
    stream = bool(body.get("stream", False))
    attempts_log: list[str] = []
    skipped_providers: set[str] = set()

    for provider_name, model_id in candidate_list:
        if provider_name in skipped_providers:
            continue

        if provider_name in chaos:
            # Chaos raises a synthetic retryable 503 before any network call and never poisons the breaker.
            attempts_log.append(f"{provider_name}/{model_id}: 503 synthetic chaos")
            skipped_providers.add(provider_name)
            ctx.fallbacks += 1
            continue

        allowed, is_probe = await breaker.allow_request(provider_name)
        if not allowed:
            attempts_log.append(f"{provider_name}/{model_id}: breaker OPEN")
            skipped_providers.add(provider_name)
            ctx.fallbacks += 1
            continue

        provider = provider_factory(provider_name)
        max_attempts = 1 + max(0, cfg.retry_max_retries)

        for attempt in range(max_attempts):
            try:
                result = await _attempt_candidate(provider, body, model_id, stream=stream)
                result.is_probe = is_probe
                ctx.provider = provider_name
                ctx.model_used = model_id
                if not stream:
                    await breaker.record_success(provider_name, was_probe=is_probe)
                return result
            except ProviderError as exc:
                if not exc.retryable:
                    ctx.provider = provider_name
                    ctx.model_used = model_id
                    ctx.status = exc.status
                    ctx.error = exc.message
                    raise map_provider_error_to_gateway(exc) from exc

                attempts_log.append(f"{provider_name}/{model_id} (try {attempt + 1}): {exc.status} {exc.message}")
                if attempt + 1 < max_attempts:
                    delay = compute_retry_delay(
                        attempt,
                        exc.retry_after,
                        base_delay=cfg.retry_base_delay_seconds,
                        max_retry_after=cfg.retry_max_retry_after_seconds,
                        jitter_fn=jitter_fn,
                    )
                    await sleep_fn(delay)
                    continue

                await breaker.record_failure(provider_name, was_probe=is_probe)
                skipped_providers.add(provider_name)
                ctx.fallbacks += 1

    if not attempts_log:
        attempts_log.append("no providers configured")

    ctx.status = 502
    ctx.error = "; ".join(attempts_log)
    raise GatewayError(
        status_code=502,
        message=f"All providers failed: {'; '.join(attempts_log)}",
        error_type="api_error",
        code="all_providers_failed",
    )
