"""Policy-based candidate ordering (cheapest, fastest, best_quality, mock) and EWMA latency tracker (hot path)."""

from collections.abc import Callable
import logging
import time

from redis.exceptions import RedisError

from shared.catalog import CatalogEntry, build_catalog, find_catalog_entry
from shared.config import RESILIENCE_CONFIG, ResilienceConfig, Settings, get_settings
from shared.models import Team

logger = logging.getLogger(__name__)

LATENCY_REDIS_KEY = "routing:ttft_ewma_ms"
DEFAULT_TTFT_MS = 500.0

_ewma_ttft_ms: dict[str, float] = {}
_last_sync_at: float = 0.0


def clear_latency_stats() -> None:
    """Reset in-memory EWMA latency stats and sync timestamp (primarily for tests)."""
    global _last_sync_at
    _ewma_ttft_ms.clear()
    _last_sync_at = 0.0


def get_provider_ttft_ms(provider: str) -> float:
    """Return the rolling EWMA time-to-first-token (ms) for a provider."""
    return _ewma_ttft_ms.get(provider, DEFAULT_TTFT_MS)


def record_provider_ttft(provider: str, ttft_ms: float, alpha: float = 0.3) -> float:
    """Update the in-memory EWMA TTFT for a real provider."""
    if provider == "mock" or ttft_ms < 0:
        return get_provider_ttft_ms(provider)
    prev = _ewma_ttft_ms.get(provider)
    updated = ttft_ms if prev is None else (alpha * ttft_ms + (1.0 - alpha) * prev)
    _ewma_ttft_ms[provider] = updated
    return updated


async def sync_latency_stats(
    redis_client,
    config: ResilienceConfig | None = None,
    *,
    force: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Sync in-memory EWMA TTFT values with Redis at most once every 10s (off the hot path)."""
    global _last_sync_at
    resilience_cfg = config or RESILIENCE_CONFIG
    now = clock()
    if not force and _last_sync_at > 0 and (now - _last_sync_at) < resilience_cfg.latency_sync_interval_seconds:
        return False
    if redis_client is None:
        return False

    _last_sync_at = now
    try:
        async with redis_client.pipeline(transaction=False) as pipe:
            if _ewma_ttft_ms:
                pipe.hset(
                    LATENCY_REDIS_KEY,
                    mapping={name: f"{val:.3f}" for name, val in _ewma_ttft_ms.items()},
                )
            pipe.hgetall(LATENCY_REDIS_KEY)
            results = await pipe.execute()
        remote = results[-1] if results else {}
        if isinstance(remote, dict):
            for name, raw_val in remote.items():
                if name not in _ewma_ttft_ms:
                    try:
                        _ewma_ttft_ms[name] = float(raw_val)
                    except (TypeError, ValueError):
                        continue
        return True
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Latency Redis sync skipped: %s", type(exc).__name__)
        return False


def configured_provider_keys(settings: Settings) -> dict[str, str]:
    """Return non-empty API keys keyed by real provider name."""
    raw = {
        "groq": settings.GROQ_API_KEY.strip(),
        "gemini": settings.GEMINI_API_KEY.strip(),
        "openrouter": settings.OPENROUTER_API_KEY.strip(),
    }
    return {name: key for name, key in raw.items() if key}


def _policy_sort_key(entry: CatalogEntry, policy: str, usd_inr_rate: float) -> tuple:
    price_inr = entry.inr_in_per_1m(usd_inr_rate) + entry.inr_out_per_1m(usd_inr_rate)
    if policy == "fastest":
        return (get_provider_ttft_ms(entry.provider), price_inr, entry.quality_rank)
    if policy == "best_quality":
        return (entry.quality_rank, price_inr)
    # Default: "cheapest"
    return (price_inr, entry.quality_rank)


def candidates(
    team: Team,
    model_requested: str,
    settings: Settings | None = None,
) -> list[tuple[str, str]]:
    """Return ordered (provider, model_id) candidates for the team's policy."""
    if team.policy == "mock":
        mock_model = model_requested if model_requested and model_requested != "auto" else "mock-model"
        return [("mock", mock_model)]

    cfg = settings or get_settings()
    api_keys = configured_provider_keys(cfg)
    configured_entries = [
        entry for entry in build_catalog(cfg) if entry.provider in api_keys
    ]
    if not configured_entries:
        return []

    ordered = sorted(
        configured_entries,
        key=lambda entry: _policy_sort_key(entry, team.policy, cfg.USD_INR_RATE),
    )

    exact = find_catalog_entry(configured_entries, model_requested)
    if exact is not None:
        result = [(exact.provider, exact.model_id)]
        for entry in ordered:
            if entry.provider == exact.provider and entry.model_id == exact.model_id:
                continue
            result.append((entry.provider, entry.model_id))
        return result

    return [(entry.provider, entry.model_id) for entry in ordered]
