"""Per-key RPM rate limits and per-team monthly INR/token budgets; check_limits is hot path, charge_usage runs in background."""

from collections.abc import Callable
from datetime import datetime, timezone
import logging
import time
from typing import Any
from uuid import UUID

from redis.exceptions import RedisError

from gateway.errors import GatewayError
from shared.models import Team

logger = logging.getLogger(__name__)

RPM_KEY_TTL_SECONDS = 70
MONTHLY_KEY_TTL_SECONDS = 60 * 60 * 24 * 45

# Known limit (pre-call budget check):
# Exact token counts and INR spend are unknown until the upstream provider finishes generating
# (especially when streaming). Because check_limits validates monthly spend and tokens *before*
# calling the provider and charge_usage deducts actual usage *after* the response completes, one
# request (or concurrent in-flight requests) starting below the cap can overshoot the monthly
# budget slightly. This trade-off is acceptable: it avoids over-reserving max_tokens upfront
# (which would reject small valid calls near the cap), bounds overshoot to active concurrency,
# and immediately enforces 429 budget_exceeded on all subsequent calls once charged.


def _month_bucket(now_ts: float) -> str:
    """Return YYYYMM UTC calendar month key suffix."""
    return datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y%m")


def _rpm_key(team: Team, epoch_minute: int) -> str:
    key_id = str(team.key_id or team.id)
    return f"rpm:{key_id}:{epoch_minute}"


def _spend_key(team_id: UUID | str, yyyymm: str) -> str:
    return f"spend_inr:{team_id}:{yyyymm}"


def _tokens_key(team_id: UUID | str, yyyymm: str) -> str:
    return f"tokens:{team_id}:{yyyymm}"


async def check_rpm(
    redis_client,
    team: Team,
    *,
    clock: Callable[[], float] | None = None,
) -> dict[str, str]:
    """Enforce per-key RPM via one Redis pipeline (INCR + EXPIRE 70) and return rate-limit headers."""
    if redis_client is None:
        return {
            "x-ratelimit-limit-requests": str(team.rpm),
            "x-ratelimit-remaining-requests": str(team.rpm),
        }

    now = clock() if clock is not None else time.time()
    epoch_minute = int(now // 60)
    seconds_left = max(1, 60 - int(now % 60))
    key = _rpm_key(team, epoch_minute)

    try:
        async with redis_client.pipeline(transaction=False) as pipe:
            pipe.incr(key)
            pipe.expire(key, RPM_KEY_TTL_SECONDS)
            results = await pipe.execute()
        count = int(results[0])
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("RPM Redis check skipped: %s", type(exc).__name__)
        return {
            "x-ratelimit-limit-requests": str(team.rpm),
            "x-ratelimit-remaining-requests": str(team.rpm),
        }

    remaining = max(0, team.rpm - count)
    headers = {
        "x-ratelimit-limit-requests": str(team.rpm),
        "x-ratelimit-remaining-requests": str(remaining),
    }
    if count > team.rpm:
        raise GatewayError(
            status_code=429,
            message=f"Rate limit exceeded ({team.rpm} requests per minute).",
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={**headers, "Retry-After": str(seconds_left)},
        )
    return headers


async def check_budget(
    redis_client,
    team: Team,
    *,
    clock: Callable[[], float] | None = None,
) -> None:
    """Check monthly INR and token spend via one MGET; raise 429 budget_exceeded if at/over cap."""
    if redis_client is None:
        return

    now = clock() if clock is not None else time.time()
    yyyymm = _month_bucket(now)
    s_key = _spend_key(team.id, yyyymm)
    t_key = _tokens_key(team.id, yyyymm)

    try:
        raw_spend, raw_tokens = await redis_client.mget(s_key, t_key)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Budget Redis check skipped: %s", type(exc).__name__)
        return

    spent_inr = float(raw_spend) if raw_spend is not None else 0.0
    spent_tokens = int(float(raw_tokens)) if raw_tokens is not None else 0

    if spent_inr >= team.budget_inr:
        raise GatewayError(
            status_code=429,
            message=f"Monthly INR budget exceeded ({spent_inr:.6f} / {team.budget_inr} INR).",
            error_type="insufficient_quota",
            code="budget_exceeded",
        )
    if spent_tokens >= team.budget_tokens:
        raise GatewayError(
            status_code=429,
            message=f"Monthly token budget exceeded ({spent_tokens} / {team.budget_tokens} tokens).",
            error_type="insufficient_quota",
            code="budget_exceeded",
        )


def _enforce_rpm_count(team: Team, count: int, seconds_left: int) -> dict[str, str]:
    remaining = max(0, team.rpm - count)
    headers = {
        "x-ratelimit-limit-requests": str(team.rpm),
        "x-ratelimit-remaining-requests": str(remaining),
    }
    if count > team.rpm:
        raise GatewayError(
            status_code=429,
            message=f"Rate limit exceeded ({team.rpm} requests per minute).",
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={**headers, "Retry-After": str(seconds_left)},
        )
    return headers


def _enforce_budget_values(team: Team, raw_spend: Any, raw_tokens: Any) -> None:
    spent_inr = float(raw_spend) if raw_spend is not None else 0.0
    spent_tokens = int(float(raw_tokens)) if raw_tokens is not None else 0

    if spent_inr >= team.budget_inr:
        raise GatewayError(
            status_code=429,
            message=f"Monthly INR budget exceeded ({spent_inr:.6f} / {team.budget_inr} INR).",
            error_type="insufficient_quota",
            code="budget_exceeded",
        )
    if spent_tokens >= team.budget_tokens:
        raise GatewayError(
            status_code=429,
            message=f"Monthly token budget exceeded ({spent_tokens} / {team.budget_tokens} tokens).",
            error_type="insufficient_quota",
            code="budget_exceeded",
        )


async def check_limits(
    redis_client,
    team: Team,
    *,
    clock: Callable[[], float] | None = None,
) -> dict[str, str]:
    """Run RPM and monthly budget checks in one Redis pipeline (fallback to check_rpm + check_budget)."""
    if redis_client is None:
        return {
            "x-ratelimit-limit-requests": str(team.rpm),
            "x-ratelimit-remaining-requests": str(team.rpm),
        }

    now = clock() if clock is not None else time.time()
    epoch_minute = int(now // 60)
    seconds_left = max(1, 60 - int(now % 60))
    yyyymm = _month_bucket(now)
    r_key = _rpm_key(team, epoch_minute)
    s_key = _spend_key(team.id, yyyymm)
    t_key = _tokens_key(team.id, yyyymm)

    pipe = redis_client.pipeline(transaction=False)
    if hasattr(pipe, "get"):
        try:
            async with pipe:
                pipe.incr(r_key)
                pipe.expire(r_key, RPM_KEY_TTL_SECONDS)
                pipe.get(s_key)
                pipe.get(t_key)
                results = await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Limits Redis pipeline skipped: %s", type(exc).__name__)
            return {
                "x-ratelimit-limit-requests": str(team.rpm),
                "x-ratelimit-remaining-requests": str(team.rpm),
            }

        rate_headers = _enforce_rpm_count(team, int(results[0]), seconds_left)
        _enforce_budget_values(team, results[2], results[3])
        return rate_headers

    rate_headers = await check_rpm(redis_client, team, clock=clock)
    await check_budget(redis_client, team, clock=clock)
    return rate_headers


async def charge_usage(
    redis_client,
    team_id: UUID | str,
    *,
    tokens_total: int,
    cost_inr_amount: float,
    clock: Callable[[], float] | None = None,
) -> None:
    """Charge monthly token and INR spend in Redis via one pipeline (runs off the hot path)."""
    if redis_client is None or (tokens_total <= 0 and cost_inr_amount <= 0):
        return

    now = clock() if clock is not None else time.time()
    yyyymm = _month_bucket(now)
    s_key = _spend_key(team_id, yyyymm)
    t_key = _tokens_key(team_id, yyyymm)

    try:
        async with redis_client.pipeline(transaction=False) as pipe:
            if tokens_total > 0:
                pipe.incrby(t_key, int(tokens_total))
                pipe.expire(t_key, MONTHLY_KEY_TTL_SECONDS)
            if cost_inr_amount > 0:
                pipe.incrbyfloat(s_key, float(cost_inr_amount))
                pipe.expire(s_key, MONTHLY_KEY_TTL_SECONDS)
            await pipe.execute()
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Usage Redis charge skipped for team=%s: %s", team_id, type(exc).__name__)
