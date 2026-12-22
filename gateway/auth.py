"""Gateway Bearer API-key authentication dependency (on the hot path) with 30s memory -> 5m Redis -> Postgres lookup."""

import logging
import time

import asyncpg
from fastapi import Request
from redis.exceptions import RedisError

from gateway.errors import GatewayError
from shared.config import get_settings
from shared.db import create_db_pool, fetchrow_with_retry
from shared.keys import hash_api_key
from shared.models import Team

MEMORY_TTL_SECONDS = 30.0
REDIS_TTL_SECONDS = 300
MAX_MEMORY_ENTRIES = 4096

logger = logging.getLogger(__name__)
_memory_cache: dict[str, tuple[float, Team]] = {}

AUTH_LOOKUP_SQL = """
SELECT
    t.id,
    t.name,
    t.policy,
    t.rpm,
    t.budget_inr,
    t.budget_tokens,
    t.blocked_topics,
    t.cache_threshold,
    t.cache_ttl_s,
    t.created_at,
    k.id AS key_id,
    k.revoked
FROM api_keys k
JOIN teams t ON t.id = k.team_id
WHERE k.key_hash = $1
"""


def clear_auth_cache() -> None:
    """Clear the in-process 30s authentication cache (primarily for tests)."""
    _memory_cache.clear()


def _invalid_key_error(message: str = "Invalid API key.") -> GatewayError:
    """Build a 401 OpenAI-shaped invalid_api_key error."""
    return GatewayError(
        status_code=401,
        message=message,
        error_type="authentication_error",
        code="invalid_api_key",
    )


def _extract_bearer_token(request: Request) -> str:
    """Parse Authorization: Bearer <token> or raise 401 invalid_api_key."""
    auth_header = request.headers.get("authorization")
    if not auth_header:
        raise _invalid_key_error("Missing Authorization header.")

    scheme, sep, token = auth_header.strip().partition(" ")
    if not sep or scheme.lower() != "bearer" or not token.strip():
        raise _invalid_key_error("Invalid Authorization header; expected Bearer token.")
    return token.strip()


def _get_from_memory(key_hash: str) -> Team | None:
    """Return cached Team if present in process memory and unexpired."""
    entry = _memory_cache.get(key_hash)
    if entry is None:
        return None
    expires_at, team = entry
    if expires_at <= time.monotonic():
        _memory_cache.pop(key_hash, None)
        return None
    return team


def _set_in_memory(key_hash: str, team: Team) -> None:
    """Cache Team in process memory for 30s, pruning expired entries if full."""
    now = time.monotonic()
    if len(_memory_cache) >= MAX_MEMORY_ENTRIES:
        expired = [k for k, (exp, _) in _memory_cache.items() if exp <= now]
        for k in expired:
            _memory_cache.pop(k, None)
        if len(_memory_cache) >= MAX_MEMORY_ENTRIES:
            _memory_cache.clear()
    _memory_cache[key_hash] = (now + MEMORY_TTL_SECONDS, team)


async def _get_from_redis(redis_client, key_hash: str) -> Team | None:
    """Fetch serialized Team from Redis cache, returning None on miss or Redis error."""
    if redis_client is None:
        return None
    try:
        cached = await redis_client.get(f"auth:key:{key_hash}")
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Auth Redis read skipped: %s", type(exc).__name__)
        return None

    if not cached:
        return None
    try:
        return Team.model_validate_json(cached)
    except Exception:  # noqa: BLE001 - treat corrupted cache payload as a miss
        return None


async def _set_in_redis(redis_client, key_hash: str, team: Team) -> None:
    """Store serialized Team in Redis for 5 minutes without failing the request on Redis errors."""
    if redis_client is None:
        return
    try:
        await redis_client.set(f"auth:key:{key_hash}", team.model_dump_json(), ex=REDIS_TTL_SECONDS)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Auth Redis write skipped: %s", type(exc).__name__)


async def _get_from_postgres(request: Request, key_hash: str) -> Team:
    """Look up key_hash in Postgres, enforce non-revoked status, and return Team."""
    try:
        pool = getattr(request.app.state, "db_pool", None)
        if pool is None:
            settings = getattr(request.app.state, "settings", None) or get_settings()
            pool = await create_db_pool(settings.DATABASE_URL)
            request.app.state.db_pool = pool

        row = await fetchrow_with_retry(pool, AUTH_LOOKUP_SQL, key_hash)
    except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
        logger.warning("Auth Postgres lookup failed: %s", type(exc).__name__)
        raise GatewayError(
            status_code=502,
            message="Authentication backend unavailable.",
            error_type="api_error",
            code="auth_unavailable",
        ) from exc

    if row is None or row["revoked"]:
        raise _invalid_key_error("Invalid or revoked API key.")

    return Team(
        id=row["id"],
        name=row["name"],
        policy=row["policy"],
        rpm=int(row["rpm"]),
        budget_inr=float(row["budget_inr"]),
        budget_tokens=int(row["budget_tokens"]),
        blocked_topics=list(row["blocked_topics"] or []),
        cache_threshold=float(row["cache_threshold"]),
        cache_ttl_s=int(row["cache_ttl_s"]),
        created_at=row["created_at"],
        key_id=row["key_id"],
    )


async def require_team(request: Request) -> Team:
    """FastAPI dependency authenticating Bearer API key via memory (30s) -> Redis (5m) -> Postgres."""
    raw_key = _extract_bearer_token(request)
    key_hash = hash_api_key(raw_key)

    team = _get_from_memory(key_hash)
    if team is not None:
        return team

    redis_client = getattr(request.app.state, "redis", None)
    team = await _get_from_redis(redis_client, key_hash)
    if team is not None:
        _set_in_memory(key_hash, team)
        return team

    team = await _get_from_postgres(request, key_hash)
    await _set_in_redis(redis_client, key_hash, team)
    _set_in_memory(key_hash, team)
    return team
