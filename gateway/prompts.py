"""Prompt version resolver with 10-second per-name process memory cache for active promotions (hot path)."""

from collections.abc import Callable
from dataclasses import dataclass
import logging
import time

import asyncpg

from gateway.errors import GatewayError
from shared.db import fetchrow_with_retry

ACTIVE_PROMPT_TTL_SECONDS = 10.0
MAX_ACTIVE_PROMPT_ENTRIES = 1024

logger = logging.getLogger(__name__)

FETCH_ACTIVE_PROMPT_SQL = """
SELECT
    p.name,
    pv.version,
    pv.system_template,
    pv.variables
FROM prompts p
JOIN active_versions av ON av.prompt_id = p.id
JOIN prompt_versions pv ON pv.id = av.version_id
WHERE p.name = $1
"""

FETCH_VERSION_PROMPT_SQL = """
SELECT
    p.name,
    pv.version,
    pv.system_template,
    pv.variables
FROM prompts p
JOIN prompt_versions pv ON pv.prompt_id = p.id
WHERE p.name = $1 AND pv.version = $2
"""


@dataclass(frozen=True)
class ResolvedPrompt:
    """Resolved prompt version template and declared variables."""

    name: str
    version: int
    system_template: str
    variables: list[str]


# Cache of active prompt version per prompt name: name -> (expires_at, ResolvedPrompt).
_active_prompt_cache: dict[str, tuple[float, ResolvedPrompt]] = {}


def clear_prompt_cache() -> None:
    """Clear the 10-second active prompt process memory cache (primarily for tests)."""
    _active_prompt_cache.clear()


def _get_cached_active(name: str, now: float) -> ResolvedPrompt | None:
    entry = _active_prompt_cache.get(name)
    if entry is None:
        return None
    expires_at, resolved = entry
    if expires_at <= now:
        _active_prompt_cache.pop(name, None)
        return None
    return resolved


def _set_cached_active(name: str, resolved: ResolvedPrompt, now: float) -> None:
    if len(_active_prompt_cache) >= MAX_ACTIVE_PROMPT_ENTRIES:
        expired = [k for k, (exp, _) in _active_prompt_cache.items() if exp <= now]
        for k in expired:
            _active_prompt_cache.pop(k, None)
        if len(_active_prompt_cache) >= MAX_ACTIVE_PROMPT_ENTRIES:
            _active_prompt_cache.clear()
    _active_prompt_cache[name] = (now + ACTIVE_PROMPT_TTL_SECONDS, resolved)


def _row_to_prompt(row) -> ResolvedPrompt:
    data = dict(row)
    return ResolvedPrompt(
        name=str(data["name"]),
        version=int(data["version"]),
        system_template=str(data["system_template"]),
        variables=list(data.get("variables") or []),
    )


async def resolve_prompt(
    db_pool,
    name: str,
    version: int | None = None,
    *,
    clock: Callable[[], float] | None = None,
) -> ResolvedPrompt:
    """Load an explicit prompt version or the cached active version (10s TTL) from Postgres."""
    clean_name = name.strip()
    if not clean_name:
        raise GatewayError(
            status_code=400,
            message="Prompt name must not be empty.",
            error_type="invalid_request_error",
            code="prompt_not_found",
        )

    now = clock() if clock is not None else time.monotonic()

    if version is None:
        cached = _get_cached_active(clean_name, now)
        if cached is not None:
            return cached

    if db_pool is None:
        raise GatewayError(
            status_code=502,
            message="Prompt registry database unavailable.",
            error_type="api_error",
            code="prompt_unavailable",
        )

    try:
        if version is not None:
            row = await fetchrow_with_retry(db_pool, FETCH_VERSION_PROMPT_SQL, clean_name, version)
        else:
            row = await fetchrow_with_retry(db_pool, FETCH_ACTIVE_PROMPT_SQL, clean_name)
    except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
        logger.warning("Prompt registry lookup failed (%s): %s", clean_name, type(exc).__name__)
        raise GatewayError(
            status_code=502,
            message="Prompt registry database unavailable.",
            error_type="api_error",
            code="prompt_unavailable",
        ) from exc

    if row is None:
        ver_label = f"v{version}" if version is not None else "active version"
        raise GatewayError(
            status_code=400,
            message=f"Prompt '{clean_name}' ({ver_label}) not found.",
            error_type="invalid_request_error",
            code="prompt_not_found",
        )

    resolved = _row_to_prompt(row)
    if version is None:
        _set_cached_active(clean_name, resolved, now)
    return resolved
