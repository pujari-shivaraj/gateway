"""Manages the asyncpg PostgreSQL connection pool and single-retry helpers; off the hot path in Step 2."""

import asyncio
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import asyncpg

RETRYABLE_DB_ERRORS = (
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    asyncpg.ConnectionDoesNotExistError,
    OSError,
    TimeoutError,
)

LOCAL_DB_HOSTS = {"", "localhost", "127.0.0.1", "postgres", "db"}


def sanitize_database_url(database_url: str) -> str:
    """Strip query parameters unsupported by asyncpg (e.g. Neon's channel_binding)."""
    parsed = urlparse(database_url)
    if not parsed.query:
        return database_url
    filtered = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key != "channel_binding"
    ]
    return urlunparse(parsed._replace(query=urlencode(filtered)))


def _resolve_ssl_mode(database_url: str) -> str | None:
    """Require SSL for non-local databases (Neon) unless sslmode is already explicit in DSN."""
    parsed = urlparse(database_url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if "sslmode" in query:
        return None
    host = (parsed.hostname or "").lower()
    if host not in LOCAL_DB_HOSTS:
        return "require"
    return None


async def create_db_pool(database_url: str) -> asyncpg.Pool:
    """Create an asyncpg pool for Neon (SSL, statement_cache_size=0, min=1, max=5), retrying once."""
    clean_url = sanitize_database_url(database_url)
    ssl_arg = _resolve_ssl_mode(clean_url)
    pool_kwargs: dict[str, Any] = {
        "dsn": clean_url,
        "min_size": 1,
        "max_size": 5,
        "statement_cache_size": 0,
        "command_timeout": 30.0,
    }
    if ssl_arg is not None:
        pool_kwargs["ssl"] = ssl_arg

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return await asyncpg.create_pool(**pool_kwargs)
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            last_exc = exc
            if attempt == 0:
                await asyncio.sleep(0.5)
    assert last_exc is not None
    raise last_exc


async def close_db_pool(pool: asyncpg.Pool | None) -> None:
    """Close the asyncpg connection pool gracefully on shutdown."""
    if pool is not None:
        await pool.close()


async def fetchval_with_retry(pool: asyncpg.Pool, query: str, *args: Any) -> Any:
    """Execute a scalar query with one retry on transient connection errors."""
    try:
        return await pool.fetchval(query, *args)
    except RETRYABLE_DB_ERRORS:
        return await pool.fetchval(query, *args)


async def fetchrow_with_retry(pool: asyncpg.Pool, query: str, *args: Any) -> asyncpg.Record | None:
    """Execute a single-row query with one retry on transient connection errors."""
    try:
        return await pool.fetchrow(query, *args)
    except RETRYABLE_DB_ERRORS:
        return await pool.fetchrow(query, *args)


async def fetch_with_retry(pool: asyncpg.Pool, query: str, *args: Any) -> list[asyncpg.Record]:
    """Execute a multi-row query with one retry on transient connection errors."""
    try:
        return await pool.fetch(query, *args)
    except RETRYABLE_DB_ERRORS:
        return await pool.fetch(query, *args)
