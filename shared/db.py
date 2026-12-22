"""Manages the asyncpg PostgreSQL connection pool and single-retry helpers; off the hot path in Step 1."""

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


async def create_db_pool(database_url: str) -> asyncpg.Pool:
    """Create an asyncpg connection pool (min_size=1 for Neon), retrying once on connection error."""
    clean_url = sanitize_database_url(database_url)
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return await asyncpg.create_pool(
                dsn=clean_url,
                min_size=1,
                max_size=10,
                command_timeout=30.0,
            )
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
