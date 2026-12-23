"""Creates and closes the async redis-py client from REDIS_URL (including Upstash rediss:// TLS); off the hot path in Step 2."""

from typing import Any

import redis.asyncio as redis_async


def create_redis_client(
    redis_url: str,
    *,
    socket_timeout: float | None = 5.0,
) -> redis_async.Redis:
    """Build an async Redis client configured for local redis:// and Upstash rediss:// URLs."""
    clean_url = redis_url.strip()
    kwargs: dict[str, Any] = {
        "decode_responses": True,
        "socket_connect_timeout": 5.0,
        "socket_timeout": socket_timeout,
        "socket_keepalive": True,
        "retry_on_timeout": True,
    }
    if clean_url.startswith("rediss://"):
        kwargs["ssl_cert_reqs"] = "required"
    return redis_async.from_url(clean_url, **kwargs)


async def close_redis_client(client: redis_async.Redis | None) -> None:
    """Close the async Redis client connection pool on shutdown."""
    if client is not None:
        await client.aclose()


async def ping_redis(client: redis_async.Redis) -> bool:
    """Send PING to Redis and return True when the server responds."""
    return bool(await client.ping())
