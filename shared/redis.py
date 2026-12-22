"""Creates and closes the async redis-py client from REDIS_URL; used for health checks in Step 1 (hot-path rate limits and cache later)."""

import redis.asyncio as redis_async


def create_redis_client(redis_url: str) -> redis_async.Redis:
    """Build an async Redis client configured with short socket timeouts."""
    return redis_async.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=5.0,
        socket_timeout=5.0,
    )


async def close_redis_client(client: redis_async.Redis | None) -> None:
    """Close the async Redis client connection pool on shutdown."""
    if client is not None:
        await client.aclose()


async def ping_redis(client: redis_async.Redis) -> bool:
    """Send PING to Redis and return True when the server responds."""
    return bool(await client.ping())
