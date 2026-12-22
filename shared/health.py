"""Shared FastAPI lifespan and dependency health check helpers for gateway and control services; off the hot path."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool, fetchval_with_retry
from shared.redis import close_redis_client, create_redis_client, ping_redis

logger = logging.getLogger(__name__)


def build_lifespan(
    service_name: str,
    on_startup: Callable[[FastAPI], Awaitable[None]] | None = None,
    on_shutdown: Callable[[FastAPI], Awaitable[None]] | None = None,
):
    """Return a FastAPI lifespan context manager that owns Postgres and Redis clients."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        app.state.settings = settings
        app.state.service_name = service_name
        app.state.db_pool = None
        app.state.redis = None

        try:
            app.state.redis = create_redis_client(settings.REDIS_URL)
        except Exception as exc:  # noqa: BLE001 - startup continues so /health can report error name
            logger.warning("%s startup Redis client init failed: %s", service_name, type(exc).__name__)

        try:
            app.state.db_pool = await create_db_pool(settings.DATABASE_URL)
        except Exception as exc:  # noqa: BLE001 - startup continues so /health can report error name
            logger.warning("%s startup Postgres connection failed: %s", service_name, type(exc).__name__)

        if on_startup is not None:
            await on_startup(app)

        try:
            yield
        finally:
            if on_shutdown is not None:
                await on_shutdown(app)
            await close_redis_client(app.state.redis)
            await close_db_pool(app.state.db_pool)

    return lifespan


async def run_health_check(app: FastAPI, service: str) -> JSONResponse:
    """Check Postgres (SELECT 1) and Redis (PING) and return health status JSON."""
    pg_status, pg_detail = await _check_postgres(app)
    redis_status, redis_detail = await _check_redis(app)
    healthy = pg_status == "ok" and redis_status == "ok"
    if not healthy:
        logger.warning(
            "%s health check failed: postgres=%s redis=%s",
            service,
            pg_detail,
            redis_detail,
        )
    payload = {
        "status": "ok" if healthy else "error",
        "service": service,
        "postgres": pg_status,
        "redis": redis_status,
    }
    return JSONResponse(status_code=200 if healthy else 503, content=payload)


def _format_error_detail(exc: Exception) -> tuple[str, str]:
    """Return (error_class, detail_with_cause) with zero sensitive data."""
    name = type(exc).__name__
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        return name, f"{name}({type(cause).__name__})"
    return name, name


async def _check_postgres(app: FastAPI) -> tuple[str, str]:
    """Run SELECT 1 on Postgres, lazily initializing the pool if startup failed."""
    try:
        pool = getattr(app.state, "db_pool", None)
        if pool is None:
            pool = await create_db_pool(app.state.settings.DATABASE_URL)
            app.state.db_pool = pool
        await fetchval_with_retry(pool, "SELECT 1")
        return "ok", "ok"
    except Exception as exc:  # noqa: BLE001 - return exact error class name per contract
        return _format_error_detail(exc)


async def _check_redis(app: FastAPI) -> tuple[str, str]:
    """Run PING on Redis and return ('ok', 'ok') or (error_class, error_detail)."""
    try:
        client = getattr(app.state, "redis", None)
        if client is None:
            client = create_redis_client(app.state.settings.REDIS_URL)
            app.state.redis = client
        await ping_redis(client)
        return "ok", "ok"
    except Exception as exc:  # noqa: BLE001 - return exact error class name per contract
        return _format_error_detail(exc)
