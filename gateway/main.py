"""FastAPI gateway data-plane entrypoint; runs migrations, owns shared HTTP client, mounts chat and eval hooks."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from gateway.chat import router as chat_router
from gateway.errors import register_error_handlers
from gateway.eval_hooks import router as eval_hooks_router
from gateway.portal import router as portal_router
from gateway.providers.openai_compat import create_shared_http_client
from scripts.migrate import run_migrations
from shared.breaker import CircuitBreaker
from shared.config import RESILIENCE_CONFIG
from shared.health import build_lifespan, run_health_check

logger = logging.getLogger(__name__)


async def _on_gateway_startup(app: FastAPI) -> None:
    """Create shared httpx.AsyncClient, circuit breaker, and run pending SQL migrations on startup."""
    app.state.http_client = create_shared_http_client()
    app.state.breaker = CircuitBreaker.from_config(app.state.redis, RESILIENCE_CONFIG)
    pool = getattr(app.state, "db_pool", None)
    if pool is None:
        logger.warning("Skipping startup migrations because Postgres pool is unavailable")
        return
    await run_migrations(pool)


async def _on_gateway_shutdown(app: FastAPI) -> None:
    """Close shared httpx.AsyncClient on gateway shutdown."""
    client = getattr(app.state, "http_client", None)
    if client is not None:
        await client.aclose()


app = FastAPI(
    title="Tomato AI Gateway",
    version="0.1.0",
    lifespan=build_lifespan(
        "gateway",
        on_startup=_on_gateway_startup,
        on_shutdown=_on_gateway_shutdown,
    ),
)
register_error_handlers(app)
app.include_router(eval_hooks_router)
app.include_router(chat_router)
app.include_router(portal_router)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify Postgres (SELECT 1) and Redis (PING) connectivity for the gateway service."""
    return await run_health_check(request.app, service="gateway")
