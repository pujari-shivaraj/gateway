"""FastAPI gateway data-plane entrypoint; runs migrations on startup and exposes /health (chat completions on hot path later)."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from scripts.migrate import run_migrations
from shared.health import build_lifespan, run_health_check

logger = logging.getLogger(__name__)


async def _on_gateway_startup(app: FastAPI) -> None:
    """Apply pending SQL migrations once Postgres is connected on gateway startup."""
    pool = getattr(app.state, "db_pool", None)
    if pool is None:
        logger.warning("Skipping startup migrations because Postgres pool is unavailable")
        return
    await run_migrations(pool)


app = FastAPI(
    title="Tomato AI Gateway",
    version="0.1.0",
    lifespan=build_lifespan("gateway", on_startup=_on_gateway_startup),
)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify Postgres (SELECT 1) and Redis (PING) connectivity for the gateway service."""
    return await run_health_check(request.app, service="gateway")
