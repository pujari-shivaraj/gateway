"""FastAPI gateway data-plane entrypoint; exposes /health in Step 1 (chat completions on the hot path in later steps)."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from shared.health import build_lifespan, run_health_check

app = FastAPI(
    title="Tomato AI Gateway",
    version="0.1.0",
    lifespan=build_lifespan("gateway"),
)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify Postgres (SELECT 1) and Redis (PING) connectivity for the gateway service."""
    return await run_health_check(request.app, service="gateway")
