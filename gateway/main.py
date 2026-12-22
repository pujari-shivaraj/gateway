"""FastAPI gateway data-plane entrypoint; runs migrations, mounts eval hooks, and serves /v1/chat/completions."""

import logging
import time
from typing import Any
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gateway.auth import require_team
from gateway.errors import GatewayError, register_error_handlers
from gateway.eval_hooks import router as eval_hooks_router
from scripts.migrate import run_migrations
from shared.health import build_lifespan, run_health_check
from shared.models import Team

logger = logging.getLogger(__name__)


class ChatCompletionRequest(BaseModel):
    """Minimal OpenAI chat completion payload for Step 3 auth verification."""

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[dict[str, Any]] = Field(min_length=1)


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
register_error_handlers(app)
app.include_router(eval_hooks_router)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify Postgres (SELECT 1) and Redis (PING) connectivity for the gateway service."""
    return await run_health_check(request.app, service="gateway")


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    team: Team = Depends(require_team),
) -> dict[str, Any]:
    """Temporary authenticated OpenAI-compatible stub (real providers added in Step 4)."""
    try:
        raw_payload = await request.json()
        body = ChatCompletionRequest.model_validate(raw_payload)
    except (ValueError, ValidationError) as exc:
        raise GatewayError(
            status_code=422,
            message=f"Invalid request body: {exc}",
            error_type="invalid_request_error",
            code="invalid_request",
        ) from exc

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"Tomato gateway authenticated team '{team.name}'.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
