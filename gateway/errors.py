"""OpenAI-compatible error exception and FastAPI handler for the gateway (hot-path error formatting)."""

import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from gateway.traces import build_trace_event, emit_trace_event, extract_response_preview


class GatewayError(Exception):
    """Structured error rendered in OpenAI's {"error": {"message", "type", "code"}} shape."""

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str,
        code: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.headers = headers


def register_error_handlers(app: FastAPI) -> None:
    """Register OpenAI-shaped exception handlers and async error trace emission."""

    @app.exception_handler(GatewayError)
    async def handle_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        background: BackgroundTask | None = None
        headers = dict(exc.headers) if exc.headers else {}

        ctx = getattr(request.state, "ctx", None)
        if ctx is not None and not getattr(ctx, "trace_emitted", False):
            ctx.trace_emitted = True
            ctx.status = exc.status_code
            ctx.error_code = exc.code
            ctx.error = exc.message
            ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
            if not ctx.response_preview:
                ctx.response_preview = extract_response_preview(error_message=exc.message)
            headers.setdefault("X-Tomato-Request-Id", ctx.request_id)
            redis_client = getattr(request.app.state, "redis", None)
            background = BackgroundTask(emit_trace_event, redis_client, build_trace_event(ctx))

        return JSONResponse(
            status_code=exc.status_code,
            headers=headers or None,
            content={
                "error": {
                    "message": exc.message,
                    "type": exc.error_type,
                    "code": exc.code,
                }
            },
            background=background,
        )
