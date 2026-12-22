"""POST /v1/chat/completions handler (on the gateway hot path): validates requests, relays providers, streams SSE."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import json
import time
from typing import Any
import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gateway.auth import require_team
from gateway.errors import GatewayError
from gateway.providers.base import Provider, ProviderError
from gateway.providers.openai_compat import OpenAICompatProvider, create_shared_http_client
from shared.catalog import build_catalog, find_catalog_entry
from shared.config import Settings, get_settings
from shared.models import Team
from shared.pricing import compute_cost_inr

router = APIRouter(tags=["chat"])


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completion payload allowing extra fields for tools and provider options."""

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None


@dataclass
class RequestContext:
    """Mutable per-request state and timing metrics populated along the hot path."""

    request_id: str
    team: Team
    model_requested: str
    provider: str = ""
    model_used: str = ""
    started_at: float = field(default_factory=time.monotonic)
    ttft_ms: float | None = None
    total_ms: float | None = None
    provider_ms: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    usage_estimated: bool = False
    cost_inr: float = 0.0
    cache_hit: bool = False
    fallbacks: int = 0
    status: int = 200
    error: str | None = None


def _get_http_client(request: Request) -> httpx.AsyncClient:
    """Return the shared app httpx.AsyncClient, initializing lazily if lifespan was skipped."""
    client = getattr(request.app.state, "http_client", None)
    if client is None:
        client = create_shared_http_client()
        request.app.state.http_client = client
    return client


def _configured_api_keys(settings: Settings) -> dict[str, str]:
    """Return non-empty API keys keyed by real provider name."""
    candidates = {
        "groq": settings.GROQ_API_KEY.strip(),
        "gemini": settings.GEMINI_API_KEY.strip(),
        "openrouter": settings.OPENROUTER_API_KEY.strip(),
    }
    return {name: key for name, key in candidates.items() if key}


def _select_provider_and_model(
    settings: Settings,
    http_client: httpx.AsyncClient,
    requested_model: str,
) -> tuple[Provider, str]:
    """Exact catalog match -> that provider; anything else -> first configured real provider."""
    catalog = build_catalog(settings)
    api_keys = _configured_api_keys(settings)

    entry = find_catalog_entry(catalog, requested_model)
    if entry is not None:
        api_key = api_keys.get(entry.provider)
        if not api_key:
            raise GatewayError(
                status_code=502,
                message=f"Provider '{entry.provider}' is not configured.",
                error_type="api_error",
                code="provider_not_configured",
            )
        return OpenAICompatProvider(entry.provider, api_key, http_client), entry.model_id

    for candidate in catalog:
        api_key = api_keys.get(candidate.provider)
        if api_key:
            return OpenAICompatProvider(candidate.provider, api_key, http_client), candidate.model_id

    raise GatewayError(
        status_code=502,
        message="No real LLM providers are configured.",
        error_type="api_error",
        code="no_providers_configured",
    )


def _map_provider_error(exc: ProviderError) -> GatewayError:
    """Convert upstream ProviderError into an OpenAI-shaped GatewayError."""
    if exc.status == 429:
        return GatewayError(429, exc.message, "rate_limit_error", "upstream_rate_limit")
    if 400 <= exc.status < 500:
        return GatewayError(exc.status, exc.message, "invalid_request_error", "upstream_bad_request")
    return GatewayError(502, exc.message, "api_error", "upstream_error")


def _estimate_tokens(char_count: int) -> int:
    """Estimate token count using ~4 chars per token."""
    return max(1, char_count // 4) if char_count > 0 else 0


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate input prompt tokens from raw message characters."""
    chars = sum(len(json.dumps(msg, ensure_ascii=False)) for msg in messages)
    return max(1, chars // 4)


def _count_completion_chars(response: dict[str, Any]) -> int:
    """Count generated characters in a non-streaming response."""
    total = 0
    for choice in response.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message") or {}
        if isinstance(msg.get("content"), str):
            total += len(msg["content"])
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                total += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return total


def _count_chunk_chars(chunk: dict[str, Any]) -> int:
    """Count generated characters in a streaming SSE chunk."""
    total = 0
    for choice in chunk.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta") or {}
        if isinstance(delta.get("content"), str):
            total += len(delta["content"])
        for tc in delta.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                total += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return total


def _tomato_headers(ctx: RequestContext) -> dict[str, str]:
    """Return Tomato response metadata headers."""
    return {
        "X-Tomato-Request-Id": ctx.request_id,
        "X-Tomato-Provider": ctx.provider,
        "X-Tomato-Model": ctx.model_used,
    }


def _format_sse_chunk(
    chunk: dict[str, Any],
    stable_id: str,
    requested_model: str,
    client_wants_usage: bool,
) -> str | None:
    """Normalize id/model on an SSE chunk and strip/drop usage unless client asked for it."""
    chunk["id"] = stable_id
    chunk["model"] = requested_model
    has_usage = isinstance(chunk.get("usage"), dict)

    if has_usage and not client_wants_usage:
        if not chunk.get("choices"):
            return None
        chunk.pop("usage", None)

    return f"data: {json.dumps(chunk)}\n\n"


async def _handle_non_streaming(
    provider: Provider,
    body_dict: dict[str, Any],
    body: ChatCompletionRequest,
    ctx: RequestContext,
    settings: Settings,
) -> JSONResponse:
    """Execute a non-streaming completion, normalize model/usage, and return JSON."""
    provider_started = time.monotonic()
    try:
        result = await provider.complete(body_dict, ctx.model_used)
    except ProviderError as exc:
        ctx.status = exc.status
        ctx.error = exc.message
        raise _map_provider_error(exc) from exc

    ctx.provider_ms = (time.monotonic() - provider_started) * 1000.0
    result["model"] = body.model

    usage = result.get("usage")
    if (
        isinstance(usage, dict)
        and usage.get("prompt_tokens") is not None
        and usage.get("completion_tokens") is not None
    ):
        ctx.tokens_in = int(usage["prompt_tokens"])
        ctx.tokens_out = int(usage["completion_tokens"])
        ctx.usage_estimated = False
    else:
        ctx.tokens_in = _estimate_prompt_tokens(body.messages)
        ctx.tokens_out = _estimate_tokens(_count_completion_chars(result))
        ctx.usage_estimated = True
        result["usage"] = {
            "prompt_tokens": ctx.tokens_in,
            "completion_tokens": ctx.tokens_out,
            "total_tokens": ctx.tokens_in + ctx.tokens_out,
        }

    ctx.cost_inr = compute_cost_inr(ctx.model_used, ctx.tokens_in, ctx.tokens_out, settings.USD_INR_RATE)
    ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
    return JSONResponse(status_code=200, content=result, headers=_tomato_headers(ctx))


async def _handle_streaming(
    provider: Provider,
    body_dict: dict[str, Any],
    body: ChatCompletionRequest,
    ctx: RequestContext,
    settings: Settings,
) -> StreamingResponse:
    """Peek first chunk before sending headers, then relay SSE chunks immediately."""
    client_wants_usage = bool((body.stream_options or {}).get("include_usage", False))
    stable_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    provider_started = time.monotonic()
    stream_iter: AsyncIterator[dict[str, Any]] = provider.stream(body_dict, ctx.model_used)

    try:
        first_chunk = await anext(stream_iter, None)
    except ProviderError as exc:
        ctx.status = exc.status
        ctx.error = exc.message
        raise _map_provider_error(exc) from exc

    if first_chunk is not None:
        ctx.ttft_ms = (time.monotonic() - ctx.started_at) * 1000.0

    async def event_generator() -> AsyncIterator[str]:
        saw_usage = False
        output_chars = 0

        def process_chunk(chunk: dict[str, Any]) -> str | None:
            nonlocal saw_usage, output_chars
            usage = chunk.get("usage")
            if (
                isinstance(usage, dict)
                and usage.get("prompt_tokens") is not None
                and usage.get("completion_tokens") is not None
            ):
                ctx.tokens_in = int(usage["prompt_tokens"])
                ctx.tokens_out = int(usage["completion_tokens"])
                saw_usage = True
            output_chars += _count_chunk_chars(chunk)
            return _format_sse_chunk(chunk, stable_id, body.model, client_wants_usage)

        try:
            if first_chunk is not None:
                sse_line = process_chunk(first_chunk)
                if sse_line is not None:
                    yield sse_line

            async for chunk in stream_iter:
                sse_line = process_chunk(chunk)
                if sse_line is not None:
                    yield sse_line
        except ProviderError as exc:
            ctx.status = exc.status
            ctx.error = exc.message
            err_payload = {
                "error": {
                    "message": exc.message,
                    "type": "api_error",
                    "code": "upstream_error",
                }
            }
            yield f"data: {json.dumps(err_payload)}\n\n"
            yield "data: [DONE]\n\n"
            return

        ctx.provider_ms = (time.monotonic() - provider_started) * 1000.0
        if not saw_usage:
            ctx.tokens_in = _estimate_prompt_tokens(body.messages)
            ctx.tokens_out = _estimate_tokens(output_chars)
            ctx.usage_estimated = True
            if client_wants_usage:
                synthetic_usage = {
                    "id": stable_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": ctx.tokens_in,
                        "completion_tokens": ctx.tokens_out,
                        "total_tokens": ctx.tokens_in + ctx.tokens_out,
                    },
                }
                yield f"data: {json.dumps(synthetic_usage)}\n\n"

        ctx.cost_inr = compute_cost_inr(
            ctx.model_used, ctx.tokens_in, ctx.tokens_out, settings.USD_INR_RATE
        )
        ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
        yield "data: [DONE]\n\n"

    headers = {
        **_tomato_headers(ctx),
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(event_generator(), media_type="text/event-stream", headers=headers)


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    team: Team = Depends(require_team),
):
    """OpenAI-compatible /v1/chat/completions endpoint supporting SSE streaming and tool calls."""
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

    settings = getattr(request.app.state, "settings", None) or get_settings()
    http_client = _get_http_client(request)
    provider, model_used = _select_provider_and_model(settings, http_client, body.model)

    ctx = RequestContext(
        request_id=f"req_{uuid.uuid4().hex[:16]}",
        team=team,
        model_requested=body.model,
        provider=provider.name,
        model_used=model_used,
    )
    request.state.ctx = ctx

    if body.stream:
        return await _handle_streaming(provider, raw_payload, body, ctx, settings)
    return await _handle_non_streaming(provider, raw_payload, body, ctx, settings)
