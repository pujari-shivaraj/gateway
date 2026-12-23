"""POST /v1/chat/completions handler (on the gateway hot path): auth, limits, routing, SSE, charging, tracing."""

import asyncio
from collections.abc import AsyncIterator
from copy import deepcopy
import json
import time
from typing import Any
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gateway.auth import require_team
from gateway.cache import (
    SSE_REPLAY_CHUNK_CHARS,
    CacheLookupResult,
    increment_cache_hit,
    lookup_cache,
    should_store_response,
    store_cache_entry,
)
from gateway.errors import GatewayError
from gateway.limits import charge_usage, check_limits
from gateway.policy import check_blocked_topics
from gateway.prompts import resolve_prompt
from gateway.providers.base import Provider, ProviderError
from gateway.providers.mock import MockProvider
from gateway.providers.openai_compat import OpenAICompatProvider, create_shared_http_client
from gateway.resilience import call_with_fallback, parse_chaos_header
from gateway.router import candidates, configured_provider_keys, record_provider_ttft, sync_latency_stats
from gateway.schema import consume_buffered_stream, enforce_response_schema, parse_response_format
from gateway.traces import (
    RequestContext,
    build_trace_event,
    emit_trace_event,
    emit_usage_and_trace_event,
    extract_prompt_preview,
    extract_response_preview,
)
from shared.breaker import CircuitBreaker
from shared.config import RESILIENCE_CONFIG, Settings, get_settings
from shared.db import create_db_pool
from shared.models import Team
from shared.pii import redact_messages
from shared.pricing import cost_inr
from shared.templates import MissingPromptVariableError, render_template

router = APIRouter(tags=["chat"])


async def init_request_context(request: Request) -> RequestContext:
    """Create RequestContext async (no threadpool) before auth so all outcomes emit traces."""
    raw_session = (request.headers.get("x-tomato-session") or "").strip()
    ctx = RequestContext(
        request_id=f"req_{uuid.uuid4().hex[:16]}",
        session_id=raw_session[:128] or None,
    )
    request.state.ctx = ctx
    return ctx


class PromptReference(BaseModel):
    """Versioned prompt reference embedded on POST /v1/chat/completions requests."""

    name: str = Field(min_length=1)
    variables: dict[str, Any] | None = None
    version: int | None = Field(default=None, ge=1)


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completion payload allowing extra fields for tools and provider options."""

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    prompt: PromptReference | None = None


def _get_http_client(request: Request) -> httpx.AsyncClient:
    """Return the shared app httpx.AsyncClient, initializing lazily if lifespan was skipped."""
    client = getattr(request.app.state, "http_client", None)
    if client is None:
        client = create_shared_http_client()
        request.app.state.http_client = client
    return client


def _get_breaker(request: Request) -> CircuitBreaker:
    """Return the shared CircuitBreaker, initializing lazily if lifespan was skipped."""
    breaker = getattr(request.app.state, "breaker", None)
    if breaker is None:
        redis_client = getattr(request.app.state, "redis", None)
        breaker = CircuitBreaker.from_config(redis_client, RESILIENCE_CONFIG)
        request.app.state.breaker = breaker
    return breaker


def _make_provider_factory(settings: Settings, http_client: httpx.AsyncClient):
    """Create a factory turning provider name into a Provider instance."""
    api_keys = configured_provider_keys(settings)

    def factory(provider_name: str) -> Provider:
        if provider_name == "mock":
            return MockProvider(delay_ms=settings.MOCK_DELAY_MS)
        api_key = api_keys.get(provider_name, "")
        return OpenAICompatProvider(provider_name, api_key, http_client)

    return factory


def _estimate_tokens(char_count: int) -> int:
    """Estimate token count using ~4 chars per token."""
    return max(1, char_count // 4) if char_count > 0 else 0


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate input prompt tokens from raw message characters."""
    chars = sum(len(json.dumps(msg, ensure_ascii=False)) for msg in messages)
    return max(1, chars // 4)


def _extract_provider_usage(usage: Any) -> tuple[int, int, int] | None:
    """Return (tokens_in, tokens_out, tokens_total) from provider usage dict, or None."""
    if not isinstance(usage, dict):
        return None
    if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
        return None
    tokens_in = int(usage["prompt_tokens"])
    tokens_out = int(usage["completion_tokens"])
    tokens_total = (
        int(usage["total_tokens"])
        if usage.get("total_tokens") is not None
        else tokens_in + tokens_out
    )
    return tokens_in, tokens_out, tokens_total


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


def _tomato_headers(ctx: RequestContext, *, include_cost: bool = False) -> dict[str, str]:
    """Return Tomato response metadata headers plus rate-limit and cache headers."""
    headers = {
        **ctx.rate_limit_headers,
        "X-Tomato-Request-Id": ctx.request_id,
        "X-Tomato-Provider": ctx.provider,
        "X-Tomato-Model": ctx.model_used,
        "X-Tomato-Fallbacks": str(ctx.fallbacks),
    }
    if ctx.cache_hit is True:
        headers["X-Tomato-Cache"] = "hit"
    elif ctx.cache_hit is False:
        headers["X-Tomato-Cache"] = "miss"
    if include_cost:
        headers["X-Tomato-Cost-INR"] = f"{ctx.cost_inr:.6f}"
        if ctx.total_ms is not None:
            headers["X-Tomato-Latency-Ms"] = f"{ctx.total_ms:.2f}"
    return headers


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

    return f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"


async def _record_latency_background(
    provider_name: str,
    latency_ms: float | None,
    redis_client,
) -> None:
    """Update EWMA latency stats and sync to Redis every 10s off the hot path."""
    if not provider_name or provider_name == "mock":
        return
    if latency_ms is not None:
        record_provider_ttft(provider_name, latency_ms, alpha=RESILIENCE_CONFIG.latency_ewma_alpha)
    await sync_latency_stats(redis_client, RESILIENCE_CONFIG)


def _schedule_cache_store_if_eligible(
    background_tasks: BackgroundTasks,
    db_pool,
    team: Team,
    cache_lookup: CacheLookupResult | None,
    response: dict[str, Any],
) -> None:
    """Schedule Postgres cache insert in background when eligible, embedded, and stop without tool_calls."""
    if (
        cache_lookup is None
        or not cache_lookup.eligible
        or cache_lookup.embedding is None
        or cache_lookup.exact_hash is None
    ):
        return
    if not should_store_response(response):
        return
    background_tasks.add_task(
        store_cache_entry,
        db_pool,
        team_id=team.id,
        exact_hash=cache_lookup.exact_hash,
        embedding=cache_lookup.embedding,
        entities=cache_lookup.entities or [],
        response=deepcopy(response),
        ttl_s=team.cache_ttl_s,
    )


def _build_cache_hit_response(
    cache_lookup: CacheLookupResult,
    body: ChatCompletionRequest,
    ctx: RequestContext,
    db_pool,
    redis_client,
    background_tasks: BackgroundTasks,
) -> JSONResponse | StreamingResponse:
    """Serve a semantic cache hit (with fresh id, zero cost, no budget charge, and ~20-char SSE replay)."""
    assert cache_lookup.hit is not None
    cached_resp = deepcopy(cache_lookup.hit.response)
    stored_model = str(cached_resp.get("model") or body.model)
    stable_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    now_ts = int(time.time())

    ctx.cache_hit = True
    ctx.provider = "cache"
    ctx.model_used = stored_model
    ctx.tokens_in = 0
    ctx.tokens_out = 0
    ctx.tokens_total = 0
    ctx.usage_estimated = False
    ctx.cost_inr = 0.0
    ctx.provider_ms = 0.0

    background_tasks.add_task(increment_cache_hit, db_pool, cache_lookup.hit.entry_id)

    if not body.stream:
        cached_resp["id"] = stable_id
        cached_resp["created"] = now_ts
        cached_resp["model"] = body.model
        ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
        ctx.response_preview = extract_response_preview(response=cached_resp)
        if not ctx.trace_emitted:
            ctx.trace_emitted = True
            background_tasks.add_task(emit_trace_event, redis_client, build_trace_event(ctx))
        return JSONResponse(
            status_code=200,
            content=cached_resp,
            headers=_tomato_headers(ctx, include_cost=True),
            background=background_tasks,
        )

    client_wants_usage = bool((body.stream_options or {}).get("include_usage", False))
    choices = cached_resp.get("choices") or [{}]
    first_choice = choices[0] if isinstance(choices[0], dict) else {}
    msg = first_choice.get("message") or {}
    content = str(msg.get("content") or "")
    pieces = [
        content[i : i + SSE_REPLAY_CHUNK_CHARS]
        for i in range(0, len(content), SSE_REPLAY_CHUNK_CHARS)
    ] or [""]

    async def replay_generator() -> AsyncIterator[str]:
        completed_cleanly = False
        try:
            for idx, piece in enumerate(pieces):
                if idx == 0:
                    ctx.ttft_ms = (time.monotonic() - ctx.started_at) * 1000.0
                    delta = {"role": "assistant", "content": piece}
                else:
                    delta = {"content": piece}
                chunk = {
                    "id": stable_id,
                    "object": "chat.completion.chunk",
                    "created": now_ts,
                    "model": body.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

            stop_chunk = {
                "id": stable_id,
                "object": "chat.completion.chunk",
                "created": now_ts,
                "model": body.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(stop_chunk)}\n\n"

            if client_wants_usage:
                usage_chunk = {
                    "id": stable_id,
                    "object": "chat.completion.chunk",
                    "created": now_ts,
                    "model": body.model,
                    "choices": [],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"

            ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
            yield "data: [DONE]\n\n"
            completed_cleanly = True
        finally:
            _schedule_stream_trace(
                ctx,
                redis_client,
                background_tasks,
                completed_cleanly=completed_cleanly,
                content_text=content,
            )

    headers = {
        **_tomato_headers(ctx, include_cost=False),
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        replay_generator(),
        media_type="text/event-stream",
        headers=headers,
        background=background_tasks,
    )


async def _build_non_streaming_response(
    result: dict[str, Any],
    body: ChatCompletionRequest,
    ctx: RequestContext,
    settings: Settings,
    provider_ms: float | None,
    redis_client,
    background_tasks: BackgroundTasks,
    *,
    force_usage_estimated: bool = False,
) -> JSONResponse:
    """Normalize non-streaming response model/usage, compute cost, and schedule background tasks."""
    ctx.provider_ms = provider_ms
    result["model"] = body.model

    extracted = _extract_provider_usage(result.get("usage"))
    if extracted is not None:
        ctx.tokens_in, ctx.tokens_out, ctx.tokens_total = extracted
        ctx.usage_estimated = force_usage_estimated
    else:
        ctx.tokens_in = _estimate_prompt_tokens(body.messages)
        ctx.tokens_out = _estimate_tokens(_count_completion_chars(result))
        ctx.tokens_total = ctx.tokens_in + ctx.tokens_out
        ctx.usage_estimated = True
        result["usage"] = {
            "prompt_tokens": ctx.tokens_in,
            "completion_tokens": ctx.tokens_out,
            "total_tokens": ctx.tokens_total,
        }

    ctx.cost_inr = cost_inr(ctx.model_used, ctx.tokens_in, ctx.tokens_out, settings.USD_INR_RATE)
    ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
    ctx.response_preview = extract_response_preview(response=result)
    if ctx.provider != "mock":
        background_tasks.add_task(
            _record_latency_background, ctx.provider, provider_ms, redis_client
        )
    if not ctx.trace_emitted:
        ctx.trace_emitted = True
        background_tasks.add_task(
            emit_usage_and_trace_event,
            redis_client,
            build_trace_event(ctx),
            team_id=ctx.team.id if ctx.team is not None else None,
            tokens_total=ctx.tokens_total or 0,
            cost_inr_amount=ctx.cost_inr,
        )
    return JSONResponse(
        status_code=200,
        content=result,
        headers=_tomato_headers(ctx, include_cost=True),
        background=background_tasks,
    )


def _schedule_stream_trace(
    ctx: RequestContext,
    redis_client,
    background_tasks: BackgroundTasks,
    *,
    completed_cleanly: bool,
    content_text: str = "",
    tool_names: list[str] | None = None,
    charge_usage_in_pipeline: bool = False,
) -> None:
    """Finalize ctx timing/preview and emit trace event once from a stream generator finally block."""
    if ctx.trace_emitted:
        return
    ctx.trace_emitted = True
    if ctx.total_ms is None:
        ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
    if not completed_cleanly and ctx.status == 200:
        ctx.error_code = ctx.error_code or "client_disconnected"
    if not ctx.response_preview:
        ctx.response_preview = extract_response_preview(
            content_text=content_text,
            tool_names=tool_names,
            error_message=ctx.error,
        )
    trace_event = build_trace_event(ctx)
    if completed_cleanly:
        if charge_usage_in_pipeline:
            background_tasks.add_task(
                emit_usage_and_trace_event,
                redis_client,
                trace_event,
                team_id=ctx.team.id if ctx.team is not None else None,
                tokens_total=ctx.tokens_total or 0,
                cost_inr_amount=ctx.cost_inr,
            )
        else:
            background_tasks.add_task(emit_trace_event, redis_client, trace_event)
    else:
        try:
            asyncio.create_task(emit_trace_event(redis_client, trace_event))
        except RuntimeError:
            pass


def _build_streaming_response(
    first_chunk: dict[str, Any] | None,
    stream_iter: AsyncIterator[dict[str, Any]],
    *,
    is_probe: bool,
    provider_ttft_ms: float | None,
    breaker: CircuitBreaker,
    body: ChatCompletionRequest,
    ctx: RequestContext,
    settings: Settings,
    redis_client,
    background_tasks: BackgroundTasks,
    cache_lookup: CacheLookupResult | None = None,
    db_pool=None,
) -> StreamingResponse:
    """Stream SSE chunks from an opened upstream iterator; charge usage, store cache, and trace in finally."""
    client_wants_usage = bool((body.stream_options or {}).get("include_usage", False))
    stable_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    stream_started = time.monotonic()

    if first_chunk is not None:
        ctx.ttft_ms = (time.monotonic() - ctx.started_at) * 1000.0

    async def event_generator() -> AsyncIterator[str]:
        saw_usage = False
        output_chars = 0
        text_chunks: list[str] = []
        tool_names: list[str] = []
        last_finish_reason: str | None = None
        completed_cleanly = False

        def process_chunk(chunk: dict[str, Any]) -> str | None:
            nonlocal saw_usage, output_chars, last_finish_reason
            extracted = _extract_provider_usage(chunk.get("usage"))
            if extracted is not None:
                ctx.tokens_in, ctx.tokens_out, ctx.tokens_total = extracted
                saw_usage = True
            output_chars += _count_chunk_chars(chunk)
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason") is not None:
                    last_finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    text_chunks.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            tool_names.append(str(fn["name"]))
            return _format_sse_chunk(chunk, stable_id, body.model, client_wants_usage)

        try:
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
                ctx.error_code = "upstream_error"
                ctx.error = exc.message
                background_tasks.add_task(breaker.record_failure, ctx.provider, was_probe=is_probe)
                if not saw_usage and output_chars > 0:
                    ctx.tokens_in = _estimate_prompt_tokens(body.messages)
                    ctx.tokens_out = _estimate_tokens(output_chars)
                    ctx.tokens_total = ctx.tokens_in + ctx.tokens_out
                    ctx.usage_estimated = True
                    ctx.cost_inr = cost_inr(
                        ctx.model_used, ctx.tokens_in, ctx.tokens_out, settings.USD_INR_RATE
                    )
                    if ctx.team is not None:
                        background_tasks.add_task(
                            charge_usage,
                            redis_client,
                            ctx.team.id,
                            tokens_total=ctx.tokens_total or 0,
                            cost_inr_amount=ctx.cost_inr,
                        )
                err_payload = {
                    "error": {
                        "message": exc.message,
                        "type": "api_error",
                        "code": "upstream_error",
                    }
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
                completed_cleanly = True
                return

            ctx.provider_ms = (provider_ttft_ms or 0.0) + (time.monotonic() - stream_started) * 1000.0
            if not saw_usage:
                ctx.tokens_in = _estimate_prompt_tokens(body.messages)
                ctx.tokens_out = _estimate_tokens(output_chars)
                ctx.tokens_total = ctx.tokens_in + ctx.tokens_out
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
                            "total_tokens": ctx.tokens_total,
                        },
                    }
                    yield f"data: {json.dumps(synthetic_usage)}\n\n"

            ctx.cost_inr = cost_inr(
                ctx.model_used, ctx.tokens_in, ctx.tokens_out, settings.USD_INR_RATE
            )
            ctx.total_ms = (time.monotonic() - ctx.started_at) * 1000.0
            yield "data: [DONE]\n\n"
            completed_cleanly = True

            if ctx.provider != "mock" or is_probe:
                background_tasks.add_task(breaker.record_success, ctx.provider, was_probe=is_probe)
                background_tasks.add_task(
                    _record_latency_background, ctx.provider, provider_ttft_ms, redis_client
                )
            if ctx.team is not None:
                if last_finish_reason == "stop" and not tool_names:
                    assembled = {
                        "id": stable_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": body.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(text_chunks)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": ctx.tokens_in,
                            "completion_tokens": ctx.tokens_out,
                            "total_tokens": ctx.tokens_total or 0,
                        },
                    }
                    _schedule_cache_store_if_eligible(
                        background_tasks, db_pool, ctx.team, cache_lookup, assembled
                    )
        finally:
            _schedule_stream_trace(
                ctx,
                redis_client,
                background_tasks,
                completed_cleanly=completed_cleanly,
                content_text="".join(text_chunks),
                tool_names=tool_names,
                charge_usage_in_pipeline=completed_cleanly and not (not saw_usage and output_chars > 0 and ctx.status >= 400),
            )

    headers = {
        **_tomato_headers(ctx, include_cost=False),
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=headers,
        background=background_tasks,
    )


def _build_buffered_schema_streaming_response(
    result: dict[str, Any],
    body: ChatCompletionRequest,
    ctx: RequestContext,
    settings: Settings,
    provider_ms: float | None,
    redis_client,
    background_tasks: BackgroundTasks,
    *,
    force_usage_estimated: bool = False,
) -> StreamingResponse:
    """Emit a validated/repaired completion as OpenAI-compatible SSE chunks."""
    client_wants_usage = bool((body.stream_options or {}).get("include_usage", False))
    stable_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    extracted = _extract_provider_usage(result.get("usage"))
    if extracted is not None:
        ctx.tokens_in, ctx.tokens_out, ctx.tokens_total = extracted
        ctx.usage_estimated = force_usage_estimated
    else:
        ctx.tokens_in = _estimate_prompt_tokens(body.messages)
        ctx.tokens_out = _estimate_tokens(_count_completion_chars(result))
        ctx.tokens_total = ctx.tokens_in + ctx.tokens_out
        ctx.usage_estimated = True

    ctx.provider_ms = provider_ms
    ctx.cost_inr = cost_inr(ctx.model_used, ctx.tokens_in, ctx.tokens_out, settings.USD_INR_RATE)
    ctx.ttft_ms = (time.monotonic() - ctx.started_at) * 1000.0
    ctx.total_ms = ctx.ttft_ms

    choice = (result.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "stop")
    ctx.response_preview = extract_response_preview(response=result)

    async def event_generator() -> AsyncIterator[str]:
        completed_cleanly = False
        try:
            if content:
                chunk_content = {
                    "id": stable_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk_content)}\n\n"
            chunk_stop = {
                "id": stable_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": body.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            yield f"data: {json.dumps(chunk_stop)}\n\n"
            if client_wants_usage:
                chunk_usage = {
                    "id": stable_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": ctx.tokens_in,
                        "completion_tokens": ctx.tokens_out,
                        "total_tokens": ctx.tokens_total,
                    },
                }
                yield f"data: {json.dumps(chunk_usage)}\n\n"
            yield "data: [DONE]\n\n"
            completed_cleanly = True
        finally:
            _schedule_stream_trace(
                ctx,
                redis_client,
                background_tasks,
                completed_cleanly=completed_cleanly,
                content_text=content,
            )

    background_tasks.add_task(
        _record_latency_background, ctx.provider, provider_ms, redis_client
    )
    if ctx.team is not None:
        background_tasks.add_task(
            charge_usage,
            redis_client,
            ctx.team.id,
            tokens_total=ctx.tokens_total or 0,
            cost_inr_amount=ctx.cost_inr,
        )
    headers = {
        **_tomato_headers(ctx, include_cost=False),
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=headers,
        background=background_tasks,
    )


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    background_tasks: BackgroundTasks,
    ctx: RequestContext = Depends(init_request_context),
    team: Team = Depends(require_team),
):
    """OpenAI-compatible /v1/chat/completions with limits, guardrails, routing, retries, SSE, and tracing."""
    ctx.team = team
    redis_client = getattr(request.app.state, "redis", None)
    rate_limit_headers = await check_limits(redis_client, team)
    ctx.rate_limit_headers = rate_limit_headers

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
    chaos_providers = parse_chaos_header(
        request.headers.get("x-tomato-chaos"),
        enabled=settings.EVAL_HOOKS_ENABLED,
    )
    ctx.model_requested = body.model
    ctx.stream = body.stream
    ctx.chaos = bool(chaos_providers)

    schema_spec = parse_response_format(raw_payload.get("response_format"))
    http_client = _get_http_client(request)
    breaker = _get_breaker(request)
    db_pool = getattr(request.app.state, "db_pool", None)

    working_messages = list(body.messages)
    if body.prompt is not None:
        if db_pool is None:
            db_pool = await create_db_pool(settings.DATABASE_URL)
            request.app.state.db_pool = db_pool
        resolved_prompt = await resolve_prompt(db_pool, body.prompt.name, body.prompt.version)
        ctx.prompt_name = resolved_prompt.name
        ctx.prompt_version = resolved_prompt.version
        try:
            rendered_system = render_template(
                resolved_prompt.system_template,
                body.prompt.variables,
                declared_variables=resolved_prompt.variables,
            )
        except MissingPromptVariableError as exc:
            raise GatewayError(
                status_code=400,
                message=str(exc),
                error_type="invalid_request_error",
                code="missing_prompt_variable",
            ) from exc
        working_messages = [{"role": "system", "content": rendered_system}, *working_messages]

    # Redact PII before any message text leaves the gateway (including embeddings and traces).
    redacted_messages, redactions = redact_messages(working_messages)
    ctx.redactions = redactions
    ctx.prompt_preview = extract_prompt_preview(redacted_messages)
    upstream_payload = {k: v for k, v in raw_payload.items() if k != "prompt"}
    upstream_payload["messages"] = redacted_messages
    await check_blocked_topics(
        redacted_messages,
        team,
        http_client=http_client,
        settings=settings,
    )

    cache_lookup = await lookup_cache(
        db_pool,
        team,
        upstream_payload,
        cache_header=request.headers.get("x-tomato-cache"),
        chaos_active=bool(chaos_providers),
        prompt_name=ctx.prompt_name,
        prompt_version=ctx.prompt_version,
        http_client=http_client,
        settings=settings,
    )
    ctx.cache_hit = (cache_lookup.hit is not None) if cache_lookup.eligible else None
    if cache_lookup.hit is not None:
        return _build_cache_hit_response(
            cache_lookup,
            body,
            ctx,
            db_pool,
            redis_client,
            background_tasks,
        )

    candidate_list = candidates(team, body.model, settings)
    if not candidate_list:
        raise GatewayError(
            status_code=502,
            message="No real LLM providers are configured.",
            error_type="api_error",
            code="no_providers_configured",
        )

    provider_factory = _make_provider_factory(settings, http_client)
    outcome = await call_with_fallback(
        ctx,
        upstream_payload,
        candidate_list,
        breaker=breaker,
        provider_factory=provider_factory,
        chaos_providers=chaos_providers,
    )

    if body.stream:
        assert outcome.stream_iter is not None
        if schema_spec is not None:
            schema_mode, schema_obj = schema_spec
            buffered_resp, buffered_ms = await consume_buffered_stream(
                outcome.first_chunk,
                outcome.stream_iter,
                provider_name=outcome.provider_name,
                model_id=outcome.model_id,
                breaker=breaker,
                is_probe=outcome.is_probe,
                provider_ttft_ms=outcome.provider_ms,
            )
            validated_resp, total_ms, force_est = await enforce_response_schema(
                ctx,
                upstream_payload,
                buffered_resp,
                mode=schema_mode,
                schema=schema_obj,
                provider=provider_factory(outcome.provider_name),
                model_id=outcome.model_id,
                breaker=breaker,
                is_probe=False,
                provider_ms=buffered_ms,
            )
            _schedule_cache_store_if_eligible(
                background_tasks, db_pool, team, cache_lookup, validated_resp
            )
            return _build_buffered_schema_streaming_response(
                validated_resp,
                body,
                ctx,
                settings,
                total_ms,
                redis_client,
                background_tasks,
                force_usage_estimated=force_est,
            )

        return _build_streaming_response(
            outcome.first_chunk,
            outcome.stream_iter,
            is_probe=outcome.is_probe,
            provider_ttft_ms=outcome.provider_ms,
            breaker=breaker,
            body=body,
            ctx=ctx,
            settings=settings,
            redis_client=redis_client,
            background_tasks=background_tasks,
            cache_lookup=cache_lookup,
            db_pool=db_pool,
        )

    assert outcome.response is not None
    final_resp = outcome.response
    provider_ms = outcome.provider_ms
    force_est = False
    if schema_spec is not None:
        schema_mode, schema_obj = schema_spec
        final_resp, provider_ms, force_est = await enforce_response_schema(
            ctx,
            upstream_payload,
            final_resp,
            mode=schema_mode,
            schema=schema_obj,
            provider=provider_factory(outcome.provider_name),
            model_id=outcome.model_id,
            breaker=breaker,
            is_probe=False,
            provider_ms=provider_ms,
        )

    _schedule_cache_store_if_eligible(
        background_tasks, db_pool, team, cache_lookup, final_resp
    )
    return await _build_non_streaming_response(
        final_resp,
        body,
        ctx,
        settings,
        provider_ms,
        redis_client,
        background_tasks,
        force_usage_estimated=force_est,
    )
