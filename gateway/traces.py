"""Trace context, redacted event serialization, and non-blocking Redis Streams XADD (hot-path tail / background)."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any
from uuid import UUID

from shared.models import Team
from shared.pii import redact

logger = logging.getLogger(__name__)

TRACE_STREAM_KEY = "traces"
TRACE_STREAM_MAXLEN = 100_000
PREVIEW_MAX_CHARS = 300

# In-memory drop counter incremented whenever trace emission fails (Redis down/timeout).
traces_dropped: int = 0


def reset_traces_dropped() -> None:
    """Reset the in-memory traces_dropped counter (used in unit tests)."""
    global traces_dropped
    traces_dropped = 0


@dataclass
class RequestContext:
    """Mutable per-request state populated on the hot path and finalized for async tracing."""

    request_id: str
    team: Team | None = None
    session_id: str | None = None
    model_requested: str = ""
    provider: str = ""
    model_used: str = ""
    started_at: float = field(default_factory=time.monotonic)
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttft_ms: float | None = None
    total_ms: float | None = None
    provider_ms: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_total: int | None = None
    usage_estimated: bool = False
    cost_inr: float = 0.0
    cache_hit: bool | None = None
    fallbacks: int = 0
    chaos: bool = False
    redactions: dict[str, int] = field(default_factory=dict)
    schema_repaired: bool = False
    prompt_name: str | None = None
    prompt_version: int | None = None
    prompt_preview: str = ""
    response_preview: str = ""
    status: int = 200
    error_code: str | None = None
    error: str | None = None
    stream: bool = False
    rate_limit_headers: dict[str, str] = field(default_factory=dict)
    trace_emitted: bool = False


def _clip_redacted(text: str, limit: int = PREVIEW_MAX_CHARS) -> str:
    """Redact any PII and cap string length at limit chars."""
    if not text:
        return ""
    cleaned, _ = redact(text)
    return cleaned[:limit]


def _message_text(msg: Any) -> str:
    """Extract displayable text or tool_call summary from one OpenAI chat message."""
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                parts.append(item["text"])
        if parts:
            return " ".join(parts)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        summaries: list[str] = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                args = str(fn.get("arguments") or "")
                summaries.append(f"{name}({args})" if name else args)
        return ", ".join(s for s in summaries if s)
    return ""


def extract_prompt_preview(messages: Any) -> str:
    """Return a redacted <= 300 char preview of the latest user message (or fallback message)."""
    if not isinstance(messages, list) or not messages:
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            txt = _message_text(msg)
            if txt:
                return _clip_redacted(txt)
    for msg in reversed(messages):
        txt = _message_text(msg)
        if txt:
            return _clip_redacted(txt)
    return ""


def extract_response_preview(
    response: dict[str, Any] | None = None,
    *,
    content_text: str | None = None,
    tool_names: list[str] | None = None,
    error_message: str | None = None,
) -> str:
    """Return a redacted <= 300 char preview from completion JSON, streamed output, or error."""
    if response is not None:
        choices = response.get("choices") or []
        if choices and isinstance(choices[0], dict):
            txt = _message_text(choices[0].get("message"))
            if txt:
                return _clip_redacted(txt)

    if content_text and content_text.strip():
        return _clip_redacted(content_text)

    if tool_names:
        return _clip_redacted(f"tool_calls: {', '.join(tool_names)}")

    if error_message:
        return _clip_redacted(error_message)

    return ""


def build_trace_event(ctx: RequestContext) -> dict[str, Any]:
    """Build a Postgres-ready trace event dictionary from RequestContext."""
    latency_ms = (
        round(ctx.total_ms, 3)
        if ctx.total_ms is not None
        else round((time.monotonic() - ctx.started_at) * 1000.0, 3)
    )
    provider_ms = round(ctx.provider_ms, 3) if ctx.provider_ms is not None else None
    ttft_ms = round(ctx.ttft_ms, 3) if ctx.ttft_ms is not None else None
    overhead_ms = (
        max(0.0, round(latency_ms - provider_ms, 3))
        if (latency_ms is not None and provider_ms is not None)
        else None
    )
    resp_preview = ctx.response_preview or (
        _clip_redacted(ctx.error) if ctx.error else ""
    )

    return {
        "request_id": ctx.request_id,
        "ts": ctx.ts,
        "team_id": str(ctx.team.id) if ctx.team is not None else None,
        "key_id": str(ctx.team.key_id) if (ctx.team is not None and ctx.team.key_id is not None) else None,
        "session_id": ctx.session_id,
        "policy": ctx.team.policy if ctx.team is not None else None,
        "model_requested": ctx.model_requested,
        "provider": ctx.provider,
        "model_used": ctx.model_used,
        "status_code": int(ctx.status),
        "error_code": ctx.error_code,
        "stream": bool(ctx.stream),
        "tokens_in": int(ctx.tokens_in),
        "tokens_out": int(ctx.tokens_out),
        "usage_estimated": bool(ctx.usage_estimated),
        "cost_inr": round(float(ctx.cost_inr), 6),
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "provider_ms": provider_ms,
        "overhead_ms": overhead_ms,
        "cache_hit": ctx.cache_hit,
        "fallbacks": int(ctx.fallbacks),
        "chaos": bool(ctx.chaos),
        "redactions": dict(ctx.redactions),
        "schema_repaired": bool(ctx.schema_repaired),
        "prompt_name": ctx.prompt_name,
        "prompt_version": ctx.prompt_version,
        "prompt_preview": _clip_redacted(ctx.prompt_preview),
        "response_preview": _clip_redacted(resp_preview),
    }


async def emit_trace_event(redis_client, event: dict[str, Any]) -> bool:
    """Publish trace event to Redis Stream 'traces' (MAXLEN ~ 100000); never raise."""
    global traces_dropped
    if redis_client is None:
        traces_dropped += 1
        logger.warning(
            "Trace dropped (Redis unavailable, traces_dropped=%d, request_id=%s)",
            traces_dropped,
            event.get("request_id"),
        )
        return False

    try:
        await redis_client.xadd(
            TRACE_STREAM_KEY,
            {"payload": json.dumps(event)},
            maxlen=TRACE_STREAM_MAXLEN,
            approximate=True,
        )
        return True
    except Exception as exc:
        traces_dropped += 1
        logger.warning(
            "Trace dropped (XADD failed, traces_dropped=%d, request_id=%s): %s",
            traces_dropped,
            event.get("request_id"),
            type(exc).__name__,
        )
        return False


async def emit_usage_and_trace_event(
    redis_client,
    event: dict[str, Any],
    *,
    team_id: UUID | str | None,
    tokens_total: int,
    cost_inr_amount: float,
) -> bool:
    """Batch monthly usage INCRs and trace XADD in one Redis pipeline off the hot path."""
    global traces_dropped
    if redis_client is None:
        traces_dropped += 1
        logger.warning(
            "Trace dropped (Redis unavailable, traces_dropped=%d, request_id=%s)",
            traces_dropped,
            event.get("request_id"),
        )
        return False

    payload_json = json.dumps(event, separators=(",", ":"))
    pipe = redis_client.pipeline(transaction=False) if hasattr(redis_client, "pipeline") else None
    if pipe is not None and hasattr(pipe, "xadd"):
        try:
            async with pipe:
                if team_id is not None and (tokens_total > 0 or cost_inr_amount > 0):
                    yyyymm = datetime.fromtimestamp(time.time(), tz=timezone.utc).strftime("%Y%m")
                    if tokens_total > 0:
                        t_key = f"tokens:{team_id}:{yyyymm}"
                        pipe.incrby(t_key, int(tokens_total))
                        pipe.expire(t_key, 60 * 60 * 24 * 45)
                    if cost_inr_amount > 0:
                        s_key = f"spend_inr:{team_id}:{yyyymm}"
                        pipe.incrbyfloat(s_key, float(cost_inr_amount))
                        pipe.expire(s_key, 60 * 60 * 24 * 45)
                pipe.xadd(
                    TRACE_STREAM_KEY,
                    {"payload": payload_json},
                    maxlen=TRACE_STREAM_MAXLEN,
                    approximate=True,
                )
                await pipe.execute()
            return True
        except Exception as exc:
            traces_dropped += 1
            logger.warning(
                "Trace/usage pipeline dropped (traces_dropped=%d, request_id=%s): %s",
                traces_dropped,
                event.get("request_id"),
                type(exc).__name__,
            )
            return False

    from gateway.limits import charge_usage

    if team_id is not None and (tokens_total > 0 or cost_inr_amount > 0):
        await charge_usage(
            redis_client,
            team_id,
            tokens_total=tokens_total,
            cost_inr_amount=cost_inr_amount,
        )
    return await emit_trace_event(redis_client, event)
