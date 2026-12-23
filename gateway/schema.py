"""JSON object/schema output validation, single-retry repair, and SSE stream buffering (hot path)."""

from collections.abc import AsyncIterator
import json
import time
from typing import Any

import jsonschema
import jsonschema.validators

from gateway.errors import GatewayError
from gateway.providers.base import Provider, ProviderError
from gateway.resilience import map_provider_error_to_gateway
from shared.breaker import CircuitBreaker
from shared.pii import redact


def parse_response_format(response_format: Any) -> tuple[str, dict[str, Any] | None] | None:
    """Validate and return (mode, schema_dict) for json_object/json_schema, or None otherwise."""
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise GatewayError(
            status_code=422,
            message="response_format must be a JSON object.",
            error_type="invalid_request_error",
            code="invalid_request",
        )

    fmt_type = response_format.get("type")
    if fmt_type in (None, "text"):
        return None
    if fmt_type == "json_object":
        return "json_object", None
    if fmt_type != "json_schema":
        return None

    js_spec = response_format.get("json_schema")
    schema = js_spec.get("schema") if isinstance(js_spec, dict) else None
    if not isinstance(schema, dict):
        raise GatewayError(
            status_code=422,
            message="response_format.json_schema.schema must be a JSON Schema object.",
            error_type="invalid_request_error",
            code="invalid_request",
        )

    try:
        validator_cls = jsonschema.validators.validator_for(schema)
        validator_cls.check_schema(schema)
    except jsonschema.SchemaError as exc:
        raise GatewayError(
            status_code=422,
            message=f"Invalid response_format JSON schema: {exc.message}",
            error_type="invalid_request_error",
            code="invalid_request",
        ) from exc

    return "json_schema", schema


def validate_json_content(
    content: str | None,
    mode: str,
    schema: dict[str, Any] | None,
) -> list[str]:
    """Validate reply text against json_object or json_schema; return list of error strings."""
    if not isinstance(content, str) or not content.strip():
        return ["Empty assistant content; expected valid JSON."]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON ({exc.msg} at char {exc.pos})."]

    if mode != "json_schema" or schema is None:
        return []

    validator = jsonschema.validators.validator_for(schema)(schema)
    errors = sorted(
        validator.iter_errors(parsed),
        key=lambda err: [str(p) for p in err.path],
    )
    formatted: list[str] = []
    for err in errors[:5]:
        loc = ".".join(str(p) for p in err.path)
        formatted.append(f"{loc}: {err.message}" if loc else err.message)
    return formatted


def _extract_choice_content(response: dict[str, Any]) -> tuple[str | None, bool]:
    """Return (content, is_tool_call_only) from the first completion choice."""
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None, False
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    tool_calls = msg.get("tool_calls") or []
    is_tool_only = bool(tool_calls) and content is None
    return (content if isinstance(content, str) else None), is_tool_only


def _extract_usage_pair(response: dict[str, Any]) -> tuple[int, int] | None:
    """Return (prompt_tokens, completion_tokens) if present on response, else None."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
        return None
    return int(usage["prompt_tokens"]), int(usage["completion_tokens"])


def _estimate_chars_usage(messages: list[dict[str, Any]], content: str | None) -> tuple[int, int]:
    """Fallback chars/4 usage estimate for a single completion exchange."""
    in_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    out_chars = len(content or "")
    return max(1, in_chars // 4), (max(1, out_chars // 4) if out_chars > 0 else 0)


def _merge_attempt_usage(
    first_resp: dict[str, Any],
    second_resp: dict[str, Any],
    first_messages: list[dict[str, Any]],
    second_messages: list[dict[str, Any]],
) -> bool:
    """Combine usage from initial + repair calls onto second_resp['usage']; return whether estimated."""
    u1 = _extract_usage_pair(first_resp)
    u2 = _extract_usage_pair(second_resp)
    estimated = False
    if u1 is None:
        c1, _ = _extract_choice_content(first_resp)
        u1 = _estimate_chars_usage(first_messages, c1)
        estimated = True
    if u2 is None:
        c2, _ = _extract_choice_content(second_resp)
        u2 = _estimate_chars_usage(second_messages, c2)
        estimated = True

    total_in = u1[0] + u2[0]
    total_out = u1[1] + u2[1]
    second_resp["usage"] = {
        "prompt_tokens": total_in,
        "completion_tokens": total_out,
        "total_tokens": total_in + total_out,
    }
    return estimated


async def consume_buffered_stream(
    first_chunk: dict[str, Any] | None,
    stream_iter: AsyncIterator[dict[str, Any]],
    *,
    provider_name: str,
    model_id: str,
    breaker: CircuitBreaker,
    is_probe: bool,
    provider_ttft_ms: float | None,
) -> tuple[dict[str, Any], float]:
    """Buffer upstream SSE chunks into one completion dict so JSON schema validation can run."""
    # Trade-off: with stream=True and json_schema/json_object, we must buffer upstream chunks
    # internally before emitting SSE to the client. This increases TTFT, but guarantees we can
    # parse the complete JSON, run the single repair retry if invalid, or still return HTTP 422
    # schema_validation_failed cleanly instead of sending broken JSON fragments over HTTP 200.
    t_stream = time.monotonic()
    content_parts: list[str] = []
    finish_reason: str | None = None
    usage_dict: dict[str, Any] | None = None
    resp_id = ""
    created = int(time.time())

    def ingest(chunk: dict[str, Any]) -> None:
        nonlocal finish_reason, usage_dict, resp_id, created
        if not resp_id and chunk.get("id"):
            resp_id = str(chunk["id"])
        if chunk.get("created"):
            created = int(chunk["created"])
        if isinstance(chunk.get("usage"), dict):
            usage_dict = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content_parts.append(delta["content"])
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])

    try:
        if first_chunk is not None:
            ingest(first_chunk)
        async for chunk in stream_iter:
            ingest(chunk)
    except ProviderError as exc:
        await breaker.record_failure(provider_name, was_probe=is_probe)
        raise map_provider_error_to_gateway(exc) from exc

    await breaker.record_success(provider_name, was_probe=is_probe)
    total_ms = (provider_ttft_ms or 0.0) + (time.monotonic() - t_stream) * 1000.0
    assembled: dict[str, Any] = {
        "id": resp_id or "chatcmpl-buffered",
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(content_parts)},
                "finish_reason": finish_reason or "stop",
            }
        ],
    }
    if usage_dict is not None:
        assembled["usage"] = usage_dict
    return assembled, total_ms


async def enforce_response_schema(
    ctx: Any,
    request_body: dict[str, Any],
    first_response: dict[str, Any],
    *,
    mode: str,
    schema: dict[str, Any] | None,
    provider: Provider,
    model_id: str,
    breaker: CircuitBreaker,
    is_probe: bool,
    provider_ms: float | None,
) -> tuple[dict[str, Any], float | None, bool]:
    """Validate response JSON/schema; on failure retry the same provider once, else raise 422."""
    content, is_tool_only = _extract_choice_content(first_response)
    if is_tool_only:
        ctx.schema_repaired = False
        return first_response, provider_ms, False

    errors = validate_json_content(content, mode, schema)
    if not errors:
        ctx.schema_repaired = False
        return first_response, provider_ms, False

    errors_text = "; ".join(errors)
    repair_prompt = (
        "Your previous reply did not match the JSON schema. "
        f"Errors: {errors_text}. "
        "Reply with only valid JSON that matches the schema."
    )
    orig_messages = list(request_body.get("messages") or [])
    repair_messages = [
        *orig_messages,
        {"role": "assistant", "content": content or ""},
        {"role": "user", "content": repair_prompt},
    ]
    repair_body = {**request_body, "messages": repair_messages, "stream": False}

    t_repair = time.monotonic()
    try:
        repair_response = await provider.complete(repair_body, model_id)
    except ProviderError as exc:
        if exc.retryable:
            await breaker.record_failure(provider.name, was_probe=is_probe)
        ctx.status = exc.status
        ctx.error = redact(exc.message)[0]
        raise map_provider_error_to_gateway(exc) from exc
    repair_ms = (time.monotonic() - t_repair) * 1000.0

    repair_content, _ = _extract_choice_content(repair_response)
    repair_errors = validate_json_content(repair_content, mode, schema)
    if repair_errors:
        ctx.schema_repaired = False
        ctx.status = 422
        joined_errs = "; ".join(repair_errors)
        ctx.error = redact(f"schema_validation_failed: {joined_errs}")[0]
        raise GatewayError(
            status_code=422,
            message=f"Assistant reply failed JSON schema validation after repair retry: {joined_errs}",
            error_type="invalid_request_error",
            code="schema_validation_failed",
        )

    usage_estimated = _merge_attempt_usage(first_response, repair_response, orig_messages, repair_messages)
    ctx.schema_repaired = True
    combined_ms = (provider_ms or 0.0) + repair_ms
    return repair_response, combined_ms, usage_estimated
