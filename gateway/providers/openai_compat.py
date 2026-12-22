"""OpenAI-compatible provider adapter for Groq, Gemini, and OpenRouter using one shared httpx.AsyncClient (hot path)."""

import asyncio
from collections.abc import AsyncIterator
import json
from typing import Any

import httpx

from gateway.providers.base import Provider, ProviderError, is_retryable_status

PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}

TOTAL_TIMEOUT_SECONDS = 60.0

# Gateway-internal fields that must never be forwarded upstream.
_GATEWAY_ONLY_FIELDS = {"prompt", "extra_body", "provider"}

# Groq rejects these OpenAI parameters with HTTP 400 (console.groq.com/docs/openai).
_GROQ_UNSUPPORTED_FIELDS = {
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "store",
    "metadata",
    "service_tier",
}

# Gemini's OpenAI beta endpoint rejects unmapped OpenAI fields with 400 INVALID_ARGUMENT.
_GEMINI_UNSUPPORTED_FIELDS = {
    "seed",
    "parallel_tool_calls",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "user",
    "store",
    "metadata",
    "service_tier",
}

# OpenRouter free/routed backends reject OpenAI storage/logprobs flags intermittently.
_OPENROUTER_UNSUPPORTED_FIELDS = {
    "logprobs",
    "top_logprobs",
    "store",
    "service_tier",
}


_STREAM_TIMEOUT = httpx.Timeout(connect=3.0, read=10.0, write=10.0, pool=5.0)
_COMPLETE_TIMEOUT = httpx.Timeout(connect=3.0, read=60.0, write=10.0, pool=5.0)


def create_shared_http_client() -> httpx.AsyncClient:
    """Create one shared AsyncClient with 3s connect and 10s inter-chunk stream read timeout."""
    return httpx.AsyncClient(
        timeout=_STREAM_TIMEOUT,
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    )


def _parse_retry_after(header_val: str | None) -> float | None:
    """Parse numeric Retry-After seconds if provided by upstream."""
    if not header_val:
        return None
    try:
        seconds = float(header_val.strip())
        return seconds if seconds >= 0 else None
    except ValueError:
        return None


def _extract_error_message(raw_body: bytes, status: int) -> str:
    """Extract upstream error message safely without exposing credentials."""
    text = raw_body.decode("utf-8", errors="replace").strip()
    if not text:
        return f"Upstream provider error (HTTP {status})."
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:300]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        if parsed.get("message"):
            return str(parsed["message"])[:300]
    return text[:300]


def _sanitize_payload(provider_name: str, body: dict[str, Any], model: str, stream: bool) -> dict[str, Any]:
    """Copy body, set target model/stream flags, and drop provider-incompatible fields."""
    payload = {k: v for k, v in body.items() if k not in _GATEWAY_ONLY_FIELDS}
    payload["model"] = model
    payload["stream"] = stream

    if stream:
        # Always request usage telemetry upstream during streaming; chat.py filters client visibility.
        payload["stream_options"] = {"include_usage": True}
    else:
        # Non-streaming requests must not include stream_options or upstream returns 400.
        payload.pop("stream_options", None)

    if provider_name == "groq":
        for field in _GROQ_UNSUPPORTED_FIELDS:
            payload.pop(field, None)
        # Groq returns 400 if messages[].name is present on chat messages.
        if isinstance(payload.get("messages"), list):
            payload["messages"] = [
                {k: v for k, v in msg.items() if k != "name"} if isinstance(msg, dict) else msg
                for msg in payload["messages"]
            ]
    elif provider_name == "gemini":
        for field in _GEMINI_UNSUPPORTED_FIELDS:
            payload.pop(field, None)
        # Gemini 3.x requires thought_signature on replayed assistant tool_calls; standard OpenAI
        # clients drop provider extra_content, so inject Google's official sentinel when absent.
        if isinstance(payload.get("messages"), list):
            fixed_msgs = []
            for msg in payload["messages"]:
                if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                    fixed_tcs = []
                    for tc in msg["tool_calls"]:
                        if isinstance(tc, dict) and "extra_content" not in tc:
                            tc = {
                                **tc,
                                "extra_content": {"google": {"thought_signature": "skip_thought_signature_validator"}},
                            }
                        fixed_tcs.append(tc)
                    msg = {**msg, "tool_calls": fixed_tcs}
                fixed_msgs.append(msg)
            payload["messages"] = fixed_msgs
    elif provider_name == "openrouter":
        for field in _OPENROUTER_UNSUPPORTED_FIELDS:
            payload.pop(field, None)

    return payload


def _normalize_tool_calls_in_choice(choice: dict[str, Any]) -> None:
    """Fill missing tool_calls[i].index or id fields emitted by beta OpenAI-compat backends."""
    for container_key in ("delta", "message"):
        container = choice.get(container_key)
        if not isinstance(container, dict):
            continue
        tool_calls = container.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for idx, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                continue
            if tool_call.get("index") is None and container_key == "delta":
                tool_call["index"] = idx
            if container_key == "message" and not tool_call.get("id"):
                tool_call["id"] = f"call_{idx}"


def _normalize_response_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize choices/tool_calls shape across Groq, Gemini, and OpenRouter."""
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict):
                _normalize_tool_calls_in_choice(choice)
    return data


class OpenAICompatProvider(Provider):
    """Single OpenAI-compatible adapter serving Groq, Gemini, and OpenRouter."""

    def __init__(
        self,
        name: str,
        api_key: str,
        http_client: httpx.AsyncClient,
        base_url: str | None = None,
    ) -> None:
        self.name = name
        self.api_key = api_key
        self._client = http_client
        resolved_base = base_url or PROVIDER_BASE_URLS.get(name, "")
        if not resolved_base:
            raise ValueError(f"Unknown OpenAI-compatible provider: {name}")
        self.base_url = resolved_base.rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _raise_http_error(self, status: int, raw_body: bytes, headers: httpx.Headers) -> None:
        retry_after = _parse_retry_after(headers.get("retry-after"))
        message = _extract_error_message(raw_body, status)
        raise ProviderError(
            status=status,
            retryable=is_retryable_status(status),
            message=message,
            retry_after=retry_after,
            provider=self.name,
        )

    def _raise_embedded_error(self, data: dict[str, Any]) -> None:
        """Handle providers (notably OpenRouter) that can return HTTP 200 with an error JSON object."""
        err = data.get("error")
        if not isinstance(err, dict):
            return
        raw_code = err.get("code")
        status = raw_code if isinstance(raw_code, int) and 400 <= raw_code < 600 else 502
        message = str(err.get("message") or f"Upstream {self.name} error")[:300]
        raise ProviderError(
            status=status,
            retryable=is_retryable_status(status),
            message=message,
            retry_after=None,
            provider=self.name,
        )

    async def complete(self, body: dict[str, Any], model: str) -> dict[str, Any]:
        """Execute a non-streaming /chat/completions call within the 60s total timeout."""
        url = f"{self.base_url}/chat/completions"
        payload = _sanitize_payload(self.name, body, model, stream=False)

        try:
            async with asyncio.timeout(TOTAL_TIMEOUT_SECONDS):
                resp = await self._client.post(
                    url, headers=self._headers(), json=payload, timeout=_COMPLETE_TIMEOUT
                )
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderError(504, True, f"{self.name} request timed out", provider=self.name) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                502, True, f"{self.name} connection error: {type(exc).__name__}", provider=self.name
            ) from exc

        if resp.status_code >= 400:
            self._raise_http_error(resp.status_code, resp.content, resp.headers)

        data = resp.json()
        self._raise_embedded_error(data)
        return _normalize_response_payload(data)

    async def stream(self, body: dict[str, Any], model: str) -> AsyncIterator[dict[str, Any]]:
        """Stream parsed SSE chunk dicts from /chat/completions within the 60s total timeout."""
        url = f"{self.base_url}/chat/completions"
        payload = _sanitize_payload(self.name, body, model, stream=True)

        try:
            async with asyncio.timeout(TOTAL_TIMEOUT_SECONDS):
                async with self._client.stream(
                    "POST", url, headers=self._headers(), json=payload, timeout=_STREAM_TIMEOUT
                ) as resp:
                    if resp.status_code >= 400:
                        raw_err = await resp.aread()
                        self._raise_http_error(resp.status_code, raw_err, resp.headers)

                    async for line in resp.aiter_lines():
                        stripped = line.strip()
                        # Skip blank keepalives and SSE comments (e.g. ": OPENROUTER PROCESSING").
                        if not stripped or stripped.startswith(":"):
                            continue
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        self._raise_embedded_error(chunk)
                        yield _normalize_response_payload(chunk)
        except ProviderError:
            raise
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderError(504, True, f"{self.name} stream timed out", provider=self.name) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                502, True, f"{self.name} stream connection error: {type(exc).__name__}", provider=self.name
            ) from exc
