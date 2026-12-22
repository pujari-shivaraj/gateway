"""Deterministic mock LLM provider for testing and load tests without burning real quotas (hot path)."""

import asyncio
from collections.abc import AsyncIterator
import json
import re
import time
from typing import Any
import uuid

from gateway.providers.base import Provider


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Compute a deterministic token count for mock usage metrics."""
    chars = sum(len(str(msg.get("content", ""))) for msg in messages if isinstance(msg, dict))
    return max(1, chars // 4)


def _should_trigger_tool_call(body: dict[str, Any]) -> bool:
    """Return True when tools are present and the latest message role is 'user'."""
    tools = body.get("tools") or []
    messages = body.get("messages") or []
    return bool(tools) and bool(messages) and messages[-1].get("role") == "user"


def _build_mock_tool_call(tools: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Build a deterministic tool call payload targeting the first tool."""
    first = tools[0]
    fn = first.get("function", first)
    name = str(fn.get("name") or "mock_tool")
    properties = (fn.get("parameters") or {}).get("properties") or {}

    args: dict[str, Any] = {}
    for prop_name, prop_schema in properties.items():
        prop_type = (prop_schema or {}).get("type", "string")
        if prop_type == "integer":
            args[prop_name] = 1
        elif prop_type == "number":
            args[prop_name] = 1.0
        elif prop_type == "boolean":
            args[prop_name] = True
        elif "city" in prop_name.lower() or "location" in prop_name.lower():
            args[prop_name] = "Mumbai"
        else:
            args[prop_name] = "test"

    return "call_mock_1", name, json.dumps(args)


def _build_mock_reply_text(messages: list[dict[str, Any]]) -> str:
    """Produce a deterministic reply, incorporating tool results when present."""
    if messages and messages[-1].get("role") == "tool":
        tool_result = str(messages[-1].get("content", "")).strip()
        return f"Tool result received: {tool_result}"
    return "Tomato mock provider deterministic response."


class MockProvider(Provider):
    """Deterministic fake provider with configurable delay, streaming, tool calls, and usage."""

    def __init__(self, delay_ms: int = 500, name: str = "mock") -> None:
        self.name = name
        self.delay_ms = max(0, delay_ms)

    async def _sleep_delay(self) -> None:
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000.0)

    async def complete(self, body: dict[str, Any], model: str) -> dict[str, Any]:
        """Return a deterministic OpenAI chat.completion JSON payload after delay_ms."""
        await self._sleep_delay()
        messages = body.get("messages") or []
        prompt_tokens = _estimate_prompt_tokens(messages)
        created = int(time.time())
        resp_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"

        if _should_trigger_tool_call(body):
            call_id, tool_name, args_json = _build_mock_tool_call(body["tools"])
            completion_tokens = max(1, len(args_json) // 4)
            return {
                "id": resp_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": tool_name, "arguments": args_json},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        reply_text = _build_mock_reply_text(messages)
        completion_tokens = max(1, len(reply_text) // 4)
        return {
            "id": resp_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def stream(self, body: dict[str, Any], model: str) -> AsyncIterator[dict[str, Any]]:
        """Stream word-by-word text or tool_call deltas followed by a final usage chunk."""
        await self._sleep_delay()
        messages = body.get("messages") or []
        prompt_tokens = _estimate_prompt_tokens(messages)
        created = int(time.time())
        resp_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"

        if _should_trigger_tool_call(body):
            call_id, tool_name, args_json = _build_mock_tool_call(body["tools"])
            completion_tokens = max(1, len(args_json) // 4)
            yield {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": tool_name, "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": args_json},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }
            yield {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
            return

        reply_text = _build_mock_reply_text(messages)
        words = re.findall(r"\S+\s*", reply_text) or [reply_text]
        completion_tokens = max(1, len(reply_text) // 4)

        for idx, word in enumerate(words):
            delta: dict[str, Any] = {"content": word}
            if idx == 0:
                delta["role"] = "assistant"
            yield {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }

        yield {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
