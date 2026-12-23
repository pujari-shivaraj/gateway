"""Tomato refund-resolution agent loop using AsyncOpenAI solely through the gateway (off the hot path)."""

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import logging
from typing import Any

from openai import AsyncOpenAI

from control.agent.policy import POLICY_SUMMARY_TEXT
from control.agent.tools import AGENT_TOOLS, execute_tool_call
from shared.config import Settings, get_settings

logger = logging.getLogger("tomato.agent")

MAX_TOOL_ROUNDS = 6
MAX_SESSIONS_IN_MEMORY = 500
PROMPT_NAME = "refund-agent"


class AgentConfigurationError(RuntimeError):
    """Raised when AGENT_API_KEY is missing so /agent surfaces a clear setup message."""


@dataclass
class SessionState:
    """Per-conversation state kept in process memory, bounded cleanly on Render free tier."""

    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    display_messages: list[dict[str, str]] = field(default_factory=list)
    request_ids: list[str] = field(default_factory=list)


@dataclass
class AgentTurnResult:
    """Completed result of a user turn through the Tomato refund agent."""

    session_id: str
    reply: str
    request_ids: list[str]
    tool_events: list[dict[str, Any]]
    display_messages: list[dict[str, str]]


# Ordered session store keyed by session_id; oldest session evicted past MAX_SESSIONS_IN_MEMORY.
_sessions: OrderedDict[str, SessionState] = OrderedDict()
_cached_clients: dict[tuple[str, str], AsyncOpenAI] = {}


def clear_all_sessions() -> None:
    """Reset in-memory agent conversation history (primarily for tests)."""
    _sessions.clear()


def reset_session(session_id: str) -> None:
    """Drop a single conversation session from in-memory state."""
    _sessions.pop(session_id, None)


def get_or_create_session(session_id: str) -> SessionState:
    """Fetch existing SessionState (refreshing LRU position) or create a bounded entry."""
    clean_id = session_id.strip()
    if clean_id in _sessions:
        _sessions.move_to_end(clean_id)
        return _sessions[clean_id]

    while len(_sessions) >= MAX_SESSIONS_IN_MEMORY:
        _sessions.popitem(last=False)

    state = SessionState(session_id=clean_id)
    _sessions[clean_id] = state
    return state


def get_session_snapshot(session_id: str) -> dict[str, Any]:
    """Return display messages and recorded X-Tomato-Request-Ids for a session without creating empty entries."""
    state = _sessions.get(session_id.strip())
    if state is None:
        return {"display_messages": [], "request_ids": []}
    return {
        "display_messages": list(state.display_messages),
        "request_ids": list(state.request_ids),
    }


def _get_openai_client(settings: Settings) -> AsyncOpenAI:
    api_key = settings.AGENT_API_KEY.strip()
    if not api_key:
        raise AgentConfigurationError(
            "AGENT_API_KEY is not configured. Create a team via scripts/create_team.py refund-agent and set AGENT_API_KEY."
        )
    base_url = f"{settings.GATEWAY_URL.rstrip('/')}/v1"
    cache_key = (base_url, api_key)
    client = _cached_clients.get(cache_key)
    if client is None:
        client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=65.0,
            max_retries=0,  # Gateway handles provider retries and fallback cleanly.
        )
        _cached_clients[cache_key] = client
    return client


async def close_agent_clients() -> None:
    """Close any cached AsyncOpenAI HTTP clients cleanly during control shutdown."""
    clients = list(_cached_clients.values())
    _cached_clients.clear()
    for client in clients:
        try:
            await client.close()
        except Exception:  # noqa: BLE001
            pass


def _serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls:
        entry: dict[str, Any] = {
            "id": str(tc.id),
            "type": "function",
            "function": {
                "name": str(tc.function.name),
                "arguments": str(tc.function.arguments or "{}"),
            },
        }
        extra_content = getattr(tc, "extra_content", None)
        if extra_content is None and hasattr(tc, "model_extra") and isinstance(tc.model_extra, dict):
            extra_content = tc.model_extra.get("extra_content")
        if extra_content is not None:
            entry["extra_content"] = extra_content
        serialized.append(entry)
    return serialized


async def _call_gateway(
    client: AsyncOpenAI,
    *,
    session_id: str,
    messages: list[dict[str, Any]],
    include_tools: bool,
) -> tuple[Any, str | None]:
    kwargs: dict[str, Any] = {
        "model": "auto",
        "messages": messages,
        "extra_headers": {"X-Tomato-Session": session_id},
        "extra_body": {
            "prompt": {
                "name": PROMPT_NAME,
                "variables": {"policy": POLICY_SUMMARY_TEXT},
            }
        },
    }
    if include_tools:
        kwargs["tools"] = AGENT_TOOLS

    raw_resp = await client.chat.completions.with_raw_response.create(**kwargs)
    req_id = raw_resp.headers.get("x-tomato-request-id")
    completion = raw_resp.parse()
    return completion, req_id


async def run_agent_turn(
    pool,
    *,
    session_id: str,
    user_message: str,
    settings: Settings | None = None,
    openai_client: AsyncOpenAI | None = None,
) -> AgentTurnResult:
    """Execute one user message with up to 6 tool rounds via the gateway and store session state."""
    clean_msg = user_message.strip()
    if not clean_msg:
        raise ValueError("Message must not be empty.")

    cfg = settings or get_settings()
    client = openai_client or _get_openai_client(cfg)
    state = get_or_create_session(session_id)

    working_messages: list[dict[str, Any]] = list(state.messages)
    working_messages.append({"role": "user", "content": clean_msg})

    turn_request_ids: list[str] = []
    tool_events: list[dict[str, Any]] = []
    final_reply: str | None = None

    for _round_idx in range(MAX_TOOL_ROUNDS):
        completion, req_id = await _call_gateway(
            client,
            session_id=state.session_id,
            messages=working_messages,
            include_tools=True,
        )
        if req_id:
            turn_request_ids.append(req_id)

        msg = completion.choices[0].message
        tool_calls = list(msg.tool_calls or [])
        if not tool_calls:
            final_reply = (msg.content or "").strip() or "Done."
            working_messages.append({"role": "assistant", "content": final_reply})
            break

        serialized_tcs = _serialize_tool_calls(tool_calls)
        working_messages.append(
            {
                "role": "assistant",
                "content": msg.content if msg.content else None,
                "tool_calls": serialized_tcs,
            }
        )

        for tc in tool_calls:
            tool_name = str(tc.function.name)
            tool_args = tc.function.arguments
            result = await execute_tool_call(pool, tool_name, tool_args)
            tool_events.append(
                {
                    "tool": tool_name,
                    "arguments": tool_args,
                    "result": result,
                }
            )
            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tc.id),
                    "content": json.dumps(result, default=str),
                }
            )
    else:
        # 6 tool rounds elapsed without a final text reply; request one tool-free synthesis answer.
        completion, req_id = await _call_gateway(
            client,
            session_id=state.session_id,
            messages=working_messages,
            include_tools=False,
        )
        if req_id:
            turn_request_ids.append(req_id)
        final_reply = (completion.choices[0].message.content or "").strip() or (
            "I completed the available checks for your order."
        )
        working_messages.append({"role": "assistant", "content": final_reply})

    state.messages = working_messages
    state.display_messages.append({"role": "user", "content": clean_msg})
    state.display_messages.append({"role": "assistant", "content": final_reply or ""})
    for rid in turn_request_ids:
        if rid not in state.request_ids:
            state.request_ids.append(rid)

    return AgentTurnResult(
        session_id=state.session_id,
        reply=final_reply or "",
        request_ids=turn_request_ids,
        tool_events=tool_events,
        display_messages=list(state.display_messages),
    )
