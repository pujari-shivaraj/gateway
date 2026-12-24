"""Tests for Step 15 (Bonus MCP server): IST date resolution, Control read-only endpoints, FastMCP tools, and /mcp auth."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any
import uuid

import httpx
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
import pytest

from control.main import app as control_app
from mcp_server.server import create_mcp_server
from shared.time_utils import IST_TZ, resolve_ist_date, resolve_spend_range


class _FakeConn:
    def __init__(self, pool) -> None:
        self.pool = pool

    async def fetchrow(self, sql: str, *args):
        return await self.pool.fetchrow(sql, *args)

    async def fetch(self, sql: str, *args):
        return await self.pool.fetch(sql, *args)


class _FakeMCPControlPool:
    """Minimal Postgres pool stub serving /api/spend, /api/traces, /api/metrics, and /api/providers/health."""

    def __init__(self) -> None:
        self.spend_rows: list[dict[str, Any]] = []
        self.trace_rows: list[dict[str, Any]] = []
        self.provider_health_rows: list[dict[str, Any]] = []
        self.total_fallbacks: int = 0
        self.last_spend_args: tuple[Any, ...] = ()
        self.last_trace_args: tuple[Any, ...] = ()

    @asynccontextmanager
    async def acquire(self):
        yield _FakeConn(self)

    async def fetchrow(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "SUM(fallbacks)" in norm and "GROUP BY" not in norm:
            return {"total_fallbacks": self.total_fallbacks}
        if "COUNT(*)::int AS request_count" in norm:
            return {
                "request_count": len(self.trace_rows),
                "p50_latency_ms": 120.0,
                "p95_latency_ms": 240.0,
                "p95_overhead_ms": 14.0,
                "error_rate": 0.1,
                "cache_hit_rate": 0.25,
                "fallback_count": self.total_fallbacks,
                "total_spend_inr": sum(float(r.get("spend_inr") or 0.0) for r in self.spend_rows),
            }
        return None

    async def fetch(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "SUM(tr.cost_inr)" in norm and "SUM(tr.tokens_in)" in norm:
            self.last_spend_args = args
            return self.spend_rows
        if "GROUP BY LOWER(provider)" in norm:
            return self.provider_health_rows
        if "FROM traces tr" in norm and "ORDER BY tr.ts DESC" in norm:
            self.last_trace_args = args
            return self.trace_rows
        return []

    async def close(self) -> None:
        return None


class _FakeRedisHealth:
    def __init__(self, states: dict[str, str] | None = None) -> None:
        self._states = states or {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str):
        for provider, state in self._states.items():
            if key == f"breaker:{provider}:state" and state == "OPEN":
                return json.dumps({"state": "OPEN", "opened_at": 10**12})
        return None

    async def aclose(self) -> None:
        return None


def _patch_control_deps(monkeypatch, pool, redis_client, admin_token: str = "super-secret-admin") -> None:
    monkeypatch.setenv("ADMIN_TOKEN", admin_token)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or_test")

    from shared.config import get_settings

    get_settings.cache_clear()

    async def _fake_pool(dsn: str):
        return pool

    monkeypatch.setattr("shared.health.create_db_pool", _fake_pool)
    monkeypatch.setattr("control.main.create_db_pool", _fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis_client)
    monkeypatch.setattr("control.evals.run_eval_loop", _noop_loop)


async def _noop_loop(app) -> None:
    try:
        while True:
            await app.state.eval_stop_event.wait()
            return
    except Exception:
        return


def _extract_tool_payload(result) -> dict[str, Any]:
    """Extract dict payload from a FastMCP call_tool return value across SDK shapes."""
    if isinstance(result, dict):
        return result
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    if hasattr(result, "structuredContent") and isinstance(result.structuredContent, dict):
        return result.structuredContent
    content = getattr(result, "content", result)
    if isinstance(content, list) and content:
        first = content[0]
        text = getattr(first, "text", None) or (first.get("text") if isinstance(first, dict) else str(first))
        return json.loads(text)
    raise AssertionError(f"Unexpected MCP call_tool result: {result!r}")


def test_ist_date_and_spend_range_resolution() -> None:
    """Resolve 'yesterday' and 'today' accurately in Asia/Kolkata even across UTC midnight boundary."""
    # 2026-12-24 00:05 IST == 2026-12-23 18:35 UTC (same UTC date as yesterday IST!)
    ref_ist = datetime(2026, 12, 24, 0, 5, 0, tzinfo=IST_TZ)

    assert resolve_ist_date("today", now=ref_ist).isoformat() == "2026-12-24"
    assert resolve_ist_date("yesterday", now=ref_ist).isoformat() == "2026-12-23"

    start_utc, end_utc, from_label, to_label, end_exclusive = resolve_spend_range(
        "yesterday", "yesterday", now=ref_ist
    )
    assert from_label == "2026-12-23"
    assert to_label == "2026-12-23"
    assert end_exclusive is True
    assert start_utc == datetime(2026, 12, 22, 18, 30, 0, tzinfo=timezone.utc)
    assert end_utc == datetime(2026, 12, 23, 18, 30, 0, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        resolve_spend_range("2026-12-23", "2026-12-22", now=ref_ist)
    with pytest.raises(ValueError):
        resolve_spend_range("not-a-date", "today", now=ref_ist)


def test_mcp_server_never_imports_db_or_redis_directly() -> None:
    """Ensure mcp_server/server.py talks strictly via HTTP Control API and never DB/Redis drivers."""
    src = Path(__file__).resolve().parent.parent.joinpath("mcp_server", "server.py").read_text(
        encoding="utf-8"
    )
    for forbidden in ("asyncpg", "shared.db", "shared.redis", "redis.asyncio"):
        assert forbidden not in src


@pytest.mark.asyncio
async def test_control_read_only_spend_traces_and_provider_health_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/spend, /api/traces, and /api/providers/health enforce Bearer auth and query shapes."""
    pool = _FakeMCPControlPool()
    team_id = uuid.uuid4()
    pool.spend_rows = [
        {
            "team_name": "refund-agent-team",
            "team_id": team_id,
            "spend_inr": 42.125,
            "tokens_in": 12000,
            "tokens_out": 8000,
            "total_tokens": 20000,
            "request_count": 35,
            "error_count": 1,
        }
    ]
    pool.trace_rows = [
        {
            "request_id": "req_abc123",
            "ts": datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc),
            "team_id": team_id,
            "team_name": "refund-agent-team",
            "key_id": uuid.uuid4(),
            "session_id": "sess-1",
            "policy": "cheapest",
            "model_requested": "auto",
            "provider": "groq",
            "model_used": "openai/gpt-oss-120b",
            "status_code": 200,
            "error_code": None,
            "stream": False,
            "tokens_in": 50,
            "tokens_out": 20,
            "usage_estimated": False,
            "cost_inr": 0.05,
            "latency_ms": 110.0,
            "ttft_ms": 80.0,
            "provider_ms": 95.0,
            "overhead_ms": 15.0,
            "cache_hit": False,
            "fallbacks": 0,
            "chaos": None,
            "redactions": {"phone": 1},
            "schema_repaired": False,
            "prompt_name": "refund-agent",
            "prompt_version": 1,
            "prompt_preview": "Call [PHONE]",
            "response_preview": "Refund approved",
        }
    ]
    pool.provider_health_rows = [
        {
            "provider": "groq",
            "request_count": 100,
            "error_count": 2,
            "fallback_count": 4,
            "avg_latency_ms": 185.5,
        }
    ]
    pool.total_fallbacks = 7

    fake_redis = _FakeRedisHealth({"gemini": "OPEN"})
    _patch_control_deps(monkeypatch, pool, fake_redis)

    headers = {"Authorization": "Bearer super-secret-admin"}

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/api/spend")).status_code == 401
            assert (await client.get("/api/traces")).status_code == 401
            assert (await client.get("/api/providers/health")).status_code == 401

            r_spend = await client.get("/api/spend?from=2026-12-23&to=2026-12-23", headers=headers)
            assert r_spend.status_code == 200
            spend_body = r_spend.json()
            assert spend_body["timezone"] == "Asia/Kolkata"
            assert spend_body["total_spend_inr"] == 42.125
            assert spend_body["total_tokens"] == 20000
            assert spend_body["teams"][0]["team_name"] == "refund-agent-team"

            assert (await client.get("/api/spend?from=invalid", headers=headers)).status_code == 400

            r_traces = await client.get("/api/traces?team=refund-agent-team&limit=5", headers=headers)
            assert r_traces.status_code == 200
            assert r_traces.json()["count"] == 1
            assert r_traces.json()["traces"][0]["prompt_preview"] == "Call [PHONE]"
            assert pool.last_trace_args[-1] == 5

            assert (await client.get("/api/traces?limit=0", headers=headers)).status_code == 400

            r_health = await client.get("/api/providers/health?window=24h", headers=headers)
            assert r_health.status_code == 200
            health = r_health.json()
            assert health["total_fallbacks"] == 7
            by_name = {p["provider"]: p for p in health["providers"]}
            assert by_name["groq"]["breaker_state"] == "CLOSED"
            assert by_name["groq"]["fallback_count"] == 4
            assert by_name["gemini"]["breaker_state"] == "OPEN"


@pytest.mark.asyncio
async def test_mcp_all_six_tools_against_stubbed_control_api() -> None:
    """Test every MCP tool against a stubbed HTTP Control API using MockTransport."""
    observed_calls: list[tuple[str, dict[str, str], str]] = []

    def _stub_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        params = dict(request.url.params)
        observed_calls.append((request.url.path, params, auth))
        assert auth == "Bearer test-admin-secret"

        if request.url.path == "/api/spend":
            return httpx.Response(
                200,
                json={
                    "from": params.get("from", "2026-12-23"),
                    "to": params.get("to", "2026-12-23"),
                    "timezone": "Asia/Kolkata",
                    "total_spend_inr": 152.75,
                    "total_tokens": 90000,
                    "request_count": 120,
                    "teams": [
                        {
                            "team_name": "checkout-team",
                            "team_id": "t-1",
                            "spend_inr": 110.50,
                            "tokens_in": 40000,
                            "tokens_out": 20000,
                            "total_tokens": 60000,
                            "request_count": 80,
                            "error_count": 1,
                        },
                        {
                            "team_name": "support-bot",
                            "team_id": "t-2",
                            "spend_inr": 42.25,
                            "tokens_in": 20000,
                            "tokens_out": 10000,
                            "total_tokens": 30000,
                            "request_count": 40,
                            "error_count": 0,
                        },
                    ],
                },
            )
        if request.url.path == "/api/teams":
            return httpx.Response(
                200,
                json={
                    "teams": [
                        {
                            "id": "t-1",
                            "name": "checkout-team",
                            "policy": "best_quality",
                            "rpm": 120,
                            "budget_inr": 500.0,
                            "budget_tokens": 1_000_000,
                            "spend_inr": 250.0,
                            "spend_tokens": 180_000,
                            "spend_inr_pct": 50.0,
                            "spend_tokens_pct": 18.0,
                            "active_keys": 2,
                        }
                    ]
                },
            )
        if request.url.path == "/api/metrics":
            return httpx.Response(
                200,
                json={
                    "window": params.get("window", "24h"),
                    "request_count": 200,
                    "error_rate": 0.035,
                    "p50_latency_ms": 140.0,
                    "p95_latency_ms": 420.0,
                    "p95_overhead_ms": 18.0,
                    "fallback_count": 9,
                    "spend_by_team": [
                        {
                            "team_name": "checkout-team",
                            "team_id": "t-1",
                            "spend_inr": 110.5,
                            "request_count": 80,
                            "cache_hits": 20,
                            "cache_eligible": 50,
                            "cache_hit_rate": 0.4,
                        }
                    ],
                    "requests_over_time": [
                        {"bucket": "2026-12-23T12:00:00Z", "requests": 120, "errors": 5},
                        {"bucket": "2026-12-23T13:00:00Z", "requests": 80, "errors": 2},
                    ],
                },
            )
        if request.url.path == "/api/providers/health":
            return httpx.Response(
                200,
                json={
                    "window": params.get("window", "24h"),
                    "total_fallbacks": 9,
                    "providers": [
                        {
                            "provider": "groq",
                            "configured": True,
                            "breaker_state": "CLOSED",
                            "request_count": 180,
                            "error_count": 2,
                            "fallback_count": 3,
                        },
                        {
                            "provider": "gemini",
                            "configured": True,
                            "breaker_state": "OPEN",
                            "request_count": 20,
                            "error_count": 5,
                            "fallback_count": 6,
                        },
                    ],
                },
            )
        if request.url.path == "/api/traces":
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "traces": [
                        {
                            "request_id": "req_trace_9",
                            "team_name": "checkout-team",
                            "provider": "groq",
                            "status_code": 200,
                            "cost_inr": 0.12,
                            "prompt_preview": "Verify order 1042 for [PHONE]",
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    ref_ist = datetime(2026, 12, 24, 0, 10, 0, tzinfo=IST_TZ)
    stub_transport = httpx.MockTransport(_stub_handler)

    mcp = create_mcp_server(
        admin_token="test-admin-secret",
        client_factory=lambda: httpx.AsyncClient(transport=stub_transport, base_url="http://stub.control"),
        clock=lambda: ref_ist,
    )

    tools = await mcp.list_tools()
    assert {t.name for t in tools} == {
        "spend_by_team",
        "top_spender",
        "team_usage",
        "error_rate",
        "provider_health",
        "recent_traces",
    }

    res_spend = _extract_tool_payload(await mcp.call_tool("spend_by_team", {}))
    assert res_spend["from"] == "2026-12-23"
    assert res_spend["to"] == "2026-12-23"
    assert res_spend["teams"][0]["team_name"] == "checkout-team"

    res_top = _extract_tool_payload(await mcp.call_tool("top_spender", {"date": "yesterday"}))
    assert res_top["date"] == "2026-12-23"
    assert res_top["timezone"] == "Asia/Kolkata"
    assert res_top["top_team"]["team_name"] == "checkout-team"
    assert "checkout-team" in res_top["summary"]

    res_usage = _extract_tool_payload(await mcp.call_tool("team_usage", {"team_name": "checkout-team"}))
    assert res_usage["found"] is True
    assert res_usage["team"]["spend_inr_pct"] == 50.0
    assert res_usage["metrics_24h"]["cache_hit_rate"] == 0.4

    res_err = _extract_tool_payload(await mcp.call_tool("error_rate", {"window": "1h"}))
    assert res_err["window"] == "1h"
    assert res_err["error_rate_pct"] == 3.5
    assert res_err["error_count"] == 7
    assert res_err["fallback_count"] == 9

    res_health = _extract_tool_payload(await mcp.call_tool("provider_health", {}))
    assert res_health["total_fallbacks"] == 9
    assert {p["provider"]: p["breaker_state"] for p in res_health["providers"]} == {
        "groq": "CLOSED",
        "gemini": "OPEN",
    }

    res_traces = _extract_tool_payload(
        await mcp.call_tool("recent_traces", {"team_name": "checkout-team", "limit": 5})
    )
    assert res_traces["count"] == 1
    assert "[PHONE]" in res_traces["traces"][0]["prompt_preview"]
    assert any(path == "/api/traces" and p.get("limit") == "5" for path, p, _ in observed_calls)


@pytest.mark.asyncio
async def test_mcp_top_spender_empty_day_and_unknown_team() -> None:
    """Verify clean non-hallucinated responses when a date has no spend or team is unknown."""

    def _empty_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/spend":
            return httpx.Response(
                200,
                json={
                    "from": "2026-12-23",
                    "to": "2026-12-23",
                    "timezone": "Asia/Kolkata",
                    "total_spend_inr": 0.0,
                    "total_tokens": 0,
                    "request_count": 0,
                    "teams": [],
                },
            )
        if request.url.path == "/api/teams":
            return httpx.Response(200, json={"teams": [{"id": "t-1", "name": "alpha"}]})
        if request.url.path == "/api/metrics":
            return httpx.Response(200, json={"spend_by_team": []})
        return httpx.Response(404)

    mcp = create_mcp_server(
        admin_token="test-admin-secret",
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_empty_handler),
            base_url="http://stub.control",
        ),
        clock=lambda: datetime(2026, 12, 24, 0, 10, 0, tzinfo=IST_TZ),
    )

    empty_top = _extract_tool_payload(await mcp.call_tool("top_spender", {}))
    assert empty_top["top_team"] is None
    assert "No spend recorded on 2026-12-23" in empty_top["summary"]

    missing_team = _extract_tool_payload(await mcp.call_tool("team_usage", {"team_name": "nope"}))
    assert missing_team["found"] is False
    assert missing_team["available_teams"] == ["alpha"]


@pytest.mark.asyncio
async def test_mcp_streamable_http_mounted_endpoint_requires_bearer_and_answers_top_spender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connect official MCP Python Streamable HTTP client to /mcp and verify auth + tool execution."""
    pool = _FakeMCPControlPool()
    pool.spend_rows = [
        {
            "team_name": "payments-core",
            "team_id": uuid.uuid4(),
            "spend_inr": 88.4,
            "tokens_in": 30000,
            "tokens_out": 15000,
            "total_tokens": 45000,
            "request_count": 50,
            "error_count": 0,
        },
        {
            "team_name": "search-eval",
            "team_id": uuid.uuid4(),
            "spend_inr": 19.2,
            "tokens_in": 5000,
            "tokens_out": 3000,
            "total_tokens": 8000,
            "request_count": 12,
            "error_count": 0,
        },
    ]
    fake_redis = _FakeRedisHealth({"groq": "CLOSED"})
    _patch_control_deps(monkeypatch, pool, fake_redis, admin_token="super-secret-admin")

    rpc_init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_no_auth = await client.post("/mcp", json=rpc_init)
            assert r_no_auth.status_code == 401
            assert r_no_auth.json()["error"]["code"] == "unauthorized"

            r_no_auth_slash = await client.post("/mcp/", json=rpc_init)
            assert r_no_auth_slash.status_code == 401

            r_bad_auth = await client.post(
                "/mcp",
                headers={"Authorization": "Bearer wrong-token"},
                json=rpc_init,
            )
            assert r_bad_auth.status_code == 401

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=control_app),
            base_url="http://test",
            headers={"Authorization": "Bearer super-secret-admin"},
        ) as mcp_http:
            async with streamable_http_client("http://test/mcp", http_client=mcp_http) as (
                read_stream,
                write_stream,
                _get_sid,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_result = await session.list_tools()
                    assert "top_spender" in {t.name for t in tools_result.tools}

                    call_res = await session.call_tool("top_spender", {"date": "yesterday"})
                    assert call_res.isError is False
                    payload = _extract_tool_payload(call_res)
                    assert payload["timezone"] == "Asia/Kolkata"
                    assert payload["top_team"]["team_name"] == "payments-core"
                    assert payload["top_team"]["spend_inr"] == 88.4
                    assert "payments-core" in payload["summary"]


@pytest.mark.asyncio
async def test_mcp_stdio_transport_lists_tools() -> None:
    """Spawn `python -m mcp_server.server` over stdio and verify MCP initialize + list_tools."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=repo_root,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            assert {t.name for t in tools_result.tools} == {
                "spend_by_team",
                "top_spender",
                "team_usage",
                "error_rate",
                "provider_health",
                "recent_traces",
            }
