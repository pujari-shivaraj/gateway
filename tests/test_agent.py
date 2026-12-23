"""Unit tests for Step 12 (M8): orders schema/seed, refund policy rules, agent tools, AsyncOpenAI gateway loop, and /agent UI + rate limits."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import uuid

import httpx
from openai import AsyncOpenAI
import pytest

from control.agent.loop import (
    MAX_TOOL_ROUNDS,
    clear_all_sessions,
    get_session_snapshot,
    run_agent_turn,
)
from control.agent.policy import evaluate_refund_policy
from control.agent.tools import (
    execute_tool_call,
    tool_check_refund_policy,
    tool_escalate_to_human,
    tool_get_order,
    tool_issue_refund,
)
from control.main import app as control_app
from control.main import clear_agent_rate_limits
from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from gateway.prompts import clear_prompt_cache
from gateway.providers.mock import MockProvider
from gateway.router import clear_latency_stats
from gateway.traces import reset_traces_dropped
from scripts.create_team import create_team_with_key
from scripts.seed import MOCK_ORDER_SPECS, seed_orders, seed_prompts
from shared.config import get_settings


ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clear_agent_state():
    clear_all_sessions()
    clear_agent_rate_limits()
    yield
    clear_all_sessions()
    clear_agent_rate_limits()


class _Tx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _Conn:
    def __init__(self, pool: "InMemoryAgentPool") -> None:
        self.pool = pool

    def transaction(self) -> _Tx:
        return _Tx()

    async def fetchrow(self, sql: str, *args):
        return await self.pool.fetchrow(sql, *args)

    async def fetchval(self, sql: str, *args):
        return await self.pool.fetchval(sql, *args)

    async def fetch(self, sql: str, *args):
        return await self.pool.fetch(sql, *args)

    async def execute(self, sql: str, *args):
        return await self.pool.execute(sql, *args)


class InMemoryAgentPool:
    """In-memory Postgres stub covering orders, tickets, teams/keys, prompts, and traces."""

    def __init__(self) -> None:
        self.teams: dict[uuid.UUID, dict] = {}
        self.keys_by_hash: dict[str, dict] = {}
        self.prompts: dict[str, dict] = {}
        self.versions: list[dict] = []
        self.active: dict[uuid.UUID, uuid.UUID] = {}
        self.orders: dict[int, dict] = {}
        self.tickets: list[dict] = []
        self.traces: list[dict] = []

    @asynccontextmanager
    async def acquire(self):
        yield _Conn(self)

    def _version_by_id(self, vid: uuid.UUID) -> dict | None:
        for v in self.versions:
            if v["id"] == vid:
                return v
        return None

    async def fetchval(self, sql: str, *args):
        norm = " ".join(sql.split())
        if norm == "SELECT 1":
            return 1
        if norm.startswith("INSERT INTO teams"):
            name, policy, rpm, budget_inr, budget_tokens = args
            tid = uuid.uuid4()
            self.teams[tid] = {
                "id": tid,
                "name": name,
                "policy": policy,
                "rpm": int(rpm),
                "budget_inr": float(budget_inr),
                "budget_tokens": int(budget_tokens),
                "blocked_topics": [],
                "cache_threshold": 0.95,
                "cache_ttl_s": 3600,
                "created_at": datetime.now(timezone.utc),
            }
            return tid
        if norm.startswith("INSERT INTO prompts"):
            name, desc = args
            if name in self.prompts:
                return self.prompts[name]["id"]
            pid = uuid.uuid4()
            self.prompts[name] = {
                "id": pid,
                "name": name,
                "description": desc,
                "created_at": datetime.now(timezone.utc),
            }
            return pid
        if norm.startswith("INSERT INTO prompt_versions"):
            prompt_id, version, system_template, variables, note = args
            for v in self.versions:
                if v["prompt_id"] == prompt_id and v["version"] == int(version):
                    return v["id"]
            vid = uuid.uuid4()
            self.versions.append(
                {
                    "id": vid,
                    "prompt_id": prompt_id,
                    "version": int(version),
                    "system_template": system_template,
                    "variables": list(variables),
                    "note": note,
                    "created_at": datetime.now(timezone.utc),
                }
            )
            return vid
        if "SELECT pv.version FROM active_versions av" in norm:
            pid = args[0]
            vid = self.active.get(pid)
            ver = self._version_by_id(vid) if vid else None
            return ver["version"] if ver else None
        return None

    async def fetch(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "FROM traces" in norm and "WHERE session_id = $1" in norm:
            sid = args[0]
            rids = set(args[1] or [])
            matched = [
                dict(t)
                for t in self.traces
                if t.get("session_id") == sid or t.get("request_id") in rids
            ]
            return sorted(matched, key=lambda t: t["ts"])
        return []

    async def fetchrow(self, sql: str, *args):
        norm = " ".join(sql.split())

        if "FROM api_keys k" in norm and args:
            krow = self.keys_by_hash.get(args[0])
            if krow is None:
                return None
            return {
                **self.teams[krow["team_id"]],
                "key_id": krow["key_id"],
                "revoked": krow["revoked"],
            }

        if "FROM orders" in norm and "WHERE order_id = $1" in norm:
            oid = int(args[0])
            row = self.orders.get(oid)
            return dict(row) if row is not None else None

        if norm.startswith("UPDATE orders SET refunded = TRUE"):
            oid, amt = int(args[0]), float(args[1])
            row = self.orders.get(oid)
            if row is None or row["refunded"]:
                return None
            row["refunded"] = True
            row["refund_inr"] = amt
            return {"order_id": oid, "refunded": True, "refund_inr": amt}

        if norm.startswith("INSERT INTO tickets"):
            oid, reason = int(args[0]), str(args[1])
            ticket = {
                "id": uuid.uuid4(),
                "order_id": oid,
                "reason": reason,
                "created_at": datetime.now(timezone.utc),
            }
            self.tickets.append(ticket)
            return dict(ticket)

        if "JOIN active_versions av" in norm and args:
            p = self.prompts.get(args[0])
            if p is None:
                return None
            vid = self.active.get(p["id"])
            v = self._version_by_id(vid) if vid else None
            if v is None:
                return None
            return {
                "name": p["name"],
                "version": v["version"],
                "system_template": v["system_template"],
                "variables": v["variables"],
            }

        if "FROM cache_entries" in norm:
            return None

        return None

    async def execute(self, sql: str, *args):
        norm = " ".join(sql.split())
        if norm.startswith("INSERT INTO api_keys"):
            team_id, key_prefix, key_hash = args
            self.keys_by_hash[key_hash] = {
                "key_id": uuid.uuid4(),
                "team_id": team_id,
                "key_prefix": key_prefix,
                "key_hash": key_hash,
                "revoked": False,
            }
        elif norm.startswith("INSERT INTO prompt_versions"):
            pid, ver, tpl, vars_list, note = args
            if not any(v["prompt_id"] == pid and v["version"] == int(ver) for v in self.versions):
                self.versions.append(
                    {
                        "id": uuid.uuid4(),
                        "prompt_id": pid,
                        "version": int(ver),
                        "system_template": tpl,
                        "variables": list(vars_list),
                        "note": note,
                        "created_at": datetime.now(timezone.utc),
                    }
                )
        elif norm.startswith("INSERT INTO active_versions"):
            pid, vid = args
            if "DO NOTHING" in norm and pid in self.active:
                return "OK"
            self.active[pid] = vid
        elif norm.startswith("INSERT INTO orders"):
            oid, customer, restaurant, items_json, amount_inr, status, promised_at, delivered_at, refunded, refund_inr = args
            if int(oid) not in self.orders:
                self.orders[int(oid)] = {
                    "order_id": int(oid),
                    "customer_name": customer,
                    "restaurant": restaurant,
                    "items": json.loads(items_json),
                    "amount_inr": float(amount_inr),
                    "status": status,
                    "promised_at": promised_at,
                    "delivered_at": delivered_at,
                    "refunded": bool(refunded),
                    "refund_inr": float(refund_inr),
                }
        return "OK"

    async def close(self) -> None:
        return None


class _AgentRedis:
    """In-memory Redis stub tracking RPM pipelines and trace XADD events."""

    def __init__(self, trace_sink: list[dict] | None = None) -> None:
        self.kv: dict[str, str] = {}
        self.trace_sink = trace_sink

    def pipeline(self, transaction: bool = True):
        outer = self

        class _Pipe:
            def __init__(self):
                self._ops = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def incr(self, k):
                self._ops.append(lambda: outer._incr(k, 1))
                return self

            def incrby(self, k, amt):
                self._ops.append(lambda: outer._incr(k, amt))
                return self

            def incrbyfloat(self, k, amt):
                self._ops.append(lambda: 0.0)
                return self

            def expire(self, k, s):
                self._ops.append(lambda: True)
                return self

            def set(self, k, v, ex=None, nx=False):
                self._ops.append(lambda: True)
                return self

            def hset(self, *a, **kw):
                self._ops.append(lambda: 1)
                return self

            def hgetall(self, *a):
                self._ops.append(lambda: {})
                return self

            async def execute(self):
                return [op() for op in self._ops]

        return _Pipe()

    def _incr(self, k: str, amt: int) -> int:
        val = int(self.kv.get(k, 0)) + amt
        self.kv[k] = str(val)
        return val

    async def ping(self) -> bool:
        return True

    async def get(self, k: str):
        return self.kv.get(k)

    async def mget(self, *ks: str):
        return [self.kv.get(k) for k in ks]

    async def set(self, k: str, v: str, ex=None, nx=False):
        self.kv[k] = v
        return True

    async def xadd(self, name: str, fields: dict, **kwargs):
        if self.trace_sink is not None and "payload" in fields:
            evt = json.loads(fields["payload"])
            self.trace_sink.append(
                {
                    **evt,
                    "ts": datetime.now(timezone.utc),
                }
            )
        return "1-0"

    async def aclose(self) -> None:
        return None


def _setup_apps(monkeypatch: pytest.MonkeyPatch, pool: InMemoryAgentPool, redis: _AgentRedis) -> None:
    clear_auth_cache()
    clear_latency_stats()
    clear_prompt_cache()
    reset_traces_dropped()
    get_settings.cache_clear()

    async def fake_pool(url: str):
        return pool

    async def noop_migrations(p):
        return []

    async def idle_eval_loop(app, **kwargs):
        return None

    monkeypatch.setattr("shared.health.create_db_pool", fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis)
    monkeypatch.setattr("gateway.main.run_migrations", noop_migrations)
    monkeypatch.setattr("control.main.run_eval_loop", idle_eval_loop)


def test_migration_008_orders_and_seed_orders_idempotent() -> None:
    """migrations/008_orders.sql declares orders & tickets tables and seed_orders creates 30 diverse orders cleanly."""
    sql = (ROOT_DIR / "migrations" / "008_orders.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS orders" in sql
    assert "CREATE TABLE IF NOT EXISTS tickets" in sql
    assert len(MOCK_ORDER_SPECS) == 30


@pytest.mark.asyncio
async def test_seed_orders_idempotent_and_preserves_order_1007() -> None:
    """Running seed_orders twice populates 30 orders without overwriting refunded state."""
    pool = InMemoryAgentPool()
    count1 = await seed_orders(pool)
    assert count1 == 30
    assert len(pool.orders) == 30

    # Order 1007 matches the live demo scenario: 50 minutes late, unrefunded
    o1007 = pool.orders[1007]
    assert o1007["status"] == "late"
    assert o1007["refunded"] is False
    delay = (o1007["delivered_at"] - o1007["promised_at"]).total_seconds() / 60.0
    assert delay == 50.0

    # Mutate one order as refunded; second seed must keep the existing state
    o1007["refunded"] = True
    await seed_orders(pool)
    assert pool.orders[1007]["refunded"] is True
    assert {o["status"] for o in pool.orders.values()} == {"delivered", "late", "damaged", "cancelled"}


def test_refund_policy_rules_all_branches() -> None:
    """Plain-Python refund policy handles >30m late, <=30m late, damaged, already refunded, cancelled, and >₹2000."""
    base = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)

    # Late > 30 min -> 50% refund
    d_late = evaluate_refund_policy(
        {
            "order_id": 1007,
            "status": "late",
            "amount_inr": 640.0,
            "promised_at": base,
            "delivered_at": base + timedelta(minutes=50),
            "refunded": False,
        }
    )
    assert d_late.action == "approve"
    assert d_late.eligible is True
    assert d_late.max_refund_inr == 320.0
    assert d_late.late_minutes == 50.0

    # Late exactly 30 min -> not strictly > 30 min -> no refund
    d_boundary = evaluate_refund_policy(
        {
            "order_id": 1006,
            "status": "late",
            "amount_inr": 340.0,
            "promised_at": base,
            "delivered_at": base + timedelta(minutes=30),
            "refunded": False,
        }
    )
    assert d_boundary.action == "deny"
    assert d_boundary.max_refund_inr == 0.0

    # On time -> no refund
    d_ontime = evaluate_refund_policy(
        {
            "order_id": 1001,
            "status": "delivered",
            "amount_inr": 420.0,
            "promised_at": base,
            "delivered_at": base,
            "refunded": False,
        }
    )
    assert d_ontime.action == "deny"

    # Damaged -> 100% refund
    d_damaged = evaluate_refund_policy(
        {
            "order_id": 1014,
            "status": "damaged",
            "amount_inr": 540.0,
            "promised_at": base,
            "delivered_at": base + timedelta(minutes=8),
            "refunded": False,
        }
    )
    assert d_damaged.action == "approve"
    assert d_damaged.max_refund_inr == 540.0

    # Already refunded -> no refund even if damaged/late
    d_already = evaluate_refund_policy(
        {
            "order_id": 1019,
            "status": "damaged",
            "amount_inr": 500.0,
            "promised_at": base,
            "delivered_at": base + timedelta(minutes=60),
            "refunded": True,
            "refund_inr": 500.0,
        }
    )
    assert d_already.action == "deny"
    assert d_already.max_refund_inr == 0.0

    # Refund over INR 2000 -> escalate
    d_high_damaged = evaluate_refund_policy(
        {
            "order_id": 1023,
            "status": "damaged",
            "amount_inr": 2600.0,
            "promised_at": base,
            "delivered_at": base + timedelta(minutes=10),
            "refunded": False,
        }
    )
    assert d_high_damaged.action == "escalate"
    assert d_high_damaged.eligible is False
    assert d_high_damaged.recommended_refund_inr == 2600.0

    # Late high-value where 50% > 2000 -> escalate
    d_high_late = evaluate_refund_policy(
        {
            "order_id": 1028,
            "status": "late",
            "amount_inr": 4800.0,
            "promised_at": base,
            "delivered_at": base + timedelta(minutes=62),
            "refunded": False,
        }
    )
    assert d_high_late.action == "escalate"
    assert d_high_late.recommended_refund_inr == 2400.0

    # Cancelled -> no refund
    d_cancelled = evaluate_refund_policy(
        {
            "order_id": 1029,
            "status": "cancelled",
            "amount_inr": 390.0,
            "promised_at": base,
            "delivered_at": None,
            "refunded": False,
        }
    )
    assert d_cancelled.action == "deny"


@pytest.mark.asyncio
async def test_agent_tools_enforce_policy_and_persist_tickets() -> None:
    """Every tool validates inputs, rejects policy violations, prevents double refunds, and writes escalation tickets."""
    pool = InMemoryAgentPool()
    await seed_orders(pool)

    # get_order parses ints and string formats
    res_get = await tool_get_order(pool, "#1007")
    assert res_get["ok"] is True
    assert res_get["order"]["order_id"] == 1007
    assert res_get["order"]["late_minutes"] == 50.0

    assert (await tool_get_order(pool, 9999))["ok"] is False

    # check_refund_policy
    res_pol = await tool_check_refund_policy(pool, 1007)
    assert res_pol["action"] == "approve"
    assert res_pol["max_refund_inr"] == 320.0

    # issue_refund rejects amount over policy max
    res_over = await tool_issue_refund(pool, 1007, 640.0, "Too much")
    assert res_over["ok"] is False

    # issue_refund rejects on-time order 1001 and high-value >2000 order 1023
    assert (await tool_issue_refund(pool, 1001, 100.0, "On time"))["ok"] is False
    assert (await tool_issue_refund(pool, 1023, 2600.0, "Over 2000"))["ok"] is False

    # issue_refund succeeds on 1007 for ₹320 and rejects a second duplicate refund
    res_ok = await tool_issue_refund(pool, 1007, 320.0, "50 minutes late")
    assert res_ok["ok"] is True
    assert res_ok["refund_inr"] == 320.0
    assert pool.orders[1007]["refunded"] is True

    res_dup = await tool_issue_refund(pool, 1007, 320.0, "Duplicate")
    assert res_dup["ok"] is False

    # escalate_to_human writes ticket for 1023
    res_esc = await tool_escalate_to_human(pool, 1023, "Refund ₹2600 exceeds ₹2000 cap")
    assert res_esc["ok"] is True
    assert res_esc["escalated"] is True
    assert len(pool.tickets) == 1
    assert pool.tickets[0]["order_id"] == 1023

    # execute_tool_call safely handles invalid JSON and unknown names
    assert (await execute_tool_call(pool, "get_order", "{bad json"))["ok"] is False
    assert (await execute_tool_call(pool, "no_such_tool", "{}"))["ok"] is False


@pytest.mark.asyncio
async def test_agent_loop_executes_tool_calls_through_gateway_mock_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_agent_turn sends AsyncOpenAI requests through gateway/v1, executes tools, refunds order 1007, and records request IDs."""
    pool = InMemoryAgentPool()
    redis = _AgentRedis(trace_sink=pool.traces)
    _, agent_key = await create_team_with_key(pool, "refund-agent-team", policy="mock", rpm=200)
    await seed_prompts(pool)
    await seed_orders(pool)

    monkeypatch.setenv("AGENT_API_KEY", agent_key)
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("MOCK_DELAY_MS", "0")
    _setup_apps(monkeypatch, pool, redis)

    seen_calls: list[dict] = []

    async def multi_turn_mock_complete(self, body: dict, model: str) -> dict:
        msgs = body.get("messages") or []
        seen_calls.append({"model": model, "msgs_count": len(msgs), "system": msgs[0]["content"]})
        step = sum(1 for m in msgs if m.get("role") == "tool")

        if step == 0:
            tc = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_order", "arguments": json.dumps({"order_id": 1007})},
            }
            msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
            finish = "tool_calls"
        elif step == 1:
            tc = {
                "id": "call_2",
                "type": "function",
                "function": {"name": "check_refund_policy", "arguments": json.dumps({"order_id": 1007})},
            }
            msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
            finish = "tool_calls"
        elif step == 2:
            tc = {
                "id": "call_3",
                "type": "function",
                "function": {
                    "name": "issue_refund",
                    "arguments": json.dumps({"order_id": 1007, "amount_inr": 320.0, "reason": "Arrived 50 minutes late"}),
                },
            }
            msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
            finish = "tool_calls"
        else:
            tool_payload = json.loads(msgs[-1]["content"])
            msg = {
                "role": "assistant",
                "content": f"Refund of ₹{tool_payload['refund_inr']:.2f} has been issued for order #1007.",
            }
            finish = "stop"

        return {
            "id": f"chatcmpl-mock-{step}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115},
        }

    monkeypatch.setattr(MockProvider, "complete", multi_turn_mock_complete)

    async with gateway_app.router.lifespan_context(gateway_app):
        g_transport = httpx.ASGITransport(app=gateway_app)
        raw_http = httpx.AsyncClient(transport=g_transport, base_url="http://gateway.test/v1")
        oa_client = AsyncOpenAI(
            base_url="http://gateway.test/v1",
            api_key=agent_key,
            http_client=raw_http,
            max_retries=0,
        )
        try:
            turn = await run_agent_turn(
                pool,
                session_id="sess-order-1007",
                user_message="My order 1007 arrived 50 minutes late",
                settings=get_settings(),
                openai_client=oa_client,
            )
        finally:
            await oa_client.close()

    assert "320.00" in turn.reply
    assert len(turn.request_ids) == 4
    assert all(rid.startswith("req_") for rid in turn.request_ids)
    assert len(turn.tool_events) == 3
    assert [e["tool"] for e in turn.tool_events] == ["get_order", "check_refund_policy", "issue_refund"]

    # Database updated and prompt resolved from refund-agent registry with policy variable
    assert pool.orders[1007]["refunded"] is True
    assert pool.orders[1007]["refund_inr"] == 320.0
    assert "Tomato Refund Policy:" in seen_calls[0]["system"]

    # Every gateway call emitted a trace with matching X-Tomato-Session
    assert len(pool.traces) == 4
    assert all(tr["session_id"] == "sess-order-1007" for tr in pool.traces)
    assert [tr["request_id"] for tr in pool.traces] == turn.request_ids

    # Conversation memory kept in process memory by session_id
    snap = get_session_snapshot("sess-order-1007")
    assert snap["request_ids"] == turn.request_ids
    assert len(snap["display_messages"]) == 2


@pytest.mark.asyncio
async def test_agent_loop_caps_at_six_tool_rounds_then_forces_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After MAX_TOOL_ROUNDS (6), run_agent_turn calls gateway once without tools for a final answer."""
    pool = InMemoryAgentPool()
    redis = _AgentRedis(trace_sink=pool.traces)
    _, agent_key = await create_team_with_key(pool, "agent-cap", policy="mock", rpm=200)
    await seed_prompts(pool)
    await seed_orders(pool)

    monkeypatch.setenv("AGENT_API_KEY", agent_key)
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("MOCK_DELAY_MS", "0")
    _setup_apps(monkeypatch, pool, redis)

    tools_present_flags: list[bool] = []

    async def looping_mock_complete(self, body: dict, model: str) -> dict:
        has_tools = bool(body.get("tools"))
        tools_present_flags.append(has_tools)
        if has_tools:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_loop_{len(tools_present_flags)}",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": json.dumps({"order_id": 1007})},
                    }
                ],
            }
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "Final summary after checking order 1007."}
            finish = "stop"
        return {
            "id": f"chatcmpl-loop-{len(tools_present_flags)}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
        }

    monkeypatch.setattr(MockProvider, "complete", looping_mock_complete)

    async with gateway_app.router.lifespan_context(gateway_app):
        g_transport = httpx.ASGITransport(app=gateway_app)
        raw_http = httpx.AsyncClient(transport=g_transport, base_url="http://gateway.test/v1")
        oa_client = AsyncOpenAI(
            base_url="http://gateway.test/v1",
            api_key=agent_key,
            http_client=raw_http,
            max_retries=0,
        )
        try:
            turn = await run_agent_turn(
                pool,
                session_id="sess-loop-cap",
                user_message="Check order 1007 thoroughly",
                settings=get_settings(),
                openai_client=oa_client,
            )
        finally:
            await oa_client.close()

    assert MAX_TOOL_ROUNDS == 6
    assert len(tools_present_flags) == 7  # 6 tool rounds + 1 final tool-free answer
    assert tools_present_flags[:6] == [True] * 6
    assert tools_present_flags[6] is False
    assert "Final summary" in turn.reply
    assert len(turn.tool_events) == 6
    assert len(turn.request_ids) == 7


@pytest.mark.asyncio
async def test_public_agent_page_traces_side_panel_and_10_rpm_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/agent is public, shows server-side traces with trace links, resets session, and limits to 10 msgs/min per browser."""
    pool = InMemoryAgentPool()
    redis = _AgentRedis(trace_sink=pool.traces)
    _, agent_key = await create_team_with_key(pool, "refund-agent-ui", policy="mock", rpm=500)
    await seed_prompts(pool)
    await seed_orders(pool)

    monkeypatch.setenv("AGENT_API_KEY", agent_key)
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("MOCK_DELAY_MS", "0")
    _setup_apps(monkeypatch, pool, redis)

    async def ui_mock_complete(self, body: dict, model: str) -> dict:
        msgs = body.get("messages") or []
        has_tool = any(m.get("role") == "tool" for m in msgs)
        if not has_tool:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_ui_1",
                        "type": "function",
                        "function": {
                            "name": "issue_refund",
                            "arguments": json.dumps({"order_id": 1007, "amount_inr": 320.0, "reason": "50m late"}),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "Issued ₹320.00 refund for order #1007."}
            finish = "stop"
        return {
            "id": f"chatcmpl-ui-{len(pool.traces)}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
        }

    monkeypatch.setattr(MockProvider, "complete", ui_mock_complete)

    # Wire loop's OpenAI client directly to in-process gateway_app ASGI
    async with gateway_app.router.lifespan_context(gateway_app):
        g_transport = httpx.ASGITransport(app=gateway_app)
        raw_gw_http = httpx.AsyncClient(transport=g_transport, base_url="http://gateway.test/v1")
        oa_client = AsyncOpenAI(
            base_url="http://gateway.test/v1",
            api_key=agent_key,
            http_client=raw_gw_http,
            max_retries=0,
        )
        monkeypatch.setattr("control.agent.loop._get_openai_client", lambda settings: oa_client)

        async with control_app.router.lifespan_context(control_app):
            c_transport = httpx.ASGITransport(app=control_app)
            async with httpx.AsyncClient(transport=c_transport, base_url="http://control.test") as client:
                # 1) Public /agent accessible with NO admin login (and GET /agent/chat redirects cleanly)
                r_get = await client.get("/agent", follow_redirects=False)
                assert r_get.status_code == 200
                r_chat_get = await client.get("/agent/chat", follow_redirects=False)
                assert r_chat_get.status_code == 303
                assert r_chat_get.headers["location"] == "/agent"
                assert "Tomato AI Platform" in r_get.text
                assert "tomato_agent_browser" in r_get.cookies
                assert "tomato_agent_session" in r_get.cookies
                sid = r_get.cookies["tomato_agent_session"]

                # 2) First message triggers tool refund + side panel shows trace fields & /traces/{id} link
                r_chat = await client.post(
                    "/agent/chat",
                    data={"message": "My order 1007 arrived 50 minutes late", "session_id": sid},
                )
                assert r_chat.status_code == 200
                assert "Issued ₹320.00 refund for order #1007." in r_chat.text
                assert pool.orders[1007]["refunded"] is True

                assert len(pool.traces) == 2
                for tr in pool.traces:
                    assert f"/traces/{tr['request_id']}" in r_chat.text
                assert "mock" in r_chat.text
                assert "80 in / 20 out" in r_chat.text
                assert "Conversation Traces (2)" in r_chat.text

                # 3) HTMX /agent/traces partial also renders trace table server-side
                r_partial = await client.get(f"/agent/traces?session_id={sid}")
                assert r_partial.status_code == 200
                assert pool.traces[0]["request_id"] in r_partial.text

                # 4) Send 9 more messages (10 total this minute -> all succeed); 11th returns 429
                for idx in range(9):
                    ok_resp = await client.post(
                        "/agent/chat",
                        data={"message": f"Follow-up question #{idx}", "session_id": sid},
                    )
                    assert ok_resp.status_code == 200

                r_429 = await client.post(
                    "/agent/chat",
                    data={"message": "11th message in same minute", "session_id": sid},
                )
                assert r_429.status_code == 429
                assert "Retry-After" in r_429.headers
                assert "Rate limit exceeded" in r_429.text

                # 5) Another independent browser gets its own 10/min quota + fresh session
                async with httpx.AsyncClient(transport=c_transport, base_url="http://control.test") as other_browser:
                    r_other = await other_browser.post(
                        "/agent/chat",
                        data={"message": "Fresh browser check on order 1001"},
                    )
                    assert r_other.status_code == 200

                # 6) Reset creates a fresh session ID cookie
                r_reset = await client.post("/agent/reset", follow_redirects=False)
                assert r_reset.status_code == 303
                assert r_reset.cookies["tomato_agent_session"] != sid

        await oa_client.close()
