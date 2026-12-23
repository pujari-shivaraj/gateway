"""Unit and integration tests for Step 8 (M7): async trace XADD pipeline, worker consumer, and control dashboard."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
import uuid

import asyncpg
import httpx
import pytest
import respx
from redis.exceptions import ResponseError

from control.main import app as control_app
from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from gateway.router import clear_latency_stats
from gateway.traces import reset_traces_dropped
from scripts.migrate import run_migrations
from shared.config import get_settings
from shared.db import create_db_pool
from shared.keys import get_key_prefix, hash_api_key
from shared.redis import create_redis_client
from worker.main import (
    READ_BLOCK_MS,
    TRACE_GROUP,
    TRACE_STREAM,
    consume_once,
    ensure_consumer_group,
    reclaim_stale_messages,
)


class StreamPipeline:
    """In-memory Redis pipeline stub backing auth/limits/breaker tests."""

    def __init__(self, redis: "StreamRedis") -> None:
        self._redis = redis
        self._ops: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def incr(self, key: str):
        self._ops.append(lambda: self._redis._incr(key, 1))
        return self

    def incrby(self, key: str, amount: int):
        self._ops.append(lambda: self._redis._incr(key, amount))
        return self

    def incrbyfloat(self, key: str, amount: float):
        self._ops.append(lambda: self._redis._incrfloat(key, amount))
        return self

    def expire(self, key: str, seconds: int):
        self._ops.append(lambda: True)
        return self

    def set(self, key: str, value: str, ex: int | None = None, nx: bool = False):
        self._ops.append(lambda: self._redis._set(key, value, nx=nx))
        return self

    def delete(self, *keys: str):
        self._ops.append(lambda: 1)
        return self

    def zremrangebyscore(self, *args):
        self._ops.append(lambda: 0)
        return self

    def zadd(self, *args):
        self._ops.append(lambda: 1)
        return self

    def zcard(self, *args):
        self._ops.append(lambda: 0)
        return self

    def hset(self, *args, **kwargs):
        self._ops.append(lambda: 1)
        return self

    def hgetall(self, *args):
        self._ops.append(lambda: {})
        return self

    async def execute(self) -> list:
        return [op() for op in self._ops]


class StreamRedis:
    """In-memory Redis stub supporting KV + Redis Streams (XADD/XGROUP/XREADGROUP/XAUTOCLAIM/XACK)."""

    def __init__(self, *, fail_xadd: Exception | None = None) -> None:
        self.kv: dict[str, str] = {}
        self.fail_xadd = fail_xadd
        self.xadd_calls: list[dict] = []
        self.stream_entries: list[tuple[str, dict]] = []
        self.groups: set[tuple[str, str]] = set()
        self.acked_ids: list[str] = []
        self.xreadgroup_calls: list[dict] = []
        self.xautoclaim_batches: list[list[tuple[str, dict]]] = []
        self.xautoclaim_calls: list[dict] = []
        self._seq = 0

    def _incr(self, key: str, amount: int) -> int:
        val = int(self.kv.get(key, 0)) + amount
        self.kv[key] = str(val)
        return val

    def _incrfloat(self, key: str, amount: float) -> float:
        val = float(self.kv.get(key, 0.0)) + amount
        self.kv[key] = str(val)
        return val

    def _set(self, key: str, value: str, nx: bool = False) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    def pipeline(self, transaction: bool = True) -> StreamPipeline:
        return StreamPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def mget(self, *keys: str) -> list[str | None]:
        return [self.kv.get(k) for k in keys]

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        return self._set(key, value, nx=nx)

    async def xadd(self, name: str, fields: dict, *, maxlen=None, approximate: bool = True, **kwargs):
        if self.fail_xadd is not None:
            raise self.fail_xadd
        self._seq += 1
        msg_id = f"1700000000-{self._seq}"
        self.xadd_calls.append(
            {
                "name": name,
                "fields": fields,
                "maxlen": maxlen,
                "approximate": approximate,
                "id": msg_id,
            }
        )
        self.stream_entries.append((msg_id, fields))
        return msg_id

    async def xgroup_create(self, name: str, groupname: str, id: str = "$", mkstream: bool = False):
        key = (name, groupname)
        if key in self.groups:
            raise ResponseError("BUSYGROUP Consumer Group name already exists")
        self.groups.add(key)
        return True

    async def xreadgroup(
        self,
        *,
        groupname: str,
        consumername: str,
        streams: dict,
        count: int | None = None,
        block: int | None = None,
    ):
        self.xreadgroup_calls.append(
            {
                "groupname": groupname,
                "consumername": consumername,
                "streams": streams,
                "count": count,
                "block": block,
            }
        )
        if not self.stream_entries:
            return []
        take = self.stream_entries[: count or len(self.stream_entries)]
        self.stream_entries = self.stream_entries[len(take) :]
        return [(TRACE_STREAM, take)]

    async def xautoclaim(
        self,
        name: str,
        groupname: str,
        consumername: str,
        *,
        min_idle_time: int,
        start_id: str = "0-0",
        count: int | None = None,
    ):
        self.xautoclaim_calls.append(
            {
                "name": name,
                "groupname": groupname,
                "consumername": consumername,
                "min_idle_time": min_idle_time,
                "start_id": start_id,
                "count": count,
            }
        )
        if self.xautoclaim_batches:
            entries = self.xautoclaim_batches.pop(0)
            next_id = "1-0" if self.xautoclaim_batches else "0-0"
            return [next_id, entries, []]
        return ["0-0", [], []]

    async def xack(self, name: str, groupname: str, *ids: str) -> int:
        self.acked_ids.extend(ids)
        return len(ids)

    async def aclose(self) -> None:
        return None


class TraceTeamPool:
    """In-memory Postgres stub for auth/eval tests on gateway."""

    def __init__(self, raw_key: str, *, blocked_topics: list[str] | None = None) -> None:
        self.key_hash = hash_api_key(raw_key)
        self.team_id = uuid.uuid4()
        self.key_id = uuid.uuid4()
        self.blocked_topics = list(blocked_topics or [])

    @asynccontextmanager
    async def acquire(self):
        class _Conn:
            async def fetchval(self, *args):
                return 1

        yield _Conn()

    async def fetchrow(self, sql: str, *args):
        if "FROM api_keys" not in sql or not args:
            return None
        key_hash = args[0]
        if key_hash != self.key_hash:
            return None
        return {
            "id": self.team_id,
            "name": "trace-team",
            "policy": "cheapest",
            "rpm": 100,
            "budget_inr": 1000.0,
            "budget_tokens": 2_000_000,
            "blocked_topics": self.blocked_topics,
            "cache_threshold": 0.95,
            "cache_ttl_s": 3600,
            "created_at": None,
            "key_id": self.key_id,
            "revoked": False,
        }

    async def fetchval(self, sql: str, *args):
        return 1

    async def close(self) -> None:
        return None


def _setup_gateway(monkeypatch: pytest.MonkeyPatch, pool: TraceTeamPool, redis: StreamRedis) -> None:
    clear_auth_cache()
    clear_latency_stats()
    reset_traces_dropped()
    get_settings.cache_clear()

    async def fake_pool(url: str):
        return pool

    async def noop_migrations(p):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis)
    monkeypatch.setattr("gateway.main.run_migrations", noop_migrations)


@pytest.mark.asyncio
async def test_gateway_emits_traces_for_success_errors_and_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify trace event fields for non-stream 200, 401, 400, 502 chaos, and SSE streams."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite")
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    monkeypatch.setattr("gateway.resilience.RESILIENCE_CONFIG", __import__("shared.config", fromlist=["ResilienceConfig"]).ResilienceConfig(retry_base_delay_seconds=0.0))

    raw_key = "tmt_trace_emit_key"
    pool = TraceTeamPool(raw_key, blocked_topics=["gambling"])
    redis = StreamRedis()
    _setup_gateway(monkeypatch, pool, redis)

    ok_json = {
        "id": "g_ok",
        "object": "chat.completion",
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from Groq!"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }
    sse_ok = (
        'data: {"id":"s1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"Streamed "},"finish_reason":null}]}\n\n'
        'data: {"id":"s1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"content":"reply."},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"s1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    class BrokenAsyncStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"id":"s2","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"Partial"}}]}\n\n'
            raise httpx.ReadTimeout("stream stalled mid-way")

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            return_value=httpx.Response(500, json={"error": {"message": "skip semantic in test"}})
        )
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=ok_json),
                httpx.Response(200, content=sse_ok, headers={"content-type": "text/event-stream"}),
                httpx.Response(200, stream=BrokenAsyncStream(), headers={"content-type": "text/event-stream"}),
            ]
        )
        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "gemini down"}})
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Non-stream success with PII + X-Tomato-Session
                long_prompt = ("Call 9876543210 about order 1042 " * 15).strip()
                r_ok = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {raw_key}",
                        "X-Tomato-Session": "sess-xyz-99",
                    },
                    json={"model": "auto", "messages": [{"role": "user", "content": long_prompt}]},
                )
                assert r_ok.status_code == 200

                # 2. Auth failure (401)
                r_401 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer wrong_key", "X-Tomato-Session": "bad-sess"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_401.status_code == 401

                # 3. Blocked topic (400) with PII in prompt
                r_400 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "gambling for a@b.com"}]},
                )
                assert r_400.status_code == 400

                # 4. Stream success (200)
                r_stream = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}", "X-Tomato-Session": "stream-sess"},
                    json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hello stream"}]},
                )
                assert r_stream.status_code == 200

                # 5. Chaos + all providers failing (502)
                r_502 = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {raw_key}",
                        "X-Tomato-Chaos": "fail-provider=groq",
                    },
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_502.status_code == 502

                # 6. Mid-stream upstream error after 1st chunk -> trace emitted in finally with error_code
                r_mid_err = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "mid error"}]},
                )
                assert r_mid_err.status_code == 200
                assert '"code": "upstream_error"' in r_mid_err.text or '"code":"upstream_error"' in r_mid_err.text

    assert len(redis.xadd_calls) == 6
    for call in redis.xadd_calls:
        assert call["name"] == TRACE_STREAM
        assert call["maxlen"] == 100_000
        assert call["approximate"] is True

    events = [json.loads(c["fields"]["payload"]) for c in redis.xadd_calls]

    # Event 0: Non-stream 200
    ev_ok = events[0]
    assert ev_ok["request_id"] == r_ok.headers["X-Tomato-Request-Id"]
    assert ev_ok["team_id"] == str(pool.team_id)
    assert ev_ok["key_id"] == str(pool.key_id)
    assert ev_ok["session_id"] == "sess-xyz-99"
    assert ev_ok["policy"] == "cheapest"
    assert ev_ok["status_code"] == 200
    assert ev_ok["error_code"] is None
    assert ev_ok["stream"] is False
    assert ev_ok["tokens_in"] == 10 and ev_ok["tokens_out"] == 4
    assert ev_ok["cost_inr"] > 0
    assert ev_ok["provider_ms"] is not None
    assert ev_ok["overhead_ms"] == max(0.0, round(ev_ok["latency_ms"] - ev_ok["provider_ms"], 3))
    assert ev_ok["cache_hit"] is False
    assert ev_ok["chaos"] is False
    assert ev_ok["redactions"] == {"phone": 15}
    assert "[PHONE]" in ev_ok["prompt_preview"]
    assert "9876543210" not in ev_ok["prompt_preview"]
    assert len(ev_ok["prompt_preview"]) <= 300
    assert ev_ok["response_preview"] == "Hello from Groq!"

    # Event 1: 401 unauthorized
    ev_401 = events[1]
    assert ev_401["status_code"] == 401
    assert ev_401["error_code"] == "invalid_api_key"
    assert ev_401["team_id"] is None
    assert ev_401["session_id"] == "bad-sess"

    # Event 2: 400 blocked topic with PII scrubbed
    ev_400 = events[2]
    assert ev_400["status_code"] == 400
    assert ev_400["error_code"] == "content_policy_violation"
    assert "[EMAIL]" in ev_400["prompt_preview"]
    assert "a@b.com" not in ev_400["prompt_preview"]

    # Event 3: Stream 200 emitted from generator finally
    ev_stream = events[3]
    assert ev_stream["stream"] is True
    assert ev_stream["session_id"] == "stream-sess"
    assert ev_stream["status_code"] == 200
    assert ev_stream["ttft_ms"] is not None
    assert ev_stream["tokens_in"] == 7 and ev_stream["tokens_out"] == 3
    assert ev_stream["response_preview"] == "Streamed reply."

    # Event 4: Chaos 502 error (ineligible for semantic cache -> None)
    ev_502 = events[4]
    assert ev_502["status_code"] == 502
    assert ev_502["error_code"] == "all_providers_failed"
    assert ev_502["cache_hit"] is None
    assert ev_502["chaos"] is True
    assert ev_502["fallbacks"] >= 1

    # Event 5: Mid-stream error emitted from finally
    ev_mid = events[5]
    assert ev_mid["stream"] is True
    assert ev_mid["status_code"] == 504
    assert ev_mid["error_code"] == "upstream_error"
    assert ev_mid["response_preview"] == "Partial"


@pytest.mark.asyncio
async def test_trace_xadd_failure_increments_traces_dropped_without_failing_request(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When Redis XADD fails, traces_dropped increments, logs warning, and request still returns 200."""
    import gateway.traces as traces_mod

    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")

    raw_key = "tmt_drop_trace_key"
    pool = TraceTeamPool(raw_key)
    redis = StreamRedis(fail_xadd=ConnectionError("upstash unreachable"))
    _setup_gateway(monkeypatch, pool, redis)

    ok_json = {
        "id": "g1",
        "object": "chat.completion",
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Still 200"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }

    with caplog.at_level("WARNING", logger="gateway.traces"):
        with respx.mock(assert_all_called=True) as mock_router:
            mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=ok_json)
            )
            async with gateway_app.router.lifespan_context(gateway_app):
                transport = httpx.ASGITransport(app=gateway_app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {raw_key}"},
                        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                    )

    assert resp.status_code == 200
    assert traces_mod.traces_dropped == 1
    assert any("Trace dropped" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_worker_consumes_batch_reclaims_stale_and_retries_db_errors_without_xack() -> None:
    """Worker ensures MKSTREAM group, XAUTOCLAIMs stale >60s, runs one executemany + XACK, and retries DB failures without acking."""
    # Blocking Redis client uses socket_timeout >= 35s (> 30s BLOCK).
    worker_redis_cfg = create_redis_client("redis://localhost:6379/0", socket_timeout=35.0)
    assert worker_redis_cfg.connection_pool.connection_kwargs["socket_timeout"] == 35.0

    redis = StreamRedis()
    ev1 = {
        "request_id": "req_w1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "team_id": str(uuid.uuid4()),
        "status_code": 200,
        "prompt_preview": "Call [PHONE]",
        "response_preview": "Done",
        "redactions": {"phone": 1},
    }
    ev2 = {
        "request_id": "req_w2",
        "ts": datetime.now(timezone.utc).isoformat(),
        "team_id": None,
        "status_code": 401,
        "error_code": "invalid_api_key",
        "prompt_preview": "",
        "response_preview": "Missing key",
        "redactions": {},
    }
    ev_stale = {
        "request_id": "req_stale_1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "team_id": str(uuid.uuid4()),
        "status_code": 200,
        "prompt_preview": "Old pending",
        "response_preview": "Recovered",
        "redactions": {},
    }

    redis.xautoclaim_batches = [[("1699999000-1", {"payload": json.dumps(ev_stale)})]]
    await redis.xadd(TRACE_STREAM, {"payload": json.dumps(ev1)})
    await redis.xadd(TRACE_STREAM, {"payload": json.dumps(ev2)})

    class FakeWorkerPool:
        def __init__(self, fail_first: int = 0) -> None:
            self.fail_remaining = fail_first
            self.batches: list[tuple[str, list]] = []

        async def executemany(self, sql: str, rows: list) -> None:
            if self.fail_remaining > 0:
                self.fail_remaining -= 1
                raise asyncpg.PostgresConnectionError("neon sleeping")
            self.batches.append((sql, rows))

    # 1. MKSTREAM group idempotency
    await ensure_consumer_group(redis)
    await ensure_consumer_group(redis)  # BUSYGROUP ignored cleanly
    assert (TRACE_STREAM, TRACE_GROUP) in redis.groups

    # 2. Startup XAUTOCLAIM idle > 60s
    reclaim_pool = FakeWorkerPool()
    reclaimed = await reclaim_stale_messages(redis, reclaim_pool, "worker-a", min_backoff_s=0.0)
    assert reclaimed == 1
    assert redis.xautoclaim_calls[0]["min_idle_time"] == 60_000
    assert redis.acked_ids == ["1699999000-1"]

    # 3. Normal batch insert retries on DB error WITHOUT acking, then acks on recovery
    redis.acked_ids.clear()
    flaky_pool = FakeWorkerPool(fail_first=2)
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    inserted = await consume_once(
        redis,
        flaky_pool,
        "worker-a",
        block_ms=READ_BLOCK_MS,
        sleep_fn=fake_sleep,
        min_backoff_s=0.05,
    )
    assert inserted == 2
    assert redis.xreadgroup_calls[0]["count"] == 100
    assert redis.xreadgroup_calls[0]["block"] == 30_000
    assert len(flaky_pool.batches) == 1  # single executemany call for both rows
    assert len(flaky_pool.batches[0][1]) == 2
    assert len(sleeps) == 2
    assert redis.acked_ids == ["1700000000-1", "1700000000-2"]


@pytest.mark.asyncio
async def test_control_login_cookie_dashboard_htmx_and_api_bearer_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ADMIN_TOKEN cookie login, protected /dashboard & /traces/{id}, and Bearer /api/metrics & /api/traces/{id}."""
    monkeypatch.setenv("ADMIN_TOKEN", "super-secret-admin")
    get_settings.cache_clear()

    team_id = uuid.uuid4()
    trace_row = {
        "request_id": "req_dash_1",
        "ts": datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc),
        "team_id": team_id,
        "team_name": "alpha-team",
        "key_id": uuid.uuid4(),
        "session_id": "sess-1",
        "policy": "cheapest",
        "model_requested": "auto",
        "provider": "groq",
        "model_used": "openai/gpt-oss-120b",
        "status_code": 200,
        "error_code": None,
        "stream": False,
        "tokens_in": 12,
        "tokens_out": 8,
        "usage_estimated": False,
        "cost_inr": 0.00051,
        "latency_ms": 145.2,
        "ttft_ms": None,
        "provider_ms": 130.0,
        "overhead_ms": 15.2,
        "cache_hit": True,
        "fallbacks": 1,
        "chaos": False,
        "redactions": json.dumps({"phone": 1}),
        "schema_repaired": False,
        "prompt_name": None,
        "prompt_version": None,
        "prompt_preview": "Call [PHONE]",
        "response_preview": "OK",
    }

    class DashboardPool:
        async def fetchval(self, sql: str, *args):
            return 1

        async def fetchrow(self, sql: str, *args):
            if "WHERE tr.request_id = $1" in sql:
                return trace_row if args[0] == "req_dash_1" else None
            return {
                "request_count": 4,
                "p50_latency_ms": 150.0,
                "p95_latency_ms": 380.0,
                "p95_overhead_ms": 18.5,
                "error_rate": 0.25,
                "cache_hit_rate": 0.5,
                "fallback_count": 1,
                "total_spend_inr": 0.012345,
            }

        async def fetch(self, sql: str, *args):
            if "GROUP BY COALESCE" in sql:
                return [
                    {
                        "team_name": "alpha-team",
                        "team_id": str(team_id),
                        "spend_inr": 0.012345,
                        "request_count": 4,
                    }
                ]
            if "date_trunc" in sql:
                return [
                    {
                        "bucket": datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc),
                        "requests": 4,
                        "errors": 1,
                    }
                ]
            if "FROM traces tr" in sql and "LIMIT 50" in sql:
                return [trace_row]
            if "SELECT DISTINCT provider" in sql:
                return [{"provider": "groq"}]
            if "SELECT DISTINCT" in sql:
                return [{"team_id": str(team_id), "team_name": "alpha-team"}]
            return []

        async def close(self) -> None:
            return None

    fake_pool = DashboardPool()
    fake_redis = StreamRedis()

    async def fake_create_pool(url: str):
        return fake_pool

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Unauthenticated /dashboard & /traces redirect to /login; /api/* returns 401
            assert (await client.get("/dashboard", follow_redirects=False)).status_code == 303
            assert (await client.get("/traces/req_dash_1", follow_redirects=False)).status_code == 303
            assert (await client.get("/api/metrics?window=24h")).status_code == 401
            assert (await client.get("/api/traces/req_dash_1")).status_code == 401

            # 2. Wrong token fails login with 401
            bad_login = await client.post("/login", data={"token": "wrong"})
            assert bad_login.status_code == 401

            # 3. Valid token sets HttpOnly cookie and grants /dashboard + /traces access
            good_login = await client.post("/login", data={"token": "super-secret-admin"}, follow_redirects=False)
            assert good_login.status_code == 303
            assert "tomato_admin_session" in client.cookies
            assert "HttpOnly" in good_login.headers.get("set-cookie", "")

            r_dash = await client.get("/dashboard?window=1h&provider=groq")
            assert r_dash.status_code == 200
            assert "Chart" in r_dash.text
            assert 'hx-trigger="every 10s"' in r_dash.text
            assert "req_dash_1" in r_dash.text
            assert "Call [PHONE]" in r_dash.text

            r_part = await client.get("/dashboard/partial?window=24h")
            assert r_part.status_code == 200
            assert "p95 Gateway Overhead" in r_part.text

            r_detail = await client.get("/traces/req_dash_1")
            assert r_detail.status_code == 200
            assert "Call [PHONE]" in r_detail.text

            # 4. Bearer token access on JSON endpoints without cookies
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as api_client:
                r_m = await api_client.get(
                    "/api/metrics?window=7d",
                    headers={"Authorization": "Bearer super-secret-admin"},
                )
                assert r_m.status_code == 200
                metrics = r_m.json()
                assert metrics["window"] == "7d"
                assert metrics["p50_latency_ms"] == 150.0
                assert metrics["p95_latency_ms"] == 380.0
                assert metrics["p95_overhead_ms"] == 18.5
                assert metrics["cache_hit_rate"] == 0.5
                assert metrics["spend_by_team"][0]["team_name"] == "alpha-team"

                r_t = await api_client.get(
                    "/api/traces/req_dash_1",
                    headers={"Authorization": "Bearer super-secret-admin"},
                )
                assert r_t.status_code == 200
                assert r_t.json()["redactions"] == {"phone": 1}

                r_missing = await api_client.get(
                    "/api/traces/req_does_not_exist",
                    headers={"Authorization": "Bearer super-secret-admin"},
                )
                assert r_missing.status_code == 404

                r_bad_win = await api_client.get(
                    "/api/metrics?window=30d",
                    headers={"Authorization": "Bearer super-secret-admin"},
                )
                assert r_bad_win.status_code == 400


def test_dashboard_recent_traces_query_builder_and_filters() -> None:
    """Verify parameterized SQL generation for team, provider, and status filters."""
    from datetime import timedelta
    from control.queries import build_recent_traces_query

    sql_all, params_all = build_recent_traces_query(timedelta(hours=1))
    assert "LIMIT 50" in sql_all
    assert len(params_all) == 1

    sql_filtered, params_filtered = build_recent_traces_query(
        timedelta(hours=24),
        team_filter="alpha",
        provider_filter="Groq",
        status_filter="error",
    )
    assert "LOWER(tr.provider) = $3" in sql_filtered
    assert "tr.status_code >= 400" in sql_filtered
    assert params_filtered[1:] == ["alpha", "groq"]

    sql_code, params_code = build_recent_traces_query(
        timedelta(days=7),
        team_filter="unauthenticated",
        status_filter="429",
    )
    assert "tr.team_id IS NULL" in sql_code
    assert "tr.status_code = $2" in sql_code
    assert params_code[1] == 429


@pytest.mark.integration
@pytest.mark.asyncio
async def test_integration_worker_and_dashboard_queries_against_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration test against local docker-compose Postgres: worker batch write + SQL percentile/filter queries."""
    dsn = os.environ.get("TEST_POSTGRES_URL", "postgresql://postgres:postgres@localhost:5432/tomato")
    try:
        pool = await asyncpg.create_pool(
            dsn=dsn,
            min_size=1,
            max_size=2,
            statement_cache_size=0,
            timeout=2.0,
        )
    except Exception as exc:
        pytest.skip(f"docker-compose Postgres unreachable at {dsn}: {type(exc).__name__}")

    await run_migrations(pool)
    from control.queries import fetch_dashboard_data, fetch_trace_detail

    team_id = uuid.uuid4()
    key_id = uuid.uuid4()
    prefix = f"req_int_{uuid.uuid4().hex[:8]}"
    redis = StreamRedis()

    now_iso = datetime.now(timezone.utc).isoformat()
    seeded_events = [
        {
            "request_id": f"{prefix}_1",
            "ts": now_iso,
            "team_id": str(team_id),
            "key_id": str(key_id),
            "policy": "cheapest",
            "model_requested": "auto",
            "provider": "groq",
            "model_used": "openai/gpt-oss-120b",
            "status_code": 200,
            "tokens_in": 10,
            "tokens_out": 10,
            "cost_inr": 0.25,
            "latency_ms": 100.0,
            "provider_ms": 90.0,
            "overhead_ms": 10.0,
            "cache_hit": True,
            "fallbacks": 0,
            "redactions": {"phone": 1},
            "prompt_preview": "Call [PHONE]",
            "response_preview": "OK",
        },
        {
            "request_id": f"{prefix}_2",
            "ts": now_iso,
            "team_id": str(team_id),
            "key_id": str(key_id),
            "policy": "cheapest",
            "model_requested": "auto",
            "provider": "gemini",
            "model_used": "gemini-3.5-flash-lite",
            "status_code": 502,
            "error_code": "all_providers_failed",
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_inr": 0.0,
            "latency_ms": 300.0,
            "provider_ms": 240.0,
            "overhead_ms": 60.0,
            "cache_hit": False,
            "fallbacks": 2,
            "redactions": {},
            "prompt_preview": "Hello",
            "response_preview": "Failed",
        },
    ]

    try:
        await pool.execute(
            "INSERT INTO teams (id, name, policy) VALUES ($1, $2, 'cheapest')",
            team_id,
            f"int-team-{prefix}",
        )
        for ev in seeded_events:
            await redis.xadd(TRACE_STREAM, {"payload": json.dumps(ev)})

        await ensure_consumer_group(redis)
        inserted = await consume_once(redis, pool, "int-worker", block_ms=10)
        assert inserted == 2
        assert len(redis.acked_ids) == 2

        detail = await fetch_trace_detail(pool, f"{prefix}_1")
        assert detail is not None
        assert detail["prompt_preview"] == "Call [PHONE]"
        assert detail["redactions"] == {"phone": 1}

        filtered = await fetch_dashboard_data(pool, window="1h", team_filter=str(team_id))
        assert filtered["request_count"] >= 2
        assert len(filtered["traces"]) == 2
        assert {tr["request_id"] for tr in filtered["traces"]} == {f"{prefix}_1", f"{prefix}_2"}
        team_spend = [s for s in filtered["spend_by_team"] if s["team_name"] == f"int-team-{prefix}"]
        assert len(team_spend) == 1
        assert team_spend[0]["spend_inr"] == pytest.approx(0.25)
        assert team_spend[0]["request_count"] == 2
    finally:
        await pool.execute("DELETE FROM traces WHERE request_id LIKE $1", f"{prefix}_%")
        await pool.execute("DELETE FROM teams WHERE id = $1", team_id)
        await pool.close()
