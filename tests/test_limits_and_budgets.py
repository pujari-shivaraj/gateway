"""Unit tests for Step 6 (M3): per-key RPM, monthly INR/token budgets, cost_inr math, and exact usage charging."""

from contextlib import asynccontextmanager
import json
import uuid

import httpx
import pytest
import respx

from gateway.auth import clear_auth_cache
from gateway.limits import charge_usage, check_limits
from gateway.main import app as gateway_app
from gateway.router import clear_latency_stats
from shared.config import get_settings
from shared.keys import get_key_prefix, hash_api_key
from shared.pricing import cost_inr


class LimitsPipeline:
    """In-memory Redis pipeline stub supporting incr, incrby, incrbyfloat, expire, and zsets."""

    def __init__(self, redis: "LimitsRedis") -> None:
        self._redis = redis
        self._ops: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def incr(self, key: str):
        self._ops.append(lambda: self._redis._incrby_sync(key, 1))
        return self

    def incrby(self, key: str, amount: int):
        self._ops.append(lambda: self._redis._incrby_sync(key, amount))
        return self

    def incrbyfloat(self, key: str, amount: float):
        self._ops.append(lambda: self._redis._incrbyfloat_sync(key, amount))
        return self

    def expire(self, key: str, seconds: int):
        self._ops.append(lambda: self._redis._expire_sync(key, seconds))
        return self

    def set(self, key: str, value: str, ex: int | None = None, nx: bool = False):
        self._ops.append(lambda: self._redis._set_sync(key, value, ex=ex, nx=nx))
        return self

    def delete(self, *keys: str):
        self._ops.append(lambda: self._redis._delete_sync(*keys))
        return self

    def zremrangebyscore(self, key: str, min_score, max_score):
        self._ops.append(lambda: 0)
        return self

    def zadd(self, key: str, mapping: dict[str, float]):
        self._ops.append(lambda: len(mapping))
        return self

    def zcard(self, key: str):
        self._ops.append(lambda: 0)
        return self

    def hset(self, key: str, mapping: dict[str, str]):
        self._ops.append(lambda: len(mapping))
        return self

    def hgetall(self, key: str):
        self._ops.append(lambda: {})
        return self

    async def execute(self) -> list:
        return [op() for op in self._ops]


class LimitsRedis:
    """In-memory Redis stub tracking expiry, RPM counters, and monthly spend/token counters."""

    def __init__(self, clock=None) -> None:
        self._clock = clock or (lambda: 1_766_500_000.0)
        self.kv: dict[str, tuple[str, float | None]] = {}
        self.expiries: dict[str, int] = {}

    def _evict(self, key: str) -> None:
        entry = self.kv.get(key)
        if entry is not None and entry[1] is not None and entry[1] <= self._clock():
            self.kv.pop(key, None)

    def _set_sync(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        self._evict(key)
        if nx and key in self.kv:
            return False
        exp = (self._clock() + ex) if ex is not None else None
        self.kv[key] = (value, exp)
        return True

    def _delete_sync(self, *keys: str) -> int:
        count = 0
        for key in keys:
            if self.kv.pop(key, None) is not None:
                count += 1
        return count

    def _expire_sync(self, key: str, seconds: int) -> bool:
        self.expiries[key] = seconds
        entry = self.kv.get(key)
        if entry is not None:
            self.kv[key] = (entry[0], self._clock() + seconds)
        return True

    def _incrby_sync(self, key: str, amount: int) -> int:
        self._evict(key)
        entry = self.kv.get(key)
        exp = entry[1] if entry else None
        val = (int(entry[0]) if entry else 0) + amount
        self.kv[key] = (str(val), exp)
        return val

    def _incrbyfloat_sync(self, key: str, amount: float) -> float:
        self._evict(key)
        entry = self.kv.get(key)
        exp = entry[1] if entry else None
        val = (float(entry[0]) if entry else 0.0) + amount
        self.kv[key] = (str(val), exp)
        return val

    def pipeline(self, transaction: bool = True) -> LimitsPipeline:
        return LimitsPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        self._evict(key)
        entry = self.kv.get(key)
        return entry[0] if entry is not None else None

    async def mget(self, *keys: str) -> list[str | None]:
        out: list[str | None] = []
        for key in keys:
            self._evict(key)
            entry = self.kv.get(key)
            out.append(entry[0] if entry is not None else None)
        return out

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        return self._set_sync(key, value, ex=ex, nx=nx)

    async def aclose(self) -> None:
        return None


class InMemoryTx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class StubConn:
    def transaction(self) -> InMemoryTx:
        return InMemoryTx()


class StubPool:
    def __init__(
        self,
        raw_key: str,
        *,
        rpm: int = 60,
        budget_inr: float = 1000.0,
        budget_tokens: int = 2_000_000,
    ) -> None:
        self.key_hash = hash_api_key(raw_key)
        self.team_id = uuid.uuid4()
        self.key_id = uuid.uuid4()
        self.key_prefix = get_key_prefix(raw_key)
        self.rpm = rpm
        self.budget_inr = budget_inr
        self.budget_tokens = budget_tokens

    @asynccontextmanager
    async def acquire(self):
        yield StubConn()

    async def fetchrow(self, sql: str, *args):
        if "FROM api_keys" not in sql or not args:
            return None
        key_hash = args[0]
        if key_hash != self.key_hash:
            return None
        return {
            "id": self.team_id,
            "name": "limits-team",
            "policy": "cheapest",
            "rpm": self.rpm,
            "budget_inr": self.budget_inr,
            "budget_tokens": self.budget_tokens,
            "blocked_topics": [],
            "cache_threshold": 0.95,
            "cache_ttl_s": 3600,
            "created_at": None,
            "key_id": self.key_id,
            "revoked": False,
        }

    async def fetchval(self, sql: str, *args):
        return 1

    async def execute(self, sql: str, *args):
        return "OK"

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _reset_state():
    clear_auth_cache()
    clear_latency_stats()
    get_settings.cache_clear()
    yield
    clear_auth_cache()
    clear_latency_stats()
    get_settings.cache_clear()


def _setup_gateway(monkeypatch: pytest.MonkeyPatch, pool: StubPool, redis_client: LimitsRedis) -> None:
    async def fake_create_db_pool(url: str):
        return pool

    async def fake_migrations(target_pool):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis_client)
    monkeypatch.setattr("gateway.main.run_migrations", fake_migrations)


def test_cost_inr_math_and_6_decimal_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    """cost_inr computes INR = USD * USD_INR_RATE rounded to 6 decimals."""
    # openai/gpt-oss-120b: $0.15/1M in, $0.60/1M out
    exact = cost_inr("openai/gpt-oss-120b", 1000, 500, 85.0)
    assert exact == 0.03825

    tiny = cost_inr("gemini-3.8-flash", 3, 1, 85.0)
    # ((3*0.75 + 1*3.75)/1e6)*85 = 0.00051
    assert tiny == 0.00051

    monkeypatch.setenv("USD_INR_RATE", "100.0")
    get_settings.cache_clear()
    # Uses Settings.USD_INR_RATE when rate argument is omitted
    from_env = cost_inr("openai/gpt-oss-20b", 1, 1)
    # ((1*0.075 + 1*0.30)/1e6)*100 = 0.0000375 -> 0.000038
    assert from_env == 0.000038


@pytest.mark.asyncio
async def test_rpm_2_blocks_third_call_with_429_and_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With rpm=2, 3rd call in the same minute returns 429 rate_limit_exceeded and Retry-After."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-20b")

    # 1766491243 % 60 == 43 -> 17 seconds left in minute
    now = 1_766_491_243.0
    monkeypatch.setattr("gateway.limits.time.time", lambda: now)

    raw_key = "tmt_rpm2_test_key"
    pool = StubPool(raw_key, rpm=2)
    redis = LimitsRedis(clock=lambda: now)
    _setup_gateway(monkeypatch, pool, redis)

    ok_payload = {
        "id": "g1",
        "object": "chat.completion",
        "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=ok_payload)
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "1"}]},
                )
                assert r1.status_code == 200
                assert r1.headers["x-ratelimit-limit-requests"] == "2"
                assert r1.headers["x-ratelimit-remaining-requests"] == "1"

                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "2"}]},
                )
                assert r2.status_code == 200
                assert r2.headers["x-ratelimit-remaining-requests"] == "0"

                r3 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "3"}]},
                )
                assert r3.status_code == 429
                assert r3.headers["Retry-After"] == "17"
                assert r3.headers["x-ratelimit-limit-requests"] == "2"
                assert r3.headers["x-ratelimit-remaining-requests"] == "0"
                err = r3.json()["error"]
                assert err["type"] == "rate_limit_error"
                assert err["code"] == "rate_limit_exceeded"

                # Advance to next epoch minute -> allowed again
                now += 18.0
                r4 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "4"}]},
                )
                assert r4.status_code == 200
                assert route.call_count == 3


@pytest.mark.asyncio
async def test_tiny_inr_budget_blocks_subsequent_call_and_sets_cost_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny budget_inr=0.0001 allows 1st call, charges INR, and blocks 2nd call with 429 budget_exceeded."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("USD_INR_RATE", "85.0")

    now = 1_766_491_200.0
    monkeypatch.setattr("gateway.limits.time.time", lambda: now)

    raw_key = "tmt_budget_inr_key"
    pool = StubPool(raw_key, rpm=60, budget_inr=0.0001)
    redis = LimitsRedis(clock=lambda: now)
    _setup_gateway(monkeypatch, pool, redis)

    # 10 in + 10 out on gpt-oss-120b ($0.15 / $0.60) * 85 = 0.000638 INR (> 0.0001)
    ok_payload = {
        "id": "g1",
        "object": "chat.completion",
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=ok_payload)
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r1.status_code == 200
                expected_cost = cost_inr("openai/gpt-oss-120b", 10, 10, 85.0)
                assert r1.headers["X-Tomato-Cost-INR"] == f"{expected_cost:.6f}"
                assert expected_cost > 0.0001

                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi again"}]},
                )
                assert r2.status_code == 429
                err = r2.json()["error"]
                assert err["type"] == "insufficient_quota"
                assert err["code"] == "budget_exceeded"
                assert "INR" in err["message"]
                assert route.call_count == 1


@pytest.mark.asyncio
async def test_token_budget_and_exact_provider_usage_not_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counters charge provider's exact usage (not chars/4 estimate) and enforce budget_tokens."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-20b")
    monkeypatch.setenv("USD_INR_RATE", "85.0")

    now = 1_766_491_200.0  # 202512 UTC
    monkeypatch.setattr("gateway.limits.time.time", lambda: now)

    raw_key = "tmt_exact_usage_key"
    # Huge prompt (~200 estimated tokens) but provider reports total_tokens=15; cap at 15 tokens.
    pool = StubPool(raw_key, rpm=60, budget_inr=1000.0, budget_tokens=15)
    redis = LimitsRedis(clock=lambda: now)
    _setup_gateway(monkeypatch, pool, redis)

    huge_prompt = "tomato " * 120  # 840 chars -> estimate would be ~210 tokens
    ok_payload = {
        "id": "g_usage",
        "object": "chat.completion",
        "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Short"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    }

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=ok_payload)
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": huge_prompt}]},
                )
                assert r1.status_code == 200

                # Verify Redis stored exact provider usage (15 tokens and cost for 11/4)
                month_bucket = "202512"
                stored_tokens = await redis.get(f"tokens:{pool.team_id}:{month_bucket}")
                stored_spend = await redis.get(f"spend_inr:{pool.team_id}:{month_bucket}")
                assert int(stored_tokens) == 15
                assert float(stored_spend) == pytest.approx(cost_inr("openai/gpt-oss-20b", 11, 4, 85.0))

                # Next call is at 15 >= 15 token limit -> 429 budget_exceeded naming token limit
                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r2.status_code == 429
                err = r2.json()["error"]
                assert err["code"] == "budget_exceeded"
                assert "token" in err["message"]
                assert route.call_count == 1


@pytest.mark.asyncio
async def test_streaming_charges_provider_usage_after_done_and_estimates_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming charges exact provider usage when sent and estimates chars/4 only when omitted."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("USD_INR_RATE", "85.0")

    now = 1_766_491_200.0
    monkeypatch.setattr("gateway.limits.time.time", lambda: now)

    raw_key = "tmt_stream_charge_key"
    pool = StubPool(raw_key, rpm=60, budget_inr=10.0, budget_tokens=100_000)
    redis = LimitsRedis(clock=lambda: now)
    _setup_gateway(monkeypatch, pool, redis)

    sse_with_usage = (
        'data: {"id":"1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello world"},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3,"total_tokens":12}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    sse_without_usage = (
        'data: {"id":"2","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"12345678"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, content=sse_with_usage, headers={"content-type": "text/event-stream"}),
                httpx.Response(200, content=sse_without_usage, headers={"content-type": "text/event-stream"}),
            ]
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert r1.status_code == 200
                # Exact provider usage (12) charged, even though client didn't ask for include_usage
                assert int(await redis.get(f"tokens:{pool.team_id}:202512")) == 12

                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "1234"}], "stream": True},
                )
                assert r2.status_code == 200
                # Second call had no usage chunk -> estimated (> 0 tokens added on top of 12)
                assert int(await redis.get(f"tokens:{pool.team_id}:202512")) > 12
