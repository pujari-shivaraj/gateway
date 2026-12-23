"""Unit tests for Step 5: routing policies, circuit breaker, retries/backoff, streaming fallback, and chaos."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import uuid

import httpx
import pytest
import respx

from gateway.auth import clear_auth_cache
from gateway.errors import GatewayError
from gateway.main import app as gateway_app
from gateway.providers.base import Provider, ProviderError
from gateway.resilience import call_with_fallback, parse_chaos_header
from gateway.router import (
    candidates,
    clear_latency_stats,
    get_provider_ttft_ms,
    record_provider_ttft,
    sync_latency_stats,
)
from shared.breaker import STATE_CLOSED, STATE_HALF_OPEN, STATE_OPEN, CircuitBreaker
from shared.config import ResilienceConfig, Settings, get_settings
from shared.keys import get_key_prefix, hash_api_key
from shared.models import Team


class InMemoryPipeline:
    """In-memory Redis pipeline stub supporting zset, string, and hash operations."""

    def __init__(self, redis: "InMemoryRedis") -> None:
        self._redis = redis
        self._ops: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def set(self, key: str, value: str, ex: int | None = None, nx: bool = False):
        self._ops.append(lambda: self._redis._set_sync(key, value, ex=ex, nx=nx))
        return self

    def delete(self, *keys: str):
        self._ops.append(lambda: self._redis._delete_sync(*keys))
        return self

    def zremrangebyscore(self, key: str, min_score: float | str, max_score: float):
        self._ops.append(lambda: self._redis._zremrangebyscore_sync(key, min_score, max_score))
        return self

    def zadd(self, key: str, mapping: dict[str, float]):
        self._ops.append(lambda: self._redis._zadd_sync(key, mapping))
        return self

    def zcard(self, key: str):
        self._ops.append(lambda: self._redis._zcard_sync(key))
        return self

    def expire(self, key: str, seconds: int):
        self._ops.append(lambda: True)
        return self

    def hset(self, key: str, mapping: dict[str, str]):
        self._ops.append(lambda: self._redis._hset_sync(key, mapping))
        return self

    def hgetall(self, key: str):
        self._ops.append(lambda: self._redis._hgetall_sync(key))
        return self

    def incr(self, key: str):
        self._ops.append(lambda: self._redis._incrby_sync(key, 1))
        return self

    def incrby(self, key: str, amount: int):
        self._ops.append(lambda: self._redis._incrby_sync(key, amount))
        return self

    def incrbyfloat(self, key: str, amount: float):
        self._ops.append(lambda: self._redis._incrbyfloat_sync(key, amount))
        return self

    async def execute(self) -> list:
        return [op() for op in self._ops]


class InMemoryRedis:
    """In-memory Redis stub with injectable clock for testing TTL, SET NX, zsets, and hashes."""

    def __init__(self, clock=None) -> None:
        self._clock = clock or (lambda: 0.0)
        self.kv: dict[str, tuple[str, float | None]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.get_calls = 0

    def _evict_if_expired(self, key: str) -> None:
        entry = self.kv.get(key)
        if entry is not None and entry[1] is not None and entry[1] <= self._clock():
            self.kv.pop(key, None)

    def _set_sync(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        self._evict_if_expired(key)
        if nx and key in self.kv:
            return False
        exp = (self._clock() + ex) if ex is not None else None
        self.kv[key] = (value, exp)
        return True

    def _delete_sync(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.kv:
                self.kv.pop(key, None)
                removed += 1
            if key in self.zsets:
                self.zsets.pop(key, None)
                removed += 1
        return removed

    def _zremrangebyscore_sync(self, key: str, min_score: float | str, max_score: float) -> int:
        zset = self.zsets.get(key, {})
        low = float("-inf") if min_score == "-inf" else float(min_score)
        to_del = [m for m, score in zset.items() if low <= score <= max_score]
        for m in to_del:
            del zset[m]
        return len(to_del)

    def _zadd_sync(self, key: str, mapping: dict[str, float]) -> int:
        zset = self.zsets.setdefault(key, {})
        zset.update(mapping)
        return len(mapping)

    def _zcard_sync(self, key: str) -> int:
        return len(self.zsets.get(key, {}))

    def _hset_sync(self, key: str, mapping: dict[str, str]) -> int:
        h = self.hashes.setdefault(key, {})
        h.update(mapping)
        return len(mapping)

    def _hgetall_sync(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def _incrby_sync(self, key: str, amount: int) -> int:
        self._evict_if_expired(key)
        entry = self.kv.get(key)
        exp = entry[1] if entry else None
        val = (int(entry[0]) if entry else 0) + amount
        self.kv[key] = (str(val), exp)
        return val

    def _incrbyfloat_sync(self, key: str, amount: float) -> float:
        self._evict_if_expired(key)
        entry = self.kv.get(key)
        exp = entry[1] if entry else None
        val = (float(entry[0]) if entry else 0.0) + amount
        self.kv[key] = (str(val), exp)
        return val

    def pipeline(self, transaction: bool = True) -> InMemoryPipeline:
        return InMemoryPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        self._evict_if_expired(key)
        entry = self.kv.get(key)
        return entry[0] if entry is not None else None

    async def mget(self, *keys: str) -> list[str | None]:
        out: list[str | None] = []
        for key in keys:
            self._evict_if_expired(key)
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
    def __init__(self, raw_key: str, policy: str = "cheapest") -> None:
        self.key_hash = hash_api_key(raw_key)
        self.team_id = uuid.uuid4()
        self.key_id = uuid.uuid4()
        self.key_prefix = get_key_prefix(raw_key)
        self.policy = policy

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
            "name": "step5-team",
            "policy": self.policy,
            "rpm": 60,
            "budget_inr": 1000.0,
            "budget_tokens": 2_000_000,
            "blocked_topics": [],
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


@pytest.fixture(autouse=True)
def _reset_state():
    clear_auth_cache()
    clear_latency_stats()
    get_settings.cache_clear()
    yield
    clear_auth_cache()
    clear_latency_stats()
    get_settings.cache_clear()


def _make_team(policy: str = "cheapest") -> Team:
    return Team(id=uuid.uuid4(), name="router-team", policy=policy)


def _setup_gateway(monkeypatch: pytest.MonkeyPatch, raw_key: str, redis_client: InMemoryRedis) -> None:
    pool = StubPool(raw_key)

    async def fake_create_db_pool(url: str):
        return pool

    async def fake_migrations(target_pool):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis_client)
    monkeypatch.setattr("gateway.main.run_migrations", fake_migrations)


def test_003_policy_mock_migration_sql() -> None:
    """migrations/003_policy_mock.sql allows policy 'mock' on teams."""
    sql = Path("migrations/003_policy_mock.sql").read_text(encoding="utf-8")
    assert "teams_policy_check" in sql
    assert "'mock'" in sql


@pytest.mark.asyncio
async def test_router_policies_order_candidates_and_exclude_mock() -> None:
    """Router orders candidates by cheapest, fastest (EWMA+Redis), best_quality, and isolates mock."""
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY="test-groq",
        GEMINI_API_KEY="test-gemini",
        OPENROUTER_API_KEY="test-or",
        GROQ_MODELS="openai/gpt-oss-120b,openai/gpt-oss-20b",
        GEMINI_MODELS="gemini-3.8-flash",
        OPENROUTER_MODELS="nvidia/nemotron-3.5-lightning:free",
        USD_INR_RATE=85.0,
    )

    # 1. cheapest: gpt-oss-20b ($0.075+$0.30) <= nemotron ($0.10+$0.30) < gpt-oss-120b ($0.15+$0.60) < gemini-3.8-flash
    cheapest = candidates(_make_team("cheapest"), "auto", settings)
    assert cheapest[0] == ("groq", "openai/gpt-oss-20b")
    assert cheapest[-1] == ("gemini", "gemini-3.8-flash")
    assert all(p != "mock" for p, _ in cheapest)

    # 2. best_quality: gemini-3.8-flash has rank=1
    quality = candidates(_make_team("best_quality"), "auto", settings)
    assert quality[0] == ("gemini", "gemini-3.8-flash")
    assert all(p != "mock" for p, _ in quality)

    # 3. Exact catalog model puts that model first, then the rest by policy
    exact = candidates(_make_team("cheapest"), "gemini-3.8-flash", settings)
    assert exact[0] == ("gemini", "gemini-3.8-flash")
    assert exact[1] == ("groq", "openai/gpt-oss-20b")

    # 4. fastest: EWMA TTFT per provider + throttled 10s Redis sync
    now = 100.0
    redis = InMemoryRedis(clock=lambda: now)
    record_provider_ttft("groq", 400.0)
    record_provider_ttft("openrouter", 120.0)
    record_provider_ttft("gemini", 250.0)

    fastest = candidates(_make_team("fastest"), "auto", settings)
    assert fastest[0][0] == "openrouter"
    assert fastest[1][0] == "gemini"
    assert fastest[2][0] == "groq"

    assert await sync_latency_stats(redis, ResilienceConfig(), clock=lambda: now) is True
    assert await sync_latency_stats(redis, ResilienceConfig(), clock=lambda: now + 5.0) is False
    assert await sync_latency_stats(redis, ResilienceConfig(), clock=lambda: now + 10.5) is True
    assert float(redis.hashes["routing:ttft_ewma_ms"]["openrouter"]) == pytest.approx(120.0)
    assert get_provider_ttft_ms("openrouter") == pytest.approx(120.0)

    # 5. mock policy routes only to mock
    mock_cands = candidates(_make_team("mock"), "auto", settings)
    assert mock_cands == [("mock", "mock-model")]


@pytest.mark.asyncio
async def test_circuit_breaker_transitions_with_fake_clock() -> None:
    """Breaker opens after 5 failures in 30s, half-opens after 30s with 1 SET NX probe, and closes/re-opens."""
    now = 1000.0
    redis = InMemoryRedis(clock=lambda: now)
    breaker = CircuitBreaker(
        redis,
        failure_threshold=5,
        window_seconds=30.0,
        open_seconds=30.0,
        cache_ttl_seconds=2.0,
        clock=lambda: now,
    )

    assert await breaker.get_state("groq") == STATE_CLOSED

    # 4 failures at t=1000..1003 stay CLOSED
    for i in range(4):
        now = 1000.0 + i
        assert await breaker.record_failure("groq") == STATE_CLOSED

    # Advance past 30s window so earlier failures expire -> 1 more failure stays CLOSED
    now = 1035.0
    assert await breaker.record_failure("groq") == STATE_CLOSED

    # 5 failures within 30s -> opens breaker
    for i in range(4):
        now = 1036.0 + i
        state = await breaker.record_failure("groq")
    assert state == STATE_OPEN

    # While OPEN (< 30s), allow_request returns False
    now = 1045.0
    assert await breaker.allow_request("groq") == (False, False)

    # Read cache avoids hitting Redis within 2s
    calls_before = redis.get_calls
    assert await breaker.get_state("groq") == STATE_OPEN
    assert redis.get_calls == calls_before

    # After 30s -> HALF_OPEN, exactly one probe allowed via SET NX
    now = 1070.0
    assert await breaker.get_state("groq") == STATE_HALF_OPEN
    assert await breaker.allow_request("groq") == (True, True)
    assert await breaker.allow_request("groq") == (False, False)

    # Probe failure -> immediately re-opens for another 30s
    assert await breaker.record_failure("groq", was_probe=True) == STATE_OPEN
    now = 1080.0
    assert await breaker.allow_request("groq") == (False, False)

    # After another 30s -> HALF_OPEN probe succeeds -> CLOSED
    now = 1101.0
    assert await breaker.allow_request("groq") == (True, True)
    await breaker.record_success("groq", was_probe=True)
    assert await breaker.get_state("groq") == STATE_CLOSED
    assert await breaker.allow_request("groq") == (True, False)


@pytest.mark.asyncio
async def test_resilience_retry_count_backoff_retry_after_and_non_retryable_4xx() -> None:
    """Retryable errors retry once with backoff + jitter (or Retry-After <= 2s); 4xx does not fallback."""
    now = 500.0
    redis = InMemoryRedis(clock=lambda: now)
    breaker = CircuitBreaker(redis, clock=lambda: now)
    resilience_cfg = ResilienceConfig(retry_max_retries=1, retry_base_delay_seconds=0.2)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    class ScriptedProvider(Provider):
        def __init__(self, name: str, outcomes: list) -> None:
            self.name = name
            self._outcomes = list(outcomes)
            self.calls = 0

        async def complete(self, body, model: str) -> dict:
            self.calls += 1
            nxt = self._outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        async def stream(self, body, model: str):
            if False:
                yield {}

    # 1. Retryable 503 then 200 -> 1 retry with 0.21s sleep, 0 fallbacks
    groq_ok = ScriptedProvider(
        "groq",
        [
            ProviderError(503, True, "temp outage"),
            {"id": "1", "choices": [{"message": {"content": "ok"}}]},
        ],
    )
    ctx1 = type("Ctx", (), {"provider": "", "model_used": "", "fallbacks": 0, "status": 200, "error": None})()
    res1 = await call_with_fallback(
        ctx1,
        {"messages": [{"role": "user", "content": "hi"}], "stream": False},
        [("groq", "m1"), ("gemini", "m2")],
        breaker=breaker,
        provider_factory=lambda n: groq_ok,
        config=resilience_cfg,
        sleep_fn=fake_sleep,
        jitter_fn=lambda: 0.01,
    )
    assert res1.provider_name == "groq"
    assert groq_ok.calls == 2
    assert sleeps == [pytest.approx(0.21)]
    assert ctx1.fallbacks == 0

    # 2. Retry-After > 2s is capped at 2.0s, then falls back to gemini
    sleeps.clear()
    groq_429 = ScriptedProvider(
        "groq",
        [
            ProviderError(429, True, "rate limit", retry_after=15.0),
            ProviderError(429, True, "still limited", retry_after=1.2),
        ],
    )
    gemini_ok = ScriptedProvider("gemini", [{"id": "2", "choices": [{"message": {"content": "fallback"}}]}])
    ctx2 = type("Ctx", (), {"provider": "", "model_used": "", "fallbacks": 0, "status": 200, "error": None})()
    res2 = await call_with_fallback(
        ctx2,
        {"messages": [{"role": "user", "content": "hi"}], "stream": False},
        [("groq", "m1"), ("gemini", "m2")],
        breaker=breaker,
        provider_factory=lambda n: groq_429 if n == "groq" else gemini_ok,
        config=resilience_cfg,
        sleep_fn=fake_sleep,
        jitter_fn=lambda: 0.0,
    )
    assert res2.provider_name == "gemini"
    assert sleeps == [pytest.approx(2.0)]
    assert ctx2.fallbacks == 1

    # 3. Non-retryable 400 returns immediately without retry or fallback
    sleeps.clear()
    groq_400 = ScriptedProvider("groq", [ProviderError(400, False, "bad input")])
    ctx3 = type("Ctx", (), {"provider": "", "model_used": "", "fallbacks": 0, "status": 200, "error": None})()
    with pytest.raises(GatewayError) as exc_400:
        await call_with_fallback(
            ctx3,
            {"messages": [{"role": "user", "content": "hi"}], "stream": False},
            [("groq", "m1"), ("gemini", "m2")],
            breaker=breaker,
            provider_factory=lambda n: groq_400,
            config=resilience_cfg,
            sleep_fn=fake_sleep,
        )
    assert exc_400.value.status_code == 400
    assert groq_400.calls == 1
    assert sleeps == []
    assert ctx3.fallbacks == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chaos_provider", "expected_fallback"),
    [
        ("groq", "gemini"),
        ("gemini", "groq"),
        ("openrouter", "groq"),
    ],
)
async def test_chaos_header_succeeds_without_tripping_breaker(
    monkeypatch: pytest.MonkeyPatch,
    chaos_provider: str,
    expected_fallback: str,
) -> None:
    """Chaos header forces synthetic 503 on target provider, succeeds via fallback, and spares breaker."""
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or")
    # Order cheapest: groq (gpt-oss-20b $0.375) < openrouter ($0.40) < gemini ($1.20)
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-20b")
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3.5-lightning:free")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite")

    raw_key = "tmt_chaos_test_key"
    redis = InMemoryRedis()
    _setup_gateway(monkeypatch, raw_key, redis)

    with respx.mock(assert_all_called=False) as mock_router:
        groq_route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={"id": "g1", "choices": [{"message": {"role": "assistant", "content": "groq ok"}}]},
            )
        )
        or_route = mock_router.post("https://openrouter.ai/api/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={"id": "o1", "choices": [{"message": {"role": "assistant", "content": "or ok"}}]},
            )
        )
        gemini_route = mock_router.post(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        ).mock(
            return_value=httpx.Response(
                200,
                json={"id": "m1", "choices": [{"message": {"role": "assistant", "content": "gemini ok"}}]},
            )
        )

        # Force exact requested model == chaos_provider's model so even non-primary providers are tested!
        model_for_provider = {
            "groq": "openai/gpt-oss-20b",
            "openrouter": "nvidia/nemotron-3.5-lightning:free",
            "gemini": "gemini-3.5-flash-lite",
        }[chaos_provider]

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for _ in range(6):
                    resp = await client.post(
                        "/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {raw_key}",
                            "X-Tomato-Chaos": f"fail-provider={chaos_provider}",
                        },
                        json={
                            "model": model_for_provider,
                            "messages": [{"role": "user", "content": "ping"}],
                        },
                    )
                    assert resp.status_code == 200
                    assert resp.headers["X-Tomato-Provider"] != chaos_provider
                    assert resp.headers["X-Tomato-Fallbacks"] == "1"

                # Breaker must remain CLOSED after 6 chaos requests (> 5 failure threshold).
                assert await gateway_app.state.breaker.get_state(chaos_provider) == STATE_CLOSED

                if chaos_provider == "groq":
                    assert not groq_route.called
                elif chaos_provider == "openrouter":
                    assert not or_route.called
                else:
                    assert not gemini_route.called


@pytest.mark.asyncio
async def test_all_providers_failing_returns_502_with_attempt_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When every candidate fails, gateway returns 502 code all_providers_failed listing each attempt."""
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-20b")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite")
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3.5-lightning:free")

    raw_key = "tmt_all_fail_key"
    redis = InMemoryRedis()
    _setup_gateway(monkeypatch, raw_key, redis)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {raw_key}",
                    "X-Tomato-Chaos": "fail-provider=groq,gemini,openrouter",
                },
                json={"model": "auto", "messages": [{"role": "user", "content": "ping"}]},
            )

    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["code"] == "all_providers_failed"
    assert "groq" in err["message"]
    assert "gemini" in err["message"]
    assert "openrouter" in err["message"]


@pytest.mark.asyncio
async def test_streaming_fallback_before_first_byte_and_mid_stream_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming falls back cleanly before first byte; mid-stream error sends SSE error + [DONE]."""
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-20b")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite")
    monkeypatch.setattr("gateway.resilience.RESILIENCE_CONFIG", ResilienceConfig(retry_base_delay_seconds=0.0))

    raw_key = "tmt_stream_fallback_key"
    redis = InMemoryRedis()
    _setup_gateway(monkeypatch, raw_key, redis)

    gemini_sse = (
        'data: {"id":"g1","object":"chat.completion.chunk","model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello from Gemini"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    with respx.mock(assert_all_called=False) as mock_router:
        __import__("shared.embeddings", fromlist=["clear_embed_cache"]).clear_embed_cache()
        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            return_value=httpx.Response(500, json={"error": {"message": "skip cache embed in fallback test"}})
        )
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(503, json={"error": {"message": "groq down"}})
        )
        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").mock(
            return_value=httpx.Response(200, content=gemini_sse, headers={"content-type": "text/event-stream"})
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Pre-first-byte failure on groq -> transparently falls back to gemini stream
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert resp.status_code == 200
                assert resp.headers["X-Tomato-Provider"] == "gemini"
                assert resp.headers["X-Tomato-Fallbacks"] == "1"
                lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
                assert lines[-1] == "data: [DONE]"
                assert json.loads(lines[0][6:])["choices"][0]["delta"]["content"] == "Hello from Gemini"


@pytest.mark.asyncio
async def test_streaming_mid_stream_error_emits_error_event_and_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream failure after first byte cannot fall back; emits SSE error event and [DONE]."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-20b")

    raw_key = "tmt_midstream_err_key"
    redis = InMemoryRedis()
    _setup_gateway(monkeypatch, raw_key, redis)

    class MidStreamErrorProvider(Provider):
        name = "groq"

        async def complete(self, body, model):
            raise NotImplementedError

        async def stream(self, body, model):
            yield {
                "id": "chunk_1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Part 1"}, "finish_reason": None}],
            }
            raise ProviderError(504, True, "stream dropped mid-flight", provider="groq")

    monkeypatch.setattr(
        "gateway.chat._make_provider_factory",
        lambda settings, http_client: (lambda name: MidStreamErrorProvider()),
    )

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )

    assert resp.status_code == 200
    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert json.loads(lines[0][6:])["choices"][0]["delta"]["content"] == "Part 1"
    assert json.loads(lines[1][6:])["error"]["code"] == "upstream_error"


def test_parse_chaos_header_respects_enabled_flag() -> None:
    """Chaos header is parsed only when EVAL_HOOKS_ENABLED=true."""
    assert parse_chaos_header("fail-provider=groq,gemini", enabled=True) == {"groq", "gemini"}
    assert parse_chaos_header("fail-provider=groq,gemini", enabled=False) == set()
    assert parse_chaos_header(None, enabled=True) == set()
