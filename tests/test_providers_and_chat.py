"""Unit tests for Step 4 using respx and MockProvider (no real LLM API calls): catalog, SSE, tools, errors, usage."""

from contextlib import asynccontextmanager
import json
import uuid

import httpx
import pytest
import respx

from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from gateway.providers.base import ProviderError, is_retryable_status
from gateway.providers.mock import MockProvider
from gateway.providers.openai_compat import OpenAICompatProvider, create_shared_http_client
from shared.catalog import build_catalog, find_catalog_entry
from shared.config import RESILIENCE_CONFIG, ResilienceConfig, Settings, get_settings
from shared.keys import get_key_prefix, hash_api_key
from shared.pricing import compute_cost_inr


class InMemoryTx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class StubConn:
    def transaction(self) -> InMemoryTx:
        return InMemoryTx()


class StubPool:
    def __init__(self, raw_key: str) -> None:
        self.key_hash = hash_api_key(raw_key)
        self.team_id = uuid.uuid4()
        self.key_id = uuid.uuid4()
        self.key_prefix = get_key_prefix(raw_key)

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
            "name": "step4-team",
            "policy": "cheapest",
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


class StubPipeline:
    def __init__(self, redis: "StubRedis") -> None:
        self._redis = redis
        self._ops: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def set(self, key: str, value: str, ex: int | None = None, nx: bool = False):
        self._ops.append(lambda: True)
        return self

    def delete(self, *keys: str):
        self._ops.append(lambda: len(keys))
        return self

    def zremrangebyscore(self, key: str, min_score, max_score):
        self._ops.append(lambda: 0)
        return self

    def zadd(self, key: str, mapping: dict[str, float]):
        zset = self._redis.zsets.setdefault(key, {})
        self._ops.append(lambda: zset.update(mapping) or len(mapping))
        return self

    def zcard(self, key: str):
        self._ops.append(lambda: len(self._redis.zsets.get(key, {})))
        return self

    def expire(self, key: str, seconds: int):
        self._ops.append(lambda: True)
        return self

    def hset(self, key: str, mapping: dict[str, str]):
        self._ops.append(lambda: len(mapping))
        return self

    def hgetall(self, key: str):
        self._ops.append(lambda: {})
        return self

    def incr(self, key: str):
        def _op():
            val = int(self._redis.store.get(key, 0)) + 1
            self._redis.store[key] = str(val)
            return val

        self._ops.append(_op)
        return self

    def incrby(self, key: str, amount: int):
        def _op():
            val = int(self._redis.store.get(key, 0)) + amount
            self._redis.store[key] = str(val)
            return val

        self._ops.append(_op)
        return self

    def incrbyfloat(self, key: str, amount: float):
        def _op():
            val = float(self._redis.store.get(key, 0.0)) + amount
            self._redis.store[key] = str(val)
            return val

        self._ops.append(_op)
        return self

    async def execute(self) -> list:
        return [op() for op in self._ops]


class StubRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.zsets: dict[str, dict[str, float]] = {}

    def pipeline(self, transaction: bool = True) -> StubPipeline:
        return StubPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def mget(self, *keys: str) -> list[str | None]:
        return [self.store.get(k) for k in keys]

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        self.store[key] = value
        return True

    async def aclose(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _reset_caches():
    clear_auth_cache()
    get_settings.cache_clear()
    yield
    clear_auth_cache()
    get_settings.cache_clear()


def _setup_gateway(monkeypatch: pytest.MonkeyPatch, raw_key: str) -> None:
    pool = StubPool(raw_key)
    redis_client = StubRedis()

    async def fake_create_db_pool(url: str):
        return pool

    async def fake_migrations(target_pool):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis_client)
    monkeypatch.setattr("gateway.main.run_migrations", fake_migrations)


def test_catalog_and_pricing_inr_conversion() -> None:
    """Catalog parses provider model lists and computes meaningful INR costs including free models."""
    settings = Settings(
        _env_file=None,
        GROQ_MODELS="openai/gpt-oss-120b,openai/gpt-oss-20b",
        GEMINI_MODELS="gemini-3.8-flash",
        OPENROUTER_MODELS="google/gemma-4-31b-it:free",
        USD_INR_RATE=85.0,
    )
    catalog = build_catalog(settings)
    assert len(catalog) == 4

    groq_entry = find_catalog_entry(catalog, "openai/gpt-oss-120b")
    assert groq_entry is not None
    assert groq_entry.provider == "groq"
    assert groq_entry.usd_in_per_1m == 0.15
    assert groq_entry.quality_rank == 2

    free_entry = find_catalog_entry(catalog, "google/gemma-4-31b-it:free")
    assert free_entry is not None
    assert free_entry.usd_in_per_1m > 0
    cost_inr = compute_cost_inr("google/gemma-4-31b-it:free", 1_000_000, 1_000_000, 85.0)
    assert cost_inr == pytest.approx((free_entry.usd_in_per_1m + free_entry.usd_out_per_1m) * 85.0)


@pytest.mark.parametrize(
    ("status", "expected_retryable"),
    [(429, True), (500, True), (502, True), (503, True), (400, False), (401, False), (404, False), (422, False)],
)
def test_retryable_status_rules(status: int, expected_retryable: bool) -> None:
    """429 and 5xx are retryable; other 4xx statuses are not."""
    assert is_retryable_status(status) is expected_retryable


@pytest.mark.asyncio
async def test_openai_compat_error_mapping_and_field_stripping() -> None:
    """OpenAICompatProvider strips rejected provider fields and maps HTTP/network errors to ProviderError."""
    async with create_shared_http_client() as client:
        with respx.mock(assert_all_called=True) as mock_router:
            groq_route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
                return_value=httpx.Response(
                    429,
                    headers={"Retry-After": "1.5"},
                    json={"error": {"message": "rate limit hit"}},
                )
            )
            gemini_route = mock_router.post(
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            ).mock(
                return_value=httpx.Response(400, json={"error": {"message": "bad schema"}})
            )
            openrouter_route = mock_router.post("https://openrouter.ai/api/v1/chat/completions").mock(
                side_effect=httpx.ReadTimeout("stream chunk timeout")
            )

            groq = OpenAICompatProvider("groq", "test-groq", client)
            with pytest.raises(ProviderError) as exc_429:
                await groq.complete(
                    {
                        "model": "openai/gpt-oss-20b",
                        "messages": [{"role": "user", "name": "alice", "content": "hi"}],
                        "logprobs": True,
                        "stream_options": {"include_usage": True},
                        "prompt": {"name": "ignored"},
                    },
                    "openai/gpt-oss-20b",
                )
            assert exc_429.value.status == 429
            assert exc_429.value.retryable is True
            assert exc_429.value.retry_after == 1.5
            sent_groq = json.loads(groq_route.calls[0].request.content)
            assert "logprobs" not in sent_groq
            assert "stream_options" not in sent_groq
            assert "prompt" not in sent_groq
            assert "name" not in sent_groq["messages"][0]

            gemini = OpenAICompatProvider("gemini", "test-gemini", client)
            with pytest.raises(ProviderError) as exc_400:
                await gemini.complete(
                    {
                        "model": "gemini-3.8-flash",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": "{}"},
                                    }
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_1", "content": "29C"},
                        ],
                        "seed": 42,
                        "parallel_tool_calls": False,
                    },
                    "gemini-3.8-flash",
                )
            assert exc_400.value.status == 400
            assert exc_400.value.retryable is False
            sent_gemini = json.loads(gemini_route.calls[0].request.content)
            assert "seed" not in sent_gemini
            assert "parallel_tool_calls" not in sent_gemini
            assert (
                sent_gemini["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"]
                == "skip_thought_signature_validator"
            )

            openrouter = OpenAICompatProvider("openrouter", "test-or", client)
            with pytest.raises(ProviderError) as exc_timeout:
                await openrouter.complete({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "m")
            assert exc_timeout.value.status == 504
            assert exc_timeout.value.retryable is True
            assert openrouter_route.called


@pytest.mark.asyncio
async def test_mock_provider_text_streaming_and_tool_loop() -> None:
    """MockProvider streams word-by-word text and triggers a first-tool call on user messages."""
    mock = MockProvider(delay_ms=0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]

    turn1 = await mock.complete(
        {"messages": [{"role": "user", "content": "Weather?"}], "tools": tools},
        "mock-model",
    )
    assert turn1["choices"][0]["finish_reason"] == "tool_calls"
    assert turn1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert turn1["usage"]["total_tokens"] > 0

    turn2 = await mock.complete(
        {
            "messages": [
                {"role": "user", "content": "Weather?"},
                turn1["choices"][0]["message"],
                {"role": "tool", "tool_call_id": "call_mock_1", "content": "28C"},
            ],
            "tools": tools,
        },
        "mock-model",
    )
    assert turn2["choices"][0]["finish_reason"] == "stop"
    assert "28C" in turn2["choices"][0]["message"]["content"]

    stream_chunks = [chunk async for chunk in mock.stream({"messages": [{"role": "user", "content": "Hi"}]}, "m")]
    word_parts = [c["choices"][0]["delta"]["content"] for c in stream_chunks if c["choices"] and "content" in c["choices"][0]["delta"]]
    assert len(word_parts) >= 3
    assert stream_chunks[-1]["usage"]["total_tokens"] > 0


@pytest.mark.asyncio
async def test_gateway_sse_relay_stable_id_usage_filtering_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming relays SSE immediately with stable id, requested model, tool_calls, and filtered usage."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.8-flash")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    raw_key = "tmt_step4_stream_key"
    _setup_gateway(monkeypatch, raw_key)

    sse_body = (
        ": OPENROUTER PROCESSING\n\n"
        'data: {"id":"up_1","object":"chat.completion.chunk","model":"gemini-3.8-flash","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}\n\n'
        'data: {"id":"up_2","object":"chat.completion.chunk","model":"gemini-3.8-flash","choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{\\"city\\":\\"Mumbai\\"}"}}]},"finish_reason":null}]}\n\n'
        'data: {"id":"up_3","object":"chat.completion.chunk","model":"gemini-3.8-flash","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        'data: {"id":"up_4","object":"chat.completion.chunk","model":"gemini-3.8-flash","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    with respx.mock(assert_all_called=True) as mock_router:
        __import__("shared.embeddings", fromlist=["clear_embed_cache"]).clear_embed_cache()
        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            return_value=httpx.Response(500, json={"error": {"message": "skip cache embed in stream test"}})
        )
        gemini_route = mock_router.post(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        ).mock(return_value=httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"}))

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Client did NOT request include_usage -> usage chunk must NOT be forwarded
                resp1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "gemini-3.8-flash",
                        "messages": [{"role": "user", "content": "Weather?"}],
                        "stream": True,
                    },
                )
                assert resp1.status_code == 200
                assert resp1.headers["X-Tomato-Provider"] == "gemini"
                assert resp1.headers["X-Tomato-Model"] == "gemini-3.8-flash"
                assert resp1.headers["X-Tomato-Request-Id"].startswith("req_")

                sent_upstream = json.loads(gemini_route.calls[0].request.content)
                assert sent_upstream["stream_options"] == {"include_usage": True}

                lines1 = [ln for ln in resp1.text.splitlines() if ln.startswith("data: ")]
                assert lines1[-1] == "data: [DONE]"
                parsed1 = [json.loads(ln[6:]) for ln in lines1[:-1]]
                assert len(parsed1) == 3  # usage-only chunk was filtered out
                assert len({c["id"] for c in parsed1}) == 1
                assert all(c["model"] == "gemini-3.8-flash" for c in parsed1)
                assert parsed1[0]["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
                assert parsed1[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"city":"Mumbai"}'

                # 2. Client DID request include_usage -> usage chunk IS forwarded
                resp2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "gemini-3.8-flash",
                        "messages": [{"role": "user", "content": "Weather?"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                lines2 = [ln for ln in resp2.text.splitlines() if ln.startswith("data: ")]
                parsed2 = [json.loads(ln[6:]) for ln in lines2[:-1]]
                assert len(parsed2) == 4
                assert parsed2[-1]["usage"]["total_tokens"] == 20


@pytest.mark.asyncio
async def test_gateway_non_stream_routing_tool_calls_and_usage_estimation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown model routes to first real provider; missing usage triggers chars/4 estimation."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")

    raw_key = "tmt_step4_nonstream_key"
    _setup_gateway(monkeypatch, raw_key)

    upstream_reply = {
        "id": "groq_resp_1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "openai/gpt-oss-120b",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_weather_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Delhi"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        # No "usage" returned by upstream -> gateway must estimate chars / 4
    }

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=upstream_reply)
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Weather in Delhi?"}]},
                )

    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "groq"
    assert resp.headers["X-Tomato-Model"] == "openai/gpt-oss-120b"
    data = resp.json()
    assert data["model"] == "auto"
    assert data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert data["usage"]["prompt_tokens"] >= 1
    assert data["usage"]["completion_tokens"] >= 1
    assert data["usage"]["total_tokens"] == data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]


@pytest.mark.asyncio
async def test_gateway_stream_usage_estimation_when_upstream_omits_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When upstream stream omits usage, RequestContext estimates chars/4 and sets usage_estimated=True."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")

    raw_key = "tmt_step4_est_stream_key"
    _setup_gateway(monkeypatch, raw_key)

    sse_no_usage = (
        'data: {"id":"1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello world from Groq!"},"finish_reason":null}]}\n\n'
        'data: {"id":"1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, content=sse_no_usage, headers={"content-type": "text/event-stream"})
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Say hello to Tomato"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )

    assert resp.status_code == 200
    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    last_data = json.loads(lines[-2][6:])
    assert last_data["usage"]["prompt_tokens"] >= 1
    assert last_data["usage"]["completion_tokens"] == len("Hello world from Groq!") // 4


@pytest.mark.asyncio
async def test_gateway_stream_pre_first_byte_error_and_ctx_usage_estimated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted stream retries return 502 all_providers_failed; stream without usage sets usage_estimated."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setattr("gateway.resilience.RESILIENCE_CONFIG", ResilienceConfig(retry_base_delay_seconds=0.0))

    raw_key = "tmt_step4_err_ctx_key"
    _setup_gateway(monkeypatch, raw_key)

    captured_ctxs = []
    orig_build_streaming = __import__(
        "gateway.chat", fromlist=["_build_streaming_response"]
    )._build_streaming_response

    def spy_build_streaming(*args, **kwargs):
        captured_ctxs.append(kwargs.get("ctx") or args[6])
        return orig_build_streaming(*args, **kwargs)

    monkeypatch.setattr("gateway.chat._build_streaming_response", spy_build_streaming)

    sse_no_usage = (
        'data: {"id":"1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"Done"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(429, json={"error": {"message": "too many requests"}}),
                httpx.Response(429, json={"error": {"message": "too many requests"}}),
                httpx.Response(200, content=sse_no_usage, headers={"content-type": "text/event-stream"}),
            ]
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_err = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert r_err.status_code == 502
                assert r_err.json()["error"]["code"] == "all_providers_failed"

                r_ok = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert r_ok.status_code == 200
                assert route.call_count == 3

    assert captured_ctxs[-1].usage_estimated is True
    assert captured_ctxs[-1].ttft_ms is not None and captured_ctxs[-1].ttft_ms >= 0
    assert captured_ctxs[-1].cost_inr > 0
