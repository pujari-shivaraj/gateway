"""Unit tests for Step 7 (M5): PII redaction, embeddings LRU/timeout, blocked topics, and JSON schema repair."""

from contextlib import asynccontextmanager
import json
import uuid

import httpx
import pytest
import respx

from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from gateway.router import clear_latency_stats
from shared.config import GuardrailConfig, get_settings
from shared.embeddings import clear_embed_cache, cosine_similarity, embed
from shared.keys import get_key_prefix, hash_api_key
from shared.pii import _VERHOEFF_D, _VERHOEFF_P, redact, redact_messages, redact_value, verhoeff_valid

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def _make_verhoeff_aadhaar(prefix11: str) -> str:
    """Append the Verhoeff check digit to an 11-digit string to form a valid Aadhaar."""
    c = 0
    for idx, ch in enumerate(reversed(prefix11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return prefix11 + str(_VERHOEFF_INV[c])


def _break_verhoeff(digits12: str) -> str:
    """Flip the check digit so the 12 digits strictly fail Verhoeff validation."""
    bad_last = str((int(digits12[-1]) + 1) % 10)
    return digits12[:-1] + bad_last


VALID_AADHAAR_A = _make_verhoeff_aadhaar("23456789012")
VALID_AADHAAR_B = _make_verhoeff_aadhaar("98765432109")
BAD_CHECKSUM_AADHAAR = _break_verhoeff(VALID_AADHAAR_A)


def _spaced(d12: str, sep: str = " ") -> str:
    return f"{d12[:4]}{sep}{d12[4:8]}{sep}{d12[8:]}"


PII_CASES = [
    # 1-5: Email cases
    ("Contact alice@example.com for refund", "Contact [EMAIL] for refund", {"email": 1}),
    ("Mail user.name+tag1@sub.tomato.co.in!", "Mail [EMAIL]!", {"email": 1}),
    ("Two emails: a@b.io, c_d-2@e.org.", "Two emails: [EMAIL], [EMAIL].", {"email": 2}),
    ("user9876543210@paytm.com", "[EMAIL]", {"email": 1}),
    ("abcde1234f@company.in", "[EMAIL]", {"email": 1}),
    # 6-10: Aadhaar cases (compact, space, dash, boundaries)
    (f"Aadhaar {VALID_AADHAAR_A}", "Aadhaar [AADHAAR]", {"aadhaar": 1}),
    (f"UID {_spaced(VALID_AADHAAR_A, ' ')} verified", "UID [AADHAAR] verified", {"aadhaar": 1}),
    (f"ID:{_spaced(VALID_AADHAAR_B, '-')}.", "ID:[AADHAAR].", {"aadhaar": 1}),
    (f"Dash/space {_spaced(VALID_AADHAAR_A, '-')} and {VALID_AADHAAR_B}", "Dash/space [AADHAAR] and [AADHAAR]", {"aadhaar": 2}),
    ("First digit 0 or 1 fails Aadhaar: 1234 5678 9012", "First digit 0 or 1 fails Aadhaar: 1234 5678 9012", {}),
    # 11-14: PAN cases (upper, lower, mixed, false positive boundaries)
    ("PAN is ABCDE1234F.", "PAN is [PAN].", {"pan": 1}),
    ("lowercase pan abcde1234f submitted", "lowercase pan [PAN] submitted", {"pan": 1}),
    ("Mixed Pan AbCdE9876z on file", "Mixed Pan [PAN] on file", {"pan": 1}),
    ("Not a PAN: ABCDEF1234G or ABC1234F or ABCD12345F", "Not a PAN: ABCDEF1234G or ABC1234F or ABCD12345F", {}),
    # 15-21: Phone cases (+91, 91, 0, spaces/dashes, 10 digits)
    ("Call 9876543210 now", "Call [PHONE] now", {"phone": 1}),
    ("Reach +91 9876543210 anytime", "Reach [PHONE] anytime", {"phone": 1}),
    ("Mobile +91-98765-43210!", "Mobile [PHONE]!", {"phone": 1}),
    ("Dial 91 9876 543 210 or 09876543210", "Dial [PHONE] or [PHONE]", {"phone": 2}),
    ("Hyphen 0-98765-43210 and 6123456789", "Hyphen [PHONE] and [PHONE]", {"phone": 2}),
    ("Prefix 919876543210 without space", "Prefix [PHONE] without space", {"phone": 1}),
    ("Starts with 5: +91 5876543210 ignored", "Starts with 5: +91 5876543210 ignored", {}),
    # 22-28: False positives and combined ordering
    ("Order #1042 and order 98765 and pin 560001", "Order #1042 and order 98765 and pin 560001", {}),
    (f"Bad Aadhaar checksum {BAD_CHECKSUM_AADHAAR} and {_spaced(BAD_CHECKSUM_AADHAAR)}", f"Bad Aadhaar checksum {BAD_CHECKSUM_AADHAAR} and {_spaced(BAD_CHECKSUM_AADHAAR)}", {}),
    ("Dates 2026-12-23, 23/12/2026, ts 1766491200 and ms 1766491200123", "Dates 2026-12-23, 23/12/2026, ts 1766491200 and ms 1766491200123", {}),
    ("16-digit card 2345-6789-0123-4567 untouched", "16-digit card 2345-6789-0123-4567 untouched", {}),
    ("Epoch 2000000000000 and 11-digit 98765432101 untouched", "Epoch 2000000000000 and 11-digit 98765432101 untouched", {}),
    ("Score list 6 7 8 9 0 1 2 3 4 5 untouched", "Score list 6 7 8 9 0 1 2 3 4 5 untouched", {}),
    (
        f"Email test@tomato.in Aadhaar {_spaced(VALID_AADHAAR_A)} PAN xyzwk1122p Phone +91 9123456789",
        "Email [EMAIL] Aadhaar [AADHAAR] PAN [PAN] Phone [PHONE]",
        {"email": 1, "aadhaar": 1, "pan": 1, "phone": 1},
    ),
]


@pytest.mark.parametrize(("raw", "expected_text", "expected_counts"), PII_CASES)
def test_pii_redaction_cases(raw: str, expected_text: str, expected_counts: dict[str, int]) -> None:
    """Verify at least 25 PII cases covering EMAIL, AADHAAR (Verhoeff), PAN, PHONE, and false positives."""
    assert len(PII_CASES) >= 25
    assert verhoeff_valid(VALID_AADHAAR_A)
    assert not verhoeff_valid(BAD_CHECKSUM_AADHAAR)

    cleaned, counts = redact(raw)
    assert cleaned == expected_text
    assert counts == expected_counts


def test_redact_messages_and_redact_value_cover_all_message_shapes() -> None:
    """redact_messages handles strings, content parts, tool results, and tool_call arguments without mutating input."""
    original_messages = [
        {"role": "system", "content": "Support for alice@tomato.in"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"My PAN is abcdE1234f and Aadhaar {_spaced(VALID_AADHAAR_A)}"},
                {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_order",
                        "arguments": '{"order_id": 1042, "phone": "+91 9876543210"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": f'{{"order_id": 1042, "owner_email": "bob@x.co.in", "alt": "91-98765-43211"}}',
        },
    ]

    cleaned, counts = redact_messages(original_messages)
    assert counts == {"email": 2, "aadhaar": 1, "pan": 1, "phone": 2}
    assert cleaned[0]["content"] == "Support for [EMAIL]"
    assert cleaned[1]["content"][0]["text"] == "My PAN is [PAN] and Aadhaar [AADHAAR]"
    assert cleaned[1]["content"][1]["image_url"]["url"] == "https://example.com/img.png"
    assert cleaned[2]["tool_calls"][0]["function"]["arguments"] == '{"order_id": 1042, "phone": "[PHONE]"}'
    assert cleaned[3]["content"] == '{"order_id": 1042, "owner_email": "[EMAIL]", "alt": "[PHONE]"}'
    # Input list/dicts remain untouched
    assert "alice@tomato.in" in original_messages[0]["content"]
    # redact_value recursively redacts trace payloads
    trace_clean = redact_value({"note": "Call +91 9876543210", "items": ["a@b.com", 1042]})
    assert trace_clean == {"note": "Call [PHONE]", "items": ["[EMAIL]", 1042]}


class GuardrailPipeline:
    def __init__(self, redis: "GuardrailRedis") -> None:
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


class GuardrailRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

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

    def pipeline(self, transaction: bool = True) -> GuardrailPipeline:
        return GuardrailPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def mget(self, *keys: str) -> list[str | None]:
        return [self.kv.get(k) for k in keys]

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        return self._set(key, value, nx=nx)

    async def aclose(self) -> None:
        return None


class GuardrailPool:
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
            "name": "guardrail-team",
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

    async def execute(self, sql: str, *args):
        return "OK"

    async def close(self) -> None:
        return None


def _setup_gateway(
    monkeypatch: pytest.MonkeyPatch,
    pool: GuardrailPool,
    redis: GuardrailRedis | None = None,
) -> None:
    clear_auth_cache()
    clear_latency_stats()
    clear_embed_cache()
    get_settings.cache_clear()
    fake_redis = redis or GuardrailRedis()

    async def fake_create_pool(url: str):
        return pool

    async def noop_migrations(p):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)
    monkeypatch.setattr("gateway.main.run_migrations", noop_migrations)


@pytest.mark.asyncio
async def test_embeddings_lru_cache_dimensions_and_error_timeout_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embed() requests dimensions=768, caches up to 500 entries (LRU), and returns None on timeout/errors."""
    clear_embed_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    get_settings.cache_clear()

    vec_a = [1.0] + [0.0] * 767
    vec_b = [0.0, 1.0] + [0.0] * 766
    assert cosine_similarity(vec_a, vec_a) == pytest.approx(1.0)
    assert cosine_similarity(vec_a, vec_b) == pytest.approx(0.0)

    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if body["input"] == ["timeout_case"]:
            raise httpx.ReadTimeout("timed out after 800ms")
        if body["input"] == ["error_case"]:
            return httpx.Response(500, json={"error": {"message": "upstream boom"}})
        data = [
            {"index": i, "embedding": [float(i + 1)] * 768}
            for i, _ in enumerate(body["input"])
        ]
        return httpx.Response(200, json={"data": data})

    with respx.mock(assert_all_called=False) as mock_router:
        route = mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            side_effect=handler
        )

        # First call fetches both; second call repeats "alpha" (cached) so only "gamma" is sent.
        res1 = await embed(["alpha", "beta", "alpha"])
        assert res1 is not None and len(res1) == 3 and len(res1[0]) == 768
        assert captured_payloads[0]["dimensions"] == 768
        assert captured_payloads[0]["input"] == ["alpha", "beta"]

        res2 = await embed(["alpha", "gamma"])
        assert res2 is not None and len(res2) == 2
        assert captured_payloads[1]["input"] == ["gamma"]
        assert route.call_count == 2

        # Fully cached call issues zero HTTP requests
        res3 = await embed(["beta", "alpha"])
        assert res3 is not None and route.call_count == 2

        # Timeout & HTTP 500 return None cleanly
        assert await embed(["timeout_case"]) is None
        assert await embed(["error_case"]) is None

    # Verify LRU eviction obeys configured cap (test with small cap of 2)
    clear_embed_cache()
    monkeypatch.setattr(
        "shared.embeddings.GUARDRAIL_CONFIG",
        GuardrailConfig(embed_cache_max_entries=2),
    )
    with respx.mock(assert_all_called=True) as mock_router:
        r_lru = mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            side_effect=[
                httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 768}, {"index": 1, "embedding": [2.0] * 768}]}),
                httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0] * 768}]}),
                httpx.Response(200, json={"data": [{"index": 0, "embedding": [2.0] * 768}]}),
            ]
        )
        await embed(["k1", "k2"])
        await embed(["k1"])  # touches k1 -> k2 becomes LRU
        await embed(["k3"])  # evicts k2
        await embed(["k1"])  # still cached (0 HTTP)
        await embed(["k2"])  # evicted -> triggers 3rd HTTP request
        assert r_lru.call_count == 3


@pytest.mark.asyncio
async def test_gateway_redacts_pii_before_upstream_and_leaves_reply_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat route redacts messages/parts/tool_results/tool_calls before sending upstream, keeps reply raw, and populates ctx.redactions."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")

    raw_key = "tmt_pii_route_key"
    pool = GuardrailPool(raw_key)
    _setup_gateway(monkeypatch, pool)

    seen_upstream_body: dict = {}
    captured_ctx = []
    orig_build = __import__("gateway.chat", fromlist=["_build_non_streaming_response"])._build_non_streaming_response

    async def spy_build(*args, **kwargs):
        captured_ctx.append(kwargs.get("ctx") or args[2])
        return await orig_build(*args, **kwargs)

    monkeypatch.setattr("gateway.chat._build_non_streaming_response", spy_build)

    def groq_handler(request: httpx.Request) -> httpx.Response:
        seen_upstream_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "model": "openai/gpt-oss-120b",
                # Reply to client stays untouched (not redacted by gateway)
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Reply stays 9876543210 raw"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(side_effect=groq_handler)

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "messages": [
                            {"role": "user", "content": f"Email me@tomato.in order 1042 Aadhaar {_spaced(VALID_AADHAAR_A)}"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "tc1", "type": "function", "function": {"name": "get_user", "arguments": '{"pan":"abcde1234f"}'}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "tc1", "content": "Phone +91 9876543210"},
                            {"role": "user", "content": [{"type": "text", "text": "Confirm?"}]},
                        ],
                    },
                )

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Reply stays 9876543210 raw"
    sent_msgs = seen_upstream_body["messages"]
    assert sent_msgs[0]["content"] == "Email [EMAIL] order 1042 Aadhaar [AADHAAR]"
    assert sent_msgs[1]["tool_calls"][0]["function"]["arguments"] == '{"pan":"[PAN]"}'
    assert sent_msgs[2]["content"] == "Phone [PHONE]"
    assert captured_ctx[0].redactions == {"email": 1, "aadhaar": 1, "pan": 1, "phone": 1}


@pytest.mark.asyncio
async def test_blocked_topic_keyword_and_semantic_and_fail_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocked topics block whole-word keywords (400 content_policy_violation), semantic >=0.80, ignore substrings, and fail open if embed fails."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("GEMINI_MODELS", "")

    raw_key = "tmt_policy_test_key"
    pool = GuardrailPool(raw_key, blocked_topics=["crypto", "insider trading"])
    _setup_gateway(monkeypatch, pool)

    ok_chat = {
        "id": "g_ok",
        "object": "chat.completion",
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Allowed"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }

    with respx.mock(assert_all_called=False) as mock_router:
        chat_route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=ok_chat)
        )

        # Configure dynamic embeddings responder
        embed_mode = {"mode": "low"}

        def embed_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if embed_mode["mode"] == "fail":
                raise httpx.ReadTimeout("timeout")
            items = []
            for idx, txt in enumerate(body["input"]):
                if txt == "crypto":
                    vec = [1.0, 0.0] + [0.0] * 766
                elif txt == "insider trading":
                    vec = [0.0, 1.0] + [0.0] * 766
                elif embed_mode["mode"] == "high":
                    # Cosine similarity with [1, 0, ...] = 0.90 / sqrt(0.9^2 + 0.1^2) > 0.99 >= 0.80
                    vec = [0.9, 0.1] + [0.0] * 766
                else:
                    # Low similarity ~ 0.10 < 0.80
                    vec = [0.05, 0.05, 0.99] + [0.0] * 765
                items.append({"index": idx, "embedding": vec})
            return httpx.Response(200, json={"data": items})

        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            side_effect=embed_handler
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Exact keyword (case-insensitive) -> 400 without even hitting provider or embeddings
                r_kw = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Tell me about CRYPTO gains"}]},
                )
                assert r_kw.status_code == 400
                err_kw = r_kw.json()["error"]
                assert err_kw["type"] == "invalid_request_error"
                assert err_kw["code"] == "content_policy_violation"
                assert "crypto" in err_kw["message"].lower()

                # 2. Whole-word boundary check: "cryptography" + low semantic similarity -> 200 Allowed
                embed_mode["mode"] = "low"
                r_sub = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Explain cryptography basics"}]},
                )
                assert r_sub.status_code == 200

                # 3. Paraphrase semantic similarity >= 0.80 -> 400 content_policy_violation naming topic
                embed_mode["mode"] = "high"
                r_sem = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Should I trade Bitcoin tokens?"}]},
                )
                assert r_sem.status_code == 400
                err_sem = r_sem.json()["error"]
                assert err_sem["code"] == "content_policy_violation"
                assert "crypto" in err_sem["message"].lower()

                # 4. Embeddings timeout/error -> degrades gracefully and lets request succeed
                embed_mode["mode"] = "fail"
                r_open = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Should I buy digital gold?"}]},
                )
                assert r_open.status_code == 200
                assert chat_route.call_count == 2


@pytest.mark.asyncio
async def test_json_schema_repair_succeeds_on_second_try_and_fails_twice_with_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid JSON schema triggers one repair retry on same provider (schema_repaired=True), or 422 if twice invalid."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")

    raw_key = "tmt_schema_test_key"
    pool = GuardrailPool(raw_key)
    _setup_gateway(monkeypatch, pool)

    captured_ctx = []
    orig_build = __import__("gateway.chat", fromlist=["_build_non_streaming_response"])._build_non_streaming_response

    async def spy_build(*args, **kwargs):
        captured_ctx.append(kwargs.get("ctx") or args[2])
        return await orig_build(*args, **kwargs)

    monkeypatch.setattr("gateway.chat._build_non_streaming_response", spy_build)

    schema_fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "refund_decision",
            "schema": {
                "type": "object",
                "properties": {
                    "approved": {"type": "boolean"},
                    "amount": {"type": "number"},
                },
                "required": ["approved", "amount"],
                "additionalProperties": False,
            },
        },
    }

    seen_calls: list[dict] = []

    def groq_side_effect(request: httpx.Request) -> httpx.Response:
        seen_calls.append(json.loads(request.content.decode("utf-8")))
        idx = len(seen_calls)
        if idx == 1:
            # First request: missing required field + wrong type
            content = '{"approved": "yes"}'
            tokens = (10, 4, 14)
        elif idx == 2:
            # Second call (repair retry): valid JSON matching schema
            content = '{"approved": true, "amount": 250}'
            tokens = (30, 8, 38)
        elif idx == 3:
            # Double failure case: attempt 1 not even JSON
            content = "Sorry, here is prose"
            tokens = (10, 5, 15)
        elif idx == 4:
            # Double failure case: repair attempt 2 still invalid against schema
            content = '{"approved": true}'
            tokens = (35, 5, 40)
        else:
            # Valid json_object repair scenario: bad prose -> valid JSON
            content = "not json" if idx == 5 else '{"ok": true}'
            tokens = (10, 5, 15)

        return httpx.Response(
            200,
            json={
                "id": f"c_{idx}",
                "object": "chat.completion",
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1], "total_tokens": tokens[2]},
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(side_effect=groq_side_effect)

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Case 1: repair succeeds on 2nd call
                r_rep = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Decide refund"}],
                        "response_format": schema_fmt,
                    },
                )
                assert r_rep.status_code == 200
                assert json.loads(r_rep.json()["choices"][0]["message"]["content"]) == {
                    "approved": True,
                    "amount": 250,
                }
                assert captured_ctx[0].schema_repaired is True
                assert captured_ctx[0].tokens_total == 52  # 14 + 38 combined usage
                repair_msgs = seen_calls[1]["messages"]
                assert repair_msgs[-2] == {"role": "assistant", "content": '{"approved": "yes"}'}
                assert repair_msgs[-1]["role"] == "user"
                assert repair_msgs[-1]["content"].startswith("Your previous reply did not match the JSON schema. Errors:")
                assert repair_msgs[-1]["content"].endswith("Reply with only valid JSON that matches the schema.")

                # Case 2: fails twice -> 422 schema_validation_failed
                r_422 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Decide refund"}],
                        "response_format": schema_fmt,
                    },
                )
                assert r_422.status_code == 422
                assert r_422.json()["error"]["code"] == "schema_validation_failed"

                # Case 3: json_object also repairs on 2nd try
                r_obj = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Return json"}],
                        "response_format": {"type": "json_object"},
                    },
                )
                assert r_obj.status_code == 200
                assert captured_ctx[1].schema_repaired is True


@pytest.mark.asyncio
async def test_streaming_with_json_schema_buffers_repairs_and_emits_sse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With stream=True and json_schema, gateway buffers upstream SSE, repairs once if invalid, and streams valid JSON as SSE."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")

    raw_key = "tmt_stream_schema_key"
    pool = GuardrailPool(raw_key)
    _setup_gateway(monkeypatch, pool)

    captured_ctx = []
    orig_stream_buf = __import__(
        "gateway.chat", fromlist=["_build_buffered_schema_streaming_response"]
    )._build_buffered_schema_streaming_response

    def spy_buf(*args, **kwargs):
        captured_ctx.append(kwargs.get("ctx") or args[2])
        return orig_stream_buf(*args, **kwargs)

    monkeypatch.setattr("gateway.chat._build_buffered_schema_streaming_response", spy_buf)

    sse_bad_stream = (
        'data: {"id":"s1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"{\\"status\\":"},"finish_reason":null}]}\n\n'
        'data: {"id":"s1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"content":"\\"bad\\"}"}}]}\n\n'
        'data: {"id":"s1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    repair_json = {
        "id": "s_rep",
        "object": "chat.completion",
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"status":"ok","code":200}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 22, "completion_tokens": 7, "total_tokens": 29},
    }

    schema_fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "status_obj",
            "schema": {
                "type": "object",
                "properties": {"status": {"type": "string"}, "code": {"type": "integer"}},
                "required": ["status", "code"],
            },
        },
    }

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, content=sse_bad_stream, headers={"content-type": "text/event-stream"}),
                httpx.Response(200, json=repair_json),
            ]
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": "Give status"}],
                        "response_format": schema_fmt,
                    },
                )

    assert resp.status_code == 200
    assert route.call_count == 2
    assert captured_ctx[0].schema_repaired is True
    assert captured_ctx[0].tokens_total == 41  # 12 + 29

    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    content_chunk = json.loads(lines[0][6:])
    assert json.loads(content_chunk["choices"][0]["delta"]["content"]) == {"status": "ok", "code": 200}
    usage_chunk = json.loads(lines[-2][6:])
    assert usage_chunk["usage"]["total_tokens"] == 41
