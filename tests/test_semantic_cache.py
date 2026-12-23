"""Unit tests for Step 9 (M4): per-team pgvector semantic cache, entity guard, SSE replay, and team patch API."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
import uuid

import httpx
import pytest
import respx

from control.main import app as control_app
from gateway.auth import clear_auth_cache
from gateway.cache import compute_exact_hash, extract_entities, is_cache_eligible
from gateway.main import app as gateway_app
from gateway.router import clear_latency_stats
from gateway.traces import reset_traces_dropped
from shared.config import get_settings
from shared.embeddings import clear_embed_cache, cosine_similarity
from shared.keys import hash_api_key
from shared.models import Team


class CachePipeline:
    """In-memory Redis pipeline stub tracking deletes, increments, and expiries."""

    def __init__(self, redis: "CacheRedis") -> None:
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
        self._ops.append(lambda: self._redis._delete(*keys))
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


class CacheRedis:
    """In-memory Redis stub tracking key hashes, spend counters, and trace stream emissions."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.deleted_keys: list[str] = []
        self.xadd_events: list[dict] = []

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

    def _delete(self, *keys: str) -> int:
        count = 0
        for key in keys:
            self.deleted_keys.append(key)
            if self.kv.pop(key, None) is not None:
                count += 1
        return count

    def pipeline(self, transaction: bool = True) -> CachePipeline:
        return CachePipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def mget(self, *keys: str) -> list[str | None]:
        return [self.kv.get(k) for k in keys]

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        return self._set(key, value, nx=nx)

    async def xadd(self, name: str, fields: dict, **kwargs):
        if "payload" in fields:
            self.xadd_events.append(json.loads(fields["payload"]))
        return "1-0"

    async def aclose(self) -> None:
        return None


def _parse_pgvector_str(vec_str: str) -> list[float]:
    inner = vec_str.strip().lstrip("[").rstrip("]")
    return [float(x) for x in inner.split(",") if x]


class InMemoryPgvectorPool:
    """Postgres + pgvector stub supporting teams, api_keys, and cache_entries SQL operations."""

    def __init__(self, *, clock=None) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.teams: dict[uuid.UUID, dict] = {}
        self.keys_by_hash: dict[str, dict] = {}
        self.cache_entries: list[dict] = []

    def add_team(
        self,
        raw_key: str,
        *,
        name: str = "team",
        cache_threshold: float = 0.95,
        cache_ttl_s: int = 3600,
    ) -> uuid.UUID:
        team_id = uuid.uuid4()
        key_id = uuid.uuid4()
        key_hash = hash_api_key(raw_key)
        self.teams[team_id] = {
            "id": team_id,
            "name": name,
            "policy": "cheapest",
            "rpm": 100,
            "budget_inr": 1000.0,
            "budget_tokens": 2_000_000,
            "blocked_topics": [],
            "cache_threshold": cache_threshold,
            "cache_ttl_s": cache_ttl_s,
            "created_at": self._clock(),
        }
        self.keys_by_hash[key_hash] = {
            "key_id": key_id,
            "team_id": team_id,
            "key_hash": key_hash,
            "revoked": False,
        }
        return team_id

    @asynccontextmanager
    async def acquire(self):
        class _Conn:
            async def fetchval(self, *args):
                return 1

        yield _Conn()

    async def fetchval(self, sql: str, *args):
        return 1

    async def fetch(self, sql: str, *args):
        if "FROM api_keys WHERE team_id = $1" in sql:
            team_id = args[0]
            return [
                {"key_hash": kh}
                for kh, row in self.keys_by_hash.items()
                if row["team_id"] == team_id and not row["revoked"]
            ]
        return []

    async def fetchrow(self, sql: str, *args):
        if "FROM api_keys k" in sql:
            key_hash = args[0]
            krow = self.keys_by_hash.get(key_hash)
            if krow is None:
                return None
            trow = self.teams[krow["team_id"]]
            return {**trow, "key_id": krow["key_id"], "revoked": krow["revoked"]}

        if "FROM cache_entries" in sql:
            team_id, exact_hash, vec_str = args
            query_vec = _parse_pgvector_str(vec_str)
            now = self._clock()
            candidates = []
            for entry in self.cache_entries:
                if (
                    entry["team_id"] == team_id
                    and entry["exact_hash"] == exact_hash
                    and entry["expires_at"] > now
                ):
                    sim = cosine_similarity(entry["embedding"], query_vec)
                    candidates.append((sim, entry["created_at"], entry))
            if not candidates:
                return None
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            best_sim, _, best = candidates[0]
            return {
                "id": best["id"],
                "entities": best["entities"],
                "response": best["response"],
                "similarity": best_sim,
            }

        if "UPDATE teams" in sql:
            team_id = args[-1]
            trow = self.teams.get(team_id)
            if trow is None:
                return None
            set_part = sql.split("SET", 1)[1].split("WHERE", 1)[0]
            idx = 0
            if "cache_threshold" in set_part:
                trow["cache_threshold"] = float(args[idx])
                idx += 1
            if "cache_ttl_s" in set_part:
                trow["cache_ttl_s"] = int(args[idx])
                idx += 1
            return dict(trow)

        return None

    async def execute(self, sql: str, *args):
        if "INSERT INTO cache_entries" in sql:
            team_id, exact_hash, vec_str, entities, payload_json, expires_at = args
            self.cache_entries.append(
                {
                    "id": uuid.uuid4(),
                    "team_id": team_id,
                    "exact_hash": exact_hash,
                    "embedding": _parse_pgvector_str(vec_str),
                    "entities": list(entities),
                    "response": payload_json,
                    "created_at": self._clock(),
                    "expires_at": expires_at,
                    "hits": 0,
                }
            )
        elif "UPDATE cache_entries" in sql:
            entry_id = args[0]
            for entry in self.cache_entries:
                if entry["id"] == entry_id:
                    entry["hits"] += 1
                    break

    async def close(self) -> None:
        return None


def _setup_gateway_and_control(
    monkeypatch: pytest.MonkeyPatch,
    pool: InMemoryPgvectorPool,
    redis: CacheRedis,
) -> None:
    clear_auth_cache()
    clear_latency_stats()
    clear_embed_cache()
    reset_traces_dropped()
    get_settings.cache_clear()

    async def fake_pool(url: str):
        return pool

    async def noop_migrations(p):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis)
    monkeypatch.setattr("gateway.main.run_migrations", noop_migrations)


def test_entity_extraction_and_eligibility_and_exact_hash_rules() -> None:
    """Verify entity extraction, strict eligibility gates, and exact_hash sensitivity."""
    assert extract_entities("Refund for order 1042 and ORD-99") == ["1042", "ord-99"]
    assert extract_entities("Refund for order 1043") == ["1043"]
    assert extract_entities("Simple question with no numbers") == []

    team = Team(id=uuid.uuid4(), name="t1", cache_threshold=0.95, cache_ttl_s=3600)
    base = {"model": "auto", "messages": [{"role": "user", "content": "Hello"}]}

    assert is_cache_eligible(base, team) is True
    assert is_cache_eligible({**base, "temperature": 0.3}, team) is True
    assert is_cache_eligible({**base, "temperature": 0.31}, team) is False
    assert is_cache_eligible({**base, "n": 2}, team) is False
    assert is_cache_eligible({**base, "tools": [{"type": "function"}]}, team) is False
    assert is_cache_eligible({**base, "messages": [{"role": "tool", "content": "ok"}]}, team) is False
    assert is_cache_eligible(base, team, cache_header="off") is False

    # exact_hash ignores last user message text, but reflects model & earlier context & temp
    p1 = {
        "model": "auto",
        "temperature": 0.1,
        "messages": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Question A"}],
    }
    p2 = {
        "model": "auto",
        "temperature": 0.1,
        "messages": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Question B"}],
    }
    p3 = {**p1, "temperature": 0.2}
    assert compute_exact_hash(p1) == compute_exact_hash(p2)
    assert compute_exact_hash(p1) != compute_exact_hash(p3)
    assert compute_exact_hash(p1, prompt_name="refund", prompt_version=1) != compute_exact_hash(
        p1, prompt_name="refund", prompt_version=2
    )


@pytest.mark.asyncio
async def test_semantic_cache_hit_isolation_entities_expiry_eligibility_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test near-duplicate hit, team isolation, order-number entity guard, TTL expiry, tools/header opt-out, threshold, and 20-char SSE replay."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("USD_INR_RATE", "85.0")

    current_time = [datetime.now(timezone.utc)]
    pool = InMemoryPgvectorPool(clock=lambda: current_time[0])
    key_a = "tmt_cache_team_a"
    key_b = "tmt_cache_team_b"
    team_a_id = pool.add_team(key_a, name="team-a", cache_threshold=0.95, cache_ttl_s=3600)
    pool.add_team(key_b, name="team-b", cache_threshold=0.95, cache_ttl_s=3600)
    redis = CacheRedis()
    _setup_gateway_and_control(monkeypatch, pool, redis)

    # Deterministic embeddings mapping phrases to controlled cosine similarities.
    def fake_vec(text: str) -> list[float]:
        low = text.lower()
        if "timeout_embed" in low:
            return []
        if "refund window" in low and "delayed food" in low:
            return [1.0, 0.0, 0.0] + [0.0] * 765
        if "how long" in low and "delayed food" in low:
            # cos([1, 0], [0.99, 0.14]) ~ 0.990 >= 0.95 -> near-duplicate HIT
            return [0.99, 0.14, 0.0] + [0.0] * 765
        if "food delay policy" in low:
            # cos([1, 0], [0.90, 0.435]) ~ 0.900 (< 0.95, >= 0.85) -> tests threshold!
            return [0.90, 0.435, 0.0] + [0.0] * 765
        if "refund order" in low:
            # Identical embedding regardless of 1042 vs 1043 so entity guard decides!
            return [0.0, 0.0, 1.0] + [0.0] * 765
        return [0.0, 1.0, 0.0] + [0.0] * 765

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = []
        for idx, txt in enumerate(body["input"]):
            vec = fake_vec(txt)
            if not vec:
                raise httpx.ReadTimeout("embed timeout")
            items.append({"index": idx, "embedding": vec})
        return httpx.Response(200, json={"data": items})

    def groq_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            # Stream miss with non-stop finish_reason ("length") must NOT be stored, while normal uses JSON
            chunk = 'data: {"id":"sg1","object":"chat.completion.chunk","model":"openai/gpt-oss-120b","choices":[{"index":0,"delta":{"role":"assistant","content":"Truncated"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=chunk.encode("utf-8"), headers={"content-type": "text/event-stream"})
        user_msg = body["messages"][-1]["content"]
        reply_text = f"Answer for: {user_msg} -- cached reply payload spanning over forty characters."
        return httpx.Response(
            200,
            json={
                "id": f"upstream-{uuid.uuid4().hex[:6]}",
                "object": "chat.completion",
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
            },
        )

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.post("https://generativelanguage.googleapis.com/v1beta/openai/embeddings").mock(
            side_effect=embed_handler
        )
        groq_route = mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(
            side_effect=groq_handler
        )

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Team A initial call -> miss (stores entry #1)
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "What is the refund window for delayed food?"}]},
                )
                assert r1.status_code == 200
                assert r1.headers["X-Tomato-Cache"] == "miss"
                assert groq_route.call_count == 1
                spend_after_miss = float(next(v for k, v in redis.kv.items() if k.startswith(f"spend_inr:{team_a_id}:")))
                assert spend_after_miss > 0

                # 2. Near-duplicate in SAME team -> HIT, fresh id, zero cost, no budget increment, hit counter = 1
                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "How long do I have for delayed food?"}]},
                )
                assert r2.status_code == 200
                assert r2.headers["X-Tomato-Cache"] == "hit"
                assert r2.headers["X-Tomato-Provider"] == "cache"
                assert r2.headers["X-Tomato-Cost-INR"] == "0.000000"
                assert r2.json()["id"] != r1.json()["id"]
                assert r2.json()["choices"][0]["message"]["content"] == r1.json()["choices"][0]["message"]["content"]
                assert groq_route.call_count == 1
                assert pool.cache_entries[0]["hits"] == 1
                spend_after_hit = float(next(v for k, v in redis.kv.items() if k.startswith(f"spend_inr:{team_a_id}:")))
                assert spend_after_hit == pytest.approx(spend_after_miss)

                # 3. Streaming cache HIT -> replayed in ~20-character SSE chunks ending with [DONE]
                r_sse_hit = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={
                        "model": "auto",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": "How long do I have for delayed food?"}],
                    },
                )
                assert r_sse_hit.status_code == 200
                assert r_sse_hit.headers["X-Tomato-Cache"] == "hit"
                data_lines = [ln for ln in r_sse_hit.text.splitlines() if ln.startswith("data: ")]
                assert data_lines[-1] == "data: [DONE]"
                content_deltas = [
                    json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
                    for ln in data_lines[:-2]
                    if json.loads(ln[6:]).get("choices")
                ]
                assert len(content_deltas) >= 2
                assert all(len(part) <= 20 for part in content_deltas)
                assert "".join(content_deltas) == r1.json()["choices"][0]["message"]["content"]
                assert groq_route.call_count == 1

                # 4. Same question from Team B -> MISS (isolated per team)
                r_team_b = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_b}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "What is the refund window for delayed food?"}]},
                )
                assert r_team_b.status_code == 200
                assert r_team_b.headers["X-Tomato-Cache"] == "miss"
                assert groq_route.call_count == 2

                # 5. Entity guard: "refund order 1042" vs "refund order 1043" with identical embedding -> MISS
                r_1042 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Refund order 1042"}]},
                )
                assert r_1042.status_code == 200 and r_1042.headers["X-Tomato-Cache"] == "miss"
                r_1043 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Refund order 1043"}]},
                )
                assert r_1043.status_code == 200 and r_1043.headers["X-Tomato-Cache"] == "miss"
                assert "1043" in r_1043.json()["choices"][0]["message"]["content"]

                # 6. Threshold check: cos=0.90 < team threshold 0.95 -> MISS
                r_low_sim = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "food delay policy"}]},
                )
                assert r_low_sim.status_code == 200 and r_low_sim.headers["X-Tomato-Cache"] == "miss"

                # 7. Lower threshold to 0.85 via control PATCH /api/teams/{id}, clear 30s auth memory, now cos=0.90 -> HIT!
                async with control_app.router.lifespan_context(control_app):
                    ctrl_transport = httpx.ASGITransport(app=control_app)
                    async with httpx.AsyncClient(transport=ctrl_transport, base_url="http://control") as cclient:
                        # Unauth -> 401
                        assert (
                            await cclient.patch(f"/api/teams/{team_a_id}", json={"cache_threshold": 0.85})
                        ).status_code == 401
                        # Out-of-range -> 422
                        assert (
                            await cclient.patch(
                                f"/api/teams/{team_a_id}",
                                headers={"Authorization": "Bearer admin-secret"},
                                json={"cache_threshold": 1.5},
                            )
                        ).status_code == 422
                        # Valid patch -> 200 & Redis key deleted
                        r_patch = await cclient.patch(
                            f"/api/teams/{team_a_id}",
                            headers={"Authorization": "Bearer admin-secret"},
                            json={"cache_threshold": 0.85, "cache_ttl_s": 7200},
                        )
                        assert r_patch.status_code == 200
                        assert r_patch.json()["cache_threshold"] == 0.85
                        assert r_patch.json()["cache_ttl_s"] == 7200
                        assert f"auth:key:{hash_api_key(key_a)}" in redis.deleted_keys

                clear_auth_cache()
                r_after_patch = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "food delay policy"}]},
                )
                assert r_after_patch.status_code == 200
                assert r_after_patch.headers["X-Tomato-Cache"] == "hit"

                # 8. Eligibility opt-out (tools & X-Tomato-Cache: off) -> cache_hit is None (no X-Tomato-Cache header)
                r_tools = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={
                        "model": "auto",
                        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                        "messages": [{"role": "user", "content": "What is the refund window for delayed food?"}],
                    },
                )
                assert r_tools.status_code == 200
                assert "X-Tomato-Cache" not in r_tools.headers

                r_opt_out = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Cache": "off"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "What is the refund window for delayed food?"}]},
                )
                assert r_opt_out.status_code == 200
                assert "X-Tomato-Cache" not in r_opt_out.headers

                # 9. Non-stop stream does not store in cache
                entries_before_trunc = len(pool.cache_entries)
                r_trunc = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "truncate test"}]},
                )
                assert r_trunc.status_code == 200
                assert len(pool.cache_entries) == entries_before_trunc

                # 10. Embeddings timeout gracefully skips cache (miss, no error)
                r_emb_timeout = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "timeout_embed query"}]},
                )
                assert r_emb_timeout.status_code == 200
                assert r_emb_timeout.headers["X-Tomato-Cache"] == "miss"

                # 11. Expired entry misses cleanly when clock passes expires_at
                current_time[0] = current_time[0] + timedelta(hours=2)
                r_expired = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "What is the refund window for delayed food?"}]},
                )
                assert r_expired.status_code == 200
                assert r_expired.headers["X-Tomato-Cache"] == "miss"

    # Verify emitted trace events recorded cache_hit=True/False/None properly
    cache_flags = [ev["cache_hit"] for ev in redis.xadd_events]
    assert True in cache_flags
    assert False in cache_flags
    assert None in cache_flags


@pytest.mark.asyncio
async def test_dashboard_metrics_include_per_team_cache_hit_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard API & HTML partial render per-team cache_hit_rate = hits / eligible requests."""
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    get_settings.cache_clear()
    team_id = uuid.uuid4()

    class CacheMetricsPool:
        async def fetchval(self, sql: str, *args):
            return 1

        async def fetchrow(self, sql: str, *args):
            return {
                "request_count": 5,
                "p50_latency_ms": 100.0,
                "p95_latency_ms": 200.0,
                "p95_overhead_ms": 10.0,
                "error_rate": 0.0,
                "cache_hit_rate": 0.75,
                "fallback_count": 0,
                "total_spend_inr": 0.5,
            }

        async def fetch(self, sql: str, *args):
            if "GROUP BY COALESCE" in sql:
                return [
                    {
                        "team_name": "refunds-team",
                        "team_id": str(team_id),
                        "spend_inr": 0.5,
                        "request_count": 5,
                        "cache_hits": 3,
                        "cache_eligible": 4,
                        "cache_hit_rate": 0.75,
                    }
                ]
            return []

        async def close(self) -> None:
            return None

    fake_pool = CacheMetricsPool()
    fake_redis = CacheRedis()
    monkeypatch.setattr("shared.health.create_db_pool", lambda url: __import__("asyncio").sleep(0, result=fake_pool))
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://control") as client:
            r_json = await client.get(
                "/api/metrics?window=24h",
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_json.status_code == 200
            data = r_json.json()
            assert data["cache_hit_rate"] == 0.75
            assert data["spend_by_team"][0]["cache_hits"] == 3
            assert data["spend_by_team"][0]["cache_eligible"] == 4
            assert data["spend_by_team"][0]["cache_hit_rate"] == 0.75

            r_html = await client.get(
                "/dashboard/partial?window=24h",
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_html.status_code == 200
            assert "Team Spend &amp; Cache Hit Rate" in r_html.text
            assert "3 / 4" in r_html.text
            assert "75.0%" in r_html.text
