"""Unit tests for Step 3: key hashing, 401 auth cases, 3-tier cache, eval hooks, and stub /v1/chat/completions."""

from contextlib import asynccontextmanager
import hashlib
from pathlib import Path
import uuid

import httpx
import pytest

from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from shared.config import get_settings
from shared.keys import generate_api_key, get_key_prefix, hash_api_key


class InMemoryTx:
    """Async context manager stub for Postgres transactions."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeStoreConn:
    """In-memory connection stub backing teams and api_keys inserts."""

    def __init__(self, store: "FakeAuthStore") -> None:
        self.store = store

    def transaction(self) -> InMemoryTx:
        return InMemoryTx()

    async def fetchval(self, sql: str, *args):
        if "INSERT INTO teams" in sql:
            team_name, rpm, budget_inr, blocked_topics = args
            team_id = uuid.uuid4()
            self.store.teams[team_id] = {
                "id": team_id,
                "name": team_name,
                "policy": "cheapest",
                "rpm": rpm,
                "budget_inr": budget_inr,
                "budget_tokens": 2_000_000,
                "blocked_topics": list(blocked_topics),
                "cache_threshold": 0.95,
                "cache_ttl_s": 3600,
                "created_at": None,
            }
            return team_id

        if "INSERT INTO api_keys" in sql:
            team_id, key_prefix, key_hash = args
            key_id = uuid.uuid4()
            self.store.keys_by_hash[key_hash] = {
                "key_id": key_id,
                "team_id": team_id,
                "key_prefix": key_prefix,
                "key_hash": key_hash,
                "revoked": False,
            }
            return key_id

        raise AssertionError(f"Unexpected SQL in FakeStoreConn: {sql}")


class FakeAuthStore:
    """In-memory Postgres pool stub tracking query counts for auth cache verification."""

    def __init__(self) -> None:
        self.teams: dict[uuid.UUID, dict] = {}
        self.keys_by_hash: dict[str, dict] = {}
        self.fetchrow_calls = 0

    def seed_team(self, raw_key: str, *, revoked: bool = False, name: str = "team-seed") -> uuid.UUID:
        team_id = uuid.uuid4()
        key_id = uuid.uuid4()
        key_hash = hash_api_key(raw_key)
        self.teams[team_id] = {
            "id": team_id,
            "name": name,
            "policy": "cheapest",
            "rpm": 60,
            "budget_inr": 1000.0,
            "budget_tokens": 2_000_000,
            "blocked_topics": [],
            "cache_threshold": 0.95,
            "cache_ttl_s": 3600,
            "created_at": None,
        }
        self.keys_by_hash[key_hash] = {
            "key_id": key_id,
            "team_id": team_id,
            "key_prefix": get_key_prefix(raw_key),
            "key_hash": key_hash,
            "revoked": revoked,
        }
        return team_id

    @asynccontextmanager
    async def acquire(self):
        yield FakeStoreConn(self)

    async def fetchrow(self, sql: str, *args):
        if "FROM api_keys" not in sql or not args:
            return None
        key_hash = args[0]
        self.fetchrow_calls += 1
        key_row = self.keys_by_hash.get(key_hash)
        if key_row is None:
            return None
        team_row = self.teams[key_row["team_id"]]
        return {
            **team_row,
            "key_id": key_row["key_id"],
            "revoked": key_row["revoked"],
        }

    async def fetchval(self, sql: str, *args):
        return 1

    async def execute(self, sql: str, *args):
        return "OK"

    async def close(self) -> None:
        return None


class FakeRedisPipeline:
    def __init__(self, cache: "FakeRedisCache") -> None:
        self._cache = cache
        self._ops: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def incr(self, key: str):
        def _op():
            val = int(self._cache.data.get(key, 0)) + 1
            self._cache.data[key] = str(val)
            return val

        self._ops.append(_op)
        return self

    def incrby(self, key: str, amount: int):
        def _op():
            val = int(self._cache.data.get(key, 0)) + amount
            self._cache.data[key] = str(val)
            return val

        self._ops.append(_op)
        return self

    def incrbyfloat(self, key: str, amount: float):
        def _op():
            val = float(self._cache.data.get(key, 0.0)) + amount
            self._cache.data[key] = str(val)
            return val

        self._ops.append(_op)
        return self

    def expire(self, key: str, seconds: int):
        self._ops.append(lambda: True)
        return self

    async def execute(self) -> list:
        return [op() for op in self._ops]


class FakeRedisCache:
    """In-memory Redis stub tracking get/set calls."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.get_calls = 0
        self.set_calls: list[tuple[str, int | None]] = []

    def pipeline(self, transaction: bool = True) -> FakeRedisPipeline:
        return FakeRedisPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        return self.data.get(key)

    async def mget(self, *keys: str) -> list[str | None]:
        return [self.data.get(k) for k in keys]

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.set_calls.append((key, ex))
        self.data[key] = value
        return True

    async def aclose(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _reset_auth_and_settings():
    clear_auth_cache()
    get_settings.cache_clear()
    yield
    clear_auth_cache()
    get_settings.cache_clear()


def _patch_gateway_deps(monkeypatch: pytest.MonkeyPatch, store: FakeAuthStore, redis_cache: FakeRedisCache) -> None:
    async def fake_create_db_pool(url: str):
        return store

    async def fake_migrations(pool):
        return []

    monkeypatch.setenv("MOCK_DELAY_MS", "0")
    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis_cache)
    monkeypatch.setattr("gateway.main.run_migrations", fake_migrations)
    monkeypatch.setattr(
        "gateway.chat.candidates",
        lambda team, model, settings: [("mock", "mock-model")],
    )


def test_key_generation_and_hashing() -> None:
    """Generated keys start with tmt_, keep 8-char prefix, and hash with SHA-256 hex."""
    raw_key, prefix, key_hash = generate_api_key()
    assert raw_key.startswith("tmt_")
    assert len(raw_key) > 40
    assert prefix == raw_key[:8]
    assert key_hash == hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    assert len(key_hash) == 64
    assert raw_key != key_hash


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer   "},
        {"Authorization": "Bearer tmt_unknown_key"},
    ],
)
async def test_chat_completions_401_missing_or_invalid_headers(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
) -> None:
    """Missing, non-Bearer, empty, or unknown keys return 401 with OpenAI invalid_api_key shape."""
    store = FakeAuthStore()
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )

    assert resp.status_code == 401
    body = resp.json()
    assert body["error"]["code"] == "invalid_api_key"
    assert body["error"]["type"] == "authentication_error"
    assert body["error"]["message"]


@pytest.mark.asyncio
async def test_chat_completions_401_revoked_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Revoked keys return 401 invalid_api_key and are not cached."""
    store = FakeAuthStore()
    revoked_key = "tmt_revoked_key_example"
    store.seed_team(revoked_key, revoked=True)
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {revoked_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )

    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "invalid_api_key"
    assert redis_cache.set_calls == []


@pytest.mark.asyncio
async def test_auth_three_tier_cache_hierarchy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auth checks 30s memory -> 5m Redis -> Postgres and populates caches without storing raw keys."""
    store = FakeAuthStore()
    raw_key, _, key_hash = generate_api_key()
    store.seed_team(raw_key, name="alpha")
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"Authorization": f"Bearer {raw_key}"}

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1st call: cold -> hits Redis (miss), then Postgres (1), writes Redis (300s) + memory (30s)
            r1 = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r1.status_code == 200
            assert store.fetchrow_calls == 1
            assert redis_cache.get_calls == 1
            assert redis_cache.set_calls == [(f"auth:key:{key_hash}", 300)]
            assert raw_key not in redis_cache.data[f"auth:key:{key_hash}"]

            # 2nd call: hits 30s process memory -> 0 new Redis gets, 0 new Postgres calls
            r2 = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r2.status_code == 200
            assert store.fetchrow_calls == 1
            assert redis_cache.get_calls == 1

            # Clear process memory to simulate 30s expiry -> hits Redis, still 0 new Postgres calls
            clear_auth_cache()
            r3 = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r3.status_code == 200
            assert store.fetchrow_calls == 1
            assert redis_cache.get_calls == 2


@pytest.mark.asyncio
async def test_auth_memory_cache_expires_after_30s(monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process memory entry expires after 30 seconds."""
    store = FakeAuthStore()
    raw_key, _, _ = generate_api_key()
    store.seed_team(raw_key)
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    now = 1000.0
    monkeypatch.setattr("gateway.auth.time.monotonic", lambda: now)

    payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"Authorization": f"Bearer {raw_key}"}

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert redis_cache.get_calls == 1

            now += 31.0
            await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert redis_cache.get_calls == 2
            assert store.fetchrow_calls == 1


@pytest.mark.asyncio
async def test_eval_hooks_return_404_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both eval hook routes return 404 unless EVAL_HOOKS_ENABLED=true."""
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "false")
    store = FakeAuthStore()
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            team_resp = await client.post("/api/eval/team", json={})
            prov_resp = await client.get("/api/eval/providers")

    assert team_resp.status_code == 404
    assert prov_resp.status_code == 404


@pytest.mark.asyncio
async def test_eval_team_hook_creates_team_and_authenticates(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /api/eval/team creates eval-<short> team, hashes key, and works on /v1/chat/completions."""
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    store = FakeAuthStore()
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Optional body omitted completely
            r_default = await client.post("/api/eval/team")
            assert r_default.status_code == 200
            raw_key = r_default.json()["api_key"]
            assert raw_key.startswith("tmt_")
            assert hash_api_key(raw_key) in store.keys_by_hash
            assert raw_key not in store.keys_by_hash

            # Custom overrides
            r_custom = await client.post(
                "/api/eval/team",
                json={"rpm": 12, "budget_inr": 250, "blocked_topics": ["crypto", "gambling"]},
            )
            assert r_custom.status_code == 200
            custom_key = r_custom.json()["api_key"]
            custom_team_id = store.keys_by_hash[hash_api_key(custom_key)]["team_id"]
            custom_team = store.teams[custom_team_id]
            assert custom_team["name"].startswith("eval-")
            assert custom_team["rpm"] == 12
            assert custom_team["budget_inr"] == 250.0
            assert custom_team["blocked_topics"] == ["crypto", "gambling"]

            # Use created key on /v1/chat/completions
            chat_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            )
            assert chat_resp.status_code == 200
            chat_json = chat_resp.json()
            assert chat_json["object"] == "chat.completion"
            assert chat_json["model"] == "gpt-4o"
            assert chat_json["choices"][0]["message"]["role"] == "assistant"


@pytest.mark.asyncio
async def test_eval_providers_lists_only_configured_real_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/eval/providers returns only real providers with API keys set, never 'mock'."""
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    store = FakeAuthStore()
    redis_cache = FakeRedisCache()
    _patch_gateway_deps(monkeypatch, store, redis_cache)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
            monkeypatch.setenv("GEMINI_API_KEY", "")
            monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
            get_settings.cache_clear()
            r_partial = await client.get("/api/eval/providers")
            assert r_partial.status_code == 200
            assert r_partial.json() == {"providers": ["groq", "openrouter"]}
            assert "mock" not in r_partial.json()["providers"]

            monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
            get_settings.cache_clear()
            r_all = await client.get("/api/eval/providers")
            assert r_all.status_code == 200
            assert r_all.json() == {"providers": ["groq", "gemini", "openrouter"]}
            assert "mock" not in r_all.json()["providers"]

            monkeypatch.setenv("GROQ_API_KEY", "")
            monkeypatch.setenv("GEMINI_API_KEY", "")
            monkeypatch.setenv("OPENROUTER_API_KEY", "")
            get_settings.cache_clear()
            r_none = await client.get("/api/eval/providers")
            assert r_none.status_code == 200
            assert r_none.json() == {"providers": []}


def test_002_teams_migration_defines_expected_tables() -> None:
    """migrations/002_teams.sql defines teams and api_keys with required columns and defaults."""
    sql = Path("migrations/002_teams.sql").read_text(encoding="utf-8")
    for snippet in (
        "CREATE TABLE IF NOT EXISTS teams",
        "policy TEXT NOT NULL DEFAULT 'cheapest' CHECK (policy IN ('cheapest', 'fastest', 'best_quality'))",
        "rpm INT NOT NULL DEFAULT 60",
        "budget_inr NUMERIC NOT NULL DEFAULT 1000",
        "budget_tokens BIGINT NOT NULL DEFAULT 2000000",
        "blocked_topics TEXT[] NOT NULL DEFAULT '{}'",
        "cache_threshold REAL NOT NULL DEFAULT 0.95",
        "cache_ttl_s INT NOT NULL DEFAULT 3600",
        "CREATE TABLE IF NOT EXISTS api_keys",
        "key_prefix TEXT NOT NULL",
        "key_hash TEXT NOT NULL UNIQUE",
        "revoked BOOLEAN NOT NULL DEFAULT FALSE",
    ):
        assert snippet in sql
