"""Unit tests for Step 10 (M6): regex {{var}} rendering, missing variable 400, explicit/active versions, 10s promotion cache, control UI/API, and idempotent seed."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import uuid

import asyncpg
import httpx
import pytest
import respx

from control.main import app as control_app
from gateway.auth import clear_auth_cache
from gateway.cache import compute_exact_hash
from gateway.main import app as gateway_app
from gateway.prompts import clear_prompt_cache, resolve_prompt
from gateway.router import clear_latency_stats
from gateway.traces import reset_traces_dropped
from scripts.seed import REFUND_AGENT_NAME, seed_prompts
from shared.config import get_settings
from shared.keys import hash_api_key
from shared.templates import MissingPromptVariableError, extract_variables, render_template


class PromptTx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class PromptConn:
    def __init__(self, pool: "InMemoryPromptPool") -> None:
        self.pool = pool

    def transaction(self) -> PromptTx:
        return PromptTx()

    async def fetchrow(self, sql: str, *args):
        return await self.pool.fetchrow(sql, *args)

    async def fetchval(self, sql: str, *args):
        return await self.pool.fetchval(sql, *args)

    async def execute(self, sql: str, *args):
        return await self.pool.execute(sql, *args)


class InMemoryPromptPool:
    """In-memory Postgres stub supporting auth, prompts, prompt_versions, and active_versions."""

    def __init__(self) -> None:
        self.teams: dict[uuid.UUID, dict] = {}
        self.keys_by_hash: dict[str, dict] = {}
        self.prompts: dict[str, dict] = {}  # keyed by name
        self.versions: list[dict] = []
        self.active: dict[uuid.UUID, uuid.UUID] = {}  # prompt_id -> version_id
        self.promoted_at: dict[uuid.UUID, datetime] = {}
        self.prompt_lookup_count = 0

    def add_team(self, raw_key: str) -> uuid.UUID:
        team_id = uuid.uuid4()
        key_id = uuid.uuid4()
        key_hash = hash_api_key(raw_key)
        self.teams[team_id] = {
            "id": team_id,
            "name": "prompt-team",
            "policy": "cheapest",
            "rpm": 100,
            "budget_inr": 1000.0,
            "budget_tokens": 2_000_000,
            "blocked_topics": [],
            "cache_threshold": 0.95,
            "cache_ttl_s": 3600,
            "created_at": datetime.now(timezone.utc),
        }
        self.keys_by_hash[key_hash] = {
            "key_id": key_id,
            "team_id": team_id,
            "key_hash": key_hash,
            "revoked": False,
        }
        return team_id

    def _prompt_by_id(self, prompt_id: uuid.UUID) -> dict | None:
        for p in self.prompts.values():
            if p["id"] == prompt_id:
                return p
        return None

    def _version_by_id(self, version_id: uuid.UUID) -> dict | None:
        for v in self.versions:
            if v["id"] == version_id:
                return v
        return None

    @asynccontextmanager
    async def acquire(self):
        yield PromptConn(self)

    async def fetchval(self, sql: str, *args):
        norm = " ".join(sql.split())
        if norm.startswith("INSERT INTO prompts"):
            name, desc = args
            if name in self.prompts:
                self.prompts[name]["description"] = desc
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

        if "SELECT COALESCE(MAX(version), 0) + 1 FROM prompt_versions" in norm:
            pid = args[0]
            existing = [v["version"] for v in self.versions if v["prompt_id"] == pid]
            return (max(existing) if existing else 0) + 1

        if "SELECT pv.version FROM active_versions av" in norm:
            pid = args[0]
            vid = self.active.get(pid)
            ver = self._version_by_id(vid) if vid else None
            return ver["version"] if ver else None

        return 1

    async def fetch(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "FROM prompts p LEFT JOIN active_versions" in norm:
            rows = []
            for name in sorted(self.prompts.keys()):
                p = self.prompts[name]
                vid = self.active.get(p["id"])
                ver = self._version_by_id(vid) if vid else None
                rows.append(
                    {
                        **p,
                        "active_version": ver["version"] if ver else None,
                        "promoted_at": self.promoted_at.get(p["id"]),
                    }
                )
            return rows

        if "FROM prompt_versions ORDER BY prompt_id, version ASC" in norm:
            return sorted(self.versions, key=lambda v: (str(v["prompt_id"]), v["version"]))

        return []

    async def fetchrow(self, sql: str, *args):
        norm = " ".join(sql.split())

        if "FROM api_keys k" in norm and args:
            krow = self.keys_by_hash.get(args[0])
            if krow is None:
                return None
            return {**self.teams[krow["team_id"]], "key_id": krow["key_id"], "revoked": krow["revoked"]}

        if "FROM cache_entries" in norm:
            return None

        if "JOIN active_versions av" in norm and args:
            self.prompt_lookup_count += 1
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

        if "JOIN prompt_versions pv ON pv.prompt_id = p.id WHERE p.name = $1 AND pv.version = $2" in norm:
            p = self.prompts.get(args[0])
            if p is None:
                return None
            target_v = int(args[1])
            for v in self.versions:
                if v["prompt_id"] == p["id"] and v["version"] == target_v:
                    if "p.id AS prompt_id" in norm:
                        return {
                            "prompt_id": p["id"],
                            "name": p["name"],
                            "version_id": v["id"],
                            "version": v["version"],
                        }
                    self.prompt_lookup_count += 1
                    return {
                        "name": p["name"],
                        "version": v["version"],
                        "system_template": v["system_template"],
                        "variables": v["variables"],
                    }
            return None

        if norm.startswith("INSERT INTO prompts"):
            name, desc = args
            if name in self.prompts:
                raise asyncpg.UniqueViolationError("duplicate prompt name")
            pid = uuid.uuid4()
            row = {
                "id": pid,
                "name": name,
                "description": desc,
                "created_at": datetime.now(timezone.utc),
            }
            self.prompts[name] = row
            return dict(row)

        if norm == "SELECT id FROM prompts WHERE name = $1 FOR UPDATE":
            p = self.prompts.get(args[0])
            return {"id": p["id"]} if p else None

        if norm.startswith("INSERT INTO prompt_versions"):
            pid, ver, tpl, vars_list, note = args
            vid = uuid.uuid4()
            row = {
                "id": vid,
                "prompt_id": pid,
                "version": int(ver),
                "system_template": tpl,
                "variables": list(vars_list),
                "note": note,
                "created_at": datetime.now(timezone.utc),
            }
            self.versions.append(row)
            return dict(row)

        if norm.startswith("INSERT INTO active_versions"):
            pid, vid = args
            now_dt = datetime.now(timezone.utc)
            self.active[pid] = vid
            self.promoted_at[pid] = now_dt
            return {"promoted_at": now_dt}

        return None

    async def execute(self, sql: str, *args):
        norm = " ".join(sql.split())
        if norm.startswith("INSERT INTO prompt_versions"):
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
            self.promoted_at[pid] = datetime.now(timezone.utc)
        return "OK"

    async def close(self) -> None:
        return None


class PromptRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.xadd_events: list[dict] = []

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

            def delete(self, *ks):
                self._ops.append(lambda: 1)
                return self

            def zremrangebyscore(self, *a):
                self._ops.append(lambda: 0)
                return self

            def zadd(self, *a):
                self._ops.append(lambda: 1)
                return self

            def zcard(self, *a):
                self._ops.append(lambda: 0)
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
        if "payload" in fields:
            self.xadd_events.append(json.loads(fields["payload"]))
        return "1-0"

    async def aclose(self) -> None:
        return None


def _setup_apps(monkeypatch: pytest.MonkeyPatch, pool: InMemoryPromptPool, redis: PromptRedis) -> None:
    clear_auth_cache()
    clear_latency_stats()
    clear_prompt_cache()
    reset_traces_dropped()
    get_settings.cache_clear()

    async def fake_pool(url: str):
        return pool

    async def noop_migrations(p):
        return []

    monkeypatch.setattr("shared.health.create_db_pool", fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis)
    monkeypatch.setattr("gateway.main.run_migrations", noop_migrations)


def test_template_rendering_missing_var_and_injection_safety() -> None:
    """render_template replaces {{var}} cleanly in one pass and errors on missing variables."""
    tpl = "Hello {{ customer_name }}, policy: {{policy}} (repeat {{ customer_name }})."
    assert extract_variables(tpl) == ["customer_name", "policy"]

    # Value containing {{other}} must NOT re-expand recursively (no template injection)
    rendered = render_template(tpl, {"customer_name": "Asha {{policy}}", "policy": "7 days"})
    assert rendered == "Hello Asha {{policy}}, policy: 7 days (repeat Asha {{policy}})."

    with pytest.raises(MissingPromptVariableError) as exc_info:
        render_template(tpl, {"customer_name": "Asha"})
    assert exc_info.value.missing == ["policy"]


@pytest.mark.asyncio
async def test_prompt_active_cache_10s_expiry_after_promotion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active prompt version caches in memory for 10s, picks up promotion cleanly after 10s, and keeps cache hashes distinct."""
    pool = InMemoryPromptPool()
    await seed_prompts(pool)

    fake_now = [1000.0]

    def fake_clock() -> float:
        return fake_now[0]

    monkeypatch.setattr("gateway.prompts.time.monotonic", fake_clock)
    clear_prompt_cache()

    # Initial load -> DB query #1 -> v1
    p1 = await resolve_prompt(pool, REFUND_AGENT_NAME, clock=fake_clock)
    assert p1.version == 1
    assert pool.prompt_lookup_count == 1

    # Promote v2 in DB while t=1001.0 (within 10s window)
    from control.queries import promote_prompt_version
    await promote_prompt_version(pool, REFUND_AGENT_NAME, 2)

    # At t=1005.0 (< 10s): served from 10s memory cache (v1, no DB hit)
    fake_now[0] = 1005.0
    p_cached = await resolve_prompt(pool, REFUND_AGENT_NAME, clock=fake_clock)
    assert p_cached.version == 1
    assert pool.prompt_lookup_count == 1

    # Explicit version=2 works immediately regardless of active cache
    p_exp = await resolve_prompt(pool, REFUND_AGENT_NAME, version=2, clock=fake_clock)
    assert p_exp.version == 2
    assert pool.prompt_lookup_count == 2

    # At t=1010.5 (>= 10s): cache expired -> loads newly promoted v2 with zero deploy!
    fake_now[0] = 1010.5
    p_after = await resolve_prompt(pool, REFUND_AGENT_NAME, clock=fake_clock)
    assert p_after.version == 2
    assert pool.prompt_lookup_count == 3

    # Exact cache hashes differ between prompt versions 1 and 2
    base_body = {"model": "auto", "messages": [{"role": "user", "content": "Refund please"}]}
    assert compute_exact_hash(base_body, prompt_name="refund-agent", prompt_version=1) != compute_exact_hash(
        base_body, prompt_name="refund-agent", prompt_version=2
    )


@pytest.mark.asyncio
async def test_gateway_prompt_rendering_missing_variable_400_explicit_version_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway loads active/explicit prompt, strips body.prompt before forwarding, prepends system msg, redacts PII, and logs prompt_name/version in trace."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")

    pool = InMemoryPromptPool()
    raw_key = "tmt_prompt_test_key"
    pool.add_team(raw_key)
    await seed_prompts(pool)
    redis = PromptRedis()
    _setup_apps(monkeypatch, pool, redis)

    seen_upstream: list[dict] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        seen_upstream.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "g1",
                "object": "chat.completion",
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Happy to check that."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.groq.com/openai/v1/chat/completions").mock(side_effect=groq_handler)

        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Missing variable -> 400 missing_prompt_variable
                r_missing = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "prompt": {"name": "refund-agent", "variables": {}},
                        "messages": [{"role": "user", "content": "Help"}],
                    },
                )
                assert r_missing.status_code == 400
                assert r_missing.json()["error"]["code"] == "missing_prompt_variable"
                assert "policy" in r_missing.json()["error"]["message"]

                # 2. Unknown prompt -> 400 prompt_not_found
                r_unknown = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "prompt": {"name": "nonexistent-prompt"},
                        "messages": [{"role": "user", "content": "Help"}],
                    },
                )
                assert r_unknown.status_code == 400
                assert r_unknown.json()["error"]["code"] == "prompt_not_found"

                # 3. Active v1 with PII inside variable -> redacted, stripped 'prompt', prepended system msg
                r_v1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "prompt": {"name": "refund-agent", "variables": {"policy": "Call 9876543210 within 7 days"}},
                        "messages": [{"role": "user", "content": "Need refund for pizza"}],
                    },
                )
                assert r_v1.status_code == 200
                assert "prompt" not in seen_upstream[0]
                assert seen_upstream[0]["messages"][0]["role"] == "system"
                assert "friendly" in seen_upstream[0]["messages"][0]["content"].lower()
                assert "[PHONE]" in seen_upstream[0]["messages"][0]["content"]
                assert "9876543210" not in seen_upstream[0]["messages"][0]["content"]
                assert seen_upstream[0]["messages"][1] == {"role": "user", "content": "Need refund for pizza"}

                # 4. Explicit version=2 -> loads stricter template while v1 remains active
                r_v2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "auto",
                        "prompt": {"name": "refund-agent", "version": 2, "variables": {"policy": "7 days"}},
                        "messages": [{"role": "user", "content": "Need refund"}],
                    },
                )
                assert r_v2.status_code == 200
                assert "strict" in seen_upstream[1]["messages"][0]["content"].lower()
                assert "order id" in seen_upstream[1]["messages"][0]["content"].lower()

    ok_traces = [ev for ev in redis.xadd_events if ev["status_code"] == 200]
    assert ok_traces[0]["prompt_name"] == "refund-agent" and ok_traces[0]["prompt_version"] == 1
    assert ok_traces[1]["prompt_name"] == "refund-agent" and ok_traces[1]["prompt_version"] == 2


@pytest.mark.asyncio
async def test_control_prompt_api_ui_and_idempotent_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify idempotent seed, control /api/prompts CRUD + promote auth, and /prompts side-by-side diff UI."""
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    pool = InMemoryPromptPool()

    # Running seed_prompts twice is idempotent and keeps v1 active
    res1 = await seed_prompts(pool)
    res2 = await seed_prompts(pool)
    assert res1 == {"refund-agent": 1, "refund-decision": 1}
    assert res2 == {"refund-agent": 1, "refund-decision": 1}
    assert len(pool.prompts) == 2
    assert len(pool.versions) == 4

    redis = PromptRedis()
    _setup_apps(monkeypatch, pool, redis)

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://control") as client:
            # Unauth checks
            assert (await client.get("/api/prompts")).status_code == 401
            assert (await client.get("/prompts", follow_redirects=False)).status_code == 303

            auth = {"Authorization": "Bearer admin-secret"}
            # 1. List prompts
            r_list = await client.get("/api/prompts", headers=auth)
            assert r_list.status_code == 200
            prompts = r_list.json()["prompts"]
            assert prompts[0]["name"] == "refund-agent"
            assert prompts[0]["active_version"] == 1
            assert [v["version"] for v in prompts[0]["versions"]] == [1, 2]

            # 2. Create prompt + add version + promote
            r_create = await client.post(
                "/api/prompts",
                headers=auth,
                json={"name": "order-triage", "description": "Triage prompt"},
            )
            assert r_create.status_code == 201
            # Duplicate prompt -> 409
            assert (
                await client.post("/api/prompts", headers=auth, json={"name": "order-triage"})
            ).status_code == 409

            r_v1 = await client.post(
                "/api/prompts/order-triage/versions",
                headers=auth,
                json={"system_template": "Check {{order_id}} politely.", "note": "v1"},
            )
            assert r_v1.status_code == 201
            assert r_v1.json()["version"] == 1
            assert r_v1.json()["variables"] == ["order_id"]

            r_v2 = await client.post(
                "/api/prompts/order-triage/versions",
                headers=auth,
                json={"system_template": "Verify {{order_id}} and ask {{reason}}.", "note": "v2"},
            )
            assert r_v2.status_code == 201 and r_v2.json()["version"] == 2

            r_prom = await client.post(
                "/api/prompts/order-triage/promote",
                headers=auth,
                json={"version": 2},
            )
            assert r_prom.status_code == 200
            assert r_prom.json()["active_version"] == 2

            # 3. HTML /prompts page (with cookie login) renders versions, diffs, and Promote button
            await client.post("/login", data={"token": "admin-secret"}, follow_redirects=False)
            r_html = await client.get("/prompts")
            assert r_html.status_code == 200
            assert "refund-agent" in r_html.text
            assert "order-triage" in r_html.text
            assert "Diff: v1" in r_html.text
            assert "Promote v2" in r_html.text
            assert "Active: v2" in r_html.text

            # Form promote sets refund-agent active to v2
            r_form_prom = await client.post(
                "/prompts/refund-agent/promote",
                data={"version": "2"},
                follow_redirects=False,
            )
            assert r_form_prom.status_code == 303
            r_list_after = await client.get("/api/prompts", headers=auth)
            refund_entry = [p for p in r_list_after.json()["prompts"] if p["name"] == "refund-agent"][0]
            assert refund_entry["active_version"] == 2
