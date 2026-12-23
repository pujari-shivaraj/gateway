"""Unit tests for Step 13 (G1): teams/keys/budgets APIs, HTMX forms & validation, Pico.css nav, Redis cache invalidation, and <=30s gateway revocation."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import uuid

import httpx
import pytest
import respx

from control.main import app as control_app
from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from gateway.prompts import clear_prompt_cache
from gateway.router import clear_latency_stats
from gateway.traces import reset_traces_dropped
from shared.config import get_settings


class _FakeTx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, pool: "InMemoryTeamsPool") -> None:
        self.pool = pool

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    async def fetchrow(self, sql: str, *args):
        return await self.pool.fetchrow(sql, *args)

    async def fetchval(self, sql: str, *args):
        return await self.pool.fetchval(sql, *args)

    async def fetch(self, sql: str, *args):
        return await self.pool.fetch(sql, *args)

    async def execute(self, sql: str, *args):
        return await self.pool.execute(sql, *args)


class InMemoryTeamsPool:
    """In-memory Postgres stub supporting Step 13 team, API key, trace spend, and auth SQL."""

    def __init__(self) -> None:
        self.teams: dict[uuid.UUID, dict] = {}
        self.keys: dict[uuid.UUID, dict] = {}  # keyed by key UUID
        self.traces: list[dict] = []

    @asynccontextmanager
    async def acquire(self):
        yield _FakeConn(self)

    def _monthly_pg_usage(self, team_id: uuid.UUID) -> tuple[float, int]:
        now = datetime.now(timezone.utc)
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        spend = 0.0
        tokens = 0
        for tr in self.traces:
            if tr.get("team_id") == team_id and tr["ts"] >= month_start:
                spend += float(tr.get("cost_inr") or 0.0)
                tokens += int(tr.get("tokens_in") or 0) + int(tr.get("tokens_out") or 0)
        return spend, tokens

    async def fetchval(self, sql: str, *args):
        if sql.strip() == "SELECT 1":
            return 1
        return None

    async def fetch(self, sql: str, *args):
        norm = " ".join(sql.split())

        if "FROM teams t LEFT JOIN api_keys k" in norm:
            rows = []
            for t in sorted(self.teams.values(), key=lambda x: x["created_at"], reverse=True):
                t_keys = [k for k in self.keys.values() if k["team_id"] == t["id"]]
                pg_inr, pg_tok = self._monthly_pg_usage(t["id"])
                rows.append(
                    {
                        **t,
                        "active_keys": sum(1 for k in t_keys if not k["revoked"]),
                        "total_keys": len(t_keys),
                        "pg_spend_inr": pg_inr,
                        "pg_spend_tokens": pg_tok,
                    }
                )
            return rows

        if "SELECT id, team_id, key_prefix, revoked, created_at FROM api_keys WHERE team_id = $1" in norm:
            tid = args[0]
            rows = [dict(k) for k in self.keys.values() if k["team_id"] == tid]
            return sorted(rows, key=lambda x: x["created_at"], reverse=True)

        if "SELECT key_hash FROM api_keys WHERE team_id = $1" in norm:
            tid = args[0]
            return [{"key_hash": k["key_hash"]} for k in self.keys.values() if k["team_id"] == tid]

        return []

    async def fetchrow(self, sql: str, *args):
        norm = " ".join(sql.split())

        if norm.startswith("INSERT INTO teams"):
            name, policy, rpm, budget_inr, budget_tokens, blocked_topics, cache_threshold, cache_ttl_s = args
            tid = uuid.uuid4()
            row = {
                "id": tid,
                "name": name,
                "policy": policy,
                "rpm": int(rpm),
                "budget_inr": float(budget_inr),
                "budget_tokens": int(budget_tokens),
                "blocked_topics": list(blocked_topics),
                "cache_threshold": float(cache_threshold),
                "cache_ttl_s": int(cache_ttl_s),
                "created_at": datetime.now(timezone.utc),
            }
            self.teams[tid] = row
            return dict(row)

        if "FROM teams t LEFT JOIN (" in norm and "WHERE t.id = $1" in norm:
            tid = args[0]
            t = self.teams.get(tid)
            if t is None:
                return None
            pg_inr, pg_tok = self._monthly_pg_usage(tid)
            return {**t, "pg_spend_inr": pg_inr, "pg_spend_tokens": pg_tok}

        if norm.startswith("UPDATE teams SET"):
            tid = args[-1]
            t = self.teams.get(tid)
            if t is None:
                return None
            set_clause = norm[len("UPDATE teams SET ") : norm.index(" WHERE id = ")]
            for idx, assign in enumerate(set_clause.split(",")):
                col = assign.strip().split("=")[0].strip()
                val = args[idx]
                if col == "blocked_topics":
                    t[col] = list(val)
                else:
                    t[col] = val
            return dict(t)

        if norm == "SELECT id FROM teams WHERE id = $1":
            t = self.teams.get(args[0])
            return {"id": t["id"]} if t else None

        if norm.startswith("INSERT INTO api_keys"):
            team_id, key_prefix, key_hash = args
            kid = uuid.uuid4()
            row = {
                "id": kid,
                "team_id": team_id,
                "key_prefix": key_prefix,
                "key_hash": key_hash,
                "revoked": False,
                "created_at": datetime.now(timezone.utc),
            }
            self.keys[kid] = row
            return dict(row)

        if norm.startswith("UPDATE api_keys SET revoked = TRUE"):
            kid, tid = args
            k = self.keys.get(kid)
            if k is None or k["team_id"] != tid:
                return None
            k["revoked"] = True
            return dict(k)

        if "FROM api_keys k" in norm and "WHERE k.key_hash = $1" in norm:
            key_hash = args[0]
            for k in self.keys.values():
                if k["key_hash"] == key_hash:
                    return {
                        **self.teams[k["team_id"]],
                        "key_id": k["id"],
                        "revoked": k["revoked"],
                    }
            return None

        if "FROM cache_entries" in norm:
            return None

        return None

    async def execute(self, sql: str, *args):
        return "OK"

    async def close(self) -> None:
        return None


class _AdminRedis:
    """In-memory Redis stub supporting pipeline get/delete/incr/expire for auth cache & budgets."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.deleted_keys: list[str] = []

    def pipeline(self, transaction: bool = True):
        outer = self

        class _Pipe:
            def __init__(self):
                self._ops = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, k):
                self._ops.append(lambda: outer.kv.get(k))
                return self

            def delete(self, *ks):
                def _do():
                    removed = 0
                    for key in ks:
                        outer.deleted_keys.append(key)
                        if outer.kv.pop(key, None) is not None:
                            removed += 1
                    return removed

                self._ops.append(_do)
                return self

            def incr(self, k):
                def _do():
                    v = int(outer.kv.get(k, 0)) + 1
                    outer.kv[k] = str(v)
                    return v

                self._ops.append(_do)
                return self

            def incrby(self, k, amt):
                def _do():
                    v = int(outer.kv.get(k, 0)) + int(amt)
                    outer.kv[k] = str(v)
                    return v

                self._ops.append(_do)
                return self

            def incrbyfloat(self, k, amt):
                def _do():
                    v = float(outer.kv.get(k, 0.0)) + float(amt)
                    outer.kv[k] = str(v)
                    return v

                self._ops.append(_do)
                return self

            def expire(self, k, s):
                self._ops.append(lambda: True)
                return self

            def set(self, k, v, ex=None, nx=False):
                self._ops.append(lambda: outer.kv.__setitem__(k, v) or True)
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

    async def ping(self) -> bool:
        return True

    async def get(self, k: str):
        return self.kv.get(k)

    async def mget(self, *ks: str):
        return [self.kv.get(k) for k in ks]

    async def set(self, k: str, v: str, ex=None, nx=False):
        self.kv[k] = v
        return True

    async def xadd(self, *a, **kw):
        return "1-0"

    async def aclose(self) -> None:
        return None


def _setup_apps(monkeypatch: pytest.MonkeyPatch, pool: InMemoryTeamsPool, redis: _AdminRedis) -> None:
    clear_auth_cache()
    clear_latency_stats()
    clear_prompt_cache()
    reset_traces_dropped()
    get_settings.cache_clear()

    async def fake_pool(url: str):
        return pool

    async def noop_mig(p):
        return []

    async def idle_eval(app, **kwargs):
        return None

    monkeypatch.setattr("shared.health.create_db_pool", fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: redis)
    monkeypatch.setattr("gateway.main.run_migrations", noop_mig)
    monkeypatch.setattr("control.main.run_eval_loop", idle_eval)


@pytest.mark.asyncio
async def test_teams_api_crud_keys_auth_and_cache_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every JSON endpoint behind /teams and /teams/{id} validates input, enforces auth, and deletes Redis cache."""
    pool = InMemoryTeamsPool()
    redis = _AdminRedis()
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    _setup_apps(monkeypatch, pool, redis)

    auth_hdr = {"Authorization": "Bearer admin-secret"}

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://control.test") as client:
            # 1) Unauthenticated JSON endpoints return 401
            assert (await client.get("/api/teams")).status_code == 401
            assert (await client.post("/api/teams", json={"name": "unauth"})).status_code == 401
            dummy_id = str(uuid.uuid4())
            assert (await client.get(f"/api/teams/{dummy_id}")).status_code == 401
            assert (await client.patch(f"/api/teams/{dummy_id}", json={"rpm": 10})).status_code == 401
            assert (await client.post(f"/api/teams/{dummy_id}/keys")).status_code == 401
            assert (await client.post(f"/api/teams/{dummy_id}/keys/{dummy_id}/revoke")).status_code == 401

            # 2) POST /api/teams validation & creation
            bad_create = await client.post(
                "/api/teams",
                headers=auth_hdr,
                json={"name": "", "policy": "invalid_policy"},
            )
            assert bad_create.status_code == 422

            r_create = await client.post(
                "/api/teams",
                headers=auth_hdr,
                json={
                    "name": "checkout",
                    "policy": "fastest",
                    "rpm": 120,
                    "budget_inr": 500.0,
                    "budget_tokens": 100_000,
                    "blocked_topics": ["crypto", "gambling"],
                    "cache_threshold": 0.91,
                    "cache_ttl_s": 1800,
                },
            )
            assert r_create.status_code == 201
            team = r_create.json()
            tid = team["id"]
            assert team["name"] == "checkout"
            assert team["policy"] == "fastest"
            assert team["rpm"] == 120
            assert team["blocked_topics"] == ["crypto", "gambling"]

            # Seed Postgres monthly trace + higher Redis counter to verify max(pg, redis)
            pool.traces.append(
                {
                    "team_id": uuid.UUID(tid),
                    "ts": datetime.now(timezone.utc),
                    "cost_inr": 50.0,
                    "tokens_in": 1000,
                    "tokens_out": 500,
                }
            )
            yyyymm = datetime.now(timezone.utc).strftime("%Y%m")
            redis.kv[f"spend_inr:{tid}:{yyyymm}"] = "125.5"
            redis.kv[f"tokens:{tid}:{yyyymm}"] = "25000"

            # 3) GET /api/teams lists team with monthly spend & budget %
            r_list = await client.get("/api/teams", headers=auth_hdr)
            assert r_list.status_code == 200
            listed = r_list.json()["teams"]
            assert len(listed) == 1
            assert listed[0]["spend_inr"] == 125.5
            assert listed[0]["spend_inr_pct"] == 25.1
            assert listed[0]["spend_tokens"] == 25000
            assert listed[0]["spend_tokens_pct"] == 25.0

            # 4) POST /api/teams/{id}/keys issues key (shown once, prefix only stored/listed)
            r_issue = await client.post(f"/api/teams/{tid}/keys", headers=auth_hdr)
            assert r_issue.status_code == 201
            issued = r_issue.json()["key"]
            raw_key = issued["api_key"]
            key_id = issued["id"]
            assert raw_key.startswith("tmt_")
            assert issued["key_prefix"] == raw_key[:8]

            # GET /api/teams/{id} lists prefix only, never raw key or key_hash
            r_detail = await client.get(f"/api/teams/{tid}", headers=auth_hdr)
            assert r_detail.status_code == 200
            detail = r_detail.json()
            assert len(detail["keys"]) == 1
            assert "api_key" not in detail["keys"][0]
            assert "key_hash" not in detail["keys"][0]
            assert detail["keys"][0]["key_prefix"] == raw_key[:8]

            # Pretend gateway populated Redis auth:key:<hash>
            key_hash = pool.keys[uuid.UUID(key_id)]["key_hash"]
            redis.kv[f"auth:key:{key_hash}"] = '{"cached": true}'

            # 5) PATCH /api/teams/{id} updates policy/rpm/budget/topics/cache and deletes Redis key
            r_patch = await client.patch(
                f"/api/teams/{tid}",
                headers=auth_hdr,
                json={
                    "policy": "best_quality",
                    "rpm": 30,
                    "budget_inr": 250.0,
                    "blocked_topics": ["politics"],
                    "cache_threshold": 0.98,
                    "cache_ttl_s": 600,
                },
            )
            assert r_patch.status_code == 200
            patched = r_patch.json()
            assert patched["policy"] == "best_quality"
            assert patched["rpm"] == 30
            assert patched["budget_inr"] == 250.0
            assert patched["blocked_topics"] == ["politics"]
            assert f"auth:key:{key_hash}" not in redis.kv

            # Re-populate Redis cache, then revoke key -> must delete auth:key:<hash> even though revoked=True!
            redis.kv[f"auth:key:{key_hash}"] = '{"cached": true}'
            r_revoke = await client.post(f"/api/teams/{tid}/keys/{key_id}/revoke", headers=auth_hdr)
            assert r_revoke.status_code == 200
            assert r_revoke.json()["key"]["revoked"] is True
            assert f"auth:key:{key_hash}" not in redis.kv


@pytest.mark.asyncio
async def test_teams_htmx_ui_and_validation_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admin HTML/HTMX pages use Pico.css layout, enforce auth, render progress bars, and show validation errors."""
    pool = InMemoryTeamsPool()
    redis = _AdminRedis()
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    _setup_apps(monkeypatch, pool, redis)

    auth_hdr = {"Authorization": "Bearer admin-secret"}
    htmx_hdr = {**auth_hdr, "HX-Request": "true"}

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://control.test") as client:
            # Unauthenticated /teams redirects, HTMX returns 401 HX-Redirect
            assert (await client.get("/teams", follow_redirects=False)).status_code == 303
            r_htmx_unauth = await client.post("/teams", headers={"HX-Request": "true"}, data={"name": "x"})
            assert r_htmx_unauth.status_code == 401
            assert r_htmx_unauth.headers["hx-redirect"] == "/login"

            # Authenticated GET /teams renders Pico.css CDN & unified nav links
            r_page = await client.get("/teams", headers=auth_hdr)
            assert r_page.status_code == 200
            assert "pico.min.css" in r_page.text
            for nav_href in ("/dashboard", "/teams", "/prompts", "/evals", "/agent"):
                assert nav_href in r_page.text

            # HTMX validation error: bad RPM -> 422 inline alert
            r_bad = await client.post(
                "/teams",
                headers=htmx_hdr,
                data={"name": "growth", "policy": "cheapest", "rpm": "0"},
            )
            assert r_bad.status_code == 422
            assert "RPM limit must be a whole number" in r_bad.text

            # HTMX valid creation -> 200 fragment with progress bar
            r_good = await client.post(
                "/teams",
                headers=htmx_hdr,
                data={
                    "name": "growth",
                    "policy": "cheapest",
                    "rpm": "45",
                    "budget_inr": "800",
                    "budget_tokens": "500000",
                    "blocked_topics": "finance, crypto",
                    "cache_threshold": "0.93",
                    "cache_ttl_s": "1200",
                },
            )
            assert r_good.status_code == 200
            assert "Created team" in r_good.text
            assert "<progress" in r_good.text

            team_id = str(next(iter(pool.teams.keys())))

            # Team detail page + HTMX update validation error
            r_detail = await client.get(f"/teams/{team_id}", headers=auth_hdr)
            assert r_detail.status_code == 200
            assert "growth" in r_detail.text

            r_bad_edit = await client.post(
                f"/teams/{team_id}/update",
                headers=htmx_hdr,
                data={
                    "policy": "fastest",
                    "rpm": "90",
                    "budget_inr": "400",
                    "budget_tokens": "100000",
                    "cache_threshold": "1.5",
                    "cache_ttl_s": "300",
                },
            )
            assert r_bad_edit.status_code == 422
            assert "Cache threshold must be between 0.0 and 1.0." in r_bad_edit.text

            # HTMX valid edit
            r_edit = await client.post(
                f"/teams/{team_id}/update",
                headers=htmx_hdr,
                data={
                    "policy": "fastest",
                    "rpm": "90",
                    "budget_inr": "400",
                    "budget_tokens": "100000",
                    "blocked_topics": "spam",
                    "cache_threshold": "0.90",
                    "cache_ttl_s": "300",
                },
            )
            assert r_edit.status_code == 200
            assert "Settings saved and Redis auth cache cleared" in r_edit.text

            # HTMX issue key -> raw key + Copy button shown once
            r_key = await client.post(f"/teams/{team_id}/keys", headers=htmx_hdr)
            assert r_key.status_code == 200
            assert "Copy Key" in r_key.text
            assert "tmt_" in r_key.text
            key_id = str(next(iter(pool.keys.keys())))

            # HTMX revoke key
            r_rev = await client.post(f"/teams/{team_id}/keys/{key_id}/revoke", headers=htmx_hdr)
            assert r_rev.status_code == 200
            assert "Revoked key" in r_rev.text
            assert pool.keys[uuid.UUID(key_id)]["revoked"] is True


@pytest.mark.asyncio
async def test_live_team_create_issue_call_gateway_then_revoke_401_within_30s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end flow: create team in control -> issue key -> gateway 200 -> revoke -> Redis bust + 401 within 30s."""
    pool = InMemoryTeamsPool()
    redis = _AdminRedis()
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GROQ_MODELS", "openai/gpt-oss-120b")
    _setup_apps(monkeypatch, pool, redis)

    fake_now = [2000.0]
    monkeypatch.setattr("gateway.auth.time.monotonic", lambda: fake_now[0])

    auth_hdr = {"Authorization": "Bearer admin-secret"}

    async with control_app.router.lifespan_context(control_app), gateway_app.router.lifespan_context(gateway_app):
        c_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=control_app), base_url="http://control.test")
        g_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway_app), base_url="http://gateway.test")
        try:
            # 1) Create team + issue key in control
            t_resp = await c_client.post("/api/teams", headers=auth_hdr, json={"name": "live-demo", "policy": "cheapest"})
            assert t_resp.status_code == 201
            tid = t_resp.json()["id"]

            k_resp = await c_client.post(f"/api/teams/{tid}/keys", headers=auth_hdr)
            assert k_resp.status_code == 201
            key_info = k_resp.json()["key"]
            raw_key = key_info["api_key"]
            key_id = key_info["id"]
            key_hash = pool.keys[uuid.UUID(key_id)]["key_hash"]

            # 2) Call gateway /v1/chat/completions with issued key -> 200 OK (populates Redis + 30s memory)
            with respx.mock(assert_all_called=False) as mock_http:
                mock_http.post("https://api.groq.com/openai/v1/chat/completions").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-1",
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": "openai/gpt-oss-120b",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                        },
                    )
                )

                gw_resp = await g_client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "ping"}]},
                )
                assert gw_resp.status_code == 200
                assert f"auth:key:{key_hash}" in redis.kv

                # 3) Revoke key via control -> deletes Redis auth cache immediately
                rev_resp = await c_client.post(f"/api/teams/{tid}/keys/{key_id}/revoke", headers=auth_hdr)
                assert rev_resp.status_code == 200
                assert f"auth:key:{key_hash}" not in redis.kv

                # 4) Advance clock by 30.1s (in-process 30s memory cache expires) -> Redis misses (was deleted) -> Postgres sees revoked=True -> 401!
                fake_now[0] = 2030.1
                denied_resp = await g_client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "ping again"}]},
                )
                assert denied_resp.status_code == 401
                assert denied_resp.json()["error"]["code"] == "invalid_api_key"
        finally:
            await c_client.aclose()
            await g_client.aclose()
