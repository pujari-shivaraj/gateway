"""Unit tests for Step 11 (M6 evals): create_team CLI, schema/seed, scorers, FOR UPDATE SKIP LOCKED runner, mock gateway execution, matrix math, and /evals UI & API."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import asyncpg
import httpx
import pytest

from control.evals import (
    claim_next_queued_run,
    execute_claimed_run,
    process_one_queued_run,
    run_eval_loop,
    score_output,
)
from control.main import app as control_app
from control.queries import compute_eval_matrix
from gateway.auth import clear_auth_cache
from gateway.main import app as gateway_app
from gateway.prompts import clear_prompt_cache
from gateway.providers.mock import MockProvider
from gateway.router import clear_latency_stats
from gateway.traces import reset_traces_dropped
from scripts.create_team import create_team_with_key, main as create_team_cli_main
from scripts.seed import (
    REFUND_AGENT_NAME,
    REFUND_DECISION_CASES,
    REFUND_DECISION_DATASET,
    REFUND_DECISION_NAME,
    seed_eval_dataset,
    seed_prompts,
)
from shared.config import get_settings
from shared.keys import hash_api_key


ROOT_DIR = Path(__file__).resolve().parent.parent


class _Tx:
    def __init__(self, pool: "InMemoryEvalPool") -> None:
        self.pool = pool
        self.locked_runs: list[uuid.UUID] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        for rid in self.locked_runs:
            self.pool.locked_run_ids.discard(rid)
        self.locked_runs.clear()
        return False


class _Conn:
    def __init__(self, pool: "InMemoryEvalPool") -> None:
        self.pool = pool
        self._active_tx: _Tx | None = None

    def transaction(self) -> _Tx:
        tx = _Tx(self.pool)
        self._active_tx = tx
        return tx

    async def fetchrow(self, sql: str, *args):
        return await self.pool._fetchrow(sql, *args, tx=self._active_tx)

    async def fetchval(self, sql: str, *args):
        return await self.pool.fetchval(sql, *args)

    async def fetch(self, sql: str, *args):
        return await self.pool.fetch(sql, *args)

    async def execute(self, sql: str, *args):
        return await self.pool.execute(sql, *args)

    async def executemany(self, sql: str, rows):
        return await self.pool.executemany(sql, rows)


class InMemoryEvalPool:
    """In-memory Postgres stub covering teams/keys, prompts, and Step 11 eval tables."""

    def __init__(self) -> None:
        self.teams: dict[uuid.UUID, dict] = {}
        self.keys_by_hash: dict[str, dict] = {}
        self.prompts: dict[str, dict] = {}
        self.versions: list[dict] = []
        self.active: dict[uuid.UUID, uuid.UUID] = {}
        self.promoted_at: dict[uuid.UUID, datetime] = {}

        self.datasets: dict[str, dict] = {}  # keyed by dataset name
        self.cases: list[dict] = []
        self.runs: dict[uuid.UUID, dict] = {}
        self.results: list[dict] = []
        self.locked_run_ids: set[uuid.UUID] = set()
        self.claim_sql_seen: list[str] = []

    def _dataset_by_id(self, dataset_id: uuid.UUID) -> dict | None:
        for ds in self.datasets.values():
            if ds["id"] == dataset_id:
                return ds
        return None

    def _version_by_id(self, version_id: uuid.UUID) -> dict | None:
        for v in self.versions:
            if v["id"] == version_id:
                return v
        return None

    @asynccontextmanager
    async def acquire(self):
        yield _Conn(self)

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

        if "SELECT pv.version FROM active_versions av" in norm:
            pid = args[0]
            vid = self.active.get(pid)
            ver = self._version_by_id(vid) if vid else None
            return ver["version"] if ver else None

        if norm.startswith("INSERT INTO eval_datasets"):
            name, prompt_name = args
            if name in self.datasets:
                self.datasets[name]["prompt_name"] = prompt_name
                return self.datasets[name]["id"]
            did = uuid.uuid4()
            self.datasets[name] = {
                "id": did,
                "name": name,
                "prompt_name": prompt_name,
                "created_at": datetime.now(timezone.utc),
            }
            return did

        return None

    async def fetch(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "FROM eval_cases" in norm and args:
            did = args[0]
            return [dict(c) for c in self.cases if c["dataset_id"] == did]

        if "FROM eval_datasets d" in norm:
            rows = []
            for name in sorted(self.datasets.keys()):
                ds = self.datasets[name]
                case_count = sum(1 for c in self.cases if c["dataset_id"] == ds["id"])
                p = self.prompts.get(ds["prompt_name"])
                avail = sorted(
                    v["version"] for v in self.versions if p is not None and v["prompt_id"] == p["id"]
                )
                rows.append(
                    {
                        **ds,
                        "case_count": case_count,
                        "available_versions": avail,
                    }
                )
            return rows

        if "FROM eval_runs r JOIN eval_datasets d ON d.id = r.dataset_id ORDER BY" in norm:
            ordered = sorted(self.runs.values(), key=lambda r: r["created_at"], reverse=True)[:30]
            out = []
            for r in ordered:
                ds = self._dataset_by_id(r["dataset_id"])
                cnt = sum(1 for res in self.results if res["run_id"] == r["id"])
                out.append(
                    {
                        **r,
                        "dataset_name": ds["name"] if ds else "",
                        "prompt_name": ds["prompt_name"] if ds else "",
                        "result_count": cnt,
                    }
                )
            return out

        if "FROM eval_results WHERE run_id = $1" in norm and args:
            rid = args[0]
            rows = [dict(res) for res in self.results if res["run_id"] == rid]
            return sorted(rows, key=lambda r: (r["prompt_version"], r["model"]))

        return []

    async def fetchrow(self, sql: str, *args):
        return await self._fetchrow(sql, *args, tx=None)

    async def _fetchrow(self, sql: str, *args, tx: _Tx | None):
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

        if "FOR UPDATE OF r SKIP LOCKED" in norm:
            self.claim_sql_seen.append(norm)
            queued = sorted(
                (
                    r
                    for r in self.runs.values()
                    if r["status"] == "queued" and r["id"] not in self.locked_run_ids
                ),
                key=lambda r: r["created_at"],
            )
            if not queued:
                return None
            run = queued[0]
            self.locked_run_ids.add(run["id"])
            if tx is not None:
                tx.locked_runs.append(run["id"])
            ds = self._dataset_by_id(run["dataset_id"])
            return {
                "id": run["id"],
                "dataset_id": run["dataset_id"],
                "config": run["config"],
                "dataset_name": ds["name"] if ds else "",
                "prompt_name": ds["prompt_name"] if ds else "",
            }

        if norm.startswith("SELECT id, name, prompt_name FROM eval_datasets WHERE id = $1"):
            ds = self._dataset_by_id(args[0])
            return dict(ds) if ds else None

        if norm.startswith("INSERT INTO eval_runs"):
            ds_id, cfg_json = args
            rid = uuid.uuid4()
            cfg = json.loads(cfg_json) if isinstance(cfg_json, str) else cfg_json
            row = {
                "id": rid,
                "dataset_id": ds_id,
                "status": "queued",
                "config": cfg,
                "created_at": datetime.now(timezone.utc),
                "finished_at": None,
            }
            self.runs[rid] = row
            return dict(row)

        if "FROM eval_runs r JOIN eval_datasets d" in norm and "WHERE r.id = $1" in norm:
            run = self.runs.get(args[0])
            if run is None:
                return None
            ds = self._dataset_by_id(run["dataset_id"])
            p = self.prompts.get(ds["prompt_name"]) if ds else None
            vid = self.active.get(p["id"]) if p else None
            v = self._version_by_id(vid) if vid else None
            return {
                **run,
                "dataset_name": ds["name"] if ds else "",
                "prompt_name": ds["prompt_name"] if ds else "",
                "active_version": v["version"] if v else None,
            }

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
                    return {
                        "name": p["name"],
                        "version": v["version"],
                        "system_template": v["system_template"],
                        "variables": v["variables"],
                    }
            return None

        if norm.startswith("INSERT INTO active_versions"):
            pid, vid = args
            now_dt = datetime.now(timezone.utc)
            self.active[pid] = vid
            self.promoted_at[pid] = now_dt
            return {"promoted_at": now_dt}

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
            return "OK"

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
            return "OK"

        if norm.startswith("INSERT INTO active_versions"):
            pid, vid = args
            if "DO NOTHING" in norm and pid in self.active:
                return "OK"
            self.active[pid] = vid
            self.promoted_at[pid] = datetime.now(timezone.utc)
            return "OK"

        if norm.startswith("INSERT INTO eval_cases"):
            dataset_id, case_key, var_json, user_input, exp_json = args
            variables = json.loads(var_json)
            expected = json.loads(exp_json)
            for existing in self.cases:
                if existing["dataset_id"] == dataset_id and existing["case_key"] == case_key:
                    existing["variables"] = variables
                    existing["input"] = user_input
                    existing["expected"] = expected
                    existing["scorer"] = "json_field"
                    return "OK"
            self.cases.append(
                {
                    "id": uuid.uuid4(),
                    "dataset_id": dataset_id,
                    "case_key": case_key,
                    "variables": variables,
                    "input": user_input,
                    "expected": expected,
                    "scorer": "json_field",
                    "created_at": datetime.now(timezone.utc),
                }
            )
            return "OK"

        if norm.startswith("UPDATE eval_runs SET status = 'running'"):
            rid = args[0]
            if rid in self.runs:
                self.runs[rid]["status"] = "running"
            return "OK"

        if norm.startswith("UPDATE eval_runs SET status = 'done'"):
            rid = args[0]
            if rid in self.runs:
                self.runs[rid]["status"] = "done"
                self.runs[rid]["finished_at"] = datetime.now(timezone.utc)
            return "OK"

        if norm.startswith("UPDATE eval_runs SET status = 'failed'"):
            rid = args[0]
            if rid in self.runs:
                self.runs[rid]["status"] = "failed"
                self.runs[rid]["finished_at"] = datetime.now(timezone.utc)
            return "OK"

        return "OK"

    async def executemany(self, sql: str, rows):
        if "INSERT INTO eval_results" in sql:
            for row in rows:
                (
                    run_id,
                    case_id,
                    prompt_version,
                    model,
                    output,
                    score,
                    latency_ms,
                    cost_inr,
                    tokens_in,
                    tokens_out,
                    error,
                ) = row
                self.results.append(
                    {
                        "id": uuid.uuid4(),
                        "run_id": run_id,
                        "case_id": case_id,
                        "prompt_version": int(prompt_version),
                        "model": str(model),
                        "output": str(output),
                        "score": float(score),
                        "latency_ms": float(latency_ms) if latency_ms is not None else None,
                        "cost_inr": float(cost_inr),
                        "tokens_in": int(tokens_in),
                        "tokens_out": int(tokens_out),
                        "error": error,
                    }
                )

    async def close(self) -> None:
        return None


class _EvalRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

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

    async def xadd(self, *a, **kw):
        return "1-0"

    async def aclose(self) -> None:
        return None


def _setup_apps(monkeypatch: pytest.MonkeyPatch, pool: InMemoryEvalPool, redis: _EvalRedis) -> None:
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


def test_step11_env_vars_and_migration_present() -> None:
    """EVAL_RUNNER_KEY and AGENT_API_KEY exist across Settings, .env.example, render.yaml, AGENTS.md, and 007_evals.sql."""
    settings = get_settings()
    assert hasattr(settings, "EVAL_RUNNER_KEY")
    assert hasattr(settings, "AGENT_API_KEY")

    env_example = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    render_yaml = (ROOT_DIR / "render.yaml").read_text(encoding="utf-8")
    agents_md = (ROOT_DIR / "AGENTS.md").read_text(encoding="utf-8")
    migration_sql = (ROOT_DIR / "migrations" / "007_evals.sql").read_text(encoding="utf-8")

    for text in (env_example, render_yaml, agents_md):
        assert "EVAL_RUNNER_KEY" in text
        assert "AGENT_API_KEY" in text

    for table in ("eval_datasets", "eval_cases", "eval_runs", "eval_results"):
        assert table in migration_sql


@pytest.mark.asyncio
async def test_create_team_helper() -> None:
    """create_team_with_key creates a team + hashed tmt_ key and validates policy."""
    pool = InMemoryEvalPool()
    team_id, raw_key = await create_team_with_key(pool, "eval-runner", policy="mock", rpm=120)

    assert raw_key.startswith("tmt_")
    tid = uuid.UUID(team_id)
    assert pool.teams[tid]["name"] == "eval-runner"
    assert pool.teams[tid]["policy"] == "mock"
    assert pool.teams[tid]["rpm"] == 120
    assert hash_api_key(raw_key) in pool.keys_by_hash

    with pytest.raises(ValueError):
        await create_team_with_key(pool, "bad-policy", policy="unknown")


def test_create_team_cli(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """create_team.py CLI entrypoint creates team via asyncio.run and prints raw key once."""
    pool = InMemoryEvalPool()

    async def fake_pool(url: str):
        return pool

    async def noop_mig(p):
        return []

    async def noop_close(p):
        return None

    monkeypatch.setattr("scripts.create_team.create_db_pool", fake_pool)
    monkeypatch.setattr("scripts.create_team.run_migrations", noop_mig)
    monkeypatch.setattr("scripts.create_team.close_db_pool", noop_close)

    create_team_cli_main(["agent-team", "--policy", "cheapest"])
    printed = capsys.readouterr().out.strip()
    assert printed.startswith("tmt_")
    assert hash_api_key(printed) in pool.keys_by_hash


def test_scorers_exact_contains_json_field() -> None:
    """Verify exact, contains, and json_field scorers including markdown fences and mismatches."""
    # exact
    assert score_output("  Approve \n", {"value": "approve"}, "exact") == 1.0
    assert score_output("approve", "APPROVE", "exact") == 1.0
    assert score_output("deny", "approve", "exact") == 0.0

    # contains
    assert score_output("Order ORD-1001 APPROVED for ₹500", ["ord-1001", "approved"], "contains") == 1.0
    assert score_output("Order ORD-1001 denied", {"substrings": ["ORD-1001", "approved"]}, "contains") == 0.0
    assert score_output("anything", [], "contains") == 0.0

    # json_field
    assert score_output('{"decision": "escalate", "refund_inr": 2500}', {"decision": "escalate"}, "json_field") == 1.0
    fenced = '```json\n{"decision": "DENY", "refund_inr": 0}\n```'
    assert score_output(fenced, {"decision": "deny", "refund_inr": 0}, "json_field") == 1.0
    assert score_output('{"decision": "approve"}', {"decision": "deny"}, "json_field") == 0.0
    assert score_output("not json", {"decision": "approve"}, "json_field") == 0.0
    assert score_output('{"refund_inr": 100}', {"decision": "approve"}, "json_field") == 0.0

    with pytest.raises(ValueError):
        score_output("hi", "hi", "unknown")


@pytest.mark.asyncio
async def test_seed_eval_dataset_idempotent_with_12_refund_cases() -> None:
    """seed_eval_dataset idempotently seeds 'refund-decisions' with all 12 expected categories."""
    pool = InMemoryEvalPool()
    await seed_prompts(pool)
    r1 = await seed_eval_dataset(pool)
    r2 = await seed_eval_dataset(pool)

    assert r1 == {REFUND_DECISION_DATASET: 12}
    assert r2 == {REFUND_DECISION_DATASET: 12}
    assert len(pool.datasets) == 1
    assert len(pool.cases) == 12
    assert pool.datasets[REFUND_DECISION_DATASET]["prompt_name"] == REFUND_DECISION_NAME

    decisions = {c["expected"]["decision"] for c in pool.cases}
    keys = {c["case_key"] for c in pool.cases}
    assert decisions == {"approve", "deny", "escalate"}
    assert len(REFUND_DECISION_CASES) == 12
    assert any("late" in k for k in keys)
    assert any("damaged" in k for k in keys)
    assert any("on-time" in k for k in keys)
    assert any("already-refunded" in k for k in keys)
    assert any("high-value" in k for k in keys)


def test_compute_eval_matrix_accuracy_p50_and_costs() -> None:
    """compute_eval_matrix calculates accuracy %, p50 latency, average & total INR cost accurately."""
    results = [
        {"prompt_version": 1, "model": "m-a", "score": 1.0, "latency_ms": 100.0, "cost_inr": 0.001, "error": None},
        {"prompt_version": 1, "model": "m-a", "score": 0.0, "latency_ms": 200.0, "cost_inr": 0.002, "error": None},
        {"prompt_version": 1, "model": "m-a", "score": 1.0, "latency_ms": 500.0, "cost_inr": 0.003, "error": None},
        {"prompt_version": 2, "model": "m-b", "score": 1.0, "latency_ms": 40.0, "cost_inr": 0.004, "error": None},
        {"prompt_version": 2, "model": "m-b", "score": 1.0, "latency_ms": 60.0, "cost_inr": 0.006, "error": None},
        {"prompt_version": 2, "model": "m-a", "score": 0.0, "latency_ms": 10.0, "cost_inr": 0.0, "error": "HTTP 502"},
    ]

    matrix = compute_eval_matrix([1, 2], ["m-a", "m-b"], results)
    by_cell = {(c["prompt_version"], c["model"]): c for c in matrix}

    c_1a = by_cell[(1, "m-a")]
    assert c_1a["count"] == 3
    assert c_1a["accuracy_pct"] == 66.7
    assert c_1a["p50_latency_ms"] == 200.0
    assert c_1a["total_cost_inr"] == 0.006
    assert c_1a["avg_cost_inr"] == 0.002

    c_2b = by_cell[(2, "m-b")]
    assert c_2b["count"] == 2
    assert c_2b["accuracy_pct"] == 100.0
    assert c_2b["p50_latency_ms"] == 50.0  # median of 40 and 60
    assert c_2b["total_cost_inr"] == 0.01
    assert c_2b["avg_cost_inr"] == 0.005

    c_1b = by_cell[(1, "m-b")]
    assert c_1b["count"] == 0
    assert c_1b["accuracy_pct"] == 0.0

    c_2a = by_cell[(2, "m-a")]
    assert c_2a["error_count"] == 1


@pytest.mark.asyncio
async def test_runner_claims_queued_run_once_via_skip_locked() -> None:
    """claim_next_queued_run uses FOR UPDATE SKIP LOCKED and claims each run at most once."""
    pool = InMemoryEvalPool()
    await seed_prompts(pool)
    await seed_eval_dataset(pool)
    ds_id = pool.datasets[REFUND_DECISION_DATASET]["id"]

    row = await pool.fetchrow(
        "INSERT INTO eval_runs (dataset_id, status, config) VALUES ($1, 'queued', $2::jsonb) RETURNING id",
        ds_id,
        json.dumps({"versions": [1, 2], "models": ["mock-a", "mock-b"]}),
    )

    claimed_1 = await claim_next_queued_run(pool)
    claimed_2 = await claim_next_queued_run(pool)

    assert claimed_1 is not None
    assert claimed_1["id"] == row["id"]
    assert len(claimed_1["cases"]) == 12
    assert pool.runs[row["id"]]["status"] == "running"
    assert claimed_2 is None
    assert any("FOR UPDATE OF r SKIP LOCKED" in sql for sql in pool.claim_sql_seen)


@pytest.mark.asyncio
async def test_eval_runner_drives_gateway_mock_provider_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval runner executes 2 versions x 2 models against gateway MockProvider with X-Tomato-Cache: off."""
    pool = InMemoryEvalPool()
    redis = _EvalRedis()
    _, eval_key = await create_team_with_key(pool, "eval-runner", policy="mock", rpm=500)
    await seed_prompts(pool)

    monkeypatch.setenv("EVAL_RUNNER_KEY", eval_key)
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("MOCK_DELAY_MS", "0")
    _setup_apps(monkeypatch, pool, redis)

    # 1) Create a deterministic dataset whose output matches real MockProvider text
    ds_id = await pool.fetchval(
        "INSERT INTO eval_datasets (name, prompt_name) VALUES ($1, $2) RETURNING id",
        "mock-smoke-ds",
        REFUND_AGENT_NAME,
    )
    for idx in range(2):
        await pool.execute(
            "INSERT INTO eval_cases (dataset_id, case_key, variables, input, expected, scorer) VALUES ($1, $2, $3::jsonb, $4, $5::jsonb)",
            ds_id,
            f"case-{idx}",
            json.dumps({"policy": "Approve damaged or very late orders."}),
            f"Check order #{idx}",
            json.dumps({"substrings": ["Tomato mock provider"]}),
        )
    # Force case scorer to 'contains' since MockProvider returns "Tomato mock provider deterministic response."
    for c in pool.cases:
        c["scorer"] = "contains"

    run_row = await pool.fetchrow(
        "INSERT INTO eval_runs (dataset_id, status, config) VALUES ($1, 'queued', $2::jsonb) RETURNING id",
        ds_id,
        json.dumps({"versions": [1, 2], "models": ["mock-alpha", "mock-beta"]}),
    )

    seen_cache_headers: list[str] = []
    original_complete = MockProvider.complete

    async def spy_complete(self, body, model):
        return await original_complete(self, body, model)

    monkeypatch.setattr(MockProvider, "complete", spy_complete)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        base_client = httpx.AsyncClient(transport=transport, base_url="http://gateway.test")
        orig_post = base_client.post

        async def recording_post(url, **kwargs):
            hdrs = kwargs.get("headers") or {}
            seen_cache_headers.append(str(hdrs.get("X-Tomato-Cache")))
            return await orig_post(url, **kwargs)

        monkeypatch.setattr(base_client, "post", recording_post)

        claimed_id = await process_one_queued_run(
            pool,
            http_client=base_client,
            settings=get_settings(),
            pace_seconds=0.0,
        )
        await base_client.aclose()

    assert claimed_id == run_row["id"]
    assert pool.runs[run_row["id"]]["status"] == "done"
    assert len(pool.results) == 8  # 2 cases x 2 versions x 2 models
    assert seen_cache_headers == ["off"] * 8
    assert all(r["error"] is None for r in pool.results)
    assert all(r["score"] == 1.0 for r in pool.results)
    assert all((r["latency_ms"] or 0.0) >= 0.0 for r in pool.results)
    assert all(r["tokens_in"] > 0 and r["tokens_out"] > 0 for r in pool.results)


@pytest.mark.asyncio
async def test_eval_runner_refund_decisions_json_matrix_and_control_ui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run refund-decisions (2 versions x 2 models) via MockProvider returning JSON, verify /evals UI, matrix, and Promote."""
    pool = InMemoryEvalPool()
    redis = _EvalRedis()
    _, eval_key = await create_team_with_key(pool, "eval-runner", policy="mock", rpm=500)
    await seed_prompts(pool)
    await seed_eval_dataset(pool)

    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("EVAL_RUNNER_KEY", eval_key)
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("MOCK_DELAY_MS", "0")
    _setup_apps(monkeypatch, pool, redis)

    # Prevent background eval loop from racing explicit queue assertion below
    async def idle_loop(app, **kwargs):
        return None

    monkeypatch.setattr("control.main.run_eval_loop", idle_loop)

    # MockProvider emits accurate JSON when v2 stricter rules appear in system prompt, and mistakes high-value in v1
    async def decision_mock_complete(self, body: dict, model: str) -> dict:
        sys_text = str((body.get("messages") or [{}])[0].get("content", ""))
        user_text = str((body.get("messages") or [{}])[-1].get("content", ""))
        is_v2 = "2000" in sys_text and "over 45 min late" in sys_text

        decision = "deny"
        if "ORD-1001" in user_text or "ORD-1002" in user_text or "ORD-1004" in user_text or "ORD-1005" in user_text or "ORD-1006" in user_text:
            decision = "approve"
        elif "ORD-1011" in user_text or "ORD-1012" in user_text:
            decision = "escalate" if is_v2 else "approve"

        reply = json.dumps({"decision": decision, "refund_inr": 0 if decision != "approve" else 500})
        return {
            "id": f"chatcmpl-eval-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20 if model == "mock-fast" else 40, "total_tokens": 140},
        }

    monkeypatch.setattr(MockProvider, "complete", decision_mock_complete)

    ds_id = pool.datasets[REFUND_DECISION_DATASET]["id"]
    auth_hdr = {"Authorization": "Bearer admin-secret"}

    async with control_app.router.lifespan_context(control_app):
        c_transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=c_transport, base_url="http://control.test") as c_client:
            # Unauthenticated /evals redirects; unauthenticated /api/evals/runs is 401
            r_unauth_html = await c_client.get("/evals", follow_redirects=False)
            assert r_unauth_html.status_code == 303
            r_unauth_api = await c_client.post(
                "/api/evals/runs",
                json={"dataset_id": str(ds_id), "versions": [1, 2], "models": ["mock-fast", "mock-smart"]},
            )
            assert r_unauth_api.status_code == 401

            # Authenticated /evals page lists dataset and New Run form
            r_page = await c_client.get("/evals", headers=auth_hdr)
            assert r_page.status_code == 200
            assert "refund-decisions" in r_page.text
            assert "Queue Eval Run" in r_page.text

            # Submit New Run form -> creates queued run & redirects to /evals/runs/{id}
            r_form = await c_client.post(
                "/evals/runs",
                headers=auth_hdr,
                data={
                    "dataset_id": str(ds_id),
                    "versions": ["1", "2"],
                    "model_1": "mock-fast",
                    "model_2": "mock-smart",
                },
                follow_redirects=False,
            )
            assert r_form.status_code == 303
            run_location = r_form.headers["location"]
            assert run_location.startswith("/evals/runs/")
            run_uuid = uuid.UUID(run_location.rsplit("/", 1)[-1])
            assert pool.runs[run_uuid]["status"] == "queued"

            # Execute queued run against real gateway_app (mock policy)
            async with gateway_app.router.lifespan_context(gateway_app):
                g_transport = httpx.ASGITransport(app=gateway_app)
                async with httpx.AsyncClient(transport=g_transport, base_url="http://gateway.test") as g_client:
                    processed_id = await process_one_queued_run(
                        pool,
                        http_client=g_client,
                        settings=get_settings(),
                        pace_seconds=0.0,
                    )
            assert processed_id == run_uuid
            assert pool.runs[run_uuid]["status"] == "done"
            assert len(pool.results) == 48  # 12 cases x 2 versions x 2 models

            # Verify JSON API returns all 4 matrix cells filled and 12 drill-down cases
            r_detail_api = await c_client.get(f"/api/evals/runs/{run_uuid}", headers=auth_hdr)
            assert r_detail_api.status_code == 200
            detail = r_detail_api.json()
            assert detail["status"] == "done"
            assert len(detail["matrix"]) == 4
            assert len(detail["cases"]) == 12

            cells = {(c["prompt_version"], c["model"]): c for c in detail["matrix"]}
            assert cells[(1, "mock-fast")]["count"] == 12
            assert cells[(2, "mock-smart")]["count"] == 12
            assert cells[(2, "mock-smart")]["accuracy_pct"] == 100.0
            assert cells[(1, "mock-fast")]["accuracy_pct"] < 100.0

            # Verify /evals/runs/{id} HTML renders matrix, case keys, and Promote button
            r_detail_html = await c_client.get(run_location, headers=auth_hdr)
            assert r_detail_html.status_code == 200
            assert "100.0%" in r_detail_html.text
            assert "Promote this version (v2)" in r_detail_html.text
            assert "high-value-damaged" in r_detail_html.text

            # Promote v2 directly from run detail page -> promotes and redirects back cleanly
            r_promote = await c_client.post(
                f"/prompts/{REFUND_DECISION_NAME}/promote",
                headers=auth_hdr,
                data={"version": "2", "redirect_to": run_location},
                follow_redirects=False,
            )
            assert r_promote.status_code == 303
            assert r_promote.headers["location"].startswith(f"{run_location}?msg=")

            # Confirm active version updated to v2
            r_detail_after = await c_client.get(f"/api/evals/runs/{run_uuid}", headers=auth_hdr)
            assert r_detail_after.json()["active_version"] == 2


@pytest.mark.asyncio
async def test_eval_run_without_key_marks_failed_and_loop_claims_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing EVAL_RUNNER_KEY fails cleanly, and run_eval_loop drains queued runs when stop_event triggers."""
    pool = InMemoryEvalPool()
    await seed_prompts(pool)
    await seed_eval_dataset(pool)
    ds_id = pool.datasets[REFUND_DECISION_DATASET]["id"]

    monkeypatch.setenv("EVAL_RUNNER_KEY", "")
    get_settings.cache_clear()

    row = await pool.fetchrow(
        "INSERT INTO eval_runs (dataset_id, status, config) VALUES ($1, 'queued', $2::jsonb) RETURNING id",
        ds_id,
        json.dumps({"versions": [1], "models": ["mock"]}),
    )

    class _DummyApp:
        class _State:
            pass

        def __init__(self):
            self.state = self._State()

    dummy = _DummyApp()
    dummy.state.db_pool = pool
    dummy.state.eval_http_client = httpx.AsyncClient()
    dummy.state.settings = get_settings()
    stop_event = asyncio.Event()

    async def stop_soon():
        await asyncio.sleep(0.05)
        stop_event.set()

    await asyncio.gather(
        run_eval_loop(dummy, poll_interval_s=0.01, stop_event=stop_event),
        stop_soon(),
    )
    await dummy.state.eval_http_client.aclose()

    assert pool.runs[row["id"]]["status"] == "failed"
    assert pool.runs[row["id"]]["finished_at"] is not None


@pytest.mark.asyncio
async def test_eval_loop_uses_long_fallback_and_wakes_immediately_on_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_eval_loop defaults to 1800s idle fallback (Neon sleep) and wakes instantly via wake_event."""
    from control.evals import POLL_INTERVAL_SECONDS

    assert POLL_INTERVAL_SECONDS == 1800.0

    pool = InMemoryEvalPool()
    await seed_prompts(pool)
    await seed_eval_dataset(pool)
    ds_id = pool.datasets[REFUND_DECISION_DATASET]["id"]
    monkeypatch.setenv("EVAL_RUNNER_KEY", "")
    get_settings.cache_clear()

    class _DummyApp:
        class _State:
            pass

        def __init__(self):
            self.state = self._State()

    dummy = _DummyApp()
    dummy.state.db_pool = pool
    dummy.state.eval_http_client = httpx.AsyncClient()
    dummy.state.settings = get_settings()
    stop_event = asyncio.Event()
    wake_event = asyncio.Event()

    async def trigger_then_stop():
        await asyncio.sleep(0.05)
        row = await pool.fetchrow(
            "INSERT INTO eval_runs (dataset_id, status, config) VALUES ($1, 'queued', $2::jsonb) RETURNING id",
            ds_id,
            json.dumps({"versions": [1], "models": ["mock"]}),
        )
        wake_event.set()
        await asyncio.sleep(0.1)
        stop_event.set()
        return row["id"]

    _loop_res, created_id = await asyncio.gather(
        run_eval_loop(dummy, poll_interval_s=60.0, stop_event=stop_event, wake_event=wake_event),
        trigger_then_stop(),
    )
    await dummy.state.eval_http_client.aclose()

    assert pool.runs[created_id]["status"] == "failed"
