"""Postgres analytics and trace detail queries for the control dashboard (off the hot path)."""

from datetime import datetime, timedelta, timezone
import difflib
import json
import logging
import statistics
from typing import Any
from uuid import UUID

import asyncpg
from redis.exceptions import RedisError

from shared.breaker import CircuitBreaker
from shared.catalog import build_catalog
from shared.config import Settings
from shared.db import fetch_with_retry, fetchrow_with_retry
from shared.keys import generate_api_key
from shared.templates import extract_variables
from shared.time_utils import IST_TIMEZONE_NAME, resolve_spend_range

logger = logging.getLogger(__name__)

WINDOW_SPECS: dict[str, tuple[timedelta, str]] = {
    "1h": (timedelta(hours=1), "minute"),
    "24h": (timedelta(hours=24), "hour"),
    "7d": (timedelta(days=7), "day"),
}

SUMMARY_SQL = """
SELECT
    COUNT(*)::int AS request_count,
    COALESCE(
        percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms)
            FILTER (WHERE latency_ms IS NOT NULL),
        0
    )::float8 AS p50_latency_ms,
    COALESCE(
        percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
            FILTER (WHERE latency_ms IS NOT NULL),
        0
    )::float8 AS p95_latency_ms,
    COALESCE(
        percentile_cont(0.95) WITHIN GROUP (ORDER BY overhead_ms)
            FILTER (WHERE overhead_ms IS NOT NULL),
        0
    )::float8 AS p95_overhead_ms,
    COALESCE(
        COUNT(*) FILTER (WHERE status_code >= 400)::float8 / NULLIF(COUNT(*), 0),
        0.0
    )::float8 AS error_rate,
    COALESCE(
        COUNT(*) FILTER (WHERE cache_hit IS TRUE)::float8
            / NULLIF(COUNT(*) FILTER (WHERE cache_hit IS NOT NULL), 0),
        0.0
    )::float8 AS cache_hit_rate,
    COALESCE(SUM(fallbacks), 0)::int AS fallback_count,
    ROUND(COALESCE(SUM(cost_inr), 0)::numeric, 6)::float8 AS total_spend_inr
FROM traces
WHERE ts >= NOW() - $1::interval
"""

SPEND_BY_TEAM_SQL = """
SELECT
    COALESCE(t.name, tr.team_id::text, 'unauthenticated') AS team_name,
    tr.team_id::text AS team_id,
    ROUND(COALESCE(SUM(tr.cost_inr), 0)::numeric, 6)::float8 AS spend_inr,
    COUNT(*)::int AS request_count,
    COUNT(*) FILTER (WHERE tr.cache_hit IS TRUE)::int AS cache_hits,
    COUNT(*) FILTER (WHERE tr.cache_hit IS NOT NULL)::int AS cache_eligible,
    COALESCE(
        COUNT(*) FILTER (WHERE tr.cache_hit IS TRUE)::float8
            / NULLIF(COUNT(*) FILTER (WHERE tr.cache_hit IS NOT NULL), 0),
        0.0
    )::float8 AS cache_hit_rate
FROM traces tr
LEFT JOIN teams t ON tr.team_id = t.id
WHERE tr.ts >= NOW() - $1::interval
GROUP BY COALESCE(t.name, tr.team_id::text, 'unauthenticated'), tr.team_id
ORDER BY spend_inr DESC, team_name ASC
LIMIT 20
"""

REQUESTS_OVER_TIME_SQL = """
SELECT
    date_trunc($2, ts) AS bucket,
    COUNT(*)::int AS requests,
    COUNT(*) FILTER (WHERE status_code >= 400)::int AS errors
FROM traces
WHERE ts >= NOW() - $1::interval
GROUP BY bucket
ORDER BY bucket ASC
"""

TRACE_DETAIL_SQL = """
SELECT
    tr.*,
    COALESCE(t.name, tr.team_id::text, 'unauthenticated') AS team_name
FROM traces tr
LEFT JOIN teams t ON tr.team_id = t.id
WHERE tr.request_id = $1
"""

FILTER_OPTIONS_TEAMS_SQL = """
SELECT DISTINCT
    tr.team_id::text AS team_id,
    COALESCE(t.name, tr.team_id::text, 'unauthenticated') AS team_name
FROM traces tr
LEFT JOIN teams t ON tr.team_id = t.id
ORDER BY team_name ASC
LIMIT 50
"""

FILTER_OPTIONS_PROVIDERS_SQL = """
SELECT DISTINCT provider
FROM traces
WHERE provider IS NOT NULL AND provider <> ''
ORDER BY provider ASC
"""


def normalize_window(raw_window: str | None) -> str:
    """Normalize window strings ('1h', '1 h', '24h', '7d') to canonical keys."""
    if not raw_window:
        return "24h"
    compact = raw_window.strip().lower().replace(" ", "")
    if compact not in WINDOW_SPECS:
        raise ValueError(f"Unsupported window '{raw_window}'. Expected 1h, 24h, or 7d.")
    return compact


def _parse_json_field(val: Any) -> dict[str, int]:
    if isinstance(val, dict):
        return {str(k): int(v) for k, v in val.items()}
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, dict):
                return {str(k): int(v) for k, v in parsed.items()}
        except ValueError:
            pass
    return {}


def _serialize_trace_row(row: Any) -> dict[str, Any]:
    """Convert an asyncpg trace record into a JSON-safe dictionary."""
    data = dict(row)
    ts = data.get("ts")
    if isinstance(ts, datetime):
        data["ts"] = ts.isoformat()
    for uuid_key in ("team_id", "key_id"):
        if data.get(uuid_key) is not None:
            data[uuid_key] = str(data[uuid_key])
    if data.get("cost_inr") is not None:
        data["cost_inr"] = float(data["cost_inr"])
    for float_key in ("latency_ms", "ttft_ms", "provider_ms", "overhead_ms"):
        if data.get(float_key) is not None:
            data[float_key] = float(data[float_key])
    data["redactions"] = _parse_json_field(data.get("redactions"))
    return data


def build_recent_traces_query(
    interval: timedelta,
    *,
    team_filter: str | None = None,
    provider_filter: str | None = None,
    status_filter: str | None = None,
) -> tuple[str, list[Any]]:
    """Build parameterized SQL and args for latest 50 traces with optional team/provider/status filters."""
    clauses = ["tr.ts >= NOW() - $1::interval"]
    params: list[Any] = [interval]

    clean_team = (team_filter or "").strip()
    if clean_team:
        if clean_team == "unauthenticated":
            clauses.append("tr.team_id IS NULL")
        else:
            params.append(clean_team)
            idx = len(params)
            clauses.append(f"(tr.team_id::text = ${idx} OR COALESCE(t.name, '') = ${idx})")

    clean_provider = (provider_filter or "").strip().lower()
    if clean_provider:
        params.append(clean_provider)
        idx = len(params)
        clauses.append(f"LOWER(tr.provider) = ${idx}")

    clean_status = (status_filter or "").strip().lower()
    if clean_status:
        if clean_status == "ok":
            clauses.append("tr.status_code < 400")
        elif clean_status == "error":
            clauses.append("tr.status_code >= 400")
        elif clean_status.isdigit():
            params.append(int(clean_status))
            idx = len(params)
            clauses.append(f"tr.status_code = ${idx}")

    where_sql = " AND ".join(clauses)
    sql = f"""
    SELECT
        tr.request_id, tr.ts, tr.team_id, tr.key_id, tr.session_id, tr.policy,
        tr.model_requested, tr.provider, tr.model_used, tr.status_code, tr.error_code,
        tr.stream, tr.tokens_in, tr.tokens_out, tr.usage_estimated, tr.cost_inr,
        tr.latency_ms, tr.ttft_ms, tr.provider_ms, tr.overhead_ms, tr.cache_hit,
        tr.fallbacks, tr.chaos, tr.redactions, tr.schema_repaired,
        tr.prompt_name, tr.prompt_version, tr.prompt_preview, tr.response_preview,
        COALESCE(t.name, tr.team_id::text, 'unauthenticated') AS team_name
    FROM traces tr
    LEFT JOIN teams t ON tr.team_id = t.id
    WHERE {where_sql}
    ORDER BY tr.ts DESC
    LIMIT 50
    """
    return sql, params


async def fetch_dashboard_data(
    pool,
    *,
    window: str = "24h",
    team_filter: str | None = None,
    provider_filter: str | None = None,
    status_filter: str | None = None,
) -> dict[str, Any]:
    """Query aggregate KPIs, charts, filter choices, and latest 50 traces for /dashboard and /api/metrics."""
    canon_window = normalize_window(window)
    interval, trunc = WINDOW_SPECS[canon_window]

    summary_row = await fetchrow_with_retry(pool, SUMMARY_SQL, interval)
    summary = dict(summary_row) if summary_row is not None else {}

    spend_rows = await fetch_with_retry(pool, SPEND_BY_TEAM_SQL, interval)
    spend_by_team = []
    for raw_r in spend_rows:
        r = dict(raw_r)
        hits = int(r.get("cache_hits") or 0)
        eligible = int(r.get("cache_eligible") or 0)
        rate = (
            float(r["cache_hit_rate"])
            if r.get("cache_hit_rate") is not None
            else (round(hits / eligible, 4) if eligible > 0 else 0.0)
        )
        spend_by_team.append(
            {
                "team_name": str(r["team_name"]),
                "team_id": str(r["team_id"]) if r.get("team_id") is not None else None,
                "spend_inr": float(r.get("spend_inr") or 0.0),
                "request_count": int(r.get("request_count") or 0),
                "cache_hits": hits,
                "cache_eligible": eligible,
                "cache_hit_rate": round(rate, 4),
            }
        )

    series_rows = await fetch_with_retry(pool, REQUESTS_OVER_TIME_SQL, interval, trunc)
    requests_over_time = [
        {
            "bucket": (
                r["bucket"].isoformat()
                if isinstance(r["bucket"], datetime)
                else str(r["bucket"])
            ),
            "requests": int(r["requests"] or 0),
            "errors": int(r["errors"] or 0),
        }
        for r in series_rows
    ]

    traces_sql, traces_params = build_recent_traces_query(
        interval,
        team_filter=team_filter,
        provider_filter=provider_filter,
        status_filter=status_filter,
    )
    trace_rows = await fetch_with_retry(pool, traces_sql, *traces_params)
    traces = [_serialize_trace_row(r) for r in trace_rows]

    team_opt_rows = await fetch_with_retry(pool, FILTER_OPTIONS_TEAMS_SQL)
    provider_opt_rows = await fetch_with_retry(pool, FILTER_OPTIONS_PROVIDERS_SQL)

    return {
        "window": canon_window,
        "request_count": int(summary.get("request_count") or 0),
        "p50_latency_ms": round(float(summary.get("p50_latency_ms") or 0.0), 2),
        "p95_latency_ms": round(float(summary.get("p95_latency_ms") or 0.0), 2),
        "p95_overhead_ms": round(float(summary.get("p95_overhead_ms") or 0.0), 2),
        "error_rate": round(float(summary.get("error_rate") or 0.0), 4),
        "cache_hit_rate": round(float(summary.get("cache_hit_rate") or 0.0), 4),
        "fallback_count": int(summary.get("fallback_count") or 0),
        "total_spend_inr": round(float(summary.get("total_spend_inr") or 0.0), 6),
        "spend_by_team": spend_by_team,
        "requests_over_time": requests_over_time,
        "traces": traces,
        "filter_options": {
            "teams": [
                {
                    "value": str(r["team_id"]) if r["team_id"] is not None else "unauthenticated",
                    "label": str(r["team_name"]),
                }
                for r in team_opt_rows
            ],
            "providers": [str(r["provider"]) for r in provider_opt_rows],
        },
    }


async def fetch_trace_detail(pool, request_id: str) -> dict[str, Any] | None:
    """Fetch a single trace record by request_id or return None."""
    row = await fetchrow_with_retry(pool, TRACE_DETAIL_SQL, request_id)
    if row is None:
        return None
    return _serialize_trace_row(row)


VALID_TEAM_POLICIES = ("cheapest", "fastest", "best_quality")

LIST_TEAMS_SQL = """
SELECT
    t.id,
    t.name,
    t.policy,
    t.rpm,
    t.budget_inr,
    t.budget_tokens,
    t.blocked_topics,
    t.cache_threshold,
    t.cache_ttl_s,
    t.created_at,
    COUNT(DISTINCT k.id) FILTER (WHERE k.id IS NOT NULL AND NOT k.revoked)::int AS active_keys,
    COUNT(DISTINCT k.id) FILTER (WHERE k.id IS NOT NULL)::int AS total_keys,
    COALESCE(tr_m.spend_inr, 0)::float8 AS pg_spend_inr,
    COALESCE(tr_m.spend_tokens, 0)::bigint AS pg_spend_tokens
FROM teams t
LEFT JOIN api_keys k ON k.team_id = t.id
LEFT JOIN (
    SELECT
        team_id,
        COALESCE(SUM(cost_inr), 0) AS spend_inr,
        COALESCE(SUM(tokens_in + tokens_out), 0) AS spend_tokens
    FROM traces
    WHERE ts >= date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
    GROUP BY team_id
) tr_m ON tr_m.team_id = t.id
GROUP BY
    t.id, t.name, t.policy, t.rpm, t.budget_inr, t.budget_tokens,
    t.blocked_topics, t.cache_threshold, t.cache_ttl_s, t.created_at,
    tr_m.spend_inr, tr_m.spend_tokens
ORDER BY t.created_at DESC, t.name ASC
"""

FETCH_TEAM_BY_ID_SQL = """
SELECT
    t.id,
    t.name,
    t.policy,
    t.rpm,
    t.budget_inr,
    t.budget_tokens,
    t.blocked_topics,
    t.cache_threshold,
    t.cache_ttl_s,
    t.created_at,
    COALESCE(tr_m.spend_inr, 0)::float8 AS pg_spend_inr,
    COALESCE(tr_m.spend_tokens, 0)::bigint AS pg_spend_tokens
FROM teams t
LEFT JOIN (
    SELECT
        team_id,
        COALESCE(SUM(cost_inr), 0) AS spend_inr,
        COALESCE(SUM(tokens_in + tokens_out), 0) AS spend_tokens
    FROM traces
    WHERE team_id = $1
      AND ts >= date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
    GROUP BY team_id
) tr_m ON tr_m.team_id = t.id
WHERE t.id = $1
"""


def _serialize_team_row(data: dict[str, Any]) -> dict[str, Any]:
    """Convert an asyncpg team row into a clean JSON-safe dictionary."""
    return {
        "id": str(data["id"]),
        "name": str(data["name"]),
        "policy": str(data["policy"]),
        "rpm": int(data["rpm"]),
        "budget_inr": round(float(data["budget_inr"]), 6),
        "budget_tokens": int(data["budget_tokens"]),
        "blocked_topics": [str(x) for x in (data.get("blocked_topics") or [])],
        "cache_threshold": round(float(data["cache_threshold"]), 4),
        "cache_ttl_s": int(data["cache_ttl_s"]),
        "created_at": data["created_at"].isoformat() if isinstance(data.get("created_at"), datetime) else data.get("created_at"),
    }


def _attach_usage_metrics(
    team_dict: dict[str, Any],
    *,
    spend_inr: float,
    spend_tokens: int,
    active_keys: int | None = None,
    total_keys: int | None = None,
) -> dict[str, Any]:
    budget_inr = float(team_dict["budget_inr"])
    budget_tokens = int(team_dict["budget_tokens"])
    inr_pct = min(100.0, round((spend_inr / budget_inr) * 100.0, 1)) if budget_inr > 0 else (100.0 if spend_inr > 0 else 0.0)
    tok_pct = min(100.0, round((spend_tokens / budget_tokens) * 100.0, 1)) if budget_tokens > 0 else (100.0 if spend_tokens > 0 else 0.0)
    out = {
        **team_dict,
        "spend_inr": round(spend_inr, 6),
        "spend_tokens": int(spend_tokens),
        "spend_inr_pct": inr_pct,
        "spend_tokens_pct": tok_pct,
    }
    if active_keys is not None:
        out["active_keys"] = int(active_keys)
    if total_keys is not None:
        out["total_keys"] = int(total_keys)
    return out


async def _fetch_redis_monthly_usage(
    redis_client,
    team_ids: list[str],
) -> dict[str, tuple[float, int]]:
    """Fetch current UTC month INR spend and tokens per team in one Redis pipeline."""
    if redis_client is None or not team_ids:
        return {}
    yyyymm = datetime.now(timezone.utc).strftime("%Y%m")
    try:
        async with redis_client.pipeline(transaction=False) as pipe:
            for tid in team_ids:
                pipe.get(f"spend_inr:{tid}:{yyyymm}")
                pipe.get(f"tokens:{tid}:{yyyymm}")
            raw_vals = await pipe.execute()
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Redis monthly spend lookup skipped (%s)", type(exc).__name__)
        return {}

    usage: dict[str, tuple[float, int]] = {}
    for idx, tid in enumerate(team_ids):
        raw_inr = raw_vals[idx * 2] if idx * 2 < len(raw_vals) else None
        raw_tok = raw_vals[idx * 2 + 1] if idx * 2 + 1 < len(raw_vals) else None
        try:
            inr_val = float(raw_inr) if raw_inr is not None else 0.0
        except (TypeError, ValueError):
            inr_val = 0.0
        try:
            tok_val = int(float(raw_tok)) if raw_tok is not None else 0
        except (TypeError, ValueError):
            tok_val = 0
        usage[tid] = (inr_val, tok_val)
    return usage


async def list_teams_with_usage(pool, redis_client=None) -> list[dict[str, Any]]:
    """List all teams with current UTC month INR/token spend vs budget and key counts."""
    rows = await fetch_with_retry(pool, LIST_TEAMS_SQL)
    raw_rows = [dict(r) for r in rows]
    team_ids = [str(r["id"]) for r in raw_rows]
    redis_usage = await _fetch_redis_monthly_usage(redis_client, team_ids)

    teams_out: list[dict[str, Any]] = []
    for r in raw_rows:
        base = _serialize_team_row(r)
        tid = base["id"]
        pg_inr = float(r.get("pg_spend_inr") or 0.0)
        pg_tok = int(r.get("pg_spend_tokens") or 0)
        rd_inr, rd_tok = redis_usage.get(tid, (0.0, 0))
        teams_out.append(
            _attach_usage_metrics(
                base,
                spend_inr=max(pg_inr, rd_inr),
                spend_tokens=max(pg_tok, rd_tok),
                active_keys=int(r.get("active_keys") or 0),
                total_keys=int(r.get("total_keys") or 0),
            )
        )
    return teams_out


async def create_team_record(
    pool,
    *,
    name: str,
    policy: str = "cheapest",
    rpm: int = 60,
    budget_inr: float = 1000.0,
    budget_tokens: int = 2_000_000,
    blocked_topics: list[str] | None = None,
    cache_threshold: float = 0.95,
    cache_ttl_s: int = 3600,
) -> dict[str, Any]:
    """Insert a new team record and return its serialized config with zero initial spend."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Team name is required.")
    if policy not in VALID_TEAM_POLICIES:
        raise ValueError(f"Policy must be one of {VALID_TEAM_POLICIES}.")
    clean_topics = [t.strip() for t in (blocked_topics or []) if t.strip()]

    row = await fetchrow_with_retry(
        pool,
        """
        INSERT INTO teams (
            name, policy, rpm, budget_inr, budget_tokens,
            blocked_topics, cache_threshold, cache_ttl_s
        )
        VALUES ($1, $2, $3, $4, $5, $6::text[], $7, $8)
        RETURNING
            id, name, policy, rpm, budget_inr, budget_tokens,
            blocked_topics, cache_threshold, cache_ttl_s, created_at
        """,
        clean_name,
        policy,
        int(rpm),
        float(budget_inr),
        int(budget_tokens),
        clean_topics,
        float(cache_threshold),
        int(cache_ttl_s),
    )
    base = _serialize_team_row(dict(row))
    return _attach_usage_metrics(
        base,
        spend_inr=0.0,
        spend_tokens=0,
        active_keys=0,
        total_keys=0,
    )


async def fetch_team_detail(
    pool,
    team_id: UUID,
    redis_client=None,
) -> dict[str, Any] | None:
    """Return one team with monthly usage and its API keys (by prefix only, never hash)."""
    row = await fetchrow_with_retry(pool, FETCH_TEAM_BY_ID_SQL, team_id)
    if row is None:
        return None
    r = dict(row)
    base = _serialize_team_row(r)
    redis_usage = await _fetch_redis_monthly_usage(redis_client, [base["id"]])
    pg_inr = float(r.get("pg_spend_inr") or 0.0)
    pg_tok = int(r.get("pg_spend_tokens") or 0)
    rd_inr, rd_tok = redis_usage.get(base["id"], (0.0, 0))

    key_rows = await fetch_with_retry(
        pool,
        """
        SELECT id, team_id, key_prefix, revoked, created_at
        FROM api_keys
        WHERE team_id = $1
        ORDER BY created_at DESC
        """,
        team_id,
    )
    keys_out = []
    for raw_k in key_rows:
        kd = dict(raw_k)
        keys_out.append(
            {
                "id": str(kd["id"]),
                "team_id": str(kd["team_id"]),
                "key_prefix": str(kd["key_prefix"]),
                "revoked": bool(kd["revoked"]),
                "created_at": kd["created_at"].isoformat() if isinstance(kd.get("created_at"), datetime) else kd.get("created_at"),
            }
        )

    active_count = sum(1 for k in keys_out if not k["revoked"])
    detail = _attach_usage_metrics(
        base,
        spend_inr=max(pg_inr, rd_inr),
        spend_tokens=max(pg_tok, rd_tok),
        active_keys=active_count,
        total_keys=len(keys_out),
    )
    detail["keys"] = keys_out
    return detail


async def update_team_settings(
    pool,
    team_id: UUID,
    *,
    policy: str | None = None,
    rpm: int | None = None,
    budget_inr: float | None = None,
    budget_tokens: int | None = None,
    blocked_topics: list[str] | None = None,
    cache_threshold: float | None = None,
    cache_ttl_s: int | None = None,
) -> dict[str, Any] | None:
    """Update team policy, limits, guardrails, and/or cache config and return serialized team."""
    updates: list[str] = []
    params: list[Any] = []

    if policy is not None:
        if policy not in VALID_TEAM_POLICIES:
            raise ValueError(f"Policy must be one of {VALID_TEAM_POLICIES}.")
        params.append(policy)
        updates.append(f"policy = ${len(params)}")
    if rpm is not None:
        params.append(int(rpm))
        updates.append(f"rpm = ${len(params)}")
    if budget_inr is not None:
        params.append(float(budget_inr))
        updates.append(f"budget_inr = ${len(params)}")
    if budget_tokens is not None:
        params.append(int(budget_tokens))
        updates.append(f"budget_tokens = ${len(params)}")
    if blocked_topics is not None:
        clean_topics = [t.strip() for t in blocked_topics if t.strip()]
        params.append(clean_topics)
        updates.append(f"blocked_topics = ${len(params)}::text[]")
    if cache_threshold is not None:
        params.append(float(cache_threshold))
        updates.append(f"cache_threshold = ${len(params)}")
    if cache_ttl_s is not None:
        params.append(int(cache_ttl_s))
        updates.append(f"cache_ttl_s = ${len(params)}")

    if not updates:
        raise ValueError("At least one team field must be provided.")

    params.append(team_id)
    sql = f"""
    UPDATE teams
    SET {', '.join(updates)}
    WHERE id = ${len(params)}
    RETURNING
        id, name, policy, rpm, budget_inr, budget_tokens,
        blocked_topics, cache_threshold, cache_ttl_s, created_at
    """
    row = await fetchrow_with_retry(pool, sql, *params)
    if row is None:
        return None
    return _serialize_team_row(dict(row))


async def update_team_cache_settings(
    pool,
    team_id: UUID,
    *,
    cache_threshold: float | None = None,
    cache_ttl_s: int | None = None,
) -> dict[str, Any] | None:
    """Update team.cache_threshold and/or team.cache_ttl_s and return updated team metadata."""
    if cache_threshold is None and cache_ttl_s is None:
        raise ValueError("At least one field (cache_threshold or cache_ttl_s) is required.")
    return await update_team_settings(
        pool,
        team_id,
        cache_threshold=cache_threshold,
        cache_ttl_s=cache_ttl_s,
    )


async def issue_team_api_key(pool, team_id: UUID) -> dict[str, Any] | None:
    """Generate and persist a hashed tmt_ key for team_id, returning the raw key once."""
    team_row = await fetchrow_with_retry(pool, "SELECT id FROM teams WHERE id = $1", team_id)
    if team_row is None:
        return None
    raw_key, key_prefix, key_hash = generate_api_key()
    row = await fetchrow_with_retry(
        pool,
        """
        INSERT INTO api_keys (team_id, key_prefix, key_hash)
        VALUES ($1, $2, $3)
        RETURNING id, team_id, key_prefix, revoked, created_at
        """,
        team_id,
        key_prefix,
        key_hash,
    )
    kd = dict(row)
    return {
        "id": str(kd["id"]),
        "team_id": str(kd["team_id"]),
        "key_prefix": str(kd["key_prefix"]),
        "revoked": bool(kd["revoked"]),
        "created_at": kd["created_at"].isoformat() if isinstance(kd.get("created_at"), datetime) else kd.get("created_at"),
        "api_key": raw_key,
    }


async def revoke_team_api_key(
    pool,
    team_id: UUID,
    key_id: UUID,
) -> tuple[dict[str, Any], str] | None:
    """Mark api_keys.revoked = TRUE and return (serialized_key, key_hash) for Redis invalidation."""
    row = await fetchrow_with_retry(
        pool,
        """
        UPDATE api_keys
        SET revoked = TRUE
        WHERE id = $1 AND team_id = $2
        RETURNING id, team_id, key_prefix, key_hash, revoked, created_at
        """,
        key_id,
        team_id,
    )
    if row is None:
        return None
    kd = dict(row)
    return (
        {
            "id": str(kd["id"]),
            "team_id": str(kd["team_id"]),
            "key_prefix": str(kd["key_prefix"]),
            "revoked": bool(kd["revoked"]),
            "created_at": kd["created_at"].isoformat() if isinstance(kd.get("created_at"), datetime) else kd.get("created_at"),
        },
        str(kd["key_hash"]),
    )


async def fetch_active_key_hashes_for_team(pool, team_id: UUID) -> list[str]:
    """Return all key_hash values for a team so Redis auth caches can be invalidated."""
    rows = await fetch_with_retry(
        pool,
        "SELECT key_hash FROM api_keys WHERE team_id = $1",
        team_id,
    )
    return [str(r["key_hash"]) for r in rows]


class DuplicatePromptError(ValueError):
    """Raised when attempting to create a prompt whose name already exists."""


LIST_PROMPTS_SQL = """
SELECT
    p.id,
    p.name,
    p.description,
    p.created_at,
    pv_act.version AS active_version,
    av.promoted_at
FROM prompts p
LEFT JOIN active_versions av ON av.prompt_id = p.id
LEFT JOIN prompt_versions pv_act ON pv_act.id = av.version_id
ORDER BY p.name ASC
"""

LIST_PROMPT_VERSIONS_SQL = """
SELECT
    id,
    prompt_id,
    version,
    system_template,
    variables,
    note,
    created_at
FROM prompt_versions
ORDER BY prompt_id, version ASC
"""


def _build_template_diff(prev_text: str, curr_text: str, prev_ver: int, curr_ver: int) -> list[dict[str, str]]:
    """Compute a simple line-level diff list between consecutive prompt versions."""
    lines = list(
        difflib.unified_diff(
            prev_text.splitlines(),
            curr_text.splitlines(),
            fromfile=f"v{prev_ver}",
            tofile=f"v{curr_ver}",
            lineterm="",
            n=2,
        )
    )
    out: list[dict[str, str]] = []
    for line in lines:
        if line.startswith("---") or line.startswith("+++") or line.startswith("@@"):
            kind = "hdr"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        else:
            kind = "ctx"
        out.append({"kind": kind, "text": line})
    return out


async def list_prompts_with_versions(pool) -> list[dict[str, Any]]:
    """Return every prompt with its ordered versions, active flag, and consecutive diffs."""
    prompt_rows = await fetch_with_retry(pool, LIST_PROMPTS_SQL)
    version_rows = await fetch_with_retry(pool, LIST_PROMPT_VERSIONS_SQL)

    versions_by_prompt: dict[str, list[dict[str, Any]]] = {}
    for raw_v in version_rows:
        v = dict(raw_v)
        pid = str(v["prompt_id"])
        versions_by_prompt.setdefault(pid, []).append(
            {
                "id": str(v["id"]),
                "prompt_id": pid,
                "version": int(v["version"]),
                "system_template": str(v["system_template"]),
                "variables": list(v.get("variables") or []),
                "note": str(v.get("note") or ""),
                "created_at": v["created_at"].isoformat() if isinstance(v.get("created_at"), datetime) else v.get("created_at"),
            }
        )

    prompts_out: list[dict[str, Any]] = []
    for raw_p in prompt_rows:
        p = dict(raw_p)
        pid = str(p["id"])
        active_ver = int(p["active_version"]) if p.get("active_version") is not None else None
        p_versions = versions_by_prompt.get(pid, [])
        diffs: list[dict[str, Any]] = []
        for idx, ver in enumerate(p_versions):
            ver["is_active"] = active_ver is not None and ver["version"] == active_ver
            if idx > 0:
                prev = p_versions[idx - 1]
                diffs.append(
                    {
                        "from_version": prev["version"],
                        "to_version": ver["version"],
                        "lines": _build_template_diff(
                            prev["system_template"],
                            ver["system_template"],
                            prev["version"],
                            ver["version"],
                        ),
                    }
                )

        prompts_out.append(
            {
                "id": pid,
                "name": str(p["name"]),
                "description": str(p.get("description") or ""),
                "created_at": p["created_at"].isoformat() if isinstance(p.get("created_at"), datetime) else p.get("created_at"),
                "active_version": active_ver,
                "promoted_at": p["promoted_at"].isoformat() if isinstance(p.get("promoted_at"), datetime) else p.get("promoted_at"),
                "versions": p_versions,
                "diffs": diffs,
            }
        )
    return prompts_out


async def create_prompt_record(
    pool,
    *,
    name: str,
    description: str = "",
    system_template: str | None = None,
    variables: list[str] | None = None,
    note: str = "",
    activate: bool = False,
) -> dict[str, Any]:
    """Create a prompt (and optional initial v1) in Postgres."""
    clean_name = name.strip()
    async with pool.acquire() as conn:
        async with conn.transaction():
            try:
                p_row = await conn.fetchrow(
                    """
                    INSERT INTO prompts (name, description)
                    VALUES ($1, $2)
                    RETURNING id, name, description, created_at
                    """,
                    clean_name,
                    description.strip(),
                )
            except asyncpg.UniqueViolationError as exc:
                raise DuplicatePromptError(f"Prompt '{clean_name}' already exists.") from exc

            p_data = dict(p_row)
            prompt_id = p_data["id"]
            versions_out: list[dict[str, Any]] = []
            active_ver: int | None = None

            if system_template is not None:
                vars_list = variables if variables is not None else extract_variables(system_template)
                v_row = await conn.fetchrow(
                    """
                    INSERT INTO prompt_versions (prompt_id, version, system_template, variables, note)
                    VALUES ($1, 1, $2, $3::text[], $4)
                    RETURNING id, prompt_id, version, system_template, variables, note, created_at
                    """,
                    prompt_id,
                    system_template,
                    vars_list,
                    note.strip(),
                )
                v_data = dict(v_row)
                if activate:
                    await conn.execute(
                        """
                        INSERT INTO active_versions (prompt_id, version_id)
                        VALUES ($1, $2)
                        ON CONFLICT (prompt_id) DO UPDATE
                        SET version_id = EXCLUDED.version_id, promoted_at = NOW()
                        """,
                        prompt_id,
                        v_data["id"],
                    )
                    active_ver = 1
                versions_out.append(
                    {
                        "id": str(v_data["id"]),
                        "prompt_id": str(v_data["prompt_id"]),
                        "version": int(v_data["version"]),
                        "system_template": str(v_data["system_template"]),
                        "variables": list(v_data.get("variables") or []),
                        "note": str(v_data.get("note") or ""),
                        "is_active": active_ver == 1,
                        "created_at": v_data["created_at"].isoformat() if isinstance(v_data.get("created_at"), datetime) else v_data.get("created_at"),
                    }
                )

    return {
        "id": str(p_data["id"]),
        "name": str(p_data["name"]),
        "description": str(p_data.get("description") or ""),
        "active_version": active_ver,
        "created_at": p_data["created_at"].isoformat() if isinstance(p_data.get("created_at"), datetime) else p_data.get("created_at"),
        "versions": versions_out,
    }


async def add_prompt_version(
    pool,
    prompt_name: str,
    *,
    system_template: str,
    variables: list[str] | None = None,
    note: str = "",
) -> dict[str, Any] | None:
    """Append next sequential version to an existing prompt, or return None if prompt does not exist."""
    clean_name = prompt_name.strip()
    vars_list = variables if variables is not None else extract_variables(system_template)

    async with pool.acquire() as conn:
        async with conn.transaction():
            p_row = await conn.fetchrow(
                "SELECT id FROM prompts WHERE name = $1 FOR UPDATE",
                clean_name,
            )
            if p_row is None:
                return None
            prompt_id = p_row["id"]
            next_version = await conn.fetchval(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM prompt_versions WHERE prompt_id = $1",
                prompt_id,
            )
            v_row = await conn.fetchrow(
                """
                INSERT INTO prompt_versions (prompt_id, version, system_template, variables, note)
                VALUES ($1, $2, $3, $4::text[], $5)
                RETURNING id, prompt_id, version, system_template, variables, note, created_at
                """,
                prompt_id,
                int(next_version),
                system_template,
                vars_list,
                note.strip(),
            )
    v_data = dict(v_row)
    return {
        "id": str(v_data["id"]),
        "prompt_id": str(v_data["prompt_id"]),
        "version": int(v_data["version"]),
        "system_template": str(v_data["system_template"]),
        "variables": list(v_data.get("variables") or []),
        "note": str(v_data.get("note") or ""),
        "created_at": v_data["created_at"].isoformat() if isinstance(v_data.get("created_at"), datetime) else v_data.get("created_at"),
    }


async def promote_prompt_version(
    pool,
    prompt_name: str,
    version: int,
) -> dict[str, Any] | None:
    """Set active version for prompt_name to version, or return None if not found."""
    clean_name = prompt_name.strip()
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                SELECT p.id AS prompt_id, p.name, pv.id AS version_id, pv.version
                FROM prompts p
                JOIN prompt_versions pv ON pv.prompt_id = p.id
                WHERE p.name = $1 AND pv.version = $2
                """,
                clean_name,
                int(version),
            )
            if row is None:
                return None
            r_data = dict(row)
            av_row = await conn.fetchrow(
                """
                INSERT INTO active_versions (prompt_id, version_id, promoted_at)
                VALUES ($1, $2, NOW())
                ON CONFLICT (prompt_id) DO UPDATE
                SET version_id = EXCLUDED.version_id, promoted_at = NOW()
                RETURNING promoted_at
                """,
                r_data["prompt_id"],
                r_data["version_id"],
            )
    av_data = dict(av_row) if av_row is not None else {}
    promoted_at = av_data.get("promoted_at")
    return {
        "name": str(r_data["name"]),
        "active_version": int(r_data["version"]),
        "version_id": str(r_data["version_id"]),
        "promoted_at": promoted_at.isoformat() if isinstance(promoted_at, datetime) else promoted_at,
    }


LIST_EVAL_DATASETS_SQL = """
SELECT
    d.id,
    d.name,
    d.prompt_name,
    d.created_at,
    COUNT(DISTINCT c.id)::int AS case_count,
    COALESCE(
        ARRAY_AGG(DISTINCT pv.version ORDER BY pv.version)
            FILTER (WHERE pv.version IS NOT NULL),
        '{}'
    ) AS available_versions
FROM eval_datasets d
LEFT JOIN eval_cases c ON c.dataset_id = d.id
LEFT JOIN prompts p ON p.name = d.prompt_name
LEFT JOIN prompt_versions pv ON pv.prompt_id = p.id
GROUP BY d.id, d.name, d.prompt_name, d.created_at
ORDER BY d.name ASC
"""

LIST_EVAL_RUNS_SQL = """
SELECT
    r.id,
    r.dataset_id,
    d.name AS dataset_name,
    d.prompt_name,
    r.status,
    r.config,
    r.created_at,
    r.finished_at,
    (SELECT COUNT(*)::int FROM eval_results er WHERE er.run_id = r.id) AS result_count
FROM eval_runs r
JOIN eval_datasets d ON d.id = r.dataset_id
ORDER BY r.created_at DESC
LIMIT 30
"""


def _parse_json_any(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except ValueError:
            return {}
    return {}


def compute_eval_matrix(
    versions: list[int],
    models: list[str],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate version x model cells with accuracy %, p50 latency, and avg/total INR cost."""
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for res in results:
        key = (int(res["prompt_version"]), str(res["model"]))
        grouped.setdefault(key, []).append(res)

    cells: list[dict[str, Any]] = []
    for ver in versions:
        for model in models:
            rows = grouped.get((int(ver), model), [])
            count = len(rows)
            latencies = sorted(
                float(r["latency_ms"])
                for r in rows
                if r.get("latency_ms") is not None
            )
            costs = [float(r.get("cost_inr") or 0.0) for r in rows]
            scores = [float(r.get("score") or 0.0) for r in rows]
            err_count = sum(1 for r in rows if r.get("error"))

            accuracy_pct = round((sum(scores) / count) * 100.0, 1) if count > 0 else 0.0
            p50_latency = round(float(statistics.median(latencies)), 2) if latencies else 0.0
            total_cost = round(sum(costs), 6)
            avg_cost = round(total_cost / count, 6) if count > 0 else 0.0

            cells.append(
                {
                    "prompt_version": int(ver),
                    "model": model,
                    "count": count,
                    "accuracy_pct": accuracy_pct,
                    "p50_latency_ms": p50_latency,
                    "avg_cost_inr": avg_cost,
                    "total_cost_inr": total_cost,
                    "error_count": err_count,
                }
            )
    return cells


async def list_eval_datasets_and_runs(pool) -> dict[str, list[dict[str, Any]]]:
    """List eval datasets (with available prompt versions) and recent eval runs."""
    ds_rows = await fetch_with_retry(pool, LIST_EVAL_DATASETS_SQL)
    run_rows = await fetch_with_retry(pool, LIST_EVAL_RUNS_SQL)

    datasets = []
    for raw_d in ds_rows:
        d = dict(raw_d)
        datasets.append(
            {
                "id": str(d["id"]),
                "name": str(d["name"]),
                "prompt_name": str(d["prompt_name"]),
                "case_count": int(d.get("case_count") or 0),
                "available_versions": [int(v) for v in (d.get("available_versions") or [])],
                "created_at": d["created_at"].isoformat() if isinstance(d.get("created_at"), datetime) else d.get("created_at"),
            }
        )

    runs = []
    for raw_r in run_rows:
        r = dict(raw_r)
        cfg = _parse_json_any(r.get("config"))
        if not isinstance(cfg, dict):
            cfg = {}
        runs.append(
            {
                "id": str(r["id"]),
                "dataset_id": str(r["dataset_id"]),
                "dataset_name": str(r["dataset_name"]),
                "prompt_name": str(r["prompt_name"]),
                "status": str(r["status"]),
                "versions": [int(v) for v in (cfg.get("versions") or [])],
                "models": [str(m) for m in (cfg.get("models") or [])],
                "result_count": int(r.get("result_count") or 0),
                "created_at": r["created_at"].isoformat() if isinstance(r.get("created_at"), datetime) else r.get("created_at"),
                "finished_at": r["finished_at"].isoformat() if isinstance(r.get("finished_at"), datetime) else r.get("finished_at"),
            }
        )
    return {"datasets": datasets, "runs": runs}


async def create_eval_run(
    pool,
    *,
    dataset_id: UUID,
    versions: list[int],
    models: list[str],
) -> dict[str, Any] | None:
    """Queue a new eval run comparing versions x models on dataset_id."""
    ds = await fetchrow_with_retry(
        pool,
        "SELECT id, name, prompt_name FROM eval_datasets WHERE id = $1",
        dataset_id,
    )
    if ds is None:
        return None
    clean_versions = sorted({int(v) for v in versions})
    clean_models = []
    seen_models: set[str] = set()
    for m in models:
        cm = m.strip()
        if cm and cm not in seen_models:
            seen_models.add(cm)
            clean_models.append(cm)

    cfg = {"versions": clean_versions, "models": clean_models}
    row = await fetchrow_with_retry(
        pool,
        """
        INSERT INTO eval_runs (dataset_id, status, config)
        VALUES ($1, 'queued', $2::jsonb)
        RETURNING id, dataset_id, status, config, created_at, finished_at
        """,
        dataset_id,
        json.dumps(cfg),
    )
    data = dict(row)
    return {
        "id": str(data["id"]),
        "dataset_id": str(data["dataset_id"]),
        "dataset_name": str(ds["name"]),
        "prompt_name": str(ds["prompt_name"]),
        "status": str(data["status"]),
        "versions": clean_versions,
        "models": clean_models,
        "created_at": data["created_at"].isoformat() if isinstance(data.get("created_at"), datetime) else data.get("created_at"),
        "finished_at": None,
    }


async def fetch_eval_run_detail(pool, run_id: UUID) -> dict[str, Any] | None:
    """Fetch eval run metadata, version x model matrix, and per-case drill-down results."""
    run_row = await fetchrow_with_retry(
        pool,
        """
        SELECT
            r.id, r.dataset_id, r.status, r.config, r.created_at, r.finished_at,
            d.name AS dataset_name, d.prompt_name,
            pv_act.version AS active_version
        FROM eval_runs r
        JOIN eval_datasets d ON d.id = r.dataset_id
        LEFT JOIN prompts p ON p.name = d.prompt_name
        LEFT JOIN active_versions av ON av.prompt_id = p.id
        LEFT JOIN prompt_versions pv_act ON pv_act.id = av.version_id
        WHERE r.id = $1
        """,
        run_id,
    )
    if run_row is None:
        return None
    r_data = dict(run_row)
    cfg = _parse_json_any(r_data.get("config"))
    if not isinstance(cfg, dict):
        cfg = {}
    versions = [int(v) for v in (cfg.get("versions") or [])]
    models = [str(m) for m in (cfg.get("models") or [])]

    case_rows = await fetch_with_retry(
        pool,
        """
        SELECT id, case_key, variables, input, expected, scorer
        FROM eval_cases
        WHERE dataset_id = $1
        ORDER BY created_at ASC, id ASC
        """,
        r_data["dataset_id"],
    )
    result_rows = await fetch_with_retry(
        pool,
        """
        SELECT id, case_id, prompt_version, model, output, score, latency_ms, cost_inr, tokens_in, tokens_out, error
        FROM eval_results
        WHERE run_id = $1
        ORDER BY prompt_version ASC, model ASC
        """,
        run_id,
    )

    serialized_results: list[dict[str, Any]] = []
    by_case_cell: dict[str, dict[str, dict[str, Any]]] = {}
    for raw_res in result_rows:
        res = dict(raw_res)
        item = {
            "id": str(res["id"]),
            "case_id": str(res["case_id"]),
            "prompt_version": int(res["prompt_version"]),
            "model": str(res["model"]),
            "output": str(res.get("output") or ""),
            "score": float(res.get("score") or 0.0),
            "latency_ms": float(res["latency_ms"]) if res.get("latency_ms") is not None else None,
            "cost_inr": float(res.get("cost_inr") or 0.0),
            "tokens_in": int(res.get("tokens_in") or 0),
            "tokens_out": int(res.get("tokens_out") or 0),
            "error": res.get("error"),
        }
        serialized_results.append(item)
        cell_key = f"{item['prompt_version']}::{item['model']}"
        by_case_cell.setdefault(item["case_id"], {})[cell_key] = item

    cases_out: list[dict[str, Any]] = []
    for raw_c in case_rows:
        c = dict(raw_c)
        cid = str(c["id"])
        cases_out.append(
            {
                "id": cid,
                "case_key": str(c.get("case_key") or cid[:8]),
                "variables": _parse_json_any(c.get("variables")),
                "input": str(c.get("input") or ""),
                "expected": _parse_json_any(c.get("expected")),
                "scorer": str(c["scorer"]),
                "cells": by_case_cell.get(cid, {}),
            }
        )

    matrix = compute_eval_matrix(versions, models, serialized_results)
    return {
        "id": str(r_data["id"]),
        "dataset_id": str(r_data["dataset_id"]),
        "dataset_name": str(r_data["dataset_name"]),
        "prompt_name": str(r_data["prompt_name"]),
        "active_version": int(r_data["active_version"]) if r_data.get("active_version") is not None else None,
        "status": str(r_data["status"]),
        "versions": versions,
        "models": models,
        "created_at": r_data["created_at"].isoformat() if isinstance(r_data.get("created_at"), datetime) else r_data.get("created_at"),
        "finished_at": r_data["finished_at"].isoformat() if isinstance(r_data.get("finished_at"), datetime) else r_data.get("finished_at"),
        "matrix": matrix,
        "cases": cases_out,
        "results": serialized_results,
    }


SESSION_TRACES_SQL = """
SELECT
    request_id,
    ts,
    session_id,
    provider,
    model_requested,
    model_used,
    status_code,
    tokens_in,
    tokens_out,
    cost_inr,
    latency_ms,
    cache_hit,
    fallbacks,
    prompt_name,
    prompt_version
FROM traces
WHERE session_id = $1
   OR (cardinality($2::text[]) > 0 AND request_id = ANY($2::text[]))
ORDER BY ts ASC
"""


async def fetch_session_traces(
    pool,
    session_id: str,
    request_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch traces for an agent conversation from Postgres (by session_id or recorded request_ids)."""
    clean_sid = session_id.strip()
    clean_rids = [rid for rid in (request_ids or []) if rid]
    if not clean_sid and not clean_rids:
        return []
    rows = await fetch_with_retry(pool, SESSION_TRACES_SQL, clean_sid, clean_rids)
    return [_serialize_trace_row(r) for r in rows]


async def fetch_spend_by_team(
    pool,
    *,
    from_raw: str | None = None,
    to_raw: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate spend (INR), tokens, and request counts per team for an IST date/datetime range."""
    start_utc, end_utc, from_label, to_label, end_exclusive = resolve_spend_range(
        from_raw, to_raw, now=now
    )
    upper_op = "<" if end_exclusive else "<="
    sql = f"""
    SELECT
        COALESCE(t.name, tr.team_id::text, 'unauthenticated') AS team_name,
        tr.team_id::text AS team_id,
        ROUND(COALESCE(SUM(tr.cost_inr), 0)::numeric, 6)::float8 AS spend_inr,
        COALESCE(SUM(tr.tokens_in), 0)::bigint AS tokens_in,
        COALESCE(SUM(tr.tokens_out), 0)::bigint AS tokens_out,
        COALESCE(SUM(tr.tokens_in + tr.tokens_out), 0)::bigint AS total_tokens,
        COUNT(*)::int AS request_count,
        COUNT(*) FILTER (WHERE tr.status_code >= 400)::int AS error_count
    FROM traces tr
    LEFT JOIN teams t ON tr.team_id = t.id
    WHERE tr.ts >= $1 AND tr.ts {upper_op} $2
    GROUP BY COALESCE(t.name, tr.team_id::text, 'unauthenticated'), tr.team_id
    ORDER BY spend_inr DESC, total_tokens DESC, team_name ASC
    """
    rows = await fetch_with_retry(pool, sql, start_utc, end_utc)

    teams: list[dict[str, Any]] = []
    total_spend = 0.0
    total_in = 0
    total_out = 0
    total_reqs = 0
    for raw_r in rows:
        r = dict(raw_r)
        spend = round(float(r.get("spend_inr") or 0.0), 6)
        tok_in = int(r.get("tokens_in") or 0)
        tok_out = int(r.get("tokens_out") or 0)
        tok_all = int(r.get("total_tokens") or (tok_in + tok_out))
        reqs = int(r.get("request_count") or 0)
        errs = int(r.get("error_count") or 0)
        total_spend += spend
        total_in += tok_in
        total_out += tok_out
        total_reqs += reqs
        teams.append(
            {
                "team_name": str(r["team_name"]),
                "team_id": str(r["team_id"]) if r.get("team_id") is not None else None,
                "spend_inr": spend,
                "tokens_in": tok_in,
                "tokens_out": tok_out,
                "total_tokens": tok_all,
                "request_count": reqs,
                "error_count": errs,
            }
        )

    return {
        "from": from_label,
        "to": to_label,
        "from_utc": start_utc.isoformat(),
        "to_utc": end_utc.isoformat(),
        "timezone": IST_TIMEZONE_NAME,
        "total_spend_inr": round(total_spend, 6),
        "total_tokens": total_in + total_out,
        "total_tokens_in": total_in,
        "total_tokens_out": total_out,
        "request_count": total_reqs,
        "teams": teams,
    }


async def fetch_filtered_traces(
    pool,
    *,
    team_filter: str = "",
    provider_filter: str = "",
    status_filter: str = "",
    window: str = "",
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return latest traces filtered by optional team, provider, status, and window."""
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100.")

    clauses: list[str] = ["1=1"]
    params: list[Any] = []

    if (window or "").strip():
        canon = normalize_window(window)
        interval, _ = WINDOW_SPECS[canon]
        params.append(interval)
        clauses.append(f"tr.ts >= NOW() - ${len(params)}::interval")

    clean_team = (team_filter or "").strip()
    if clean_team:
        if clean_team.lower() == "unauthenticated":
            clauses.append("tr.team_id IS NULL")
        else:
            params.append(clean_team)
            idx = len(params)
            clauses.append(f"(tr.team_id::text = ${idx} OR LOWER(COALESCE(t.name, '')) = LOWER(${idx}))")

    clean_provider = (provider_filter or "").strip().lower()
    if clean_provider:
        params.append(clean_provider)
        clauses.append(f"LOWER(tr.provider) = ${len(params)}")

    clean_status = (status_filter or "").strip().lower()
    if clean_status:
        if clean_status == "ok":
            clauses.append("tr.status_code < 400")
        elif clean_status == "error":
            clauses.append("tr.status_code >= 400")
        elif clean_status.isdigit():
            params.append(int(clean_status))
            clauses.append(f"tr.status_code = ${len(params)}")
        else:
            raise ValueError(f"Invalid status filter '{status_filter}'.")

    params.append(int(limit))
    limit_idx = len(params)
    sql = f"""
    SELECT
        tr.request_id, tr.ts, tr.team_id, tr.key_id, tr.session_id, tr.policy,
        tr.model_requested, tr.provider, tr.model_used, tr.status_code, tr.error_code,
        tr.stream, tr.tokens_in, tr.tokens_out, tr.usage_estimated, tr.cost_inr,
        tr.latency_ms, tr.ttft_ms, tr.provider_ms, tr.overhead_ms, tr.cache_hit,
        tr.fallbacks, tr.chaos, tr.redactions, tr.schema_repaired,
        tr.prompt_name, tr.prompt_version, tr.prompt_preview, tr.response_preview,
        COALESCE(t.name, tr.team_id::text, 'unauthenticated') AS team_name
    FROM traces tr
    LEFT JOIN teams t ON tr.team_id = t.id
    WHERE {" AND ".join(clauses)}
    ORDER BY tr.ts DESC
    LIMIT ${limit_idx}
    """
    rows = await fetch_with_retry(pool, sql, *params)
    return [_serialize_trace_row(r) for r in rows]


async def fetch_provider_health(
    pool,
    redis_client,
    settings: Settings,
    *,
    window: str = "24h",
) -> dict[str, Any]:
    """Return Redis circuit-breaker state and Postgres trace fallback/error stats per provider."""
    canon_window = normalize_window(window)
    interval, _ = WINDOW_SPECS[canon_window]

    catalog = build_catalog(settings)
    models_by_provider: dict[str, list[str]] = {}
    for entry in catalog:
        models_by_provider.setdefault(entry.provider, []).append(entry.model_id)

    per_provider_rows = await fetch_with_retry(
        pool,
        """
        SELECT
            LOWER(provider) AS provider,
            COUNT(*)::int AS request_count,
            COUNT(*) FILTER (WHERE status_code >= 400)::int AS error_count,
            COALESCE(SUM(fallbacks), 0)::int AS fallback_count,
            ROUND(COALESCE(AVG(latency_ms), 0)::numeric, 2)::float8 AS avg_latency_ms
        FROM traces
        WHERE ts >= NOW() - $1::interval
          AND provider IS NOT NULL
          AND provider <> ''
        GROUP BY LOWER(provider)
        ORDER BY provider ASC
        """,
        interval,
    )
    stats_map: dict[str, dict[str, Any]] = {}
    for raw_r in per_provider_rows:
        r = dict(raw_r)
        pname = str(r["provider"]).lower()
        stats_map[pname] = r

    total_fb_row = await fetchrow_with_retry(
        pool,
        "SELECT COALESCE(SUM(fallbacks), 0)::int AS total_fallbacks FROM traces WHERE ts >= NOW() - $1::interval",
        interval,
    )
    total_fallbacks = int((dict(total_fb_row) if total_fb_row is not None else {}).get("total_fallbacks") or 0)

    provider_names: list[str] = []
    for name in ("groq", "gemini", "openrouter", *sorted(models_by_provider), *sorted(stats_map)):
        if name not in provider_names:
            provider_names.append(name)

    breaker = CircuitBreaker.from_config(redis_client) if redis_client is not None else None
    providers_out: list[dict[str, Any]] = []
    for pname in provider_names:
        configured = pname in models_by_provider
        st = stats_map.get(pname, {})
        reqs = int(st.get("request_count") or 0)
        errs = int(st.get("error_count") or 0)
        err_rate = round(errs / reqs, 4) if reqs > 0 else 0.0
        fb_count = int(st.get("fallback_count") or 0)
        avg_lat = round(float(st.get("avg_latency_ms") or 0.0), 2)

        breaker_state = "UNKNOWN"
        if pname == "mock":
            breaker_state = "CLOSED"
        elif breaker is not None:
            breaker_state = await breaker.get_state(pname)

        providers_out.append(
            {
                "provider": pname,
                "configured": configured,
                "models": models_by_provider.get(pname, []),
                "breaker_state": breaker_state,
                "request_count": reqs,
                "error_count": errs,
                "error_rate": err_rate,
                "fallback_count": fb_count,
                "avg_latency_ms": avg_lat,
            }
        )

    return {
        "window": canon_window,
        "total_fallbacks": total_fallbacks,
        "providers": providers_out,
    }

