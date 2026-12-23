"""Postgres analytics and trace detail queries for the control dashboard (off the hot path)."""

from datetime import datetime, timedelta
import json
from typing import Any
from uuid import UUID

from shared.db import fetch_with_retry, fetchrow_with_retry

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


async def update_team_cache_settings(
    pool,
    team_id: UUID,
    *,
    cache_threshold: float | None = None,
    cache_ttl_s: int | None = None,
) -> dict[str, Any] | None:
    """Update team.cache_threshold and/or team.cache_ttl_s and return updated team metadata."""
    updates: list[str] = []
    params: list[Any] = []
    if cache_threshold is not None:
        params.append(float(cache_threshold))
        updates.append(f"cache_threshold = ${len(params)}")
    if cache_ttl_s is not None:
        params.append(int(cache_ttl_s))
        updates.append(f"cache_ttl_s = ${len(params)}")
    if not updates:
        raise ValueError("At least one field (cache_threshold or cache_ttl_s) is required.")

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
    data = dict(row)
    return {
        "id": str(data["id"]),
        "name": str(data["name"]),
        "policy": str(data["policy"]),
        "rpm": int(data["rpm"]),
        "budget_inr": float(data["budget_inr"]),
        "budget_tokens": int(data["budget_tokens"]),
        "blocked_topics": list(data.get("blocked_topics") or []),
        "cache_threshold": float(data["cache_threshold"]),
        "cache_ttl_s": int(data["cache_ttl_s"]),
        "created_at": data["created_at"].isoformat() if isinstance(data.get("created_at"), datetime) else data.get("created_at"),
    }


async def fetch_active_key_hashes_for_team(pool, team_id: UUID) -> list[str]:
    """Return active key_hash values for a team so Redis auth caches can be invalidated."""
    rows = await fetch_with_retry(
        pool,
        "SELECT key_hash FROM api_keys WHERE team_id = $1 AND NOT revoked",
        team_id,
    )
    return [str(r["key_hash"]) for r in rows]
