"""Unit tests for Step 14 (G2 & Engineering): overhead_report stats, k6 script contract, CI workflow, and README coverage."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import uuid

import pytest

from scripts.overhead_report import (
    compute_overhead_stats,
    compute_percentile,
    fetch_team_overhead_report,
    format_markdown_table,
)


ROOT_DIR = Path(__file__).resolve().parent.parent


class _FakeConn:
    def __init__(self, pool) -> None:
        self.pool = pool

    async def fetchrow(self, sql: str, *args):
        return await self.pool.fetchrow(sql, *args)

    async def fetch(self, sql: str, *args):
        return await self.pool.fetch(sql, *args)


class _ReportPool:
    def __init__(self) -> None:
        self.team_id = uuid.uuid4()
        self.team_name = "loadtest-mock"
        self.traces: list[dict] = []

    @asynccontextmanager
    async def acquire(self):
        yield _FakeConn(self)

    async def fetchrow(self, sql: str, *args):
        norm = " ".join(sql.split())
        if "FROM teams WHERE id = $1" in norm and args[0] == self.team_id:
            return {"id": self.team_id, "name": self.team_name}
        if "FROM teams WHERE name = $1" in norm and args[0] == self.team_name:
            return {"id": self.team_id, "name": self.team_name}
        return None

    async def fetch(self, sql: str, *args):
        tid = args[0]
        if tid != self.team_id:
            return []
        cutoff = None
        if len(args) > 1 and isinstance(args[1], timedelta):
            cutoff = datetime.now(timezone.utc) - args[1]
        out = []
        for tr in self.traces:
            if cutoff is not None and tr["ts"] < cutoff:
                continue
            out.append(tr)
        return out


def test_overhead_percentile_and_stats_math() -> None:
    """compute_percentile and compute_overhead_stats compute p50, p95, error rate, and Markdown table accurately."""
    assert compute_percentile([], 95.0) == 0.0
    assert compute_percentile([12.5], 95.0) == 12.5

    rows = [
        {"status_code": 200, "error_code": None, "overhead_ms": float(i), "ttft_ms": 500.0 + i, "latency_ms": 505.0 + i}
        for i in range(1, 21)  # 1.0 .. 20.0
    ]
    # Add 1 error row (1 error out of 21 -> 4.76%)
    rows.append(
        {"status_code": 502, "error_code": "upstream_error", "overhead_ms": 100.0, "ttft_ms": 600.0, "latency_ms": 600.0}
    )

    stats = compute_overhead_stats(rows)
    assert stats["request_count"] == 21
    assert stats["error_count"] == 1
    assert stats["error_rate_pct"] == 4.76
    assert stats["p50_overhead_ms"] == 11.0  # median of 21 items (1..20, 100)
    assert stats["p95_overhead_ms"] == 20.0  # rank 0.95 * 20 = index 19 -> 20.0

    md = format_markdown_table("Local Docker", stats)
    assert "| Local Docker | 21 | 4.76% | 11.00 ms | 20.00 ms | 511.00 ms | 525.00 ms |" in md


@pytest.mark.asyncio
async def test_fetch_team_overhead_report_queries_team_and_filters_window() -> None:
    """fetch_team_overhead_report resolves team name or UUID and filters old traces out."""
    pool = _ReportPool()
    now = datetime.now(timezone.utc)
    pool.traces.extend(
        [
            {"ts": now - timedelta(minutes=2), "status_code": 200, "error_code": None, "overhead_ms": 8.0, "ttft_ms": 508.0, "latency_ms": 510.0},
            {"ts": now - timedelta(minutes=1), "status_code": 200, "error_code": None, "overhead_ms": 12.0, "ttft_ms": 512.0, "latency_ms": 514.0},
            {"ts": now - timedelta(minutes=90), "status_code": 500, "error_code": "err", "overhead_ms": 500.0, "ttft_ms": 999.0, "latency_ms": 999.0},
        ]
    )

    stats, table = await fetch_team_overhead_report(pool, "loadtest-mock", minutes=15, label="50 VUs")
    assert stats["request_count"] == 2
    assert stats["error_rate_pct"] == 0.0
    assert "| 50 VUs | 2 | 0.00% |" in table

    # All traces when minutes=0
    stats_all, _ = await fetch_team_overhead_report(pool, str(pool.team_id), minutes=0)
    assert stats_all["request_count"] == 3

    with pytest.raises(LookupError):
        await fetch_team_overhead_report(pool, "missing-team")


def test_loadtest_script_ci_workflow_and_readme_sections_present() -> None:
    """Verify loadtest/stream.js, .github/workflows/ci.yml, and README.md cover all Step 14 deliverables."""
    k6_script = (ROOT_DIR / "loadtest" / "stream.js").read_text(encoding="utf-8")
    assert "vus: VUS" in k6_script
    assert "__ENV.VUS || 50" in k6_script
    assert '__ENV.DURATION || "2m"' in k6_script
    assert "stream: true" in k6_script
    assert "/v1/chat/completions" in k6_script
    assert "data: [DONE]" in k6_script
    assert "tomato_ttfb_ms" in k6_script
    assert "tomato_total_ms" in k6_script

    ci_yml = (ROOT_DIR / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "push:" in ci_yml
    assert "pytest -q -m \"not integration\"" in ci_yml

    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    for required in (
        "```mermaid",
        "https://gateway-b09z.onrender.com",
        "https://tomato-control.onrender.com",
        "Where the hot path ends",
        "EVAL_HOOKS_ENABLED",
        "AGENT_API_KEY",
        "44.24 ms",
        "442.77 ms",
        "What breaks first at 10x traffic",
        "G3 (Shadow traffic)",
    ):
        assert required in readme
