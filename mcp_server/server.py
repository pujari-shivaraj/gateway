"""Official Python MCP SDK (FastMCP) server over the Tomato Control API (off the hot path).

Provides read-only spend, usage, error rate, provider health, and trace tools for
assistant clients over stdio (Claude Desktop / local) or Streamable HTTP mounted at /mcp.
All data is fetched via the authenticated Control API (ADMIN_TOKEN); never queries DB/Redis directly.
"""

import argparse
import asyncio
from collections.abc import Callable
from datetime import datetime
import logging
import sys
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from shared.config import get_settings
from shared.time_utils import IST_TIMEZONE_NAME, resolve_ist_date

logger = logging.getLogger("tomato.mcp")

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def _format_api_error(status_code: int, path: str, body_text: str) -> str:
    """Format a safe, readable error message for non-2xx Control API responses."""
    detail = body_text.strip()[:240]
    try:
        import json

        parsed = json.loads(body_text)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                detail = str(err["message"])
            elif parsed.get("detail"):
                detail = str(parsed["detail"])
    except ValueError:
        pass
    return f"Control API GET {path} failed (HTTP {status_code}): {detail or 'request error'}"


def create_mcp_server(
    *,
    control_url: str | None = None,
    admin_token: str | None = None,
    token_getter: Callable[[], str] | None = None,
    client_factory: Callable[[], httpx.AsyncClient] | None = None,
    clock: Callable[[], datetime] | None = None,
    stateless_http: bool = True,
) -> FastMCP:
    """Create and configure a FastMCP server bound to the Tomato Control HTTP API."""
    mcp_app = FastMCP(
        name="tomato-ai-platform",
        instructions=(
            "Read-only observability and FinOps tools for Tomato AI Platform. "
            "Always resolve relative dates like 'yesterday' and 'today' in Asia/Kolkata time."
        ),
        stateless_http=stateless_http,
        streamable_http_path="/mcp",
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    def _resolve_token() -> str:
        if admin_token is not None:
            tok = admin_token.strip()
        elif token_getter is not None:
            tok = (token_getter() or "").strip()
        else:
            tok = get_settings().ADMIN_TOKEN.strip()
        if not tok:
            raise RuntimeError("ADMIN_TOKEN is required to authenticate requests to Control API.")
        return tok

    def _resolve_base_url() -> str:
        if control_url is not None:
            return control_url.strip().rstrip("/")
        return get_settings().CONTROL_URL.strip().rstrip("/") or "http://localhost:8001"

    def _open_client() -> httpx.AsyncClient:
        if client_factory is not None:
            return client_factory()
        return httpx.AsyncClient(
            base_url=_resolve_base_url(),
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
        )

    async def _control_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        token = _resolve_token()
        clean_params = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        async with _open_client() as client:
            resp = await client.get(
                path,
                params=clean_params,
                headers={"Authorization": f"Bearer {token}"},
            )
        if resp.status_code >= 400:
            raise RuntimeError(_format_api_error(resp.status_code, path, resp.text))
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Control API GET {path} returned unexpected JSON shape.")
        return data

    def _current_clock() -> datetime | None:
        return clock() if clock is not None else None

    def _resolve_date_param(raw: str, *, default_keyword: str) -> str:
        token = (raw or "").strip() or default_keyword
        if "T" in token or " " in token:
            return token
        return resolve_ist_date(
            token,
            default_keyword=default_keyword,
            now=_current_clock(),
        ).isoformat()

    @mcp_app.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def spend_by_team(
        date_from: str = "yesterday",
        date_to: str = "yesterday",
    ) -> dict[str, Any]:
        """Return spend (INR), token usage, and request counts per team for an Asia/Kolkata date range.

        Args:
            date_from: Start date ('yesterday', 'today', YYYY-MM-DD, or ISO timestamp). Defaults to 'yesterday' IST.
            date_to: End date ('yesterday', 'today', YYYY-MM-DD, or ISO timestamp). Defaults to 'yesterday' IST.
        """
        resolved_from = _resolve_date_param(date_from, default_keyword="yesterday")
        resolved_to = _resolve_date_param(date_to, default_keyword="yesterday")
        return await _control_get("/api/spend", {"from": resolved_from, "to": resolved_to})

    @mcp_app.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def top_spender(date: str = "yesterday") -> dict[str, Any]:
        """Identify which team spent the most INR on a given date in Asia/Kolkata time.

        Args:
            date: Calendar date ('yesterday', 'today', or YYYY-MM-DD in Asia/Kolkata). Defaults to 'yesterday'.
        """
        resolved_date = _resolve_date_param(date, default_keyword="yesterday")
        spend_data = await _control_get(
            "/api/spend", {"from": resolved_date, "to": resolved_date}
        )
        teams = spend_data.get("teams") or []
        top_team = teams[0] if teams and float(teams[0].get("spend_inr") or 0.0) > 0.0 else None

        if top_team is None:
            summary = f"No spend recorded on {resolved_date} ({IST_TIMEZONE_NAME})."
        else:
            summary = (
                f"{top_team['team_name']} spent the most on {resolved_date} ({IST_TIMEZONE_NAME}): "
                f"INR {float(top_team['spend_inr']):.6f} across {int(top_team['total_tokens'])} tokens "
                f"and {int(top_team['request_count'])} requests."
            )

        return {
            "date": resolved_date,
            "timezone": IST_TIMEZONE_NAME,
            "top_team": top_team,
            "total_spend_inr": float(spend_data.get("total_spend_inr") or 0.0),
            "total_tokens": int(spend_data.get("total_tokens") or 0),
            "teams": teams,
            "summary": summary,
        }

    @mcp_app.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def team_usage(team_name: str) -> dict[str, Any]:
        """Return a team's monthly spend vs budget, RPM, policy, active keys, and 24h metrics.

        Args:
            team_name: Team name (case-insensitive) or UUID.
        """
        target = (team_name or "").strip()
        if not target:
            raise ValueError("team_name must not be empty.")

        teams_resp, metrics_resp = await asyncio.gather(
            _control_get("/api/teams"),
            _control_get("/api/metrics", {"window": "24h"}),
        )
        teams = teams_resp.get("teams") or []
        target_lower = target.lower()

        matched = next(
            (
                t
                for t in teams
                if str(t.get("name", "")).lower() == target_lower
                or str(t.get("id", "")).lower() == target_lower
            ),
            None,
        )
        if matched is None:
            partial = [t for t in teams if target_lower in str(t.get("name", "")).lower()]
            if len(partial) == 1:
                matched = partial[0]

        if matched is None:
            return {
                "found": False,
                "team_name": target,
                "error": f"Team '{target}' not found.",
                "available_teams": [str(t.get("name", "")) for t in teams],
            }

        spend_24h = metrics_resp.get("spend_by_team") or []
        metrics_row = next(
            (
                row
                for row in spend_24h
                if row.get("team_id") == matched.get("id")
                or str(row.get("team_name", "")).lower() == str(matched.get("name", "")).lower()
            ),
            None,
        )
        return {
            "found": True,
            "team": matched,
            "metrics_24h": metrics_row
            or {
                "team_name": matched.get("name"),
                "team_id": matched.get("id"),
                "spend_inr": 0.0,
                "request_count": 0,
                "cache_hits": 0,
                "cache_eligible": 0,
                "cache_hit_rate": 0.0,
            },
        }

    @mcp_app.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def error_rate(window: str = "24h") -> dict[str, Any]:
        """Return overall gateway error rate, latency percentiles, request counts, and time series.

        Args:
            window: Lookback window ('1h', '24h', or '7d'). Defaults to '24h'.
        """
        data = await _control_get("/api/metrics", {"window": window})
        rate = float(data.get("error_rate") or 0.0)
        series = data.get("requests_over_time") or []
        error_count = sum(int(bucket.get("errors") or 0) for bucket in series)
        return {
            "window": data.get("window", window),
            "request_count": int(data.get("request_count") or 0),
            "error_count": error_count,
            "error_rate": rate,
            "error_rate_pct": round(rate * 100.0, 2),
            "p50_latency_ms": float(data.get("p50_latency_ms") or 0.0),
            "p95_latency_ms": float(data.get("p95_latency_ms") or 0.0),
            "p95_overhead_ms": float(data.get("p95_overhead_ms") or 0.0),
            "fallback_count": int(data.get("fallback_count") or 0),
            "requests_over_time": series,
        }

    @mcp_app.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def provider_health(window: str = "24h") -> dict[str, Any]:
        """Return per-provider Redis circuit-breaker state alongside fallback and error counts.

        Args:
            window: Lookback window ('1h', '24h', or '7d') for trace fallback/error stats. Defaults to '24h'.
        """
        return await _control_get("/api/providers/health", {"window": window})

    @mcp_app.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def recent_traces(team_name: str = "", limit: int = 20) -> dict[str, Any]:
        """Return the latest redacted request traces, optionally filtered by team name or UUID.

        Args:
            team_name: Optional team name or UUID filter (empty returns recent traces across all teams).
            limit: Maximum traces to return (1 to 100). Defaults to 20.
        """
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")
        params: dict[str, Any] = {"limit": int(limit)}
        if team_name.strip():
            params["team"] = team_name.strip()
        return await _control_get("/api/traces", params)

    return mcp_app


mcp = create_mcp_server()


def main(argv: list[str] | None = None) -> None:
    """Run the Tomato MCP server over stdio (default for Claude Desktop/Code) or streamable-http."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run the Tomato AI Platform MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    args = parser.parse_args(argv)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
