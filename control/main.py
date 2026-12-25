"""FastAPI control-plane entrypoint (off the hot path): admin login, HTMX+Chart.js dashboard, and metrics/trace APIs."""

import asyncio
from contextlib import AsyncExitStack
import html
import json
import logging
from pathlib import Path
import secrets
import time
from typing import Literal
from urllib.parse import parse_qs, quote_plus
from uuid import UUID

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
import httpx
from openai import APIError, APIStatusError
from pydantic import BaseModel, Field, ValidationError
from redis.exceptions import RedisError
from starlette.routing import Route

from control.agent.loop import (
    AgentConfigurationError,
    close_agent_clients,
    get_session_snapshot,
    reset_session,
    run_agent_turn,
)
from control.auth import (
    ADMIN_COOKIE_NAME,
    compute_session_cookie,
    has_valid_admin_cookie,
    has_valid_bearer_token,
    is_admin_authenticated,
    is_https_request,
    unauthorized_json_response,
    verify_admin_token,
)
from control.evals import run_eval_loop
from control.queries import (
    DuplicatePromptError,
    VALID_TEAM_POLICIES,
    add_prompt_version,
    create_eval_run,
    create_prompt_record,
    create_team_record,
    fetch_active_key_hashes_for_team,
    fetch_dashboard_data,
    fetch_eval_run_detail,
    fetch_filtered_traces,
    fetch_provider_health,
    fetch_session_traces,
    fetch_spend_by_team,
    fetch_team_detail,
    fetch_trace_detail,
    issue_team_api_key,
    list_eval_datasets_and_runs,
    list_prompts_with_versions,
    list_teams_with_usage,
    normalize_window,
    promote_prompt_version,
    revoke_team_api_key,
    update_team_settings,
)
from mcp_server.server import create_mcp_server
from shared.catalog import build_catalog
from shared.config import get_settings
from shared.db import create_db_pool
from shared.health import build_lifespan, run_health_check

logger = logging.getLogger(__name__)


async def _on_control_startup(app: FastAPI) -> None:
    """Start the background eval runner loop, shared httpx client, and mounted MCP session manager."""
    app.state.eval_stop_event = asyncio.Event()
    app.state.eval_wake_event = asyncio.Event()
    app.state.eval_http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=70.0, write=10.0, pool=5.0)
    )
    app.state.eval_runner_task = asyncio.create_task(run_eval_loop(app))

    # Build a fresh FastMCP + StreamableHTTPSessionManager per app startup so repeated lifespan cycles work cleanly.
    mcp_server = create_mcp_server(
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control.local",
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
        )
    )
    mcp_http_app = mcp_server.streamable_http_app()
    mcp_stack = AsyncExitStack()
    await mcp_stack.enter_async_context(mcp_server.session_manager.run())
    app.state.mcp_server = mcp_server
    app.state.mcp_http_app = mcp_http_app
    app.state.mcp_exit_stack = mcp_stack


async def _on_control_shutdown(app: FastAPI) -> None:
    """Gracefully stop background eval runner task, MCP session manager, and httpx clients."""
    mcp_stack = getattr(app.state, "mcp_exit_stack", None)
    app.state.mcp_http_app = None
    app.state.mcp_server = None
    app.state.mcp_exit_stack = None
    if mcp_stack is not None:
        await mcp_stack.aclose()

    stop_event = getattr(app.state, "eval_stop_event", None)
    if stop_event is not None:
        stop_event.set()
    task = getattr(app.state, "eval_runner_task", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    eval_client = getattr(app.state, "eval_http_client", None)
    if eval_client is not None:
        await eval_client.aclose()
    await close_agent_clients()


class TeamCreateRequest(BaseModel):
    """Validated payload for POST /api/teams."""

    name: str = Field(min_length=1, max_length=120)
    policy: Literal["cheapest", "fastest", "best_quality"] = "cheapest"
    rpm: int = Field(default=60, ge=1, le=100000)
    budget_inr: float = Field(default=1000.0, ge=0.0)
    budget_tokens: int = Field(default=2_000_000, ge=0)
    blocked_topics: list[str] = Field(default_factory=list)
    cache_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    cache_ttl_s: int = Field(default=3600, ge=0)


class TeamPatchRequest(BaseModel):
    """Validated payload for PATCH /api/teams/{id}."""

    policy: Literal["cheapest", "fastest", "best_quality"] | None = None
    rpm: int | None = Field(default=None, ge=1, le=100000)
    budget_inr: float | None = Field(default=None, ge=0.0)
    budget_tokens: int | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None
    cache_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    cache_ttl_s: int | None = Field(default=None, ge=0)


class PromptCreateRequest(BaseModel):
    """Validated payload for POST /api/prompts."""

    name: str = Field(min_length=1)
    description: str = ""
    system_template: str | None = None
    variables: list[str] | None = None
    note: str = ""
    activate: bool = False


class PromptVersionCreateRequest(BaseModel):
    """Validated payload for POST /api/prompts/{name}/versions."""

    system_template: str = Field(min_length=1)
    variables: list[str] | None = None
    note: str = ""


class PromptPromoteRequest(BaseModel):
    """Validated payload for POST /api/prompts/{name}/promote."""

    version: int = Field(ge=1)


class EvalRunCreateRequest(BaseModel):
    """Validated payload for POST /api/evals/runs."""

    dataset_id: UUID
    versions: list[int] = Field(min_length=1)
    models: list[str] = Field(min_length=1)


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(
    title="Tomato AI Control Plane",
    version="0.1.0",
    lifespan=build_lifespan(
        "control",
        on_startup=_on_control_startup,
        on_shutdown=_on_control_shutdown,
    ),
)


async def _get_db_pool(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        pool = await create_db_pool(get_settings().DATABASE_URL)
        request.app.state.db_pool = pool
    return pool


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify Postgres (SELECT 1) and Redis (PING) connectivity for the control service."""
    return await run_health_check(request.app, service="control")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Render the control-plane landing page."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"service": "control"},
    )


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request) -> Response:
    """Render the admin login form or redirect when already authenticated."""
    if has_valid_admin_cookie(request):
        return RedirectResponse(url="/dashboard", status_code=303)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": None},
    )


@app.post("/login")
async def login_submit(request: Request) -> Response:
    """Validate ADMIN_TOKEN and issue an HttpOnly session cookie."""
    raw_bytes = await request.body()
    content_type = (request.headers.get("content-type") or "").lower()
    token = ""
    if "application/json" in content_type:
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(body, dict):
                token = str(body.get("token") or body.get("admin_token") or "")
        except ValueError:
            token = ""
    else:
        parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
        token = (parsed.get("token") or parsed.get("admin_token") or [""])[0]

    if not verify_admin_token(token):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": "Invalid ADMIN_TOKEN."},
            status_code=401,
        )

    cookie_val = compute_session_cookie(get_settings().ADMIN_TOKEN.strip())
    resp = RedirectResponse(url="/dashboard", status_code=303)
    resp.set_cookie(
        key=ADMIN_COOKIE_NAME,
        value=cookie_val,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
        max_age=60 * 60 * 24 * 7,
    )
    return resp


@app.post("/logout")
async def logout() -> RedirectResponse:
    """Clear the admin session cookie and return to /login."""
    resp = RedirectResponse(url="/login", status_code=303)
    resp.delete_cookie(key=ADMIN_COOKIE_NAME, path="/")
    return resp


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    window: str = "24h",
    team: str = "",
    provider: str = "",
    status: str = "",
) -> Response:
    """Render the live HTMX + Chart.js gateway observability dashboard (cookie required)."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    try:
        canon_window = normalize_window(window)
    except ValueError as exc:
        return HTMLResponse(content=f"<p>{exc}</p>", status_code=400)

    pool = await _get_db_pool(request)
    data = await fetch_dashboard_data(
        pool,
        window=canon_window,
        team_filter=team,
        provider_filter=provider,
        status_filter=status,
    )
    chart_json = json.dumps(
        {
            "spend_by_team": data["spend_by_team"],
            "requests_over_time": data["requests_over_time"],
        }
    ).replace("</", "<\\/")
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "data": data,
            "chart_json": chart_json,
            "filters": {"team": team, "provider": provider, "status": status},
        },
    )


@app.get("/dashboard/partial", response_class=HTMLResponse)
async def dashboard_partial(
    request: Request,
    window: str = "24h",
    team: str = "",
    provider: str = "",
    status: str = "",
) -> Response:
    """Render the HTMX 10s-refresh partial containing KPIs, chart payload, and latest 50 traces."""
    if not is_admin_authenticated(request):
        return Response(status_code=401, headers={"HX-Redirect": "/login"})

    try:
        canon_window = normalize_window(window)
    except ValueError as exc:
        return HTMLResponse(content=f"<p>{exc}</p>", status_code=400)

    pool = await _get_db_pool(request)
    data = await fetch_dashboard_data(
        pool,
        window=canon_window,
        team_filter=team,
        provider_filter=provider,
        status_filter=status,
    )
    chart_json = json.dumps(
        {
            "spend_by_team": data["spend_by_team"],
            "requests_over_time": data["requests_over_time"],
        }
    ).replace("</", "<\\/")
    return templates.TemplateResponse(
        request=request,
        name="dashboard_partial.html",
        context={"data": data, "chart_json": chart_json},
    )


@app.get("/traces/{request_id}", response_class=HTMLResponse)
async def trace_detail_page(request: Request, request_id: str) -> Response:
    """Render single trace inspection page (cookie required)."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    pool = await _get_db_pool(request)
    trace = await fetch_trace_detail(pool, request_id)
    if trace is None:
        safe_id = html.escape(request_id)
        return HTMLResponse(
            content=f"<h1>404</h1><p>Trace <code>{safe_id}</code> not found.</p><p><a href='/dashboard'>Back</a></p>",
            status_code=404,
        )
    return templates.TemplateResponse(
        request=request,
        name="trace_detail.html",
        context={"trace": trace},
    )


@app.get("/api/metrics")
async def api_metrics(
    request: Request,
    window: str = "24h",
    team: str = "",
    provider: str = "",
    status: str = "",
) -> Response:
    """JSON metrics summary, chart breakdowns, and recent traces (Bearer ADMIN_TOKEN or cookie)."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        canon_window = normalize_window(window)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "invalid_window",
                }
            },
        )

    pool = await _get_db_pool(request)
    data = await fetch_dashboard_data(
        pool,
        window=canon_window,
        team_filter=team,
        provider_filter=provider,
        status_filter=status,
    )
    return JSONResponse(status_code=200, content=data)


@app.get("/api/spend")
async def api_spend(
    request: Request,
    from_raw: str = Query("", alias="from"),
    to_raw: str = Query("", alias="to"),
) -> Response:
    """Read-only per-team INR spend and token breakdown for an Asia/Kolkata date range."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    pool = await _get_db_pool(request)
    try:
        data = await fetch_spend_by_team(pool, from_raw=from_raw, to_raw=to_raw)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "invalid_date_range",
                }
            },
        )
    return JSONResponse(status_code=200, content=data)


@app.get("/api/providers/health")
async def api_providers_health(request: Request, window: str = "24h") -> Response:
    """Read-only circuit breaker state and trace fallback/error counts per provider."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    try:
        data = await fetch_provider_health(pool, redis_client, get_settings(), window=window)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "invalid_window",
                }
            },
        )
    return JSONResponse(status_code=200, content=data)


@app.get("/api/traces")
async def api_list_traces(
    request: Request,
    team: str = "",
    provider: str = "",
    status: str = "",
    window: str = "",
    limit: int = 20,
) -> Response:
    """Read-only recent traces listing with optional team, provider, status, and window filters."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    pool = await _get_db_pool(request)
    try:
        traces = await fetch_filtered_traces(
            pool,
            team_filter=team,
            provider_filter=provider,
            status_filter=status,
            window=window,
            limit=limit,
        )
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "invalid_query",
                }
            },
        )
    return JSONResponse(status_code=200, content={"count": len(traces), "traces": traces})


@app.get("/api/traces/{request_id}")
async def api_trace_detail(request: Request, request_id: str) -> Response:
    """JSON single-trace lookup (Bearer ADMIN_TOKEN or cookie)."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    pool = await _get_db_pool(request)
    trace = await fetch_trace_detail(pool, request_id)
    if trace is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Trace '{request_id}' not found.",
                    "type": "not_found_error",
                    "code": "trace_not_found",
                }
            },
        )
    return JSONResponse(status_code=200, content=trace)


async def _invalidate_team_auth_cache(
    request: Request,
    pool,
    team_uuid: UUID,
    *,
    extra_key_hashes: list[str] | None = None,
) -> int:
    """Delete every auth:key:<hash> entry for team_uuid in Redis using one pipeline."""
    redis_client = getattr(request.app.state, "redis", None)
    if redis_client is None:
        return 0
    try:
        key_hashes = set(await fetch_active_key_hashes_for_team(pool, team_uuid))
        for kh in extra_key_hashes or []:
            if kh:
                key_hashes.add(kh)
        if not key_hashes:
            return 0
        async with redis_client.pipeline(transaction=False) as pipe:
            for kh in sorted(key_hashes):
                pipe.delete(f"auth:key:{kh}")
            await pipe.execute()
        return len(key_hashes)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Redis auth invalidation skipped for team=%s: %s", team_uuid, type(exc).__name__)
        return 0


def _is_htmx_request(request: Request) -> bool:
    return (request.headers.get("hx-request") or "").strip().lower() == "true"


def _unauthorized_admin_ui(request: Request) -> Response:
    if _is_htmx_request(request):
        return Response(status_code=401, headers={"HX-Redirect": "/login"})
    return RedirectResponse(url="/login", status_code=303)


def _parse_topics_csv(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _validate_team_form(
    parsed: dict[str, list[str]],
    *,
    require_name: bool,
) -> tuple[dict | None, str | None]:
    """Validate HTML/HTMX team form values and return (clean_fields, error_message)."""
    name = (parsed.get("name") or [""])[0].strip()
    if require_name and not name:
        return None, "Team name is required."
    if name and len(name) > 120:
        return None, "Team name must be 120 characters or fewer."

    policy = (parsed.get("policy") or ["cheapest"])[0].strip()
    if policy not in VALID_TEAM_POLICIES:
        return None, f"Policy must be one of {', '.join(VALID_TEAM_POLICIES)}."

    try:
        rpm = int((parsed.get("rpm") or ["60"])[0].strip())
        if rpm < 1 or rpm > 100000:
            raise ValueError
    except ValueError:
        return None, "RPM limit must be a whole number between 1 and 100000."

    try:
        budget_inr = float((parsed.get("budget_inr") or ["1000"])[0].strip())
        if budget_inr < 0:
            raise ValueError
    except ValueError:
        return None, "Monthly INR budget must be a non-negative number."

    try:
        budget_tokens = int((parsed.get("budget_tokens") or ["2000000"])[0].strip())
        if budget_tokens < 0:
            raise ValueError
    except ValueError:
        return None, "Monthly token budget must be a non-negative whole number."

    try:
        cache_threshold = float((parsed.get("cache_threshold") or ["0.95"])[0].strip())
        if not (0.0 <= cache_threshold <= 1.0):
            raise ValueError
    except ValueError:
        return None, "Cache threshold must be between 0.0 and 1.0."

    try:
        cache_ttl_s = int((parsed.get("cache_ttl_s") or ["3600"])[0].strip())
        if cache_ttl_s < 0:
            raise ValueError
    except ValueError:
        return None, "Cache TTL (seconds) must be a non-negative whole number."

    topics_raw = (parsed.get("blocked_topics") or [""])[0]
    blocked_topics = _parse_topics_csv(topics_raw)

    fields = {
        "name": name,
        "policy": policy,
        "rpm": rpm,
        "budget_inr": round(budget_inr, 2),
        "budget_tokens": budget_tokens,
        "blocked_topics": blocked_topics,
        "cache_threshold": round(cache_threshold, 4),
        "cache_ttl_s": cache_ttl_s,
    }
    return fields, None


@app.get("/api/teams")
async def api_list_teams(request: Request) -> Response:
    """List teams with current monthly INR/token spend and key counts (Bearer ADMIN_TOKEN or cookie)."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    teams = await list_teams_with_usage(pool, redis_client=redis_client)
    return JSONResponse(status_code=200, content={"teams": teams})


@app.post("/api/teams")
async def api_create_team(request: Request) -> Response:
    """Create a new team with routing policy, RPM, budgets, guardrails, and cache settings."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        raw_body = await request.json()
        payload = TeamCreateRequest.model_validate(raw_body)
    except (ValueError, ValidationError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid team payload: {exc}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    created = await create_team_record(
        pool,
        name=payload.name,
        policy=payload.policy,
        rpm=payload.rpm,
        budget_inr=payload.budget_inr,
        budget_tokens=payload.budget_tokens,
        blocked_topics=payload.blocked_topics,
        cache_threshold=payload.cache_threshold,
        cache_ttl_s=payload.cache_ttl_s,
    )
    return JSONResponse(status_code=201, content=created)


@app.get("/api/teams/{team_id}")
async def api_get_team(request: Request, team_id: str) -> Response:
    """Return one team's config, monthly usage, and key metadata by prefix."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        team_uuid = UUID(team_id)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid team UUID '{team_id}'.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    detail = await fetch_team_detail(pool, team_uuid, redis_client=redis_client)
    if detail is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Team '{team_id}' not found.",
                    "type": "not_found_error",
                    "code": "team_not_found",
                }
            },
        )
    return JSONResponse(status_code=200, content=detail)


@app.patch("/api/teams/{team_id}")
async def api_patch_team(request: Request, team_id: str) -> Response:
    """Update team policy/budgets/RPM/topics/cache (Bearer ADMIN_TOKEN or cookie) and bust Redis cache."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        team_uuid = UUID(team_id)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid team UUID '{team_id}'.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    try:
        raw_body = await request.json()
        patch = TeamPatchRequest.model_validate(raw_body)
    except (ValueError, ValidationError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid team update payload: {exc}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    if all(
        v is None
        for v in (
            patch.policy,
            patch.rpm,
            patch.budget_inr,
            patch.budget_tokens,
            patch.blocked_topics,
            patch.cache_threshold,
            patch.cache_ttl_s,
        )
    ):
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "Provide at least one team field to update.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    updated = await update_team_settings(
        pool,
        team_uuid,
        policy=patch.policy,
        rpm=patch.rpm,
        budget_inr=patch.budget_inr,
        budget_tokens=patch.budget_tokens,
        blocked_topics=patch.blocked_topics,
        cache_threshold=patch.cache_threshold,
        cache_ttl_s=patch.cache_ttl_s,
    )
    if updated is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Team '{team_id}' not found.",
                    "type": "not_found_error",
                    "code": "team_not_found",
                }
            },
        )

    await _invalidate_team_auth_cache(request, pool, team_uuid)
    return JSONResponse(status_code=200, content=updated)


@app.post("/api/teams/{team_id}/keys")
async def api_issue_team_key(request: Request, team_id: str) -> Response:
    """Issue one new tmt_ API key for team_id (raw key returned once) and clear team Redis cache."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        team_uuid = UUID(team_id)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid team UUID '{team_id}'.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    issued = await issue_team_api_key(pool, team_uuid)
    if issued is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Team '{team_id}' not found.",
                    "type": "not_found_error",
                    "code": "team_not_found",
                }
            },
        )

    await _invalidate_team_auth_cache(request, pool, team_uuid)
    return JSONResponse(status_code=201, content={"key": issued})


@app.post("/api/teams/{team_id}/keys/{key_id}/revoke")
async def api_revoke_team_key(request: Request, team_id: str, key_id: str) -> Response:
    """Revoke an API key and delete the team's cached config/keys in Redis."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        team_uuid = UUID(team_id)
        key_uuid = UUID(key_id)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "Invalid team or key UUID.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    res = await revoke_team_api_key(pool, team_uuid, key_uuid)
    if res is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"API key '{key_id}' for team '{team_id}' not found.",
                    "type": "not_found_error",
                    "code": "api_key_not_found",
                }
            },
        )

    revoked_key, revoked_hash = res
    await _invalidate_team_auth_cache(request, pool, team_uuid, extra_key_hashes=[revoked_hash])
    return JSONResponse(status_code=200, content={"key": revoked_key})


@app.get("/teams", response_class=HTMLResponse)
async def teams_page(request: Request, msg: str = "") -> Response:
    """Admin UI listing teams (monthly spend vs budget progress bars, RPM) and Create Team form."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    teams = await list_teams_with_usage(pool, redis_client=redis_client)
    return templates.TemplateResponse(
        request=request,
        name="teams.html",
        context={
            "teams": teams,
            "policies": VALID_TEAM_POLICIES,
            "flash_msg": msg,
            "error_msg": None,
        },
    )


@app.post("/teams", response_class=HTMLResponse)
async def teams_create_form(request: Request) -> Response:
    """Create a team from /teams HTMX/HTML form with server-side validation."""
    if not is_admin_authenticated(request):
        return _unauthorized_admin_ui(request)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    fields, err = _validate_team_form(parsed, require_name=True)
    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)

    if err is not None or fields is None:
        teams = await list_teams_with_usage(pool, redis_client=redis_client)
        tpl = "_teams_list_partial.html" if _is_htmx_request(request) else "teams.html"
        return templates.TemplateResponse(
            request=request,
            name=tpl,
            context={
                "teams": teams,
                "policies": VALID_TEAM_POLICIES,
                "flash_msg": "",
                "error_msg": err or "Invalid team input.",
            },
            status_code=422,
        )

    created = await create_team_record(pool, **fields)
    if _is_htmx_request(request):
        teams = await list_teams_with_usage(pool, redis_client=redis_client)
        return templates.TemplateResponse(
            request=request,
            name="_teams_list_partial.html",
            context={
                "teams": teams,
                "flash_msg": f"Created team '{created['name']}'. Open it to issue an API key.",
                "error_msg": None,
            },
            status_code=200,
        )
    return RedirectResponse(url=f"/teams/{created['id']}", status_code=303)


@app.get("/teams/{team_id}", response_class=HTMLResponse)
async def team_detail_page(request: Request, team_id: str, msg: str = "") -> Response:
    """Admin UI to edit a team's policy/budgets/RPM/topics/cache and manage API keys."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    try:
        team_uuid = UUID(team_id)
    except ValueError:
        safe_id = html.escape(team_id)
        return HTMLResponse(content=f"<h1>400</h1><p>Invalid team UUID <code>{safe_id}</code>.</p>", status_code=400)

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    team = await fetch_team_detail(pool, team_uuid, redis_client=redis_client)
    if team is None:
        safe_id = html.escape(team_id)
        return HTMLResponse(
            content=f"<h1>404</h1><p>Team <code>{safe_id}</code> not found.</p><p><a href='/teams'>Back</a></p>",
            status_code=404,
        )

    return templates.TemplateResponse(
        request=request,
        name="team_detail.html",
        context={
            "team": team,
            "policies": VALID_TEAM_POLICIES,
            "flash_msg": msg,
            "error_msg": None,
            "new_raw_key": None,
        },
    )


@app.post("/teams/{team_id}/update", response_class=HTMLResponse)
async def team_update_form(request: Request, team_id: str) -> Response:
    """Edit team policy, RPM, INR/token budgets, blocked topics, and cache config via HTMX/HTML."""
    if not is_admin_authenticated(request):
        return _unauthorized_admin_ui(request)

    try:
        team_uuid = UUID(team_id)
    except ValueError:
        return HTMLResponse(content="Invalid team UUID.", status_code=422)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    fields, err = _validate_team_form(parsed, require_name=False)
    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)

    if err is not None or fields is None:
        team = await fetch_team_detail(pool, team_uuid, redis_client=redis_client)
        if team is None:
            return HTMLResponse(content="Team not found.", status_code=404)
        tpl = "_team_config_partial.html" if _is_htmx_request(request) else "team_detail.html"
        return templates.TemplateResponse(
            request=request,
            name=tpl,
            context={
                "team": team,
                "policies": VALID_TEAM_POLICIES,
                "flash_msg": "",
                "error_msg": err or "Invalid settings.",
                "new_raw_key": None,
            },
            status_code=422,
        )

    updated = await update_team_settings(
        pool,
        team_uuid,
        policy=fields["policy"],
        rpm=fields["rpm"],
        budget_inr=fields["budget_inr"],
        budget_tokens=fields["budget_tokens"],
        blocked_topics=fields["blocked_topics"],
        cache_threshold=fields["cache_threshold"],
        cache_ttl_s=fields["cache_ttl_s"],
    )
    if updated is None:
        return HTMLResponse(content="Team not found.", status_code=404)

    await _invalidate_team_auth_cache(request, pool, team_uuid)
    team = await fetch_team_detail(pool, team_uuid, redis_client=redis_client)
    msg_text = "Settings saved and Redis auth cache cleared (gateway picks up changes within 30 s)."

    if _is_htmx_request(request):
        return templates.TemplateResponse(
            request=request,
            name="_team_config_partial.html",
            context={
                "team": team,
                "policies": VALID_TEAM_POLICIES,
                "flash_msg": msg_text,
                "error_msg": None,
            },
            status_code=200,
        )
    return RedirectResponse(url=f"/teams/{team_id}?msg={quote_plus(msg_text)}", status_code=303)


@app.post("/teams/{team_id}/keys", response_class=HTMLResponse)
async def team_issue_key_form(request: Request, team_id: str) -> Response:
    """Issue a new API key from /teams/{id} via HTMX, showing raw key once with copy button."""
    if not is_admin_authenticated(request):
        return _unauthorized_admin_ui(request)

    try:
        team_uuid = UUID(team_id)
    except ValueError:
        return HTMLResponse(content="Invalid team UUID.", status_code=422)

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    issued = await issue_team_api_key(pool, team_uuid)
    if issued is None:
        return HTMLResponse(content="Team not found.", status_code=404)

    await _invalidate_team_auth_cache(request, pool, team_uuid)
    team = await fetch_team_detail(pool, team_uuid, redis_client=redis_client)
    msg_text = "New API key issued. Copy it now — it will never be shown again."

    tpl = "_team_keys_partial.html" if _is_htmx_request(request) else "team_detail.html"
    return templates.TemplateResponse(
        request=request,
        name=tpl,
        context={
            "team": team,
            "policies": VALID_TEAM_POLICIES,
            "flash_msg": msg_text,
            "error_msg": None,
            "new_raw_key": issued["api_key"],
        },
        status_code=200,
    )


@app.post("/teams/{team_id}/keys/{key_id}/revoke", response_class=HTMLResponse)
async def team_revoke_key_form(request: Request, team_id: str, key_id: str) -> Response:
    """Revoke an API key from /teams/{id} via HTMX and clear Redis auth cache immediately."""
    if not is_admin_authenticated(request):
        return _unauthorized_admin_ui(request)

    try:
        team_uuid = UUID(team_id)
        key_uuid = UUID(key_id)
    except ValueError:
        return HTMLResponse(content="Invalid UUID.", status_code=422)

    pool = await _get_db_pool(request)
    redis_client = getattr(request.app.state, "redis", None)
    res = await revoke_team_api_key(pool, team_uuid, key_uuid)
    if res is None:
        return HTMLResponse(content="Key not found.", status_code=404)

    revoked_key, revoked_hash = res
    await _invalidate_team_auth_cache(request, pool, team_uuid, extra_key_hashes=[revoked_hash])
    team = await fetch_team_detail(pool, team_uuid, redis_client=redis_client)
    msg_text = f"Revoked key '{revoked_key['key_prefix']}...' and cleared Redis cache (gateway 401 within 30 s)."

    if _is_htmx_request(request):
        return templates.TemplateResponse(
            request=request,
            name="_team_keys_partial.html",
            context={
                "team": team,
                "flash_msg": msg_text,
                "error_msg": None,
                "new_raw_key": None,
            },
            status_code=200,
        )
    return RedirectResponse(url=f"/teams/{team_id}?msg={quote_plus(msg_text)}", status_code=303)


@app.get("/prompts", response_class=HTMLResponse)
async def prompts_page(request: Request, msg: str = "") -> Response:
    """Render the versioned prompt registry UI with side-by-side versions, diff, and Promote buttons."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    pool = await _get_db_pool(request)
    prompts = await list_prompts_with_versions(pool)
    return templates.TemplateResponse(
        request=request,
        name="prompts.html",
        context={"prompts": prompts, "flash_msg": msg},
    )


@app.post("/prompts/create")
async def prompts_create_form(request: Request) -> Response:
    """Handle HTML form creation of a prompt (plus optional v1) from /prompts."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    name = (parsed.get("name") or [""])[0].strip()
    description = (parsed.get("description") or [""])[0].strip()
    system_template = (parsed.get("system_template") or [""])[0]
    note = (parsed.get("note") or [""])[0].strip()

    if not name or not system_template.strip():
        return RedirectResponse(url="/prompts?msg=Name+and+system+template+are+required", status_code=303)

    pool = await _get_db_pool(request)
    try:
        await create_prompt_record(
            pool,
            name=name,
            description=description,
            system_template=system_template,
            note=note,
            activate=True,
        )
    except DuplicatePromptError:
        return RedirectResponse(url=f"/prompts?msg={quote_plus(f'Prompt {name} already exists')}", status_code=303)

    return RedirectResponse(url=f"/prompts?msg={quote_plus(f'Created {name} v1')}", status_code=303)


@app.post("/prompts/{prompt_name}/versions/add")
async def prompts_add_version_form(request: Request, prompt_name: str) -> Response:
    """Handle HTML form submission to add a new version to prompt_name."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    system_template = (parsed.get("system_template") or [""])[0]
    note = (parsed.get("note") or [""])[0].strip()

    if not system_template.strip():
        return RedirectResponse(url="/prompts?msg=System+template+cannot+be+empty", status_code=303)

    pool = await _get_db_pool(request)
    created = await add_prompt_version(
        pool,
        prompt_name,
        system_template=system_template,
        note=note,
    )
    if created is None:
        return RedirectResponse(url="/prompts?msg=Prompt+not+found", status_code=303)

    msg_text = f"Added {prompt_name} v{created['version']}"
    return RedirectResponse(url=f"/prompts?msg={quote_plus(msg_text)}", status_code=303)


@app.post("/prompts/{prompt_name}/promote")
async def prompts_promote_form(request: Request, prompt_name: str) -> Response:
    """Handle Promote button form post from /prompts or /evals/runs/{id}."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    raw_ver = (parsed.get("version") or [""])[0].strip()
    redirect_to = (parsed.get("redirect_to") or [""])[0].strip()
    safe_redirect = redirect_to if (redirect_to.startswith("/") and not redirect_to.startswith("//")) else "/prompts"
    sep = "&" if "?" in safe_redirect else "?"
    if not raw_ver.isdigit():
        return RedirectResponse(url=f"{safe_redirect}{sep}msg=Invalid+version", status_code=303)

    pool = await _get_db_pool(request)
    promoted = await promote_prompt_version(pool, prompt_name, int(raw_ver))
    if promoted is None:
        return RedirectResponse(url=f"{safe_redirect}{sep}msg=Prompt+version+not+found", status_code=303)

    msg_text = f"Promoted {promoted['name']} to v{promoted['active_version']}"
    return RedirectResponse(url=f"{safe_redirect}{sep}msg={quote_plus(msg_text)}", status_code=303)


@app.get("/api/prompts")
async def api_list_prompts(request: Request) -> Response:
    """List all prompts with their versions and active indicator (Bearer ADMIN_TOKEN or cookie)."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    pool = await _get_db_pool(request)
    prompts = await list_prompts_with_versions(pool)
    return JSONResponse(status_code=200, content={"prompts": prompts})


@app.post("/api/prompts")
async def api_create_prompt(request: Request) -> Response:
    """Create a prompt (and optional initial version) via ADMIN_TOKEN."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        raw_body = await request.json()
        payload = PromptCreateRequest.model_validate(raw_body)
    except (ValueError, ValidationError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid prompt payload: {exc}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    try:
        created = await create_prompt_record(
            pool,
            name=payload.name,
            description=payload.description,
            system_template=payload.system_template,
            variables=payload.variables,
            note=payload.note,
            activate=payload.activate,
        )
    except DuplicatePromptError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "duplicate_prompt",
                }
            },
        )
    return JSONResponse(status_code=201, content=created)


@app.post("/api/prompts/{prompt_name}/versions")
async def api_add_prompt_version(request: Request, prompt_name: str) -> Response:
    """Append a new sequential version to an existing prompt via ADMIN_TOKEN."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        raw_body = await request.json()
        payload = PromptVersionCreateRequest.model_validate(raw_body)
    except (ValueError, ValidationError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid version payload: {exc}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    created = await add_prompt_version(
        pool,
        prompt_name,
        system_template=payload.system_template,
        variables=payload.variables,
        note=payload.note,
    )
    if created is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Prompt '{prompt_name}' not found.",
                    "type": "not_found_error",
                    "code": "prompt_not_found",
                }
            },
        )
    return JSONResponse(status_code=201, content=created)


@app.post("/api/prompts/{prompt_name}/promote")
async def api_promote_prompt_version(request: Request, prompt_name: str) -> Response:
    """Promote version n as active for prompt_name without redeploy (Bearer ADMIN_TOKEN or cookie)."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        raw_body = await request.json()
        payload = PromptPromoteRequest.model_validate(raw_body)
    except (ValueError, ValidationError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid promote payload: {exc}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    promoted = await promote_prompt_version(pool, prompt_name, payload.version)
    if promoted is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Prompt '{prompt_name}' version {payload.version} not found.",
                    "type": "not_found_error",
                    "code": "prompt_version_not_found",
                }
            },
        )
    return JSONResponse(status_code=200, content=promoted)


def _available_eval_models() -> list[str]:
    settings = get_settings()
    catalog_models = [entry.model_id for entry in build_catalog(settings)]
    if "mock" not in catalog_models:
        catalog_models.append("mock")
    return catalog_models


@app.get("/evals", response_class=HTMLResponse)
async def evals_page(request: Request, msg: str = "") -> Response:
    """Render /evals listing eval datasets, runs, and the New Run submission form."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    pool = await _get_db_pool(request)
    data = await list_eval_datasets_and_runs(pool)
    return templates.TemplateResponse(
        request=request,
        name="evals.html",
        context={
            "datasets": data["datasets"],
            "runs": data["runs"],
            "models": _available_eval_models(),
            "flash_msg": msg,
        },
    )


@app.post("/evals/runs")
async def evals_create_run_form(request: Request) -> Response:
    """Queue a new eval run from the /evals New Run HTML form."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    raw_ds_id = (parsed.get("dataset_id") or [""])[0].strip()
    raw_versions = parsed.get("versions") or []
    model_1 = (parsed.get("model_1") or [""])[0].strip()
    model_2 = (parsed.get("model_2") or [""])[0].strip()

    try:
        ds_uuid = UUID(raw_ds_id)
    except ValueError:
        return RedirectResponse(url="/evals?msg=Select+a+valid+dataset", status_code=303)

    versions: list[int] = []
    for rv in raw_versions:
        for tok in rv.split(","):
            tok = tok.strip()
            if tok.isdigit() and int(tok) >= 1:
                versions.append(int(tok))
    models = [m for m in (model_1, model_2) if m]

    if not versions or not models:
        return RedirectResponse(url="/evals?msg=Select+at+least+one+version+and+model", status_code=303)

    pool = await _get_db_pool(request)
    created = await create_eval_run(
        pool,
        dataset_id=ds_uuid,
        versions=versions,
        models=models,
    )
    if created is None:
        return RedirectResponse(url="/evals?msg=Dataset+not+found", status_code=303)

    wake_event = getattr(request.app.state, "eval_wake_event", None)
    if wake_event is not None:
        wake_event.set()
    return RedirectResponse(url=f"/evals/runs/{created['id']}", status_code=303)


@app.get("/evals/runs/{run_id}", response_class=HTMLResponse)
async def eval_run_detail_page(request: Request, run_id: str, msg: str = "") -> Response:
    """Render version x model accuracy/latency/cost matrix, Promote button, and per-case drill-down."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    try:
        run_uuid = UUID(run_id)
    except ValueError:
        safe_id = html.escape(run_id)
        return HTMLResponse(content=f"<h1>400</h1><p>Invalid run id <code>{safe_id}</code>.</p>", status_code=400)

    pool = await _get_db_pool(request)
    run_detail = await fetch_eval_run_detail(pool, run_uuid)
    if run_detail is None:
        safe_id = html.escape(run_id)
        return HTMLResponse(
            content=f"<h1>404</h1><p>Eval run <code>{safe_id}</code> not found.</p><p><a href='/evals'>Back</a></p>",
            status_code=404,
        )

    return templates.TemplateResponse(
        request=request,
        name="eval_run_detail.html",
        context={"run": run_detail, "flash_msg": msg},
    )


@app.post("/api/evals/runs")
async def api_create_eval_run(request: Request) -> Response:
    """Create a queued eval run via JSON API (Bearer ADMIN_TOKEN or cookie)."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        raw_body = await request.json()
        payload = EvalRunCreateRequest.model_validate(raw_body)
    except (ValueError, ValidationError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid eval run payload: {exc}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    created = await create_eval_run(
        pool,
        dataset_id=payload.dataset_id,
        versions=payload.versions,
        models=payload.models,
    )
    if created is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Dataset '{payload.dataset_id}' not found.",
                    "type": "not_found_error",
                    "code": "dataset_not_found",
                }
            },
        )
    wake_event = getattr(request.app.state, "eval_wake_event", None)
    if wake_event is not None:
        wake_event.set()
    return JSONResponse(status_code=201, content=created)


@app.get("/api/evals/runs/{run_id}")
async def api_get_eval_run(request: Request, run_id: str) -> Response:
    """Return JSON eval run status, version x model matrix, and per-case results."""
    if not is_admin_authenticated(request):
        return unauthorized_json_response()

    try:
        run_uuid = UUID(run_id)
    except ValueError:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": f"Invalid run UUID '{run_id}'.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    run_detail = await fetch_eval_run_detail(pool, run_uuid)
    if run_detail is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Eval run '{run_id}' not found.",
                    "type": "not_found_error",
                    "code": "eval_run_not_found",
                }
            },
        )
    return JSONResponse(status_code=200, content=run_detail)


AGENT_BROWSER_COOKIE = "tomato_agent_browser"
AGENT_SESSION_COOKIE = "tomato_agent_session"
AGENT_RPM_LIMIT = 10

_agent_rate_mem: dict[tuple[str, int], int] = {}


def clear_agent_rate_limits() -> None:
    """Reset in-memory fallback counters for /agent rate limiting (used in tests)."""
    _agent_rate_mem.clear()


def _resolve_browser_id(request: Request) -> tuple[str, str]:
    """Return (rate_limit_key, cookie_value_to_set) identifying a browser cleanly."""
    existing = (request.cookies.get(AGENT_BROWSER_COOKIE) or "").strip()
    if existing:
        return f"browser:{existing}", existing
    new_cookie = secrets.token_hex(16)
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_host = forwarded or (request.client.host if request.client else "unknown")
    return f"ip:{client_host}", new_cookie


def _set_agent_cookies(
    response: Response,
    request: Request,
    *,
    browser_cookie: str,
    session_id: str,
) -> None:
    secure_flag = is_https_request(request)
    response.set_cookie(
        key=AGENT_BROWSER_COOKIE,
        value=browser_cookie,
        httponly=True,
        samesite="lax",
        secure=secure_flag,
        path="/",
        max_age=60 * 60 * 24 * 30,
    )
    response.set_cookie(
        key=AGENT_SESSION_COOKIE,
        value=session_id,
        httponly=True,
        samesite="lax",
        secure=secure_flag,
        path="/",
        max_age=60 * 60 * 24 * 7,
    )


async def _get_agent_remaining_rpm(request: Request, rate_key: str) -> int:
    epoch_min = int(time.time() // 60)
    redis = getattr(request.app.state, "redis", None)
    redis_key = f"agent_rl:{rate_key}:{epoch_min}"
    count = 0
    if redis is not None:
        try:
            raw = await redis.get(redis_key)
            count = int(raw) if raw is not None else 0
            return max(0, AGENT_RPM_LIMIT - count)
        except (RedisError, OSError, TimeoutError, TypeError, ValueError):
            pass
    count = _agent_rate_mem.get((rate_key, epoch_min), 0)
    return max(0, AGENT_RPM_LIMIT - count)


async def _consume_agent_rate_limit(request: Request, rate_key: str) -> tuple[bool, int, int]:
    """Enforce 10 messages/minute per browser via Redis pipeline (with in-memory fallback)."""
    now = time.time()
    epoch_min = int(now // 60)
    retry_after = max(1, 60 - int(now % 60))
    redis = getattr(request.app.state, "redis", None)
    redis_key = f"agent_rl:{rate_key}:{epoch_min}"

    if redis is not None:
        try:
            async with redis.pipeline(transaction=True) as pipe:
                pipe.incr(redis_key)
                pipe.expire(redis_key, 70)
                results = await pipe.execute()
            count = int(results[0])
            allowed = count <= AGENT_RPM_LIMIT
            return allowed, max(0, AGENT_RPM_LIMIT - count), retry_after
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Agent rate-limit Redis fallback (%s)", type(exc).__name__)

    # Prune stale minute buckets cleanly in fallback dict
    stale = [k for k in _agent_rate_mem if k[1] < epoch_min]
    for k in stale:
        _agent_rate_mem.pop(k, None)

    mem_key = (rate_key, epoch_min)
    count = _agent_rate_mem.get(mem_key, 0) + 1
    _agent_rate_mem[mem_key] = count
    allowed = count <= AGENT_RPM_LIMIT
    return allowed, max(0, AGENT_RPM_LIMIT - count), retry_after


def _sanitize_session_id(raw: str | None) -> str:
    clean = (raw or "").strip()
    if clean and len(clean) <= 64 and all(ch.isalnum() or ch in "-_" for ch in clean):
        return clean
    return f"agent-{secrets.token_hex(8)}"


async def _fetch_session_traces_with_grace(
    pool,
    *,
    session_id: str,
    request_ids: list[str],
) -> tuple[list[dict], bool]:
    traces = await fetch_session_traces(pool, session_id, request_ids)
    expected = len(request_ids)
    if expected > len(traces):
        # Gateway pushes trace events asynchronously after response; poll briefly once off the hot path.
        await asyncio.sleep(0.25)
        traces = await fetch_session_traces(pool, session_id, request_ids)
    return traces, len(traces) < expected


@app.get("/agent", response_class=HTMLResponse)
async def agent_page(request: Request) -> Response:
    """Public Tomato refund-resolution chat UI with server-side session traces panel."""
    rate_key, browser_cookie = _resolve_browser_id(request)
    session_id = _sanitize_session_id(request.cookies.get(AGENT_SESSION_COOKIE))
    snapshot = get_session_snapshot(session_id)
    pool = await _get_db_pool(request)
    traces = await fetch_session_traces(pool, session_id, snapshot["request_ids"])
    remaining = await _get_agent_remaining_rpm(request, rate_key)

    resp = templates.TemplateResponse(
        request=request,
        name="agent.html",
        context={
            "session_id": session_id,
            "messages": snapshot["display_messages"],
            "traces": traces,
            "pending_traces": len(traces) < len(snapshot["request_ids"]),
            "rate_remaining": remaining,
            "error_msg": None,
        },
    )
    _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=session_id)
    return resp


@app.post("/agent/reset")
async def agent_reset(request: Request) -> RedirectResponse:
    """Reset the current browser's agent conversation and issue a fresh session ID."""
    _, browser_cookie = _resolve_browser_id(request)
    old_sid = (request.cookies.get(AGENT_SESSION_COOKIE) or "").strip()
    if old_sid:
        reset_session(old_sid)
    new_sid = f"agent-{secrets.token_hex(8)}"
    resp = RedirectResponse(url="/agent", status_code=303)
    _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=new_sid)
    return resp


@app.get("/agent/traces", response_class=HTMLResponse)
async def agent_traces_partial(request: Request, session_id: str = "") -> Response:
    """Return the server-rendered traces side-panel partial for the current agent session."""
    sid = _sanitize_session_id(session_id or request.cookies.get(AGENT_SESSION_COOKIE))
    snapshot = get_session_snapshot(sid)
    pool = await _get_db_pool(request)
    traces = await fetch_session_traces(pool, sid, snapshot["request_ids"])
    return templates.TemplateResponse(
        request=request,
        name="agent_traces_partial.html",
        context={
            "session_id": sid,
            "traces": traces,
            "pending_traces": len(traces) < len(snapshot["request_ids"]),
        },
    )


@app.get("/agent/chat")
async def agent_chat_get_redirect() -> RedirectResponse:
    """Redirect browser GET /agent/chat reloads cleanly back to /agent."""
    return RedirectResponse(url="/agent", status_code=303)


@app.post("/agent/chat")
async def agent_chat(request: Request) -> Response:
    """Handle a customer message, run up to 6 tool rounds via gateway, and render chat + traces."""
    rate_key, browser_cookie = _resolve_browser_id(request)
    accepts_json = "application/json" in (request.headers.get("accept") or "").lower()
    content_type = (request.headers.get("content-type") or "").lower()

    raw_bytes = await request.body()
    form_sid = ""
    user_msg = ""
    if "application/json" in content_type:
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(body, dict):
                user_msg = str(body.get("message") or "").strip()
                form_sid = str(body.get("session_id") or "").strip()
        except ValueError:
            pass
    else:
        parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
        user_msg = (parsed.get("message") or [""])[0].strip()
        form_sid = (parsed.get("session_id") or [""])[0].strip()

    session_id = _sanitize_session_id(request.cookies.get(AGENT_SESSION_COOKIE) or form_sid)
    pool = await _get_db_pool(request)

    allowed, remaining, retry_after = await _consume_agent_rate_limit(request, rate_key)
    if not allowed:
        snapshot = get_session_snapshot(session_id)
        traces = await fetch_session_traces(pool, session_id, snapshot["request_ids"])
        err_text = f"Rate limit exceeded: max {AGENT_RPM_LIMIT} messages per minute per browser. Try again in {retry_after}s."
        if accepts_json:
            resp = JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "error": {
                        "message": err_text,
                        "type": "rate_limit_error",
                        "code": "agent_rate_limit_exceeded",
                    }
                },
            )
            _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=session_id)
            return resp

        resp = templates.TemplateResponse(
            request=request,
            name="agent.html",
            context={
                "session_id": session_id,
                "messages": snapshot["display_messages"],
                "traces": traces,
                "pending_traces": False,
                "rate_remaining": 0,
                "error_msg": err_text,
            },
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
        _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=session_id)
        return resp

    if not user_msg:
        snapshot = get_session_snapshot(session_id)
        traces = await fetch_session_traces(pool, session_id, snapshot["request_ids"])
        err_text = "Please enter a message before sending."
        if accepts_json:
            return JSONResponse(status_code=400, content={"error": {"message": err_text}})
        resp = templates.TemplateResponse(
            request=request,
            name="agent.html",
            context={
                "session_id": session_id,
                "messages": snapshot["display_messages"],
                "traces": traces,
                "pending_traces": False,
                "rate_remaining": remaining,
                "error_msg": err_text,
            },
            status_code=400,
        )
        _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=session_id)
        return resp

    error_msg: str | None = None
    status_code = 200
    reply_text = ""
    turn_req_ids: list[str] = []

    try:
        turn = await run_agent_turn(pool, session_id=session_id, user_message=user_msg)
        reply_text = turn.reply
        turn_req_ids = turn.request_ids
    except AgentConfigurationError as exc:
        status_code = 503
        error_msg = str(exc)
    except (APIStatusError, APIError) as exc:
        status_code = 502
        error_msg = f"Gateway request failed: {exc}"
    except Exception as exc:  # noqa: BLE001 - prevent unhandled 500 on public agent chat page
        logger.exception("Agent chat turn failed: %s", type(exc).__name__)
        status_code = 502
        error_msg = f"Agent error ({type(exc).__name__})."

    snapshot = get_session_snapshot(session_id)
    traces, pending = await _fetch_session_traces_with_grace(
        pool,
        session_id=session_id,
        request_ids=snapshot["request_ids"],
    )

    if accepts_json:
        payload = {
            "session_id": session_id,
            "reply": reply_text,
            "request_ids": turn_req_ids,
            "all_request_ids": snapshot["request_ids"],
            "traces": traces,
            "error": error_msg,
        }
        resp = JSONResponse(status_code=status_code, content=payload)
        _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=session_id)
        return resp

    resp = templates.TemplateResponse(
        request=request,
        name="agent.html",
        context={
            "session_id": session_id,
            "messages": snapshot["display_messages"],
            "traces": traces,
            "pending_traces": pending,
            "rate_remaining": remaining,
            "error_msg": error_msg,
        },
        status_code=status_code,
    )
    _set_agent_cookies(resp, request, browser_cookie=browser_cookie, session_id=session_id)
    return resp


class _BearerProtectedMCPApp:
    """ASGI wrapper requiring Bearer ADMIN_TOKEN before delegating /mcp requests to FastMCP."""

    def __init__(self, host_app: FastAPI) -> None:
        self._app = host_app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            return
        req = Request(scope)
        if not has_valid_bearer_token(req):
            unauth = JSONResponse(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                content={
                    "error": {
                        "message": "Valid Authorization: Bearer <ADMIN_TOKEN> header required for MCP.",
                        "type": "authentication_error",
                        "code": "unauthorized",
                    }
                },
            )
            await unauth(scope, receive, send)
            return

        mcp_http_app = getattr(self._app.state, "mcp_http_app", None)
        if mcp_http_app is None:
            unavailable = JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "MCP server is not initialized.",
                        "type": "server_error",
                        "code": "mcp_not_ready",
                    }
                },
            )
            await unavailable(scope, receive, send)
            return

        clean_scope = dict(scope)
        if clean_scope.get("path") == "/mcp/":
            clean_scope["path"] = "/mcp"
            clean_scope["raw_path"] = b"/mcp"
        await mcp_http_app(clean_scope, receive, send)


_mcp_asgi = _BearerProtectedMCPApp(app)
app.router.routes.append(
    Route(
        "/mcp",
        endpoint=_mcp_asgi,
        methods=["GET", "POST", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
)
app.router.routes.append(
    Route(
        "/mcp/",
        endpoint=_mcp_asgi,
        methods=["GET", "POST", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
)

