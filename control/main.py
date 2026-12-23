"""FastAPI control-plane entrypoint (off the hot path): admin login, HTMX+Chart.js dashboard, and metrics/trace APIs."""

import html
import json
import logging
from pathlib import Path
from urllib.parse import parse_qs, quote_plus
from uuid import UUID

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, ValidationError
from redis.exceptions import RedisError

from control.auth import (
    ADMIN_COOKIE_NAME,
    compute_session_cookie,
    has_valid_admin_cookie,
    is_admin_authenticated,
    is_https_request,
    unauthorized_json_response,
    verify_admin_token,
)
from control.queries import (
    DuplicatePromptError,
    add_prompt_version,
    create_prompt_record,
    fetch_active_key_hashes_for_team,
    fetch_dashboard_data,
    fetch_trace_detail,
    list_prompts_with_versions,
    normalize_window,
    promote_prompt_version,
    update_team_cache_settings,
)
from shared.config import get_settings
from shared.db import create_db_pool
from shared.health import build_lifespan, run_health_check

logger = logging.getLogger(__name__)


class TeamCachePatchRequest(BaseModel):
    """Validated payload for PATCH /api/teams/{id}."""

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

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(
    title="Tomato AI Control Plane",
    version="0.1.0",
    lifespan=build_lifespan("control"),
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


@app.patch("/api/teams/{team_id}")
async def api_patch_team(request: Request, team_id: str) -> Response:
    """Update team cache_threshold / cache_ttl_s (Bearer ADMIN_TOKEN or cookie) and bust Redis auth cache."""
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
        patch = TeamCachePatchRequest.model_validate(raw_body)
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

    if patch.cache_threshold is None and patch.cache_ttl_s is None:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "Provide cache_threshold and/or cache_ttl_s.",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )

    pool = await _get_db_pool(request)
    updated = await update_team_cache_settings(
        pool,
        team_uuid,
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

    redis_client = getattr(request.app.state, "redis", None)
    if redis_client is not None:
        try:
            key_hashes = await fetch_active_key_hashes_for_team(pool, team_uuid)
            if key_hashes:
                async with redis_client.pipeline(transaction=False) as pipe:
                    for kh in key_hashes:
                        pipe.delete(f"auth:key:{kh}")
                    await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis auth invalidation skipped for team=%s: %s", team_id, type(exc).__name__)

    return JSONResponse(status_code=200, content=updated)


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
    """Handle Promote button form post from /prompts."""
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=303)

    raw_bytes = await request.body()
    parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)
    raw_ver = (parsed.get("version") or [""])[0].strip()
    if not raw_ver.isdigit():
        return RedirectResponse(url="/prompts?msg=Invalid+version", status_code=303)

    pool = await _get_db_pool(request)
    promoted = await promote_prompt_version(pool, prompt_name, int(raw_ver))
    if promoted is None:
        return RedirectResponse(url="/prompts?msg=Prompt+version+not+found", status_code=303)

    msg_text = f"Promoted {promoted['name']} to v{promoted['active_version']}"
    return RedirectResponse(url=f"/prompts?msg={quote_plus(msg_text)}", status_code=303)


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
