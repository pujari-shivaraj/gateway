"""FastAPI control-plane entrypoint (off the hot path): admin login, HTMX+Chart.js dashboard, and metrics/trace APIs."""

import asyncio
import html
import json
import logging
from pathlib import Path
import secrets
import time
from urllib.parse import parse_qs, quote_plus
from uuid import UUID

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
import httpx
from openai import APIError, APIStatusError
from pydantic import BaseModel, Field, ValidationError
from redis.exceptions import RedisError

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
    is_admin_authenticated,
    is_https_request,
    unauthorized_json_response,
    verify_admin_token,
)
from control.evals import run_eval_loop
from control.queries import (
    DuplicatePromptError,
    add_prompt_version,
    create_eval_run,
    create_prompt_record,
    fetch_active_key_hashes_for_team,
    fetch_dashboard_data,
    fetch_eval_run_detail,
    fetch_session_traces,
    fetch_trace_detail,
    list_eval_datasets_and_runs,
    list_prompts_with_versions,
    normalize_window,
    promote_prompt_version,
    update_team_cache_settings,
)
from shared.catalog import build_catalog
from shared.config import get_settings
from shared.db import create_db_pool
from shared.health import build_lifespan, run_health_check

logger = logging.getLogger(__name__)


async def _on_control_startup(app: FastAPI) -> None:
    """Start the background eval runner loop alongside shared httpx client."""
    app.state.eval_stop_event = asyncio.Event()
    app.state.eval_http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=70.0, write=10.0, pool=5.0)
    )
    app.state.eval_runner_task = asyncio.create_task(run_eval_loop(app))


async def _on_control_shutdown(app: FastAPI) -> None:
    """Gracefully stop background eval runner task and close its httpx client."""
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

