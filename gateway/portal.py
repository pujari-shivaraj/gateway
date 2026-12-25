"""Developer landing portal (GET /) and off-hot-path reverse proxy to Control service."""

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
import httpx

from shared.catalog import build_catalog
from shared.config import Settings, get_settings
from shared.health import run_health_check

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Wait up to 70s for Render's sleeping control container to wake up on demand.
PROXY_TIMEOUT = httpx.Timeout(connect=5.0, read=70.0, write=10.0, pool=5.0)

PROXY_METHODS = ["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS", "HEAD"]
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-encoding",
        "content-length",
    }
)

router = APIRouter(tags=["portal"])


def resolve_control_url(request: Request, settings: Settings | None = None) -> str:
    """Resolve the Control Plane base URL for links and off-hot-path proxying."""
    cfg = settings or get_settings()
    raw = (cfg.CONTROL_URL or "").strip().rstrip("/")
    req_host = (request.headers.get("host") or request.url.hostname or "").lower()
    if req_host.endswith(".onrender.com") and (not raw or "localhost" in raw or "127.0.0.1" in raw):
        return "https://tomato-control.onrender.com"
    return raw or "http://localhost:8001"


def _gateway_origin(request: Request) -> str:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    if host:
        return f"{proto}://{host}"
    return str(request.base_url).rstrip("/")


@router.get("/", response_model=None)
async def gateway_portal(request: Request) -> Response:
    """Serve the Tomato AI Gateway Developer Portal (HTML) or JSON summary for API clients."""
    settings = get_settings()
    health_resp = await run_health_check(request.app, service="gateway")
    try:
        health_data: dict[str, Any] = json.loads(health_resp.body.decode("utf-8"))
    except ValueError:
        health_data = {"status": "error", "service": "gateway", "postgres": "unknown", "redis": "unknown"}

    control_url = resolve_control_url(request, settings)
    origin = _gateway_origin(request)
    accept = (request.headers.get("accept") or "").lower()
    if "application/json" in accept and "text/html" not in accept:
        return JSONResponse(
            status_code=health_resp.status_code,
            content={
                "service": "gateway",
                "status": health_data.get("status", "ok"),
                "postgres": health_data.get("postgres", "unknown"),
                "redis": health_data.get("redis", "unknown"),
                "control_url": control_url,
                "endpoints": {
                    "chat_completions": f"{origin}/v1/chat/completions",
                    "health": f"{origin}/health",
                    "agent": f"{origin}/agent",
                    "dashboard": f"{origin}/dashboard",
                    "mcp": f"{origin}/mcp",
                },
            },
        )

    catalog = build_catalog(settings)
    providers_map: dict[str, dict[str, Any]] = {}
    api_key_set = {
        "groq": bool(settings.GROQ_API_KEY.strip()),
        "gemini": bool(settings.GEMINI_API_KEY.strip()),
        "openrouter": bool(settings.OPENROUTER_API_KEY.strip()),
    }
    for entry in catalog:
        if entry.provider == "mock":
            continue
        p = providers_map.setdefault(
            entry.provider,
            {"name": entry.provider, "configured": api_key_set.get(entry.provider, False), "models": []},
        )
        p["models"].append(
            {
                "id": entry.model_id,
                "inr_in_per_1m": round(entry.usd_in_per_1m * settings.USD_INR_RATE, 2),
                "inr_out_per_1m": round(entry.usd_out_per_1m * settings.USD_INR_RATE, 2),
                "rank": entry.quality_rank,
            }
        )

    return templates.TemplateResponse(
        request=request,
        name="portal.html",
        context={
            "health": health_data,
            "gateway_origin": origin,
            "control_url": control_url,
            "providers": list(providers_map.values()),
            "eval_hooks_enabled": bool(settings.EVAL_HOOKS_ENABLED),
        },
    )


@router.get("/admin", include_in_schema=False)
async def admin_redirect() -> RedirectResponse:
    """Redirect /admin to /dashboard for convenience."""
    return RedirectResponse(url="/dashboard", status_code=303)


def _rewrite_upstream_headers(
    headers: httpx.Headers,
    *,
    control_base: str,
) -> list[tuple[bytes, bytes]]:
    """Build Starlette raw_headers preserving multiple Set-Cookie entries and rewriting Location."""
    raw: list[tuple[bytes, bytes]] = []
    for k_bytes, v_bytes in headers.raw:
        k_lower = k_bytes.decode("latin-1").lower()
        if k_lower in HOP_BY_HOP_HEADERS:
            continue
        if k_lower == "location":
            loc = v_bytes.decode("latin-1")
            if loc.startswith(control_base):
                loc = loc[len(control_base) :] or "/"
            raw.append((b"location", loc.encode("latin-1")))
            continue
        raw.append((k_bytes, v_bytes))
    return raw


async def _proxy_to_control(request: Request) -> Response:
    """Forward Control UI, Dashboard, Agent, and MCP traffic transparently off the hot path."""
    settings = get_settings()
    control_base = resolve_control_url(request, settings)
    path = request.url.path
    query = request.url.query
    target_url = f"{control_base}{path}" + (f"?{query}" if query else "")

    fwd_headers: dict[str, str] = {}
    for name, val in request.headers.items():
        low = name.lower()
        if low in {"host", "content-length", "connection"}:
            continue
        if low == "accept-encoding":
            continue
        fwd_headers[name] = val
    fwd_headers["accept-encoding"] = "identity"
    if "x-forwarded-proto" not in {k.lower() for k in fwd_headers}:
        fwd_headers["x-forwarded-proto"] = request.url.scheme

    body = await request.body()
    client: httpx.AsyncClient | None = getattr(request.app.state, "http_client", None)
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=PROXY_TIMEOUT)

    try:
        upstream_req = client.build_request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            content=body,
            extensions={"timeout": PROXY_TIMEOUT.as_dict()},
        )
        upstream_resp = await client.send(upstream_req, stream=True, follow_redirects=False)
    except httpx.HTTPError as exc:
        if owns_client:
            await client.aclose()
        logger.warning("Control proxy request failed (%s %s): %s", request.method, path, type(exc).__name__)
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": f"Control service unreachable ({type(exc).__name__}).",
                    "type": "upstream_error",
                    "code": "control_unreachable",
                }
            },
        )

    raw_headers = _rewrite_upstream_headers(upstream_resp.headers, control_base=control_base)
    content_type = (upstream_resp.headers.get("content-type") or "").lower()

    if "text/event-stream" in content_type:
        async def _stream_body():
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    if chunk:
                        yield chunk
            finally:
                await upstream_resp.aclose()
                if owns_client:
                    await client.aclose()

        stream_resp = StreamingResponse(
            _stream_body(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
        )
        stream_resp.raw_headers = raw_headers
        return stream_resp

    try:
        content = await upstream_resp.aread()
    finally:
        await upstream_resp.aclose()
        if owns_client:
            await client.aclose()

    resp = Response(content=content, status_code=upstream_resp.status_code)
    resp.raw_headers = raw_headers
    return resp


for _route_path in (
    "/login",
    "/logout",
    "/dashboard",
    "/dashboard/{rest:path}",
    "/traces/{rest:path}",
    "/teams",
    "/teams/{rest:path}",
    "/prompts",
    "/prompts/{rest:path}",
    "/evals",
    "/evals/{rest:path}",
    "/agent",
    "/agent/{rest:path}",
    "/mcp",
    "/mcp/{rest:path}",
    "/api/metrics",
    "/api/spend",
    "/api/providers/{rest:path}",
    "/api/traces",
    "/api/traces/{rest:path}",
    "/api/teams",
    "/api/teams/{rest:path}",
    "/api/prompts",
    "/api/prompts/{rest:path}",
    "/api/evals",
    "/api/evals/{rest:path}",
):
    router.add_api_route(
        _route_path,
        _proxy_to_control,
        methods=PROXY_METHODS,
        include_in_schema=False,
    )
