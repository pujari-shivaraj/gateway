"""FastAPI control-plane entrypoint (off the hot path); serves /health and a Jinja2 HTML placeholder."""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from shared.health import build_lifespan, run_health_check

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(
    title="Tomato AI Control Plane",
    version="0.1.0",
    lifespan=build_lifespan("control"),
)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify Postgres (SELECT 1) and Redis (PING) connectivity for the control service."""
    return await run_health_check(request.app, service="control")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Render the placeholder control-plane landing page."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"service": "control"},
    )
