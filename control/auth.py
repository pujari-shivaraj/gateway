"""Admin cookie and Bearer token authentication helpers for control service (off the hot path)."""

import hashlib
import hmac

from fastapi import Request
from fastapi.responses import JSONResponse

from shared.config import Settings, get_settings

ADMIN_COOKIE_NAME = "tomato_admin_session"


def _configured_admin_token(settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    return cfg.ADMIN_TOKEN.strip()


def compute_session_cookie(admin_token: str) -> str:
    """Derive a deterministic HMAC-SHA256 session cookie token without storing raw ADMIN_TOKEN."""
    return hmac.new(
        admin_token.encode("utf-8"),
        b"tomato-control-admin-session",
        hashlib.sha256,
    ).hexdigest()


def verify_admin_token(candidate: str, settings: Settings | None = None) -> bool:
    """Constant-time verify provided ADMIN_TOKEN; rejects empty configured tokens."""
    expected = _configured_admin_token(settings)
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.strip(), expected)


def has_valid_admin_cookie(request: Request, settings: Settings | None = None) -> bool:
    """Return True if the request carries a valid HTTP-only admin session cookie."""
    expected_token = _configured_admin_token(settings)
    if not expected_token:
        return False
    cookie_val = request.cookies.get(ADMIN_COOKIE_NAME, "")
    if not cookie_val:
        return False
    return hmac.compare_digest(cookie_val, compute_session_cookie(expected_token))


def has_valid_bearer_token(request: Request, settings: Settings | None = None) -> bool:
    """Return True if Authorization: Bearer matches ADMIN_TOKEN."""
    auth_header = (request.headers.get("authorization") or "").strip()
    if not auth_header:
        return False
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return False
    return verify_admin_token(token, settings=settings)


def is_admin_authenticated(request: Request, settings: Settings | None = None) -> bool:
    """Allow either valid admin HTTP-only session cookie or Bearer ADMIN_TOKEN."""
    return has_valid_admin_cookie(request, settings=settings) or has_valid_bearer_token(
        request, settings=settings
    )


def unauthorized_json_response() -> JSONResponse:
    """Return OpenAI-shaped 401 JSON error for control-plane API routes."""
    return JSONResponse(
        status_code=401,
        content={
            "error": {
                "message": "Valid ADMIN_TOKEN cookie or Bearer token required.",
                "type": "authentication_error",
                "code": "unauthorized",
            }
        },
    )


def is_https_request(request: Request) -> bool:
    """Detect HTTPS behind reverse proxies (Render) to mark cookies Secure in production."""
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"
