"""
API key and session authentication middleware.

Accepts ``X-API-Key`` (legacy env key or hashed tenant key) or an HttpOnly
``audiomesh_session`` cookie. Query-string keys are rejected.
"""
from typing import Callable, Optional

from fastapi import Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from ..auth_store import lookup_api_key, session_is_valid
from ..config import config

_SKIP_PATHS = frozenset(
    {
        "/",
        "/health",
        "/health/live",
        "/health/ready",
        "/docs",
        "/openapi.json",
        "/redoc",
        "/api/v1/auth/login",
    }
)


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.method == "OPTIONS" or request.url.path in _SKIP_PATHS:
            return await call_next(request)

        api_key: Optional[str] = request.headers.get("X-API-Key")
        session_id = request.cookies.get("audiomesh_session")
        issued = lookup_api_key(api_key)
        legacy_ok = config.validate_api_key(api_key)
        session_ok = session_is_valid(session_id)
        authorized = legacy_ok or issued is not None or session_ok
        request.state.is_admin = bool(legacy_ok or session_ok)
        request.state.tenant_id = issued.tenant_id if issued is not None else "default"
        if config.requires_api_key and not authorized:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing API key"},
            )
        if not config.requires_api_key and api_key and not (
            config.validate_api_key(api_key) or lookup_api_key(api_key) is not None
        ):
            # Optional legacy mode still accepts missing keys.
            pass

        request.state.api_key = api_key or session_id or "anonymous"
        return await call_next(request)
