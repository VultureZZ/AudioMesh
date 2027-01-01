"""
API key authentication middleware.

If API_KEY is not set in environment, any API key (or no key) is accepted.
If API_KEY is set, validates against it using a constant-time comparison.

Credentials are accepted only via the ``X-API-Key`` header. Query-string
``api_key`` values are rejected so secrets do not leak into access logs.
"""
from typing import Callable, Optional

from fastapi import Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from ..config import config

_SKIP_PATHS = frozenset({"/", "/health", "/docs", "/openapi.json", "/redoc"})


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """Middleware for API key authentication."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.method == "OPTIONS" or request.url.path in _SKIP_PATHS:
            return await call_next(request)

        api_key: Optional[str] = request.headers.get("X-API-Key")

        if not config.validate_api_key(api_key):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing API key"},
            )

        request.state.api_key = api_key or "anonymous"
        return await call_next(request)
