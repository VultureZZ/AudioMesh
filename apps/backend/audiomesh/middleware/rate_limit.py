"""
Rate limiting middleware.

Implements per-API-key rate limiting with configurable requests per minute.
"""
import time
from collections import defaultdict
from typing import Callable

from fastapi import Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from ..config import config

_SKIP_PATHS = frozenset({"/", "/health", "/docs", "/openapi.json", "/redoc", "/mcp", "/openai/actions/openapi.json"})
_SKIP_PREFIXES = ("/.well-known/", "/oauth/", "/public/audio/")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Middleware for rate limiting per API key."""

    def __init__(self, app, requests_per_minute: int = None):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute or config.RATE_LIMIT_PER_MINUTE
        self.request_timestamps: dict[str, list[float]] = defaultdict(list)
        self.window_seconds = 60

    def _cleanup_old_requests(self, api_key: str) -> None:
        current_time = time.time()
        cutoff_time = current_time - self.window_seconds
        self.request_timestamps[api_key] = [
            ts for ts in self.request_timestamps[api_key] if ts > cutoff_time
        ]

    def _check_rate_limit(self, api_key: str) -> tuple[bool, int, int]:
        self._cleanup_old_requests(api_key)
        request_count = len(self.request_timestamps[api_key])
        if request_count >= self.requests_per_minute:
            return False, self.requests_per_minute, 0
        self.request_timestamps[api_key].append(time.time())
        remaining = self.requests_per_minute - request_count - 1
        return True, self.requests_per_minute, remaining

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if request.method == "OPTIONS" or path in _SKIP_PATHS or path.startswith(_SKIP_PREFIXES):
            return await call_next(request)

        api_key = getattr(request.state, "api_key", "anonymous")
        is_allowed, limit, remaining = self._check_rate_limit(api_key)

        if not is_allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": f"Rate limit exceeded: {limit} requests per minute"},
                headers={
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                    "Retry-After": "60",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
