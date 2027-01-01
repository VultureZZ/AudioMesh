"""JSON logs, request IDs, Prometheus metrics, and optional Sentry."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("audiomesh.access")

_METRICS = {
    "requests_total": 0,
    "requests_failed": 0,
}


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
            "job_id": getattr(record, "job_id", None),
        }
        return json.dumps(payload)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if dsn:
        try:
            import sentry_sdk

            sentry_sdk.init(dsn=dsn, traces_sample_rate=0.0)
        except Exception:
            logger.warning("Sentry SDK is not installed; continuing without Sentry")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.time()
        response = await call_next(request)
        _METRICS["requests_total"] += 1
        if response.status_code >= 500:
            _METRICS["requests_failed"] += 1
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request",
            extra={"request_id": request_id, "job_id": request.headers.get("X-Job-ID")},
        )
        response.headers["X-Response-Time-Ms"] = str(int((time.time() - started) * 1000))
        return response


def metrics_payload() -> str:
    lines = [
        "# HELP audiomesh_requests_total Total HTTP requests",
        "# TYPE audiomesh_requests_total counter",
        f"audiomesh_requests_total {_METRICS['requests_total']}",
        "# HELP audiomesh_requests_failed Failed HTTP requests",
        "# TYPE audiomesh_requests_failed counter",
        f"audiomesh_requests_failed {_METRICS['requests_failed']}",
    ]
    return "\n".join(lines) + "\n"
