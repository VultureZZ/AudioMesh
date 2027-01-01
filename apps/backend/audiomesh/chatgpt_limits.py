"""Per-tenant ChatGPT capacity limits: rate, text length, duration, and queue depth."""

from __future__ import annotations

import os
import time
from collections import defaultdict

from fastapi import HTTPException

_WINDOWS: dict[str, list[float]] = defaultdict(list)


def reset_chatgpt_limits() -> None:
    _WINDOWS.clear()


def _int_env(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def check_rate_limit(tenant_id: str) -> None:
    limit = _int_env("CHATGPT_RATE_LIMIT_PER_MINUTE", 30)
    now = time.time()
    window = [stamp for stamp in _WINDOWS[tenant_id] if stamp > now - 60]
    if len(window) >= limit:
        _WINDOWS[tenant_id] = window
        raise HTTPException(
            status_code=429,
            detail=f"ChatGPT rate limit exceeded: {limit} requests per minute for this tenant",
        )
    window.append(now)
    _WINDOWS[tenant_id] = window


def check_text_length(text: str, *, long_form: bool = False) -> None:
    cap = _int_env("CHATGPT_LONG_TEXT_MAX_CHARS", 8000) if long_form else _int_env("CHATGPT_SHORT_TEXT_MAX_CHARS", 500)
    if len(text) > cap:
        raise HTTPException(status_code=400, detail=f"Text exceeds the {cap} character cap")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text is required")


def estimate_speech_seconds(text: str) -> float:
    return max(0.4, len(text) / 15.0)


def check_duration(seconds: float, *, long_form: bool = False) -> None:
    cap = float(os.getenv("CHATGPT_LONG_MAX_SECONDS", "180") if long_form else os.getenv("CHATGPT_SHORT_MAX_SECONDS", "45"))
    if seconds > cap:
        raise HTTPException(status_code=400, detail=f"Estimated duration exceeds the {cap:.0f}s cap")


def check_queue_depth(job_type: str, tenant_id: str) -> None:
    from . import db
    from .db import JobRecord
    from .queue import current_queue

    max_queue = _int_env("CHATGPT_MAX_QUEUE_DEPTH", 20)
    max_tenant = _int_env("CHATGPT_MAX_TENANT_QUEUE_DEPTH", 5)
    depth = current_queue().depth(job_type)
    if depth >= max_queue:
        raise HTTPException(
            status_code=429,
            detail=f"AudioMesh queue is full ({depth}/{max_queue} {job_type} jobs). Retry later.",
        )
    db.init_db()
    with db.SessionLocal() as session:
        tenant_queued = (
            session.query(JobRecord)
            .filter(
                JobRecord.tenant_id == tenant_id,
                JobRecord.job_type == job_type,
                JobRecord.status.in_(("queued", "running")),
            )
            .count()
        )
    if tenant_queued >= max_tenant:
        raise HTTPException(
            status_code=429,
            detail=f"Tenant queue is full ({tenant_queued}/{max_tenant} active {job_type} jobs). Retry later.",
        )


def require_scope(scopes: str, needed: str) -> None:
    granted = set((scopes or "").split())
    if needed not in granted and "audio.write" not in granted and needed == "audio.read":
        if "audio.read" not in granted and "audio.write" not in granted:
            raise HTTPException(status_code=403, detail=f"Missing required scope: {needed}")
    elif needed not in granted:
        raise HTTPException(status_code=403, detail=f"Missing required scope: {needed}")
