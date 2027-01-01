"""Create, persist, and execute async jobs."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from .db import JobRecord, utcnow
from .object_store import object_store
from .queue import current_queue, retry_or_dead_letter
from .webhooks import deliver_webhook

JOB_TYPES = {"tts", "music", "asr", "podcast-mix"}


def create_job(
    job_type: str,
    payload: dict[str, Any],
    idempotency_key: Optional[str] = None,
    tenant_id: str = "default",
) -> JobRecord:
    if job_type not in JOB_TYPES:
        raise ValueError(f"Unsupported job type: {job_type}")
    from . import db

    db.init_db()
    with db.SessionLocal() as session:
        if idempotency_key:
            existing = (
                session.query(JobRecord)
                .filter(JobRecord.idempotency_key == idempotency_key, JobRecord.tenant_id == tenant_id)
                .one_or_none()
            )
            if existing:
                session.expunge(existing)
                return existing
        job = JobRecord(
            id=str(uuid.uuid4()),
            job_type=job_type,
            tenant_id=tenant_id,
            status="queued",
            idempotency_key=idempotency_key,
            payload=payload,
            progress=0,
            stage="queued",
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        current_queue().enqueue(job_type, job.id, payload)
        session.expunge(job)
        return job


def get_job(job_id: str, tenant_id: Optional[str] = None) -> Optional[JobRecord]:
    from . import db

    db.init_db()
    with db.SessionLocal() as session:
        job = session.get(JobRecord, job_id)
        if job is None:
            return None
        if tenant_id is not None and job.tenant_id != tenant_id:
            return None
        session.expunge(job)
        return job


def update_job(job_id: str, **fields: Any) -> None:
    from . import db

    db.init_db()
    with db.SessionLocal() as session:
        job = session.get(JobRecord, job_id)
        if job is None:
            return
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = utcnow()
        session.commit()


def process_next(job_type: str) -> Optional[str]:
    """Claim and run one job. Inference is mocked unless AUDIOMESH_MOCK_INFERENCE=0."""
    job_id = current_queue().dequeue(job_type)
    if not job_id:
        return None
    job = get_job(job_id)
    if job is None:
        current_queue().ack(job_type, job_id)
        return None
    if job.status == "cancelled":
        current_queue().ack(job_type, job_id)
        return job_id
    attempts = job.attempts + 1
    update_job(job_id, status="running", stage="running", attempts=attempts, progress=10)
    try:
        payload = dict(job.payload or {})
        payload["_tenant_id"] = job.tenant_id
        result = _run_job(job_type, payload)
        latest = get_job(job_id)
        if latest is not None and latest.status == "cancelled":
            current_queue().ack(job_type, job_id)
            return job_id
        update_job(
            job_id,
            status="succeeded",
            stage="complete",
            progress=100,
            result=result,
            error=None,
        )
        current_queue().ack(job_type, job_id)
        webhook_url = (job.payload or {}).get("webhook_url")
        if webhook_url:
            try:
                deliver_webhook(
                    str(webhook_url),
                    {"job_id": job_id, "status": "succeeded", "result": result},
                )
            except Exception:
                update_job(job_id, stage="webhook_failed")
    except Exception as exc:
        next_status = retry_or_dead_letter(job_type, job_id, job.payload or {}, attempts)
        update_job(job_id, status=next_status, error=str(exc), stage="retry" if next_status == "queued" else "failed")
    return job_id


def _live_worker_available(job_type: str) -> bool:
    if job_type == "tts":
        try:
            import qwen_tts  # noqa: F401
            import torch  # noqa: F401
        except Exception:
            return False
        return True
    if job_type == "podcast-mix":
        return True
    return False


def cancel_job(job_id: str) -> Optional[JobRecord]:
    job = get_job(job_id)
    if job is None:
        return None
    if job.status in {"succeeded", "failed", "cancelled"}:
        return job
    update_job(job_id, status="cancelled", stage="cancelled")
    current_queue().remove(job.job_type, job_id)
    return get_job(job_id)


def requeue_abandoned_claims(max_age_seconds: float = 60) -> int:
    recovered = 0
    for job_type in JOB_TYPES:
        recovered += len(current_queue().requeue_stale(job_type, max_age_seconds))
    return recovered


def _run_job(job_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    import os

    if os.getenv("AUDIOMESH_MOCK_INFERENCE", "0") == "1":
        key = f"{(payload or {}).get('_tenant_id', 'default')}/jobs/{job_type}/{uuid.uuid4()}.txt"
        object_store.put_bytes(key, b"mock-output", "text/plain")
        return {"object_key": key, "download_url": object_store.presign_get(key), "mocked": True}

    if not _live_worker_available(job_type):
        raise RuntimeError(f"No capable worker is available for live {job_type} jobs")

    if job_type == "tts":
        from .services.voice_generator import voice_generator

        output_path = voice_generator.generate_speech(
            transcript=payload["transcript"],
            speakers=payload["speakers"],
            language=payload.get("language", "en"),
        )
        data = output_path.read_bytes()
        key = f"{payload.get('_tenant_id', 'default')}/tts/{output_path.name}"
        object_store.put_bytes(key, data, "audio/wav")
        return {"object_key": key, "download_url": object_store.presign_get(key)}

    raise RuntimeError(f"Live execution for {job_type} requires a GPU worker")
