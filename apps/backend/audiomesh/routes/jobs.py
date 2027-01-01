"""Versioned async job API."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..job_service import JOB_TYPES, create_job, get_job, process_next
from ..object_store import object_store

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])


class JobCreateRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)


class JobResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    progress: int
    stage: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None


def _to_response(job) -> JobResponse:
    return JobResponse(
        job_id=job.id,
        job_type=job.job_type,
        status=job.status,
        progress=job.progress,
        stage=job.stage,
        result=job.result,
        error=job.error,
    )


@router.post("/{job_type}", status_code=status.HTTP_202_ACCEPTED, response_model=JobResponse)
async def submit_job(
    job_type: str,
    body: JobCreateRequest,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> JobResponse:
    if job_type not in JOB_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported job type: {job_type}")
    job = create_job(job_type, body.payload, idempotency_key=idempotency_key)
    return _to_response(job)


@router.get("/{job_id}", response_model=JobResponse)
async def read_job(job_id: str) -> JobResponse:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _to_response(job)


@router.get("/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    async def stream():
        while True:
            job = get_job(job_id)
            if job is None:
                yield f"data: {json.dumps({'error': 'not_found'})}\n\n"
                return
            yield f"data: {json.dumps(_to_response(job).model_dump())}\n\n"
            if job.status in {"succeeded", "failed", "cancelled"}:
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.post("/{job_type}/drain")
async def drain_one(job_type: str) -> dict[str, Optional[str]]:
    """Process one queued job. Used by workers and tests."""
    return {"job_id": process_next(job_type)}


storage_router = APIRouter(prefix="/api/v1/storage", tags=["storage"])


class PresignRequest(BaseModel):
    key: str
    expires_seconds: int = 900


@storage_router.post("/presign-upload")
async def presign_upload(body: PresignRequest) -> dict[str, str]:
    return {"url": object_store.presign_put(body.key, body.expires_seconds), "key": body.key}


@storage_router.post("/presign-download")
async def presign_download(body: PresignRequest) -> dict[str, str]:
    return {"url": object_store.presign_get(body.key, body.expires_seconds), "key": body.key}
