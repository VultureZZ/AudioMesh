"""Versioned async job API."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException, Request, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from ..job_service import JOB_TYPES, _live_worker_available, cancel_job as cancel_queued_job, create_job, get_job
from .. import object_store as object_store_module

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
    request: Request,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> JobResponse:
    if job_type not in JOB_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported job type: {job_type}")
    if os.getenv("AUDIOMESH_MOCK_INFERENCE", "0") != "1" and not _live_worker_available(job_type):
        raise HTTPException(
            status_code=503,
            detail=f"No capable worker is available for live {job_type} jobs",
        )
    webhook_url = body.payload.get("webhook_url")
    if webhook_url:
        from ..webhooks import validate_webhook_url

        try:
            validate_webhook_url(str(webhook_url))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    tenant_id = getattr(request.state, "tenant_id", "default")
    job = create_job(job_type, body.payload, idempotency_key=idempotency_key, tenant_id=tenant_id)
    return _to_response(job)


@router.get("/{job_id}", response_model=JobResponse)
async def read_job(job_id: str, request: Request) -> JobResponse:
    tenant_id = None if getattr(request.state, "is_admin", False) else getattr(request.state, "tenant_id", "default")
    job = get_job(job_id, tenant_id=tenant_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _to_response(job)


def _tenant_scope(request: Request) -> Optional[str]:
    if getattr(request.state, "is_admin", False):
        return None
    return getattr(request.state, "tenant_id", "default")


def _scoped_object_key(request: Request, key: str) -> str:
    tenant_id = getattr(request.state, "tenant_id", "default")
    if getattr(request.state, "is_admin", False):
        return key
    prefix = f"{tenant_id}/"
    if key.startswith(prefix):
        return key
    if "/" in key and key.split("/", 1)[0] not in {"", tenant_id} and key.split("/", 1)[0].startswith("tenant-"):
        raise HTTPException(status_code=404, detail="Object not found")
    return prefix + key.lstrip("/")


@router.get("/{job_id}/events")
async def job_events(job_id: str, request: Request) -> StreamingResponse:
    tenant_id = _tenant_scope(request)
    if get_job(job_id, tenant_id=tenant_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")

    async def stream():
        while True:
            job = get_job(job_id, tenant_id=tenant_id)
            if job is None:
                yield f"data: {json.dumps({'error': 'not_found'})}\n\n"
                return
            yield f"data: {json.dumps(_to_response(job).model_dump())}\n\n"
            if job.status in {"succeeded", "failed", "cancelled"}:
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.post("/{job_id}/cancel", response_model=JobResponse)
async def cancel_job(job_id: str, request: Request) -> JobResponse:
    if get_job(job_id, tenant_id=_tenant_scope(request)) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job = cancel_queued_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _to_response(job)


storage_router = APIRouter(prefix="/api/v1/storage", tags=["storage"])


class PresignRequest(BaseModel):
    key: str
    expires_seconds: int = 900


@storage_router.post("/presign-upload")
async def presign_upload(body: PresignRequest, request: Request) -> dict[str, str]:
    key = _scoped_object_key(request, body.key)
    try:
        return {"url": object_store_module.object_store.presign_put(key, body.expires_seconds), "key": key}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@storage_router.post("/presign-download")
async def presign_download(body: PresignRequest, request: Request) -> dict[str, str]:
    key = _scoped_object_key(request, body.key)
    try:
        return {"url": object_store_module.object_store.presign_get(key, body.expires_seconds), "key": key}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@storage_router.get("/local/{key:path}")
async def download_local_object(key: str, request: Request) -> Response:
    key = _scoped_object_key(request, key)
    try:
        data = object_store_module.object_store.get_bytes(key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Object not found") from exc
    return Response(content=data, media_type="application/octet-stream")


@storage_router.put("/local/{key:path}")
async def upload_local_object(key: str, request: Request) -> dict[str, str]:
    key = _scoped_object_key(request, key)
    body = await request.body()
    try:
        object_store_module.object_store.put_bytes(key, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"key": key}
