"""Session login, API key issuance, and consent attestation."""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ..auth_store import (
    constant_time_equals,
    create_session,
    delete_session,
    issue_api_key,
    record_consent,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class ApiKeyIssueRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1)


class ConsentRequest(BaseModel):
    voice_name: str
    speaker_name: str
    attested: bool


def _client_ip(request: Request) -> str | None:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else None


@router.post("/login")
async def login(body: LoginRequest, response: Response) -> dict[str, str]:
    expected_user = os.getenv("WEB_UI_USERNAME", "admin")
    expected_password = os.getenv("WEB_UI_PASSWORD", "")
    if (
        not expected_password
        or not constant_time_equals(body.username, expected_user)
        or not constant_time_equals(body.password, expected_password)
    ):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    session_id = create_session(body.username)
    response.set_cookie(
        "audiomesh_session",
        session_id,
        httponly=True,
        samesite="lax",
        secure=_session_cookie_secure(),
    )
    return {"status": "ok"}


def _session_cookie_secure() -> bool:
    return os.getenv("SESSION_COOKIE_SECURE", "false").lower() in {"1", "true", "yes"}


@router.get("/session")
async def session_status() -> dict[str, bool]:
    return {"authenticated": True}


@router.post("/logout")
async def logout(request: Request, response: Response) -> dict[str, str]:
    delete_session(request.cookies.get("audiomesh_session"))
    response.delete_cookie(
        "audiomesh_session",
        httponly=True,
        samesite="lax",
        secure=_session_cookie_secure(),
    )
    return {"status": "ok"}


@router.post("/api-keys")
async def create_api_key(body: ApiKeyIssueRequest, request: Request) -> dict[str, str]:
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin credentials are required to issue API keys")
    raw = issue_api_key(body.tenant_id)
    return {"api_key": raw, "tenant_id": body.tenant_id}


consent_router = APIRouter(prefix="/api/v1/consent", tags=["consent"])


@consent_router.post("")
async def attest_consent(body: ConsentRequest, request: Request) -> dict[str, str]:
    if not body.attested:
        raise HTTPException(status_code=400, detail="Speaker consent attestation is required")
    consent_id = record_consent(
        voice_name=body.voice_name,
        speaker_name=body.speaker_name,
        attested=True,
        client_ip=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    return {"consent_id": consent_id, "status": "recorded"}
