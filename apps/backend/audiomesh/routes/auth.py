"""Session login, API key issuance, and consent attestation."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ..auth_store import create_session, issue_api_key, record_consent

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


@router.post("/login")
async def login(body: LoginRequest, response: Response) -> dict[str, str]:
    import os

    expected_user = os.getenv("WEB_UI_USERNAME", "admin")
    expected_password = os.getenv("WEB_UI_PASSWORD", "")
    if not expected_password or body.username != expected_user or body.password != expected_password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    session_id = create_session(body.username)
    response.set_cookie(
        "audiomesh_session",
        session_id,
        httponly=True,
        samesite="lax",
        secure=False,
    )
    return {"status": "ok"}


@router.post("/api-keys")
async def create_api_key(body: ApiKeyIssueRequest) -> dict[str, str]:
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
        client_ip=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )
    return {"consent_id": consent_id, "status": "recorded"}
