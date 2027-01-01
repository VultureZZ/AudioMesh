"""Admin controls for ChatGPT OAuth users, tenant maps, and voice allowlisting."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..chatgpt_voices import set_chatgpt_enabled
from ..oauth_store import create_oauth_user, map_identity

router = APIRouter(prefix="/api/v1/chatgpt", tags=["chatgpt-admin"])


def _require_admin(request: Request) -> None:
    if not getattr(request.state, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin credentials are required")


class OAuthUserCreateRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=8)
    tenant_id: str = Field(..., min_length=1)
    email: Optional[str] = None
    display_name: Optional[str] = None


class VoiceAllowlistRequest(BaseModel):
    chatgpt_enabled: bool


class IdentityMapRequest(BaseModel):
    subject: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    email: Optional[str] = None
    display_name: Optional[str] = None


@router.post("/oauth-users")
async def create_user(body: OAuthUserCreateRequest, request: Request) -> dict:
    _require_admin(request)
    user = create_oauth_user(
        username=body.username,
        password=body.password,
        tenant_id=body.tenant_id,
        email=body.email,
        display_name=body.display_name,
    )
    return {"id": user.id, "username": user.username, "tenant_id": user.tenant_id, "email": user.email}


@router.post("/voices/{voice_id}")
async def allowlist_voice(voice_id: str, body: VoiceAllowlistRequest, request: Request) -> dict:
    _require_admin(request)
    return set_chatgpt_enabled(voice_id, body.chatgpt_enabled)


@router.post("/oidc-identities")
async def map_oidc_identity(body: IdentityMapRequest, request: Request) -> dict:
    _require_admin(request)
    map_identity(
        subject=body.subject,
        tenant_id=body.tenant_id,
        email=body.email,
        display_name=body.display_name,
    )
    return {"subject": body.subject, "tenant_id": body.tenant_id}
