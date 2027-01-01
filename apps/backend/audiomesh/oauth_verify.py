"""Verify ChatGPT bearer tokens for the MCP resource server."""

from __future__ import annotations

import os
from typing import Any, Optional

import httpx
import jwt
from fastapi import HTTPException, Request

from .oauth_store import get_oauth_user, lookup_identity
from .oauth_tokens import decode_jwt, utc_ts
from .signed_audio import public_base_url

_JWKS_CACHE: dict[str, Any] = {}


def oauth_mode() -> str:
    return os.getenv("OAUTH_MODE", "builtin").strip().lower() or "builtin"


def issuer_url() -> str:
    if oauth_mode() == "oidc":
        issuer = os.getenv("OIDC_ISSUER", "").rstrip("/")
        if not issuer:
            raise RuntimeError("OIDC_ISSUER is required when OAUTH_MODE=oidc")
        return issuer
    return os.getenv("OAUTH_ISSUER", public_base_url()).rstrip("/")


def resource_url() -> str:
    return os.getenv("MCP_RESOURCE_URL", public_base_url()).rstrip("/")


def www_authenticate() -> str:
    metadata = f"{public_base_url()}/.well-known/oauth-protected-resource"
    return f'Bearer resource_metadata="{metadata}", scope="audio.read audio.write"'


def _audience_ok(claims: dict[str, Any], expected: str) -> bool:
    audience = claims.get("aud")
    resource = claims.get("resource")
    values: list[str] = []
    if isinstance(audience, str):
        values.append(audience.rstrip("/"))
    elif isinstance(audience, list):
        values.extend(str(item).rstrip("/") for item in audience)
    if isinstance(resource, str):
        values.append(resource.rstrip("/"))
    return expected.rstrip("/") in values


def _builtin_identity(token: str) -> dict[str, Any]:
    try:
        claims = decode_jwt(token)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    if claims.get("iss") != issuer_url():
        raise HTTPException(status_code=401, detail="Invalid token issuer")
    if int(claims.get("exp") or 0) < utc_ts():
        raise HTTPException(status_code=401, detail="Token expired")
    if int(claims.get("nbf") or 0) > utc_ts() + 5:
        raise HTTPException(status_code=401, detail="Token not yet valid")
    if not _audience_ok(claims, resource_url()):
        raise HTTPException(status_code=401, detail="Token audience mismatch")
    user = get_oauth_user(str(claims.get("sub") or ""))
    if user is None or not user.approved:
        raise HTTPException(status_code=401, detail="Unknown or unapproved user")
    return {
        "sub": user.id,
        "tenant_id": user.tenant_id,
        "scope": str(claims.get("scope") or ""),
        "email": user.email,
        "name": user.display_name or user.username,
        "nickname": user.tenant_id,
    }


def _jwks() -> dict[str, Any]:
    url = os.getenv("OIDC_JWKS_URL")
    if not url:
        issuer = issuer_url()
        try:
            discovery = httpx.get(f"{issuer}/.well-known/openid-configuration", timeout=5.0)
            discovery.raise_for_status()
            url = discovery.json().get("jwks_uri")
        except Exception as exc:
            raise HTTPException(status_code=401, detail="Unable to load OIDC discovery") from exc
    if not url:
        raise HTTPException(status_code=401, detail="OIDC JWKS URL is not configured")
    cached = _JWKS_CACHE.get(url)
    if cached:
        return cached
    response = httpx.get(url, timeout=5.0)
    response.raise_for_status()
    data = response.json()
    _JWKS_CACHE[url] = data
    return data


def _oidc_identity(token: str) -> dict[str, Any]:
    try:
        header = jwt.get_unverified_header(token)
        jwks = _jwks()
        key = None
        for item in jwks.get("keys", []):
            if item.get("kid") == header.get("kid") or header.get("kid") is None:
                key = jwt.PyJWK.from_dict(item).key
                break
        if key is None:
            raise HTTPException(status_code=401, detail="No matching JWKS key")
        audience = os.getenv("OIDC_AUDIENCE", resource_url())
        claims = jwt.decode(
            token,
            key=key,
            algorithms=[header.get("alg") or "RS256"],
            audience=audience,
            issuer=issuer_url(),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid OIDC token") from exc
    subject = str(claims.get("sub") or "")
    mapped = lookup_identity(subject)
    if mapped is None:
        raise HTTPException(status_code=403, detail="OIDC identity is not mapped to an AudioMesh tenant")
    return {
        "sub": subject,
        "tenant_id": mapped.tenant_id,
        "scope": str(claims.get("scope") or claims.get("scp") or "audio.read audio.write"),
        "email": claims.get("email") or mapped.email,
        "name": claims.get("name") or mapped.display_name,
        "nickname": mapped.tenant_id,
    }


def identity_from_bearer(token: Optional[str]) -> dict[str, Any]:
    if not token:
        raise HTTPException(status_code=401, detail="Missing bearer token")
    if oauth_mode() == "oidc":
        return _oidc_identity(token)
    return _builtin_identity(token)


def identity_from_request(request: Request) -> dict[str, Any]:
    header = request.headers.get("authorization") or ""
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Missing bearer token")
    return identity_from_bearer(token.strip())
