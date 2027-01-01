"""OAuth 2.1 authorization server and MCP protected-resource metadata."""

from __future__ import annotations

import html
import os
from typing import Optional
from urllib.parse import urlencode

import hmac

from fastapi import APIRouter, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from ..oauth_store import hash_secret
from ..oauth_store import (
    authenticate_oauth_user,
    consume_authorization_code,
    consume_refresh_token,
    get_oauth_user,
    issue_authorization_code,
    issue_refresh_token,
    redirect_uri_allowed,
    register_client,
    resolve_client,
)
from ..oauth_tokens import encode_jwt, utc_ts, verify_pkce
from ..oauth_verify import identity_from_request, issuer_url, resource_url
from ..signed_audio import public_base_url

router = APIRouter(tags=["oauth"])

SUPPORTED_SCOPES = ["audio.read", "audio.write", "offline_access", "openid", "email", "profile"]


def _issuer() -> str:
    return issuer_url()


def _resource() -> str:
    return resource_url()


@router.get("/.well-known/oauth-protected-resource")
@router.get("/.well-known/oauth-protected-resource/mcp")
async def protected_resource_metadata() -> dict:
    return {
        "resource": _resource(),
        "authorization_servers": [_issuer()],
        "scopes_supported": SUPPORTED_SCOPES,
        "bearer_methods_supported": ["header"],
        "resource_documentation": f"{public_base_url()}/docs",
    }


@router.get("/.well-known/oauth-authorization-server")
@router.get("/.well-known/openid-configuration")
async def authorization_server_metadata() -> dict:
    if os.getenv("OAUTH_MODE", "builtin").strip().lower() == "oidc":
        raise HTTPException(status_code=404, detail="External OIDC issuer publishes its own metadata")
    issuer = _issuer()
    return {
        "issuer": issuer,
        "authorization_response_iss_parameter_supported": True,
        "authorization_endpoint": f"{issuer}/oauth/authorize",
        "token_endpoint": f"{issuer}/oauth/token",
        "registration_endpoint": f"{issuer}/oauth/register",
        "userinfo_endpoint": f"{issuer}/oauth/userinfo",
        "jwks_uri": f"{issuer}/oauth/jwks",
        "client_id_metadata_document_supported": True,
        "code_challenge_methods_supported": ["S256"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "response_types_supported": ["code"],
        "token_endpoint_auth_methods_supported": ["none", "client_secret_post", "client_secret_basic"],
        "scopes_supported": SUPPORTED_SCOPES,
        "subject_types_supported": ["public"],
        "id_token_signing_alg_values_supported": ["HS256"],
    }


@router.get("/oauth/jwks")
async def jwks() -> dict:
    # Built-in tokens are HMAC-signed; ChatGPT verifies via the resource server, not JWKS.
    return {"keys": []}


class RegisterRequest(BaseModel):
    redirect_uris: list[str] = Field(default_factory=list)
    token_endpoint_auth_method: str = "none"
    client_name: Optional[str] = None
    grant_types: Optional[list[str]] = None
    response_types: Optional[list[str]] = None


@router.post("/oauth/register")
async def dynamic_client_registration(body: RegisterRequest) -> JSONResponse:
    if not body.redirect_uris:
        raise HTTPException(status_code=400, detail="redirect_uris is required")
    for uri in body.redirect_uris:
        if uri.startswith("javascript:") or uri.startswith("data:"):
            raise HTTPException(status_code=400, detail="Invalid redirect_uri")
    payload = register_client(
        redirect_uris=body.redirect_uris,
        token_endpoint_auth_method=body.token_endpoint_auth_method or "none",
        client_name=body.client_name,
    )
    return JSONResponse(payload, status_code=201)


def _login_page(params: dict[str, str], error: Optional[str] = None) -> HTMLResponse:
    hidden = "\n".join(
        f'<input type="hidden" name="{html.escape(key)}" value="{html.escape(value)}" />' for key, value in params.items()
    )
    error_html = f"<p style='color:#b00020'>{html.escape(error)}</p>" if error else ""
    body = f"""<!doctype html>
<html><head><title>AudioMesh sign in</title></head>
<body>
  <h1>Sign in to AudioMesh</h1>
  <p>Approve ChatGPT access to this tenant.</p>
  {error_html}
  <form method="post" action="/oauth/authorize">
    {hidden}
    <label>Username <input name="username" autocomplete="username" /></label><br />
    <label>Password <input name="password" type="password" autocomplete="current-password" /></label><br />
    <button type="submit">Authorize</button>
  </form>
</body></html>"""
    return HTMLResponse(body)


def _authorize_params(
    response_type: str,
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    code_challenge_method: str,
    state: Optional[str],
    scope: Optional[str],
    resource: Optional[str],
) -> dict[str, str]:
    if response_type != "code":
        raise HTTPException(status_code=400, detail="response_type must be code")
    if code_challenge_method != "S256" or not code_challenge:
        raise HTTPException(status_code=400, detail="PKCE S256 is required")
    client = resolve_client(client_id)
    if client is None:
        raise HTTPException(status_code=400, detail="Unknown client_id")
    if not redirect_uri_allowed(client, redirect_uri):
        raise HTTPException(status_code=400, detail="redirect_uri is not registered")
    expected_resource = resource or _resource()
    if expected_resource.rstrip("/") != _resource().rstrip("/"):
        raise HTTPException(status_code=400, detail="resource does not match this MCP server")
    return {
        "response_type": response_type,
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "code_challenge": code_challenge,
        "code_challenge_method": code_challenge_method,
        "state": state or "",
        "scope": scope or "audio.read audio.write offline_access",
        "resource": expected_resource,
    }


def _redirect_with_code(params: dict[str, str], user_id: str) -> RedirectResponse:
    code = issue_authorization_code(
        client_id=params["client_id"],
        user_id=user_id,
        redirect_uri=params["redirect_uri"],
        code_challenge=params["code_challenge"],
        code_challenge_method=params["code_challenge_method"],
        resource=params["resource"],
        scope=params["scope"],
    )
    query = {"code": code, "iss": _issuer()}
    if params.get("state"):
        query["state"] = params["state"]
    separator = "&" if "?" in params["redirect_uri"] else "?"
    return RedirectResponse(f"{params['redirect_uri']}{separator}{urlencode(query)}", status_code=302)


@router.get("/oauth/authorize")
async def authorize_get(
    response_type: str = Query(...),
    client_id: str = Query(...),
    redirect_uri: str = Query(...),
    code_challenge: str = Query(...),
    code_challenge_method: str = Query("S256"),
    state: Optional[str] = Query(None),
    scope: Optional[str] = Query(None),
    resource: Optional[str] = Query(None),
) -> HTMLResponse:
    params = _authorize_params(
        response_type, client_id, redirect_uri, code_challenge, code_challenge_method, state, scope, resource
    )
    return _login_page(params)


@router.post("/oauth/authorize")
async def authorize_post(
    username: str = Form(...),
    password: str = Form(...),
    response_type: str = Form(...),
    client_id: str = Form(...),
    redirect_uri: str = Form(...),
    code_challenge: str = Form(...),
    code_challenge_method: str = Form("S256"),
    state: str = Form(""),
    scope: str = Form("audio.read audio.write offline_access"),
    resource: str = Form(""),
):
    params = _authorize_params(
        response_type,
        client_id,
        redirect_uri,
        code_challenge,
        code_challenge_method,
        state or None,
        scope,
        resource or None,
    )
    user = authenticate_oauth_user(username, password)
    if user is None:
        return _login_page(params, error="Invalid credentials")
    return _redirect_with_code(params, user.id)


def _client_secret_ok(client, provided: Optional[str]) -> bool:
    if client.token_endpoint_auth_method == "none" or not client.client_secret_hash:
        return True
    if not provided:
        return False
    return hmac.compare_digest(client.client_secret_hash, hash_secret(provided))


def _token_response(user_id: str, client_id: str, resource: str, scope: str) -> dict:
    user = get_oauth_user(user_id)
    if user is None:
        raise HTTPException(status_code=400, detail="invalid_grant")
    ttl = int(os.getenv("OAUTH_ACCESS_TTL_SECONDS", "900"))
    now = utc_ts()
    claims = {
        "iss": _issuer(),
        "sub": user.id,
        "aud": resource,
        "resource": resource,
        "tenant_id": user.tenant_id,
        "scope": scope,
        "iat": now,
        "nbf": now,
        "exp": now + ttl,
        "email": user.email,
        "name": user.display_name or user.username,
    }
    payload = {
        "access_token": encode_jwt(claims),
        "token_type": "Bearer",
        "expires_in": ttl,
        "scope": scope,
    }
    if "offline_access" in scope.split() or True:
        payload["refresh_token"] = issue_refresh_token(
            client_id=client_id, user_id=user.id, resource=resource, scope=scope
        )
    if "openid" in scope.split():
        payload["id_token"] = encode_jwt(
            {
                "iss": _issuer(),
                "sub": user.id,
                "aud": client_id,
                "iat": now,
                "exp": now + ttl,
                "email": user.email,
                "email_verified": bool(user.email),
                "name": user.display_name or user.username,
            }
        )
    return payload


@router.post("/oauth/token")
async def token(request: Request) -> dict:
    form = await request.form()
    grant_type = str(form.get("grant_type") or "")
    client_id = str(form.get("client_id") or "")
    client_secret = str(form.get("client_secret") or "") or None
    resource = str(form.get("resource") or _resource())
    if resource.rstrip("/") != _resource().rstrip("/"):
        raise HTTPException(status_code=400, detail="invalid_target")
    client = resolve_client(client_id)
    if client is None or not _client_secret_ok(client, client_secret):
        raise HTTPException(status_code=401, detail="invalid_client")
    if grant_type == "authorization_code":
        code = str(form.get("code") or "")
        redirect_uri = str(form.get("redirect_uri") or "")
        verifier = str(form.get("code_verifier") or "")
        record = consume_authorization_code(code)
        if record is None:
            raise HTTPException(status_code=400, detail="invalid_grant")
        if record.client_id != client_id or record.redirect_uri != redirect_uri:
            raise HTTPException(status_code=400, detail="invalid_grant")
        if record.resource.rstrip("/") != resource.rstrip("/"):
            raise HTTPException(status_code=400, detail="invalid_target")
        if not verify_pkce(verifier, record.code_challenge, record.code_challenge_method):
            raise HTTPException(status_code=400, detail="invalid_grant")
        return _token_response(record.user_id, client_id, record.resource, record.scope)
    if grant_type == "refresh_token":
        raw = str(form.get("refresh_token") or "")
        record = consume_refresh_token(raw)
        if record is None or record.client_id != client_id:
            raise HTTPException(status_code=400, detail="invalid_grant")
        if record.resource.rstrip("/") != resource.rstrip("/"):
            raise HTTPException(status_code=400, detail="invalid_target")
        return _token_response(record.user_id, client_id, record.resource, record.scope)
    raise HTTPException(status_code=400, detail="unsupported_grant_type")


@router.get("/oauth/userinfo")
async def userinfo(request: Request) -> dict:
    identity = identity_from_request(request)
    return {
        "sub": identity["sub"],
        "email": identity.get("email"),
        "email_verified": bool(identity.get("email")),
        "name": identity.get("name"),
    }
