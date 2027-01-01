"""OAuth 2.1 persistence: users, clients, codes, refresh tokens, and tenant maps."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from sqlalchemy import Boolean, DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from . import db
from .db import Base, init_db

PBKDF2_ROUNDS = 200_000
CHATGPT_REDIRECTS = (
    "https://chatgpt.com/connector_platform_oauth_redirect",
)
CHATGPT_REDIRECT_PREFIXES = (
    "https://chatgpt.com/connector/oauth/",
)
CIMD_ALLOWED_HOSTS = {"chatgpt.com", "chat.openai.com", "localhost", "127.0.0.1"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def hash_secret(value: str) -> str:
    pepper = os.getenv("API_KEY_PEPPER", "audiomesh-dev-pepper")
    return hashlib.sha256(f"{pepper}:{value}".encode("utf-8")).hexdigest()


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ROUNDS)
    return f"pbkdf2${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2":
        return False
    candidate = hash_password(password, salt)
    return hmac.compare_digest(candidate, stored)


class OAuthUserRecord(Base):
    __tablename__ = "oauth_users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    approved: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class OAuthClientRecord(Base):
    __tablename__ = "oauth_clients"

    client_id: Mapped[str] = mapped_column(String(512), primary_key=True)
    client_secret_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    redirect_uris: Mapped[str] = mapped_column(Text, default="[]")
    token_endpoint_auth_method: Mapped[str] = mapped_column(String(64), default="none")
    client_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class OAuthCodeRecord(Base):
    __tablename__ = "oauth_codes"

    code_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(512), index=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    redirect_uri: Mapped[str] = mapped_column(Text)
    code_challenge: Mapped[str] = mapped_column(String(128))
    code_challenge_method: Mapped[str] = mapped_column(String(16), default="S256")
    resource: Mapped[str] = mapped_column(Text)
    scope: Mapped[str] = mapped_column(Text, default="")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used: Mapped[bool] = mapped_column(Boolean, default=False)


class OAuthRefreshRecord(Base):
    __tablename__ = "oauth_refresh_tokens"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(512), index=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    resource: Mapped[str] = mapped_column(Text)
    scope: Mapped[str] = mapped_column(Text, default="")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)


class OAuthIdentityMapRecord(Base):
    __tablename__ = "oauth_identity_map"

    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)


class ChatGPTVoiceFlagRecord(Base):
    __tablename__ = "chatgpt_voice_flags"

    voice_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)


def create_oauth_user(
    *,
    username: str,
    password: str,
    tenant_id: str,
    email: Optional[str] = None,
    display_name: Optional[str] = None,
    approved: bool = True,
) -> OAuthUserRecord:
    init_db()
    user_id = f"usr_{secrets.token_hex(8)}"
    record = OAuthUserRecord(
        id=user_id,
        username=username.strip(),
        password_hash=hash_password(password),
        tenant_id=tenant_id.strip(),
        email=email,
        display_name=display_name or username,
        approved=approved,
    )
    with db.SessionLocal() as session:
        session.add(record)
        session.commit()
        session.refresh(record)
        session.expunge(record)
    return record


def authenticate_oauth_user(username: str, password: str) -> Optional[OAuthUserRecord]:
    init_db()
    with db.SessionLocal() as session:
        record = session.query(OAuthUserRecord).filter(OAuthUserRecord.username == username).one_or_none()
        if record is None or not record.approved:
            return None
        if not verify_password(password, record.password_hash):
            return None
        session.expunge(record)
        return record


def get_oauth_user(user_id: str) -> Optional[OAuthUserRecord]:
    init_db()
    with db.SessionLocal() as session:
        record = session.get(OAuthUserRecord, user_id)
        if record is None:
            return None
        session.expunge(record)
        return record


def _parse_redirects(raw: str) -> list[str]:
    try:
        data = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data]


def register_client(
    *,
    redirect_uris: list[str],
    token_endpoint_auth_method: str = "none",
    client_name: Optional[str] = None,
    client_id: Optional[str] = None,
    client_secret: Optional[str] = None,
) -> dict[str, Any]:
    init_db()
    resolved_id = client_id or f"cli_{secrets.token_urlsafe(16)}"
    secret = client_secret
    if token_endpoint_auth_method != "none" and not secret:
        secret = secrets.token_urlsafe(32)
    with db.SessionLocal() as session:
        session.merge(
            OAuthClientRecord(
                client_id=resolved_id,
                client_secret_hash=hash_secret(secret) if secret else None,
                redirect_uris=json.dumps(redirect_uris),
                token_endpoint_auth_method=token_endpoint_auth_method or "none",
                client_name=client_name,
            )
        )
        session.commit()
    payload: dict[str, Any] = {
        "client_id": resolved_id,
        "redirect_uris": redirect_uris,
        "token_endpoint_auth_method": token_endpoint_auth_method or "none",
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "client_name": client_name,
    }
    if secret:
        payload["client_secret"] = secret
    return payload


def get_client(client_id: str) -> Optional[OAuthClientRecord]:
    init_db()
    with db.SessionLocal() as session:
        record = session.get(OAuthClientRecord, client_id)
        if record is None:
            return None
        session.expunge(record)
        return record


def _cimd_host_allowed(hostname: str) -> bool:
    extra = {
        host.strip().lower()
        for host in os.getenv("OAUTH_CIMD_ALLOW_HOSTS", "").split(",")
        if host.strip()
    }
    allowed = CIMD_ALLOWED_HOSTS | extra
    host = hostname.lower()
    return host in allowed or host.endswith(".chatgpt.com")


def fetch_cimd_client(client_id: str) -> Optional[dict[str, Any]]:
    parsed = urlparse(client_id)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"}
    ):
        return None
    if not parsed.hostname or not _cimd_host_allowed(parsed.hostname):
        return None
    if parsed.username or parsed.password or parsed.fragment:
        return None
    try:
        response = httpx.get(client_id, timeout=5.0, follow_redirects=False)
        response.raise_for_status()
        document = response.json()
    except Exception:
        return None
    if not isinstance(document, dict):
        return None
    redirect_uris = document.get("redirect_uris") or []
    if not isinstance(redirect_uris, list) or not redirect_uris:
        return None
    methods = document.get("token_endpoint_auth_methods_supported") or []
    method = document.get("token_endpoint_auth_method") or "none"
    if isinstance(methods, list) and "none" in methods:
        method = "none"
    register_client(
        client_id=client_id,
        redirect_uris=[str(uri) for uri in redirect_uris],
        token_endpoint_auth_method=str(method),
        client_name=str(document.get("client_name") or "CIMD client"),
    )
    return document


def resolve_client(client_id: str) -> Optional[OAuthClientRecord]:
    existing = get_client(client_id)
    if existing is not None:
        return existing
    if client_id.startswith("https://") or client_id.startswith("http://localhost") or client_id.startswith(
        "http://127.0.0.1"
    ):
        fetch_cimd_client(client_id)
        return get_client(client_id)
    return None


def redirect_uri_allowed(client: OAuthClientRecord, redirect_uri: str) -> bool:
    registered = _parse_redirects(client.redirect_uris)
    if redirect_uri in registered:
        return True
    extra = [item.strip() for item in os.getenv("OAUTH_REDIRECT_URI_ALLOWLIST", "").split(",") if item.strip()]
    if redirect_uri in extra:
        return True
    allow_chatgpt = os.getenv("OAUTH_ALLOW_CHATGPT_REDIRECTS", "true").strip().lower() in {"1", "true", "yes", "on"}
    if allow_chatgpt and redirect_uri in CHATGPT_REDIRECTS:
        return True
    if allow_chatgpt and any(redirect_uri.startswith(prefix) for prefix in CHATGPT_REDIRECT_PREFIXES):
        parsed = urlparse(redirect_uri)
        return parsed.scheme == "https" and parsed.hostname == "chatgpt.com" and not parsed.query
    return False


def issue_authorization_code(
    *,
    client_id: str,
    user_id: str,
    redirect_uri: str,
    code_challenge: str,
    code_challenge_method: str,
    resource: str,
    scope: str,
) -> str:
    init_db()
    raw = secrets.token_urlsafe(32)
    ttl = int(os.getenv("OAUTH_CODE_TTL_SECONDS", "300"))
    with db.SessionLocal() as session:
        session.add(
            OAuthCodeRecord(
                code_hash=hash_secret(raw),
                client_id=client_id,
                user_id=user_id,
                redirect_uri=redirect_uri,
                code_challenge=code_challenge,
                code_challenge_method=code_challenge_method,
                resource=resource,
                scope=scope,
                expires_at=_utcnow() + timedelta(seconds=ttl),
            )
        )
        session.commit()
    return raw


def consume_authorization_code(raw: str) -> Optional[OAuthCodeRecord]:
    init_db()
    digest = hash_secret(raw)
    with db.SessionLocal() as session:
        record = session.get(OAuthCodeRecord, digest)
        if record is None or record.used:
            return None
        expires = record.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires < _utcnow():
            return None
        record.used = True
        session.commit()
        session.refresh(record)
        session.expunge(record)
        return record


def issue_refresh_token(*, client_id: str, user_id: str, resource: str, scope: str) -> str:
    init_db()
    raw = secrets.token_urlsafe(32)
    ttl = int(os.getenv("OAUTH_REFRESH_TTL_SECONDS", str(30 * 24 * 3600)))
    with db.SessionLocal() as session:
        session.add(
            OAuthRefreshRecord(
                token_hash=hash_secret(raw),
                client_id=client_id,
                user_id=user_id,
                resource=resource,
                scope=scope,
                expires_at=_utcnow() + timedelta(seconds=ttl),
            )
        )
        session.commit()
    return raw


def consume_refresh_token(raw: str) -> Optional[OAuthRefreshRecord]:
    init_db()
    digest = hash_secret(raw)
    with db.SessionLocal() as session:
        record = session.get(OAuthRefreshRecord, digest)
        if record is None or record.revoked:
            return None
        expires = record.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires < _utcnow():
            return None
        record.revoked = True
        session.commit()
        session.refresh(record)
        session.expunge(record)
        return record


def map_identity(*, subject: str, tenant_id: str, email: Optional[str] = None, display_name: Optional[str] = None) -> None:
    init_db()
    with db.SessionLocal() as session:
        session.merge(
            OAuthIdentityMapRecord(
                subject=subject,
                tenant_id=tenant_id,
                email=email,
                display_name=display_name,
            )
        )
        session.commit()


def lookup_identity(subject: str) -> Optional[OAuthIdentityMapRecord]:
    init_db()
    with db.SessionLocal() as session:
        record = session.get(OAuthIdentityMapRecord, subject)
        if record is None:
            return None
        session.expunge(record)
        return record


def set_voice_flag(voice_id: str, enabled: bool) -> None:
    init_db()
    with db.SessionLocal() as session:
        session.merge(ChatGPTVoiceFlagRecord(voice_id=voice_id, enabled=enabled))
        session.commit()


def get_voice_flag(voice_id: str) -> Optional[bool]:
    init_db()
    with db.SessionLocal() as session:
        record = session.get(ChatGPTVoiceFlagRecord, voice_id)
        if record is None:
            return None
        return bool(record.enabled)
