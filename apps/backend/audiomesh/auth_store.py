"""Hashed API keys, sessions, and consent audit records."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from . import db
from .db import Base, init_db


def _hash_secret(value: str) -> str:
    pepper = os.getenv("API_KEY_PEPPER", "audiomesh-dev-pepper")
    return hashlib.sha256(f"{pepper}:{value}".encode("utf-8")).hexdigest()


class ApiKeyRecord(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    prefix: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class SessionRecord(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ConsentRecord(Base):
    __tablename__ = "consent_audit"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    voice_name: Mapped[str] = mapped_column(String(255))
    speaker_name: Mapped[str] = mapped_column(String(255))
    attested: Mapped[str] = mapped_column(String(8))
    client_ip: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def issue_api_key(tenant_id: str) -> str:
    init_db()
    raw = f"am_live_{secrets.token_urlsafe(24)}"
    with db.SessionLocal() as session:
        session.add(
            ApiKeyRecord(
                id=secrets.token_hex(8),
                tenant_id=tenant_id,
                key_hash=_hash_secret(raw),
                prefix=raw[:12],
            )
        )
        session.commit()
    return raw


def api_key_is_valid(raw: Optional[str]) -> bool:
    if not raw:
        return False
    try:
        init_db()
        digest = _hash_secret(raw)
        with db.SessionLocal() as session:
            record = session.query(ApiKeyRecord).filter(ApiKeyRecord.key_hash == digest).one_or_none()
            return record is not None
    except Exception:
        return False


def create_session(user_id: str) -> str:
    init_db()
    session_id = secrets.token_urlsafe(32)
    with db.SessionLocal() as session:
        session.add(SessionRecord(id=session_id, user_id=user_id))
        session.commit()
    return session_id


def session_is_valid(session_id: Optional[str]) -> bool:
    if not session_id:
        return False
    try:
        init_db()
        with db.SessionLocal() as session:
            return session.get(SessionRecord, session_id) is not None
    except Exception:
        return False


def record_consent(
    *,
    voice_name: str,
    speaker_name: str,
    attested: bool,
    client_ip: Optional[str],
    user_agent: Optional[str],
) -> str:
    init_db()
    consent_id = secrets.token_hex(8)
    with db.SessionLocal() as session:
        session.add(
            ConsentRecord(
                id=consent_id,
                voice_name=voice_name,
                speaker_name=speaker_name,
                attested="yes" if attested else "no",
                client_ip=client_ip,
                user_agent=user_agent,
            )
        )
        session.commit()
    return consent_id


def constant_time_equals(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)
