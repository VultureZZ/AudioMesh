"""HS256 access tokens and PKCE helpers for the built-in authorization server."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Optional


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def signing_secret() -> str:
    secret = os.getenv("OAUTH_SIGNING_SECRET") or os.getenv("API_KEY") or "audiomesh-dev-oauth-secret"
    return secret


def encode_jwt(claims: dict[str, Any], secret: Optional[str] = None) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    header_part = _b64url(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    payload_part = _b64url(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{header_part}.{payload_part}".encode("ascii")
    signature = hmac.new((secret or signing_secret()).encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_part}.{payload_part}.{_b64url(signature)}"


def decode_jwt(token: str, secret: Optional[str] = None) -> dict[str, Any]:
    try:
        header_part, payload_part, signature_part = token.split(".")
    except ValueError as exc:
        raise ValueError("Malformed token") from exc
    signing_input = f"{header_part}.{payload_part}".encode("ascii")
    expected = hmac.new((secret or signing_secret()).encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        given = _b64url_decode(signature_part)
    except Exception as exc:
        raise ValueError("Malformed token signature") from exc
    if not hmac.compare_digest(expected, given):
        raise ValueError("Invalid token signature")
    try:
        payload = json.loads(_b64url_decode(payload_part))
    except Exception as exc:
        raise ValueError("Malformed token payload") from exc
    if not isinstance(payload, dict):
        raise ValueError("Malformed token payload")
    return payload


def pkce_s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return _b64url(digest)


def verify_pkce(verifier: str, challenge: str, method: str) -> bool:
    if method != "S256" or not verifier or not challenge:
        return False
    return hmac.compare_digest(pkce_s256(verifier), challenge)


def utc_ts() -> int:
    return int(time.time())
