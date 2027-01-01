"""Signed webhook delivery for completed jobs."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Any

import httpx


def sign_payload(payload: dict[str, Any], secret: str) -> str:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def deliver_webhook(url: str, payload: dict[str, Any]) -> None:
    secret = os.getenv("WEBHOOK_SECRET", "")
    if not url or not secret:
        return
    signature = sign_payload(payload, secret)
    httpx.post(
        url,
        json=payload,
        headers={"X-AudioMesh-Signature": signature},
        timeout=10.0,
    )
