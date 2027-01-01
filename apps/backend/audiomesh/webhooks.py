"""Signed webhook delivery for completed jobs."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import socket
import time
from typing import Any
from urllib.parse import urlparse

import httpx


def _blocked_address(address: ipaddress._BaseAddress) -> bool:
    return bool(
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def resolve_webhook_target(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError("Webhook URL must use HTTPS")
    host = parsed.hostname
    if not host:
        raise ValueError("Webhook URL must include a host")
    allow_private = os.getenv("WEBHOOK_ALLOW_PRIVATE", "").strip().lower() in {"1", "true", "yes"}
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError("Webhook host could not be resolved") from exc
    pinned = None
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not allow_private and _blocked_address(address):
            raise ValueError("Webhook URL resolves to a blocked address")
        if pinned is None:
            pinned = str(address)
    if not pinned:
        raise ValueError("Webhook host could not be resolved")
    return url, pinned


def validate_webhook_url(url: str) -> str:
    validated, _pinned = resolve_webhook_target(url)
    return validated


def encode_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def sign_payload(body: bytes, secret: str, timestamp: str) -> str:
    message = timestamp.encode("utf-8") + b"." + body
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def verify_signature(body: bytes, secret: str, timestamp: str, signature: str, max_age_seconds: int = 300) -> bool:
    try:
        age = abs(time.time() - int(timestamp))
    except ValueError:
        return False
    if age > max_age_seconds:
        return False
    expected = sign_payload(body, secret, timestamp)
    return hmac.compare_digest(expected, signature)


def deliver_webhook(url: str, payload: dict[str, Any]) -> None:
    secret = os.getenv("WEBHOOK_SECRET", "")
    if not url or not secret:
        return
    _validated, pinned_ip = resolve_webhook_target(url)
    # Resolve again and require the pinned address to still be present and allowed.
    _validated, current_ip = resolve_webhook_target(url)
    if current_ip != pinned_ip:
        raise ValueError("Webhook host changed address during delivery")
    parsed = urlparse(url)
    port = parsed.port or 443
    host_header = parsed.hostname or ""
    pinned_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    pinned_url = parsed._replace(netloc=f"{pinned_host}:{port}").geturl()
    body = encode_payload(payload)
    timestamp = str(int(time.time()))
    signature = sign_payload(body, secret, timestamp)
    response = httpx.post(
        pinned_url,
        content=body,
        headers={
            "Host": host_header,
            "Content-Type": "application/json",
            "X-AudioMesh-Signature": signature,
            "X-AudioMesh-Timestamp": timestamp,
        },
        extensions={"sni_hostname": host_header},
        timeout=10.0,
    )
    response.raise_for_status()
