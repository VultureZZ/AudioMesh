"""HMAC-signed, tenant-scoped, short-lived public audio download tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from .object_store import normalize_object_key


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def audio_signing_secret() -> str:
    return os.getenv("AUDIO_SIGNING_SECRET") or os.getenv("OAUTH_SIGNING_SECRET") or os.getenv("API_KEY") or (
        "audiomesh-dev-audio-secret"
    )


def public_base_url() -> str:
    return os.getenv("PUBLIC_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def sign_download_token(
    *,
    tenant_id: str,
    object_key: str,
    audio_format: str = "mp3",
    expires_seconds: Optional[int] = None,
) -> str:
    ttl = expires_seconds if expires_seconds is not None else int(os.getenv("AUDIO_LINK_TTL_SECONDS", "600"))
    payload = {
        "t": tenant_id,
        "k": normalize_object_key(object_key),
        "f": audio_format,
        "e": int(time.time()) + ttl,
    }
    body = _b64url(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signature = hmac.new(audio_signing_secret().encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def verify_download_token(token: str) -> dict[str, Any]:
    try:
        body, signature = token.split(".", 1)
    except ValueError as exc:
        raise ValueError("Malformed download token") from exc
    expected = hmac.new(audio_signing_secret().encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        raise ValueError("Invalid download token")
    try:
        payload = json.loads(_b64url_decode(body))
    except Exception as exc:
        raise ValueError("Malformed download token") from exc
    if not isinstance(payload, dict):
        raise ValueError("Malformed download token")
    expires = int(payload.get("e") or 0)
    if expires < int(time.time()):
        raise ValueError("Download token expired")
    tenant_id = str(payload.get("t") or "")
    object_key = normalize_object_key(str(payload.get("k") or ""))
    if not object_key.startswith(f"{tenant_id}/"):
        raise ValueError("Download token tenant mismatch")
    audio_format = str(payload.get("f") or "mp3")
    if audio_format not in {"mp3", "wav"}:
        raise ValueError("Unsupported audio format")
    return {"tenant_id": tenant_id, "object_key": object_key, "format": audio_format, "expires": expires}


def signed_download_url(token: str, audio_format: str = "mp3") -> str:
    return f"{public_base_url()}/public/audio/{quote(token, safe='.')}?format={quote(audio_format)}"


def max_audio_bytes() -> int:
    return int(os.getenv("CHATGPT_MAX_AUDIO_BYTES", str(10 * 1024 * 1024)))


def wav_to_mp3(wav_path: Path, mp3_path: Path) -> Path:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-b:a",
        "64k",
        str(mp3_path),
    ]
    subprocess.run(command, check=True, capture_output=True)
    return mp3_path


def encode_audio_bytes(wav_bytes: bytes, audio_format: str) -> tuple[bytes, str]:
    if audio_format == "wav":
        return wav_bytes, "audio/wav"
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "clip.wav"
        mp3_path = Path(tmp) / "clip.mp3"
        wav_path.write_bytes(wav_bytes)
        try:
            wav_to_mp3(wav_path, mp3_path)
            data = mp3_path.read_bytes()
        except Exception:
            return wav_bytes, "audio/wav"
    if len(data) > max_audio_bytes():
        raise ValueError("Generated audio exceeds the 10 MB ChatGPT delivery cap")
    return data, "audio/mpeg"
