"""ChatGPT voice allowlist: built-in/Kokoro on by default, custom clones off."""

from __future__ import annotations

import os
from typing import Any, Optional

from fastapi import HTTPException

from .auth_store import ConsentRecord
from .oauth_store import get_voice_flag, set_voice_flag
from .services.tts.kokoro_backend import KOKORO_PRESET_VOICES
from .services.voice_manager import DEFAULT_VOICES, VOICE_NAME_MAPPING, voice_manager


def _consent_required() -> bool:
    return os.getenv("CONSENT_REQUIRED", "true").strip().lower() in {"1", "true", "yes", "on"}


def default_chatgpt_enabled(voice: dict[str, Any]) -> bool:
    voice_type = str(voice.get("type") or "custom")
    voice_id = str(voice.get("id") or voice.get("name") or "")
    if voice_type in {"default", "kokoro"} or voice_id in DEFAULT_VOICES or voice_id in KOKORO_PRESET_VOICES:
        return True
    if voice_id in VOICE_NAME_MAPPING or voice_id in VOICE_NAME_MAPPING.values():
        return True
    return bool(voice.get("chatgpt_enabled", False))


def is_chatgpt_enabled(voice_id: str, voice: Optional[dict[str, Any]] = None) -> bool:
    flag = get_voice_flag(voice_id)
    if flag is not None:
        return flag
    if voice is None:
        voice = resolve_voice(voice_id)
    if voice is None:
        return False
    return default_chatgpt_enabled(voice)


def resolve_voice(voice_id: str) -> Optional[dict[str, Any]]:
    if voice_id in KOKORO_PRESET_VOICES:
        return {
            "id": voice_id,
            "name": voice_id,
            "display_name": voice_id,
            "type": "kokoro",
            "language_code": "en",
            "description": f"Kokoro preset voice {voice_id}",
        }
    found = voice_manager.get_voice(voice_id)
    if found:
        return found
    return voice_manager.get_voice_by_name(voice_id)


def list_chatgpt_voices() -> list[dict[str, Any]]:
    voices: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in voice_manager.list_all_voices():
        voice_id = str(item.get("id") or item.get("name"))
        enabled = is_chatgpt_enabled(voice_id, item)
        voices.append(
            {
                "id": voice_id,
                "name": item.get("display_name") or item.get("name") or voice_id,
                "type": item.get("type") or "custom",
                "language": item.get("language_code") or "en",
                "chatgpt_enabled": enabled,
            }
        )
        seen.add(voice_id)
    for preset in KOKORO_PRESET_VOICES:
        if preset in seen:
            continue
        voices.append(
            {
                "id": preset,
                "name": preset,
                "type": "kokoro",
                "language": "en",
                "chatgpt_enabled": is_chatgpt_enabled(preset),
            }
        )
    return voices


def require_chatgpt_voice(voice_id: str) -> dict[str, Any]:
    voice = resolve_voice(voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail=f"Unknown voice: {voice_id}")
    resolved_id = str(voice.get("id") or voice_id)
    if not is_chatgpt_enabled(resolved_id, voice) and not is_chatgpt_enabled(voice_id, voice):
        raise HTTPException(
            status_code=403,
            detail=f"Voice '{voice_id}' is not enabled for ChatGPT. An admin must set chatgpt_enabled.",
        )
    voice_type = str(voice.get("type") or "custom")
    if voice_type not in {"default", "kokoro"} and _consent_required():
        _require_consent(str(voice.get("name") or resolved_id))
    return voice


def _require_consent(voice_name: str) -> None:
    from . import db

    db.init_db()
    with db.SessionLocal() as session:
        match = (
            session.query(ConsentRecord)
            .filter(ConsentRecord.voice_name == voice_name, ConsentRecord.attested == "yes")
            .first()
        )
    if match is None:
        raise HTTPException(
            status_code=403,
            detail=f"Speaker consent is required before ChatGPT can use cloned voice '{voice_name}'",
        )


def set_chatgpt_enabled(voice_id: str, enabled: bool) -> dict[str, Any]:
    voice = resolve_voice(voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail=f"Unknown voice: {voice_id}")
    resolved_id = str(voice.get("id") or voice_id)
    set_voice_flag(resolved_id, enabled)
    if str(voice.get("type") or "") not in {"default", "kokoro"}:
        storage = voice_manager.storage
        data = storage._load()
        if resolved_id in data.get("voices", {}):
            data["voices"][resolved_id]["chatgpt_enabled"] = enabled
            storage._save(data)
    return {"voice_id": resolved_id, "chatgpt_enabled": enabled}
