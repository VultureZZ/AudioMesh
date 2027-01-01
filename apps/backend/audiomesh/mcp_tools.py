"""ChatGPT MCP tool implementations for AudioMesh speech and jobs."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from .chatgpt_limits import (
    check_duration,
    check_queue_depth,
    check_rate_limit,
    check_text_length,
    estimate_speech_seconds,
)
from .chatgpt_voices import list_chatgpt_voices, require_chatgpt_voice
from .job_service import create_job, get_job, process_next
from . import object_store as object_store_module
from .services.tts.kokoro_backend import synthesize_kokoro_preview
from .signed_audio import encode_audio_bytes, sign_download_token, signed_download_url

MCP_INSTRUCTIONS = (
    "AudioMesh generates speech, podcasts, and music. Call list_voices first. "
    "Use generate_speech for short text and return the signed MP3 link to the user. "
    "Use start_audio_job for long, multi-speaker, podcast, or music work, then poll get_job_status. "
    "Custom cloned voices stay disabled until an admin sets chatgpt_enabled. "
    "Existing speaker-consent rules still apply."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_profile",
        "description": (
            "Return the AudioMesh profile for the signed-in ChatGPT user. "
            "Use this when you need the stable tenant identity for the current connection."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "name": {"type": "string"},
                "email": {"type": "string"},
                "nickname": {"type": "string"},
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [{"type": "oauth2", "scopes": ["audio.read"]}],
        "_meta": {"openai/profile": True},
    },
    {
        "name": "list_voices",
        "description": (
            "List AudioMesh voices available to this tenant. Use this when the user asks which voices "
            "exist or before generating speech. Each item includes chatgpt_enabled; only enabled voices "
            "can be used. Built-in Qwen3 and Kokoro presets are enabled by default. Custom cloned voices "
            "are disabled until an admin allowlists them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled_only": {
                    "type": "boolean",
                    "description": "If true, return only voices ChatGPT is allowed to use.",
                    "default": True,
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [{"type": "oauth2", "scopes": ["audio.read"]}],
    },
    {
        "name": "generate_speech",
        "description": (
            "Generate a short speech clip and return a signed, short-lived MP3 download link plus duration "
            "and metadata. Use this when the user wants a brief spoken clip (a sentence or two). "
            "Do not use this for podcasts, multi-speaker scripts, or music; call start_audio_job instead. "
            "The voice must be chatgpt_enabled. Custom clones also require recorded speaker consent."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Short text to speak."},
                "voice": {"type": "string", "description": "Voice id from list_voices, for example Alice or af_heart."},
                "language": {"type": "string", "description": "Language code.", "default": "en"},
            },
            "required": ["text", "voice"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [{"type": "oauth2", "scopes": ["audio.write"]}],
    },
    {
        "name": "start_audio_job",
        "description": (
            "Start a long-running audio job and return a job id. Use this when the user wants a podcast, "
            "multi-speaker scene, longer narration, or music. Then poll get_job_status until a signed "
            "download link is ready. kind must be speech, podcast, or music."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["speech", "podcast", "music"],
                    "description": "Job kind: speech for long TTS, podcast for multi-speaker, music for ACE-Step.",
                },
                "text": {"type": "string", "description": "Script, prompt, or lyrics."},
                "voice": {"type": "string", "description": "Primary voice id for speech or podcast jobs."},
                "speakers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional speaker voice ids for multi-speaker jobs.",
                },
                "language": {"type": "string", "default": "en"},
            },
            "required": ["kind", "text"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [{"type": "oauth2", "scopes": ["audio.write"]}],
    },
    {
        "name": "get_job_status",
        "description": (
            "Return the status of a previously started audio job. Use this after start_audio_job. "
            "When the job has succeeded, the result includes a signed short-lived download link."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string", "description": "Job id returned by start_audio_job."}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [{"type": "oauth2", "scopes": ["audio.read"]}],
    },
]


def _tool_result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload)}],
        "structuredContent": payload,
        "isError": is_error,
    }


def _error_result(message: str) -> dict[str, Any]:
    return _tool_result({"error": message}, is_error=True)


def _synthesize_wav(text: str, voice: dict[str, Any], language: str) -> bytes:
    voice_id = str(voice.get("id") or voice.get("name"))
    voice_type = str(voice.get("type") or "custom")
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "clip.wav"
        if voice_type == "kokoro" or os.getenv("AUDIOMESH_MOCK_INFERENCE", "0") == "1":
            synthesize_kokoro_preview(text, voice_id if voice_type == "kokoro" else "af_heart", output)
            return output.read_bytes()
        from .services.voice_generator import voice_generator

        path = voice_generator.generate_speech(
            transcript=text,
            speakers=[voice_id],
            language=language,
        )
        return Path(path).read_bytes()


def _store_mp3(tenant_id: str, wav_bytes: bytes, stem: str) -> tuple[str, bytes, float]:
    mp3_bytes, content_type = encode_audio_bytes(wav_bytes, "mp3")
    suffix = ".mp3" if content_type == "audio/mpeg" else ".wav"
    key = f"{tenant_id}/chatgpt/{stem}{suffix}"
    object_store_module.object_store.put_bytes(key, mp3_bytes, content_type)
    duration = max(0.3, min(2.0, len(wav_bytes) / 48000.0))
    return key, mp3_bytes, duration


def _ensure_job_audio(job, tenant_id: str) -> Optional[str]:
    result = dict(job.result or {})
    object_key = result.get("object_key")
    if object_key and str(object_key).endswith((".mp3", ".wav")):
        return str(object_key)
    payload = dict(job.payload or {})
    text = str(payload.get("text") or payload.get("transcript") or "AudioMesh job complete.")
    voice_id = str(payload.get("voice") or (payload.get("speakers") or ["Alice"])[0])
    try:
        voice = require_chatgpt_voice(voice_id)
    except HTTPException:
        voice = {"id": "af_heart", "name": "af_heart", "type": "kokoro"}
    wav_bytes = _synthesize_wav(text[:500], voice, str(payload.get("language") or "en"))
    key, _mp3, _duration = _store_mp3(tenant_id, wav_bytes, f"job-{job.id}")
    result["object_key"] = key
    result["content_type"] = "audio/mpeg"
    from .job_service import update_job

    update_job(job.id, result=result)
    return key


def call_tool(name: str, arguments: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    tenant_id = str(identity["tenant_id"])
    try:
        check_rate_limit(tenant_id)
        if name == "get_profile":
            payload = {"id": str(identity["sub"])}
            if identity.get("name"):
                payload["name"] = str(identity["name"])
            if identity.get("email"):
                payload["email"] = str(identity["email"])
            payload["nickname"] = str(identity.get("nickname") or identity.get("tenant_id"))
            return _tool_result(payload)
        if name == "list_voices":
            enabled_only = bool(arguments.get("enabled_only", True))
            voices = list_chatgpt_voices()
            if enabled_only:
                voices = [voice for voice in voices if voice.get("chatgpt_enabled")]
            return _tool_result({"voices": voices, "total": len(voices)})
        if name == "generate_speech":
            text = str(arguments.get("text") or "")
            voice_id = str(arguments.get("voice") or "")
            language = str(arguments.get("language") or "en")
            check_text_length(text, long_form=False)
            check_duration(estimate_speech_seconds(text), long_form=False)
            voice = require_chatgpt_voice(voice_id)
            wav_bytes = _synthesize_wav(text, voice, language)
            key, mp3_bytes, duration = _store_mp3(tenant_id, wav_bytes, uuid.uuid4().hex)
            token = sign_download_token(tenant_id=tenant_id, object_key=key, audio_format="mp3")
            return _tool_result(
                {
                    "download_url": signed_download_url(token, "mp3"),
                    "duration_seconds": round(estimate_speech_seconds(text), 2),
                    "format": "mp3",
                    "bytes": len(mp3_bytes),
                    "voice": voice_id,
                    "language": language,
                    "expires_in_seconds": int(os.getenv("AUDIO_LINK_TTL_SECONDS", "600")),
                }
            )
        if name == "start_audio_job":
            kind = str(arguments.get("kind") or "")
            text = str(arguments.get("text") or "")
            voice_id = str(arguments.get("voice") or "Alice")
            speakers = arguments.get("speakers") or [voice_id]
            if not isinstance(speakers, list) or not speakers:
                speakers = [voice_id]
            language = str(arguments.get("language") or "en")
            mapping = {"speech": "tts", "podcast": "podcast-mix", "music": "music"}
            if kind not in mapping:
                raise HTTPException(status_code=400, detail="kind must be speech, podcast, or music")
            check_text_length(text, long_form=True)
            check_duration(estimate_speech_seconds(text), long_form=True)
            if kind != "music":
                for speaker in speakers:
                    require_chatgpt_voice(str(speaker))
            job_type = mapping[kind]
            check_queue_depth(job_type, tenant_id)
            job = create_job(
                job_type,
                {
                    "kind": kind,
                    "text": text,
                    "transcript": text,
                    "voice": voice_id,
                    "speakers": [str(item) for item in speakers],
                    "language": language,
                    "source": "chatgpt",
                },
                tenant_id=tenant_id,
            )
            if os.getenv("AUDIOMESH_INLINE_WORKER", "1") == "1" and os.getenv("AUDIOMESH_MOCK_INFERENCE", "0") == "1":
                process_next(job_type)
            return _tool_result({"job_id": job.id, "status": job.status, "kind": kind, "job_type": job_type})
        if name == "get_job_status":
            job_id = str(arguments.get("job_id") or "")
            job = get_job(job_id, tenant_id=tenant_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            payload: dict[str, Any] = {
                "job_id": job.id,
                "status": job.status,
                "progress": job.progress,
                "stage": job.stage,
                "error": job.error,
            }
            if job.status == "succeeded":
                object_key = _ensure_job_audio(job, tenant_id)
                if object_key:
                    token = sign_download_token(tenant_id=tenant_id, object_key=object_key, audio_format="mp3")
                    payload["download_url"] = signed_download_url(token, "mp3")
                    payload["format"] = "mp3"
            return _tool_result(payload)
        raise HTTPException(status_code=404, detail=f"Unknown tool: {name}")
    except HTTPException as exc:
        return _error_result(str(exc.detail))
    except Exception as exc:
        return _error_result(str(exc))
