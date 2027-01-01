"""Kokoro preset voices, streaming TTS, and webhook helpers."""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..config import config
from ..services.tts.kokoro_backend import KOKORO_PRESET_VOICES, synthesize_kokoro_preview

router = APIRouter(prefix="/api/v1/speech", tags=["speech-plus"])


class KokoroRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str = "af_heart"


@router.get("/kokoro/voices")
async def list_kokoro_voices() -> dict[str, list[str]]:
    return {"voices": list(KOKORO_PRESET_VOICES)}


@router.post("/kokoro")
async def generate_kokoro(body: KokoroRequest) -> dict[str, str]:
    if body.voice not in KOKORO_PRESET_VOICES:
        raise HTTPException(status_code=400, detail="Unknown Kokoro preset voice")
    output = Path(config.OUTPUT_DIR) / f"kokoro-{body.voice}-{uuid.uuid4().hex}.wav"
    await asyncio.to_thread(synthesize_kokoro_preview, body.text, body.voice, output)
    return {"audio_url": f"/api/v1/speech/download/{output.name}", "engine": "kokoro"}


def _synthesize_stream_clip(text: str, voice: str, output: Path) -> Path:
    """Render one clip for chunked playback.

    Mock inference keeps the Kokoro tone fallback used by CPU tests. Otherwise
    Qwen3-TTS generates the clip, including custom voices from custom_voices/.
    """
    if os.getenv("AUDIOMESH_MOCK_INFERENCE", "0") == "1":
        return synthesize_kokoro_preview(text, voice if voice in KOKORO_PRESET_VOICES else "af_heart", output)
    from ..services.voice_generator import voice_generator

    transcript = text if text.lstrip().lower().startswith("speaker ") else f"Speaker 1: {text}"
    generated = voice_generator.generate_speech(
        transcript=transcript,
        speakers=[voice],
        language="en",
    )
    output.write_bytes(Path(generated).read_bytes())
    return output


@router.post("/stream")
async def stream_tts(body: KokoroRequest) -> StreamingResponse:
    """Stream Qwen3-TTS audio chunks. This replaces the removed VibeVoice realtime socket."""

    async def chunks():
        output = Path(config.OUTPUT_DIR) / f"stream-preview-{uuid.uuid4().hex}.wav"
        await asyncio.to_thread(_synthesize_stream_clip, body.text, body.voice, output)
        data = output.read_bytes()
        step = 4096
        for index in range(0, len(data), step):
            yield data[index : index + step]
            await asyncio.sleep(0)
        output.unlink(missing_ok=True)

    return StreamingResponse(chunks(), media_type="audio/wav")


@router.get("/kokoro/download/{voice}")
async def download_kokoro(voice: str) -> FileResponse:
    matches = sorted(Path(config.OUTPUT_DIR).glob(f"kokoro-{voice}-*.wav"), key=lambda item: item.stat().st_mtime)
    if not matches:
        raise HTTPException(status_code=404, detail="Kokoro clip not found")
    return FileResponse(matches[-1], media_type="audio/wav")
