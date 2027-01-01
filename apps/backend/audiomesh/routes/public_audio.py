"""Public HMAC-signed audio delivery that never exposes the object store."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from .. import object_store as object_store_module
from ..signed_audio import encode_audio_bytes, verify_download_token

router = APIRouter(tags=["public-audio"])


@router.get("/public/audio/{token}")
async def download_signed_audio(token: str, format: str = Query("mp3")) -> Response:
    try:
        payload = verify_download_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    requested = format if format in {"mp3", "wav"} else payload["format"]
    try:
        data = object_store_module.object_store.get_bytes(payload["object_key"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Audio not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = payload["object_key"].rsplit("/", 1)[-1]
    content_type = "audio/mpeg" if filename.endswith(".mp3") else "audio/wav"
    if requested == "wav" and filename.endswith(".mp3"):
        # Stored ChatGPT artifacts are MP3; WAV is served when the object itself is WAV.
        requested = "mp3"
    if requested == "mp3" and filename.endswith(".wav"):
        data, content_type = encode_audio_bytes(data, "mp3")
        filename = filename.rsplit(".", 1)[0] + ".mp3"
    elif requested == "wav":
        content_type = "audio/wav"
        if not filename.endswith(".wav"):
            filename = filename.rsplit(".", 1)[0] + ".wav"
    else:
        content_type = "audio/mpeg"
        if not filename.endswith(".mp3"):
            filename = filename.rsplit(".", 1)[0] + ".mp3"

    return Response(
        content=data,
        media_type=content_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, max-age=60",
            "X-AudioMesh-Tenant": payload["tenant_id"],
        },
    )
