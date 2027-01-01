"""Optional Custom GPT Actions OpenAPI surface using tenant API keys."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from .. import object_store as object_store_module
from ..mcp_tools import call_tool
from ..signed_audio import verify_download_token

router = APIRouter(prefix="/openai/actions", tags=["openai-actions"])


def _identity_from_api_key(request: Request) -> dict:
    tenant_id = getattr(request.state, "tenant_id", None)
    if not tenant_id:
        raise HTTPException(status_code=401, detail="API key required")
    return {
        "sub": f"apikey:{tenant_id}",
        "tenant_id": tenant_id,
        "scope": "audio.read audio.write",
        "name": tenant_id,
        "nickname": tenant_id,
    }


class SpeechActionRequest(BaseModel):
    text: str
    voice: str
    language: str = "en"


class JobActionRequest(BaseModel):
    kind: str
    text: str
    voice: Optional[str] = "Alice"
    speakers: Optional[list[str]] = None
    language: str = "en"


@router.get("/openapi.json")
async def actions_openapi() -> dict:
    return {
        "openapi": "3.1.0",
        "info": {"title": "AudioMesh Custom GPT Actions", "version": "1.0.0"},
        "servers": [{"url": "/"}],
        "paths": {
            "/openai/actions/voices": {
                "get": {
                    "operationId": "listVoices",
                    "summary": "List ChatGPT-enabled AudioMesh voices",
                    "responses": {"200": {"description": "Voice list"}},
                    "security": [{"ApiKeyAuth": []}],
                }
            },
            "/openai/actions/speech": {
                "post": {
                    "operationId": "generateSpeech",
                    "summary": "Generate short speech and return an MP3 file",
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SpeechRequest"}}},
                    },
                    "responses": {
                        "200": {
                            "description": "MP3 audio",
                            "content": {"audio/mpeg": {"schema": {"type": "string", "format": "binary"}}},
                            "x-openai-isConsequential": False,
                        }
                    },
                    "security": [{"ApiKeyAuth": []}],
                    "x-openai-isConsequential": False,
                }
            },
            "/openai/actions/jobs": {
                "post": {
                    "operationId": "startAudioJob",
                    "summary": "Start a long audio job",
                    "responses": {"200": {"description": "Job accepted"}},
                    "security": [{"ApiKeyAuth": []}],
                }
            },
            "/openai/actions/jobs/{job_id}": {
                "get": {
                    "operationId": "getJobStatus",
                    "summary": "Get job status and signed download URL",
                    "parameters": [{"name": "job_id", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "Job status"}},
                    "security": [{"ApiKeyAuth": []}],
                }
            },
        },
        "components": {
            "securitySchemes": {"ApiKeyAuth": {"type": "apiKey", "in": "header", "name": "X-API-Key"}},
            "schemas": {
                "SpeechRequest": {
                    "type": "object",
                    "required": ["text", "voice"],
                    "properties": {
                        "text": {"type": "string"},
                        "voice": {"type": "string"},
                        "language": {"type": "string", "default": "en"},
                    },
                }
            },
        },
        "x-openai-file-response": True,
    }


@router.get("/voices")
async def action_list_voices(request: Request) -> dict:
    identity = _identity_from_api_key(request)
    result = call_tool("list_voices", {"enabled_only": True}, identity)
    return result["structuredContent"]


@router.post("/speech")
async def action_generate_speech(body: SpeechActionRequest, request: Request) -> Response:
    identity = _identity_from_api_key(request)
    result = call_tool("generate_speech", body.model_dump(), identity)
    payload = result["structuredContent"]
    if result.get("isError"):
        raise HTTPException(status_code=400, detail=payload.get("error"))
    url = str(payload.get("download_url") or "")
    token = url.split("/public/audio/")[-1].split("?", 1)[0]
    verified = verify_download_token(token)
    data = object_store_module.object_store.get_bytes(verified["object_key"])
    return Response(
        content=data,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": 'attachment; filename="speech.mp3"',
            "openaiFileResponse": '["speech.mp3"]',
        },
    )


@router.post("/jobs")
async def action_start_job(body: JobActionRequest, request: Request) -> JSONResponse:
    identity = _identity_from_api_key(request)
    result = call_tool("start_audio_job", body.model_dump(), identity)
    payload = result["structuredContent"]
    if result.get("isError"):
        raise HTTPException(status_code=400, detail=payload.get("error"))
    return JSONResponse(payload)


@router.get("/jobs/{job_id}")
async def action_job_status(job_id: str, request: Request) -> dict:
    identity = _identity_from_api_key(request)
    result = call_tool("get_job_status", {"job_id": job_id}, identity)
    payload = result["structuredContent"]
    if result.get("isError"):
        raise HTTPException(status_code=404, detail=payload.get("error"))
    return payload
