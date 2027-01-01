"""
FastAPI application entry point for AudioMesh API.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .config import config
from .db import engine, init_db
from .idle_memory import idle_memory_watchdog
from .middleware.auth import APIKeyAuthMiddleware
from .middleware.idle_activity import IdleActivityMiddleware
from .middleware.rate_limit import RateLimitMiddleware
from .observability import RequestContextMiddleware, configure_logging, metrics_payload
from .routes import (
    auth,
    chatgpt_admin,
    jobs,
    mcp,
    music,
    nice_to_have,
    oauth,
    openai_actions,
    podcast,
    podcasts,
    production_ui,
    public_audio,
    settings,
    speech,
    transcripts,
    voice_profiles,
    voices,
)
from .routers import audio_tools
from .services.music_process import music_process_manager
from .services.transcript_service import transcript_service

configure_logging()

logging.getLogger("audiomesh").setLevel(logging.INFO)
logging.getLogger("uvicorn").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").setLevel(logging.INFO)
logging.getLogger("pipeline.structured").setLevel(logging.INFO)

logger = logging.getLogger(__name__)


async def _job_worker_loop() -> None:
    import os

    if os.getenv("AUDIOMESH_INLINE_WORKER", "1") != "1":
        return
    from .job_service import JOB_TYPES, process_next

    from .job_service import requeue_abandoned_claims

    while True:
        ran = False
        await asyncio.to_thread(requeue_abandoned_claims)
        for job_type in JOB_TYPES:
            if await asyncio.to_thread(process_next, job_type):
                ran = True
        if not ran:
            await asyncio.sleep(0.2)


async def _transcript_cleanup_loop() -> None:
    while True:
        try:
            removed = transcript_service.cleanup_old()
            if removed:
                logger.info("Transcript cleanup removed %s items", removed)
        except Exception as exc:
            logger.warning("Transcript cleanup failed: %s", exc)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AudioMesh API starting (TTS backend: %s)", config.TTS_BACKEND)
    app.state.transcript_cleanup_task = asyncio.create_task(_transcript_cleanup_loop())
    app.state.job_worker_task = asyncio.create_task(_job_worker_loop())
    if getattr(config, "IDLE_MEMORY_PURGE_SECONDS", 0) > 0:
        app.state.idle_memory_task = asyncio.create_task(idle_memory_watchdog())
    else:
        app.state.idle_memory_task = None
    try:
        yield
    finally:
        music_process_manager.stop()
        cleanup_task = getattr(app.state, "transcript_cleanup_task", None)
        if cleanup_task:
            cleanup_task.cancel()
        idle_task = getattr(app.state, "idle_memory_task", None)
        if idle_task:
            idle_task.cancel()
        worker_task = getattr(app.state, "job_worker_task", None)
        if worker_task:
            worker_task.cancel()


app = FastAPI(
    title="AudioMesh API",
    description="REST API for AudioMesh text-to-speech generation",
    version="1.0.0",
    lifespan=lifespan,
)

# Starlette runs the last-added middleware first.
app.add_middleware(RequestContextMiddleware)
app.add_middleware(IdleActivityMiddleware)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(APIKeyAuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(speech.router)
app.include_router(nice_to_have.router)
app.include_router(voices.router)
app.include_router(voice_profiles.router)
app.include_router(transcripts.router)
app.include_router(podcast.router)
app.include_router(podcasts.router)
app.include_router(music.router)
app.include_router(settings.router)
app.include_router(audio_tools.router)
app.include_router(production_ui.router)
app.include_router(jobs.router)
app.include_router(jobs.storage_router)
app.include_router(auth.router)
app.include_router(auth.consent_router)
app.include_router(oauth.router)
app.include_router(mcp.router)
app.include_router(public_audio.router)
app.include_router(openai_actions.router)
app.include_router(chatgpt_admin.router)


@app.get("/health")
@app.get("/health/live")
async def health_check():
    return {
        "status": "healthy",
        "service": "AudioMesh API",
        "version": "1.0.0",
    }


@app.get("/health/ready")
async def readiness_check():
    import os

    init_db()
    with engine.connect() as connection:
        connection.exec_driver_sql("SELECT 1")
    redis_status = "skipped"
    if os.getenv("REDIS_URL"):
        from .queue import current_queue

        current_queue().ping()
        redis_status = "ok"
    return {"status": "ready", "database": "ok", "redis": redis_status}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(metrics_payload(), media_type="text/plain")


@app.get("/")
async def root():
    return {
        "message": "AudioMesh API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
