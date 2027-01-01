"""
FastAPI application entry point for AudioMesh API.
"""
import logging
import sys
import asyncio
from pathlib import Path

# Repo root must be importable for ``app.services`` (production director, asset library).
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import config
from .middleware.auth import APIKeyAuthMiddleware
from .middleware.idle_activity import IdleActivityMiddleware
from .middleware.rate_limit import RateLimitMiddleware
from .idle_memory import idle_memory_watchdog
from .routes import speech, voices, podcasts, transcripts, music, settings, production_ui
from .routes import realtime_speech
from .routers import audio_tools
from .services.realtime_process import realtime_process_manager
from .services.music_process import music_process_manager
from .services.transcript_service import transcript_service

# Import podcast router using file-based import
import importlib.util
_podcast_file = Path(__file__).parent / "routes" / "podcast.py"
_spec = importlib.util.spec_from_file_location("vibevoice.routes.podcast", _podcast_file)
_podcast_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_podcast_module)
podcast_router = _podcast_module.router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)

# Set specific loggers
logging.getLogger("vibevoice").setLevel(logging.INFO)
logging.getLogger("uvicorn").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").setLevel(logging.INFO)
logging.getLogger("pipeline.structured").setLevel(logging.INFO)

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="AudioMesh API",
    description="REST API for AudioMesh text-to-speech generation",
    version="1.0.0",
)

logger.info("=" * 80)
logger.info("AudioMesh API Starting")
logger.info("=" * 80)
logger.info("Configuration:")
logger.info("  TTS backend: %s", config.TTS_BACKEND)
if config.TTS_BACKEND.strip().lower() == "vibevoice":
    logger.info("  Model path: %s", config.MODEL_PATH)
else:
    logger.info("  Qwen3 CustomVoice model: %s", getattr(config, "QWEN_TTS_CUSTOM_VOICE_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"))
logger.info("  Output directory: %s", config.OUTPUT_DIR)
logger.info("  Custom voices directory: %s", config.CUSTOM_VOICES_DIR)
logger.info("  Rate limit: %s requests/minute", config.RATE_LIMIT_PER_MINUTE)
logger.info("  API key required: %s", config.requires_api_key)
logger.info("Realtime configuration:")
logger.info(f"  Realtime host: {config.REALTIME_HOST}")
logger.info(f"  Realtime port: {config.REALTIME_PORT}")
logger.info(f"  Realtime model: {config.REALTIME_MODEL_ID}")
logger.info(f"  Realtime device: {config.REALTIME_DEVICE}")
logger.info(f"  Realtime repo dir: {config.REALTIME_VIBEVOICE_REPO_DIR}")
logger.info(
    "Idle memory purge: %ss after inactivity (poll %ss); set IDLE_MEMORY_PURGE_SECONDS=0 to disable",
    getattr(config, "IDLE_MEMORY_PURGE_SECONDS", 0),
    getattr(config, "IDLE_MEMORY_POLL_INTERVAL_SECONDS", 15),
)
logger.info("=" * 80)

# Starlette runs the last-added middleware first. Desired request order:
# CORS (outermost) -> auth -> rate limit -> idle activity -> routes.
# Adding in reverse order makes CORS wrap 401/429 responses and lets auth
# populate request.state.api_key before rate limiting.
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

# Register routes
app.include_router(speech.router)
app.include_router(realtime_speech.router)
app.include_router(voices.router)
app.include_router(transcripts.router)
app.include_router(podcast_router)
app.include_router(podcasts.router)
app.include_router(music.router)
app.include_router(settings.router)
app.include_router(audio_tools.router)
app.include_router(production_ui.router)


@app.on_event("shutdown")
async def _shutdown() -> None:
    # Best-effort shutdown of the realtime subprocess (if we started it).
    realtime_process_manager.stop()
    music_process_manager.stop()
    cleanup_task = getattr(app.state, "transcript_cleanup_task", None)
    if cleanup_task:
        cleanup_task.cancel()
    idle_task = getattr(app.state, "idle_memory_task", None)
    if idle_task:
        idle_task.cancel()


async def _transcript_cleanup_loop() -> None:
    while True:
        try:
            removed = transcript_service.cleanup_old()
            if removed:
                logger.info("Transcript cleanup removed %s items", removed)
        except Exception as exc:
            logger.warning("Transcript cleanup failed: %s", exc)
        await asyncio.sleep(3600)


@app.on_event("startup")
async def _startup() -> None:
    app.state.transcript_cleanup_task = asyncio.create_task(_transcript_cleanup_loop())
    if getattr(config, "IDLE_MEMORY_PURGE_SECONDS", 0) > 0:
        app.state.idle_memory_task = asyncio.create_task(idle_memory_watchdog())
    else:
        app.state.idle_memory_task = None


@app.get("/health")
async def health_check():
    """
    Health check endpoint.

    Returns:
        Health status
    """
    return {
        "status": "healthy",
        "service": "AudioMesh API",
        "version": "1.0.0",
    }


@app.get("/")
async def root():
    """
    Root endpoint.

    Returns:
        API information
    """
    return {
        "message": "AudioMesh API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Add src directory to Python path if running directly
    project_root = Path(__file__).parent.parent.parent
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    import uvicorn

    uvicorn.run(
        "vibevoice.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=True,
    )
