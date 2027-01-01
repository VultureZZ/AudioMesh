"""Qwen3-TTS worker stub used until the Redis job queue lands."""

from fastapi import FastAPI

app = FastAPI(title="AudioMesh TTS worker")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ml-tts"}
