"""WhisperX / pyannote ASR worker stub used until the Redis job queue lands."""

from fastapi import FastAPI

app = FastAPI(title="AudioMesh ASR worker")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ml-asr"}
