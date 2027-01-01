"""ACE-Step music worker stub used until the Redis job queue lands."""

from fastapi import FastAPI

app = FastAPI(title="AudioMesh music worker")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ml-music"}
