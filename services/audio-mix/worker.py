"""CPU audio-mix worker. Consumes podcast-mix jobs from the control plane queue."""

from __future__ import annotations

import os
import time

from fastapi import FastAPI

app = FastAPI(title="AudioMesh audio-mix worker")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "audio-mix"}


def run_forever() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "backend"))
    from audiomesh.job_service import process_next

    while True:
        if not process_next("podcast-mix"):
            time.sleep(0.5)


if __name__ == "__main__":
    if os.getenv("AUDIOMESH_WORKER_LOOP", "0") == "1":
        run_forever()
