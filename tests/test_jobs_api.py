"""Async job API, idempotency, retries, and object-store fallbacks."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'jobs.db'}")
    monkeypatch.setenv("OBJECT_STORE_DIR", str(tmp_path / "objects"))
    monkeypatch.setenv("AUDIOMESH_MOCK_INFERENCE", "1")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    from audiomesh import db, job_service, object_store, queue
    from audiomesh.main import app

    db.init_db(f"sqlite:///{tmp_path / 'jobs.db'}")
    queue.QUEUE = queue.InMemoryQueue()
    job_service.QUEUE = queue.QUEUE
    object_store.object_store = object_store.LocalObjectStore(tmp_path / "objects")
    job_service.object_store = object_store.object_store
    return TestClient(app)


def test_submit_job_returns_202_and_can_be_drained(client: TestClient) -> None:
    created = client.post("/v1/jobs/tts", json={"payload": {"transcript": "Hi", "speakers": ["Alice"]}})
    assert created.status_code == 202
    job_id = created.json()["job_id"]
    drained = client.post("/v1/jobs/tts/drain")
    assert drained.json()["job_id"] == job_id
    status = client.get(f"/v1/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "succeeded"
    assert status.json()["result"]["mocked"] is True


def test_idempotency_key_returns_same_job(client: TestClient) -> None:
    headers = {"Idempotency-Key": "abc-123"}
    first = client.post("/v1/jobs/music", json={"payload": {"prompt": "lofi"}}, headers=headers)
    second = client.post("/v1/jobs/music", json={"payload": {"prompt": "other"}}, headers=headers)
    assert first.json()["job_id"] == second.json()["job_id"]


def test_unknown_job_type_is_rejected(client: TestClient) -> None:
    response = client.post("/v1/jobs/video", json={"payload": {}})
    assert response.status_code == 400


def test_presign_endpoints_return_urls(client: TestClient) -> None:
    upload = client.post("/api/v1/storage/presign-upload", json={"key": "voices/a.wav"})
    download = client.post("/api/v1/storage/presign-download", json={"key": "voices/a.wav"})
    assert upload.status_code == 200
    assert download.status_code == 200
    assert "voices/a.wav" in upload.json()["url"]
