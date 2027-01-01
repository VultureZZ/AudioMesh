"""Async job API, idempotency, object-store safety, and worker consumption."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'jobs.db'}")
    monkeypatch.setenv("OBJECT_STORE_DIR", str(tmp_path / "objects"))
    monkeypatch.setenv("AUDIOMESH_MOCK_INFERENCE", "1")
    monkeypatch.setenv("AUDIOMESH_INLINE_WORKER", "0")
    monkeypatch.setenv("JOB_RETRY_BACKOFF_SECONDS", "0")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    from audiomesh import db, job_service, object_store, queue
    from audiomesh.main import app

    db.init_db(f"sqlite:///{tmp_path / 'jobs.db'}")
    queue.QUEUE = queue.InMemoryQueue()
    object_store.object_store = object_store.LocalObjectStore(tmp_path / "objects")
    job_service.object_store = object_store.object_store
    return TestClient(app)


def test_submit_job_returns_202_and_worker_completes_it(client: TestClient) -> None:
    from audiomesh.job_service import process_next

    created = client.post("/v1/jobs/tts", json={"payload": {"transcript": "Hi", "speakers": ["Alice"]}})
    assert created.status_code == 202
    job_id = created.json()["job_id"]
    assert process_next("tts") == job_id
    status = client.get(f"/v1/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "succeeded"
    assert status.json()["result"]["mocked"] is True


def test_public_drain_endpoint_is_gone(client: TestClient) -> None:
    response = client.post("/v1/jobs/tts/drain")
    assert response.status_code == 404


def test_idempotency_key_returns_same_job(client: TestClient) -> None:
    headers = {"Idempotency-Key": "abc-123"}
    first = client.post("/v1/jobs/music", json={"payload": {"prompt": "lofi"}}, headers=headers)
    second = client.post("/v1/jobs/music", json={"payload": {"prompt": "other"}}, headers=headers)
    assert first.json()["job_id"] == second.json()["job_id"]


def test_unknown_job_type_is_rejected(client: TestClient) -> None:
    response = client.post("/v1/jobs/video", json={"payload": {}})
    assert response.status_code == 400


def test_presign_rejects_path_traversal(client: TestClient) -> None:
    response = client.post("/api/v1/storage/presign-download", json={"key": "../../etc/passwd"})
    assert response.status_code == 400


def test_local_download_route_serves_stored_object(client: TestClient) -> None:
    from audiomesh.object_store import object_store

    object_store.put_bytes("voices/a.wav", b"abc")
    response = client.get("/api/v1/storage/local/voices/a.wav")
    assert response.status_code == 200
    assert response.content == b"abc"


def test_local_store_rejects_parent_segments(tmp_path: Path) -> None:
    from audiomesh.object_store import LocalObjectStore

    store = LocalObjectStore(tmp_path / "objects")
    with pytest.raises(ValueError):
        store.put_bytes("../../outside.txt", b"nope")
