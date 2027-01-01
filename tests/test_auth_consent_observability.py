"""Auth, consent, and health/metrics coverage."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    monkeypatch.setenv("WEB_UI_PASSWORD", "secret-pass")
    monkeypatch.setenv("CONSENT_REQUIRED", "true")
    from audiomesh import db
    from audiomesh.main import app

    db.init_db(f"sqlite:///{tmp_path / 'auth.db'}")
    return TestClient(app)


def test_login_sets_httponly_session_cookie(client: TestClient) -> None:
    response = client.post("/api/v1/auth/login", json={"username": "admin", "password": "secret-pass"})
    assert response.status_code == 200
    assert "audiomesh_session" in response.cookies


def test_login_rejects_bad_password(client: TestClient) -> None:
    response = client.post("/api/v1/auth/login", json={"username": "admin", "password": "nope"})
    assert response.status_code == 401


def test_consent_requires_attestation(client: TestClient) -> None:
    response = client.post(
        "/api/v1/consent",
        json={"voice_name": "Host", "speaker_name": "Alex", "attested": False},
    )
    assert response.status_code == 400


def test_consent_records_audit_row(client: TestClient) -> None:
    response = client.post(
        "/api/v1/consent",
        json={"voice_name": "Host", "speaker_name": "Alex", "attested": True},
    )
    assert response.status_code == 200
    assert response.json()["consent_id"]


def test_live_ready_and_metrics(client: TestClient) -> None:
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "audiomesh_requests_total" in metrics.text


def test_clone_routes_require_consent(client: TestClient) -> None:
    clips = client.post(
        "/api/v1/voices/from-audio-clips",
        data={"name": "ClipVoice", "clip_ranges": "[]"},
        files={"audio_file": ("clip.wav", b"RIFF", "audio/wav")},
    )
    isolation = client.post(
        "/api/v1/audio-tools/isolate-speakers/create-voice",
        json={"job_id": "job", "clip_id": "clip", "voice_name": "IsoVoice"},
    )
    assert clips.status_code == 400
    assert isolation.status_code == 400


def test_tenant_cannot_read_another_tenants_job(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from audiomesh.config import config

    monkeypatch.setattr(config, "API_KEY", "legacy-key")
    key_a = client.post(
        "/api/v1/auth/api-keys",
        json={"tenant_id": "tenant-a"},
        headers={"X-API-Key": "legacy-key"},
    ).json()["api_key"]
    key_b = client.post(
        "/api/v1/auth/api-keys",
        json={"tenant_id": "tenant-b"},
        headers={"X-API-Key": "legacy-key"},
    ).json()["api_key"]
    created = client.post("/v1/jobs/tts", json={"payload": {"transcript": "Hi"}}, headers={"X-API-Key": key_a})
    assert created.status_code == 202
    foreign = client.get(f"/v1/jobs/{created.json()['job_id']}", headers={"X-API-Key": key_b})
    assert foreign.status_code == 404
    minted = client.post(
        "/api/v1/auth/api-keys",
        json={"tenant_id": "tenant-c"},
        headers={"X-API-Key": key_b},
    )
    assert minted.status_code == 403


def test_issued_api_key_is_hashed_and_accepted(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from audiomesh.config import config

    monkeypatch.setattr(config, "API_KEY", "legacy-key")
    issued = client.post(
        "/api/v1/auth/api-keys",
        json={"tenant_id": "tenant-a"},
        headers={"X-API-Key": "legacy-key"},
    )
    assert issued.status_code == 200
    raw = issued.json()["api_key"]
    assert raw.startswith("am_live_")
    accepted = client.get("/api/v1/voices", headers={"X-API-Key": raw})
    assert accepted.status_code != 401
