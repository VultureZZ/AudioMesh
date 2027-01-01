"""Kokoro preset tier, streaming TTS, and webhook signatures."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from audiomesh.webhooks import sign_payload


def test_kokoro_preset_generation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUDIOMESH_MOCK_INFERENCE", "1")
    from audiomesh.config import config
    from audiomesh.main import app

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    client = TestClient(app)
    voices = client.get("/api/v1/speech/kokoro/voices")
    assert voices.status_code == 200
    assert "af_heart" in voices.json()["voices"]
    created = client.post("/api/v1/speech/kokoro", json={"text": "Hello from Kokoro", "voice": "af_heart"})
    assert created.status_code == 200
    assert created.json()["engine"] == "kokoro"


def test_streaming_tts_returns_audio_bytes(tmp_path: Path, monkeypatch) -> None:
    from audiomesh.config import config
    from audiomesh.main import app

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    client = TestClient(app)
    response = client.post("/api/v1/speech/stream", json={"text": "Stream me", "voice": "af_heart"})
    assert response.status_code == 200
    assert response.content[:4] == b"RIFF"


def test_webhook_signature_is_stable() -> None:
    payload = {"job_id": "1", "status": "succeeded"}
    first = sign_payload(payload, "secret")
    second = sign_payload(payload, "secret")
    assert first == second
    assert first != sign_payload(payload, "other")
