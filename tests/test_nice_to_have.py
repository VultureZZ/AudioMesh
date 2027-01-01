"""Kokoro preset tier, streaming TTS, and webhook signatures."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from audiomesh.webhooks import encode_payload, sign_payload, validate_webhook_url, verify_signature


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
    monkeypatch.setenv("AUDIOMESH_MOCK_INFERENCE", "1")
    from audiomesh.config import config
    from audiomesh.main import app

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    client = TestClient(app)
    response = client.post("/api/v1/speech/stream", json={"text": "Stream me", "voice": "af_heart"})
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.status_code == 200
    assert response.content[:4] == b"RIFF"


def test_webhook_signature_covers_timestamped_body() -> None:
    body = encode_payload({"job_id": "1", "status": "succeeded"})
    timestamp = str(int(time.time()))
    signature = sign_payload(body, "secret", timestamp)
    assert verify_signature(body, "secret", timestamp, signature)
    assert not verify_signature(body, "other", timestamp, signature)
    assert not verify_signature(body + b" ", "secret", timestamp, signature)


def test_webhook_rejects_metadata_and_private_urls() -> None:
    with pytest.raises(ValueError):
        validate_webhook_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_webhook_url("https://127.0.0.1/hook")
