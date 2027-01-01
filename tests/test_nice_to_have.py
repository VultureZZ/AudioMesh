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


def test_webhook_delivery_pins_the_validated_address(monkeypatch) -> None:
    from audiomesh import webhooks

    calls = {"count": 0}

    def fake_getaddrinfo(host, port, type=0):
        calls["count"] += 1
        if calls["count"] == 1:
            return [(None, None, None, None, ("203.0.113.10", port))]
        return [(None, None, None, None, ("127.0.0.1", port))]

    posted = {}

    def fake_post(url, **kwargs):
        posted["url"] = url
        posted["host"] = kwargs["headers"]["Host"]

        class Response:
            def raise_for_status(self) -> None:
                return None

        return Response()

    monkeypatch.setenv("WEBHOOK_SECRET", "secret")
    monkeypatch.setattr(webhooks.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(webhooks.httpx, "post", fake_post)
    try:
        webhooks.deliver_webhook("https://hooks.example.test/audiomesh", {"job_id": "1"})
        raised = False
    except ValueError:
        raised = True
    assert raised
    assert "url" not in posted


def test_webhook_rejects_metadata_and_private_urls() -> None:
    with pytest.raises(ValueError):
        validate_webhook_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_webhook_url("https://127.0.0.1/hook")
