"""Regression tests for auth, CORS, and rate-limit middleware."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from audiomesh.config import config
from audiomesh.middleware.auth import APIKeyAuthMiddleware
from audiomesh.middleware.rate_limit import RateLimitMiddleware


def _build_app() -> FastAPI:
    app = FastAPI()

    @app.get("/api/v1/voices")
    async def list_voices() -> dict[str, list[str]]:
        return {"voices": []}

    # Same add order as production: last added runs first.
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(APIKeyAuthMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


def _client(monkeypatch, *, rate_limit: int = 100) -> TestClient:
    monkeypatch.setattr(config, "API_KEY", "secret-key")
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", rate_limit)
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["http://localhost:5173"])
    return TestClient(_build_app())


def test_missing_api_key_returns_401_not_500(monkeypatch) -> None:
    client = _client(monkeypatch)
    response = client.get("/api/v1/voices")
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_query_api_key_is_rejected(monkeypatch) -> None:
    client = _client(monkeypatch)
    response = client.get("/api/v1/voices", params={"api_key": "secret-key"})
    assert response.status_code == 401


def test_header_api_key_is_accepted(monkeypatch) -> None:
    client = _client(monkeypatch)
    response = client.get("/api/v1/voices", headers={"X-API-Key": "secret-key"})
    assert response.status_code == 200


def test_preflight_succeeds_when_api_key_required(monkeypatch) -> None:
    client = _client(monkeypatch)
    response = client.options(
        "/api/v1/voices",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code in {200, 204}
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_unauthorized_response_includes_cors_headers(monkeypatch) -> None:
    client = _client(monkeypatch)
    response = client.get(
        "/api/v1/voices",
        headers={"Origin": "http://localhost:5173"},
    )
    assert response.status_code == 401
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_rate_limit_returns_429(monkeypatch) -> None:
    client = _client(monkeypatch, rate_limit=2)
    headers = {"X-API-Key": "secret-key"}
    assert client.get("/api/v1/voices", headers=headers).status_code == 200
    assert client.get("/api/v1/voices", headers=headers).status_code == 200
    limited = client.get("/api/v1/voices", headers=headers)
    assert limited.status_code == 429
    assert "Rate limit exceeded" in limited.json()["detail"]


def test_constant_time_compare_rejects_wrong_key(monkeypatch) -> None:
    client = _client(monkeypatch)
    response = client.get("/api/v1/voices", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401
