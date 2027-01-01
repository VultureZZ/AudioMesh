"""Optional live API smoke tests. Skipped unless AUDIOMESH_LIVE_API=1."""

from __future__ import annotations

import os

import pytest
import requests

API_BASE_URL = os.getenv("AUDIOMESH_API_URL", "http://localhost:8000")


pytestmark = pytest.mark.skipif(
    os.getenv("AUDIOMESH_LIVE_API") != "1",
    reason="Live API smoke tests require a running server and AUDIOMESH_LIVE_API=1",
)


def test_health_check() -> None:
    response = requests.get(f"{API_BASE_URL}/health", timeout=10)
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_list_voices() -> None:
    response = requests.get(f"{API_BASE_URL}/api/v1/voices", timeout=10)
    assert response.status_code == 200
