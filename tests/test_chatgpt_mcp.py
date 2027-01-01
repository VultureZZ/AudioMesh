"""ChatGPT MCP, OAuth 2.1, signed audio, allowlist, and capacity tests."""

from __future__ import annotations

import hashlib
from base64 import urlsafe_b64encode
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient


def _pkce_pair() -> tuple[str, str]:
    verifier = "a" * 64
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_path = tmp_path / "chatgpt.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("OBJECT_STORE_DIR", str(tmp_path / "objects"))
    monkeypatch.setenv("CUSTOM_VOICES_DIR", str(tmp_path / "voices"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("AUDIOMESH_MOCK_INFERENCE", "1")
    monkeypatch.setenv("AUDIOMESH_INLINE_WORKER", "0")
    monkeypatch.setenv("AUDIOMESH_METADATA_BACKEND", "json")
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://testserver")
    monkeypatch.setenv("OAUTH_ISSUER", "http://testserver")
    monkeypatch.setenv("MCP_RESOURCE_URL", "http://testserver")
    monkeypatch.setenv("OAUTH_SIGNING_SECRET", "test-oauth-secret")
    monkeypatch.setenv("AUDIO_SIGNING_SECRET", "test-audio-secret")
    monkeypatch.setenv("OAUTH_MODE", "builtin")
    monkeypatch.setenv("CONSENT_REQUIRED", "true")
    monkeypatch.setenv("CHATGPT_RATE_LIMIT_PER_MINUTE", "30")
    monkeypatch.setenv("API_KEY", "admin-key")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    from audiomesh import db, object_store, queue
    from audiomesh.chatgpt_limits import reset_chatgpt_limits
    from audiomesh.config import config
    from audiomesh.main import app
    from audiomesh.models import voice_storage
    from audiomesh.services import voice_manager as voice_manager_module

    monkeypatch.setattr(config, "API_KEY", "admin-key")
    monkeypatch.setattr(config, "CUSTOM_VOICES_DIR", tmp_path / "voices")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    config.CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db(f"sqlite:///{db_path}")
    queue.QUEUE = queue.InMemoryQueue()
    object_store.object_store = object_store.LocalObjectStore(tmp_path / "objects")
    from audiomesh import job_service

    job_service.object_store = object_store.object_store
    voice_storage.voice_storage.storage_file = tmp_path / "voices" / "voice_metadata.json"
    voice_storage.voice_storage._ensure_storage_file()
    voice_manager_module.voice_manager.storage = voice_storage.voice_storage
    voice_manager_module.voice_manager.custom_voices_dir = tmp_path / "voices"
    reset_chatgpt_limits()
    return TestClient(app)


def _admin_headers() -> dict[str, str]:
    return {"X-API-Key": "admin-key"}


def _create_user(client: TestClient, username: str = "alice", tenant_id: str = "tenant-a") -> None:
    response = client.post(
        "/api/v1/chatgpt/oauth-users",
        headers=_admin_headers(),
        json={
            "username": username,
            "password": "password1",
            "tenant_id": tenant_id,
            "email": f"{username}@example.com",
            "display_name": username.title(),
        },
    )
    assert response.status_code == 200, response.text


def _register_client(client: TestClient) -> str:
    response = client.post(
        "/oauth/register",
        json={
            "redirect_uris": ["https://chatgpt.com/connector_platform_oauth_redirect"],
            "token_endpoint_auth_method": "none",
            "client_name": "ChatGPT",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["client_id"]


def _authorize_code(client: TestClient, client_id: str, username: str = "alice") -> tuple[str, str]:
    verifier, challenge = _pkce_pair()
    page = client.get(
        "/oauth/authorize",
        params={
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": "https://chatgpt.com/connector_platform_oauth_redirect",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "xyz",
            "scope": "audio.read audio.write offline_access openid email",
            "resource": "http://testserver",
        },
    )
    assert page.status_code == 200
    posted = client.post(
        "/oauth/authorize",
        data={
            "username": username,
            "password": "password1",
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": "https://chatgpt.com/connector_platform_oauth_redirect",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "xyz",
            "scope": "audio.read audio.write offline_access openid email",
            "resource": "http://testserver",
        },
        follow_redirects=False,
    )
    assert posted.status_code == 302, posted.text
    location = posted.headers["location"]
    parsed = urlparse(location)
    query = parse_qs(parsed.query)
    assert query["iss"] == ["http://testserver"]
    assert query["state"] == ["xyz"]
    return query["code"][0], verifier


def _token(client: TestClient, client_id: str, code: str, verifier: str) -> dict:
    response = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": "https://chatgpt.com/connector_platform_oauth_redirect",
            "code_verifier": verifier,
            "resource": "http://testserver",
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _access_token(client: TestClient, username: str = "alice", tenant_id: str = "tenant-a") -> str:
    _create_user(client, username=username, tenant_id=tenant_id)
    client_id = _register_client(client)
    code, verifier = _authorize_code(client, client_id, username=username)
    return _token(client, client_id, code, verifier)["access_token"]


def _mcp(client: TestClient, token: str, method: str, params: dict | None = None, rpc_id: int = 1):
    return client.post(
        "/mcp",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        json={"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {}},
    )


def test_protected_resource_and_authorization_server_metadata(client: TestClient) -> None:
    resource = client.get("/.well-known/oauth-protected-resource")
    assert resource.status_code == 200
    body = resource.json()
    assert body["resource"] == "http://testserver"
    assert body["authorization_servers"] == ["http://testserver"]
    assert "audio.write" in body["scopes_supported"]

    metadata = client.get("/.well-known/oauth-authorization-server")
    assert metadata.status_code == 200
    data = metadata.json()
    assert data["issuer"] == "http://testserver"
    assert data["code_challenge_methods_supported"] == ["S256"]
    assert data["client_id_metadata_document_supported"] is True
    assert data["registration_endpoint"].endswith("/oauth/register")
    assert data["authorization_response_iss_parameter_supported"] is True


def test_oauth_pkce_success_and_mcp_initialize(client: TestClient) -> None:
    token = _access_token(client)
    initialized = _mcp(client, token, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test"}})
    assert initialized.status_code == 200
    assert initialized.json()["result"]["serverInfo"]["name"] == "audiomesh"
    listed = _mcp(client, token, "tools/list")
    names = {tool["name"] for tool in listed.json()["result"]["tools"]}
    assert {"list_voices", "generate_speech", "start_audio_job", "get_job_status"} <= names


def test_oauth_rejects_bad_pkce_verifier(client: TestClient) -> None:
    _create_user(client)
    client_id = _register_client(client)
    code, _verifier = _authorize_code(client, client_id)
    response = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": "https://chatgpt.com/connector_platform_oauth_redirect",
            "code_verifier": "wrong-verifier-wrong-verifier-wrong-verifier-wrong",
            "resource": "http://testserver",
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_grant"


def test_mcp_rejects_missing_expired_and_wrong_audience_tokens(client: TestClient) -> None:
    missing = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert missing.status_code == 401
    assert "resource_metadata" in missing.headers.get("www-authenticate", "")

    from audiomesh.oauth_tokens import encode_jwt, utc_ts

    expired = encode_jwt(
        {
            "iss": "http://testserver",
            "sub": "usr_missing",
            "aud": "http://testserver",
            "resource": "http://testserver",
            "scope": "audio.read",
            "exp": utc_ts() - 10,
            "nbf": utc_ts() - 20,
        },
        secret="test-oauth-secret",
    )
    expired_response = _mcp(client, expired, "tools/list")
    assert expired_response.status_code == 401

    token = _access_token(client)
    from audiomesh.oauth_store import get_oauth_user
    from audiomesh.oauth_tokens import decode_jwt

    claims = decode_jwt(token, secret="test-oauth-secret")
    user = get_oauth_user(claims["sub"])
    assert user is not None
    wrong_aud = encode_jwt(
        {
            "iss": "http://testserver",
            "sub": user.id,
            "aud": "https://evil.example",
            "resource": "https://evil.example",
            "scope": "audio.read audio.write",
            "exp": utc_ts() + 600,
            "nbf": utc_ts(),
        },
        secret="test-oauth-secret",
    )
    wrong = _mcp(client, wrong_aud, "tools/list")
    assert wrong.status_code == 401
    assert "audience" in wrong.json()["detail"].lower() or wrong.json()["detail"]


def test_authorize_rejects_unregistered_redirect(client: TestClient) -> None:
    _create_user(client)
    client_id = _register_client(client)
    _verifier, challenge = _pkce_pair()
    response = client.get(
        "/oauth/authorize",
        params={
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": "https://evil.example/callback",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "resource": "http://testserver",
        },
    )
    assert response.status_code == 400


def test_list_voices_hides_disabled_custom_clone(client: TestClient) -> None:
    from audiomesh.models.voice_storage import voice_storage

    voice_storage.add_voice("clone-one", "Clone One", voice_type="custom")
    token = _access_token(client)
    listed = _mcp(client, token, "tools/call", {"name": "list_voices", "arguments": {"enabled_only": True}})
    voices = listed.json()["result"]["structuredContent"]["voices"]
    ids = {item["id"] for item in voices}
    assert "Alice" in ids
    assert "af_heart" in ids
    assert "clone-one" not in ids

    denied = _mcp(
        client,
        token,
        "tools/call",
        {"name": "generate_speech", "arguments": {"text": "Hello there", "voice": "clone-one"}},
    )
    assert denied.json()["result"]["isError"] is True
    assert "not enabled" in denied.json()["result"]["structuredContent"]["error"]


def test_admin_can_enable_custom_voice_but_consent_still_applies(client: TestClient) -> None:
    from audiomesh.models.voice_storage import voice_storage

    voice_storage.add_voice("clone-two", "Clone Two", voice_type="custom")
    enabled = client.post(
        "/api/v1/chatgpt/voices/clone-two",
        headers=_admin_headers(),
        json={"chatgpt_enabled": True},
    )
    assert enabled.status_code == 200
    token = _access_token(client)
    blocked = _mcp(
        client,
        token,
        "tools/call",
        {"name": "generate_speech", "arguments": {"text": "Hello there", "voice": "clone-two"}},
    )
    assert blocked.json()["result"]["isError"] is True
    assert "consent" in blocked.json()["result"]["structuredContent"]["error"].lower()

    consent = client.post(
        "/api/v1/consent",
        headers=_admin_headers(),
        json={"voice_name": "Clone Two", "speaker_name": "Speaker", "attested": True},
    )
    assert consent.status_code == 200
    generated = _mcp(
        client,
        token,
        "tools/call",
        {"name": "generate_speech", "arguments": {"text": "Hello there", "voice": "clone-two"}},
    )
    assert generated.json()["result"]["isError"] is False
    assert generated.json()["result"]["structuredContent"]["download_url"]


def test_generate_speech_returns_signed_mp3_and_download_works(client: TestClient) -> None:
    token = _access_token(client)
    generated = _mcp(
        client,
        token,
        "tools/call",
        {"name": "generate_speech", "arguments": {"text": "Hello from AudioMesh", "voice": "Alice"}},
    )
    result = generated.json()["result"]
    assert result["isError"] is False
    payload = result["structuredContent"]
    assert payload["format"] == "mp3"
    assert payload["duration_seconds"] > 0
    download = client.get(payload["download_url"].replace("http://testserver", ""))
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("audio/")
    assert "attachment" in download.headers["content-disposition"]
    assert download.content


def test_signed_link_rejects_expired_tampered_and_cross_tenant(client: TestClient) -> None:
    from audiomesh import object_store as object_store_module
    from audiomesh.signed_audio import sign_download_token

    object_store_module.object_store.put_bytes("tenant-a/chatgpt/clip.mp3", b"ID3fake", "audio/mpeg")
    token = sign_download_token(tenant_id="tenant-a", object_key="tenant-a/chatgpt/clip.mp3", expires_seconds=30)
    ok = client.get(f"/public/audio/{token}")
    assert ok.status_code == 200

    expired = sign_download_token(tenant_id="tenant-a", object_key="tenant-a/chatgpt/clip.mp3", expires_seconds=-5)
    assert client.get(f"/public/audio/{expired}").status_code == 403

    tampered = token[:-2] + ("0" if token[-1] != "0" else "1")
    assert client.get(f"/public/audio/{tampered}").status_code == 403

    mismatched = sign_download_token(tenant_id="tenant-b", object_key="tenant-a/chatgpt/clip.mp3")
    assert client.get(f"/public/audio/{mismatched}").status_code == 403


def test_start_job_and_status_are_tenant_scoped(client: TestClient) -> None:
    token_a = _access_token(client, username="alice", tenant_id="tenant-a")
    started = _mcp(
        client,
        token_a,
        "tools/call",
        {"name": "start_audio_job", "arguments": {"kind": "speech", "text": "Longer narration for a job.", "voice": "Alice"}},
    )
    job_id = started.json()["result"]["structuredContent"]["job_id"]
    from audiomesh.job_service import process_next

    process_next("tts")
    status = _mcp(client, token_a, "tools/call", {"name": "get_job_status", "arguments": {"job_id": job_id}})
    payload = status.json()["result"]["structuredContent"]
    assert payload["status"] == "succeeded"
    assert payload["download_url"]

    token_b = _access_token(client, username="bob", tenant_id="tenant-b")
    other = _mcp(client, token_b, "tools/call", {"name": "get_job_status", "arguments": {"job_id": job_id}})
    assert other.json()["result"]["isError"] is True


def test_generate_speech_enforces_text_cap_and_rate_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    token = _access_token(client)
    too_long = _mcp(
        client,
        token,
        "tools/call",
        {"name": "generate_speech", "arguments": {"text": "x" * 501, "voice": "Alice"}},
    )
    assert too_long.json()["result"]["isError"] is True
    assert "character cap" in too_long.json()["result"]["structuredContent"]["error"]

    monkeypatch.setenv("CHATGPT_RATE_LIMIT_PER_MINUTE", "1")
    from audiomesh.chatgpt_limits import reset_chatgpt_limits

    reset_chatgpt_limits()
    first = _mcp(client, token, "tools/call", {"name": "list_voices", "arguments": {}})
    second = _mcp(client, token, "tools/call", {"name": "list_voices", "arguments": {}})
    assert first.json()["result"]["isError"] is False
    assert second.json()["result"]["isError"] is True
    assert "rate limit" in second.json()["result"]["structuredContent"]["error"].lower()


def test_queue_depth_limit_returns_clear_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHATGPT_MAX_QUEUE_DEPTH", "0")
    token = _access_token(client)
    started = _mcp(
        client,
        token,
        "tools/call",
        {"name": "start_audio_job", "arguments": {"kind": "music", "text": "lofi beat"}},
    )
    assert started.json()["result"]["isError"] is True
    assert "queue is full" in started.json()["result"]["structuredContent"]["error"].lower()


def test_refresh_token_issues_new_access_token(client: TestClient) -> None:
    _create_user(client)
    client_id = _register_client(client)
    code, verifier = _authorize_code(client, client_id)
    tokens = _token(client, client_id, code, verifier)
    refreshed = client.post(
        "/oauth/token",
        data={
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": tokens["refresh_token"],
            "resource": "http://testserver",
        },
    )
    assert refreshed.status_code == 200
    assert refreshed.json()["access_token"]
    listed = _mcp(client, refreshed.json()["access_token"], "tools/list")
    assert listed.status_code == 200


def test_openai_actions_openapi_and_speech_file(client: TestClient) -> None:
    schema = client.get("/openai/actions/openapi.json")
    assert schema.status_code == 200
    assert schema.json()["paths"]["/openai/actions/speech"]["post"]["operationId"] == "generateSpeech"
    speech = client.post(
        "/openai/actions/speech",
        headers=_admin_headers(),
        json={"text": "Hello GPT", "voice": "Alice"},
    )
    assert speech.status_code == 200
    assert speech.headers["content-type"].startswith("audio/")
    assert speech.content
