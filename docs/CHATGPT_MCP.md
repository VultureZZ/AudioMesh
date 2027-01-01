# ChatGPT MCP server

AudioMesh can act as ChatGPT’s audio generation endpoint through a remote MCP server. The MCP transport, OAuth 2.1 authorization server, and signed audio downloads are mounted on the existing FastAPI backend (`audiomesh.main:app`) so one public HTTPS origin serves discovery, login, tools, and files.

## Architecture

- **MCP resource server**: streamable HTTP at `POST /mcp` (GET SSE ping and DELETE session also supported). ChatGPT can also use SSE-style `Accept: text/event-stream`.
- **Authorization**: built-in OAuth 2.1 authorization server by default (`OAUTH_MODE=builtin`). Optional external OIDC issuer (`OAUTH_MODE=oidc`).
- **Tenant mapping**: each approved OAuth user (or mapped OIDC `sub`) belongs to one AudioMesh `tenant_id`. Jobs, object keys, rate limits, and signed links are tenant-scoped.
- **Delivery**: tools return HMAC-signed, short-lived URLs at `/public/audio/{token}`. The API reads MP3/WAV bytes from the private object store (local disk or rustfs/S3). The bucket is never made public.
- **Why mount in the backend**: voices, jobs, consent, object storage, and tenant auth already live here. A second process would duplicate that state and need a second public hostname.

### Tools

| Tool | Kind | Purpose |
| --- | --- | --- |
| `get_profile` | read | Stable profile id for the signed-in tenant |
| `list_voices` | read | Voices and `chatgpt_enabled` flags |
| `generate_speech` | write | Short TTS; returns a signed MP3 URL, duration, and metadata |
| `start_audio_job` | write | Long speech, podcast/multi-speaker, or music; returns `job_id` |
| `get_job_status` | read | Job status and a signed URL when the job succeeds |

Write-like tools omit `readOnlyHint` so ChatGPT treats them as confirmable actions. Server instructions in the MCP `initialize` result describe the call order.

## Auth design

ChatGPT cannot send AudioMesh API keys or use client-credentials grants. The MCP spec requires OAuth 2.1:

- Protected resource metadata: `GET /.well-known/oauth-protected-resource`
- Authorization server metadata: `GET /.well-known/oauth-authorization-server`
- PKCE `S256`, authorization code + refresh tokens (`offline_access`)
- Dynamic client registration at `POST /oauth/register`
- Client ID Metadata Documents (CIMD) for `https://chatgpt.com/...` client ids
- `resource` echoed into the access token `aud`
- Short-lived access tokens (default 15 minutes), hashed refresh tokens and client secrets, exact redirect URI matching (no open redirects)
- `401` responses include `WWW-Authenticate` with the resource metadata URL

**Default: built-in authorization server.** AudioMesh does not ship an IdP today. The built-in server keeps setup to env vars plus admin-approved users. OpenAI recommends a hosted IdP for production internet exposure; set `OAUTH_MODE=oidc` and `OIDC_ISSUER` when you are ready to switch. Map each OIDC `sub` to a tenant with `POST /api/v1/chatgpt/oidc-identities`.

Admin creates a user:

```bash
curl -X POST "$PUBLIC_BASE_URL/api/v1/chatgpt/oauth-users" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"change-me-now","tenant_id":"tenant-a","email":"alice@example.com"}'
```

## Signed public audio

`GET /public/audio/{token}?format=mp3|wav` verifies the HMAC, expiry, and tenant prefix, then streams the object with the correct `Content-Type` and `Content-Disposition`. Links default to 10 minutes. ChatGPT artifacts are encoded to MP3 at 64 kbps mono and rejected above 10 MB.

## Safety and capacity

- Per-tenant MCP rate limit: `CHATGPT_RATE_LIMIT_PER_MINUTE` (default 30)
- Short text cap: `CHATGPT_SHORT_TEXT_MAX_CHARS` (default 500) and `CHATGPT_SHORT_MAX_SECONDS` (default 45)
- Long job caps: `CHATGPT_LONG_TEXT_MAX_CHARS` (default 8000) and `CHATGPT_LONG_MAX_SECONDS` (default 180)
- Queue depth: `CHATGPT_MAX_QUEUE_DEPTH` (default 20) and `CHATGPT_MAX_TENANT_QUEUE_DEPTH` (default 5)
- Voice allowlist: built-in Qwen3 and Kokoro presets are `chatgpt_enabled` by default; custom clones are off until an admin enables them
- Existing clone consent (`CONSENT_REQUIRED`) still applies to allowlisted custom voices

```bash
curl -X POST "$PUBLIC_BASE_URL/api/v1/chatgpt/voices/my-clone" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"chatgpt_enabled":true}'
```

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `PUBLIC_BASE_URL` | `http://127.0.0.1:8000` | Public origin used in metadata and signed links |
| `MCP_RESOURCE_URL` | `PUBLIC_BASE_URL` | Canonical MCP resource / token audience |
| `OAUTH_MODE` | `builtin` | `builtin` or `oidc` |
| `OAUTH_ISSUER` | `PUBLIC_BASE_URL` | Built-in issuer identifier |
| `OAUTH_SIGNING_SECRET` | falls back to `API_KEY` | HMAC secret for access tokens |
| `OAUTH_ACCESS_TTL_SECONDS` | `900` | Access token lifetime |
| `OAUTH_REFRESH_TTL_SECONDS` | 30 days | Refresh token lifetime |
| `OAUTH_CODE_TTL_SECONDS` | `300` | Authorization code lifetime |
| `OAUTH_ALLOW_CHATGPT_REDIRECTS` | `true` | Allow ChatGPT connector redirect URIs |
| `OAUTH_REDIRECT_URI_ALLOWLIST` | empty | Extra exact redirect URIs |
| `OAUTH_CIMD_ALLOW_HOSTS` | empty | Extra CIMD document hosts |
| `OIDC_ISSUER` | unset | External issuer when `OAUTH_MODE=oidc` |
| `OIDC_JWKS_URL` | discovered | Optional JWKS override |
| `OIDC_AUDIENCE` | `MCP_RESOURCE_URL` | Expected OIDC audience |
| `AUDIO_SIGNING_SECRET` | falls back to OAuth secret | HMAC secret for download links |
| `AUDIO_LINK_TTL_SECONDS` | `600` | Signed URL lifetime |
| `CHATGPT_MAX_AUDIO_BYTES` | `10485760` | Delivery size cap |
| `CHATGPT_RATE_LIMIT_PER_MINUTE` | `30` | Per-tenant MCP tool calls |
| `CHATGPT_SHORT_TEXT_MAX_CHARS` | `500` | `generate_speech` text cap |
| `CHATGPT_LONG_TEXT_MAX_CHARS` | `8000` | `start_audio_job` text cap |
| `CHATGPT_SHORT_MAX_SECONDS` | `45` | Short speech duration cap |
| `CHATGPT_LONG_MAX_SECONDS` | `180` | Long job duration cap |
| `CHATGPT_MAX_QUEUE_DEPTH` | `20` | Global queue depth |
| `CHATGPT_MAX_TENANT_QUEUE_DEPTH` | `5` | Per-tenant active jobs |

Set strong unique values for `OAUTH_SIGNING_SECRET` and `AUDIO_SIGNING_SECRET` in any shared deployment. `PUBLIC_BASE_URL` must be the HTTPS origin ChatGPT will call.

## Connect in ChatGPT developer mode

1. Expose the API on public HTTPS (see below). ChatGPT needs `/mcp`, `/.well-known/*`, `/oauth/*`, and `/public/audio/*`.
2. In ChatGPT, open **Plugins** (developer mode / custom MCP servers).
3. Add a custom MCP server:
   - URL: `https://<your-host>/mcp`
   - Authentication: **OAuth**
   - Leave client credentials empty so ChatGPT can use CIMD or DCR
4. Create the plugin, install it, and start a new chat. Invoke a tool; ChatGPT should open the AudioMesh login page.
5. Sign in with an admin-approved OAuth user. After consent, ask for a short clip, for example: “Use AudioMesh to say hello with the Alice voice.”
6. After tool or metadata changes, refresh the plugin and start a new conversation.

Optional Custom GPT Actions (API key, not ChatGPT MCP): import `GET /openai/actions/openapi.json`. Speech returns `audio/mpeg` with an `openaiFileResponse` header.

## Public HTTPS exposure

ChatGPT must reach the MCP server over HTTPS. This repo does not configure Cloudflare. A later Cloudflare tunnel (or any HTTPS reverse proxy) should forward:

- `https://audiomesh.example.com/mcp`
- `https://audiomesh.example.com/.well-known/oauth-protected-resource`
- `https://audiomesh.example.com/.well-known/oauth-authorization-server`
- `https://audiomesh.example.com/oauth/`
- `https://audiomesh.example.com/public/audio/`

Set `PUBLIC_BASE_URL=https://audiomesh.example.com`. Keep Postgres, Redis, and rustfs on the private network. Do not publish the object-store bucket.

Local inspection:

```bash
npx @modelcontextprotocol/inspector@latest
```

Point the inspector at `http://127.0.0.1:8000/mcp` after completing the OAuth login, or use the pytest suite which drives the same endpoints without a browser.

## Tests

```bash
pytest -q tests/test_chatgpt_mcp.py
```

The suite uses a temp SQLite database, temp object store, mocked inference, and FastAPI `TestClient` (no fixed ports, no GPU).
