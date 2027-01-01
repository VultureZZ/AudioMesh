---
title: ChatGPT MCP
---

AudioMesh exposes a ChatGPT-compatible remote MCP server on the FastAPI backend.

- MCP endpoint: `/mcp` (streamable HTTP, optional SSE)
- Auth: OAuth 2.1 (built-in authorization server by default, optional OIDC)
- Tools: `list_voices`, `generate_speech`, `start_audio_job`, `get_job_status`
- Downloads: HMAC-signed `/public/audio/{token}` links; the object store stays private

Full setup, env vars, and ChatGPT developer-mode steps are in `docs/CHATGPT_MCP.md` in the repository.
