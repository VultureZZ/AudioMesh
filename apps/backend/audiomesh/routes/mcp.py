"""Streamable HTTP MCP endpoint for ChatGPT."""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..mcp_tools import MCP_INSTRUCTIONS, TOOL_DEFINITIONS, call_tool
from ..oauth_verify import identity_from_request, www_authenticate

router = APIRouter(tags=["mcp"])

PROTOCOL_VERSION = "2025-03-26"


def _unauthorized(detail: str = "Unauthorized") -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={"detail": detail},
        headers={"WWW-Authenticate": www_authenticate()},
    )


def _rpc_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _handle_rpc(message: dict[str, Any], identity: dict[str, Any]) -> Optional[dict[str, Any]]:
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") or {}
    if method == "initialize":
        return _rpc_result(
            request_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "audiomesh", "version": "1.0.0"},
                "instructions": MCP_INSTRUCTIONS,
            },
        )
    if method == "notifications/initialized" or request_id is None:
        return None
    if method == "ping":
        return _rpc_result(request_id, {})
    if method == "tools/list":
        return _rpc_result(request_id, {"tools": TOOL_DEFINITIONS})
    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        return _rpc_result(request_id, call_tool(name, arguments, identity))
    return _rpc_error(request_id, -32601, f"Method not found: {method}")


@router.api_route("/mcp", methods=["GET", "POST", "DELETE"])
async def mcp_endpoint(request: Request) -> Response:
    try:
        identity = identity_from_request(request)
    except Exception as exc:
        detail = getattr(exc, "detail", "Unauthorized")
        return _unauthorized(str(detail))

    session_id = request.headers.get("mcp-session-id") or uuid.uuid4().hex
    headers = {"Mcp-Session-Id": session_id, "Cache-Control": "no-store"}

    if request.method == "DELETE":
        return Response(status_code=204, headers=headers)
    if request.method == "GET":
        async def stream():
            yield "event: ping\ndata: {}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(_rpc_error(None, -32700, "Parse error"), status_code=400, headers=headers)

    messages = payload if isinstance(payload, list) else [payload]
    responses = []
    for message in messages:
        if not isinstance(message, dict):
            responses.append(_rpc_error(None, -32600, "Invalid Request"))
            continue
        handled = _handle_rpc(message, identity)
        if handled is not None:
            responses.append(handled)
    if not responses:
        return Response(status_code=202, headers=headers)
    body: Any = responses if isinstance(payload, list) else responses[0]
    accept = request.headers.get("accept", "")
    if "text/event-stream" in accept and "application/json" not in accept:
        async def sse():
            yield f"event: message\ndata: {json.dumps(body)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)
    return JSONResponse(body, headers=headers)
