from __future__ import annotations

import json
import sys
from typing import Any

from mcp_registry import TOOLS


SUPPORTED_PROTOCOL_VERSIONS = [
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
]


def _read_message() -> dict[str, Any] | None:
    content_length: int | None = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        header = line.decode("utf-8").strip()
        if header.lower().startswith("content-length:"):
            content_length = int(header.split(":", 1)[1].strip())

    if content_length is None:
        raise ValueError("Missing Content-Length header")

    body = sys.stdin.buffer.read(content_length)
    if not body:
        return None
    return json.loads(body.decode("utf-8"))


def _write_message(payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("utf-8"))
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def _response(message_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def _error(message_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": message}}


def _handle_initialize(message_id: Any, params: dict[str, Any]) -> dict[str, Any]:
    requested = params.get("protocolVersion", SUPPORTED_PROTOCOL_VERSIONS[0])
    version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
    return _response(
        message_id,
        {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "travel-planner-mcp", "version": "0.3.0"},
        },
    )


def _handle_tools_list(message_id: Any) -> dict[str, Any]:
    tools = [
        {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }
        for tool in TOOLS.values()
    ]
    return _response(message_id, {"tools": tools})


def _handle_tools_call(message_id: Any, params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    arguments = params.get("arguments", {}) or {}
    tool = TOOLS.get(name)
    if tool is None:
        return _error(message_id, -32601, f"Unknown tool: {name}")

    try:
        result = tool.handler(arguments)
        return _response(
            message_id,
            {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                "structuredContent": result,
                "isError": False,
            },
        )
    except KeyError as exc:
        return _response(
            message_id,
            {
                "content": [{"type": "text", "text": f"Missing required argument: {exc}"}],
                "isError": True,
            },
        )
    except Exception as exc:
        return _response(
            message_id,
            {
                "content": [{"type": "text", "text": f"Tool execution failed: {exc}"}],
                "isError": True,
            },
        )


def main() -> None:
    while True:
        message = _read_message()
        if message is None:
            break

        method = message.get("method")
        message_id = message.get("id")
        params = message.get("params", {}) or {}

        if method == "initialize" and message_id is not None:
            _write_message(_handle_initialize(message_id, params))
            continue

        if method == "notifications/initialized":
            continue

        if method == "tools/list" and message_id is not None:
            _write_message(_handle_tools_list(message_id))
            continue

        if method == "tools/call" and message_id is not None:
            _write_message(_handle_tools_call(message_id, params))
            continue

        if method == "ping" and message_id is not None:
            _write_message(_response(message_id, {}))
            continue

        if method == "shutdown" and message_id is not None:
            _write_message(_response(message_id, {}))
            continue

        if method == "exit":
            break

        if message_id is not None:
            _write_message(_error(message_id, -32601, f"Method not found: {method}"))


if __name__ == "__main__":
    main()
