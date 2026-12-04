#!/usr/bin/env python3
"""MCP server wrapper for the Underkeel roofline calculator.

Exposes the SAME core (roofline.py api_* functions) as MCP tools over
stdio. No logic lives here - the CLI and this server can never disagree.

Route: if the official `mcp` Python SDK is importable (the project venv
at .venv), it is used via FastMCP. Otherwise a minimal hand-rolled
JSON-RPC 2.0 stdio implementation of the MCP handshake (initialize,
tools/list, tools/call, ping) runs instead, stdlib only. The server
reports which route it took in its serverInfo version string.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roofline  # noqa: E402

CFG = roofline.load_config(roofline.DEFAULT_CONFIG)

TOOLS = [
    {
        "name": "roofline_bytes",
        "description": "Per-token bytes moved (decode, by component) plus "
                       "one prefill chunk, for a configured model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "prompt_len": {"type": "integer", "default": 128},
                "chunk": {"type": "integer", "default": 128},
            },
            "required": ["model"],
        },
    },
    {
        "name": "roofline_implied",
        "description": "Implied GB/s from a measured time: whole-token ms "
                       "and/or one component's ms.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "ms": {"type": "number"},
                "component": {"type": "string"},
                "component_ms": {"type": "number"},
                "device": {"type": "string"},
                "prompt_len": {"type": "integer", "default": 128},
            },
            "required": ["model"],
        },
    },
    {
        "name": "roofline_predict",
        "description": "Bandwidth-bound tok/s ceiling for a model on a "
                       "device, with the gap to the campaign's verified "
                       "number for that pair.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "device": {"type": "string"},
                "prompt_len": {"type": "integer", "default": 128},
            },
            "required": ["model", "device"],
        },
    },
    {
        "name": "roofline_formats",
        "description": "The GGUF quant format table (bytes/weight, "
                       "bits/weight).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "roofline_list",
        "description": "List configured models, devices, and formats.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call_core(name, args):
    """Dispatch to the shared core. Raises ValueError on bad input."""
    args = args or {}
    if name == "roofline_bytes":
        return roofline.api_bytes(CFG, args.get("model"),
                                  args.get("prompt_len", 128),
                                  args.get("chunk", 128))
    if name == "roofline_implied":
        return roofline.api_implied(
            CFG, args.get("model"), ms=args.get("ms"),
            component=args.get("component"),
            component_ms=args.get("component_ms"),
            device=args.get("device"),
            prompt_len=args.get("prompt_len", 128))
    if name == "roofline_predict":
        return roofline.api_predict(CFG, args.get("model"),
                                    args.get("device"),
                                    args.get("prompt_len", 128))
    if name == "roofline_formats":
        return roofline.api_formats(CFG)
    if name == "roofline_list":
        return roofline.api_list(CFG)
    raise ValueError(f"unknown tool '{name}'")


def run_sdk():
    try:  # mcp >= 2.0: FastMCP was renamed MCPServer
        from mcp.server.mcpserver import MCPServer as server_cls
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as server_cls

    mcp = server_cls("underkeel-roofline")

    @mcp.tool(name="roofline_bytes")
    def _bytes(model: str, prompt_len: int = 128, chunk: int = 128) -> dict:
        return call_core("roofline_bytes", {"model": model,
                                            "prompt_len": prompt_len,
                                            "chunk": chunk})

    @mcp.tool(name="roofline_implied")
    def _implied(model: str, ms: float = None, component: str = None,
                 component_ms: float = None, device: str = None,
                 prompt_len: int = 128) -> dict:
        return call_core("roofline_implied",
                         {"model": model, "ms": ms, "component": component,
                          "component_ms": component_ms, "device": device,
                          "prompt_len": prompt_len})

    @mcp.tool(name="roofline_predict")
    def _predict(model: str, device: str, prompt_len: int = 128) -> dict:
        return call_core("roofline_predict", {"model": model,
                                              "device": device,
                                              "prompt_len": prompt_len})

    @mcp.tool(name="roofline_formats")
    def _formats() -> dict:
        return call_core("roofline_formats", {})

    @mcp.tool(name="roofline_list")
    def _list() -> dict:
        return call_core("roofline_list", {})

    mcp.run()


def _send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def run_stdlib():
    """Minimal MCP over stdio: initialize, tools/list, tools/call, ping.

    Handles both newline-delimited JSON and Content-Length framing.
    """
    buf = sys.stdin.buffer
    while True:
        line = buf.readline()
        if not line:
            return
        line = line.strip()
        if not line:
            continue
        headers = {}
        if line.lower().startswith(b"content-length:"):
            headers["content-length"] = int(line.split(b":")[1])
            while True:
                h = buf.readline().strip()
                if not h:
                    break
                if b":" in h:
                    k, v = h.split(b":", 1)
                    headers[k.decode().lower()] = v.strip()
            body = buf.read(int(headers["content-length"]))
            msg = json.loads(body)
        else:
            msg = json.loads(line)
        method = msg.get("method")
        mid = msg.get("id")
        if method == "initialize":
            _send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "underkeel-roofline",
                               "version": "1.0.0 (stdlib route)"}}})
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            _send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": mid,
                   "result": {"tools": TOOLS}})
        elif method == "tools/call":
            params = msg.get("params", {})
            name = params.get("name")
            try:
                result = call_core(name, params.get("arguments"))
                _send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text",
                                 "text": json.dumps(result, indent=1)}],
                    "isError": False}})
            except Exception as e:  # clean tool error, never a traceback
                _send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": f"error: {e}"}],
                    "isError": True}})
        elif mid is not None:
            _send({"jsonrpc": "2.0", "id": mid, "error": {
                "code": -32601, "message": f"method not found: {method}"}})


if __name__ == "__main__":
    try:
        import mcp  # noqa: F401
        route = "sdk"
    except ImportError:
        route = "stdlib"
    print(f"underkeel-roofline MCP server ({route} route)", file=sys.stderr)
    if route == "sdk":
        run_sdk()
    else:
        run_stdlib()
