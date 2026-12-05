#!/usr/bin/env python3
"""MCP server wrapper for the Underkeel quantization-mix designer.

Exposes the SAME core (mixdesign.py api_* functions) as MCP tools
over stdio. No logic lives here - the CLI and this server can never
disagree (proven in MCP-TEST.md).

Route: if the official `mcp` Python SDK is importable (the project
venv at .venv), it is used via FastMCP/MCPServer. Otherwise a minimal
hand-rolled JSON-RPC 2.0 stdio implementation of the MCP handshake
(initialize, tools/list, tools/call, ping) runs instead, stdlib only.
The server reports which route it took in its serverInfo version
string.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mixdesign  # noqa: E402
import roofline  # noqa: E402  (Tool #1 core, via mixdesign's path setup)

CFG = roofline.load_config(roofline.DEFAULT_CONFIG)
SENS = mixdesign.load_sensitivity(mixdesign.DEFAULT_SENS)

TOOLS = [
    {
        "name": "mixdesign_census",
        "description": "Per-tensor-class census of a configured model: "
                       "weights read per token, stock format, stock "
                       "GB/token per class, and the PRIOR sensitivity "
                       "weight of each class.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "prompt_len": {"type": "integer", "default": 128},
            },
            "required": ["model"],
        },
    },
    {
        "name": "mixdesign_design",
        "description": "Design a per-class quantization mix minimizing "
                       "PREDICTED (prior-based) error-cost subject to a "
                       "bytes/token budget. Give exactly one of "
                       "target_gb, cut_pct, target_toks (+device). "
                       "Returns the assignment, PREDICTED bytes/token "
                       "and tok/s, feasibility within the engine's "
                       "format ladder, and the verification protocol. "
                       "A design is a plan, not a result.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "device": {"type": "string"},
                "target_gb": {"type": "number"},
                "cut_pct": {"type": "number"},
                "target_toks": {"type": "number"},
                "prompt_len": {"type": "integer", "default": 128},
            },
            "required": ["model"],
        },
    },
    {
        "name": "mixdesign_validate",
        "description": "Self-validation: stock census vs Tool #1 "
                       "roofline totals for every model, plus solver "
                       "monotonicity sweeps.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "mixdesign_list",
        "description": "List configured models/devices, the engine's "
                       "implemented format ladder, and the formats "
                       "excluded for having no kernel.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call_core(name, args):
    """Dispatch to the shared core. Raises ValueError on bad input."""
    args = args or {}
    if name == "mixdesign_census":
        return mixdesign.api_census(CFG, SENS, args.get("model"),
                                    args.get("prompt_len", 128))
    if name == "mixdesign_design":
        return mixdesign.api_design(
            CFG, SENS, args.get("model"), device=args.get("device"),
            target_gb=args.get("target_gb"), cut_pct=args.get("cut_pct"),
            target_toks=args.get("target_toks"),
            prompt_len=args.get("prompt_len", 128))
    if name == "mixdesign_validate":
        return mixdesign.api_validate(CFG, SENS)
    if name == "mixdesign_list":
        return mixdesign.api_list(CFG, SENS)
    raise ValueError(f"unknown tool '{name}'")


def run_sdk():
    try:  # mcp >= 2.0: FastMCP was renamed MCPServer
        from mcp.server.mcpserver import MCPServer as server_cls
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as server_cls

    mcp = server_cls("underkeel-mixdesign")

    @mcp.tool(name="mixdesign_census")
    def _census(model: str, prompt_len: int = 128) -> dict:
        return call_core("mixdesign_census",
                         {"model": model, "prompt_len": prompt_len})

    @mcp.tool(name="mixdesign_design")
    def _design(model: str, device: str = None, target_gb: float = None,
                cut_pct: float = None, target_toks: float = None,
                prompt_len: int = 128) -> dict:
        return call_core("mixdesign_design",
                         {"model": model, "device": device,
                          "target_gb": target_gb, "cut_pct": cut_pct,
                          "target_toks": target_toks,
                          "prompt_len": prompt_len})

    @mcp.tool(name="mixdesign_validate")
    def _validate() -> dict:
        return call_core("mixdesign_validate", {})

    @mcp.tool(name="mixdesign_list")
    def _list() -> dict:
        return call_core("mixdesign_list", {})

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
                "serverInfo": {"name": "underkeel-mixdesign",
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
    print(f"underkeel-mixdesign MCP server ({route} route)", file=sys.stderr)
    if route == "sdk":
        run_sdk()
    else:
        run_stdlib()
