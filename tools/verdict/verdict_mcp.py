#!/usr/bin/env python3
"""MCP server wrapper for the Underkeel bench-verdict tool.

Exposes the SAME core (verdict.py api_* functions) as MCP tools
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
import verdict  # noqa: E402

TOOLS = [
    {
        "name": "verdict_compare",
        "description": "Interleaved A/B verdict on two run series. "
                       "metric 'higher' (tok/s) or 'lower' (ms). "
                       "Returns per-side median/mean/min/max, the "
                       "pair-win record, the median paired delta vs "
                       "its noise band (MAD of pair deltas), and a "
                       "verdict from WIN / LOSS / NOISE / "
                       "INSUFFICIENT. Anomalies on the winning side "
                       "block a clean verdict unless "
                       "acknowledge_anomalies is set, in which case "
                       "the verdict is stamped ANOMALY-PRESENT.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "array", "items": {"type": "number"}},
                "b": {"type": "array", "items": {"type": "number"}},
                "metric": {"type": "string", "default": "higher"},
                "acknowledge_anomalies": {"type": "boolean",
                                           "default": False},
            },
            "required": ["a", "b"],
        },
    },
    {
        "name": "verdict_anomaly",
        "description": "Scan one run series for anomalies: robust "
                       "z-score via median/MAD (flag above 3.5) and "
                       "a warmup-drift warning. Anomalies are "
                       "reported, never dropped.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "series": {"type": "array",
                           "items": {"type": "number"}},
                "metric": {"type": "string", "default": "higher"},
            },
            "required": ["series"],
        },
    },
    {
        "name": "verdict_formal",
        "description": "The campaign record protocol: RECORD only "
                       "if the median of >=3 session medians beats "
                       "the bar (a value, or the median of "
                       "vs_sessions) and no session is anomalous; "
                       "else NO-RECORD with the reason.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sessions": {"type": "array",
                             "items": {"type": "number"}},
                "metric": {"type": "string", "default": "higher"},
                "bar": {"type": "number"},
                "vs_sessions": {"type": "array",
                                "items": {"type": "number"}},
            },
            "required": ["sessions"],
        },
    },
    {
        "name": "verdict_validate",
        "description": "Self-validation against the campaign's own "
                       "record: the Phase 13 anomaly, two recorded "
                       "NOISE cases, the Phase 12 NSG2 WIN, and the "
                       "current formal NO-RECORD state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call_core(name, args):
    """Dispatch to the shared core. Raises ValueError on bad input."""
    args = args or {}
    if name == "verdict_compare":
        return verdict.api_compare(
            args.get("a"), args.get("b"),
            args.get("metric", "higher"),
            args.get("acknowledge_anomalies", False))
    if name == "verdict_anomaly":
        return verdict.api_anomaly(args.get("series"),
                                   args.get("metric", "higher"))
    if name == "verdict_formal":
        return verdict.api_formal(
            args.get("sessions"), args.get("metric", "higher"),
            bar=args.get("bar"), vs_sessions=args.get("vs_sessions"))
    if name == "verdict_validate":
        return verdict.api_validate()
    raise ValueError(f"unknown tool '{name}'")


def run_sdk():
    try:  # mcp >= 2.0: FastMCP was renamed MCPServer
        from mcp.server.mcpserver import MCPServer as server_cls
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as server_cls

    mcp = server_cls("underkeel-verdict")

    @mcp.tool(name="verdict_compare")
    def _compare(a: list, b: list, metric: str = "higher",
                 acknowledge_anomalies: bool = False) -> dict:
        return call_core("verdict_compare",
                         {"a": a, "b": b, "metric": metric,
                          "acknowledge_anomalies": acknowledge_anomalies})

    @mcp.tool(name="verdict_anomaly")
    def _anomaly(series: list, metric: str = "higher") -> dict:
        return call_core("verdict_anomaly",
                         {"series": series, "metric": metric})

    @mcp.tool(name="verdict_formal")
    def _formal(sessions: list, metric: str = "higher",
                bar: float = None, vs_sessions: list = None) -> dict:
        return call_core("verdict_formal",
                         {"sessions": sessions, "metric": metric,
                          "bar": bar, "vs_sessions": vs_sessions})

    @mcp.tool(name="verdict_validate")
    def _validate() -> dict:
        return call_core("verdict_validate", {})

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
                "serverInfo": {"name": "underkeel-verdict",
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
    print(f"underkeel-verdict MCP server ({route} route)", file=sys.stderr)
    if route == "sdk":
        run_sdk()
    else:
        run_stdlib()
