#!/usr/bin/env python3
"""MCP server wrapper for the Underkeel specsim tool.

Exposes the SAME core (specsim.py api_* functions) as MCP tools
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
import specsim  # noqa: E402

_PROFILE_SCHEMA = {
    "description": "Acceptance profile: a preset name ('moe-qwen3-0.6b', "
                   "'llama8b-llama1b', 'llama8b-llama3b') or an object "
                   "with any of alpha / runs / survival / conditional, "
                   "plus optional draft_ms_per_token, "
                   "baseline_ms_per_token, bar_tok_s.",
}
_VERIFY_SCHEMA = {
    "type": "object",
    "description": "Verify cost: {fixed_ms, marginal_ms} for a linear "
                   "fit verify(k) = fixed + marginal*k, or "
                   "{table_ms: {\"2\": ms, ...}} for an explicit "
                   "ms-per-k table (missing k is an error).",
}

TOOLS = [
    {
        "name": "specsim_predict",
        "description": "Price speculative-decoding rounds per k under "
                       "BOTH acceptance estimators (iid geometric and "
                       "empirical run-distribution, side by side, "
                       "never blended): expected tokens/round, round "
                       "cost (k draft steps + verify(k), bonus token "
                       "included in E), predicted tok/s, speedup vs "
                       "the target baseline, verdict vs the bar, and "
                       "the break-even verify budget per k.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": _PROFILE_SCHEMA,
                "verify": _VERIFY_SCHEMA,
                "ks": {"type": "array", "items": {"type": "integer"},
                       "default": [2, 4, 8]},
                "draft_ms_per_token": {"type": "number"},
                "baseline_ms_per_token": {"type": "number"},
                "bar_tok_s": {"type": "number"},
                "alpha_offset": {"type": "number", "default": 0.0},
            },
            "required": ["profile", "verify"],
        },
    },
    {
        "name": "specsim_breakeven",
        "description": "Break-even verify budget per k per estimator: "
                       "the largest verify(k) in ms that still ties "
                       "the baseline (and the bar variant). Negative "
                       "means the draft steps alone overspend the "
                       "round - no verify cost can save that k.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": _PROFILE_SCHEMA,
                "ks": {"type": "array", "items": {"type": "integer"},
                       "default": [2, 4, 8]},
                "draft_ms_per_token": {"type": "number"},
                "baseline_ms_per_token": {"type": "number"},
                "bar_tok_s": {"type": "number"},
                "alpha_offset": {"type": "number", "default": 0.0},
            },
            "required": ["profile"],
        },
    },
    {
        "name": "specsim_profiles",
        "description": "List the shipped measured acceptance "
                       "profiles (the litmus's three target/draft "
                       "pairs) with their alpha, run counts, draft "
                       "and baseline costs, and sources.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "specsim_validate",
        "description": "Self-validation against the campaign record: "
                       "the litmus's best cell (68.0), its empirical "
                       "table (54.3), its bytes-floor counterfactual "
                       "(151.8), M1's ~95 tok/s reality check, the "
                       "documented estimator relationship, and the "
                       "litmus's break-even budget table.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call_core(name, args):
    """Dispatch to the shared core. Raises ValueError on bad input."""
    args = args or {}
    if name == "specsim_predict":
        return specsim.api_predict(
            verify=args.get("verify"),
            draft_ms_per_token=args.get("draft_ms_per_token"),
            profile=args.get("profile"),
            ks=args.get("ks"),
            baseline_ms_per_token=args.get("baseline_ms_per_token"),
            bar_tok_s=args.get("bar_tok_s"),
            alpha_offset=args.get("alpha_offset", 0.0))
    if name == "specsim_breakeven":
        return specsim.api_breakeven(
            draft_ms_per_token=args.get("draft_ms_per_token"),
            profile=args.get("profile"),
            ks=args.get("ks"),
            baseline_ms_per_token=args.get("baseline_ms_per_token"),
            bar_tok_s=args.get("bar_tok_s"),
            alpha_offset=args.get("alpha_offset", 0.0))
    if name == "specsim_profiles":
        return specsim.api_profiles()
    if name == "specsim_validate":
        return specsim.api_validate()
    raise ValueError(f"unknown tool '{name}'")


def run_sdk():
    try:  # mcp >= 2.0: FastMCP was renamed MCPServer
        from mcp.server.mcpserver import MCPServer as server_cls
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as server_cls

    mcp = server_cls("underkeel-specsim")

    @mcp.tool(name="specsim_predict")
    def _predict(profile=None, verify: dict = None, ks: list = None,
                 draft_ms_per_token: float = None,
                 baseline_ms_per_token: float = None,
                 bar_tok_s: float = None,
                 alpha_offset: float = 0.0) -> dict:
        return call_core("specsim_predict",
                         {"profile": profile, "verify": verify, "ks": ks,
                          "draft_ms_per_token": draft_ms_per_token,
                          "baseline_ms_per_token": baseline_ms_per_token,
                          "bar_tok_s": bar_tok_s,
                          "alpha_offset": alpha_offset})

    @mcp.tool(name="specsim_breakeven")
    def _breakeven(profile=None, ks: list = None,
                   draft_ms_per_token: float = None,
                   baseline_ms_per_token: float = None,
                   bar_tok_s: float = None,
                   alpha_offset: float = 0.0) -> dict:
        return call_core("specsim_breakeven",
                         {"profile": profile, "ks": ks,
                          "draft_ms_per_token": draft_ms_per_token,
                          "baseline_ms_per_token": baseline_ms_per_token,
                          "bar_tok_s": bar_tok_s,
                          "alpha_offset": alpha_offset})

    @mcp.tool(name="specsim_profiles")
    def _profiles() -> dict:
        return call_core("specsim_profiles", {})

    @mcp.tool(name="specsim_validate")
    def _validate() -> dict:
        return call_core("specsim_validate", {})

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
                "serverInfo": {"name": "underkeel-specsim",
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
    print(f"underkeel-specsim MCP server ({route} route)", file=sys.stderr)
    if route == "sdk":
        run_sdk()
    else:
        run_stdlib()
