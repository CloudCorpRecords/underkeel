# MCP client test — underkeel-verdict

Run 2026-12-03 with `mcp_test_client.py` (kept beside this file):
a custom stdio client that spawns the server, performs the MCP
handshake, lists tools, calls every tool once (plus the
anomaly-acknowledgement variant of `verdict_compare`), makes one
deliberate bad call, and compares every MCP result against the CLI
core's `--json` output for identical inputs.

## Route: sdk (verdict .venv) — official `mcp` SDK

```
initialize OK: underkeel-verdict
tools/list OK: ['verdict_compare', 'verdict_anomaly',
                'verdict_formal', 'verdict_validate']
call verdict_compare {NSG2 A/B, metric lower}: OK; agreement: PASS
call verdict_compare {anomaly candidate, acknowledge}: OK; PASS
call verdict_anomaly {Phase 13 bookends}: OK; agreement: PASS
call verdict_formal {119.05/118.72/120.49 vs bar 122.32}: OK; PASS
call verdict_validate {}: OK; agreement: PASS
bad call (metric 'bogus'): clean isError, no traceback: True
  (SDK route surfaces it as "Error executing tool verdict_compare")
route sdk: ALL PASS
```

## Route: stdlib (system python3) — hand-rolled JSON-RPC fallback

```
initialize OK: underkeel-verdict 1.0.0 (stdlib route)
tools/list OK: [same four tools]
call verdict_compare {NSG2 A/B, metric lower}: OK; agreement: PASS
call verdict_compare {anomaly candidate, acknowledge}: OK; PASS
call verdict_anomaly {Phase 13 bookends}: OK; agreement: PASS
call verdict_formal {119.05/118.72/120.49 vs bar 122.32}: OK; PASS
call verdict_validate {}: OK; agreement: PASS
bad call (metric 'bogus'): clean isError, no traceback: True
  ("error: metric must be 'higher' or 'lower'")
route stdlib: ALL PASS
```

Both routes exit 0. CLI and MCP share the one core in
`verdict.py`; the agreement checks are byte-level JSON equality
of the full result objects, so the two front ends cannot drift.
