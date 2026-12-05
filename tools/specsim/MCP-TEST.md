# MCP client test — underkeel-specsim

Run 2026-12-03 with `mcp_test_client.py` (kept beside this file):
a custom stdio client that spawns the server, performs the MCP
handshake, lists tools, calls every tool once (plus an
alpha-offset/table variant of `specsim_predict`), makes one
deliberate bad call, and compares every MCP result against the CLI
core's `--json` output for identical inputs.

## Route: sdk (specsim .venv) — official `mcp` SDK

```
initialize OK: underkeel-specsim
tools/list OK: ['specsim_predict', 'specsim_breakeven',
                'specsim_profiles', 'specsim_validate']
call specsim_predict {MoE profile, verify fit 3.2 + 5.9/row, k=2,4}:
  OK; agreement: PASS
call specsim_predict {MoE profile, prefill verify table, k=2,
  alpha_offset +0.1}: OK; agreement: PASS
call specsim_breakeven {Llama+3B profile, k=2,8}: OK; agreement: PASS
call specsim_profiles {}: OK; agreement: PASS
call specsim_validate {}: OK; agreement: PASS
bad call (profile 'no-such-profile'): clean isError, no traceback: True
  (SDK route surfaces it as "Error executing tool specsim_predict")
route sdk: ALL PASS
```

## Route: stdlib (system python3) — hand-rolled JSON-RPC fallback

```
initialize OK: underkeel-specsim 1.0.0 (stdlib route)
tools/list OK: [same four tools]
call specsim_predict {MoE profile, verify fit 3.2 + 5.9/row, k=2,4}:
  OK; agreement: PASS
call specsim_predict {MoE profile, prefill verify table, k=2,
  alpha_offset +0.1}: OK; agreement: PASS
call specsim_breakeven {Llama+3B profile, k=2,8}: OK; agreement: PASS
call specsim_profiles {}: OK; agreement: PASS
call specsim_validate {}: OK; agreement: PASS
bad call (profile 'no-such-profile'): clean isError, no traceback: True
  ("error: unknown profile 'no-such-profile'; known: [...]")
route stdlib: ALL PASS
```

Both routes exit 0. CLI and MCP share the one core in
`specsim.py`; the agreement checks are byte-level JSON equality
of the full result objects, so the two front ends cannot drift.
