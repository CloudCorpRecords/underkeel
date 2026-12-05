# MCP client test — underkeel-mixdesign

Run 2026-12-03 with `mcp_test_client.py` (kept beside this file):
a custom stdio client that spawns the server, performs the MCP
handshake, lists tools, calls every tool once, makes one deliberate
bad call, and compares every MCP result against the CLI core's
`--json` output for identical inputs.

## Route: sdk (mixdesign .venv) — official `mcp` SDK

```
initialize OK: underkeel-mixdesign
tools/list OK: ['mixdesign_census', 'mixdesign_design',
                'mixdesign_validate', 'mixdesign_list']
call mixdesign_list {}: OK; CLI-vs-MCP agreement: PASS
call mixdesign_census {'model': 'llama-3.2-3b'}: OK; agreement: PASS
call mixdesign_design {'model': 'llama-3.2-3b', 'device': 'm1pro',
     'cut_pct': 10.0}: OK; agreement: PASS
call mixdesign_design {'model': 'gemma-4-12b', 'device': 'deck',
     'target_gb': 6.46}: OK; agreement: PASS
call mixdesign_validate {}: OK; agreement: PASS
bad call (model 'no-such-model'): clean isError, no traceback: True
route sdk: ALL PASS
```

## Route: stdlib (system python3) — hand-rolled JSON-RPC fallback

```
initialize OK: underkeel-mixdesign 1.0.0 (stdlib route)
tools/list OK: [same four tools]
call mixdesign_list {}: OK; CLI-vs-MCP agreement: PASS
call mixdesign_census {'model': 'llama-3.2-3b'}: OK; agreement: PASS
call mixdesign_design {'model': 'llama-3.2-3b', 'device': 'm1pro',
     'cut_pct': 10.0}: OK; agreement: PASS
call mixdesign_design {'model': 'gemma-4-12b', 'device': 'deck',
     'target_gb': 6.46}: OK; agreement: PASS
call mixdesign_validate {}: OK; agreement: PASS
bad call (model 'no-such-model'): clean isError, no traceback: True
  ("error: unknown model 'no-such-model' (have: gemma-4-12b,
    llama-3.1-8b, llama-3.2-3b, qwen3-8b, qwen3-moe-30b)")
route stdlib: ALL PASS
```

Both routes exit 0. CLI and MCP share the one core in
`mixdesign.py`; the agreement checks are byte-level JSON equality
of the full result objects, so the two front ends cannot drift.

## Re-test after calibration pass 1 (2026-12-03)

sensitivity.json + mixdesign.py changed (MEASURED weights for
lm_head/ffn_down; CALIBRATED efficiency haircut; validate gained
calibration-replay check (c); see ../CALIBRATION.md Entries 1+3).
Both routes re-run: ALL PASS — list, census, both headline designs,
and validate agree byte-level with the CLI; bad call returns a
clean isError on both routes. Agreement stays green.
