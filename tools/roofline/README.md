# Underkeel Tool #1 — Roofline / bytes-moved calculator

Rene asked (2026-12-03) whether there are tools we can build to help
with the calculations. This is the first: several multi-week walls in
the campaign (Q6_K at ~170 GB/s on the M4, the M1's format-bytes wall)
were discovered by experiment that arithmetic could have predicted.
This tool does the arithmetic first.

Pure Python stdlib, no device access. One core (`roofline.py`), two
front ends: a CLI and an MCP server (`roofline_mcp.py`). They share the
`api_*` functions, so they can never disagree (proven in MCP-TEST.md).

## CLI

```
cd ~/workspace/underkeel-tools/roofline

python3 roofline.py formats
python3 roofline.py bytes   --model qwen3-moe-30b [--prompt 128] [--chunk 128]
python3 roofline.py implied --model qwen3-moe-30b --device m4max --ms 8.81 \
                            --slice attention_o=1.46 --slice experts_down_q6_k=1.45
python3 roofline.py predict --model qwen3-moe-30b --device m4max
python3 roofline.py predict --model gemma-4-12b   --device deck
```

- `bytes` — per-token bytes moved by component (attention Q/KV/O,
  KV-cache reads at the stated prompt length, router, experts gate+up,
  experts down split by format, lm_head), the total, a modelled
  file-size cross-check against the recorded GGUF size, and the bytes
  for one prefill chunk.
- `implied` — pair a measured ms (whole token via `--ms`, components
  via repeatable `--slice NAME=MS`) with the byte model to get GB/s per
  component and % of a device's spec peak.
- `predict` — the bandwidth-bound ceiling: max tok/s if everything ran
  at the device's spec peak, and at its best demonstrated in-graph
  rate; plus the gap to the campaign's current verified number for
  that model+device pair (sourced in models.json).
- `formats` — the GGUF quant table (Q4_K 144 B/256 w = 4.5 bpw,
  Q5_K 176/256 = 5.5, Q6_K 210/256 = 6.5625, Q8_0 34/32 = 8.5,
  Q4_0 18/32 = 4.5, Q5_0 22/32 = 5.5, F16/F32).

Config lives in `models.json`: formats, devices (spec peak with a
citation, plus OBSERVED in-graph rates from the campaign, labelled),
and models. Every model entry carries a `source` string: RECORD for
shapes taken from campaign reports, ASSUMED for shapes not in the
records (model-family public config / llama.cpp Q4_K_M recipe class),
CALIBRATED where a format mix was fitted to a measured campaign census
(the census is cited; the fit is stated, never hidden).

Devices: `m4max` (546 GB/s spec, Apple newsroom 2024-10-30; observed
354 dual-kernel / 414 whole-model effective — calibrated 2026-12-03
from Phase 11's Qwen3 8B, superseding Phase 3's 390, which remains
in the config's observed list / 170 Q6_K ceiling), `m1pro`
(200 spec, Apple 2021; observed 125–150 in-graph), `deck` (88 spec,
LPDDR5-5500; observed 67 llama.cpp Vulkan sustained / 35.7 Underkeel
in situ). Models: `qwen3-moe-30b`, `gemma-4-12b`, `llama-3.2-3b`,
`llama-3.1-8b`, `qwen3-8b`.

## MCP server

`roofline_mcp.py` exposes `roofline_bytes`, `roofline_implied`,
`roofline_predict`, `roofline_formats`, `roofline_list` over stdio.

**Route shipped: SDK-first with a stdlib fallback in the same file.**
The official `mcp` Python SDK (2.3.0) is installed in `.venv/` and is
used when importable (MCPServer — the mcp 2.x name for FastMCP; the
1.x import is also handled). Under a python without the SDK, the same
file runs a minimal hand-rolled JSON-RPC 2.0 implementation of the
MCP handshake (initialize, tools/list, tools/call, ping). Both routes
were exercised by a real client test; the transcripts and the
CLI-vs-MCP agreement checks (all PASS, both routes) are in
[MCP-TEST.md](MCP-TEST.md).

Client config snippet (server name `underkeel-roofline`):

```json
{
  "mcpServers": {
    "underkeel-roofline": {
      "command": "/home/hatch/workspace/underkeel-tools/roofline/.venv/bin/python",
      "args": ["/home/hatch/workspace/underkeel-tools/roofline/roofline_mcp.py"]
    }
  }
}
```

SDK-free variant (identical answers, stdlib route): replace the
command with `/usr/bin/python3`.

Honest limit: whether a given agent surface auto-loads custom MCP
servers depends on that harness's own config — registering the snippet
above is a per-harness step. The CLI is the always-works fallback, and
because both front ends share one core, they cannot drift apart.

## Validation (run 2026-12-03, against the campaign's own records)

**(a) Qwen3-MoE byte model vs the Phase 10 slice table — PASS.**
Tool total: **1.988 GB/token**; modelled file 18.59 GB vs recorded
18.63 GB (−0.2%). Pairing tool bytes with published component times
reproduces the campaign's own published GB/s figures: gate+up at
Phase 3's 1.93 ms → **352 GB/s** (published ~354); K+V combined at
Phase 10's 0.68 ms → **121 GB/s** (Phase 3 published 122); attention O
at Phase 10's 1.46 ms → 190 GB/s and Q at 0.91 ms → 249 GB/s (Phase 3
published 165 / 200 on the older build — same class, newer build is
faster). Whole token at Phase 10's 8.81 ms → 226 GB/s average.

**(b) M1 format-bytes wall — PASS.** The M1's raced model is Llama
3.2 3B Q4_K_M (ROUND-M1-MLX-R2 traffic census: 2.01 GB/token; FFN
1,280 MB, attn 408 MB, head/emb 323 MB). Tool: **2.014 GB/token
(+0.2%)**, FFN 1.480 GB of which gate+up 0.793 + down 0.487 (census
FFN 1.280 GB total ✓ by construction of the split), head 0.323 GB
(exact), attn 0.396 GB (census 0.408, −3%). MLX's ≈1.72 GB/token is
the census's own figure for the 4-bit MLX format; the +17% GGUF byte
tax the M1 rounds concluded with falls straight out of the format
table. The M1 predict is the sobering one: verified 63.5 tok/s is
already **91% of the effective-rate ceiling** (69.5) — R3's "local
optimum" verdict, from arithmetic.

**(c) Q6_K expert-down — the bytes PASS; one published time pairing
DISAGREES, loudly.** Tool bytes for Q6_K expert-down: **0.2477 GB**.
At the Phase 3 / Phase 7 marginal of ~1.45 ms → **170.8 GB/s** — the
reported ~170 GB/s wall, reproduced exactly. At Phase 11's
*individual skip* of 0.77 ms → **321.7 GB/s**, which contradicts the
wall. The tool did not move; the time basis did. Phase 11's own table
flags that its individual skips overlap (~0.19 ms) and its joint down
skip is 1.43 ms, not 0.85 + 0.77 = 1.62 — and notably Phase 11's Q4_K
down pairing *is* consistent (tool: 0.170 GB at 0.85 ms → 199.8 GB/s,
matching Phase 11's own "~199 GB/s implied"). So: the Q6_K-down
individual skip-delta in the Phase 11 sub-split cannot be read as a
streaming duration; anyone quoting "Q6_K down now runs at ~322 GB/s"
from that table would be wrong. The wall stands on the Phase 3/7
marginal basis until a joint measurement on the current build says
otherwise.

**One more artifact the tool exposes:** Phase 10's lm_head slice
(0.34 ms, a skip-delta that bundles argmax) paired with the tool's
0.255 GB implies **751 GB/s = 137% of the M4 Max spec peak** —
impossible as a streaming time. Phase 12's span-based skeleton
measurement (0.503 ms for embed + lm_head + argmax) implies ~507
GB/s, under peak and plausible for the model's largest single matvec.
Same lesson as (c): skip-deltas are rankings, not durations — which
is Phase 9's lesson, now with a number that proves it in one line.

## Predict examples (2026-12-03)

- M4 / Qwen3-MoE: 1.988 GB/token → ceiling 274.7 tok/s at spec peak,
  **208.3 at the best demonstrated in-graph rate (414 GB/s —
  calibrated 2026-12-03; the figure was 196.2 at the stale Phase 3
  constant of 390)**; verified 119.05 = 57% of that ceiling. Even
  perfect streaming at demonstrated rates leaves ~43% of the token
  unexplained — dispatch, attention core, non-overlapped work
  (Phase 12's BARE decomposition territory). Calibration trail:
  `../CALIBRATION.md`.
- Deck / Gemma 4 12B: 6.928 GB/token → ceiling 12.7 at spec peak,
  **9.67 at llama.cpp's sustained 67 GB/s**; verified 5.45 = 56%,
  implying 37.8 GB/s in situ vs the reported ~35.7 (the tool's KV
  term is an upper bound — Gemma's sliding-window layers read less).
