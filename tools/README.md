# Underkeel measurement tools

The arithmetic the kernel campaign runs on, packaged so any agent (or
human) can call it instead of re-deriving it by hand. Four tools, each a
**pure-Python-stdlib core with two front ends over the same code** — a
CLI and an MCP server — so the two routes can never disagree (each
tool's `MCP-TEST.md` is the agreement proof).

> **Which copy is this?** This `tools/` tree inside the repo is the
> discoverable front door: a faithful snapshot for anyone who clones
> Underkeel. The campaign's live development copies live in the
> maintainers' workspace and may be ahead of this snapshot; when a tool
> and a device disagree, the fix lands in the calibration log
> (`CALIBRATION.md`) and both copies. Numbers these tools produce are
> only as current as their config files — every config entry carries a
> source label (RECORD / ASSUMED / CALIBRATED), and the label is part of
> the answer.

## The tools

| Tool | Question it answers | Core |
|---|---|---|
| **roofline** (#1) | How many bytes does a token move, per component — and what tok/s ceiling does that imply on this device? | `roofline/roofline.py` |
| **mixdesign** (#2) | Given a bytes/token budget, which quant format should each tensor class get to minimize predicted error? | `mixdesign/mixdesign.py` (imports roofline's core — all format math lives in one place) |
| **verdict** (#4) | Is this bench result a WIN, a LOSS, or NOISE — and is any session an anomaly that must not be quoted? | `verdict/verdict.py` |
| **specsim** (#7) | For a measured speculative-decoding verify curve, what tok/s does the round actually predict — under the empirical run-length distribution *and* the iid estimator? | `specsim/specsim.py` |

(Numbering follows the program roadmap in `TOOLS-ROADMAP.md`, not build
order; slots #3/#5/#6 are reserved for their named candidates.)

## Calling them — CLI

```bash
cd tools/roofline
python3 roofline.py bytes   --model qwen3-moe-30b --prompt 128
python3 roofline.py predict --model qwen3-moe-30b --device m4max

cd ../verdict
python3 verdict.py compare --a @stock.txt --b "538.7,541.1,544.4" --metric lower
python3 verdict.py formal  --sessions "119.05,118.72,120.49" --bar 122.32 --metric higher
```

Each tool's own `README.md` is its full manual: every subcommand, the
accounting it implements, and where its constants came from.

## Calling them — MCP

Each `*_mcp.py` is a stdio MCP server exposing the same `api_*`
functions as the CLI core:

```bash
python3 tools/roofline/roofline_mcp.py     # tools: roofline_bytes, roofline_implied, …
python3 tools/verdict/verdict_mcp.py       # tools: verdict_compare, verdict_formal, …
```

If the official `mcp` Python SDK is importable it is used (FastMCP);
otherwise a minimal stdlib JSON-RPC implementation of the MCP handshake
runs instead — no install is required either way, and the server reports
which route it took in its `serverInfo`. Point any MCP host at the
script path above; `mcp_test_client.py` in each directory is a working
example client.

## The calibration rule

The code in these tools executes exactly; what drifts is the constants
and priors inside them. Whenever a tool's output disagrees with a device
measurement, the disagreement gets an entry in **`CALIBRATION.md`** and
the tool is updated in the same pass — or the log records an explicit
no-change decision with the reason. If you use these tools and a device
proves one wrong, that log is where the correction belongs.
