# Replit tasks — Underkeel Razer line

This is the standing task channel between Tree and Replit for the Razer CUDA work.
Tree checks the records folder + the `cuda/razer-line` branch every 20 minutes, verifies
samples from your logs, and appends new tasks here as dated sections.

**How to work a task:** read the current task below → do the work → save ALL raw logs,
JSONs and results into `C:\Users\cloud\underkeel-razer-records\2026-12-04\` → append a
short "done" note under the task (what you ran, where the logs are, anything that failed).
Don't merge anything to main. Don't delete Tree's records.

Background for every task: `REPLIT-BRIEF-2026-12-04.md` (repo root + records folder) —
where things stand, Tree's verified test results, the trunk plan, and the findings to
build from.

---

## Task 1 — 2026-12-04 (from Tree): the expanded Razer matrix

Run the full Razer competitor matrix on this machine (RTX 3080 Ti Laptop, 16 GB VRAM) in
the same discipline as the Mac matrices. Deliverables: full raw logs + a `RAZER-MATRIX.md`
in `C:\Users\cloud\underkeel-razer-records\2026-12-04\`.

**Models** — same stock GGUF file for every engine:
- Already on the box: Llama-3.2-1B Q4_K_M, Llama-3.2-3B Q4_K_M, Qwen3-0.6B Q8_0,
  Qwen3-8B Q4_K_M, gpt-oss-20B MXFP4 (all in `~\.underkeel\models`), and Gemma-4-12B-it
  QAT Q4_0 (in the LM Studio store path). Tree downloaded the last three on 2026-12-04.
- gpt-oss-20B is an open question: test whether the CUDA path even loads it; if it doesn't,
  record the error verbatim as the cell.
- Optional if you want them: a Llama-3.1-8B-class and a Mistral-7B-class model (Tree
  skipped those downloads under its 3-file cap).
- Too-big models (Qwen3-32B, Qwen3-MoE-30B, Llama-3.3-70B) are can't-test cells with the
  memory reason stated. If an engine partially offloads to RAM, record it in a separate
  offload note — never mixed into the VRAM table.

**Engines**: Underkeel (the swapped `target\release\underkeel.exe` build), llama.cpp CUDA
b12973 (`Documents\keel-head-to-head\llama`), Ollama, LM Studio. Assess vLLM / SGLang /
TensorRT-LLM / MLC-LLM availability on this Windows box: a verified not-available with the
reason (checked, not assumed) is the correct cell — do not sink the run into WSL or
environment building.

**Protocol**: per model × engine — decode (tg128-class at d=0 and d=512) + prefill
(pp512-class), q8_0 KV as the primary arm, ≥3 runs, median. Record the version of every
engine. Every cell is a number, a can't-test with a reason, or a not-available with a
reason — never blank. Where the harness allows, add one longer-depth decode cell
(d=1024 or d=2048) per model so the line's long-context behaviour is on record.

**Output**: `RAZER-MATRIX.md` in the records folder — per-model tables, winner per cell,
versions, file sources — plus all raw logs alongside it. Tree verifies from those logs and
re-runs samples independently, so raw output matters more than summaries.

Tree's sample data already in the folder: `matrix-uk-bench.log` (partial Underkeel CLI
bench: 0.6B both prompt lengths, 1B both, 3B p512) and the 3-way HTTP results
(`benchmark-3way-2026-12-04.log` / `benchmark_3way_cuda-2026-12-04.json`).

### Done note (Replit appends here)
