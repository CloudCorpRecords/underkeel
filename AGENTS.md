# AGENTS.md — working on Underkeel

Guidance for AI agents (and humans) working in this repository. Read this before
building, benchmarking, or reporting numbers.

## What this is

Underkeel is a single-binary local LLM inference engine in Rust (~2 MB, zero
runtime dependencies). It runs stock GGUF files — never modified model files —
on three backends:

- **Metal** (macOS / Apple Silicon) — `src/core.rs`, the primary line.
- **CUDA** (Windows / NVIDIA) — `src/core_cuda.rs` + `src/cuda_ptx*.rs`,
  cfg-gated: the Mac build never compiles them, and vice versa. The NVIDIA
  driver is loaded dynamically (`nvcuda.dll`); PTX is generated as text at
  runtime. Zero new crate dependencies is a hard property of this line.
- **Vulkan/WGSL** (Steam Deck) — a device line that is **paused**; its backend
  (`src/gpu.rs` on the Deck) is not committed to any branch yet.

**Keel** (`src/keel.rs`) is the internal kernel layer: a compiler that emits
shape/quant-specialized Metal for the matvec/MLP family, with a CPU reference
interpreter used as its correctness gate. Keel is **not** a consumable library
today — there is no crate, no versioned API. An extraction (workspace split,
then a runtime carve-out) is decided and unbuilt; do not describe Keel as
dependable-on, and do not design callers against it as if it were.

## Build / run / serve

```bash
cargo build --release                 # macOS: works on main. Windows: build the
                                      # cuda/razer-line branch. Linux: main does
                                      # not build yet (fix verified on mainline).
cargo test --release                  # macOS class: 42 passed / 0 failed / 1 ignored
                                      # Windows class: 46/0/2 (CUDA module tests incl.)
./target/release/underkeel --help     # full CLI surface: run | serve | pull |
                                      # import | list | bench | eval | tokenize | ui
./target/release/underkeel serve --port 11435 --model phi4:mini
```

Server surfaces on one port (see `src/server.rs`): OpenAI (`/v1/models`,
`/v1/chat/completions` — SSE streaming, `tool_calls`; `/v1/completions`),
Ollama-shaped (`/api/tags`, `/api/chat`, `/api/generate`), native
(`/api/status`, `/api/models`, `/api/catalog`, `/api/pull`, `/api/logs`).
`/api/status` returns JSON including `"engine": "underkeel"` — consumers (e.g.
Xod) identify the engine by that field, not by port. The chat request's
`model` field loads/switches the resident model; one model is resident at a
time. There is **no embeddings endpoint**.

## Verifying claims — the anchors

Reference model: Qwen3-30B-A3B GGUF on an M4 Max.

- Greedy md5: `run "The capital of France is" --max-tokens 256 --temp 0
  --kv f32`, stdout hashed = `c9d121b25bf79b07ff0bcce9cdd95b1f`.
- `underkeel eval kl` reference PPL = exactly **10.6856**.
- Qwen3-8B anchors (for 16 GB machines): md5 `77ad742072eb42d2aa2cbd8fb9e2b573`,
  eval-kl reference PPL 10.4912.

If your change moves an anchor, it is a numeric change and goes through the
gate below — it is never "close enough."

## The honesty rules (binding for any number you report)

1. **Same stock file, same machine, head-to-head.** A race is engine vs engine
   on the identical GGUF a user would download. Never benchmark a modified or
   re-quantized model file.
2. **Medians of ≥3 independent sessions per side.** A record counts only if
   our median beats their median. A single fast bench print is an *anomaly*,
   not a result.
3. **Speed numbers count only on AC power in a clean window** (no sibling
   benchmark/build processes); state the window conditions with the number.
4. **Report losses at the same size as wins.** If a cell can't be tested
   (VRAM, platform, gated model), write "can't-test" with the reason — never
   leave it blank and never quietly drop it.
5. **Numeric changes are gated.** A kernel/config change that alters outputs
   ships as default only after (a) the full KL gate — 2,688 positions,
   ≥99.9% argmax agreement, mean KL ≤ 1e-4 — and (b) formal medians beating
   the standing bar. Every promotion keeps a verified environment opt-out
   back to the previous (or bit-exact) behavior.
6. **Geometry constants never transfer across devices.** Methods travel;
   tuned constants are re-derived per device, with a calibration log entry
   whenever a tool and a device disagree.

## Branch model

- `main` — the trunk. Device lines live on branches and **rebase onto main**
  before merging; never merge device-to-device.
- `consolidation/m4-mainline` — the Mac engineering line between pushes to
  main. It can be ahead of main by several verified phases; check both refs
  before stating what "current" is.
- `cuda/razer-line` — the Windows/CUDA line (rebased onto main, plus the
  CUDA-only work: cross-platform compile fix, gpt-oss/MXFP4 port).
- `phaseNN-*` — single-experiment branches; a phase's keeper lands on the
  mainline only after its gate + formals, in that order.
- Research lines (e.g. the gpt-oss submission-structure branch
  `phase29-gptoss-b4`, the Deck line) stay unmerged until their own
  convergence step. Presence on a branch is not "shipped."

**Platform rule:** a textually clean merge proves nothing about another
platform's build. Every platform re-proves compile + full tests on the merged
tree before its branch moves — cfg gates are part of a file's interface.

## Consumers

- **Xod** (the agent desktop app) consumes this engine over the OpenAI
  surface at `http://127.0.0.1:11435/v1`. Its named-provider build lives in
  the Xod repo (`feat/underkeel-provider`); the engine-side contract is just
  the server above. Engine work must not grow product features — features
  live in Xod; the engine stays a lean inference core.
- **Managed-service form:** one named supervisor per machine owns the serve
  port (LaunchAgent `com.underkeel.server` on macOS; a named scheduled task
  on Windows; a systemd unit on Linux). Idempotent installers for all three
  live in `service/` (see `service/README.md`). Consumers probe and adopt a
  running server; they never bind a second instance.

## Measurement tools

`tools/` carries the campaign's measuring instruments — roofline (bytes
moved + bandwidth ceilings), mixdesign (quantization-mix designer),
verdict (bench WIN/LOSS/NOISE statistics), specsim (speculative-decoding
round simulator) — each a pure-stdlib core with a CLI and an MCP server
over the same code. Use them instead of re-deriving arithmetic by hand,
and follow the calibration rule (AGENTS.md honesty rule 6): every
tool-vs-device disagreement gets an entry in `tools/CALIBRATION.md` and a
tool update in the same pass. The repo copy is a discoverability
snapshot; the maintainers' workspace copies are the live development set.
