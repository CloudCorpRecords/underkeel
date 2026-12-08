# Underkeel

**A single-binary local LLM inference engine — one ~3 MB native executable that runs
stock GGUF models on Apple Silicon (Metal), NVIDIA (CUDA), and Vulkan (Steam Deck) —
with an OpenAI + Ollama compatible server built in.**

Underkeel is powered by **Keel**, its internal kernel layer: a Rust-embedded kernel
compiler that specializes quantized matvec/GEMM schedules per shape and quant format.
No Python, no C++ runtime, no Electron. The same stock GGUF file runs on every engine
build; nothing about the model file is ever modified for a benchmark.

> **Status (2026-12-08): active development.** The tagged release **v0.4.2** carries
> verified binaries for macOS (arm64), Windows (CUDA x64), and Linux (x64), each
> proven by fresh download and checksum. `main` is the one converged tree: the Metal
> line, the cross-platform fixes, and the gpt-oss fast path as the default. The
> Windows/CUDA line was merged into `main` on 2026-12-05 (the `cuda/razer-line`
> rebase fold-in); there is no separate CUDA branch anymore. The Steam Deck
> Vulkan path is committed on the `linux/deck-vulkan-a1` branch and is the live
> build on our Deck (see Platforms). Everything below is dated and per-device;
> where a number is verified on a branch that has not merged yet, it says so.

---

## The honest scoreboard

Method, always: same machine, same stock GGUF file, head-to-head against the
competitor's own binary, **median of at least 3 independent bench sessions per side**
(a record counts only if our median beats theirs). We publish losses at the same
size as wins — a number we can't reproduce doesn't ship.

### Apple M4 Max (48 GB) — Qwen3-MoE 30B decode, tokens/s

| Engine | Decode (prompt 128) |
|---|---|
| **Underkeel** | **124.83** |
| llama.cpp | 124.54 |
| MLX | 122.32 |

The top measured MoE decode number on this machine is ours — by +0.29 over
llama.cpp (a cleared bar, not a rout). Verified 2026-12-04 (Phase 34 formal, n=5);
this build is on `main`. The shipped v0.4.2 build re-measured at 127.69 tok/s
on 2026-12-08.

### Prefill (prompt processing), same model + machine, tokens/s

| Prompt | Underkeel (`main`) | llama.cpp |
|---|---|---|
| 512 | 788.7 | 1,658 |
| 1,024 | 800.9 | 1,401 |
| 2,048 | 780.4 | 1,361 |

**llama.cpp still leads prefill ~1.7–2.1×.** A day of work (2026-12-04, Phases
36–40: batched GEMM, grouped expert GEMM, FA2 attention routing, hybrid expert
split, grouped-body early exit) took us from 275 to ~800; the gap is named,
priced, and being worked.

### Where we lose (same record, same day)

- **Long-context decode belongs to llama.cpp.** At prompt 2048 (MoE 30B, M4):
  llama.cpp 121.26 vs Underkeel 90.15 tok/s (our flash-attention config: 104.69;
  MLX: 110.94). llama.cpp's decode curve is nearly flat with length; ours decays.
- **MLX leads on dense models on both Macs.** Qwen3-8B decode (M4): MLX 98.19 vs
  Underkeel 86.33. On Qwen3-32B (M4) we are last of five engines (22.00).
- **On the M1 Pro we beat every GGUF engine on every model tested** (Llama-3.2-3B:
  63.5 vs llama.cpp 48.56; Qwen3-8B: 27.56 vs 21.65) — **and MLX beats us on both
  models it can run** (74.6 and 32.5 respectively).

### NVIDIA — Razer Blade, RTX 3080 Ti Laptop (16 GB), branch `cuda/razer-line`

- Head-to-head vs llama.cpp CUDA (build b12973), Llama-3.2-1B / 3B and Qwen3-0.6B,
  q8_0 + f16, prefill + decode, depths 0/512: **Underkeel ahead in all 18 cells**
  (e.g. 3B decode 180.65 vs 151.18; 1B decode 430.40 vs 346.77). Independently
  cross-checked against the raw logs.
- Wider matrix: **14 of 16** standard-architecture cells won. The big loss:
  **Gemma-4-12B** (its 256/512 head dimensions fall off our fast attention paths —
  the named next CUDA target). Qwen3-32B / MoE-30B / 70B don't fit 16 GB VRAM:
  can't-test, stated rather than hidden.

### gpt-oss-20B (MXFP4) — per platform, honestly

| Platform | State |
|---|---|
| M4 Max (Metal, `main`) | Runs at **130.43 tok/s** vs llama.cpp 132.05. The optimized single-buffer path is the DEFAULT on `main` (promoted 2026-12-04 after every historical gate reproduced on the merged tree). |
| Razer (CUDA, `cuda/razer-line`) | Runs at **53.08 tok/s** (grouped experts, LUT decode, GPU routing, GPU argmax — all default). llama.cpp CUDA measures **124.32** on the same file and card: a 2.34× loss, published as measured; the structural program against it is chartered. |
| M1 Pro (Metal, `main`) | **Refuses cleanly at load** — the model's 12.10 GB weight arena exceeds the M1 Pro's 9.53 GB per-buffer Metal limit; the loader names both numbers and exits (fixed 2026-12-04; it previously panicked with a misleading message). gpt-oss's homes are the M4 and the Razer. |

### Memory — the KV-cache claim, corrected

An earlier version of this README claimed "3.6× less memory" without a scope.
Measured properly (MoE 30B, M4): our `q8_0` KV cache uses **3.57× less RAM than
our own `f32` KV** — that is the claim's only valid scope. Against MLX: 1.88× less
than MLX's default fp16 KV, parity with MLX's own 8-bit KV, and MLX is *smaller*
at 4-bit. The quality price of `q8_0` KV is measured too: mean D_KL 0.0031,
perplexity 10.6856 → 11.1646.

---

## Platforms

| Platform | Backend | Tree | State |
|---|---|---|---|
| macOS, Apple Silicon | Metal | `main` | Primary line. Tests: 42 passed / 0 failed / 1 ignored. |
| Windows, NVIDIA | CUDA | `main` (CUDA line merged 2026-12-05) | Merged onto current `main` + gpt-oss port. Tests: 47/0/2 (the delta is the CUDA module’s own tests), CUDA subset 6/0/1. |
| Linux / Steam Deck | Vulkan (WGSL) | `linux/deck-vulkan-a1` | Live on our Deck: the megakernel path is the serving build for gemma4:12b, measured 2026-12-08 at 5.20 tok/s on short generations and 4.72 tok/s on long ones. Not yet merged to `main`. |
| Keel as a library | — | — | **Not yet a product.** Keel is Underkeel's internal kernel layer today; extracting it as a consumable crate is decided (workspace split first, runtime extraction second) and unbuilt. |

Model families: `qwen3` (incl. MoE), `qwen2`/`qwen2.5`, `llama` 3.x, `phi3`/`phi4`,
`gemma2`/`gemma3`/`gemma4`, `mistral`, `deepseek-r1-distill`, `gpt-oss` (MXFP4 —
see the per-platform table above). Quant formats: Q4_0, Q4_K, Q5_K, Q6_K, Q8_0,
F16, BF16, F32, MXFP4 (experts).

Binary size, measured (v0.4.2 release assets): macOS 3,415,248 bytes;
Windows CUDA 2,873,344 bytes; Linux 3,100,112 bytes. The CUDA driver is loaded
dynamically; PTX is generated as text at runtime.

---

## Install

### One line (recommended) — the verified v0.4.2 binary, no build

macOS (Apple Silicon) or Linux (x64):

```bash
curl -fsSL https://raw.githubusercontent.com/CloudCorpRecords/underkeel/main/install.sh | sh
```

Windows (x64, NVIDIA GPU):

```powershell
irm https://raw.githubusercontent.com/CloudCorpRecords/underkeel/main/install.ps1 | iex
```

The script detects your OS/arch, downloads the matching binary from the
[v0.4.2 release](https://github.com/CloudCorpRecords/underkeel/releases/tag/v0.4.2),
verifies it against the release `SHA256SUMS`, and **fails closed** on any
missing asset or checksum mismatch — nothing is installed unverified.
macOS/Linux install to `~/.local/bin`; Windows installs to
`%LOCALAPPDATA%\Underkeel\bin` and adds it to your user PATH. Then:

```bash
underkeel list
underkeel pull phi4:mini
underkeel run phi4:mini "The capital of France is"
```

v0.4.2 ships binaries for macOS arm64, Windows x64 (CUDA), and Linux x64.
Other platforms/architectures: build from source (Developers section below).

### Other routes

- **GitHub release v0.4.2** — the same binaries, downloadable by hand from
  the releases page; verify against `SHA256SUMS` yourself. The notes carry
  the honest scoreboard for the shipped tree.
- **npm (`@reneturcios/underkeel`, v0.2.0)** — published, macOS-arm64 only, and
  it ships the **v0.2.0 engine**: no gpt-oss, none of the December speed work.
  Fine for a first look at the Studio UI; not the current engine. (The current
  engine, v0.4.2, is distributed via the GitHub release above.)

For running the server under a supervisor once installed, the managed-service
installers in `service/` are the proven route (see below).

## Developers: build from source

(macOS quickstart — every step below was executed against this tree.
Windows: the same from `main`, with a CUDA toolkit + MSVC toolchain.
Linux: `main` builds, verified 2026-12-04.)

```bash
git clone https://github.com/CloudCorpRecords/underkeel.git
cd underkeel
cargo build --release            # produces ./target/release/underkeel (~2.1 MB)

./target/release/underkeel pull phi4:mini        # download a model (GGUF, from HF)
./target/release/underkeel list                  # see every local model, incl. LM Studio / Ollama stores
./target/release/underkeel run phi4:mini "The capital of France is"
# → "The capital of France is Paris."

./target/release/underkeel serve --port 11435 --model phi4:mini
curl http://127.0.0.1:11435/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "phi4:mini",
  "messages": [{"role": "user", "content": "Explain in about 100 words why the sky is blue."}],
  "max_tokens": 128, "temperature": 0 }'
# → OpenAI-shaped response; phi4:mini generation measured at 25.3 tok/s on the M1 Pro above (2026-12-07, shipped v0.4.2 build)
```

The server speaks three surfaces on one port: OpenAI (`/v1/models`,
`/v1/chat/completions` with SSE streaming and `tool_calls`, `/v1/completions`),
Ollama-shaped (`/api/tags`, `/api/chat`, `/api/generate`), and a native Studio/API
surface (`/api/status`, `/api/models`, `/api/catalog`, `/api/pull`, `/api/logs`, …).
The request's `model` field loads/switches the resident model on demand.
`underkeel ui` opens the bundled Desktop Studio; `./desktop/build_app.sh` builds
the native macOS app.

### Running the server as a managed service

A server you start in a terminal dies with the terminal. Give it a
supervisor instead — installers for all three platforms live in
[`service/`](service/README.md) and are idempotent (run one twice, nothing
changes the second time):

```bash
service/macos/install.sh        # macOS: LaunchAgent com.underkeel.server
# Windows: service\windows\install.ps1   (scheduled task TreeUnderkeelServer)
# Linux:   service/linux/install.sh      (systemd unit underkeel-server)
```

The macOS form is the pattern we run in production on our own Mac: one
named LaunchAgent (`com.underkeel.server`, `RunAtLoad` + `KeepAlive`)
running `underkeel serve --port 11435 --model phi4:mini`, logs under
`~/Library/Logs/Underkeel/`, controlled by `~/.underkeel/bin/underkeel-server`
(`start | stop | restart | status | logs | pid`) — verified live, including
The Windows form is one named scheduled
task in the interactive session (all five install / runs-hidden / stop /
restart / uninstall proofs pass on the current tree, 2026-12-04); the Linux
form is one systemd unit with
`Restart=on-failure`. One named supervisor per machine owns the port;
consumers probe and adopt, never bind a second instance.

### Powering Xod with Underkeel

[Xod](https://github.com/CloudCorpRecords/xod) — the agent desktop app — runs on
Underkeel today: point Xod's local provider at `http://127.0.0.1:11435/v1`
(Settings or `POST /api/config` with `llm_provider: "local"`), and Xod's calls
are served by this engine (verified end-to-end; generation speed through Xod is
the engine's speed — Xod's own router call adds latency before the answer call,
which is Xod's pipeline shape, not an engine tax). A first-class named
**Underkeel** provider — first in Xod's picker, default on fresh installs, with
full lifecycle supervision and picker-driven model switching — shipped in Xod
v1.1.68 and v1.1.70 (v1.1.87 is the current release).

---

## Verifying our numbers yourself

Correctness anchors for the MoE 30B reference model (Qwen3-30B-A3B GGUF,
M4 Max): greedy generation (`run "The capital of France is" --max-tokens 256
--temp 0 --kv f32`) hashes to md5 `c9d121b25bf79b07ff0bcce9cdd95b1f`, and
`underkeel eval kl` reference perplexity is exactly **10.6856**. Every promoted
optimization since is gated: a candidate ships as default only if it passes a
2,688-position KL gate (≥99.9% argmax agreement, mean KL ≤ 1e-4) **and** posts
formal medians beating the standing bar; the bit-exact configuration stays
reachable by environment opt-out for every promoted change. In-repo receipts:
[`tests/BENCHMARK_RESULTS.md`](tests/BENCHMARK_RESULTS.md) and
[`tests/benchmark_results.json`](tests/benchmark_results.json).

## Architecture

- **`src/keel.rs` — Keel, the kernel compiler.** Shape/quant-specialized MSL
  emitters (matvec/MLP family) with a CPU reference interpreter; the geometry
  tables are tuned per device and re-derived, never copied across devices.
- **`src/core.rs` — Metal runtime.** Weight arena, async pipelined decode,
  Split-K flash-decoding, hardware-MMA FlashAttention-2 (the prefill path since
  Phase 38 routes the batch executor's FA2 pipes), KV shifting, speculative
  verify.
- **`src/core_cuda.rs` + `src/cuda_ptx*.rs` — CUDA runtime** (Windows/NVIDIA):
  zero-dependency, driver loaded dynamically from `nvcuda.dll`, PTX generated
  as runtime text; cfg-gated so the Mac build never compiles it.
- **`src/gguf_llm.rs` / `src/gemma.rs` — the GGUF driver** for all families
  above, incl. the MoE plan/execution path and the gpt-oss (MXFP4) forward.
- **`src/server.rs` — the zero-dependency HTTP server** (std::net) with the
  OpenAI + Ollama + Studio surfaces and the embedded Studio UI (`src/ui.html`).
- **`src/eval.rs` — the researcher eval suite**: `ppl`, `kl`, `niah`, `shift`.

## For agents

Read **[AGENTS.md](AGENTS.md)** first: architecture in brief, how to build /
run / serve / verify, the branch model, and the honesty rules that govern
every number in this README. **[llms.txt](llms.txt)** is the concise
machine-readable summary. The campaign's measurement tools (roofline,
mixdesign, verdict, specsim — each a CLI + MCP pair over one core) live in
**[tools/](tools/README.md)**.

## License

MIT
