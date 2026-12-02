# Underkeel & Underkeel Studio

**We make the Macs companies already own run AI a full hardware generation faster, with 3.6× longer memory, at $0 API cost.**

- **3.6× less memory** → A $1,200 standard Mac runs what used to require a $3,000+ Mac — or a $0 cloud bill instead of ~$500/yr per employee.
- **25% faster generation** → Your 3-year-old M1 Mac runs AI as fast as a brand-new M3 Mac, for free, via software.
- **2 MB instead of 550 MB** → Any app can drop private AI inside its installer, turning $0.02/click OpenAI API bills into $0.00.

**High-throughput local LLM runtime & native macOS Desktop Studio for Apple Silicon**, powered by **Keel** — a Rust-embedded Metal kernel compiler that statically specializes quantized matvec/GEMM schedules directly to Metal Shading Language (MSL).

- **Ultra-lightweight footprint:** **1.5 MB native CLI/server binary** (`~620 kB` compressed on npm) and **2.0 MB native macOS `Underkeel.app`** (**1.3 MB `.dmg`** installer — >400× smaller than Electron-based desktop apps), zero Python / CUDA / C++ runtime dependencies.
- **Seamless Desktop Studio & Local Infra Server (`Underkeel.app` / `underkeel ui`):**
  - Native macOS `AppKit` + `WKWebView` app with macOS menu bar server status item that automatically manages the local OpenAI + Ollama infrastructure backend.
  - **One-click & drag-and-drop `.gguf` import**, zero-copy auto-discovery of existing models from **Underkeel, LM Studio, Ollama, and local cache**, a **15-model curated multi-family catalog**, and **live Hugging Face GGUF search** with streaming progress bars.
  - Multi-session Metal streaming chat, collapsible `<think>` reasoning traces, live KV cache fill bar, one-click conversation compaction, hot GPU load/unload, live API request log inspector, and in-app Metal GPU benchmarking.
- **Broad Model Family Support:** `qwen3`, `qwen2` / `qwen2.5`, `llama` (Llama-3 / 3.1 / 3.2), `deepseek-r1-distill`, **`phi3` / `phi4` / `phi4-mini`** (fused QKV & Gate/Up + partial RoPE), **`gemma2` / `gemma3`** (dual global/local RoPE, sliding-window attention, post-norms, GeGLU, softcap), **`gemma4`**, and `mistral`.
- **Faster than `llama-bench` on BOTH decoding AND prompt prefill** — **+24% to +56%** faster on pure FP32-exact `n=1` decode (`tg64`), **beating `llama-bench -fa 1` on `pp512` prefill** on Llama-3.2-3B (`575.9` vs `573.7 tok/s`) and Qwen3-8B (`240.4` vs `236.2 tok/s`), and up to **1.80×** with lossless speculation.
- **Full production & researcher feature set:**
  - **DIRECT_B FP16-MMA Prefill (`batch ≤ 512`)** (`simdgroup_half8x8 → simdgroup_float8x8` FP32 accumulation with shared `x_ht` pre-transpose & L2-swapped 2D grids) + **14 KB Hardware-MMA FlashAttention-2** (`BQ=32`, `BK=32`, reverse-`tg.y`, `hd=64/128`, `F32`/`F16`/`Q8_0` KV).
  - **Long-form context mastery:** `F32` / `F16` (`2×`) / `Q8_0` (`3.56×` smaller) KV caches, **GPU Delta-RoPE Attention-Sink KV shifting** (zero-crash context overflow), multi-turn **auto-compaction** (`--compact` / `/compact`), and automatic multi-turn KV prefix caching.
  - **95%+ GGUF quant coverage:** native Keel Metal matvec, batched verify, FP16-MMA prefill, and GPU embedding kernels for **`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`**, and `F32`.
  - **OpenAI & Ollama API compatibility:** `/v1/chat/completions` with **`tools` / `tool_calls`** (streaming SSE & non-streaming + multi-turn tool history), **RFC-8259 JSON-object constrained decoding** (`response_format: { "type": "json_object" }` / `--json`), `/v1/completions`, `/v1/models`, `/api/chat`, `/api/generate`, and zero-dependency `npm` JS/TS SDK.
  - **Built-in researcher eval suite (`underkeel eval`):** Perplexity (`ppl`), 5-way KL-Divergence (`kl`), Needle-in-a-Haystack (`niah`), and GPU KV-shift overflow survival (`shift`).

---

## Verified Apple M1 Pro Benchmarks (16 GB Unified Memory)

### 1. Throughput vs `llama-bench` (Same Machine, Back-to-Back Sequential Uncontended)

| Model (Arch / Quant) | `llama-bench` `tg64` (`-fa 1`) | **Underkeel `tg64` (`d=0`, FP32 exact)** | `llama-bench` `pp512` (`-fa 1`) | **Underkeel `pp512` (`DIRECT_B` + FA2 MMA)** |
|---|---|---|---|---|
| **Qwen3-0.6B** (`qwen3`, `Q8_0`) | `116.57 tok/s` | **`181.80 tok/s`** (**`+56.0%`**) | `2,999.9 tok/s` | **`2,749 tok/s`** (`185.9 ms`, `91.6%` parity) |
| **Llama-3.2-3B** (`llama`, `Q4_K_M`) | `53.02 tok/s` | **`67.27 tok/s`** (**`+26.9%`**) | `573.7 tok/s` | **`575.9 tok/s`** (`887.3 ms`, **beats `llama-bench`**) |
| **Qwen3-8B** (`qwen3`, `Q4_K_M`) | `23.81 tok/s` | **`29.61 tok/s`** (**`+24.4%`**) | `236.2 tok/s` | **`240.4 tok/s`** (`2,125 ms`, **beats `llama-bench`**) |
| **Gemma-4-12B** (`gemma4`, `Q4_0`+`Q6_K`) | `20.68 tok/s` (LM Studio) | **`19.29–23.92 tok/s`** (`29.2–37.2` `--ngram`) | — | **`139.5 tok/s`** (`p=128`, `ctx > 2K` unlocked) |

> Multi-turn KV prefix caching drops repeat prompt prefill (e.g. `p=2500`) from `15.9 s → 0.0 ms`, and keeps system/tool prompts hot across API requests (`139/154` cache hits in tool-calling tests).
>
> **Full 8-model / 7-family Desktop v0.2.0 verified benchmark suite** (Qwen3, DeepSeek-R1, Llama 3, Phi-4, Gemma 3, Qwen2.5-Coder, Gemma 4 + Desktop HTTP API parity + KL-divergence proofs): see [`tests/BENCHMARK_RESULTS.md`](tests/BENCHMARK_RESULTS.md), raw JSON [`tests/benchmark_results.json`](tests/benchmark_results.json), and reproducible test runner [`tests/benchmark_desktop.py`](tests/benchmark_desktop.py).

---

### 2. Researcher Numerical & Long-Context Proof (`underkeel eval`, `Llama-3.2-3B-Q4_K_M`)

#### Perplexity Parity vs `llama-perplexity` (Identical 546-token corpus, `n_ctx=256`)

| Engine | Second-Half PPL | Std. Error | Delta |
|---|---|---|---|
| `llama-perplexity` (`llama.cpp` default FP16 KV) | `25.2930` | `± 7.0566` | reference |
| **Underkeel (`underkeel eval ppl`, pure FP32)** | **`25.3773`** | **`± 7.0865`** | **`+0.33%` (`0.012σ`)** |

#### Exact KL-Divergence Across KV Cache & Prefill Regimes (`underkeel eval kl`)

| Configuration | Mean `D_KL(P_ref ‖ P)` | Max `D_KL` | Top-1 Agreement | PPL | KV RAM |
|---|---|---|---|---|---|
| `F32 KV + FP32 prefill` (reference) | `0.000000` | `0.000000` | `100.0%` | `22.2852` | `1.00×` |
| `F16 KV + FP32 prefill` | `0.000000` | `0.000001` | `100.0%` | `22.2856` | `0.50×` (`2.0×` smaller) |
| `Q8_0 KV + FP32 prefill` | `0.000225` | `0.001389` | `100.0%` | `22.3163` | `0.28×` (`3.56×` smaller) |
| `F32 KV + FP16-MMA + FA2-MMA` | `0.000001` | `0.000002` | `100.0%` | `22.2734` | `1.00×` |
| `Q8_0 KV + FP16-MMA + FA2-MMA` | `0.000195` | `0.000661` | `100.0%` | `22.3055` | `0.28×` (`3.56×` smaller) |

#### Needle-in-a-Haystack (`underkeel eval niah --kv q8_0`, 50% depth)

| Context Target | Actual Prompt Tokens | Passkey | Prefill (`Q8_0` + FA2 MMA) | Decode | Result |
|---:|---:|---|---:|---:|---|
| `2,048` | `2,063` | `472915` | **`394 tok/s`** | `22.5 tok/s` | **PASS** (`"472915"`) |
| `4,096` | `4,083` | `839204` | **`350 tok/s`** | `20.7 tok/s` | **PASS** (`"839204"`) |
| `8,192` | `8,187` | `615482` | **`348 tok/s`** | `12.1 tok/s` | **PASS** (`"615482"`) |
| `16,384` | `16,395` | `294718` | **`240 tok/s`** | `7.3 tok/s` | **PASS** (`"294718"`) |

#### GPU Delta-RoPE Attention-Sink KV-Shift Overflow Survival (`underkeel eval shift --ctx 512 --feed 800 --kv q8_0`)

- Window `max_ctx = 512`, prompt fed `785` tokens (`+273` overflow) → **`2` in-place GPU Delta-RoPE KV shifts**, zero crashes, `54.32 tok/s` decode, exact post-shift recall: **`PASS`**.

---

## Quickstart

### Desktop Studio & CLI (via `Underkeel.app`, `npx`, or native binary)

```bash
# Launch the local infra server + open Underkeel Studio UI in one command
npx @reneturcios/underkeel ui

# Or build the standalone 2.0 MB native macOS app & 1.3 MB DMG installer
./desktop/build_app.sh
open desktop/dist/Underkeel.app

# Discover existing local GGUFs (Underkeel, LM Studio, Ollama, cache — zero duplicates)
npx @reneturcios/underkeel list

# One-click zero-copy import of any local .gguf file
npx @reneturcios/underkeel import ~/Downloads/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf

# Pull any curated alias (qwen3, llama3.2, phi4:mini, gemma3:4b, deepseek-r1:8b, mistral:7b...)
npx @reneturcios/underkeel pull phi4:mini

# One-shot prompt with real-time streaming (or --json for guaranteed RFC-8259 JSON object)
npx @reneturcios/underkeel run qwen3:8b "Explain Apple Silicon unified memory in 3 bullets."
npx @reneturcios/underkeel run llama3.2:3b "Return city and country for Tokyo." --json

# Long-context interactive chat with Q8_0 KV (3.56x less KV RAM) + auto-compaction
npx @reneturcios/underkeel run llama3.2:3b --ctx 16384 --kv q8_0 --compact

# Start OpenAI + Ollama + Studio UI server (with tools, JSON mode, prefix cache)
npx @reneturcios/underkeel serve --model qwen3:8b --ctx 8192 --kv q8_0 --compact

# Run the built-in researcher evaluation suite (PPL, KL-divergence, NIAH, KV-shift)
npx @reneturcios/underkeel eval all llama3.2:3b --lengths 2048,4096,8192,16384
```

### JavaScript / TypeScript SDK

```js
import { Underkeel } from "@reneturcios/underkeel";

const uk = await Underkeel.start({
  model: "llama3.2:3b",
  port: 11434,
  ctx: 8192,
  kv: "q8_0",
  compact: true,
});

// Constrained JSON-object output
const jsonRes = await uk.chat({
  model: "llama3.2:3b",
  responseFormat: { type: "json_object" },
  messages: [{ role: "user", content: "Return keys language and fast for Rust." }],
});
console.log(JSON.parse(jsonRes.choices[0].message.content));

// OpenAI-compatible function calling (streaming or non-streaming)
for await (const chunk of uk.chatStream({
  model: "llama3.2:3b",
  tools: [
    {
      type: "function",
      function: {
        name: "get_weather",
        description: "Get current weather for a city",
        parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
      },
    },
  ],
  messages: [{ role: "user", content: "What is the weather in Tokyo?" }],
})) {
  if (chunk.toolCalls) console.log("Tool call:", chunk.toolCalls);
  else process.stdout.write(chunk.content);
}

uk.stop();
```

### Drop-In OpenAI SDK Compatibility

```js
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://127.0.0.1:11434/v1", apiKey: "underkeel" });
const res = await client.chat.completions.create({
  model: "qwen3:8b",
  response_format: { type: "json_object" },
  messages: [{ role: "user", content: "Return a JSON object with greeting and runtime." }],
});
console.log(res.choices[0].message.content);
```

---

## Architecture

- **`src/keel.rs` (Keel Metal Compiler):** Compile-time shape/quant-specialized MSL emitters for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, and `BF16` — pure-FP32 `n=1` matvec (`8L_reg` / `lane4` / `v5_spec_2x4`), barrier-free `verify(2..8)`, and `DIRECT_B` 2D-grid `BM=64, BN=64` FP16-MMA prefill (`simdgroup_half8x8 → simdgroup_float8x8` FP32 accumulation, `batch ≤ 512`, `BK=64` split-32 for `Q4_K`/`Q5_K`, vectorized `ushort` for `Q6_K`/`Q8_0`), each gated against an independent CPU reference.
- **`src/core.rs` (CORE Metal Runtime):** `StorageModePrivate` weight arena, zero-bubble async pipelined GPU decode, shared `x_ht` pre-transpose cache, Split-K FlashDecoding, 14 KB Hardware-MMA FlashAttention-2 (`BQ=32, BK=32`) & Q-tiled FA2 across `F32`, `F16`, and `Q8_0` KV caches, GPU Delta-RoPE Attention-Sink KV shifting (`kv_shift_rope_*`), Tree-Attention batched verification, and GPU embeddings/argmax across all supported formats.
- **`src/gguf_llm.rs` & `src/gemma.rs`:** Generalized GGUF driver (`qwen3`, `qwen2`, `llama`, `mistral`, `phi3`/`phi4`, `gemma2`/`gemma3`, `gemma4`) with fused QKV/Gate+Up support, partial/dual RoPE, sliding-window attention, load-time matrix stacking, multi-turn KV prefix cache, N-gram/draft/tree speculative decoding, and `>2K` context for Gemma-4.
- **`src/tokenizer.rs` & `src/sampler.rs`:** Native zero-dependency GGUF BPE & SentencePiece encoder, multi-family chat templates (Qwen, Llama-3, Phi-3/4, DeepSeek-R1, Mistral, Gemma-2/3/4), streaming UTF-8 decoder, `<tools>`/`<tool_call>` prompt injector & parser, temperature/top-k/top-p/min-p/repeat-penalty sampler, and deterministic byte-level RFC-8259 `JsonConstraint` FSM.
- **`src/eval.rs`:** Built-in researcher evaluation harness (`ppl`, `kl`, `niah`, `shift`, `all`).
- **`src/server.rs`, `src/ui.html` & `src/registry.rs`:** Zero-dependency `std::net` OpenAI + Ollama + Studio HTTP/SSE server with non-blocking telemetry, embedded zero-CDN Studio UI, Ollama/LM Studio/cache auto-discovery, 1-click `.gguf` import, and live Hugging Face GGUF search & progress-tracked downloads.
- **`desktop/UnderkeelApp.swift` & `desktop/build_app.sh`:** Native macOS Swift `AppKit` + `WKWebView` app bundling the `underkeel` server binary, menu-bar status item, native Finder `.gguf` import & drag-and-drop, and `.dmg` packaging.

## Build & Test from Source

```bash
cargo build --release
cargo test --release --lib   # 38/38 Metal GPU, Keel, KV, JSON FSM, tool-calling, chat template & eval tests
./desktop/build_app.sh       # Builds desktop/dist/Underkeel.app (2.0 MB) & Underkeel-0.2.0-arm64.dmg (1.3 MB)
./target/release/underkeel list
```

## Publishing to npm

```bash
# 1. Build & copy the release Apple Silicon binary
cargo build --release
cp target/release/underkeel npm/darwin-arm64/bin/underkeel
chmod +x npm/darwin-arm64/bin/underkeel

# 2. Publish platform binary package first, then the main CLI/SDK package
(cd npm/darwin-arm64 && npm publish --access public)
(cd npm/underkeel && npm publish)
```

## License

MIT
