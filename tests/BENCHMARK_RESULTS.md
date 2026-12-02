# Underkeel Studio v0.2.0 — Verified Multi-Model Benchmark Report

**Generated:** `2026-12-02T00:53:52Z`  
**Hardware:** `Apple M1 Pro` · `16-core Metal GPU` · `16.0 GB Unified Memory` · `macOS 27.2 (arm64)`  
**Underkeel Binary:** `desktop/dist/Underkeel.app/Contents/Resources/underkeel` (`underkeel 0.2.0`)  
**Baseline:** `llama-bench (llama.cpp 1.1.0)` (`-fa 1 -r 3`, identical GGUF files, sequential uncontended)

---

## 1. Speed Across 8 Models & 7 Families (Underkeel v0.2.0 Desktop vs `llama-bench -fa 1`)

> `llama-bench -n 64` measures token generation starting from an empty KV cache (`d=0`). Both `tg64 (d=0)` (apples-to-apples) and `tg64 (d=512)` (mid-conversation) are reported below.

| Model | Family / Arch | Quant / Size | `llama-bench` `tg64` (`d=0`) | **Underkeel `tg64` (`d=0`, FP32)** | **Decode vs `llama-bench`** | `llama-bench` `pp` | **Underkeel `pp` (MMA+FA2)** | **Prefill vs `llama-bench`** | Coherence |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **qwen3:0.6b** | Qwen3 (`qwen3`) | `Q8_0` (0.64 GB) | `124.24 tok/s` | **`207.55 tok/s`** | **+67.1%** | `3256.2 tok/s` (pp512) | **`3022.4 tok/s`** (pp512) | **-7.2%** | PASS |
| **deepseek-r1:1.5b** | DeepSeek-R1 (`qwen2`) | `Q4_K_M` (1.12 GB) | `90.10 tok/s` | **`119.40 tok/s`** | **+32.5%** | `1196.2 tok/s` (pp512) | **`1160.7 tok/s`** (pp512) | **-3.0%** | PASS |
| **llama3.2:3b** | Llama 3 (`llama`) | `Q4_K_M` (2.02 GB) | `52.91 tok/s` | **`66.03 tok/s`** | **+24.8%** | `575.7 tok/s` (pp512) | **`558.8 tok/s`** (pp512) | **-2.9%** | PASS |
| **phi4:mini** | Phi-4 (`phi3`) | `Q4_K_M` (2.49 GB) | `43.81 tok/s` | **`51.67 tok/s`** | **+17.9%** | `489.1 tok/s` (pp512) | **`488.3 tok/s`** (pp512) | **-0.2%** | PASS |
| **gemma3:4b** | Gemma 3 (`gemma3`) | `Q4_K_M` (2.49 GB) | `42.51 tok/s` | **`52.45 tok/s`** | **+23.4%** | `498.0 tok/s` (pp512) | **`455.1 tok/s`** (pp512) | **-8.6%** | PASS |
| **qwen2.5-coder:7b** | Qwen2.5 (`qwen2`) | `GGUF` (4.68 GB) | `25.49 tok/s` | **`31.48 tok/s`** | **+23.5%** | `252.0 tok/s` (pp512) | **`253.1 tok/s`** (pp512) | **+0.4%** | PASS |
| **qwen3:8b** | Qwen3 (`qwen3`) | `Q4_K_M` (5.03 GB) | `23.63 tok/s` | **`29.91 tok/s`** | **+26.6%** | `238.2 tok/s` (pp512) | **`237.3 tok/s`** (pp512) | **-0.3%** | PASS |
| **gemma4:12b** | Gemma 4 (`gemma4`) | `Q4_0` (6.98 GB) | `19.48 tok/s` | **`20.87 tok/s`** | **+7.1%** | `165.8 tok/s` (pp128) | **`142.3 tok/s`** (pp128) | **-14.1%** | PASS |

### Mid-Context Decode (`d=512`) & Desktop Default `Q8_0` KV Cache (3.56× smaller KV RAM)

| Model | `f32` KV `tg64` (`d=512`) | `q8_0` KV `tg64` (`d=512`) | `f32` KV `pp` | `q8_0` KV `pp` |
|---|---:|---:|---:|---:|
| **qwen3:0.6b** | `155.60 tok/s` | `144.03 tok/s` | `3022.4 tok/s` | `3060.4 tok/s` |
| **deepseek-r1:1.5b** | `107.50 tok/s` | `103.05 tok/s` | `1160.7 tok/s` | `1145.2 tok/s` |
| **llama3.2:3b** | `62.08 tok/s` | `56.38 tok/s` | `558.8 tok/s` | `562.0 tok/s` |
| **phi4:mini** | `46.80 tok/s` | `44.45 tok/s` | `488.3 tok/s` | `475.9 tok/s` |
| **gemma3:4b** | `47.72 tok/s` | `47.21 tok/s` | `455.1 tok/s` | `412.5 tok/s` |
| **qwen2.5-coder:7b** | `30.13 tok/s` | `29.15 tok/s` | `253.1 tok/s` | `249.0 tok/s` |
| **qwen3:8b** | `27.48 tok/s` | `26.05 tok/s` | `237.3 tok/s` | `236.6 tok/s` |

---

## 2. Desktop Infra Server API Parity (`POST /api/bench` via Bundled `Underkeel.app`)

- **Studio UI served at `GET /`:** `PASS`
- **Model:** `llama3.2:3b` (`kv=f32`)
- **HTTP `/api/bench` `pp512`:** **`591.2 tok/s`**
- **HTTP `/api/bench` `tg64`:** **`57.46 tok/s`**

---

## 3. Numerical Accuracy Proof (`underkeel eval kl`)

### `llama3.2:3b`

| Configuration | Mean `D_KL` | Max `D_KL` | Top-1 Agreement | PPL | KV RAM |
|---|---:|---:|---:|---:|---:|
| F32 KV + FP32 prefill (ref) | `0.000000` | `0.000000` | `100.0%` | `30.9487` | `1.00x` |
| F16 KV + FP32 prefill | `0.000000` | `0.000001` | `100.0%` | `30.9433` | `0.50x` |
| Q8_0 KV + FP32 prefill | `0.000127` | `0.000542` | `100.0%` | `30.9196` | `0.28x` |
| F32 KV + FP16-MMA prefill | `0.000001` | `0.000011` | `95.8%` | `30.9554` | `1.00x` |
| Q8_0 KV + FP16-MMA prefill | `0.000129` | `0.000590` | `95.8%` | `30.8876` | `0.28x` |

### `phi4:mini`

| Configuration | Mean `D_KL` | Max `D_KL` | Top-1 Agreement | PPL | KV RAM |
|---|---:|---:|---:|---:|---:|
| F32 KV + FP32 prefill (ref) | `0.000000` | `0.000000` | `100.0%` | `19.0303` | `1.00x` |
| F16 KV + FP32 prefill | `0.000000` | `0.000000` | `100.0%` | `19.0317` | `0.50x` |
| Q8_0 KV + FP32 prefill | `0.000080` | `0.000283` | `100.0%` | `18.9809` | `0.28x` |
| F32 KV + FP16-MMA prefill | `0.000001` | `0.000003` | `100.0%` | `19.0273` | `1.00x` |
| Q8_0 KV + FP16-MMA prefill | `0.000069` | `0.000227` | `100.0%` | `19.0345` | `0.28x` |

### `gemma3:4b`

| Configuration | Mean `D_KL` | Max `D_KL` | Top-1 Agreement | PPL | KV RAM |
|---|---:|---:|---:|---:|---:|
| F32 KV + FP32 prefill (ref) | `0.000000` | `0.000000` | `100.0%` | `42.1593` | `1.00x` |
| F16 KV + FP32 prefill | `0.000000` | `0.000001` | `100.0%` | `42.1523` | `0.50x` |
| Q8_0 KV + FP32 prefill | `0.000569` | `0.007742` | `95.8%` | `41.8399` | `0.28x` |
| F32 KV + FP16-MMA prefill | `0.000003` | `0.000014` | `100.0%` | `42.1072` | `1.00x` |
| Q8_0 KV + FP16-MMA prefill | `0.000395` | `0.003133` | `95.8%` | `41.4772` | `0.28x` |

---

## 4. Reproducing This Benchmark

```bash
python3 tests/benchmark_desktop.py
```

Full raw per-run timings and sample outputs are recorded in [`tests/benchmark_results.json`](benchmark_results.json).
