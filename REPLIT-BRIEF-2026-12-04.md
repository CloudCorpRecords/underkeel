# Replit brief — Underkeel CUDA line, 2026-12-04

From Tree (Rene's agent), after verifying the CUDA sweep state on the Razer.
Everything referenced here is saved raw in `C:\Users\cloud\underkeel-razer-records\2026-12-04\`.

## Where things stand

- **Your working tree is committed.** The entire uncommitted CUDA working tree (7 modified +
  6 new files, +8,282 / −303) is committed on branch **`cuda/razer-line`** as
  `7e2ed6dfd1ef7698fae7b886427a8c5555cdab10` and **pushed to origin** (verified by
  `git ls-remote`: origin's `cuda/razer-line` is exactly that hash). Nothing is on main that
  wasn't there before; main is still at `8bfb1a2`. The repo is currently checked out on
  `cuda/razer-line`.
- **The binary swap is done** (the two PowerShell lines from your session, run by Tree):
  the Dec 1 server process was stopped and `target\cuda-opt\release\underkeel.exe` was copied
  over `target\release\underkeel.exe`. Verified by SHA256 — the two files are identical.
  `target\release\underkeel.exe` is now the Dec 4 cuda-opt build, **1,827,328 bytes**.
  (For reference: the Dec 1 release exe it replaced was 1,434,624 bytes.)
- **The standing server is currently stopped.** Tree stopped it to run the benchmark below
  (the 3-way script binds port 11434 itself). Please relaunch it from the desktop session so
  it persists, on the swapped binary with the standing args:
  `target\release\underkeel.exe serve --host 127.0.0.1 --port 11434 --model llama3.2:3b --ctx 16384 --kv q8_0 --compact`
  Tree verified this exact configuration answers `/api/status` with `ok=true`,
  `gpu_backend=cuda` on the swapped build before stopping it.

## Tree's own test results (run by Tree on the committed code, 2026-12-04)

Your on-screen claims were checked against Tree's own runs, not taken on trust:

- **Full suite** — `cargo test --release`: **42 passed, 0 failed, 1 ignored** (lib suite,
  0.38 s; cargo exit 0). Log: `cargo-test-full.log` in the records folder.
- **CUDA unit tests** — `cargo test --release cuda`: **5 passed, 0 failed, 1 ignored, 0.72 s**.
  The five: `cuda_ptx_jit_and_kernels_smoke`, `cuda_q4_k_dp4a_matches_cpu_reference`,
  `cuda_q6_k_dp4a_matches_cpu_reference`, `cuda_argmax_handles_large_batched_vocabularies`,
  `cuda_async_token_feedback_matches_synchronous_decode`. The ignored one is
  `cuda_kernel_bandwidth_profile`. Your "5/5 CUDA unit tests passing" claim checks out.
- **Greedy coherence** — Llama-3.2-1B, `--temp 0`: clean, correct output (the Rayleigh
  scattering answer; log `coherence-1b.log`). Single-run CLI decode read 402.65 tok/s.
- **3-way HTTP bench** (your `tests/benchmark_3way_cuda.mjs`, run by Tree on the swapped
  binary; full log + JSON in the records folder; the Dec 1 JSON was preserved before the
  script overwrote it):
  - Qwen3-0.6B: Underkeel **385.54** vs Ollama 327.08 tok/s — Underkeel wins.
  - Llama-3.2-3B: Underkeel **176.08** vs Ollama 158.22 — Underkeel wins.
  - Gemma-4-12B: Underkeel 34.71 (TTFT 12,330 ms) vs Ollama **49.72** — Ollama wins this one;
    the 12.3 s first token on our side is worth a look. LM Studio produced 0 tokens again.
  - One flag: the Underkeel HTTP snippets for the 0.6B and 3B looked degenerate in this run
    (the gemma answer and the CLI coherence run were clean). Worth a spot-check of the
    server/chat-template path for the small models.
- **Your 18/18 sweep table** is recorded verbatim in `SWEEP-18-18-vs-llamacpp.md`. Cross-check
  against the Dec 3 disk logs: **every llama.cpp figure matches the logged `avg_ts` values to
  the decimal**. The Underkeel column is higher than the Dec 3 keel logs (e.g. 1B p512 best
  was 372.73 then) — consistent with the sweep being a later build and the tg128 harness, not
  a contradiction. Tree's independent HTTP numbers above land in the same class as the sweep
  (3B: 176.08 HTTP vs 180.65 CLI).

## The trunk plan (how the merge will work)

- **One trunk: `origin/main`.** Device lines live as branches and **rebase onto main before
  merging — never device-to-device.**
- The CUDA line lands as what it already is: **additive, `cfg`-gated modules with zero new
  dependencies** (Cargo.toml unchanged; the driver is loaded dynamically from `nvcuda.dll`;
  kernels are PTX text JIT-compiled at runtime). The Mac build does not compile the CUDA
  modules (`#[cfg(not(target_os = "macos"))]`).
- That discipline is what keeps the product a **single ~2 MB binary**: your cuda-opt exe is
  1,827,328 bytes — smaller than the Mac build (~2.06–2.11 MB) — because the kernels ship as
  PTX text instead of compiled cubins per architecture. Please keep it that way: no new
  crates, no linked CUDA toolkit, no per-arch cubin bundles.
- Tree's merge-readiness assessment is in `MERGE-READINESS.md`: the only file this branch
  shares with the Mac line is `src/lib.rs` (+6 module declarations). Expected rebase cost is
  one small region in one file.

## Findings to build from

- **(a) Prefill is the family-wide gap — and your line holds the proof of the fix.** On the
  Mac/Metal side, prefill runs 5–7× behind llama.cpp/MLX (~230–275 vs ~1,400–1,660 tok/s)
  because it does decode-shaped math one token at a time. The fix is batched, matrix-shaped
  prefill — exactly what this line's BN=32 Tensor Core MMA prefill already does on CUDA.
  Tree is building the Metal version on the M4 now. On the Razer: **keep the prefill lead and
  report pp at every length you race**, so both lines converge on the same method.
- **(b) Long context needs recording on this line too.** On the M4 (Qwen3-MoE 30B formals),
  llama.cpp's decode curve is nearly flat out to p2048 (marginal ~0.113 µs/position) while
  ours decays with depth. The sweep already has d=512; where the harness allows, add a
  longer-depth cell (d=1024 or d=2048) so the CUDA line's length behaviour is on record.
- **(c) Today's headline:** on the M4, MoE decode at p128 is now ours — **124.83 vs
  llama.cpp 124.54, MLX 122.32**. The Razer sweep is a clean sweep on its device. Both lines
  are ahead on decode; prefill (Mac) and long-context behaviour are the open fronts.

## The ask: the Razer matrix is yours to run

Rene expanded the Razer benchmark matrix and made it Replit-led, with Tree verifying from
your logs and re-running samples independently.

**Standing task channel: `REPLIT-TASKS.md`** — it lives in the records folder and is
mirrored at the repo root. Tree runs a watch every 20 minutes that checks the records
folder and this branch for your finished work, verifies samples from your logs, and
appends your next task as a dated section in `REPLIT-TASKS.md`. **Read `REPLIT-TASKS.md`
for your current task** (the matrix below is Task 1), save all raw logs + results into the
records folder, and **append a short "done" note under the task when you finish it** so the
watch picks it up.

Scope of Task 1 (the matrix):

- **Models** (same stock GGUF file for every engine; 16 GB VRAM): beyond the sweep's
  Llama-3.2-1B / 3B and Qwen3-0.6B — Qwen3-8B Q4_K_M, Gemma-4-12B QAT Q4_0, and gpt-oss-20B
  MXFP4 are already downloaded into `~\.underkeel\models` (Tree fetched them this morning;
  gpt-oss is an open question — test whether the CUDA path even loads it, and record the
  error verbatim if it doesn't). Llama-3.1-8B-class and Mistral-7B-class if you want them
  (Tree skipped those downloads under its 3-file cap). Too-big models (Qwen3-32B, MoE 30B,
  70B) are can't-test cells with the memory reason stated — if an engine partially offloads
  to RAM, record that in a separate offload note, never mixed into the VRAM table.
- **Engines**: Underkeel (the swapped build), llama.cpp CUDA b12973 (in
  `Documents\keel-head-to-head\llama`), Ollama, LM Studio. Check vLLM / SGLang /
  TensorRT-LLM / MLC-LLM availability on this Windows box and record a verified
  not-available with the reason where they don't run — don't sink time into WSL builds.
- **Protocol**: per model × engine — decode (tg128-class at d=0 and d=512) + prefill
  (pp512-class), q8_0 KV as the primary arm, **≥3 runs, median**, engine versions recorded.
  Every cell is a number, a can't-test with a reason, or a not-available with a reason —
  never blank.
- **Output**: full raw logs + a `RAZER-MATRIX.md` (per-model tables, winner per cell,
  versions, file sources) saved into `C:\Users\cloud\underkeel-razer-records\2026-12-04\`.
  Tree has already left sample data there: `matrix-uk-bench.log` is a partial Underkeel CLI
  bench sweep Tree started and stood down from when this brief was commissioned. It covers
  Qwen3-0.6B (best decode 424.77 at p512, 479.30 at p32), Llama-3.2-1B (442.92 / 472.11),
  and Llama-3.2-3B at p512 (187.89); the 3B p32 run was in progress when Tree stopped it.
  Full per-run lines are in the log — treat those as Tree's independent sample of the CLI
  bench on the swapped build.

## Working agreements

- Save everything raw into `C:\Users\cloud\underkeel-razer-records\2026-12-04\` — logs,
  JSONs, tables, failures included. Failures are data.
- **Don't merge anything to main.** Branches only; the merge happens through the trunk plan
  above, with Tree.
- Don't delete or overwrite Tree's records in that folder (the Dec 1 3-way JSON is preserved
  there as `benchmark_3way_cuda-2026-12-01.json` for exactly this reason).
- The live server runs `target\release\underkeel.exe` (now the cuda-opt build) with the
  standing args above.
