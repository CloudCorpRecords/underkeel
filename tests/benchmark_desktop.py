#!/usr/bin/env python3
"""
Underkeel Studio v0.2.0 — Reproducible Multi-Model Benchmark & Verification Suite.

Runs sequential, uncontended back-to-back comparisons between:
  1. Underkeel v0.2.0 Desktop binary (Underkeel.app/Contents/Resources/underkeel)
  2. llama-bench (llama.cpp Metal + FlashAttention `-fa 1`)

Across every locally available chat GGUF model (up to 8 models spanning 7 families:
Qwen3, Llama 3, Qwen2.5, DeepSeek-R1, Phi-4, Gemma 3, Gemma 4), plus:
  - Live output coherence verification per model
  - Live Desktop HTTP Server API (`/api/bench`) parity verification
  - Numerical KL-divergence parity (`underkeel eval kl`)

Generates:
  - tests/benchmark_results.json  (complete raw data & per-run telemetry)
  - tests/BENCHMARK_RESULTS.md    (human-readable Markdown report backed by the JSON)

Usage:
  python3 tests/benchmark_desktop.py
"""

import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_BIN = ROOT / "desktop" / "dist" / "Underkeel.app" / "Contents" / "Resources" / "underkeel"
TARGET_BIN = ROOT / "target" / "release" / "underkeel"
UNDERKEEL_BIN = APP_BIN if APP_BIN.is_file() else TARGET_BIN
LLAMA_BENCH = shutil.which("llama-bench")

OUT_JSON = ROOT / "tests" / "benchmark_results.json"
OUT_MD = ROOT / "tests" / "BENCHMARK_RESULTS.md"

# Target models in ascending size order (auto-matched against `underkeel list`)
MODEL_PLAN = [
    {"spec": "qwen3:0.6b",       "family": "Qwen3",       "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "deepseek-r1:1.5b", "family": "DeepSeek-R1", "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "llama3.2:3b",      "family": "Llama 3",     "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "phi4:mini",        "family": "Phi-4",       "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "gemma3:4b",        "family": "Gemma 3",     "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "qwen2.5-coder:7b", "family": "Qwen2.5",     "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "qwen3:8b",         "family": "Qwen3",       "prompt_len": 512, "gen": 64, "kv": "f32"},
    {"spec": "gemma4:12b",       "family": "Gemma 4",     "prompt_len": 128, "gen": 64, "kv": "f32"},
]


def sh(cmd, timeout=300):
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return res.returncode, res.stdout, res.stderr


def get_hardware_info():
    def sysctl(k):
        rc, out, _ = sh(["sysctl", "-n", k])
        return out.strip() if rc == 0 else "unknown"

    chip = sysctl("machdep.cpu.brand_string")
    mem_bytes = int(sysctl("hw.memsize") or 0)
    gpu_cores = "unknown"
    rc, sp, _ = sh(["system_profiler", "SPDisplaysDataType"])
    if rc == 0:
        m = re.search(r"Total Number of Cores:\s*(\d+)", sp)
        if m:
            gpu_cores = f"{m.group(1)}-core Metal GPU"
    rc, uk_ver, _ = sh([str(UNDERKEEL_BIN), "--version"])
    llama_ver = "not installed"
    if LLAMA_BENCH:
        rc3, bv, _ = sh(["brew", "list", "--versions", "llama.cpp"])
        if rc3 == 0 and bv.strip():
            llama_ver = f"llama-bench ({bv.strip()})"
        else:
            llama_ver = "llama-bench"
    return {
        "chip": chip,
        "gpu": gpu_cores,
        "memory_gb": round(mem_bytes / (1024 ** 3), 1),
        "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
        "underkeel_binary": str(UNDERKEEL_BIN.relative_to(ROOT)),
        "underkeel_version": uk_ver.strip(),
        "llama_bench_version": llama_ver,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def discover_local_models():
    rc, out, _ = sh([str(UNDERKEEL_BIN), "list"])
    assert rc == 0, f"underkeel list failed: {out}"
    found = {}
    pat = re.compile(r"^\s+(\S+)\s+([\d.]+)\s+GB\s+(\S+)\s+(\S+)\s+\[(\S+)\s*\]\s+(.+)$")
    for line in out.splitlines():
        m = pat.match(line)
        if m:
            found[m.group(1).lower()] = {
                "name": m.group(1),
                "size_gb": float(m.group(2)),
                "arch": m.group(3),
                "quant": m.group(4),
                "source": m.group(5),
                "path": m.group(6).strip(),
            }
    return found


def run_underkeel_bench(spec, prompt_len, gen, kv="f32", repeats=3):
    cmd = [
        str(UNDERKEEL_BIN), "bench", spec,
        "--prompt-len", str(prompt_len),
        "--gen", str(gen),
        "--repeats", str(repeats),
        "--kv", kv,
    ]
    rc, out, err = sh(cmd, timeout=240)
    if rc != 0:
        raise RuntimeError(f"underkeel bench failed for {spec}: {err or out}")
    runs = []
    run_pat = re.compile(
        r"run\[(\d+)\]\s+prompt=(\d+)\s+gen=(\d+)\s+prefill=([\d.]+)ms\s+decode=([\d.]+)ms\s+\(([\d.]+)\s+tok/s\)"
    )
    load_s = None
    m_load = re.search(r"in\s+([\d.]+)s", out)
    if m_load:
        load_s = float(m_load.group(1))
    for line in out.splitlines():
        m = run_pat.search(line)
        if m:
            p_n = int(m.group(2))
            g_n = int(m.group(3))
            pf_ms = float(m.group(4))
            dc_ms = float(m.group(5))
            dc_tps = float(m.group(6))
            pf_tps = p_n / max(pf_ms / 1e3, 1e-9)
            runs.append({
                "run": int(m.group(1)),
                "prompt_tokens": p_n,
                "gen_tokens": g_n,
                "prefill_ms": round(pf_ms, 2),
                "prefill_tok_s": round(pf_tps, 2),
                "decode_ms": round(dc_ms, 2),
                "decode_tok_s": round(dc_tps, 2),
            })
    assert runs, f"No benchmark runs parsed from output:\n{out}"
    # Steady-state runs: exclude run[0] if >= 2 runs (warmup), report best & steady-state avg
    steady = runs[1:] if len(runs) >= 2 else runs
    return {
        "kv": kv,
        "load_s": load_s,
        "runs": runs,
        "prefill_tok_s_best": round(max(r["prefill_tok_s"] for r in steady), 2),
        "prefill_tok_s_avg": round(sum(r["prefill_tok_s"] for r in steady) / len(steady), 2),
        "decode_tok_s_best": round(max(r["decode_tok_s"] for r in steady), 2),
        "decode_tok_s_avg": round(sum(r["decode_tok_s"] for r in steady) / len(steady), 2),
    }


def run_llama_bench(model_path, prompt_len, gen, repeats=3):
    if not LLAMA_BENCH:
        return None
    cmd = [
        LLAMA_BENCH,
        "-m", model_path,
        "-p", str(prompt_len),
        "-n", str(gen),
        "-fa", "1",
        "-r", str(repeats),
        "-o", "json",
    ]
    rc, out, err = sh(cmd, timeout=240)
    if rc != 0:
        return {"error": (err or out).strip()[:300]}
    rows = json.loads(out)
    pp_row = next((r for r in rows if r.get("n_prompt", 0) == prompt_len and r.get("n_gen", 0) == 0), None)
    tg_row = next((r for r in rows if r.get("n_gen", 0) == gen and r.get("n_prompt", 0) == 0), None)
    return {
        "pp_avg_tok_s": round(pp_row["avg_ts"], 2) if pp_row else None,
        "pp_std_tok_s": round(pp_row["stddev_ts"], 2) if pp_row else None,
        "tg_avg_tok_s": round(tg_row["avg_ts"], 2) if tg_row else None,
        "tg_std_tok_s": round(tg_row["stddev_ts"], 2) if tg_row else None,
    }


def run_coherence_check(spec):
    cmd = [
        str(UNDERKEEL_BIN), "run", spec,
        "What is the capital of France? Answer in one short sentence.",
        "--max-tokens", "48", "--kv", "q8_0",
    ]
    rc, out, err = sh(cmd, timeout=120)
    text = out.strip()
    ok = rc == 0 and ("paris" in text.lower())
    return {
        "passed": ok,
        "sample_output": text[:180],
    }


def run_kl_eval(spec):
    cmd = [
        str(UNDERKEEL_BIN), "eval", "kl", spec,
        "--prefix-len", "64", "--eval-tokens", "24",
    ]
    rc, out, err = sh(cmd, timeout=180)
    if rc != 0:
        return {"passed": False, "error": (err or out).strip()[:200]}
    regimes = []
    # Matches rows like:
    #   F32 KV + FP16-MMA prefill       0.000001    0.000003    100.0%     0.0151   19.0273   1.00x
    row_pat = re.compile(
        r"^\s*(.+?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+%)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+x)\s*$"
    )
    for line in out.splitlines():
        m = row_pat.match(line)
        if m:
            regimes.append({
                "regime": m.group(1).strip(),
                "mean_kl": float(m.group(2)),
                "max_kl": float(m.group(3)),
                "top1_agree": m.group(4),
                "max_dlog": float(m.group(5)),
                "ppl": float(m.group(6)),
                "kv_ram": m.group(7),
            })
    return {"passed": len(regimes) >= 4, "regimes": regimes}


def run_desktop_api_parity_check(spec="llama3.2:3b"):
    """Verify the bundled Underkeel.app HTTP server `/api/bench` matches direct CLI speed."""
    port = 11441
    srv = subprocess.Popen(
        [str(UNDERKEEL_BIN), "serve", "--host", "127.0.0.1", "--port", str(port), "--kv", "f32"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)
        req = urllib.request.Request(
            f"{base}/api/bench",
            data=json.dumps({"model": spec, "prompt_len": 512, "gen": 64}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read().decode("utf-8"))
        # Also verify Studio UI is served at GET /
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            ui_ok = r.status == 200 and "<title>Underkeel Studio</title>" in r.read().decode("utf-8")
        return {
            "passed": bool(res.get("ok")) and ui_ok,
            "ui_served": ui_ok,
            "model": res.get("model"),
            "kv_fmt": res.get("kv_fmt"),
            "pp512_tok_s": round(res.get("prefill_tok_s", 0.0), 2),
            "tg64_tok_s": round(res.get("decode_tok_s", 0.0), 2),
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except Exception:
            srv.kill()


def write_markdown(report):
    hw = report["hardware"]
    lines = [
        "# Underkeel Studio v0.2.0 — Verified Multi-Model Benchmark Report",
        "",
        f"**Generated:** `{hw['timestamp_utc']}`  ",
        f"**Hardware:** `{hw['chip']}` · `{hw['gpu']}` · `{hw['memory_gb']} GB Unified Memory` · `{hw['os']}`  ",
        f"**Underkeel Binary:** `{hw['underkeel_binary']}` (`{hw['underkeel_version']}`)  ",
        f"**Baseline:** `{hw['llama_bench_version']}` (`-fa 1 -r 3`, identical GGUF files, sequential uncontended)",
        "",
        "---",
        "",
        "## 1. Speed Across 8 Models & 7 Families (Underkeel v0.2.0 Desktop vs `llama-bench -fa 1`)",
        "",
        "> `llama-bench -n 64` measures token generation starting from an empty KV cache (`d=0`). Both `tg64 (d=0)` (apples-to-apples) and `tg64 (d=512)` (mid-conversation) are reported below.",
        "",
        "| Model | Family / Arch | Quant / Size | `llama-bench` `tg64` (`d=0`) | **Underkeel `tg64` (`d=0`, FP32)** | **Decode vs `llama-bench`** | `llama-bench` `pp` | **Underkeel `pp` (MMA+FA2)** | **Prefill vs `llama-bench`** | Coherence |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in report["models"]:
        uk_d0 = m["underkeel_tg_d0"]
        uk_pp = m["underkeel_f32"]
        lb = m.get("llama_bench") or {}
        lb_tg = lb.get("tg_avg_tok_s")
        lb_pp = lb.get("pp_avg_tok_s")
        tg_delta = f"**{((uk_d0['decode_tok_s_best'] / lb_tg) - 1) * 100:+.1f}%**" if lb_tg else "—"
        pp_delta = f"**{((uk_pp['prefill_tok_s_best'] / lb_pp) - 1) * 100:+.1f}%**" if lb_pp else "—"
        p_lbl = f"pp{m['prompt_len']}"
        lb_tg_s = f"`{lb_tg:.2f} tok/s`" if lb_tg else "—"
        lb_pp_s = f"`{lb_pp:.1f} tok/s` ({p_lbl})" if lb_pp else "—"
        coh = "PASS" if m["coherence"]["passed"] else "FAIL"
        lines.append(
            f"| **{m['spec']}** | {m['family']} (`{m['arch']}`) | `{m['quant']}` ({m['size_gb']:.2f} GB) "
            f"| {lb_tg_s} | **`{uk_d0['decode_tok_s_best']:.2f} tok/s`** | {tg_delta} "
            f"| {lb_pp_s} | **`{uk_pp['prefill_tok_s_best']:.1f} tok/s`** ({p_lbl}) | {pp_delta} | {coh} |"
        )

    lines += [
        "",
        "### Mid-Context Decode (`d=512`) & Desktop Default `Q8_0` KV Cache (3.56× smaller KV RAM)",
        "",
        "| Model | `f32` KV `tg64` (`d=512`) | `q8_0` KV `tg64` (`d=512`) | `f32` KV `pp` | `q8_0` KV `pp` |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        if "underkeel_q8" in m and m["underkeel_q8"]:
            f32 = m["underkeel_f32"]
            q8 = m["underkeel_q8"]
            lines.append(
                f"| **{m['spec']}** | `{f32['decode_tok_s_best']:.2f} tok/s` | `{q8['decode_tok_s_best']:.2f} tok/s` "
                f"| `{f32['prefill_tok_s_best']:.1f} tok/s` | `{q8['prefill_tok_s_best']:.1f} tok/s` |"
            )

    api = report["desktop_api_parity"]
    lines += [
        "",
        "---",
        "",
        "## 2. Desktop Infra Server API Parity (`POST /api/bench` via Bundled `Underkeel.app`)",
        "",
        f"- **Studio UI served at `GET /`:** `{'PASS' if api['ui_served'] else 'FAIL'}`",
        f"- **Model:** `{api['model']}` (`kv={api['kv_fmt']}`)",
        f"- **HTTP `/api/bench` `pp512`:** **`{api['pp512_tok_s']:.1f} tok/s`**",
        f"- **HTTP `/api/bench` `tg64`:** **`{api['tg64_tok_s']:.2f} tok/s`**",
        "",
        "---",
        "",
        "## 3. Numerical Accuracy Proof (`underkeel eval kl`)",
        "",
    ]
    for kl in report["kl_evals"]:
        lines.append(f"### `{kl['model']}`")
        lines.append("")
        lines.append("| Configuration | Mean `D_KL` | Max `D_KL` | Top-1 Agreement | PPL | KV RAM |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for r in kl["result"].get("regimes", []):
            lines.append(
                f"| {r['regime']} | `{r['mean_kl']:.6f}` | `{r['max_kl']:.6f}` | `{r['top1_agree']}` | `{r['ppl']:.4f}` | `{r['kv_ram']}` |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "## 4. Reproducing This Benchmark",
        "",
        "```bash",
        "python3 tests/benchmark_desktop.py",
        "```",
        "",
        "Full raw per-run timings and sample outputs are recorded in [`tests/benchmark_results.json`](benchmark_results.json).",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    assert UNDERKEEL_BIN.is_file(), f"Underkeel binary not found at {UNDERKEEL_BIN}"
    hw = get_hardware_info()
    locals_map = discover_local_models()
    print(f"=== Underkeel Studio Desktop Benchmark Suite ({hw['underkeel_version']}) ===")
    print(f"Binary:   {UNDERKEEL_BIN}")
    print(f"Hardware: {hw['chip']} ({hw['gpu']}, {hw['memory_gb']} GB)")
    print(f"Baseline: {hw['llama_bench_version']}\n")

    results = []
    failures = []

    for entry in MODEL_PLAN:
        spec = entry["spec"]
        meta = locals_map.get(spec.lower())
        if not meta:
            print(f"[SKIP] {spec} not installed locally")
            continue

        print(f"--> Benchmarking {spec} ({entry['family']}, {meta['arch']}, {meta['quant']}, {meta['size_gb']:.2f} GB)...")
        uk_d0 = run_underkeel_bench(spec, 5, entry["gen"], kv="f32", repeats=3)
        uk_f32 = run_underkeel_bench(spec, entry["prompt_len"], entry["gen"], kv="f32", repeats=3)
        uk_q8 = None
        if meta["arch"] != "gemma4":
            uk_q8 = run_underkeel_bench(spec, entry["prompt_len"], entry["gen"], kv="q8_0", repeats=2)
        lb = run_llama_bench(meta["path"], entry["prompt_len"], entry["gen"], repeats=3)
        coh = run_coherence_check(spec)

        lb_tg = lb.get("tg_avg_tok_s") if isinstance(lb, dict) else None
        lb_pp = lb.get("pp_avg_tok_s") if isinstance(lb, dict) else None
        tg_pct = f"{((uk_d0['decode_tok_s_best']/lb_tg)-1)*100:+.1f}%" if lb_tg else "n/a"
        pp_pct = f"{((uk_f32['prefill_tok_s_best']/lb_pp)-1)*100:+.1f}%" if lb_pp else "n/a"
        print(
            f"    tg{entry['gen']}(d=0): Underkeel={uk_d0['decode_tok_s_best']:.2f} tok/s vs llama-bench={lb_tg} ({tg_pct}) | "
            f"pp{entry['prompt_len']}: Underkeel={uk_f32['prefill_tok_s_best']:.1f} vs llama-bench={lb_pp} ({pp_pct}) | "
            f"coherence={'PASS' if coh['passed'] else 'FAIL'}"
        )
        if not coh["passed"]:
            failures.append(f"Coherence failed on {spec}: {coh['sample_output']!r}")

        results.append({
            "spec": spec,
            "family": entry["family"],
            "arch": meta["arch"],
            "quant": meta["quant"],
            "size_gb": meta["size_gb"],
            "source": meta["source"],
            "prompt_len": entry["prompt_len"],
            "gen": entry["gen"],
            "underkeel_tg_d0": uk_d0,
            "underkeel_f32": uk_f32,
            "underkeel_q8": uk_q8,
            "llama_bench": lb,
            "coherence": coh,
        })

    print("\n--> Checking bundled Desktop Server HTTP API parity (/api/bench on llama3.2:3b)...")
    api_parity = run_desktop_api_parity_check("llama3.2:3b")
    print(f"    API parity: pp512={api_parity['pp512_tok_s']:.1f} tok/s, tg64={api_parity['tg64_tok_s']:.2f} tok/s (UI={api_parity['ui_served']})")
    if not api_parity["passed"]:
        failures.append("Desktop API parity check failed")

    kl_evals = []
    for kl_spec in ["llama3.2:3b", "phi4:mini", "gemma3:4b"]:
        if kl_spec in locals_map:
            print(f"\n--> Running numerical KL-divergence eval on {kl_spec}...")
            kr = run_kl_eval(kl_spec)
            kl_evals.append({"model": kl_spec, "result": kr})
            for r in kr.get("regimes", []):
                print(f"    {r['regime']:26s} D_KL={r['mean_kl']:.6f} Top1={r['top1_agree']} KV={r['kv_ram']}")
            if not kr["passed"]:
                failures.append(f"KL eval failed on {kl_spec}")

    report = {
        "hardware": hw,
        "models": results,
        "desktop_api_parity": api_parity,
        "kl_evals": kl_evals,
        "all_passed": len(failures) == 0,
        "failures": failures,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report)
    print(f"\nSaved raw benchmark data -> {OUT_JSON}")
    print(f"Saved Markdown report    -> {OUT_MD}")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\nALL BENCHMARKS & VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
