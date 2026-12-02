#!/usr/bin/env node
/**
 * Underkeel (Keel CUDA PTX) vs Ollama (CUDA) vs LM Studio (CUDA)
 * Sequential, uncontended, apples-to-apples benchmark on identical GGUF files.
 *
 * Usage: node tests/benchmark_3way_cuda.mjs
 */

import { spawn, execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const HOME = os.homedir();
const UNDERKEEL_BIN = path.resolve("target/release/underkeel.exe");

const MODELS = [
  {
    id: "qwen3:0.6b",
    gguf: path.join(HOME, ".underkeel/models/Qwen3-0.6B-Q8_0.gguf"),
    ollamaName: "uk-bench-qwen3-0.6b",
    lmsKey: null,
  },
  {
    id: "llama3.2:3b",
    gguf: path.join(HOME, ".underkeel/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
    ollamaName: "uk-bench-llama32-3b",
    lmsKey: null,
  },
  {
    id: "gemma4:12b",
    gguf: path.join(HOME, ".lmstudio/models/lmstudio-community/gemma-4-12B-it-QAT-GGUF/gemma-4-12B-it-QAT-Q4_0.gguf"),
    ollamaName: "uk-bench-gemma4-12b",
    lmsKey: "google/gemma-4-12b-qat",
  },
];

const PROMPT = "Explain the key architectural differences between unified memory GPUs and discrete GDDR6 GPUs for local LLM inference in a clear technical paragraph.";
const MAX_TOKENS = 128;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function gpuMemMiB() {
  try {
    const out = execSync("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", { encoding: "utf8" });
    return parseInt(out.trim().split("\n")[0], 10) || 0;
  } catch {
    return 0;
  }
}

async function waitForHttp(url, timeoutMs = 60000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return true;
    } catch {}
    await sleep(300);
  }
  return false;
}

/** Measure OpenAI SSE streaming chat completion: TTFT, decode tok/s, total tokens, text snippet */
async function benchOpenAISSE(baseUrl, model, runs = 2) {
  let best = null;
  for (let run = 0; run < runs; run++) {
    const t0 = performance.now();
    let tFirst = null;
    let tokens = 0;
    let text = "";
    const res = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        stream: true,
        temperature: 0.0,
        max_tokens: MAX_TOKENS,
        messages: [{ role: "user", content: PROMPT }],
      }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const obj = JSON.parse(payload);
          const delta = obj.choices?.[0]?.delta?.content;
          if (delta) {
            if (tFirst === null) tFirst = performance.now();
            tokens++;
            text += delta;
          }
        } catch {}
      }
    }
    const tEnd = performance.now();
    const ttftMs = tFirst !== null ? tFirst - t0 : tEnd - t0;
    const decodeMs = tFirst !== null ? Math.max(1, tEnd - tFirst) : Math.max(1, tEnd - t0);
    const decodeTokS = tokens > 1 ? ((tokens - 1) / decodeMs) * 1000 : (tokens / decodeMs) * 1000;
    const vramMiB = gpuMemMiB();
    const rec = {
      tokens,
      ttft_ms: Number(ttftMs.toFixed(1)),
      decode_tok_s: Number(decodeTokS.toFixed(2)),
      vram_mib: vramMiB,
      snippet: text.replace(/\s+/g, " ").slice(0, 90),
    };
    if (!best || rec.decode_tok_s > best.decode_tok_s) best = rec;
  }
  return best;
}

/** Measure Ollama native /api/generate (reports exact eval_count & eval_duration from Ollama!) */
async function benchOllamaNative(baseUrl, model, runs = 2) {
  let best = null;
  for (let run = 0; run < runs; run++) {
    const res = await fetch(`${baseUrl}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        prompt: PROMPT,
        stream: false,
        options: { temperature: 0.0, num_predict: MAX_TOKENS, num_ctx: 4096 },
      }),
    });
    if (!res.ok) throw new Error(`Ollama HTTP ${res.status}: ${await res.text()}`);
    const obj = await res.json();
    const evalTok = obj.eval_count || 0;
    const evalS = (obj.eval_duration || 1) / 1e9;
    const promptS = (obj.prompt_eval_duration || 1) / 1e9;
    const rec = {
      tokens: evalTok,
      ttft_ms: Number((promptS * 1000).toFixed(1)),
      decode_tok_s: Number((evalTok / evalS).toFixed(2)),
      vram_mib: gpuMemMiB(),
      snippet: (obj.response || "").replace(/\s+/g, " ").slice(0, 90),
    };
    if (!best || rec.decode_tok_s > best.decode_tok_s) best = rec;
  }
  return best;
}

async function runUnderkeelBench(results) {
  console.log("\n=== [1/3] Benchmarking Underkeel (Keel CUDA PTX) ===");
  for (const m of MODELS) {
    if (!fs.existsSync(m.gguf)) continue;
    const kv = m.id === "gemma4:12b" ? "f16" : "q8_0";
    const proc = spawn(UNDERKEEL_BIN, [
      "serve", "--host", "127.0.0.1", "--port", "11434",
      "--model", m.id, "--ctx", "16384", "--kv", kv,
    ], { stdio: "ignore" });
    try {
      const ok = await waitForHttp("http://127.0.0.1:11434/api/status", 60000);
      if (!ok) throw new Error("Underkeel server failed to start");
      // Wait for model preload to finish
      for (let i = 0; i < 120; i++) {
        const st = await (await fetch("http://127.0.0.1:11434/api/status")).json();
        if (st.loaded_model && !st.loading_model) break;
        await sleep(500);
      }
      const r = await benchOpenAISSE("http://127.0.0.1:11434", m.id, 2);
      results[m.id].underkeel = r;
      console.log(`  Underkeel | ${m.id.padEnd(12)} | ${r.decode_tok_s.toFixed(2)} tok/s | TTFT ${r.ttft_ms}ms | VRAM ${r.vram_mib} MiB | "${r.snippet}"`);
    } catch (e) {
      console.error(`  Underkeel | ${m.id} FAILED: ${e.message}`);
    } finally {
      proc.kill();
      await sleep(1500);
    }
  }
}

async function runOllamaBench(results) {
  console.log("\n=== [2/3] Benchmarking Ollama (CUDA) ===");
  const env = { ...process.env, OLLAMA_HOST: "127.0.0.1:11435", OLLAMA_KEEP_ALIVE: "30s" };
  const proc = spawn("ollama", ["serve"], { env, stdio: "ignore" });
  try {
    const ok = await waitForHttp("http://127.0.0.1:11435/api/tags", 30000);
    if (!ok) throw new Error("Ollama serve failed to start");

    for (const m of MODELS) {
      if (!fs.existsSync(m.gguf)) continue;
      // Import exact same GGUF via Modelfile
      const mf = path.join(os.tmpdir(), `Modelfile.${m.ollamaName}`);
      fs.writeFileSync(mf, `FROM ${m.gguf}\n`);
      try {
        execSync(`ollama create ${m.ollamaName} -f "${mf}"`, { env, stdio: "pipe", timeout: 120000 });
        const r = await benchOllamaNative("http://127.0.0.1:11435", m.ollamaName, 2);
        results[m.id].ollama = r;
        console.log(`  Ollama    | ${m.id.padEnd(12)} | ${r.decode_tok_s.toFixed(2)} tok/s | TTFT ${r.ttft_ms}ms | VRAM ${r.vram_mib} MiB | "${r.snippet}"`);
        // Unload model before next
        await fetch("http://127.0.0.1:11435/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: m.ollamaName, keep_alive: 0 }),
        }).catch(() => {});
        await sleep(1500);
      } catch (e) {
        console.error(`  Ollama    | ${m.id} FAILED: ${e.message}`);
      }
    }
  } finally {
    proc.kill();
    await sleep(1500);
  }
}

async function runLmStudioBench(results) {
  console.log("\n=== [3/3] Benchmarking LM Studio (CUDA) ===");
  try {
    execSync("lms server start --port 1234", { stdio: "pipe", timeout: 30000 });
    await sleep(2000);
    // Test every model LM Studio has available (gemma-4-12b-qat is already installed!)
    for (const m of MODELS) {
      if (!m.lmsKey) continue;
      try {
        execSync("lms unload --all", { stdio: "pipe", timeout: 15000 });
        execSync(`lms load ${m.lmsKey} --gpu max --context-length 4096 --yes`, { stdio: "pipe", timeout: 90000 });
        await sleep(1000);
        const r = await benchOpenAISSE("http://127.0.0.1:1234", m.lmsKey, 2);
        results[m.id].lmstudio = r;
        console.log(`  LM Studio | ${m.id.padEnd(12)} | ${r.decode_tok_s.toFixed(2)} tok/s | TTFT ${r.ttft_ms}ms | VRAM ${r.vram_mib} MiB | "${r.snippet}"`);
      } catch (e) {
        console.error(`  LM Studio | ${m.id} FAILED: ${e.message}`);
      }
    }
  } catch (e) {
    console.error(`  LM Studio server failed: ${e.message}`);
  } finally {
    try { execSync("lms unload --all", { stdio: "pipe", timeout: 15000 }); } catch {}
    try { execSync("lms server stop", { stdio: "pipe", timeout: 15000 }); } catch {}
  }
}

async function main() {
  const results = {};
  for (const m of MODELS) results[m.id] = {};
  await runUnderkeelBench(results);
  await runOllamaBench(results);
  await runLmStudioBench(results);
  fs.writeFileSync("tests/benchmark_3way_cuda.json", JSON.stringify(results, null, 2));
  console.log("\nSaved tests/benchmark_3way_cuda.json");
}

main().catch((e) => { console.error(e); process.exit(1); });
