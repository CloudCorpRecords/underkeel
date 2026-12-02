import { spawn, execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

/**
 * Resolve the native `underkeel` binary for this platform.
 * Checks: UNDERKEEL_BIN env -> @reneturcios/underkeel-darwin-arm64 -> monorepo sibling -> cargo target -> PATH.
 */
export function resolveBinary() {
  if (process.env.UNDERKEEL_BIN && existsSync(process.env.UNDERKEEL_BIN)) {
    return process.env.UNDERKEEL_BIN;
  }
  const key = `${process.platform}-${process.arch}`;
  if (key === "darwin-arm64") {
    try {
      const pkgPath = require.resolve("@reneturcios/underkeel-darwin-arm64/package.json");
      const candidate = join(dirname(pkgPath), "bin", "underkeel");
      if (existsSync(candidate)) return candidate;
    } catch {
      // Optional dependency not installed; check local monorepo / cargo paths.
    }
    const localCandidates = [
      join(__dirname, "..", "darwin-arm64", "bin", "underkeel"),
      join(__dirname, "..", "..", "target", "release", "underkeel"),
    ];
    for (const c of localCandidates) {
      if (existsSync(c)) return c;
    }
  }
  return "underkeel";
}

export class Underkeel {
  /**
   * @param {{ baseUrl?: string, child?: import("node:child_process").ChildProcess }} [opts]
   */
  constructor(opts = {}) {
    this.baseUrl = (opts.baseUrl || "http://127.0.0.1:11434").replace(/\/$/, "");
    this._child = opts.child || null;
  }

  /**
   * Spawn a managed local `underkeel serve` daemon and wait until `/health` responds.
   * @param {{ model?: string, host?: string, port?: number, ctx?: number, kv?: "f32" | "f16" | "q8_0", kvF16?: boolean, compact?: boolean, ngram?: number, timeoutMs?: number }} [opts]
   */
  static async start(opts = {}) {
    const host = opts.host || "127.0.0.1";
    const port = opts.port ?? 11434;
    const args = ["serve", "--host", host, "--port", String(port)];
    if (opts.model) args.push("--model", opts.model);
    if (opts.ctx) args.push("--ctx", String(opts.ctx));
    if (opts.kv) args.push("--kv", String(opts.kv));
    else if (opts.kvF16) args.push("--kv-f16");
    if (opts.compact) args.push("--compact");
    if (opts.ngram) args.push("--ngram", String(opts.ngram));

    const bin = resolveBinary();
    const child = spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
    let stderr = "";
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });

    const client = new Underkeel({ baseUrl: `http://${host}:${port}`, child });
    const deadline = Date.now() + (opts.timeoutMs ?? 60_000);
    while (Date.now() < deadline) {
      if (child.exitCode !== null) {
        throw new Error(`underkeel server exited early (${child.exitCode}): ${stderr}`);
      }
      try {
        const res = await fetch(`${client.baseUrl}/health`);
        if (res.ok) return client;
      } catch {
        // Server still loading model / binding port
      }
      await new Promise((r) => setTimeout(r, 150));
    }
    client.stop();
    throw new Error(`Timed out waiting for underkeel server on ${client.baseUrl}: ${stderr}`);
  }

  static list() {
    return execFileSync(resolveBinary(), ["list"], { encoding: "utf8" });
  }

  static pull(model) {
    execFileSync(resolveBinary(), ["pull", model], { stdio: "inherit" });
  }

  stop() {
    if (this._child && !this._child.killed) {
      this._child.kill("SIGTERM");
    }
  }

  async health() {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) throw new Error(`health failed: ${res.status}`);
    return res.json();
  }

  async models() {
    const res = await fetch(`${this.baseUrl}/v1/models`);
    if (!res.ok) throw new Error(`models failed: ${res.status}`);
    return res.json();
  }

  async chat({
    model = "",
    messages,
    temperature = 0.0,
    topP = 0.95,
    topK = 40,
    maxTokens = 512,
    thinking = false,
    stop,
    tools,
    toolChoice,
    responseFormat,
    autoCompact,
  }) {
    const body = {
      model,
      messages,
      temperature,
      top_p: topP,
      top_k: topK,
      max_tokens: maxTokens,
      thinking,
      stop,
      stream: false,
    };
    if (tools !== undefined) body.tools = tools;
    if (toolChoice !== undefined) body.tool_choice = toolChoice;
    if (responseFormat !== undefined) body.response_format = responseFormat;
    if (autoCompact !== undefined) body.auto_compact = autoCompact;

    const res = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`chat failed (${res.status}): ${await res.text()}`);
    return res.json();
  }

  async *chatStream({
    model = "",
    messages,
    temperature = 0.0,
    topP = 0.95,
    topK = 40,
    maxTokens = 512,
    thinking = false,
    stop,
    tools,
    toolChoice,
    responseFormat,
    autoCompact,
  }) {
    const body = {
      model,
      messages,
      temperature,
      top_p: topP,
      top_k: topK,
      max_tokens: maxTokens,
      thinking,
      stop,
      stream: true,
    };
    if (tools !== undefined) body.tools = tools;
    if (toolChoice !== undefined) body.tool_choice = toolChoice;
    if (responseFormat !== undefined) body.response_format = responseFormat;
    if (autoCompact !== undefined) body.auto_compact = autoCompact;

    const res = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok || !res.body) {
      throw new Error(`chatStream failed (${res.status}): ${await res.text()}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") return;
          const parsed = JSON.parse(payload);
          const choice = parsed.choices?.[0];
          yield {
            content: choice?.delta?.content ?? "",
            toolCalls: choice?.delta?.tool_calls ?? null,
            finishReason: choice?.finish_reason ?? null,
            usage: parsed.usage ?? null,
            raw: parsed,
          };
        }
      }
    }
  }

  async generate({ model = "", prompt, temperature = 0.0, maxTokens = 256, stop }) {
    const res = await fetch(`${this.baseUrl}/v1/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        prompt,
        temperature,
        max_tokens: maxTokens,
        stop,
        stream: false,
      }),
    });
    if (!res.ok) throw new Error(`generate failed (${res.status}): ${await res.text()}`);
    return res.json();
  }
}

export default Underkeel;
