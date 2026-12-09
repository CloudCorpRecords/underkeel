//! Zero-dependency local AI infrastructure server for Underkeel & Underkeel Studio.
//!
//! Exposes:
//! - Embedded Underkeel Studio UI (`GET /`)
//! - OpenAI-compatible API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`)
//! - Ollama-compatible API (`/api/chat`, `/api/generate`, `/api/tags`)
//! - Seamless Desktop/Studio Management API (`/api/status`, `/api/models`, `/api/models/load`,
//!   `/api/models/unload`, `/api/catalog`, `/api/hf/search`, `/api/hf/files`, `/api/pull`,
//!   `/api/import`, `/api/compact`, `/api/kv/reset`, `/api/bench`, `/api/logs`)
//!
//! Telemetry and catalog/search/import/download routes never contend on the GPU engine lock,
//! keeping the Desktop UI instantaneous even while streaming or loading large models.

use crate::core::KvFmt;
use crate::engine::{GenerateOptions, UnderkeelEngine};
use crate::registry::{
    import_local_gguf, list_hf_gguf_files, list_local_models, pull_model_with_progress,
    resolve_local, search_hf_gguf, LocalModel, PullProgress, ALIASES,
};
use crate::sampler::SamplingParams;
use crate::tokenizer::{inject_tools_prompt, parse_tool_calls, tool_names_from_defs, ChatMessage};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const STUDIO_HTML: &str = include_str!("ui.html");
const MAX_LOGS: usize = 120;

struct EngineSlot {
    engine: Option<UnderkeelEngine>,
    max_ctx: usize,
    kv_fmt: KvFmt,
    ngram_k: Option<usize>,
}

#[derive(Clone)]
struct RequestLog {
    ts: u64,
    method: String,
    path: String,
    status: u16,
    ms: f64,
    model: String,
    tokens: usize,
    tok_s: f64,
}

struct Telemetry {
    host: String,
    port: u16,
    loaded_model: Option<String>,
    loaded_path: Option<String>,
    execution_path: Option<String>,
    arch: Option<String>,
    quant: Option<String>,
    weight_bytes: u64,
    kv_fmt: String,
    kv_pos: usize,
    max_ctx: usize,
    kv_shifts: usize,
    prefix_hits: usize,
    ngram_k: Option<usize>,
    last_tok_s: f64,
    last_prefill_ms: f64,
    busy: bool,
    loading_model: Option<String>,
    active_pull: Option<PullProgress>,
    logs: VecDeque<RequestLog>,
}

impl Telemetry {
    fn sync_from_engine(&mut self, eng: &UnderkeelEngine, ngram_k: Option<usize>) {
        self.loaded_model = Some(eng.model_name.clone());
        self.loaded_path = Some(eng.model_path.to_string_lossy().to_string());
        self.execution_path = Some(eng.execution_path().to_string());
        self.arch = Some(eng.arch.clone());
        self.quant = Some(eng.quant());
        self.weight_bytes = eng.weight_bytes;
        self.kv_fmt = eng.kv_fmt_str().to_string();
        self.kv_pos = eng.kv_pos();
        self.max_ctx = eng.max_ctx;
        self.kv_shifts = eng.kv_shifts();
        self.prefix_hits = eng.last_prefix_hits();
        self.ngram_k = ngram_k;
    }

    fn clear_engine(&mut self) {
        self.loaded_model = None;
        self.loaded_path = None;
        self.execution_path = None;
        self.arch = None;
        self.quant = None;
        self.weight_bytes = 0;
        self.kv_pos = 0;
        self.kv_shifts = 0;
        self.prefix_hits = 0;
        self.last_tok_s = 0.0;
        self.last_prefill_ms = 0.0;
    }

    fn push_log(&mut self, entry: RequestLog) {
        if self.logs.len() >= MAX_LOGS {
            self.logs.pop_back();
        }
        self.logs.push_front(entry);
    }

    fn to_json(&self) -> Value {
        let base = format!("http://{}:{}", self.host, self.port);
        let pull_json = self.active_pull.as_ref().map(|p| {
            json!({
                "spec": p.spec,
                "filename": p.filename,
                "downloaded_bytes": p.downloaded_bytes,
                "total_bytes": p.total_bytes,
                "percent": p.percent,
                "speed_mbps": p.speed_mbps,
                "status": p.status,
            })
        });
        let (gpu_name, gpu_backend) = {
            #[cfg(target_os = "macos")]
            {
                ("Apple Silicon Metal".to_string(), "metal")
            }
            #[cfg(not(target_os = "macos"))]
            {
                let name = crate::cuda_driver::query_device_info(0)
                    .map(|d| format!("{} (CUDA PTX)", d.name))
                    .unwrap_or_else(|_| "CPU Fallback".to_string());
                (name, "cuda")
            }
        };
        json!({
            "ok": true,
            "engine": "underkeel",
            "version": env!("CARGO_PKG_VERSION"),
            "gpu_name": gpu_name,
            "gpu_backend": gpu_backend,
            "host": self.host,
            "port": self.port,
            "ui_url": format!("{base}/"),
            "openai_base": format!("{base}/v1"),
            "ollama_base": format!("{base}/api"),
            "loaded_model": self.loaded_model,
            "loaded_path": self.loaded_path,
            "execution_path": self.execution_path,
            "arch": self.arch,
            "quant": self.quant,
            "weight_bytes": self.weight_bytes,
            "kv_fmt": self.kv_fmt,
            "kv_pos": self.kv_pos,
            "max_ctx": self.max_ctx,
            "kv_shifts": self.kv_shifts,
            "prefix_hits": self.prefix_hits,
            "ngram_k": self.ngram_k,
            "last_tok_s": self.last_tok_s,
            "last_prefill_ms": self.last_prefill_ms,
            "busy": self.busy,
            "loading_model": self.loading_model,
            "active_pull": pull_json,
        })
    }
}

struct SharedServer {
    slot: Mutex<EngineSlot>,
    telemetry: Mutex<Telemetry>,
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn kv_fmt_str(f: KvFmt) -> &'static str {
    match f {
        KvFmt::F32 => "f32",
        KvFmt::F16 => "f16",
        KvFmt::Q8_0 => "q8_0",
    }
}

fn model_to_json(
    m: &LocalModel,
    loaded_name: Option<&str>,
    loaded_path: Option<&str>,
    execution_path: Option<&str>,
) -> Value {
    let p_str = m.path.to_string_lossy().to_string();
    let is_loaded = loaded_name
        .map(|ln| ln.eq_ignore_ascii_case(&m.name))
        .unwrap_or(false)
        || loaded_path.map(|lp| lp == p_str).unwrap_or(false);
    json!({
        "name": m.name,
        "path": p_str,
        "size_bytes": m.size_bytes,
        "source": m.source,
        "arch": m.arch,
        "quant": m.quant,
        "ctx_len": m.ctx_len,
        "loaded": is_loaded,
        "execution_path": if is_loaded { execution_path } else { None },
    })
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(raw_target: &str, key: &str) -> Option<String> {
    let query = raw_target.split_once('?')?.1;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == key {
            return Some(url_decode(v));
        }
    }
    None
}

fn ensure_model<'a>(
    slot: &'a mut EngineSlot,
    telemetry: &Mutex<Telemetry>,
    requested: &str,
) -> Result<&'a mut UnderkeelEngine, String> {
    let want = if requested.is_empty() {
        if let Some(ref eng) = slot.engine {
            eng.model_name.clone()
        } else {
            list_local_models()
                .first()
                .map(|m| m.name.clone())
                .ok_or_else(|| {
                    "No local GGUF models found. Import a .gguf file or pull a model in Underkeel Studio.".to_string()
                })?
        }
    } else {
        requested.to_string()
    };

    let need_load = match &slot.engine {
        Some(eng) => {
            !eng.model_name.eq_ignore_ascii_case(&want)
                && eng.model_path.to_string_lossy() != want
        }
        None => true,
    };
    if need_load {
        let path = resolve_local(&want).ok_or_else(|| {
            format!("Model '{want}' not found locally. Pull it from Models & Hub or pass a .gguf path.")
        })?;
        if let Ok(mut t) = telemetry.lock() {
            t.loading_model = Some(want.clone());
        }
        // Drop previous engine first to release Metal unified memory before allocating the next one.
        slot.engine = None;
        eprintln!(
            "[underkeel] loading model '{want}' (ctx={}, kv={}) from {}",
            slot.max_ctx,
            kv_fmt_str(slot.kv_fmt),
            path.display()
        );
        let res = UnderkeelEngine::load_with_kv(&path, &want, slot.max_ctx, slot.kv_fmt);
        if let Ok(mut t) = telemetry.lock() {
            t.loading_model = None;
        }
        let eng = res.map_err(|e| format!("Failed to load model '{want}': {e}"))?;
        if let Ok(mut t) = telemetry.lock() {
            t.sync_from_engine(&eng, slot.ngram_k);
        }
        slot.engine = Some(eng);
    }
    Ok(slot.engine.as_mut().unwrap())
}

fn write_html(stream: &mut TcpStream, body: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_json(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream, content_type: &str) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_chunk(stream: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn end_chunks(stream: &mut TcpStream) {
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
}

fn parse_opts(req: &Value, default_ngram: Option<usize>) -> GenerateOptions {
    let max_tokens = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .or_else(|| req.get("options").and_then(|o| o.get("num_predict")))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(512);
    let temperature = req
        .get("temperature")
        .or_else(|| req.get("options").and_then(|o| o.get("temperature")))
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.0);
    let top_p = req
        .get("top_p")
        .or_else(|| req.get("options").and_then(|o| o.get("top_p")))
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.95);
    let top_k = req
        .get("top_k")
        .or_else(|| req.get("options").and_then(|o| o.get("top_k")))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(40);
    let min_p = req
        .get("min_p")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.05);
    let repeat_penalty = req
        .get("repeat_penalty")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(1.0);
    let seed = req
        .get("seed")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(unix_ts);
    let thinking = req
        .get("thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            req.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(false);
    let ngram_k = match req.get("ngram") {
        Some(Value::Number(n)) => n.as_u64().map(|x| x as usize).filter(|&x| x >= 2),
        Some(Value::Null) => default_ngram,
        _ => default_ngram,
    };
    let mut stop_strings = Vec::new();
    if let Some(st) = req.get("stop") {
        if let Some(s) = st.as_str() {
            stop_strings.push(s.to_string());
        } else if let Some(arr) = st.as_array() {
            for v in arr {
                if let Some(s) = v.as_str() {
                    stop_strings.push(s.to_string());
                }
            }
        }
    }
    let default_compact = std::env::var("UNDERKEEL_AUTO_COMPACT")
        .map(|v| v != "0" && v != "off")
        .unwrap_or(false);
    let auto_compact = req
        .get("auto_compact")
        .and_then(|v| v.as_bool())
        .unwrap_or(default_compact);
    let rf_type = req
        .get("response_format")
        .and_then(|rf| rf.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let json_mode = matches!(rf_type, "json_object" | "json_schema")
        || req.get("format").and_then(|v| v.as_str()) == Some("json");
    GenerateOptions {
        max_tokens,
        sampling: SamplingParams {
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            repeat_last_n: 64,
            seed,
        },
        thinking,
        ngram_k,
        stop_strings,
        auto_compact,
        json_mode,
    }
}

fn parse_messages(req: &Value) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let mut content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if role == "assistant" {
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        if let Some(f) = tc.get("function") {
                            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let args_raw = f.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                            let args_val: Value =
                                serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                            if !content.is_empty() {
                                content.push('\n');
                            }
                            content.push_str(&format!(
                                "<tool_call>\n{}\n</tool_call>",
                                json!({"name": name, "arguments": args_val})
                            ));
                        }
                    }
                }
            } else if role == "tool" {
                let tname = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if !content.contains("<tool_response>") {
                    if tname.is_empty() {
                        content = format!("<tool_response>\n{content}\n</tool_response>");
                    } else {
                        content = format!("<tool_response name=\"{tname}\">\n{content}\n</tool_response>");
                    }
                }
            }
            out.push(ChatMessage { role, content });
        }
    }
    if let Some(schema) = req
        .get("response_format")
        .and_then(|rf| rf.get("json_schema"))
        .and_then(|js| js.get("schema"))
    {
        let hint = format!(
            "Respond strictly with a single valid JSON object conforming to this JSON schema:\n{}",
            schema
        );
        if let Some(first) = out.first_mut() {
            if first.role == "system" {
                if !first.content.is_empty() {
                    first.content.push_str("\n\n");
                }
                first.content.push_str(&hint);
                return out;
            }
        }
        out.insert(0, ChatMessage { role: "system".into(), content: hint });
    }
    out
}

/// Find the longest suffix of `s` that is a proper prefix of `tag`.
fn pending_tag_prefix_len(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.is_char_boundary(s.len() - k) && &s[s.len() - k..] == &tag[..k] {
            return k;
        }
    }
    0
}

// ---- Per-request telemetry record (TELEMETRY-SPEC section 2, slice 1) ----
// The engine only emits the record: one JSON line appended to requests.jsonl
// in the serve log directory, plus the same record in the response body or
// final streaming frame. Appending must never fail or slow the request path,
// so every error on the write side is swallowed silently.

fn server_hostname() -> String {
    static HOST: OnceLock<String> = OnceLock::new();
    HOST.get_or_init(|| {
        std::process::Command::new("hostname")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_string())
    })
    .clone()
}

fn new_request_id() -> String {
    let mut b = [0u8; 16];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .is_ok();
    if !ok {
        let n = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        b.copy_from_slice(&(n.to_le_bytes()));
        b[8..].copy_from_slice(&(std::process::id() as u64).to_le_bytes()[..8]);
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15]
    )
}

/// ISO 8601 UTC timestamp (with Z designator) for `t`.
fn iso8601_utc(t: SystemTime) -> String {
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    // Civil-from-days conversion (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year,
        m,
        d,
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

fn telemetry_log_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("UNDERKEEL_TELEMETRY_LOG") {
        if !p.is_empty() {
            return std::path::PathBuf::from(p);
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return std::path::PathBuf::from(home).join("Library/Logs/Underkeel/requests.jsonl");
        }
    }
    std::path::PathBuf::from("requests.jsonl")
}

/// Client identity for one request, resolved from headers or body fields.
struct ReqCtx {
    request_id: String,
    client: String,
    client_device: String,
    ts: String,
    t_start: Instant,
}

impl ReqCtx {
    fn build_record(
        &self,
        endpoint: &str,
        model: &str,
        model_quant: &str,
        prompt_tokens: Option<usize>,
        cached_tokens: Option<usize>,
        prefill_ms: Option<f64>,
        decode_tps: Option<f64>,
        output_tokens: usize,
        ttft_ms: Option<f64>,
        finish_reason: &str,
        error: Option<&str>,
    ) -> Value {
        let fresh_tokens = match (prompt_tokens, cached_tokens) {
            (Some(p), Some(c)) => Some(p.saturating_sub(c)),
            _ => None,
        };
        json!({
            "ts": self.ts,
            "request_id": self.request_id,
            "client": self.client,
            "client_device": self.client_device,
            "server_device": server_hostname(),
            "route": "local_engine",
            "provider": "underkeel",
            "engine_version": format!("underkeel {}", env!("CARGO_PKG_VERSION")),
            "model": model,
            "model_quant": model_quant,
            "endpoint": endpoint,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "fresh_tokens": fresh_tokens,
            "ttft_ms": ttft_ms,
            "prefill_ms": prefill_ms,
            "decode_tps": decode_tps,
            "output_tokens": output_tokens,
            "total_ms": self.t_start.elapsed().as_secs_f64() * 1e3,
            "queue_ms": Value::Null,
            "finish_reason": finish_reason,
            "error": error,
        })
    }
}

/// Append the record as one JSON line; skip silently on any error.
fn emit_request_record(record: &Value) {
    let path = telemetry_log_path();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = writeln!(f, "{record}");
    }
}

/// Map engine finish reasons onto the spec enum.
fn spec_finish_reason(raw: &str) -> &'static str {
    match raw {
        "length" => "length",
        "error" => "error",
        "cancelled" => "cancelled",
        "timeout" => "timeout",
        _ => "stop",
    }
}

fn log_request(
    shared: &SharedServer,
    method: &str,
    path: &str,
    status: u16,
    t0: Instant,
    model: &str,
    tokens: usize,
    tok_s: f64,
) {
    if let Ok(mut t) = shared.telemetry.lock() {
        t.push_log(RequestLog {
            ts: unix_ts(),
            method: method.to_string(),
            path: path.to_string(),
            status,
            ms: t0.elapsed().as_secs_f64() * 1e3,
            model: model.to_string(),
            tokens,
            tok_s,
        });
    }
}

fn handle_client(mut stream: TcpStream, shared: Arc<SharedServer>) {
    let t_req = Instant::now();
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let raw_target = parts[1];
    let path = raw_target.split('?').next().unwrap_or(raw_target);

    let mut content_length: usize = 0;
    let mut hdr_request_id: Option<String> = None;
    let mut hdr_client: Option<String> = None;
    let mut hdr_client_device: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let v = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("x-request-id") && !v.is_empty() {
                hdr_request_id = Some(v.to_string());
            } else if k.eq_ignore_ascii_case("x-client") && !v.is_empty() {
                hdr_client = Some(v.to_string());
            } else if k.eq_ignore_ascii_case("x-client-device") && !v.is_empty() {
                hdr_client_device = Some(v.to_string());
            }
        }
    }
    // Resolve the per-request telemetry context: a client-sent request id
    // (header wins over the JSON body field) is echoed; otherwise the server
    // generates one. Client identity stays "unknown" when not provided.
    let req_ctx = |req: &Value| ReqCtx {
        request_id: hdr_request_id
            .clone()
            .or_else(|| {
                req.get("request_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(new_request_id),
        client: hdr_client
            .clone()
            .or_else(|| {
                req.get("client")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(|| "unknown".to_string()),
        client_device: hdr_client_device
            .clone()
            .or_else(|| {
                req.get("client_device")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(|| "unknown".to_string()),
        ts: iso8601_utc(SystemTime::now()),
        t_start: t_req,
    };

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_json(&mut stream, "400 Bad Request", &json!({"error": "incomplete body"}));
        return;
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_html(&mut stream, STUDIO_HTML);
        }
        ("GET", "/health") => {
            let (loaded, port) = shared
                .telemetry
                .lock()
                .map(|t| (t.loaded_model.clone(), t.port))
                .unwrap_or((None, 11434));
            write_json(
                &mut stream,
                "200 OK",
                &json!({
                    "status": "ok",
                    "engine": "underkeel",
                    "version": env!("CARGO_PKG_VERSION"),
                    "loaded_model": loaded,
                    "port": port
                }),
            );
        }
        ("GET", "/api/status") => {
            let body = shared
                .telemetry
                .lock()
                .map(|t| t.to_json())
                .unwrap_or_else(|_| json!({"ok": false}));
            write_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/api/models") => {
            let (loaded_name, loaded_path, exec_path) = shared
                .telemetry
                .lock()
                .map(|t| (t.loaded_model.clone(), t.loaded_path.clone(), t.execution_path.clone()))
                .unwrap_or((None, None, None));
            let models: Vec<Value> = list_local_models()
                .iter()
                .map(|m| model_to_json(m, loaded_name.as_deref(), loaded_path.as_deref(), exec_path.as_deref()))
                .collect();
            write_json(&mut stream, "200 OK", &json!({ "models": models }));
        }
        ("GET", "/api/catalog") => {
            let locals = list_local_models();
            let items: Vec<Value> = ALIASES
                .iter()
                .map(|a| {
                    let installed = locals.iter().any(|m| {
                        m.name.eq_ignore_ascii_case(a.name)
                            || m.path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .map(|f| f.eq_ignore_ascii_case(a.filename))
                                .unwrap_or(false)
                    });
                    json!({
                        "name": a.name,
                        "family": a.family,
                        "hf_repo": a.hf_repo,
                        "filename": a.filename,
                        "quant": a.quant,
                        "size_gb": a.size_gb,
                        "recommended_ram_gb": a.recommended_ram_gb,
                        "description": a.description,
                        "installed": installed,
                    })
                })
                .collect();
            write_json(&mut stream, "200 OK", &json!({ "catalog": items }));
        }
        ("GET", "/api/hf/search") => {
            let q = query_param(raw_target, "q").unwrap_or_default();
            let limit = query_param(raw_target, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12);
            if q.trim().is_empty() {
                write_json(&mut stream, "200 OK", &json!({ "models": [] }));
                return;
            }
            match search_hf_gguf(&q, limit) {
                Ok(v) => {
                    write_json(&mut stream, "200 OK", &v);
                    log_request(&shared, method, path, 200, t_req, &q, 0, 0.0);
                }
                Err(e) => {
                    write_json(&mut stream, "502 Bad Gateway", &json!({ "error": e }));
                    log_request(&shared, method, path, 502, t_req, &q, 0, 0.0);
                }
            }
        }
        ("GET", "/api/hf/files") => {
            let repo = query_param(raw_target, "repo").unwrap_or_default();
            if repo.trim().is_empty() {
                write_json(&mut stream, "400 Bad Request", &json!({ "error": "repo parameter required" }));
                return;
            }
            match list_hf_gguf_files(&repo) {
                Ok(v) => write_json(&mut stream, "200 OK", &v),
                Err(e) => write_json(&mut stream, "502 Bad Gateway", &json!({ "error": e })),
            }
        }
        ("POST", "/api/import") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let path_str = req.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
            let copy_file = req.get("copy").and_then(|v| v.as_bool()).unwrap_or(false);
            if path_str.is_empty() {
                write_json(&mut stream, "400 Bad Request", &json!({"error": "path is required"}));
                return;
            }
            // Expand leading ~/ cleanly
            let expanded = if let Some(rest) = path_str.strip_prefix("~/") {
                crate::registry::home_dir().join(rest)
            } else {
                Path::new(path_str).to_path_buf()
            };
            match import_local_gguf(&expanded, copy_file) {
                Ok(m) => {
                    let (ln, lp, ep) = shared
                        .telemetry
                        .lock()
                        .map(|t| (t.loaded_model.clone(), t.loaded_path.clone(), t.execution_path.clone()))
                        .unwrap_or((None, None, None));
                    let mj = model_to_json(&m, ln.as_deref(), lp.as_deref(), ep.as_deref());
                    log_request(&shared, method, path, 200, t_req, &m.name, 0, 0.0);
                    write_json(&mut stream, "200 OK", &json!({ "ok": true, "model": mj }));
                }
                Err(e) => {
                    log_request(&shared, method, path, 400, t_req, path_str, 0, 0.0);
                    write_json(&mut stream, "400 Bad Request", &json!({ "ok": false, "error": e.to_string() }));
                }
            }
        }
        ("POST", "/api/pull") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let spec = req
                .get("model")
                .or_else(|| req.get("spec"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if spec.is_empty() {
                write_json(&mut stream, "400 Bad Request", &json!({"error": "model spec required"}));
                return;
            }
            if write_sse_headers(&mut stream, "text/event-stream").is_err() {
                return;
            }
            let pull_res = pull_model_with_progress(&spec, |prog| {
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.active_pull = Some(prog.clone());
                }
                let ev = json!({
                    "spec": prog.spec,
                    "filename": prog.filename,
                    "downloaded_bytes": prog.downloaded_bytes,
                    "total_bytes": prog.total_bytes,
                    "percent": prog.percent,
                    "speed_mbps": prog.speed_mbps,
                    "status": prog.status,
                });
                write_chunk(&mut stream, format!("data: {}\n\n", ev).as_bytes()).is_ok()
            });
            if let Ok(mut t) = shared.telemetry.lock() {
                t.active_pull = None;
            }
            match pull_res {
                Ok(saved_path) => {
                    let locals = list_local_models();
                    let found = locals.iter().find(|m| m.path == saved_path);
                    let mj = found.map(|m| model_to_json(m, None, None, None));
                    let fin = json!({
                        "status": "complete",
                        "spec": spec,
                        "path": saved_path.to_string_lossy(),
                        "model": mj,
                    });
                    let _ = write_chunk(&mut stream, format!("data: {}\n\n", fin).as_bytes());
                    log_request(&shared, method, path, 200, t_req, &spec, 0, 0.0);
                }
                Err(e) => {
                    let err_ev = json!({ "status": "error", "spec": spec, "error": e.to_string() });
                    let _ = write_chunk(&mut stream, format!("data: {}\n\n", err_ev).as_bytes());
                    log_request(&shared, method, path, 500, t_req, &spec, 0, 0.0);
                }
            }
            end_chunks(&mut stream);
        }
        ("POST", "/api/models/load") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
            if model_req.is_empty() {
                write_json(&mut stream, "400 Bad Request", &json!({"error": "model is required"}));
                return;
            }
            let Some(model_path) = resolve_local(&model_req) else {
                write_json(
                    &mut stream,
                    "404 Not Found",
                    &json!({"ok": false, "error": format!("Model '{model_req}' not found locally")}),
                );
                return;
            };

            let mut slot = shared.slot.lock().unwrap();
            let req_ctx = req
                .get("ctx")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).clamp(256, 131072))
                .unwrap_or(slot.max_ctx);
            let req_kv = req
                .get("kv")
                .and_then(|v| v.as_str())
                .and_then(KvFmt::parse)
                .unwrap_or(slot.kv_fmt);
            let req_ngram = match req.get("ngram") {
                Some(Value::Number(n)) => n.as_u64().map(|x| x as usize).filter(|&x| x >= 2),
                Some(Value::Null) => None,
                Some(Value::Bool(false)) => None,
                _ => slot.ngram_k,
            };

            let already_same = slot.engine.as_ref().map(|e| {
                (e.model_name.eq_ignore_ascii_case(&model_req) || e.model_path == model_path)
                    && e.max_ctx == req_ctx
                    && e.kv_fmt == req_kv
            }).unwrap_or(false);

            slot.max_ctx = req_ctx;
            slot.kv_fmt = req_kv;
            slot.ngram_k = req_ngram;

            if !already_same {
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.loading_model = Some(model_req.clone());
                    t.busy = true;
                }
                // Release old GPU arena before allocating the new model.
                slot.engine = None;
                eprintln!(
                    "[underkeel] loading '{model_req}' (ctx={req_ctx}, kv={}) from {}",
                    kv_fmt_str(req_kv),
                    model_path.display()
                );
                let res = UnderkeelEngine::load_with_kv(&model_path, &model_req, req_ctx, req_kv);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.loading_model = None;
                    t.busy = false;
                }
                match res {
                    Ok(eng) => {
                        if let Ok(mut t) = shared.telemetry.lock() {
                            t.sync_from_engine(&eng, slot.ngram_k);
                        }
                        slot.engine = Some(eng);
                    }
                    Err(e) => {
                        if let Ok(mut t) = shared.telemetry.lock() {
                            t.clear_engine();
                        }
                        log_request(&shared, method, path, 500, t_req, &model_req, 0, 0.0);
                        write_json(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": e.to_string()}));
                        return;
                    }
                }
            } else if let Some(ref eng) = slot.engine {
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, slot.ngram_k);
                }
            }
            drop(slot);
            log_request(&shared, method, path, 200, t_req, &model_req, 0, 0.0);
            let status_json = shared.telemetry.lock().map(|t| t.to_json()).unwrap_or_else(|_| json!({}));
            write_json(&mut stream, "200 OK", &status_json);
        }
        ("POST", "/api/models/unload") => {
            let prev = {
                let mut slot = shared.slot.lock().unwrap();
                let p = slot.engine.as_ref().map(|e| e.model_name.clone()).unwrap_or_default();
                slot.engine = None;
                p
            };
            if let Ok(mut t) = shared.telemetry.lock() {
                t.clear_engine();
            }
            eprintln!("[underkeel] unloaded model '{prev}' (GPU memory freed)");
            log_request(&shared, method, path, 200, t_req, &prev, 0, 0.0);
            let status_json = shared.telemetry.lock().map(|t| t.to_json()).unwrap_or_else(|_| json!({}));
            write_json(&mut stream, "200 OK", &status_json);
        }
        ("POST", "/api/kv/reset") => {
            let model_name = {
                let mut slot = shared.slot.lock().unwrap();
                let ng = slot.ngram_k;
                if let Some(ref mut eng) = slot.engine {
                    eng.reset();
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.sync_from_engine(eng, ng);
                    }
                    eng.model_name.clone()
                } else {
                    String::new()
                }
            };
            log_request(&shared, method, path, 200, t_req, &model_name, 0, 0.0);
            let status_json = shared.telemetry.lock().map(|t| t.to_json()).unwrap_or_else(|_| json!({}));
            write_json(&mut stream, "200 OK", &status_json);
        }
        ("POST", "/api/compact") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let messages = parse_messages(&req);
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let mut slot = shared.slot.lock().unwrap();
            let default_ng = slot.ngram_k;
            if let Ok(mut t) = shared.telemetry.lock() {
                t.busy = true;
            }
            let eng = match ensure_model(&mut slot, &shared.telemetry, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    write_json(&mut stream, "404 Not Found", &json!({"ok": false, "error": msg}));
                    return;
                }
            };
            let (compacted_msgs, did) = eng.compact_messages_force(&messages);
            let model_name = eng.model_name.clone();
            if let Ok(mut t) = shared.telemetry.lock() {
                t.sync_from_engine(eng, default_ng);
                t.busy = false;
            }
            drop(slot);
            log_request(&shared, method, path, 200, t_req, &model_name, 0, 0.0);
            let out_msgs: Vec<Value> = compacted_msgs
                .into_iter()
                .map(|m| json!({"role": m.role, "content": m.content}))
                .collect();
            write_json(&mut stream, "200 OK", &json!({ "ok": true, "compacted": did, "messages": out_msgs }));
        }
        ("POST", "/api/bench") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let prompt_len = req
                .get("prompt_len")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).clamp(8, 2048))
                .unwrap_or(512);
            let gen = req
                .get("gen")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).clamp(8, 256))
                .unwrap_or(64);
            let mut slot = shared.slot.lock().unwrap();
            let default_ng = slot.ngram_k;
            let ngram_k = match req.get("ngram") {
                Some(Value::Number(n)) => n.as_u64().map(|x| x as usize).filter(|&x| x >= 2),
                Some(Value::Null) => None,
                _ => default_ng,
            };
            if let Ok(mut t) = shared.telemetry.lock() {
                t.busy = true;
            }
            let eng = match ensure_model(&mut slot, &shared.telemetry, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    write_json(&mut stream, "404 Not Found", &json!({"ok": false, "error": msg}));
                    return;
                }
            };
            let eff_prompt = prompt_len.min(eng.max_ctx.saturating_sub(gen + 16).max(8));
            let seed_ids = eng.tokenizer.encode("The capital of France is", true, true);
            let mut prompt_ids = Vec::with_capacity(eff_prompt);
            while prompt_ids.len() < eff_prompt {
                prompt_ids.push(seed_ids[prompt_ids.len() % seed_ids.len()]);
            }
            // Warmup + measured run (matching llama-bench steady-state)
            let _ = eng.bench_n1(&prompt_ids, gen.min(16), ngram_k);
            let (pf_s, dc_s, n_gen) = eng.bench_n1(&prompt_ids, gen, ngram_k);
            let pf_tps = eff_prompt as f64 / pf_s.max(1e-9);
            let dc_tps = n_gen as f64 / dc_s.max(1e-9);
            let model_name = eng.model_name.clone();
            let arch = eng.arch.clone();
            let quant = eng.quant();
            let kv_fmt_s = eng.kv_fmt_str().to_string();
            if let Ok(mut t) = shared.telemetry.lock() {
                t.sync_from_engine(eng, default_ng);
                t.last_tok_s = dc_tps;
                t.last_prefill_ms = pf_s * 1e3;
                t.busy = false;
            }
            drop(slot);
            log_request(&shared, method, path, 200, t_req, &model_name, n_gen, dc_tps);
            write_json(
                &mut stream,
                "200 OK",
                &json!({
                    "ok": true,
                    "model": model_name,
                    "arch": arch,
                    "quant": quant,
                    "kv_fmt": kv_fmt_s,
                    "prompt_tokens": eff_prompt,
                    "gen_tokens": n_gen,
                    "prefill_ms": pf_s * 1e3,
                    "prefill_tok_s": pf_tps,
                    "decode_ms": dc_s * 1e3,
                    "decode_tok_s": dc_tps,
                }),
            );
        }
        ("GET", "/api/logs") => {
            let logs: Vec<Value> = shared
                .telemetry
                .lock()
                .map(|t| {
                    t.logs
                        .iter()
                        .map(|l| {
                            json!({
                                "ts": l.ts,
                                "method": l.method,
                                "path": l.path,
                                "status": l.status,
                                "ms": l.ms,
                                "model": l.model,
                                "tokens": l.tokens,
                                "tok_s": l.tok_s,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            write_json(&mut stream, "200 OK", &json!({ "logs": logs }));
        }
        ("POST", "/api/logs/clear") => {
            if let Ok(mut t) = shared.telemetry.lock() {
                t.logs.clear();
            }
            write_json(&mut stream, "200 OK", &json!({ "ok": true }));
        }
        ("GET", "/v1/models") => {
            let models: Vec<Value> = list_local_models()
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.name,
                        "object": "model",
                        "created": 1735689600,
                        "owned_by": "underkeel",
                        "size_bytes": m.size_bytes,
                        "arch": m.arch,
                        "quant": m.quant,
                    })
                })
                .collect();
            write_json(&mut stream, "200 OK", &json!({"object": "list", "data": models}));
        }
        ("GET", "/v1/audio/status") => {
            write_json(&mut stream, "200 OK", &crate::tts::status_body());
        }
        ("POST", "/v1/audio/speech") => {
            // TTS spike: native Talker path not loaded yet. Voice Studio uses hybrid fallback.
            let req: Value = serde_json::from_slice(&body_bytes).unwrap_or(json!({}));
            let want_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let input = req.get("input").and_then(|v| v.as_str()).unwrap_or("");
            if want_stream {
                let body = crate::tts::speech_stream_stub(input);
                let resp = format!(
                    "HTTP/1.1 501 Not Implemented\r\nContent-Type: text/event-stream\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            } else {
                write_json(
                    &mut stream,
                    "501 Not Implemented",
                    &crate::tts::speech_not_ready_body(),
                );
            }
        }
        ("GET", "/api/tags") => {
            let models: Vec<Value> = list_local_models()
                .into_iter()
                .map(|m| {
                    json!({
                        "name": m.name,
                        "model": m.name,
                        "size": m.size_bytes,
                        "details": {
                            "format": "gguf",
                            "family": m.arch,
                            "quantization_level": m.quant,
                            "source": m.source
                        }
                    })
                })
                .collect();
            write_json(&mut stream, "200 OK", &json!({"models": models}));
        }
        ("POST", "/v1/chat/completions") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    let ctx = req_ctx(&json!({}));
                    let rec = ctx.build_record(path, "unknown", "unknown", None, None, None, None, 0, None, "error", Some(&format!("invalid json: {e}")));
                    emit_request_record(&rec);
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let ctx = req_ctx(&req);
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut messages = parse_messages(&req);
            if messages.is_empty() {
                let rec = ctx.build_record(path, "unknown", "unknown", None, None, None, None, 0, None, "error", Some("messages array is required"));
                emit_request_record(&rec);
                write_json(&mut stream, "400 Bad Request", &json!({"error": "messages array is required"}));
                return;
            }
            let tool_choice_none = req.get("tool_choice").and_then(|v| v.as_str()) == Some("none");
            let tools_defs: Vec<Value> = if tool_choice_none {
                Vec::new()
            } else {
                req.get("tools")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default()
            };
            let has_tools = !tools_defs.is_empty();
            let tool_names = tool_names_from_defs(&tools_defs);
            if has_tools {
                messages = inject_tools_prompt(&messages, &tools_defs);
            }
            let mut slot = shared.slot.lock().unwrap();
            let default_ng = slot.ngram_k;
            let opts = parse_opts(&req, default_ng);
            if let Ok(mut t) = shared.telemetry.lock() {
                t.busy = true;
            }
            let eng = match ensure_model(&mut slot, &shared.telemetry, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    let rec = ctx.build_record(path, if model_req.is_empty() { "unknown" } else { model_req }, "unknown", None, None, None, None, 0, None, "error", Some(&msg));
                    emit_request_record(&rec);
                    log_request(&shared, method, path, 404, t_req, model_req, 0, 0.0);
                    write_json(&mut stream, "404 Not Found", &json!({"error": {"message": msg}}));
                    return;
                }
            };
            let model_quant = eng.quant();
            let created = unix_ts();
            let cid = format!("chatcmpl-uk-{created}");
            let call_prefix = format!("call_uk_{created}");
            let model_id = eng.model_name.clone();

            if do_stream {
                if write_sse_headers(&mut stream, "text/event-stream").is_err() {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    return;
                }
                let mut hold = String::new();
                let mut raw_tool_buf = String::new();
                let mut capturing_tool = false;
                let mut prose_emitted = false;
                let mut write_ok = true;
                let mut ttft_at: Option<Instant> = None;

                let rep = eng.chat_stream(&messages, &opts, |piece| {
                    if ttft_at.is_none() {
                        ttft_at = Some(Instant::now());
                    }
                    if !has_tools {
                        let chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                        });
                        write_ok = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok();
                        return write_ok;
                    }
                    if capturing_tool {
                        raw_tool_buf.push_str(piece);
                        return true;
                    }
                    hold.push_str(piece);
                    if let Some(pos) = hold.find("<tool_call>") {
                        let before = hold[..pos].to_string();
                        raw_tool_buf.push_str(&hold[pos..]);
                        hold.clear();
                        capturing_tool = true;
                        if !before.is_empty() {
                            prose_emitted = true;
                            let chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"content": before}, "finish_reason": null}]
                            });
                            write_ok = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok();
                            return write_ok;
                        }
                        return true;
                    }
                    if !prose_emitted {
                        let tr = hold.trim_start();
                        if tr.starts_with('{') || tr.starts_with("```") {
                            raw_tool_buf.push_str(&hold);
                            hold.clear();
                            capturing_tool = true;
                            return true;
                        }
                    }
                    let keep = pending_tag_prefix_len(&hold, "<tool_call>");
                    let emit_len = hold.len() - keep;
                    if emit_len > 0 {
                        let emit = hold[..emit_len].to_string();
                        hold.drain(..emit_len);
                        prose_emitted = true;
                        let chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": emit}, "finish_reason": null}]
                        });
                        write_ok = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok();
                        return write_ok;
                    }
                    true
                });

                let mut final_finish = rep.finish_reason.clone();
                if has_tools && write_ok {
                    if !hold.is_empty() {
                        raw_tool_buf.push_str(&hold);
                    }
                    if !raw_tool_buf.is_empty() {
                        let (extra_prose, calls) = parse_tool_calls(&raw_tool_buf, &tool_names, &call_prefix);
                        if !extra_prose.is_empty() {
                            let chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"content": extra_prose}, "finish_reason": null}]
                            });
                            let _ = write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes());
                        }
                        if !calls.is_empty() {
                            for (idx, tc) in calls.iter().enumerate() {
                                let tc_chunk = json!({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": idx,
                                                "id": tc.id,
                                                "type": "function",
                                                "function": {
                                                    "name": tc.name,
                                                    "arguments": tc.arguments
                                                }
                                            }]
                                        },
                                        "finish_reason": null
                                    }]
                                });
                                let _ = write_chunk(&mut stream, format!("data: {}\n\n", tc_chunk).as_bytes());
                            }
                            final_finish = "tool_calls".to_string();
                        }
                    }
                }

                let tps = (rep.generated_tokens as f64) / rep.decode_s.max(1e-9);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, default_ng);
                    t.last_tok_s = tps;
                    t.last_prefill_ms = rep.prefill_s * 1e3;
                    t.busy = false;
                }
                let rec = ctx.build_record(
                    path,
                    &model_id,
                    &model_quant,
                    Some(rep.prompt_tokens),
                    Some(rep.prefix_hits.min(rep.prompt_tokens)),
                    Some(rep.prefill_s * 1e3),
                    if rep.generated_tokens > 0 { Some(tps) } else { None },
                    rep.generated_tokens,
                    ttft_at.map(|t| t.duration_since(ctx.t_start).as_secs_f64() * 1e3),
                    if write_ok { spec_finish_reason(&final_finish) } else { "cancelled" },
                    None,
                );
                emit_request_record(&rec);
                let done_chunk = json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                    "usage": {
                        "prompt_tokens": rep.prompt_tokens,
                        "completion_tokens": rep.generated_tokens,
                        "total_tokens": rep.prompt_tokens + rep.generated_tokens,
                        "prefix_cache_hits": rep.prefix_hits,
                        "compacted": rep.compacted,
                        "kv_shifts": rep.kv_shifts,
                        "prefill_ms": rep.prefill_s * 1e3,
                        "tokens_per_second": tps,
                    },
                    "telemetry": rec
                });
                let _ = write_chunk(&mut stream, format!("data: {}\n\ndata: [DONE]\n\n", done_chunk).as_bytes());
                end_chunks(&mut stream);
                drop(slot);
                log_request(&shared, method, path, 200, t_req, &model_id, rep.generated_tokens, tps);
            } else {
                let mut ttft_at: Option<Instant> = None;
                let rep = eng.chat_stream(&messages, &opts, |_| {
                    if ttft_at.is_none() {
                        ttft_at = Some(Instant::now());
                    }
                    true
                });
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, default_ng);
                    t.last_tok_s = tps;
                    t.last_prefill_ms = rep.prefill_s * 1e3;
                    t.busy = false;
                }
                drop(slot);
                let (msg_obj, final_finish) = if has_tools {
                    let (clean, calls) = parse_tool_calls(&rep.text, &tool_names, &call_prefix);
                    if !calls.is_empty() {
                        let tc_json: Vec<Value> = calls
                            .into_iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments
                                    }
                                })
                            })
                            .collect();
                        let content_val = if clean.is_empty() { Value::Null } else { Value::String(clean) };
                        (
                            json!({"role": "assistant", "content": content_val, "tool_calls": tc_json}),
                            "tool_calls".to_string(),
                        )
                    } else {
                        (json!({"role": "assistant", "content": rep.text}), rep.finish_reason.clone())
                    }
                } else {
                    (json!({"role": "assistant", "content": rep.text}), rep.finish_reason.clone())
                };
                let rec = ctx.build_record(
                    path,
                    &model_id,
                    &model_quant,
                    Some(rep.prompt_tokens),
                    Some(rep.prefix_hits.min(rep.prompt_tokens)),
                    Some(rep.prefill_s * 1e3),
                    if rep.generated_tokens > 0 { Some(tps) } else { None },
                    rep.generated_tokens,
                    ttft_at.map(|t| t.duration_since(ctx.t_start).as_secs_f64() * 1e3),
                    spec_finish_reason(&final_finish),
                    None,
                );
                emit_request_record(&rec);
                log_request(&shared, method, path, 200, t_req, &model_id, rep.generated_tokens, tps);
                write_json(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": final_finish
                        }],
                        "usage": {
                            "prompt_tokens": rep.prompt_tokens,
                            "completion_tokens": rep.generated_tokens,
                            "total_tokens": rep.prompt_tokens + rep.generated_tokens,
                            "prefix_cache_hits": rep.prefix_hits,
                            "compacted": rep.compacted,
                            "kv_shifts": rep.kv_shifts,
                            "prefill_ms": rep.prefill_s * 1e3,
                            "decode_ms": rep.decode_s * 1e3,
                            "tokens_per_second": tps,
                        },
                        "telemetry": rec
                    }),
                );
            }
        }
        ("POST", "/v1/completions") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    let ctx = req_ctx(&json!({}));
                    let rec = ctx.build_record(path, "unknown", "unknown", None, None, None, None, 0, None, "error", Some(&format!("invalid json: {e}")));
                    emit_request_record(&rec);
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let ctx = req_ctx(&req);
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut slot = shared.slot.lock().unwrap();
            let default_ng = slot.ngram_k;
            let opts = parse_opts(&req, default_ng);
            if let Ok(mut t) = shared.telemetry.lock() {
                t.busy = true;
            }
            let eng = match ensure_model(&mut slot, &shared.telemetry, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    let rec = ctx.build_record(path, if model_req.is_empty() { "unknown" } else { model_req }, "unknown", None, None, None, None, 0, None, "error", Some(&msg));
                    emit_request_record(&rec);
                    log_request(&shared, method, path, 404, t_req, model_req, 0, 0.0);
                    write_json(&mut stream, "404 Not Found", &json!({"error": {"message": msg}}));
                    return;
                }
            };
            let model_quant = eng.quant();
            let cid = format!("cmpl-uk-{}", unix_ts());
            let created = unix_ts();
            let model_id = eng.model_name.clone();
            if do_stream {
                if write_sse_headers(&mut stream, "text/event-stream").is_err() {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    return;
                }
                let mut ttft_at: Option<Instant> = None;
                let rep = eng.generate_stream(prompt, &opts, |piece| {
                    if ttft_at.is_none() {
                        ttft_at = Some(Instant::now());
                    }
                    let chunk = json!({
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": piece, "finish_reason": null}]
                    });
                    write_chunk(&mut stream, format!("data: {}\n\n", chunk).as_bytes()).is_ok()
                });
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, default_ng);
                    t.last_tok_s = tps;
                    t.last_prefill_ms = rep.prefill_s * 1e3;
                    t.busy = false;
                }
                let rec = ctx.build_record(
                    path,
                    &model_id,
                    &model_quant,
                    Some(rep.prompt_tokens),
                    Some(rep.prefix_hits.min(rep.prompt_tokens)),
                    Some(rep.prefill_s * 1e3),
                    if rep.generated_tokens > 0 { Some(tps) } else { None },
                    rep.generated_tokens,
                    ttft_at.map(|t| t.duration_since(ctx.t_start).as_secs_f64() * 1e3),
                    spec_finish_reason(&rep.finish_reason),
                    None,
                );
                emit_request_record(&rec);
                let done = json!({
                    "id": cid, "object": "text_completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "text": "", "finish_reason": rep.finish_reason}],
                    "telemetry": rec
                });
                let _ = write_chunk(&mut stream, format!("data: {}\n\ndata: [DONE]\n\n", done).as_bytes());
                end_chunks(&mut stream);
                drop(slot);
                log_request(&shared, method, path, 200, t_req, &model_id, rep.generated_tokens, tps);
            } else {
                let mut ttft_at: Option<Instant> = None;
                let rep = eng.generate_stream(prompt, &opts, |_| {
                    if ttft_at.is_none() {
                        ttft_at = Some(Instant::now());
                    }
                    true
                });
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, default_ng);
                    t.last_tok_s = tps;
                    t.last_prefill_ms = rep.prefill_s * 1e3;
                    t.busy = false;
                }
                drop(slot);
                let rec = ctx.build_record(
                    path,
                    &model_id,
                    &model_quant,
                    Some(rep.prompt_tokens),
                    Some(rep.prefix_hits.min(rep.prompt_tokens)),
                    Some(rep.prefill_s * 1e3),
                    if rep.generated_tokens > 0 { Some(tps) } else { None },
                    rep.generated_tokens,
                    ttft_at.map(|t| t.duration_since(ctx.t_start).as_secs_f64() * 1e3),
                    spec_finish_reason(&rep.finish_reason),
                    None,
                );
                emit_request_record(&rec);
                log_request(&shared, method, path, 200, t_req, &model_id, rep.generated_tokens, tps);
                write_json(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": rep.text, "finish_reason": rep.finish_reason}],
                        "usage": {
                            "prompt_tokens": rep.prompt_tokens,
                            "completion_tokens": rep.generated_tokens,
                            "total_tokens": rep.prompt_tokens + rep.generated_tokens,
                            "tokens_per_second": tps
                        },
                        "telemetry": rec
                    }),
                );
            }
        }
        ("POST", "/api/chat") | ("POST", "/api/generate") => {
            let req: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    let ctx = req_ctx(&json!({}));
                    let rec = ctx.build_record(path, "unknown", "unknown", None, None, None, None, 0, None, "error", Some(&format!("invalid json: {e}")));
                    emit_request_record(&rec);
                    write_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                    return;
                }
            };
            let ctx = req_ctx(&req);
            let is_chat = path == "/api/chat";
            let model_req = req.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let do_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
            let mut slot = shared.slot.lock().unwrap();
            let default_ng = slot.ngram_k;
            let opts = parse_opts(&req, default_ng);
            if let Ok(mut t) = shared.telemetry.lock() {
                t.busy = true;
            }
            let eng = match ensure_model(&mut slot, &shared.telemetry, model_req) {
                Ok(e) => e,
                Err(msg) => {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    let rec = ctx.build_record(path, if model_req.is_empty() { "unknown" } else { model_req }, "unknown", None, None, None, None, 0, None, "error", Some(&msg));
                    emit_request_record(&rec);
                    log_request(&shared, method, path, 404, t_req, model_req, 0, 0.0);
                    write_json(&mut stream, "404 Not Found", &json!({"error": msg}));
                    return;
                }
            };
            let model_quant = eng.quant();
            let model_id = eng.model_name.clone();
            if do_stream {
                if write_sse_headers(&mut stream, "application/x-ndjson").is_err() {
                    if let Ok(mut t) = shared.telemetry.lock() {
                        t.busy = false;
                    }
                    return;
                }
                let mut ttft_at: Option<Instant> = None;
                let rep = if is_chat {
                    let messages = parse_messages(&req);
                    eng.chat_stream(&messages, &opts, |piece| {
                        if ttft_at.is_none() {
                            ttft_at = Some(Instant::now());
                        }
                        let line = format!("{}\n", json!({"model": model_id, "message": {"role": "assistant", "content": piece}, "done": false}));
                        write_chunk(&mut stream, line.as_bytes()).is_ok()
                    })
                } else {
                    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    eng.generate_stream(prompt, &opts, |piece| {
                        if ttft_at.is_none() {
                            ttft_at = Some(Instant::now());
                        }
                        let line = format!("{}\n", json!({"model": model_id, "response": piece, "done": false}));
                        write_chunk(&mut stream, line.as_bytes()).is_ok()
                    })
                };
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, default_ng);
                    t.last_tok_s = tps;
                    t.last_prefill_ms = rep.prefill_s * 1e3;
                    t.busy = false;
                }
                let rec = ctx.build_record(
                    path,
                    &model_id,
                    &model_quant,
                    Some(rep.prompt_tokens),
                    Some(rep.prefix_hits.min(rep.prompt_tokens)),
                    Some(rep.prefill_s * 1e3),
                    if rep.generated_tokens > 0 { Some(tps) } else { None },
                    rep.generated_tokens,
                    ttft_at.map(|t| t.duration_since(ctx.t_start).as_secs_f64() * 1e3),
                    spec_finish_reason(&rep.finish_reason),
                    None,
                );
                emit_request_record(&rec);
                let tail = json!({
                    "model": model_id,
                    "done": true,
                    "prompt_eval_count": rep.prompt_tokens,
                    "eval_count": rep.generated_tokens,
                    "eval_duration": (rep.decode_s * 1e9) as u64,
                    "prompt_eval_duration": (rep.prefill_s * 1e9) as u64,
                    "telemetry": rec
                });
                let _ = write_chunk(&mut stream, format!("{tail}\n").as_bytes());
                end_chunks(&mut stream);
                drop(slot);
                log_request(&shared, method, path, 200, t_req, &model_id, rep.generated_tokens, tps);
            } else {
                let mut ttft_at: Option<Instant> = None;
                let mut mark_ttft = |_: &str| {
                    if ttft_at.is_none() {
                        ttft_at = Some(Instant::now());
                    }
                    true
                };
                let rep = if is_chat {
                    eng.chat_stream(&parse_messages(&req), &opts, &mut mark_ttft)
                } else {
                    eng.generate_stream(req.get("prompt").and_then(|v| v.as_str()).unwrap_or(""), &opts, &mut mark_ttft)
                };
                drop(mark_ttft);
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.sync_from_engine(eng, default_ng);
                    t.last_tok_s = tps;
                    t.last_prefill_ms = rep.prefill_s * 1e3;
                    t.busy = false;
                }
                drop(slot);
                let rec = ctx.build_record(
                    path,
                    &model_id,
                    &model_quant,
                    Some(rep.prompt_tokens),
                    Some(rep.prefix_hits.min(rep.prompt_tokens)),
                    Some(rep.prefill_s * 1e3),
                    if rep.generated_tokens > 0 { Some(tps) } else { None },
                    rep.generated_tokens,
                    ttft_at.map(|t| t.duration_since(ctx.t_start).as_secs_f64() * 1e3),
                    spec_finish_reason(&rep.finish_reason),
                    None,
                );
                emit_request_record(&rec);
                log_request(&shared, method, path, 200, t_req, &model_id, rep.generated_tokens, tps);
                if is_chat {
                    write_json(&mut stream, "200 OK", &json!({
                        "model": model_id,
                        "message": {"role": "assistant", "content": rep.text},
                        "done": true,
                        "eval_count": rep.generated_tokens,
                        "eval_duration": (rep.decode_s * 1e9) as u64,
                        "prompt_eval_count": rep.prompt_tokens,
                        "prompt_eval_duration": (rep.prefill_s * 1e9) as u64,
                        "telemetry": rec
                    }));
                } else {
                    write_json(&mut stream, "200 OK", &json!({
                        "model": model_id,
                        "response": rep.text,
                        "done": true,
                        "eval_count": rep.generated_tokens,
                        "eval_duration": (rep.decode_s * 1e9) as u64,
                        "prompt_eval_count": rep.prompt_tokens,
                        "prompt_eval_duration": (rep.prefill_s * 1e9) as u64,
                        "telemetry": rec
                    }));
                }
            }
        }
        _ => {
            write_json(&mut stream, "404 Not Found", &json!({"error": format!("unknown route {method} {path}")}));
        }
    }
}

pub fn run_server(
    host: &str,
    port: u16,
    preload_model: Option<&str>,
    max_ctx: usize,
    ngram_k: Option<usize>,
) -> std::io::Result<()> {
    let kv_fmt = KvFmt::from_env();
    let mut initial_engine = None;
    if let Some(m) = preload_model {
        if let Some(p) = resolve_local(m) {
            eprintln!("[underkeel] preloading {m} ({})...", p.display());
            initial_engine = Some(UnderkeelEngine::load_with_kv(&p, m, max_ctx, kv_fmt)?);
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Model '{m}' not found locally. Run `underkeel pull {m}` first."),
            ));
        }
    }

    let mut telemetry = Telemetry {
        host: host.to_string(),
        port,
        loaded_model: None,
        loaded_path: None,
        execution_path: None,
        arch: None,
        quant: None,
        weight_bytes: 0,
        kv_fmt: kv_fmt_str(kv_fmt).to_string(),
        kv_pos: 0,
        max_ctx,
        kv_shifts: 0,
        prefix_hits: 0,
        ngram_k,
        last_tok_s: 0.0,
        last_prefill_ms: 0.0,
        busy: false,
        loading_model: None,
        active_pull: None,
        logs: VecDeque::with_capacity(MAX_LOGS),
    };
    if let Some(ref eng) = initial_engine {
        telemetry.sync_from_engine(eng, ngram_k);
    }

    let shared = Arc::new(SharedServer {
        slot: Mutex::new(EngineSlot {
            engine: initial_engine,
            max_ctx,
            kv_fmt,
            ngram_k,
        }),
        telemetry: Mutex::new(telemetry),
    });

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("Underkeel Studio & Local Infra Server listening on http://{addr}");
    println!("  Studio UI:   http://{addr}/");
    println!("  OpenAI API:  http://{addr}/v1/chat/completions");
    println!("  Ollama API:  http://{addr}/api/chat");
    println!("  Models Hub:  GET http://{addr}/api/models  |  POST http://{addr}/api/import");
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            let st = Arc::clone(&shared);
            std::thread::spawn(move || handle_client(s, st));
        }
    }
    Ok(())
}
