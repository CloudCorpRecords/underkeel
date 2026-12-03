//! Qwen3-TTS Talker spike — discovery, status, and hybrid speech contract.
//!
//! Underkeel's Keel Metal stack already runs Qwen3 text models. Qwen3-TTS Talker
//! shares that transformer layout and emits codec tokens instead of text.
//! Full Talker decode lands incrementally; until then Voice Studio uses hybrid MPS
//! while this module advertises talker GGUFs and a streaming SSE contract.

use crate::gguf::parse_typed;
use crate::registry::list_local_models;
use serde_json::{json, Value};
use std::fs::File;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TtsModelInfo {
    pub path: String,
    pub name: String,
    pub architecture: String,
    pub model_size: String,
    pub model_type: String,
    pub num_code_groups: u64,
    pub talker_vocab: u64,
    pub talker_layers: u64,
}

fn looks_like_talker_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("qwen3-tts")
        || n.contains("qwen-talker")
        || n.contains("talker")
        || n.contains("tts")
}

pub fn inspect_tts_gguf(path: &Path) -> io::Result<Option<TtsModelInfo>> {
    let mut f = File::open(path)?;
    let hdr = parse_typed(&mut f)?;
    let arch = hdr
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if arch != "qwen3-tts" {
        return Ok(None);
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen3-tts")
        .to_string();
    Ok(Some(TtsModelInfo {
        path: path.display().to_string(),
        name,
        architecture: arch,
        model_size: hdr
            .get("qwen3-tts.model_size")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string(),
        model_type: hdr
            .get("qwen3-tts.model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("base")
            .to_string(),
        num_code_groups: hdr
            .get("qwen3-tts.num_code_groups")
            .and_then(|v| v.as_u64())
            .unwrap_or(16),
        talker_vocab: hdr
            .get("qwen3-tts.talker.vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(3072),
        talker_layers: hdr
            .get("qwen3-tts.talker.block_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(28),
    }))
}

pub fn discover_talkers() -> Vec<TtsModelInfo> {
    let mut out = Vec::new();
    for m in list_local_models() {
        // Fast path: trust registry arch / filename — do not re-parse every LLM GGUF
        // (that previously hung /v1/audio/status on large checkpoints).
        if m.arch == "qwen3-tts" {
            out.push(TtsModelInfo {
                path: m.path.display().to_string(),
                name: m.name.clone(),
                architecture: m.arch.clone(),
                model_size: "unknown".into(),
                model_type: "base".into(),
                num_code_groups: 16,
                talker_vocab: 3072,
                talker_layers: 28,
            });
            continue;
        }
        if !looks_like_talker_name(&m.name) {
            continue;
        }
        if let Ok(Some(info)) = inspect_tts_gguf(&m.path) {
            out.push(info);
        }
    }
    out
}

pub fn status_body() -> Value {
    let talkers = discover_talkers();
    let ready = !talkers.is_empty();
    json!({
        "ok": true,
        "native_talker_ready": false,
        "talkers_discovered": talkers.len(),
        "talkers": talkers.iter().map(|t| json!({
            "name": t.name,
            "path": t.path,
            "architecture": t.architecture,
            "model_size": t.model_size,
            "model_type": t.model_type,
            "num_code_groups": t.num_code_groups,
            "talker_vocab": t.talker_vocab,
            "talker_layers": t.talker_layers,
        })).collect::<Vec<_>>(),
        "streaming": {
            "protocol": "text/event-stream",
            "events": ["status", "token", "pcm", "done", "error"],
            "note": "Native PCM chunks land after Talker+Code2Wav; hybrid mode proxies Voice Studio."
        },
        "hybrid_hint": "Voice Studio backend=underkeel falls back to Qwen3-TTS MPS until native_talker_ready",
        "roadmap": [
            "Import qwen3-tts Talker GGUF via underkeel import",
            "Map Talker blocks onto GgufLlm Qwen3 Metal kernels + codec head",
            "Run Code Predictor MTP (15 acoustic books)",
            "Stream PCM from Code2Wav Metal or hybrid MLX decode"
        ],
        "discovered_but_not_loaded": ready
    })
}

pub fn speech_not_ready_body() -> Value {
    json!({
        "error": {
            "message": "Underkeel native TTS Talker is not loaded yet. Import a qwen3-tts Talker GGUF and complete Code2Wav wiring. Voice Studio can use backend=underkeel (hybrid MPS fallback) meanwhile.",
            "type": "not_implemented",
            "code": "tts_spike",
            "docs": "docs/TTS_SPIKE.md",
            "expected_architecture": "qwen3-tts",
            "codec_groups": 16,
            "talker_vocab": 3072,
            "status": status_body()
        }
    })
}

/// Minimal SSE stream describing the future native path (no audio yet).
pub fn speech_stream_stub(input: &str) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "data: {}\n\n",
        json!({"type":"status","message":"talker_not_ready","input_chars": input.chars().count()})
    ));
    out.push_str(&format!(
        "data: {}\n\n",
        json!({"type":"error","code":"tts_spike","message":"Native Talker streaming not loaded — use Voice Studio hybrid backend"})
    ));
    out.push_str(&format!("data: {}\n\n", json!({"type":"done"})));
    out
}
