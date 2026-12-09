//! Underkeel Model Registry: curated multi-family catalog, local GGUF auto-discovery
//! (Underkeel, LM Studio, cache, Ollama), one-click local import, live Hugging Face GGUF
//! search, and resumable progress-tracked downloads.

use crate::gguf::parse_typed;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct ModelAlias {
    pub name: &'static str,
    pub family: &'static str,
    pub hf_repo: &'static str,
    pub filename: &'static str,
    pub quant: &'static str,
    pub size_gb: f32,
    pub recommended_ram_gb: u32,
    pub description: &'static str,
}

pub const ALIASES: &[ModelAlias] = &[
    ModelAlias {
        name: "qwen3:0.6b",
        family: "Qwen3",
        hf_repo: "Qwen/Qwen3-0.6B-GGUF",
        filename: "Qwen3-0.6B-Q8_0.gguf",
        quant: "Q8_0",
        size_gb: 0.64,
        recommended_ram_gb: 4,
        description: "Qwen3 0.6B — ultra-fast edge & speculative draft model (180+ tok/s)",
    },
    ModelAlias {
        name: "qwen3:4b",
        family: "Qwen3",
        hf_repo: "Qwen/Qwen3-4B-GGUF",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 2.50,
        recommended_ram_gb: 8,
        description: "Qwen3 4B — strong reasoning + coding in a compact 2.5 GB footprint",
    },
    ModelAlias {
        name: "qwen3:8b",
        family: "Qwen3",
        hf_repo: "Qwen/Qwen3-8B-GGUF",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 5.03,
        recommended_ram_gb: 12,
        description: "Qwen3 8B — flagship reasoning, coding & tool-calling model",
    },
    ModelAlias {
        name: "qwen3-moe:30b",
        family: "Qwen3",
        hf_repo: "bartowski/Qwen_Qwen3-30B-A3B-GGUF",
        filename: "Qwen_Qwen3-30B-A3B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 17.35,
        recommended_ram_gb: 24,
        description: "Qwen3 30B-A3B — 128 experts, 8 active (~3B parameters read per token)",
    },
    ModelAlias {
        name: "llama3.2:1b",
        family: "Llama 3",
        hf_repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 0.81,
        recommended_ram_gb: 4,
        description: "Llama 3.2 1B Instruct — instant replies & lightweight summaries",
    },
    ModelAlias {
        name: "llama3.2:3b",
        family: "Llama 3",
        hf_repo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 2.02,
        recommended_ram_gb: 8,
        description: "Llama 3.2 3B Instruct — snappy everyday generalist (67+ tok/s)",
    },
    ModelAlias {
        name: "llama3.1:8b",
        family: "Llama 3",
        hf_repo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        filename: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 4.92,
        recommended_ram_gb: 12,
        description: "Llama 3.1 8B Instruct — rock-solid 128K context assistant",
    },
    ModelAlias {
        name: "deepseek-r1:1.5b",
        family: "DeepSeek-R1",
        hf_repo: "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        filename: "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 1.12,
        recommended_ram_gb: 4,
        description: "DeepSeek-R1 Distill Qwen 1.5B — tiny chain-of-thought reasoner",
    },
    ModelAlias {
        name: "deepseek-r1:8b",
        family: "DeepSeek-R1",
        hf_repo: "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF",
        filename: "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 4.92,
        recommended_ram_gb: 12,
        description: "DeepSeek-R1 Distill Llama 8B — strong step-by-step math & code reasoning",
    },
    ModelAlias {
        name: "phi4:mini",
        family: "Phi-4",
        hf_repo: "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename: "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 2.49,
        recommended_ram_gb: 8,
        description: "Microsoft Phi-4 Mini 3.8B — dense reasoning & math specialist",
    },
    ModelAlias {
        name: "phi4:14b",
        family: "Phi-4",
        hf_repo: "bartowski/phi-4-GGUF",
        filename: "phi-4-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 9.05,
        recommended_ram_gb: 16,
        description: "Microsoft Phi-4 14B — high-accuracy STEM & coding powerhouse",
    },
    ModelAlias {
        name: "qwen2.5-coder:7b",
        family: "Qwen2.5",
        hf_repo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        filename: "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        quant: "Q4_K_M",
        size_gb: 4.68,
        recommended_ram_gb: 12,
        description: "Qwen2.5-Coder 7B Instruct — dedicated local code completion & editing",
    },
    ModelAlias {
        name: "gemma3:4b",
        family: "Gemma",
        hf_repo: "bartowski/google_gemma-3-4b-it-GGUF",
        filename: "google_gemma-3-4b-it-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 2.49,
        recommended_ram_gb: 8,
        description: "Google Gemma 3 4B Instruct — fast local/global sliding-window attention",
    },
    ModelAlias {
        name: "gemma3:12b",
        family: "Gemma",
        hf_repo: "bartowski/google_gemma-3-12b-it-GGUF",
        filename: "google_gemma-3-12b-it-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 7.30,
        recommended_ram_gb: 16,
        description: "Google Gemma 3 12B Instruct — strong writing & analysis",
    },
    ModelAlias {
        name: "gemma4:12b",
        family: "Gemma",
        hf_repo: "lmstudio-community/gemma-4-12B-it-QAT-GGUF",
        filename: "gemma-4-12B-it-QAT-Q4_0.gguf",
        quant: "Q4_0",
        size_gb: 6.98,
        recommended_ram_gb: 16,
        description: "Google Gemma 4 12B Instruct QAT — native Underkeel Gemma-4 Metal engine",
    },
    ModelAlias {
        name: "mistral:7b",
        family: "Mistral",
        hf_repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        filename: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_gb: 4.37,
        recommended_ram_gb: 12,
        description: "Mistral 7B Instruct v0.3 — classic fast open-weights assistant",
    },
];

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub source: &'static str,
    pub arch: String,
    pub quant: String,
    pub ctx_len: usize,
}

#[derive(Debug, Clone)]
pub struct PullProgress {
    pub spec: String,
    pub filename: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: f64,
    pub speed_mbps: f64,
    pub status: String,
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn models_dir() -> PathBuf {
    if let Ok(d) = std::env::var("UNDERKEEL_MODELS") {
        return PathBuf::from(d);
    }
    home_dir().join(".underkeel").join("models")
}

/// Infer a clean quant tag (e.g. `Q4_K_M`, `Q8_0`, `F16`) from a GGUF filename.
pub fn infer_quant_from_name(fname: &str) -> String {
    let up = fname.to_ascii_uppercase();
    for tag in [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q5_0", "BF16", "F16", "F32",
        "IQ4_XS", "Q3_K_M", "Q2_K",
    ] {
        if up.contains(tag) {
            return tag.to_string();
        }
    }
    "GGUF".to_string()
}

/// Fast header-only GGUF peek (<1 ms) returning `(arch, quant, context_length)`.
pub fn peek_gguf_info(path: &Path) -> (String, String, usize) {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let quant = infer_quant_from_name(fname);
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return ("unknown".to_string(), quant, 4096),
    };
    // Buffer the header parse: GGUF metadata includes tokenizer arrays
    // with hundreds of thousands of tiny length-prefixed entries, and
    // parse_typed reads each field with its own read() call. On an
    // unbuffered File that is millions of syscalls per model (measured:
    // one /api/models scan cost ~9.5 s of CPU across the local library),
    // so repeated scans from client polling stacked up as a permanent
    // multi-core burn at idle. A 1 MiB BufReader collapses them into a
    // handful of large reads.
    let mut f = BufReader::with_capacity(1 << 20, file);
    let hdr = match parse_typed(&mut f) {
        Ok(h) => h,
        Err(_) => return ("unknown".to_string(), quant, 4096),
    };
    let arch = hdr
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let ctx_len = hdr
        .get(&format!("{arch}.context_length"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(4096);
    (arch, quant, ctx_len)
}

fn is_embedding_arch(arch: &str) -> bool {
    let low = arch.to_ascii_lowercase();
    low.contains("bert") || low == "clip" || low == "t5encoder"
}

fn is_valid_gguf_file(path: &Path) -> bool {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn scan_ggufs(dir: &Path, depth: usize, source: &'static str, out: &mut Vec<LocalModel>) {
    if depth == 0 || !dir.is_dir() {
        return;
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_ggufs(&p, depth - 1, source, out);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("gguf") {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname.starts_with("mmproj") || fname.ends_with(".part") {
                    continue;
                }
                let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                let size_bytes = std::fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
                if size_bytes < 1024 {
                    continue;
                }
                let name = ALIASES
                    .iter()
                    .find(|a| a.filename.eq_ignore_ascii_case(fname))
                    .map(|a| a.name.to_string())
                    .unwrap_or_else(|| fname.trim_end_matches(".gguf").to_string());
                if !out.iter().any(|m| {
                    std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone()) == canon
                }) {
                    let (arch, quant, ctx_len) = peek_gguf_info(&canon);
                    if is_embedding_arch(&arch) {
                        continue;
                    }
                    out.push(LocalModel {
                        name,
                        path: p,
                        size_bytes,
                        source,
                        arch,
                        quant,
                        ctx_len,
                    });
                }
            }
        }
    }
}

/// Auto-discover Ollama local GGUF blobs from `~/.ollama/models/manifests` without duplicating files.
fn scan_ollama_models(home: &Path, out: &mut Vec<LocalModel>) {
    let manifests_root = home.join(".ollama/models/manifests/registry.ollama.ai/library");
    let blobs_root = home.join(".ollama/models/blobs");
    if !manifests_root.is_dir() || !blobs_root.is_dir() {
        return;
    }
    let Ok(models_rd) = std::fs::read_dir(&manifests_root) else { return };
    for m_entry in models_rd.flatten() {
        let m_dir = m_entry.path();
        if !m_dir.is_dir() {
            continue;
        }
        let m_name = m_entry.file_name().to_string_lossy().to_string();
        let Ok(tags_rd) = std::fs::read_dir(&m_dir) else { continue };
        for t_entry in tags_rd.flatten() {
            let t_path = t_entry.path();
            if !t_path.is_file() {
                continue;
            }
            let tag = t_entry.file_name().to_string_lossy().to_string();
            let Ok(text) = std::fs::read_to_string(&t_path) else { continue };
            let Ok(val) = serde_json::from_str::<Value>(&text) else { continue };
            let Some(layers) = val.get("layers").and_then(|v| v.as_array()) else { continue };
            for layer in layers {
                if layer.get("mediaType").and_then(|v| v.as_str())
                    == Some("application/vnd.ollama.image.model")
                {
                    if let Some(digest) = layer.get("digest").and_then(|v| v.as_str()) {
                        let blob_name = digest.replace(':', "-");
                        let blob_path = blobs_root.join(blob_name);
                        if blob_path.is_file() && is_valid_gguf_file(&blob_path) {
                            let canon = std::fs::canonicalize(&blob_path).unwrap_or(blob_path.clone());
                            if !out.iter().any(|m| {
                                std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone()) == canon
                            }) {
                                let size_bytes = std::fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
                                let (arch, _, ctx_len) = peek_gguf_info(&canon);
                                if is_embedding_arch(&arch) {
                                    continue;
                                }
                                out.push(LocalModel {
                                    name: format!("{m_name}:{tag}"),
                                    path: blob_path,
                                    size_bytes,
                                    source: "ollama",
                                    arch,
                                    quant: "GGUF".to_string(),
                                    ctx_len,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Discover all local GGUF models across `~/.underkeel/models`, `~/.cache/gguf-models`,
/// `~/.lmstudio/models`, and `~/.ollama/models` (zero duplicate copies needed).
pub fn list_local_models() -> Vec<LocalModel> {
    let mut out = Vec::new();
    let home = home_dir();
    scan_ggufs(&models_dir(), 3, "underkeel", &mut out);
    scan_ggufs(&home.join(".cache").join("gguf-models"), 2, "cache", &mut out);
    scan_ggufs(&home.join(".lmstudio").join("models"), 4, "lmstudio", &mut out);
    scan_ollama_models(&home, &mut out);
    out.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    out
}

/// Seamless one-click import of any local `.gguf` file into `~/.underkeel/models`
/// (defaults to zero-copy symlink; set `copy_file = true` to physically copy).
pub fn import_local_gguf(src: &Path, copy_file: bool) -> std::io::Result<LocalModel> {
    if !src.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("File not found: {}", src.display()),
        ));
    }
    if !is_valid_gguf_file(src) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Selected file is not a valid GGUF model (missing GGUF magic header).",
        ));
    }
    let dir = models_dir();
    std::fs::create_dir_all(&dir)?;
    let fname = src
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "Invalid filename"))?;
    let dst = dir.join(fname);
    let canon_src = std::fs::canonicalize(src)?;
    let same_target = dst.exists()
        && std::fs::canonicalize(&dst).map(|c| c == canon_src).unwrap_or(false);
    if !same_target {
        if dst.exists() || dst.symlink_metadata().is_ok() {
            let _ = std::fs::remove_file(&dst);
        }
        if copy_file {
            std::fs::copy(&canon_src, &dst)?;
        } else {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&canon_src, &dst)?;
            #[cfg(not(unix))]
            std::fs::copy(&canon_src, &dst)?;
        }
    }
    let size_bytes = std::fs::metadata(&canon_src).map(|m| m.len()).unwrap_or(0);
    let (arch, quant, ctx_len) = peek_gguf_info(&canon_src);
    let name = ALIASES
        .iter()
        .find(|a| a.filename.eq_ignore_ascii_case(fname))
        .map(|a| a.name.to_string())
        .unwrap_or_else(|| fname.trim_end_matches(".gguf").to_string());
    Ok(LocalModel {
        name,
        path: dst,
        size_bytes,
        source: "underkeel",
        arch,
        quant,
        ctx_len,
    })
}

/// Resolve a user model spec (alias like `qwen3:8b`, partial name, or file path) to a local GGUF path.
pub fn resolve_local(spec: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Some(direct);
    }
    let locals = list_local_models();
    if let Some(m) = locals.iter().find(|m| m.name.eq_ignore_ascii_case(spec)) {
        return Some(m.path.clone());
    }
    if let Some(alias) = ALIASES.iter().find(|a| a.name.eq_ignore_ascii_case(spec)) {
        if let Some(m) = locals.iter().find(|m| {
            m.path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|f| f.eq_ignore_ascii_case(alias.filename))
                .unwrap_or(false)
        }) {
            return Some(m.path.clone());
        }
    }
    let low = spec.to_ascii_lowercase();
    locals
        .into_iter()
        .find(|m| {
            m.name.to_ascii_lowercase().contains(&low)
                || m.path.to_string_lossy().to_ascii_lowercase().contains(&low)
        })
        .map(|m| m.path)
}

fn resolve_pull_target(spec: &str) -> std::io::Result<(String, String)> {
    if let Some(rest) = spec.strip_prefix("hf:") {
        let (r, f) = rest.split_once(':').ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Expected hf:<org>/<repo>:<filename.gguf>",
            )
        })?;
        Ok((r.to_string(), f.to_string()))
    } else if let Some(alias) = ALIASES.iter().find(|a| a.name.eq_ignore_ascii_case(spec)) {
        Ok((alias.hf_repo.to_string(), alias.filename.to_string()))
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "Unknown model alias '{spec}'. Known aliases: {} — or pass hf:<org>/<repo>:<file.gguf>",
                ALIASES.iter().map(|a| a.name).collect::<Vec<_>>().join(", ")
            ),
        ))
    }
}

/// Probe remote Content-Length via HTTP HEAD (`curl -fsIL`).
fn probe_content_length(url: &str) -> u64 {
    let Ok(out) = Command::new("curl")
        .args(["-fsIL", "--max-time", "10", url])
        .output()
    else {
        return 0;
    };
    let hdrs = String::from_utf8_lossy(&out.stdout);
    let mut total = 0u64;
    for line in hdrs.lines() {
        let low = line.to_ascii_lowercase();
        if let Some(val) = low.strip_prefix("content-length:") {
            if let Ok(n) = val.trim().parse::<u64>() {
                total = n;
            }
        }
    }
    total
}

/// Download a model alias or `hf:<org>/<repo>:<file.gguf>` with real-time progress callbacks.
/// Returns the saved local path once complete.
pub fn pull_model_with_progress<F>(spec: &str, mut on_progress: F) -> std::io::Result<PathBuf>
where
    F: FnMut(&PullProgress) -> bool,
{
    if let Some(existing) = resolve_local(spec) {
        let sz = std::fs::metadata(&existing).map(|m| m.len()).unwrap_or(0);
        let fname = existing
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(spec)
            .to_string();
        on_progress(&PullProgress {
            spec: spec.to_string(),
            filename: fname,
            downloaded_bytes: sz,
            total_bytes: sz,
            percent: 100.0,
            speed_mbps: 0.0,
            status: "ready".to_string(),
        });
        return Ok(existing);
    }
    let (repo, filename) = resolve_pull_target(spec)?;
    let dir = models_dir();
    std::fs::create_dir_all(&dir)?;
    let dst = dir.join(&filename);
    let tmp = dir.join(format!("{filename}.part"));
    let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}");
    let total_bytes = probe_content_length(&url);
    let start_bytes = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);

    on_progress(&PullProgress {
        spec: spec.to_string(),
        filename: filename.clone(),
        downloaded_bytes: start_bytes,
        total_bytes,
        percent: if total_bytes > 0 {
            (start_bytes as f64 / total_bytes as f64) * 100.0
        } else {
            0.0
        },
        speed_mbps: 0.0,
        status: "downloading".to_string(),
    });

    let mut child = Command::new("curl")
        .args(["-fLsS", "-C", "-", "-o"])
        .arg(&tmp)
        .arg(&url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;

    let t0 = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if !status.success() {
                let mut err_msg = String::new();
                if let Some(mut se) = child.stderr.take() {
                    let _ = se.read_to_string(&mut err_msg);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    format!("Download failed ({status}): {}", err_msg.trim()),
                ));
            }
            break;
        }
        let cur = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(start_bytes);
        let dt = t0.elapsed().as_secs_f64().max(0.05);
        let speed_mbps = (cur.saturating_sub(start_bytes) as f64 / 1_048_576.0) / dt;
        let pct = if total_bytes > 0 {
            ((cur as f64 / total_bytes as f64) * 100.0).min(99.9)
        } else {
            0.0
        };
        let keep_going = on_progress(&PullProgress {
            spec: spec.to_string(),
            filename: filename.clone(),
            downloaded_bytes: cur,
            total_bytes,
            percent: pct,
            speed_mbps,
            status: "downloading".to_string(),
        });
        if !keep_going {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "Download cancelled by client",
            ));
        }
        std::thread::sleep(Duration::from_millis(180));
    }

    std::fs::rename(&tmp, &dst)?;
    let final_sz = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(total_bytes);
    on_progress(&PullProgress {
        spec: spec.to_string(),
        filename,
        downloaded_bytes: final_sz,
        total_bytes: final_sz,
        percent: 100.0,
        speed_mbps: 0.0,
        status: "done".to_string(),
    });
    Ok(dst)
}

/// Download a model alias (e.g. `qwen3:8b`) or `hf:<org>/<repo>:<file.gguf>` from Hugging Face (CLI).
pub fn pull_model(spec: &str) -> std::io::Result<PathBuf> {
    if let Some(existing) = resolve_local(spec) {
        println!("Already available locally: {}", existing.display());
        return Ok(existing);
    }
    let (repo, filename) = resolve_pull_target(spec)?;
    let dir = models_dir();
    std::fs::create_dir_all(&dir)?;
    let dst = dir.join(&filename);
    let tmp = dir.join(format!("{filename}.part"));
    let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}");
    println!("Pulling {spec} -> {}", dst.display());
    println!("Source: {url}");

    let status = Command::new("curl")
        .args(["-fL", "--progress-bar", "-C", "-", "-o"])
        .arg(&tmp)
        .arg(&url)
        .status()?;
    if !status.success() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("curl download failed with status {status}"),
        ));
    }
    std::fs::rename(&tmp, &dst)?;
    println!("Saved {}", dst.display());
    Ok(dst)
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Live Hugging Face GGUF repository search (LM Studio-style model discovery).
pub fn search_hf_gguf(query: &str, limit: usize) -> Result<Value, String> {
    let q = url_encode_query(query.trim());
    let lim = limit.clamp(1, 20);
    let url = format!(
        "https://huggingface.co/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={lim}"
    );
    let out = Command::new("curl")
        .args(["-fsSL", "--max-time", "10", &url])
        .output()
        .map_err(|e| format!("curl error: {e}"))?;
    if !out.status.success() {
        return Err(format!("Hugging Face search failed ({})", out.status));
    }
    let arr: Vec<Value> = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("Invalid JSON from Hugging Face: {e}"))?;
    let mut items = Vec::with_capacity(arr.len());
    for m in arr {
        let id = m.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if id.is_empty() {
            continue;
        }
        let downloads = m.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = m.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        items.push(json!({
            "repo": id,
            "downloads": downloads,
            "likes": likes,
        }));
    }
    Ok(json!({ "models": items }))
}

/// List downloadable `.gguf` files (with sizes and inferred quant tags) inside a Hugging Face repo.
pub fn list_hf_gguf_files(repo: &str) -> Result<Value, String> {
    let clean = repo.trim();
    if !clean.contains('/') || clean.contains("..") || clean.contains(' ') {
        return Err("Invalid Hugging Face repo ID (expected org/model).".to_string());
    }
    let url = format!("https://huggingface.co/api/models/{clean}/tree/main");
    let out = Command::new("curl")
        .args(["-fsSL", "--max-time", "10", &url])
        .output()
        .map_err(|e| format!("curl error: {e}"))?;
    if !out.status.success() {
        return Err(format!("Hugging Face repo lookup failed ({})", out.status));
    }
    let arr: Vec<Value> = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("Invalid JSON from Hugging Face: {e}"))?;
    let locals = list_local_models();
    let mut files = Vec::new();
    for entry in arr {
        let path = entry.get("path").and_then(|v| v.as_str()).unwrap_or("");
        if !path.to_ascii_lowercase().ends_with(".gguf") || path.starts_with("mmproj") {
            continue;
        }
        let size = entry
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_u64())
            .or_else(|| entry.get("size").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let quant = infer_quant_from_name(path);
        let installed = locals.iter().any(|m| {
            m.path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|f| f.eq_ignore_ascii_case(path))
                .unwrap_or(false)
        });
        files.push(json!({
            "filename": path,
            "spec": format!("hf:{clean}:{path}"),
            "quant": quant,
            "size_bytes": size,
            "installed": installed,
        }));
    }
    files.sort_by_key(|v| v.get("size_bytes").and_then(|n| n.as_u64()).unwrap_or(0));
    Ok(json!({ "repo": clean, "files": files }))
}
