//! Ollama-style model registry, local GGUF auto-discovery, and resumable Hugging Face pull.

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct ModelAlias {
    pub name: &'static str,
    pub hf_repo: &'static str,
    pub filename: &'static str,
    pub description: &'static str,
}

pub const ALIASES: &[ModelAlias] = &[
    ModelAlias {
        name: "qwen3:0.6b",
        hf_repo: "Qwen/Qwen3-0.6B-GGUF",
        filename: "Qwen3-0.6B-Q8_0.gguf",
        description: "Qwen3 0.6B (Q8_0, 610 MB) — ultra-fast & draft model",
    },
    ModelAlias {
        name: "qwen3:8b",
        hf_repo: "Qwen/Qwen3-8B-GGUF",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        description: "Qwen3 8B (Q4_K_M, 5.0 GB) — flagship reasoning & coding",
    },
    ModelAlias {
        name: "llama3.2:3b",
        hf_repo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        description: "Llama 3.2 3B Instruct (Q4_K_M, 2.0 GB) — snappy generalist",
    },
    ModelAlias {
        name: "gemma4:12b",
        hf_repo: "lmstudio-community/gemma-4-12B-it-QAT-GGUF",
        filename: "gemma-4-12B-it-QAT-Q4_0.gguf",
        description: "Gemma 4 12B Instruct QAT (Q4_0, 7.0 GB)",
    },
];

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub source: &'static str,
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn models_dir() -> PathBuf {
    if let Ok(d) = std::env::var("UNDERKEEL_MODELS") {
        return PathBuf::from(d);
    }
    home_dir().join(".underkeel").join("models")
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
                if fname.starts_with("mmproj") {
                    continue;
                }
                let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                // Map back to canonical alias if filename matches
                let name = ALIASES
                    .iter()
                    .find(|a| a.filename.eq_ignore_ascii_case(fname))
                    .map(|a| a.name.to_string())
                    .unwrap_or_else(|| fname.trim_end_matches(".gguf").to_string());
                if !out.iter().any(|m| m.path == p) {
                    out.push(LocalModel { name, path: p, size_bytes, source });
                }
            }
        }
    }
}

/// Discover all local GGUF models across `~/.underkeel/models`, `~/.cache/gguf-models`,
/// and `~/.lmstudio/models` (zero duplicate copies needed).
pub fn list_local_models() -> Vec<LocalModel> {
    let mut out = Vec::new();
    let home = home_dir();
    scan_ggufs(&models_dir(), 3, "underkeel", &mut out);
    scan_ggufs(&home.join(".cache").join("gguf-models"), 2, "cache", &mut out);
    scan_ggufs(&home.join(".lmstudio").join("models"), 4, "lmstudio", &mut out);
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Resolve a user model spec (alias like `qwen3:8b`, partial name, or file path) to a local GGUF path.
pub fn resolve_local(spec: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Some(direct);
    }
    let locals = list_local_models();
    // Exact alias or filename stem match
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
    // Substring fallback (e.g. `qwen3-8b`)
    let low = spec.to_ascii_lowercase();
    locals
        .into_iter()
        .find(|m| m.name.to_ascii_lowercase().contains(&low) || m.path.to_string_lossy().to_ascii_lowercase().contains(&low))
        .map(|m| m.path)
}

/// Download a model alias (e.g. `qwen3:8b`) or `hf:<org>/<repo>:<file.gguf>` from Hugging Face.
pub fn pull_model(spec: &str) -> std::io::Result<PathBuf> {
    if let Some(existing) = resolve_local(spec) {
        println!("Already available locally: {}", existing.display());
        return Ok(existing);
    }
    let (repo, filename) = if let Some(rest) = spec.strip_prefix("hf:") {
        let (r, f) = rest.split_once(':').ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Expected hf:<org>/<repo>:<filename.gguf>",
            )
        })?;
        (r.to_string(), f.to_string())
    } else if let Some(alias) = ALIASES.iter().find(|a| a.name.eq_ignore_ascii_case(spec)) {
        (alias.hf_repo.to_string(), alias.filename.to_string())
    } else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "Unknown model alias '{spec}'. Known aliases: {} — or pass hf:<org>/<repo>:<file.gguf>",
                ALIASES.iter().map(|a| a.name).collect::<Vec<_>>().join(", ")
            ),
        ));
    };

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
