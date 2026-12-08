//! Unified Underkeel Engine wrapping both `GgufLlm` (Qwen3, Qwen2, Llama-3, Mistral, ...)
//! and `gemma::GemmaModel` (Gemma-4) behind a single streaming, tokenizer-integrated API.

use crate::core::KvFmt;
use crate::gemma::{self, GemmaCache, GemmaModel};
use crate::gguf::parse_typed;
use crate::gguf_llm::GgufLlm;
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::{ChatMessage, StreamDecoder, Tokenizer};
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub thinking: bool,
    pub ngram_k: Option<usize>,
    pub stop_strings: Vec<String>,
    pub auto_compact: bool,
    pub json_mode: bool,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            sampling: SamplingParams::greedy(),
            thinking: false,
            ngram_k: None,
            stop_strings: Vec::new(),
            auto_compact: false,
            json_mode: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StreamReport {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefix_hits: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub text: String,
    pub finish_reason: String,
    pub compacted: bool,
    pub kv_shifts: usize,
}

enum Backend {
    Standard(GgufLlm),
    /// Dense GGUF models on the CPU forward driver
    /// (crate::gguf_cpu): the route for machines where the core
    /// GPU runtime (Metal / CUDA) cannot be constructed, and for
    /// UNDERKEEL_CPU=1 anywhere.
    Cpu {
        model: crate::gguf_cpu::CpuLlm,
        cached_tokens: Vec<u32>,
    },
    Gemma4 {
        model: GemmaModel,
        cache: GemmaCache,
        cached_tokens: Vec<u32>,
    },
    /// Q4-B/C + Q4-D: qwen4exp runs on the platform-independent
    /// f32 forward driver (crate::qwen4_fwd) by default, or on
    /// the Metal device graph (crate::qwen4_metal) under
    /// UNDERKEEL_QWEN4_METAL=1.
    Qwen4 {
        model: Qwen4Backend,
        cached_tokens: Vec<u32>,
    },
}

/// The qwen4exp backend: the CPU f32 driver (default; the
/// semantic oracle) or the Q4-D Metal device graph. The generate
/// path talks to this enum only.
enum Qwen4Backend {
    Cpu(crate::qwen4_fwd::Qwen4Model),
    #[cfg(target_os = "macos")]
    Metal(crate::qwen4_metal::Qwen4MetalModel),
}

impl Qwen4Backend {
    fn reset(&mut self) {
        match self {
            Qwen4Backend::Cpu(m) => m.reset(),
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal(m) => m.reset(),
        }
    }

    fn pos(&self) -> usize {
        match self {
            Qwen4Backend::Cpu(m) => m.pos(),
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal(m) => m.pos(),
        }
    }

    fn forward_token(&mut self, tok: u32) -> Result<&[f32], String> {
        match self {
            Qwen4Backend::Cpu(m) => m.forward_token(tok),
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal(m) => m.forward_token(tok),
        }
    }

    fn forward_token_argmax(&mut self, tok: u32) -> Result<u32, String> {
        match self {
            Qwen4Backend::Cpu(m) => Ok(crate::sampler::argmax(m.forward_token(tok)?)),
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal(m) => m.forward_token_argmax(tok),
        }
    }

    /// Advance a prompt slice without producing logits. The CPU
    /// driver feeds token by token; the Metal path uses its
    /// batched prefill (which itself falls back to per-token
    /// feeding outside the batched regime).
    fn feed(&mut self, toks: &[u32]) -> Result<(), String> {
        match self {
            Qwen4Backend::Cpu(m) => {
                for &t in toks {
                    m.forward_token(t)?;
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal(m) => m.prefill(toks),
        }
    }
}

/// Whether the core GPU runtime (Metal on macOS, CUDA elsewhere)
/// can be constructed on this machine. Probed through the shared
/// runtime singleton, the same availability signal the Gemma core
/// path relies on. UNDERKEEL_CPU=1 forces the CPU route anywhere
/// (also how the CPU driver is exercised on GPU machines).
fn gpu_runtime_available() -> bool {
    if std::env::var("UNDERKEEL_CPU").map(|v| v != "0" && v != "off").unwrap_or(false) {
        return false;
    }
    crate::core::runtime()
        .lock()
        .map(|g| g.is_some())
        .unwrap_or(false)
}

/// Prepare a GemmaCache for the model's CPU forward to take over:
/// the CPU forward APPENDS each token's K/V to the per-layer Vecs,
/// so they must end exactly at `cache.len` (the core path, which
/// index-writes its own GPU KV, never had to maintain that). Called
/// only at a legal handoff: no live core KV state exists, or the
/// core already copied its KV back and marked the state dead (in
/// which case the Vecs are already the right length and this is a
/// no-op).
fn gemma_cpu_cache_sync(model: &GemmaModel, cache: &mut GemmaCache) {
    for l in 0..model.cfg.layers {
        let d = model.cfg.kv_heads[l] * model.cfg.layer_head_dim(l);
        cache.k[l].truncate(cache.len * d);
        cache.v[l].truncate(cache.len * d);
    }
}

/// Track B4: one greedy generation served by the megakernel
/// session (src/megakernel.rs). Mirrors the Backend::Cpu branch's
/// bookkeeping exactly: the session history plays the role of
/// cached_tokens — the request prefix (prompt minus its last
/// token) is rewound to the longest common prefix with the
/// session history, the remainder is fed as prefill, and decode
/// feeds each current token and streams the argmax prediction.
/// Returns (report, prefix_hits), or None if any feed fails (the
/// session has invalidated itself; the caller resets and falls
/// back). Greedy only — the caller has already checked
/// eligibility (greedy, no json mode, no ngram, context within
/// the ring cap).
#[cfg(feature = "gpu")]
fn mega_generate<F>(
    session: &mut crate::megakernel::MegaSession,
    model: &GemmaModel,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    opts: &GenerateOptions,
    stop_ids: &[u32],
    on_text: &mut F,
) -> Option<(StreamReport, usize)>
where
    F: FnMut(&str) -> bool,
{
    let prefix = &prompt_ids[..prompt_ids.len().saturating_sub(1)];
    let lcp = session
        .history
        .iter()
        .zip(prefix.iter())
        .take_while(|(a, b)| a == b)
        .count();
    session.rewind(lcp);

    let t0 = std::time::Instant::now();
    for &t in &prefix[lcp..] {
        session.feed(model, t)?;
    }
    let prefill_s = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let mut cur = *prompt_ids.last().unwrap_or(&2);
    let mut decoder = StreamDecoder::default();
    let mut full_text = String::new();
    let mut finish_reason = "length".to_string();
    let mut gen_count = 0usize;
    while gen_count < opts.max_tokens {
        let pred = session.feed(model, cur)?;
        if stop_ids.contains(&pred) {
            finish_reason = "stop".to_string();
            break;
        }
        gen_count += 1;
        cur = pred;
        let piece = decoder.push(tok, pred, true);
        if !piece.is_empty() {
            full_text.push_str(&piece);
            if !opts.stop_strings.is_empty()
                && opts.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s))
            {
                finish_reason = "stop".to_string();
                break;
            }
            if !on_text(&piece) {
                finish_reason = "stop".to_string();
                break;
            }
        }
    }
    let tail = decoder.flush();
    if !tail.is_empty() {
        full_text.push_str(&tail);
        let _ = on_text(&tail);
    }
    let decode_s = t1.elapsed().as_secs_f64();
    Some((
        StreamReport {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_count,
            prefix_hits: lcp,
            prefill_s,
            decode_s,
            text: full_text,
            finish_reason,
            compacted: false,
            kv_shifts: 0,
        },
        lcp,
    ))
}

pub struct UnderkeelEngine {
    pub model_name: String,
    pub model_path: PathBuf,
    pub arch: String,
    pub weight_bytes: u64,
    pub max_ctx: usize,
    pub kv_fmt: KvFmt,
    pub tokenizer: Tokenizer,
    last_prefix_hits: usize,
    backend: Backend,
}

impl UnderkeelEngine {
    /// Truthful execution path for the currently loaded model:
    /// - `"keel"` when executing on the Keel GPU kernel layer (Standard GgufLlm, Gemma4, or Qwen4 Metal)
    /// - `"cpu"` when executing on the CPU f32 fallback driver (e.g. Qwen4 without UNDERKEEL_QWEN4_METAL=1)
    /// - `"vulkan"` when the Gemma4 backend is configured to serve through the
    ///   wgpu/Vulkan offload (UNDERKEEL_GPU=1, `gpu` feature); per-call CPU
    ///   fallback still applies inside that path, as it does under `"keel"`.
    pub fn execution_path(&self) -> &'static str {
        match &self.backend {
            Backend::Standard(_) => "keel",
            Backend::Cpu { .. } => "cpu",
            Backend::Gemma4 { .. } => {
                #[cfg(feature = "gpu")]
                {
                    if crate::gpu::enabled() {
                        return "vulkan";
                    }
                }
                "keel"
            }
            Backend::Qwen4 { model, .. } => match model {
                Qwen4Backend::Cpu(_) => "cpu",
                #[cfg(target_os = "macos")]
                Qwen4Backend::Metal(_) => "keel",
            },
        }
    }

    pub fn load<P: AsRef<Path>>(path: P, model_name: &str, max_ctx: usize) -> std::io::Result<Self> {
        Self::load_with_kv(path, model_name, max_ctx, KvFmt::from_env())
    }

    pub fn load_with_kv<P: AsRef<Path>>(
        path: P,
        model_name: &str,
        max_ctx: usize,
        kv_fmt: KvFmt,
    ) -> std::io::Result<Self> {
        let p = path.as_ref();
        let mut f = File::open(p)?;
        let hdr = parse_typed(&mut f)?;
        let arch = hdr
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        if arch == "qwen4exp" {
            // Q4-A loader admission + Q4-B/C forward driver: the
            // (possibly split) file is fully parsed and every tensor
            // accounted for, then the f32 forward driver
            // (crate::qwen4_fwd) takes it. If the driver refuses (a
            // named structural gap or a weight dtype with no CPU row
            // dequantizer), the error carries the Q4-A admission report
            // plus the driver's exact refusal — never a generic
            // unsupported-architecture message.
            let model = crate::gguf_llm::GgufModel::open(p)?;
            let plan = crate::qwen4::build_plan(&model.hdr).map_err(|e| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, e)
            })?;
            // Q4-D: the Metal fast path behind an env flag. With
            // the flag set, the stage-6 device graph
            // (crate::qwen4_metal) takes the file; a refusal is
            // named and never falls back silently. The default
            // (flag unset or "0") is the verified CPU driver
            // below, unchanged.
            #[cfg(not(target_os = "macos"))]
            if std::env::var("UNDERKEEL_QWEN4_METAL").map_or(false, |v| v != "0") {
                eprintln!(
                    "[underkeel] UNDERKEEL_QWEN4_METAL is set, but the Q4-D Metal fast path \
                     is macOS-only; using the CPU forward driver on this platform."
                );
            }
            #[cfg(target_os = "macos")]
            if std::env::var("UNDERKEEL_QWEN4_METAL").map_or(false, |v| v != "0") {
                return match crate::qwen4_metal::Qwen4MetalModel::load(p, max_ctx.max(256)) {
                    Ok(mm) => {
                        let tokenizer = Tokenizer::from_gguf(p)?;
                        Ok(Self {
                            model_name: model_name.to_string(),
                            model_path: p.to_path_buf(),
                            arch,
                            weight_bytes: plan.total_bytes - plan.unsupported_bytes,
                            max_ctx: max_ctx.max(256),
                            kv_fmt: KvFmt::F32,
                            tokenizer,
                            last_prefix_hits: 0,
                            backend: Backend::Qwen4 {
                                model: Qwen4Backend::Metal(mm),
                                cached_tokens: Vec::new(),
                            },
                        })
                    }
                    Err(e) => Err(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        format!(
                            "{}\nMetal fast path (Q4-D) refused this file: {e}",
                            crate::qwen4::admission_message(&plan)
                        ),
                    )),
                };
            }
            match crate::qwen4_fwd::Qwen4Model::load(p) {
                Ok(qm) => {
                    let tokenizer = Tokenizer::from_gguf(p)?;
                    return Ok(Self {
                        model_name: model_name.to_string(),
                        model_path: p.to_path_buf(),
                        arch,
                        weight_bytes: plan.total_bytes - plan.unsupported_bytes,
                        max_ctx: max_ctx.max(256),
                        kv_fmt: KvFmt::F32,
                        tokenizer,
                        last_prefix_hits: 0,
                        backend: Backend::Qwen4 { model: Qwen4Backend::Cpu(qm), cached_tokens: Vec::new() },
                    });
                }
                Err(e) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        format!(
                            "{}\nForward driver (Q4-B/C) refused this file: {e}",
                            crate::qwen4::admission_message(&plan)
                        ),
                    ));
                }
            }
        }
        if arch != "gemma4" {
            let has_attn = hdr.tensor("blk.0.attn_q.weight").is_some()
                || hdr.tensor("blk.0.attn_qkv.weight").is_some();
            let has_dense_ffn = hdr.tensor("blk.0.ffn_down.weight").is_some()
                && hdr.tensor("blk.0.ffn_up.weight").is_some();
            let has_moe_ffn = hdr.tensor("blk.0.ffn_gate_exps.weight").is_some()
                && hdr.tensor("blk.0.ffn_up_exps.weight").is_some()
                && hdr.tensor("blk.0.ffn_down_exps.weight").is_some()
                && hdr.tensor("blk.0.ffn_gate_inp.weight").is_some();
            let has_ffn = (hdr.tensor("blk.0.ffn_norm.weight").is_some()
                || hdr.tensor("blk.0.post_attention_norm.weight").is_some())
                && (has_dense_ffn || has_moe_ffn);
            if !has_attn || !has_ffn {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    format!("Model architecture '{arch}' is not a supported chat Transformer GGUF (missing standard attention/FFN tensors)."),
                ));
            }
            for t in &hdr.tensors {
                if !matches!(t.dtype, 0 | 1 | 2 | 8 | 12 | 13 | 14 | 30 | 39) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        format!(
                            "Unsupported quantization dtype {} on tensor '{}'. Underkeel supports Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, MXFP4, F16, BF16, and F32.",
                            t.dtype, t.name
                        ),
                    ));
                }
            }
        }
        drop(f);

        let tokenizer = Tokenizer::from_gguf(p)?;
        let max_ctx = max_ctx.max(256);
        let (backend, weight_bytes, actual_kv_fmt) = if arch == "gemma4" {
            // Ensure CORE Metal defaults are enabled for Gemma-4.
            let m = GemmaModel::load(p.to_str().unwrap_or(""));
            let cache = GemmaCache::with_max_ctx(m.cfg.layers, max_ctx);
            let wb = std::fs::metadata(p).map(|md| md.len()).unwrap_or(0);
            // Report the format the core will actually run (its own
            // selection predicate), not the clamped request: with the
            // f16-by-default core, reporting from the request alone
            // mislabels live f16 caches as f32.
            let gfmt = if crate::gemma::core_kv_f16_enabled() {
                KvFmt::F16
            } else {
                KvFmt::F32
            };
            (
                Backend::Gemma4 {
                    model: m,
                    cache,
                    cached_tokens: Vec::new(),
                },
                wb,
                gfmt,
            )
        } else if gpu_runtime_available() {
            let mut llm = GgufLlm::load_with_kv(p, max_ctx, kv_fmt)?;
            llm.prefix_cache = true;
            let wb = llm.cfg.weight_bytes;
            let fmt = llm.kv_fmt();
            (Backend::Standard(llm), wb, fmt)
        } else {
            // No core GPU runtime on this machine (Steam Deck,
            // GPU-less Linux, Windows without NVIDIA): the dense
            // CPU forward driver takes the file instead of the load
            // dying in Runtime::new(). MoE files are refused by the
            // driver with a named error.
            let cpu = crate::gguf_cpu::CpuLlm::load(p, max_ctx)?;
            let wb = cpu.cfg.weight_bytes;
            (
                Backend::Cpu { model: cpu, cached_tokens: Vec::new() },
                wb,
                KvFmt::F32,
            )
        };

        Ok(Self {
            model_name: model_name.to_string(),
            model_path: p.to_path_buf(),
            arch,
            weight_bytes,
            max_ctx,
            kv_fmt: actual_kv_fmt,
            tokenizer,
            last_prefix_hits: 0,
            backend,
        })
    }

    pub fn as_standard_mut(&mut self) -> Option<&mut GgufLlm> {
        match &mut self.backend {
            Backend::Standard(llm) => Some(llm),
            Backend::Cpu { .. } => None,
            Backend::Gemma4 { .. } => None,
            Backend::Qwen4 { .. } => None,
        }
    }

    pub fn set_prefix_cache(&mut self, on: bool) {
        if let Backend::Standard(ref mut llm) = self.backend {
            llm.prefix_cache = on;
        }
    }

    pub fn kv_shifts(&self) -> usize {
        match &self.backend {
            Backend::Standard(llm) => llm.kv_shifts,
            Backend::Cpu { .. } => 0,
            Backend::Gemma4 { .. } => 0,
            Backend::Qwen4 { .. } => 0,
        }
    }

    pub fn kv_pos(&self) -> usize {
        match &self.backend {
            Backend::Standard(llm) => llm.pos,
            Backend::Cpu { model, .. } => model.pos,
            Backend::Gemma4 { cache, .. } => cache.len,
            Backend::Qwen4 { model, .. } => model.pos(),
        }
    }

    pub fn last_prefix_hits(&self) -> usize {
        match &self.backend {
            Backend::Standard(llm) => llm.last_prefix_hits,
            Backend::Cpu { .. } => 0,
            Backend::Gemma4 { .. } | Backend::Qwen4 { .. } => self.last_prefix_hits,
        }
    }

    pub fn kv_fmt_str(&self) -> &'static str {
        match self.kv_fmt {
            KvFmt::F32 => "f32",
            KvFmt::F16 => "f16",
            KvFmt::Q8_0 => "q8_0",
        }
    }

    pub fn quant(&self) -> String {
        let fname = self
            .model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        crate::registry::infer_quant_from_name(fname)
    }

    pub fn reset(&mut self) {
        match &mut self.backend {
            Backend::Standard(llm) => llm.reset(),
            Backend::Cpu { model, cached_tokens } => {
                model.reset();
                cached_tokens.clear();
            }
            Backend::Gemma4 { cache, cached_tokens, .. } => {
                cache.len = 0;
                // Round 6 hygiene (bug b): a cache that migrated its
                // GPU-resident KV back to CPU (attn_state == 2) must be
                // eligible for the GPU attention chain again after a
                // reset; leaving the state at 2 poisoned every later
                // generation in the process (all-CPU attention).
                cache.attn_state = 0;
                cached_tokens.clear();
                // Track B4: a reset also drops the megakernel
                // session's history (its buffers survive; the next
                // eligible request re-feeds from position 0).
                #[cfg(feature = "gpu")]
                if let Some(s) = cache.mega.as_mut() {
                    s.invalidate();
                }
            }
            Backend::Qwen4 { model, cached_tokens } => {
                model.reset();
                cached_tokens.clear();
            }
        }
    }

    /// Summarize older middle turns of a multi-turn conversation using the loaded model,
    /// preserving leading `system` messages + the last 2 turns, then resetting KV cleanly.
    pub fn compact_messages_force(&mut self, messages: &[ChatMessage]) -> (Vec<ChatMessage>, bool) {
        let sys_end = messages.iter().take_while(|m| m.role == "system").count();
        let non_sys = &messages[sys_end..];
        if non_sys.len() < 4 {
            return (messages.to_vec(), false);
        }
        let keep_tail = 2usize.min(non_sys.len());
        let middle = &non_sys[..non_sys.len() - keep_tail];
        let tail = &non_sys[non_sys.len() - keep_tail..];

        let mut transcript = String::new();
        for m in middle {
            transcript.push_str(&format!("{}: {}\n", m.role, m.content));
        }
        // Keep the compaction input well within the context window.
        if transcript.len() > 8000 {
            transcript.truncate(8000);
        }
        let sum_msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are a precise conversation compactor. Summarize concisely in bullet points, preserving every key fact, decision, number, identifier, and user preference.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: format!("Summarize this earlier conversation:\n\n{transcript}"),
            },
        ];
        self.reset();
        let sum_opts = GenerateOptions {
            max_tokens: 256,
            sampling: SamplingParams::greedy(),
            thinking: false,
            ngram_k: None,
            stop_strings: Vec::new(),
            auto_compact: false,
            json_mode: false,
        };
        let sum_prompt = self.tokenizer.format_chat(&sum_msgs, true, false);
        let sum_ids = self.tokenizer.encode(&sum_prompt, false, true);
        let sum_rep = self.generate_ids_stream(&sum_ids, &sum_opts, |_| true);
        self.reset();

        let mut out = Vec::with_capacity(sys_end + 1 + tail.len());
        out.extend_from_slice(&messages[..sys_end]);
        out.push(ChatMessage {
            role: "system".into(),
            content: format!("[Compacted earlier conversation summary]\n{}", sum_rep.text.trim()),
        });
        out.extend_from_slice(tail);
        (out, true)
    }

    pub fn chat_stream<F>(&mut self, messages: &[ChatMessage], opts: &GenerateOptions, on_text: F) -> StreamReport
    where
        F: FnMut(&str) -> bool,
    {
        let mut active_msgs: std::borrow::Cow<[ChatMessage]> = std::borrow::Cow::Borrowed(messages);
        let mut compacted = false;
        let formatted = self.tokenizer.format_chat(&active_msgs, true, opts.thinking);
        let mut ids = self.tokenizer.encode(&formatted, false, true);
        let threshold = (self.max_ctx * 85) / 100;
        if opts.auto_compact && ids.len() >= threshold {
            let (new_msgs, did) = self.compact_messages_force(&active_msgs);
            if did {
                compacted = true;
                active_msgs = std::borrow::Cow::Owned(new_msgs);
                let new_fmt = self.tokenizer.format_chat(&active_msgs, true, opts.thinking);
                ids = self.tokenizer.encode(&new_fmt, false, true);
            }
        }
        let mut rep = self.generate_ids_stream(&ids, opts, on_text);
        rep.compacted = compacted;
        rep
    }

    /// Track B4 megakernel serve path (Gemma4 backend only; see
    /// src/megakernel.rs for the session design). Returns
    /// Some(report) when the request was fully served by the loop
    /// session. Returns None — with the cache left in exactly the
    /// state the normal dispatch expects — when the backend is not
    /// Gemma4, the knob is off, the request is ineligible, the
    /// session cannot be built, or a feed fails mid-request (the
    /// session invalidates itself on any feed failure; the cache is
    /// then reset to empty and the normal dispatch re-runs the
    /// request from scratch, so a failure can cost a re-run but can
    /// never corrupt state; if pieces were already streamed, the
    /// re-run streams them again; the failed session is dropped
    /// first, so the fallback path gets the GPU to itself).
    ///
    /// Ownership: while the loop owns the cache's K/V
    /// (attn_state == 3), no other path can read it (the rings live
    /// in the loop's STATE image). A non-eligible request therefore
    /// first resets the cache to empty and DROPS the session — the
    /// same full-reset discipline the Qwen4 branch uses for
    /// non-rewindable state, plus buffer release: this APU fits
    /// only one ~7 GB GPU weight tenant, so the loop and the
    /// engine's GPU path never hold weights at the same time. If
    /// the engine path claims the device first (or after a drop),
    /// the loop never builds in this process.
    #[cfg(feature = "gpu")]
    fn try_mega_gemma4<F>(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenerateOptions,
        stop_ids: &[u32],
        on_text: &mut F,
    ) -> Option<StreamReport>
    where
        F: FnMut(&str) -> bool,
    {
        let Backend::Gemma4 { model, cache, cached_tokens } = &mut self.backend else {
            return None;
        };
        let eligible = crate::gpu::megakernel_enabled()
            && opts.sampling.is_greedy()
            && !opts.json_mode
            && opts.ngram_k.is_none()
            && prompt_ids.len() + opts.max_tokens <= crate::megakernel::CAP
            && crate::megakernel::geometry_ok(model);
        if cache.attn_state == 3 && !eligible {
            cache.len = 0;
            cache.attn_state = 0;
            cached_tokens.clear();
            // Drop the session outright, not just its history:
            // its ~7 GB of device buffers must be released BEFORE
            // the fallback path uploads its own weight copy. On
            // this APU, two live GPU weight tenants exhaust
            // RADV's command-submission memory and the second
            // upload device-loses (observed live, §15 of the Deck
            // Vulkan port plan). The next eligible request
            // rebuilds the session — unless the fallback path has
            // claimed the device by then (see the build gate
            // below), in which case this process stays on the
            // engine path for good.
            cache.mega = None;
            self.last_prefix_hits = 0;
        }
        if !eligible {
            return None;
        }
        if cache.mega.is_none() {
            // One GPU tenant per process: if the engine's own GPU
            // path already claimed the device, the loop never
            // builds here — its second ~7 GB weight copy is what
            // device-loses (see above).
            if crate::gpu::device_claimed() {
                return None;
            }
            cache.mega = crate::megakernel::MegaSession::build(model);
            if crate::gpu::debug() {
                eprintln!("[mega] session build -> {}", cache.mega.is_some());
            }
            if cache.mega.is_none() {
                return None;
            }
        }
        let mut session = cache.mega.take().unwrap();
        let outcome = mega_generate(
            &mut session,
            model,
            &self.tokenizer,
            prompt_ids,
            opts,
            stop_ids,
            on_text,
        );
        match outcome {
            Some((rep, lcp)) => {
                if crate::gpu::debug() {
                    eprintln!(
                        "[mega] served via megakernel: prompt={} gen={} prefix_hits={}",
                        prompt_ids.len(),
                        rep.generated_tokens,
                        lcp
                    );
                }
                cache.len = session.history.len();
                *cached_tokens = session.history.clone();
                cache.attn_state = 3;
                cache.mega = Some(session);
                self.last_prefix_hits = lcp;
                Some(rep)
            }
            None => {
                // Drop the session: a failed session is never
                // reused, and its buffers must not crowd the
                // fallback path's GPU work (see the ownership
                // reset above).
                drop(session);
                cache.mega = None;
                cache.len = 0;
                cache.attn_state = 0;
                cached_tokens.clear();
                self.last_prefix_hits = 0;
                None
            }
        }
    }

    pub fn generate_stream<F>(&mut self, prompt: &str, opts: &GenerateOptions, on_text: F) -> StreamReport
    where
        F: FnMut(&str) -> bool,
    {
        let ids = self.tokenizer.encode(prompt, true, true);
        self.generate_ids_stream(&ids, opts, on_text)
    }

    pub fn generate_ids_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenerateOptions,
        mut on_text: F,
    ) -> StreamReport
    where
        F: FnMut(&str) -> bool,
    {
        let stop_ids = self.tokenizer.stop_ids.clone();
        // Track B4: megakernel serve path (Gemma4 backend only).
        // Eligible requests are served entirely by the loop
        // session; everything else falls through to the dispatch
        // below (try_mega_gemma4 applies the mega-ownership reset
        // first when the cache is mega-owned).
        #[cfg(feature = "gpu")]
        {
            if let Some(rep) = self.try_mega_gemma4(prompt_ids, opts, &stop_ids, &mut on_text) {
                return rep;
            }
        }
        let mut decoder = StreamDecoder::default();
        let mut full_text = String::new();
        let mut finish_reason = "length".to_string();

        match &mut self.backend {
            Backend::Standard(llm) => {
                let shifts_before = llm.kv_shifts;
                let tok = &self.tokenizer;
                let json_vocab = if opts.json_mode { Some(tok.decoded_vocab_bytes()) } else { None };
                let mut user_stopped = false;
                let st = llm.generate_stream_ex(
                    prompt_ids,
                    opts.max_tokens,
                    &opts.sampling,
                    &stop_ids,
                    opts.ngram_k,
                    json_vocab,
                    |id| {
                        let piece = decoder.push(tok, id, true);
                        if !piece.is_empty() {
                            full_text.push_str(&piece);
                            if !opts.stop_strings.is_empty()
                                && opts.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s))
                            {
                                user_stopped = true;
                                return false;
                            }
                            if !on_text(&piece) {
                                user_stopped = true;
                                return false;
                            }
                        }
                        true
                    },
                );
                let tail = decoder.flush();
                if !tail.is_empty() {
                    full_text.push_str(&tail);
                    let _ = on_text(&tail);
                }
                if user_stopped || st.tokens.len() < opts.max_tokens {
                    finish_reason = "stop".to_string();
                }
                StreamReport {
                    prompt_tokens: prompt_ids.len(),
                    generated_tokens: st.tokens.len(),
                    prefix_hits: llm.last_prefix_hits,
                    prefill_s: st.prefill_s,
                    decode_s: st.decode_s,
                    text: full_text,
                    finish_reason,
                    compacted: false,
                    kv_shifts: llm.kv_shifts.saturating_sub(shifts_before),
                }
            }
            Backend::Cpu { model, cached_tokens } => {
                let prefix = &prompt_ids[..prompt_ids.len().saturating_sub(1)];
                let lcp = cached_tokens
                    .iter()
                    .zip(prefix.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                cached_tokens.truncate(lcp);
                model.rewind(lcp);

                let t0 = std::time::Instant::now();
                for &t in &prefix[lcp..] {
                    model.forward_logits(t);
                    cached_tokens.push(t);
                }
                let prefill_s = t0.elapsed().as_secs_f64();

                let t1 = std::time::Instant::now();
                let mut cur = *prompt_ids.last().unwrap_or(&2);
                let mut history = prompt_ids.to_vec();
                let mut gen_count = 0usize;
                let mut sampler = Sampler::new(opts.sampling.clone());
                let greedy = opts.sampling.is_greedy();
                let json_vocab = if opts.json_mode { Some(self.tokenizer.decoded_vocab_bytes()) } else { None };
                let mut json_fsm = if opts.json_mode { Some(crate::sampler::JsonConstraint::new()) } else { None };

                while gen_count < opts.max_tokens {
                    let pred = if let (Some(vb), Some(ref mut fsm)) = (json_vocab, &mut json_fsm) {
                        let logits = model.forward_logits(cur);
                        let id = sampler.sample_with_filter(logits, &history, |cand| {
                            vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                        });
                        if let Some(bytes) = vb.get(id as usize) {
                            fsm.advance(bytes);
                        }
                        id
                    } else if greedy {
                        crate::sampler::argmax(model.forward_logits(cur))
                    } else {
                        sampler.sample(model.forward_logits(cur), &history)
                    };
                    cached_tokens.push(cur);
                    if stop_ids.contains(&pred) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    gen_count += 1;
                    history.push(pred);
                    cur = pred;
                    let piece = decoder.push(&self.tokenizer, pred, true);
                    if !piece.is_empty() {
                        full_text.push_str(&piece);
                        if !opts.stop_strings.is_empty()
                            && opts.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s))
                        {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        if !on_text(&piece) {
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                    if json_fsm.as_ref().map(|f| f.is_done()).unwrap_or(false) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                let tail = decoder.flush();
                if !tail.is_empty() {
                    full_text.push_str(&tail);
                    let _ = on_text(&tail);
                }
                let decode_s = t1.elapsed().as_secs_f64();
                StreamReport {
                    prompt_tokens: prompt_ids.len(),
                    generated_tokens: gen_count,
                    prefix_hits: lcp,
                    prefill_s,
                    decode_s,
                    text: full_text,
                    finish_reason,
                    compacted: false,
                    kv_shifts: 0,
                }
            }
            Backend::Gemma4 { model, cache, cached_tokens } => {
                let prefix = &prompt_ids[..prompt_ids.len().saturating_sub(1)];
                let lcp = cached_tokens
                    .iter()
                    .zip(prefix.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                cached_tokens.truncate(lcp);
                cache.len = lcp;
                self.last_prefix_hits = lcp;

                let t0 = std::time::Instant::now();
                // Batched prefill for remaining prefix tokens (k <= 64 via FP16-MMA!)
                let rem_prefix = &prefix[lcp..];
                let mut idx = 0usize;
                // CPU takeover latch: set when the core path declines
                // AND the model's own CPU forward may legally own
                // this cache (no live core KV state: the runtime is
                // absent, as on a GPU-less machine, or the core
                // handed its KV back and marked the state dead).
                // Once latched, the rest of this call stays on CPU;
                // the core never re-engages over CPU-populated KV.
                // Before this fallback existed, a GPU-less machine
                // got gen=0 here: every core call declined and the
                // decode loop broke on its first token.
                let mut cpu_only = false;
                while idx < rem_prefix.len() {
                    let rem = rem_prefix.len() - idx;
                    if !cpu_only && rem >= 2 {
                        let k = rem.min(64);
                        if gemma::forward_core_batch_greedy(model, &rem_prefix[idx..idx + k], false, cache).is_some() {
                            cached_tokens.extend_from_slice(&rem_prefix[idx..idx + k]);
                            idx += k;
                            continue;
                        }
                    }
                    if !cpu_only {
                        if gemma::forward_core(model, rem_prefix[idx], cache).is_some() {
                            cached_tokens.push(rem_prefix[idx]);
                            idx += 1;
                            continue;
                        }
                        if cache.core.as_ref().is_some_and(|kv| !kv.dead) {
                            // A live core state declined without
                            // handing its KV back: the CPU forward
                            // cannot see that KV, so prefill stops
                            // here rather than corrupting the cache.
                            break;
                        }
                        cpu_only = true;
                        gemma_cpu_cache_sync(model, cache);
                    }
                    let _ = model.forward(rem_prefix[idx], cache);
                    cached_tokens.push(rem_prefix[idx]);
                    idx += 1;
                }
                let prefill_s = t0.elapsed().as_secs_f64();

                let t1 = std::time::Instant::now();
                let mut cur = *prompt_ids.last().unwrap_or(&2);
                let mut history = prompt_ids.to_vec();
                let mut gen_count = 0usize;
                let mut sampler = Sampler::new(opts.sampling.clone());
                let greedy = opts.sampling.is_greedy();
                let json_vocab = if opts.json_mode { Some(self.tokenizer.decoded_vocab_bytes()) } else { None };
                let mut json_fsm = if opts.json_mode { Some(crate::sampler::JsonConstraint::new()) } else { None };

                while gen_count < opts.max_tokens {
                    let pred = if cpu_only {
                        if let (Some(vb), Some(ref mut fsm)) = (json_vocab, &mut json_fsm) {
                            let logits = model.forward(cur, cache);
                            let id = sampler.sample_with_filter(&logits, &history, |cand| {
                                vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                            });
                            if let Some(bytes) = vb.get(id as usize) {
                                fsm.advance(bytes);
                            }
                            id
                        } else if greedy {
                            model.forward_greedy(cur, cache)
                        } else {
                            let logits = model.forward(cur, cache);
                            sampler.sample(&logits, &history)
                        }
                    } else if let (Some(vb), Some(ref mut fsm)) = (json_vocab, &mut json_fsm) {
                        match gemma::forward_core(model, cur, cache) {
                            Some(logits) => {
                                let id = sampler.sample_with_filter(&logits, &history, |cand| {
                                    vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                                });
                                if let Some(bytes) = vb.get(id as usize) {
                                    fsm.advance(bytes);
                                }
                                id
                            }
                            None => {
                                if cache.core.as_ref().is_some_and(|kv| !kv.dead) {
                                    break;
                                }
                                cpu_only = true;
                                gemma_cpu_cache_sync(model, cache);
                                let logits = model.forward(cur, cache);
                                let id = sampler.sample_with_filter(&logits, &history, |cand| {
                                    vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                                });
                                if let Some(bytes) = vb.get(id as usize) {
                                    fsm.advance(bytes);
                                }
                                id
                            }
                        }
                    } else if greedy {
                        if let Some(id) = gemma::forward_core_greedy(model, cur, cache) {
                            id
                        } else if let Some(logits) = gemma::forward_core(model, cur, cache) {
                            crate::sampler::argmax(&logits)
                        } else if cache.core.as_ref().map_or(true, |kv| kv.dead) {
                            cpu_only = true;
                            gemma_cpu_cache_sync(model, cache);
                            model.forward_greedy(cur, cache)
                        } else {
                            break;
                        }
                    } else if let Some(logits) = gemma::forward_core(model, cur, cache) {
                        sampler.sample(&logits, &history)
                    } else if cache.core.as_ref().map_or(true, |kv| kv.dead) {
                        cpu_only = true;
                        gemma_cpu_cache_sync(model, cache);
                        let logits = model.forward(cur, cache);
                        sampler.sample(&logits, &history)
                    } else {
                        break;
                    };
                    cached_tokens.push(cur);
                    if stop_ids.contains(&pred) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    gen_count += 1;
                    history.push(pred);
                    cur = pred;
                    let piece = decoder.push(&self.tokenizer, pred, true);
                    if !piece.is_empty() {
                        full_text.push_str(&piece);
                        if !opts.stop_strings.is_empty()
                            && opts.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s))
                        {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        if !on_text(&piece) {
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                    if json_fsm.as_ref().map(|f| f.is_done()).unwrap_or(false) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                let tail = decoder.flush();
                if !tail.is_empty() {
                    full_text.push_str(&tail);
                    let _ = on_text(&tail);
                }
                let decode_s = t1.elapsed().as_secs_f64();
                if std::env::var_os("GEMMA_STATS").is_some() {
                    let (n, tot, mv, at) = crate::gemma::forward_stats();
                    if n > 0 {
                        eprintln!(
                            "[stats] forwards={} total={:.1}ms/fwd matvec={:.1}ms/fwd attn={:.1}ms/fwd other={:.1}ms/fwd",
                            n,
                            tot / n as f64,
                            mv / n as f64,
                            at / n as f64,
                            (tot - mv - at) / n as f64
                        );
                    }
                }
                StreamReport {
                    prompt_tokens: prompt_ids.len(),
                    generated_tokens: gen_count,
                    prefix_hits: lcp,
                    prefill_s,
                    decode_s,
                    text: full_text,
                    finish_reason,
                    compacted: false,
                    kv_shifts: 0,
                }
            }
            Backend::Qwen4 { model, cached_tokens } => {
                // The recurrent state cannot rewind: a prompt that does
                // not extend the cached token stream forces a reset and
                // a full replay of the prompt prefix.
                let want = &prompt_ids[..prompt_ids.len().saturating_sub(1)];
                let mut lcp = cached_tokens
                    .iter()
                    .zip(want.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if lcp < cached_tokens.len() {
                    model.reset();
                    cached_tokens.clear();
                    lcp = 0;
                }
                self.last_prefix_hits = lcp;
                let t0 = std::time::Instant::now();
                let mut feed_failed = false;
                match model.feed(&want[lcp..]) {
                    Ok(()) => cached_tokens.extend_from_slice(&want[lcp..]),
                    Err(_) => {
                        // A failed feed can leave the recurrent
                        // state partially advanced; drop it so the
                        // next prompt replays from a clean state
                        // instead of trusting the prefix cache.
                        model.reset();
                        cached_tokens.clear();
                        feed_failed = true;
                    }
                }
                let prefill_s = t0.elapsed().as_secs_f64();

                let t1 = std::time::Instant::now();
                let mut cur = *prompt_ids.last().unwrap_or(&2);
                let mut history = prompt_ids.to_vec();
                let mut gen_count = 0usize;
                let mut sampler = Sampler::new(opts.sampling.clone());
                let greedy = opts.sampling.is_greedy();
                let json_vocab = if opts.json_mode { Some(self.tokenizer.decoded_vocab_bytes()) } else { None };
                let mut json_fsm = if opts.json_mode { Some(crate::sampler::JsonConstraint::new()) } else { None };

                while !feed_failed && gen_count < opts.max_tokens {
                    let pred = if greedy && json_fsm.is_none() {
                        let id = match model.forward_token_argmax(cur) {
                            Ok(id) => id,
                            Err(_) => break,
                        };
                        cached_tokens.push(cur);
                        id
                    } else {
                        let logits = match model.forward_token(cur) {
                            Ok(l) => l.to_vec(),
                            Err(_) => break,
                        };
                        cached_tokens.push(cur);
                        if let (Some(vb), Some(ref mut fsm)) = (json_vocab.as_ref(), &mut json_fsm) {
                            let id = sampler.sample_with_filter(&logits, &history, |cand| {
                                vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                            });
                            if let Some(bytes) = vb.get(id as usize) {
                                fsm.advance(bytes);
                            }
                            id
                        } else if greedy {
                            crate::sampler::argmax(&logits)
                        } else {
                            sampler.sample(&logits, &history)
                        }
                    };
                    if stop_ids.contains(&pred) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    gen_count += 1;
                    history.push(pred);
                    cur = pred;
                    let piece = decoder.push(&self.tokenizer, pred, true);
                    if !piece.is_empty() {
                        full_text.push_str(&piece);
                        if !opts.stop_strings.is_empty()
                            && opts.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s))
                        {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        if !on_text(&piece) {
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                    if json_fsm.as_ref().map(|f| f.is_done()).unwrap_or(false) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                let tail = decoder.flush();
                if !tail.is_empty() {
                    full_text.push_str(&tail);
                    let _ = on_text(&tail);
                }
                let decode_s = t1.elapsed().as_secs_f64();
                StreamReport {
                    prompt_tokens: prompt_ids.len(),
                    generated_tokens: gen_count,
                    prefix_hits: lcp,
                    prefill_s,
                    decode_s,
                    text: full_text,
                    finish_reason,
                    compacted: false,
                    kv_shifts: 0,
                }
            }
        }
    }

    /// GPT-OSS Milestone A gate harness (harness-only): teacher-forced
    /// full-logit dump over a fixed token stream, one f32 row per input
    /// token, for the KL-class comparison against llama.cpp's
    /// ref_logits tool on the same stream and file.
    pub fn logit_dump(&mut self, tokens: &[u32], out_path: &str) {
        use std::io::Write as _;
        let llm = match &mut self.backend {
            Backend::Standard(llm) => llm,
            _ => {
                eprintln!("logitdump: standard (GGUF) backend only");
                return;
            }
        };
        let f = std::fs::File::create(out_path).expect("create logit dump");
        let mut w = std::io::BufWriter::new(f);
        llm.reset();
        for (i, &tok) in tokens.iter().enumerate() {
            let row = llm.forward_logits(tok);
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4)
            };
            w.write_all(bytes).expect("write logit row");
            if (i + 1) % 500 == 0 {
                eprintln!("logitdump: {}/{}", i + 1, tokens.len());
            }
        }
        w.flush().expect("flush logit dump");
        eprintln!("logitdump: wrote {} rows to {out_path}", tokens.len());
    }

    /// SPEC-VERIFY M1 harness (prototype, env-gated by the engine path
    /// itself): mode "check" compares batched-verify logits against
    /// sequential decode per position; mode "bench" replays a recorded
    /// greedy stream through verify passes and reports per-round wall +
    /// implied GB/s on the litmus union-bytes accounting.
    pub fn spec_verify_run(
        &mut self,
        prompts: &[Vec<u32>],
        k: usize,
        mode: &str,
        passes: usize,
        gen: usize,
    ) {
        fn argmax(l: &[f32]) -> u32 {
            let mut bi = 0u32;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in l.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i as u32;
                }
            }
            bi
        }
        fn kl_psq(p: &[f32], q: &[f32]) -> f64 {
            let mxp = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mxq = q.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sp = 0f64;
            let mut sq = 0f64;
            for i in 0..p.len() {
                sp += (p[i] - mxp).exp() as f64;
                sq += (q[i] - mxq).exp() as f64;
            }
            let mut kl = 0f64;
            for i in 0..p.len() {
                let pi = ((p[i] - mxp).exp() as f64 / sp).max(1e-12);
                let qi = ((q[i] - mxq).exp() as f64 / sq).max(1e-12);
                kl += pi * (pi.ln() - qi.ln());
            }
            kl
        }
        let llm = match &mut self.backend {
            Backend::Standard(llm) => llm,
            _ => {
                eprintln!("specverify: standard (GGUF) backend only");
                return;
            }
        };
        if mode == "check" {
            for (pi, prompt) in prompts.iter().enumerate() {
                let cur = *prompt.last().expect("prompt");
                // Sequential reference: feed cur, then the greedy chain.
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut inputs: Vec<u32> = vec![cur];
                let mut seq_rows: Vec<Vec<f32>> = Vec::with_capacity(k);
                for i in 0..k {
                    let l = llm.forward_logits(inputs[i]).to_vec();
                    if inputs.len() < k {
                        inputs.push(argmax(&l));
                    }
                    seq_rows.push(l);
                }
                // Batched verify over the same inputs.
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let ver_rows = match llm.spec_verify_logits(&inputs) {
                    Some(r) => r,
                    None => {
                        println!("check prompt[{pi}] k={k}: VERIFY DECLINED (gate/fused/cap)");
                        continue;
                    }
                };
                for i in 0..k {
                    let (a, b) = (&seq_rows[i], &ver_rows[i]);
                    let (aa, ab) = (argmax(a), argmax(b));
                    let mut maxd = 0f32;
                    for j in 0..a.len() {
                        maxd = maxd.max((a[j] - b[j]).abs());
                    }
                    println!(
                        "check prompt[{pi}] k={k} pos[{i}]: argmax seq={aa} ver={ab} agree={} max|dlogit|={:.6} KL(seq||ver)={:.8}",
                        aa == ab,
                        maxd,
                        kl_psq(a, b)
                    );
                }
            }
        } else if mode == "checkbig" {
            // SPEC-VERIFY M2 Step 2 gate harness: long-stream verify
            // vs sequential comparison at EVERY position, aggregated.
            // Positions per prompt = gen (the gate run uses --gen 448
            // with the 6 standard seeds = 2,688 positions at any k).
            // Phase A records the sequential greedy chain (inputs +
            // logit rows); Phase B replays the same inputs through
            // verify passes and compares row by row.
            let mut tot_pos = 0usize;
            let mut tot_agree = 0usize;
            let mut sum_kl_sv = 0f64;
            let mut sum_kl_vs = 0f64;
            let mut max_dlogit = 0f32;
            'prompts: for (pi, prompt) in prompts.iter().enumerate() {
                let cur = *prompt.last().expect("prompt");
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut inputs: Vec<u32> = Vec::with_capacity(gen + 1);
                let mut seq_rows: Vec<Vec<f32>> = Vec::with_capacity(gen);
                inputs.push(cur);
                for i in 0..gen {
                    let l = llm.forward_logits(inputs[i]).to_vec();
                    inputs.push(argmax(&l));
                    seq_rows.push(l);
                }
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                for (ci, chunk) in inputs[..gen].chunks(k).enumerate() {
                    let ver_rows = match llm.spec_verify_logits(chunk) {
                        Some(r) => r,
                        None => {
                            println!("checkbig prompt[{pi}]: VERIFY DECLINED at chunk {ci}");
                            break 'prompts;
                        }
                    };
                    for (j, vr) in ver_rows.iter().enumerate() {
                        let sr = &seq_rows[ci * k + j];
                        if argmax(sr) == argmax(vr) {
                            tot_agree += 1;
                        }
                        sum_kl_sv += kl_psq(sr, vr);
                        sum_kl_vs += kl_psq(vr, sr);
                        for t in 0..sr.len() {
                            let d = (sr[t] - vr[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                        tot_pos += 1;
                    }
                }
                println!(
                    "checkbig prompt[{pi}]: cumulative positions={tot_pos} agree={tot_agree}"
                );
            }
            let n = tot_pos.max(1) as f64;
            println!(
                "checkbig SUMMARY: positions={tot_pos} agree={tot_agree} ({:.4}%) meanKL(seq||ver)={:.3e} meanKL(ver||seq)={:.3e} max|dlogit|={:.6}",
                100.0 * tot_agree as f64 / n,
                sum_kl_sv / n,
                sum_kl_vs / n,
                max_dlogit
            );
        } else if mode == "bench" {
            let prompt = &prompts[0];
            let cur = *prompt.last().expect("prompt");
            // Record a real greedy input stream from sequential decode.
            llm.reset();
            llm.prefill(&prompt[..prompt.len() - 1], true);
            let mut stream: Vec<u32> = vec![cur];
            while stream.len() < gen {
                let l = llm.forward_logits(*stream.last().unwrap()).to_vec();
                stream.push(argmax(&l));
            }
            stream.truncate(gen);
            let union_gb = match k {
                1 => 2.01f64,
                2 => 3.07,
                4 => 4.98,
                _ => 0.891 + 128.0 * (1.0 - (1.0f64 - 8.0 / 128.0).powi(k as i32)) * (1.097 / 8.0),
            };
            let slot_gb = 0.891 + (k * 8) as f64 * (1.097 / 8.0);
            let mut all_ms: Vec<f64> = Vec::new();
            for p in 0..passes {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut pass_ms: Vec<f64> = Vec::new();
                for chunk in stream.chunks(k) {
                    let t0 = std::time::Instant::now();
                    let ok = llm.forward_moe_verify(chunk);
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    assert!(ok, "spec-verify declined mid-bench");
                    pass_ms.push(dt);
                }
                pass_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = pass_ms[pass_ms.len() / 2];
                println!(
                    "bench pass[{p}] k={k}: rounds={} median={:.3} ms  union {:.1} GB/s  slot {:.1} GB/s  min={:.3} max={:.3}",
                    pass_ms.len(),
                    med,
                    union_gb / (med / 1e3),
                    slot_gb / (med / 1e3),
                    pass_ms[0],
                    pass_ms[pass_ms.len() - 1]
                );
                all_ms.extend(pass_ms);
            }
            all_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = all_ms[all_ms.len() / 2];
            println!(
                "bench ALL k={k}: rounds={} median={:.3} ms  union {:.1} GB/s  slot {:.1} GB/s",
                all_ms.len(),
                med,
                union_gb / (med / 1e3),
                slot_gb / (med / 1e3)
            );
        } else {
            eprintln!("specverify: unknown mode {mode} (check|bench)");
        }
    }


    /// Run an isolated pure `n=1` decode benchmark (no streaming overhead) matching `llama-bench`.

    /// PHASE21 gate harness — the M2 checkbig instrument pointed at
    /// the DECODE path. Records a sequential greedy chain with full
    /// logit rows under the STOCK config (f32 KV, FA off), then
    /// teacher-forced replays of the same recorded inputs under:
    /// (a) stock again — the control, which must read exact zero;
    /// (b) f16 KV (Step 0 config); (c) FA decode on f32 KV;
    /// (d) FA decode on f16 KV. Every generated position is
    /// compared: argmax agreement + mean KL both directions +
    /// max |dlogit|. The gate (fixed in advance): a config passes
    /// at >=99.9% argmax agreement AND mean KL(ref||cfg) <= 1e-4.
    /// Prompts are expected to include long-context arms (>=1024);
    /// the position set is whatever the caller built.
    pub fn fa_gate_run(&mut self, prompts: &[Vec<u32>], gen: usize) {
        fn argmax(l: &[f32]) -> u32 {
            let mut bi = 0u32;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in l.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i as u32;
                }
            }
            bi
        }
        fn kl_psq(p: &[f32], q: &[f32]) -> f64 {
            let mxp = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mxq = q.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sp = 0f64;
            let mut sq = 0f64;
            for i in 0..p.len() {
                sp += (p[i] - mxp).exp() as f64;
                sq += (q[i] - mxq).exp() as f64;
            }
            let mut kl = 0f64;
            for i in 0..p.len() {
                let pi = ((p[i] - mxp).exp() as f64 / sp).max(1e-12);
                let qi = ((q[i] - mxq).exp() as f64 / sq).max(1e-12);
                kl += pi * (pi.ln() - qi.ln());
            }
            kl
        }
        let llm = match &mut self.backend {
            Backend::Standard(llm) => llm,
            _ => {
                eprintln!("fagate: standard (GGUF) backend only");
                return;
            }
        };
        // PHASE34: IDX3 gate mode (env UNDERKEEL_FAGATE_IDX3) —
        // record and control under forced-off, candidate under
        // forced-on, all in this process.
        let idx3_gate = std::env::var("UNDERKEEL_FAGATE_IDX3").is_ok_and(|v| v != "0");
        if idx3_gate {
            crate::keel::set_q4k_idx3_override(0);
        }
        // PHASE36: prefill-GEMM gate mode (env UNDERKEEL_FAGATE_GEMM)
        // — same pattern: record and control under forced-off,
        // candidate under forced-on, in this process. The compared
        // rows are decode rows, but each replay's KV state is
        // produced by a prefill under the arm's config, so the
        // candidate's prefill numerics are what is measured.
        let gemm_gate = std::env::var("UNDERKEEL_FAGATE_GEMM").is_ok_and(|v| v != "0");
        if gemm_gate {
            crate::gguf_llm::set_prefill_gemm_override(0);
        }
        // PHASE37: grouped expert GEMM gate mode (env
        // UNDERKEEL_FAGATE_EXPERT) — same pattern again: record
        // and control under forced-off (the Phase 36 default:
        // segment GEMM on, experts indexed), candidate under
        // forced-on, in this process.
        let expert_gate = std::env::var("UNDERKEEL_FAGATE_EXPERT").is_ok_and(|v| v != "0");
        if expert_gate {
            crate::gguf_llm::set_expert_gemm_override(0);
        }
        // PHASE38: FA2-MMA prefill attention gate mode (env
        // UNDERKEEL_FAGATE_ATTN) - same pattern: record and control
        // under forced-off (the Phase 37 default: scalar
        // attn_flash_b), candidate under forced-on, in this process.
        let attn_gate = std::env::var("UNDERKEEL_FAGATE_ATTN").is_ok_and(|v| v != "0");
        if attn_gate {
            crate::gguf_llm::set_attn_fa2_override(0);
        }
        // PHASE39: hybrid expert split gate mode (env
        // UNDERKEEL_FAGATE_P39) - record and control under the
        // fully bit-exact class (FA2 attention off, grouped expert
        // GEMM off, hybrid off); arms then run the promoted
        // defaults (ATTN on, EXPERT on) with the hybrid off
        // (control) and on (candidate) against that reference.
        let p39_gate = std::env::var("UNDERKEEL_FAGATE_P39").is_ok_and(|v| v != "0");
        if p39_gate {
            crate::gguf_llm::set_attn_fa2_override(0);
            crate::gguf_llm::set_expert_gemm_override(0);
            crate::gguf_llm::set_p39_hybrid_override(0);
        }
        // PHASE40: grouped-body early-exit gate mode (env
        // UNDERKEEL_FAGATE_P40) - same pattern as P39: record
        // under the fully bit-exact class; arms then run the
        // promoted defaults (ATTN on, EXPERT on, P39 on) with the
        // early exit off (control) and on (candidate).
        let p41_gate = std::env::var("UNDERKEEL_FAGATE_P41").is_ok_and(|v| v != "0");
        let p40_gate = p41_gate || std::env::var("UNDERKEEL_FAGATE_P40").is_ok_and(|v| v != "0");
        let gtag = if p41_gate { "P41" } else { "P40" };
        if p41_gate {
            crate::gguf_llm::set_p41_tile32_override(0);
        }
        if p40_gate {
            crate::gguf_llm::set_attn_fa2_override(0);
            crate::gguf_llm::set_expert_gemm_override(0);
            crate::gguf_llm::set_p39_hybrid_override(0);
            crate::core::set_p40_exit_override(0);
        }
        // Phase A — record under stock (f32 KV, FA off).
        llm.set_fa_decode(false);
        llm.set_kv_fmt(KvFmt::F32);
        let mut chains: Vec<(Vec<u32>, Vec<u32>, Vec<Vec<f32>>)> = Vec::new();
        for prompt in prompts {
            let cur = *prompt.last().expect("prompt");
            llm.reset();
            llm.prefill(&prompt[..prompt.len() - 1], true);
            let mut inputs: Vec<u32> = Vec::with_capacity(gen + 1);
            let mut rows: Vec<Vec<f32>> = Vec::with_capacity(gen);
            inputs.push(cur);
            for i in 0..gen {
                let l = llm.forward_logits(inputs[i]).to_vec();
                inputs.push(argmax(&l));
                rows.push(l);
            }
            chains.push((prompt.clone(), inputs, rows));
            println!(
                "fagate record: prompt len={} cumulative chains={}",
                prompt.len(),
                chains.len()
            );
        }
        // Phases B.. — replay under each config, compare every row.
        if idx3_gate {
            // PHASE34 IDX3 arms: control (override off — the
            // instrument check, must read exact 0) and candidate
            // (override on), with the full per-stream
            // distribution. Bars (Rene, flash terms): argmax
            // agreement >= 99.9% AND mean KL(ref||cfg) <= 1e-4.
            for (name, ov) in [("control (IDX3 off)", 0i32), ("candidate (IDX3 on)", 1i32)] {
                crate::keel::set_q4k_idx3_override(ov);
                llm.set_fa_decode(false);
                llm.set_kv_fmt(KvFmt::F32);
                let mut tot_pos = 0usize;
                let mut tot_agree = 0usize;
                let mut sum_kl_rc = 0f64;
                let mut sum_kl_cr = 0f64;
                let mut max_kl_rc = 0f64;
                let mut max_dlogit = 0f32;
                for (prompt, inputs, rows) in &chains {
                    llm.reset();
                    llm.prefill(&prompt[..prompt.len() - 1], true);
                    let mut p_agree = 0usize;
                    let mut p_kl_rc = 0f64;
                    let mut p_kl_cr = 0f64;
                    let mut p_max_kl = 0f64;
                    for i in 0..gen {
                        let l = llm.forward_logits(inputs[i]);
                        let sr = &rows[i];
                        if argmax(sr) == argmax(l) {
                            p_agree += 1;
                        }
                        let k_rc = kl_psq(sr, l);
                        let k_cr = kl_psq(l, sr);
                        p_kl_rc += k_rc;
                        p_kl_cr += k_cr;
                        if k_rc > p_max_kl {
                            p_max_kl = k_rc;
                        }
                        for t in 0..sr.len() {
                            let d = (sr[t] - l[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                    }
                    let pn = gen as f64;
                    println!(
                        "fagate IDX3 {name} stream prompt_len={}: positions={gen} agree={p_agree} ({:.4}%) meanKL(ref||cfg)={:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={:.3e}",
                        prompt.len(),
                        100.0 * p_agree as f64 / pn,
                        p_kl_rc / pn,
                        p_kl_cr / pn,
                        p_max_kl,
                    );
                    tot_pos += gen;
                    tot_agree += p_agree;
                    sum_kl_rc += p_kl_rc;
                    sum_kl_cr += p_kl_cr;
                    if p_max_kl > max_kl_rc {
                        max_kl_rc = p_max_kl;
                    }
                }
                let n = tot_pos.max(1) as f64;
                let agree_pct = 100.0 * tot_agree as f64 / n;
                let mean_kl = sum_kl_rc / n;
                let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                    "GATE PASS"
                } else {
                    "GATE FAIL"
                };
                println!(
                    "fagate IDX3 CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={max_kl_rc:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                    sum_kl_cr / n
                );
            }
            crate::keel::set_q4k_idx3_override(-1);
        }
        if gemm_gate {
            // PHASE36 GEMM arms: control (override off — the
            // instrument check, must read exact 0) and candidate
            // (override on), full per-stream distribution, same
            // bars as the IDX3 gate. Then a fresh-chain arm: the
            // candidate generates its OWN greedy chain per prompt
            // (not teacher-forced) and the first divergence from
            // the recorded stock chain is reported — this answers
            // the generation-identity question directly.
            for (name, ov) in [("control (GEMM off)", 0i32), ("candidate (GEMM on)", 1i32)] {
                crate::gguf_llm::set_prefill_gemm_override(ov);
                llm.set_fa_decode(false);
                llm.set_kv_fmt(KvFmt::F32);
                let mut tot_pos = 0usize;
                let mut tot_agree = 0usize;
                let mut sum_kl_rc = 0f64;
                let mut sum_kl_cr = 0f64;
                let mut max_kl_rc = 0f64;
                let mut max_dlogit = 0f32;
                for (prompt, inputs, rows) in &chains {
                    llm.reset();
                    llm.prefill(&prompt[..prompt.len() - 1], true);
                    let mut p_agree = 0usize;
                    let mut p_kl_rc = 0f64;
                    let mut p_kl_cr = 0f64;
                    let mut p_max_kl = 0f64;
                    for i in 0..gen {
                        let l = llm.forward_logits(inputs[i]);
                        let sr = &rows[i];
                        if argmax(sr) == argmax(l) {
                            p_agree += 1;
                        }
                        let k_rc = kl_psq(sr, l);
                        let k_cr = kl_psq(l, sr);
                        p_kl_rc += k_rc;
                        p_kl_cr += k_cr;
                        if k_rc > p_max_kl {
                            p_max_kl = k_rc;
                        }
                        for t in 0..sr.len() {
                            let d = (sr[t] - l[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                    }
                    let pn = gen as f64;
                    println!(
                        "fagate GEMM {name} stream prompt_len={}: positions={gen} agree={p_agree} ({:.4}%) meanKL(ref||cfg)={:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={:.3e}",
                        prompt.len(),
                        100.0 * p_agree as f64 / pn,
                        p_kl_rc / pn,
                        p_kl_cr / pn,
                        p_max_kl,
                    );
                    tot_pos += gen;
                    tot_agree += p_agree;
                    sum_kl_rc += p_kl_rc;
                    sum_kl_cr += p_kl_cr;
                    if p_max_kl > max_kl_rc {
                        max_kl_rc = p_max_kl;
                    }
                }
                let n = tot_pos.max(1) as f64;
                let agree_pct = 100.0 * tot_agree as f64 / n;
                let mean_kl = sum_kl_rc / n;
                let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                    "GATE PASS"
                } else {
                    "GATE FAIL"
                };
                println!(
                    "fagate GEMM CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={max_kl_rc:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                    sum_kl_cr / n
                );
            }
            // Fresh-chain divergence under the candidate.
            crate::gguf_llm::set_prefill_gemm_override(1);
            llm.set_fa_decode(false);
            llm.set_kv_fmt(KvFmt::F32);
            for (prompt, inputs, _rows) in &chains {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut cur = *prompt.last().expect("prompt");
                let mut first_div: Option<usize> = None;
                for i in 0..gen {
                    let l = llm.forward_logits(cur);
                    let next = argmax(l);
                    if next != inputs[i + 1] && first_div.is_none() {
                        first_div = Some(i);
                    }
                    cur = next;
                }
                match first_div {
                    None => println!(
                        "fagate GEMM fresh-chain prompt_len={}: IDENTICAL over {gen} tokens",
                        prompt.len()
                    ),
                    Some(d) => println!(
                        "fagate GEMM fresh-chain prompt_len={}: first divergence at generated position {d} of {gen}",
                        prompt.len()
                    ),
                }
            }
            crate::gguf_llm::set_prefill_gemm_override(-1);
        }
        if expert_gate {
            // PHASE37 EXPERT arms: control (override off — the
            // instrument check, must read exact 0) and candidate
            // (override on), full per-stream distribution, same
            // bars as the IDX3 gate. Then a fresh-chain arm: the
            // candidate generates its OWN greedy chain per prompt
            // (not teacher-forced) and the first divergence from
            // the recorded stock chain is reported — this answers
            // the generation-identity question directly.
            for (name, ov) in [("control (EXPERT off)", 0i32), ("candidate (EXPERT on)", 1i32)] {
                crate::gguf_llm::set_expert_gemm_override(ov);
                llm.set_fa_decode(false);
                llm.set_kv_fmt(KvFmt::F32);
                let mut tot_pos = 0usize;
                let mut tot_agree = 0usize;
                let mut sum_kl_rc = 0f64;
                let mut sum_kl_cr = 0f64;
                let mut max_kl_rc = 0f64;
                let mut max_dlogit = 0f32;
                for (prompt, inputs, rows) in &chains {
                    llm.reset();
                    llm.prefill(&prompt[..prompt.len() - 1], true);
                    let mut p_agree = 0usize;
                    let mut p_kl_rc = 0f64;
                    let mut p_kl_cr = 0f64;
                    let mut p_max_kl = 0f64;
                    for i in 0..gen {
                        let l = llm.forward_logits(inputs[i]);
                        let sr = &rows[i];
                        if argmax(sr) == argmax(l) {
                            p_agree += 1;
                        }
                        let k_rc = kl_psq(sr, l);
                        let k_cr = kl_psq(l, sr);
                        p_kl_rc += k_rc;
                        p_kl_cr += k_cr;
                        if k_rc > p_max_kl {
                            p_max_kl = k_rc;
                        }
                        for t in 0..sr.len() {
                            let d = (sr[t] - l[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                    }
                    let pn = gen as f64;
                    println!(
                        "fagate EXPERT {name} stream prompt_len={}: positions={gen} agree={p_agree} ({:.4}%) meanKL(ref||cfg)={:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={:.3e}",
                        prompt.len(),
                        100.0 * p_agree as f64 / pn,
                        p_kl_rc / pn,
                        p_kl_cr / pn,
                        p_max_kl,
                    );
                    tot_pos += gen;
                    tot_agree += p_agree;
                    sum_kl_rc += p_kl_rc;
                    sum_kl_cr += p_kl_cr;
                    if p_max_kl > max_kl_rc {
                        max_kl_rc = p_max_kl;
                    }
                }
                let n = tot_pos.max(1) as f64;
                let agree_pct = 100.0 * tot_agree as f64 / n;
                let mean_kl = sum_kl_rc / n;
                let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                    "GATE PASS"
                } else {
                    "GATE FAIL"
                };
                println!(
                    "fagate EXPERT CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={max_kl_rc:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                    sum_kl_cr / n
                );
            }
            // Fresh-chain divergence under the candidate.
            crate::gguf_llm::set_expert_gemm_override(1);
            llm.set_fa_decode(false);
            llm.set_kv_fmt(KvFmt::F32);
            for (prompt, inputs, _rows) in &chains {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut cur = *prompt.last().expect("prompt");
                let mut first_div: Option<usize> = None;
                for i in 0..gen {
                    let l = llm.forward_logits(cur);
                    let next = argmax(l);
                    if next != inputs[i + 1] && first_div.is_none() {
                        first_div = Some(i);
                    }
                    cur = next;
                }
                match first_div {
                    None => println!(
                        "fagate EXPERT fresh-chain prompt_len={}: IDENTICAL over {gen} tokens",
                        prompt.len()
                    ),
                    Some(d) => println!(
                        "fagate EXPERT fresh-chain prompt_len={}: first divergence at generated position {d} of {gen}",
                        prompt.len()
                    ),
                }
            }
            crate::gguf_llm::set_expert_gemm_override(-1);
        }
        if attn_gate {
            // PHASE38 ATTN arms: control (override off — the
            // instrument check, must read exact 0) and candidate
            // (override on), full per-stream distribution, same
            // bars as the IDX3 gate. Then a fresh-chain arm: the
            // candidate generates its OWN greedy chain per prompt
            // (not teacher-forced) and the first divergence from
            // the recorded stock chain is reported — this answers
            // the generation-identity question directly.
            for (name, ov) in [("control (ATTN off)", 0i32), ("candidate (ATTN on)", 1i32)] {
                crate::gguf_llm::set_attn_fa2_override(ov);
                llm.set_fa_decode(false);
                llm.set_kv_fmt(KvFmt::F32);
                let mut tot_pos = 0usize;
                let mut tot_agree = 0usize;
                let mut sum_kl_rc = 0f64;
                let mut sum_kl_cr = 0f64;
                let mut max_kl_rc = 0f64;
                let mut max_dlogit = 0f32;
                for (prompt, inputs, rows) in &chains {
                    llm.reset();
                    llm.prefill(&prompt[..prompt.len() - 1], true);
                    let mut p_agree = 0usize;
                    let mut p_kl_rc = 0f64;
                    let mut p_kl_cr = 0f64;
                    let mut p_max_kl = 0f64;
                    for i in 0..gen {
                        let l = llm.forward_logits(inputs[i]);
                        let sr = &rows[i];
                        if argmax(sr) == argmax(l) {
                            p_agree += 1;
                        }
                        let k_rc = kl_psq(sr, l);
                        let k_cr = kl_psq(l, sr);
                        p_kl_rc += k_rc;
                        p_kl_cr += k_cr;
                        if k_rc > p_max_kl {
                            p_max_kl = k_rc;
                        }
                        for t in 0..sr.len() {
                            let d = (sr[t] - l[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                    }
                    let pn = gen as f64;
                    println!(
                        "fagate ATTN {name} stream prompt_len={}: positions={gen} agree={p_agree} ({:.4}%) meanKL(ref||cfg)={:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={:.3e}",
                        prompt.len(),
                        100.0 * p_agree as f64 / pn,
                        p_kl_rc / pn,
                        p_kl_cr / pn,
                        p_max_kl,
                    );
                    tot_pos += gen;
                    tot_agree += p_agree;
                    sum_kl_rc += p_kl_rc;
                    sum_kl_cr += p_kl_cr;
                    if p_max_kl > max_kl_rc {
                        max_kl_rc = p_max_kl;
                    }
                }
                let n = tot_pos.max(1) as f64;
                let agree_pct = 100.0 * tot_agree as f64 / n;
                let mean_kl = sum_kl_rc / n;
                let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                    "GATE PASS"
                } else {
                    "GATE FAIL"
                };
                println!(
                    "fagate ATTN CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={max_kl_rc:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                    sum_kl_cr / n
                );
            }
            // Fresh-chain divergence under the candidate.
            crate::gguf_llm::set_attn_fa2_override(1);
            llm.set_fa_decode(false);
            llm.set_kv_fmt(KvFmt::F32);
            for (prompt, inputs, _rows) in &chains {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut cur = *prompt.last().expect("prompt");
                let mut first_div: Option<usize> = None;
                for i in 0..gen {
                    let l = llm.forward_logits(cur);
                    let next = argmax(l);
                    if next != inputs[i + 1] && first_div.is_none() {
                        first_div = Some(i);
                    }
                    cur = next;
                }
                match first_div {
                    None => println!(
                        "fagate ATTN fresh-chain prompt_len={}: IDENTICAL over {gen} tokens",
                        prompt.len()
                    ),
                    Some(d) => println!(
                        "fagate ATTN fresh-chain prompt_len={}: first divergence at generated position {d} of {gen}",
                        prompt.len()
                    ),
                }
            }
            crate::gguf_llm::set_attn_fa2_override(-1);
        }
        if p39_gate {
            // PHASE39 P39 arms: control (override off — the
            // instrument check, must read exact 0) and candidate
            // (override on), full per-stream distribution, same
            // bars as the IDX3 gate. Then a fresh-chain arm: the
            // candidate generates its OWN greedy chain per prompt
            // (not teacher-forced) and the first divergence from
            // the recorded stock chain is reported — this answers
            // the generation-identity question directly.
            for (name, ov) in [("control (P39 off)", 0i32), ("candidate (P39 on)", 1i32)] {
                crate::gguf_llm::set_attn_fa2_override(1);
                crate::gguf_llm::set_expert_gemm_override(1);
                crate::gguf_llm::set_p39_hybrid_override(ov);
                llm.set_fa_decode(false);
                llm.set_kv_fmt(KvFmt::F32);
                let mut tot_pos = 0usize;
                let mut tot_agree = 0usize;
                let mut sum_kl_rc = 0f64;
                let mut sum_kl_cr = 0f64;
                let mut max_kl_rc = 0f64;
                let mut max_dlogit = 0f32;
                for (prompt, inputs, rows) in &chains {
                    llm.reset();
                    llm.prefill(&prompt[..prompt.len() - 1], true);
                    let mut p_agree = 0usize;
                    let mut p_kl_rc = 0f64;
                    let mut p_kl_cr = 0f64;
                    let mut p_max_kl = 0f64;
                    for i in 0..gen {
                        let l = llm.forward_logits(inputs[i]);
                        let sr = &rows[i];
                        if argmax(sr) == argmax(l) {
                            p_agree += 1;
                        }
                        let k_rc = kl_psq(sr, l);
                        let k_cr = kl_psq(l, sr);
                        p_kl_rc += k_rc;
                        p_kl_cr += k_cr;
                        if k_rc > p_max_kl {
                            p_max_kl = k_rc;
                        }
                        for t in 0..sr.len() {
                            let d = (sr[t] - l[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                    }
                    let pn = gen as f64;
                    println!(
                        "fagate P39 {name} stream prompt_len={}: positions={gen} agree={p_agree} ({:.4}%) meanKL(ref||cfg)={:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={:.3e}",
                        prompt.len(),
                        100.0 * p_agree as f64 / pn,
                        p_kl_rc / pn,
                        p_kl_cr / pn,
                        p_max_kl,
                    );
                    tot_pos += gen;
                    tot_agree += p_agree;
                    sum_kl_rc += p_kl_rc;
                    sum_kl_cr += p_kl_cr;
                    if p_max_kl > max_kl_rc {
                        max_kl_rc = p_max_kl;
                    }
                }
                let n = tot_pos.max(1) as f64;
                let agree_pct = 100.0 * tot_agree as f64 / n;
                let mean_kl = sum_kl_rc / n;
                let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                    "GATE PASS"
                } else {
                    "GATE FAIL"
                };
                println!(
                    "fagate P39 CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={max_kl_rc:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                    sum_kl_cr / n
                );
            }
            // Fresh-chain divergence under the candidate.
            crate::gguf_llm::set_attn_fa2_override(1);
            crate::gguf_llm::set_expert_gemm_override(1);
            crate::gguf_llm::set_p39_hybrid_override(1);
            llm.set_fa_decode(false);
            llm.set_kv_fmt(KvFmt::F32);
            for (prompt, inputs, _rows) in &chains {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut cur = *prompt.last().expect("prompt");
                let mut first_div: Option<usize> = None;
                for i in 0..gen {
                    let l = llm.forward_logits(cur);
                    let next = argmax(l);
                    if next != inputs[i + 1] && first_div.is_none() {
                        first_div = Some(i);
                    }
                    cur = next;
                }
                match first_div {
                    None => println!(
                        "fagate P39 fresh-chain prompt_len={}: IDENTICAL over {gen} tokens",
                        prompt.len()
                    ),
                    Some(d) => println!(
                        "fagate P39 fresh-chain prompt_len={}: first divergence at generated position {d} of {gen}",
                        prompt.len()
                    ),
                }
            }
            crate::gguf_llm::set_attn_fa2_override(-1);
            crate::gguf_llm::set_expert_gemm_override(-1);
            crate::gguf_llm::set_p39_hybrid_override(-1);
        }
        if p40_gate {
            // PHASE40 P40 arms: control (override off — the
            // instrument check, must read exact 0) and candidate
            // (override on), full per-stream distribution, same
            // bars as the IDX3 gate. Then a fresh-chain arm: the
            // candidate generates its OWN greedy chain per prompt
            // (not teacher-forced) and the first divergence from
            // the recorded stock chain is reported — this answers
            // the generation-identity question directly.
            let arms: [(&str, i32); 2] = if p41_gate {
                [("control (P41 off)", 0i32), ("candidate (P41 on)", 1i32)]
            } else {
                [("control (P40 off)", 0i32), ("candidate (P40 on)", 1i32)]
            };
            for (name, ov) in arms {
                crate::gguf_llm::set_attn_fa2_override(1);
                crate::gguf_llm::set_expert_gemm_override(1);
                crate::gguf_llm::set_p39_hybrid_override(1);
                if p41_gate {
                    crate::core::set_p40_exit_override(1);
                    crate::gguf_llm::set_p41_tile32_override(ov);
                } else {
                    crate::core::set_p40_exit_override(ov);
                }
                llm.set_fa_decode(false);
                llm.set_kv_fmt(KvFmt::F32);
                let mut tot_pos = 0usize;
                let mut tot_agree = 0usize;
                let mut sum_kl_rc = 0f64;
                let mut sum_kl_cr = 0f64;
                let mut max_kl_rc = 0f64;
                let mut max_dlogit = 0f32;
                for (prompt, inputs, rows) in &chains {
                    llm.reset();
                    llm.prefill(&prompt[..prompt.len() - 1], true);
                    let mut p_agree = 0usize;
                    let mut p_kl_rc = 0f64;
                    let mut p_kl_cr = 0f64;
                    let mut p_max_kl = 0f64;
                    for i in 0..gen {
                        let l = llm.forward_logits(inputs[i]);
                        let sr = &rows[i];
                        if argmax(sr) == argmax(l) {
                            p_agree += 1;
                        }
                        let k_rc = kl_psq(sr, l);
                        let k_cr = kl_psq(l, sr);
                        p_kl_rc += k_rc;
                        p_kl_cr += k_cr;
                        if k_rc > p_max_kl {
                            p_max_kl = k_rc;
                        }
                        for t in 0..sr.len() {
                            let d = (sr[t] - l[t]).abs();
                            if d > max_dlogit {
                                max_dlogit = d;
                            }
                        }
                    }
                    let pn = gen as f64;
                    println!(
                        "fagate {gtag} {name} stream prompt_len={}: positions={gen} agree={p_agree} ({:.4}%) meanKL(ref||cfg)={:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={:.3e}",
                        prompt.len(),
                        100.0 * p_agree as f64 / pn,
                        p_kl_rc / pn,
                        p_kl_cr / pn,
                        p_max_kl,
                    );
                    tot_pos += gen;
                    tot_agree += p_agree;
                    sum_kl_rc += p_kl_rc;
                    sum_kl_cr += p_kl_cr;
                    if p_max_kl > max_kl_rc {
                        max_kl_rc = p_max_kl;
                    }
                }
                let n = tot_pos.max(1) as f64;
                let agree_pct = 100.0 * tot_agree as f64 / n;
                let mean_kl = sum_kl_rc / n;
                let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                    "GATE PASS"
                } else {
                    "GATE FAIL"
                };
                println!(
                    "fagate {gtag} CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} maxKL(ref||cfg)={max_kl_rc:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                    sum_kl_cr / n
                );
            }
            // Fresh-chain divergence under the candidate.
            crate::gguf_llm::set_attn_fa2_override(1);
            crate::gguf_llm::set_expert_gemm_override(1);
            crate::gguf_llm::set_p39_hybrid_override(1);
            crate::core::set_p40_exit_override(1);
            if p41_gate {
                crate::gguf_llm::set_p41_tile32_override(1);
            }
            llm.set_fa_decode(false);
            llm.set_kv_fmt(KvFmt::F32);
            for (prompt, inputs, _rows) in &chains {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                let mut cur = *prompt.last().expect("prompt");
                let mut first_div: Option<usize> = None;
                for i in 0..gen {
                    let l = llm.forward_logits(cur);
                    let next = argmax(l);
                    if next != inputs[i + 1] && first_div.is_none() {
                        first_div = Some(i);
                    }
                    cur = next;
                }
                match first_div {
                    None => println!(
                        "fagate {gtag} fresh-chain prompt_len={}: IDENTICAL over {gen} tokens",
                        prompt.len()
                    ),
                    Some(d) => println!(
                        "fagate {gtag} fresh-chain prompt_len={}: first divergence at generated position {d} of {gen}",
                        prompt.len()
                    ),
                }
            }
            crate::gguf_llm::set_attn_fa2_override(-1);
            crate::gguf_llm::set_expert_gemm_override(-1);
            crate::gguf_llm::set_p39_hybrid_override(-1);
            crate::core::set_p40_exit_override(-1);
            crate::gguf_llm::set_p41_tile32_override(-1);
        }
        let configs: [(&str, KvFmt, bool); 5] = [
            ("control (f32, FA off)", KvFmt::F32, false),
            ("f16 KV (Step 0)", KvFmt::F16, false),
            ("FA decode (f32 KV)", KvFmt::F32, true),
            ("FA decode (f16 KV)", KvFmt::F16, true),
            ("FA decode (q8_0 KV)", KvFmt::Q8_0, true),
        ];
        for (name, kv, fa) in configs {
            if idx3_gate || gemm_gate || expert_gate || attn_gate || p40_gate {
                break;
            }
            llm.set_fa_decode(fa);
            if kv == KvFmt::Q8_0 && llm.fa_version() < 4 {
                continue;
            }
            llm.set_kv_fmt(kv);
            let mut tot_pos = 0usize;
            let mut tot_agree = 0usize;
            let mut sum_kl_rc = 0f64;
            let mut sum_kl_cr = 0f64;
            let mut max_dlogit = 0f32;
            for (prompt, inputs, rows) in &chains {
                llm.reset();
                llm.prefill(&prompt[..prompt.len() - 1], true);
                for i in 0..gen {
                    let l = llm.forward_logits(inputs[i]);
                    let sr = &rows[i];
                    if argmax(sr) == argmax(l) {
                        tot_agree += 1;
                    }
                    sum_kl_rc += kl_psq(sr, l);
                    sum_kl_cr += kl_psq(l, sr);
                    for t in 0..sr.len() {
                        let d = (sr[t] - l[t]).abs();
                        if d > max_dlogit {
                            max_dlogit = d;
                        }
                    }
                    tot_pos += 1;
                }
            }
            let n = tot_pos.max(1) as f64;
            let agree_pct = 100.0 * tot_agree as f64 / n;
            let mean_kl = sum_kl_rc / n;
            let verdict = if agree_pct >= 99.9 && mean_kl <= 1e-4 {
                "GATE PASS"
            } else {
                "GATE FAIL"
            };
            println!(
                "fagate CONFIG {name}: positions={tot_pos} agree={tot_agree} ({agree_pct:.4}%) meanKL(ref||cfg)={mean_kl:.3e} meanKL(cfg||ref)={:.3e} max|dlogit|={max_dlogit:.6} -> {verdict}",
                sum_kl_cr / n
            );
        }
        // Restore stock config for whatever runs next in-process.
        llm.set_fa_decode(false);
        llm.set_kv_fmt(KvFmt::F32);
    }

    pub fn bench_n1(&mut self, prompt_ids: &[u32], gen: usize, ngram_k: Option<usize>) -> (f64, f64, usize) {
        self.reset();
        match &mut self.backend {
            Backend::Standard(llm) => {
                let prev = llm.prefix_cache;
                llm.prefix_cache = false;
                let st = if let Some(nk) = ngram_k {
                    llm.generate_spec_ngram(prompt_ids, gen, nk, true)
                } else {
                    llm.generate_n1(prompt_ids, gen, true)
                };
                llm.prefix_cache = prev;
                // PHASE17 (timing-only): wrongness probe for the dense
                // ablation harness — env-gated token dump on the bench path.
                if std::env::var("UNDERKEEL_BENCH_TOKENS").is_ok() {
                    let n = st.tokens.len().min(32);
                    eprintln!("[bench-tokens] {:?}", &st.tokens[..n]);
                }
                (st.prefill_s, st.decode_s, st.tokens.len())
            }
            Backend::Cpu { .. } | Backend::Gemma4 { .. } | Backend::Qwen4 { .. } => {
                let opts = GenerateOptions {
                    max_tokens: gen,
                    sampling: SamplingParams::greedy(),
                    ngram_k,
                    ..Default::default()
                };
                let rep = self.generate_ids_stream(prompt_ids, &opts, |_| true);
                (rep.prefill_s, rep.decode_s, rep.generated_tokens)
            }
        }
    }
}
