//! Generalized GGUF Transformer runtime on top of `core::Runtime` + Keel Metal kernels.
//!
//! Architecture-agnostic driver covering mainstream GGUF model families:
//! - `qwen3` (QK-norm, NeoX RoPE, SwiGLU, GQA, tied/untied lm_head)
//! - `qwen2` (optional QKV biases, NeoX RoPE, SwiGLU, GQA)
//! - `llama` (Llama-2 / Llama-3 / Llama-3.2 with optional `rope_freqs.weight`, interleaved RoPE, SwiGLU)
//! - `mistral` / `deepseek` / `starcoder2` / standard pre-norm SwiGLU GGUFs
//!
//! Supports mixed-quantization GGUFs (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F32`) directly
//! inside a `StorageModePrivate` Metal weight arena with:
//! - Keel statically specialized `n=1` and batched `verify(k)` kernels
//! - One-dispatch `StdPrep` (optional QK-norm + RoPE + KV append) & `ResNorm` (residual + next RMSNorm)
//! - Zero-bubble async GPU decode (`encode_tokens_greedy_async`)
//! - Batched prefill (`k <= 8`)
//! - Lossless zero-RAM N-gram speculation (`generate_spec_ngram`)
//! - Lossless draft-model speculative decoding (`generate_spec_draft`, target + draft)

use crate::core::{align256, Act, Fmt, Graph, KvFmt, KvState, Op, Prologue, Runtime, TensorRef};
use crate::gguf::{parse_typed, parse_vocab, TensorInfo, TypedHeader};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::Path;

const MAX_BATCH: usize = 512;
const MAX_SPEC_BATCH: usize = 8;

/// Read-only mmap wrapper (zero extra dependencies; Unix mmap + Windows MapViewOfFile).
struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: *mut std::ffi::c_void,
    _file: File,
}

#[cfg(windows)]
mod win_mmap {
    use std::ffi::c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(
            hFile: *mut c_void,
            lpAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        pub fn CloseHandle(hObject: *mut c_void) -> i32;
    }
}

impl MmapFile {
    fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "empty file"));
        }
        #[cfg(unix)]
        {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self { ptr: ptr as *const u8, len, _file: file })
        }
        #[cfg(windows)]
        unsafe {
            let mapping = win_mmap::CreateFileMappingW(
                file.as_raw_handle() as *mut std::ffi::c_void,
                std::ptr::null(),
                win_mmap::PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let ptr = win_mmap::MapViewOfFile(mapping, win_mmap::FILE_MAP_READ, 0, 0, len);
            if ptr.is_null() {
                win_mmap::CloseHandle(mapping);
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self { ptr: ptr as *const u8, len, mapping, _file: file })
        }
    }
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
        #[cfg(windows)]
        unsafe {
            win_mmap::UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            win_mmap::CloseHandle(self.mapping);
        }
    }
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub arch: String,
    pub layers: usize,
    pub hidden: usize,
    pub ff: usize,
    pub heads: usize,
    pub kvh: usize,
    pub hd: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f64,
    pub rope_base_local: f64,
    pub rope_scale_global: f64,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub embed_scale: f32,
    pub attn_scale: f32,
    pub final_logit_softcap: f32,
    pub sliding_window: usize,
    pub is_geglu: bool,
    pub tied_embd: bool,
    pub has_qk_norm: bool,
    pub has_qkv_bias: bool,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub weight_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct GenStats {
    pub tokens: Vec<u32>,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub n1_steps: usize,
    pub tree_rescues: usize,
}

/// Find the most recent N-gram match (`ng` in `min(4, hlen-1)..=min_ng`) ending at the tail of `history`,
/// returning up to `want` continuation tokens (cyclically extended if needed).
fn lookup_ngram(history: &[u32], want: usize, min_ng: usize) -> Vec<u32> {
    let hlen = history.len();
    if hlen <= min_ng || want == 0 {
        return Vec::new();
    }
    let max_ng = 4usize.min(hlen - 1);
    for ng in (min_ng..=max_ng).rev() {
        let pat = &history[hlen - ng..hlen];
        for start in (0..=(hlen - ng - 1)).rev() {
            if &history[start..start + ng] == pat {
                let avail = hlen - (start + ng);
                let mut draft = Vec::with_capacity(want);
                for j in 0..want {
                    draft.push(history[start + ng + (j % avail)]);
                }
                return draft;
            }
        }
    }
    Vec::new()
}

fn gguf_fmt(dtype: u32) -> Option<Fmt> {
    match dtype {
        0 => Some(Fmt::F32),
        1 => Some(Fmt::F16),
        2 => Some(Fmt::Q4_0),
        8 => Some(Fmt::Q8_0),
        12 => Some(Fmt::Q4_K),
        13 => Some(Fmt::Q5_K),
        14 => Some(Fmt::Q6_K),
        30 => Some(Fmt::BF16),
        _ => None,
    }
}

fn tensor_byte_len(t: &TensorInfo) -> usize {
    let nelem: usize = t.dims.iter().map(|&d| d as usize).product();
    match t.dtype {
        0 => nelem * 4,                // F32
        1 | 30 => nelem * 2,           // F16 / BF16
        2 => (nelem / 32) * 18,        // Q4_0
        8 => (nelem / 32) * 34,        // Q8_0
        12 => (nelem / 256) * 144,     // Q4_K
        13 => (nelem / 256) * 176,     // Q5_K
        14 => (nelem / 256) * 210,     // Q6_K
        other => panic!("unsupported GGUF dtype {other} for tensor {}", t.name),
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn read_tensor_f32(bytes: &[u8], data_start: u64, t: &TensorInfo) -> Vec<f32> {
    let off = (data_start + t.offset) as usize;
    let nelem: usize = t.dims.iter().map(|&d| d as usize).product();
    match t.dtype {
        0 => {
            let mut out = vec![0f32; nelem];
            let src = &bytes[off..off + nelem * 4];
            for (i, ch) in src.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            out
        }
        1 => {
            let mut out = vec![0f32; nelem];
            let src = &bytes[off..off + nelem * 2];
            for (i, ch) in src.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            out
        }
        30 => {
            let mut out = vec![0f32; nelem];
            let src = &bytes[off..off + nelem * 2];
            for (i, ch) in src.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            out
        }
        dt => panic!("expected F32/F16/BF16 for {}, got dtype {dt}", t.name),
    }
}

fn f32_as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn is_neox_arch(arch: &str) -> bool {
    matches!(
        arch,
        "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "gemma" | "gemma2" | "gemma3" | "gemma4"
            | "phi3" | "starcoder2" | "stablelm" | "gptneox"
    )
}

fn parse_config(hdr: &TypedHeader) -> LlmConfig {
    let arch = hdr
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .expect("missing general.architecture")
        .to_string();
    let u = |suffix: &str| -> Option<usize> {
        hdr.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_u64()).map(|x| x as usize)
    };
    let f = |suffix: &str| -> Option<f64> {
        hdr.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_f64())
    };
    let layers = u("block_count").expect("missing block_count");
    let hidden = u("embedding_length").expect("missing embedding_length");
    let ff = u("feed_forward_length").expect("missing feed_forward_length");
    let heads = u("attention.head_count").expect("missing attention.head_count");
    let kvh = u("attention.head_count_kv").unwrap_or(heads);
    let hd = u("attention.key_length").unwrap_or(hidden / heads);
    let eps = f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
    let is_gemma = matches!(arch.as_str(), "gemma" | "gemma2" | "gemma3");
    let rope_base = f("rope.freq_base").unwrap_or(if arch == "gemma3" { 1_000_000.0 } else { 10000.0 });
    let rope_base_local = f("rope.freq_base_local").unwrap_or(10000.0);
    let rope_scaling_type = hdr
        .get(&format!("{arch}.rope.scaling.type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let rope_scale_global = if rope_scaling_type == "linear" {
        f("rope.scaling.factor").unwrap_or(1.0).max(1.0)
    } else {
        1.0
    };
    let rope_dim = u("rope.dimension_count").unwrap_or(hd);
    let embed_scale = if is_gemma { (hidden as f32).sqrt() } else { 1.0 };
    let attn_scale = if arch == "gemma2" || arch == "gemma3" {
        if let Some(q_pre) = f("attention.query_pre_attn_scalar") {
            1.0f32 / (q_pre as f32).sqrt()
        } else {
            1.0f32 / (hd as f32).sqrt()
        }
    } else {
        1.0f32 / (hd as f32).sqrt()
    };
    let final_logit_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
    let sliding_window = u("attention.sliding_window").unwrap_or(0);
    let emb = hdr.tensor("token_embd.weight").expect("missing token_embd.weight");
    let vocab = emb.dims[1] as usize;
    let tied_embd = hdr.tensor("output.weight").is_none();
    let has_qk_norm = hdr.tensor("blk.0.attn_q_norm.weight").is_some();
    let has_qkv_bias = hdr.tensor("blk.0.attn_q.bias").is_some()
        || hdr.tensor("blk.0.attn_qkv.bias").is_some();
    let bos_id = hdr.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|x| x as u32);
    let eos_id = hdr.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|x| x as u32);
    LlmConfig {
        rope_neox: is_neox_arch(&arch),
        arch,
        layers,
        hidden,
        ff,
        heads,
        kvh,
        hd,
        vocab,
        eps,
        rope_base,
        rope_base_local,
        rope_scale_global,
        rope_dim,
        embed_scale,
        attn_scale,
        final_logit_softcap,
        sliding_window,
        is_geglu: is_gemma,
        tied_embd,
        has_qk_norm,
        has_qkv_bias,
        bos_id,
        eos_id,
        weight_bytes: 0,
    }
}

pub struct GgufLlm {
    pub cfg: LlmConfig,
    pub vocab_strs: Vec<String>,
    rt: Runtime,
    graph: Graph,
    kv: KvState,
    fr_ref: TensorRef,
    pub pos: usize,
    pub cached_tokens: Vec<u32>,
    pub prefix_cache: bool,
    pub last_prefix_hits: usize,
    pub n_keep: usize,
    pub kv_shifts: usize,
}

impl GgufLlm {
    /// Load any standard GGUF Transformer (`qwen3`, `qwen2`, `llama`, `mistral`, ...)
    /// directly into a `StorageModePrivate` Metal weight arena and build its fused `core::Graph`.
    pub fn load<P: AsRef<Path>>(path: P, max_ctx: usize) -> Self {
        Self::load_with_kv(path, max_ctx, KvFmt::from_env())
    }

    pub fn load_with_kv<P: AsRef<Path>>(path: P, max_ctx: usize, kv_fmt: KvFmt) -> Self {
        let mut f = File::open(path.as_ref()).expect("open gguf");
        let hdr = parse_typed(&mut f).expect("parse gguf header");
        let vocab_strs = parse_vocab(&mut f).unwrap_or_default();
        drop(f);

        let mut cfg = parse_config(&hdr);
        let mmap = MmapFile::open(path.as_ref()).expect("mmap gguf");
        let bytes = mmap.as_bytes();

        // Compute exact arena size (aligned to 256B per tensor).
        let mut weight_bytes: u64 = 0;
        let add_t = |wb: &mut u64, name: &str| {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            let sz = if t.dims.len() == 1 && (t.dtype == 1 || t.dtype == 30) {
                // 1D norms/biases stored as F16/BF16 expand to F32; 2D F16/BF16 weights stay 2B/elem!
                t.dims.iter().map(|&d| d as usize).product::<usize>() * 4
            } else {
                tensor_byte_len(t)
            };
            *wb = align256(*wb) + sz as u64;
        };
        add_t(&mut weight_bytes, "token_embd.weight");
        if !cfg.tied_embd {
            add_t(&mut weight_bytes, "output.weight");
        }
        add_t(&mut weight_bytes, "output_norm.weight");
        // Precomputed RoPE inv-frequency tables [hd/2] f32 (global + optional local for Gemma-3).
        weight_bytes = align256(weight_bytes) + ((cfg.hd / 2) * 4) as u64;
        if cfg.arch == "gemma3" {
            weight_bytes = align256(weight_bytes) + ((cfg.hd / 2) * 4) as u64;
        }
        for l in 0..cfg.layers {
            add_t(&mut weight_bytes, &format!("blk.{l}.attn_norm.weight"));
            if hdr.tensor(&format!("blk.{l}.attn_qkv.weight")).is_some() {
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_qkv.weight"));
                if hdr.tensor(&format!("blk.{l}.attn_qkv.bias")).is_some() {
                    add_t(&mut weight_bytes, &format!("blk.{l}.attn_qkv.bias"));
                }
            } else {
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_q.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_k.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_v.weight"));
                for sfx in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    let nm = format!("blk.{l}.{sfx}");
                    if hdr.tensor(&nm).is_some() {
                        add_t(&mut weight_bytes, &nm);
                    }
                }
            }
            add_t(&mut weight_bytes, &format!("blk.{l}.attn_output.weight"));
            for sfx in [
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
            ] {
                let nm = format!("blk.{l}.{sfx}");
                if hdr.tensor(&nm).is_some() {
                    add_t(&mut weight_bytes, &nm);
                }
            }
            add_t(&mut weight_bytes, &format!("blk.{l}.ffn_norm.weight"));
            if hdr.tensor(&format!("blk.{l}.ffn_gate.weight")).is_some() {
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_gate.weight"));
            }
            add_t(&mut weight_bytes, &format!("blk.{l}.ffn_up.weight"));
            add_t(&mut weight_bytes, &format!("blk.{l}.ffn_down.weight"));
        }
        weight_bytes = align256(weight_bytes) + 4096;
        cfg.weight_bytes = weight_bytes;

        let q_dim = cfg.heads * cfg.hd;
        let kv_dim = cfg.kvh * cfg.hd;
        let slot_sz = |elems: usize| -> u64 { align256((MAX_BATCH * elems * 4) as u64) };
        let logits_sz = align256((MAX_SPEC_BATCH * cfg.vocab * 4) as u64);
        let act_bytes = slot_sz(cfg.hidden) * 3
            + slot_sz(q_dim + 2 * kv_dim)
            + slot_sz(kv_dim) * 2
            + slot_sz(q_dim)
            + slot_sz(2 * cfg.ff)
            + slot_sz(cfg.ff)
            + logits_sz
            + 4096;

        let mut rt = Runtime::new().expect("Metal CORE runtime init failed");
        rt.begin_model(weight_bytes, act_bytes);

        let stacked_on = std::env::var("LLM_STACKED")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(true);

        let stage_mat = |rt: &mut Runtime, name: &str| -> TensorRef {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            let fmt = gguf_fmt(t.dtype)
                .unwrap_or_else(|| panic!("unsupported matrix dtype {} for {name}", t.dtype));
            let off = (hdr.data_start + t.offset) as usize;
            let len = tensor_byte_len(t);
            let cols = t.dims[0];
            let rows = t.dims[1];
            rt.stage(&bytes[off..off + len], fmt, rows, cols)
        };
        let stage_mat_stack = |rt: &mut Runtime, names: &[String]| -> TensorRef {
            let first = hdr.tensor(&names[0]).unwrap_or_else(|| panic!("missing tensor {}", names[0]));
            let fmt = gguf_fmt(first.dtype)
                .unwrap_or_else(|| panic!("unsupported matrix dtype {} for {}", first.dtype, names[0]));
            let cols = first.dims[0];
            let mut total_rows = 0u64;
            let mut total_len = 0usize;
            for nm in names {
                let t = hdr.tensor(nm).unwrap_or_else(|| panic!("missing tensor {nm}"));
                assert_eq!(t.dtype, first.dtype, "stack dtype mismatch on {nm}");
                assert_eq!(t.dims[0], cols, "stack cols mismatch on {nm}");
                total_rows += t.dims[1];
                total_len += tensor_byte_len(t);
            }
            let mut cat = Vec::with_capacity(total_len);
            for nm in names {
                let t = hdr.tensor(nm).unwrap();
                let off = (hdr.data_start + t.offset) as usize;
                let len = tensor_byte_len(t);
                cat.extend_from_slice(&bytes[off..off + len]);
            }
            rt.stage(&cat, fmt, total_rows, cols)
        };
        let stage_vec = |rt: &mut Runtime, name: &str| -> TensorRef {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            let v = read_tensor_f32(bytes, hdr.data_start, t);
            rt.stage(f32_as_bytes(&v), Fmt::F32, 1, v.len() as u64)
        };
        let stage_vec_stack = |rt: &mut Runtime, names: &[String]| -> TensorRef {
            let mut cat = Vec::new();
            for nm in names {
                let t = hdr.tensor(nm).unwrap_or_else(|| panic!("missing tensor {nm}"));
                cat.extend_from_slice(&read_tensor_f32(bytes, hdr.data_start, t));
            }
            rt.stage(f32_as_bytes(&cat), Fmt::F32, 1, cat.len() as u64)
        };

        // Precompute RoPE inverse frequency table [hd/2] (incorporating optional rope_freqs / Phi-3 short factors
        // and partial RoPE dimension count: dims >= rope_dim stay unrotated via freq = 0.0!).
        let rope_factors: Option<Vec<f32>> = hdr
            .tensor("rope_freqs.weight")
            .or_else(|| hdr.tensor("rope_factors_short.weight"))
            .map(|t| read_tensor_f32(bytes, hdr.data_start, t));
        let hf = cfg.hd / 2;
        let rope_hf = (cfg.rope_dim / 2).min(hf);
        let build_rope_table = |base_freq: f64, linear_scale: f64, factors: Option<&[f32]>| -> Vec<f32> {
            let mut v = vec![0f32; hf];
            for i in 0..rope_hf {
                let base = base_freq.powf(-2.0 * (i as f64) / (cfg.rope_dim as f64));
                let fac = factors.and_then(|f| f.get(i).copied()).unwrap_or(1.0) as f64 * linear_scale;
                v[i] = (base / fac) as f32;
            }
            v
        };
        let fr_vec = build_rope_table(cfg.rope_base, cfg.rope_scale_global, rope_factors.as_deref());
        let fr_ref = rt.stage(f32_as_bytes(&fr_vec), Fmt::F32, 1, hf as u64);
        let fr_local_ref = if cfg.arch == "gemma3" {
            let v_loc = build_rope_table(cfg.rope_base_local, 1.0, None);
            Some(rt.stage(f32_as_bytes(&v_loc), Fmt::F32, 1, hf as u64))
        } else {
            None
        };

        let wemb = stage_mat(&mut rt, "token_embd.weight");
        let wlm = if cfg.tied_embd {
            wemb
        } else {
            stage_mat(&mut rt, "output.weight")
        };
        let w_out_norm = stage_vec(&mut rt, "output_norm.weight");

        // Pre-stage all attn_norm weights so ResNorm at layer l can fuse layer l+1's attn_norm.
        let mut attn_norms = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            attn_norms.push(stage_vec(&mut rt, &format!("blk.{l}.attn_norm.weight")));
        }

        // Allocate activation slots sized for MAX_BATCH = 32 (logits sized for MAX_SPEC_BATCH = 8).
        let bx: Act = rt.act_alloc((MAX_BATCH * cfg.hidden * 4) as u64);
        let bh: Act = rt.act_alloc((MAX_BATCH * cfg.hidden * 4) as u64);
        let bo: Act = rt.act_alloc((MAX_BATCH * cfg.hidden * 4) as u64);
        let bqkv: Act = rt.act_alloc((MAX_BATCH * (q_dim + 2 * kv_dim) * 4) as u64);
        let bk_sep: Act = rt.act_alloc((MAX_BATCH * kv_dim * 4) as u64);
        let bv_sep: Act = rt.act_alloc((MAX_BATCH * kv_dim * 4) as u64);
        let ba: Act = rt.act_alloc((MAX_BATCH * q_dim * 4) as u64);
        let bgu: Act = rt.act_alloc((MAX_BATCH * 2 * cfg.ff * 4) as u64);
        let bm: Act = rt.act_alloc((MAX_BATCH * cfg.ff * 4) as u64);
        let blogits: Act = rt.act_alloc((MAX_SPEC_BATCH * cfg.vocab * 4) as u64);

        let mut ops = Vec::with_capacity(cfg.layers * 14 + 4);
        ops.push(Op::RmsNorm {
            x: bx,
            y: bh,
            w: Some(attn_norms[0]),
            rows: 1,
            n: cfg.hidden,
            eps: cfg.eps,
        });

        let attn_scale = cfg.attn_scale;
        for l in 0..cfg.layers {
            let nm_qkv = format!("blk.{l}.attn_qkv.weight");
            let (bq_l, bk_l, bv_l) = if hdr.tensor(&nm_qkv).is_some() {
                // Fused QKV weight (Phi-3 / Phi-3.5 / Phi-4 / Phi-4-mini)
                let wqkv = stage_mat(&mut rt, &nm_qkv);
                ops.push(Op::Matvec { w: wqkv, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim + 2 * kv_dim, pro: Prologue::None, cap: 0.0 });
                let nm_qkv_b = format!("blk.{l}.attn_qkv.bias");
                if hdr.tensor(&nm_qkv_b).is_some() {
                    let bqkv_b = stage_vec(&mut rt, &nm_qkv_b);
                    ops.push(Op::AddBias { v: bqkv, b: bqkv_b, n: q_dim + 2 * kv_dim });
                }
                (bqkv, bqkv + (q_dim * 4) as u64, bqkv + ((q_dim + kv_dim) * 4) as u64)
            } else {
                let nm_q = format!("blk.{l}.attn_q.weight");
                let nm_k = format!("blk.{l}.attn_k.weight");
                let nm_v = format!("blk.{l}.attn_v.weight");
                let dt_q = hdr.tensor(&nm_q).unwrap().dtype;
                let dt_k = hdr.tensor(&nm_k).unwrap().dtype;
                let dt_v = hdr.tensor(&nm_v).unwrap().dtype;
                let has_q_b = hdr.tensor(&format!("blk.{l}.attn_q.bias")).is_some();
                let has_k_b = hdr.tensor(&format!("blk.{l}.attn_k.bias")).is_some();
                let has_v_b = hdr.tensor(&format!("blk.{l}.attn_v.bias")).is_some();

                if stacked_on && dt_q == dt_k && dt_k == dt_v && (has_q_b == has_k_b && has_k_b == has_v_b) {
                    // Full 3-way Q|K|V stacking into 1 matvec!
                    let wqkv = stage_mat_stack(&mut rt, &[nm_q, nm_k, nm_v]);
                    ops.push(Op::Matvec { w: wqkv, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim + 2 * kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_q_b {
                        let bqkv_b = stage_vec_stack(&mut rt, &[
                            format!("blk.{l}.attn_q.bias"),
                            format!("blk.{l}.attn_k.bias"),
                            format!("blk.{l}.attn_v.bias"),
                        ]);
                        ops.push(Op::AddBias { v: bqkv, b: bqkv_b, n: q_dim + 2 * kv_dim });
                    }
                    (bqkv, bqkv + (q_dim * 4) as u64, bqkv + ((q_dim + kv_dim) * 4) as u64)
                } else if stacked_on && dt_q == dt_k && (has_q_b == has_k_b) {
                    // 2-way Q|K stacking + separate V (covers all Q4_K_M models where Q,K=Q4_K and V=Q6_K!)
                    let wqk = stage_mat_stack(&mut rt, &[nm_q, nm_k]);
                    ops.push(Op::Matvec { w: wqk, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim + kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_q_b {
                        let bqk_b = stage_vec_stack(&mut rt, &[
                            format!("blk.{l}.attn_q.bias"),
                            format!("blk.{l}.attn_k.bias"),
                        ]);
                        ops.push(Op::AddBias { v: bqkv, b: bqk_b, n: q_dim + kv_dim });
                    }
                    let wv = stage_mat(&mut rt, &nm_v);
                    ops.push(Op::Matvec { w: wv, x: bh, y: bv_sep, inn: cfg.hidden, out: kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_v_b {
                        let bv_b = stage_vec(&mut rt, &format!("blk.{l}.attn_v.bias"));
                        ops.push(Op::AddBias { v: bv_sep, b: bv_b, n: kv_dim });
                    }
                    (bqkv, bqkv + (q_dim * 4) as u64, bv_sep)
                } else {
                    let wq = stage_mat(&mut rt, &nm_q);
                    let wk = stage_mat(&mut rt, &nm_k);
                    let wv = stage_mat(&mut rt, &nm_v);
                    ops.push(Op::Matvec { w: wq, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim, pro: Prologue::None, cap: 0.0 });
                    if has_q_b {
                        let b = stage_vec(&mut rt, &format!("blk.{l}.attn_q.bias"));
                        ops.push(Op::AddBias { v: bqkv, b, n: q_dim });
                    }
                    ops.push(Op::Matvec { w: wk, x: bh, y: bk_sep, inn: cfg.hidden, out: kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_k_b {
                        let b = stage_vec(&mut rt, &format!("blk.{l}.attn_k.bias"));
                        ops.push(Op::AddBias { v: bk_sep, b, n: kv_dim });
                    }
                    ops.push(Op::Matvec { w: wv, x: bh, y: bv_sep, inn: cfg.hidden, out: kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_v_b {
                        let b = stage_vec(&mut rt, &format!("blk.{l}.attn_v.bias"));
                        ops.push(Op::AddBias { v: bv_sep, b, n: kv_dim });
                    }
                    (bqkv, bk_sep, bv_sep)
                }
            };

            let wo = stage_mat(&mut rt, &format!("blk.{l}.attn_output.weight"));
            let nq = hdr
                .tensor(&format!("blk.{l}.attn_q_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.attn_q_norm.weight")));
            let nk = hdr
                .tensor(&format!("blk.{l}.attn_k_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.attn_k_norm.weight")));
            let w_post_attn = hdr
                .tensor(&format!("blk.{l}.post_attention_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.post_attention_norm.weight")));
            let w_post_ffn = hdr
                .tensor(&format!("blk.{l}.post_ffw_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.post_ffw_norm.weight")));
            let w_ffn_norm = stage_vec(&mut rt, &format!("blk.{l}.ffn_norm.weight"));
            let nm_gate = format!("blk.{l}.ffn_gate.weight");
            let nm_up = format!("blk.{l}.ffn_up.weight");
            let fused_gate_up = hdr.tensor(&nm_gate).is_none();
            let wdown = stage_mat(&mut rt, &format!("blk.{l}.ffn_down.weight"));

            let is_local_layer = match cfg.arch.as_str() {
                "gemma3" => (l + 1) % 6 != 0,
                "gemma2" => l % 2 == 0,
                _ => cfg.sliding_window > 0,
            };
            let layer_win = if is_local_layer && cfg.sliding_window > 0 && cfg.sliding_window < max_ctx {
                cfg.sliding_window
            } else {
                0
            };
            let layer_fr = if is_local_layer {
                fr_local_ref.unwrap_or(fr_ref)
            } else {
                fr_ref
            };

            ops.push(Op::StdPrep {
                q: bq_l,
                k: bk_l,
                v: bv_l,
                layer: l,
                nq,
                nk,
                fr: layer_fr,
                heads: cfg.heads,
                kvh: cfg.kvh,
                hd: cfg.hd,
                rope_dim: cfg.rope_dim,
                rope_neox: cfg.rope_neox,
                eps: cfg.eps,
            });
            ops.push(Op::Attn {
                q: bq_l,
                k: bk_l,
                v: bv_l,
                layer: l,
                out: ba,
                heads: cfg.heads,
                hd: cfg.hd,
                kvh: cfg.kvh,
                win: layer_win,
                scale: attn_scale,
                prep: None,
            });
            ops.push(Op::Matvec { w: wo, x: ba, y: bo, inn: q_dim, out: cfg.hidden, pro: Prologue::None, cap: 0.0 });
            if let Some(wpa) = w_post_attn {
                // Gemma-2 / Gemma-3 post-attention RMSNorm + residual + FFN RMSNorm
                ops.push(Op::Chain { ba: bo, bx, bh, wpa, wff: w_ffn_norm, n: cfg.hidden, eps: cfg.eps });
            } else {
                ops.push(Op::ResNorm { bf: bo, bx, bh, wnext: w_ffn_norm, n: cfg.hidden, eps: cfg.eps });
            }
            if fused_gate_up {
                // Fused [gate | up] in `ffn_up.weight` (Phi-3 / Phi-4)
                let wgu = stage_mat(&mut rt, &nm_up);
                ops.push(Op::Matvec { w: wgu, x: bh, y: bgu, inn: cfg.hidden, out: 2 * cfg.ff, pro: Prologue::None, cap: 0.0 });
                let u_off = bgu + (cfg.ff * 4) as u64;
                if cfg.is_geglu {
                    ops.push(Op::Act { g: bgu, u: u_off, o: bm, n: cfg.ff });
                } else {
                    ops.push(Op::SiluMul { g: bgu, u: u_off, o: bm, n: cfg.ff });
                }
            } else {
                let dt_gate = hdr.tensor(&nm_gate).unwrap().dtype;
                let dt_up = hdr.tensor(&nm_up).unwrap().dtype;
                if stacked_on && dt_gate == dt_up {
                    // Stacked Gate|Up into 1 matvec!
                    let wgu = stage_mat_stack(&mut rt, &[nm_gate, nm_up]);
                    ops.push(Op::Matvec { w: wgu, x: bh, y: bgu, inn: cfg.hidden, out: 2 * cfg.ff, pro: Prologue::None, cap: 0.0 });
                    let u_off = bgu + (cfg.ff * 4) as u64;
                    if cfg.is_geglu {
                        ops.push(Op::Act { g: bgu, u: u_off, o: bm, n: cfg.ff });
                    } else {
                        ops.push(Op::SiluMul { g: bgu, u: u_off, o: bm, n: cfg.ff });
                    }
                } else {
                    let wgate = stage_mat(&mut rt, &nm_gate);
                    let wup = stage_mat(&mut rt, &nm_up);
                    let bu_sep = bgu + (MAX_BATCH * cfg.ff * 4) as u64;
                    ops.push(Op::Matvec { w: wgate, x: bh, y: bgu, inn: cfg.hidden, out: cfg.ff, pro: Prologue::None, cap: 0.0 });
                    ops.push(Op::Matvec { w: wup, x: bh, y: bu_sep, inn: cfg.hidden, out: cfg.ff, pro: Prologue::None, cap: 0.0 });
                    if cfg.is_geglu {
                        ops.push(Op::Act { g: bgu, u: bu_sep, o: bm, n: cfg.ff });
                    } else {
                        ops.push(Op::SiluMul { g: bgu, u: bu_sep, o: bm, n: cfg.ff });
                    }
                }
            }
            ops.push(Op::Matvec { w: wdown, x: bm, y: bo, inn: cfg.ff, out: cfg.hidden, pro: Prologue::None, cap: 0.0 });
            let next_norm = if l + 1 < cfg.layers { attn_norms[l + 1] } else { w_out_norm };
            if let Some(wpf) = w_post_ffn {
                // Gemma-2 / Gemma-3 post-FFN RMSNorm + residual + next RMSNorm
                ops.push(Op::TailNorm { bf: bo, bx, bh, wpf, wnext: next_norm, n: cfg.hidden, eps: cfg.eps, los: 1.0 });
            } else {
                ops.push(Op::ResNorm { bf: bo, bx, bh, wnext: next_norm, n: cfg.hidden, eps: cfg.eps });
            }
        }
        ops.push(Op::Matvec {
            w: wlm,
            x: bh,
            y: blogits,
            inn: cfg.hidden,
            out: cfg.vocab,
            pro: Prologue::None,
            cap: cfg.final_logit_softcap,
        });

        rt.set_embed(wemb, cfg.hidden, cfg.embed_scale);
        rt.finish_staging();
        drop(mmap);

        let graph = Graph { ops, x: bx, logits: blogits, vocab: cfg.vocab };
        assert!(rt.ops_supported(&graph.ops), "graph contains unsupported ops");

        // Allocate single unified KV buffer (`F32`, `F16`, or `Q8_0`).
        let prefix_cache = std::env::var("LLM_PREFIX_CACHE")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false);
        let cap = max_ctx.max(256);
        let kv = Self::alloc_kv_state(&rt, cfg.layers, kv_dim, cap, kv_fmt);

        rt.prewarm_n1_pipes(&graph);
        if rt.prefill_fp16_mma {
            rt.prewarm_batch_pipes(&graph, &[64]);
        }

        Self {
            cfg,
            vocab_strs,
            rt,
            graph,
            kv,
            fr_ref,
            pos: 0,
            cached_tokens: Vec::new(),
            prefix_cache,
            last_prefix_hits: 0,
            n_keep: 4,
            kv_shifts: 0,
        }
    }

    fn alloc_kv_state(rt: &Runtime, layers: usize, kv_dim: usize, cap: usize, kv_fmt: KvFmt) -> KvState {
        let slot_b = kv_fmt.slot_bytes(kv_dim);
        let region_bytes = align256((cap * slot_b) as u64);
        let mut k_off = Vec::with_capacity(layers);
        let mut v_off = Vec::with_capacity(layers);
        let mut cur = 0u64;
        for _ in 0..layers {
            k_off.push(cur);
            cur += region_bytes;
            v_off.push(cur);
            cur += region_bytes;
        }
        let kv_buf = rt.alloc_kv(cur).expect("KV alloc failed");
        KvState {
            buf: Some(kv_buf),
            k_off,
            v_off,
            cap,
            layers,
            dead: false,
            kv_fmt,
        }
    }

    pub fn kv_fmt(&self) -> KvFmt {
        self.kv.kv_fmt
    }

    pub fn max_ctx(&self) -> usize {
        self.kv.cap
    }

    /// Reallocate only the KV buffer with a new `KvFmt` (`F32`, `F16`, `Q8_0`) and reset state.
    pub fn set_kv_fmt(&mut self, kv_fmt: KvFmt) {
        if self.kv.kv_fmt != kv_fmt {
            let kv_dim = self.cfg.kvh * self.cfg.hd;
            let cap = self.kv.cap;
            self.kv = Self::alloc_kv_state(&self.rt, self.cfg.layers, kv_dim, cap, kv_fmt);
        }
        self.reset();
    }

    /// Ensure at least `needed` free KV slots remain by performing GPU RoPE-aware
    /// Attention-Sink KV shifting (preserving the first `n_keep` sink tokens).
    /// Returns the number of discarded tokens (`0` if no shift was needed).
    pub fn ensure_capacity(&mut self, needed: usize) -> usize {
        if self.pos + needed <= self.kv.cap {
            return 0;
        }
        let n_keep = self.n_keep.min(self.pos / 4);
        let avail_shift = self.pos.saturating_sub(n_keep);
        if avail_shift == 0 {
            self.reset();
            return 0;
        }
        let min_discard = (self.pos + needed).saturating_sub(self.kv.cap);
        let n_discard = min_discard.max(avail_shift / 2).min(avail_shift);
        if n_discard == 0 {
            return 0;
        }
        let ok = self.rt.shift_kv_rope(
            &self.kv,
            self.fr_ref,
            self.cfg.kvh,
            self.cfg.hd,
            self.cfg.rope_dim,
            self.cfg.rope_neox,
            n_keep,
            n_discard,
            self.pos,
        );
        if !ok {
            return 0;
        }
        self.pos -= n_discard;
        if self.cached_tokens.len() >= n_keep + n_discard {
            self.cached_tokens.drain(n_keep..n_keep + n_discard);
        } else {
            self.cached_tokens.clear();
        }
        self.kv_shifts += 1;
        n_discard
    }

    /// Forward one token at `self.pos`, advancing KV and returning a zero-copy logits slice.
    pub fn forward_logits(&mut self, tok: u32) -> &[f32] {
        self.ensure_capacity(1);
        let pos = self.pos;
        self.pos += 1;
        self.cached_tokens.push(tok);
        self.rt
            .encode_token_gpu_embed_logits(&self.graph, &self.kv, pos, tok)
            .expect("forward_logits failed")
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.cached_tokens.clear();
        self.last_prefix_hits = 0;
    }

    pub fn reset_timing_stats(&mut self) {
        self.rt.stat_enc = 0.0;
        self.rt.stat_wall = 0.0;
        self.rt.stat_n = 0;
    }

    pub fn timing_stats(&self) -> (f64, f64, u64) {
        (self.rt.stat_enc, self.rt.stat_wall, self.rt.stat_n)
    }

    /// Prefill `prefix`, reusing any matching KV prefix already resident in `self.kv`
    /// when `self.prefix_cache` is enabled. Returns the number of cached KV tokens reused.
    pub fn sync_prefix(&mut self, prefix: &[u32], batch_prefill: bool) -> usize {
        if !self.prefix_cache {
            self.reset();
            if !prefix.is_empty() {
                self.prefill(prefix, batch_prefill);
                self.cached_tokens.extend_from_slice(prefix);
            }
            return 0;
        }
        let lcp = self
            .cached_tokens
            .iter()
            .zip(prefix.iter())
            .take_while(|(a, b)| a == b)
            .count();
        self.cached_tokens.truncate(lcp);
        self.pos = lcp;
        self.last_prefix_hits = lcp;
        if lcp < prefix.len() {
            self.prefill(&prefix[lcp..], batch_prefill);
            self.cached_tokens.extend_from_slice(&prefix[lcp..]);
        }
        lcp
    }

    pub fn prewarm_batch(&self, ks: &[usize]) {
        self.rt.prewarm_batch_pipes(&self.graph, ks);
    }

    pub fn set_prefill_fp16_mma(&mut self, on: bool) {
        self.rt.prefill_fp16_mma = on;
    }

    /// Prefill `tokens` into KV cache starting at `self.pos`.
    /// Uses batched `k <= prefill_batch` (default 64 with FP16-MMA, 32 with FP32; override with `LLM_PREFILL_BATCH`)
    /// when `batch_prefill` is true; returns the final token's greedy prediction.
    pub fn prefill(&mut self, tokens: &[u32], batch_prefill: bool) -> Option<u32> {
        let max_b = if self.rt.prefill_fp16_mma { MAX_BATCH } else { 32 };
        let pbatch: usize = std::env::var("LLM_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(max_b)
            .clamp(2, max_b);
        let mut last = None;
        let mut i = 0usize;
        while i < tokens.len() {
            let rem = tokens.len() - i;
            if batch_prefill && rem >= 2 {
                let mut k = rem.min(pbatch);
                let max_free = self.kv.cap.saturating_sub(self.n_keep).max(2);
                k = k.min(max_free);
                self.ensure_capacity(k);
                let preds = self
                    .rt
                    .encode_batch_greedy(&self.graph, &self.kv, self.pos, &tokens[i..i + k], false)
                    .expect("batched prefill failed");
                last = preds.last().copied();
                self.pos += k;
                i += k;
            } else {
                self.ensure_capacity(1);
                let pred = self
                    .rt
                    .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, tokens[i])
                    .expect("single-token prefill failed");
                last = Some(pred);
                self.pos += 1;
                i += 1;
            }
        }
        last
    }

    /// Pure `n=1` FP32-exact greedy decode (zero-bubble async GPU chunks).
    /// Prefills `prompt[..P-1]` then runs `gen` decode steps starting at `prompt[P-1]`
    /// so `gen / decode_s` matches `llama-bench -n gen` 1:1.
    pub fn generate_n1(&mut self, prompt: &[u32], gen: usize, batch_prefill: bool) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let t0 = std::time::Instant::now();
        self.sync_prefix(&prompt[..prompt.len() - 1], batch_prefill);
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let cur = *prompt.last().unwrap();
        let mut out = Vec::with_capacity(gen);
        let mut step_cur = cur;
        let mut done = 0usize;
        while done < gen {
            let chunk = (gen - done).min(512);
            let got = self
                .rt
                .encode_tokens_greedy_async(&self.graph, &self.kv, self.pos, step_cur, chunk)
                .expect("async greedy decode failed");
            let last_pred = self.rt.last_async_pred(chunk);
            self.pos += chunk;
            // Record exact tokens whose KV slots were written in this chunk: `got[0..chunk]`.
            self.cached_tokens.extend_from_slice(&got);
            if chunk > 1 {
                out.extend_from_slice(&got[1..]);
            }
            out.push(last_pred);
            step_cur = last_pred;
            done += chunk;
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats { tokens: out, prefill_s, decode_s, rounds: 0, drafted: 0, accepted: 0, n1_steps: gen, tree_rescues: 0 }
    }

    /// Lossless zero-RAM N-gram speculative decode (FP32 exact).
    pub fn generate_spec_ngram(
        &mut self,
        prompt: &[u32],
        gen: usize,
        k: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let k = k.clamp(2, MAX_SPEC_BATCH);
        self.prewarm_batch(&[2, k]);
        self.reset();

        let t0 = std::time::Instant::now();
        if prompt.len() > 1 {
            self.prefill(&prompt[..prompt.len() - 1], batch_prefill);
        }
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut history: Vec<u32> = prompt.to_vec();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut cur = *prompt.last().unwrap();
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;

        while out.len() < gen {
            let rem = gen - out.len();
            let want = (k - 1).min(rem.saturating_sub(1));
            let mut draft = Vec::with_capacity(want);
            if want > 0 {
                let hlen = history.len();
                'search: for ng in (2..=4usize).rev() {
                    if hlen <= ng {
                        continue;
                    }
                    let needle = &history[hlen - ng..];
                    for start in (0..hlen - ng).rev() {
                        if &history[start..start + ng] == needle {
                            let match_end = start + ng;
                            let avail = hlen - match_end;
                            if avail > 0 {
                                for j in 0..want {
                                    draft.push(history[match_end + (j % avail)]);
                                }
                                break 'search;
                            }
                        }
                    }
                }
            }
            if draft.is_empty() {
                let pred = self
                    .rt
                    .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, cur)
                    .expect("n1 fallback failed");
                self.pos += 1;
                n1_steps += 1;
                out.push(pred);
                history.push(pred);
                cur = pred;
            } else {
                let mut inp = Vec::with_capacity(1 + draft.len());
                inp.push(cur);
                inp.extend_from_slice(&draft);
                let base_pos = self.pos;
                let preds = self
                    .rt
                    .encode_batch_greedy(&self.graph, &self.kv, base_pos, &inp, true)
                    .expect("batch verify failed");
                rounds += 1;
                drafted_total += draft.len();

                let mut acc = 0usize;
                for j in 0..draft.len() {
                    if preds[j] == draft[j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                accepted_total += acc;
                // Emit preds[0..=acc] (exact greedy outputs for positions base_pos..=base_pos+acc)
                let emit = (acc + 1).min(gen - out.len());
                for j in 0..emit {
                    out.push(preds[j]);
                    history.push(preds[j]);
                }
                cur = preds[acc];
                self.pos = base_pos + 1 + acc;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    /// Lossless Draft-Model Speculative Decoding (`target` verified in batched `verify(d+1)`,
    /// `draft` proposes `d` tokens in ONE GPU command buffer with zero-repair KV sync).
    /// Output is **100% FP32 token-identical** to `target.generate_n1`!
    pub fn generate_spec_draft(
        target: &mut GgufLlm,
        draft: &mut GgufLlm,
        prompt: &[u32],
        gen: usize,
        draft_n: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let d_max = draft_n.clamp(1, MAX_SPEC_BATCH - 1);
        target.prewarm_batch(&[2, d_max + 1]);
        if batch_prefill && prompt.len() > 2 {
            let pchunk = (prompt.len() - 1).min(MAX_BATCH);
            target.prewarm_batch(&[pchunk]);
            draft.prewarm_batch(&[pchunk]);
        }
        target.reset();
        draft.reset();

        let t0 = std::time::Instant::now();
        if prompt.len() > 1 {
            let prefix = &prompt[..prompt.len() - 1];
            target.prefill(prefix, batch_prefill);
            draft.prefill(prefix, batch_prefill);
        }
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut cur = *prompt.last().unwrap();
        let mut catchup_tok: Option<u32> = None;
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;

        while out.len() < gen {
            let rem = gen - out.len();
            if rem == 1 {
                let pred = target
                    .rt
                    .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                    .expect("final target step failed");
                target.pos += 1;
                n1_steps += 1;
                out.push(pred);
                break;
            }
            let d = d_max.min(rem - 1);
            let base_pos = target.pos;
            // 1. Draft proposes `d` tokens in ONE GPU command buffer (+ optional 1-tok KV catch-up).
            let verify_in = draft
                .rt
                .encode_draft_k(&draft.graph, &draft.kv, base_pos, catchup_tok, cur, d)
                .expect("draft encode_draft_k failed");
            // 2. Target verifies all `k = d + 1` tokens in ONE batched forward!
            let preds = target
                .rt
                .encode_batch_greedy(&target.graph, &target.kv, base_pos, &verify_in, true)
                .expect("target verify failed");

            rounds += 1;
            drafted_total += d;
            let mut acc = 0usize;
            for j in 0..d {
                if preds[j] == verify_in[j + 1] {
                    acc += 1;
                } else {
                    break;
                }
            }
            accepted_total += acc;
            let emit = (acc + 1).min(gen - out.len());
            for j in 0..emit {
                out.push(preds[j]);
            }
            cur = preds[acc];
            target.pos = base_pos + 1 + acc;
            // Draft KV sync:
            // - Draft wrote KV at base_pos .. base_pos + d - 1 for verify_in[0..d].
            // - If acc < d: draft ALREADY has exact KV for 0..=acc (up to base_pos + acc)!
            // - If acc == d: draft needs 1 catch-up KV write for verify_in[d] at base_pos + d.
            if acc == d {
                catchup_tok = Some(verify_in[d]);
                draft.pos = base_pos + d;
            } else {
                catchup_tok = None;
                draft.pos = base_pos + 1 + acc;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    /// Lossless Adaptive Hybrid Speculative Decoding (100% FP32 token-exact!):
    /// 1. Checks zero-cost N-gram lookup in `history` first (`0.0 ms` draft overhead!).
    /// 2. Falls back to optional `draft` model ONLY when online EMA acceptance exceeds
    ///    break-even; cools down to pure `n=1` on high-entropy spans so throughput never
    ///    regresses below `n=1`.
    pub fn generate_spec_hybrid(
        target: &mut GgufLlm,
        mut draft: Option<&mut GgufLlm>,
        prompt: &[u32],
        gen: usize,
        draft_n: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let d_max = draft_n.clamp(1, MAX_SPEC_BATCH - 1);
        let mut warm = vec![2, d_max + 1];
        if d_max >= 2 { warm.push(3); }
        if d_max >= 3 { warm.push(4); }
        target.prewarm_batch(&warm);

        let t0 = std::time::Instant::now();
        let prefix = &prompt[..prompt.len() - 1];
        target.sync_prefix(prefix, batch_prefill);
        if let Some(ref mut dm) = draft {
            dm.sync_prefix(prefix, batch_prefill);
        }
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut history: Vec<u32> = prompt.to_vec();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut cur = *prompt.last().unwrap();
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;

        let mut d_cur = d_max;
        let mut ema_acc: f64 = 0.70;
        let mut streak_zero: usize = 0;
        let mut cooldown: usize = 0;

        while out.len() < gen {
            let rem = gen - out.len();
            if rem == 1 {
                let pred = target
                    .rt
                    .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                    .expect("final target step failed");
                target.pos += 1;
                target.cached_tokens.push(cur);
                n1_steps += 1;
                out.push(pred);
                break;
            }
            let base_pos = target.pos;
            // Stage 1: Zero-cost N-gram check first (require >=3-gram when draft model is active,
            // >=2-gram in zero-RAM mode to eliminate low-confidence 1-gram misses!).
            let min_ng = if draft.is_some() { 3usize } else { 2usize };
            let ng_want = (rem - 1).min(d_max.max(2).min(3));
            let ng_draft = lookup_ngram(&history, ng_want, min_ng);
            if !ng_draft.is_empty() {
                let mut inp = Vec::with_capacity(1 + ng_draft.len());
                inp.push(cur);
                inp.extend_from_slice(&ng_draft);
                let preds = target
                    .rt
                    .encode_batch_greedy(&target.graph, &target.kv, base_pos, &inp, true)
                    .expect("hybrid ngram verify failed");
                rounds += 1;
                drafted_total += ng_draft.len();
                let mut acc = 0usize;
                for j in 0..ng_draft.len() {
                    if preds[j] == ng_draft[j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                accepted_total += acc;
                let emit = (acc + 1).min(rem);
                for j in 0..emit {
                    out.push(preds[j]);
                    history.push(preds[j]);
                }
                for j in 0..=acc {
                    target.cached_tokens.push(inp[j]);
                }
                cur = preds[acc];
                target.pos = base_pos + 1 + acc;
                continue;
            }

            // Stage 2: Online acceptance-gated draft model fallback (if present & not in cooldown)
            if let Some(ref mut dm) = draft {
                if cooldown == 0 {
                    let d = d_cur.min(rem - 1);
                    // Sync draft KV lazily only when actually invoking draft!
                    let catchup = if dm.pos < base_pos {
                        if base_pos - dm.pos == 1 {
                            Some(history[base_pos - 1])
                        } else {
                            dm.prefill(&history[dm.pos..base_pos], true);
                            None
                        }
                    } else {
                        None
                    };
                    let verify_in = dm
                        .rt
                        .encode_draft_k(&dm.graph, &dm.kv, base_pos, catchup, cur, d)
                        .expect("hybrid draft encode_draft_k failed");
                    let preds = target
                        .rt
                        .encode_batch_greedy(&target.graph, &target.kv, base_pos, &verify_in, true)
                        .expect("hybrid draft verify failed");
                    rounds += 1;
                    drafted_total += d;
                    let mut acc = 0usize;
                    for j in 0..d {
                        if preds[j] == verify_in[j + 1] {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    accepted_total += acc;
                    let emit = (acc + 1).min(rem);
                    for j in 0..emit {
                        out.push(preds[j]);
                        history.push(preds[j]);
                    }
                    for j in 0..=acc {
                        target.cached_tokens.push(verify_in[j]);
                    }
                    cur = preds[acc];
                    target.pos = base_pos + 1 + acc;
                    dm.pos = if acc == d { base_pos + d } else { base_pos + 1 + acc };

                    let rate = acc as f64 / d as f64;
                    ema_acc = 0.70 * ema_acc + 0.30 * rate;
                    if acc == 0 {
                        streak_zero += 1;
                        if streak_zero >= 2 || ema_acc < 0.35 {
                            cooldown = 4;
                            streak_zero = 0;
                            d_cur = 1;
                        }
                    } else {
                        streak_zero = 0;
                        if acc == d && d_cur < d_max {
                            d_cur += 1;
                        }
                    }
                    continue;
                } else {
                    cooldown -= 1;
                }
            }

            // Stage 3: Fast pure n=1 fallback step
            let pred = target
                .rt
                .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                .expect("hybrid n1 step failed");
            target.pos += 1;
            target.cached_tokens.push(cur);
            n1_steps += 1;
            out.push(pred);
            history.push(pred);
            cur = pred;
        }

        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    /// Lossless Zero-Extra-Draft 8-Node Top-2 Tree-Attention Speculative Decoding!
    /// Drafts 4 linear tokens `[a1, a2, a3, a4]` in ONE command buffer and harvests
    /// `draft`'s 2nd-best guesses `[b0, b1, b2]` for FREE from `argmax_p2_slot`, verifying
    /// ALL 8 tree nodes in ONE flat-cost `simdgroup_float8x8` (`k=8`) target forward!
    /// Output is **100% FP32 token-identical** to `target.generate_n1`!
    pub fn generate_spec_tree(
        target: &mut GgufLlm,
        draft: &mut GgufLlm,
        prompt: &[u32],
        gen: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        target.prewarm_batch(&[2, 8]);

        let t0 = std::time::Instant::now();
        let prefix = &prompt[..prompt.len() - 1];
        target.sync_prefix(prefix, batch_prefill);
        draft.sync_prefix(prefix, batch_prefill);
        let prefill_s = t0.elapsed().as_secs_f64();

        // 8-node tree topology:
        //   0 (cur, d=0): {0}
        //   1 (a1,  d=1): {0,1}
        //   2 (a2,  d=2): {0,1,2}
        //   3 (a3,  d=3): {0,1,2,3}
        //   4 (a4,  d=4): {0,1,2,3,4}
        //   5 (b0,  d=1): {0,5}         <- rescues miss at depth 0
        //   6 (b1,  d=2): {0,1,6}       <- rescues miss at depth 1
        //   7 (b2,  d=3): {0,1,2,7}     <- rescues miss at depth 2
        const POS_OFFS: u32 =
            0 | (1 << 4) | (2 << 8) | (3 << 12) | (4 << 16) | (1 << 20) | (2 << 24) | (3 << 28);
        const TREE_MASK: u64 = 0x01u64
            | (0x03u64 << 8)
            | (0x07u64 << 16)
            | (0x0Fu64 << 24)
            | (0x1Fu64 << 32)
            | (0x21u64 << 40)
            | (0x43u64 << 48)
            | (0x87u64 << 56);

        let kv_dim = target.cfg.kvh * target.cfg.hd;
        let t1 = std::time::Instant::now();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut history: Vec<u32> = prompt.to_vec();
        let mut cur = *prompt.last().unwrap();
        let mut catchup_tok: Option<u32> = None;
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;
        let mut tree_rescues = 0usize;

        while out.len() < gen {
            let rem = gen - out.len();
            if rem <= 4 {
                let pred = target
                    .rt
                    .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                    .expect("tree tail n1 failed");
                target.pos += 1;
                target.cached_tokens.push(cur);
                n1_steps += 1;
                out.push(pred);
                history.push(pred);
                cur = pred;
                continue;
            }
            let base_pos = target.pos;
            let chain = draft
                .rt
                .encode_draft_k(&draft.graph, &draft.kv, base_pos, catchup_tok, cur, 4)
                .expect("tree draft encode_draft_k failed");
            let mut top2 = draft.rt.last_draft_top2(4);
            // If zero-cost N-gram suggests a different token at cur than a1, place it in slot b0 if top2[0]==a1
            if top2[0] == chain[1] {
                let ng = lookup_ngram(&history, 1, 2);
                if !ng.is_empty() && ng[0] != chain[1] {
                    top2[0] = ng[0];
                }
            }
            let nodes = [
                cur, chain[1], chain[2], chain[3], chain[4],
                top2[0], top2[1], top2[2],
            ];
            let preds = target
                .rt
                .encode_batch_greedy_ex(&target.graph, &target.kv, base_pos, &nodes, true, POS_OFFS, TREE_MASK)
                .expect("tree verify failed");

            rounds += 1;
            drafted_total += 4;

            // Walk exact greedy path through the 8-node tree!
            let mut rescued = false;
            let mut acc_primary = 0usize;
            for j in 0..4usize {
                let p = preds[j];
                if p == nodes[j + 1] {
                    acc_primary += 1;
                } else if j < 3 && p == nodes[5 + j] {
                    // TREE RESCUE HIT! Target selected draft's #2 candidate `nodes[5+j]`!
                    // Nodes 0..=j are already contiguous at `base_pos..=base_pos+j`.
                    // Move rescued node `5+j` KV slot into `base_pos + j + 1` in 1 blit!
                    target.rt.copy_kv_slots(&target.kv, kv_dim, &[(base_pos + 5 + j, base_pos + j + 1)]);
                    let bonus = preds[5 + j];
                    // Emit: matched primary tokens `nodes[1..=j]`, rescued `p`, and bonus `preds[5+j]`!
                    for m in 0..j {
                        if out.len() < gen { out.push(preds[m]); history.push(preds[m]); }
                    }
                    if out.len() < gen { out.push(p); history.push(p); }
                    if out.len() < gen { out.push(bonus); history.push(bonus); }
                    for m in 0..=j {
                        target.cached_tokens.push(nodes[m]);
                    }
                    target.cached_tokens.push(p);
                    accepted_total += j + 1;
                    tree_rescues += 1;
                    cur = bonus;
                    target.pos = base_pos + j + 2;
                    // Draft already wrote KV for 0..=j; pass `p` as 1-token catch-up at `base_pos + j + 1`!
                    draft.pos = base_pos + j + 1;
                    catchup_tok = Some(p);
                    rescued = true;
                    break;
                } else {
                    break;
                }
            }
            if !rescued {
                accepted_total += acc_primary;
                let emit = (acc_primary + 1).min(rem);
                for m in 0..emit {
                    out.push(preds[m]);
                    history.push(preds[m]);
                }
                for m in 0..=acc_primary {
                    target.cached_tokens.push(nodes[m]);
                }
                cur = preds[acc_primary];
                target.pos = base_pos + 1 + acc_primary;
                if acc_primary == 4 {
                    catchup_tok = Some(nodes[4]);
                    draft.pos = base_pos + 4;
                } else {
                    catchup_tok = None;
                    draft.pos = base_pos + 1 + acc_primary;
                }
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues,
        }
    }

    /// Streaming token generation with sampling (or fast greedy GPU argmax / N-gram spec),
    /// stop-token detection, automatic KV prefix cache reuse, and per-token callback.
    pub fn generate_stream<F>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling: &crate::sampler::SamplingParams,
        stop_ids: &[u32],
        ngram_k: Option<usize>,
        on_token: F,
    ) -> GenStats
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_stream_ex(prompt, max_tokens, sampling, stop_ids, ngram_k, None, on_token)
    }

    /// Extended streaming generation supporting optional RFC-8259 JSON-object constrained decoding
    /// (`json_vocab = Some(tokenizer.decoded_vocab_bytes())`).
    pub fn generate_stream_ex<F>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling: &crate::sampler::SamplingParams,
        stop_ids: &[u32],
        ngram_k: Option<usize>,
        json_vocab: Option<&[Vec<u8>]>,
        mut on_token: F,
    ) -> GenStats
    where
        F: FnMut(u32) -> bool,
    {
        assert!(!prompt.is_empty());
        if max_tokens == 0 {
            return GenStats {
                tokens: Vec::new(),
                prefill_s: 0.0,
                decode_s: 0.0,
                rounds: 0,
                drafted: 0,
                accepted: 0,
                n1_steps: 0,
                tree_rescues: 0,
            };
        }
        let t0 = std::time::Instant::now();
        self.sync_prefix(&prompt[..prompt.len() - 1], true);
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut out = Vec::with_capacity(max_tokens.min(1024));
        let mut history: Vec<u32> = prompt.to_vec();
        let mut cur = *prompt.last().unwrap();
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;
        let greedy = sampling.is_greedy();
        let mut sampler = crate::sampler::Sampler::new(sampling.clone());
        let mut json_fsm = json_vocab.map(|_| crate::sampler::JsonConstraint::new());

        if json_vocab.is_none() {
            if let Some(nk) = ngram_k {
                if greedy && nk >= 2 {
                    let k = nk.clamp(2, MAX_SPEC_BATCH);
                    self.prewarm_batch(&[2, k]);
                    while out.len() < max_tokens {
                        self.ensure_capacity(k);
                        let rem = max_tokens - out.len();
                        let ng_draft = if rem >= 2 {
                            lookup_ngram(&history, (k - 1).min(rem - 1), 2)
                        } else {
                            Vec::new()
                        };
                        if ng_draft.is_empty() {
                            let pred = self
                                .rt
                                .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, cur)
                                .expect("stream n1 step failed");
                            self.pos += 1;
                            self.cached_tokens.push(cur);
                            n1_steps += 1;
                            if stop_ids.contains(&pred) {
                                break;
                            }
                            out.push(pred);
                            history.push(pred);
                            cur = pred;
                            if !on_token(pred) {
                                break;
                            }
                        } else {
                            let mut inp = Vec::with_capacity(1 + ng_draft.len());
                            inp.push(cur);
                            inp.extend_from_slice(&ng_draft);
                            let base_pos = self.pos;
                            let preds = self
                                .rt
                                .encode_batch_greedy(&self.graph, &self.kv, base_pos, &inp, true)
                                .expect("stream ngram verify failed");
                            rounds += 1;
                            drafted_total += ng_draft.len();
                            let mut acc = 0usize;
                            for j in 0..ng_draft.len() {
                                if preds[j] == ng_draft[j] {
                                    acc += 1;
                                } else {
                                    break;
                                }
                            }
                            accepted_total += acc;
                            let mut stopped = false;
                            for j in 0..=acc {
                                self.cached_tokens.push(inp[j]);
                                let tok = preds[j];
                                if stop_ids.contains(&tok) || out.len() >= max_tokens {
                                    self.pos = base_pos + 1 + j;
                                    stopped = true;
                                    break;
                                }
                                out.push(tok);
                                history.push(tok);
                                if !on_token(tok) {
                                    self.pos = base_pos + 1 + j;
                                    stopped = true;
                                    break;
                                }
                            }
                            if stopped {
                                break;
                            }
                            cur = preds[acc];
                            self.pos = base_pos + 1 + acc;
                        }
                    }
                    let decode_s = t1.elapsed().as_secs_f64();
                    return GenStats {
                        tokens: out,
                        prefill_s,
                        decode_s,
                        rounds,
                        drafted: drafted_total,
                        accepted: accepted_total,
                        n1_steps,
                        tree_rescues: 0,
                    };
                }
            }
        }

        while out.len() < max_tokens {
            self.ensure_capacity(1);
            let pred = if let (Some(vb), Some(ref mut fsm)) = (json_vocab, &mut json_fsm) {
                let logits = self
                    .rt
                    .encode_token_gpu_embed_logits(&self.graph, &self.kv, self.pos, cur)
                    .expect("stream json logits step failed");
                let id = sampler.sample_with_filter(logits, &history, |cand| {
                    vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                });
                if let Some(bytes) = vb.get(id as usize) {
                    fsm.advance(bytes);
                }
                id
            } else if greedy {
                self.rt
                    .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, cur)
                    .expect("stream greedy step failed")
            } else {
                let logits = self
                    .rt
                    .encode_token_gpu_embed_logits(&self.graph, &self.kv, self.pos, cur)
                    .expect("stream logits step failed");
                sampler.sample(logits, &history)
            };
            self.pos += 1;
            self.cached_tokens.push(cur);
            n1_steps += 1;
            if stop_ids.contains(&pred) {
                break;
            }
            out.push(pred);
            history.push(pred);
            cur = pred;
            if !on_token(pred) {
                break;
            }
            if json_fsm.as_ref().map(|f| f.is_done()).unwrap_or(false) {
                break;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        if self.vocab_strs.is_empty() {
            return String::new();
        }
        let mut s = String::new();
        for &id in ids {
            if let Some(tok) = self.vocab_strs.get(id as usize) {
                let piece = tok
                    .replace('Ġ', " ")
                    .replace('Ċ', "\n")
                    .replace('ĉ', "\t")
                    .replace('▁', " ");
                s.push_str(&piece);
            }
        }
        s
    }
}
