//! Gemma-4 (GGUF) support for bonsai-forge: config from typed GGUF metadata,
//! Q4_0 / Q6_K dequantization, and the primitive ops the forward needs.
//! Spec source: the model's own GGUF metadata (gemma-4-12B-it-QAT-Q4_0.gguf,
//! dumped 2026-11-29 — see EXPERIMENT-TITAN-235B.md). Runtime semantics follow
//! llama.cpp's reading of the file, since the correctness gate is token
//! equality with LM Studio's greedy output.
use crate::gguf::{TypedHeader, Value};

#[derive(Debug, Clone)]
pub struct GemmaConfig {
    pub layers: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    /// Per-layer KV head counts (gemma4 stores an array; global layers can be 1).
    pub kv_heads: Vec<usize>,
    /// Per-layer sliding-window flags (true = SWA layer).
    pub swa_pattern: Vec<bool>,
    pub head_dim: usize,      // global layers (512)
    pub head_dim_swa: usize,  // SWA layers (256)
    pub key_len: usize,
    pub value_len: usize,
    pub sliding_window: usize,
    pub rope_theta: f64,      // global 1_000_000
    pub rope_theta_swa: f64,  // SWA 10_000
    pub rms_eps: f32,
    pub final_softcap: f32,   // 30.0
    pub context: usize,       // trained 262_144
    pub vocab: usize,         // from token_embd dims
}

impl GemmaConfig {
    pub fn from_header(h: &TypedHeader) -> Option<GemmaConfig> {
        if h.get("general.architecture")?.as_str()? != "gemma4" { return None; }
        let u = |k: &str| h.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let f = |k: &str| h.get(k).and_then(|v| v.as_f64());
        let layers = u("gemma4.block_count")?;
        let kv_heads = match h.get("gemma4.attention.head_count_kv") {
            Some(Value::ArrU32(a)) => a.iter().map(|&v| v as usize).collect::<Vec<_>>(),
            Some(Value::ArrI32(a)) => a.iter().map(|&v| v as usize).collect::<Vec<_>>(),
            Some(Value::ArrI64(a)) => a.iter().map(|&v| v as usize).collect::<Vec<_>>(),
            Some(v) => vec![v.as_u64()? as usize; layers],
            None => return None,
        };
        let swa_pattern = match h.get("gemma4.attention.sliding_window_pattern") {
            Some(Value::ArrBool(a)) => a.clone(),
            _ => vec![true; layers],
        };
        let emb = h.tensor("token_embd.weight")?;
        Some(GemmaConfig {
            layers,
            hidden: u("gemma4.embedding_length")?,
            ffn: u("gemma4.feed_forward_length")?,
            heads: u("gemma4.attention.head_count")?,
            kv_heads,
            swa_pattern,
            head_dim: u("gemma4.attention.key_length")?,
            head_dim_swa: u("gemma4.attention.key_length_swa").unwrap_or(256),
            key_len: u("gemma4.attention.key_length")?,
            value_len: u("gemma4.attention.value_length")?,
            sliding_window: u("gemma4.attention.sliding_window").unwrap_or(1024),
            rope_theta: f("gemma4.rope.freq_base").unwrap_or(1_000_000.0),
            rope_theta_swa: f("gemma4.rope.freq_base_swa").unwrap_or(10_000.0),
            rms_eps: f("gemma4.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            final_softcap: f("gemma4.final_logit_softcapping").unwrap_or(0.0) as f32,
            context: u("gemma4.context_length")?,
            vocab: emb.dims.get(1).copied().unwrap_or(0) as usize,
        })
    }
    pub fn is_swa(&self, layer: usize) -> bool { self.swa_pattern.get(layer).copied().unwrap_or(true) }
    /// Global layers ship NO attn_v tensor: they reuse the K projection output
    /// (pre-norm, pre-RoPE) as V. Verified against the real file by gemma_info
    /// (all 8 global layers lack attn_v; all 40 SWA layers have one).
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        if self.is_swa(layer) { self.head_dim_swa } else { self.head_dim }
    }
}

// ---------- scalar helpers ----------

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 { return if sign == 1 { -0.0 } else { 0.0 }; }
        // subnormal
        let v = (mant as f32) * (1.0 / 16_777_216.0); // 2^-24
        return if sign == 1 { -v } else { v };
    }
    if exp == 31 {
        return if mant == 0 {
            if sign == 1 { f32::NEG_INFINITY } else { f32::INFINITY }
        } else { f32::NAN };
    }
    let v = (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp - 15);
    if sign == 1 { -v } else { v }
}

// ---------- dequantization ----------

/// Q4_0 block: 32 values = fp16 scale + 16 bytes of nibbles.
/// Element i (0..16) is the LOW nibble of byte i; element i+16 is the HIGH nibble.
/// value = (q - 8) * scale.
pub fn dequant_q4_0(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), 18);
    debug_assert_eq!(out.len(), 32);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for i in 0..16 {
        let b = block[2 + i];
        out[i] = ((b & 0x0f) as i32 - 8) as f32 * d;
        out[i + 16] = ((b >> 4) as i32 - 8) as f32 * d;
    }
}

/// Q6_K block: 256 values = ql[128] + qh[64] + int8 scales[16] + fp16 super-scale (210 bytes).
/// Follows ggml's dequantize_row_q6_k exactly, including scale interleaving.
pub fn dequant_q6_k(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), 210);
    debug_assert_eq!(out.len(), 256);
    let ql = &block[0..128];
    let qh = &block[128..192];
    let sc = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let mut ql = ql; let mut qh = qh; let mut sc = sc;
    for j in (0..256).step_by(128) {
        for l in 0..32 {
            let is = l / 16;
            let d1 = d * sc[is] as i8 as f32;
            let d2 = d * sc[is + 2] as i8 as f32;
            let d3 = d * sc[is + 4] as i8 as f32;
            let d4 = d * sc[is + 6] as i8 as f32;
            let q1 = (((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f32;
            let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
            let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
            let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
            out[j + l] = d1 * q1;
            out[j + l + 32] = d2 * q2;
            out[j + l + 64] = d3 * q3;
            out[j + l + 96] = d4 * q4;
        }
        ql = &ql[64..]; qh = &qh[32..]; sc = &sc[8..];
    }
}

/// Fused dequant-dot for one Q4_0 row (in_dim multiple of 32) against x.
pub fn matvec_q4_0_row(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), x.len() / 32 * 18);
    let mut acc = 0.0f32;
    let mut tmp = [0f32; 32];
    for (bi, blk) in row.chunks_exact(18).enumerate() {
        dequant_q4_0(blk, &mut tmp);
        let xs = &x[bi * 32..bi * 32 + 32];
        for i in 0..32 { acc += tmp[i] * xs[i]; }
    }
    acc
}

/// Dequantize a whole Q6_K row into `out` (in_dim multiple of 256).
pub fn dequant_q6_k_row(row: &[u8], out: &mut [f32]) {
    debug_assert_eq!(row.len(), out.len() / 256 * 210);
    for (bi, blk) in row.chunks_exact(210).enumerate() {
        dequant_q6_k(blk, &mut out[bi * 256..bi * 256 + 256]);
    }
}

// ---------- ops ----------

/// Gemma RMSNorm as llama.cpp applies it to GGUF weights: normalize, then
/// multiply by the stored weight directly (the converter bakes the +1 in).
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
}

/// RoPE frequencies for one layer kind: theta^(-2i/dim), i in 0..dim/2.
pub fn rope_freqs(theta: f64, dim: usize) -> Vec<f32> {
    (0..dim / 2).map(|i| (theta.powf(-2.0 * i as f64 / dim as f64)) as f32).collect()
}

/// Apply RoPE in place to one head vector at position `pos` (interleaved pairs,
/// llama.cpp's default rope type for gemma: pairs (2i, 2i+1)).
pub fn rope_apply(v: &mut [f32], freqs: &[f32], pos: usize) {
    for i in 0..freqs.len() {
        let ang = pos as f32 * freqs[i];
        let (s, c) = (ang.sin(), ang.cos());
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

/// TEMP DEBUG: RoPE convention variants selected by GEMMA_ROPE:
/// interleaved (default, = rope_apply) | neox (pairs (i, i+dim/2)) |
/// interleaved_neg / neox_neg (angle sign flipped).
pub fn rope_apply_mode(v: &mut [f32], freqs: &[f32], pos: usize, mode: &str) {
    let half = v.len() / 2;
    let neg = mode.ends_with("_neg");
    for i in 0..freqs.len() {
        let mut ang = pos as f32 * freqs[i];
        if neg { ang = -ang; }
        let (s, c) = (ang.sin(), ang.cos());
        if mode.starts_with("neox") {
            let (a, b) = (v[i], v[i + half]);
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        } else {
            let (a, b) = (v[2 * i], v[2 * i + 1]);
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = a * s + b * c;
        }
    }
}

pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// TEMP DEBUG: exact-erf GELU (Abramowitz-Stegun erf, ~1e-7 accurate).
pub fn gelu_erf(x: f32) -> f32 {
    let z = (x / std::f32::consts::SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741
        + t * (-1.453_152_027 + t * 1.061_405_429))));
    let e = 1.0 - poly * (-z * z).exp();
    0.5 * x * (1.0 + if x < 0.0 { -e } else { e })
}

/// Final logit softcapping: cap * tanh(x / cap).
pub fn softcap(x: f32, cap: f32) -> f32 {
    if cap <= 0.0 { x } else { cap * (x / cap).tanh() }
}

// ---------- model + forward ----------

use crate::gguf::TensorInfo;
use rayon::prelude::*;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

/// Cached byte range + shape of one tensor (hot-path lookup; the header's
/// tensor() is a linear scan over ~667 entries).
struct TensorLoc { start: usize, len: usize, dtype: u32, dims: [u64; 2] }

/// Per-layer weights and tensor names resolved once at load (SPEED phase 2
/// Lever 3): the forward used to re-read every norm vector, re-format every
/// tensor name, and re-scan the header on every token.
struct LayerWeights {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    los: f32,
    q_name: String,
    k_name: String,
    v_name: String,
    o_name: String,
    gate_name: String,
    up_name: String,
    down_name: String,
}

/// Debug toggles resolved ONCE at startup (Lever 3): the forward used to
/// re-read ~15 environment variables per layer per token.
pub struct Toggles {
    pub trace: bool,
    pub emb_off: bool,
    pub los_mode: String,
    pub qk_mode: String,
    pub rope_mode: String,
    pub vk_mode: String,
    pub vnorm_off: bool,
    pub attn_abs: Option<f32>,
    pub attn_mult: Option<f32>,
    pub acap: Option<f32>,
    pub post_mode: String,
    pub norm_swap: bool,
    pub act_mode: String,
}

pub fn toggles() -> &'static Toggles {
    static T: std::sync::OnceLock<Toggles> = std::sync::OnceLock::new();
    T.get_or_init(|| Toggles {
        trace: std::env::var_os("GEMMA_TRACE").is_some(),
        emb_off: std::env::var("GEMMA_EMBSCALE").map(|v| v == "off").unwrap_or(false),
        los_mode: std::env::var("GEMMA_LOS").unwrap_or_else(|_| "end".to_string()),
        qk_mode: std::env::var("GEMMA_QKNORM").unwrap_or_else(|_| "on".to_string()),
        rope_mode: std::env::var("GEMMA_ROPE").unwrap_or_else(|_| "neox".to_string()),
        vk_mode: std::env::var("GEMMA_VK").unwrap_or_else(|_| "raw".to_string()),
        vnorm_off: std::env::var("GEMMA_VNORM").map(|s| s == "off").unwrap_or(false),
        attn_abs: std::env::var("GEMMA_ATTNSCALE").ok().and_then(|s| s.parse().ok()),
        attn_mult: std::env::var("GEMMA_ASCALE").ok().and_then(|s| s.parse().ok()),
        acap: std::env::var("GEMMA_ACAP").ok().and_then(|s| s.parse().ok()).filter(|c: &f32| *c > 0.0),
        post_mode: std::env::var("GEMMA_POSTNORM").unwrap_or_else(|_| "in".to_string()),
        norm_swap: std::env::var("GEMMA_NORMSWAP").map(|v| v == "1").unwrap_or(false),
        act_mode: std::env::var("GEMMA_ACT").unwrap_or_else(|_| "geglu".to_string()),
    })
}

pub struct GemmaModel {
    pub cfg: GemmaConfig,
    header: TypedHeader,
    ptr: *mut libc::c_void,
    len: usize,
    tloc: std::collections::HashMap<String, TensorLoc>,
    layers_w: Vec<LayerWeights>,
    output_norm_w: Vec<f32>,
    gfreqs: Vec<f32>,
    swa_freqs: Vec<f32>,
    embed_scale: f32,
}
// The mapping is read-only and tensors are read concurrently; sends are fine.
unsafe impl Send for GemmaModel {}
unsafe impl Sync for GemmaModel {}

fn dtype_bytes(dtype: u32, elems: u64) -> usize {
    match dtype {
        0 => elems as usize * 4,          // F32
        1 => elems as usize * 2,          // F16
        2 => (elems as usize / 32) * 18,  // Q4_0
        14 => (elems as usize / 256) * 210, // Q6_K
        _ => panic!("unsupported dtype {dtype}"),
    }
}

impl GemmaModel {
    pub fn load(path: &str) -> GemmaModel {
        let f = File::open(path).expect("open model");
        let len = f.metadata().expect("stat").len() as usize;
        #[cfg(unix)]
        let ptr = unsafe {
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0);
            assert!(p != libc::MAP_FAILED, "mmap {path}");
            p
        };
        #[cfg(windows)]
        let ptr = unsafe {
            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileMappingW(h: *mut libc::c_void, a: *const libc::c_void, p: u32, hi: u32, lo: u32, n: *const u16) -> *mut libc::c_void;
                fn MapViewOfFile(h: *mut libc::c_void, acc: u32, hi: u32, lo: u32, n: usize) -> *mut libc::c_void;
            }
            let mapping = CreateFileMappingW(f.as_raw_handle() as *mut libc::c_void, std::ptr::null(), 0x02, 0, 0, std::ptr::null());
            assert!(!mapping.is_null(), "CreateFileMappingW {path}");
            let p = MapViewOfFile(mapping, 0x0004, 0, 0, len);
            assert!(!p.is_null(), "MapViewOfFile {path}");
            p
        };
        let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
        let mut cur = std::io::Cursor::new(&data[..usize::min(len, 64 * 1024 * 1024)]);
        let header = crate::gguf::parse_typed(&mut cur).expect("parse gguf header");
        let cfg = GemmaConfig::from_header(&header).expect("gemma4 config");
        let mut m = GemmaModel { cfg, header, ptr, len,
            tloc: std::collections::HashMap::new(), layers_w: Vec::new(),
            output_norm_w: Vec::new(), gfreqs: Vec::new(), swa_freqs: Vec::new(),
            embed_scale: 0.0 };
        m.build_caches();
        m
    }

    /// Resolve everything the hot loop needs, once (Lever 3).
    fn build_caches(&mut self) {
        for t in &self.header.tensors {
            let elems: u64 = t.dims.iter().product();
            let n = dtype_bytes(t.dtype, elems);
            let start = (self.header.data_start + t.offset) as usize;
            let mut dims = [0u64; 2];
            for (i, d) in t.dims.iter().take(2).enumerate() { dims[i] = *d; }
            self.tloc.insert(t.name.clone(), TensorLoc { start, len: n, dtype: t.dtype, dims });
        }
        self.embed_scale = (self.cfg.hidden as f32).sqrt();
        self.output_norm_w = self.vec_f32("output_norm.weight");
        self.gfreqs = self.global_rope_freqs();
        self.swa_freqs = rope_freqs(self.cfg.rope_theta_swa, self.cfg.head_dim_swa);
        // GEMMA_QKNORM=plus1 semantics, baked into the cached weights.
        let plus1 = toggles().qk_mode == "plus1";
        let adj = |v: Vec<f32>| if plus1 { v.iter().map(|w| w + 1.0).collect::<Vec<f32>>() } else { v };
        for l in 0..self.cfg.layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            self.layers_w.push(LayerWeights {
                attn_norm: self.vec_f32(&p("attn_norm.weight")),
                q_norm: adj(self.vec_f32(&p("attn_q_norm.weight"))),
                k_norm: adj(self.vec_f32(&p("attn_k_norm.weight"))),
                post_attn_norm: self.vec_f32(&p("post_attention_norm.weight")),
                ffn_norm: self.vec_f32(&p("ffn_norm.weight")),
                post_ffw_norm: self.vec_f32(&p("post_ffw_norm.weight")),
                los: self.vec_f32(&p("layer_output_scale.weight"))[0],
                q_name: p("attn_q.weight"),
                k_name: p("attn_k.weight"),
                v_name: p("attn_v.weight"),
                o_name: p("attn_output.weight"),
                gate_name: p("ffn_gate.weight"),
                up_name: p("ffn_up.weight"),
                down_name: p("ffn_down.weight"),
            });
        }
    }

    /// Hot-path tensor accessor backed by the load-time location map:
    /// (bytes, dtype, dim0, dim1).
    fn raw(&self, name: &str) -> (&[u8], u32, usize, usize) {
        let loc = self.tloc.get(name).unwrap_or_else(|| panic!("tensor {name}"));
        (&self.bytes()[loc.start..loc.start + loc.len], loc.dtype,
         loc.dims[0] as usize, loc.dims[1] as usize)
    }

    fn bytes(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) } }

    pub fn tensor_bytes(&self, name: &str) -> &[u8] {
        let t = self.header.tensor(name).unwrap_or_else(|| panic!("tensor {name}"));
        let elems: u64 = t.dims.iter().product();
        let n = dtype_bytes(t.dtype, elems);
        let start = (self.header.data_start + t.offset) as usize;
        &self.bytes()[start..start + n]
    }

    pub fn tensor_info(&self, name: &str) -> &TensorInfo {
        self.header.tensor(name).unwrap_or_else(|| panic!("tensor {name}"))
    }

    /// F32 vector tensor (norms, scales) copied out.
    pub fn vec_f32(&self, name: &str) -> Vec<f32> {
        let t = self.tensor_info(name);
        assert_eq!(t.dtype, 0, "{name} not F32");
        self.tensor_bytes(name).chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// out = W x, W is a GGUF 2D tensor with dims [in, out].
    pub fn matvec(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let t = std::time::Instant::now();
        let y = self.matvec_impl(name, x);
        matvec_add(t.elapsed().as_secs_f64() * 1e3);
        y
    }

    fn matvec_impl(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let (raw, dtype, inn, out) = self.raw(name);
        assert_eq!(x.len(), inn, "{name} input width");
        #[cfg(target_os = "macos")]
        if metal_enabled() {
            if dtype == 2 {
                if let Some(y) = metal_q4::matvec(self.ptr as *const u8, self.len,
                                                  raw.as_ptr(), raw.len(), inn, out, x) {
                    return y;
                }
            } else if dtype == 14 {
                if let Some(y) = metal_q4::matvec_q6k(self.ptr as *const u8, self.len,
                                                      raw.as_ptr(), raw.len(), inn, out, x) {
                    return y;
                }
            }
        }
        #[cfg(feature = "gpu")]
        if crate::gpu::enabled() {
            if dtype == 2 {
                if let Some(y) = crate::gpu::matvec_q4_0(name, raw, inn, out, x) {
                    return y;
                }
            } else if dtype == 14 {
                if let Some(y) = crate::gpu::matvec_q6_k(name, raw, inn, out, x) {
                    return y;
                }
            }
        }
        let mut y = vec![0f32; out];
        match dtype {
            2 => { // Q4_0
                let row = inn / 32 * 18;
                y.par_iter_mut().enumerate().for_each(|(r, o)| {
                    *o = matvec_q4_0_row(&raw[r * row..(r + 1) * row], x);
                });
            }
            14 => { // Q6_K: dequant the row, then dot
                let row = inn / 256 * 210;
                y.par_iter_mut().enumerate().for_each(|(r, o)| {
                    let mut w = vec![0f32; inn];
                    dequant_q6_k_row(&raw[r * row..(r + 1) * row], &mut w);
                    *o = w.iter().zip(x).map(|(a, b)| a * b).sum();
                });
            }
            0 => { // F32
                y.par_iter_mut().enumerate().for_each(|(r, o)| {
                    let w = &raw[r * inn * 4..(r + 1) * inn * 4];
                    *o = w.chunks_exact(4).zip(x)
                        .map(|(c, b)| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * b).sum();
                });
            }
            _ => panic!("matvec dtype {dtype} for {name}"),
        }
        y
    }

    /// Batched matvec: several weight tensors against the SAME input `x`.
    /// Under Metal with all-Q4_0 inputs this is ONE command buffer and one
    /// commit+wait for the whole group (the dispatch-batching lever);
    /// otherwise it falls back to one `matvec` per tensor.
    pub fn matvec_multi(&self, names: &[&str], x: &[f32]) -> Vec<Vec<f32>> {
        let t = std::time::Instant::now();
        let ys = self.matvec_multi_impl(names, x);
        matvec_add(t.elapsed().as_secs_f64() * 1e3);
        ys
    }

    fn matvec_multi_impl(&self, names: &[&str], x: &[f32]) -> Vec<Vec<f32>> {
        #[cfg(target_os = "macos")]
        {
            if metal_enabled() {
                let mut reqs = Vec::with_capacity(names.len());
                let mut ok = true;
                for n in names {
                    let (raw, dtype, inn, out) = self.raw(n);
                    if dtype != 2 || inn != x.len() { ok = false; break; }
                    reqs.push(metal_q4::BatchReq {
                        wptr: raw.as_ptr(), wlen: raw.len(), inn, out,
                    });
                }
                if ok {
                    if let Some(ys) = metal_q4::matvec_batch_q4(&reqs, x) { return ys; }
                }
            }
        }
        #[cfg(feature = "gpu")]
        {
            if crate::gpu::enabled() {
                let mut reqs: Vec<(&str, &[u8], usize, usize, u32)> = Vec::with_capacity(names.len());
                let mut ok = true;
                for n in names {
                    let (raw, dtype, inn, out) = self.raw(n);
                    let kind = match dtype {
                        2 => 0u32,
                        14 => 1u32,
                        _ => {
                            ok = false;
                            break;
                        }
                    };
                    if inn != x.len() {
                        ok = false;
                        break;
                    }
                    reqs.push((*n, raw, inn, out, kind));
                }
                if ok {
                    if let Some(ys) = crate::gpu::matvec_batch(&reqs, x) {
                        return ys;
                    }
                }
            }
        }
        names.iter().map(|n| self.matvec_impl(n, x)).collect()
    }

    /// Greedy lm_head via GPU argmax (Deck Round 5, opt-in
    /// UNDERKEEL_GPU_ARGMAX=1): the head matvec runs as usual, but
    /// the logits stay on the GPU and only the winning index comes
    /// back — no 1 MB readback, no CPU softcap, no CPU scan. Exact
    /// for greedy (the softcap is monotonic; the GPU reduction
    /// compares the same f32 logits). None declines to the
    /// full-logits path.
    #[cfg(feature = "gpu")]
    pub fn head_argmax(&self, xn: &[f32]) -> Option<u32> {
        if !crate::gpu::enabled() || !crate::gpu::argmax_enabled() {
            return None;
        }
        let (raw, dtype, inn, out) = self.raw("token_embd.weight");
        if dtype != 14 || xn.len() != inn {
            return None;
        }
        let t = std::time::Instant::now();
        let r = crate::gpu::matvec_q6_k_argmax("token_embd.weight", raw, inn, out, xn);
        if r.is_some() {
            matvec_add(t.elapsed().as_secs_f64() * 1e3);
        }
        r
    }

    /// The embedding scale applied to embed_row output in forward
    /// (sqrt(hidden) unless a debug toggle overrides it there).
    pub fn embed_scale(&self) -> f32 {
        self.embed_scale
    }

    /// One embedding row (token_embd is Q6_K, tied with the lm_head).
    pub fn embed_row(&self, token: u32) -> Vec<f32> {
        let (raw, dtype, inn, _) = self.raw("token_embd.weight");
        let mut w = vec![0f32; inn];
        match dtype {
            14 => { let row = inn / 256 * 210; dequant_q6_k_row(&raw[token as usize * row..(token as usize + 1) * row], &mut w); }
            0 => { let s = &raw[token as usize * inn * 4..(token as usize + 1) * inn * 4];
                   for i in 0..inn { w[i] = f32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]); } }
            _ => panic!("embed dtype {dtype}"),
        }
        w
    }

    /// Global-layer rope table: theta powers divided by the file's rope_freqs
    /// factors. rope_freqs[0..64] = 1.0 (first 128 dims rotate fully);
    /// rope_freqs[64..] = ~1e30, which zeroes the remaining pairs' rotation —
    /// a partial-RoPE encoding (verified from the file 2026-11-29).
    pub fn global_rope_freqs(&self) -> Vec<f32> {
        let base = rope_freqs(self.cfg.rope_theta, self.cfg.head_dim);
        if let Some(_) = self.header.tensor("rope_freqs.weight") {
            let fac = self.vec_f32("rope_freqs.weight");
            return base.iter().zip(fac.iter()).map(|(b, f)| if *f > 1e29 { 0.0 } else { b / f }).collect();
        }
        base
    }
}

// ---------- Metal matvec (macOS only, env-gated GEMMA_METAL=1) ----------
// GPU path for the dense matvecs (Q4_0 blocks and the Q6_K lm_head). Each
// weight tensor is staged once into an allocated MTLBuffer (file-backed
// zero-copy buffers pay a steady per-dispatch page cost — Runs 12-13).
// Q4_0 summation mirrors the CPU order as closely as a parallel reduction
// allows: each thread reduces one 32-value block sequentially with the
// same op order as matvec_q4_0_row, then thread 0 sums the per-block
// partials in block order. Q6_K uses a simd_sum reduction. Correctness is
// enforced by the token-exactness gate, not assumed.
#[cfg(target_os = "macos")]
pub(crate) mod metal_q4 {
    use metal::*;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    // Q4_0 kernel: one thread per 32-value block over the raw GGUF layout in
    // a staged buffer, per-block partials summed by thread 0 in block order.
    // (SPEED phase 2 Levers 4a/4b tried a widened strided kernel and a
    // repacked scale/quant layout; both measured SLOWER on this machine —
    // see the experiment log — so this original shape stands.)
    pub(crate) const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params { ulong base_off; uint blocks; };
kernel void matvec_q4_0(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params& prm [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint g [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]])
{
    threadgroup float partials[512];
    float acc = 0.0f;
    if (g < prm.blocks) {
        device const uchar* blk = w + prm.base_off + ulong(row) * ulong(prm.blocks) * 18ul + ulong(g) * 18ul;
        float d = float(*(device const half*)blk);
        device const float* xs = x + g * 32;
        for (uint i = 0; i < 16; i++) {
            float q = float(blk[2 + i] & 0x0f) - 8.0f;
            acc += (q * d) * xs[i];
        }
        for (uint i = 0; i < 16; i++) {
            float q = float(blk[2 + i] >> 4) - 8.0f;
            acc += (q * d) * xs[i + 16];
        }
    }
    partials[g] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float s = 0.0f;
        for (uint i = 0; i < nthreads; i++) s += partials[i];
        y[row] = s;
    }
}
"#;

    // Q4_0 matvec v2 (SPEED phase 4): simdgroup-cooperative kernel on the
    // RAW GGUF layout, following the structure of ggml's mul_mv for
    // block-32 quants (llama.cpp ggml-metal), reimplemented in our MSL.
    // Threadgroup = 2 simdgroups; each simdgroup owns 4 rows; each thread
    // owns half a block (16 of 32 values: elements il..il+7 plus their
    // high-nibble twins il+16..il+23, il = (lane%2)*8) and strides blocks
    // by 16 (block slot ix = lane/2). The activation slice is loaded once
    // per block into registers and reused for all 4 rows, with the nibble
    // place values folded into the activations as exact power-of-two
    // prescales (1, 1/256, 1/16, 1/4096), so the weight side needs only
    // AND masks on ushort loads; the -8 offset is corrected once per
    // block from the slice sum (sum(q-8)*y = sum(q*y) - 8*sum(y)). One
    // simd_sum per row at the end. No layout change, no repacking (the
    // phase-2 constraints). Requires out % 8 == 0; callers fall back to
    // the v1 kernel otherwise.
    pub(crate) const MSL_Q4V2: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params2 { ulong base_off; uint blocks; uint out_rows; };
inline float q4v2_dot(device const uchar* blk, float sumy, thread const float* yl, uint il) {
    float d = float(*(device const half*)blk);
    device const ushort* qs = (device const ushort*)(blk + 2) + il / 2;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = 0; i < 8; i += 2) {
        uint u = qs[i / 2];
        a0 += yl[i]     * float(u & 0x000Fu)
            + yl[i + 1] * float(u & 0x0F00u);
        a1 += yl[i + 8] * float(u & 0x00F0u)
            + yl[i + 9] * float(u & 0xF000u);
    }
    return d * (sumy * -8.0f + a0 + a1);
}
kernel void matvec_q4_0_v2(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params2& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane / 2;
    const uint il = (lane % 2) * 8;
    const ulong row_bytes = ulong(prm.blocks) * 18ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.blocks; ib += 16) {
        device const float* yb = x + ib * 32 + il;
        float yl[16];
        float sumy = 0.0f;
        for (uint i = 0; i < 8; i += 2) {
            sumy += yb[i] + yb[i + 1];
            yl[i]     = yb[i];
            yl[i + 1] = yb[i + 1] * 0.00390625f;
            sumy += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16] * 0.0625f;
            yl[i + 9] = yb[i + 17] * 0.000244140625f;
        }
        device const uchar* blk = rows + ulong(ib) * 18ul;
        s0 += q4v2_dot(blk, sumy, yl, il);
        s1 += q4v2_dot(blk + row_bytes, sumy, yl, il);
        s2 += q4v2_dot(blk + 2 * row_bytes, sumy, yl, il);
        s3 += q4v2_dot(blk + 3 * row_bytes, sumy, yl, il);
    }
    float t0 = simd_sum(s0);
    float t1 = simd_sum(s1);
    float t2 = simd_sum(s2);
    float t3 = simd_sum(s3);
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
        if (first_row + 2 < prm.out_rows) y[first_row + 2] = t2;
        if (first_row + 3 < prm.out_rows) y[first_row + 3] = t3;
    }
}
"#;

    // Q4_0 matvec v3 (SPEED round 4, 2026-11-30): a faithful re-port
    // of the CURRENT ggml-metal mul_vec_q_n_f32_impl +
    // block_q4_0 dot. Our v2 (phase 4) already ported an older
    // ggml revision — same lane mapping (ix = lane/2 blocks,
    // il = (lane%2)*8 half-block), same prescaled activations
    // (1, 1/256, 1/16, 1/4096), same -8*sumy fold. What the current
    // ggml source has that v2 does not: FOUR independent dot
    // accumulators (one per ushort mask term) instead of two, and
    // the activation sum kept as two half sums. That accumulator
    // split is the entire structural delta; the bench arbitrates
    // whether it is the missing ~13-16% (ggml 171.8 GB/s at the
    // suite shape vs v2's ~148-157). RAW GGUF layout, float
    // accumulation throughout. Requires out % 8 == 0.
    pub(crate) const MSL_Q4V3: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params2v3 { ulong base_off; uint blocks; uint out_rows; };
inline float q4v3_dot(device const uchar* blk, float sumy, thread const float* yl, uint il) {
    float d = float(*(device const half*)blk);
    device const ushort* qs = (device const ushort*)(blk + 2) + il / 2;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; i += 2) {
        uint u = qs[i / 2];
        acc0 += yl[i]     * float(u & 0x000Fu);
        acc1 += yl[i + 1] * float(u & 0x0F00u);
        acc2 += yl[i + 8] * float(u & 0x00F0u);
        acc3 += yl[i + 9] * float(u & 0xF000u);
    }
    return d * (sumy * -8.0f + acc0 + acc1 + acc2 + acc3);
}
kernel void matvec_q4_0_v3(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params2v3& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane / 2;
    const uint il = (lane % 2) * 8;
    const ulong row_bytes = ulong(prm.blocks) * 18ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.blocks; ib += 16) {
        device const float* yb = x + ib * 32 + il;
        float yl[16];
        float sumy0 = 0.0f, sumy1 = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; i += 2) {
            sumy0 += yb[i] + yb[i + 1];
            yl[i]     = yb[i];
            yl[i + 1] = yb[i + 1] * 0.00390625f;
            sumy1 += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16] * 0.0625f;
            yl[i + 9] = yb[i + 17] * 0.000244140625f;
        }
        float sumy = sumy0 + sumy1;
        device const uchar* blk = rows + ulong(ib) * 18ul;
        s0 += q4v3_dot(blk, sumy, yl, il);
        s1 += q4v3_dot(blk + row_bytes, sumy, yl, il);
        s2 += q4v3_dot(blk + 2 * row_bytes, sumy, yl, il);
        s3 += q4v3_dot(blk + 3 * row_bytes, sumy, yl, il);
    }
    float t0 = simd_sum(s0);
    float t1 = simd_sum(s1);
    float t2 = simd_sum(s2);
    float t3 = simd_sum(s3);
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
        if (first_row + 2 < prm.out_rows) y[first_row + 2] = t2;
        if (first_row + 3 < prm.out_rows) y[first_row + 3] = t3;
    }
}
"#;

    // Q6_K matvec (the tied lm_head: 262,144 rows x 3,840). SPEED phase 2
    // Lever 2 rewrite: one THREADGROUP per row, 256 threads; thread e owns
    // within-block element e for every block, so the dequant index mapping
    // (hf/g4/l, ql/qh/scale offsets) is computed ONCE per thread instead of
    // per element per block with div/mod (the original thread-per-row kernel
    // ran 0.83 GB at ~5 GB/s: ~165 ms per lm_head dispatch). Partials are
    // reduced with simd_sum across the 8 simdgroups, then thread 0 writes.
    // The value expression keeps the CPU's (d * sc) * (code - 32) shape.
    pub(crate) const MSL_Q6K: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6 { ulong base_off; uint blocks; };
kernel void matvec_q6_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6& prm [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint e [[thread_position_in_threadgroup]])
{
    uint hf = e / 128;
    uint r = e % 128;
    uint g4 = r / 32;
    uint l = r % 32;
    uint ql_off = hf * 64 + l + ((g4 == 1 || g4 == 3) ? 32u : 0u);
    bool low_nib = g4 < 2;
    uint qh_off = hf * 32 + l;
    uint qh_shift = g4 * 2;
    uint sc_off = hf * 8 + (l / 16) + g4 * 2;
    device const uchar* rp = w + prm.base_off + ulong(row) * ulong(prm.blocks) * 210ul;
    float acc = 0.0f;
    for (uint b = 0; b < prm.blocks; b++) {
        device const uchar* blk = rp + b * 210;
        uint qlb = blk[ql_off];
        uint nib = low_nib ? (qlb & 0x0f) : (qlb >> 4);
        uint code = nib | (((blk[128 + qh_off] >> qh_shift) & 3u) << 4);
        float d = float(*(device const half*)(blk + 208));
        float s = d * float(((device const char*)(blk + 192))[sc_off]);
        acc += (s * (float(code) - 32.0f)) * x[b * 256 + e];
    }
    threadgroup float sp[8];
    float sg = simd_sum(acc);
    if (e % 32 == 0) sp[e / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        float s = 0.0f;
        for (uint i = 0; i < 8; i++) s += sp[i];
        y[row] = s;
    }
}
"#;

    // Q6_K matvec v2 (SPEED phase 5): simdgroup-cooperative kernel on the
    // RAW GGUF layout, in the style of matvec_q4_0_v2. Threadgroup = 2
    // simdgroups; each simdgroup owns 4 rows; lane l owns column l of
    // every 256-element block: for each half (ql at +j*64, qh at +128+j*32,
    // scales at +192+j*8) it reads ql[l], ql[l+32], qh[l] and forms the
    // four 6-bit codes for elements {l, l+32, l+64, l+96} + j*128, whose
    // scales are sc[is], sc[is+2], sc[is+4], sc[is+6] with is = l/16
    // (exactly the CPU dequant_q6_k mapping). The lane's 8 activations
    // per block are loaded once into registers and reused for all 4
    // rows; per-row scales differ, so (d * sc) is applied per row. One
    // simd_sum per row at the end. Optional epilogue: when cap > 0 the
    // write applies the final-logit softcap (cap * tanh(x / cap), tanh
    // argument clamped to +-15 — bit-identical in f32 since tanh has
    // saturated to +-1 well below 15, and it avoids the MSL fast-math
    // tanh NaN at large arguments found in phase 3). Requires
    // out % 8 == 0; callers fall back to the phase-2 kernel otherwise.
    pub(crate) const MSL_Q6KV2: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6v2 { ulong base_off; uint blocks; uint out_rows; float cap; uint sg_per_tg; };
inline float q6k_half(device const uchar* blk, uint l, uint hf, float d, thread const float* xl) {
    device const uchar* ql = blk + hf * 64;
    device const uchar* qh = blk + 128 + hf * 32;
    device const char* sc = (device const char*)(blk + 192 + hf * 8);
    uint is = l >> 4;
    float ds0 = d * float(sc[is]);
    float ds1 = d * float(sc[is + 2]);
    float ds2 = d * float(sc[is + 4]);
    float ds3 = d * float(sc[is + 6]);
    uint A = ql[l];
    uint B = ql[l + 32];
    uint H = qh[l];
    float c0 = float((A & 0x0Fu) | ((H & 3u) << 4)) - 32.0f;
    float c1 = float((B & 0x0Fu) | (((H >> 2) & 3u) << 4)) - 32.0f;
    float c2 = float((A >> 4) | (((H >> 4) & 3u) << 4)) - 32.0f;
    float c3 = float((B >> 4) | (((H >> 6) & 3u) << 4)) - 32.0f;
    uint o = hf * 4;
    return (ds0 * c0) * xl[o] + (ds1 * c1) * xl[o + 1]
         + (ds2 * c2) * xl[o + 2] + (ds3 * c3) * xl[o + 3];
}
inline float q6k_rowblk(device const uchar* blk, uint l, thread const float* xl) {
    // One row, one 256-element block: the f16 super-scale loads once
    // for both halves (SPEED phase 5 polish).
    float d = float(*(device const half*)(blk + 208));
    return q6k_half(blk, l, 0, d, xl) + q6k_half(blk, l, 1, d, xl);
}
kernel void matvec_q6_k_v2(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6v2& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * prm.sg_per_tg + sg) * 4;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0; b < prm.blocks; b++) {
        device const float* xb = x + b * 256 + lane;
        float xl[8];
        xl[0] = xb[0];   xl[1] = xb[32];  xl[2] = xb[64];  xl[3] = xb[96];
        xl[4] = xb[128]; xl[5] = xb[160]; xl[6] = xb[192]; xl[7] = xb[224];
        device const uchar* blk = rows + ulong(b) * 210ul;
        s0 += q6k_rowblk(blk, lane, xl);
        s1 += q6k_rowblk(blk + row_bytes, lane, xl);
        s2 += q6k_rowblk(blk + 2 * row_bytes, lane, xl);
        s3 += q6k_rowblk(blk + 3 * row_bytes, lane, xl);
    }
    float t0 = simd_sum(s0);
    float t1 = simd_sum(s1);
    float t2 = simd_sum(s2);
    float t3 = simd_sum(s3);
    if (prm.cap > 0.0f) {
        t0 = prm.cap * tanh(clamp(t0 / prm.cap, -15.0f, 15.0f));
        t1 = prm.cap * tanh(clamp(t1 / prm.cap, -15.0f, 15.0f));
        t2 = prm.cap * tanh(clamp(t2 / prm.cap, -15.0f, 15.0f));
        t3 = prm.cap * tanh(clamp(t3 / prm.cap, -15.0f, 15.0f));
    }
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
        if (first_row + 2 < prm.out_rows) y[first_row + 2] = t2;
        if (first_row + 3 < prm.out_rows) y[first_row + 3] = t3;
    }
}
"#;

    // Q6_K matvec v3 (GEMMA GAP phase, step 3): ushort-load mapping on
    // the RAW GGUF layout. Lane l owns the ql byte pair o = 2*l within
    // each half's 64-byte ql region: ONE ushort load yields the nibbles
    // for elements {i1, i1+1, i1+64, i1+65} of the half, where
    // i1 = (o & 31) + 32*(o >> 5) (byte o's low nibble is element i1,
    // its high nibble element i1+64; byte o+1 covers i1+1 / i1+65).
    // ONE ushort qh load (bytes i1&31, i1&31+1) yields all four 2-bit
    // high fields (bit shifts 2*(i1/32) and 2*(i1/32)+4). The two
    // sub-block scales (i1/16 and i1/16+4 within the half) are char
    // loads; the four activations are two float2 loads (i1 is even,
    // so both are 8-byte aligned). Per row-block the lane issues 9
    // loads for its 8 elements (vs v2's 15 byte loads); the float2
    // activations load once per block and are shared by all rows the
    // simdgroup owns. The 210-byte block stride makes wider weight
    // loads unsafe (only even alignment is guaranteed), hence ushort
    // is the widest safe unit. Element -> (code, scale) pairing is
    // exactly the CPU dequant_q6_k mapping; only the accumulation
    // order differs from v2 (gate-arbitrated, as before). Two entry
    // points: R=4 rows per simdgroup (matvec_q6_k_v3) and R=2
    // (matvec_q6_k_v3r, ggml's mul_mv_q6_K row mapping). Softcap
    // epilogue identical to v2.
    pub(crate) const MSL_Q6KV3: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6v3 { ulong base_off; uint blocks; uint out_rows; float cap; uint sg_per_tg; };
inline float q6k_v3_half(device const uchar* blk, uint hf, uint o, uint i1, float d,
                         float2 xa, float2 xb) {
    uint U = uint(*(device const ushort*)(blk + hf * 64 + o));
    uint H = uint(*(device const ushort*)(blk + 128 + hf * 32 + (i1 & 31u)));
    device const char* scp = (device const char*)(blk + 192 + hf * 8);
    uint j = i1 >> 4;
    float dsA = d * float(scp[j]);
    float dsB = d * float(scp[j + 4]);
    uint b0 = U & 0xFFu, b1 = U >> 8;
    uint h0 = H & 0xFFu, h1 = H >> 8;
    uint s = (o >> 5) * 2u;
    float c0 = float((b0 & 0x0Fu) | (((h0 >> s) & 3u) << 4)) - 32.0f;
    float c1 = float((b1 & 0x0Fu) | (((h1 >> s) & 3u) << 4)) - 32.0f;
    float c2 = float((b0 >> 4) | (((h0 >> (s + 4u)) & 3u) << 4)) - 32.0f;
    float c3 = float((b1 >> 4) | (((h1 >> (s + 4u)) & 3u) << 4)) - 32.0f;
    return (dsA * c0) * xa.x + (dsA * c1) * xa.y
         + (dsB * c2) * xb.x + (dsB * c3) * xb.y;
}
#define Q6K_V3_KERNEL(NAME, R) \
kernel void NAME( \
    device const uchar* w [[buffer(0)]], \
    device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]], \
    constant Params6v3& prm [[buffer(3)]], \
    uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    const uint first_row = (tg * prm.sg_per_tg + sg) * R; \
    const ulong row_bytes = ulong(prm.blocks) * 210ul; \
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes; \
    const uint o = lane * 2u; \
    const uint i1 = (o & 31u) + 32u * (o >> 5); \
    float s[R]; \
    for (uint r = 0; r < R; r++) s[r] = 0.0f; \
    for (uint b = 0; b < prm.blocks; b++) { \
        device const float* xbp = x + b * 256; \
        float2 xa0 = *(device const float2*)(xbp + i1); \
        float2 xb0 = *(device const float2*)(xbp + i1 + 64); \
        float2 xa1 = *(device const float2*)(xbp + 128 + i1); \
        float2 xb1 = *(device const float2*)(xbp + 128 + i1 + 64); \
        device const uchar* blk = rows + ulong(b) * 210ul; \
        for (uint r = 0; r < R; r++) { \
            device const uchar* rb = blk + ulong(r) * row_bytes; \
            float d = float(*(device const half*)(rb + 208)); \
            s[r] += q6k_v3_half(rb, 0, o, i1, d, xa0, xb0); \
            s[r] += q6k_v3_half(rb, 1, o, i1, d, xa1, xb1); \
        } \
    } \
    for (uint r = 0; r < R; r++) { \
        float t = simd_sum(s[r]); \
        if (prm.cap > 0.0f) t = prm.cap * tanh(clamp(t / prm.cap, -15.0f, 15.0f)); \
        if (lane == 0 && first_row + r < prm.out_rows) y[first_row + r] = t; \
    } \
}
Q6K_V3_KERNEL(matvec_q6_k_v3, 4)
Q6K_V3_KERNEL(matvec_q6_k_v3r, 2)
"#;

    // DIAGNOSTIC discriminator kernels (Grok/Gemini diagnostic sequence,
    // 2026-11-30): decide whether the Q6_K ~114-117 GB/s plateau is the
    // dequant INSTRUCTION MIX or the ACCESS PATTERN / memory-level
    // parallelism. Both use the v2 kernel's exact geometry (threadgroup
    // = 2 simdgroups, 4 rows per simdgroup, lane l owns column l of
    // every 256-element block) and its exact parameter layout.
    //  - matvec_q6_k_mem (below): IDENTICAL loads to v2 per row-block
    //    (ql x2 bytes, qh x1 byte, scales x4 chars, super-scale half,
    //    and the same 8 activation floats per block), but the dequant
    //    math is replaced by a trivial byte sum. If this streams at
    //    DRAM-class rates the pattern is innocent; if it plateaus with
    //    v2, the pattern/MLP is the bound.
    //  - matvec_q6_k_alu (MSL_Q6KALU_EXTRA, appended to MSL_Q6KV2 at
    //    compile time in bench_q6k_disc): the v2 dequant VERBATIM, but
    //    the weight pointer never advances past the first 4 rows, so
    //    the footprint is 4*blocks*210 bytes and stays cache-resident;
    //    DRAM traffic is ~zero and the reported rate uses the VIRTUAL
    //    full-shape byte count — the rate the instruction mix alone
    //    could sustain if fed perfectly.
    pub(crate) const MSL_Q6KDISC: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6mem { ulong base_off; uint blocks; uint out_rows; float cap; uint sg_per_tg; };
inline float q6k_mem_half(device const uchar* blk, uint l, uint hf, float d, thread const float* xl) {
    device const uchar* ql = blk + hf * 64;
    device const uchar* qh = blk + 128 + hf * 32;
    device const char* sc = (device const char*)(blk + 192 + hf * 8);
    uint is = l >> 4;
    float bytesum = float(ql[l]) + float(ql[l + 32]) + float(qh[l])
        + float(sc[is]) + float(sc[is + 2]) + float(sc[is + 4]) + float(sc[is + 6])
        + d;
    uint o = hf * 4;
    float xsum = xl[o] + xl[o + 1] + xl[o + 2] + xl[o + 3];
    return bytesum * xsum * 1e-9f;
}
inline float q6k_mem_rowblk(device const uchar* blk, uint l, thread const float* xl) {
    float d = float(*(device const half*)(blk + 208));
    return q6k_mem_half(blk, l, 0, d, xl) + q6k_mem_half(blk, l, 1, d, xl);
}
kernel void matvec_q6_k_mem(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6mem& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * prm.sg_per_tg + sg) * 4;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0; b < prm.blocks; b++) {
        device const float* xb = x + b * 256 + lane;
        float xl[8];
        xl[0] = xb[0];   xl[1] = xb[32];  xl[2] = xb[64];  xl[3] = xb[96];
        xl[4] = xb[128]; xl[5] = xb[160]; xl[6] = xb[192]; xl[7] = xb[224];
        device const uchar* blk = rows + ulong(b) * 210ul;
        s0 += q6k_mem_rowblk(blk, lane, xl);
        s1 += q6k_mem_rowblk(blk + row_bytes, lane, xl);
        s2 += q6k_mem_rowblk(blk + 2 * row_bytes, lane, xl);
        s3 += q6k_mem_rowblk(blk + 3 * row_bytes, lane, xl);
    }
    float t0 = simd_sum(s0);
    float t1 = simd_sum(s1);
    float t2 = simd_sum(s2);
    float t3 = simd_sum(s3);
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
        if (first_row + 2 < prm.out_rows) y[first_row + 2] = t2;
        if (first_row + 3 < prm.out_rows) y[first_row + 3] = t3;
    }
}
"#;

    // Q6_K matvec v4 (DIAGNOSTIC sequence, 2026-11-30; the Grok/
    // Gemini converged spec): N_R0 = 2 rows per simdgroup (ggml's
    // mul_mv_q6_K mapping; v2 used 4). The arithmetic is restructured
    // around prescaled activations: per block the lane precomputes
    // xh = 16*x and xm = -32*x for its 8 elements (shared by both
    // rows), so each element's contribution factors as
    //   (lo + 16*hi - 32) * x = lo*x + hi*xh + xm
    // with lo/hi the raw code fields — no combined-code conversion,
    // no per-element subtract. Partials p_j accumulate per sub-block
    // slot j and the scale is applied ONCE per slot per block:
    //   sumf += d * (sc0*p0 + sc2*p1 + sc4*p2 + sc6*p3)
    // (the -32 fold rides in xm; summing the lane partials with
    // simd_sum at the end makes this identical to folding via
    // sub-block activation sums, since every lane in a sub-block
    // applies the same scale). Element -> (code, scale) pairing is
    // exactly v2's verified CPU mapping; only arithmetic order and
    // row geometry change. Softcap epilogue identical to v2.
    // Requires out % 4 == 0.
    pub(crate) const MSL_Q6KV4: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6v4 { ulong base_off; uint blocks; uint out_rows; float cap; uint sg_per_tg; };
inline float q6k_v4_half(device const uchar* blk, uint l, uint hf, float d,
                         thread const float* xl, thread const float* xh, thread const float* xm) {
    device const uchar* ql = blk + hf * 64;
    device const uchar* qh = blk + 128 + hf * 32;
    device const char* sc = (device const char*)(blk + 192 + hf * 8);
    uint A = ql[l];
    uint B = ql[l + 32];
    uint H = qh[l];
    uint o = hf * 4;
    float p0 = fma(float(A & 0x0Fu), xl[o],     fma(float(H & 3u),        xh[o],     xm[o]));
    float p1 = fma(float(B & 0x0Fu), xl[o + 1], fma(float((H >> 2) & 3u), xh[o + 1], xm[o + 1]));
    float p2 = fma(float(A >> 4),    xl[o + 2], fma(float((H >> 4) & 3u), xh[o + 2], xm[o + 2]));
    float p3 = fma(float(B >> 4),    xl[o + 3], fma(float(H >> 6),        xh[o + 3], xm[o + 3]));
    uint is = l >> 4;
    return d * fma(float(sc[is]), p0,
               fma(float(sc[is + 2]), p1,
               fma(float(sc[is + 4]), p2,
                   float(sc[is + 6]) * p3)));
}
inline float q6k_v4_rowblk(device const uchar* blk, uint l,
                           thread const float* xl, thread const float* xh, thread const float* xm) {
    float d = float(*(device const half*)(blk + 208));
    return q6k_v4_half(blk, l, 0, d, xl, xh, xm) + q6k_v4_half(blk, l, 1, d, xl, xh, xm);
}
kernel void matvec_q6_k_v4(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6v4& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * prm.sg_per_tg + sg) * 2;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint b = 0; b < prm.blocks; b++) {
        device const float* xb = x + b * 256 + lane;
        float xl[8], xh[8], xm[8];
        xl[0] = xb[0];   xl[1] = xb[32];  xl[2] = xb[64];  xl[3] = xb[96];
        xl[4] = xb[128]; xl[5] = xb[160]; xl[6] = xb[192]; xl[7] = xb[224];
        for (uint i = 0; i < 8; i++) { xh[i] = 16.0f * xl[i]; xm[i] = -32.0f * xl[i]; }
        device const uchar* blk = rows + ulong(b) * 210ul;
        s0 += q6k_v4_rowblk(blk, lane, xl, xh, xm);
        s1 += q6k_v4_rowblk(blk + row_bytes, lane, xl, xh, xm);
    }
    float t0 = simd_sum(s0);
    float t1 = simd_sum(s1);
    if (prm.cap > 0.0f) {
        t0 = prm.cap * tanh(clamp(t0 / prm.cap, -15.0f, 15.0f));
        t1 = prm.cap * tanh(clamp(t1 / prm.cap, -15.0f, 15.0f));
    }
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
    }
}
"#;

    // Q6_K matvec v5 (SPEED round 4, 2026-11-30): a faithful port of
    // ggml-metal's kernel_mul_mv_q6_K_f32_impl LOAD STRUCTURE — the
    // round-3 R2 measurement showed ggml at 164.2 GB/s COLD at the
    // head shape vs our v3's 117.5, so the structure transfers or it
    // doesn't; this is the one honest iteration. Geometry: N_R0 = 2
    // rows per simdgroup; lane pairs (tid = lane/2, ix = lane%2)
    // split the block loop (i = ix; i += 2); each lane owns a
    // CONTIGUOUS 4-element run in each of the four 32-element
    // sub-blocks of one 128-element half (ip = tid/8, il = tid%8,
    // l0 = 4*il): its weight bytes are consecutive (ql[l0..l0+3],
    // ql[l0+32..l0+35], qh[l0..l0+3]) and its activations load as
    // four float4s. Arithmetic is ggml's: raw (code - 32) partials
    // per sub-block in a float4 accumulator, with d and the int8
    // scales applied ONCE per sub-block per block (sums . sc[0],
    // sc[2], sc[4], sc[6] from base is = 8*ip + l0/16). RAW GGUF
    // layout (no repack), float accumulation throughout — no half
    // math anywhere (activations can reach ~600; half accumulation
    // would overflow, Gemini's constraint). Element mapping is
    // exactly the CPU dequant_q6_k / v2 mapping. Softcap epilogue
    // identical to v2. Requires out % 4 == 0.
    pub(crate) const MSL_Q6KV5: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6v5 { ulong base_off; uint blocks; uint out_rows; float cap; uint sg_per_tg; };
kernel void matvec_q6_k_v5(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6v5& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * prm.sg_per_tg + sg) * 2;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    const uint tid = lane / 2;
    const uint ix  = lane % 2;
    const uint ip  = tid / 8;
    const uint il  = tid % 8;
    const uint l0  = 4 * il;
    const uint is  = 8 * ip + l0 / 16;
    const uint y_off   = 128 * ip + l0;
    const uint q_off_l = 64 * ip + l0;
    const uint q_off_h = 32 * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (uint i = ix; i < prm.blocks; i += 2) {
        device const float* y1 = x + i * 256 + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32);
        float4 yc = *(device const float4*)(y1 + 64);
        float4 yd = *(device const float4*)(y1 + 96);
        device const uchar* blk = rows + ulong(i) * 210ul;
        #pragma unroll
        for (uint row = 0; row < 2; row++) {
            device const uchar* rb = blk + ulong(row) * row_bytes;
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = rb + 128 + q_off_h;
            device const char* sc = (device const char*)(rb + 192 + is);
            float d = float(*(device const half*)(rb + 208));
            float4 sums = float4(0.0f);
            #pragma unroll
            for (uint l = 0; l < 4; l++) {
                uint q1b = q1[l];
                uint q2b = q2[l];
                uint qhb = qh[l];
                sums.x += ya[l] * (float(int((q1b & 0x0Fu) | ((qhb & 0x03u) << 4))) - 32.0f);
                sums.y += yb[l] * (float(int((q2b & 0x0Fu) | ((qhb & 0x0Cu) << 2))) - 32.0f);
                sums.z += yc[l] * (float(int((q1b >> 4) | (qhb & 0x30u))) - 32.0f);
                sums.w += yd[l] * (float(int((q2b >> 4) | ((qhb & 0xC0u) >> 2))) - 32.0f);
            }
            float tot = d * (sums.x * float(sc[0]) + sums.y * float(sc[2])
                           + sums.z * float(sc[4]) + sums.w * float(sc[6]));
            if (row == 0) { sumf0 += tot; } else { sumf1 += tot; }
        }
    }
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    if (prm.cap > 0.0f) {
        t0 = prm.cap * tanh(clamp(t0 / prm.cap, -15.0f, 15.0f));
        t1 = prm.cap * tanh(clamp(t1 / prm.cap, -15.0f, 15.0f));
    }
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
    }
}
"#;

    // Appended to MSL_Q6KV2 when compiling the ALU discriminator:
    // identical body to matvec_q6_k_v2 except `rows` ignores first_row,
    // so the whole grid re-reads the first 4 rows' blocks.
    pub(crate) const MSL_Q6KALU_EXTRA: &str = r#"
kernel void matvec_q6_k_alu(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6v2& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * prm.sg_per_tg + sg) * 4;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + prm.base_off;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0; b < prm.blocks; b++) {
        device const float* xb = x + b * 256 + lane;
        float xl[8];
        xl[0] = xb[0];   xl[1] = xb[32];  xl[2] = xb[64];  xl[3] = xb[96];
        xl[4] = xb[128]; xl[5] = xb[160]; xl[6] = xb[192]; xl[7] = xb[224];
        device const uchar* blk = rows + ulong(b) * 210ul;
        s0 += q6k_rowblk(blk, lane, xl);
        s1 += q6k_rowblk(blk + row_bytes, lane, xl);
        s2 += q6k_rowblk(blk + 2 * row_bytes, lane, xl);
        s3 += q6k_rowblk(blk + 3 * row_bytes, lane, xl);
    }
    float t0 = simd_sum(s0);
    float t1 = simd_sum(s1);
    float t2 = simd_sum(s2);
    float t3 = simd_sum(s3);
    if (lane == 0) {
        if (first_row     < prm.out_rows) y[first_row]     = t0;
        if (first_row + 1 < prm.out_rows) y[first_row + 1] = t1;
        if (first_row + 2 < prm.out_rows) y[first_row + 2] = t2;
        if (first_row + 3 < prm.out_rows) y[first_row + 3] = t3;
    }
}
"#;

    // GPU-resident layer-step kernels (SPEED phase 3): RMSNorm (weighted or
    // weightless), NEOX RoPE, attention over a GPU KV cache, residual adds,
    // GeGLU activation, and a small copy kernel for KV appends. Semantics
    // port the CPU forward's DEFAULT toggle configuration exactly; the
    // token-exactness gate arbitrates the reduction-order differences
    // (norm sums and the softmax denominator reduce via simd_sum trees;
    // per-position scores and per-output-dim accumulations keep the CPU's
    // sequential order).
    pub(crate) const MSL_GPU: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct RmsP { uint n; uint use_w; float eps; };
kernel void rms_norm_g(
    device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant RmsP& prm [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    device float* xr = x + ulong(row) * prm.n;
    device float* yr = y + ulong(row) * prm.n;
    float ss = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) ss += xr[i] * xr[i];
    threadgroup float red[8];
    threadgroup float invv[1];
    float sg = simd_sum(ss);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < 8; i++) s += red[i];
        invv[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = invv[0];
    // In-place (y == x) is safe: every read for the sum finished before the
    // barrier, and each thread writes only the strided elements it reads.
    if (prm.use_w) {
        for (uint i = tid; i < prm.n; i += nt) yr[i] = xr[i] * inv * w[i];
    } else {
        for (uint i = tid; i < prm.n; i += nt) yr[i] = xr[i] * inv;
    }
}
struct RopeP { uint hd; uint pos; };
kernel void rope_g(
    device float* v [[buffer(0)]],
    device const float* fr [[buffer(1)]],
    constant RopeP& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint hf = prm.hd / 2;
    uint head = tid / hf;
    uint i = tid % hf;
    float ang = float(prm.pos) * fr[i];
    float s = sin(ang), c = cos(ang);
    uint base = head * prm.hd + i;
    float a = v[base], b = v[base + hf];
    v[base] = a * c - b * s;
    v[base + hf] = a * s + b * c;
}
struct AttnP { uint hd; uint qkv_dim; uint group; uint npos; uint pos; uint win; float scale; };
kernel void attn_g(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnP& prm [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float scores[2048];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint kvh_i = head / prm.group;
    device const float* qs = q + head * prm.hd;
    for (uint p = tid; p < prm.npos; p += nt) {
        if (prm.win != 0 && p + prm.win <= prm.pos) { scores[p] = -1e30f; continue; }
        device const float* ks = kc + ulong(p) * prm.qkv_dim + kvh_i * prm.hd;
        float s = 0.0f;
        for (uint d = 0; d < prm.hd; d++) s += qs[d] * ks[d];
        scores[p] = s * prm.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -1e30f;
    for (uint p = tid; p < prm.npos; p += nt) mx = max(mx, scores[p]);
    float mg = simd_max(mx);
    if (tid % 32 == 0) red[tid / 32] = mg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float m = -1e30f; for (uint i = 0; i < 8; i++) m = max(m, red[i]); bc[0] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = bc[0];
    float sm = 0.0f;
    for (uint p = tid; p < prm.npos; p += nt) {
        float wgt = (scores[p] <= -1e29f) ? 0.0f : exp(scores[p] - mx);
        scores[p] = wgt;
        sm += wgt;
    }
    float sg = simd_sum(sm);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = bc[0];
    device float* os = out + head * prm.hd;
    for (uint d = tid; d < prm.hd; d += nt) {
        float acc = 0.0f;
        for (uint p = 0; p < prm.npos; p++) acc += scores[p] * vc[ulong(p) * prm.qkv_dim + kvh_i * prm.hd + d];
        os[d] = acc / sum;
    }
}
struct AddP { uint n; };
kernel void add_g(
    device float* x [[buffer(0)]],
    device const float* a [[buffer(1)]],
    constant AddP& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) x[tid] += a[tid];
}
struct AddsP { uint n; float s; };
kernel void adds_g(
    device float* x [[buffer(0)]],
    device const float* f [[buffer(1)]],
    constant AddsP& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) x[tid] = (x[tid] + f[tid]) * prm.s;
}
struct ActP { uint n; };
kernel void act_g(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant ActP& prm [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint idx4 = tid * 4u;
    if (idx4 + 3u < prm.n) {
        float4 x = *(device const float4*)(g + idx4);
        float4 uv = *(device const float4*)(u + idx4);
        float4 z = clamp(0.7978846f * (x + 0.044715f * x * x * x), float4(-15.0f), float4(15.0f));
        float4 act = 0.5f * x * (1.0f + tanh(z));
        *(device float4*)(o + idx4) = act * uv;
    } else {
        for (uint i = idx4; i < prm.n && i < idx4 + 4u; i++) {
            float x = g[i];
            float z = clamp(0.7978846f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
            float act = 0.5f * x * (1.0f + tanh(z));
            o[i] = act * u[i];
        }
    }
}
struct CopyP { uint n; uint doff; };
kernel void copy_g(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CopyP& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) dst[prm.doff + tid] = src[tid];
}
struct CapP { uint n; float cap; };
kernel void softcap_g(
    device float* v [[buffer(0)]],
    constant CapP& prm [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    // Final-logit softcap in place (SPEED phase 5): replaces the CPU
    // 262k-element tanh map after the resident wait. The clamp keeps it
    // bit-identical in f32 (tanh saturates to +-1 well below 15) and
    // avoids the MSL fast-math tanh NaN at large arguments.
    if (tid < prm.n) v[tid] = prm.cap * tanh(clamp(v[tid] / prm.cap, -15.0f, 15.0f));
}
struct PrepP { uint hd; uint heads; uint kvh; uint qkv_dim; uint pos; uint swa; float eps; };
kernel void prep_g(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device float* bv [[buffer(2)]],
    device float* kc [[buffer(3)]],
    device float* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant PrepP& prm [[buffer(8)]],
    uint grp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    // SPEED phase 5 fusion: QK-norm + RoPE + V handling + KV append for
    // one layer in ONE dispatch (was 7: rms q, rms k, rope q, rope k,
    // rms v, copy k, copy v — plus the global layers' raw bk->bv copy).
    // Threadgroup per row: groups [0, heads) are Q rows; groups
    // [heads, heads + kvh) are K rows (each also produces its V row).
    // Every phase mirrors the unfused kernels' reduction order exactly
    // (strided per-thread sums -> simd_sum -> thread-0 sum of 8).
    threadgroup float red[8];
    threadgroup float bc[1];
    if (grp < prm.heads) {
        device float* row = bq + ulong(grp) * prm.hd;
        float ss = 0.0f;
        for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
        float sg = simd_sum(ss);
        if (tid % 32 == 0) red[tid / 32] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hf = prm.hd / 2;
        for (uint i = tid; i < hf; i += nt) {
            float ang = float(prm.pos) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = row[i], b = row[i + hf];
            row[i] = a * cs - b * sn;
            row[i + hf] = a * sn + b * cs;
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(r) * prm.hd;
        device float* vrow = bv + ulong(r) * prm.hd;
        if (prm.swa == 0) {
            // Global layer: V is the RAW K projection (pre-norm,
            // pre-RoPE) — copy it out before bk is normed/roped.
            for (uint i = tid; i < prm.hd; i += nt) vrow[i] = krow[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ss = 0.0f;
        for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
        float sg = simd_sum(ss);
        if (tid % 32 == 0) red[tid / 32] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hf = prm.hd / 2;
        for (uint i = tid; i < hf; i += nt) {
            float ang = float(prm.pos) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = krow[i], b = krow[i + hf];
            krow[i] = a * cs - b * sn;
            krow[i + hf] = a * sn + b * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* kslot = kc + ulong(prm.pos) * prm.qkv_dim + ulong(r) * prm.hd;
        for (uint i = tid; i < prm.hd; i += nt) kslot[i] = krow[i];
        // V: weightless per-head RMS norm (llama.cpp gemma4 graph),
        // written straight into the cache slot.
        float ss2 = 0.0f;
        for (uint i = tid; i < prm.hd; i += nt) ss2 += vrow[i] * vrow[i];
        float sg2 = simd_sum(ss2);
        if (tid % 32 == 0) red[tid / 32] = sg2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = bc[0];
        device float* vslot = vc + ulong(prm.pos) * prm.qkv_dim + ulong(r) * prm.hd;
        for (uint i = tid; i < prm.hd; i += nt) vslot[i] = vrow[i] * inv2;
    }
}
struct ChainP { uint n; float eps; };
kernel void chain_g(
    device float* ba [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device float* bh [[buffer(2)]],
    device const float* wpa [[buffer(3)]],
    device const float* wff [[buffer(4)]],
    constant ChainP& prm [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    // Register-resident float4 fast path (when n % 4 == 0 && n <= 4096, nt == 256):
    // reads ba and bx ONCE into registers, avoiding 2.5x redundant device re-reads.
    threadgroup float red[8];
    threadgroup float bc[1];
    if ((prm.n & 3u) == 0u && prm.n <= 4096u && nt == 256u) {
        uint n4 = prm.n >> 2u;
        device const float4* ba4 = (device const float4*)ba;
        device float4* bx4 = (device float4*)bx;
        device float4* bh4 = (device float4*)bh;
        device const float4* wpa4 = (device const float4*)wpa;
        device const float4* wff4 = (device const float4*)wff;
        float4 av[4];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 v = ba4[i];
            av[cnt++] = v;
            ss += dot(v, v);
        }
        float sg = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        float4 xv[4];
        float ss2 = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 x = bx4[i] + av[k] * inv * wpa4[i];
            bx4[i] = x;
            xv[k++] = x;
            ss2 += dot(x, x);
        }
        float sg2 = simd_sum(ss2);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = bc[0];
        k = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            bh4[i] = xv[k++] * inv2 * wff4[i];
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) ss += ba[i] * ba[i];
    float sg = simd_sum(ss);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    for (uint i = tid; i < prm.n; i += nt) bx[i] += ba[i] * inv * wpa[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss2 = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) ss2 += bx[i] * bx[i];
    float sg2 = simd_sum(ss2);
    if (tid % 32 == 0) red[tid / 32] = sg2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = bc[0];
    for (uint i = tid; i < prm.n; i += nt) bh[i] = bx[i] * inv2 * wff[i];
}
struct TailP { uint n; float eps; float los; };
kernel void tail_g(
    device float* bf [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device const float* wpf [[buffer(2)]],
    constant TailP& prm [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    // SPEED phase 5 fusion: post-FFN RMSNorm (in place on bf) + the
    // layer-output-scale residual add bx = (bx + bf) * los, in ONE
    // dispatch (was 2). Same reduction order as rms_norm_g.
    threadgroup float red[8];
    threadgroup float bc[1];
    float ss = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) ss += bf[i] * bf[i];
    float sg = simd_sum(ss);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    for (uint i = tid; i < prm.n; i += nt) bf[i] = bf[i] * inv * wpf[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < prm.n; i += nt) bx[i] = (bx[i] + bf[i]) * prm.los;
}
kernel void tail_norm_g(
    device float* bf [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device float* bh [[buffer(2)]],
    device const float* wpf [[buffer(3)]],
    device const float* wnext [[buffer(4)]],
    constant TailP& prm [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    // Fuses tail_g (post-FFN RMSNorm + scaled residual add into bx) with
    // the next layer's attn RMSNorm (or final output_norm) into bh.
    // Register-resident float4 fast path avoids 2.5x redundant device re-reads.
    threadgroup float red[8];
    threadgroup float bc[1];
    if ((prm.n & 3u) == 0u && prm.n <= 4096u && nt == 256u) {
        uint n4 = prm.n >> 2u;
        device const float4* bf4 = (device const float4*)bf;
        device float4* bx4 = (device float4*)bx;
        device float4* bh4 = (device float4*)bh;
        device const float4* wpf4 = (device const float4*)wpf;
        device const float4* wn4 = (device const float4*)wnext;
        float4 fv[4];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 v = bf4[i];
            fv[cnt++] = v;
            ss += dot(v, v);
        }
        float sg = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        float4 xv[4];
        float ss2 = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 x = (bx4[i] + fv[k] * inv * wpf4[i]) * prm.los;
            bx4[i] = x;
            xv[k++] = x;
            ss2 += dot(x, x);
        }
        float sg2 = simd_sum(ss2);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = bc[0];
        k = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            bh4[i] = xv[k++] * inv2 * wn4[i];
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) ss += bf[i] * bf[i];
    float sg = simd_sum(ss);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    float ss2 = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) {
        float x = (bx[i] + bf[i] * inv * wpf[i]) * prm.los;
        bx[i] = x;
        ss2 += x * x;
    }
    float sg2 = simd_sum(ss2);
    if (tid % 32 == 0) red[tid / 32] = sg2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = bc[0];
    for (uint i = tid; i < prm.n; i += nt) bh[i] = bx[i] * inv2 * wnext[i];
}
kernel void attn_g_v2(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnP& prm [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nt [[threads_per_threadgroup]])
{
    // Coalesced float4 simdgroup-per-position decode attention (1.8-1.95x faster
    // than attn_g, max_diff=0.0): stages q in threadgroup memory once, then
    // 8 simdgroups cooperatively dot 8 positions in parallel with coalesced float4 loads.
    threadgroup float qsh[512];
    threadgroup float scores[2048];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint kvh_i = head / prm.group;
    device const float* qs = q + head * prm.hd;
    for (uint d = tid; d < prm.hd; d += nt) qsh[d] = qs[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hd4 = prm.hd / 4u;
    const uint kvh_off = kvh_i * prm.hd;
    for (uint p = sg; p < prm.npos; p += 8u) {
        if (prm.win != 0 && p + prm.win <= prm.pos) {
            if (lane == 0u) scores[p] = -1e30f;
            continue;
        }
        device const float4* ks4 = (device const float4*)(kc + ulong(p) * prm.qkv_dim + kvh_off);
        threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
        float s = 0.0f;
        for (uint i = lane; i < hd4; i += 32u) {
            s += dot(qs4[i], ks4[i]);
        }
        float tot = simd_sum(s);
        if (lane == 0u) scores[p] = tot * prm.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -1e30f;
    for (uint p = tid; p < prm.npos; p += nt) mx = max(mx, scores[p]);
    float mg = simd_max(mx);
    if (lane == 0u) red[sg] = mg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float m = -1e30f; for (uint i = 0; i < 8; i++) m = max(m, red[i]); bc[0] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = bc[0];
    float sm = 0.0f;
    for (uint p = tid; p < prm.npos; p += nt) {
        float wgt = (scores[p] <= -1e29f) ? 0.0f : exp(scores[p] - mx);
        scores[p] = wgt;
        sm += wgt;
    }
    float sg_s = simd_sum(sm);
    if (lane == 0u) red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / bc[0];
    device float* os = out + head * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    for (uint d = tid; d < prm.hd; d += nt) {
        device const float* vp = vc + kvh_off + d;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint p = 0u;
        for (; p + 3u < prm.npos; p += 4u) {
            a0 += scores[p]      * vp[ulong(p) * qstride];
            a1 += scores[p + 1u] * vp[ulong(p + 1u) * qstride];
            a2 += scores[p + 2u] * vp[ulong(p + 2u) * qstride];
            a3 += scores[p + 3u] * vp[ulong(p + 3u) * qstride];
        }
        float acc = (a0 + a1) + (a2 + a3);
        for (; p < prm.npos; p++) acc += scores[p] * vp[ulong(p) * qstride];
        os[d] = acc * inv_sum;
    }
}
// ---- Batched (k positions in parallel via tg.y) kernels for Gemma prefill & verify(k) ----
kernel void rms_norm_g_b(
    device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant RmsP& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, nt = nt2.x;
    ulong off = ulong(tg.y) * ulong(prm.n) + ulong(tg.x) * ulong(prm.n);
    device float* xr = x + off;
    device float* yr = y + off;
    float ss = 0.0f;
    for (uint i = tid; i < prm.n; i += nt) ss += xr[i] * xr[i];
    threadgroup float red[8];
    threadgroup float invv[1];
    float sg = simd_sum(ss);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; invv[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = invv[0];
    if (prm.use_w) {
        for (uint i = tid; i < prm.n; i += nt) yr[i] = xr[i] * inv * w[i];
    } else {
        for (uint i = tid; i < prm.n; i += nt) yr[i] = xr[i] * inv;
    }
}
struct PrepBP { uint hd; uint heads; uint kvh; uint qkv_dim; uint start_pos; uint swa; float eps; uint qkv_stride; };
kernel void prep_g_b(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device float* bv [[buffer(2)]],
    device float* kc [[buffer(3)]],
    device float* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant PrepBP& prm [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, nt = nt2.x;
    uint grp = tg.x;
    uint p = tg.y;
    uint pos = prm.start_pos + p;
    ulong boff = ulong(p) * ulong(prm.qkv_stride);
    threadgroup float red[8];
    threadgroup float bc[1];
    if (grp < prm.heads) {
        device float* row = bq + boff + ulong(grp) * prm.hd;
        float ss = 0.0f;
        for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
        float sg = simd_sum(ss);
        if (tid % 32 == 0) red[tid / 32] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hf = prm.hd / 2;
        for (uint i = tid; i < hf; i += nt) {
            float ang = float(pos) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = row[i], b = row[i + hf];
            row[i] = a * cs - b * sn;
            row[i + hf] = a * sn + b * cs;
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + boff + ulong(r) * prm.hd;
        device float* vrow = bv + boff + ulong(r) * prm.hd;
        threadgroup float vk_tmp[512];
        if (prm.swa == 0) {
            for (uint i = tid; i < prm.hd; i += nt) vk_tmp[i] = krow[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ss = 0.0f;
        for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
        float sg = simd_sum(ss);
        if (tid % 32 == 0) red[tid / 32] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hf = prm.hd / 2;
        for (uint i = tid; i < hf; i += nt) {
            float ang = float(pos) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = krow[i], b = krow[i + hf];
            krow[i] = a * cs - b * sn;
            krow[i + hf] = a * sn + b * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* kslot = kc + ulong(pos) * prm.qkv_dim + ulong(r) * prm.hd;
        for (uint i = tid; i < prm.hd; i += nt) kslot[i] = krow[i];
        float ss2 = 0.0f;
        if (prm.swa == 0) {
            for (uint i = tid; i < prm.hd; i += nt) ss2 += vk_tmp[i] * vk_tmp[i];
        } else {
            for (uint i = tid; i < prm.hd; i += nt) ss2 += vrow[i] * vrow[i];
        }
        float sg2 = simd_sum(ss2);
        if (tid % 32 == 0) red[tid / 32] = sg2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = bc[0];
        device float* vslot = vc + ulong(pos) * prm.qkv_dim + ulong(r) * prm.hd;
        if (prm.swa == 0) {
            for (uint i = tid; i < prm.hd; i += nt) vslot[i] = vk_tmp[i] * inv2;
        } else {
            for (uint i = tid; i < prm.hd; i += nt) vslot[i] = vrow[i] * inv2;
        }
    }
}
struct AttnBP { uint hd; uint qkv_dim; uint group; uint start_pos; uint win; float scale; uint q_stride; uint out_stride; };
kernel void attn_g_v2_b(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnBP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, nt = nt2.x;
    uint head = tg.x;
    uint bp = tg.y;
    uint cur_pos = prm.start_pos + bp;
    uint npos = cur_pos + 1u;
    threadgroup float qsh[512];
    threadgroup float scores[2048];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(bp) * prm.q_stride + head * prm.hd;
    for (uint d = tid; d < prm.hd; d += nt) qsh[d] = qs[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hd4 = prm.hd / 4u;
    const uint kvh_off = kvh_i * prm.hd;
    for (uint p = sg; p < npos; p += 8u) {
        if (prm.win != 0 && p + prm.win <= cur_pos) {
            if (lane == 0u) scores[p] = -1e30f;
            continue;
        }
        device const float4* ks4 = (device const float4*)(kc + ulong(p) * prm.qkv_dim + kvh_off);
        threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
        float s = 0.0f;
        for (uint i = lane; i < hd4; i += 32u) {
            s += dot(qs4[i], ks4[i]);
        }
        float tot = simd_sum(s);
        if (lane == 0u) scores[p] = tot * prm.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -1e30f;
    for (uint p = tid; p < npos; p += nt) mx = max(mx, scores[p]);
    float mg = simd_max(mx);
    if (lane == 0u) red[sg] = mg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float m = -1e30f; for (uint i = 0; i < 8; i++) m = max(m, red[i]); bc[0] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = bc[0];
    float sm = 0.0f;
    for (uint p = tid; p < npos; p += nt) {
        float wgt = (scores[p] <= -1e29f) ? 0.0f : exp(scores[p] - mx);
        scores[p] = wgt;
        sm += wgt;
    }
    float sg_s = simd_sum(sm);
    if (lane == 0u) red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / bc[0];
    device float* os = out + ulong(bp) * prm.out_stride + head * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    for (uint d = tid; d < prm.hd; d += nt) {
        device const float* vp = vc + kvh_off + d;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint p = 0u;
        for (; p + 3u < npos; p += 4u) {
            a0 += scores[p]      * vp[ulong(p) * qstride];
            a1 += scores[p + 1u] * vp[ulong(p + 1u) * qstride];
            a2 += scores[p + 2u] * vp[ulong(p + 2u) * qstride];
            a3 += scores[p + 3u] * vp[ulong(p + 3u) * qstride];
        }
        float acc = (a0 + a1) + (a2 + a3);
        for (; p < npos; p++) acc += scores[p] * vp[ulong(p) * qstride];
        os[d] = acc * inv_sum;
    }
}
kernel void chain_g_b(
    device float* ba [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device float* bh [[buffer(2)]],
    device const float* wpa [[buffer(3)]],
    device const float* wff [[buffer(4)]],
    constant ChainP& prm [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    ulong off = ulong(tg.y) * ulong(prm.n);
    ba += off; bx += off; bh += off;
    threadgroup float red[8];
    threadgroup float bc[1];
    uint n4 = prm.n >> 2u;
    device const float4* ba4 = (device const float4*)ba;
    device float4* bx4 = (device float4*)bx;
    device float4* bh4 = (device float4*)bh;
    device const float4* wpa4 = (device const float4*)wpa;
    device const float4* wff4 = (device const float4*)wff;
    float4 av[4];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = ba4[i];
        av[cnt++] = v;
        ss += dot(v, v);
    }
    float sg = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    float4 xv[4];
    float ss2 = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 x = bx4[i] + av[k] * inv * wpa4[i];
        bx4[i] = x;
        xv[k++] = x;
        ss2 += dot(x, x);
    }
    float sg2 = simd_sum(ss2);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = bc[0];
    k = 0u;
    for (uint i = tid; i < n4; i += 256u) bh4[i] = xv[k++] * inv2 * wff4[i];
}
kernel void tail_norm_g_b(
    device float* bf [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device float* bh [[buffer(2)]],
    device const float* wpf [[buffer(3)]],
    device const float* wnext [[buffer(4)]],
    constant TailP& prm [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    ulong off = ulong(tg.y) * ulong(prm.n);
    bf += off; bx += off; bh += off;
    threadgroup float red[8];
    threadgroup float bc[1];
    uint n4 = prm.n >> 2u;
    device const float4* bf4 = (device const float4*)bf;
    device float4* bx4 = (device float4*)bx;
    device float4* bh4 = (device float4*)bh;
    device const float4* wpf4 = (device const float4*)wpf;
    device const float4* wn4 = (device const float4*)wnext;
    float4 fv[4];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = bf4[i];
        fv[cnt++] = v;
        ss += dot(v, v);
    }
    float sg = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    float4 xv[4];
    float ss2 = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n4; i += 256u) {
        float4 x = (bx4[i] + fv[k] * inv * wpf4[i]) * prm.los;
        bx4[i] = x;
        xv[k++] = x;
        ss2 += dot(x, x);
    }
    float sg2 = simd_sum(ss2);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0u; i < 8u; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = bc[0];
    k = 0u;
    for (uint i = tid; i < n4; i += 256u) bh4[i] = xv[k++] * inv2 * wn4[i];
}
struct ActBP { uint n; uint gu_stride; };
kernel void act_g_b(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant ActBP& prm [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint idx4 = tid.x * 4u;
    if (idx4 + 3u < prm.n) {
        uint bp = tid.y;
        float4 x = *(device const float4*)(g + ulong(bp) * prm.gu_stride + idx4);
        float4 uv = *(device const float4*)(u + ulong(bp) * prm.gu_stride + idx4);
        float4 z = clamp(0.7978846f * (x + 0.044715f * x * x * x), float4(-15.0f), float4(15.0f));
        float4 act = 0.5f * x * (1.0f + tanh(z));
        *(device float4*)(o + ulong(bp) * prm.n + idx4) = act * uv;
    }
}
"#;

    const MAX_DIM: usize = 16384; // >= max in/out dim of any Q4_0 tensor (15360)
    const MAX_VOCAB: usize = 262144; // lm_head rows (Q6_K y buffer)
    const MAX_BATCH_FLOATS: usize = 1 << 16; // batched-dispatch output scratch (gate+up = 30720)

    pub struct Ctx {
        device: Device,
        queue: CommandQueue,
        pipeline: ComputePipelineState,
        pipeline_q6k: ComputePipelineState,
        pipeline_q6k_v2: Option<ComputePipelineState>,
        pipeline_q6k_v3: Option<ComputePipelineState>,
        pipeline_q6k_v3r: Option<ComputePipelineState>,
        pipeline_q6k_v4: Option<ComputePipelineState>,
        pipeline_q6k_v5: Option<ComputePipelineState>,
        q6k_v2_on: bool,
        q6k_v5_on: bool,
        pipeline_q4v2: Option<ComputePipelineState>,
        pipeline_q4v3: Option<ComputePipelineState>,
        q4v2_on: bool,
        q4v3_on: bool,
        res_pipes: Option<ResPipes>,
        res_pipes_tried: bool,
        xbuf: Buffer,
        ybuf: Buffer,
        ybuf_big: Buffer,
        yscratch: Buffer,
        wbufs: HashMap<usize, (Buffer, u64)>,
        resident: Option<Resident>,
        res_declined_key: usize,
        stat_wall_q4: f64,
        stat_n_q4: u64,
        stat_wall_q6k: f64,
        stat_n_q6k: u64,
        stat_wall_res: f64,
        stat_n_res: u64,
        stat_enc_res: f64,
        stat_rb_res: f64,
    }

    static CTX: OnceLock<Mutex<Option<Ctx>>> = OnceLock::new();

    fn init() -> Option<Ctx> {
        // Failure here silently falls back to the CPU path, so say why, once.
        macro_rules! step {
            ($e:expr, $what:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => { eprintln!("GEMMA_METAL init failed at {}: {:?}", $what, e); return None; }
                }
            };
        }
        let device = match Device::system_default() {
            Some(d) => d,
            None => { eprintln!("GEMMA_METAL init failed: no system default Metal device"); return None; }
        };
        let queue = device.new_command_queue();
        let lib = step!(device.new_library_with_source(MSL, &CompileOptions::new()), "q4_0 library");
        let func = step!(lib.get_function("matvec_q4_0", None), "q4_0 function");
        let pipeline = step!(device.new_compute_pipeline_state_with_function(&func), "q4_0 pipeline");
        let lib6 = step!(device.new_library_with_source(MSL_Q6K, &CompileOptions::new()), "q6_k library");
        let func6 = step!(lib6.get_function("matvec_q6_k", None), "q6_k function");
        let pipeline_q6k = step!(device.new_compute_pipeline_state_with_function(&func6), "q6_k pipeline");
        // Q4_0 v2 pipeline (SPEED phase 4): compiled in isolation — a
        // failure here degrades to the v1 kernel, never kills Metal.
        let pipeline_q4v2 = (|| -> Option<ComputePipelineState> {
            let lib = device.new_library_with_source(MSL_Q4V2, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q4_0_v2", None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        if pipeline_q4v2.is_none() { eprintln!("GEMMA_METAL q4 v2 pipeline unavailable; v1 kernel stands"); }
        // Q4_0 v3 pipeline (SPEED round 4): the current-ggml re-port;
        // compiled in isolation — a failure degrades to v2.
        let pipeline_q4v3 = (|| -> Option<ComputePipelineState> {
            let lib = device.new_library_with_source(MSL_Q4V3, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q4_0_v3", None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        if pipeline_q4v3.is_none() { eprintln!("GEMMA_METAL q4 v3 pipeline unavailable; v2 kernel stands"); }
        // GEMMA_Q4_V3: "off"/"0" forces v2; "1" forces v3; unset uses
        // the compiled-in default (OFF until the round-4 gates pass).
        const Q4_V3_DEFAULT: bool = false;
        let q4v3_on = match std::env::var("GEMMA_Q4_V3") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => Q4_V3_DEFAULT,
        };
        // Q6_K v2 pipeline (SPEED phase 5): compiled in isolation — a
        // failure degrades to the phase-2 kernel, never kills Metal.
        let pipeline_q6k_v2 = (|| -> Option<ComputePipelineState> {
            let lib = match device.new_library_with_source(MSL_Q6KV2, &CompileOptions::new()) {
                Ok(l) => l,
                Err(e) => { eprintln!("GEMMA_METAL q6k v2 library failed: {e:?}"); return None; }
            };
            let f = match lib.get_function("matvec_q6_k_v2", None) {
                Ok(f) => f,
                Err(e) => { eprintln!("GEMMA_METAL q6k v2 function failed: {e:?}"); return None; }
            };
            match device.new_compute_pipeline_state_with_function(&f) {
                Ok(p) => Some(p),
                Err(e) => { eprintln!("GEMMA_METAL q6k v2 pipeline failed: {e:?}"); None }
            }
        })();
        if pipeline_q6k_v2.is_none() { eprintln!("GEMMA_METAL q6k v2 pipeline unavailable; phase-2 kernel stands"); }
        // Q6_K v3 pipelines (GEMMA GAP phase): compiled in isolation —
        // a failure degrades to v2, never kills Metal.
        let pipeline_q6k_v3 = (|| -> Option<ComputePipelineState> {
            let lib = device.new_library_with_source(MSL_Q6KV3, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q6_k_v3", None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        let pipeline_q6k_v3r = (|| -> Option<ComputePipelineState> {
            let lib = device.new_library_with_source(MSL_Q6KV3, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q6_k_v3r", None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        if pipeline_q6k_v3.is_none() { eprintln!("GEMMA_METAL q6k v3 pipeline unavailable; v2 kernel stands"); }
        // Q6_K v4 pipeline (DIAGNOSTIC sequence): compiled in
        // isolation like v3 — a failure degrades to v2.
        let pipeline_q6k_v4 = (|| -> Option<ComputePipelineState> {
            let lib = device.new_library_with_source(MSL_Q6KV4, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q6_k_v4", None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        if pipeline_q6k_v4.is_none() { eprintln!("GEMMA_METAL q6k v4 pipeline unavailable; v2 kernel stands"); }
        // Q6_K v5 pipeline (SPEED round 4): the ggml load-structure
        // port; compiled in isolation like v3/v4 — a failure degrades
        // to v2, never kills Metal.
        let pipeline_q6k_v5 = (|| -> Option<ComputePipelineState> {
            let lib = device.new_library_with_source(MSL_Q6KV5, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q6_k_v5", None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        if pipeline_q6k_v5.is_none() { eprintln!("GEMMA_METAL q6k v5 pipeline unavailable; v2 kernel stands"); }
        // GEMMA_Q6K_V5: "off"/"0" forces v2; "1" forces v5; unset uses
        // the compiled-in default. v5 became the default in SPEED
        // round 4 after passing the bench gate (152.2 GB/s at the
        // head shape) AND the in-stream gate (+2.03 ms/token,
        // gates EXACT).
        const Q6K_V5_DEFAULT: bool = true;
        let q6k_v5_on = match std::env::var("GEMMA_Q6K_V5") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => Q6K_V5_DEFAULT,
        };
        // GEMMA_Q6K_V2: "off"/"0" forces the phase-2 kernel; "1" forces
        // v2; unset uses the compiled-in default. v2 became the default
        // in SPEED phase 5 after beating the phase-2 kernel gated
        // (18.243 vs 15.958 tok/s France decode, token-exact both ways;
        // 113.1 vs 55.6 GB/s at the lm_head shape).
        const Q6K_V2_DEFAULT: bool = true;
        let q6k_v2_on = match std::env::var("GEMMA_Q6K_V2") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => Q6K_V2_DEFAULT,
        };
        // GEMMA_Q4_V2: "off"/"0" forces v1; "1" forces v2; unset uses the
        // compiled-in default. v2 became the default in SPEED phase 4
        // after beating v1 gated (15.511 vs 6.755 tok/s France decode,
        // token-exact; ~157 vs ~40 GB/s at the real shapes).
        const Q4_V2_DEFAULT: bool = true;
        let q4v2_on = match std::env::var("GEMMA_Q4_V2") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => Q4_V2_DEFAULT,
        };
        // The resident-step pipelines (MSL_GPU) are built LAZILY by
        // res_pipes(): a bug in that library must never take down the
        // proven mixed path the way a shared init would.
        let xbuf = device.new_buffer((MAX_DIM * 4) as u64, MTLResourceOptions::StorageModeShared);
        let ybuf = device.new_buffer((MAX_DIM * 4) as u64, MTLResourceOptions::StorageModeShared);
        let ybuf_big = device.new_buffer((MAX_VOCAB * 4) as u64, MTLResourceOptions::StorageModeShared);
        let yscratch = device.new_buffer((MAX_BATCH_FLOATS * 4) as u64, MTLResourceOptions::StorageModeShared);
        eprintln!("GEMMA_METAL active (device: {})", device.name());
        Some(Ctx { device, queue, pipeline, pipeline_q6k, pipeline_q6k_v2,
                   pipeline_q6k_v3, pipeline_q6k_v3r, pipeline_q6k_v4, pipeline_q6k_v5, q6k_v2_on, q6k_v5_on,
                   pipeline_q4v2, pipeline_q4v3, q4v2_on, q4v3_on,
                   res_pipes: None, res_pipes_tried: false,
                   xbuf, ybuf, ybuf_big, yscratch, wbufs: HashMap::new(),
                   resident: None, res_declined_key: 0,
                   stat_wall_q4: 0.0, stat_n_q4: 0, stat_wall_q6k: 0.0, stat_n_q6k: 0,
                   stat_wall_res: 0.0, stat_n_res: 0, stat_enc_res: 0.0, stat_rb_res: 0.0 })
    }

    fn weight_buffer(ctx: &mut Ctx, _base: *const u8, _total: usize,
                     wptr: *const u8, wlen: usize) -> (Buffer, u64) {
        let key = wptr as usize;
        if let Some((b, d)) = ctx.wbufs.get(&key) { return (b.clone(), *d); }
        // Stage into an ALLOCATED buffer (one-time copy per tensor).
        // Zero-copy buffers over the file mapping pay a steady per-dispatch
        // page cost on macOS: the disease of Runs 12-13, re-measured
        // 2026-11-29 (Metal no-copy decode 0.234 tok/s, no warmup gain).
        let buf = ctx.device.new_buffer_with_data(
            wptr as *const std::ffi::c_void, wlen as u64,
            MTLResourceOptions::StorageModeShared);
        ctx.wbufs.insert(key, (buf.clone(), 0));
        (buf, 0)
    }

    #[repr(C)]
    struct Q4V2Params { base_off: u64, blocks: u32, out_rows: u32 }

    /// Is the v2 Q4_0 kernel active for a matvec of this output size?
    /// Is the v3 Q4_0 kernel (current-ggml re-port) active?
    fn q4v3_active(ctx: &Ctx, out: usize) -> bool {
        ctx.q4v3_on && ctx.pipeline_q4v3.is_some() && out % 8 == 0
    }

    fn q4v2_active(ctx: &Ctx, out: usize) -> bool {
        ctx.q4v2_on && ctx.pipeline_q4v2.is_some() && out % 8 == 0
    }

    /// Is the v2 Q6_K kernel active for a matvec of this output size?
    fn q6k_v2_active(ctx: &Ctx, out: usize) -> bool {
        ctx.q6k_v2_on && ctx.pipeline_q6k_v2.is_some() && out % 8 == 0
    }

    /// Is the v5 Q6_K kernel (ggml load-structure port) active?
    fn q6k_v5_active(ctx: &Ctx, out: usize) -> bool {
        ctx.q6k_v5_on && ctx.pipeline_q6k_v5.is_some() && out % 4 == 0
    }

    #[repr(C)]
    struct Q6KV2Params { base_off: u64, blocks: u32, out_rows: u32, cap: f32, sg_per_tg: u32 }

    /// Encode ONE Q4_0 matvec (wbuf holds the raw tensor at offset 0) with
    /// the selected kernel. `yoff` is the byte offset into ybuf.
    fn enc_q4_as(enc: &ComputeCommandEncoderRef, ctx: &Ctx, v2: bool,
                 wbuf: &Buffer, xbuf: &Buffer, ybuf: &Buffer, yoff: u64,
                 inn: usize, out: usize) {
        enc.set_buffer(0, Some(wbuf), 0);
        enc.set_buffer(1, Some(xbuf), 0);
        enc.set_buffer(2, Some(ybuf), yoff);
        if v2 {
            let pipe = ctx.pipeline_q4v2.as_ref().expect("v2 selected but pipeline missing");
            let prm = Q4V2Params { base_off: 0, blocks: (inn / 32) as u32, out_rows: out as u32 };
            enc.set_compute_pipeline_state(pipe);
            enc.set_bytes(3, std::mem::size_of::<Q4V2Params>() as u64,
                          &prm as *const Q4V2Params as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 });
        } else {
            #[repr(C)]
            struct Params { base_off: u64, blocks: u32 }
            let prm = Params { base_off: 0, blocks: (inn / 32) as u32 };
            enc.set_compute_pipeline_state(&ctx.pipeline);
            enc.set_bytes(3, std::mem::size_of::<Params>() as u64,
                          &prm as *const Params as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: out as u64, height: 1, depth: 1 },
                MTLSize { width: (inn / 32) as u64, height: 1, depth: 1 });
        }
    }

    /// y = W x for one Q4_0 tensor whose bytes sit at `wptr` (length `wlen`)
    /// inside the model mapping based at `base` (total length `total`).
    pub fn matvec(base: *const u8, total: usize, wptr: *const u8, wlen: usize,
                  inn: usize, out: usize, x: &[f32]) -> Option<Vec<f32>> {
        let blocks = inn / 32;
        if blocks == 0 || blocks > 512 || inn > MAX_DIM || out > MAX_DIM { return None; }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let (wbuf, _base_off) = weight_buffer(ctx, base, total, wptr, wlen);
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), ctx.xbuf.contents() as *mut f32, inn);
        }
        let cmd = ctx.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let v2 = q4v2_active(ctx, out);
        enc_q4_as(enc, ctx, v2, &wbuf, &ctx.xbuf, &ctx.ybuf, 0, inn, out);
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        ctx.stat_wall_q4 += t0.elapsed().as_secs_f64();
        ctx.stat_n_q4 += 1;
        Some(unsafe { std::slice::from_raw_parts(ctx.ybuf.contents() as *const f32, out) }.to_vec())
    }

    /// One Q4_0 matvec inside a batched dispatch (all requests share `x`).
    pub struct BatchReq {
        pub wptr: *const u8,
        pub wlen: usize,
        pub inn: usize,
        pub out: usize,
    }

    /// Encode several Q4_0 matvecs (same input `x`) into ONE command buffer
    /// with a single commit+wait. Outputs land in the scratch buffer at
    /// successive float offsets and are copied out after the wait.
    pub fn matvec_batch_q4(reqs: &[BatchReq], x: &[f32]) -> Option<Vec<Vec<f32>>> {
        if reqs.is_empty() { return None; }
        let inn = reqs[0].inn;
        let total_out: usize = reqs.iter().map(|r| r.out).sum();
        if total_out > MAX_BATCH_FLOATS { return None; }
        for r in reqs {
            let b = r.inn / 32;
            if r.inn != inn || b == 0 || b > 512 || r.inn > MAX_DIM || r.out > MAX_DIM { return None; }
        }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let mut wbufs = Vec::with_capacity(reqs.len());
        for r in reqs { wbufs.push(weight_buffer(ctx, std::ptr::null(), 0, r.wptr, r.wlen)); }
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), ctx.xbuf.contents() as *mut f32, inn);
        }
        let cmd = ctx.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let mut off = 0u64; // float offset into yscratch
        for (r, (wbuf, _base_off)) in reqs.iter().zip(wbufs.iter()) {
            let v2 = q4v2_active(ctx, r.out);
            enc_q4_as(enc, ctx, v2, wbuf, &ctx.xbuf, &ctx.yscratch, off * 4, r.inn, r.out);
            off += r.out as u64;
        }
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        ctx.stat_wall_q4 += t0.elapsed().as_secs_f64();
        ctx.stat_n_q4 += reqs.len() as u64;
        let base = ctx.yscratch.contents() as *const f32;
        let mut outs = Vec::with_capacity(reqs.len());
        let mut o = 0usize;
        for r in reqs {
            outs.push(unsafe { std::slice::from_raw_parts(base.add(o), r.out) }.to_vec());
            o += r.out;
        }
        Some(outs)
    }

    /// y = W x for one Q6_K tensor (same addressing contract as `matvec`).
    pub fn matvec_q6k(base: *const u8, total: usize, wptr: *const u8, wlen: usize,
                      inn: usize, out: usize, x: &[f32]) -> Option<Vec<f32>> {
        let blocks = inn / 256;
        if blocks == 0 || inn > MAX_DIM || out > MAX_VOCAB { return None; }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let (wbuf, base_off) = weight_buffer(ctx, base, total, wptr, wlen);
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), ctx.xbuf.contents() as *mut f32, inn);
        }
        let cmd = ctx.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        // Raw logits (cap = 0): the CPU forward applies the softcap.
        enc_q6k(enc, ctx, &wbuf, base_off, &ctx.xbuf, &ctx.ybuf_big, inn, out, 0.0);
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        ctx.stat_wall_q6k += t0.elapsed().as_secs_f64();
        ctx.stat_n_q6k += 1;
        Some(unsafe { std::slice::from_raw_parts(ctx.ybuf_big.contents() as *const f32, out) }.to_vec())
    }

    /// Accumulated dispatch stats: commit+wait wall time per kernel family.
    pub fn stats_string() -> Option<String> {
        let cell = CTX.get()?;
        let guard = cell.lock().ok()?;
        let ctx = guard.as_ref()?;
        let mut s = format!(
            "q4: n={} commit+wait={:.1}ms | q6k: n={} commit+wait={:.1}ms",
            ctx.stat_n_q4, ctx.stat_wall_q4 * 1e3,
            ctx.stat_n_q6k, ctx.stat_wall_q6k * 1e3);
        if ctx.stat_n_res > 0 {
            s += &format!(" | resident: n={} wall={:.1}ms enc={:.1}ms rb={:.1}ms",
                ctx.stat_n_res, ctx.stat_wall_res * 1e3,
                ctx.stat_enc_res * 1e3, ctx.stat_rb_res * 1e3);
        }
        Some(s)
    }

    /// Standalone Q4_0 kernel microbenchmark (SPEED phase 4): synthetic
    /// weights at a real matvec shape, `iters` back-to-back dispatches in
    /// one command buffer, one wait. Reports per-dispatch ms and the
    /// effective weight-streaming GB/s for v1 and (if built) v2, plus the
    /// max |v1 - v2| output difference on identical inputs.
    /// Round 3: rotating weight buffers for the microbenches. A
    /// single hot-looped tensor at the ggml-suite shape (33-48 MB)
    /// sits partly in the M1 Pro's system-level cache; cycling
    /// through identical buffers totalling ~512 MB makes the stream
    /// DRAM-honest. BENCH_ROT=1 enables; default off = the
    /// historical single-buffer protocol.
    fn rot_buffers(ctx: &Ctx, data: &[u8]) -> Vec<Buffer> {
        let on = std::env::var("BENCH_ROT").map(|v| v == "1").unwrap_or(false);
        let n = if on { ((512usize << 20) / data.len().max(1)).clamp(1, 16) } else { 1 };
        (0..n)
            .map(|_| {
                ctx.device.new_buffer_with_data(
                    data.as_ptr() as *const std::ffi::c_void,
                    data.len() as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            })
            .collect()
    }

    pub fn bench_q4(inn: usize, out: usize, iters: usize) -> Option<super::BenchQ4> {
        let blocks = inn / 32;
        if blocks == 0 || inn > MAX_DIM || out > MAX_DIM { return None; }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let wbytes = out * blocks * 18;
        let mut s: u32 = 0x2545F491;
        let mut rnd = move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); s };
        let mut data = vec![0u8; wbytes];
        for b in data.iter_mut() { *b = (rnd() >> 24) as u8; }
        for blk in 0..(out * blocks) { data[blk * 18] = 0x66; data[blk * 18 + 1] = 0x2A; } // half(0.05)
        let wbufs = rot_buffers(ctx, &data);
        let mut xv = vec![0f32; inn];
        for v in xv.iter_mut() { *v = (rnd() >> 8) as f32 / 16_777_216.0 - 0.5; }
        let xbuf = ctx.device.new_buffer_with_data(
            xv.as_ptr() as *const std::ffi::c_void, (inn * 4) as u64,
            MTLResourceOptions::StorageModeShared);
        let ybuf = ctx.device.new_buffer((out * 4) as u64, MTLResourceOptions::StorageModeShared);
        let ybuf2 = ctx.device.new_buffer((out * 4) as u64, MTLResourceOptions::StorageModeShared);
        let run = |ctx: &Ctx, v2: bool, yb: &Buffer, n: usize| -> f64 {
            let cmd = ctx.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for i in 0..n { enc_q4_as(enc, ctx, v2, &wbufs[i % wbufs.len()], &xbuf, yb, 0, inn, out); }
            enc.end_encoding();
            let t0 = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64()
        };
        run(ctx, false, &ybuf, 2); // warmup
        let have_v2 = ctx.pipeline_q4v2.is_some() && out % 8 == 0;
        let max_diff = if have_v2 {
            run(ctx, true, &ybuf2, 2);
            let a = unsafe { std::slice::from_raw_parts(ybuf.contents() as *const f32, out) };
            let b = unsafe { std::slice::from_raw_parts(ybuf2.contents() as *const f32, out) };
            Some(a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max))
        } else { None };
        let t1 = run(ctx, false, &ybuf, iters);
        let (v2_ms, v2_gbs) = if have_v2 {
            let t2 = run(ctx, true, &ybuf2, iters);
            (Some(t2 * 1e3 / iters as f64), Some(wbytes as f64 / (t2 / iters as f64) / 1e9))
        } else { (None, None) };
        // v3 (SPEED round 4): current-ggml re-port (4-accumulator
        // dot), same dispatch shape as v2 (out/8 threadgroups).
        let (v3_ms, v3_gbs, max_diff3) = if let Some(pipe) = &ctx.pipeline_q4v3 {
            if out % 8 == 0 {
                let prm = Q4V2Params { base_off: 0, blocks: blocks as u32, out_rows: out as u32 };
                let runv3 = |ctx: &Ctx, n: usize| -> f64 {
                    let cmd = ctx.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    for i in 0..n {
                        enc.set_compute_pipeline_state(pipe);
                        enc.set_buffer(0, Some(&wbufs[i % wbufs.len()]), 0);
                        enc.set_buffer(1, Some(&xbuf), 0);
                        enc.set_buffer(2, Some(&ybuf2), 0);
                        enc.set_bytes(3, std::mem::size_of::<Q4V2Params>() as u64,
                                      &prm as *const Q4V2Params as *const std::ffi::c_void);
                        enc.dispatch_thread_groups(
                            MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                            MTLSize { width: 64, height: 1, depth: 1 });
                    }
                    enc.end_encoding();
                    let t0 = std::time::Instant::now();
                    cmd.commit();
                    cmd.wait_until_completed();
                    t0.elapsed().as_secs_f64()
                };
                runv3(ctx, 2);
                let a = unsafe { std::slice::from_raw_parts(ybuf.contents() as *const f32, out) };
                let b = unsafe { std::slice::from_raw_parts(ybuf2.contents() as *const f32, out) };
                let d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let t = runv3(ctx, iters);
                (Some(t * 1e3 / iters as f64), Some(wbytes as f64 / (t / iters as f64) / 1e9), Some(d))
            } else { (None, None, None) }
        } else { (None, None, None) };
        Some(super::BenchQ4 {
            v1_ms: t1 * 1e3 / iters as f64,
            v1_gbs: wbytes as f64 / (t1 / iters as f64) / 1e9,
            v2_ms, v2_gbs, max_diff,
            v3_ms, v3_gbs, max_diff3,
        })
    }

    /// Standalone Q6_K kernel microbenchmark (SPEED phase 5): synthetic
    /// weights at a real lm_head shape, `iters` back-to-back dispatches
    /// in one command buffer, one wait. Reports per-dispatch ms and the
    /// effective weight-streaming GB/s for the phase-2 kernel and (if
    /// built) the v2 simdgroup kernel, plus their max output diff.
    pub fn bench_q6k(inn: usize, out: usize, iters: usize) -> Option<super::BenchQ6K> {
        let blocks = inn / 256;
        if blocks == 0 || inn > MAX_DIM || out > MAX_VOCAB { return None; }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let wbytes = out * blocks * 210;
        let mut s: u32 = 0x2545F491;
        let mut rnd = move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); s };
        let mut data = vec![0u8; wbytes];
        for b in data.iter_mut() { *b = (rnd() >> 24) as u8; }
        for blk in 0..(out * blocks) { data[blk * 210 + 208] = 0x66; data[blk * 210 + 209] = 0x2A; } // half(0.05)
        let wbufs = rot_buffers(ctx, &data);
        let mut xv = vec![0f32; inn];
        for v in xv.iter_mut() { *v = (rnd() >> 8) as f32 / 16_777_216.0 - 0.5; }
        let xbuf = ctx.device.new_buffer_with_data(
            xv.as_ptr() as *const std::ffi::c_void, (inn * 4) as u64,
            MTLResourceOptions::StorageModeShared);
        let ybuf = ctx.device.new_buffer((out * 4) as u64, MTLResourceOptions::StorageModeShared);
        let ybuf2 = ctx.device.new_buffer((out * 4) as u64, MTLResourceOptions::StorageModeShared);
        let run = |ctx: &Ctx, v2: bool, yb: &Buffer, n: usize| -> f64 {
            let cmd = ctx.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for i in 0..n { enc_q6k_sel(enc, ctx, v2, &wbufs[i % wbufs.len()], 0, &xbuf, yb, inn, out, 0.0); }
            enc.end_encoding();
            let t0 = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64()
        };
        run(ctx, false, &ybuf, 2); // warmup
        let have_v2 = ctx.pipeline_q6k_v2.is_some() && out % 8 == 0;
        let max_diff = if have_v2 {
            run(ctx, true, &ybuf2, 2);
            let a = unsafe { std::slice::from_raw_parts(ybuf.contents() as *const f32, out) };
            let b = unsafe { std::slice::from_raw_parts(ybuf2.contents() as *const f32, out) };
            Some(a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max))
        } else { None };
        let t1 = run(ctx, false, &ybuf, iters);
        let (v2_ms, v2_gbs) = if have_v2 {
            let t2 = run(ctx, true, &ybuf2, iters);
            (Some(t2 * 1e3 / iters as f64), Some(wbytes as f64 / (t2 / iters as f64) / 1e9))
        } else { (None, None) };
        // v2b: same kernel, 4 simdgroups per threadgroup (128 threads,
        // 16 rows per threadgroup) — a packing variant.
        let (v2b_ms, v2b_gbs) = if have_v2 && out % 16 == 0 {
            let pipe = ctx.pipeline_q6k_v2.as_ref().unwrap();
            let prm = Q6KV2Params { base_off: 0, blocks: blocks as u32, out_rows: out as u32, cap: 0.0, sg_per_tg: 4 };
            let runb = |ctx: &Ctx, n: usize| -> f64 {
                let cmd = ctx.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for i in 0..n {
                    enc.set_compute_pipeline_state(pipe);
                    enc.set_buffer(0, Some(&wbufs[i % wbufs.len()]), 0);
                    enc.set_buffer(1, Some(&xbuf), 0);
                    enc.set_buffer(2, Some(&ybuf2), 0);
                    enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                                  &prm as *const Q6KV2Params as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 16) as u64, height: 1, depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 });
                }
                enc.end_encoding();
                let t0 = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t0.elapsed().as_secs_f64()
            };
            runb(ctx, 2);
            let t = runb(ctx, iters);
            (Some(t * 1e3 / iters as f64), Some(wbytes as f64 / (t / iters as f64) / 1e9))
        } else { (None, None) };
        // v3 (GEMMA GAP phase): ushort-load mapping, R=4 and R=2 rows
        // per simdgroup, sg_per_tg = 2 (the core's dispatch geometry).
        let runv3 = |ctx: &Ctx, pipe: &ComputePipelineState, rows_per_sg: u64, n: usize| -> f64 {
            let prm = Q6KV2Params { base_off: 0, blocks: blocks as u32, out_rows: out as u32, cap: 0.0, sg_per_tg: 2 };
            let cmd = ctx.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for i in 0..n {
                enc.set_compute_pipeline_state(pipe);
                enc.set_buffer(0, Some(&wbufs[i % wbufs.len()]), 0);
                enc.set_buffer(1, Some(&xbuf), 0);
                enc.set_buffer(2, Some(&ybuf2), 0);
                enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                              &prm as *const Q6KV2Params as *const std::ffi::c_void);
                enc.dispatch_thread_groups(
                    MTLSize { width: (out as u64) / (2 * rows_per_sg), height: 1, depth: 1 },
                    MTLSize { width: 64, height: 1, depth: 1 });
            }
            enc.end_encoding();
            let t0 = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64()
        };
        let (v3_ms, v3_gbs, max_diff3) = if let Some(pipe) = &ctx.pipeline_q6k_v3 {
            if out % 8 == 0 {
                runv3(ctx, pipe, 4, 2);
                let a = unsafe { std::slice::from_raw_parts(ybuf.contents() as *const f32, out) };
                let b = unsafe { std::slice::from_raw_parts(ybuf2.contents() as *const f32, out) };
                let d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let t = runv3(ctx, pipe, 4, iters);
                (Some(t * 1e3 / iters as f64), Some(wbytes as f64 / (t / iters as f64) / 1e9), Some(d))
            } else { (None, None, None) }
        } else { (None, None, None) };
        let (v3r_ms, v3r_gbs) = if let Some(pipe) = &ctx.pipeline_q6k_v3r {
            if out % 8 == 0 {
                runv3(ctx, pipe, 2, 2);
                let t = runv3(ctx, pipe, 2, iters);
                (Some(t * 1e3 / iters as f64), Some(wbytes as f64 / (t / iters as f64) / 1e9))
            } else { (None, None) }
        } else { (None, None) };
        // v4 (DIAGNOSTIC sequence): N_R0=2 rows per simdgroup,
        // 2 simdgroups per threadgroup -> out/4 threadgroups.
        let (v4_ms, v4_gbs, max_diff4) = if let Some(pipe) = &ctx.pipeline_q6k_v4 {
            if out % 4 == 0 {
                let prm = Q6KV2Params { base_off: 0, blocks: blocks as u32, out_rows: out as u32, cap: 0.0, sg_per_tg: 2 };
                let runv4 = |ctx: &Ctx, n: usize| -> f64 {
                    let cmd = ctx.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    for i in 0..n {
                        enc.set_compute_pipeline_state(pipe);
                        enc.set_buffer(0, Some(&wbufs[i % wbufs.len()]), 0);
                        enc.set_buffer(1, Some(&xbuf), 0);
                        enc.set_buffer(2, Some(&ybuf2), 0);
                        enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                                      &prm as *const Q6KV2Params as *const std::ffi::c_void);
                        enc.dispatch_thread_groups(
                            MTLSize { width: (out / 4) as u64, height: 1, depth: 1 },
                            MTLSize { width: 64, height: 1, depth: 1 });
                    }
                    enc.end_encoding();
                    let t0 = std::time::Instant::now();
                    cmd.commit();
                    cmd.wait_until_completed();
                    t0.elapsed().as_secs_f64()
                };
                runv4(ctx, 2);
                let a = unsafe { std::slice::from_raw_parts(ybuf.contents() as *const f32, out) };
                let b = unsafe { std::slice::from_raw_parts(ybuf2.contents() as *const f32, out) };
                let d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let t = runv4(ctx, iters);
                (Some(t * 1e3 / iters as f64), Some(wbytes as f64 / (t / iters as f64) / 1e9), Some(d))
            } else { (None, None, None) }
        } else { (None, None, None) };
        // v5 (SPEED round 4): ggml load-structure port, N_R0=2 rows
        // per simdgroup, 2 simdgroups per threadgroup -> out/4
        // threadgroups (same dispatch shape as v4).
        let (v5_ms, v5_gbs, max_diff5) = if let Some(pipe) = &ctx.pipeline_q6k_v5 {
            if out % 4 == 0 {
                let prm = Q6KV2Params { base_off: 0, blocks: blocks as u32, out_rows: out as u32, cap: 0.0, sg_per_tg: 2 };
                let runv5 = |ctx: &Ctx, n: usize| -> f64 {
                    let cmd = ctx.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    for i in 0..n {
                        enc.set_compute_pipeline_state(pipe);
                        enc.set_buffer(0, Some(&wbufs[i % wbufs.len()]), 0);
                        enc.set_buffer(1, Some(&xbuf), 0);
                        enc.set_buffer(2, Some(&ybuf2), 0);
                        enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                                      &prm as *const Q6KV2Params as *const std::ffi::c_void);
                        enc.dispatch_thread_groups(
                            MTLSize { width: (out / 4) as u64, height: 1, depth: 1 },
                            MTLSize { width: 64, height: 1, depth: 1 });
                    }
                    enc.end_encoding();
                    let t0 = std::time::Instant::now();
                    cmd.commit();
                    cmd.wait_until_completed();
                    t0.elapsed().as_secs_f64()
                };
                runv5(ctx, 2);
                let a = unsafe { std::slice::from_raw_parts(ybuf.contents() as *const f32, out) };
                let b = unsafe { std::slice::from_raw_parts(ybuf2.contents() as *const f32, out) };
                let d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let t = runv5(ctx, iters);
                (Some(t * 1e3 / iters as f64), Some(wbytes as f64 / (t / iters as f64) / 1e9), Some(d))
            } else { (None, None, None) }
        } else { (None, None, None) };
        Some(super::BenchQ6K {
            v1_ms: t1 * 1e3 / iters as f64,
            v1_gbs: wbytes as f64 / (t1 / iters as f64) / 1e9,
            v2_ms, v2_gbs, max_diff, v2b_ms, v2b_gbs,
            v3_ms, v3_gbs, v3r_ms, v3r_gbs, max_diff3,
            v4_ms, v4_gbs, max_diff4,
            v5_ms, v5_gbs, max_diff5,
        })
    }

    /// Q6_K plateau discriminators (Grok/Gemini diagnostic sequence,
    /// 2026-11-30): pipeline occupancy for the three shipped kernels,
    /// same-window v2/v3 references, and the two discriminator kernels
    /// from MSL_Q6KDISC / MSL_Q6KALU_EXTRA. mem = v2's loads with the
    /// dequant replaced by a byte sum; alu = v2's dequant verbatim over
    /// a cache-resident 4-row footprint, rated on VIRTUAL full-shape
    /// bytes. mem ~ DRAM-class + alu ~ plateau-class => instruction
    /// mix; mem ~ plateau => access pattern / MLP.
    pub fn bench_q6k_disc(inn: usize, out: usize, iters: usize) -> Option<super::BenchQ6Disc> {
        let blocks = inn / 256;
        if blocks == 0 || inn > MAX_DIM || out > MAX_VOCAB || out % 8 != 0 { return None; }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let occ = |p: &Option<ComputePipelineState>| -> Option<(u64, u64)> {
            p.as_ref().map(|p| (p.max_total_threads_per_threadgroup(), p.thread_execution_width()))
        };
        let occ_q4v2 = occ(&ctx.pipeline_q4v2);
        let occ_q6v2 = occ(&ctx.pipeline_q6k_v2);
        let occ_q6v3 = occ(&ctx.pipeline_q6k_v3);
        // Discriminator pipelines, compiled in isolation like the rest.
        let pipe_mem = (|| -> Option<ComputePipelineState> {
            let lib = ctx.device.new_library_with_source(MSL_Q6KDISC, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q6_k_mem", None).ok()?;
            ctx.device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        let pipe_alu = (|| -> Option<ComputePipelineState> {
            let src = format!("{}\n{}", MSL_Q6KV2, MSL_Q6KALU_EXTRA);
            let lib = ctx.device.new_library_with_source(&src, &CompileOptions::new()).ok()?;
            let f = lib.get_function("matvec_q6_k_alu", None).ok()?;
            ctx.device.new_compute_pipeline_state_with_function(&f).ok()
        })();
        // Synthetic weights, same generator as bench_q6k.
        let wbytes = out * blocks * 210;
        let mut s: u32 = 0x2545F491;
        let mut rnd = move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); s };
        let mut data = vec![0u8; wbytes];
        for b in data.iter_mut() { *b = (rnd() >> 24) as u8; }
        for blk in 0..(out * blocks) { data[blk * 210 + 208] = 0x66; data[blk * 210 + 209] = 0x2A; }
        let wbuf = ctx.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void, wbytes as u64,
            MTLResourceOptions::StorageModeShared);
        // The ALU kernel's resident footprint: the first 4 rows only.
        let small_bytes = 4 * blocks * 210;
        let wsmall = ctx.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void, small_bytes as u64,
            MTLResourceOptions::StorageModeShared);
        let mut xv = vec![0f32; inn];
        for v in xv.iter_mut() { *v = (rnd() >> 8) as f32 / 16_777_216.0 - 0.5; }
        let xbuf = ctx.device.new_buffer_with_data(
            xv.as_ptr() as *const std::ffi::c_void, (inn * 4) as u64,
            MTLResourceOptions::StorageModeShared);
        let ybuf = ctx.device.new_buffer((out * 4) as u64, MTLResourceOptions::StorageModeShared);
        let prm = Q6KV2Params { base_off: 0, blocks: blocks as u32, out_rows: out as u32, cap: 0.0, sg_per_tg: 2 };
        let run_pipe = |ctx: &Ctx, pipe: &ComputePipelineState, wb: &Buffer, n: usize| -> f64 {
            let cmd = ctx.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for _ in 0..n {
                enc.set_compute_pipeline_state(pipe);
                enc.set_buffer(0, Some(wb), 0);
                enc.set_buffer(1, Some(&xbuf), 0);
                enc.set_buffer(2, Some(&ybuf), 0);
                enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                              &prm as *const Q6KV2Params as *const std::ffi::c_void);
                enc.dispatch_thread_groups(
                    MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                    MTLSize { width: 64, height: 1, depth: 1 });
            }
            enc.end_encoding();
            let t0 = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64()
        };
        let run_v2 = |ctx: &Ctx, n: usize| -> f64 {
            let cmd = ctx.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for _ in 0..n { enc_q6k_sel(enc, ctx, true, &wbuf, 0, &xbuf, &ybuf, inn, out, 0.0); }
            enc.end_encoding();
            let t0 = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64()
        };
        let rate = |t: f64| -> f64 { wbytes as f64 / (t / iters as f64) / 1e9 };
        run_v2(ctx, 2); // warmup
        let v2_gbs = rate(run_v2(ctx, iters));
        let v3_gbs = ctx.pipeline_q6k_v3.as_ref().map(|pipe| {
            run_pipe(ctx, pipe, &wbuf, 2);
            rate(run_pipe(ctx, pipe, &wbuf, iters))
        });
        let mem_gbs = pipe_mem.as_ref().map(|pipe| {
            run_pipe(ctx, pipe, &wbuf, 2);
            rate(run_pipe(ctx, pipe, &wbuf, iters))
        });
        let alu_gbs = pipe_alu.as_ref().map(|pipe| {
            run_pipe(ctx, pipe, &wsmall, 2);
            rate(run_pipe(ctx, pipe, &wsmall, iters))
        });
        Some(super::BenchQ6Disc { occ_q4v2, occ_q6v2, occ_q6v3, v2_gbs, v3_gbs, mem_gbs, alu_gbs })
    }

    // ---------- GPU-resident layer step (SPEED phase 3) ----------
    use super::{toggles, GemmaCache, GemmaModel};
    // The whole per-token forward encoded into ONE command buffer: the
    // residual stream, per-layer activations, and the KV cache all live in
    // GPU buffers; the CPU only uploads the scaled embedding and reads
    // back the final logits. Semantics = the CPU forward's default toggle
    // configuration (see forward_gpu's gate conditions).

    /// KV capacity (positions) of the GPU cache; beyond it the cache
    /// migrates back to the CPU Vecs and the mixed path takes over.
    pub const GPU_KV_CAP: usize = 2048;

    pub struct GpuCache {
        pub k: Vec<Buffer>,
        pub v: Vec<Buffer>,
        pub cap: usize,
        pub layers: usize,
        pub dead: bool,
    }

    struct ResLayer {
        wq: Buffer, wk: Buffer, wv: Option<Buffer>, wo: Buffer,
        wg: Buffer, wu: Buffer, wd: Buffer,
        n_attn: Buffer, n_q: Buffer, n_k: Buffer,
        n_post_attn: Buffer, n_ffn: Buffer, n_post_ffw: Buffer,
        los: f32,
    }

    struct Resident {
        model_key: usize,
        layers: Vec<ResLayer>,
        wemb: Buffer,
        n_out: Buffer,
        fr_swa: Buffer,
        fr_glob: Buffer,
        bx: Buffer, bh: Buffer, bq: Buffer, bk: Buffer, bv: Buffer,
        battn: Buffer, ba: Buffer, bgate: Buffer, bup: Buffer,
        bact: Buffer, bf: Buffer, bxn: Buffer,
    }

    fn f32_buffer(ctx: &Ctx, v: &[f32]) -> Buffer {
        ctx.device.new_buffer_with_data(
            v.as_ptr() as *const std::ffi::c_void, (v.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared)
    }

    fn build_resident(ctx: &mut Ctx, m: &GemmaModel) -> Option<Resident> {
        let cfg = &m.cfg;
        // Applicability: every layer tensor Q4_0, embedding Q6_K.
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let lw = &m.layers_w[l];
            let wb = |ctx: &mut Ctx, name: &str| -> Option<Buffer> {
                let (raw, dtype, _, _) = m.raw(name);
                if dtype != 2 { return None; }
                Some(weight_buffer(ctx, m.ptr as *const u8, m.len, raw.as_ptr(), raw.len()).0)
            };
            layers.push(ResLayer {
                wq: wb(ctx, &lw.q_name)?,
                wk: wb(ctx, &lw.k_name)?,
                wv: if cfg.is_swa(l) { Some(wb(ctx, &lw.v_name)?) } else { None },
                wo: wb(ctx, &lw.o_name)?,
                wg: wb(ctx, &lw.gate_name)?,
                wu: wb(ctx, &lw.up_name)?,
                wd: wb(ctx, &lw.down_name)?,
                n_attn: f32_buffer(ctx, &lw.attn_norm),
                n_q: f32_buffer(ctx, &lw.q_norm),
                n_k: f32_buffer(ctx, &lw.k_norm),
                n_post_attn: f32_buffer(ctx, &lw.post_attn_norm),
                n_ffn: f32_buffer(ctx, &lw.ffn_norm),
                n_post_ffw: f32_buffer(ctx, &lw.post_ffw_norm),
                los: lw.los,
            });
        }
        let (eraw, edtype, _, _) = m.raw("token_embd.weight");
        if edtype != 14 { return None; }
        let wemb = weight_buffer(ctx, m.ptr as *const u8, m.len, eraw.as_ptr(), eraw.len()).0;
        let dev = &ctx.device;
        let alloc = |floats: usize| dev.new_buffer((floats * 4) as u64, MTLResourceOptions::StorageModeShared);
        let max_qkv = (0..cfg.layers).map(|l| cfg.kv_heads[l] * cfg.layer_head_dim(l)).max().unwrap_or(0);
        Some(Resident {
            model_key: m.ptr as usize,
            layers,
            wemb,
            n_out: f32_buffer(ctx, &m.output_norm_w),
            fr_swa: f32_buffer(ctx, &m.swa_freqs),
            fr_glob: f32_buffer(ctx, &m.gfreqs),
            bx: alloc(cfg.hidden), bh: alloc(cfg.hidden),
            bq: alloc(cfg.heads * cfg.head_dim), bk: alloc(max_qkv), bv: alloc(max_qkv),
            battn: alloc(cfg.heads * cfg.head_dim), ba: alloc(cfg.hidden),
            bgate: alloc(cfg.ffn), bup: alloc(cfg.ffn), bact: alloc(cfg.ffn),
            bf: alloc(cfg.hidden), bxn: alloc(cfg.hidden),
        })
    }

    /// Pipelines for the resident-step kernels, compiled lazily so an
    /// MSL_GPU failure degrades to the mixed path instead of killing
    /// Metal entirely (learned 2026-11-29: `half` is a reserved type
    /// name in MSL, and the first resident build failed exactly there).
    #[derive(Clone)]
    pub struct ResPipes {
        rms: ComputePipelineState,
        rope: ComputePipelineState,
        attn: ComputePipelineState,
        add: ComputePipelineState,
        adds: ComputePipelineState,
        act: ComputePipelineState,
        copy: ComputePipelineState,
        cap: ComputePipelineState,
        prep: ComputePipelineState,
        chain: ComputePipelineState,
        tail: ComputePipelineState,
    }

    fn res_pipes(ctx: &mut Ctx) -> Option<ResPipes> {
        if ctx.res_pipes_tried { return ctx.res_pipes.clone(); }
        ctx.res_pipes_tried = true;
        let build = |ctx: &Ctx| -> Result<ResPipes, String> {
            let lib = ctx.device.new_library_with_source(MSL_GPU, &CompileOptions::new())
                .map_err(|e| format!("library: {e:?}"))?;
            let p = |name: &str| -> Result<ComputePipelineState, String> {
                let f = lib.get_function(name, None).map_err(|e| format!("{name}: {e:?}"))?;
                ctx.device.new_compute_pipeline_state_with_function(&f).map_err(|e| format!("{name}: {e:?}"))
            };
            Ok(ResPipes {
                rms: p("rms_norm_g")?, rope: p("rope_g")?, attn: p("attn_g")?,
                add: p("add_g")?, adds: p("adds_g")?, act: p("act_g")?, copy: p("copy_g")?,
                cap: p("softcap_g")?, prep: p("prep_g")?, chain: p("chain_g")?, tail: p("tail_g")?,
            })
        };
        match build(ctx) {
            Ok(pp) => { ctx.res_pipes = Some(pp.clone()); Some(pp) }
            Err(e) => { eprintln!("GEMMA_METAL resident pipelines unavailable: {e}"); None }
        }
    }

    #[repr(C)]
    struct QParams { base_off: u64, blocks: u32 }

    fn enc_q4(enc: &ComputeCommandEncoderRef, ctx: &Ctx, wbuf: &Buffer,
              xbuf: &Buffer, ybuf: &Buffer, inn: usize, out: usize) {
        if q4v3_active(ctx, out) {
            let pipe = ctx.pipeline_q4v3.as_ref().expect("q4 v3 selected but pipeline missing");
            let prm = Q4V2Params { base_off: 0, blocks: (inn / 32) as u32, out_rows: out as u32 };
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(wbuf), 0);
            enc.set_buffer(1, Some(xbuf), 0);
            enc.set_buffer(2, Some(ybuf), 0);
            enc.set_bytes(3, std::mem::size_of::<Q4V2Params>() as u64,
                          &prm as *const Q4V2Params as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 });
            return;
        }
        let v2 = q4v2_active(ctx, out);
        enc_q4_as(enc, ctx, v2, wbuf, xbuf, ybuf, 0, inn, out);
    }

    /// Encode ONE Q6_K matvec with the selected kernel. `cap` > 0 asks
    /// the v2 kernel to apply the final-logit softcap in its epilogue;
    /// the phase-2 kernel has no epilogue, so with cap > 0 and v2
    /// inactive the caller must encode a softcap_g dispatch itself
    /// (the resident head does exactly that).
    fn enc_q6k(enc: &ComputeCommandEncoderRef, ctx: &Ctx, wbuf: &Buffer, base_off: u64,
               xbuf: &Buffer, ybuf: &Buffer, inn: usize, out: usize, cap: f32) {
        if q6k_v5_active(ctx, out) {
            // v5: 2 simdgroups x 2 rows = 4 rows per threadgroup.
            let pipe = ctx.pipeline_q6k_v5.as_ref().expect("q6k v5 selected but pipeline missing");
            let prm = Q6KV2Params { base_off, blocks: (inn / 256) as u32, out_rows: out as u32, cap, sg_per_tg: 2 };
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(wbuf), 0);
            enc.set_buffer(1, Some(xbuf), 0);
            enc.set_buffer(2, Some(ybuf), 0);
            enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                          &prm as *const Q6KV2Params as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: (out / 4) as u64, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 });
            return;
        }
        let v2 = q6k_v2_active(ctx, out);
        enc_q6k_sel(enc, ctx, v2, wbuf, base_off, xbuf, ybuf, inn, out, cap);
    }

    fn enc_q6k_sel(enc: &ComputeCommandEncoderRef, ctx: &Ctx, v2: bool, wbuf: &Buffer,
                   base_off: u64, xbuf: &Buffer, ybuf: &Buffer, inn: usize, out: usize, cap: f32) {
        enc.set_buffer(0, Some(wbuf), 0);
        enc.set_buffer(1, Some(xbuf), 0);
        enc.set_buffer(2, Some(ybuf), 0);
        if v2 {
            let pipe = ctx.pipeline_q6k_v2.as_ref().expect("q6k v2 selected but pipeline missing");
            let prm = Q6KV2Params { base_off, blocks: (inn / 256) as u32, out_rows: out as u32, cap, sg_per_tg: 2 };
            enc.set_compute_pipeline_state(pipe);
            enc.set_bytes(3, std::mem::size_of::<Q6KV2Params>() as u64,
                          &prm as *const Q6KV2Params as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 });
        } else {
            let prm = QParams { base_off, blocks: (inn / 256) as u32 };
            enc.set_compute_pipeline_state(&ctx.pipeline_q6k);
            enc.set_bytes(3, std::mem::size_of::<QParams>() as u64,
                          &prm as *const QParams as *const std::ffi::c_void);
            enc.dispatch_threads(
                MTLSize { width: out as u64 * 256, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 });
        }
    }

    #[repr(C)]
    struct RmsP { n: u32, use_w: u32, eps: f32 }
    fn enc_rms(enc: &ComputeCommandEncoderRef, pp: &ResPipes, x: &Buffer, y: &Buffer,
               w: &Buffer, rows: usize, n: usize, use_w: bool, eps: f32) {
        let prm = RmsP { n: n as u32, use_w: use_w as u32, eps };
        enc.set_compute_pipeline_state(&pp.rms);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(y), 0);
        enc.set_buffer(2, Some(w), 0);
        enc.set_bytes(3, std::mem::size_of::<RmsP>() as u64,
                      &prm as *const RmsP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct RopeP { hd: u32, pos: u32 }
    fn enc_rope(enc: &ComputeCommandEncoderRef, pp: &ResPipes, v: &Buffer, fr: &Buffer,
                heads: usize, hd: usize, pos: usize) {
        let prm = RopeP { hd: hd as u32, pos: pos as u32 };
        enc.set_compute_pipeline_state(&pp.rope);
        enc.set_buffer(0, Some(v), 0);
        enc.set_buffer(1, Some(fr), 0);
        enc.set_bytes(2, std::mem::size_of::<RopeP>() as u64,
                      &prm as *const RopeP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (heads * hd / 2) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct AttnP { hd: u32, qkv_dim: u32, group: u32, npos: u32, pos: u32, win: u32, scale: f32 }
    #[allow(clippy::too_many_arguments)]
    fn enc_attn(enc: &ComputeCommandEncoderRef, pp: &ResPipes, q: &Buffer, kc: &Buffer,
                vc: &Buffer, out: &Buffer, heads: usize, hd: usize, qkv_dim: usize,
                group: usize, npos: usize, pos: usize, win: usize) {
        let prm = AttnP { hd: hd as u32, qkv_dim: qkv_dim as u32, group: group as u32,
                          npos: npos as u32, pos: pos as u32, win: win as u32, scale: 1.0 };
        enc.set_compute_pipeline_state(&pp.attn);
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(kc), 0);
        enc.set_buffer(2, Some(vc), 0);
        enc.set_buffer(3, Some(out), 0);
        enc.set_bytes(4, std::mem::size_of::<AttnP>() as u64,
                      &prm as *const AttnP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: heads as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct AddP { n: u32 }
    fn enc_add(enc: &ComputeCommandEncoderRef, pp: &ResPipes, x: &Buffer, a: &Buffer, n: usize) {
        let prm = AddP { n: n as u32 };
        enc.set_compute_pipeline_state(&pp.add);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(a), 0);
        enc.set_bytes(2, std::mem::size_of::<AddP>() as u64,
                      &prm as *const AddP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct AddsP { n: u32, s: f32 }
    fn enc_adds(enc: &ComputeCommandEncoderRef, pp: &ResPipes, x: &Buffer, f: &Buffer, n: usize, s: f32) {
        let prm = AddsP { n: n as u32, s };
        enc.set_compute_pipeline_state(&pp.adds);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(f), 0);
        enc.set_bytes(2, std::mem::size_of::<AddsP>() as u64,
                      &prm as *const AddsP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    fn enc_act(enc: &ComputeCommandEncoderRef, pp: &ResPipes, g: &Buffer, u: &Buffer, o: &Buffer, n: usize) {
        let prm = AddP { n: n as u32 };
        enc.set_compute_pipeline_state(&pp.act);
        enc.set_buffer(0, Some(g), 0);
        enc.set_buffer(1, Some(u), 0);
        enc.set_buffer(2, Some(o), 0);
        enc.set_bytes(3, std::mem::size_of::<AddP>() as u64,
                      &prm as *const AddP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: ((n + 3) / 4) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct CapP { n: u32, cap: f32 }
    fn enc_softcap(enc: &ComputeCommandEncoderRef, pp: &ResPipes, v: &Buffer, n: usize, cap: f32) {
        let prm = CapP { n: n as u32, cap };
        enc.set_compute_pipeline_state(&pp.cap);
        enc.set_buffer(0, Some(v), 0);
        enc.set_bytes(1, std::mem::size_of::<CapP>() as u64,
                      &prm as *const CapP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct PrepP { hd: u32, heads: u32, kvh: u32, qkv_dim: u32, pos: u32, swa: u32, eps: f32 }
    #[allow(clippy::too_many_arguments)]
    fn enc_prep(enc: &ComputeCommandEncoderRef, pp: &ResPipes, res: &Resident, rl: &ResLayer,
                kc: &Buffer, vc: &Buffer, fr: &Buffer, heads: usize, hd: usize, kvh: usize,
                qkv_dim: usize, pos: usize, swa: bool, eps: f32) {
        let prm = PrepP { hd: hd as u32, heads: heads as u32, kvh: kvh as u32,
                          qkv_dim: qkv_dim as u32, pos: pos as u32, swa: swa as u32, eps };
        enc.set_compute_pipeline_state(&pp.prep);
        enc.set_buffer(0, Some(&res.bq), 0);
        enc.set_buffer(1, Some(&res.bk), 0);
        enc.set_buffer(2, Some(&res.bv), 0);
        enc.set_buffer(3, Some(kc), 0);
        enc.set_buffer(4, Some(vc), 0);
        enc.set_buffer(5, Some(&rl.n_q), 0);
        enc.set_buffer(6, Some(&rl.n_k), 0);
        enc.set_buffer(7, Some(fr), 0);
        enc.set_bytes(8, std::mem::size_of::<PrepP>() as u64,
                      &prm as *const PrepP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct ChainP { n: u32, eps: f32 }
    fn enc_chain(enc: &ComputeCommandEncoderRef, pp: &ResPipes, res: &Resident, rl: &ResLayer,
                 n: usize, eps: f32) {
        let prm = ChainP { n: n as u32, eps };
        enc.set_compute_pipeline_state(&pp.chain);
        enc.set_buffer(0, Some(&res.ba), 0);
        enc.set_buffer(1, Some(&res.bx), 0);
        enc.set_buffer(2, Some(&res.bh), 0);
        enc.set_buffer(3, Some(&rl.n_post_attn), 0);
        enc.set_buffer(4, Some(&rl.n_ffn), 0);
        enc.set_bytes(5, std::mem::size_of::<ChainP>() as u64,
                      &prm as *const ChainP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct TailP { n: u32, eps: f32, los: f32 }
    fn enc_tail(enc: &ComputeCommandEncoderRef, pp: &ResPipes, res: &Resident, rl: &ResLayer,
                n: usize, eps: f32) {
        let prm = TailP { n: n as u32, eps, los: rl.los };
        enc.set_compute_pipeline_state(&pp.tail);
        enc.set_buffer(0, Some(&res.bf), 0);
        enc.set_buffer(1, Some(&res.bx), 0);
        enc.set_buffer(2, Some(&rl.n_post_ffw), 0);
        enc.set_bytes(3, std::mem::size_of::<TailP>() as u64,
                      &prm as *const TailP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    #[repr(C)]
    struct CopyP { n: u32, doff: u32 }
    fn enc_copy(enc: &ComputeCommandEncoderRef, pp: &ResPipes, src: &Buffer, dst: &Buffer, n: usize, doff: usize) {
        let prm = CopyP { n: n as u32, doff: doff as u32 };
        enc.set_compute_pipeline_state(&pp.copy);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        enc.set_bytes(2, std::mem::size_of::<CopyP>() as u64,
                      &prm as *const CopyP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 });
    }

    /// One GPU-resident decode step. Returns None (caller falls back to
    /// the mixed path) when the resident path does not apply: non-default
    /// debug toggles, GEMMA_RESIDENT=off, trace on, non-Q4_0/Q6_K weights,
    /// Metal unavailable, a cache that already holds CPU-side KV, or a
    /// cache that hit the GPU capacity (which first migrates its KV back
    /// into the CPU Vecs).
    pub fn forward_gpu(m: &GemmaModel, token: u32, cache: &mut GemmaCache) -> Option<Vec<f32>> {
        if std::env::var("GEMMA_RESIDENT").map(|v| v == "off").unwrap_or(false) { return None; }
        let tg = toggles();
        let defaults = !tg.trace && !tg.emb_off && tg.los_mode == "end"
            && (tg.qk_mode == "on" || tg.qk_mode == "plus1")
            && tg.rope_mode == "neox" && tg.vk_mode == "raw" && !tg.vnorm_off
            && tg.attn_abs.is_none() && tg.attn_mult.is_none() && tg.acap.is_none()
            && tg.post_mode != "after" && tg.post_mode != "pre" && !tg.norm_swap
            && tg.act_mode == "geglu";
        if !defaults { return None; }
        let cfg = &m.cfg;
        let pos = cache.len;
        if let Some(g) = &cache.gpu {
            if g.dead { return None; }
        } else if pos > 0 {
            // CPU forwards already populated this cache; the GPU buffers
            // do not hold its KV. Mark it dead for the resident path.
            cache.gpu = Some(GpuCache { k: Vec::new(), v: Vec::new(), cap: 0, layers: cfg.layers, dead: true });
            return None;
        }
        let cell = CTX.get_or_init(|| Mutex::new(init()));
        let mut guard = cell.lock().ok()?;
        let ctx = guard.as_mut()?;
        let pp = res_pipes(ctx)?;
        // Resident weights for this model, built once.
        if ctx.resident.as_ref().map(|r| r.model_key) != Some(m.ptr as usize) {
            if ctx.res_declined_key == m.ptr as usize { return None; }
            match build_resident(ctx, m) {
                Some(r) => ctx.resident = Some(r),
                None => { ctx.res_declined_key = m.ptr as usize; return None; }
            }
        }
        // GPU KV cache for this GemmaCache, created on first use.
        let need_new = match &cache.gpu {
            None => true,
            Some(g) => g.layers != cfg.layers,
        };
        if need_new {
            let (mut ks, mut vs) = (Vec::with_capacity(cfg.layers), Vec::with_capacity(cfg.layers));
            for l in 0..cfg.layers {
                let bytes = (GPU_KV_CAP * cfg.kv_heads[l] * cfg.layer_head_dim(l) * 4) as u64;
                ks.push(ctx.device.new_buffer(bytes, MTLResourceOptions::StorageModeShared));
                vs.push(ctx.device.new_buffer(bytes, MTLResourceOptions::StorageModeShared));
            }
            cache.gpu = Some(GpuCache { k: ks, v: vs, cap: GPU_KV_CAP, layers: cfg.layers, dead: false });
        }
        if pos >= GPU_KV_CAP {
            // Migrate the GPU KV back into the CPU Vecs; the mixed path
            // owns this cache from here on.
            let g = cache.gpu.as_ref()?;
            for l in 0..cfg.layers {
                let qd = cfg.kv_heads[l] * cfg.layer_head_dim(l);
                let n = pos * qd;
                cache.k[l] = unsafe { std::slice::from_raw_parts(g.k[l].contents() as *const f32, n) }.to_vec();
                cache.v[l] = unsafe { std::slice::from_raw_parts(g.v[l].contents() as *const f32, n) }.to_vec();
            }
            cache.gpu.as_mut()?.dead = true;
            return None;
        }
        let res = ctx.resident.as_ref()?;
        let gcache = cache.gpu.as_ref()?;
        // Upload the scaled embedding into the residual-stream buffer.
        let emb = m.embed_row(token);
        unsafe {
            let dst = res.bx.contents() as *mut f32;
            for (i, v) in emb.iter().enumerate() { *dst.add(i) = v * m.embed_scale; }
        }
        // PROBE staging check: memcmp layer-0 FFN staged buffers vs the
        // mmap source bytes; report the first differing byte offset.
        if std::env::var_os("GEMMA_RESIDENT_PROBE").is_some() && pos == 0 {
            let lw0 = &m.layers_w[0];
            for (nm, buf) in [(&lw0.gate_name, &res.layers[0].wg), (&lw0.up_name, &res.layers[0].wu),
                              (&lw0.down_name, &res.layers[0].wd), (&lw0.q_name, &res.layers[0].wq)] {
                let srcb = m.tensor_bytes(nm);
                let dst = unsafe { std::slice::from_raw_parts(buf.contents() as *const u8, srcb.len()) };
                let diff = srcb.iter().zip(dst.iter()).position(|(a, b)| a != b);
                eprintln!("PROBE STAGE {nm} len={} first_diff={diff:?}", srcb.len());
            }
        }
        // GEMMA_RESIDENT_PROBE=1: copy five intermediates per layer into a
        // probe buffer (slots: 0 bh post-attn-norm, 1 battn, 2 ba
        // post-attn-postnorm, 3 bf post-ffw-postnorm, 4 bx layer-out) and
        // scan them for NaNs after the wait — the bisect tool for resident
        // correctness bugs.
        let probe = std::env::var_os("GEMMA_RESIDENT_PROBE").is_some();
        const PSL: usize = 16384; // probe slot size in floats (>= ffn 15360: slots must never overlap)
        let probe_buf: Option<Buffer> = if probe {
            Some(ctx.device.new_buffer((cfg.layers * 10 * PSL * 4) as u64, MTLResourceOptions::StorageModeShared))
        } else { None };
        // GEMMA_RESIDENT_SPLIT=1 (debug): commit+wait after every layer
        // instead of one command buffer per token — bisects giant-encoder
        // execution effects from kernel/buffer bugs.
        let split = std::env::var("GEMMA_RESIDENT_SPLIT").map(|v| v == "1").unwrap_or(false);
        let t_enc0 = std::time::Instant::now();
        let mut cmd = ctx.queue.new_command_buffer();
        let mut enc = cmd.new_compute_command_encoder();
        let eps = cfg.rms_eps;
        for l in 0..cfg.layers {
            let rl = &res.layers[l];
            let swa = cfg.is_swa(l);
            let hd = cfg.layer_head_dim(l);
            let kvh = cfg.kv_heads[l];
            let qkv_dim = kvh * hd;
            let fr = if swa { &res.fr_swa } else { &res.fr_glob };
            // attention block
            enc_rms(enc, &pp, &res.bx, &res.bh, &rl.n_attn, 1, cfg.hidden, true, eps);
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bh, pb, cfg.hidden, (l * 10) * PSL); }
            enc_q4(enc, ctx, &rl.wq, &res.bh, &res.bq, cfg.hidden, cfg.heads * hd);
            enc_q4(enc, ctx, &rl.wk, &res.bh, &res.bk, cfg.hidden, qkv_dim);
            if swa {
                enc_q4(enc, ctx, rl.wv.as_ref()?, &res.bh, &res.bv, cfg.hidden, qkv_dim);
            } else if probe {
                // Global layers: V is the RAW K projection (pre-norm,
                // pre-RoPE) — copy it out before bk is normed/roped.
                // (The fused prep_g does this internally; the probe path
                // keeps the unfused sequence for bisect fidelity.)
                enc_copy(enc, &pp, &res.bk, &res.bv, qkv_dim, 0);
            }
            if probe {
                enc_rms(enc, &pp, &res.bq, &res.bq, &rl.n_q, cfg.heads, hd, true, eps);
                enc_rms(enc, &pp, &res.bk, &res.bk, &rl.n_k, kvh, hd, true, eps);
                enc_rope(enc, &pp, &res.bq, fr, cfg.heads, hd, pos);
                enc_rope(enc, &pp, &res.bk, fr, kvh, hd, pos);
                // Weightless per-head V norm (llama.cpp gemma4 graph).
                enc_rms(enc, &pp, &res.bv, &res.bv, &res.bv, kvh, hd, false, eps);
                // KV append (normed+roped K, normed V), then attention.
                enc_copy(enc, &pp, &res.bk, &gcache.k[l], qkv_dim, pos * qkv_dim);
                enc_copy(enc, &pp, &res.bv, &gcache.v[l], qkv_dim, pos * qkv_dim);
            } else {
                // Fused: QK-norms + RoPE + V handling + KV append.
                enc_prep(enc, &pp, res, rl, &gcache.k[l], &gcache.v[l], fr,
                         cfg.heads, hd, kvh, qkv_dim, pos, swa, eps);
            }
            enc_attn(enc, &pp, &res.bq, &gcache.k[l], &gcache.v[l], &res.battn,
                     cfg.heads, hd, qkv_dim, cfg.heads / kvh, pos + 1, pos,
                     if swa { cfg.sliding_window } else { 0 });
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.battn, pb, cfg.heads * hd, (l * 10 + 1) * PSL); }
            enc_q4(enc, ctx, &rl.wo, &res.battn, &res.ba, cfg.heads * hd, cfg.hidden);
            // FFN block head: post-attn norm + residual add + FFN norm.
            if probe {
                enc_rms(enc, &pp, &res.ba, &res.ba, &rl.n_post_attn, 1, cfg.hidden, true, eps);
                if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.ba, pb, cfg.hidden, (l * 10 + 2) * PSL); }
                enc_add(enc, &pp, &res.bx, &res.ba, cfg.hidden);
                enc_rms(enc, &pp, &res.bx, &res.bh, &rl.n_ffn, 1, cfg.hidden, true, eps);
            } else {
                // Fused: post-attn RMSNorm + residual add + FFN RMSNorm.
                enc_chain(enc, &pp, res, rl, cfg.hidden, eps);
            }
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bh, pb, cfg.hidden, (l * 10 + 5) * PSL); }
            if std::env::var("GEMMA_RESIDENT_FFN_MIX").map(|v| v == "1").unwrap_or(false) {
                // DEBUG bypass: route gate/up through the mixed path's own
                // buffers (xbuf in, ybuf out) + GPU copies, inside the
                // resident stream — bisects buffer identity vs stream state.
                enc_copy(enc, &pp, &res.bh, &ctx.xbuf, cfg.hidden, 0);
                enc_q4(enc, ctx, &rl.wg, &ctx.xbuf, &ctx.ybuf, cfg.hidden, cfg.ffn);
                enc_copy(enc, &pp, &ctx.ybuf, &res.bgate, cfg.ffn, 0);
                enc_q4(enc, ctx, &rl.wu, &ctx.xbuf, &ctx.ybuf, cfg.hidden, cfg.ffn);
                enc_copy(enc, &pp, &ctx.ybuf, &res.bup, cfg.ffn, 0);
            } else {
                enc_q4(enc, ctx, &rl.wg, &res.bh, &res.bgate, cfg.hidden, cfg.ffn);
                enc_q4(enc, ctx, &rl.wu, &res.bh, &res.bup, cfg.hidden, cfg.ffn);
            }
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bgate, pb, cfg.ffn, (l * 10 + 6) * PSL); }
            enc_act(enc, &pp, &res.bgate, &res.bup, &res.bact, cfg.ffn);
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bact, pb, cfg.ffn, (l * 10 + 7) * PSL); }
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bup, pb, cfg.ffn, (l * 10 + 9) * PSL); }
            enc_q4(enc, ctx, &rl.wd, &res.bact, &res.bf, cfg.ffn, cfg.hidden);
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bf, pb, cfg.hidden, (l * 10 + 8) * PSL); }
            // Fused: post-FFN RMSNorm (in place on bf, so the probe
            // slots keep their meaning) + scaled residual add.
            enc_tail(enc, &pp, res, rl, cfg.hidden, eps);
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bf, pb, cfg.hidden, (l * 10 + 3) * PSL); }
            if let Some(pb) = &probe_buf { enc_copy(enc, &pp, &res.bx, pb, cfg.hidden, (l * 10 + 4) * PSL); }
            if split {
                enc.end_encoding();
                let ts = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                eprintln!("SPLIT L{l} {:.3}ms", ts.elapsed().as_secs_f64() * 1e3);
                cmd = ctx.queue.new_command_buffer();
                enc = cmd.new_compute_command_encoder();
            }
        }
        // head: output norm + tied Q6_K lm_head
        enc_rms(enc, &pp, &res.bx, &res.bxn, &res.n_out, 1, cfg.hidden, true, eps);
        // Final-logit softcap on GPU (SPEED phase 5): fused into the v2
        // lm_head epilogue when v2 is active, else a softcap_g dispatch.
        // Either way the CPU readback below is a plain copy — the old
        // per-token 262k-element CPU tanh map after the wait is gone.
        let q6v2 = q6k_v2_active(ctx, cfg.vocab);
        enc_q6k(enc, ctx, &res.wemb, 0, &res.bxn, &ctx.ybuf_big, cfg.hidden, cfg.vocab,
                if q6v2 { cfg.final_softcap } else { 0.0 });
        if !q6v2 && cfg.final_softcap > 0.0 {
            enc_softcap(enc, &pp, &ctx.ybuf_big, cfg.vocab, cfg.final_softcap);
        }
        enc.end_encoding();
        ctx.stat_enc_res += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        if split { eprintln!("SPLIT HEAD {:.3}ms", t0.elapsed().as_secs_f64() * 1e3); }
        ctx.stat_wall_res += t0.elapsed().as_secs_f64();
        ctx.stat_n_res += 1;
        if let Some(pb) = &probe_buf {
            let base = pb.contents() as *const f32;
            for l in 0..cfg.layers {
                let hd = cfg.layer_head_dim(l);
                for s in 0..10usize {
                    let n = if s == 1 { cfg.heads * hd } else if s == 6 || s == 7 || s == 9 { cfg.ffn } else { cfg.hidden };
                    let sl = unsafe { std::slice::from_raw_parts(base.add((l * 10 + s) * PSL), n) };
                    let nan = sl.iter().filter(|v| v.is_nan()).count();
                    let rms = (sl.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
                    eprintln!("PROBE L{l} s{s} rms={rms:.4} nan={nan} inf={} max={:.3}", sl.iter().filter(|v| v.is_infinite()).count(), sl.iter().fold(0.0f32, |a, &v| a.max(v.abs())));
                    if l == 0 && s == 7 && nan > 0 {
                        let g = unsafe { std::slice::from_raw_parts(base.add(6 * PSL), cfg.ffn) };
                        let u = unsafe { std::slice::from_raw_parts(base.add(9 * PSL), cfg.ffn) };
                        for (i, v) in sl.iter().enumerate() {
                            if v.is_nan() { eprintln!("PROBE ACTNAN i={i} gate={:.6} up={:.6}", g[i], u[i]); }
                        }
                    }
                    if l == 0 && nan > 0 && nan < 100 {
                        let idx: Vec<usize> = sl.iter().enumerate()
                            .filter(|(_, v)| v.is_nan()).map(|(i, _)| i).collect();
                        eprintln!("PROBE L0 s{s} nan_idx={idx:?}");
                    }
                }
            }
            let lg = unsafe { std::slice::from_raw_parts(ctx.ybuf_big.contents() as *const f32, cfg.vocab) };
            eprintln!("PROBE LOGITS nan={}", lg.iter().filter(|v| v.is_nan()).count());
        }
        let t_rb0 = std::time::Instant::now();
        let logits: Vec<f32> = unsafe {
            std::slice::from_raw_parts(ctx.ybuf_big.contents() as *const f32, cfg.vocab)
        }.to_vec();
        ctx.stat_rb_res += t_rb0.elapsed().as_secs_f64();
        cache.len += 1;
        Some(logits)
    }
}

/// Forward-pass wall-time split (SPEED phase 3 profiling): (forwards,
/// total ms, matvec-call ms, attention-loop ms) accumulated process-wide.
/// "Other" = total - matvec - attn: norms, RoPE, QK/V norms, activations,
/// residual adds, embedding, head norm + softcap.
static FWD_STATS: std::sync::Mutex<(u64, f64, f64, f64)> = std::sync::Mutex::new((0, 0.0, 0.0, 0.0));

fn fwd_add(total_ms: f64) {
    if let Ok(mut s) = FWD_STATS.lock() { s.0 += 1; s.1 += total_ms; }
}
fn matvec_add(ms: f64) {
    if let Ok(mut s) = FWD_STATS.lock() { s.2 += ms; }
}
fn attn_add(ms: f64) {
    if let Ok(mut s) = FWD_STATS.lock() { s.3 += ms; }
}

/// (n, total_ms, matvec_ms, attn_ms) snapshot for gemma_run.
pub fn forward_stats() -> (u64, f64, f64, f64) {
    FWD_STATS.lock().map(|s| *s).unwrap_or((0, 0.0, 0.0, 0.0))
}

/// Result of the standalone Q4_0 kernel microbenchmark (SPEED phase 4).
pub struct BenchQ4 {
    pub v1_ms: f64,
    pub v1_gbs: f64,
    pub v2_ms: Option<f64>,
    pub v2_gbs: Option<f64>,
    pub max_diff: Option<f32>,
    pub v3_ms: Option<f64>,
    pub v3_gbs: Option<f64>,
    pub max_diff3: Option<f32>,
}

#[cfg(target_os = "macos")]
pub fn bench_q4(inn: usize, out: usize, iters: usize) -> Option<BenchQ4> {
    metal_q4::bench_q4(inn, out, iters)
}
#[cfg(not(target_os = "macos"))]
pub fn bench_q4(_inn: usize, _out: usize, _iters: usize) -> Option<BenchQ4> { None }

/// Result of the standalone Q6_K kernel microbenchmark (SPEED phase 5).
pub struct BenchQ6K {
    pub v1_ms: f64,
    pub v1_gbs: f64,
    pub v2_ms: Option<f64>,
    pub v2_gbs: Option<f64>,
    pub max_diff: Option<f32>,
    pub v2b_ms: Option<f64>,
    pub v2b_gbs: Option<f64>,
    pub v3_ms: Option<f64>,
    pub v3_gbs: Option<f64>,
    pub v3r_ms: Option<f64>,
    pub v3r_gbs: Option<f64>,
    pub max_diff3: Option<f32>,
    pub v4_ms: Option<f64>,
    pub v4_gbs: Option<f64>,
    pub max_diff4: Option<f32>,
    pub v5_ms: Option<f64>,
    pub v5_gbs: Option<f64>,
    pub max_diff5: Option<f32>,
}

#[cfg(target_os = "macos")]
pub fn bench_q6k(inn: usize, out: usize, iters: usize) -> Option<BenchQ6K> {
    metal_q4::bench_q6k(inn, out, iters)
}
#[cfg(not(target_os = "macos"))]
pub fn bench_q6k(_inn: usize, _out: usize, _iters: usize) -> Option<BenchQ6K> { None }

/// Result of the Q6_K plateau discriminator bench (diagnostic
/// sequence, 2026-11-30). Occupancy entries are
/// (max_total_threads_per_threadgroup, thread_execution_width);
/// alu_gbs is rated on VIRTUAL full-shape bytes (see bench fn).
pub struct BenchQ6Disc {
    pub occ_q4v2: Option<(u64, u64)>,
    pub occ_q6v2: Option<(u64, u64)>,
    pub occ_q6v3: Option<(u64, u64)>,
    pub v2_gbs: f64,
    pub v3_gbs: Option<f64>,
    pub mem_gbs: Option<f64>,
    pub alu_gbs: Option<f64>,
}

#[cfg(target_os = "macos")]
pub fn bench_q6k_disc(inn: usize, out: usize, iters: usize) -> Option<BenchQ6Disc> {
    metal_q4::bench_q6k_disc(inn, out, iters)
}
#[cfg(not(target_os = "macos"))]
pub fn bench_q6k_disc(_inn: usize, _out: usize, _iters: usize) -> Option<BenchQ6Disc> { None }

/// Metal dispatch stats (commit+wait wall time per kernel family).
#[cfg(target_os = "macos")]
pub fn metal_stats() -> Option<String> { metal_q4::stats_string() }
#[cfg(not(target_os = "macos"))]
pub fn metal_stats() -> Option<String> { None }

fn metal_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GEMMA_METAL").map(|v| v == "1").unwrap_or(false))
}

fn core_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GEMMA_CORE").map(|v| v == "1").unwrap_or(false))
}

/// GEMMA GAP phase prototype toggle: build the core graph with the
/// F2 attention-prep fold switched on in isolation (Attn op carries
/// prep; the Q/K/V norm, RoPE, V-norm and KV-append stages collapse
/// into the attention dispatch). Default off = shipped graph.
fn attn_prep_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GEMMA_CORE_ATTN_PREP").map(|v| v == "1").unwrap_or(false))
}

/// SPEED round 3 (2026-11-30): f16 KV storage for the core path
/// (GEMMA_CORE_KV_F16=1). Halves the KV arena and its read traffic;
/// a different numeric regime by design (llama.cpp/LM Studio run
/// f16 KV too), gated against LM Studio greedy + top-20 logit
/// overlap — never token-exactness vs the f32 reference. Default
/// OFF; the f32 path is untouched and remains the reference.
/// CUDA-graph single-step decode for the Gemma core path.
/// Default on; UNDERKEEL_GEMMA_GRAPH_DECODE=0 restores the direct
/// host-embed + encode_token_argmax step exactly.
fn gemma_graph_decode_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GEMMA_GRAPH_DECODE").map(|v| v != "0").unwrap_or(true))
}

pub(crate) fn core_kv_f16_enabled() -> bool {
    // GEMMA_CORE_KV_F16, when set, is authoritative (1 = f16, anything
    // else = f32): the exact opt-out that restores the reference regime.
    if let Ok(v) = std::env::var("GEMMA_CORE_KV_F16") {
        return v == "1";
    }
    match crate::core::KvFmt::from_env_explicit() {
        // An explicit f32 request is the exact reference; honor it exactly.
        Some(crate::core::KvFmt::F32) => false,
        // f16 requested, or q8_0 requested: the core does not store q8_0
        // yet, and f16 is the widest format it honors. It is strictly
        // smaller and faster than the old silent f32 fallback a q8_0
        // request used to land on.
        Some(_) => true,
        // No request at all: default to f16, matching llama.cpp. The old
        // default silently ran f32, the largest and slowest format, and
        // cost a measured ~2% of decode at every depth on Gemma-4-12B
        // (2026-12-06 A/B, RAZER-GEMMA4-KV-DEFAULT-2026-12-06).
        None => true,
    }
}

/// DIAGNOSTIC sequence (2026-11-30): stacked-row matvecs in the core
/// graph — q|k|v (and gate|up) issued as ONE dispatch over contiguous
/// arena rows instead of 3 (resp. 2). Pure addressing: the builder
/// already stages those tensors back-to-back (every Q4_0 tensor at
/// inn=3840 with out % 16 == 0 has a 256-exact byte length, so the
/// stage() alignment inserts no gaps — asserted at build, with a
/// fallback to the separate ops), and the q/k/v activation region
/// is one arena block whose per-layer sub-offsets the downstream
/// ops read. No weight layout changes. Measured +~0.31 tok/s,
/// token-exact (BOS/France/France-256), in the 2026-11-30
/// diagnostic sequence → compiled-in DEFAULT;
/// GEMMA_CORE_STACKED=0 (or =off) restores the separate ops.
fn stacked_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GEMMA_CORE_STACKED").map(|v| v != "off" && v != "0").unwrap_or(true))
}

/// Dispatch-reduction fusions (Op::Prep + Op::TailNorm peephole):
/// compiled-in DEFAULT; GEMMA_KEEL_FUSE=0 disables.
fn keel_fuse_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("GEMMA_KEEL_FUSE") {
        Ok(v) => v != "off" && v != "0",
        Err(_) => std::env::var("GEMMA_KEEL_Q4").map(|v| v != "off" && v != "0").unwrap_or(true),
    })
}

fn raw_len(m: &GemmaModel, name: &str, want: u32) -> Option<u64> {
    let (raw, dtype, _, _) = m.raw(name);
    if dtype != want { None } else { Some(raw.len() as u64) }
}

fn core_stage_f32(rt: &mut crate::core::Runtime, v: &[f32]) -> crate::core::TensorRef {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    rt.stage(bytes, crate::core::Fmt::F32, 1, v.len() as u64)
}

fn core_stage_raw(
    rt: &mut crate::core::Runtime,
    m: &GemmaModel,
    name: &str,
    fmt: crate::core::Fmt,
) -> Option<crate::core::TensorRef> {
    let (raw, dtype, d0, d1) = m.raw(name);
    let want = match fmt {
        crate::core::Fmt::Q4_0 => 2,
        crate::core::Fmt::Q4_K => 12,
        crate::core::Fmt::Q5_K => 13,
        crate::core::Fmt::Q6_K => 14,
        crate::core::Fmt::Q8_0 => 8,
        crate::core::Fmt::Mxfp4 => 39,
        crate::core::Fmt::F16 => 1,
        crate::core::Fmt::BF16 => 30,
        crate::core::Fmt::F32 => 0,
        crate::core::Fmt::Q2K => return None,
        crate::core::Fmt::MlxQ4 => return None,
        crate::core::Fmt::MlxQ2 => return None,
    };
    if dtype != want {
        return None;
    }
    Some(rt.stage(raw, fmt, d1 as u64, d0 as u64))
}

/// Build the Gemma graph for the general runtime core (CORE extraction
/// phase). ALL Gemma semantics live here, expressed as op choice +
/// parameters + data tables: global layers have no V matvec (a Copy
/// expresses V = raw K projection), the weightless V norm is an
/// RmsNorm op with `w: None`, the two RoPE tables are TensorRefs
/// chosen per layer, layer_output_scale is the Tail op's scalar. The
/// core itself stays architecture-independent.
fn build_core_graph(m: &GemmaModel, rt: &mut crate::core::Runtime) -> Option<crate::core::Graph> {
    use crate::core::{Addr, Fmt, Graph, Op, Prologue};
    let cfg = &m.cfg;
    let eps = cfg.rms_eps;
    // ---- pass 1: arena capacities (must mirror pass 2 exactly) ----
    let mut wtotal: u64 = 0;
    for l in 0..cfg.layers {
        let lw = &m.layers_w[l];
        for name in [&lw.q_name, &lw.k_name, &lw.o_name, &lw.gate_name, &lw.up_name, &lw.down_name] {
            wtotal += crate::core::align256(raw_len(m, name, 2)?);
        }
        if cfg.is_swa(l) {
            wtotal += crate::core::align256(raw_len(m, &lw.v_name, 2)?);
        }
        for v in [&lw.attn_norm, &lw.q_norm, &lw.k_norm, &lw.post_attn_norm, &lw.ffn_norm, &lw.post_ffw_norm] {
            wtotal += crate::core::align256((v.len() * 4) as u64);
        }
    }
    wtotal += crate::core::align256(raw_len(m, "token_embd.weight", 14)?);
    wtotal += crate::core::align256((m.output_norm_w.len() * 4) as u64);
    wtotal += crate::core::align256((m.swa_freqs.len() * 4) as u64);
    wtotal += crate::core::align256((m.gfreqs.len() * 4) as u64);
    let max_qkv = (0..cfg.layers).map(|l| cfg.kv_heads[l] * cfg.layer_head_dim(l)).max().unwrap_or(0);
    let q_dim = cfg.heads * cfg.head_dim;
    const MAX_BATCH: usize = 64;
    const MAX_SPEC_BATCH: usize = 8;
    let slot_floats = [
        cfg.hidden * MAX_BATCH,
        cfg.hidden * MAX_BATCH,
        (q_dim + 2 * max_qkv) * MAX_BATCH,
        q_dim * MAX_BATCH,
        cfg.hidden * MAX_BATCH,
        2 * cfg.ffn * MAX_BATCH,
        cfg.ffn * MAX_BATCH,
        cfg.hidden * MAX_BATCH,
        cfg.hidden * MAX_BATCH,
        cfg.vocab * MAX_SPEC_BATCH,
    ];
    let atotal: u64 = slot_floats.iter().map(|f| crate::core::align256((f * 4) as u64)).sum();
    if let Err(e) = rt.begin_model(wtotal, atotal) {
        eprintln!("underkeel: {e}");
        return None;
    }
    // ---- activation slots (sized for MAX_BATCH=64; logits sized for MAX_SPEC_BATCH=8) ----
    let bx = rt.act_alloc((cfg.hidden * 4 * MAX_BATCH) as u64);
    let bh = rt.act_alloc((cfg.hidden * 4 * MAX_BATCH) as u64);
    let bqkv = rt.act_alloc(((q_dim + 2 * max_qkv) * 4 * MAX_BATCH) as u64);
    let bq = bqkv;
    let bk = bqkv + (q_dim * 4) as u64;
    let bv = bk + (max_qkv * 4) as u64;
    let battn = rt.act_alloc((q_dim * 4 * MAX_BATCH) as u64);
    let ba = rt.act_alloc((cfg.hidden * 4 * MAX_BATCH) as u64);
    let bgu = rt.act_alloc((2 * cfg.ffn * 4 * MAX_BATCH) as u64);
    let bgate = bgu;
    let bup = bgu + (cfg.ffn * 4) as u64;
    let bact = rt.act_alloc((cfg.ffn * 4 * MAX_BATCH) as u64);
    let bf = rt.act_alloc((cfg.hidden * 4 * MAX_BATCH) as u64);
    let bxn = rt.act_alloc((cfg.hidden * 4 * MAX_BATCH) as u64);
    let logits = rt.act_alloc((cfg.vocab * 4 * MAX_SPEC_BATCH) as u64);
    // ---- pass 2: stage weights, emit ops ----
    let fr_swa = core_stage_f32(rt, &m.swa_freqs);
    let fr_glob = core_stage_f32(rt, &m.gfreqs);
    let mut ops: Vec<Op> = Vec::with_capacity(cfg.layers * 18 + 3);
    for l in 0..cfg.layers {
        let lw = &m.layers_w[l];
        let swa = cfg.is_swa(l);
        let hd = cfg.layer_head_dim(l);
        let kvh = cfg.kv_heads[l];
        let qkv_dim = kvh * hd;
        let fr = if swa { fr_swa } else { fr_glob };
        let wq = core_stage_raw(rt, m, &lw.q_name, Fmt::Q4_0)?;
        let wk = core_stage_raw(rt, m, &lw.k_name, Fmt::Q4_0)?;
        let wv = if swa { Some(core_stage_raw(rt, m, &lw.v_name, Fmt::Q4_0)?) } else { None };
        let wo = core_stage_raw(rt, m, &lw.o_name, Fmt::Q4_0)?;
        let wg = core_stage_raw(rt, m, &lw.gate_name, Fmt::Q4_0)?;
        let wu = core_stage_raw(rt, m, &lw.up_name, Fmt::Q4_0)?;
        let wd = core_stage_raw(rt, m, &lw.down_name, Fmt::Q4_0)?;
        let n_attn = core_stage_f32(rt, &lw.attn_norm);
        let n_q = core_stage_f32(rt, &lw.q_norm);
        let n_k = core_stage_f32(rt, &lw.k_norm);
        let n_post_attn = core_stage_f32(rt, &lw.post_attn_norm);
        let n_ffn = core_stage_f32(rt, &lw.ffn_norm);
        let n_post_ffw = core_stage_f32(rt, &lw.post_ffw_norm);
        // attention block. NOTE (CORE step F finding): the F1 Rms
        // prologues and the F2 attention-prep fold were MEASURED
        // net-negative in the final A/B (folded core 15.3-15.5 vs
        // hand-rolled 17.9-18.3, same window) — a redundant
        // per-threadgroup reduction costs more than the stage it
        // removes, catastrophically so at lm_head width (32,768
        // threadgroups re-reducing the input). The kernels remain
        // in core.rs (gated, token-exact); this graph uses the
        // unfused stages, which measured at parity in step A.
        // Per-layer q/k/v slot offsets. Stacking off: the historical
        // bq/bk/bv slots. Stacking on: layer-exact contiguous offsets
        // inside the shared region, matching the merged dispatch.
        let stacked = stacked_enabled();
        let (lq, lk, lv) = if stacked {
            (bqkv,
             bqkv + (cfg.heads * hd * 4) as u64,
             bqkv + ((cfg.heads * hd + qkv_dim) * 4) as u64)
        } else {
            (bq, bk, bv)
        };
        ops.push(Op::RmsNorm { x: bx, y: bh, w: Some(n_attn), rows: 1, n: cfg.hidden, eps });
        // Stacked-row merge: q|k|v are staged back-to-back in the
        // arena (asserted here; no gaps because every tensor length
        // at inn=3840 is 256-exact), so a widened TensorRef lets ONE
        // dispatch write all projections contiguously at lq/lk/lv.
        let merged_qkv = if stacked {
            let adj = wk.off == wq.off + wq.len
                && wv.map_or(true, |v| v.off == wk.off + wk.len);
            if adj {
                let rows = cfg.heads * hd + qkv_dim + if swa { qkv_dim } else { 0 };
                Some(crate::core::TensorRef {
                    off: wq.off,
                    len: wq.len + wk.len + wv.map_or(0, |v| v.len),
                    fmt: Fmt::Q4_0,
                    rows: rows as u64,
                    cols: cfg.hidden as u64,
                })
            } else { None }
        } else { None };
        let use_prep = keel_fuse_enabled() && !attn_prep_enabled();
        if let Some(wqkv) = merged_qkv {
            let rows = cfg.heads * hd + qkv_dim + if swa { qkv_dim } else { 0 };
            ops.push(Op::Matvec { w: wqkv, x: bh, y: lq, inn: cfg.hidden, out: rows, pro: Prologue::None, cap: 0.0 });
            if !swa && !attn_prep_enabled() && !use_prep {
                // Global layers: V is the RAW K projection (pre-norm,
                // pre-RoPE), copied from the merged K rows.
                ops.push(Op::Copy { src: Addr::Act(lk), dst: Addr::Act(lv), n: qkv_dim, dst_per_pos: 0 });
            }
        } else {
            ops.push(Op::Matvec { w: wq, x: bh, y: lq, inn: cfg.hidden, out: cfg.heads * hd, pro: Prologue::None, cap: 0.0 });
            ops.push(Op::Matvec { w: wk, x: bh, y: lk, inn: cfg.hidden, out: qkv_dim, pro: Prologue::None, cap: 0.0 });
            if let Some(wv) = wv {
                ops.push(Op::Matvec { w: wv, x: bh, y: lv, inn: cfg.hidden, out: qkv_dim, pro: Prologue::None, cap: 0.0 });
            } else if !attn_prep_enabled() && !use_prep {
                // Global layers: V is the RAW K projection (pre-norm, pre-RoPE).
                // (With the prep fold the attention kernel reads the K slot
                // as V itself, so the copy is not emitted.)
                ops.push(Op::Copy { src: Addr::Act(lk), dst: Addr::Act(lv), n: qkv_dim, dst_per_pos: 0 });
            }
        }
        if attn_prep_enabled() {
            // GEMMA GAP prototype: the whole attention block as ONE
            // dispatch — Q/K norms, RoPEs, weightless V norm and the
            // KV appends happen inside the attention kernel (the F2
            // fold, isolated; see the step-F note above for why it
            // was never measured on its own).
            ops.push(Op::Attn {
                q: lq,
                k: lk,
                v: lv,
                layer: l,
                out: battn,
                heads: cfg.heads,
                hd,
                kvh,
                win: if swa { cfg.sliding_window } else { 0 },
                scale: 1.0,
                prep: Some(crate::core::AttnPrep { nq: n_q, nk: n_k, fr, v_from_k: !swa, eps, v_norm: true }),
                sinks: None,
            });
        } else if use_prep {
            ops.push(Op::Prep {
                q: lq,
                k: lk,
                v: lv,
                layer: l,
                nq: n_q,
                nk: n_k,
                fr,
                heads: cfg.heads,
                kvh,
                hd,
                swa,
                eps,
            });
            ops.push(Op::Attn {
                q: lq,
                k: lk,
                v: lv,
                layer: l,
                out: battn,
                heads: cfg.heads,
                hd,
                kvh,
                win: if swa { cfg.sliding_window } else { 0 },
                scale: 1.0,
                prep: None,
                sinks: None,
            });
        } else {
        ops.push(Op::RmsNorm { x: lq, y: lq, w: Some(n_q), rows: cfg.heads, n: hd, eps });
        ops.push(Op::RmsNorm { x: lk, y: lk, w: Some(n_k), rows: kvh, n: hd, eps });
        ops.push(Op::Rope { v: lq, fr, heads: cfg.heads, hd });
        ops.push(Op::Rope { v: lk, fr, heads: kvh, hd });
        // Weightless per-head V norm (llama.cpp gemma4 graph).
        ops.push(Op::RmsNorm { x: lv, y: lv, w: None, rows: kvh, n: hd, eps });
        ops.push(Op::Copy { src: Addr::Act(lk), dst: Addr::KvK(l), n: qkv_dim, dst_per_pos: qkv_dim });
        ops.push(Op::Copy { src: Addr::Act(lv), dst: Addr::KvV(l), n: qkv_dim, dst_per_pos: qkv_dim });
        ops.push(Op::Attn {
            q: lq,
            k: lk,
            v: lv,
            layer: l,
            out: battn,
            heads: cfg.heads,
            hd,
            kvh,
            win: if swa { cfg.sliding_window } else { 0 },
            scale: 1.0,
            prep: None,
            sinks: None,
        });
        }
        ops.push(Op::Matvec { w: wo, x: battn, y: ba, inn: cfg.heads * hd, out: cfg.hidden, pro: Prologue::None, cap: 0.0 });
        // FFN block: Chain (post-attn norm + residual add + FFN norm),
        // gate/up, activation, down, Tail (post-FFN norm + scaled add).
        ops.push(Op::Chain { ba, bx, bh, wpa: n_post_attn, wff: n_ffn, n: cfg.hidden, eps });
        // Stacked-row merge for gate|up: staged back-to-back in the
        // arena and bgate/bup are consecutive slots of exactly
        // ffn floats, so one widened dispatch covers both.
        let merged_gu = if stacked && wu.off == wg.off + wg.len
            && bup == bgate + (cfg.ffn * 4) as u64 {
            Some(crate::core::TensorRef {
                off: wg.off,
                len: wg.len + wu.len,
                fmt: Fmt::Q4_0,
                rows: (2 * cfg.ffn) as u64,
                cols: cfg.hidden as u64,
            })
        } else { None };
        if let Some(wgu) = merged_gu {
            ops.push(Op::Matvec { w: wgu, x: bh, y: bgate, inn: cfg.hidden, out: 2 * cfg.ffn, pro: Prologue::None, cap: 0.0 });
        } else {
            ops.push(Op::Matvec { w: wg, x: bh, y: bgate, inn: cfg.hidden, out: cfg.ffn, pro: Prologue::None, cap: 0.0 });
            ops.push(Op::Matvec { w: wu, x: bh, y: bup, inn: cfg.hidden, out: cfg.ffn, pro: Prologue::None, cap: 0.0 });
        }
        // GeGLU activation as its own stage. The F3 ActPair fold
        // (CORE step C) also measured net-negative in step F
        // (17.10 with it vs 18.08 for the step-A graph in a
        // lower-load window): every down-matvec threadgroup
        // re-evaluates the activation (incl. tanh) for the full
        // FFN vector. The kernel stays in core.rs, gated exact;
        // this graph does not use it.
        ops.push(Op::Act { g: bgate, u: bup, o: bact, n: cfg.ffn });
        ops.push(Op::Matvec { w: wd, x: bact, y: bf, inn: cfg.ffn, out: cfg.hidden, pro: Prologue::None, cap: 0.0 });
        ops.push(Op::Tail { bf, bx, wpf: n_post_ffw, n: cfg.hidden, eps, los: lw.los });
    }
    // head: output norm + tied Q6_K lm_head (+ softcap). The F4
    // Rms-prologue fold here was the single most expensive fold
    // measured (see the step F note in the layer loop): the norm
    // stays a standalone stage in this graph.
    let wemb = core_stage_raw(rt, m, "token_embd.weight", Fmt::Q6_K)?;
    rt.set_embed_q6k(wemb, cfg.hidden, m.embed_scale);
    let n_out = core_stage_f32(rt, &m.output_norm_w);
    rt.finish_staging();
    ops.push(Op::RmsNorm { x: bx, y: bxn, w: Some(n_out), rows: 1, n: cfg.hidden, eps });
    let q6v2 = rt.q6k_v2_active(cfg.vocab);
    let cap = if q6v2 { cfg.final_softcap } else { 0.0 };
    ops.push(Op::Matvec { w: wemb, x: bxn, y: logits, inn: cfg.hidden, out: cfg.vocab, pro: Prologue::None, cap });
    if cap == 0.0 && cfg.final_softcap > 0.0 {
        ops.push(Op::Softcap { v: logits, n: cfg.vocab, cap: cfg.final_softcap });
    }
    // Peephole fusion: Op::Tail immediately followed by single-row Op::RmsNorm
    // on the same residual buffer bx -> Op::TailNorm (removes 48 dispatches/tok).
    if keel_fuse_enabled() {
        let mut fused = Vec::with_capacity(ops.len());
        let mut i = 0;
        while i < ops.len() {
            if i + 1 < ops.len() {
                if let (
                    Op::Tail { bf, bx, wpf, n, eps, los },
                    Op::RmsNorm { x, y, w: Some(wnext), rows: 1, n: n2, eps: eps2 },
                ) = (&ops[i], &ops[i + 1])
                {
                    if *x == *bx && *n == *n2 && *eps == *eps2 {
                        fused.push(Op::TailNorm {
                            bf: *bf,
                            bx: *bx,
                            bh: *y,
                            wpf: *wpf,
                            wnext: *wnext,
                            n: *n,
                            eps: *eps,
                            los: *los,
                        });
                        i += 2;
                        continue;
                    }
                }
            }
            fused.push(ops[i].clone());
            i += 1;
        }
        ops = fused;
    }
    Some(Graph { ops, x: bx, logits, vocab: cfg.vocab })
}

/// One decode step on the general runtime core. Returns None (the
/// caller falls back to the hand-rolled paths) under the same contract
/// as the resident path: non-default debug toggles, a cache that
/// already holds CPU-side KV, or a cache that hit the GPU capacity
/// (which first migrates its KV back into the CPU Vecs).
pub fn forward_core(m: &GemmaModel, token: u32, cache: &mut GemmaCache) -> Option<Vec<f32>> {
    use crate::core;
    let tg = toggles();
    let defaults = !tg.trace && !tg.emb_off && tg.los_mode == "end"
        && (tg.qk_mode == "on" || tg.qk_mode == "plus1")
        && tg.rope_mode == "neox" && tg.vk_mode == "raw" && !tg.vnorm_off
        && tg.attn_abs.is_none() && tg.attn_mult.is_none() && tg.acap.is_none()
        && tg.post_mode != "after" && tg.post_mode != "pre" && !tg.norm_swap
        && tg.act_mode == "geglu";
    if !defaults {
        return None;
    }
    let cfg = &m.cfg;
    let pos = cache.len;
    if let Some(kv) = &cache.core {
        if kv.dead {
            return None;
        }
    } else if pos > 0 {
        // CPU forwards already populated this cache; the core KV buffer
        // does not hold its KV. Mark it dead for the core path.
        cache.core = Some(core::KvState::dead(cfg.layers));
        return None;
    }
    let cell = core::runtime();
    let mut guard = cell.lock().ok()?;
    let rt = guard.as_mut()?;
    let key = m.ptr as usize;
    if rt.graph_key != key {
        match build_core_graph(m, rt) {
            Some(g) => {
                rt.graph = Some(g);
                rt.graph_key = key;
            }
            None => return None,
        }
    }
    // Core KV state for this GemmaCache, created on first use.
    if cache.core.is_none() {
        let cap = cache.max_ctx.max(256);
        let kv_f16 = core_kv_f16_enabled() && rt.kv_f16_ok();
        let kv_fmt = if kv_f16 { core::KvFmt::F16 } else { core::KvFmt::F32 };
        let esz: u64 = if kv_f16 { 2 } else { 4 };
        let (mut k_off, mut v_off) = (Vec::with_capacity(cfg.layers), Vec::with_capacity(cfg.layers));
        let mut total: u64 = 0;
        for l in 0..cfg.layers {
            let bytes = (cap * cfg.kv_heads[l] * cfg.layer_head_dim(l)) as u64 * esz;
            k_off.push(total);
            total += bytes;
            v_off.push(total);
            total += bytes;
        }
        let buf = rt.alloc_kv(total)?;
        cache.core = Some(core::KvState { buf: Some(buf), k_off, v_off, cap, layers: cfg.layers, dead: false, kv_fmt });
    }
    // Capacity migration: copy the GPU KV back into the CPU Vecs; the
    // CPU/mixed paths own this cache from here on.
    let migrate = |m: &GemmaModel, cache: &mut GemmaCache| {
        let cfg = &m.cfg;
        let pos = cache.len;
        if let Some(kv) = &cache.core {
            if let Some(buf) = &kv.buf {
                for l in 0..cfg.layers {
                    let qd = cfg.kv_heads[l] * cfg.layer_head_dim(l);
                    let n = pos * qd;
                    let (mut kk, mut vv) = (vec![0f32; n], vec![0f32; n]);
                    if kv.is_f16() {
                        core::read_buffer_f16_as_f32(buf, kv.k_off[l], &mut kk);
                        core::read_buffer_f16_as_f32(buf, kv.v_off[l], &mut vv);
                    } else {
                        core::read_buffer_f32(buf, kv.k_off[l], &mut kk);
                        core::read_buffer_f32(buf, kv.v_off[l], &mut vv);
                    }
                    cache.k[l] = kk;
                    cache.v[l] = vv;
                }
            }
        }
        if let Some(kv) = &mut cache.core {
            kv.dead = true;
        }
    };
    if pos >= cache.core.as_ref()?.cap {
        migrate(m, cache);
        return None;
    }
    let mut graph = rt.graph.take()?;
    let emb = m.embed_row(token);
    let scaled: Vec<f32> = emb.iter().map(|v| v * m.embed_scale).collect();
    rt.write_act(graph.x, &scaled);
    let kv = cache.core.as_ref()?;
    let out = rt.encode_token(&graph, kv, pos);
    rt.graph = Some(graph);
    match out {
        Some(logits) => {
            cache.len += 1;
            Some(logits)
        }
        None => {
            // A mid-generation decline must not strand the cache: hand
            // its KV back to the CPU paths before declining.
            if pos > 0 {
                migrate(m, cache);
            }
            None
        }
    }
}

/// Greedy decode step on the general runtime core: runs the forward graph
/// + 2-stage GPU argmax in ONE command buffer and reads back only 4 bytes.
pub fn forward_core_greedy(m: &GemmaModel, token: u32, cache: &mut GemmaCache) -> Option<u32> {
    use crate::core;
    let tg = toggles();
    let defaults = !tg.trace && !tg.emb_off && tg.los_mode == "end"
        && (tg.qk_mode == "on" || tg.qk_mode == "plus1")
        && tg.rope_mode == "neox" && tg.vk_mode == "raw" && !tg.vnorm_off
        && tg.attn_abs.is_none() && tg.attn_mult.is_none() && tg.acap.is_none()
        && tg.post_mode != "after" && tg.post_mode != "pre" && !tg.norm_swap
        && tg.act_mode == "geglu";
    if !defaults {
        return None;
    }
    let cfg = &m.cfg;
    let pos = cache.len;
    if let Some(kv) = &cache.core {
        if kv.dead {
            return None;
        }
    } else if pos > 0 {
        cache.core = Some(core::KvState::dead(cfg.layers));
        return None;
    }
    let cell = core::runtime();
    let mut guard = cell.lock().ok()?;
    let rt = guard.as_mut()?;
    let key = m.ptr as usize;
    if rt.graph_key != key {
        match build_core_graph(m, rt) {
            Some(g) => {
                rt.graph = Some(g);
                rt.graph_key = key;
            }
            None => return None,
        }
    }
    if cache.core.is_none() {
        let cap = cache.max_ctx.max(256);
        let kv_f16 = core_kv_f16_enabled() && rt.kv_f16_ok();
        let kv_fmt = if kv_f16 { core::KvFmt::F16 } else { core::KvFmt::F32 };
        let esz: u64 = if kv_f16 { 2 } else { 4 };
        let (mut k_off, mut v_off) = (Vec::with_capacity(cfg.layers), Vec::with_capacity(cfg.layers));
        let mut total: u64 = 0;
        for l in 0..cfg.layers {
            let bytes = (cap * cfg.kv_heads[l] * cfg.layer_head_dim(l)) as u64 * esz;
            k_off.push(total);
            total += bytes;
            v_off.push(total);
            total += bytes;
        }
        let buf = rt.alloc_kv(total)?;
        cache.core = Some(core::KvState { buf: Some(buf), k_off, v_off, cap, layers: cfg.layers, dead: false, kv_fmt });
    }
    if pos >= cache.core.as_ref()?.cap {
        return None;
    }
    let graph = rt.graph.take()?;
    let kv = cache.core.as_ref()?;
    let out = if gemma_graph_decode_enabled() {
        // CUDA-graph decode step: GPU embed (embed_cfg carries
        // embed_scale via set_embed_q6k) + captured graph launch
        // replaces ~600 direct launches and the host embed copy.
        rt.encode_token_gpu_embed_argmax(&graph, kv, pos, token)
    } else {
        let emb = m.embed_row(token);
        let scaled: Vec<f32> = emb.iter().map(|v| v * m.embed_scale).collect();
        rt.write_act(graph.x, &scaled);
        rt.encode_token_argmax(&graph, kv, pos)
    };
    rt.graph = Some(graph);
    if let Some(id) = out {
        cache.len += 1;
        return Some(id);
    }
    None
}

/// Zero-bubble pipelined greedy decode of `count` tokens on the general core.
pub fn forward_core_greedy_steps(m: &GemmaModel, first_tok: u32, count: usize, cache: &mut GemmaCache) -> Option<Vec<u32>> {
    use crate::core;
    let tg = toggles();
    let defaults = !tg.trace && !tg.emb_off && tg.los_mode == "end"
        && (tg.qk_mode == "on" || tg.qk_mode == "plus1")
        && tg.rope_mode == "neox" && tg.vk_mode == "raw" && !tg.vnorm_off
        && tg.attn_abs.is_none() && tg.attn_mult.is_none() && tg.acap.is_none()
        && tg.post_mode != "after" && tg.post_mode != "pre" && !tg.norm_swap
        && tg.act_mode == "geglu";
    if !defaults {
        return None;
    }
    let pos = cache.len;
    let kv = cache.core.as_ref()?;
    if kv.dead || pos + count > kv.cap {
        return None;
    }
    let cell = core::runtime();
    let mut guard = cell.lock().ok()?;
    let rt = guard.as_mut()?;
    if rt.graph_key != m.ptr as usize {
        return None;
    }
    let graph = rt.graph.take()?;
    let out = rt.encode_tokens_greedy_async(&graph, kv, pos, first_tok, count);
    rt.graph = Some(graph);
    if let Some(toks) = out {
        cache.len += count;
        return Some(toks);
    }
    None
}

/// Batched greedy forward for `tokens` (len 2..=8) on the general core:
/// appends all `k` KV entries causally and returns either `[pred_last]` (`all_logits = false`)
/// or `[pred_0, ..., pred_{k-1}]` (`all_logits = true`).
pub fn forward_core_batch_greedy(
    m: &GemmaModel,
    tokens: &[u32],
    all_logits: bool,
    cache: &mut GemmaCache,
) -> Option<Vec<u32>> {
    use crate::core;
    let k = tokens.len();
    if k < 2 || k > 64 || (all_logits && k > 8) {
        return None;
    }
    let tg = toggles();
    let defaults = !tg.trace && !tg.emb_off && tg.los_mode == "end"
        && (tg.qk_mode == "on" || tg.qk_mode == "plus1")
        && tg.rope_mode == "neox" && tg.vk_mode == "raw" && !tg.vnorm_off
        && tg.attn_abs.is_none() && tg.attn_mult.is_none() && tg.acap.is_none()
        && tg.post_mode != "after" && tg.post_mode != "pre" && !tg.norm_swap
        && tg.act_mode == "geglu";
    if !defaults {
        return None;
    }
    let cfg = &m.cfg;
    let pos = cache.len;
    if let Some(kv) = &cache.core {
        if kv.dead {
            return None;
        }
    } else if pos > 0 {
        cache.core = Some(core::KvState::dead(cfg.layers));
        return None;
    }
    let cell = core::runtime();
    let mut guard = cell.lock().ok()?;
    let rt = guard.as_mut()?;
    let key = m.ptr as usize;
    if rt.graph_key != key {
        match build_core_graph(m, rt) {
            Some(g) => {
                rt.graph = Some(g);
                rt.graph_key = key;
            }
            None => return None,
        }
    }
    if cache.core.is_none() {
        let cap = cache.max_ctx.max(256);
        let kv_f16 = core_kv_f16_enabled() && rt.kv_f16_ok();
        let kv_fmt = if kv_f16 { core::KvFmt::F16 } else { core::KvFmt::F32 };
        let esz: u64 = if kv_f16 { 2 } else { 4 };
        let (mut k_off, mut v_off) = (Vec::with_capacity(cfg.layers), Vec::with_capacity(cfg.layers));
        let mut total: u64 = 0;
        for l in 0..cfg.layers {
            let bytes = (cap * cfg.kv_heads[l] * cfg.layer_head_dim(l)) as u64 * esz;
            k_off.push(total);
            total += bytes;
            v_off.push(total);
            total += bytes;
        }
        let buf = rt.alloc_kv(total)?;
        cache.core = Some(core::KvState { buf: Some(buf), k_off, v_off, cap, layers: cfg.layers, dead: false, kv_fmt });
    }
    if pos + k > cache.core.as_ref()?.cap {
        return None;
    }
    let graph = rt.graph.take()?;
    let kv = cache.core.as_ref()?;
    let out = rt.encode_batch_greedy(&graph, kv, pos, tokens, all_logits);
    rt.graph = Some(graph);
    if let Some(preds) = out {
        cache.len += k;
        return Some(preds);
    }
    None
}

pub fn core_stats() -> Option<String> {
    let cell = crate::core::runtime();
    let guard = cell.lock().ok()?;
    let rt = guard.as_ref()?;
    if rt.stat_n == 0 {
        return None;
    }
    let n = rt.stat_n as f64;
    Some(format!(
        "n={} enc_ms={:.2}/tok wall_ms={:.2}/tok total_wall_ms={:.1}",
        rt.stat_n,
        rt.stat_enc * 1e3 / n,
        rt.stat_wall * 1e3 / n,
        rt.stat_wall * 1e3
    ))
}

pub struct GemmaCache {
    pub k: Vec<Vec<f32>>, // per layer, flat [pos * kv_dim]
    pub v: Vec<Vec<f32>>,
    pub len: usize,
    /// Dynamic GPU KV capacity (unlocked >2048 via Split-K FlashDecoding + attn_flash_b).
    pub max_ctx: usize,
    /// Step 10 (Deck): attention-chain ownership: 0 = CPU cache is
    /// authoritative, 1 = GPU-resident KV (gpu::matvec_attn) owns
    /// this cache's K/V, 2 = migrated back / chain disabled,
    /// 3 = the megakernel session (Track B4) owns this cache's K/V
    /// in its own STATE rings; other paths must reset before use
    /// (engine.rs owns that protocol).
    pub attn_state: u8,
    /// Unique id for this cache instance (GPU KV ownership key).
    pub attn_id: u64,
    /// GPU-resident KV state (SPEED phase 3): Some while the Metal
    /// resident path owns this cache's forward steps. The CPU k/v Vecs
    /// stay empty until a capacity migration copies the GPU cache back.
    #[cfg(target_os = "macos")]
    pub gpu: Option<metal_q4::GpuCache>,
    /// General-core KV state (CORE extraction phase): Some while the
    /// runtime-core path owns this cache's forward steps. Same
    /// ownership/migration contract as `gpu`.
    pub core: Option<crate::core::KvState>,
    /// Track B4: the persistent-megakernel session (Deck Vulkan),
    /// built lazily on the first eligible request. Some while the
    /// session's GPU state exists; `attn_state == 3` is what marks
    /// its KV as authoritative for this cache.
    #[cfg(feature = "gpu")]
    pub mega: Option<crate::megakernel::MegaSession>,
}

static NEXT_ATTN_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl GemmaCache {
    pub fn new(layers: usize) -> GemmaCache {
        Self::with_max_ctx(layers, 4096)
    }

    pub fn with_max_ctx(layers: usize, max_ctx: usize) -> GemmaCache {
        GemmaCache {
            k: vec![Vec::new(); layers],
            v: vec![Vec::new(); layers],
            len: 0,
            max_ctx: max_ctx.max(256),
            attn_state: 0,
            attn_id: NEXT_ATTN_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            #[cfg(target_os = "macos")]
            gpu: None,
            core: None,
            #[cfg(feature = "gpu")]
            mega: None,
        }
    }
}

fn rms_of(v: &[f32]) -> f32 {
    (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
}

impl GemmaModel {
    /// Batched greedy forward for 2..=8 tokens (prefill when `all_logits=false`,
    /// speculative `verify(k)` when `all_logits=true`). Returns `None` if unsupported.
    pub fn forward_batch_greedy(
        &self,
        tokens: &[u32],
        all_logits: bool,
        cache: &mut GemmaCache,
    ) -> Option<Vec<u32>> {
        if metal_enabled() && core_enabled() {
            let __t0 = std::time::Instant::now();
            if let Some(preds) = forward_core_batch_greedy(self, tokens, all_logits, cache) {
                fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
                return Some(preds);
            }
        }
        None
    }

    /// Pre-compile batched Metal pipelines for `ks` before timed decode.
    pub fn prewarm_batch(&self, ks: &[usize]) {
        if metal_enabled() && core_enabled() {
            let cell = crate::core::runtime();
            if let Ok(guard) = cell.lock() {
                if let Some(rt) = guard.as_ref() {
                    if let Some(g) = rt.graph.as_ref() {
                        rt.prewarm_batch_pipes(g, ks);
                    }
                }
            }
        }
    }

    /// Prefill a prompt using batched forward chunks (up to 8 tokens/pass) when available,
    /// returning the greedy next token after the final prompt token.
    pub fn prefill_greedy(&self, prompt: &[u32], cache: &mut GemmaCache) -> u32 {
        let mut idx = 0usize;
        let mut next = 0u32;
        let batch_prefill = std::env::var("GEMMA_BATCH_PREFILL")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false);
        while idx < prompt.len() {
            let rem = prompt.len() - idx;
            if batch_prefill && rem >= 2 {
                let k = rem.min(8);
                if let Some(preds) = self.forward_batch_greedy(&prompt[idx..idx + k], false, cache) {
                    next = preds[0];
                    idx += k;
                    continue;
                }
            }
            next = self.forward_greedy(prompt[idx], cache);
            idx += 1;
        }
        next
    }

    /// Zero-RAM lossless speculative greedy decoding via N-gram / prompt-lookup drafting
    /// + batched target `verify(k)` with exact KV-trimming (zero repair pass!).
    /// Falls back to `n=1` `forward_greedy` whenever no N-gram match exists (zero overhead).
    /// Returns `(generated_tokens, spec_rounds, spec_drafted, spec_accepted, n1_steps)`.
    pub fn generate_spec_ngram(
        &self,
        prompt: &[u32],
        first_tok: u32,
        count: usize,
        cache: &mut GemmaCache,
    ) -> (Vec<u32>, usize, usize, usize, usize) {
        let max_k: usize = std::env::var("GEMMA_SPEC_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .clamp(2, 8);
        let d_max = max_k - 1;
        let mut history: Vec<u32> = Vec::with_capacity(prompt.len() + count + 8);
        history.extend_from_slice(prompt);
        history.push(first_tok);
        let mut out: Vec<u32> = Vec::with_capacity(count);
        out.push(first_tok);
        let mut cur_tok = first_tok;
        let (mut rounds, mut drafted, mut accepted, mut n1_steps) = (0usize, 0usize, 0usize, 0usize);

        while out.len() < count {
            let need = count - out.len();
            let want = d_max.min(need);
            let hlen = history.len();
            let mut draft: Vec<u32> = Vec::with_capacity(want);
            // 1. Look up the MOST RECENT matching suffix (len 8 down to 2).
            //    Taking the most recent match avoids re-drafting stale earlier mismatches,
            //    and cyclic extension covers tight periodic runs cleanly.
            let max_ng = 8usize.min(hlen.saturating_sub(1));
            let mut best_match: Option<(usize, usize)> = None; // (cont_start, avail)
            'search: for ng in (2..=max_ng).rev() {
                if hlen <= ng {
                    continue;
                }
                let pat = &history[hlen - ng..hlen];
                for start in (0..=(hlen - ng - 1)).rev() {
                    if &history[start..start + ng] == pat {
                        let cont_start = start + ng;
                        let avail = hlen - cont_start;
                        best_match = Some((cont_start, avail));
                        break 'search;
                    }
                }
            }
            if let Some((cont_start, avail)) = best_match {
                for j in 0..want {
                    draft.push(history[cont_start + (j % avail)]);
                }
            } else if hlen >= 2 && history[hlen - 1] == history[hlen - 2] {
                for _ in 0..want {
                    draft.push(cur_tok);
                }
            }

            if !draft.is_empty() {
                let k = 1 + draft.len();
                let mut inp = Vec::with_capacity(k);
                inp.push(cur_tok);
                inp.extend_from_slice(&draft);
                let base_pos = cache.len;
                if let Some(preds) = self.forward_batch_greedy(&inp, true, cache) {
                    rounds += 1;
                    drafted += draft.len();
                    // Verify greedily: preds[j] is the target prediction after inp[j].
                    // inp[0] = cur_tok -> preds[0] is ALWAYS exact next token.
                    let mut n_acc = 0usize;
                    let mut committed = 0usize;
                    for j in 0..draft.len() {
                        let p = preds[j];
                        out.push(p);
                        history.push(p);
                        committed += 1;
                        if p == draft[j] {
                            n_acc += 1;
                            if out.len() >= count {
                                // Trim KV to exact committed prefix
                                cache.len = base_pos + committed;
                                accepted += n_acc;
                                return (out, rounds, drafted, accepted, n1_steps);
                            }
                        } else {
                            // First mismatch at draft[j]: commit preds[j], trim KV!
                            cur_tok = p;
                            cache.len = base_pos + committed;
                            accepted += n_acc;
                            break;
                        }
                    }
                    if n_acc == draft.len() {
                        // All drafts matched! Bonus token preds[draft.len()] is ALSO exact!
                        let bonus = preds[draft.len()];
                        out.push(bonus);
                        history.push(bonus);
                        cur_tok = bonus;
                        // All k = 1 + draft.len() input tokens are valid in KV (base_pos + k)
                        cache.len = base_pos + k;
                        accepted += n_acc;
                    }
                    continue;
                }
            }

            // No N-gram hit (or batch unavailable): zero-overhead n=1 step
            let nxt = self.forward_greedy(cur_tok, cache);
            n1_steps += 1;
            out.push(nxt);
            history.push(nxt);
            cur_tok = nxt;
        }
        (out, rounds, drafted, accepted, n1_steps)
    }

    /// Pipelined greedy decode of `count` steps starting from `first_tok`
    /// (zero CPU-GPU sync bubbles between tokens when GEMMA_ASYNC_DECODE is active).
    pub fn forward_greedy_steps(&self, first_tok: u32, count: usize, cache: &mut GemmaCache) -> Vec<u32> {
        #[cfg(target_os = "macos")]
        if metal_enabled() && core_enabled() {
            let async_on = match std::env::var("GEMMA_ASYNC_DECODE") {
                Ok(v) => v != "0" && v != "off",
                Err(_) => std::env::var("GEMMA_KEEL_Q4").map(|v| v != "0" && v != "off").unwrap_or(true),
            };
            if async_on {
                let __t0 = std::time::Instant::now();
                if let Some(toks) = forward_core_greedy_steps(self, first_tok, count, cache) {
                    fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
                    return toks;
                }
            }
        }
        let mut out = Vec::with_capacity(count);
        let mut next = first_tok;
        for _ in 0..count {
            out.push(next);
            next = self.forward_greedy(next, cache);
        }
        out
    }

    /// Greedy decode step: returns argmax token id directly (uses GPU argmax
    /// on the general core when GEMMA_GPU_ARGMAX is active, avoiding the 1 MB
    /// logits readback and CPU scan).
    pub fn forward_greedy(&self, token: u32, cache: &mut GemmaCache) -> u32 {
        #[cfg(target_os = "macos")]
        if metal_enabled() && core_enabled() {
            let gpu_argmax = match std::env::var("GEMMA_GPU_ARGMAX") {
                Ok(v) => v != "0" && v != "off",
                Err(_) => std::env::var("GEMMA_KEEL_Q4").map(|v| v != "0" && v != "off").unwrap_or(true),
            };
            if gpu_argmax {
                let __t0 = std::time::Instant::now();
                if let Some(id) = forward_core_greedy(self, token, cache) {
                    fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
                    return id;
                }
            }
        }
        #[cfg(all(not(target_os = "macos"), feature = "gpu"))]
        if crate::gpu::argmax_enabled() {
            let (l, id) = self.forward_impl(token, cache, true);
            if let Some(id) = id {
                return id;
            }
            return l.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32).unwrap_or(0);
        }
        let logits = self.forward(token, cache);
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    /// Round 6 (Deck): GPU-resident layer loop. When the whole token
    /// is eligible for both GPU chains and the toggles are at their
    /// verified defaults, run every layer as ONE GPU submit with the
    /// rms_norms / residual adds / los scale folded in
    /// (gpu::resident_*), keeping the residual stream on the GPU and
    /// reading it back once at the end. Returns the final residual
    /// stream. Returns None BEFORE any GPU work if any layer is
    /// ineligible (the caller then runs the per-layer loop); a failure
    /// after the first layer has submitted panics, mirroring the
    /// attention chain's mid-token rule (earlier layers' KV for this
    /// token exists only on the GPU).
    #[cfg(feature = "gpu")]
    fn forward_resident(&self, x: &[f32], cache: &mut GemmaCache, pos: usize, tg: &Toggles) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let hidden = x.len();
        if hidden != cfg.hidden || !crate::gpu::q4_i8() {
            return None;
        }
        if tg.post_mode != "in" || tg.los_mode != "end" || tg.act_mode != "geglu" {
            return None;
        }
        // Pre-flight every layer before any GPU work.
        for l in 0..cfg.layers {
            let lw = &self.layers_w[l];
            let hd = cfg.layer_head_dim(l);
            let freqs: &[f32] = if cfg.is_swa(l) { &self.swa_freqs } else { &self.gfreqs };
            if lw.q_norm.len() != hd || lw.k_norm.len() != hd || freqs.len() != hd / 2 {
                return None;
            }
            let (_, gdt, ginn, gout) = self.raw(lw.gate_name.as_str());
            let (_, udt, uinn, uout) = self.raw(lw.up_name.as_str());
            let (_, ddt, dinn, _) = self.raw(lw.down_name.as_str());
            if gdt != 2 || udt != 2 || ddt != 2 {
                return None;
            }
            if ginn != hidden || uinn != hidden || gout != uout || dinn != gout || gout % 32 != 0 {
                return None;
            }
        }
        crate::gpu::resident_begin(x)?;
        for l in 0..cfg.layers {
            let lw = &self.layers_w[l];
            let hd = cfg.layer_head_dim(l);
            let kvh = cfg.kv_heads[l];
            let (qraw, _, qinn, qout) = self.raw(lw.q_name.as_str());
            let (kraw, _, kinn, kout) = self.raw(lw.k_name.as_str());
            let (oraw, _, oinn, oout) = self.raw(lw.o_name.as_str());
            let vreq = if cfg.is_swa(l) {
                let (vraw, _, vinn, vout) = self.raw(lw.v_name.as_str());
                Some((lw.v_name.as_str(), vraw, vinn, vout))
            } else {
                None
            };
            let (graw, _, ginn, gout) = self.raw(lw.gate_name.as_str());
            let (uraw, _, uinn, uout) = self.raw(lw.up_name.as_str());
            let (draw, _, dinn, dout) = self.raw(lw.down_name.as_str());
            let attn_post_w: &[f32] = if tg.norm_swap { &lw.post_ffw_norm } else { &lw.post_attn_norm };
            let ffw_post_w: &[f32] = if tg.norm_swap { &lw.post_attn_norm } else { &lw.post_ffw_norm };
            let args = crate::gpu::AttnArgs {
                cache_id: cache.attn_id,
                layer: l,
                heads: cfg.heads,
                kvh,
                hd,
                pos,
                win: if cfg.is_swa(l) { cfg.sliding_window as i32 } else { -1 },
                eps: cfg.rms_eps,
                swa: cfg.is_swa(l),
            };
            let freqs: &[f32] = if cfg.is_swa(l) { &self.swa_freqs } else { &self.gfreqs };
            let ok = crate::gpu::resident_layer(
                &args,
                (lw.q_name.as_str(), qraw, qinn, qout),
                (lw.k_name.as_str(), kraw, kinn, kout),
                vreq,
                (lw.o_name.as_str(), oraw, oinn, oout),
                &lw.q_norm,
                &lw.k_norm,
                freqs,
                (lw.gate_name.as_str(), graw, ginn, gout),
                (lw.up_name.as_str(), uraw, uinn, uout),
                (lw.down_name.as_str(), draw, dinn, dout),
                (&format!("gemma.l{l}.attn_norm"), &lw.attn_norm),
                (&format!("gemma.l{l}.post_attn"), attn_post_w),
                (&format!("gemma.l{l}.ffn_norm"), &lw.ffn_norm),
                (&format!("gemma.l{l}.post_ffw"), ffw_post_w),
                lw.los,
            );
            if ok.is_none() {
                panic!("resident layer failed mid-token at layer {l}");
            }
            cache.attn_state = 1;
        }
        crate::gpu::resident_end(hidden)
    }

    /// One decode step: feed `token` at position `pos` (== cache.len), return logits.
    pub fn forward(&self, token: u32, cache: &mut GemmaCache) -> Vec<f32> {
        self.forward_impl(token, cache, false).0
    }

    /// forward() body; with `greedy_head` set, a successful GPU
    /// argmax head returns (empty logits, Some(id)) right after the
    /// final norm, skipping the logits readback + softcap.
    fn forward_impl(&self, token: u32, cache: &mut GemmaCache, greedy_head: bool) -> (Vec<f32>, Option<u32>) {
        let __t0 = std::time::Instant::now();
        // SPEED phase 3: GPU-resident layer step (one command buffer per
        // token, activations + KV cache on GPU). Engages only under
        // GEMMA_METAL=1 with every debug toggle at its verified default;
        // any other configuration keeps the mixed CPU/Metal path below.
        #[cfg(target_os = "macos")]
        if metal_enabled() {
            // CORE extraction phase: the general runtime core is opt-in
            // (GEMMA_CORE=1) and tried first; the hand-rolled resident
            // path remains the default and the fallback.
            if core_enabled() {
                if let Some(out) = forward_core(self, token, cache) {
                    fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
                    return (out, None);
                }
            }
            if let Some(out) = metal_q4::forward_gpu(self, token, cache) {
                fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
                return (out, None);
            }
        }
        let cfg = &self.cfg;
        let tg = toggles();
        let trace = tg.trace;
        let pos = cache.len;
        // GEMMA_EMBSCALE=off disables the sqrt(hidden) embedding scale.
        let scale_emb = if tg.emb_off { 1.0 } else { self.embed_scale };
        let mut x: Vec<f32> = self.embed_row(token).iter().map(|v| v * scale_emb).collect();
        if trace && pos == 0 { eprintln!("TRACE L0 x_emb[0..6]={:?} rms={:.4}", &x[..6], rms_of(&x)); }
        // Step 10 (Deck): attention-chain fusion eligibility for the
        // WHOLE token, decided before any layer runs (gpu::matvec_attn).
        // If any layer is ineligible the token stays on the CPU path;
        // if a GPU-owned cache outgrew the resident cap its KV is
        // migrated back to the CPU Vecs once, here, before use.
        let mut attn_fuse = false;
        #[cfg(feature = "gpu")]
        {
            if cache.attn_state != 2 && crate::gpu::attn_fuse_enabled() && !tg.trace
                && tg.qk_mode != "off" && tg.rope_mode == "neox" && tg.vk_mode == "raw"
                && !tg.vnorm_off && tg.attn_abs.is_none() && tg.attn_mult.is_none()
                && tg.acap.is_none() && tg.post_mode != "pre"
            {
                if cache.attn_state == 1 && pos >= crate::gpu::ATTN_CAP {
                    let mut ok = true;
                    for l in 0..cfg.layers {
                        match crate::gpu::attn_kv_dump(cache.attn_id, l) {
                            Some((kk, vv)) => {
                                cache.k[l] = kk;
                                cache.v[l] = vv;
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        cache.attn_state = 2;
                    } else {
                        panic!("attn KV migration failed at pos {pos}");
                    }
                } else if pos < crate::gpu::ATTN_CAP {
                    attn_fuse = true;
                    for l in 0..cfg.layers {
                        let lw = &self.layers_w[l];
                        let hd = cfg.layer_head_dim(l);
                        if hd != 256 && hd != 512 {
                            attn_fuse = false;
                            break;
                        }
                        let (_, qdt, _, _) = self.raw(lw.q_name.as_str());
                        let (_, kdt, _, _) = self.raw(lw.k_name.as_str());
                        let (_, odt, oinn, _) = self.raw(lw.o_name.as_str());
                        if qdt != 2 || kdt != 2 || odt != 2 || oinn != cfg.heads * hd {
                            attn_fuse = false;
                            break;
                        }
                        if cfg.is_swa(l) {
                            let (_, vdt, _, _) = self.raw(lw.v_name.as_str());
                            if vdt != 2 {
                                attn_fuse = false;
                                break;
                            }
                        }
                    }
                    if attn_fuse && cache.attn_state == 0 && pos > 0 {
                        // Adopt a CPU-built cache (e.g. after prefill):
                        // upload its KV once; the chain owns it after.
                        let mut ok = true;
                        for l in 0..cfg.layers {
                            let kvd = cfg.kv_heads[l] * cfg.layer_head_dim(l);
                            if cache.k[l].len() != pos * kvd || cache.v[l].len() != pos * kvd {
                                ok = false;
                                break;
                            }
                            if !crate::gpu::attn_kv_adopt(cache.attn_id, l, kvd, pos, &cache.k[l], &cache.v[l]) {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            cache.attn_state = 1;
                        } else {
                            cache.attn_state = 2;
                            attn_fuse = false;
                        }
                    }
                }
            }
        }
        // Round 6: GPU-resident layer loop (opt-in
        // UNDERKEEL_GPU_RESIDENT=1). When the whole token is chain-
        // eligible, run all layers with the residual stream resident
        // on the GPU; the per-layer loop below is the fallback.
        let mut resident_x: Option<Vec<f32>> = None;
        #[cfg(feature = "gpu")]
        if attn_fuse && crate::gpu::resident_enabled() {
            resident_x = self.forward_resident(&x, cache, pos, &tg);
        }
        if let Some(xr) = resident_x {
            x = xr;
        } else {
        for l in 0..cfg.layers {
            let lw = &self.layers_w[l];
            let los = lw.los;
            // layer_output_scale placement (verified against llama.cpp gemma4.cpp
            // 2026-11-29): the scale multiplies the residual stream ONCE, after
            // both branch adds at the end of the layer ("end", the default).
            // GEMMA_LOS keeps the old placements for regression archaeology:
            // "branch" (original wrong guess) | "start" | "branchend" | "none".
            if tg.los_mode == "start" { for i in 0..cfg.hidden { x[i] *= los; } }
            // ---- attention ----
            let h = rms_norm(&x, &lw.attn_norm, cfg.rms_eps);
            let hd = cfg.layer_head_dim(l);
            let kvh = cfg.kv_heads[l];
            let qkv_dim = kvh * hd;
            // q/k (and v on SWA layers) share the input h: one batched
            // dispatch under Metal. v's values do not depend on the QK-norm /
            // RoPE applied below, so computing it here changes nothing.
            let post_mode = tg.post_mode.as_str();
            let attn_post_w: &[f32] = if tg.norm_swap { &lw.post_ffw_norm } else { &lw.post_attn_norm };
            let ffw_post_w: &[f32] = if tg.norm_swap { &lw.post_attn_norm } else { &lw.post_ffw_norm };
            // Step 10: fused attention chain — QKV matvecs, GPU
            // qk-norm/RoPE/V-norm, GPU-resident KV, GPU attention and
            // the o projection in ONE submit (gpu::matvec_attn). On a
            // layer-0 rejection the token falls back to the CPU
            // attention below and the chain is disabled for this cache;
            // a later-layer failure cannot fall back (earlier layers'
            // KV for this token exists only on the GPU) and panics
            // rather than corrupting the cache silently.
            let mut a_chain: Option<Vec<f32>> = None;
            #[cfg(feature = "gpu")]
            {
                if attn_fuse {
                    let (qraw2, _, qinn2, qout2) = self.raw(lw.q_name.as_str());
                    let (kraw2, _, kinn2, kout2) = self.raw(lw.k_name.as_str());
                    let (oraw2, _, oinn2, oout2) = self.raw(lw.o_name.as_str());
                    let vreq = if cfg.is_swa(l) {
                        let (vraw2, _, vinn2, vout2) = self.raw(lw.v_name.as_str());
                        Some((lw.v_name.as_str(), vraw2, vinn2, vout2))
                    } else {
                        None
                    };
                    let args = crate::gpu::AttnArgs {
                        cache_id: cache.attn_id,
                        layer: l,
                        heads: cfg.heads,
                        kvh,
                        hd,
                        pos,
                        win: if cfg.is_swa(l) { cfg.sliding_window as i32 } else { -1 },
                        eps: cfg.rms_eps,
                        swa: cfg.is_swa(l),
                    };
                    let freqs2: &[f32] = if cfg.is_swa(l) { &self.swa_freqs } else { &self.gfreqs };
                    a_chain = crate::gpu::matvec_attn(
                        &args,
                        (lw.q_name.as_str(), qraw2, qinn2, qout2),
                        (lw.k_name.as_str(), kraw2, kinn2, kout2),
                        vreq,
                        (lw.o_name.as_str(), oraw2, oinn2, oout2),
                        &h,
                        &lw.q_norm,
                        &lw.k_norm,
                        freqs2,
                    );
                    if a_chain.is_some() {
                        cache.attn_state = 1;
                    } else if l == 0 {
                        attn_fuse = false;
                        cache.attn_state = 2;
                    } else {
                        panic!("attn chain failed mid-token at layer {l}");
                    }
                }
            }
            let a = if let Some(o_raw) = a_chain {
                if post_mode == "after" || post_mode == "pre" {
                    o_raw
                } else {
                    rms_norm(&o_raw, attn_post_w, cfg.rms_eps)
                }
            } else {
            let mut q; let kraw; let mut vraw: Option<Vec<f32>> = None;
            if cfg.is_swa(l) {
                let mut it = self.matvec_multi(&[lw.q_name.as_str(), lw.k_name.as_str(), lw.v_name.as_str()], &h).into_iter();
                q = it.next().unwrap(); kraw = it.next().unwrap(); vraw = Some(it.next().unwrap());
            } else {
                let mut it = self.matvec_multi(&[lw.q_name.as_str(), lw.k_name.as_str()], &h).into_iter();
                q = it.next().unwrap(); kraw = it.next().unwrap();
            }
            let mut k = kraw.clone();
            // per-head QK-norm (GEMMA_QKNORM=off skips it; =plus1 was baked
            // into the cached weights at load)
            let (qn, kn) = (&lw.q_norm, &lw.k_norm);
            let qknorm_off = tg.qk_mode == "off";
            if !qknorm_off {
            for head in 0..cfg.heads {
                let s = &mut q[head * hd..(head + 1) * hd];
                let n = rms_norm(s, qn, cfg.rms_eps);
                s.copy_from_slice(&n);
            }
            for head in 0..kvh {
                let s = &mut k[head * hd..(head + 1) * hd];
                let n = rms_norm(s, kn, cfg.rms_eps);
                s.copy_from_slice(&n);
            }
            }
            // rope: llama.cpp/HF Gemma4 uses the NEOX (split-half) convention
            // (verified 2026-11-29: interleaved gives France overlap 9/20,
            // neox 20/20). GEMMA_ROPE keeps the other conventions testable.
            let freqs: &[f32] = if cfg.is_swa(l) { &self.swa_freqs } else { &self.gfreqs };
            let rope_mode = tg.rope_mode.as_str();
            for head in 0..cfg.heads { rope_apply_mode(&mut q[head * hd..(head + 1) * hd], freqs, pos, rope_mode); }
            for head in 0..kvh { rope_apply_mode(&mut k[head * hd..(head + 1) * hd], freqs, pos, rope_mode); }
            // values: SWA has its own projection; global layers reuse K.
            // TEMP DEBUG: GEMMA_VK=normed uses the post-norm/post-rope K as V
            // instead of the raw K projection.
            let vk_mode = tg.vk_mode.as_str();
            let v = if cfg.is_swa(l) { vraw.take().unwrap() }
                else if vk_mode == "normed" { k.clone() }
                else if vk_mode == "roped" {
                    // TEMP DEBUG: raw K projection with RoPE applied (no K-norm).
                    let mut kk = kraw.clone();
                    for head in 0..kvh { rope_apply_mode(&mut kk[head * hd..(head + 1) * hd], freqs, pos, rope_mode); }
                    kk
                }
                else { kraw };
            // llama.cpp gemma4 graph (gemma4.cpp line ~472): after the K norm,
            // Vcur = ggml_rms_norm(Vcur, eps) — a WEIGHTLESS per-head RMS norm
            // applied to V in EVERY layer (for global layers V is the raw K
            // projection, aliased before K is normed). This was the single
            // biggest gate bug (found 2026-11-29): without it the BOS top-20
            // overlap vs llama.cpp was 0/20; with it, 20/20.
            // GEMMA_VNORM=off restores the old unnormalized V for regression tests.
            let v = if tg.vnorm_off { v } else {
                let mut v = v;
                for head in 0..kvh {
                    let s = &mut v[head * hd..(head + 1) * hd];
                    let ms = s.iter().map(|x| x * x).sum::<f32>() / hd as f32;
                    let inv = 1.0 / (ms + cfg.rms_eps).sqrt();
                    for x in s.iter_mut() { *x *= inv; }
                }
                v
            };
            if trace && l == 0 && pos == 0 {
                eprintln!("TRACE L0 h[0..6]={:?}", &h[..6]);
                eprintln!("TRACE L0 q[0..6]={:?} k[0..6]={:?} v[0..6]={:?}", &q[..6], &k[..6], &v[..6]);
            }
            cache.k[l].extend_from_slice(&k);
            cache.v[l].extend_from_slice(&v);
            // attention over cached positions
            let npos = pos + 1;
            let win = if cfg.is_swa(l) { cfg.sliding_window } else { usize::MAX };
            // Attention logit scale: llama.cpp gemma4 sets f_attention_scale
            // = 1.0 (no 1/sqrt(hd) scaling at all; QK-norm does the bounding).
            // Verified 2026-11-29. GEMMA_ATTNSCALE overrides with an absolute
            // value; GEMMA_ASCALE restores multiplier-of-1/sqrt(hd) semantics.
            let scale = if let Some(s) = tg.attn_abs { s }
                else if let Some(m) = tg.attn_mult { m / (hd as f32).sqrt() }
                else { 1.0 };
            let mut attn_out = vec![0f32; cfg.heads * hd];
            let __ta = std::time::Instant::now();
            let group = cfg.heads / kvh;
            for head in 0..cfg.heads {
                let kvh_i = head / group;
                let qs = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(npos);
                let mut mx = f32::NEG_INFINITY;
                for pi in 0..npos {
                    if win != usize::MAX && pi + win <= pos { scores.push(f32::NEG_INFINITY); continue; }
                    let ks = &cache.k[l][pi * qkv_dim + kvh_i * hd..pi * qkv_dim + kvh_i * hd + hd];
                    let mut s: f32 = qs.iter().zip(ks).map(|(a, b)| a * b).sum::<f32>() * scale;
                    // TEMP DEBUG: GEMMA_ACAP applies tanh softcapping to attn logits.
                    if let Some(cap) = tg.acap { s = cap * (s / cap).tanh(); }
                    if s > mx { mx = s; }
                    scores.push(s);
                }
                let mut sum = 0f32;
                let mut os = vec![0f32; hd];
                for pi in 0..npos {
                    if scores[pi] == f32::NEG_INFINITY { continue; }
                    let wgt = (scores[pi] - mx).exp();
                    sum += wgt;
                    let vs = &cache.v[l][pi * qkv_dim + kvh_i * hd..pi * qkv_dim + kvh_i * hd + hd];
                    for d in 0..hd { os[d] += wgt * vs[d]; }
                }
                for d in 0..hd { attn_out[head * hd + d] = os[d] / sum; }
            }
            attn_add(__ta.elapsed().as_secs_f64() * 1e3);
            if trace && l == 0 && pos == 0 { eprintln!("TRACE L0 attn_out[0..6]={:?}", &attn_out[..6]); }
            // TEMP DEBUG: GEMMA_POSTNORM=pre norms the branch output BEFORE
            // the output projection; =after applies the post-norm to
            // (x + branch). GEMMA_NORMSWAP=1 swaps the two post-norm tensors.
            let attn_out = if post_mode == "pre" {
                rms_norm(&attn_out, attn_post_w, cfg.rms_eps)
            } else { attn_out };
            let a = self.matvec(&lw.o_name, &attn_out);
            let a = if post_mode == "after" || post_mode == "pre" { a } else {
                rms_norm(&a, attn_post_w, cfg.rms_eps)
            };
            a
            };
            if trace && l == 0 && pos == 0 { eprintln!("TRACE L0 a_postnorm[0..6]={:?}", &a[..6]); }
            if trace { eprintln!("TRACE L{l} swa={} rms_x_in={:.3} rms_attn={:.3} los={:.4}", cfg.is_swa(l), rms_of(&x), rms_of(&a), los); }
            let los_mode = tg.los_mode.as_str();
            if post_mode == "after" {
                for i in 0..cfg.hidden { x[i] += a[i]; }
                x = rms_norm(&x, attn_post_w, cfg.rms_eps);
            }
            else if los_mode == "branch" || los_mode == "branchend" { for i in 0..cfg.hidden { x[i] += a[i] * los; } }
            else { for i in 0..cfg.hidden { x[i] += a[i]; } }
            // ---- FFN ----
            let h2 = rms_norm(&x, &lw.ffn_norm, cfg.rms_eps);
            // Deck Step 9: whole-FFN submit fusion (opt-in
            // UNDERKEEL_GPU_FUSE_TOKEN=1, default toggles only): gate/up,
            // the geglu activation (+Q8 quantize) and down run as ONE
            // GPU submit; only the down output is read back. Any
            // mismatch falls through to the per-op path below.
            let mut fused_f: Option<Vec<f32>> = None;
            #[cfg(feature = "gpu")]
            {
                if crate::gpu::fuse_enabled() && tg.act_mode == "geglu" && post_mode == "in" && !trace {
                    let (graw, gdt, ginn, gout) = self.raw(lw.gate_name.as_str());
                    let (uraw, udt, uinn, uout) = self.raw(lw.up_name.as_str());
                    let (draw, ddt, dinn, dout) = self.raw(lw.down_name.as_str());
                    if gdt == 2 && udt == 2 && ddt == 2 && ginn == h2.len() && uinn == h2.len() && gout == uout && dinn == gout {
                        fused_f = crate::gpu::matvec_ffn(
                            (lw.gate_name.as_str(), graw, ginn, gout),
                            (lw.up_name.as_str(), uraw, uinn, uout),
                            (lw.down_name.as_str(), draw, dinn, dout),
                            &h2);
                    }
                }
            }
            let act: Vec<f32>;
            let f = if let Some(ff) = fused_f {
                act = Vec::new();
                ff
            } else {
                // gate/up share the input h2: one batched dispatch under Metal.
                let mut git = self.matvec_multi(&[lw.gate_name.as_str(), lw.up_name.as_str()], &h2).into_iter();
                let gate = git.next().unwrap();
                let up = git.next().unwrap();
                // TEMP DEBUG: GEMMA_ACT selects the FFN activation pairing.
                let act_mode = tg.act_mode.as_str();
                let a: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| match act_mode {
                    "swiglu" => (*g / (1.0 + (-*g).exp())) * u,       // silu(gate) * up
                    "gelu_up" => gelu_tanh(*u) * g,                    // gelu(up) * gate
                    "gelu_erf" => gelu_erf(*g) * u,                    // exact-erf GeGLU
                    _ => gelu_tanh(*g) * u,                            // geglu (original)
                }).collect();
                act = if post_mode == "pre" {
                    rms_norm(&a, ffw_post_w, cfg.rms_eps)
                } else { a };
                self.matvec(&lw.down_name, &act)
            };
            let f = if post_mode == "after" || post_mode == "pre" { f } else {
                rms_norm(&f, ffw_post_w, cfg.rms_eps)
            };
            if trace && l == 0 && pos == 0 {
                eprintln!("TRACE L0 act_rms={:.4} f_postnorm[0..6]={:?}", rms_of(&act), &f[..6]);
                eprintln!("TRACE L0 x_after_attn[0..6]={:?}", &x[..6]);
            }
            if trace { eprintln!("TRACE L{l} rms_ffn={:.3} rms_x_out={:.3}", rms_of(&f), rms_of(&x)); }
            if post_mode == "after" {
                for i in 0..cfg.hidden { x[i] += f[i]; }
                x = rms_norm(&x, ffw_post_w, cfg.rms_eps);
                if los_mode == "end" { for i in 0..cfg.hidden { x[i] *= los; } }
            }
            else if los_mode == "branch" || los_mode == "branchend" {
                for i in 0..cfg.hidden { x[i] += f[i] * los; }
                if los_mode == "branchend" { for i in 0..cfg.hidden { x[i] *= los; } }
            }
            else {
                for i in 0..cfg.hidden { x[i] += f[i]; }
                if los_mode == "end" { for i in 0..cfg.hidden { x[i] *= los; } }
            }
        }
        }
        cache.len += 1;
        // ---- head (tied embeddings) + final softcap ----
        let xn = rms_norm(&x, &self.output_norm_w, cfg.rms_eps);
        if greedy_head {
            #[cfg(feature = "gpu")]
            if let Some(id) = self.head_argmax(&xn) {
                fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
                return (Vec::new(), Some(id));
            }
        }
        let logits = self.matvec("token_embd.weight", &xn);
        if trace {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let over = logits.iter().filter(|v| v.abs() > 30.0).count();
            eprintln!("TRACE HEAD rms_x={:.3} rms_xn={:.3} logit_max={:.1} logit_rms={:.2} over_cap={over}",
                rms_of(&x), rms_of(&xn), mx, rms_of(&logits));
        }
        let out: Vec<f32> = logits.iter().map(|v| softcap(*v, cfg.final_softcap)).collect();
        fwd_add(__t0.elapsed().as_secs_f64() * 1e3);
        (out, None)
    }

    /// Greedy-generate `n` tokens after prefill of `prompt`; returns generated ids.
    pub fn generate(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut cache = GemmaCache::new(self.cfg.layers);
        let mut logits = Vec::new();
        for &t in prompt { logits = self.forward(t, &mut cache); }
        let mut out = Vec::new();
        for _ in 0..n {
            let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32).unwrap_or(0);
            out.push(next);
            logits = self.forward(next, &mut cache);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits(v: f32) -> u16 {
        // only used with exactly-representable values in tests (1.0, 0.5, 2.0)
        match v {
            1.0 => 0x3c00, 0.5 => 0x3800, 2.0 => 0x4000, _ => panic!("test value"),
        }
    }

    #[test]
    fn f16_roundtrip() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
    }

    #[test]
    fn q4_0_known_answer() {
        let mut blk = [0u8; 18];
        blk[0..2].copy_from_slice(&f16_bits(0.5).to_le_bytes());
        // byte 0: low nibble 15 -> el 0 = (15-8)*0.5 = 3.5; high nibble 0 -> el 16 = -4.0
        blk[2] = 0x0f;
        // byte 1: low 8 -> el 1 = 0.0; high 9 -> el 17 = 0.5
        blk[3] = 0x98;
        let mut out = [0f32; 32];
        dequant_q4_0(&blk, &mut out);
        assert_eq!(out[0], 3.5);
        assert_eq!(out[16], -4.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[17], 0.5);
        assert_eq!(out[2], -4.0); // untouched nibble 0 -> (0-8)*0.5
    }

    #[test]
    fn q6_k_known_answer() {
        let mut blk = [0u8; 210];
        // scales all 1, super-scale 1.0
        for s in &mut blk[192..208] { *s = 1; }
        blk[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        let mut out = [0f32; 256];
        dequant_q6_k(&blk, &mut out);
        assert!(out.iter().all(|&v| v == -32.0), "zero codes -> -32 everywhere");
        // element 0: ql low nibble 0xF, qh bits 0-1 = 0b11 -> code 63 -> +31
        blk[0] = 0x0f; blk[128] = 0x03;
        dequant_q6_k(&blk, &mut out);
        assert_eq!(out[0], 31.0);
        assert_eq!(out[1], -32.0);
        // scale placement: element 32 uses scales[2]; set it to 3 -> -96
        blk[192 + 2] = 3;
        dequant_q6_k(&blk, &mut out);
        assert_eq!(out[32], -96.0);
        assert_eq!(out[0], 31.0);
    }

    #[test]
    fn matvec_q4_0_matches_dequant() {
        let mut row = vec![0u8; 18 * 2];
        row[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        row[2] = 0x88; // all nibbles 8 -> zeros in block 0 except pattern below
        row[18..20].copy_from_slice(&f16_bits(2.0).to_le_bytes());
        for i in 0..16 { row[18 + 2 + i] = 0x99; } // (9-8)*2 = 2.0 everywhere in block 1
        let x = vec![1.0f32; 64];
        let got = matvec_q4_0_row(&row, &x);
        // block 0: byte0 0x88 -> all (8-8)*1 = 0; other bytes 0 -> (0-8)*1 = -8 for 30 elements... recompute:
        // block 0 bytes: [0x88, 0, 0, ...]: el0 = 0, el16 = 0, all other 30 elements = -8 -> sum -240
        // block 1: 32 elements * 2.0 = 64 -> total -176
        assert_eq!(got, -176.0);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn bench_gpu_matvec_timing() {
        let inn = 3840usize;
        let out = 15360usize;
        let row = inn / 32 * 18;
        let mut raw = vec![0u8; row * out];
        let mut seed = 0xdeadbeefu32;
        for v in raw.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed >> 24) as u8;
        }
        for r in 0..out {
            for b in 0..inn / 32 {
                raw[r * row + b * 18] = 0x00;
                raw[r * row + b * 18 + 1] = 0x3c;
            }
        }
        let mut x = vec![0f32; inn];
        for i in 0..inn {
            x[i] = (((i * 7919) % 200) as f32 / 100.0) - 1.0;
        }
        // correctness vs CPU fast path on a slice of rows
        let y_gpu = crate::gpu::matvec_q4_0("bench-tensor", &raw, inn, out, &x).expect("gpu matvec");
        for r in [0usize, 123, 9999, 15359] {
            let want = matvec_q4_0_row(&raw[r * row..(r + 1) * row], &x);
            let rel = (y_gpu[r] - want).abs() / want.abs().max(1.0);
            assert!(rel < 0.02, "row {r}: gpu {} vs cpu {want} rel {rel}", y_gpu[r]);
        }
        eprintln!("GPU correctness ok");
        let gbs = (row * out) as f64 / 1e9;
        let t = std::time::Instant::now();
        let iters = 20;
        for _ in 0..iters {
            let _ = crate::gpu::matvec_q4_0("bench-tensor", &raw, inn, out, &x).expect("gpu matvec");
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!("TIMING gpu: {:.2} ms/matvec = {:.2} GB/s", dt * 1e3, gbs / dt);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn bench_gpu_matvec_q6k_timing() {
        let inn = 3840usize;
        let out = 15360usize;
        let row = inn / 256 * 210;
        let mut raw = vec![0u8; row * out];
        let mut seed = 0xcafef00du32;
        for v in raw.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed >> 24) as u8;
        }
        for r in 0..out {
            for b in 0..inn / 256 {
                raw[r * row + b * 210 + 208] = 0x00;
                raw[r * row + b * 210 + 209] = 0x3c;
            }
        }
        let mut x = vec![0f32; inn];
        for i in 0..inn {
            x[i] = (((i * 7919) % 200) as f32 / 100.0) - 1.0;
        }
        let y_gpu = crate::gpu::matvec_q6_k("bench-tensor-q6k", &raw, inn, out, &x).expect("gpu q6k matvec");
        for r in [0usize, 123, 9999, 15359] {
            // Oracle: dequant + dot (main has no fused matvec_q6_k_row;
            // same adaptation as the gpu.rs diag-test oracle in A1).
            let mut w = vec![0f32; inn];
            dequant_q6_k_row(&raw[r * row..(r + 1) * row], &mut w);
            let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
            let rel = (y_gpu[r] - want).abs() / want.abs().max(1.0);
            assert!(rel < 0.02, "q6k row {r}: gpu {} vs cpu {want} rel {rel}", y_gpu[r]);
        }
        eprintln!("GPU Q6_K correctness ok");
        let gbs = (row * out) as f64 / 1e9;
        let t = std::time::Instant::now();
        let iters = 20;
        for _ in 0..iters {
            let _ = crate::gpu::matvec_q6_k("bench-tensor-q6k", &raw, inn, out, &x).expect("gpu q6k matvec");
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!("TIMING gpu q6k: {:.2} ms/matvec = {:.2} GB/s", dt * 1e3, gbs / dt);
    }

    #[test]
    fn rope_and_softcap() {
        let freqs = rope_freqs(10_000.0, 4);
        assert_eq!(freqs.len(), 2);
        assert!((freqs[0] - 1.0).abs() < 1e-6);
        let mut v = vec![1.0f32, 0.0];
        rope_apply(&mut v, &freqs[..1], 0); // pos 0 = identity
        assert_eq!(v, vec![1.0, 0.0]);
        assert_eq!(softcap(0.0, 30.0), 0.0);
        assert!(softcap(100.0, 30.0) < 30.0 && softcap(100.0, 30.0) > 29.9);
        assert_eq!(softcap(1e6, 30.0), 30.0); // f32 tanh saturates at the cap
        assert_eq!(softcap(5.0, 0.0), 5.0);
    }
}

#[cfg(test)]
mod synth_tests {
    use super::*;
    use std::io::Write;

    // Minimal GGUF writer (typed metadata incl. arrays) for an end-to-end
    // forward smoke test with a tiny synthetic gemma4 model (F32 weights).
    struct W { buf: Vec<u8> }
    impl W {
        fn u32(&mut self, v: u32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
        fn u64(&mut self, v: u64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
        fn f32(&mut self, v: f32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
        fn s(&mut self, v: &str) { self.u64(v.len() as u64); self.buf.extend_from_slice(v.as_bytes()); }
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*seed >> 33) & 0xffff) as f32 / 65535.0) - 0.5
    }

    #[test]
    fn synthetic_forward_smoke() {
        let (layers, hidden, ffn, heads, vocab) = (2usize, 64usize, 96usize, 4usize, 40usize);
        let (hd_swa, hd_glob) = (16usize, 32usize);
        let kv = [2usize, 1usize];
        let mut seed = 0x1234_5678u64;
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        fn mat(tensors: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: &str, inn: usize, out: usize, seed: &mut u64) {
            let v: Vec<f32> = (0..inn * out).map(|_| lcg(seed) * 0.4).collect();
            tensors.push((name.to_string(), vec![inn as u64, out as u64], v));
        }
        fn vec1(tensors: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: &str, n: usize, base: f32, seed: &mut u64) {
            let v: Vec<f32> = (0..n).map(|_| base + lcg(seed) * 0.02).collect();
            tensors.push((name.to_string(), vec![n as u64], v));
        }
        mat(&mut tensors, "token_embd.weight", hidden, vocab, &mut seed);
        vec1(&mut tensors, "output_norm.weight", hidden, 1.0, &mut seed);
        // rope_freqs for global head_dim 32: 16 factors, first 4 active
        let mut rf = vec![1e30f32; hd_glob / 2];
        for i in 0..4 { rf[i] = 1.0; }
        tensors.push(("rope_freqs.weight".into(), vec![(hd_glob / 2) as u64], rf));
        for l in 0..layers {
            let hd = if l == 0 { hd_swa } else { hd_glob };
            let p = |s: &str| format!("blk.{l}.{s}");
            vec1(&mut tensors, &p("attn_norm.weight"), hidden, 1.0, &mut seed);
            mat(&mut tensors, &p("attn_q.weight"), hidden, heads * hd, &mut seed);
            vec1(&mut tensors, &p("attn_q_norm.weight"), hd, 1.0, &mut seed);
            mat(&mut tensors, &p("attn_k.weight"), hidden, kv[l] * hd, &mut seed);
            vec1(&mut tensors, &p("attn_k_norm.weight"), hd, 1.0, &mut seed);
            if l == 0 { mat(&mut tensors, &p("attn_v.weight"), hidden, kv[l] * hd, &mut seed); }
            mat(&mut tensors, &p("attn_output.weight"), heads * hd, hidden, &mut seed);
            vec1(&mut tensors, &p("post_attention_norm.weight"), hidden, 1.0, &mut seed);
            vec1(&mut tensors, &p("ffn_norm.weight"), hidden, 1.0, &mut seed);
            mat(&mut tensors, &p("ffn_gate.weight"), hidden, ffn, &mut seed);
            mat(&mut tensors, &p("ffn_up.weight"), hidden, ffn, &mut seed);
            mat(&mut tensors, &p("ffn_down.weight"), ffn, hidden, &mut seed);
            vec1(&mut tensors, &p("post_ffw_norm.weight"), hidden, 1.0, &mut seed);
            tensors.push((p("layer_output_scale.weight"), vec![1], vec![0.05]));
        }
        // ---- serialize ----
        let mut w = W { buf: Vec::new() };
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3); w.u64(tensors.len() as u64);
        let meta_u32 = |w: &mut W, k: &str, v: u32| { w.s(k); w.u32(4); w.u32(v); };
        let meta_f32 = |w: &mut W, k: &str, v: f32| { w.s(k); w.u32(6); w.f32(v); };
        let nmeta = 16u64;
        w.u64(nmeta);
        w.s("general.architecture"); w.u32(8); w.s("gemma4");
        meta_u32(&mut w, "gemma4.block_count", layers as u32);
        meta_u32(&mut w, "gemma4.embedding_length", hidden as u32);
        meta_u32(&mut w, "gemma4.feed_forward_length", ffn as u32);
        meta_u32(&mut w, "gemma4.attention.head_count", heads as u32);
        w.s("gemma4.attention.head_count_kv"); w.u32(9); w.u32(5); w.u64(2);
        w.buf.extend_from_slice(&2i32.to_le_bytes()); w.buf.extend_from_slice(&1i32.to_le_bytes());
        meta_u32(&mut w, "gemma4.attention.key_length", hd_glob as u32);
        meta_u32(&mut w, "gemma4.attention.key_length_swa", hd_swa as u32);
        meta_u32(&mut w, "gemma4.attention.value_length", hd_glob as u32);
        meta_u32(&mut w, "gemma4.attention.sliding_window", 4);
        w.s("gemma4.attention.sliding_window_pattern"); w.u32(9); w.u32(7); w.u64(2);
        w.buf.push(1); w.buf.push(0);
        meta_f32(&mut w, "gemma4.rope.freq_base", 1_000_000.0);
        meta_f32(&mut w, "gemma4.rope.freq_base_swa", 10_000.0);
        meta_f32(&mut w, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
        meta_f32(&mut w, "gemma4.final_logit_softcapping", 30.0);
        meta_u32(&mut w, "gemma4.context_length", 1024);
        // tensor infos with 32-aligned offsets
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (_, dims, data) in &tensors {
            offs.push(off);
            off += (data.len() * 4) as u64;
            off = (off + 31) / 32 * 32;
        }
        for (i, (name, dims, _)) in tensors.iter().enumerate() {
            w.s(name); w.u32(dims.len() as u32);
            for d in dims { w.u64(*d); }
            w.u32(0); w.u64(offs[i]);
        }
        while (w.buf.len() % 32) != 0 { w.buf.push(0); }
        for (i, (_, _, data)) in tensors.iter().enumerate() {
            let start = w.buf.len();
            for v in data { w.f32(*v); }
            while ((w.buf.len() - start) % 32) != 0 && i + 1 < tensors.len() { w.buf.push(0); }
        }
        let path = std::env::temp_dir().join("gemma_synth.gguf");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&w.buf).unwrap();
        drop(f);
        let m = GemmaModel::load(path.to_str().unwrap());
        assert_eq!(m.cfg.layers, 2);
        assert_eq!(m.cfg.kv_heads, vec![2, 1]);
        let out1 = m.generate(&[2, 5, 7], 6);
        let out2 = m.generate(&[2, 5, 7], 6);
        assert_eq!(out1.len(), 6);
        assert!(out1.iter().all(|&t| (t as usize) < vocab));
        assert_eq!(out1, out2, "greedy generation must be deterministic");
        // logits are finite
        let mut cache = GemmaCache::new(m.cfg.layers);
        let lg = m.forward(2, &mut cache);
        assert_eq!(lg.len(), vocab);
        assert!(lg.iter().all(|v| v.is_finite()));
        assert_eq!(cache.len, 1);
    }
}
