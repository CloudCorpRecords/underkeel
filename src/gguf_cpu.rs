//! CPU forward driver for standard dense GGUF Transformers
//! (`llama`, `qwen2`, `qwen3`, `mistral`, `gemma3`, ...): the
//! platform-independent fallback for the generic model path.
//!
//! The generic path (`crate::gguf_llm::GgufLlm`) executes on the
//! core GPU runtime (Metal on macOS, CUDA elsewhere). On a machine
//! with no usable GPU runtime (a Steam Deck, a GPU-less Linux box,
//! a Windows machine without NVIDIA), that runtime cannot be
//! constructed at all, and before this driver existed the load died
//! in `Runtime::new()` and Gemma-class models silently generated
//! zero tokens. The engine now routes those loads here instead.
//!
//! Semantics mirror the dense graph `GgufLlm::load_with_kv` builds,
//! op for op: pre-norm residual stream, optional fused QKV, optional
//! QKV biases, per-head QK-norm before RoPE, RoPE from the same
//! inverse-frequency tables (global + gemma3 local), sliding-window
//! layers per the graph's arch table, post-attention / post-FFN
//! sandwich norms where the tensors exist (norm applied to the
//! branch output, then the residual add), GEGLU vs SwiGLU by
//! `cfg.is_geglu`, final norm + (tied) lm_head, optional final
//! logit softcap. Matvecs dequantize one row at a time with the
//! `crate::keel` CPU row dequantizers and fan out over rayon.
//!
//! Scope, deliberately: dense models only. MoE files (gpt-oss,
//! Qwen-MoE, ...) are refused at load with a named error; they keep
//! requiring the GPU runtime. YaRN rope scaling is likewise refused
//! (it ships on MoE files in practice). Correctness over speed: the
//! KV cache is plain f32 Vecs. Prompt projections share weight reads, while
//! attention still appends and reads one position at a time.

use crate::gguf::TensorInfo;
use crate::gguf_llm::{parse_config, GgufModel, LlmConfig};
use crate::keel;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

// The token dimension is contiguous so the compiler can issue packed
// operations without changing the order of any one token's dot product.
const BLOCK: usize = 16;

fn pack_tokens(xs: &[Vec<f32>], cols: usize) -> Vec<[f32; BLOCK]> {
    let mut packed = vec![[0.0; BLOCK]; cols];
    for (lane, x) in xs.iter().enumerate() {
        assert_eq!(x.len(), cols);
        for (dst, &value) in packed.iter_mut().zip(x) {
            dst[lane] = value;
        }
    }
    packed
}

#[inline]
fn project_row(weights: &[f32], inputs: &[[f32; BLOCK]]) -> [f32; BLOCK] {
    let mut sums = [-0.0f32; BLOCK];
    for (&weight, values) in weights.iter().zip(inputs) {
        for i in 0..BLOCK {
            sums[i] += weight * values[i];
        }
    }
    sums
}

/// One layer's weights: norms copied out as f32 at load, matrices
/// kept as GGUF tensor handles into the mmap.
struct CpuLayer {
    attn_norm: Vec<f32>,
    qkv: Option<TensorInfo>,
    q: Option<TensorInfo>,
    k: Option<TensorInfo>,
    v: Option<TensorInfo>,
    qkv_bias: Option<Vec<f32>>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    o: TensorInfo,
    o_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Option<Vec<f32>>,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    local: bool,
}

// The wrapped model is an immutable mmap after load and every
// forward takes &mut self, so moving the driver to the server's
// engine thread is sound; the same impl (and reasoning) backs
// GemmaModel and Qwen4Model, the other mmap-backed drivers.
unsafe impl Send for CpuLlm {}

pub struct CpuLlm {
    pub cfg: LlmConfig,
    pub pos: usize,
    model: GgufModel,
    layers: Vec<CpuLayer>,
    embd: TensorInfo,
    out: Option<TensorInfo>,
    out_norm: Vec<f32>,
    fr: Vec<f32>,
    fr_local: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    logits_buf: Vec<f32>,
    #[allow(dead_code)]
    max_ctx: usize,
}

fn io_err(msg: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg)
}

/// Bytes per weight row of `cols` elements for a GGUF dtype.
fn row_bytes(dtype: u32, cols: usize) -> Option<usize> {
    Some(match dtype {
        0 => cols * 4,          // F32
        1 | 30 => cols * 2,     // F16 / BF16
        2 => cols / 32 * 18,    // Q4_0
        8 => cols / 32 * 34,    // Q8_0
        10 => cols / 256 * 84,  // Q2_K
        12 => cols / 256 * 144, // Q4_K
        13 => cols / 256 * 176, // Q5_K
        14 => cols / 256 * 210, // Q6_K
        39 => cols / 32 * 17,   // MXFP4
        _ => return None,
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalize.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127) as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Dequantize one weight row (`cols` elements) into `dst`.
fn dequant_row(dtype: u32, row: &[u8], dst: &mut [f32]) {
    match dtype {
        0 => {
            for (i, c) in row.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        1 => {
            for (i, c) in row.chunks_exact(2).enumerate() {
                dst[i] = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        30 => {
            for (i, c) in row.chunks_exact(2).enumerate() {
                dst[i] = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        2 => keel::dequant_q4_0_row(row, dst),
        8 => keel::dequant_q8_0_row(row, dst),
        10 => keel::dequant_q2k_row(row, dst),
        12 => keel::dequant_q4k_row(row, dst),
        13 => keel::dequant_q5k_row(row, dst),
        14 => keel::dequant_q6k_row(row, dst),
        39 => keel::dequant_mxfp4_row(row, dst),
        _ => panic!("dequant_row: unsupported dtype {dtype}"),
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// RoPE in place over one head vector. `fr` is the inverse-frequency
/// table ([hd/2], zero past rope_dim/2); pairs rotate by pos * fr[i]
/// in the arch's convention (neox split-half vs interleaved).
fn rope_in_place(v: &mut [f32], fr: &[f32], pos: usize, rope_dim: usize, neox: bool) {
    let half = (rope_dim / 2).min(fr.len());
    if neox {
        for i in 0..half {
            let ang = pos as f64 * fr[i] as f64;
            let (c, s) = (ang.cos() as f32, ang.sin() as f32);
            let a = v[i];
            let b = v[i + rope_dim / 2];
            v[i] = a * c - b * s;
            v[i + rope_dim / 2] = b * c + a * s;
        }
    } else {
        for i in 0..half {
            let ang = pos as f64 * fr[i] as f64;
            let (c, s) = (ang.cos() as f32, ang.sin() as f32);
            let a = v[2 * i];
            let b = v[2 * i + 1];
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = b * c + a * s;
        }
    }
}

impl CpuLlm {
    pub fn load<P: AsRef<Path>>(path: P, max_ctx: usize) -> std::io::Result<Self> {
        let model = GgufModel::open(path.as_ref())?;
        let hdr = &model.hdr;
        let mut cfg = parse_config(hdr);

        if hdr.tensor("blk.0.ffn_gate_exps.weight").is_some() {
            return Err(io_err(
                "CPU backend supports dense GGUF models only; this file is MoE \
                 and requires the GPU runtime (Metal on macOS, CUDA elsewhere)"
                    .to_string(),
            ));
        }
        let scaling = hdr
            .get(&format!("{}.rope.scaling.type", cfg.arch))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if scaling == "yarn" {
            return Err(io_err(
                "CPU backend does not implement YaRN rope scaling; this file \
                 requires the GPU runtime"
                    .to_string(),
            ));
        }

        let tensors: HashMap<String, TensorInfo> = hdr
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.clone()))
            .collect();
        let get = |name: &str| -> std::io::Result<TensorInfo> {
            tensors
                .get(name)
                .cloned()
                .ok_or_else(|| io_err(format!("missing tensor {name}")))
        };
        let opt = |name: &str| -> Option<TensorInfo> { tensors.get(name).cloned() };
        let vec_f32 = |name: &str| -> std::io::Result<Vec<f32>> {
            let t = get(name)?;
            model.tensor_f32(&t)
        };
        let opt_f32 = |name: &str| -> std::io::Result<Option<Vec<f32>>> {
            match opt(name) {
                Some(t) => Ok(Some(model.tensor_f32(&t)?)),
                None => Ok(None),
            }
        };
        // Fail fast on any truncated / out-of-range tensor and total
        // the weight bytes in the same pass.
        let mut weight_bytes: u64 = 0;
        for t in &hdr.tensors {
            weight_bytes += model.tensor_bytes(t)?.len() as u64;
        }
        cfg.weight_bytes = weight_bytes;

        // RoPE inverse-frequency tables, built exactly as the GPU
        // loader builds them (linear scale + optional freq factors;
        // dims past rope_dim stay at freq 0 = unrotated).
        let hf = cfg.hd / 2;
        let rope_hf = (cfg.rope_dim / 2).min(hf);
        let rope_factors: Option<Vec<f32>> = match hdr
            .tensor("rope_freqs.weight")
            .or_else(|| hdr.tensor("rope_factors_short.weight"))
        {
            Some(t) => Some(model.tensor_f32(t)?),
            None => None,
        };
        let build_table = |base_freq: f64, linear_scale: f64, factors: Option<&[f32]>| -> Vec<f32> {
            let mut v = vec![0f32; hf];
            for i in 0..rope_hf {
                let base = base_freq.powf(-2.0 * (i as f64) / (cfg.rope_dim as f64));
                let fac = factors.and_then(|f| f.get(i).copied()).unwrap_or(1.0) as f64 * linear_scale;
                v[i] = (base / fac) as f32;
            }
            v
        };
        let fr = build_table(cfg.rope_base, cfg.rope_scale_global, rope_factors.as_deref());
        let fr_local = if cfg.arch == "gemma3" {
            build_table(cfg.rope_base_local, 1.0, None)
        } else {
            fr.clone()
        };

        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let is_local_layer = match cfg.arch.as_str() {
                "gemma3" => (l + 1) % 6 != 0,
                "gemma2" => l % 2 == 0,
                "gpt-oss" => l % 2 == 0,
                _ => cfg.sliding_window > 0,
            };
            // gpt-oss stages post_attention_norm AS the FFN norm;
            // it is MoE and refused above, but keep the graph's
            // tensor choice so the rule stays in one shape.
            let ffn_norm = if hdr.tensor(&p("ffn_norm.weight")).is_some() {
                vec_f32(&p("ffn_norm.weight"))?
            } else {
                vec_f32(&p("post_attention_norm.weight"))?
            };
            layers.push(CpuLayer {
                attn_norm: vec_f32(&p("attn_norm.weight"))?,
                qkv: opt(&p("attn_qkv.weight")),
                q: opt(&p("attn_q.weight")),
                k: opt(&p("attn_k.weight")),
                v: opt(&p("attn_v.weight")),
                qkv_bias: opt_f32(&p("attn_qkv.bias"))?,
                q_bias: opt_f32(&p("attn_q.bias"))?,
                k_bias: opt_f32(&p("attn_k.bias"))?,
                v_bias: opt_f32(&p("attn_v.bias"))?,
                o: get(&p("attn_output.weight"))?,
                o_bias: opt_f32(&p("attn_output.bias"))?,
                q_norm: opt_f32(&p("attn_q_norm.weight"))?,
                k_norm: opt_f32(&p("attn_k_norm.weight"))?,
                post_attn_norm: if cfg.arch == "gpt-oss" {
                    None
                } else {
                    opt_f32(&p("post_attention_norm.weight"))?
                },
                ffn_norm,
                post_ffw_norm: opt_f32(&p("post_ffw_norm.weight"))?,
                gate: get(&p("ffn_gate.weight"))?,
                up: get(&p("ffn_up.weight"))?,
                down: get(&p("ffn_down.weight"))?,
                local: is_local_layer,
            });
        }

        let layers_n = cfg.layers;
        Ok(Self {
            embd: get("token_embd.weight")?,
            out: opt("output.weight"),
            out_norm: vec_f32("output_norm.weight")?,
            cfg,
            pos: 0,
            model,
            layers,
            fr,
            fr_local,
            k_cache: vec![Vec::new(); layers_n],
            v_cache: vec![Vec::new(); layers_n],
            logits_buf: Vec::new(),
            max_ctx,
        })
    }

    /// out = W x for a GGUF matrix tensor (dims [in, out]).
    fn matvec(&self, t: &TensorInfo, x: &[f32], y: &mut [f32]) {
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(y.len(), rows);
        let bytes = self.model.tensor_bytes(t).expect("tensor range checked at load");
        let rb = row_bytes(t.dtype, cols).expect("dtype admitted at load");
        if t.dtype == 0 {
            // F32 fast path: dot straight out of the mmap.
            y.par_iter_mut().enumerate().for_each(|(r, o)| {
                let w = &bytes[r * rb..(r + 1) * rb];
                *o = w
                    .chunks_exact(4)
                    .zip(x.iter())
                    .map(|(c, b)| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * b)
                    .sum();
            });
            return;
        }
        y.par_iter_mut().enumerate().for_each(|(r, o)| {
            let mut w = vec![0f32; cols];
            dequant_row(t.dtype, &bytes[r * rb..(r + 1) * rb], &mut w);
            *o = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        });
    }

    fn embed_row(&self, tok: u32, dst: &mut [f32]) {
        let t = &self.embd;
        let cols = t.dims[0] as usize;
        let bytes = self.model.tensor_bytes(t).expect("tensor range checked at load");
        let rb = row_bytes(t.dtype, cols).expect("dtype admitted at load");
        let row = &bytes[tok as usize * rb..(tok as usize + 1) * rb];
        if t.dtype == 0 {
            for (i, c) in row.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        } else {
            dequant_row(t.dtype, row, dst);
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for v in self.k_cache.iter_mut().chain(self.v_cache.iter_mut()) {
            v.clear();
        }
    }

    /// Truncate the KV cache to `n` positions (prefix-cache rewind).
    pub fn rewind(&mut self, n: usize) {
        let kv_dim = self.cfg.kvh * self.cfg.hd;
        for v in self.k_cache.iter_mut().chain(self.v_cache.iter_mut()) {
            v.truncate(n * kv_dim);
        }
        self.pos = n;
    }

    fn attention(cfg: &LlmConfig, lw: &CpuLayer, fr: &[f32], pos: usize,
                 mut q: Vec<f32>, mut k: Vec<f32>, v: Vec<f32>,
                 keys: &mut Vec<f32>, values: &mut Vec<f32>) -> Vec<f32> {
        let q_dim = cfg.heads * cfg.hd;
        let kv_dim = cfg.kvh * cfg.hd;
        // ---- QK-norm (per head, before RoPE) ----
        if let Some(qn) = &lw.q_norm {
            for head in 0..cfg.heads {
                let s = rms_norm(&q[head * cfg.hd..(head + 1) * cfg.hd], qn, cfg.eps);
                q[head * cfg.hd..(head + 1) * cfg.hd].copy_from_slice(&s);
            }
        }
        if let Some(kn) = &lw.k_norm {
            for head in 0..cfg.kvh {
                let s = rms_norm(&k[head * cfg.hd..(head + 1) * cfg.hd], kn, cfg.eps);
                k[head * cfg.hd..(head + 1) * cfg.hd].copy_from_slice(&s);
            }
        }

        // ---- RoPE ----

        for head in 0..cfg.heads {
            rope_in_place(&mut q[head * cfg.hd..(head + 1) * cfg.hd], fr, pos, cfg.rope_dim, cfg.rope_neox);
        }
        for head in 0..cfg.kvh {
            rope_in_place(&mut k[head * cfg.hd..(head + 1) * cfg.hd], fr, pos, cfg.rope_dim, cfg.rope_neox);
        }

        // ---- KV cache append ----
        keys.extend_from_slice(&k);
        values.extend_from_slice(&v);

        // ---- Attention ----
        let win = if lw.local { cfg.sliding_window } else { 0 };
        let group = cfg.heads / cfg.kvh;
        let mut attn = vec![0f32; q_dim];
        for head in 0..cfg.heads {
            let kvh_i = head / group;
            let qh = &q[head * cfg.hd..(head + 1) * cfg.hd];
            let mut scores = vec![f32::NEG_INFINITY; pos + 1];
            for (p, s) in scores.iter_mut().enumerate() {
                if win > 0 && pos - p >= win {
                    continue;
                }
                let kp = &keys[p * kv_dim + kvh_i * cfg.hd..p * kv_dim + (kvh_i + 1) * cfg.hd];
                *s = qh.iter().zip(kp.iter()).map(|(a, b)| a * b).sum::<f32>() * cfg.attn_scale;
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            let hd = cfg.hd;
            let mut acc = vec![0f32; hd];
            for (p, s) in scores.iter().enumerate() {
                if *s == f32::NEG_INFINITY {
                    continue;
                }
                let wgt = (*s - mx).exp();
                sum += wgt;
                let vp = &values[p * kv_dim + kvh_i * cfg.hd..p * kv_dim + (kvh_i + 1) * cfg.hd];
                for d in 0..hd {
                    acc[d] += wgt * vp[d];
                }
            }
            for d in 0..hd {
                attn[head * hd + d] = acc[d] / sum;
            }
        }

        attn
    }

    /// Each weight row is unpacked once for the block. Keep the exact same
    /// floating-point reduction order as matvec for each individual token.
    fn project(&self, t: &TensorInfo, xs: &[Vec<f32>], bias: Option<&[f32]>) -> Vec<Vec<f32>> {
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let n = xs.len();
        let bytes = self.model.tensor_bytes(t).expect("tensor range checked at load");
        let rb = row_bytes(t.dtype, cols).expect("dtype admitted at load");
        let packed = (n >= BLOCK / 2 && n <= BLOCK
            && std::env::var_os("UNDERKEEL_CPU_SCALAR_PROJECT").is_none())
            .then(|| pack_tokens(xs, cols));
        let mut out = vec![0f32; rows * n];
        out.par_chunks_mut(n).enumerate().for_each_init(
            || vec![0f32; cols],
            |w, (r, dst)| {
                dequant_row(t.dtype, &bytes[r * rb..(r + 1) * rb], w);
                if let Some(inputs) = &packed {
                    dst.copy_from_slice(&project_row(w, inputs)[..n]);
                } else {
                    for (o, x) in dst.iter_mut().zip(xs) {
                        *o = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                    }
                }
                if let Some(b) = bias {
                    for o in dst {
                        *o += b[r];
                    }
                }
            },
        );
        (0..n).map(|i| out[i..].iter().step_by(n).copied().collect()).collect()
    }

    /// Only the final prompt token needs a vocabulary prediction. The caller
    /// passes the uncached prefix here and decodes the final token normally.
    pub fn prefill(&mut self, tokens: &[u32]) {
        if std::env::var_os("UNDERKEEL_CPU_SERIAL_PREFILL").is_some() {
            for &token in tokens {
                self.forward_logits(token);
            }
            return;
        }
        for block in tokens.chunks(BLOCK) {
            self.prefill_block(block);
        }
    }

    fn prefill_block(&mut self, tokens: &[u32]) {
        let cfg = &self.cfg;
        let q_dim = cfg.heads * cfg.hd;
        let kv_dim = cfg.kvh * cfg.hd;
        let mut xs: Vec<_> = tokens.iter().map(|&tok| {
            let mut x = vec![0f32; cfg.hidden];
            self.embed_row(tok, &mut x);
            if cfg.embed_scale != 1.0 {
                for v in &mut x { *v *= cfg.embed_scale; }
            }
            x
        }).collect();

        for (l, lw) in self.layers.iter().enumerate() {
            let h: Vec<_> = xs.iter().map(|x| rms_norm(x, &lw.attn_norm, cfg.eps)).collect();
            let projections: Vec<_> = if let Some(qkv) = &lw.qkv {
                self.project(qkv, &h, lw.qkv_bias.as_deref()).into_iter().map(|mut q| {
                    let v = q.split_off(q_dim + kv_dim);
                    let k = q.split_off(q_dim);
                    (q, k, v)
                }).collect()
            } else {
                let q = self.project(lw.q.as_ref().unwrap(), &h, lw.q_bias.as_deref());
                let k = self.project(lw.k.as_ref().unwrap(), &h, lw.k_bias.as_deref());
                let v = self.project(lw.v.as_ref().unwrap(), &h, lw.v_bias.as_deref());
                q.into_iter().zip(k).zip(v).map(|((q, k), v)| (q, k, v)).collect()
            };
            let fr = if lw.local { &self.fr_local } else { &self.fr };
            let mut attn = Vec::with_capacity(xs.len());
            for (i, (q, k, v)) in projections.into_iter().enumerate() {
                attn.push(Self::attention(cfg, lw, fr, self.pos + i, q, k, v,
                                          &mut self.k_cache[l], &mut self.v_cache[l]));
            }
            // The last layer's output is unused during prefix ingestion.
            if l + 1 == cfg.layers { break; }
            let os = self.project(&lw.o, &attn, lw.o_bias.as_deref());
            for (x, mut o) in xs.iter_mut().zip(os) {
                if let Some(norm) = &lw.post_attn_norm { o = rms_norm(&o, norm, cfg.eps); }
                for (a, b) in x.iter_mut().zip(o) { *a += b; }
            }
            let h2: Vec<_> = xs.iter().map(|x| rms_norm(x, &lw.ffn_norm, cfg.eps)).collect();
            let mut gates = self.project(&lw.gate, &h2, None);
            let up = self.project(&lw.up, &h2, None);
            for (g, u) in gates.iter_mut().zip(up) {
                for (gv, uv) in g.iter_mut().zip(u) {
                    *gv = if cfg.is_geglu { gelu_tanh(*gv) } else { silu(*gv) } * uv;
                }
            }
            let down = self.project(&lw.down, &gates, None);
            for (x, mut d) in xs.iter_mut().zip(down) {
                if let Some(norm) = &lw.post_ffw_norm { d = rms_norm(&d, norm, cfg.eps); }
                for (a, b) in x.iter_mut().zip(d) { *a += b; }
            }
        }
        self.pos += tokens.len();
    }

    /// Feed one token at the current position; returns the logits
    /// for the next token. Mirrors `GgufLlm::forward_logits`.
    pub fn forward_logits(&mut self, tok: u32) -> &[f32] {
        let cfg = &self.cfg;
        let pos = self.pos;
        let hidden = cfg.hidden;
        let q_dim = cfg.heads * cfg.hd;
        let kv_dim = cfg.kvh * cfg.hd;

        let mut x = vec![0f32; hidden];
        self.embed_row(tok, &mut x);
        if cfg.embed_scale != 1.0 {
            for v in x.iter_mut() {
                *v *= cfg.embed_scale;
            }
        }

        for l in 0..cfg.layers {
            let lw = &self.layers[l];
            let h = rms_norm(&x, &lw.attn_norm, cfg.eps);

            // ---- QKV projections (+ biases) ----
            let (q, k, v) = if let Some(qkv) = &lw.qkv {
                let mut all = vec![0f32; q_dim + 2 * kv_dim];
                self.matvec(qkv, &h, &mut all);
                if let Some(b) = &lw.qkv_bias {
                    for (i, bi) in b.iter().enumerate() {
                        all[i] += bi;
                    }
                }
                let vv = all.split_off(q_dim + kv_dim);
                let kk = all.split_off(q_dim);
                (all, kk, vv)
            } else {
                let mut q = vec![0f32; q_dim];
                let mut k = vec![0f32; kv_dim];
                let mut v = vec![0f32; kv_dim];
                self.matvec(lw.q.as_ref().expect("q weight"), &h, &mut q);
                self.matvec(lw.k.as_ref().expect("k weight"), &h, &mut k);
                self.matvec(lw.v.as_ref().expect("v weight"), &h, &mut v);
                if let Some(b) = &lw.q_bias {
                    for (i, bi) in b.iter().enumerate() { q[i] += bi; }
                }
                if let Some(b) = &lw.k_bias {
                    for (i, bi) in b.iter().enumerate() { k[i] += bi; }
                }
                if let Some(b) = &lw.v_bias {
                    for (i, bi) in b.iter().enumerate() { v[i] += bi; }
                }
                (q, k, v)
            };

            let fr = if lw.local { &self.fr_local } else { &self.fr };
            let attn = Self::attention(cfg, lw, fr, pos, q, k, v,
                                       &mut self.k_cache[l], &mut self.v_cache[l]);

            // ---- Output projection + post-attn sandwich norm ----
            let mut o = vec![0f32; hidden];
            self.matvec(&lw.o, &attn, &mut o);
            if let Some(b) = &lw.o_bias {
                for (i, bi) in b.iter().enumerate() { o[i] += bi; }
            }
            if let Some(pa) = &lw.post_attn_norm {
                o = rms_norm(&o, pa, cfg.eps);
            }
            for i in 0..hidden {
                x[i] += o[i];
            }

            // ---- FFN ----
            let h2 = rms_norm(&x, &lw.ffn_norm, cfg.eps);
            let mut g = vec![0f32; cfg.ff];
            let mut u = vec![0f32; cfg.ff];
            self.matvec(&lw.gate, &h2, &mut g);
            self.matvec(&lw.up, &h2, &mut u);
            let m: Vec<f32> = if cfg.is_geglu {
                g.iter().zip(u.iter()).map(|(gv, uv)| gelu_tanh(*gv) * uv).collect()
            } else {
                g.iter().zip(u.iter()).map(|(gv, uv)| silu(*gv) * uv).collect()
            };
            let mut d = vec![0f32; hidden];
            self.matvec(&lw.down, &m, &mut d);
            if let Some(pf) = &lw.post_ffw_norm {
                d = rms_norm(&d, pf, cfg.eps);
            }
            for i in 0..hidden {
                x[i] += d[i];
            }
        }

        let hn = rms_norm(&x, &self.out_norm, cfg.eps);
        let lm = self.out.clone().unwrap_or_else(|| self.embd.clone());
        let mut logits = vec![0f32; cfg.vocab];
        self.matvec(&lm, &hn, &mut logits);
        if cfg.final_logit_softcap > 0.0 {
            let cap = cfg.final_logit_softcap;
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
        self.logits_buf = logits;
        self.pos += 1;
        &self.logits_buf
    }
}

#[cfg(test)]
mod prefill_tests {
    use super::*;

    #[test]
    fn packed_rows_preserve_scalar_order() {
        for width in [1, 7, 32, 257, 2048] {
            let weights: Vec<_> = (0..width).map(|i| (i as f32 * 0.123).cos()).collect();
            for n in 8..=BLOCK {
                let xs: Vec<Vec<_>> = (0..n).map(|lane| (0..width)
                    .map(|i| ((i * lane) as f32 * 1.7).sin()).collect()).collect();
                let actual = project_row(&weights, &pack_tokens(&xs, width));
                for (i, x) in xs.iter().enumerate() {
                    let expected: f32 = weights.iter().zip(x).map(|(a, b)| a * b).sum();
                    assert_eq!(actual[i].to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    #[ignore = "set UNDERKEEL_TEST_GGUF to a stock dense GGUF"]
    fn block_matches_serial_and_rewind() {
        let path = std::env::var("UNDERKEEL_TEST_GGUF").unwrap();
        let mut m = CpuLlm::load(path, 128).unwrap();
        let ids: Vec<u32> = (1..=19).map(|i| 313 * i).collect();
        for &id in &ids { m.forward_logits(id); }
        let keys = m.k_cache.clone();
        let values = m.v_cache.clone();
        let logits = m.forward_logits(27).to_vec();
        m.reset();
        for start in [0, 3, 4, 11, 18, 19] {
            m.rewind(start);
            for block in ids[start..].chunks(16) { m.prefill_block(block); }
            assert_eq!(m.pos, ids.len());
            for (actual, expected) in [(&m.k_cache, &keys), (&m.v_cache, &values)] {
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert_eq!(a.len(), b.len());
                    assert!(a.iter().zip(b).all(|(x,y)| x.to_bits() == y.to_bits()));
                }
            }
            let next = m.forward_logits(27);
            assert_eq!(next.len(), logits.len());
            assert!(next.iter().zip(&logits).all(|(x,y)| x.to_bits() == y.to_bits()));
        }
    }
}
