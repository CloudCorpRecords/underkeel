//! Q4-B/C: qwen4exp forward driver — platform-independent f32 reference
//! implementation of the Qwen4-35B-A3B (arch `qwen4exp`) forward pass.
//!
//! Semantics follow ggml-org's llama.cpp implementation
//! (src/models/qwen4exp.cpp + delta-net-base.cpp + the ggml
//! gated_delta_net / lightning_indexer ops), cross-checked layer by layer
//! against an independent numpy reference (see
//! ~/workspace/qwen4-trial/mini-qwen4exp/qwen4_ref.py and
//! QWEN4-BC-FORWARD.md). This driver is the semantic vehicle: it runs on
//! any platform (including GPU-less CI) so the math is verified before the
//! Metal/CUDA graph wiring consumes the same semantics.
//!
//! Design points:
//! - The PLE n-gram table is NEVER materialized: rows are dequantized on
//!   demand from the host mmap (Q4-B: the 11.52 GB table stays out of the
//!   loaded weight set by design).
//! - The MoE expert stacks are NEVER materialized either: they stay in
//!   the host mapping and each selected expert's slice is dequantized on
//!   demand (see ExpertStack). Materializing them as f32 is not a
//!   staging option — on the 35B they measure ~120 GiB as f32 against
//!   12 GiB on disk (Q4-A plan classes), which no target machine holds;
//!   per token only top-k of the stack is ever read. This is the
//!   driver's general MoE staging on every platform, not a per-model
//!   or per-OS special case: dense tensors materialize at load, the
//!   expert-major stacks stream from the mapping.
//! - Anything this driver cannot execute faithfully is a named load-time
//!   error, never a silent approximation: mixed nonzero compress ratios,
//!   more than one PLE layer, a non-recurrent PLE layer, dense (non-MoE)
//!   FFNs, and weight dtypes with no CPU row dequantizer (see the
//!   milestone record's named gaps). Q2_K / Q3_K / Q8_1 CPU row
//!   dequantizers landed as Q4-D prep (keel.rs, ggml-verified); the
//!   remaining no-CPU-dequantizer dtypes are the IQ2/IQ3/IQ1 families
//!   and Q8_K.

use std::path::Path;

use crate::gguf::TensorInfo;
use crate::gguf_llm::GgufModel;
use crate::qwen4::Qwen4Config;

// ---------------------------------------------------------------------------
// small math helpers (row-major matrices: W is [out][in], y = W x)
// ---------------------------------------------------------------------------

fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut y = vec![0f32; out_dim];
    if out_dim >= 256 && in_dim >= 256 {
        y.par_iter_mut().enumerate().for_each(|(o, slot)| {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0f32;
            for i in 0..in_dim {
                acc += row[i] * x[i];
            }
            *slot = acc;
        });
    } else {
        for o in 0..out_dim {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0f32;
            for i in 0..in_dim {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
    }
    y
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w.iter()).map(|(v, g)| v * inv * g).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + (-x.abs()).exp()).ln() + x.max(0.0)
    }
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = x.iter().map(|v| (v - mx).exp()).collect();
    let s: f32 = out.iter().sum();
    for v in out.iter_mut() {
        *v /= s;
    }
    out
}

/// NEOX rotate-half on the first `dim` components, in place.
fn rope_in_place(x: &mut [f32], pos: usize, dim: usize, inv_freq: &[f32]) {
    let half = dim / 2;
    for i in 0..half {
        let ang = pos as f32 * inv_freq[i];
        let (c, s) = (ang.cos(), ang.sin());
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

// ---------------------------------------------------------------------------
// weight loading: full-tensor dequant to f32 via existing row machinery
// ---------------------------------------------------------------------------

fn dequant_tensor(model: &GgufModel, t: &TensorInfo) -> Result<Vec<f32>, String> {
    let nelem: usize = t.dims.iter().map(|&d| d as usize).product();
    match t.dtype {
        // handled by GgufModel::tensor_f32 (F32/F16/BF16/TQ1_0/IQ4_NL)
        0 | 1 | 30 | 34 | 20 => model.tensor_f32(t).map_err(|e| e.to_string()),
        2 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 39 => {
            // keel row dequantizers; rows are dims[0]-wide
            let cols = t.dims[0] as usize;
            let rows = nelem / cols;
            let bytes = model.tensor_bytes(t).map_err(|e| e.to_string())?;
            let row_bytes = bytes.len() / rows;
            let mut out = vec![0f32; nelem];
            for r in 0..rows {
                let src = &bytes[r * row_bytes..(r + 1) * row_bytes];
                let dst = &mut out[r * cols..(r + 1) * cols];
                match t.dtype {
                    2 => crate::keel::dequant_q4_0_row(src, dst),
                    8 => crate::keel::dequant_q8_0_row(src, dst),
                    9 => crate::keel::dequant_q8_1_row(src, dst),
                    10 => crate::keel::dequant_q2k_row(src, dst),
                    11 => crate::keel::dequant_q3k_row(src, dst),
                    12 => crate::keel::dequant_q4k_row(src, dst),
                    13 => crate::keel::dequant_q5k_row(src, dst),
                    14 => crate::keel::dequant_q6k_row(src, dst),
                    _ => crate::keel::dequant_mxfp4_row(src, dst),
                }
            }
            Ok(out)
        }
        dt => Err(format!(
            "qwen4exp forward: tensor '{}' has dtype {} ({}), which has no CPU row dequantizer in this driver (device-path-only for now)",
            t.name,
            dt,
            crate::gguf::dtype_name(dt)
        )),
    }
}

/// Dequantize a contiguous range of rows of a tensor straight from the
/// host mapping. A "row" is dims[0] elements — the layout dequant_tensor
/// produces for the whole tensor — and every row dequantizer is
/// row-independent, so the result is bit-identical to the matching slice
/// of a full materialization.
fn dequant_tensor_rows(
    model: &GgufModel,
    t: &TensorInfo,
    row_start: usize,
    n_rows: usize,
) -> Result<Vec<f32>, String> {
    let nelem: usize = t.dims.iter().map(|&d| d as usize).product();
    let cols = t.dims[0] as usize;
    let total_rows = nelem / cols;
    if row_start + n_rows > total_rows {
        return Err(format!(
            "qwen4exp forward: row range {row_start}..{} out of bounds for tensor '{}' ({total_rows} rows)",
            row_start + n_rows,
            t.name
        ));
    }
    let bytes = model.tensor_bytes(t).map_err(|e| e.to_string())?;
    let row_bytes = bytes.len() / total_rows;
    dequant_bytes_rows(
        &bytes[row_start * row_bytes..(row_start + n_rows) * row_bytes],
        t.dtype,
        cols,
        &t.name,
    )
}

/// One expert-major weight stack ([n_expert][rows_per_expert][cols])
/// held as a host-mapping reference instead of a materialized f32 copy.
/// The forward reads only the top-k selected experts per token, so the
/// stack is dequantized one expert slice at a time and the slice is
/// dropped after use: resident memory stays bounded by the dense
/// weight set plus one expert slice, independent of stack size.
struct ExpertStack {
    t: TensorInfo,
    rows_per_expert: usize,
}

impl ExpertStack {
    fn expert(&self, model: &GgufModel, e: usize) -> Result<Vec<f32>, String> {
        dequant_tensor_rows(model, &self.t, e * self.rows_per_expert, self.rows_per_expert)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    let v = if exp == 0 {
        frac * 2f32.powi(-24)
    } else if exp == 31 {
        if frac == 0.0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + frac / 1024.0) * 2f32.powi(exp - 15)
    };
    if sign == 1 { -v } else { v }
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Dequantize a byte slice holding whole rows of `row_len` elements.
pub(crate) fn dequant_bytes_rows(
    bytes: &[u8],
    dtype: u32,
    row_len: usize,
    name: &str,
) -> Result<Vec<f32>, String> {
    match dtype {
        0 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        1 => Ok(bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        30 => Ok(bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        2 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 39 => {
            let rows = bytes.len() / (crate::gguf::dtype_byte_len(dtype, row_len as u64).unwrap());
            let row_bytes = bytes.len() / rows;
            let mut out = vec![0f32; rows * row_len];
            for r in 0..rows {
                let src = &bytes[r * row_bytes..(r + 1) * row_bytes];
                let dst = &mut out[r * row_len..(r + 1) * row_len];
                match dtype {
                    2 => crate::keel::dequant_q4_0_row(src, dst),
                    8 => crate::keel::dequant_q8_0_row(src, dst),
                    9 => crate::keel::dequant_q8_1_row(src, dst),
                    10 => crate::keel::dequant_q2k_row(src, dst),
                    11 => crate::keel::dequant_q3k_row(src, dst),
                    12 => crate::keel::dequant_q4k_row(src, dst),
                    13 => crate::keel::dequant_q5k_row(src, dst),
                    14 => crate::keel::dequant_q6k_row(src, dst),
                    _ => crate::keel::dequant_mxfp4_row(src, dst),
                }
            }
            Ok(out)
        }
        20 => {
            let mut out = vec![0f32; bytes.len() / 18 * 32];
            crate::gguf_llm::dequant_iq4_nl_row(bytes, &mut out);
            Ok(out)
        }
        34 => {
            let mut out = vec![0f32; bytes.len() / 54 * 256];
            crate::gguf_llm::dequant_tq1_0_row(bytes, &mut out);
            Ok(out)
        }
        dt => Err(format!(
            "qwen4exp forward: tensor '{name}' has dtype {} ({}), unsupported for row reads",
            dt,
            crate::gguf::dtype_name(dt)
        )),
    }
}

// ---------------------------------------------------------------------------
// weights
// ---------------------------------------------------------------------------

struct HcWeights {
    norm: Vec<f32>,               // [hc * H] grouped gamma (stored folded)
    up: Vec<f32>,                 // [hc*H][hc_lr]
    down_inject: Option<Vec<f32>>, // [hc_lr + hc][hc*H] merged form
    down: Option<Vec<f32>>,        // [hc_lr][hc*H] separate form
    inject: Option<Vec<f32>>,      // [hc][hc*H] separate form
}

struct DeltaWeights {
    qkv_gate: Vec<f32>, // [conv_dim + value_dim][H]
    conv1d: Vec<f32>,   // [conv_dim][K] (channel-major, tap-contiguous)
    beta_alpha: Vec<f32>, // [2 * v_heads][H]
    ssm_a: Vec<f32>,    // [v_heads] stored as -exp(A_log)
    dt_bias: Vec<f32>,  // [v_heads]
    norm: Vec<f32>,     // [state_dim]
    out: Vec<f32>,      // [H][value_dim]
}

struct IndexerWeights {
    q_proj: Vec<f32>, // [idx_heads * idx_dim][H]
    k_proj: Vec<f32>, // [idx_dim][H]
    q_norm: Vec<f32>, // [idx_dim]
    k_norm: Vec<f32>, // [idx_dim]
}

struct AttnWeights {
    q: Vec<f32>, // [heads * 2 * head_dim][H], [q|gate] interleaved per head
    k: Vec<f32>, // [kv_heads * head_dim][H]
    v: Vec<f32>,
    q_norm: Vec<f32>, // [head_dim]
    k_norm: Vec<f32>,
    out: Vec<f32>, // [H][heads * head_dim]
    indexer: Option<IndexerWeights>,
}

enum MixerWeights {
    Delta(DeltaWeights),
    Attn(AttnWeights),
}

struct PleWeights {
    key: Vec<f32>,       // [hc*H][ple_emb_width]
    value: Vec<f32>,     // [H][ple_emb_width]
    norm_key: Vec<f32>,  // [hc*H]
    norm_query: Vec<f32>, // [hc*H]
    norm_conv: Vec<f32>, // [hc*H]
    conv1d: Vec<f32>,    // [hc*H][ple_conv_kernel] (channel-major)
}

struct MoeWeights {
    router: Vec<f32>,          // [n_expert][H]
    gate_exps: ExpertStack,    // [n_expert][expert_ff][H] — host-resident
    up_exps: ExpertStack,
    down_exps: ExpertStack,    // [n_expert][H][expert_ff] — host-resident
    gate_shexp: Vec<f32>,   // [shared_ff][H]
    up_shexp: Vec<f32>,
    down_shexp: Vec<f32>,   // [H][shared_ff]
    gate_inp_shexp: Vec<f32>, // [H]
}

struct LayerWeights {
    hc_attn: HcWeights,
    hc_ffn: HcWeights,
    mixer: MixerWeights,
    ple: Option<PleWeights>,
    moe: MoeWeights,
}

struct Weights {
    tok_embd: Vec<f32>, // [vocab][H]
    output: Vec<f32>,   // [vocab][H]
    head: HcWeights,    // output_hc_* final fold (down-only form)
    layers: Vec<LayerWeights>,
}

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------

enum LayerState {
    Delta {
        conv_hist: Vec<Vec<f32>>, // last K-1 qkv vectors, oldest first
        s: Vec<f32>,              // [v_heads][state][state]
    },
    Attn {
        k: Vec<Vec<f32>>,        // per position: [kv_heads * head_dim] (roped)
        v: Vec<Vec<f32>>,        // per position: [kv_heads * head_dim]
        idx_raw: Vec<Vec<f32>>,  // per position: [idx_dim] raw indexer keys
        idx_pool: Vec<Vec<f32>>, // per completed block: [idx_dim] pooled keys
    },
}

pub struct Qwen4State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    layers: Vec<LayerState>,
    ple_hist: Vec<Vec<f32>>, // PLE conv history rows (oldest first), hc_dim wide
}

impl Qwen4State {
    fn new(cfg: &Qwen4Config) -> Self {
        let conv_dim = cfg.ssm_state_size * cfg.ssm_group_count * 2
            + cfg.ssm_state_size * cfg.ssm_time_step_rank;
        let layers = cfg
            .recurrent_layers
            .iter()
            .map(|&recr| {
                if recr {
                    LayerState::Delta {
                        conv_hist: vec![vec![0f32; conv_dim]; cfg.ssm_conv_kernel - 1],
                        s: vec![
                            0f32;
                            cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size
                        ],
                    }
                } else {
                    LayerState::Attn { k: Vec::new(), v: Vec::new(), idx_raw: Vec::new(), idx_pool: Vec::new() }
                }
            })
            .collect();
        Self { pos: 0, tokens: Vec::new(), layers, ple_hist: Vec::new() }
    }
}

/// Which HC call site an [`HcTrace`] record belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcSite {
    Attn,
    Ffn,
    Head,
}

/// One captured hyper-connection block call (Q4-D stage-capture
/// harness): the wide residual entering `hc_mix`, its mixed
/// output, the effective inject the combine consumed (after the
/// no-inject default is applied), the block output that was
/// scattered, and the wide residual after the combine. Head
/// records carry no inject/block_out/res_out — the head mix is
/// terminal. Captured only when `Qwen4Model::hc_trace_hook` is
/// set; the hook is a diagnostic surface for differential gates
/// and changes no math.
#[derive(Debug, Clone)]
pub struct HcTrace {
    pub layer: Option<usize>,
    pub site: HcSite,
    pub res_in: Vec<f32>,
    pub mixed: Vec<f32>,
    pub inject: Option<Vec<f32>>,
    pub block_out: Option<Vec<f32>>,
    pub res_out: Option<Vec<f32>>,
}

/// One captured MoE block call (Q4-D stage capture): the block
/// input (the FFN site's mixed vector), the router's selected
/// expert ids in selection order, the renormalized weights they
/// were joined with, the shared expert's scalar gate, and the
/// block output. Captured only when `Qwen4Model::moe_trace_hook`
/// is set; the hook is a diagnostic surface for differential
/// gates and changes no math.
#[derive(Debug, Clone)]
pub struct MoeTrace {
    pub layer: usize,
    pub input: Vec<f32>,
    pub selected: Vec<usize>,
    pub weights: Vec<f32>,
    pub shared_gate: f32,
    pub out: Vec<f32>,
}

/// One captured DeltaNet block call (Q4-D stage capture): the
/// block input, the conv history and the delta state ENTERING
/// the call (cloned before the step mutates them), the
/// intermediates at the coherence bisection points (post-SiLU
/// conv stream, L2-normalized q/k per K head, per-head decay
/// and beta, pre-norm step output, gated-norm output), and
/// the history, state, and block output LEAVING the call.
/// The state is captured whole because the pairing gate
/// compares the recurrent state trajectory per head, not
/// just outputs: the grouped-vs-tiled K-head bug was
/// invisible in every surface except the state. Captured
/// only when `Qwen4Model::delta_trace_hook` is set; the hook
/// is a diagnostic surface for differential gates and
/// changes no math.
#[derive(Debug, Clone)]
pub struct DeltaTrace {
    pub layer: usize,
    pub input: Vec<f32>,
    pub conv_hist_in: Vec<Vec<f32>>,
    pub state_in: Vec<f32>,
    pub conv: Vec<f32>,
    pub qn: Vec<f32>,
    pub kn: Vec<f32>,
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    pub y: Vec<f32>,
    pub yg: Vec<f32>,
    pub conv_hist_out: Vec<Vec<f32>>,
    pub state_out: Vec<f32>,
    pub out: Vec<f32>,
}

/// One captured full-attention block call (Q4-D stage
/// capture): the block input, the normed + roped q/k and the
/// values of the current position, the output gate, the
/// lightning indexer's block scores (block order; `Some`
/// whenever the layer carries an indexer, empty until the
/// first block completes) and the keep set the step attended
/// over, the gated pre-projection vector, and the block
/// output. The keep set is captured because sparse selection
/// agreement is an exactness gate of its own — a selection
/// that differs in one position is a different model, not a
/// rounding difference. Captured only when
/// `Qwen4Model::attn_trace_hook` is set; the hook is a
/// diagnostic surface for differential gates and changes no
/// math.
#[derive(Debug, Clone)]
pub struct AttnTrace {
    pub layer: usize,
    pub input: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub gate: Vec<f32>,
    pub scores: Option<Vec<f32>>,
    pub keep: Vec<usize>,
    pub mixed: Vec<f32>,
    pub out: Vec<f32>,
}

/// One captured PLE injection call (Q4-D stage capture): the
/// wide residual entering the injection, the gathered
/// embedding (the host trigram-hash rows, dequantized), the
/// key/query/value projections, the gated vector, its
/// grouped-normed form (the conv's input), the conv
/// correction, and the wide residual after the injection.
/// Captured only when `Qwen4Model::ple_trace_hook` is set;
/// the hook is a diagnostic surface for differential gates
/// and changes no math.
#[derive(Debug, Clone)]
pub struct PleTrace {
    pub layer: usize,
    pub res_in: Vec<f32>,
    pub emb: Vec<f32>,
    pub key: Vec<f32>,
    pub query: Vec<f32>,
    pub value: Vec<f32>,
    pub gated: Vec<f32>,
    pub normed: Vec<f32>,
    pub conv: Vec<f32>,
    pub res_out: Vec<f32>,
}

// ---------------------------------------------------------------------------
// the model
// ---------------------------------------------------------------------------

// The host mapping is read-only after load and every other field is
// plain data; engine slots serialize access (same contract as
// GemmaModel's impls in gemma.rs).
unsafe impl Send for Qwen4Model {}
unsafe impl Sync for Qwen4Model {}

pub struct Qwen4Model {
    pub cfg: Qwen4Config,
    ple_eos: u32,
    w: Weights,
    /// Host mapping kept alive for lazy PLE row reads (Q4-B).
    host: GgufModel,
    ple_tensor: TensorInfo,
    inv_freq: Vec<f32>, // [rope_dim/2]
    pub state: Qwen4State,
    /// Test/diagnostic hook: when set, receives the wide residual after
    /// every layer of every forward_token call.
    pub trace_hook: Option<Vec<Vec<f32>>>,
    /// Test/diagnostic hook (Q4-D stage capture): when set, receives
    /// one [`HcTrace`] per hyper-connection call (attn mix+combine,
    /// ffn mix+combine, head mix) of every forward_token call.
    pub hc_trace_hook: Option<Vec<HcTrace>>,
    /// Test/diagnostic hook (Q4-D stage capture): when set, receives
    /// one [`MoeTrace`] per MoE block call of every forward_token call.
    pub moe_trace_hook: Option<Vec<MoeTrace>>,
    /// Test/diagnostic hook (Q4-D stage capture): when set, receives
    /// one [`DeltaTrace`] per DeltaNet block call of every
    /// forward_token call.
    pub delta_trace_hook: Option<Vec<DeltaTrace>>,
    /// Test/diagnostic hook (Q4-D stage capture): when set, receives
    /// one [`AttnTrace`] per full-attention block call of every
    /// forward_token call.
    pub attn_trace_hook: Option<Vec<AttnTrace>>,
    /// Test/diagnostic hook (Q4-D stage capture): when set, receives
    /// one [`PleTrace`] per PLE injection call of every
    /// forward_token call.
    pub ple_trace_hook: Option<Vec<PleTrace>>,
    logits: Vec<f32>,
    /// Bytes of weight data materialized at load (excludes the PLE table).
    pub loaded_weight_bytes: usize,
}

fn get_w(model: &GgufModel, hdr: &crate::gguf::TypedHeader, name: &str) -> Result<Vec<f32>, String> {
    let t = hdr
        .tensor(name)
        .ok_or_else(|| format!("qwen4exp forward: missing tensor '{name}'"))?;
    dequant_tensor(model, t)
}

fn get_hc(
    model: &GgufModel,
    hdr: &crate::gguf::TypedHeader,
    prefix: &str,
    loaded: &mut usize,
) -> Result<HcWeights, String> {
    let mut g = |name: &str| -> Result<Vec<f32>, String> {
        let v = get_w(model, hdr, name)?;
        *loaded += v.len() * 4;
        Ok(v)
    };
    let norm = g(&format!("{prefix}_norm.weight"))?;
    let up = g(&format!("{prefix}_up.weight"))?;
    let merged = format!("{prefix}_down_inject.weight");
    if hdr.tensor(&merged).is_some() {
        Ok(HcWeights { norm, up, down_inject: Some(g(&merged)?), down: None, inject: None })
    } else {
        let down = g(&format!("{prefix}_down.weight"))?;
        let inject = match hdr.tensor(&format!("{prefix}_inject.weight")) {
            Some(_) => Some(g(&format!("{prefix}_inject.weight"))?),
            None => None,
        };
        Ok(HcWeights { norm, up, down_inject: None, down: Some(down), inject })
    }
}

impl Qwen4Model {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let host = GgufModel::open(path.as_ref())
            .map_err(|e| format!("qwen4exp forward: cannot open model: {e}"))?;
        let hdr = &host.hdr;
        let cfg = crate::qwen4::parse_config(hdr)?;

        // ---- structural gates (named, never silent) ----
        if cfg.expert_count == 0 {
            return Err("qwen4exp forward: dense (non-MoE) FFN variant is not wired in this driver".into());
        }
        if cfg.ple_layers.len() > 1 {
            return Err(format!(
                "qwen4exp forward: {} PLE layers listed; the reference implementation supports exactly one",
                cfg.ple_layers.len()
            ));
        }
        if let Some(&pl) = cfg.ple_layers.first() {
            if pl < 0 || pl as usize >= cfg.layers || !cfg.recurrent_layers[pl as usize] {
                return Err(format!("qwen4exp forward: PLE layer {pl} is not a recurrent layer"));
            }
        }
        let mut kpool = 0i32;
        for (il, &r) in cfg.compress_ratios.iter().enumerate() {
            if r != 0 && !cfg.recurrent_layers.get(il).copied().unwrap_or(true) {
                if kpool != 0 && r != kpool {
                    return Err(format!(
                        "qwen4exp forward: mixed nonzero compress ratios ({kpool} and {r}); only one shared ratio is wired"
                    ));
                }
                kpool = r;
            }
        }
        if cfg.ssm_inner_size != cfg.ssm_time_step_rank * cfg.ssm_state_size {
            return Err("qwen4exp forward: ssm.inner_size != time_step_rank * state_size".into());
        }
        let ple_eos = if cfg.ple_layers.is_empty() {
            0
        } else {
            hdr.get("qwen4exp.ple.eos_token_id")
                .and_then(|v| v.as_u64())
                .ok_or("qwen4exp forward: PLE present but qwen4exp.ple.eos_token_id is missing")?
                as u32
        };

        // ---- weights ----
        let mut loaded = 0usize;
        macro_rules! gw {
            ($name:expr) => {{
                let v = get_w(&host, hdr, $name);
                if let Ok(ref vv) = v {
                    loaded += vv.len() * 4;
                }
                v
            }};
        }
        let tok_embd = gw!("token_embd.weight")?;
        let output = match hdr.tensor("output.weight") {
            Some(_) => gw!("output.weight")?,
            None => tok_embd.clone(), // tied embeddings (llama.cpp does the same)
        };
        let head = get_hc(&host, hdr, "output_hc", &mut loaded)?;

        let mut layers = Vec::with_capacity(cfg.layers);
        for il in 0..cfg.layers {
            let p = format!("blk.{il}.");
            let hc_attn = get_hc(&host, hdr, &format!("{p}hc_attn"), &mut loaded)?;
            let hc_ffn = get_hc(&host, hdr, &format!("{p}hc_ffn"), &mut loaded)?;
            let mixer = if cfg.recurrent_layers[il] {
                MixerWeights::Delta(DeltaWeights {
                    qkv_gate: gw!(&format!("{p}attn_qkv_gate.weight"))?,
                    conv1d: gw!(&format!("{p}ssm_conv1d.weight"))?,
                    beta_alpha: gw!(&format!("{p}ssm_beta_alpha.weight"))?,
                    ssm_a: gw!(&format!("{p}ssm_a"))?,
                    dt_bias: gw!(&format!("{p}ssm_dt.bias"))?,
                    norm: gw!(&format!("{p}ssm_norm.weight"))?,
                    out: gw!(&format!("{p}ssm_out.weight"))?,
                })
            } else {
                let ratio = cfg.compress_ratios.get(il).copied().unwrap_or(0);
                let indexer = if ratio > 0 {
                    Some(IndexerWeights {
                        q_proj: gw!(&format!("{p}indexer.q_proj.weight"))?,
                        k_proj: gw!(&format!("{p}indexer.k_proj.weight"))?,
                        q_norm: gw!(&format!("{p}indexer.q_norm.weight"))?,
                        k_norm: gw!(&format!("{p}indexer.k_norm.weight"))?,
                    })
                } else {
                    None
                };
                MixerWeights::Attn(AttnWeights {
                    q: gw!(&format!("{p}attn_q.weight"))?,
                    k: gw!(&format!("{p}attn_k.weight"))?,
                    v: gw!(&format!("{p}attn_v.weight"))?,
                    q_norm: gw!(&format!("{p}attn_q_norm.weight"))?,
                    k_norm: gw!(&format!("{p}attn_k_norm.weight"))?,
                    out: gw!(&format!("{p}attn_output.weight"))?,
                    indexer,
                })
            };
            let ple = if cfg.ple_layers.first() == Some(&(il as i64)) {
                Some(PleWeights {
                    key: gw!(&format!("{p}ple_key.weight"))?,
                    value: gw!(&format!("{p}ple_value.weight"))?,
                    norm_key: gw!(&format!("{p}ple_norm_key.weight"))?,
                    norm_query: gw!(&format!("{p}ple_norm_query.weight"))?,
                    norm_conv: gw!(&format!("{p}ple_norm_conv.weight"))?,
                    conv1d: gw!(&format!("{p}ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            // Expert stacks are referenced, not loaded: they stay in
            // the host mapping (ExpertStack) and are not counted in
            // `loaded` — nothing about them is materialized at load.
            let stack = |name: &str, rows_per_expert: usize| -> Result<ExpertStack, String> {
                let t = hdr
                    .tensor(name)
                    .ok_or_else(|| format!("qwen4exp forward: missing tensor '{name}'"))?;
                Ok(ExpertStack { t: t.clone(), rows_per_expert })
            };
            let moe = MoeWeights {
                router: gw!(&format!("{p}ffn_gate_inp.weight"))?,
                gate_exps: stack(&format!("{p}ffn_gate_exps.weight"), cfg.expert_ff)?,
                up_exps: stack(&format!("{p}ffn_up_exps.weight"), cfg.expert_ff)?,
                down_exps: stack(&format!("{p}ffn_down_exps.weight"), cfg.hidden)?,
                gate_shexp: gw!(&format!("{p}ffn_gate_shexp.weight"))?,
                up_shexp: gw!(&format!("{p}ffn_up_shexp.weight"))?,
                down_shexp: gw!(&format!("{p}ffn_down_shexp.weight"))?,
                gate_inp_shexp: gw!(&format!("{p}ffn_gate_inp_shexp.weight"))?,
            };
            layers.push(LayerWeights { hc_attn, hc_ffn, mixer, ple, moe });
        }

        let ple_tensor = hdr
            .tensor("per_layer_token_embd.weight")
            .cloned()
            .unwrap_or(TensorInfo { name: String::new(), dims: vec![0, 0], dtype: 0, offset: 0 });

        let inv_freq: Vec<f32> = (0..cfg.rope_dim / 2)
            .map(|i| (cfg.rope_base as f32).powf(-2.0 * i as f32 / cfg.rope_dim as f32))
            .collect();

        let state = Qwen4State::new(&cfg);
        Ok(Self {
            cfg,
            ple_eos,
            w: Weights { tok_embd, output, head, layers },
            host,
            ple_tensor,
            inv_freq,
            state,
            trace_hook: None,
            hc_trace_hook: None,
            moe_trace_hook: None,
            delta_trace_hook: None,
            attn_trace_hook: None,
            ple_trace_hook: None,
            logits: Vec::new(),
            loaded_weight_bytes: loaded,
        })
    }

    pub fn reset(&mut self) {
        self.state = Qwen4State::new(&self.cfg);
        self.logits = Vec::new();
    }

    pub fn pos(&self) -> usize {
        self.state.pos
    }

    // ---- PLE (Q4-B) ----

    /// Pure trigram-hash row selection for the token at the end of
    /// `history` (history includes the current token as its last element).
    /// Mirrors llama.cpp's llm_graph_input_qwen4exp_ple::set_input:
    /// mixed_n = ctx[0]*m[0] ^ ... ^ ctx[n-1]*m[n-1] in u64;
    /// row = mixed_n % vocab[h] + offset[h]; an EOS or missing
    /// predecessor cuts the window (that slot and all older read as EOS);
    /// the current token itself never cuts.
    pub fn ple_rows_for(
        cfg: &Qwen4Config,
        ple_eos: u32,
        history: &[u32],
    ) -> Vec<u32> {
        let n_gram = cfg.ple_ngram_size;
        let per_gram = cfg.ple_heads_per_ngram;
        let p = history.len() - 1;
        let mut ctx = vec![0u64; n_gram];
        ctx[0] = history[p] as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if p >= s { Some(history[p - s]) } else { None };
            cut = cut || t.is_none() || t == Some(ple_eos);
            ctx[s] = if cut { ple_eos as u64 } else { t.unwrap() as u64 };
        }
        let mut rows = Vec::with_capacity((n_gram - 1) * per_gram);
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(cfg.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(cfg.ple_layer_multipliers[j]);
            }
            for g in 0..per_gram {
                let h = (n - 2) * per_gram + g;
                rows.push((mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]) as u32);
            }
        }
        rows
    }

    /// One PLE table row, dequantized lazily from the host mapping.
    /// The table itself is never loaded into the weight set.
    fn ple_row(&self, row: u32) -> Result<Vec<f32>, String> {
        let t = &self.ple_tensor;
        let row_len = self.cfg.ple_input_dim;
        let row_bytes = crate::gguf::dtype_byte_len(t.dtype, row_len as u64)
            .ok_or("qwen4exp forward: PLE table dtype has no byte length")?;
        let bytes = self.host.tensor_bytes(t).map_err(|e| e.to_string())?;
        let start = row as usize * row_bytes;
        dequant_bytes_rows(&bytes[start..start + row_bytes], t.dtype, row_len, &t.name)
    }

    fn ple_embedding(&self) -> Result<Vec<f32>, String> {
        let rows = Self::ple_rows_for(&self.cfg, self.ple_eos, &self.state.tokens);
        let mut emb = Vec::with_capacity(rows.len() * self.cfg.ple_input_dim);
        for r in rows {
            emb.extend_from_slice(&self.ple_row(r)?);
        }
        Ok(emb)
    }

    /// Grouped (per-stream) RMS norm over the wide [hc * H] layout.
    fn grouped_norm(&self, x: &[f32], gamma: &[f32]) -> Vec<f32> {
        let h = self.cfg.hidden;
        let mut out = vec![0f32; x.len()];
        for s in 0..self.cfg.hc_count {
            let seg = &x[s * h..(s + 1) * h];
            let ms = seg.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ms + self.cfg.eps).sqrt();
            for i in 0..h {
                out[s * h + i] = seg[i] * inv * gamma[s * h + i];
            }
        }
        out
    }

    fn build_ple(&mut self, il: usize, res: &mut [f32]) -> Result<(), String> {
        let cfg = &self.cfg;
        let (h, hc) = (cfg.hidden, cfg.hc_count);
        let hcd = h * hc;
        let cap_res_in = if self.ple_trace_hook.is_some() { Some(res.to_vec()) } else { None };
        let emb = self.ple_embedding()?;
        let pw = self.w.layers[il].ple.as_ref().unwrap();
        let key = self.grouped_norm(&matvec(&pw.key, &emb, hcd, emb.len()), &pw.norm_key);
        let query = self.grouped_norm(res, &pw.norm_query);
        let value = matvec(&pw.value, &emb, h, emb.len());
        // per-stream gate from the key.query score
        let mut gated = vec![0f32; hcd];
        for s in 0..hc {
            let mut dot = 0f32;
            for i in 0..h {
                dot += key[s * h + i] * query[s * h + i];
            }
            let sc = dot / (h as f32).sqrt();
            let gate = sigmoid(sc.signum() * sc.abs().max(1e-6).sqrt());
            for i in 0..h {
                gated[s * h + i] = value[i] * gate;
            }
        }
        let normed = self.grouped_norm(&gated, &pw.norm_conv);
        // depthwise causal conv, kernel ple_conv_kernel, dilation ngram
        let kern = cfg.ple_conv_kernel;
        let dil = cfg.ple_ngram_size;
        let hist_len = (kern - 1) * dil;
        if self.state.ple_hist.len() < hist_len {
            self.state.ple_hist = vec![vec![0f32; hcd]; hist_len];
        }
        let mut conv = vec![0f32; hcd];
        for c in 0..hcd {
            let mut acc = 0f32;
            for k in 0..kern {
                let lag = (kern - 1 - k) * dil;
                let src = if lag == 0 {
                    normed[c]
                } else {
                    self.state.ple_hist[hist_len - lag][c]
                };
                acc += pw.conv1d[c * kern + k] * src;
            }
            conv[c] = silu(acc);
        }
        let cap_normed = if self.ple_trace_hook.is_some() { Some(normed.clone()) } else { None };
        self.state.ple_hist.push(normed);
        self.state.ple_hist.remove(0);
        for i in 0..hcd {
            res[i] += gated[i] + conv[i];
        }
        if let (Some(hook), Some(res_in), Some(normed)) =
            (&mut self.ple_trace_hook, cap_res_in, cap_normed)
        {
            hook.push(PleTrace {
                layer: il,
                res_in,
                emb,
                key,
                query,
                value,
                gated,
                normed,
                conv,
                res_out: res.to_vec(),
            });
        }
        Ok(())
    }

    // ---- hyper-connections ----

    /// Returns (mixed [H], inject [hc] when the module scatters).
    fn hc_mix(&self, x: &[f32], w: &HcWeights) -> (Vec<f32>, Option<Vec<f32>>) {
        let (h, hc, lr) = (self.cfg.hidden, self.cfg.hc_count, self.cfg.hc_low_rank);
        let hcd = h * hc;
        let xn = self.grouped_norm(x, &w.norm);
        let (lo, inject) = if let Some(di) = &w.down_inject {
            let li = matvec(di, &xn, lr + hc, hcd);
            let scale = 1.0 / hc as f32;
            let lo: Vec<f32> = li[..lr].iter().map(|v| silu(v * scale)).collect();
            let inj: Vec<f32> = li[lr..].iter().map(|v| v * scale).collect();
            (lo, Some(inj))
        } else {
            let d = w.down.as_ref().expect("hc weights: down or down_inject");
            let lo: Vec<f32> = matvec(d, &xn, lr, hcd)
                .iter()
                .map(|v| silu(v / hc as f32))
                .collect();
            let inj = w.inject.as_ref().map(|iw| {
                matvec(iw, &xn, hc, hcd).iter().map(|v| v / hc as f32).collect::<Vec<f32>>()
            });
            (lo, inj)
        };
        let gate = matvec(&w.up, &lo, hcd, lr);
        let mut mixed = vec![0f32; h];
        for s in 0..hc {
            for i in 0..h {
                mixed[i] += xn[s * h + i] * sigmoid(gate[s * h + i]);
            }
        }
        for v in mixed.iter_mut() {
            *v /= hc as f32;
        }
        (mixed, inject)
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let h = self.cfg.hidden;
        for s in 0..self.cfg.hc_count {
            let wgt = 2.0 * sigmoid(inject[s]);
            for i in 0..h {
                res[s * h + i] += out[i] * wgt;
            }
        }
    }

    // ---- Gated DeltaNet (one token) ----

    fn deltanet(&mut self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (d, nk, nv) = (cfg.ssm_state_size, cfg.ssm_group_count, cfg.ssm_time_step_rank);
        let (kd, vd) = (d * nk, d * nv);
        let conv_dim = kd * 2 + vd;
        let dw = match &self.w.layers[il].mixer {
            MixerWeights::Delta(dw) => dw,
            _ => unreachable!(),
        };
        let qkvz = matvec(&dw.qkv_gate, cur, conv_dim + vd, cfg.hidden);
        let (qkv, z) = qkvz.split_at(conv_dim);
        let ba = matvec(&dw.beta_alpha, cur, 2 * nv, cfg.hidden);

        let (conv_hist, state) = match &mut self.state.layers[il] {
            LayerState::Delta { conv_hist, s } => (conv_hist, s),
            _ => unreachable!(),
        };
        let capture = self.delta_trace_hook.is_some();
        let (cap_hist_in, cap_state_in) = if capture {
            (conv_hist.clone(), state.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        // causal conv-4 over the [q|k|v] stream, then SiLU
        let kern = cfg.ssm_conv_kernel;
        let mut conv = vec![0f32; conv_dim];
        for c in 0..conv_dim {
            let mut acc = dw.conv1d[c * kern + (kern - 1)] * qkv[c];
            for (j, hist) in conv_hist.iter().enumerate() {
                acc += dw.conv1d[c * kern + j] * hist[c];
            }
            conv[c] = silu(acc);
        }
        conv_hist.push(qkv.to_vec());
        conv_hist.remove(0);

        let mut cap_qn = if capture { vec![0f32; kd] } else { Vec::new() };
        let mut cap_kn = if capture { vec![0f32; kd] } else { Vec::new() };
        let mut cap_g = if capture { vec![0f32; nv] } else { Vec::new() };
        let mut cap_beta = if capture { vec![0f32; nv] } else { Vec::new() };
        let mut y = vec![0f32; vd];
        if capture {
            for hv in 0..nv {
                let kh = hv % nk;
                let q = &conv[kh * d..(kh + 1) * d];
                let k = &conv[kd + kh * d..kd + (kh + 1) * d];
                let v = &conv[2 * kd + hv * d..2 * kd + (hv + 1) * d];
                let qn = {
                    let inv = 1.0 / (q.iter().map(|x| x * x).sum::<f32>() + cfg.eps).sqrt();
                    q.iter().map(|x| x * inv).collect::<Vec<f32>>()
                };
                let kn = {
                    let inv = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + cfg.eps).sqrt();
                    k.iter().map(|x| x * inv).collect::<Vec<f32>>()
                };
                let g = (softplus(ba[nv + hv] + dw.dt_bias[hv]) * dw.ssm_a[hv]).exp();
                let beta = sigmoid(ba[hv]);
                cap_qn[kh * d..(kh + 1) * d].copy_from_slice(&qn);
                cap_kn[kh * d..(kh + 1) * d].copy_from_slice(&kn);
                cap_g[hv] = g;
                cap_beta[hv] = beta;
                let base = hv * d * d;
                for dv in 0..d {
                    let mut dot = 0f32;
                    for dk in 0..d {
                        let idx = base + dv * d + dk;
                        state[idx] *= g;
                        dot += state[idx] * kn[dk];
                    }
                    let delta = (v[dv] - dot) * beta;
                    for dk in 0..d {
                        state[base + dv * d + dk] += kn[dk] * delta;
                    }
                }
                let scale = 1.0 / (d as f32).sqrt();
                for dv in 0..d {
                    let mut acc = 0f32;
                    for dk in 0..d {
                        acc += state[base + dv * d + dk] * qn[dk];
                    }
                    y[hv * d + dv] = acc * scale;
                }
            }
        } else {
            use rayon::prelude::*;
            let eps = cfg.eps;
            let scale = 1.0 / (d as f32).sqrt();
            state
                .par_chunks_mut(d * d)
                .zip(y.par_chunks_mut(d))
                .enumerate()
                .for_each(|(hv, (st_h, y_h))| {
                    let kh = hv % nk;
                    let q = &conv[kh * d..(kh + 1) * d];
                    let k = &conv[kd + kh * d..kd + (kh + 1) * d];
                    let v = &conv[2 * kd + hv * d..2 * kd + (hv + 1) * d];
                    let qinv = 1.0 / (q.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                    let kinv = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                    let qn: Vec<f32> = q.iter().map(|x| x * qinv).collect();
                    let kn: Vec<f32> = k.iter().map(|x| x * kinv).collect();
                    let g = (softplus(ba[nv + hv] + dw.dt_bias[hv]) * dw.ssm_a[hv]).exp();
                    let beta = sigmoid(ba[hv]);
                    for dv in 0..d {
                        let row = &mut st_h[dv * d..(dv + 1) * d];
                        let mut dot = 0f32;
                        for dk in 0..d {
                            row[dk] *= g;
                            dot += row[dk] * kn[dk];
                        }
                        let delta = (v[dv] - dot) * beta;
                        for dk in 0..d {
                            row[dk] += kn[dk] * delta;
                        }
                    }
                    for dv in 0..d {
                        let row = &st_h[dv * d..(dv + 1) * d];
                        let mut acc = 0f32;
                        for dk in 0..d {
                            acc += row[dk] * qn[dk];
                        }
                        y_h[dv] = acc * scale;
                    }
                });
        }
        let (cap_hist_out, cap_state_out) = if capture {
            (conv_hist.clone(), state.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        // gated RMS norm: SIGMOID gate for qwen4exp (not qwen3.5's SiLU)
        let mut yg = vec![0f32; vd];
        for hv in 0..nv {
            let seg = &y[hv * d..(hv + 1) * d];
            let ms = seg.iter().map(|x| x * x).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + cfg.eps).sqrt();
            for i in 0..d {
                yg[hv * d + i] = seg[i] * inv * dw.norm[i] * sigmoid(z[hv * d + i]);
            }
        }
        let out = matvec(&dw.out, &yg, cfg.hidden, vd);
        if capture {
            if let Some(hook) = &mut self.delta_trace_hook {
                hook.push(DeltaTrace {
                    layer: il,
                    input: cur.to_vec(),
                    conv_hist_in: cap_hist_in,
                    state_in: cap_state_in,
                    conv: conv.clone(),
                    qn: cap_qn,
                    kn: cap_kn,
                    g: cap_g,
                    beta: cap_beta,
                    y: y.clone(),
                    yg: yg.clone(),
                    conv_hist_out: cap_hist_out,
                    state_out: cap_state_out,
                    out: out.clone(),
                });
            }
        }
        out
    }

    // ---- sparse full attention (one token) ----

    fn full_attn(&mut self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let pos = self.state.pos;
        let aw = match &self.w.layers[il].mixer {
            MixerWeights::Attn(aw) => aw,
            _ => unreachable!(),
        };
        let capture = self.attn_trace_hook.is_some();
        let cap_input = if capture { cur.to_vec() } else { Vec::new() };
        let qf = matvec(&aw.q, cur, nh * 2 * hd, cfg.hidden);
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for h in 0..nh {
            let src = &qf[h * 2 * hd..(h + 1) * 2 * hd];
            q[h * hd..(h + 1) * hd].copy_from_slice(&src[..hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        }
        for h in 0..nh {
            let n = rms_norm(&q[h * hd..(h + 1) * hd], &aw.q_norm, cfg.eps);
            q[h * hd..(h + 1) * hd].copy_from_slice(&n);
            rope_in_place(&mut q[h * hd..(h + 1) * hd], pos, cfg.rope_dim, &self.inv_freq);
        }
        let mut k = matvec(&aw.k, cur, nkv * hd, cfg.hidden);
        for h in 0..nkv {
            let n = rms_norm(&k[h * hd..(h + 1) * hd], &aw.k_norm, cfg.eps);
            k[h * hd..(h + 1) * hd].copy_from_slice(&n);
            rope_in_place(&mut k[h * hd..(h + 1) * hd], pos, cfg.rope_dim, &self.inv_freq);
        }
        let v = matvec(&aw.v, cur, nkv * hd, cfg.hidden);
        let (cap_k, cap_v) = if capture { (k.clone(), v.clone()) } else { (Vec::new(), Vec::new()) };

        let ratio = cfg.compress_ratios.get(il).copied().unwrap_or(0);
        let (kc, vc, keep, cap_scores) = match &mut self.state.layers[il] {
            LayerState::Attn { k: kc, v: vc, idx_raw, idx_pool } => {
                kc.push(k);
                vc.push(v);
                let (keep, cap_scores): (Vec<usize>, Option<Vec<f32>>) = if ratio > 0 {
                    let iw = aw.indexer.as_ref().expect("indexer weights for ratio > 0");
                    let raw = matvec(&iw.k_proj, cur, cfg.indexer_head_dim, cfg.hidden);
                    idx_raw.push(raw);
                    let r = ratio as usize;
                    if (pos + 1) % r == 0 {
                        let b = pos / r;
                        let id = cfg.indexer_head_dim;
                        let mut pooled = vec![0f32; id];
                        for t in b * r..(b + 1) * r {
                            for i in 0..id {
                                pooled[i] += idx_raw[t][i] / r as f32;
                            }
                        }
                        let mut pooled = rms_norm(&pooled, &iw.k_norm, cfg.eps);
                        rope_in_place(&mut pooled, b * r, cfg.rope_dim, &self.inv_freq);
                        idx_pool.push(pooled);
                    }
                    // score every completed block with this token's indexer query
                    let id = cfg.indexer_head_dim;
                    let mut qi = matvec(&iw.q_proj, cur, cfg.indexer_heads * id, cfg.hidden);
                    for h in 0..cfg.indexer_heads {
                        let n = rms_norm(&qi[h * id..(h + 1) * id], &iw.q_norm, cfg.eps);
                        qi[h * id..(h + 1) * id].copy_from_slice(&n);
                        rope_in_place(&mut qi[h * id..(h + 1) * id], pos, cfg.rope_dim, &self.inv_freq);
                    }
                    let nb = (pos + 1) / r;
                    let mut scores: Vec<(f32, usize)> = (0..nb)
                        .map(|b| {
                            let mut sc = 0f32;
                            for h in 0..cfg.indexer_heads {
                                let mut dot = 0f32;
                                for i in 0..id {
                                    dot += qi[h * id + i] * idx_pool[b][i];
                                }
                                sc += dot.max(0.0);
                            }
                            (sc / (id as f32).sqrt(), b)
                        })
                        .collect();
                    let scores_only: Vec<f32> = scores.iter().map(|s| s.0).collect();
                    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                    let n_top = nb.min(cfg.indexer_top_k / r);
                    let mut keep: Vec<usize> = Vec::new();
                    for &(_, b) in scores.iter().take(n_top) {
                        keep.extend(b * r..(b + 1) * r);
                    }
                    keep.extend(nb * r..=pos); // the incomplete tail
                    keep.sort_unstable();
                    (keep, Some(scores_only))
                } else {
                    ((0..=pos).collect(), None)
                };
                (kc.clone(), vc.clone(), keep, cap_scores)
            }
            _ => unreachable!(),
        };

        let grp = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / grp;
            let mut scores = Vec::with_capacity(keep.len());
            let mut mx = f32::NEG_INFINITY;
            for &t in &keep {
                let kt = &kc[t][kvh * hd..(kvh + 1) * hd];
                let mut dot = 0f32;
                for i in 0..hd {
                    dot += q[h * hd + i] * kt[i];
                }
                let s = dot * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for (j, &t) in keep.iter().enumerate() {
                let wgt = scores[j] / sum;
                let vt = &vc[t][kvh * hd..(kvh + 1) * hd];
                for i in 0..hd {
                    out[h * hd + i] += wgt * vt[i];
                }
            }
            for i in 0..hd {
                out[h * hd + i] *= sigmoid(gate[h * hd + i]);
            }
        }
        let block_out = matvec(&aw.out, &out, cfg.hidden, nh * hd);
        if capture {
            if let Some(hook) = &mut self.attn_trace_hook {
                hook.push(AttnTrace {
                    layer: il,
                    input: cap_input,
                    q,
                    k: cap_k,
                    v: cap_v,
                    gate,
                    scores: cap_scores,
                    keep,
                    mixed: out,
                    out: block_out.clone(),
                });
            }
        }
        block_out
    }

    // ---- MoE + shared expert (one token) ----

    fn moe(&mut self, il: usize, cur: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let mw = &self.w.layers[il].moe;
        let (h, ne, eff, sff) = (cfg.hidden, cfg.expert_count, cfg.expert_ff, cfg.shared_expert_ff);
        let logits = matvec(&mw.router, cur, ne, h);
        let probs = softmax(&logits);
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
        let sel = &order[..cfg.expert_used];
        let wsum: f32 = sel.iter().map(|&e| probs[e]).sum::<f32>().max(6.103515625e-5);
        let cap = self.moe_trace_hook.is_some();
        let (mut cap_sel, mut cap_w): (Vec<usize>, Vec<f32>) = (Vec::new(), Vec::new());
        let mut out = vec![0f32; h];
        {
            use rayon::prelude::*;
            let g_bytes = self.host.tensor_bytes(&mw.gate_exps.t).map_err(|e| e.to_string())?;
            let u_bytes = self.host.tensor_bytes(&mw.up_exps.t).map_err(|e| e.to_string())?;
            let d_bytes = self.host.tensor_bytes(&mw.down_exps.t).map_err(|e| e.to_string())?;
            let g_rb = crate::gguf::dtype_byte_len(mw.gate_exps.t.dtype, h as u64).unwrap() * mw.gate_exps.rows_per_expert;
            let u_rb = crate::gguf::dtype_byte_len(mw.up_exps.t.dtype, h as u64).unwrap() * mw.up_exps.rows_per_expert;
            let d_rb = crate::gguf::dtype_byte_len(mw.down_exps.t.dtype, eff as u64).unwrap() * mw.down_exps.rows_per_expert;
            let exp_outs: Result<Vec<(usize, f32, Vec<f32>)>, String> = sel
                .par_iter()
                .map(|&e| {
                    let wgt = probs[e] / wsum;
                    let gate = dequant_bytes_rows(&g_bytes[e * g_rb..(e + 1) * g_rb], mw.gate_exps.t.dtype, h, &mw.gate_exps.t.name)?;
                    let mut g = vec![0f32; eff];
                    for o in 0..eff {
                        let row = &gate[o * h..(o + 1) * h];
                        let mut acc = 0f32;
                        for i in 0..h { acc += row[i] * cur[i]; }
                        g[o] = acc;
                    }
                    let up = dequant_bytes_rows(&u_bytes[e * u_rb..(e + 1) * u_rb], mw.up_exps.t.dtype, h, &mw.up_exps.t.name)?;
                    let mut act = vec![0f32; eff];
                    for o in 0..eff {
                        let row = &up[o * h..(o + 1) * h];
                        let mut acc = 0f32;
                        for i in 0..h { acc += row[i] * cur[i]; }
                        act[o] = silu(g[o]) * acc;
                    }
                    let down = dequant_bytes_rows(&d_bytes[e * d_rb..(e + 1) * d_rb], mw.down_exps.t.dtype, eff, &mw.down_exps.t.name)?;
                    let mut d = vec![0f32; h];
                    for o in 0..h {
                        let row = &down[o * eff..(o + 1) * eff];
                        let mut acc = 0f32;
                        for i in 0..eff { acc += row[i] * act[i]; }
                        d[o] = acc;
                    }
                    Ok((e, wgt, d))
                })
                .collect();
            for (e, wgt, d) in exp_outs? {
                if cap {
                    cap_sel.push(e);
                    cap_w.push(wgt);
                }
                for i in 0..h {
                    out[i] += wgt * d[i];
                }
            }
        }
        // shared expert with its own scalar sigmoid gate
        let g = matvec(&mw.gate_shexp, cur, sff, h);
        let u = matvec(&mw.up_shexp, cur, sff, h);
        let act: Vec<f32> = g.iter().zip(u.iter()).map(|(gv, uv)| silu(*gv) * uv).collect();
        let d = matvec(&mw.down_shexp, &act, h, sff);
        let sg = sigmoid(mw.gate_inp_shexp.iter().zip(cur.iter()).map(|(a, b)| a * b).sum::<f32>());
        for i in 0..h {
            out[i] += sg * d[i];
        }
        if cap {
            if let Some(hook) = &mut self.moe_trace_hook {
                hook.push(MoeTrace {
                    layer: il,
                    input: cur.to_vec(),
                    selected: cap_sel,
                    weights: cap_w,
                    shared_gate: sg,
                    out: out.clone(),
                });
            }
        }
        Ok(out)
    }

    // ---- full forward ----

    /// Feed one token; returns the logits for the next token.
    pub fn forward_token(&mut self, tok: u32) -> Result<&[f32], String> {
        let (h, hc) = (self.cfg.hidden, self.cfg.hc_count);
        self.state.tokens.push(tok);
        let emb = &self.w.tok_embd[tok as usize * h..(tok as usize + 1) * h];
        let mut res = vec![0f32; h * hc];
        for s in 0..hc {
            res[s * h..(s + 1) * h].copy_from_slice(emb);
        }
        for il in 0..self.cfg.layers {
            if self.w.layers[il].ple.is_some() {
                self.build_ple(il, &mut res)?;
            }
            let (cur, inject) = self.hc_mix(&res, &self.w.layers[il].hc_attn);
            let out = if self.cfg.recurrent_layers[il] {
                self.deltanet(il, &cur)
            } else {
                self.full_attn(il, &cur)
            };
            // A module without an inject tensor scatters with weight
            // 2*sigmoid(0) = 1: a plain residual add (llama's convention).
            let inject = inject.unwrap_or_else(|| vec![0f32; hc]);
            let cap_in = if self.hc_trace_hook.is_some() { Some(res.clone()) } else { None };
            self.hc_combine(&mut res, &out, &inject);
            if let (Some(hook), Some(res_in)) = (&mut self.hc_trace_hook, cap_in) {
                hook.push(HcTrace {
                    layer: Some(il),
                    site: HcSite::Attn,
                    res_in,
                    mixed: cur.clone(),
                    inject: Some(inject.clone()),
                    block_out: Some(out.clone()),
                    res_out: Some(res.clone()),
                });
            }
            let (cur, inject) = self.hc_mix(&res, &self.w.layers[il].hc_ffn);
            let out = self.moe(il, &cur)?;
            let inject = inject.unwrap_or_else(|| vec![0f32; hc]);
            let cap_in = if self.hc_trace_hook.is_some() { Some(res.clone()) } else { None };
            self.hc_combine(&mut res, &out, &inject);
            if let (Some(hook), Some(res_in)) = (&mut self.hc_trace_hook, cap_in) {
                hook.push(HcTrace {
                    layer: Some(il),
                    site: HcSite::Ffn,
                    res_in,
                    mixed: cur.clone(),
                    inject: Some(inject.clone()),
                    block_out: Some(out.clone()),
                    res_out: Some(res.clone()),
                });
            }
            if let Some(trace) = &mut self.trace_hook {
                trace.push(res.clone());
            }
        }
        let (mixed, _) = self.hc_mix(&res, &self.w.head);
        if let Some(hook) = &mut self.hc_trace_hook {
            hook.push(HcTrace {
                layer: None,
                site: HcSite::Head,
                res_in: res.clone(),
                mixed: mixed.clone(),
                inject: None,
                block_out: None,
                res_out: None,
            });
        }
        self.logits = matvec(&self.w.output, &mixed, self.cfg.vocab, h);
        self.state.pos += 1;
        Ok(&self.logits)
    }

    /// Run a token sequence from a fresh state, returning (per-position
    /// per-layer wide residuals, per-position logits).
    pub fn forward_trace(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>), String> {
        self.reset();
        self.trace_hook = Some(Vec::new());
        let mut all_layers = Vec::new();
        let mut all_logits = Vec::new();
        for &tok in tokens {
            let n_before = self.trace_hook.as_ref().unwrap().len();
            let logits = self.forward_token(tok)?.to_vec();
            let trace = self.trace_hook.take().unwrap();
            all_layers.push(trace[n_before..].to_vec());
            self.trace_hook = Some(trace);
            all_logits.push(logits);
        }
        self.trace_hook = None;
        Ok((all_layers, all_logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_dir() -> std::path::PathBuf {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let conventional = manifest.join("../../qwen4-trial/mini-qwen4exp");
        if conventional.join("mini-qwen4exp.gguf").exists() {
            return conventional;
        }
        // Worktrees that sit one level below home (e.g.
        // ~/underkeel-q4d-metal) overshoot with the ../..
        // convention; fall back to the home-relative canonical
        // path so the gate executes there too instead of skipping.
        if let Ok(home) = std::env::var("HOME") {
            let home_dir = std::path::Path::new(&home).join("qwen4-trial/mini-qwen4exp");
            if home_dir.join("mini-qwen4exp.gguf").exists() {
                return home_dir;
            }
        }
        conventional
    }

    /// PLE trigram hash: constants computed independently (Python, from
    /// the llama.cpp formula) for the fixture's config — real multipliers
    /// [23703573157769, 20109073645365, 8052911324071], vocab sizes
    /// [37, 41, 43, 47], offsets [0, 37, 78, 121], EOS 2.
    #[test]
    fn ple_hash_matches_reference_vectors() {
        let cfg = Qwen4Config {
            layers: 4,
            hidden: 32,
            context_length: 4096,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            eps: 1e-6,
            rope_base: 10000.0,
            rope_dim: 8,
            rope_sections: vec![2, 1, 1, 0],
            expert_count: 4,
            expert_used: 2,
            expert_ff: 16,
            shared_expert_ff: 16,
            recurrent_layers: vec![true, true, true, false],
            full_attention_interval: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            ssm_inner_size: 64,
            indexer_heads: 2,
            indexer_head_dim: 8,
            indexer_top_k: 8,
            compress_ratios: vec![0, 0, 0, 4],
            hc_count: 4,
            hc_low_rank: 8,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_conv_kernel: 4,
            ple_layer_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            ple_head_offsets: vec![0, 37, 78, 121],
            ple_head_vocab_sizes: vec![37, 41, 43, 47],
            ple_input_dim: 8,
            vocab: 96,
        };
        // full window
        assert_eq!(Qwen4Model::ple_rows_for(&cfg, 2, &[5, 17, 42]), vec![33, 47, 119, 154]);
        // EOS two back: window cut to [91, EOS, EOS]
        assert_eq!(
            Qwen4Model::ple_rows_for(&cfg, 2, &[5, 17, 42, 3, 88, 17, 60, 2, 91]),
            vec![13, 73, 101, 166]
        );
        // sequence start: both predecessors missing -> EOS
        assert_eq!(Qwen4Model::ple_rows_for(&cfg, 2, &[7]), vec![34, 53, 85, 130]);
        // one predecessor present, older missing
        assert_eq!(Qwen4Model::ple_rows_for(&cfg, 2, &[7, 9]), vec![10, 56, 97, 161]);
    }

    /// End-to-end: the Rust driver vs the independent numpy reference
    /// trace over the synthetic mini-qwen4exp fixture.
    #[test]
    fn fixture_forward_matches_numpy_reference() {
        let dir = fixture_dir();
        let gguf = dir.join("mini-qwen4exp.gguf");
        let trace_path = dir.join("trace.json");
        if !gguf.exists() || !trace_path.exists() {
            eprintln!("fixture missing (run make_mini.py + qwen4_ref.py); skipping");
            return;
        }
        let trace_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
        let tokens: Vec<u32> = trace_json["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mut model = Qwen4Model::load(&gguf).expect("fixture loads");
        // Neither the PLE table nor the expert stacks are part of the
        // loaded weight set: the loaded f32 bytes equal the file's total
        // tensor bytes minus the table's 168 rows x 8 dims x 4 B and
        // minus every *_exps tensor (the fixture is all-F32, so on-disk
        // bytes == dequantized bytes for everything else).
        {
            let host = GgufModel::open(&gguf).unwrap();
            let mut total: usize = 0;
            let mut exps: usize = 0;
            for t in &host.hdr.tensors {
                let n: u64 = t.dims.iter().product();
                let b = crate::gguf::dtype_byte_len(t.dtype, n).unwrap();
                total += b;
                if t.name.ends_with("_exps.weight") {
                    exps += b;
                }
            }
            assert_eq!(model.loaded_weight_bytes + 168 * 8 * 4 + exps, total);
        }
        let (layers, logits) = model.forward_trace(&tokens).expect("forward runs");
        let positions = trace_json["positions"].as_array().unwrap();
        assert_eq!(positions.len(), tokens.len());
        let mut max_layer_diff = 0f32;
        let mut max_logit_diff = 0f32;
        let mut argmax_agree = 0usize;
        for (pi, pos) in positions.iter().enumerate() {
            let ref_layers = pos["layers"].as_array().unwrap();
            for (li, rl) in ref_layers.iter().enumerate() {
                let rl: Vec<f32> = rl.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
                assert_eq!(rl.len(), layers[pi][li].len(), "layer width at pos {pi} layer {li}");
                for (a, b) in layers[pi][li].iter().zip(rl.iter()) {
                    assert!(a.is_finite(), "non-finite at pos {pi} layer {li}");
                    max_layer_diff = max_layer_diff.max((a - b).abs());
                }
            }
            let ref_logits: Vec<f32> =
                pos["logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            for (a, b) in logits[pi].iter().zip(ref_logits.iter()) {
                assert!(a.is_finite());
                max_logit_diff = max_logit_diff.max((a - b).abs());
            }
            let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            if am(&logits[pi]) == am(&ref_logits) {
                argmax_agree += 1;
            }
        }
        eprintln!(
            "qwen4 fixture: max layer diff {max_layer_diff:.3e}, max logit diff {max_logit_diff:.3e}, argmax agree {argmax_agree}/{}",
            tokens.len()
        );
        assert!(max_layer_diff < 2e-3, "layer diff {max_layer_diff}");
        assert!(max_logit_diff < 2e-3, "logit diff {max_logit_diff}");
        assert_eq!(argmax_agree, tokens.len(), "argmax must agree at every position");

        // Determinism: a fresh run reproduces the logits bitwise.
        let (_, logits2) = model.forward_trace(&tokens).expect("forward reruns");
        assert_eq!(logits, logits2, "forward must be deterministic");
    }

    /// The lazy expert reads must be bit-identical to the matching
    /// slices of a full-tensor materialization — the staging change is
    /// a memory change, never a numerics change.
    #[test]
    fn expert_rows_match_full_materialization() {
        let dir = fixture_dir();
        let gguf = dir.join("mini-qwen4exp.gguf");
        if !gguf.exists() {
            eprintln!("fixture missing (run make_mini.py + qwen4_ref.py); skipping");
            return;
        }
        let host = GgufModel::open(&gguf).unwrap();
        let mut checked = 0usize;
        for t in &host.hdr.tensors {
            if !t.name.ends_with("_exps.weight") {
                continue;
            }
            let full = dequant_tensor(&host, t).unwrap();
            let cols = t.dims[0] as usize;
            let rows = full.len() / cols;
            for r in 0..rows {
                let one = dequant_tensor_rows(&host, t, r, 1).unwrap();
                assert_eq!(one, full[r * cols..(r + 1) * cols], "{} row {r}", t.name);
            }
            checked += 1;
        }
        assert!(checked > 0, "fixture has expert stacks to check");
    }
}
