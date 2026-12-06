//! General GPU runtime core for bonsai-forge (CORE extraction phase,
//! 2026-11-29). The hand-rolled per-model Metal streams (gemma.rs's
//! resident path) proved the kernels and the scheduling diagnosis; this
//! module is the general runtime those experiments implied, shaped the
//! way llama.cpp's runtime is shaped:
//!
//! - WEIGHT ARENA: every staged weight lives in ONE MTLBuffer at a
//!   256B-aligned offset. A [`TensorRef`] is the only handle ops see.
//!   Replaces ~340 per-tensor buffers keyed by host pointer.
//! - ACTIVATION ARENA: one MTLBuffer; a model's graph allocates named
//!   slots (byte offsets) once. The KV cache is one buffer with a
//!   per-layer offset table.
//! - KERNEL LIBRARY: architecture-independent ops over arena tensors,
//!   parameterized by shape and weight FORMAT only (Q4_0 / Q6_K / F32).
//!   No model semantics live here: V=K aliasing, weightless V norms,
//!   dual layer kinds, partial RoPE, output scales are expressed by
//!   the model's GRAPH (op choice + parameters + data tables), never
//!   by core code.
//! - GRAPH + SCHEDULER: a model builds its one-token forward ONCE as
//!   an unrolled `Vec<Op>`; the scheduler encodes a whole token from
//!   that data (one command buffer, one commit + wait), substituting
//!   the only runtime scalar, `pos`.
//!
//! Scheduling design (the phase-5 diagnosis pool: ~7 ms/token of
//! stage-transition latency across ~480 dependent-stage transitions):
//! small elementwise/reduction stages are folded INTO the streaming
//! kernels that consume them as PROLOGUES — a matvec threadgroup
//! computes a norm's global sum-of-squares redundantly (~inn L2-hot
//! reads against 100+ MB of streamed weights) and applies it while
//! loading activation slices, deleting the whole stage (dispatch +
//! barrier + kernel latency). See the experiment log's Step 0 design
//! entry for the fold list (F1-F6) and the per-step measurements.

#[cfg(target_os = "macos")]
use metal::*;

#[cfg(not(target_os = "macos"))]
pub use crate::core_cuda::{read_buffer_f16_as_f32, read_buffer_f32, runtime, KvState, Runtime};

// ---------------------------------------------------------------------
// Platform-independent data types: tensor handles, addresses, ops, graph.
// ---------------------------------------------------------------------

/// Weight data format. The kernel library is keyed by format, never by
/// model or architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fmt {
    Q4_0,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    /// GGUF Q2_K (dtype 10): 84 bytes per 256 elements (16 packed
    /// scale/min bytes, 64 2-bit quant bytes, f16 d, f16 dmin).
    /// Only Op::Matvec consumes it (Keel Q2KMatVec lowering).
    Q2K,
    /// GGUF MXFP4 (dtype 39): 17 bytes per 32 elements (E8M0 scale
    /// byte + 16 packed FP4 nibble bytes). gpt-oss expert weights.
    Mxfp4,
    F16,
    BF16,
    F32,
    /// MLX affine quantization (packed U32 + BF16 scales/biases
    /// triples). Only Op::MatvecMlx consumes it; the GGUF Matvec op
    /// declines it.
    MlxQ4,
    /// MLX affine quantization at 2 bits, group 128, with **F16**
    /// scales/biases (Ternary-Bonsai-27B as shipped by prism-ml;
    /// the header is the authority — the 122B's 4-bit repo used
    /// BF16). Packed U32, 16 elements per word, LSB-first:
    /// element j of a row = 2-bit field (j % 16) of word j / 16.
    /// Only Op::MatvecMlx consumes it.
    MlxQ2,
}

/// Which weight-side buffer a MatvecMlx reads: the resident weight
/// arena, or the bounded expert staging buffer (Qwen3.5-122B core
/// design: experts are streamed per layer per token, never resident).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WBuf {
    Arena,
    Stage,
}

/// A staged weight tensor inside the weight arena. `off`/`len` are byte
/// offsets; `rows`/`cols` describe the logical matrix (rows = output
/// dim, cols = input dim) for matvec formats, or (1, len) for vectors.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef {
    pub off: u64,
    pub len: u64,
    pub fmt: Fmt,
    pub rows: u64,
    pub cols: u64,
}

/// Byte offset into the activation arena.
pub type Act = u64;

/// A readable/writable tensor location: an activation-arena slot, or a
/// layer's KV-cache region (offset 0 = the region base; position
/// offsets are supplied by the op, e.g. Copy's `dst_per_pos`).
#[derive(Debug, Clone, Copy)]
pub enum Addr {
    Act(Act),
    KvK(usize),
    KvV(usize),
}

/// A fused input prologue for a matvec: how the kernel obtains its
/// input vector elements instead of reading a materialized buffer.
/// Each variant deletes one dependent stage from the token's chain.
#[derive(Debug, Clone, Copy)]
pub enum Prologue {
    /// Input read directly from slot `x` of the Matvec op.
    None,
    /// Input = rms_norm(src, w): the kernel computes the global
    /// sum-of-squares of `src` redundantly per threadgroup and applies
    /// inv * w[i] while loading activation slices. (F1/F4)
    Rms { src: Act, w: TensorRef, eps: f32 },
    /// Input element i = gelu_tanh(gate[i]) * up[i], computed on the
    /// fly (exact act_g formula, incl. the tanh clamp). (F3)
    ActPair { gate: Act, up: Act },
}

/// Folded attention prep (F2): the attention kernel preps its own
/// q/k/v rows instead of a separate prep stage.
#[derive(Debug, Clone, Copy)]
pub struct AttnPrep {
    /// Per-head Q-norm weights (F32, [head_dim]).
    pub nq: TensorRef,
    /// Per-head K-norm weights (F32, [head_dim]).
    pub nk: TensorRef,
    /// RoPE frequency table for this layer kind (F32, [head_dim/2]).
    pub fr: TensorRef,
    /// True when the layer has no V projection: raw V is the raw K
    /// projection (the graph expresses the alias; the kernel just
    /// reads the K slot as V).
    pub v_from_k: bool,
    pub eps: f32,
    /// ROUND6 (copy-only): false for archs whose V is used raw
    /// (qwen3/qwen3moe): the prep kernel copies V instead of applying
    /// gemma's weightless RMSNorm. True preserves gemma behaviour.
    pub v_norm: bool,
}

/// One scheduled operation. All tensor references, shapes and scales
/// are static (fixed at graph build); `pos` is the only runtime
/// scalar, supplied by the scheduler at encode time.
#[derive(Debug, Clone)]
pub enum Op {
    Matvec {
        w: TensorRef,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        pro: Prologue,
        /// Final-logit softcap for the Q6_K v2 epilogue (0 = none). If
        /// v2 is inactive the graph carries a separate Softcap op.
        cap: f32,
    },
    RmsNorm {
        x: Act,
        y: Act,
        w: Option<TensorRef>,
        rows: usize,
        n: usize,
        eps: f32,
    },
    Rope {
        v: Act,
        fr: TensorRef,
        heads: usize,
        hd: usize,
    },
    Attn {
        q: Act,
        /// Raw K/V projection slots; read only when `prep` is set
        /// (the prep kernel norms/ropes/appends them itself).
        k: Act,
        v: Act,
        layer: usize,
        out: Act,
        heads: usize,
        hd: usize,
        kvh: usize,
        win: usize,
        scale: f32,
        prep: Option<AttnPrep>,
        /// Attention sinks (gpt-oss): per-head logit added to the
        /// softmax denominator with zero value contribution. When set,
        /// enc_attn forces the split-K path (split 0 seeds its online
        /// softmax state with the sink); stock ops carry None.
        sinks: Option<TensorRef>,
    },
    /// Post-attention RMSNorm (in place) + residual add + FFN RMSNorm,
    /// one dispatch (phase-5 fusion, re-homed as a generic op).
    Chain {
        ba: Act,
        bx: Act,
        bh: Act,
        wpa: TensorRef,
        wff: TensorRef,
        n: usize,
        eps: f32,
    },
    /// Post-FFN RMSNorm (in place) + scaled residual add, one dispatch.
    Tail {
        bf: Act,
        bx: Act,
        wpf: TensorRef,
        n: usize,
        eps: f32,
        los: f32,
    },
    TailNorm {
        bf: Act,
        bx: Act,
        bh: Act,
        wpf: TensorRef,
        wnext: TensorRef,
        n: usize,
        eps: f32,
        los: f32,
    },
    Prep {
        q: Act,
        k: Act,
        v: Act,
        layer: usize,
        nq: TensorRef,
        nk: TensorRef,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        swa: bool,
        eps: f32,
    },
    Act {
        g: Act,
        u: Act,
        o: Act,
        n: usize,
    },
    Add {
        x: Act,
        a: Act,
        n: usize,
    },
    Adds {
        x: Act,
        f: Act,
        n: usize,
        s: f32,
    },
    Copy {
        src: Addr,
        dst: Addr,
        n: usize,
        /// Extra destination element offset per position (KV append:
        /// dst advances by qkv_dim elements per token). 0 for static
        /// copies.
        dst_per_pos: usize,
    },
    Softcap {
        v: Act,
        n: usize,
        cap: f32,
    },
    /// MLX affine matvec: y = W x with W the packed-U32 +
    /// scales/biases triple (w/s/b refs into `buf`). The weight
    /// ref's format selects the variant: Fmt::MlxQ4 = 4-bit,
    /// group 64, BF16 scales/biases; Fmt::MlxQ2 = 2-bit,
    /// group 128, F16 scales/biases.
    MatvecMlx {
        w: TensorRef,
        s: TensorRef,
        b: TensorRef,
        buf: WBuf,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
    },
    /// Keel v10 dual matvec (Bonsai MLP, KEEL_MLP=1): one
    /// barrier-free dispatch for gate + up with a fused silu_mul
    /// epilogue, reading the normed input slot. Replaces the
    /// MatvecMlx + MatvecMlx + SiluMul sequence (the RmsNorm op
    /// stays). Full MLX form: all six weight refs are carried,
    /// biases included - no b == -s assumption.
    KeelDual {
        x: Act,
        gw: TensorRef,
        gs: TensorRef,
        gb: TensorRef,
        uw: TensorRef,
        us: TensorRef,
        ub: TensorRef,
        o: Act,
        inn: usize,
        out: usize,
    },
    /// Keel fused MLP block (Bonsai MLP, graph built with
    /// KEEL_MLP=1): one dispatch for rms_norm(x, w_norm) -> dual
    /// MLX-Q2 matvec (gate, up) -> silu_mul, writing the fused
    /// product to `o`. Replaces the RmsNorm + MatvecMlx +
    /// MatvecMlx + SiluMul sequence. The kernel consumes the MLX
    /// bias term through the identity b == -s (verified exactly on
    /// all 128 Bonsai gate/up tensors, 2026-11-30), so no bias
    /// refs are carried.
    KeelMlp {
        x: Act,
        w_norm: TensorRef,
        gw: TensorRef,
        gs: TensorRef,
        uw: TensorRef,
        us: TensorRef,
        o: Act,
        inn: usize,
        out: usize,
    },
    /// Batched MLX affine 2-bit matvec (spec-decode Stage 3,
    /// 2026-11-30): y[p] = W x[p] for p in 0..k, where the x slot
    /// holds k consecutive input vectors of `inn` floats and the
    /// y slot k consecutive outputs of `out` floats. The weight
    /// tile for a row block is loaded once and applied to all k
    /// positions (the verify-pass amortization). MlxQ2 only; the
    /// encoder declines other formats.
    MatvecMlxB {
        w: TensorRef,
        s: TensorRef,
        b: TensorRef,
        buf: WBuf,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        k: usize,
    },
    /// Batched Gated DeltaNet step: k positions through ONE
    /// layer's DeltaStep, sequentially — the conv + delta state
    /// chains across positions exactly as k single steps would
    /// (state lives in the state arena and is updated in place,
    /// position by position). Slots are per-position arrays with
    /// the single-step strides.
    DeltaStepB {
        qkv: Act,
        z: Act,
        a: Act,
        b: Act,
        out: Act,
        state_off: u64,
        conv_w: TensorRef,
        a_log: TensorRef,
        dt_bias: TensorRef,
        norm_w: TensorRef,
        k_heads: usize,
        v_heads: usize,
        lin_dim: usize,
        k: usize,
    },
    /// Batched HeadPrep: k positions, position j prepped at
    /// absolute position pos + j (RoPE angle and KV append row).
    HeadPrepB {
        qp: Act,
        q: Act,
        gate: Act,
        kk: Act,
        vv: Act,
        layer: usize,
        nq: TensorRef,
        nk: TensorRef,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        eps: f32,
        k: usize,
    },
    /// Batched attention (no prep; K/V already in the KV arena):
    /// position j attends over rows 0..=pos+j. q/out slots are
    /// per-position arrays of heads*hd floats.
    AttnB {
        q: Act,
        out: Act,
        layer: usize,
        heads: usize,
        hd: usize,
        kvh: usize,
        scale: f32,
        k: usize,
    },
    /// One token of Gated DeltaNet (Qwen3.5 linear attention):
    /// causal depthwise conv + SiLU over the qkv slot (conv state
    /// in the state arena), normalize_qk, the gated-delta
    /// recurrence, and the gated RMS norm. State layout at
    /// `state_off` (byte offset into the state buffer): conv state
    /// [3 * conv_dim] f32, then delta state [v_heads][lin_dim]
    /// [lin_dim] f32, where conv_dim = (2 * k_heads + v_heads) *
    /// lin_dim. conv_w/a_log/dt_bias/norm_w are F32 tensors in
    /// the arena. Dims are op parameters (Bonsai core build,
    /// 2026-11-30): the 122B passes 16/64/128, Bonsai 16/48/128;
    /// v_heads must be a multiple of k_heads.
    DeltaStep {
        qkv: Act,
        z: Act,
        a: Act,
        b: Act,
        out: Act,
        state_off: u64,
        conv_w: TensorRef,
        a_log: TensorRef,
        dt_bias: TensorRef,
        norm_w: TensorRef,
        k_heads: usize,
        v_heads: usize,
        lin_dim: usize,
    },
    /// GQA prep for gated full attention (Qwen3.5): deinterleave
    /// the per-head [q | gate] pairs from the q-projection slot,
    /// per-head Q/K RMSNorm + RoPE (freq table is data), KV append
    /// of the prepped K row and the raw V row into the KV arena.
    HeadPrep {
        qp: Act,
        q: Act,
        gate: Act,
        kk: Act,
        vv: Act,
        layer: usize,
        nq: TensorRef,
        nk: TensorRef,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        eps: f32,
    },
    /// x[i] *= sigmoid(gate[i]) (attention output gate).
    GateMul {
        x: Act,
        gate: Act,
        n: usize,
    },
    /// o[i] = silu(g[i]) * u[i] (SwiGLU activation).
    SiluMul {
        g: Act,
        u: Act,
        o: Act,
        n: usize,
    },
    /// o[i] = silu_oai(g[i]) * (u[i] + 1) with clamped SwigluOAI
    /// (gpt-oss): x = min(g, 7) (upper clamp only), y = clamp(u, -7, 7),
    /// o = (x / (1 + exp(-1.702 * x))) * (y + 1). Arch-gated: only
    /// gpt-oss graphs carry this op.
    SiluMulOai {
        g: Act,
        u: Act,
        o: Act,
        n: usize,
    },
    /// x[i] *= sigmoid(logit[0]) (scalar gate, e.g. shared expert).
    ScaleSigmoid {
        x: Act,
        logit: Act,
        n: usize,
    },
    /// x[i] += s * f[i].
    Fma {
        x: Act,
        f: Act,
        n: usize,
        s: f32,
    },
    /// x[i] = 0.
    Zero {
        x: Act,
        n: usize,
    },
    /// Standard Transformer attention prep (Llama / Qwen2 / Qwen3 / Mistral):
    /// optional per-head Q/K RMSNorm + NeoX or interleaved RoPE + KV cache append
    /// (raw V, no weightless V-norm) in a single dispatch.
    StdPrep {
        q: Act,
        k: Act,
        v: Act,
        layer: usize,
        nq: Option<TensorRef>,
        nk: Option<TensorRef>,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        rope_dim: usize,
        rope_neox: bool,
        eps: f32,
    },
    /// Pre-norm fused residual add + next RMSNorm in a single dispatch:
    /// bx[i] += bf[i]; bh[i] = rms_norm(bx, wnext, eps)[i].
    ResNorm {
        bf: Act,
        bx: Act,
        bh: Act,
        wnext: TensorRef,
        n: usize,
        eps: f32,
    },
    /// In-place 1D vector bias add: v[i] += b[i] (for Qwen2 QKV biases).
    AddBias {
        v: Act,
        b: TensorRef,
        n: usize,
    },
    /// Q4-D stage 6: parameterized DeltaNet step — the device
    /// lowering of Keel's DeltaNetProgram. Same state layout as
    /// DeltaStep (conv history [(conv_kernel-1) * conv_dim], then
    /// per-head state [v_heads][lin_dim][lin_dim], at `state_off`, a
    /// BYTE offset into the state buffer), but the conv width, the
    /// L2-norm eps, the output-gate mode and the K-head pairing are
    /// parameters, and the decay reads `ssm_a` in the CPU driver's
    /// stored form (-exp(A_log)): g = exp(softplus(a + dt) * ssm_a).
    /// `qkv` holds [q | k | v] (conv applied in place over the first
    /// conv_dim elements); `z` is the gate vector right after it;
    /// `a`/`b` are the alpha/beta projection halves.
    DeltaStepX {
        qkv: Act,
        z: Act,
        a: Act,
        b: Act,
        out: Act,
        state_off: u64,
        conv_w: TensorRef,
        ssm_a: TensorRef,
        dt_bias: TensorRef,
        norm_w: TensorRef,
        k_heads: u32,
        v_heads: u32,
        lin_dim: u32,
        conv_kernel: u32,
        eps: f32,
        sigmoid_gate: bool,
        tiled: bool,
    },
    /// Q4-D stage 7: batched (chunked-prefill) form of DeltaStepX —
    /// `k` sequential positions encoded into one command buffer as
    /// the single-step op over row-strided slots (the DeltaStepB
    /// house pattern). Row strides: qkv/z (conv_dim + vdim), a/b
    /// (2 * v_heads), out (vdim). The state chains in place across
    /// the k encodes, exactly as k decode steps would leave it.
    DeltaStepXB {
        qkv: Act,
        z: Act,
        a: Act,
        b: Act,
        out: Act,
        state_off: u64,
        conv_w: TensorRef,
        ssm_a: TensorRef,
        dt_bias: TensorRef,
        norm_w: TensorRef,
        k_heads: u32,
        v_heads: u32,
        lin_dim: u32,
        conv_kernel: u32,
        eps: f32,
        sigmoid_gate: bool,
        tiled: bool,
        k: u32,
    },
    /// Q4-D stage 7: batched form of HeadPrepX — `k` positions
    /// encoded as the single-step op over row-strided slots; the
    /// rope/KV position of row j is the encode position + j.
    HeadPrepXB {
        qp: Act,
        q: Act,
        gate: Act,
        kk: Act,
        vv: Act,
        layer: usize,
        q_norm: TensorRef,
        k_norm: TensorRef,
        fr: TensorRef,
        heads: u32,
        kvh: u32,
        hd: u32,
        rope_dim: u32,
        eps: f32,
        k: u32,
    },
    /// Q4-D stage 7: batched HC mix low-rank epilogue over `rows`
    /// positions (layouts in q4x_hc_lo_b).
    HcMixLoB {
        li: Act,
        lo: Act,
        inject: Option<Act>,
        low_rank: u32,
        streams: u32,
        rows: u32,
    },
    /// Q4-D stage 7: batched HC mix gated mean over `rows`
    /// positions (layouts in q4x_hc_mean_b).
    HcMixMeanB {
        xn: Act,
        gate: Act,
        out: Act,
        hidden: u32,
        streams: u32,
        rows: u32,
    },
    /// Q4-D stage 7: batched HC combine over `rows` positions
    /// (layouts in q4x_hc_combine_b).
    HcCombineB {
        res: Act,
        out: Act,
        inject: Act,
        hidden: u32,
        streams: u32,
        rows: u32,
    },
    /// Q4-D stage 7: batched stream embed over `rows` positions
    /// (layouts in q4x_stream_embed_b).
    StreamEmbedXB {
        emb: Act,
        res: Act,
        hidden: u32,
        streams: u32,
        rows: u32,
    },
    /// Q4-D stage 7: block transpose over the stream dimension
    /// (layouts in q4x_stream_transpose).
    StreamTranspose {
        x: Act,
        y: Act,
        hidden: u32,
        streams: u32,
        rows: u32,
    },
    /// StreamTransposePm: the inverse direction — stream-major
    /// [streams][rows][hidden] to position-major
    /// [rows][streams][hidden] (the wide-projection layout).
    StreamTransposePm {
        x: Act,
        y: Act,
        hidden: u32,
        streams: u32,
        rows: u32,
    },
    /// Q4-D stage 7: batched PLE per-stream gate over `rows`
    /// positions (layouts in q4x_ple_gate_b).
    PleGateB {
        key: Act,
        query: Act,
        value: Act,
        gated: Act,
        hidden: u32,
        streams: u32,
        rows: u32,
    },
    /// Q4-D stage 7: batched PLE depthwise causal conv over `rows`
    /// positions; positions chain inside the kernel and the conv
    /// history rolls in place (layouts in q4x_ple_conv_b).
    PleConvB {
        normed: Act,
        gated: Act,
        res: Act,
        state_off: u64,
        conv_w: TensorRef,
        channels: u32,
        kernel: u32,
        dilation: u32,
        hidden: u32,
        rows: u32,
    },
    /// Q4-D stage 7: batched per-head RMS norm + partial NEOX rope
    /// over `rows` positions; row j's rope position is the encode
    /// position + j.
    NormRopeB {
        x: Act,
        w: TensorRef,
        fr: TensorRef,
        heads: u32,
        n: u32,
        rope_dim: u32,
        eps: f32,
        rows: u32,
    },
    /// Q4-D stage 7: per-row scalar multiply, x[t * n + i] *= f[t]
    /// over `rows` rows.
    ScaleRows {
        x: Act,
        f: Act,
        n: usize,
        rows: usize,
    },
    /// Grouped multi-stream RMSNorm over stream-major [streams][rows][n]
    /// with per-stream weights [streams][n], in one Metal dispatch.
    GroupedRmsNorm {
        x: Act,
        y: Act,
        w: TensorRef,
        streams: u32,
        rows: u32,
        n: u32,
        eps: f32,
    },
    /// Fused per-row scaled residual add: x[t * n + i] += f[t * n + i] * s[t].
    FmaScaled {
        x: Act,
        f: Act,
        s: Act,
        n: usize,
        rows: usize,
    },
    /// Q4-D stage 8: device-side MoE routing — the Keel router
    /// epilogues (softmax_all + topk_renorm +
    /// shared_gate_epilogue) as one single-thread kernel, so a
    /// decode token needs no host readback between the router
    /// projection and the expert stage. Selection is computed
    /// on the logits (softmax is monotonic; ties keep the
    /// lower index, matching the CPU sort's total order).
    /// Writes expert ids, gather indices (all zero: the decode
    /// source row), slot rows (identity), renorm weights and
    /// the shared-expert gate scalar. `gate_inp` is the
    /// shared-gate vector in the weight arena; None writes 0.
    RouteTopk {
        logits: Act,
        cur: Act,
        gate_inp: Option<TensorRef>,
        ids: Act,
        gather_idx: Act,
        slotrow: Act,
        scales: Act,
        sg: Act,
        n_expert: u32,
        topk: u32,
        floor: f32,
        hidden: u32,
    },
    /// Q4-D stage 8: the grouped expert stage over `topk`
    /// slots of one decode row, driven entirely by device
    /// routing buffers: gather rows, indexed gate+up (dual
    /// Q4_K, or indexed Q2_K pair + silu-mul), indexed down
    /// (Q4_K / Q6_K), weighted combine into `out`. The same
    /// kernels the batched prefill path uses, at batch 1.
    MoeGrouped {
        gate: TensorRef,
        up: TensorRef,
        down: TensorRef,
        x: Act,
        ids: Act,
        gather_idx: Act,
        slotrow: Act,
        scales: Act,
        gx: Act,
        gg: Act,
        gu: Act,
        gm: Act,
        go: Act,
        out: Act,
        hidden: u32,
        eff: u32,
        topk: u32,
    },
    /// Q4-D stage 11: the fused decode MoE stage — RouteTopk's
    /// epilogue folded into MoeGrouped's prologue. One dispatch
    /// (q4x_gather_routed) computes the routing selection in
    /// registers (threadgroup 0's simdgroup 0; butterfly merge
    /// of per-lane sorted lists over the CPU sort's total
    /// order — the same selection RouteTopk's tournament
    /// produces) and writes ids / gather indices / slot rows /
    /// renorm weights / the shared-gate scalar for the grouped
    /// tail, which then runs MoeGrouped's kernels unchanged
    /// (indexed gate+up, indexed down, weighted combine).
    /// Admitted by the host only for n_expert <= 256 (the
    /// register form's capacity: 32 lanes x 8 candidates) and
    /// topk <= 8; wider routers keep the RouteTopk +
    /// MoeGrouped pair.
    RouteMoeGrouped {
        logits: Act,
        cur: Act,
        gate_inp: Option<TensorRef>,
        gate: TensorRef,
        up: TensorRef,
        down: TensorRef,
        x: Act,
        ids: Act,
        gather_idx: Act,
        slotrow: Act,
        scales: Act,
        sg: Act,
        gx: Act,
        gg: Act,
        gu: Act,
        gm: Act,
        go: Act,
        out: Act,
        n_expert: u32,
        topk: u32,
        floor: f32,
        hidden: u32,
        eff: u32,
    },
    /// HC mix low-rank epilogue: lo[i] = silu(li[i] / streams) for
    /// i < low_rank; inject[s] = li[low_rank + s] / streams when the
    /// module scatters (inject present).
    HcMixLo {
        li: Act,
        lo: Act,
        inject: Option<Act>,
        low_rank: u32,
        streams: u32,
    },
    /// HC mix gated mean: out[i] = (1/streams) * sum_s xn[s*H+i] *
    /// sigmoid(gate[s*H+i]).
    HcMixMean {
        xn: Act,
        gate: Act,
        out: Act,
        hidden: u32,
        streams: u32,
    },
    /// HC combine: res[s*H+i] += out[i] * 2 * sigmoid(inject[s]).
    HcCombine {
        res: Act,
        out: Act,
        inject: Act,
        hidden: u32,
        streams: u32,
    },
    /// PLE per-stream gate: gated[s*H+i] = value[i] *
    /// sigmoid(sign(sc_s) * sqrt(max(|sc_s|, 1e-6))) with
    /// sc_s = dot(key_s, query_s) / sqrt(H).
    PleGate {
        key: Act,
        query: Act,
        value: Act,
        gated: Act,
        hidden: u32,
        streams: u32,
    },
    /// PLE depthwise causal conv + residual add: res[c] += gated[c]
    /// + silu(sum_k conv_w[c*K+k] * src(lag (K-1-k)*dilation)); the
    /// conv history [(kernel-1)*dilation][channels] lives at
    /// `state_off` (BYTE offset into the state buffer) and shifts in
    /// place.
    PleConv {
        normed: Act,
        gated: Act,
        res: Act,
        state_off: u64,
        conv_w: TensorRef,
        channels: u32,
        kernel: u32,
        dilation: u32,
    },
    /// Per-head RMS norm + partial NEOX rope, in place over
    /// [heads][n] rows (indexer query prep).
    NormRope {
        x: Act,
        w: TensorRef,
        fr: TensorRef,
        heads: u32,
        n: u32,
        rope_dim: u32,
        eps: f32,
    },
    /// Gated-attention head prep with the rope width as a parameter
    /// (head_prep_g generalized): q heads take [q|gate] pairs from
    /// `qp` (norm+rope into `q`, raw gate into `gate`); KV heads
    /// norm+rope `kk` into the layer's KV K rows at pos and copy
    /// `vv` raw into the V rows.
    HeadPrepX {
        qp: Act,
        q: Act,
        gate: Act,
        kk: Act,
        vv: Act,
        layer: usize,
        q_norm: TensorRef,
        k_norm: TensorRef,
        fr: TensorRef,
        heads: u32,
        kvh: u32,
        hd: u32,
        rope_dim: u32,
        eps: f32,
    },
    /// Sparse attention over an explicit position list: positions
    /// are f32 values in the act arena (exact below 2^24), gathered
    /// from the layer's F32 KV rows with online softmax.
    AttnGather {
        q: Act,
        layer: usize,
        out: Act,
        heads: u32,
        hd: u32,
        kvh: u32,
        scale: f32,
        idx: Act,
        n_idx: u32,
    },
    /// Replicate an [H] embedding row into every residual stream.
    StreamEmbedX {
        emb: Act,
        res: Act,
        hidden: u32,
        streams: u32,
    },
}

/// A model's one-token forward, built once. `x` is the residual-stream
/// slot the caller uploads the (scaled) embedding into; `logits` is
/// the slot the scheduler reads back after the wait.
#[derive(Debug, Clone)]
pub struct Graph {
    pub ops: Vec<Op>,
    pub x: Act,
    pub logits: Act,
    pub vocab: usize,
}

pub fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

// ---------------------------------------------------------------------
// macOS runtime: arenas, pipelines, scheduler.
// ---------------------------------------------------------------------

/// KV cache element storage format.
/// - `F32`: 4 bytes/elem (100% exact reference).
/// - `F16`: 2 bytes/elem (2x smaller KV RAM, matches llama.cpp default).
/// - `Q8_0`: 36 bytes per 32 elements (`float scale + 32 int8`, 4-byte aligned, 3.56x smaller than F32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFmt {
    F32,
    F16,
    Q8_0,
}

impl KvFmt {
    pub fn slot_bytes(self, kv_dim: usize) -> usize {
        match self {
            KvFmt::F32 => kv_dim * 4,
            KvFmt::F16 => kv_dim * 2,
            KvFmt::Q8_0 => {
                assert!(kv_dim % 32 == 0, "Q8_0 KV requires kv_dim % 32 == 0");
                (kv_dim / 32) * 36
            }
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(KvFmt::F32),
            "f16" | "fp16" => Some(KvFmt::F16),
            "q8" | "q8_0" | "int8" => Some(KvFmt::Q8_0),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            KvFmt::F32 => "f32",
            KvFmt::F16 => "f16",
            KvFmt::Q8_0 => "q8_0",
        }
    }

    pub fn from_env() -> Self {
        if let Ok(v) = std::env::var("UNDERKEEL_KV").or_else(|_| std::env::var("LLM_KV")) {
            if let Some(f) = Self::parse(&v) {
                return f;
            }
        }
        if std::env::var("LLM_KV_F16")
            .map(|v| v != "0" && v != "off" && v != "false")
            .unwrap_or(false)
        {
            return KvFmt::F16;
        }
        KvFmt::F32
    }

    /// The KV format explicitly requested via env, if any: `Some` only
    /// when UNDERKEEL_KV/LLM_KV is set and parses, or LLM_KV_F16 asks for
    /// f16. `from_env` deliberately collapses "no request" and "f32
    /// requested" into the same F32 value; callers that treat an explicit
    /// f32 as a hard requirement (the exact reference regime) need the
    /// distinction this preserves.
    pub fn from_env_explicit() -> Option<Self> {
        if let Ok(v) = std::env::var("UNDERKEEL_KV").or_else(|_| std::env::var("LLM_KV")) {
            if let Some(f) = Self::parse(&v) {
                return Some(f);
            }
        }
        if std::env::var("LLM_KV_F16")
            .map(|v| v != "0" && v != "off" && v != "false")
            .unwrap_or(false)
        {
            return Some(KvFmt::F16);
        }
        None
    }
}

/// Per-cache GPU KV state owned by the core path. The buffer holds all
/// layers' K and V regions; `k_off`/`v_off` are byte offsets per layer.
#[cfg(target_os = "macos")]
pub struct KvState {
    pub buf: Option<Buffer>,
    pub k_off: Vec<u64>,
    pub v_off: Vec<u64>,
    pub cap: usize,
    pub layers: usize,
    pub dead: bool,
    pub kv_fmt: KvFmt,
}

#[cfg(target_os = "macos")]
impl KvState {
    /// A state that permanently declines the core path (the cache's KV
    /// already lives on the CPU, or a capacity migration happened).
    pub fn dead(layers: usize) -> KvState {
        KvState { buf: None, k_off: Vec::new(), v_off: Vec::new(), cap: 0, layers, dead: true, kv_fmt: KvFmt::F32 }
    }

    #[inline]
    pub fn is_f16(&self) -> bool {
        self.kv_fmt == KvFmt::F16
    }

    #[inline]
    pub fn is_q8(&self) -> bool {
        self.kv_fmt == KvFmt::Q8_0
    }
}

#[cfg(target_os = "macos")]
pub fn read_buffer_f32(buf: &Buffer, byte_off: u64, dst: &mut [f32]) {
    unsafe {
        let src = (buf.contents() as *const u8).add(byte_off as usize) as *const f32;
        std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
    }
}

#[cfg(target_os = "macos")]
pub fn write_buffer_f32(buf: &Buffer, byte_off: u64, src: &[f32]) {
    unsafe {
        let dst = (buf.contents() as *mut u8).add(byte_off as usize) as *mut f32;
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
}

/// Widen an f16 region of a core buffer into f32 (KV migration
/// readback for f16 states; round 3).
#[cfg(target_os = "macos")]
pub fn read_buffer_f16_as_f32(buf: &Buffer, byte_off: u64, dst: &mut [f32]) {
    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as i32;
        let frac = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if frac == 0 {
                sign << 31
            } else {
                // subnormal: normalize
                let mut e = -14i32;
                let mut f = frac;
                while f & 0x400 == 0 {
                    f <<= 1;
                    e -= 1;
                }
                (sign << 31) | (((e + 127) as u32) << 23) | ((f & 0x3ff) << 13)
            }
        } else if exp == 31 {
            (sign << 31) | 0xff << 23 | (frac << 13)
        } else {
            (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
        };
        f32::from_bits(bits)
    }
    unsafe {
        let src = (buf.contents() as *const u8).add(byte_off as usize) as *const u16;
        for (i, d) in dst.iter_mut().enumerate() {
            *d = f16_to_f32(*src.add(i));
        }
    }
}

// Q4_0 matvec v2 with an RMS-norm PROLOGUE (CORE step B, fold F1):
// the kernel body is matvec_q4_0_v2 verbatim (same dot core, same
// accumulation order) except the activation load: the input vector is
// rms_norm(src, w) computed on the fly. Every threadgroup first
// reduces the global sum-of-squares of src redundantly (64 threads,
// strided; ~inn L2-hot reads against 100+ MB of streamed weights),
// then applies inv * w[col] while loading activation slices — the
// exact per-element expression of rms_norm_g ((x * inv) * w). The
// reduction ORDER differs from rms_norm_g (64 threads / 2 simdgroups
// vs 256 / 8), so inv can differ in the last ulp; the token gate
// arbitrates, as it did for every earlier reduction-order change.
#[cfg(target_os = "macos")]
const MSL_Q4V2R: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params2r { ulong base_off; uint blocks; uint out_rows; uint inn; float eps; };
inline float q4v2r_dot(device const uchar* blk, float sumy, thread const float* yl, uint il) {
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
kernel void matvec_q4_0_v2r(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params2r& prm [[buffer(3)]],
    device const float* wn [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // Prologue: global sum-of-squares of the raw input, reduced
    // redundantly in every threadgroup.
    float ss = 0.0f;
    uint me = sg * 32 + lane;
    for (uint i = me; i < prm.inn; i += 64) { float v = x[i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float red2[2];
    if (lane == 0) red2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt((red2[0] + red2[1]) / float(prm.inn) + prm.eps);
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane / 2;
    const uint il = (lane % 2) * 8;
    const ulong row_bytes = ulong(prm.blocks) * 18ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.blocks; ib += 16) {
        uint base = ib * 32 + il;
        float yl[16];
        float sumy = 0.0f;
        for (uint i = 0; i < 8; i += 2) {
            float y0 = x[base + i]      * inv * wn[base + i];
            float y1 = x[base + i + 1]  * inv * wn[base + i + 1];
            float y2 = x[base + i + 16] * inv * wn[base + i + 16];
            float y3 = x[base + i + 17] * inv * wn[base + i + 17];
            sumy += y0 + y1;
            yl[i]     = y0;
            yl[i + 1] = y1 * 0.00390625f;
            sumy += y2 + y3;
            yl[i + 8] = y2 * 0.0625f;
            yl[i + 9] = y3 * 0.000244140625f;
        }
        device const uchar* blk = rows + ulong(ib) * 18ul;
        s0 += q4v2r_dot(blk, sumy, yl, il);
        s1 += q4v2r_dot(blk + row_bytes, sumy, yl, il);
        s2 += q4v2r_dot(blk + 2 * row_bytes, sumy, yl, il);
        s3 += q4v2r_dot(blk + 3 * row_bytes, sumy, yl, il);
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

// Q6_K matvec v2 with an RMS-norm PROLOGUE (CORE step B, fold F4):
// matvec_q6_k_v2 verbatim except the activation loads apply
// inv * w[col] from the same redundant per-threadgroup reduction,
// and the softcap epilogue is unchanged.
#[cfg(target_os = "macos")]
const MSL_Q6KV2R: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params6v2r { ulong base_off; uint blocks; uint out_rows; float cap; uint sg_per_tg; uint inn; float eps; };
inline float q6kr_half(device const uchar* blk, uint l, uint hf, float d, thread const float* xl) {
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
inline float q6kr_rowblk(device const uchar* blk, uint l, thread const float* xl) {
    float d = float(*(device const half*)(blk + 208));
    return q6kr_half(blk, l, 0, d, xl) + q6kr_half(blk, l, 1, d, xl);
}
kernel void matvec_q6_k_v2r(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params6v2r& prm [[buffer(3)]],
    device const float* wn [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float ss = 0.0f;
    uint me = sg * 32 + lane;
    for (uint i = me; i < prm.inn; i += 64) { float v = x[i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float red2[2];
    if (lane == 0) red2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt((red2[0] + red2[1]) / float(prm.inn) + prm.eps);
    const uint first_row = (tg * prm.sg_per_tg + sg) * 4;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + prm.base_off + ulong(first_row) * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0; b < prm.blocks; b++) {
        uint xb0 = b * 256 + lane;
        float xl[8];
        xl[0] = x[xb0]       * inv * wn[xb0];
        xl[1] = x[xb0 + 32]  * inv * wn[xb0 + 32];
        xl[2] = x[xb0 + 64]  * inv * wn[xb0 + 64];
        xl[3] = x[xb0 + 96]  * inv * wn[xb0 + 96];
        xl[4] = x[xb0 + 128] * inv * wn[xb0 + 128];
        xl[5] = x[xb0 + 160] * inv * wn[xb0 + 160];
        xl[6] = x[xb0 + 192] * inv * wn[xb0 + 192];
        xl[7] = x[xb0 + 224] * inv * wn[xb0 + 224];
        device const uchar* blk = rows + ulong(b) * 210ul;
        s0 += q6kr_rowblk(blk, lane, xl);
        s1 += q6kr_rowblk(blk + row_bytes, lane, xl);
        s2 += q6kr_rowblk(blk + 2 * row_bytes, lane, xl);
        s3 += q6kr_rowblk(blk + 3 * row_bytes, lane, xl);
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

// Q4_0 matvec v2 with a GeGLU PROLOGUE (CORE step C, fold F3):
// the input vector is gelu_tanh(gate[i]) * up[i], computed on the
// fly from the two FFN branch buffers — the exact act_g formula,
// including the tanh-argument clamp that keeps it bit-identical in
// f32 and avoids the MSL fast-math tanh NaN. No reduction, purely
// elementwise, so the fold is arithmetically exact, not just
// gate-close. The separate act stage disappears.
#[cfg(target_os = "macos")]
const MSL_Q4V2A: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params2a { ulong base_off; uint blocks; uint out_rows; };
inline float q4v2a_dot(device const uchar* blk, float sumy, thread const float* yl, uint il) {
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
inline float geglu_at(device const float* g, device const float* u, uint i) {
    float x = g[i];
    float z = clamp(0.7978846f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    float act = 0.5f * x * (1.0f + tanh(z));
    return act * u[i];
}
kernel void matvec_q4_0_v2a(
    device const uchar* w [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Params2a& prm [[buffer(3)]],
    device const float* u [[buffer(4)]],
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
        uint base = ib * 32 + il;
        float yl[16];
        float sumy = 0.0f;
        for (uint i = 0; i < 8; i += 2) {
            float y0 = geglu_at(g, u, base + i);
            float y1 = geglu_at(g, u, base + i + 1);
            float y2 = geglu_at(g, u, base + i + 16);
            float y3 = geglu_at(g, u, base + i + 17);
            sumy += y0 + y1;
            yl[i]     = y0;
            yl[i + 1] = y1 * 0.00390625f;
            sumy += y2 + y3;
            yl[i + 8] = y2 * 0.0625f;
            yl[i + 9] = y3 * 0.000244140625f;
        }
        device const uchar* blk = rows + ulong(ib) * 18ul;
        s0 += q4v2a_dot(blk, sumy, yl, il);
        s1 += q4v2a_dot(blk + row_bytes, sumy, yl, il);
        s2 += q4v2a_dot(blk + 2 * row_bytes, sumy, yl, il);
        s3 += q4v2a_dot(blk + 3 * row_bytes, sumy, yl, il);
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

// Attention with the whole prep chain FOLDED in (CORE step D,
// fold F2): QK norms, NEOX RoPE (incl. the partial-RoPE freq
// table), the weightless V norm, the V=K alias for global layers,
// and the KV append — all computed inside the attention kernel
// from the raw q/k/v projections. Each threadgroup (one per Q
// head, 256 threads, mirroring attn_g's structure exactly) preps
// its own Q row and, redundantly with its KV-group siblings, its
// KV head's current K/V rows into threadgroup arrays. The current
// position is scored from those LOCAL rows, never from the cache:
// the cache append (written only by the first Q-head threadgroup
// of each KV group) is therefore race-free by construction, and
// dispatch-boundary hazard tracking makes it visible to every
// later dispatch. Older positions read the cache exactly as
// attn_g does, and the softmax/output math is attn_g verbatim
// (same scores array, same reduction pattern), so the only
// numerical deltas vs the staged chain are the norm reduction
// orders — gate-arbitrated as before.
#[cfg(target_os = "macos")]
const MSL_ATTN_PREP: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct AttnPrepP {
    uint pos; uint npos; uint hd; uint group; uint kvh; uint qkv_dim;
    uint win; float scale; uint v_from_k; float eps; uint v_norm;
};
// one simd+threadgroup reduction of a per-thread partial into
// bc[0], using red[] scratch; all 256 threads participate.
inline void tg_reduce_sum(threadgroup float* red, threadgroup float* bc, float v, uint tid) {
    float g = simd_sum(v);
    if (tid % 32 == 0) red[tid / 32] = g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline void prep_row(
    device const float* src, device const float* wgt, bool weighted,
    threadgroup float* dst, device const float* fr, float eps,
    uint hd, uint pos, uint tid, uint nt,
    threadgroup float* red, threadgroup float* bc)
{
    float ss = 0.0f;
    for (uint d = tid; d < hd; d += nt) { float v = src[d]; ss += v * v; }
    tg_reduce_sum(red, bc, ss, tid);
    float inv = 1.0f / sqrt(bc[0] / float(hd) + eps);
    for (uint d = tid; d < hd; d += nt) dst[d] = weighted ? src[d] * inv * wgt[d] : src[d] * inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fr != nullptr) {
        uint hf = hd / 2;
        for (uint i = tid; i < hf; i += nt) {
            float ang = float(pos) * fr[i];
            float s = sin(ang), c = cos(ang);
            float a = dst[i], b = dst[i + hf];
            dst[i] = a * c - b * s;
            dst[i + hf] = a * s + b * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void attn_prep_g(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* kc [[buffer(3)]],
    device float* vc [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const float* fr [[buffer(6)]],
    device const float* nq [[buffer(7)]],
    device const float* nk [[buffer(8)]],
    constant AttnPrepP& prm [[buffer(9)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float qp[512];
    threadgroup float kp[512];
    threadgroup float vp[512];
    threadgroup float scores[2048];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint kv = head / prm.group;
    // Q row: norm (weighted) + RoPE.
    prep_row(q + head * prm.hd, nq, true, qp, fr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    // K row: norm (weighted) + RoPE.
    prep_row(k + kv * prm.hd, nk, true, kp, fr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    // V row: weightless norm of v — or of the RAW k projection
    // when the layer aliases V=K (pre-norm, pre-RoPE values).
    if (prm.v_from_k != 0) {
        prep_row(k + kv * prm.hd, nullptr, false, vp, nullptr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    } else if (prm.v_norm == 0) {
        // ROUND6 (copy-only): raw V, no norm (qwen3/qwen3moe).
        for (uint d = tid; d < prm.hd; d += nt) vp[d] = v[kv * prm.hd + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        prep_row(v + kv * prm.hd, nullptr, false, vp, nullptr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    }
    // KV append: first Q-head threadgroup of the group only.
    if (head == kv * prm.group) {
        for (uint d = tid; d < prm.hd; d += nt) {
            kc[ulong(prm.pos) * prm.qkv_dim + kv * prm.hd + d] = kp[d];
            vc[ulong(prm.pos) * prm.qkv_dim + kv * prm.hd + d] = vp[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scores: attn_g verbatim, except the current position reads
    // the local prepped rows instead of the cache.
    for (uint p = tid; p < prm.npos; p += nt) {
        if (prm.win != 0 && p + prm.win <= prm.pos) { scores[p] = -1e30f; continue; }
        float s = 0.0f;
        if (p == prm.pos) {
            for (uint d = 0; d < prm.hd; d++) s += qp[d] * kp[d];
        } else {
            device const float* ks = kc + ulong(p) * prm.qkv_dim + kv * prm.hd;
            for (uint d = 0; d < prm.hd; d++) s += qp[d] * ks[d];
        }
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
    tg_reduce_sum(red, bc, sm, tid);
    float sum = bc[0];
    device float* os = out + head * prm.hd;
    for (uint d = tid; d < prm.hd; d += nt) {
        float acc = 0.0f;
        for (uint p = 0; p < prm.npos; p++) {
            if (p == prm.pos) acc += scores[p] * vp[d];
            else acc += scores[p] * vc[ulong(p) * prm.qkv_dim + kv * prm.hd + d];
        }
        os[d] = acc / sum;
    }
}
"#;

// f16 KV storage (SPEED round 3, 2026-11-30): the KV arena holds
// half elements; conversion happens at the append (f32 -> half) and
// widening at every read (half -> f32 in registers). Three kernels:
// copy_f16_g (the Op::Copy append into a KV region), attn_g_f16
// (attn_g verbatim except kc/vc are half*), attn_prep_g_f16
// (attn_prep_g verbatim except kc/vc are half* — the current
// position is still scored from the local f32 prepped rows, exactly
// as in the f32 kernel; only older positions widen from storage).
// Numerics: this is a DIFFERENT regime from the f32 path by design
// (llama.cpp/LM Studio also run f16 KV); it is gated against LM
// Studio greedy + top-20 logit overlap, never token-exactness vs
// the f32 reference. See the round-3 entry in the experiment log.
#[cfg(target_os = "macos")]
const MSL_KVF16: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct CopyF16P { uint n; uint doff; };
kernel void copy_f16_g(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CopyF16P& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) dst[prm.doff + tid] = half(src[tid]);
}
struct AttnF16P {
    uint hd; uint qkv_dim; uint group; uint npos; uint pos; uint win; float scale;
};
kernel void attn_g_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnF16P& prm [[buffer(4)]],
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
        device const half* ks = kc + ulong(p) * prm.qkv_dim + kvh_i * prm.hd;
        float s = 0.0f;
        for (uint d = 0; d < prm.hd; d++) s += qs[d] * float(ks[d]);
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
        for (uint p = 0; p < prm.npos; p++) acc += scores[p] * float(vc[ulong(p) * prm.qkv_dim + kvh_i * prm.hd + d]);
        os[d] = acc / sum;
    }
}
struct AttnPrepF16P {
    uint pos; uint npos; uint hd; uint group; uint kvh; uint qkv_dim;
    uint win; float scale; uint v_from_k; float eps; uint v_norm;
};
inline void tg_reduce_sum16(threadgroup float* red, threadgroup float* bc, float v, uint tid) {
    float g = simd_sum(v);
    if (tid % 32 == 0) red[tid / 32] = g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline void prep_row16(
    device const float* src, device const float* wgt, bool weighted,
    threadgroup float* dst, device const float* fr, float eps,
    uint hd, uint pos, uint tid, uint nt,
    threadgroup float* red, threadgroup float* bc)
{
    float ss = 0.0f;
    for (uint d = tid; d < hd; d += nt) { float v = src[d]; ss += v * v; }
    tg_reduce_sum16(red, bc, ss, tid);
    float inv = 1.0f / sqrt(bc[0] / float(hd) + eps);
    for (uint d = tid; d < hd; d += nt) dst[d] = weighted ? src[d] * inv * wgt[d] : src[d] * inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fr != nullptr) {
        uint hf = hd / 2;
        for (uint i = tid; i < hf; i += nt) {
            float ang = float(pos) * fr[i];
            float s = sin(ang), c = cos(ang);
            float a = dst[i], b = dst[i + hf];
            dst[i] = a * c - b * s;
            dst[i + hf] = a * s + b * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void attn_prep_g_f16(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device half* kc [[buffer(3)]],
    device half* vc [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const float* fr [[buffer(6)]],
    device const float* nq [[buffer(7)]],
    device const float* nk [[buffer(8)]],
    constant AttnPrepF16P& prm [[buffer(9)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float qp[512];
    threadgroup float kp[512];
    threadgroup float vp[512];
    threadgroup float scores[2048];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint kv = head / prm.group;
    prep_row16(q + head * prm.hd, nq, true, qp, fr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    prep_row16(k + kv * prm.hd, nk, true, kp, fr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    if (prm.v_from_k != 0) {
        prep_row16(k + kv * prm.hd, nullptr, false, vp, nullptr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    } else if (prm.v_norm == 0) {
        // ROUND6 (copy-only): raw V, no norm (qwen3/qwen3moe).
        for (uint d = tid; d < prm.hd; d += nt) vp[d] = v[kv * prm.hd + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        prep_row16(v + kv * prm.hd, nullptr, false, vp, nullptr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc);
    }
    if (head == kv * prm.group) {
        for (uint d = tid; d < prm.hd; d += nt) {
            kc[ulong(prm.pos) * prm.qkv_dim + kv * prm.hd + d] = half(kp[d]);
            vc[ulong(prm.pos) * prm.qkv_dim + kv * prm.hd + d] = half(vp[d]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < prm.npos; p += nt) {
        if (prm.win != 0 && p + prm.win <= prm.pos) { scores[p] = -1e30f; continue; }
        float s = 0.0f;
        if (p == prm.pos) {
            for (uint d = 0; d < prm.hd; d++) s += qp[d] * kp[d];
        } else {
            device const half* ks = kc + ulong(p) * prm.qkv_dim + kv * prm.hd;
            for (uint d = 0; d < prm.hd; d++) s += qp[d] * float(ks[d]);
        }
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
    tg_reduce_sum16(red, bc, sm, tid);
    float sum = bc[0];
    device float* os = out + head * prm.hd;
    for (uint d = tid; d < prm.hd; d += nt) {
        float acc = 0.0f;
        for (uint p = 0; p < prm.npos; p++) {
            if (p == prm.pos) acc += scores[p] * vp[d];
            else acc += scores[p] * float(vc[ulong(p) * prm.qkv_dim + kv * prm.hd + d]);
        }
        os[d] = acc / sum;
    }
}
struct PrepF16P { uint hd; uint heads; uint kvh; uint qkv_dim; uint pos; uint swa; float eps; };
kernel void prep_g_f16(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device float* bv [[buffer(2)]],
    device half* kc [[buffer(3)]],
    device half* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant PrepF16P& prm [[buffer(8)]],
    uint grp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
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
        device half* kslot = kc + ulong(prm.pos) * prm.qkv_dim + ulong(r) * prm.hd;
        for (uint i = tid; i < prm.hd; i += nt) kslot[i] = half(krow[i]);
        float ss2 = 0.0f;
        for (uint i = tid; i < prm.hd; i += nt) ss2 += vrow[i] * vrow[i];
        float sg2 = simd_sum(ss2);
        if (tid % 32 == 0) red[tid / 32] = sg2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = bc[0];
        device half* vslot = vc + ulong(prm.pos) * prm.qkv_dim + ulong(r) * prm.hd;
        for (uint i = tid; i < prm.hd; i += nt) vslot[i] = half(vrow[i] * inv2);
    }
}
kernel void attn_g_v2_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnF16P& prm [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nt [[threads_per_threadgroup]])
{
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
        device const half4* ks4 = (device const half4*)(kc + ulong(p) * prm.qkv_dim + kvh_off);
        threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
        float s = 0.0f;
        for (uint i = lane; i < hd4; i += 32u) {
            s += dot(qs4[i], float4(ks4[i]));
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
        device const half* vp = vc + kvh_off + d;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint p = 0u;
        for (; p + 3u < prm.npos; p += 4u) {
            a0 += scores[p]      * float(vp[ulong(p) * qstride]);
            a1 += scores[p + 1u] * float(vp[ulong(p + 1u) * qstride]);
            a2 += scores[p + 2u] * float(vp[ulong(p + 2u) * qstride]);
            a3 += scores[p + 3u] * float(vp[ulong(p + 3u) * qstride]);
        }
        float acc = (a0 + a1) + (a2 + a3);
        for (; p < prm.npos; p++) acc += scores[p] * float(vp[ulong(p) * qstride]);
        os[d] = acc * inv_sum;
    }
}
"#;

// MLX affine 4-bit matvec (Qwen3.5-122B core work, 2026-11-29):
// the Q4_0 v2 simdgroup structure ported to the MLX layout. A row
// is inn/8 u32 words; element j = nibble (j % 8) of word j / 8.
// Groups of 64 share one BF16 (scale, bias) pair, read via the
// ushort<<16 bit trick (BF16 is NOT f16). Per group:
// dot = scale * sum(q_j * x_j) + bias * sum(x_j), the bias sum
// accumulated over the thread's half-group while loading x.
#[cfg(target_os = "macos")]
const MSL_MLXQ4: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct MlxP { ulong w_off; ulong s_off; ulong b_off; uint groups; uint out_rows; };
inline float bf16_at(device const uchar* p, ulong i) {
    uint v = uint(*(device const ushort*)(p + 2 * i));
    return as_type<float>(v << 16);
}
kernel void matvec_mlx_q4(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MlxP& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane / 2;          // 0..15: group stride index
    const uint il = (lane % 2) * 32;   // half-group value offset
    const ulong row_words = ulong(prm.groups) * 8ul;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.groups; ib += 16) {
        uint base = ib * 64 + il;
        float yl[32];
        float sumy = 0.0f;
        for (uint e = 0; e < 32; e++) { yl[e] = x[base + e]; sumy += yl[e]; }
        device const uint* wp = (device const uint*)(w + prm.w_off) + ulong(ib) * 8ul + il / 8;
        float qacc[4];
        for (uint r = 0; r < 4; r++) {
            if (first_row + r >= prm.out_rows) { qacc[r] = 0.0f; continue; }
            device const uint* wr = wp + ulong(first_row + r) * row_words;
            float a = 0.0f;
            for (uint wd = 0; wd < 4; wd++) {
                uint word = wr[wd];
                a += float(word & 0xFu) * yl[wd * 8 + 0]
                   + float((word >> 4) & 0xFu) * yl[wd * 8 + 1]
                   + float((word >> 8) & 0xFu) * yl[wd * 8 + 2]
                   + float((word >> 12) & 0xFu) * yl[wd * 8 + 3]
                   + float((word >> 16) & 0xFu) * yl[wd * 8 + 4]
                   + float((word >> 20) & 0xFu) * yl[wd * 8 + 5]
                   + float((word >> 24) & 0xFu) * yl[wd * 8 + 6]
                   + float((word >> 28) & 0xFu) * yl[wd * 8 + 7];
            }
            float sc = bf16_at(w + prm.s_off, ulong(first_row + r) * prm.groups + ib);
            float bi = bf16_at(w + prm.b_off, ulong(first_row + r) * prm.groups + ib);
            qacc[r] = sc * a + bi * sumy;
        }
        s0 += qacc[0]; s1 += qacc[1]; s2 += qacc[2]; s3 += qacc[3];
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

// MLX affine 2-bit matvec (Ternary-Bonsai-27B core work,
// 2026-11-30): the matvec_mlx_q4 structure at 2 bits / group 128.
// A row is inn/16 u32 words; element j = 2-bit field (j % 16) of
// word j / 16. Groups of 128 share one F16 (scale, bias) pair —
// this checkpoint ships its scales/biases as F16, NOT BF16 (the
// safetensors header is the authority). Per group:
// dot = scale * sum(q_j * x_j) + bias * sum(x_j); each lane pair
// covers one full group (two 64-element halves).
#[cfg(target_os = "macos")]
const MSL_MLXQ2: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct MlxP2 { ulong w_off; ulong s_off; ulong b_off; uint groups; uint out_rows; };
inline float f16_at(device const uchar* p, ulong i) {
    ushort bits = *(device const ushort*)(p + 2 * i);
    return float(as_type<half>(bits));
}
kernel void matvec_mlx_q2(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MlxP2& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane / 2;          // 0..15: group stride index
    const uint il = (lane % 2) * 64;   // half-group value offset (64 of 128)
    const ulong row_words = ulong(prm.groups) * 8ul;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.groups; ib += 16) {
        uint base = ib * 128 + il;
        float yl[64];
        float sumy = 0.0f;
        for (uint e = 0; e < 64; e++) { yl[e] = x[base + e]; sumy += yl[e]; }
        device const uint* wp = (device const uint*)(w + prm.w_off) + ulong(ib) * 8ul + il / 16;
        float qacc[4];
        for (uint r = 0; r < 4; r++) {
            if (first_row + r >= prm.out_rows) { qacc[r] = 0.0f; continue; }
            device const uint* wr = wp + ulong(first_row + r) * row_words;
            float a = 0.0f;
            for (uint wd = 0; wd < 4; wd++) {
                uint word = wr[wd];
                a += float(word & 3u) * yl[wd * 16 + 0]
                   + float((word >> 2) & 3u) * yl[wd * 16 + 1]
                   + float((word >> 4) & 3u) * yl[wd * 16 + 2]
                   + float((word >> 6) & 3u) * yl[wd * 16 + 3]
                   + float((word >> 8) & 3u) * yl[wd * 16 + 4]
                   + float((word >> 10) & 3u) * yl[wd * 16 + 5]
                   + float((word >> 12) & 3u) * yl[wd * 16 + 6]
                   + float((word >> 14) & 3u) * yl[wd * 16 + 7]
                   + float((word >> 16) & 3u) * yl[wd * 16 + 8]
                   + float((word >> 18) & 3u) * yl[wd * 16 + 9]
                   + float((word >> 20) & 3u) * yl[wd * 16 + 10]
                   + float((word >> 22) & 3u) * yl[wd * 16 + 11]
                   + float((word >> 24) & 3u) * yl[wd * 16 + 12]
                   + float((word >> 26) & 3u) * yl[wd * 16 + 13]
                   + float((word >> 28) & 3u) * yl[wd * 16 + 14]
                   + float((word >> 30) & 3u) * yl[wd * 16 + 15];
            }
            float sc = f16_at(w + prm.s_off, ulong(first_row + r) * prm.groups + ib);
            float bi = f16_at(w + prm.b_off, ulong(first_row + r) * prm.groups + ib);
            qacc[r] = sc * a + bi * sumy;
        }
        s0 += qacc[0]; s1 += qacc[1]; s2 += qacc[2]; s3 += qacc[3];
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

// MLX affine 2-bit matvec v2 (Bonsai kernel round, 2026-11-30):
// the simdgroup-cooperative restructure of matvec_mlx_q2, in the
// spirit of matvec_q4_0_v2 — same RAW layout, no repacking. The
// v1 kernel hands each lane a HALF group (64 elements, yl[64] in
// registers — the register pressure caps occupancy) and walks a
// single 64-deep FMA chain per row. v2 hands each lane a QUARTER
// group (32 elements, yl[32]): lane>>2 strides groups by 8,
// lane&3 picks the quarter. Weight loads are one uint2 per row
// per group (the quarter group's 8 packed bytes), and each word's
// 16 FMAs accumulate into its own accumulator (two independent
// chains per row, four rows interleaved). Same grid geometry as
// v1: threadgroup = 2 simdgroups x 4 rows. Selected by
// BONSAI_Q2_V2 (see Runtime); v1 remains the fallback.
#[cfg(target_os = "macos")]
const MSL_MLXQ2V2: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct MlxP2v2 { ulong w_off; ulong s_off; ulong b_off; uint groups; uint out_rows; };
inline float f16_at_v2(device const uchar* p, ulong i) {
    ushort bits = *(device const ushort*)(p + 2 * i);
    return float(as_type<half>(bits));
}
inline float q2v2_row(device const uint* wp, ulong row_words, uint row,
                      uint groups, uint ib, device const uchar* w,
                      ulong s_off, ulong b_off,
                      thread const float* yl, float sumy) {
    device const uint* wr = wp + ulong(row) * row_words;
    uint2 ww = *(device const uint2*)wr;
    uint word = ww.x;
    float a0 = float(word & 3u) * yl[0]
             + float((word >> 2) & 3u) * yl[1]
             + float((word >> 4) & 3u) * yl[2]
             + float((word >> 6) & 3u) * yl[3]
             + float((word >> 8) & 3u) * yl[4]
             + float((word >> 10) & 3u) * yl[5]
             + float((word >> 12) & 3u) * yl[6]
             + float((word >> 14) & 3u) * yl[7]
             + float((word >> 16) & 3u) * yl[8]
             + float((word >> 18) & 3u) * yl[9]
             + float((word >> 20) & 3u) * yl[10]
             + float((word >> 22) & 3u) * yl[11]
             + float((word >> 24) & 3u) * yl[12]
             + float((word >> 26) & 3u) * yl[13]
             + float((word >> 28) & 3u) * yl[14]
             + float((word >> 30) & 3u) * yl[15];
    word = ww.y;
    float a1 = float(word & 3u) * yl[16]
             + float((word >> 2) & 3u) * yl[17]
             + float((word >> 4) & 3u) * yl[18]
             + float((word >> 6) & 3u) * yl[19]
             + float((word >> 8) & 3u) * yl[20]
             + float((word >> 10) & 3u) * yl[21]
             + float((word >> 12) & 3u) * yl[22]
             + float((word >> 14) & 3u) * yl[23]
             + float((word >> 16) & 3u) * yl[24]
             + float((word >> 18) & 3u) * yl[25]
             + float((word >> 20) & 3u) * yl[26]
             + float((word >> 22) & 3u) * yl[27]
             + float((word >> 24) & 3u) * yl[28]
             + float((word >> 26) & 3u) * yl[29]
             + float((word >> 28) & 3u) * yl[30]
             + float((word >> 30) & 3u) * yl[31];
    float sc = f16_at_v2(w + s_off, ulong(row) * groups + ib);
    float bi = f16_at_v2(w + b_off, ulong(row) * groups + ib);
    return sc * (a0 + a1) + bi * sumy;
}
kernel void matvec_mlx_q2_v2(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MlxP2v2& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane >> 2;            // 0..7: group stride index
    const uint iq = (lane & 3u) * 32u;    // quarter-group element offset
    const ulong row_words = ulong(prm.groups) * 8ul;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.groups; ib += 8) {
        const uint base = ib * 128 + iq;
        float yl[32];
        float sumy = 0.0f;
        for (uint e = 0; e < 32; e++) { yl[e] = x[base + e]; sumy += yl[e]; }
        device const uint* wp = (device const uint*)(w + prm.w_off) + ulong(ib) * 8ul + iq / 16;
        if (first_row     < prm.out_rows) s0 += q2v2_row(wp, row_words, first_row,     prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        if (first_row + 1 < prm.out_rows) s1 += q2v2_row(wp, row_words, first_row + 1, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        if (first_row + 2 < prm.out_rows) s2 += q2v2_row(wp, row_words, first_row + 2, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        if (first_row + 3 < prm.out_rows) s3 += q2v2_row(wp, row_words, first_row + 3, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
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

// MLX affine 2-bit matvec v3 (Bonsai kernel round,
// 2026-11-30): v2's quarter-group mapping plus the remaining
// piece of the matvec_q4_0_v2 pattern — MASK extraction with
// PRESCALED activations. v1/v2 pay shift+and+convert+FMA per
// element (4 ops); here the 2-bit field of element p inside
// its ushort sits at bit 2p, so float(u & (3<<2p)) * (x / 4^p)
// == q * x exactly (4^p is a power of two, the prescale is
// lossless), and the shift disappears: and+convert+FMA per
// element (3 ops). The raw activation sum for the bias term
// is accumulated before prescaling. Same RAW layout, same
// grid geometry as v1/v2. Selected by BONSAI_Q2_V3.
#[cfg(target_os = "macos")]
const MSL_MLXQ2V3: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct MlxP2v3 { ulong w_off; ulong s_off; ulong b_off; uint groups; uint out_rows; };
inline float f16_at_v3(device const uchar* p, ulong i) {
    ushort bits = *(device const ushort*)(p + 2 * i);
    return float(as_type<half>(bits));
}
inline float q2v3_row(device const uint* wp, ulong row_words, uint row,
                      uint groups, uint ib, device const uchar* w,
                      ulong s_off, ulong b_off,
                      thread const float* yl, float sumy) {
    device const uint* wr = wp + ulong(row) * row_words;
    uint2 ww = *(device const uint2*)wr;
    ushort4 us = as_type<ushort4>(ww);
    uint u0 = us.x, u1 = us.y, u2 = us.z, u3 = us.w;
    float a0 = float(u0 & 0x0003u) * yl[0]
             + float(u0 & 0x000Cu) * yl[1]
             + float(u0 & 0x0030u) * yl[2]
             + float(u0 & 0x00C0u) * yl[3]
             + float(u0 & 0x0300u) * yl[4]
             + float(u0 & 0x0C00u) * yl[5]
             + float(u0 & 0x3000u) * yl[6]
             + float(u0 & 0xC000u) * yl[7];
    float a1 = float(u1 & 0x0003u) * yl[8]
             + float(u1 & 0x000Cu) * yl[9]
             + float(u1 & 0x0030u) * yl[10]
             + float(u1 & 0x00C0u) * yl[11]
             + float(u1 & 0x0300u) * yl[12]
             + float(u1 & 0x0C00u) * yl[13]
             + float(u1 & 0x3000u) * yl[14]
             + float(u1 & 0xC000u) * yl[15];
    float a2 = float(u2 & 0x0003u) * yl[16]
             + float(u2 & 0x000Cu) * yl[17]
             + float(u2 & 0x0030u) * yl[18]
             + float(u2 & 0x00C0u) * yl[19]
             + float(u2 & 0x0300u) * yl[20]
             + float(u2 & 0x0C00u) * yl[21]
             + float(u2 & 0x3000u) * yl[22]
             + float(u2 & 0xC000u) * yl[23];
    float a3 = float(u3 & 0x0003u) * yl[24]
             + float(u3 & 0x000Cu) * yl[25]
             + float(u3 & 0x0030u) * yl[26]
             + float(u3 & 0x00C0u) * yl[27]
             + float(u3 & 0x0300u) * yl[28]
             + float(u3 & 0x0C00u) * yl[29]
             + float(u3 & 0x3000u) * yl[30]
             + float(u3 & 0xC000u) * yl[31];
    float sc = f16_at_v3(w + s_off, ulong(row) * groups + ib);
    float bi = f16_at_v3(w + b_off, ulong(row) * groups + ib);
    return sc * ((a0 + a1) + (a2 + a3)) + bi * sumy;
}
kernel void matvec_mlx_q2_v3(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MlxP2v3& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane >> 2;            // 0..7: group stride index
    const uint iq = (lane & 3u) * 32u;    // quarter-group element offset
    const ulong row_words = ulong(prm.groups) * 8ul;
    const float inv4[8] = { 1.0f, 0.25f, 0.0625f, 0.015625f,
                            0.00390625f, 0.0009765625f,
                            0.000244140625f, 0.00006103515625f };
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < prm.groups; ib += 8) {
        const uint base = ib * 128 + iq;
        float yl[32];
        float sumy = 0.0f;
        for (uint e = 0; e < 32; e++) {
            float xv = x[base + e];
            sumy += xv;
            yl[e] = xv * inv4[e & 7u];
        }
        device const uint* wp = (device const uint*)(w + prm.w_off) + ulong(ib) * 8ul + iq / 16;
        if (first_row     < prm.out_rows) s0 += q2v3_row(wp, row_words, first_row,     prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        if (first_row + 1 < prm.out_rows) s1 += q2v3_row(wp, row_words, first_row + 1, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        if (first_row + 2 < prm.out_rows) s2 += q2v3_row(wp, row_words, first_row + 2, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        if (first_row + 3 < prm.out_rows) s3 += q2v3_row(wp, row_words, first_row + 3, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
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

// MLX affine 2-bit matvec, BATCHED over k positions (spec-decode
// Stage 3, 2026-11-30): matvec_mlx_q2_v3's quarter-group mapping
// and mask+prescale extraction, with the per-(row, group) weight
// tile (one uint2 + scale + bias per row) applied to all k input
// vectors before moving on — DRAM weight traffic is paid once
// per tile, activations are re-read per position from cache.
// x holds k vectors of `inn` floats; y receives k vectors of
// `out_rows` floats. Accumulators are a flat [4 rows x 8] array;
// k <= 8 by construction (the driver builds k = 4 or 5).
#[cfg(target_os = "macos")]
const MSL_MLXQ2B: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct MlxP2b { ulong w_off; ulong s_off; ulong b_off; uint groups; uint out_rows; uint inn; uint k; };
inline float f16_at_b(device const uchar* p, ulong i) {
    ushort bits = *(device const ushort*)(p + 2 * i);
    return float(as_type<half>(bits));
}
inline float q2b_row(device const uint* wp, ulong row_words, uint row,
                     uint groups, uint ib, device const uchar* w,
                     ulong s_off, ulong b_off,
                     thread const float* yl, float sumy) {
    device const uint* wr = wp + ulong(row) * row_words;
    uint2 ww = *(device const uint2*)wr;
    ushort4 us = as_type<ushort4>(ww);
    uint u0 = us.x, u1 = us.y, u2 = us.z, u3 = us.w;
    float a0 = float(u0 & 0x0003u) * yl[0]
             + float(u0 & 0x000Cu) * yl[1]
             + float(u0 & 0x0030u) * yl[2]
             + float(u0 & 0x00C0u) * yl[3]
             + float(u0 & 0x0300u) * yl[4]
             + float(u0 & 0x0C00u) * yl[5]
             + float(u0 & 0x3000u) * yl[6]
             + float(u0 & 0xC000u) * yl[7];
    float a1 = float(u1 & 0x0003u) * yl[8]
             + float(u1 & 0x000Cu) * yl[9]
             + float(u1 & 0x0030u) * yl[10]
             + float(u1 & 0x00C0u) * yl[11]
             + float(u1 & 0x0300u) * yl[12]
             + float(u1 & 0x0C00u) * yl[13]
             + float(u1 & 0x3000u) * yl[14]
             + float(u1 & 0xC000u) * yl[15];
    float a2 = float(u2 & 0x0003u) * yl[16]
             + float(u2 & 0x000Cu) * yl[17]
             + float(u2 & 0x0030u) * yl[18]
             + float(u2 & 0x00C0u) * yl[19]
             + float(u2 & 0x0300u) * yl[20]
             + float(u2 & 0x0C00u) * yl[21]
             + float(u2 & 0x3000u) * yl[22]
             + float(u2 & 0xC000u) * yl[23];
    float a3 = float(u3 & 0x0003u) * yl[24]
             + float(u3 & 0x000Cu) * yl[25]
             + float(u3 & 0x0030u) * yl[26]
             + float(u3 & 0x00C0u) * yl[27]
             + float(u3 & 0x0300u) * yl[28]
             + float(u3 & 0x0C00u) * yl[29]
             + float(u3 & 0x3000u) * yl[30]
             + float(u3 & 0xC000u) * yl[31];
    float sc = f16_at_b(w + s_off, ulong(row) * groups + ib);
    float bi = f16_at_b(w + b_off, ulong(row) * groups + ib);
    return sc * ((a0 + a1) + (a2 + a3)) + bi * sumy;
}
kernel void matvec_mlx_q2_b(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MlxP2b& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first_row = (tg * 2 + sg) * 4;
    const uint ix = lane >> 2;            // 0..7: group stride index
    const uint iq = (lane & 3u) * 32u;    // quarter-group element offset
    const ulong row_words = ulong(prm.groups) * 8ul;
    const float inv4[8] = { 1.0f, 0.25f, 0.0625f, 0.015625f,
                            0.00390625f, 0.0009765625f,
                            0.000244140625f, 0.00006103515625f };
    float acc[32];
    for (uint i = 0; i < 32; i++) acc[i] = 0.0f;
    for (uint ib = ix; ib < prm.groups; ib += 8) {
        const uint base = ib * 128 + iq;
        device const uint* wp = (device const uint*)(w + prm.w_off) + ulong(ib) * 8ul + iq / 16;
        for (uint p = 0; p < prm.k; p++) {
            const uint xb = p * prm.inn + base;
            float yl[32];
            float sumy = 0.0f;
            for (uint e = 0; e < 32; e++) {
                float xv = x[xb + e];
                sumy += xv;
                yl[e] = xv * inv4[e & 7u];
            }
            if (first_row     < prm.out_rows) acc[p]      += q2b_row(wp, row_words, first_row,     prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
            if (first_row + 1 < prm.out_rows) acc[8 + p]  += q2b_row(wp, row_words, first_row + 1, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
            if (first_row + 2 < prm.out_rows) acc[16 + p] += q2b_row(wp, row_words, first_row + 2, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
            if (first_row + 3 < prm.out_rows) acc[24 + p] += q2b_row(wp, row_words, first_row + 3, prm.groups, ib, w, prm.s_off, prm.b_off, yl, sumy);
        }
    }
    for (uint r = 0; r < 4; r++) {
        const uint row = first_row + r;
        for (uint p = 0; p < prm.k; p++) {
            float t = simd_sum(acc[r * 8 + p]);
            if (lane == 0 && row < prm.out_rows) y[p * prm.out_rows + row] = t;
        }
    }
}
"#;

// Batched attention (spec-decode Stage 3): attn_g's math with a
// (head, position) threadgroup grid — position j attends over
// KV rows 0..=pos0+j, reading its q row from the per-position
// q array. No window (Bonsai full-attention layers are unwindowed).
#[cfg(target_os = "macos")]
const MSL_ATTN_B: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct AttnBP { uint hd; uint qkv_dim; uint group; uint pos0; uint k; uint heads; float scale; };
kernel void attn_g_b(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnBP& prm [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    const uint head = tg / prm.k;
    const uint j = tg % prm.k;
    const uint npos = prm.pos0 + j + 1;
    threadgroup float scores[2048];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint kvh_i = head / prm.group;
    device const float* qs = q + (ulong(j) * prm.heads + head) * prm.hd;
    for (uint p = tid; p < npos; p += nt) {
        device const float* ks = kc + ulong(p) * prm.qkv_dim + kvh_i * prm.hd;
        float s = 0.0f;
        for (uint d = 0; d < prm.hd; d++) s += qs[d] * ks[d];
        scores[p] = s * prm.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -1e30f;
    for (uint p = tid; p < npos; p += nt) mx = max(mx, scores[p]);
    float mg = simd_max(mx);
    if (tid % 32 == 0) red[tid / 32] = mg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float m = -1e30f; for (uint i = 0; i < 8; i++) m = max(m, red[i]); bc[0] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = bc[0];
    float sm = 0.0f;
    for (uint p = tid; p < npos; p += nt) {
        float wgt = exp(scores[p] - mx);
        scores[p] = wgt;
        sm += wgt;
    }
    float sg = simd_sum(sm);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = bc[0];
    device float* os = out + (ulong(j) * prm.heads + head) * prm.hd;
    for (uint d = tid; d < prm.hd; d += nt) {
        float acc = 0.0f;
        for (uint p = 0; p < npos; p++) acc += scores[p] * vc[ulong(p) * prm.qkv_dim + kvh_i * prm.hd + d];
        os[d] = acc / sum;
    }
}
"#;

// Gated DeltaNet kernels (Qwen3.5-122B core work). Four dispatches
// per DeltaStep op: conv+SiLU (in place on the qkv slot, conv
// state shifted in the state buffer), normalize_qk, the
// recurrence, the gated norm. All math mirrors qwen35.rs's
// delta_block exactly (f32; reduction orders differ, the token
// gate arbitrates).
#[cfg(target_os = "macos")]
const MSL_DELTA: &str = r#"
#include <metal_stdlib>
using namespace metal;
inline float silu_f(float v) { return v / (1.0f + exp(-v)); }
inline float softplus_f(float v) { return v > 20.0f ? v : log(1.0f + exp(v)); }
struct DConvP { ulong conv_off; uint conv_dim; };  // conv state offset, in FLOATS
kernel void delta_conv_g(
    device float* qkv [[buffer(0)]],
    device float* st [[buffer(1)]],
    device const float* cw [[buffer(2)]],
    constant DConvP& prm [[buffer(3)]],
    uint j [[thread_position_in_grid]])
{
    if (j >= prm.conv_dim) return;
    device float* s0 = st + prm.conv_off + j;
    float v0 = s0[0];
    float v1 = s0[prm.conv_dim];
    float v2 = s0[2 * prm.conv_dim];
    float cur = qkv[j];
    float o = cw[j * 4] * v0 + cw[j * 4 + 1] * v1 + cw[j * 4 + 2] * v2 + cw[j * 4 + 3] * cur;
    s0[0] = v1;
    s0[prm.conv_dim] = v2;
    s0[2 * prm.conv_dim] = cur;
    qkv[j] = silu_f(o);
}
struct DNormP { uint k_heads; uint lin_dim; };
kernel void delta_norm_qk_g(
    device float* qkv [[buffer(0)]],
    constant DNormP& prm [[buffer(1)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    // tg 0..k_heads-1: q heads (region 0); tg k_heads..2*k_heads-1:
    // k heads (region k_heads * lin_dim). Threadgroup width is
    // lin_dim (128 in both models: red[4] assumes 4 simdgroups).
    bool is_q = tg < prm.k_heads;
    uint head = is_q ? tg : tg - prm.k_heads;
    ulong base = (is_q ? 0ul : ulong(prm.k_heads) * prm.lin_dim) + ulong(head) * prm.lin_dim;
    float ss = qkv[base + tid] * qkv[base + tid];
    ss = simd_sum(ss);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32 == 0) red[tid / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { bc[0] = red[0] + red[1] + red[2] + red[3]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(bc[0] + 1e-6f);
    float f = is_q ? inv / sqrt(float(prm.lin_dim)) : inv;  // q also gets 1/sqrt(lin_dim)
    qkv[base + tid] *= f;
}
struct DStepP { ulong state_off; uint k_base; uint v_base; uint ratio; uint lin_dim; };  // state_off in FLOATS
kernel void delta_step_g(
    device const float* qkv [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* st [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant DStepP& prm [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint hv = tg / prm.lin_dim;
    uint dv = tg % prm.lin_dim;
    uint kh = hv / prm.ratio;
    float g = exp(-exp(a_log[hv]) * softplus_f(a[hv] + dt_bias[hv]));
    float beta = 1.0f / (1.0f + exp(-b[hv]));
    ulong sidx = prm.state_off + ulong(hv) * prm.lin_dim * prm.lin_dim + ulong(dv) * prm.lin_dim + tid;
    float s = st[sidx] * g;
    float kk = qkv[prm.k_base + kh * prm.lin_dim + tid];
    float part = s * kk;
    part = simd_sum(part);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32 == 0) red[tid / 32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { bc[0] = red[0] + red[1] + red[2] + red[3]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta = (qkv[prm.v_base + hv * prm.lin_dim + dv] - bc[0]) * beta;
    s += kk * delta;
    st[sidx] = s;
    float po = s * qkv[kh * prm.lin_dim + tid];
    po = simd_sum(po);
    if (tid % 32 == 0) red[tid / 32] = po;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        bc[0] = red[0] + red[1] + red[2] + red[3];
        y[hv * prm.lin_dim + dv] = bc[0];
    }
}
struct DGnormP { uint lin_dim; };
kernel void delta_gnorm_g(
    device float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* nw [[buffer(2)]],
    constant DGnormP& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    ulong base = ulong(tg) * prm.lin_dim;
    float v = y[base + tid];
    float ss = simd_sum(v * v);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32 == 0) red[tid / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { bc[0] = red[0] + red[1] + red[2] + red[3]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(bc[0] / float(prm.lin_dim) + 1e-6f);
    y[base + tid] = v * inv * nw[tid] * silu_f(z[base + tid]);
}
"#;

// ---------------------------------------------------------------------
// Q4-D stage 6: parameterized graph epilogues for stream-residual /
// recurrent / sparse-attention archs (the device lowerings of the
// general Keel programs: HcMix/HcCombine, PleInject, DeltaNet with
// parameter pairing/gate/eps/conv-width, indexer norm+rope, gated
// head prep with parameterized rope width, gather attention).
// Conventions mirror MSL_DELTA / MSL_SMALL2: operands are the act
// arena bound per-operand at byte offsets, weights are the weight
// arena, recurrent state is the state buffer, params via set_bytes.
// ---------------------------------------------------------------------
#[cfg(target_os = "macos")]
const MSL_Q4X: &str = r#"
#include <metal_stdlib>
using namespace metal;
inline float q4x_silu(float v) { return v / (1.0f + exp(-v)); }
inline float q4x_sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }
inline float q4x_softplus(float v) { return v > 20.0f ? v : log(1.0f + exp(-fabs(v))) + max(v, 0.0f); }

struct Q4xHcLoP { uint lr; uint streams; float inv; uint has_inj; };
kernel void q4x_hc_lo(device const float* li [[buffer(0)]],
                      device float* lo [[buffer(1)]],
                      device float* inj [[buffer(2)]],
                      constant Q4xHcLoP& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]])
{
    if (i < p.lr) {
        float v = li[i] * p.inv;
        lo[i] = q4x_silu(v);
    } else if (p.has_inj != 0u && i < p.lr + p.streams) {
        inj[i - p.lr] = li[i] * p.inv;
    }
}

struct Q4xHcMeanP { uint hidden; uint streams; float inv; };
kernel void q4x_hc_mean(device const float* xn [[buffer(0)]],
                        device const float* gate [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant Q4xHcMeanP& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden) return;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; s++) {
        acc += xn[s * p.hidden + i] * q4x_sigmoid(gate[s * p.hidden + i]);
    }
    out[i] = acc * p.inv;
}

struct Q4xHcCombP { uint hidden; uint streams; };
kernel void q4x_hc_combine(device float* res [[buffer(0)]],
                           device const float* out [[buffer(1)]],
                           device const float* inj [[buffer(2)]],
                           constant Q4xHcCombP& p [[buffer(3)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden * p.streams) return;
    uint s = i / p.hidden;
    res[i] += out[i - s * p.hidden] * 2.0f * q4x_sigmoid(inj[s]);
}

kernel void q4x_stream_embed(device const float* emb [[buffer(0)]],
                             device float* res [[buffer(1)]],
                             constant Q4xHcCombP& p [[buffer(2)]],
                             uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden * p.streams) return;
    res[i] = emb[i % p.hidden];
}

struct Q4xPleGateP { uint hidden; };
kernel void q4x_ple_gate(device const float* key [[buffer(0)]],
                         device const float* query [[buffer(1)]],
                         device const float* value [[buffer(2)]],
                         device float* gated [[buffer(3)]],
                         constant Q4xPleGateP& p [[buffer(4)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]])
{
    device const float* k = key + tg * p.hidden;
    device const float* q = query + tg * p.hidden;
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) ss += k[i] * q[i];
    ss = simd_sum(ss);
    threadgroup float red[8];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint i = 0; i < 8u; i++) t += red[i];
        float sc = t / sqrt(float(p.hidden));
        bc[0] = q4x_sigmoid(sign(sc) * sqrt(max(fabs(sc), 1e-6f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = bc[0];
    for (uint i = tid; i < p.hidden; i += 256u) gated[tg * p.hidden + i] = value[i] * g;
}

struct Q4xPleConvP { uint ch; uint kern; uint dil; uint hist; };
kernel void q4x_ple_conv(device const float* normed [[buffer(0)]],
                         device const float* gated [[buffer(1)]],
                         device float* res [[buffer(2)]],
                         device float* st [[buffer(3)]],
                         device const float* cw [[buffer(4)]],
                         constant Q4xPleConvP& p [[buffer(5)]],
                         uint c [[thread_position_in_grid]])
{
    if (c >= p.ch) return;
    device float* s0 = st + c;
    float acc = 0.0f;
    for (uint k = 0; k < p.kern; k++) {
        uint lag = (p.kern - 1u - k) * p.dil;
        float srcv = (lag == 0u) ? normed[c] : s0[(p.hist - lag) * p.ch];
        acc += cw[c * p.kern + k] * srcv;
    }
    res[c] += gated[c] + q4x_silu(acc);
    for (uint pl = 0; pl + 1u < p.hist; pl++) s0[pl * p.ch] = s0[(pl + 1u) * p.ch];
    if (p.hist > 0u) s0[(p.hist - 1u) * p.ch] = normed[c];
}

struct Q4xDConvP { uint conv_dim; uint kern; };
kernel void q4x_delta_conv(device float* qkv [[buffer(0)]],
                           device float* st [[buffer(1)]],
                           device const float* cw [[buffer(2)]],
                           constant Q4xDConvP& p [[buffer(3)]],
                           uint j [[thread_position_in_grid]])
{
    if (j >= p.conv_dim) return;
    device float* s0 = st + j;
    float cur = qkv[j];
    float o = 0.0f;
    for (uint t = 0; t < p.kern; t++) {
        float srcv = (t + 1u < p.kern) ? s0[t * p.conv_dim] : cur;
        o += cw[j * p.kern + t] * srcv;
    }
    for (uint t = 0; t + 2u < p.kern; t++) s0[t * p.conv_dim] = s0[(t + 1u) * p.conv_dim];
    if (p.kern >= 2u) s0[(p.kern - 2u) * p.conv_dim] = cur;
    qkv[j] = q4x_silu(o);
}

struct Q4xDNormP { uint k_heads; uint lin_dim; float eps; };
kernel void q4x_delta_norm_qk(device float* qkv [[buffer(0)]],
                              constant Q4xDNormP& p [[buffer(1)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]])
{
    bool is_q = tg < p.k_heads;
    uint head = is_q ? tg : tg - p.k_heads;
    ulong base = (is_q ? 0ul : ulong(p.k_heads) * p.lin_dim) + ulong(head) * p.lin_dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.lin_dim; i += 128u) { float v = qkv[base + i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) bc[0] = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(bc[0] + p.eps);
    float f = is_q ? inv / sqrt(float(p.lin_dim)) : inv;
    for (uint i = tid; i < p.lin_dim; i += 128u) qkv[base + i] *= f;
}

struct Q4xDStepP { ulong state_off; uint k_base; uint v_base; uint nk; uint ratio; uint lin_dim; uint tiled; };
kernel void q4x_delta_step(device const float* qkv [[buffer(0)]],
                           device const float* a [[buffer(1)]],
                           device const float* b [[buffer(2)]],
                           device float* st [[buffer(3)]],
                           device const float* sa [[buffer(4)]],
                           device const float* dtb [[buffer(5)]],
                           device float* y [[buffer(6)]],
                           constant Q4xDStepP& p [[buffer(7)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]])
{
    uint hv = tg / p.lin_dim;
    uint dv = tg % p.lin_dim;
    uint kh = (p.tiled != 0u) ? (hv % p.nk) : (hv / p.ratio);
    float g = exp(q4x_softplus(a[hv] + dtb[hv]) * sa[hv]);
    float beta = q4x_sigmoid(b[hv]);
    threadgroup float red[4];
    threadgroup float bc[1];
    float part = 0.0f;
    for (uint i = tid; i < p.lin_dim; i += 128u) {
        ulong sidx = p.state_off + (ulong(hv) * p.lin_dim + dv) * p.lin_dim + i;
        part += st[sidx] * g * qkv[p.k_base + kh * p.lin_dim + i];
    }
    part = simd_sum(part);
    if (tid % 32u == 0u) red[tid / 32u] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) bc[0] = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta = (qkv[p.v_base + hv * p.lin_dim + dv] - bc[0]) * beta;
    float po = 0.0f;
    for (uint i = tid; i < p.lin_dim; i += 128u) {
        ulong sidx = p.state_off + (ulong(hv) * p.lin_dim + dv) * p.lin_dim + i;
        float s = st[sidx] * g + qkv[p.k_base + kh * p.lin_dim + i] * delta;
        st[sidx] = s;
        po += s * qkv[kh * p.lin_dim + i];
    }
    po = simd_sum(po);
    if (tid % 32u == 0u) red[tid / 32u] = po;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bc[0] = red[0] + red[1] + red[2] + red[3];
        y[hv * p.lin_dim + dv] = bc[0];
    }
}

struct Q4xDGnormP { uint lin_dim; float eps; uint sigmoid_gate; };
kernel void q4x_delta_gnorm(device float* y [[buffer(0)]],
                            device const float* z [[buffer(1)]],
                            device const float* nw [[buffer(2)]],
                            constant Q4xDGnormP& p [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]])
{
    ulong base = ulong(tg) * p.lin_dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.lin_dim; i += 128u) { float v = y[base + i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) bc[0] = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(bc[0] / float(p.lin_dim) + p.eps);
    for (uint i = tid; i < p.lin_dim; i += 128u) {
        float gv = (p.sigmoid_gate != 0u) ? q4x_sigmoid(z[base + i]) : q4x_silu(z[base + i]);
        y[base + i] *= inv * nw[i] * gv;
    }
}

struct Q4xNrP { uint n; uint rope_dim; float eps; uint pos; };
kernel void q4x_norm_rope(device float* x [[buffer(0)]],
                          device const float* w [[buffer(1)]],
                          device const float* fr [[buffer(2)]],
                          constant Q4xNrP& p [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]])
{
    device float* row = x + tg * p.n;
    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) ss += row[i] * row[i];
    ss = simd_sum(ss);
    threadgroup float red[8];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint i = 0; i < 8u; i++) t += red[i];
        bc[0] = 1.0f / sqrt(t / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    for (uint i = tid; i < p.n; i += 256u) row[i] *= inv * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_rd = p.rope_dim / 2u;
    if (tid < half_rd) {
        float ang = float(p.pos) * fr[tid];
        float sn = sin(ang), cs = cos(ang);
        float a = row[tid], bb = row[tid + half_rd];
        row[tid] = a * cs - bb * sn;
        row[tid + half_rd] = a * sn + bb * cs;
    }
}

inline void q4x_norm_rope_row(device const float* src,
                              device const float* w,
                              device const float* fr,
                              float eps, uint hd, uint rope_dim, uint pos,
                              uint tid, uint nt,
                              threadgroup float* red,
                              threadgroup float* bc,
                              threadgroup float* rowbuf)
{
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += nt) { float v = src[i]; rowbuf[i] = v; ss += v * v; }
    float sg = simd_sum(ss);
    if (tid % 32u == 0u) red[tid / 32u] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint i = 0; i < 8u; i++) t += red[i];
        bc[0] = 1.0f / sqrt(t / float(hd) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    for (uint i = tid; i < hd; i += nt) rowbuf[i] *= inv * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_rd = rope_dim / 2u;
    if (tid < half_rd) {
        float ang = float(pos) * fr[tid];
        float sn = sin(ang), cs = cos(ang);
        float a = rowbuf[tid], bb = rowbuf[tid + half_rd];
        rowbuf[tid] = a * cs - bb * sn;
        rowbuf[tid + half_rd] = a * sn + bb * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct Q4xHpP { uint pos; uint heads; uint kvh; uint hd; uint qkv_dim; float eps; uint rope_dim; };
kernel void q4x_head_prep(device const float* qp [[buffer(0)]],
                          device float* q [[buffer(1)]],
                          device float* gate [[buffer(2)]],
                          device const float* kk [[buffer(3)]],
                          device const float* vv [[buffer(4)]],
                          device float* kb [[buffer(5)]],
                          device float* vb [[buffer(6)]],
                          device const float* qw [[buffer(7)]],
                          device const float* kw [[buffer(8)]],
                          device const float* fr [[buffer(9)]],
                          constant Q4xHpP& p [[buffer(10)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float rowbuf[512];
    threadgroup float red[8];
    threadgroup float bc[1];
    if (tg < p.heads) {
        q4x_norm_rope_row(qp + tg * 2u * p.hd, qw, fr, p.eps, p.hd, p.rope_dim, p.pos, tid, 256u, red, bc, rowbuf);
        for (uint i = tid; i < p.hd; i += 256u) {
            q[tg * p.hd + i] = rowbuf[i];
            gate[tg * p.hd + i] = qp[tg * 2u * p.hd + p.hd + i];
        }
    } else {
        uint kvh = tg - p.heads;
        q4x_norm_rope_row(kk + kvh * p.hd, kw, fr, p.eps, p.hd, p.rope_dim, p.pos, tid, 256u, red, bc, rowbuf);
        ulong dst = ulong(p.pos) * p.qkv_dim + kvh * p.hd;
        for (uint i = tid; i < p.hd; i += 256u) {
            kb[dst + i] = rowbuf[i];
            vb[dst + i] = vv[kvh * p.hd + i];
        }
    }
}

struct Q4xAgP { uint n_idx; uint hd; uint kvh; uint grp; float scale; };
kernel void q4x_attn_gather(device const float* q [[buffer(0)]],
                            device const float* kb [[buffer(1)]],
                            device const float* vb [[buffer(2)]],
                            device const float* idx [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            constant Q4xAgP& p [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]])
{
    // One threadgroup per query head; online softmax over the
    // explicit position list (two reductions per position).
    // bc[0] = running max, bc[1] = running sum; red[0]/red[1]
    // carry the per-position (corr, w) pair to every thread.
    uint kvh = tg / p.grp;
    device const float* qh = q + tg * p.hd;
    threadgroup float red[8];
    threadgroup float bc[2];
    if (tid == 0u) { bc[0] = -1e30f; bc[1] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint t = 0; t < p.n_idx; t++) {
        uint posn = uint(idx[t] + 0.5f);
        ulong krow_off = (ulong(posn) * p.kvh + kvh) * p.hd;
        float part = (tid < p.hd) ? qh[tid] * kb[krow_off + tid] : 0.0f;
        part = simd_sum(part);
        if (tid % 32u == 0u) red[tid / 32u] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float d = 0.0f;
            for (uint i = 0; i < 8u; i++) d += red[i];
            d *= p.scale;
            float mn = max(bc[0], d);
            float corr = exp(bc[0] - mn);
            bc[1] = bc[1] * corr + exp(d - mn);
            bc[0] = mn;
            red[0] = corr;
            red[1] = exp(d - mn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc = acc * red[0] + red[1] * ((tid < p.hd) ? vb[krow_off + tid] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < p.hd) out[tg * p.hd + tid] = acc / bc[1];
}

// ---- Q4-D stage 7: batched (chunked-prefill) forms of the Q4X
// epilogues. Layouts are parameters of each kernel, stated per
// kernel; nothing here knows a model, only row counts and widths.

struct Q4xHcLoBP { uint lr; uint streams; float inv; uint has_inj; uint rows; };
// li rows are [rows][lr + streams]; lo rows are [rows][lr];
// inj rows are [rows][streams].
kernel void q4x_hc_lo_b(device const float* li [[buffer(0)]],
                        device float* lo [[buffer(1)]],
                        device float* inj [[buffer(2)]],
                        constant Q4xHcLoBP& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]])
{
    uint width = p.lr + p.streams;
    if (i >= width * p.rows) return;
    uint t = i / width;
    uint j = i - t * width;
    if (j < p.lr) {
        lo[t * p.lr + j] = q4x_silu(li[i] * p.inv);
    } else if (p.has_inj != 0u) {
        inj[t * p.streams + (j - p.lr)] = li[i] * p.inv;
    }
}

struct Q4xHcMeanBP { uint hidden; uint streams; float inv; uint rows; };
// xn is stream-major [streams][rows][hidden]; gate rows are
// [rows][streams * hidden]; out rows are [rows][hidden].
kernel void q4x_hc_mean_b(device const float* xn [[buffer(0)]],
                          device const float* gate [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant Q4xHcMeanBP& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden * p.rows) return;
    uint t = i / p.hidden;
    uint col = i - t * p.hidden;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; s++) {
        acc += xn[(s * p.rows + t) * p.hidden + col] * q4x_sigmoid(gate[(t * p.streams + s) * p.hidden + col]);
    }
    out[i] = acc * p.inv;
}

struct Q4xHcCombBP { uint hidden; uint streams; uint rows; };
// res is stream-major [streams][rows][hidden]; out rows are
// [rows][hidden]; inj rows are [rows][streams].
kernel void q4x_hc_combine_b(device float* res [[buffer(0)]],
                             device const float* out [[buffer(1)]],
                             device const float* inj [[buffer(2)]],
                             constant Q4xHcCombBP& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden * p.streams * p.rows) return;
    uint per = p.hidden * p.rows;
    uint s = i / per;
    uint rem = i - s * per;
    uint t = rem / p.hidden;
    uint col = rem - t * p.hidden;
    res[i] += out[t * p.hidden + col] * 2.0f * q4x_sigmoid(inj[t * p.streams + s]);
}

// emb rows are [rows][hidden]; res is stream-major
// [streams][rows][hidden].
kernel void q4x_stream_embed_b(device const float* emb [[buffer(0)]],
                               device float* res [[buffer(1)]],
                               constant Q4xHcCombBP& p [[buffer(2)]],
                               uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden * p.streams * p.rows) return;
    uint per = p.hidden * p.rows;
    uint rem = i - (i / per) * per;
    uint t = rem / p.hidden;
    uint col = rem - t * p.hidden;
    res[i] = emb[t * p.hidden + col];
}

// Block transpose over the stream dimension: x rows are
// [rows][streams * hidden], y is stream-major
// [streams][rows][hidden].
kernel void q4x_stream_transpose_pm(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Q4xHcCombBP& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint total = p.rows * p.streams * p.hidden;
    if (i >= total) return;
    uint per = p.streams * p.hidden;
    uint t = i / per;
    uint s = (i - t * per) / p.hidden;
    uint c = i - (t * p.streams + s) * p.hidden;
    y[i] = x[(s * p.rows + t) * p.hidden + c];
}
kernel void q4x_stream_transpose(device const float* x [[buffer(0)]],
                                 device float* y [[buffer(1)]],
                                 constant Q4xHcCombBP& p [[buffer(2)]],
                                 uint i [[thread_position_in_grid]])
{
    if (i >= p.hidden * p.streams * p.rows) return;
    uint per = p.hidden * p.rows;
    uint s = i / per;
    uint rem = i - s * per;
    uint t = rem / p.hidden;
    uint col = rem - t * p.hidden;
    y[i] = x[(t * p.streams + s) * p.hidden + col];
}

struct Q4xPleGateBP { uint hidden; uint rows; };
// One threadgroup per (stream, row): tg = s * rows + t. key and
// query are stream-major [streams][rows][hidden]; value rows are
// [rows][hidden]; gated is stream-major.
kernel void q4x_ple_gate_b(device const float* key [[buffer(0)]],
                           device const float* query [[buffer(1)]],
                           device const float* value [[buffer(2)]],
                           device float* gated [[buffer(3)]],
                           constant Q4xPleGateBP& p [[buffer(4)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]])
{
    uint t = tg % p.rows;
    device const float* k = key + tg * p.hidden;
    device const float* q = query + tg * p.hidden;
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) ss += k[i] * q[i];
    ss = simd_sum(ss);
    threadgroup float red[8];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; i++) tot += red[i];
        float sc = tot / sqrt(float(p.hidden));
        bc[0] = q4x_sigmoid(sign(sc) * sqrt(max(fabs(sc), 1e-6f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = bc[0];
    for (uint i = tid; i < p.hidden; i += 256u) gated[tg * p.hidden + i] = value[t * p.hidden + i] * g;
}

struct Q4xPleConvBP { uint ch; uint kern; uint dil; uint hist; uint rows; uint hidden; };
// normed/gated/res are stream-major [streams][rows][hidden] with
// ch = streams * hidden; the channel index c = s * hidden + col
// decomposes the same way in every buffer. Positions chain inside
// the kernel: taps behind the chunk read the state history, and
// the history is rolled to the chunk's last `hist` values before
// the kernel exits, exactly as `rows` single steps would leave it.
kernel void q4x_ple_conv_b(device const float* normed [[buffer(0)]],
                           device const float* gated [[buffer(1)]],
                           device float* res [[buffer(2)]],
                           device float* st [[buffer(3)]],
                           device const float* cw [[buffer(4)]],
                           constant Q4xPleConvBP& p [[buffer(5)]],
                           uint c [[thread_position_in_grid]])
{
    if (c >= p.ch) return;
    uint s = c / p.hidden;
    device float* s0 = st + c;
    for (uint t = 0; t < p.rows; t++) {
        ulong ni = (ulong)(s * p.rows + t) * p.hidden + (c - s * p.hidden);
        float acc = 0.0f;
        for (uint k = 0; k < p.kern; k++) {
            uint lag = (p.kern - 1u - k) * p.dil;
            float srcv;
            if (lag == 0u) {
                srcv = normed[ni];
            } else if (t >= lag) {
                srcv = normed[(ulong)(s * p.rows + (t - lag)) * p.hidden + (c - s * p.hidden)];
            } else {
                srcv = s0[(p.hist + t - lag) * p.ch];
            }
            acc += cw[c * p.kern + k] * srcv;
        }
        res[ni] += gated[ni] + q4x_silu(acc);
    }
    for (uint pl = 0; pl < p.hist; pl++) {
        uint back = p.hist - pl;
        float v;
        if (back <= p.rows) {
            v = normed[(ulong)(s * p.rows + (p.rows - back)) * p.hidden + (c - s * p.hidden)];
        } else {
            v = s0[(pl + p.rows) * p.ch];
        }
        s0[pl * p.ch] = v;
    }
}

struct Q4xNormRopeBP { uint n; uint rope_dim; float eps; uint pos0; uint rows; uint heads; };
// One threadgroup per (row, head): tg = t * heads + h; the rope
// position of row t is pos0 + t.
kernel void q4x_norm_rope_b(device float* x [[buffer(0)]],
                            device const float* w [[buffer(1)]],
                            device const float* fr [[buffer(2)]],
                            constant Q4xNormRopeBP& p [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]])
{
    uint t = tg / p.heads;
    device float* row = x + tg * p.n;
    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) ss += row[i] * row[i];
    ss = simd_sum(ss);
    threadgroup float red[8];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; i++) tot += red[i];
        bc[0] = 1.0f / sqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    for (uint i = tid; i < p.n; i += 256u) row[i] *= inv * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_rd = p.rope_dim / 2u;
    if (tid < half_rd) {
        float ang = float(p.pos0 + t) * fr[tid];
        float sn = sin(ang), cs = cos(ang);
        float a = row[tid], bb = row[tid + half_rd];
        row[tid] = a * cs - bb * sn;
        row[tid + half_rd] = a * sn + bb * cs;
    }
}

struct Q4xScaleRowsP { uint n; };
// Per-row scalar multiply: x[t * n + i] *= f[t].
kernel void q4x_scale_rows(device float* x [[buffer(0)]],
                           device const float* f [[buffer(1)]],
                           constant Q4xScaleRowsP& p [[buffer(2)]],
                           uint i [[thread_position_in_grid]])
{
    x[i] *= f[i / p.n];
}

struct Q4xRouteP { uint n_expert; uint topk; float floor; uint hidden; uint has_sg; };
// Q4-D stage 8: device-side MoE routing, one threadgroup of
// 256 threads. The Keel router epilogues' semantics
// (softmax_all + topk_renorm + shared_gate_epilogue,
// src/keel.rs): selection is EXACT — a tournament merge of
// per-thread sorted candidate lists over the CPU sort's total
// order (logit descending, ties to the lower index; softmax
// is monotonic, so selecting on logits selects on probs);
// the renorm sum accumulates sequentially in selection order
// on thread 0. The max is order-free (exact); the softmax
// denominator and the shared-gate dot use simd/tree sums,
// perturbing weights at the 1e-7 level — three orders below
// this arch's teacher-forced noise floor. (Measured and
// rejected forms: everything on one thread = 367 us/dispatch
// of latency chains; per-round parallel argmax = 52 us of
// barrier rounds; a single-simdgroup shuffle form = 52 us in
// the dependent-dispatch probe and no better in situ. The
// tournament form benched best: 68.1 tok/s end-to-end.)
// Supports n_expert <= 1024 and topk <= 8 (the tournament
// lists are 8 deep); the host admits the fused path only
// inside those bounds.
kernel void q4x_route_topk(device const float* logits [[buffer(0)]],
                           device const float* cur [[buffer(1)]],
                           device const float* gate_inp [[buffer(2)]],
                           device uint* ids [[buffer(3)]],
                           device uint* gather_idx [[buffer(4)]],
                           device uint* slotrow [[buffer(5)]],
                           device float* scales [[buffer(6)]],
                           device float* sg [[buffer(7)]],
                           constant Q4xRouteP& p [[buffer(8)]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tcount [[threads_per_threadgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float lg[1024];
    threadgroup float pr[1024];
    threadgroup float cv[2048];
    threadgroup uint ci[2048];
    threadgroup float red[8];
    threadgroup float mxv[1];
    const uint ne = p.n_expert;
    // Load + per-thread candidate list (sorted, total order),
    // over the thread's strided experts (<= 4 at the bound).
    float myv[16];
    uint myi[16];
    uint myn = 0u;
    for (uint e = tid; e < ne; e += tcount) {
        float v = logits[e];
        lg[e] = v;
        uint pos = myn;
        while (pos > 0u && (myv[pos - 1u] < v || (myv[pos - 1u] == v && myi[pos - 1u] > e))) {
            myv[pos] = myv[pos - 1u];
            myi[pos] = myi[pos - 1u];
            pos--;
        }
        myv[pos] = v;
        myi[pos] = e;
        myn++;
    }
    for (uint j = 0u; j < 8u; j++) {
        cv[tid * 8u + j] = j < myn ? myv[j] : -INFINITY;
        ci[tid * 8u + j] = j < myn ? myi[j] : 4294967295u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Tournament: merge sorted 8-lists pairwise up the tree.
    for (uint off = tcount / 2u; off > 0u; off >>= 1u) {
        if (tid < off) {
            uint a = tid * 8u;
            uint b = (tid + off) * 8u;
            float mv[8];
            uint mi[8];
            uint ia = 0u, ib = 0u;
            for (uint j = 0u; j < 8u; j++) {
                bool takea = ib >= 8u || (ia < 8u && (cv[a + ia] > cv[b + ib] || (cv[a + ia] == cv[b + ib] && ci[a + ia] < ci[b + ib])));
                if (takea) { mv[j] = cv[a + ia]; mi[j] = ci[a + ia]; ia++; }
                else { mv[j] = cv[b + ib]; mi[j] = ci[b + ib]; ib++; }
            }
            for (uint j = 0u; j < 8u; j++) { cv[a + j] = mv[j]; ci[a + j] = mi[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Global max is thread 0's first candidate (exact).
    if (tid == 0u) mxv[0] = cv[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = mxv[0];
    float lsum = 0.0f;
    for (uint e = tid; e < ne; e += tcount) {
        float v = exp(lg[e] - mx);
        pr[e] = v;
        lsum += v;
    }
    lsum = simd_sum(lsum);
    if (lane == 0u) red[sgid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint w = 0u; w < 8u; w++) t += red[w];
        red[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ssum = red[0];
    if (tid == 0u) {
        float wsum = 0.0f;
        float denom_ws[16];
        for (uint j = 0u; j < p.topk; j++) {
            uint best = ci[j];
            float pbs = pr[best] / ssum;
            denom_ws[j] = pbs;
            wsum += pbs;
            ids[j] = best;
            gather_idx[j] = 0u;
            slotrow[j] = j;
        }
        float denom = max(wsum, p.floor);
        for (uint j = 0u; j < p.topk; j++) scales[j] = denom_ws[j] / denom;
    }
    float g = 0.0f;
    if (p.has_sg != 0u) {
        float part = 0.0f;
        for (uint i = tid; i < p.hidden; i += tcount) part += gate_inp[i] * cur[i];
        part = simd_sum(part);
        if (lane == 0u) red[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint w = 0u; w < 8u; w++) t += red[w];
            g = 1.0f / (1.0f + exp(-t));
            sg[0] = g;
        }
    } else if (tid == 0u) {
        sg[0] = 0.0f;
    }
}

// Q4-D stage 11: fused routing + gather — Op::RouteTopk's
// epilogue folded into Op::MoeGrouped's prologue (the gather
// dispatch). The copy is the decode gather at batch 1: the
// routing semantics fix gather_idx to zero (the single source
// row), so y[slot * hidden + c] = x[c]. Threadgroup 0's
// simdgroup 0 additionally computes the routing selection in
// REGISTERS: each lane loads 8 strided logits, keeps them as a
// sorted list (value descending, ties to the lower index —
// the CPU sort's total order), and a 5-round butterfly merge
// (simd_shuffle exchanges, merge-top-8 is associative and
// commutative under the total order) leaves every lane
// holding the global top-8. Lane 0 writes ids / gather_idx /
// slotrow / scales; the shared-gate dot is a simd reduction
// over the same simdgroup. No threadgroup barriers anywhere:
// the selection never leaves the simdgroup, and the routing
// buffers are read only by LATER dispatches (the grouped
// tail), so no in-kernel visibility is needed. The softmax
// denominator is a simd_sum tree — a different summation
// order than q4x_route_topk's, perturbing weights at the
// ~1e-7 level, the same class stage 8 accepted for the
// tournament kernel against the CPU epilogues; the renorm
// sum still accumulates sequentially in selection order.
// Register capacity bounds admission: 32 lanes x 8
// candidates = n_expert <= 256, topk <= 8 (host-enforced).
kernel void q4x_gather_routed(device const float* x [[buffer(0)]],
                              device float* y [[buffer(1)]],
                              device const float* logits [[buffer(2)]],
                              device const float* cur [[buffer(3)]],
                              device const float* gate_inp [[buffer(4)]],
                              device uint* ids [[buffer(5)]],
                              device uint* gather_idx [[buffer(6)]],
                              device uint* slotrow [[buffer(7)]],
                              device float* scales [[buffer(8)]],
                              device float* sg [[buffer(9)]],
                              constant Q4xRouteP& p [[buffer(10)]],
                              uint tid [[thread_position_in_grid]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sgid [[simdgroup_index_in_threadgroup]])
{
    const uint total = p.topk * p.hidden;
    if (tid < total) {
        y[tid] = x[tid - (tid / p.hidden) * p.hidden];
    }
    if (tg != 0u || sgid != 0u) return;
    // Per-lane candidate list: 8 strided logits, sorted
    // descending over the total order (insertion, the same
    // form q4x_route_topk builds its per-thread lists with).
    // Experts past n_expert are -inf sentinels with the
    // maximal index, so they sort last and never win a real
    // slot; their exp() is exactly 0.
    float myv[8];
    uint myi[8];
    float lmax = -INFINITY;
    for (uint j = 0u; j < 8u; j++) {
        uint e = lane + 32u * j;
        float v = e < p.n_expert ? logits[e] : -INFINITY;
        myv[j] = v;
        myi[j] = e < p.n_expert ? e : 4294967295u;
        lmax = max(lmax, v);
    }
    const float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint j = 0u; j < 8u; j++) lsum += exp(myv[j] - gmax);
    const float ssum = simd_sum(lsum);
    for (uint a = 1u; a < 8u; a++) {
        float v = myv[a];
        uint id = myi[a];
        uint b = a;
        while (b > 0u && (myv[b - 1u] < v || (myv[b - 1u] == v && myi[b - 1u] > id))) {
            myv[b] = myv[b - 1u];
            myi[b] = myi[b - 1u];
            b--;
        }
        myv[b] = v;
        myi[b] = id;
    }
    // Butterfly merge: after the 5 rounds every lane holds
    // the global top-8 in selection order.
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov[8];
        uint oi[8];
        for (uint j = 0u; j < 8u; j++) {
            ov[j] = simd_shuffle(myv[j], lane ^ off);
            oi[j] = simd_shuffle(myi[j], lane ^ off);
        }
        float mv[8];
        uint mi[8];
        uint ia = 0u, ib = 0u;
        for (uint j = 0u; j < 8u; j++) {
            bool takea = ib >= 8u || (ia < 8u && (myv[ia] > ov[ib] || (myv[ia] == ov[ib] && myi[ia] < oi[ib])));
            if (takea) { mv[j] = myv[ia]; mi[j] = myi[ia]; ia++; }
            else { mv[j] = ov[ib]; mi[j] = oi[ib]; ib++; }
        }
        for (uint j = 0u; j < 8u; j++) { myv[j] = mv[j]; myi[j] = mi[j]; }
    }
    if (lane == 0u) {
        float wsum = 0.0f;
        float pb[8];
        for (uint j = 0u; j < p.topk; j++) {
            float pbs = exp(myv[j] - gmax) / ssum;
            pb[j] = pbs;
            wsum += pbs;
            ids[j] = myi[j];
            gather_idx[j] = 0u;
            slotrow[j] = j;
        }
        float denom = max(wsum, p.floor);
        for (uint j = 0u; j < p.topk; j++) scales[j] = pb[j] / denom;
    }
    if (p.has_sg != 0u) {
        float part = 0.0f;
        for (uint i = lane; i < p.hidden; i += 32u) part += gate_inp[i] * cur[i];
        part = simd_sum(part);
        if (lane == 0u) sg[0] = 1.0f / (1.0f + exp(-part));
    } else if (lane == 0u) {
        sg[0] = 0.0f;
    }
}

// Q4-D stage 9: two-level routing selection. Level 1 merges
// each simdgroup's candidate lists in REGISTERS (butterfly
// merge of sorted 8-lists via simd_shuffle, no threadgroup
// traffic, no barriers); level 2 is ONE threadgroup round —
// simdgroup 0 butterfly-merges the 8 group winners. Same
// buffers, params, and semantics as q4x_route_topk: selection
// is the same total order (logit desc, ties to the lower
// index; pairwise merges of sorted lists over a total order
// are exact, and truncating a partial union to its top-8
// cannot evict a global top-8 member). The tail (softmax
// denominator, renorm, shared-gate dot) is v1's code verbatim
// with the same reduction structure — per-simdgroup simd_sum,
// thread-0 sequential combine — so outputs are bitwise
// identical to q4x_route_topk.
kernel void q4x_route_topk2(device const float* logits [[buffer(0)]],
                           device const float* cur [[buffer(1)]],
                           device const float* gate_inp [[buffer(2)]],
                           device uint* ids [[buffer(3)]],
                           device uint* gather_idx [[buffer(4)]],
                           device uint* slotrow [[buffer(5)]],
                           device float* scales [[buffer(6)]],
                           device float* sg [[buffer(7)]],
                           constant Q4xRouteP& p [[buffer(8)]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tcount [[threads_per_threadgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float lg[1024];
    threadgroup float pr[1024];
    threadgroup float cv[64];
    threadgroup uint ci[64];
    threadgroup float red[8];
    threadgroup float mxv[1];
    const uint ne = p.n_expert;
    // Load + per-thread candidate list (sorted, total order),
    // over the thread's strided experts — v1's ownership and
    // insertion verbatim.
    float myv[16];
    uint myi[16];
    uint myn = 0u;
    for (uint e = tid; e < ne; e += tcount) {
        float v = logits[e];
        lg[e] = v;
        uint pos = myn;
        while (pos > 0u && (myv[pos - 1u] < v || (myv[pos - 1u] == v && myi[pos - 1u] > e))) {
            myv[pos] = myv[pos - 1u];
            myi[pos] = myi[pos - 1u];
            pos--;
        }
        myv[pos] = v;
        myi[pos] = e;
        myn++;
    }
    float lv[8];
    uint li[8];
    for (uint j = 0u; j < 8u; j++) {
        lv[j] = j < myn ? myv[j] : -INFINITY;
        li[j] = j < myn ? myi[j] : 4294967295u;
    }
    // Level 1: butterfly merge inside the simdgroup. After the
    // 5 rounds every lane holds the simdgroup's top-8 in
    // selection order.
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float mv[8];
        uint mi[8];
        for (uint j = 0u; j < 8u; j++) {
            mv[j] = simd_shuffle(lv[j], ushort(lane ^ off));
            mi[j] = simd_shuffle(li[j], ushort(lane ^ off));
        }
        float nv[8];
        uint ni[8];
        uint ia = 0u, ib = 0u;
        for (uint j = 0u; j < 8u; j++) {
            bool takea = ib >= 8u || (ia < 8u && (lv[ia] > mv[ib] || (lv[ia] == mv[ib] && li[ia] < mi[ib])));
            if (takea) { nv[j] = lv[ia]; ni[j] = li[ia]; ia++; }
            else { nv[j] = mv[ib]; ni[j] = mi[ib]; ib++; }
        }
        for (uint j = 0u; j < 8u; j++) { lv[j] = nv[j]; li[j] = ni[j]; }
    }
    // Level 2: publish the 8 group lists, one barrier, then
    // simdgroup 0 merges them. Lane l starts from candidates
    // 2l and 2l+1 of the group-major array — always two
    // consecutive members of one group's sorted list, so the
    // lane's starting list is sorted.
    if (lane < 8u) {
        cv[sgid * 8u + lane] = lv[lane];
        ci[sgid * 8u + lane] = li[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gv[8];
    uint gi[8];
    for (uint j = 0u; j < 8u; j++) { gv[j] = -INFINITY; gi[j] = 4294967295u; }
    if (sgid == 0u) {
        gv[0] = cv[2u * lane];
        gi[0] = ci[2u * lane];
        gv[1] = cv[2u * lane + 1u];
        gi[1] = ci[2u * lane + 1u];
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float mv[8];
            uint mi[8];
            for (uint j = 0u; j < 8u; j++) {
                mv[j] = simd_shuffle(gv[j], ushort(lane ^ off));
                mi[j] = simd_shuffle(gi[j], ushort(lane ^ off));
            }
            float nv[8];
            uint ni[8];
            uint ia = 0u, ib = 0u;
            for (uint j = 0u; j < 8u; j++) {
                bool takea = ib >= 8u || (ia < 8u && (gv[ia] > mv[ib] || (gv[ia] == mv[ib] && gi[ia] < mi[ib])));
                if (takea) { nv[j] = gv[ia]; ni[j] = gi[ia]; ia++; }
                else { nv[j] = mv[ib]; ni[j] = mi[ib]; ib++; }
            }
            for (uint j = 0u; j < 8u; j++) { gv[j] = nv[j]; gi[j] = ni[j]; }
        }
        if (lane < 8u) {
            cv[lane] = gv[lane];
            ci[lane] = gi[lane];
        }
        if (lane == 0u) mxv[0] = gv[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Tail verbatim from q4x_route_topk (the max is already
    // published): softmax denominator, sequential renorm on
    // thread 0, shared-gate dot.
    const float mx = mxv[0];
    float lsum = 0.0f;
    for (uint e = tid; e < ne; e += tcount) {
        float v = exp(lg[e] - mx);
        pr[e] = v;
        lsum += v;
    }
    lsum = simd_sum(lsum);
    if (lane == 0u) red[sgid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint w = 0u; w < 8u; w++) t += red[w];
        red[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ssum = red[0];
    if (tid == 0u) {
        float wsum = 0.0f;
        float denom_ws[16];
        for (uint j = 0u; j < p.topk; j++) {
            uint best = ci[j];
            float pbs = pr[best] / ssum;
            denom_ws[j] = pbs;
            wsum += pbs;
            ids[j] = best;
            gather_idx[j] = 0u;
            slotrow[j] = j;
        }
        float denom = max(wsum, p.floor);
        for (uint j = 0u; j < p.topk; j++) scales[j] = denom_ws[j] / denom;
    }
    float g = 0.0f;
    if (p.has_sg != 0u) {
        float part = 0.0f;
        for (uint i = tid; i < p.hidden; i += tcount) part += gate_inp[i] * cur[i];
        part = simd_sum(part);
        if (lane == 0u) red[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint w = 0u; w < 8u; w++) t += red[w];
            g = 1.0f / (1.0f + exp(-t));
            sg[0] = g;
        }
    } else if (tid == 0u) {
        sg[0] = 0.0f;
    }
}

// ---- Batched Q4X primitives (exact F32, general across recurrent/sparse archs) ----

struct Q4xDConvBP { uint conv_dim; uint kern; uint k; uint row_qkv; };
kernel void q4x_delta_conv_b(device float* qkv [[buffer(0)]],
                             device float* st [[buffer(1)]],
                             device const float* cw [[buffer(2)]],
                             constant Q4xDConvBP& p [[buffer(3)]],
                             uint j [[thread_position_in_grid]])
{
    if (j >= p.conv_dim) return;
    float h[8];
    float w[9];
    for (uint t = 0u; t + 1u < p.kern; t++) h[t] = st[t * p.conv_dim + j];
    for (uint t = 0u; t < p.kern; t++) w[t] = cw[j * p.kern + t];
    for (uint r = 0u; r < p.k; r++) {
        ulong idx = ulong(r) * p.row_qkv + j;
        float cur = qkv[idx];
        float o = w[p.kern - 1u] * cur;
        for (uint t = 0u; t + 1u < p.kern; t++) o += w[t] * h[t];
        for (uint t = 0u; t + 2u < p.kern; t++) h[t] = h[t + 1u];
        if (p.kern >= 2u) h[p.kern - 2u] = cur;
        qkv[idx] = q4x_silu(o);
    }
    for (uint t = 0u; t + 1u < p.kern; t++) st[t * p.conv_dim + j] = h[t];
}

struct Q4xDNormBP { uint k_heads; uint lin_dim; float eps; uint row_qkv; };
kernel void q4x_delta_norm_qk_b(device float* qkv [[buffer(0)]],
                                constant Q4xDNormBP& p [[buffer(1)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    bool is_q = tg.x < p.k_heads;
    uint head = is_q ? tg.x : tg.x - p.k_heads;
    ulong base = ulong(tg.y) * p.row_qkv
        + (is_q ? 0ul : ulong(p.k_heads) * p.lin_dim)
        + ulong(head) * p.lin_dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.lin_dim; i += 128u) { float v = qkv[base + i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) bc[0] = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(bc[0] + p.eps);
    float f = is_q ? inv / sqrt(float(p.lin_dim)) : inv;
    for (uint i = tid; i < p.lin_dim; i += 128u) qkv[base + i] *= f;
}

struct Q4xDStepBP {
    ulong state_off;
    uint k_base;
    uint v_base;
    uint nk;
    uint ratio;
    uint lin_dim;
    uint tiled;
    uint k;
    uint row_qkv;
    uint ba_stride;
    uint vdim;
};
// Register-resident chunked DeltaNet recurrence for lin_dim == 128:
// 1 simdgroup (32 lanes x float4 = 128 elements) owns one state row
// S[hv][dv][0..128], loading S once, stepping all k tokens in registers
// with zero threadgroup barriers, and storing S once.
kernel void q4x_delta_step_b128(device const float* qkv [[buffer(0)]],
                                device const float* a [[buffer(1)]],
                                device const float* b [[buffer(2)]],
                                device float* st [[buffer(3)]],
                                device const float* sa [[buffer(4)]],
                                device const float* dtb [[buffer(5)]],
                                device float* y [[buffer(6)]],
                                constant Q4xDStepBP& p [[buffer(7)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]])
{
    uint row_id = tg * 4u + sg;
    if (row_id >= p.vdim) return;
    uint hv = row_id >> 7u;
    uint kh = (p.tiled != 0u) ? (hv % p.nk) : (hv / p.ratio);
    float sa_v = sa[hv];
    float dtb_v = dtb[hv];
    device float4* sp = (device float4*)(st + p.state_off + ulong(row_id) * 128ul) + lane;
    float4 s = *sp;
    uint q_head_off = kh * 128u;
    uint k_head_off = p.k_base + kh * 128u;
    uint v_elem_off = p.v_base + row_id;
    for (uint j = 0u; j < p.k; j++) {
        float g = exp(q4x_softplus(a[ulong(j) * p.ba_stride + hv] + dtb_v) * sa_v);
        float beta = q4x_sigmoid(b[ulong(j) * p.ba_stride + hv]);
        device const float* qkv_j = qkv + ulong(j) * p.row_qkv;
        float4 k4 = ((device const float4*)(qkv_j + k_head_off))[lane];
        float4 sg_v = s * g;
        float dot_k = simd_sum(dot(sg_v, k4));
        float delta = (qkv_j[v_elem_off] - dot_k) * beta;
        s = sg_v + k4 * delta;
        float4 q4 = ((device const float4*)(qkv_j + q_head_off))[lane];
        float out_y = simd_sum(dot(s, q4));
        if (lane == 0u) y[ulong(j) * p.vdim + row_id] = out_y;
    }
    *sp = s;
}

struct Q4xDGnormBP { uint lin_dim; float eps; uint sigmoid_gate; uint row_qkv; uint vdim; };
kernel void q4x_delta_gnorm_b(device float* y [[buffer(0)]],
                              device const float* z [[buffer(1)]],
                              device const float* nw [[buffer(2)]],
                              constant Q4xDGnormBP& p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    ulong y_base = ulong(tg.y) * p.vdim + ulong(tg.x) * p.lin_dim;
    ulong z_base = ulong(tg.y) * p.row_qkv + ulong(tg.x) * p.lin_dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.lin_dim; i += 128u) { float v = y[y_base + i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float red[4];
    threadgroup float bc[1];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) bc[0] = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(bc[0] / float(p.lin_dim) + p.eps);
    for (uint i = tid; i < p.lin_dim; i += 128u) {
        float gv = (p.sigmoid_gate != 0u) ? q4x_sigmoid(z[z_base + i]) : q4x_silu(z[z_base + i]);
        y[y_base + i] *= inv * nw[i] * gv;
    }
}

struct Q4xHpBP { uint pos0; uint heads; uint kvh; uint hd; uint qkv_dim; float eps; uint rope_dim; };
kernel void q4x_head_prep_b(device const float* qp [[buffer(0)]],
                            device float* q [[buffer(1)]],
                            device float* gate [[buffer(2)]],
                            device const float* kk [[buffer(3)]],
                            device const float* vv [[buffer(4)]],
                            device float* kb [[buffer(5)]],
                            device float* vb [[buffer(6)]],
                            device const float* qw [[buffer(7)]],
                            device const float* kw [[buffer(8)]],
                            device const float* fr [[buffer(9)]],
                            constant Q4xHpBP& p [[buffer(10)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    threadgroup float rowbuf[512];
    threadgroup float red[8];
    threadgroup float bc[1];
    uint j = tg.y;
    uint pos = p.pos0 + j;
    if (tg.x < p.heads) {
        ulong qp_off = (ulong(j) * p.heads + tg.x) * 2ul * p.hd;
        ulong q_off = (ulong(j) * p.heads + tg.x) * p.hd;
        q4x_norm_rope_row(qp + qp_off, qw, fr, p.eps, p.hd, p.rope_dim, pos, tid, 256u, red, bc, rowbuf);
        for (uint i = tid; i < p.hd; i += 256u) {
            q[q_off + i] = rowbuf[i];
            gate[q_off + i] = qp[qp_off + p.hd + i];
        }
    } else {
        uint kvh = tg.x - p.heads;
        ulong kv_in = ulong(j) * p.qkv_dim + kvh * p.hd;
        q4x_norm_rope_row(kk + kv_in, kw, fr, p.eps, p.hd, p.rope_dim, pos, tid, 256u, red, bc, rowbuf);
        ulong dst = ulong(pos) * p.qkv_dim + kvh * p.hd;
        for (uint i = tid; i < p.hd; i += 256u) {
            kb[dst + i] = rowbuf[i];
            vb[dst + i] = vv[kv_in + i];
        }
    }
}

struct Q4xGRmsP { uint n; float eps; uint rows; };
kernel void q4x_grouped_rms(device const float* x [[buffer(0)]],
                            device float* y [[buffer(1)]],
                            device const float* w [[buffer(2)]],
                            constant Q4xGRmsP& p [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    ulong off = (ulong(tg.x) * p.rows + tg.y) * p.n;
    device const float* xr = x + off;
    device float* yr = y + off;
    device const float* wr = w + ulong(tg.x) * p.n;
    threadgroup float red[8];
    threadgroup float bc[1];
    float ss = 0.0f;
    if ((p.n & 3u) == 0u) {
        uint n4 = p.n >> 2u;
        device const float4* xr4 = (device const float4*)xr;
        for (uint i = tid; i < n4; i += 256u) { float4 v = xr4[i]; ss += dot(v, v); }
    } else {
        for (uint i = tid; i < p.n; i += 256u) { float v = xr[i]; ss += v * v; }
    }
    ss = simd_sum(ss);
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; i++) tot += red[i];
        bc[0] = 1.0f / sqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    if ((p.n & 3u) == 0u) {
        uint n4 = p.n >> 2u;
        device const float4* xr4 = (device const float4*)xr;
        device const float4* wr4 = (device const float4*)wr;
        device float4* yr4 = (device float4*)yr;
        for (uint i = tid; i < n4; i += 256u) yr4[i] = xr4[i] * inv * wr4[i];
    } else {
        for (uint i = tid; i < p.n; i += 256u) yr[i] = xr[i] * inv * wr[i];
    }
}

struct Q4xFmaScP { uint n; uint total; };
kernel void q4x_fma_scaled(device float* x [[buffer(0)]],
                           device const float* f [[buffer(1)]],
                           device const float* s [[buffer(2)]],
                           constant Q4xFmaScP& p [[buffer(3)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    x[i] += f[i] * s[i / p.n];
}

struct Q4xF32GemmP { uint M; uint N; uint K; };
// Exact FP32 tiled GEMM: Y[M][N] = X[M][K] * W[N][K]^T using simdgroup_float8x8
// (BM=32, BN=32, BK=32, 4 simdgroups = 128 threads, 9 KB TG memory).
kernel void q4x_f32_gemm_b(device const float* W [[buffer(0)]],
                           device const float* X [[buffer(1)]],
                           device float* Y [[buffer(2)]],
                           constant Q4xF32GemmP& p [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint2 tid2 [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    const uint n0 = tg.x * 32u;
    const uint m0 = tg.y * 32u;
    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    threadgroup float sa[32 * 36]; // X tile [m_loc][k_loc]
    threadgroup float sb[32 * 36]; // W^T tile [k_loc][n_loc]
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint lr = tid >> 2u;        // 0..31
    const uint lc = (tid & 3u) * 8u;  // 0, 8, 16, 24
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint gm = m0 + lr;
        uint gn = n0 + lr;
        if (gm < p.M && k0 + lc + 7u < p.K) {
            float4 v0 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc);
            float4 v1 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc + 4u);
            sa[lr * 36u + lc + 0u] = v0.x; sa[lr * 36u + lc + 1u] = v0.y;
            sa[lr * 36u + lc + 2u] = v0.z; sa[lr * 36u + lc + 3u] = v0.w;
            sa[lr * 36u + lc + 4u] = v1.x; sa[lr * 36u + lc + 5u] = v1.y;
            sa[lr * 36u + lc + 6u] = v1.z; sa[lr * 36u + lc + 7u] = v1.w;
        } else {
            for (uint j = 0u; j < 8u; j++) {
                uint gk = k0 + lc + j;
                sa[lr * 36u + lc + j] = (gm < p.M && gk < p.K) ? X[ulong(gm) * p.K + gk] : 0.0f;
            }
        }
        if (gn < p.N && k0 + lc + 7u < p.K) {
            float4 w0 = *(device const float4*)(W + ulong(gn) * p.K + k0 + lc);
            float4 w1 = *(device const float4*)(W + ulong(gn) * p.K + k0 + lc + 4u);
            sb[(lc + 0u) * 36u + lr] = w0.x; sb[(lc + 1u) * 36u + lr] = w0.y;
            sb[(lc + 2u) * 36u + lr] = w0.z; sb[(lc + 3u) * 36u + lr] = w0.w;
            sb[(lc + 4u) * 36u + lr] = w1.x; sb[(lc + 5u) * 36u + lr] = w1.y;
            sb[(lc + 6u) * 36u + lr] = w1.z; sb[(lc + 7u) * 36u + lr] = w1.w;
        } else {
            for (uint j = 0u; j < 8u; j++) {
                uint gk = k0 + lc + j;
                sb[(lc + j) * 36u + lr] = (gn < p.N && gk < p.K) ? W[ulong(gn) * p.K + gk] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sa + (sg_m + 0u) * 36u + kk, 36);
            simdgroup_load(a1, sa + (sg_m + 8u) * 36u + kk, 36);
            simdgroup_load(b0, sb + kk * 36u + (sg_n + 0u), 36);
            simdgroup_load(b1, sb + kk * 36u + (sg_n + 8u), 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, sa + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, sa + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, sa + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, sa + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gm = m0 + lr;
    if (gm < p.M) {
        for (uint j = 0u; j < 8u; j++) {
            uint gn = n0 + lc + j;
            if (gn < p.N) Y[ulong(gm) * p.N + gn] = sa[lr * 36u + lc + j];
        }
    }
}

// Exact FP32 tiled GEMM for BF16 weights: Y[M][N] = X[M][K] * BF16(W[N][K])^T
// using simdgroup_float8x8 (BM=32, BN=32, BK=32, 4 SGs = 128 threads).
kernel void q4x_bf16_gemm_b(device const ushort* W [[buffer(0)]],
                            device const float* X [[buffer(1)]],
                            device float* Y [[buffer(2)]],
                            constant Q4xF32GemmP& p [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint2 tid2 [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    const uint n0 = tg.x * 32u;
    const uint m0 = tg.y * 32u;
    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    threadgroup float sa[32 * 36];
    threadgroup float sb[32 * 36];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint lr = tid >> 2u;
    const uint lc = (tid & 3u) * 8u;
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint gm = m0 + lr;
        uint gn = n0 + lr;
        if (gm < p.M && k0 + lc + 7u < p.K) {
            float4 v0 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc);
            float4 v1 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc + 4u);
            sa[lr * 36u + lc + 0u] = v0.x; sa[lr * 36u + lc + 1u] = v0.y;
            sa[lr * 36u + lc + 2u] = v0.z; sa[lr * 36u + lc + 3u] = v0.w;
            sa[lr * 36u + lc + 4u] = v1.x; sa[lr * 36u + lc + 5u] = v1.y;
            sa[lr * 36u + lc + 6u] = v1.z; sa[lr * 36u + lc + 7u] = v1.w;
        } else {
            for (uint j = 0u; j < 8u; j++) {
                uint gk = k0 + lc + j;
                sa[lr * 36u + lc + j] = (gm < p.M && gk < p.K) ? X[ulong(gm) * p.K + gk] : 0.0f;
            }
        }
        if (gn < p.N && k0 + lc + 7u < p.K) {
            ushort4 w0 = *(device const ushort4*)(W + ulong(gn) * p.K + k0 + lc);
            ushort4 w1 = *(device const ushort4*)(W + ulong(gn) * p.K + k0 + lc + 4u);
            sb[(lc + 0u) * 36u + lr] = as_type<float>(uint(w0.x) << 16u);
            sb[(lc + 1u) * 36u + lr] = as_type<float>(uint(w0.y) << 16u);
            sb[(lc + 2u) * 36u + lr] = as_type<float>(uint(w0.z) << 16u);
            sb[(lc + 3u) * 36u + lr] = as_type<float>(uint(w0.w) << 16u);
            sb[(lc + 4u) * 36u + lr] = as_type<float>(uint(w1.x) << 16u);
            sb[(lc + 5u) * 36u + lr] = as_type<float>(uint(w1.y) << 16u);
            sb[(lc + 6u) * 36u + lr] = as_type<float>(uint(w1.z) << 16u);
            sb[(lc + 7u) * 36u + lr] = as_type<float>(uint(w1.w) << 16u);
        } else {
            for (uint j = 0u; j < 8u; j++) {
                uint gk = k0 + lc + j;
                sb[(lc + j) * 36u + lr] = (gn < p.N && gk < p.K) ? as_type<float>(uint(W[ulong(gn) * p.K + gk]) << 16u) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sa + (sg_m + 0u) * 36u + kk, 36);
            simdgroup_load(a1, sa + (sg_m + 8u) * 36u + kk, 36);
            simdgroup_load(b0, sb + kk * 36u + (sg_n + 0u), 36);
            simdgroup_load(b1, sb + kk * 36u + (sg_n + 8u), 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, sa + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, sa + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, sa + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, sa + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gm = m0 + lr;
    if (gm < p.M) {
        for (uint j = 0u; j < 8u; j++) {
            uint gn = n0 + lc + j;
            if (gn < p.N) Y[ulong(gm) * p.N + gn] = sa[lr * 36u + lc + j];
        }
    }
}

// Exact FP32 tiled GEMM for Q8_0 weights (K % 32 == 0):
// Y[M][N] = X[M][K] * Q8_0(W[N][K])^T using simdgroup_float8x8 (32x32x32).
kernel void q4x_q8_0_gemm_f32_b(device const uchar* W [[buffer(0)]],
                                device const float* X [[buffer(1)]],
                                device float* Y [[buffer(2)]],
                                constant Q4xF32GemmP& p [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    const uint n0 = tg.x * 32u;
    const uint m0 = tg.y * 32u;
    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    threadgroup float sa[32 * 36];
    threadgroup float sb[32 * 36];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint lr = tid >> 2u;
    const uint lc = (tid & 3u) * 8u;
    const uint nb = p.K >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    for (uint b = 0u; b < nb; b++) {
        uint k0 = b << 5u;
        uint gm = m0 + lr;
        uint gn = n0 + lr;
        if (gm < p.M) {
            float4 v0 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc);
            float4 v1 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc + 4u);
            sa[lr * 36u + lc + 0u] = v0.x; sa[lr * 36u + lc + 1u] = v0.y;
            sa[lr * 36u + lc + 2u] = v0.z; sa[lr * 36u + lc + 3u] = v0.w;
            sa[lr * 36u + lc + 4u] = v1.x; sa[lr * 36u + lc + 5u] = v1.y;
            sa[lr * 36u + lc + 6u] = v1.z; sa[lr * 36u + lc + 7u] = v1.w;
        } else {
            for (uint j = 0u; j < 8u; j++) sa[lr * 36u + lc + j] = 0.0f;
        }
        if (gn < p.N) {
            device const uchar* blk = W + ulong(gn) * row_bytes + ulong(b) * 34ul;
            float d = float(*(device const half*)blk);
            device const char* qs = (device const char*)(blk + 2u + lc);
            for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 36u + lr] = d * float(qs[j]);
        } else {
            for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 36u + lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sa + (sg_m + 0u) * 36u + kk, 36);
            simdgroup_load(a1, sa + (sg_m + 8u) * 36u + kk, 36);
            simdgroup_load(b0, sb + kk * 36u + (sg_n + 0u), 36);
            simdgroup_load(b1, sb + kk * 36u + (sg_n + 8u), 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, sa + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, sa + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, sa + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, sa + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gm = m0 + lr;
    if (gm < p.M) {
        for (uint j = 0u; j < 8u; j++) {
            uint gn = n0 + lc + j;
            if (gn < p.N) Y[ulong(gm) * p.N + gn] = sa[lr * 36u + lc + j];
        }
    }
}

// Exact FP32 tiled GEMM for Q8_0 weights (K % 32 == 0): 64x64x32 tile (8 SGs = 256 threads).
// Halves both W and X DRAM traffic vs 32x32x32 for M >= 48, N >= 64.
kernel void q4x_q8_0_gemm_f32_b64(device const uchar* W [[buffer(0)]],
                                  device const float* X [[buffer(1)]],
                                  device float* Y [[buffer(2)]],
                                  constant Q4xF32GemmP& p [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    const uint n0 = tg.x * 64u;
    const uint m0 = tg.y * 64u;
    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    threadgroup float sa[64 * 36];
    threadgroup float sb[32 * 68];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint lr = tid >> 2u;       // 0..63
    const uint lc = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint nb = p.K >> 5u;
    const ulong row_bytes = ulong(nb) * 34ul;
    for (uint b = 0u; b < nb; b++) {
        uint k0 = b << 5u;
        uint gm = m0 + lr;
        uint gn = n0 + lr;
        if (gm < p.M) {
            float4 v0 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc);
            float4 v1 = *(device const float4*)(X + ulong(gm) * p.K + k0 + lc + 4u);
            sa[lr * 36u + lc + 0u] = v0.x; sa[lr * 36u + lc + 1u] = v0.y;
            sa[lr * 36u + lc + 2u] = v0.z; sa[lr * 36u + lc + 3u] = v0.w;
            sa[lr * 36u + lc + 4u] = v1.x; sa[lr * 36u + lc + 5u] = v1.y;
            sa[lr * 36u + lc + 6u] = v1.z; sa[lr * 36u + lc + 7u] = v1.w;
        } else {
            for (uint j = 0u; j < 8u; j++) sa[lr * 36u + lc + j] = 0.0f;
        }
        if (gn < p.N) {
            device const uchar* blk = W + ulong(gn) * row_bytes + ulong(b) * 34ul;
            float d = float(*(device const half*)blk);
            device const char* qs = (device const char*)(blk + 2u + lc);
            for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 68u + lr] = d * float(qs[j]);
        } else {
            for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 68u + lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sa + (sg_m + 0u) * 36u + kk, 36);
            simdgroup_load(a1, sa + (sg_m + 8u) * 36u + kk, 36);
            simdgroup_load(b0, sb + kk * 68u + (sg_n + 0u), 68);
            simdgroup_load(b1, sb + kk * 68u + (sg_n + 8u), 68);
            simdgroup_load(b2, sb + kk * 68u + (sg_n + 16u), 68);
            simdgroup_load(b3, sb + kk * 68u + (sg_n + 24u), 68);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Two-pass coalesced epilogue through sa[64 * 36] (zero extra TG mem):
    for (uint half_n = 0u; half_n < 2u; half_n++) {
        if ((sg & 1u) == half_n) {
            simdgroup_store(c00, sa + (sg_m + 0u) * 36u + 0u, 36);
            simdgroup_store(c01, sa + (sg_m + 0u) * 36u + 8u, 36);
            simdgroup_store(c02, sa + (sg_m + 0u) * 36u + 16u, 36);
            simdgroup_store(c03, sa + (sg_m + 0u) * 36u + 24u, 36);
            simdgroup_store(c10, sa + (sg_m + 8u) * 36u + 0u, 36);
            simdgroup_store(c11, sa + (sg_m + 8u) * 36u + 8u, 36);
            simdgroup_store(c12, sa + (sg_m + 8u) * 36u + 16u, 36);
            simdgroup_store(c13, sa + (sg_m + 8u) * 36u + 24u, 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gm = m0 + lr;
        if (gm < p.M) {
            for (uint j = 0u; j < 8u; j++) {
                uint gn = n0 + half_n * 32u + lc + j;
                if (gn < p.N) Y[ulong(gm) * p.N + gn] = sa[lr * 36u + lc + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Q4xQ4kGrpF32P { uint rows; uint cols; ulong stride; };
// Exact FP32 grouped Q4_K expert GEMM using simdgroup_float8x8:
// Tile: BM_tok = 16 tokens, BN_out = 32 output rows, BK = 32 (one Q4_K sub-block).
// 4 simdgroups = 128 threads (2x2: sg_m in {0,8}, sg_n in {0,16}, 2 accs/SG).
// Zero FP16 truncation, zero activation transpose, 4x less tile waste than BN=64.
kernel void q4x_q4k_grouped_f32(device const uchar* W [[buffer(0)]],
                                device const float* X [[buffer(1)]],
                                device float* Y [[buffer(2)]],
                                device const uint* groups [[buffer(3)]],
                                constant Q4xQ4kGrpF32P& p [[buffer(4)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint3 tid3 [[thread_position_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid3.x;
    const uint g = tg.z;
    const uint eid = groups[g * 3u];
    const uint r0 = groups[g * 3u + 1u];
    const uint cnt = groups[g * 3u + 2u];
    const uint m0 = tg.y * 16u;
    if (m0 >= cnt) return;
    const uint n0 = tg.x * 32u;
    device const uchar* we = W + ulong(eid) * p.stride;
    const uint nb = p.cols >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;

    threadgroup float sa[16 * 36]; // X tile [16 tokens][32 cols]
    threadgroup float sb[32 * 36]; // W^T tile [32 cols][32 out_rows]
    const uint sg_m = (sg & 1u) * 8u;
    const uint sg_n = (sg >> 1u) * 16u;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 2u;       // 0..31 (row in W tile; 0..15 in X tile for tid < 64)
    const uint lc = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint gn = n0 + lr;
    const bool n_ok = gn < p.rows;
    device const uchar* wrow = we + ulong(min(gn, p.rows - 1u)) * row_bytes;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = wrow + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x);
        float dmin = float(dm.y);
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);
        for (uint isub = 0u; isub < 8u; isub++) {
            // Load 16x32 X tile (first 64 threads = 16 rows x 4 chunks of 8 floats)
            if (tid < 64u) {
                uint tm = m0 + lr;
                if (tm < cnt) {
                    ulong xoff = ulong(r0 + tm) * p.cols + ulong(b) * 256ul + isub * 32u + lc;
                    float4 v0 = *(device const float4*)(X + xoff);
                    float4 v1 = *(device const float4*)(X + xoff + 4u);
                    sa[lr * 36u + lc + 0u] = v0.x; sa[lr * 36u + lc + 1u] = v0.y;
                    sa[lr * 36u + lc + 2u] = v0.z; sa[lr * 36u + lc + 3u] = v0.w;
                    sa[lr * 36u + lc + 4u] = v1.x; sa[lr * 36u + lc + 5u] = v1.y;
                    sa[lr * 36u + lc + 6u] = v1.z; sa[lr * 36u + lc + 7u] = v1.w;
                } else {
                    for (uint j = 0u; j < 8u; j++) sa[lr * 36u + lc + j] = 0.0f;
                }
            }
            // Dequantize 32x32 Q4_K sub-block into sb^T (vectorized uint2 nibble loads)
            if (n_ok) {
                uint sc_u, mn_u;
                if (isub < 4u) {
                    sc_u = (s0 >> (isub * 8u)) & 63u;
                    mn_u = (s1 >> (isub * 8u)) & 63u;
                } else {
                    uint k4 = isub - 4u;
                    uint b8 = (s2 >> (k4 * 8u)) & 0xFFu;
                    sc_u = (b8 & 0x0Fu) | (((s0 >> (k4 * 8u + 6u)) & 3u) << 4u);
                    mn_u = (b8 >> 4u) | (((s1 >> (k4 * 8u + 6u)) & 3u) << 4u);
                }
                float ds = d * float(sc_u);
                float dm_v = dmin * float(mn_u);
                uint qbase = 16u + (isub >> 1u) * 32u + lc;
                uint sh = (isub & 1u) * 4u;
                uint2 q2 = *(device const uint2*)(blk + qbase);
                uint w0 = q2.x >> sh;
                uint w1 = q2.y >> sh;
                sb[(lc + 0u) * 36u + lr] = ds * float(w0 & 0x0Fu) - dm_v;
                sb[(lc + 1u) * 36u + lr] = ds * float((w0 >> 8u) & 0x0Fu) - dm_v;
                sb[(lc + 2u) * 36u + lr] = ds * float((w0 >> 16u) & 0x0Fu) - dm_v;
                sb[(lc + 3u) * 36u + lr] = ds * float((w0 >> 24u) & 0x0Fu) - dm_v;
                sb[(lc + 4u) * 36u + lr] = ds * float(w1 & 0x0Fu) - dm_v;
                sb[(lc + 5u) * 36u + lr] = ds * float((w1 >> 8u) & 0x0Fu) - dm_v;
                sb[(lc + 6u) * 36u + lr] = ds * float((w1 >> 16u) & 0x0Fu) - dm_v;
                sb[(lc + 7u) * 36u + lr] = ds * float((w1 >> 24u) & 0x0Fu) - dm_v;
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 36u + lr] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a0, b0, b1;
                simdgroup_load(a0, sa + sg_m * 36u + kk, 36);
                simdgroup_load(b0, sb + kk * 36u + (sg_n + 0u), 36);
                simdgroup_load(b1, sb + kk * 36u + (sg_n + 8u), 36);
                simdgroup_multiply_accumulate(c0, a0, b0, c0);
                simdgroup_multiply_accumulate(c1, a0, b1, c1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(c0, sb + sg_m * 36u + (sg_n + 0u), 36);
    simdgroup_store(c1, sb + sg_m * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        uint tm = m0 + lr;
        if (tm < cnt) {
            device float* yr = Y + ulong(r0 + tm) * p.rows;
            for (uint j = 0u; j < 8u; j++) {
                uint out_c = n0 + lc + j;
                if (out_c < p.rows) yr[out_c] = sb[lr * 36u + lc + j];
            }
        }
    }
}

// Exact FP32 fused Gate+Up+SiLU grouped Q4_K expert GEMM (BM_tok=16, BN_out=32, BK=32).
// Loads X tile ONCE per sub-block, accumulates both Gate and Up in registers, fuses silu(g)*u.
kernel void q4x_q4k_grouped_dual_f32(device const uchar* Wg [[buffer(0)]],
                                     device const uchar* Wu [[buffer(1)]],
                                     device const float* X [[buffer(2)]],
                                     device float* Y [[buffer(3)]],
                                     device const uint* groups [[buffer(4)]],
                                     constant Q4xQ4kGrpF32P& p [[buffer(5)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     uint3 tid3 [[thread_position_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid3.x;
    const uint g = tg.z;
    const uint eid = groups[g * 3u];
    const uint r0 = groups[g * 3u + 1u];
    const uint cnt = groups[g * 3u + 2u];
    const uint m0 = tg.y * 16u;
    if (m0 >= cnt) return;
    const uint n0 = tg.x * 32u;
    const uint nb = p.cols >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;

    threadgroup float sa[16 * 36];
    threadgroup float sb[32 * 36];
    const uint sg_m = (sg & 1u) * 8u;
    const uint sg_n = (sg >> 1u) * 16u;
    simdgroup_float8x8 cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 2u;
    const uint lc = (tid & 3u) * 8u;
    const uint gn = n0 + lr;
    const bool n_ok = gn < p.rows;
    const ulong e_off = ulong(eid) * p.stride + ulong(min(gn, p.rows - 1u)) * row_bytes;
    device const uchar* wg_row = Wg + e_off;
    device const uchar* wu_row = Wu + e_off;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blkg = wg_row + ulong(b) * 144ul;
        device const uchar* blku = wu_row + ulong(b) * 144ul;
        half2 dmg = *(device const half2*)blkg;
        half2 dmu = *(device const half2*)blku;
        float dg = float(dmg.x), dming = float(dmg.y);
        float du = float(dmu.x), dminu = float(dmu.y);
        uint sg0 = *(device const uint*)(blkg + 4u);
        uint sg1 = *(device const uint*)(blkg + 8u);
        uint sg2 = *(device const uint*)(blkg + 12u);
        uint su0 = *(device const uint*)(blku + 4u);
        uint su1 = *(device const uint*)(blku + 8u);
        uint su2 = *(device const uint*)(blku + 12u);
        for (uint isub = 0u; isub < 8u; isub++) {
            // Load X once for both gate and up
            if (tid < 64u) {
                uint tm = m0 + lr;
                if (tm < cnt) {
                    ulong xoff = ulong(r0 + tm) * p.cols + ulong(b) * 256ul + isub * 32u + lc;
                    float4 v0 = *(device const float4*)(X + xoff);
                    float4 v1 = *(device const float4*)(X + xoff + 4u);
                    sa[lr * 36u + lc + 0u] = v0.x; sa[lr * 36u + lc + 1u] = v0.y;
                    sa[lr * 36u + lc + 2u] = v0.z; sa[lr * 36u + lc + 3u] = v0.w;
                    sa[lr * 36u + lc + 4u] = v1.x; sa[lr * 36u + lc + 5u] = v1.y;
                    sa[lr * 36u + lc + 6u] = v1.z; sa[lr * 36u + lc + 7u] = v1.w;
                } else {
                    for (uint j = 0u; j < 8u; j++) sa[lr * 36u + lc + j] = 0.0f;
                }
            }
            uint qbase = 16u + (isub >> 1u) * 32u + lc;
            uint sh = (isub & 1u) * 4u;
            // Gate dequant + MMA
            if (n_ok) {
                uint sc_u, mn_u;
                if (isub < 4u) {
                    sc_u = (sg0 >> (isub * 8u)) & 63u;
                    mn_u = (sg1 >> (isub * 8u)) & 63u;
                } else {
                    uint k4 = isub - 4u;
                    uint b8 = (sg2 >> (k4 * 8u)) & 0xFFu;
                    sc_u = (b8 & 0x0Fu) | (((sg0 >> (k4 * 8u + 6u)) & 3u) << 4u);
                    mn_u = (b8 >> 4u) | (((sg1 >> (k4 * 8u + 6u)) & 3u) << 4u);
                }
                float ds = dg * float(sc_u), dm_v = dming * float(mn_u);
                uint2 q2 = *(device const uint2*)(blkg + qbase);
                uint w0 = q2.x >> sh, w1 = q2.y >> sh;
                sb[(lc + 0u) * 36u + lr] = ds * float(w0 & 0x0Fu) - dm_v;
                sb[(lc + 1u) * 36u + lr] = ds * float((w0 >> 8u) & 0x0Fu) - dm_v;
                sb[(lc + 2u) * 36u + lr] = ds * float((w0 >> 16u) & 0x0Fu) - dm_v;
                sb[(lc + 3u) * 36u + lr] = ds * float((w0 >> 24u) & 0x0Fu) - dm_v;
                sb[(lc + 4u) * 36u + lr] = ds * float(w1 & 0x0Fu) - dm_v;
                sb[(lc + 5u) * 36u + lr] = ds * float((w1 >> 8u) & 0x0Fu) - dm_v;
                sb[(lc + 6u) * 36u + lr] = ds * float((w1 >> 16u) & 0x0Fu) - dm_v;
                sb[(lc + 7u) * 36u + lr] = ds * float((w1 >> 24u) & 0x0Fu) - dm_v;
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 36u + lr] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a0, b0, b1;
                simdgroup_load(a0, sa + sg_m * 36u + kk, 36);
                simdgroup_load(b0, sb + kk * 36u + (sg_n + 0u), 36);
                simdgroup_load(b1, sb + kk * 36u + (sg_n + 8u), 36);
                simdgroup_multiply_accumulate(cg0, a0, b0, cg0);
                simdgroup_multiply_accumulate(cg1, a0, b1, cg1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Up dequant + MMA (reusing sa)
            if (n_ok) {
                uint sc_u, mn_u;
                if (isub < 4u) {
                    sc_u = (su0 >> (isub * 8u)) & 63u;
                    mn_u = (su1 >> (isub * 8u)) & 63u;
                } else {
                    uint k4 = isub - 4u;
                    uint b8 = (su2 >> (k4 * 8u)) & 0xFFu;
                    sc_u = (b8 & 0x0Fu) | (((su0 >> (k4 * 8u + 6u)) & 3u) << 4u);
                    mn_u = (b8 >> 4u) | (((su1 >> (k4 * 8u + 6u)) & 3u) << 4u);
                }
                float ds = du * float(sc_u), dm_v = dminu * float(mn_u);
                uint2 q2 = *(device const uint2*)(blku + qbase);
                uint w0 = q2.x >> sh, w1 = q2.y >> sh;
                sb[(lc + 0u) * 36u + lr] = ds * float(w0 & 0x0Fu) - dm_v;
                sb[(lc + 1u) * 36u + lr] = ds * float((w0 >> 8u) & 0x0Fu) - dm_v;
                sb[(lc + 2u) * 36u + lr] = ds * float((w0 >> 16u) & 0x0Fu) - dm_v;
                sb[(lc + 3u) * 36u + lr] = ds * float((w0 >> 24u) & 0x0Fu) - dm_v;
                sb[(lc + 4u) * 36u + lr] = ds * float(w1 & 0x0Fu) - dm_v;
                sb[(lc + 5u) * 36u + lr] = ds * float((w1 >> 8u) & 0x0Fu) - dm_v;
                sb[(lc + 6u) * 36u + lr] = ds * float((w1 >> 16u) & 0x0Fu) - dm_v;
                sb[(lc + 7u) * 36u + lr] = ds * float((w1 >> 24u) & 0x0Fu) - dm_v;
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(lc + j) * 36u + lr] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a0, b0, b1;
                simdgroup_load(a0, sa + sg_m * 36u + kk, 36);
                simdgroup_load(b0, sb + kk * 36u + (sg_n + 0u), 36);
                simdgroup_load(b1, sb + kk * 36u + (sg_n + 8u), 36);
                simdgroup_multiply_accumulate(cu0, a0, b0, cu0);
                simdgroup_multiply_accumulate(cu1, a0, b1, cu1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(cg0, sb + sg_m * 36u + (sg_n + 0u), 36);
    simdgroup_store(cg1, sb + sg_m * 36u + (sg_n + 8u), 36);
    simdgroup_store(cu0, sb + (16u + sg_m) * 36u + (sg_n + 0u), 36);
    simdgroup_store(cu1, sb + (16u + sg_m) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        uint tm = m0 + lr;
        if (tm < cnt) {
            device float* yr = Y + ulong(r0 + tm) * p.rows;
            for (uint j = 0u; j < 8u; j++) {
                uint out_c = n0 + lc + j;
                if (out_c < p.rows) {
                    float gv = sb[lr * 36u + lc + j];
                    float uv = sb[(16u + lr) * 36u + lc + j];
                    yr[out_c] = (gv / (1.0f + exp(-gv))) * uv;
                }
            }
        }
    }
}

struct Q4xRouteBP { uint t; uint n_expert; uint topk; float floor; };
// Batched exact FP32 router softmax + top-k selection + renorm on GPU (n_expert <= 256, topk <= 16).
// 1 simdgroup (32 lanes) per token; 4 simdgroups (128 threads) per threadgroup.
kernel void q4x_route_topk_b(device const float* logits [[buffer(0)]],
                             device uint* ids_out [[buffer(1)]],
                             device float* scales_out [[buffer(2)]],
                             constant Q4xRouteBP& p [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]])
{
    uint j = tg * 4u + sg;
    if (j >= p.t) return;
    device const float* row = logits + ulong(j) * p.n_expert;
    float vals[8];
    float local_mx = -INFINITY;
    for (uint i = 0u; i < 8u; i++) {
        uint e = i * 32u + lane;
        if (e < p.n_expert) {
            float v = row[e];
            vals[i] = v;
            local_mx = max(local_mx, v);
        } else {
            vals[i] = -INFINITY;
        }
    }
    float mx = simd_max(local_mx);
    float local_s = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        uint e = i * 32u + lane;
        if (e < p.n_expert) {
            float ev = exp(vals[i] - mx);
            vals[i] = ev;
            local_s += ev;
        } else {
            vals[i] = 0.0f;
        }
    }
    float s = simd_sum(local_s);
    for (uint i = 0u; i < 8u; i++) {
        uint e = i * 32u + lane;
        vals[i] = (e < p.n_expert) ? (vals[i] / s) : -2.0f;
    }
    uint sel_e[16];
    float sel_p[16];
    float wsum = 0.0f;
    for (uint k = 0u; k < p.topk; k++) {
        float lv = -1.0f;
        uint le = 0xFFFFFFFFu;
        for (uint i = 0u; i < 8u; i++) {
            float v = vals[i];
            if (v > lv) { lv = v; le = i * 32u + lane; }
        }
        float bv = simd_max(lv);
        uint cand = (lv == bv) ? le : 0xFFFFFFFFu;
        uint be = simd_min(cand);
        if ((be & 31u) == lane) {
            vals[be >> 5u] = -2.0f;
        }
        if (lane == 0u) {
            sel_e[k] = be;
            sel_p[k] = bv;
            wsum += bv;
        }
    }
    if (lane == 0u) {
        float denom = max(wsum, p.floor);
        ulong base = ulong(j) * p.topk;
        for (uint k = 0u; k < p.topk; k++) {
            ids_out[base + k] = sel_e[k];
            scales_out[base + k] = sel_p[k] / denom;
        }
    }
}

struct MoeTile32P { uint rows; uint cols; ulong stride; };
// Flat-tile FP16-MMA fused Gate+Up+SiLU Q4_K expert kernel (BM_tok=32, BN_out=64, BK=32).
// 8 simdgroups (256 threads, 4x2: sg_m in {0,8,16,24}, sg_n in {0,32}).
// Zero transpose pass (loads X f32->half directly into TG mem once for both gate & up),
// zero maxw wasted threadgroups (flat 1D tile list: {eid, r0, cnt, m0}).
kernel void moe_q4k_tile32_dual_f16mma(device const uchar* Wg [[buffer(0)]],
                                       device const uchar* Wu [[buffer(1)]],
                                       device const float* X [[buffer(2)]],
                                       device float* Y [[buffer(3)]],
                                       device const uint4* tiles [[buffer(4)]],
                                       constant MoeTile32P& p [[buffer(5)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint2 tid2 [[thread_position_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    uint4 td = tiles[tg.y];
    const uint eid = td.x;
    const uint r0 = td.y;
    const uint cnt = td.z;
    const uint m0 = td.w;
    const uint n0 = tg.x * 64u;
    const uint nb = p.cols >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;

    threadgroup half sa[32 * 40];
    threadgroup half sb[32 * 72];
    threadgroup float scg[32 * 36];
    threadgroup float scu[32 * 36];

    const uint sg_m = (sg >> 1u) * 8u;
    const uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cg2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cg3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xr = tid >> 3u;       // 0..31
    const uint xc = (tid & 7u) * 4u; // 0, 4, .., 28
    const uint wr = tid >> 2u;       // 0..63
    const uint wc = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint gn = n0 + wr;
    const bool n_ok = gn < p.rows;
    const ulong e_off = ulong(eid) * p.stride + ulong(min(gn, p.rows - 1u)) * row_bytes;
    device const uchar* wg_row = Wg + e_off;
    device const uchar* wu_row = Wu + e_off;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blkg = wg_row + ulong(b) * 144ul;
        device const uchar* blku = wu_row + ulong(b) * 144ul;
        half2 dmg = *(device const half2*)blkg;
        half2 dmu = *(device const half2*)blku;
        float dg = float(dmg.x), dming = float(dmg.y);
        float du = float(dmu.x), dminu = float(dmu.y);
        uint sg0 = *(device const uint*)(blkg + 4u);
        uint sg1 = *(device const uint*)(blkg + 8u);
        uint sg2 = *(device const uint*)(blkg + 12u);
        uint su0 = *(device const uint*)(blku + 4u);
        uint su1 = *(device const uint*)(blku + 8u);
        uint su2 = *(device const uint*)(blku + 12u);

        for (uint isub = 0u; isub < 8u; isub++) {
            uint tm = m0 + xr;
            if (tm < cnt) {
                float4 vx = *(device const float4*)(X + ulong(r0 + tm) * p.cols + ulong(b) * 256ul + isub * 32u + xc);
                *(threadgroup half4*)(sa + xr * 40u + xc) = half4(vx);
            } else {
                *(threadgroup half4*)(sa + xr * 40u + xc) = half4(0.0h);
            }
            uint qbase = 16u + (isub >> 1u) * 32u + wc;
            uint sh = (isub & 1u) * 4u;
            // Gate dequant + MMA
            if (n_ok) {
                uint sc_u, mn_u;
                if (isub < 4u) {
                    sc_u = (sg0 >> (isub * 8u)) & 63u;
                    mn_u = (sg1 >> (isub * 8u)) & 63u;
                } else {
                    uint k4 = isub - 4u;
                    uint b8 = (sg2 >> (k4 * 8u)) & 0xFFu;
                    sc_u = (b8 & 0x0Fu) | (((sg0 >> (k4 * 8u + 6u)) & 3u) << 4u);
                    mn_u = (b8 >> 4u) | (((sg1 >> (k4 * 8u + 6u)) & 3u) << 4u);
                }
                half ds = half(dg * float(sc_u)), dm_v = half(dming * float(mn_u));
                uint2 q2 = *(device const uint2*)(blkg + qbase);
                uint w0 = q2.x >> sh, w1 = q2.y >> sh;
                sb[(wc + 0u) * 72u + wr] = fma(half(w0 & 0x0Fu), ds, -dm_v);
                sb[(wc + 1u) * 72u + wr] = fma(half((w0 >> 8u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 2u) * 72u + wr] = fma(half((w0 >> 16u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 3u) * 72u + wr] = fma(half((w0 >> 24u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 4u) * 72u + wr] = fma(half(w1 & 0x0Fu), ds, -dm_v);
                sb[(wc + 5u) * 72u + wr] = fma(half((w1 >> 8u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 6u) * 72u + wr] = fma(half((w1 >> 16u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 7u) * 72u + wr] = fma(half((w1 >> 24u) & 0x0Fu), ds, -dm_v);
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(wc + j) * 72u + wr] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1, b2, b3;
                simdgroup_load(a0, sa + sg_m * 40u + kk, 40);
                simdgroup_load(b0, sb + kk * 72u + sg_n + 0u, 72);
                simdgroup_load(b1, sb + kk * 72u + sg_n + 8u, 72);
                simdgroup_load(b2, sb + kk * 72u + sg_n + 16u, 72);
                simdgroup_load(b3, sb + kk * 72u + sg_n + 24u, 72);
                simdgroup_multiply_accumulate(cg0, a0, b0, cg0);
                simdgroup_multiply_accumulate(cg1, a0, b1, cg1);
                simdgroup_multiply_accumulate(cg2, a0, b2, cg2);
                simdgroup_multiply_accumulate(cg3, a0, b3, cg3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Up dequant + MMA (reusing sa)
            if (n_ok) {
                uint sc_u, mn_u;
                if (isub < 4u) {
                    sc_u = (su0 >> (isub * 8u)) & 63u;
                    mn_u = (su1 >> (isub * 8u)) & 63u;
                } else {
                    uint k4 = isub - 4u;
                    uint b8 = (su2 >> (k4 * 8u)) & 0xFFu;
                    sc_u = (b8 & 0x0Fu) | (((su0 >> (k4 * 8u + 6u)) & 3u) << 4u);
                    mn_u = (b8 >> 4u) | (((su1 >> (k4 * 8u + 6u)) & 3u) << 4u);
                }
                half ds = half(du * float(sc_u)), dm_v = half(dminu * float(mn_u));
                uint2 q2 = *(device const uint2*)(blku + qbase);
                uint w0 = q2.x >> sh, w1 = q2.y >> sh;
                sb[(wc + 0u) * 72u + wr] = fma(half(w0 & 0x0Fu), ds, -dm_v);
                sb[(wc + 1u) * 72u + wr] = fma(half((w0 >> 8u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 2u) * 72u + wr] = fma(half((w0 >> 16u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 3u) * 72u + wr] = fma(half((w0 >> 24u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 4u) * 72u + wr] = fma(half(w1 & 0x0Fu), ds, -dm_v);
                sb[(wc + 5u) * 72u + wr] = fma(half((w1 >> 8u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 6u) * 72u + wr] = fma(half((w1 >> 16u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 7u) * 72u + wr] = fma(half((w1 >> 24u) & 0x0Fu), ds, -dm_v);
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(wc + j) * 72u + wr] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1, b2, b3;
                simdgroup_load(a0, sa + sg_m * 40u + kk, 40);
                simdgroup_load(b0, sb + kk * 72u + sg_n + 0u, 72);
                simdgroup_load(b1, sb + kk * 72u + sg_n + 8u, 72);
                simdgroup_load(b2, sb + kk * 72u + sg_n + 16u, 72);
                simdgroup_load(b3, sb + kk * 72u + sg_n + 24u, 72);
                simdgroup_multiply_accumulate(cu0, a0, b0, cu0);
                simdgroup_multiply_accumulate(cu1, a0, b1, cu1);
                simdgroup_multiply_accumulate(cu2, a0, b2, cu2);
                simdgroup_multiply_accumulate(cu3, a0, b3, cu3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint half_n = 0u; half_n < 2u; half_n++) {
        if ((sg & 1u) == half_n) {
            simdgroup_store(cg0, scg + sg_m * 36u + 0u, 36);
            simdgroup_store(cg1, scg + sg_m * 36u + 8u, 36);
            simdgroup_store(cg2, scg + sg_m * 36u + 16u, 36);
            simdgroup_store(cg3, scg + sg_m * 36u + 24u, 36);
            simdgroup_store(cu0, scu + sg_m * 36u + 0u, 36);
            simdgroup_store(cu1, scu + sg_m * 36u + 8u, 36);
            simdgroup_store(cu2, scu + sg_m * 36u + 16u, 36);
            simdgroup_store(cu3, scu + sg_m * 36u + 24u, 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tm = m0 + xr;
        if (tm < cnt) {
            device float* yr = Y + ulong(r0 + tm) * p.rows;
            uint base_c = n0 + half_n * 32u + xc;
            if (base_c + 3u < p.rows) {
                float4 gv = *(threadgroup const float4*)(scg + xr * 36u + xc);
                float4 uv = *(threadgroup const float4*)(scu + xr * 36u + xc);
                float4 res = (gv / (1.0f + exp(-gv))) * uv;
                *(device float4*)(yr + base_c) = res;
            } else {
                for (uint j = 0u; j < 4u; j++) {
                    if (base_c + j < p.rows) {
                        float gv = scg[xr * 36u + xc + j];
                        float uv = scu[xr * 36u + xc + j];
                        yr[base_c + j] = (gv / (1.0f + exp(-gv))) * uv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Flat-tile FP16-MMA single Q4_K expert GEMM (BM_tok=32, BN_out=64, BK=32), e.g. down_exps.
kernel void moe_q4k_tile32_f16mma(device const uchar* W [[buffer(0)]],
                                  device const float* X [[buffer(1)]],
                                  device float* Y [[buffer(2)]],
                                  device const uint4* tiles [[buffer(3)]],
                                  constant MoeTile32P& p [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    uint4 td = tiles[tg.y];
    const uint eid = td.x;
    const uint r0 = td.y;
    const uint cnt = td.z;
    const uint m0 = td.w;
    const uint n0 = tg.x * 64u;
    const uint nb = p.cols >> 8u;
    const ulong row_bytes = ulong(nb) * 144ul;

    threadgroup half sa[32 * 40];
    threadgroup half sb[32 * 72];
    threadgroup float sc[32 * 36];

    const uint sg_m = (sg >> 1u) * 8u;
    const uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xr = tid >> 3u;
    const uint xc = (tid & 7u) * 4u;
    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) * 8u;
    const uint gn = n0 + wr;
    const bool n_ok = gn < p.rows;
    device const uchar* wrow = W + ulong(eid) * p.stride + ulong(min(gn, p.rows - 1u)) * row_bytes;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = wrow + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);
        for (uint isub = 0u; isub < 8u; isub++) {
            uint tm = m0 + xr;
            if (tm < cnt) {
                float4 vx = *(device const float4*)(X + ulong(r0 + tm) * p.cols + ulong(b) * 256ul + isub * 32u + xc);
                *(threadgroup half4*)(sa + xr * 40u + xc) = half4(vx);
            } else {
                *(threadgroup half4*)(sa + xr * 40u + xc) = half4(0.0h);
            }
            if (n_ok) {
                uint sc_u, mn_u;
                if (isub < 4u) {
                    sc_u = (s0 >> (isub * 8u)) & 63u;
                    mn_u = (s1 >> (isub * 8u)) & 63u;
                } else {
                    uint k4 = isub - 4u;
                    uint b8 = (s2 >> (k4 * 8u)) & 0xFFu;
                    sc_u = (b8 & 0x0Fu) | (((s0 >> (k4 * 8u + 6u)) & 3u) << 4u);
                    mn_u = (b8 >> 4u) | (((s1 >> (k4 * 8u + 6u)) & 3u) << 4u);
                }
                half ds = half(d * float(sc_u)), dm_v = half(dmin * float(mn_u));
                uint qbase = 16u + (isub >> 1u) * 32u + wc;
                uint sh = (isub & 1u) * 4u;
                uint2 q2 = *(device const uint2*)(blk + qbase);
                uint w0 = q2.x >> sh, w1 = q2.y >> sh;
                sb[(wc + 0u) * 72u + wr] = fma(half(w0 & 0x0Fu), ds, -dm_v);
                sb[(wc + 1u) * 72u + wr] = fma(half((w0 >> 8u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 2u) * 72u + wr] = fma(half((w0 >> 16u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 3u) * 72u + wr] = fma(half((w0 >> 24u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 4u) * 72u + wr] = fma(half(w1 & 0x0Fu), ds, -dm_v);
                sb[(wc + 5u) * 72u + wr] = fma(half((w1 >> 8u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 6u) * 72u + wr] = fma(half((w1 >> 16u) & 0x0Fu), ds, -dm_v);
                sb[(wc + 7u) * 72u + wr] = fma(half((w1 >> 24u) & 0x0Fu), ds, -dm_v);
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(wc + j) * 72u + wr] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1, b2, b3;
                simdgroup_load(a0, sa + sg_m * 40u + kk, 40);
                simdgroup_load(b0, sb + kk * 72u + sg_n + 0u, 72);
                simdgroup_load(b1, sb + kk * 72u + sg_n + 8u, 72);
                simdgroup_load(b2, sb + kk * 72u + sg_n + 16u, 72);
                simdgroup_load(b3, sb + kk * 72u + sg_n + 24u, 72);
                simdgroup_multiply_accumulate(c0, a0, b0, c0);
                simdgroup_multiply_accumulate(c1, a0, b1, c1);
                simdgroup_multiply_accumulate(c2, a0, b2, c2);
                simdgroup_multiply_accumulate(c3, a0, b3, c3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint half_n = 0u; half_n < 2u; half_n++) {
        if ((sg & 1u) == half_n) {
            simdgroup_store(c0, sc + sg_m * 36u + 0u, 36);
            simdgroup_store(c1, sc + sg_m * 36u + 8u, 36);
            simdgroup_store(c2, sc + sg_m * 36u + 16u, 36);
            simdgroup_store(c3, sc + sg_m * 36u + 24u, 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tm = m0 + xr;
        if (tm < cnt) {
            device float* yr = Y + ulong(r0 + tm) * p.rows;
            uint base_c = n0 + half_n * 32u + xc;
            if (base_c + 3u < p.rows) {
                *(device float4*)(yr + base_c) = *(threadgroup const float4*)(sc + xr * 36u + xc);
            } else {
                for (uint j = 0u; j < 4u; j++) {
                    if (base_c + j < p.rows) yr[base_c + j] = sc[xr * 36u + xc + j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Flat-tile FP16-MMA single Q6_K expert GEMM (BM_tok=32, BN_out=64, BK=32), e.g. Q6_K down_exps.
kernel void moe_q6k_tile32_f16mma(device const uchar* W [[buffer(0)]],
                                  device const float* X [[buffer(1)]],
                                  device float* Y [[buffer(2)]],
                                  device const uint4* tiles [[buffer(3)]],
                                  constant MoeTile32P& p [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    uint4 td = tiles[tg.y];
    const uint eid = td.x;
    const uint r0 = td.y;
    const uint cnt = td.z;
    const uint m0 = td.w;
    const uint n0 = tg.x * 64u;
    const uint nb = p.cols >> 8u;
    const ulong row_bytes = ulong(nb) * 210ul;

    threadgroup half sa[32 * 40];
    threadgroup half sb[32 * 72];
    threadgroup float sc[32 * 36];

    const uint sg_m = (sg >> 1u) * 8u;
    const uint sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xr = tid >> 3u;
    const uint xc = (tid & 7u) * 4u;
    const uint wr = tid >> 2u;
    const uint wc = (tid & 3u) * 8u;
    const uint gn = n0 + wr;
    const bool n_ok = gn < p.rows;
    device const uchar* wrow = W + ulong(eid) * p.stride + ulong(min(gn, p.rows - 1u)) * row_bytes;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = wrow + ulong(b) * 210ul;
        float d = float(*(device const half*)(blk + 208u));
        for (uint isub = 0u; isub < 8u; isub++) {
            uint tm = m0 + xr;
            if (tm < cnt) {
                float4 vx = *(device const float4*)(X + ulong(r0 + tm) * p.cols + ulong(b) * 256ul + isub * 32u + xc);
                *(threadgroup half4*)(sa + xr * 40u + xc) = half4(vx);
            } else {
                *(threadgroup half4*)(sa + xr * 40u + xc) = half4(0.0h);
            }
            if (n_ok) {
                uint half_blk = isub >> 2u;
                uint quad = isub & 3u;
                uint sc_idx = isub * 2u + (wc >> 4u);
                half ds = half(d * float(((device const char*)blk)[192u + sc_idx]));
                device const uchar* qlp = blk + half_blk * 64u + (quad & 1u) * 32u + wc;
                device const uchar* qhp = blk + 128u + half_blk * 32u + wc;
                uint qh_sh = quad * 2u;
                bool hi_ql = (quad >= 2u);
                #pragma unroll
                for (uint j = 0u; j < 8u; j++) {
                    uint ql4 = hi_ql ? (qlp[j] >> 4u) : (qlp[j] & 0x0Fu);
                    uint qh2 = (qhp[j] >> qh_sh) & 3u;
                    int q = int(ql4 | (qh2 << 4u)) - 32;
                    sb[(wc + j) * 72u + wr] = half(q) * ds;
                }
            } else {
                for (uint j = 0u; j < 8u; j++) sb[(wc + j) * 72u + wr] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1, b2, b3;
                simdgroup_load(a0, sa + sg_m * 40u + kk, 40);
                simdgroup_load(b0, sb + kk * 72u + sg_n + 0u, 72);
                simdgroup_load(b1, sb + kk * 72u + sg_n + 8u, 72);
                simdgroup_load(b2, sb + kk * 72u + sg_n + 16u, 72);
                simdgroup_load(b3, sb + kk * 72u + sg_n + 24u, 72);
                simdgroup_multiply_accumulate(c0, a0, b0, c0);
                simdgroup_multiply_accumulate(c1, a0, b1, c1);
                simdgroup_multiply_accumulate(c2, a0, b2, c2);
                simdgroup_multiply_accumulate(c3, a0, b3, c3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint half_n = 0u; half_n < 2u; half_n++) {
        if ((sg & 1u) == half_n) {
            simdgroup_store(c0, sc + sg_m * 36u + 0u, 36);
            simdgroup_store(c1, sc + sg_m * 36u + 8u, 36);
            simdgroup_store(c2, sc + sg_m * 36u + 16u, 36);
            simdgroup_store(c3, sc + sg_m * 36u + 24u, 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tm = m0 + xr;
        if (tm < cnt) {
            device float* yr = Y + ulong(r0 + tm) * p.rows;
            uint base_c = n0 + half_n * 32u + xc;
            if (base_c + 3u < p.rows) {
                *(device float4*)(yr + base_c) = *(threadgroup const float4*)(sc + xr * 36u + xc);
            } else {
                for (uint j = 0u; j < 4u; j++) {
                    if (base_c + j < p.rows) yr[base_c + j] = sc[xr * 36u + xc + j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Q4xSgBP { uint hidden; };
// Batched shared-expert gate on GPU: out[t] = sigmoid(dot(cur[t], gate_inp)).
kernel void q4x_shared_gate_b(device const float* cur [[buffer(0)]],
                              device const float* w [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant Q4xSgBP& p [[buffer(3)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]])
{
    device const float* xr = cur + ulong(tg) * p.hidden;
    float ss = 0.0f;
    if ((p.hidden & 3u) == 0u) {
        uint h4 = p.hidden >> 2u;
        device const float4* x4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)w;
        for (uint i = tid; i < h4; i += 256u) ss += dot(x4[i], w4[i]);
    } else {
        for (uint i = tid; i < p.hidden; i += 256u) ss += xr[i] * w[i];
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (tid % 32u == 0u) red[tid / 32u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; i++) tot += red[i];
        out[tg] = q4x_sigmoid(tot);
    }
}
"#;

// GQA head prep for gated full attention (Qwen3.5): see Op::HeadPrep.
#[cfg(target_os = "macos")]
const MSL_HEADPREP: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct HpP { uint pos; uint heads; uint kvh; uint hd; uint qkv_dim; float eps; };
inline float hp_norm_rope(
    device const float* src,
    device const float* w,
    device const float* fr,
    float eps,
    uint hd,
    uint pos,
    uint tid,
    uint nt,
    threadgroup float* red,
    threadgroup float* bc,
    threadgroup float* rowbuf)
{
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += nt) { float v = src[i]; rowbuf[i] = v; ss += v * v; }
    float sg = simd_sum(ss);
    if (tid % 32 == 0) red[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(hd) + eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    for (uint i = tid; i < hd; i += nt) rowbuf[i] *= inv * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // RoPE on the first 64 dims, rotate-half pairs (i, i + 32).
    if (tid < 32) {
        float ang = float(pos) * fr[tid];
        float sn = sin(ang), cs = cos(ang);
        float a = rowbuf[tid], bb = rowbuf[tid + 32];
        rowbuf[tid] = a * cs - bb * sn;
        rowbuf[tid + 32] = a * sn + bb * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 0.0f;
}
kernel void head_prep_g(
    device const float* qp [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* gate [[buffer(2)]],
    device const float* kk [[buffer(3)]],
    device const float* vv [[buffer(4)]],
    device float* kc [[buffer(5)]],
    device float* vc [[buffer(6)]],
    device const float* nq [[buffer(7)]],
    device const float* nk [[buffer(8)]],
    device const float* fr [[buffer(9)]],
    constant HpP& prm [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float red[8];
    threadgroup float bc[1];
    threadgroup float rowbuf[256];
    if (tg < prm.heads) {
        device const float* src = qp + ulong(tg) * 2 * prm.hd;
        hp_norm_rope(src, nq, fr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc, rowbuf);
        for (uint i = tid; i < prm.hd; i += nt) q[ulong(tg) * prm.hd + i] = rowbuf[i];
        for (uint i = tid; i < prm.hd; i += nt) gate[ulong(tg) * prm.hd + i] = src[prm.hd + i];
    } else {
        uint kvh = tg - prm.heads;
        device const float* src = kk + ulong(kvh) * prm.hd;
        hp_norm_rope(src, nk, fr, prm.eps, prm.hd, prm.pos, tid, nt, red, bc, rowbuf);
        ulong dst = ulong(prm.pos) * prm.qkv_dim + ulong(kvh) * prm.hd;
        for (uint i = tid; i < prm.hd; i += nt) kc[dst + i] = rowbuf[i];
        for (uint i = tid; i < prm.hd; i += nt) vc[dst + i] = vv[ulong(kvh) * prm.hd + i];
    }
}
"#;

// Small elementwise ops for the 122B graph (SwiGLU, gates, FMA, zero).
#[cfg(target_os = "macos")]
const MSL_SMALL2: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct N1P { uint n; };
kernel void silu_mul_g(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant N1P& prm [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) { float x = g[tid]; o[tid] = (x / (1.0f + exp(-x))) * u[tid]; }
}
kernel void silu_mul_oai_g(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant N1P& prm [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) {
        float x = min(g[tid], 7.0f);
        float y = clamp(u[tid], -7.0f, 7.0f);
        o[tid] = (x / (1.0f + exp(-1.702f * x))) * (y + 1.0f);
    }
}
kernel void gate_mul_g(
    device float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant N1P& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) x[tid] *= 1.0f / (1.0f + exp(-gate[tid]));
}
kernel void scale_sigmoid_g(
    device float* x [[buffer(0)]],
    device const float* logit [[buffer(1)]],
    constant N1P& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) x[tid] *= 1.0f / (1.0f + exp(-logit[0]));
}
struct FmaP { uint n; float s; };
kernel void fma_g(
    device float* x [[buffer(0)]],
    device const float* f [[buffer(1)]],
    constant FmaP& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) x[tid] += prm.s * f[tid];
}
kernel void zero_g(
    device float* x [[buffer(0)]],
    constant N1P& prm [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) x[tid] = 0.0f;
}
"#;

#[cfg(target_os = "macos")]
struct Pipes {
    q4v1: ComputePipelineState,
    q4v2: Option<ComputePipelineState>,
    q4v3: Option<ComputePipelineState>,
    q4v2r: Option<ComputePipelineState>,
    q4v2a: Option<ComputePipelineState>,
    attn_prep: Option<ComputePipelineState>,
    q6v1: ComputePipelineState,
    q6v2: Option<ComputePipelineState>,
    q6v2r: Option<ComputePipelineState>,
    q6v3: Option<ComputePipelineState>,
    q6v5: Option<ComputePipelineState>,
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
    mlxq4: Option<ComputePipelineState>,
    mlxq2: Option<ComputePipelineState>,
    mlxq2v2: Option<ComputePipelineState>,
    mlxq2v3: Option<ComputePipelineState>,
    mlxq2b: Option<ComputePipelineState>,
    attnb: Option<ComputePipelineState>,
    delta_conv: Option<ComputePipelineState>,
    delta_norm_qk: Option<ComputePipelineState>,
    delta_step: Option<ComputePipelineState>,
    delta_gnorm: Option<ComputePipelineState>,
    head_prep: Option<ComputePipelineState>,
    silu_mul: Option<ComputePipelineState>,
    silu_mul_oai: Option<ComputePipelineState>,
    gate_mul: Option<ComputePipelineState>,
    scale_sigmoid: Option<ComputePipelineState>,
    fma: Option<ComputePipelineState>,
    zero: Option<ComputePipelineState>,
    attn_f16: Option<ComputePipelineState>,
    attn_prep_f16: Option<ComputePipelineState>,
    copy_f16: Option<ComputePipelineState>,
    argmax_p1: Option<ComputePipelineState>,
    argmax_p2: Option<ComputePipelineState>,
    argmax_p2_slot: Option<ComputePipelineState>,
    embed_q6k: Option<ComputePipelineState>,
    tail_norm: Option<ComputePipelineState>,
    attn_v2: Option<ComputePipelineState>,
    attn_v2_f16: Option<ComputePipelineState>,
    prep_f16: Option<ComputePipelineState>,
    rms_b: Option<ComputePipelineState>,
    prep_b: Option<ComputePipelineState>,
    attn_v2_b: Option<ComputePipelineState>,
    chain_b: Option<ComputePipelineState>,
    tail_norm_b: Option<ComputePipelineState>,
    act_b: Option<ComputePipelineState>,
    embed_q6k_b: Option<ComputePipelineState>,
    embed_q4k: Option<ComputePipelineState>,
    embed_q4k_b: Option<ComputePipelineState>,
    embed_q5k: Option<ComputePipelineState>,
    embed_q5k_b: Option<ComputePipelineState>,
    embed_q8_0: Option<ComputePipelineState>,
    embed_q8_0_b: Option<ComputePipelineState>,
    embed_q4_0: Option<ComputePipelineState>,
    embed_q4_0_b: Option<ComputePipelineState>,
    embed_f16: Option<ComputePipelineState>,
    embed_f16_b: Option<ComputePipelineState>,
    embed_bf16: Option<ComputePipelineState>,
    embed_bf16_b: Option<ComputePipelineState>,
    argmax_p1_b: Option<ComputePipelineState>,
    argmax_p2_b: Option<ComputePipelineState>,
    std_prep: Option<ComputePipelineState>,
    std_prep_b: Option<ComputePipelineState>,
    std_prep_f16: Option<ComputePipelineState>,
    std_prep_b_f16: Option<ComputePipelineState>,
    std_prep_q8: Option<ComputePipelineState>,
    std_prep_b_q8: Option<ComputePipelineState>,
    res_norm: Option<ComputePipelineState>,
    res_norm_b: Option<ComputePipelineState>,
    add_bias: Option<ComputePipelineState>,
    add_bias_b: Option<ComputePipelineState>,
    silu_mul_b: Option<ComputePipelineState>,
    attn_splitk_p1: Option<ComputePipelineState>,
    attn_splitk_p1_f16: Option<ComputePipelineState>,
    attn_splitk_p1_q8: Option<ComputePipelineState>,
    attn_fa_p1: Option<ComputePipelineState>,
    attn_fa_p1_f16: Option<ComputePipelineState>,
    attn_fa3_p1: Option<ComputePipelineState>,
    attn_fa3_p1_f16: Option<ComputePipelineState>,
    attn_fa3_direct: Option<ComputePipelineState>,
    attn_fa3_direct_f16: Option<ComputePipelineState>,
    attn_splitk_p2: Option<ComputePipelineState>,
    attn_flash_b: Option<ComputePipelineState>,
    attn_flash_b_f16: Option<ComputePipelineState>,
    attn_flash_b_q8: Option<ComputePipelineState>,
    attn_flash_qt_f32: Option<ComputePipelineState>,
    attn_flash_qt_f16: Option<ComputePipelineState>,
    attn_flash_qt_q8: Option<ComputePipelineState>,
    attn_fa2_mma_f32_128: Option<ComputePipelineState>,
    attn_fa2_mma_f16_128: Option<ComputePipelineState>,
    attn_fa2_mma_q8_128: Option<ComputePipelineState>,
    attn_fa2_mma_f32_64: Option<ComputePipelineState>,
    attn_fa2_mma_f16_64: Option<ComputePipelineState>,
    attn_fa2_mma_q8_64: Option<ComputePipelineState>,
    f32_to_f16_t: Option<ComputePipelineState>,
    f32_to_f16_t2: Option<ComputePipelineState>,
    kv_shift_rope_f32: Option<ComputePipelineState>,
    kv_shift_rope_f16: Option<ComputePipelineState>,
    kv_shift_rope_q8: Option<ComputePipelineState>,
}

const MSL_STD_LLM: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct StdPrepP {
    uint hd;
    uint heads;
    uint kvh;
    uint qkv_dim;
    uint pos;
    uint has_nq;
    uint has_nk;
    uint rope_neox;
    float eps;
    uint q_stride;
    uint k_stride;
    uint v_stride;
    uint pos_offs; // 0 = sequential (pos + p); nonzero = 8x 4-bit offsets for tree-verify
    uint rope_hf;  // rope_dim / 2 (<= hd / 2); supports partial NeoX RoPE (e.g. Phi-4-mini: hd=128, rope_hf=48)
};

kernel void std_prep_g(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device const float* bv [[buffer(2)]],
    device float* kc [[buffer(3)]],
    device float* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant StdPrepP& prm [[buffer(8)]],
    uint grp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float red[8];
    threadgroup float bc[1];
    uint nsg = nt >> 5u;
    uint hf = prm.rope_hf;
    if (grp < prm.heads) {
        device float* row = bq + ulong(grp) * prm.hd;
        if (prm.has_nq) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[i], b = row[i + hf];
                row[i] = a * cs - b * sn;
                row[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[2u * i], b = row[2u * i + 1u];
                row[2u * i] = a * cs - b * sn;
                row[2u * i + 1u] = a * sn + b * cs;
            }
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(r) * prm.hd;
        device const float* vrow = bv + ulong(r) * prm.hd;
        if (prm.has_nk) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[i], b = krow[i + hf];
                krow[i] = a * cs - b * sn;
                krow[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[2u * i], b = krow[2u * i + 1u];
                krow[2u * i] = a * cs - b * sn;
                krow[2u * i + 1u] = a * sn + b * cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong kv_off = ulong(prm.pos) * ulong(prm.qkv_dim) + ulong(r) * prm.hd;
        device float* kslot = kc + kv_off;
        device float* vslot = vc + kv_off;
        for (uint i = tid; i < prm.hd; i += nt) {
            kslot[i] = krow[i];
            vslot[i] = vrow[i];
        }
    }
}

kernel void std_prep_g_b(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device const float* bv [[buffer(2)]],
    device float* kc [[buffer(3)]],
    device float* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant StdPrepP& prm [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint grp = tg.x;
    uint p = tg.y;
    uint tid = tid2.x, nt = nt2.x;
    uint rope_pos = prm.pos + ((prm.pos_offs == 0u) ? p : ((prm.pos_offs >> (p * 4u)) & 0xFu));
    uint kv_pos = prm.pos + p;
    threadgroup float red[8];
    threadgroup float bc[1];
    uint nsg = nt >> 5u;
    uint hf = prm.rope_hf;
    if (grp < prm.heads) {
        device float* row = bq + ulong(p) * ulong(prm.q_stride) + ulong(grp) * prm.hd;
        if (prm.has_nq) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[i], b = row[i + hf];
                row[i] = a * cs - b * sn;
                row[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[2u * i], b = row[2u * i + 1u];
                row[2u * i] = a * cs - b * sn;
                row[2u * i + 1u] = a * sn + b * cs;
            }
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(p) * ulong(prm.k_stride) + ulong(r) * prm.hd;
        device const float* vrow = bv + ulong(p) * ulong(prm.v_stride) + ulong(r) * prm.hd;
        if (prm.has_nk) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[i], b = krow[i + hf];
                krow[i] = a * cs - b * sn;
                krow[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[2u * i], b = krow[2u * i + 1u];
                krow[2u * i] = a * cs - b * sn;
                krow[2u * i + 1u] = a * sn + b * cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong kv_off = ulong(kv_pos) * ulong(prm.qkv_dim) + ulong(r) * prm.hd;
        device float* kslot = kc + kv_off;
        device float* vslot = vc + kv_off;
        for (uint i = tid; i < prm.hd; i += nt) {
            kslot[i] = krow[i];
            vslot[i] = vrow[i];
        }
    }
}

kernel void std_prep_g_f16(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device const float* bv [[buffer(2)]],
    device half* kc [[buffer(3)]],
    device half* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant StdPrepP& prm [[buffer(8)]],
    uint grp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float red[8];
    threadgroup float bc[1];
    uint nsg = nt >> 5u;
    uint hf = prm.rope_hf;
    if (grp < prm.heads) {
        device float* row = bq + ulong(grp) * prm.hd;
        if (prm.has_nq) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[i], b = row[i + hf];
                row[i] = a * cs - b * sn;
                row[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[2u * i], b = row[2u * i + 1u];
                row[2u * i] = a * cs - b * sn;
                row[2u * i + 1u] = a * sn + b * cs;
            }
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(r) * prm.hd;
        device const float* vrow = bv + ulong(r) * prm.hd;
        if (prm.has_nk) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[i], b = krow[i + hf];
                krow[i] = a * cs - b * sn;
                krow[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[2u * i], b = krow[2u * i + 1u];
                krow[2u * i] = a * cs - b * sn;
                krow[2u * i + 1u] = a * sn + b * cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong kv_off = ulong(prm.pos) * ulong(prm.qkv_dim) + ulong(r) * prm.hd;
        device half* kslot = kc + kv_off;
        device half* vslot = vc + kv_off;
        for (uint i = tid; i < prm.hd; i += nt) {
            kslot[i] = half(krow[i]);
            vslot[i] = half(vrow[i]);
        }
    }
}

kernel void std_prep_g_b_f16(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device const float* bv [[buffer(2)]],
    device half* kc [[buffer(3)]],
    device half* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant StdPrepP& prm [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint grp = tg.x;
    uint p = tg.y;
    uint tid = tid2.x, nt = nt2.x;
    uint rope_pos = prm.pos + ((prm.pos_offs == 0u) ? p : ((prm.pos_offs >> (p * 4u)) & 0xFu));
    uint kv_pos = prm.pos + p;
    threadgroup float red[8];
    threadgroup float bc[1];
    uint nsg = nt >> 5u;
    uint hf = prm.rope_hf;
    if (grp < prm.heads) {
        device float* row = bq + ulong(p) * ulong(prm.q_stride) + ulong(grp) * prm.hd;
        if (prm.has_nq) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[i], b = row[i + hf];
                row[i] = a * cs - b * sn;
                row[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[2u * i], b = row[2u * i + 1u];
                row[2u * i] = a * cs - b * sn;
                row[2u * i + 1u] = a * sn + b * cs;
            }
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(p) * ulong(prm.k_stride) + ulong(r) * prm.hd;
        device const float* vrow = bv + ulong(p) * ulong(prm.v_stride) + ulong(r) * prm.hd;
        if (prm.has_nk) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
            float sg = simd_sum(ss);
            if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[i], b = krow[i + hf];
                krow[i] = a * cs - b * sn;
                krow[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[2u * i], b = krow[2u * i + 1u];
                krow[2u * i] = a * cs - b * sn;
                krow[2u * i + 1u] = a * sn + b * cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong kv_off = ulong(kv_pos) * ulong(prm.qkv_dim) + ulong(r) * prm.hd;
        device half* kslot = kc + kv_off;
        device half* vslot = vc + kv_off;
        for (uint i = tid; i < prm.hd; i += nt) {
            kslot[i] = half(krow[i]);
            vslot[i] = half(vrow[i]);
        }
    }
}

kernel void std_prep_g_q8(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device const float* bv [[buffer(2)]],
    device uchar* kc [[buffer(3)]],
    device uchar* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant StdPrepP& prm [[buffer(8)]],
    uint grp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float red[8];
    threadgroup float bc[1];
    uint nsg = nt >> 5u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hf = prm.rope_hf;
    if (grp < prm.heads) {
        device float* row = bq + ulong(grp) * prm.hd;
        if (prm.has_nq) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
            float sgs = simd_sum(ss);
            if (lane == 0u) red[sg] = sgs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[i], b = row[i + hf];
                row[i] = a * cs - b * sn;
                row[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[2u * i], b = row[2u * i + 1u];
                row[2u * i] = a * cs - b * sn;
                row[2u * i + 1u] = a * sn + b * cs;
            }
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(r) * prm.hd;
        device const float* vrow = bv + ulong(r) * prm.hd;
        if (prm.has_nk) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
            float sgs = simd_sum(ss);
            if (lane == 0u) red[sg] = sgs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[i], b = krow[i + hf];
                krow[i] = a * cs - b * sn;
                krow[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(prm.pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[2u * i], b = krow[2u * i + 1u];
                krow[2u * i] = a * cs - b * sn;
                krow[2u * i + 1u] = a * sn + b * cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nblk = prm.hd >> 5u;
        ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul;
        ulong head_bytes = ulong(nblk) * 36ul;
        ulong kv_byte_off = ulong(prm.pos) * row_bytes + ulong(r) * head_bytes;
        for (uint b = sg; b < nblk; b += nsg) {
            float kv = krow[b * 32u + lane];
            float amax_k = simd_max(fabs(kv));
            float dk = amax_k / 127.0f;
            float idk = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
            device uchar* kb = kc + kv_byte_off + ulong(b) * 36ul;
            if (lane == 0u) *(device float*)kb = dk;
            ((device char*)(kb + 4u))[lane] = char(clamp(rint(kv * idk), -127.0f, 127.0f));

            float vv = vrow[b * 32u + lane];
            float amax_v = simd_max(fabs(vv));
            float dv = amax_v / 127.0f;
            float idv = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;
            device uchar* vb = vc + kv_byte_off + ulong(b) * 36ul;
            if (lane == 0u) *(device float*)vb = dv;
            ((device char*)(vb + 4u))[lane] = char(clamp(rint(vv * idv), -127.0f, 127.0f));
        }
    }
}

kernel void std_prep_g_b_q8(
    device float* bq [[buffer(0)]],
    device float* bk [[buffer(1)]],
    device const float* bv [[buffer(2)]],
    device uchar* kc [[buffer(3)]],
    device uchar* vc [[buffer(4)]],
    device const float* nq [[buffer(5)]],
    device const float* nk [[buffer(6)]],
    device const float* fr [[buffer(7)]],
    constant StdPrepP& prm [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint grp = tg.x;
    uint p = tg.y;
    uint tid = tid2.x, nt = nt2.x;
    uint rope_pos = prm.pos + ((prm.pos_offs == 0u) ? p : ((prm.pos_offs >> (p * 4u)) & 0xFu));
    uint kv_pos = prm.pos + p;
    threadgroup float red[8];
    threadgroup float bc[1];
    uint nsg = nt >> 5u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hf = prm.rope_hf;
    if (grp < prm.heads) {
        device float* row = bq + ulong(p) * ulong(prm.q_stride) + ulong(grp) * prm.hd;
        if (prm.has_nq) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += row[i] * row[i];
            float sgs = simd_sum(ss);
            if (lane == 0u) red[sg] = sgs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) row[i] = row[i] * inv * nq[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[i], b = row[i + hf];
                row[i] = a * cs - b * sn;
                row[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = row[2u * i], b = row[2u * i + 1u];
                row[2u * i] = a * cs - b * sn;
                row[2u * i + 1u] = a * sn + b * cs;
            }
        }
    } else {
        uint r = grp - prm.heads;
        device float* krow = bk + ulong(p) * ulong(prm.k_stride) + ulong(r) * prm.hd;
        device const float* vrow = bv + ulong(p) * ulong(prm.v_stride) + ulong(r) * prm.hd;
        if (prm.has_nk) {
            float ss = 0.0f;
            for (uint i = tid; i < prm.hd; i += nt) ss += krow[i] * krow[i];
            float sgs = simd_sum(ss);
            if (lane == 0u) red[sg] = sgs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < nsg; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.hd) + prm.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = bc[0];
            for (uint i = tid; i < prm.hd; i += nt) krow[i] = krow[i] * inv * nk[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (prm.rope_neox) {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[i], b = krow[i + hf];
                krow[i] = a * cs - b * sn;
                krow[i + hf] = a * sn + b * cs;
            }
        } else {
            for (uint i = tid; i < hf; i += nt) {
                float ang = float(rope_pos) * fr[i];
                float sn = sin(ang), cs = cos(ang);
                float a = krow[2u * i], b = krow[2u * i + 1u];
                krow[2u * i] = a * cs - b * sn;
                krow[2u * i + 1u] = a * sn + b * cs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nblk = prm.hd >> 5u;
        ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul;
        ulong head_bytes = ulong(nblk) * 36ul;
        ulong kv_byte_off = ulong(kv_pos) * row_bytes + ulong(r) * head_bytes;
        for (uint b = sg; b < nblk; b += nsg) {
            float kv = krow[b * 32u + lane];
            float amax_k = simd_max(fabs(kv));
            float dk = amax_k / 127.0f;
            float idk = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
            device uchar* kb = kc + kv_byte_off + ulong(b) * 36ul;
            if (lane == 0u) *(device float*)kb = dk;
            ((device char*)(kb + 4u))[lane] = char(clamp(rint(kv * idk), -127.0f, 127.0f));

            float vv = vrow[b * 32u + lane];
            float amax_v = simd_max(fabs(vv));
            float dv = amax_v / 127.0f;
            float idv = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;
            device uchar* vb = vc + kv_byte_off + ulong(b) * 36ul;
            if (lane == 0u) *(device float*)vb = dv;
            ((device char*)(vb + 4u))[lane] = char(clamp(rint(vv * idv), -127.0f, 127.0f));
        }
    }
}

struct ResNormP { uint n; float eps; };

kernel void res_norm_g(
    device const float* bf [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device float* bh [[buffer(2)]],
    device const float* wn [[buffer(3)]],
    constant ResNormP& prm [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float red[8];
    threadgroup float bc[1];
    uint n4 = prm.n >> 2u;
    if ((prm.n & 3u) == 0u && n4 <= 4096u) {
        device const float4* bf4 = (device const float4*)bf;
        device float4* bx4 = (device float4*)bx;
        device float4* bh4 = (device float4*)bh;
        device const float4* wn4 = (device const float4*)wn;
        float4 reg[16];
        float ss = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < n4; i += nt, k++) {
            float4 v = bx4[i] + bf4[i];
            bx4[i] = v;
            reg[k] = v;
            ss += dot(v, v);
        }
        float sg = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        k = 0u;
        for (uint i = tid; i < n4; i += nt, k++) {
            bh4[i] = reg[k] * inv * wn4[i];
        }
    } else {
        float ss = 0.0f;
        for (uint i = tid; i < prm.n; i += nt) {
            float v = bx[i] + bf[i];
            bx[i] = v;
            ss += v * v;
        }
        float sg = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        for (uint i = tid; i < prm.n; i += nt) bh[i] = bx[i] * inv * wn[i];
    }
}

kernel void res_norm_g_b(
    device const float* bf [[buffer(0)]],
    device float* bx [[buffer(1)]],
    device float* bh [[buffer(2)]],
    device const float* wn [[buffer(3)]],
    constant ResNormP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, nt = nt2.x;
    ulong off = ulong(tg.y) * ulong(prm.n);
    device const float* bfp = bf + off;
    device float* bxp = bx + off;
    device float* bhp = bh + off;
    threadgroup float red[8];
    threadgroup float bc[1];
    uint n4 = prm.n >> 2u;
    if ((prm.n & 3u) == 0u && n4 <= 4096u) {
        device const float4* bf4 = (device const float4*)bfp;
        device float4* bx4 = (device float4*)bxp;
        device float4* bh4 = (device float4*)bhp;
        device const float4* wn4 = (device const float4*)wn;
        float4 reg[16];
        float ss = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < n4; i += nt, k++) {
            float4 v = bx4[i] + bf4[i];
            bx4[i] = v;
            reg[k] = v;
            ss += dot(v, v);
        }
        float sg = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        k = 0u;
        for (uint i = tid; i < n4; i += nt, k++) {
            bh4[i] = reg[k] * inv * wn4[i];
        }
    } else {
        float ss = 0.0f;
        for (uint i = tid; i < prm.n; i += nt) {
            float v = bxp[i] + bfp[i];
            bxp[i] = v;
            ss += v * v;
        }
        float sg = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = bc[0];
        for (uint i = tid; i < prm.n; i += nt) bhp[i] = bxp[i] * inv * wn[i];
    }
}

struct BiasP { uint n; };
kernel void add_bias_g(
    device float* v [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant BiasP& prm [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < prm.n) v[tid] += b[tid];
}

kernel void add_bias_g_b(
    device float* v [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant BiasP& prm [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x < prm.n) v[ulong(gid.y) * ulong(prm.n) + gid.x] += b[gid.x];
}

struct SiluBP {
    uint n;
    uint gu_stride;
};

kernel void silu_mul_g_b(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant SiluBP& prm [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x * 4u;
    ulong in_base = ulong(gid.y) * ulong(prm.gu_stride);
    ulong out_base = ulong(gid.y) * ulong(prm.n);
    if (i + 3u < prm.n) {
        float4 x = *(device const float4*)(g + in_base + i);
        float4 uv = *(device const float4*)(u + in_base + i);
        *(device float4*)(o + out_base + i) = (x / (1.0f + exp(-x))) * uv;
    } else {
        for (uint j = i; j < prm.n && j < i + 4u; j++) {
            float x = g[in_base + j];
            o[out_base + j] = (x / (1.0f + exp(-x))) * u[in_base + j];
        }
    }
}
"#;

const MSL_FLASH_ATTN: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct SplitKP {
    uint hd;
    uint qkv_dim;
    uint group;
    uint npos;
    uint pos;
    uint win;
    float scale;
    uint n_splits;
    uint nsg;
    uint has_sink;
};

struct AttnFlashBP {
    uint hd;
    uint qkv_dim;
    uint group;
    uint start_pos;
    uint win;
    float scale;
    uint q_stride;
    uint out_stride;
    uint k_batch;
    uint tree_mask_lo;
    uint tree_mask_hi;
    uint _pad;
};

kernel void attn_splitk_p1(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    device const float* sinks [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    if (p_beg >= p_end) {
        if (tid == 0u) ml_out[slot] = (prm.has_sink != 0u && sp == 0u) ? float2(sinks[head], 1.0f) : float2(-1e30f, 0.0f);
        if (tid < prm.hd) o_out[ulong(slot) * prm.hd + tid] = 0.0f;
        if (tid + 256u < prm.hd) o_out[ulong(slot) * prm.hd + tid + 256u] = 0.0f;
        return;
    }
    threadgroup float qsh[512];
    threadgroup float scores[64];
    threadgroup float red[2];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(head) * prm.hd;
    if (tid < prm.hd) qsh[tid] = qs[tid];
    if (tid + 256u < prm.hd) qsh[tid + 256u] = qs[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hd4 = prm.hd >> 2u;
    const uint kvh_off = kvh_i * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.has_sink != 0u && sp == 0u) { cur_m = sinks[head]; cur_l = 1.0f; }
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint base = p_beg; base < p_end; base += 64u) {
        uint tlen = min(64u, p_end - base);
        for (uint t = sg; t < tlen; t += prm.nsg) {
            device const float4* ks4 = (device const float4*)(kc + ulong(base + t) * qstride + kvh_off);
            threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
            float s = 0.0f;
            for (uint i = lane; i < hd4; i += 32u) s += dot(qs4[i], ks4[i]);
            float tot = simd_sum(s);
            if (lane == 0u) scores[t] = tot * prm.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tv = (tid < tlen) ? scores[tid] : -1e30f;
        float sm = simd_max(tv);
        if (lane == 0u && sg < 2u) red[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(red[0], red[1]);
        float new_m = max(cur_m, tile_m);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f;

        float wv = (tid < tlen) ? exp(scores[tid] - new_m) : 0.0f;
        if (tid < tlen) scores[tid] = wv;
        float sl = simd_sum(wv);
        // ROUND12 fix: all threads must finish reading red[] for
        // tile_m before lane 0 overwrites it with the tile_l partials
        // (missing barrier = the batched-flash nondeterminism).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && sg < 2u) red[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = red[0] + red[1];
        cur_l = cur_l * alpha + tile_l;
        cur_m = new_m;

        if (tid < prm.hd) {
            device const float* vp = vc + ulong(base) * qstride + kvh_off + tid;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint t = 0u;
            for (; t + 3u < tlen; t += 4u) {
                a0 += scores[t]      * vp[ulong(t) * qstride];
                a1 += scores[t + 1u] * vp[ulong(t + 1u) * qstride];
                a2 += scores[t + 2u] * vp[ulong(t + 2u) * qstride];
                a3 += scores[t + 3u] * vp[ulong(t + 3u) * qstride];
            }
            float sumv = (a0 + a1) + (a2 + a3);
            for (; t < tlen; t++) sumv += scores[t] * vp[ulong(t) * qstride];
            acc0 = acc0 * alpha + sumv;
        }
        if (tid + 256u < prm.hd) {
            device const float* vp = vc + ulong(base) * qstride + kvh_off + tid + 256u;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) sumv += scores[t] * vp[ulong(t) * qstride];
            acc1 = acc1 * alpha + sumv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) ml_out[slot] = float2(cur_m, cur_l);
    if (tid < prm.hd) o_out[ulong(slot) * prm.hd + tid] = acc0;
    if (tid + 256u < prm.hd) o_out[ulong(slot) * prm.hd + tid + 256u] = acc1;
}

kernel void attn_splitk_p1_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    device const float* sinks [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    if (p_beg >= p_end) {
        if (tid == 0u) ml_out[slot] = (prm.has_sink != 0u && sp == 0u) ? float2(sinks[head], 1.0f) : float2(-1e30f, 0.0f);
        if (tid < prm.hd) o_out[ulong(slot) * prm.hd + tid] = 0.0f;
        if (tid + 256u < prm.hd) o_out[ulong(slot) * prm.hd + tid + 256u] = 0.0f;
        return;
    }
    threadgroup float qsh[512];
    threadgroup float scores[64];
    threadgroup float red[2];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(head) * prm.hd;
    if (tid < prm.hd) qsh[tid] = qs[tid];
    if (tid + 256u < prm.hd) qsh[tid + 256u] = qs[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hd4 = prm.hd >> 2u;
    const uint kvh_off = kvh_i * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.has_sink != 0u && sp == 0u) { cur_m = sinks[head]; cur_l = 1.0f; }
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint base = p_beg; base < p_end; base += 64u) {
        uint tlen = min(64u, p_end - base);
        for (uint t = sg; t < tlen; t += 8u) {
            device const half4* ks4 = (device const half4*)(kc + ulong(base + t) * qstride + kvh_off);
            threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
            float s = 0.0f;
            for (uint i = lane; i < hd4; i += 32u) s += dot(qs4[i], float4(ks4[i]));
            float tot = simd_sum(s);
            if (lane == 0u) scores[t] = tot * prm.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tv = (tid < tlen) ? scores[tid] : -1e30f;
        float sm = simd_max(tv);
        if (lane == 0u && sg < 2u) red[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(red[0], red[1]);
        float new_m = max(cur_m, tile_m);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f;

        float wv = (tid < tlen) ? exp(scores[tid] - new_m) : 0.0f;
        if (tid < tlen) scores[tid] = wv;
        float sl = simd_sum(wv);
        // ROUND12 fix: all threads must finish reading red[] for
        // tile_m before lane 0 overwrites it with the tile_l partials
        // (missing barrier = the batched-flash nondeterminism).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && sg < 2u) red[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = red[0] + red[1];
        cur_l = cur_l * alpha + tile_l;
        cur_m = new_m;

        if (tid < prm.hd) {
            device const half* vp = vc + ulong(base) * qstride + kvh_off + tid;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint t = 0u;
            for (; t + 3u < tlen; t += 4u) {
                a0 += scores[t]      * float(vp[ulong(t) * qstride]);
                a1 += scores[t + 1u] * float(vp[ulong(t + 1u) * qstride]);
                a2 += scores[t + 2u] * float(vp[ulong(t + 2u) * qstride]);
                a3 += scores[t + 3u] * float(vp[ulong(t + 3u) * qstride]);
            }
            float sumv = (a0 + a1) + (a2 + a3);
            for (; t < tlen; t++) sumv += scores[t] * float(vp[ulong(t) * qstride]);
            acc0 = acc0 * alpha + sumv;
        }
        if (tid + 256u < prm.hd) {
            device const half* vp = vc + ulong(base) * qstride + kvh_off + tid + 256u;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) sumv += scores[t] * float(vp[ulong(t) * qstride]);
            acc1 = acc1 * alpha + sumv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) ml_out[slot] = float2(cur_m, cur_l);
    if (tid < prm.hd) o_out[ulong(slot) * prm.hd + tid] = acc0;
    if (tid + 256u < prm.hd) o_out[ulong(slot) * prm.hd + tid + 256u] = acc1;
}

kernel void attn_splitk_p2(
    device const float2* ml_in [[buffer(0)]],
    device const float* o_in [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SplitKP& prm [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float ws[16];
    threadgroup float inv_l[1];
    uint base_slot = head * prm.n_splits;
    if (tid == 0u) {
        float mg = -1e30f;
        for (uint s = 0u; s < prm.n_splits; s++) {
            float2 ml = ml_in[base_slot + s];
            if (ml.y > 0.0f) mg = max(mg, ml.x);
        }
        float lg = 0.0f;
        for (uint s = 0u; s < prm.n_splits; s++) {
            float2 ml = ml_in[base_slot + s];
            float w = (ml.y > 0.0f) ? exp(ml.x - mg) : 0.0f;
            ws[s] = w;
            lg += ml.y * w;
        }
        inv_l[0] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float il = inv_l[0];
    for (uint d = tid; d < prm.hd; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < prm.n_splits; s++) {
            float w = ws[s];
            if (w > 0.0f) acc += o_in[ulong(base_slot + s) * prm.hd + d] * w;
        }
        out[ulong(head) * prm.hd + d] = acc * il;
    }
}

kernel void attn_flash_b(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnFlashBP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, bp = tg.y, tid = tid2.x;
    ulong tmask_all = ulong(prm.tree_mask_lo) | (ulong(prm.tree_mask_hi) << 32ul);
    bool use_tree = (tmask_all != 0ul);
    uint bp_mask = use_tree ? uint((tmask_all >> (bp * 8u)) & 0xFFul) : 0u;
    uint cur_pos = prm.start_pos + bp;
    uint npos = use_tree ? (prm.start_pos + prm.k_batch) : (cur_pos + 1u);
    uint win_start = (prm.win != 0u && cur_pos + 1u > prm.win) ? (cur_pos + 1u - prm.win) : 0u;

    threadgroup float qsh[512];
    threadgroup float scores[64];
    threadgroup float red[2];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(bp) * prm.q_stride + ulong(head) * prm.hd;
    if (tid < prm.hd) qsh[tid] = qs[tid];
    if (tid + 256u < prm.hd) qsh[tid + 256u] = qs[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hd4 = prm.hd >> 2u;
    const uint kvh_off = kvh_i * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    float cur_m = -1e30f, cur_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint base = win_start; base < npos; base += 64u) {
        uint tlen = min(64u, npos - base);
        for (uint t = sg; t < tlen; t += 8u) {
            uint p = base + t;
            bool ok = true;
            if (use_tree && p >= prm.start_pos) {
                uint rel = p - prm.start_pos;
                ok = ((bp_mask >> rel) & 1u) != 0u;
            }
            if (!ok) {
                if (lane == 0u) scores[t] = -1e30f;
                continue;
            }
            device const float4* ks4 = (device const float4*)(kc + ulong(p) * qstride + kvh_off);
            threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
            float s = 0.0f;
            for (uint i = lane; i < hd4; i += 32u) s += dot(qs4[i], ks4[i]);
            float tot = simd_sum(s);
            if (lane == 0u) scores[t] = tot * prm.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tv = (tid < tlen) ? scores[tid] : -1e30f;
        float sm = simd_max(tv);
        if (lane == 0u && sg < 2u) red[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(red[0], red[1]);
        float new_m = max(cur_m, tile_m);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f;

        float wv = (tid < tlen && scores[tid] > -1e29f) ? exp(scores[tid] - new_m) : 0.0f;
        if (tid < tlen) scores[tid] = wv;
        float sl = simd_sum(wv);
        // ROUND12 fix: all threads must finish reading red[] for
        // tile_m before lane 0 overwrites it with the tile_l partials
        // (missing barrier = the batched-flash nondeterminism).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && sg < 2u) red[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = red[0] + red[1];
        cur_l = cur_l * alpha + tile_l;
        cur_m = new_m;

        if (tid < prm.hd) {
            device const float* vp = vc + ulong(base) * qstride + kvh_off + tid;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint t = 0u;
            for (; t + 3u < tlen; t += 4u) {
                a0 += scores[t]      * vp[ulong(t) * qstride];
                a1 += scores[t + 1u] * vp[ulong(t + 1u) * qstride];
                a2 += scores[t + 2u] * vp[ulong(t + 2u) * qstride];
                a3 += scores[t + 3u] * vp[ulong(t + 3u) * qstride];
            }
            float sumv = (a0 + a1) + (a2 + a3);
            for (; t < tlen; t++) sumv += scores[t] * vp[ulong(t) * qstride];
            acc0 = acc0 * alpha + sumv;
        }
        if (tid + 256u < prm.hd) {
            device const float* vp = vc + ulong(base) * qstride + kvh_off + tid + 256u;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) sumv += scores[t] * vp[ulong(t) * qstride];
            acc1 = acc1 * alpha + sumv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (cur_l > 0.0f) ? (1.0f / cur_l) : 0.0f;
    device float* os = out + ulong(bp) * prm.out_stride + ulong(head) * prm.hd;
    if (tid < prm.hd) os[tid] = acc0 * inv_l;
    if (tid + 256u < prm.hd) os[tid + 256u] = acc1 * inv_l;
}

kernel void attn_flash_b_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnFlashBP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, bp = tg.y, tid = tid2.x;
    ulong tmask_all = ulong(prm.tree_mask_lo) | (ulong(prm.tree_mask_hi) << 32ul);
    bool use_tree = (tmask_all != 0ul);
    uint bp_mask = use_tree ? uint((tmask_all >> (bp * 8u)) & 0xFFul) : 0u;
    uint cur_pos = prm.start_pos + bp;
    uint npos = use_tree ? (prm.start_pos + prm.k_batch) : (cur_pos + 1u);
    uint win_start = (prm.win != 0u && cur_pos + 1u > prm.win) ? (cur_pos + 1u - prm.win) : 0u;

    threadgroup float qsh[512];
    threadgroup float scores[64];
    threadgroup float red[2];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(bp) * prm.q_stride + ulong(head) * prm.hd;
    if (tid < prm.hd) qsh[tid] = qs[tid];
    if (tid + 256u < prm.hd) qsh[tid + 256u] = qs[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hd4 = prm.hd >> 2u;
    const uint kvh_off = kvh_i * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    float cur_m = -1e30f, cur_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint base = win_start; base < npos; base += 64u) {
        uint tlen = min(64u, npos - base);
        for (uint t = sg; t < tlen; t += 8u) {
            uint p = base + t;
            bool ok = true;
            if (use_tree && p >= prm.start_pos) {
                uint rel = p - prm.start_pos;
                ok = ((bp_mask >> rel) & 1u) != 0u;
            }
            if (!ok) {
                if (lane == 0u) scores[t] = -1e30f;
                continue;
            }
            device const half4* ks4 = (device const half4*)(kc + ulong(p) * qstride + kvh_off);
            threadgroup const float4* qs4 = (threadgroup const float4*)qsh;
            float s = 0.0f;
            for (uint i = lane; i < hd4; i += 32u) s += dot(qs4[i], float4(ks4[i]));
            float tot = simd_sum(s);
            if (lane == 0u) scores[t] = tot * prm.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tv = (tid < tlen) ? scores[tid] : -1e30f;
        float sm = simd_max(tv);
        if (lane == 0u && sg < 2u) red[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(red[0], red[1]);
        float new_m = max(cur_m, tile_m);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f;

        float wv = (tid < tlen && scores[tid] > -1e29f) ? exp(scores[tid] - new_m) : 0.0f;
        if (tid < tlen) scores[tid] = wv;
        float sl = simd_sum(wv);
        // ROUND12 fix: all threads must finish reading red[] for
        // tile_m before lane 0 overwrites it with the tile_l partials
        // (missing barrier = the batched-flash nondeterminism).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && sg < 2u) red[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = red[0] + red[1];
        cur_l = cur_l * alpha + tile_l;
        cur_m = new_m;

        if (tid < prm.hd) {
            device const half* vp = vc + ulong(base) * qstride + kvh_off + tid;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint t = 0u;
            for (; t + 3u < tlen; t += 4u) {
                a0 += scores[t]      * float(vp[ulong(t) * qstride]);
                a1 += scores[t + 1u] * float(vp[ulong(t + 1u) * qstride]);
                a2 += scores[t + 2u] * float(vp[ulong(t + 2u) * qstride]);
                a3 += scores[t + 3u] * float(vp[ulong(t + 3u) * qstride]);
            }
            float sumv = (a0 + a1) + (a2 + a3);
            for (; t < tlen; t++) sumv += scores[t] * float(vp[ulong(t) * qstride]);
            acc0 = acc0 * alpha + sumv;
        }
        if (tid + 256u < prm.hd) {
            device const half* vp = vc + ulong(base) * qstride + kvh_off + tid + 256u;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) sumv += scores[t] * float(vp[ulong(t) * qstride]);
            acc1 = acc1 * alpha + sumv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (cur_l > 0.0f) ? (1.0f / cur_l) : 0.0f;
    device float* os = out + ulong(bp) * prm.out_stride + ulong(head) * prm.hd;
    if (tid < prm.hd) os[tid] = acc0 * inv_l;
    if (tid + 256u < prm.hd) os[tid + 256u] = acc1 * inv_l;
}


// PHASE21: fused flash-style decode attention (KL-class config,
// UNDERKEEL_FA_DECODE). One simdgroup per (head, split); each lane
// owns hd/32 contiguous dims; K/V rows stream coalesced, one
// position at a time, under an online (streaming) softmax — no
// tile barriers, no score materialization, no per-position
// threadgroup traffic. Writes the SAME partial contract as
// attn_splitk_p1 (ml = (m, l); o = unnormalized acc per
// (head, split) slot) so attn_splitk_p2 merges it unchanged.
// Accumulation order differs from split-K by design: this path is
// KL-class, never bit-exact, and exists only behind the Phase 21
// gate (fagate). hd must be divisible by 32 (encoder-gated).
kernel void attn_fa_p1(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    uint kvh_i = head / prm.group;
    const ulong kvh_off = ulong(kvh_i) * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.hd == 128u) {
        // Fast path (the campaign models): 4 dims/lane, float4 rows.
        float4 qv = *(device const float4*)(q + ulong(head) * prm.hd + lane * 4u);
        float4 acc = float4(0.0f);
        for (uint p = p_beg; p < p_end; p++) {
            ulong ro = ulong(p) * qstride + kvh_off + lane * 4u;
            float4 k4 = *(device const float4*)(kc + ro);
            float s = simd_sum(dot(qv, k4)) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            float4 v4 = *(device const float4*)(vc + ro);
            acc = acc * alpha + w * v4;
        }
        if (lane == 0u) ml_out[slot] = float2(cur_m, cur_l);
        *(device float4*)(o_out + ulong(slot) * prm.hd + lane * 4u) = acc;
        return;
    }
    const uint D = prm.hd >> 5u;
    const uint d0 = lane * D;
    float qv[16];
    float acc[16];
    device const float* qs = q + ulong(head) * prm.hd + d0;
    for (uint j = 0u; j < D; j++) { qv[j] = qs[j]; acc[j] = 0.0f; }
    for (uint p = p_beg; p < p_end; p++) {
        ulong ro = ulong(p) * qstride + kvh_off + d0;
        device const float* kp = kc + ro;
        float s = 0.0f;
        for (uint j = 0u; j < D; j++) s += qv[j] * kp[j];
        s = simd_sum(s) * prm.scale;
        float nm = max(cur_m, s);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
        float w = exp(s - nm);
        cur_l = cur_l * alpha + w;
        cur_m = nm;
        device const float* vp = vc + ro;
        for (uint j = 0u; j < D; j++) acc[j] = acc[j] * alpha + w * vp[j];
    }
    if (lane == 0u) ml_out[slot] = float2(cur_m, cur_l);
    device float* os = o_out + ulong(slot) * prm.hd + d0;
    for (uint j = 0u; j < D; j++) os[j] = acc[j];
}

kernel void attn_fa_p1_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    uint kvh_i = head / prm.group;
    const ulong kvh_off = ulong(kvh_i) * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.hd == 128u) {
        float4 qv = *(device const float4*)(q + ulong(head) * prm.hd + lane * 4u);
        float4 acc = float4(0.0f);
        for (uint p = p_beg; p < p_end; p++) {
            ulong ro = ulong(p) * qstride + kvh_off + lane * 4u;
            float4 k4 = float4(*(device const half4*)(kc + ro));
            float s = simd_sum(dot(qv, k4)) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            float4 v4 = float4(*(device const half4*)(vc + ro));
            acc = acc * alpha + w * v4;
        }
        if (lane == 0u) ml_out[slot] = float2(cur_m, cur_l);
        *(device float4*)(o_out + ulong(slot) * prm.hd + lane * 4u) = acc;
        return;
    }
    const uint D = prm.hd >> 5u;
    const uint d0 = lane * D;
    float qv[16];
    float acc[16];
    device const float* qs = q + ulong(head) * prm.hd + d0;
    for (uint j = 0u; j < D; j++) { qv[j] = qs[j]; acc[j] = 0.0f; }
    for (uint p = p_beg; p < p_end; p++) {
        ulong ro = ulong(p) * qstride + kvh_off + d0;
        device const half* kp = kc + ro;
        float s = 0.0f;
        for (uint j = 0u; j < D; j++) s += qv[j] * float(kp[j]);
        s = simd_sum(s) * prm.scale;
        float nm = max(cur_m, s);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
        float w = exp(s - nm);
        cur_l = cur_l * alpha + w;
        cur_m = nm;
        device const half* vp = vc + ro;
        for (uint j = 0u; j < D; j++) acc[j] = acc[j] * alpha + w * float(vp[j]);
    }
    if (lane == 0u) ml_out[slot] = float2(cur_m, cur_l);
    device float* os = o_out + ulong(slot) * prm.hd + d0;
    for (uint j = 0u; j < D; j++) os[j] = acc[j];
}

// PHASE22: FA decode v3 — stock split-K p1's parallel shape
// (nsg simdgroups per (head, split) threadgroup) carrying
// per-simdgroup ONLINE softmax state, no score materialization.
// Simdgroup sg streams positions p_beg+sg, +nsg, ... of the
// split chunk through the v1 online loop (chain = chunk/nsg;
// nsg x v1's simdgroups in flight); at chunk end the nsg
// per-simdgroup (m, l, acc) triples merge in threadgroup memory
// with the same log-sum-exp reweighting attn_splitk_p2 performs
// across splits, and the merged triple lands in the SAME
// (head, split) partial slot, so p2 merges it unchanged.
// KL-class (accumulation order), fagate-gated. Encoder-gated to
// hd%32==0 && hd<=256; Q8 KV keeps split-K.
kernel void attn_fa3_p1(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    uint kvh_i = head / prm.group;
    const ulong kvh_off = ulong(kvh_i) * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    const uint nsg = prm.nsg;
    threadgroup float4 tg_acc[512]; // [sg][hd] partial O (hd <= 256)
    threadgroup float2 tg_ml[8];
    threadgroup float* ta = (threadgroup float*)tg_acc;
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.hd == 128u) {
        float4 qv = *(device const float4*)(q + ulong(head) * prm.hd + lane * 4u);
        float4 acc = float4(0.0f);
        for (uint p = p_beg + sg; p < p_end; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + lane * 4u;
            float4 k4 = *(device const float4*)(kc + ro);
            float s = simd_sum(dot(qv, k4)) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            float4 v4 = *(device const float4*)(vc + ro);
            acc = acc * alpha + w * v4;
        }
        tg_acc[sg * 32u + lane] = acc;
    } else {
        const uint D = prm.hd >> 5u;
        const uint d0 = lane * D;
        float qv[8];
        float acc[8];
        device const float* qs = q + ulong(head) * prm.hd + d0;
        for (uint j = 0u; j < D; j++) { qv[j] = qs[j]; acc[j] = 0.0f; }
        for (uint p = p_beg + sg; p < p_end; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + d0;
            device const float* kp = kc + ro;
            float s = 0.0f;
            for (uint j = 0u; j < D; j++) s += qv[j] * kp[j];
            s = simd_sum(s) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            device const float* vp = vc + ro;
            for (uint j = 0u; j < D; j++) acc[j] = acc[j] * alpha + w * vp[j];
        }
        for (uint j = 0u; j < D; j++) ta[sg * prm.hd + d0 + j] = acc[j];
    }
    if (lane == 0u) tg_ml[sg] = float2(cur_m, cur_l);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mg = -1e30f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        if (ml.y > 0.0f) mg = max(mg, ml.x);
    }
    float wgt[8];
    float lg = 0.0f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        wgt[s2] = (ml.y > 0.0f) ? exp(ml.x - mg) : 0.0f;
        lg += ml.y * wgt[s2];
    }
    const uint tdim = nsg << 5u;
    for (uint d = tid; d < prm.hd; d += tdim) {
        float a = 0.0f;
        for (uint s2 = 0u; s2 < nsg; s2++) a += ta[s2 * prm.hd + d] * wgt[s2];
        o_out[ulong(slot) * prm.hd + d] = a;
    }
    if (tid == 0u) ml_out[slot] = float2(mg, lg);
}

kernel void attn_fa3_p1_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    uint kvh_i = head / prm.group;
    const ulong kvh_off = ulong(kvh_i) * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    const uint nsg = prm.nsg;
    threadgroup float4 tg_acc[512]; // [sg][hd] partial O (hd <= 256)
    threadgroup float2 tg_ml[8];
    threadgroup float* ta = (threadgroup float*)tg_acc;
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.hd == 128u) {
        float4 qv = *(device const float4*)(q + ulong(head) * prm.hd + lane * 4u);
        float4 acc = float4(0.0f);
        for (uint p = p_beg + sg; p < p_end; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + lane * 4u;
            float4 k4 = float4(*(device const half4*)(kc + ro));
            float s = simd_sum(dot(qv, k4)) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            float4 v4 = float4(*(device const half4*)(vc + ro));
            acc = acc * alpha + w * v4;
        }
        tg_acc[sg * 32u + lane] = acc;
    } else {
        const uint D = prm.hd >> 5u;
        const uint d0 = lane * D;
        float qv[8];
        float acc[8];
        device const float* qs = q + ulong(head) * prm.hd + d0;
        for (uint j = 0u; j < D; j++) { qv[j] = qs[j]; acc[j] = 0.0f; }
        for (uint p = p_beg + sg; p < p_end; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + d0;
            device const half* kp = kc + ro;
            float s = 0.0f;
            for (uint j = 0u; j < D; j++) s += qv[j] * float(kp[j]);
            s = simd_sum(s) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            device const half* vp = vc + ro;
            for (uint j = 0u; j < D; j++) acc[j] = acc[j] * alpha + w * float(vp[j]);
        }
        for (uint j = 0u; j < D; j++) ta[sg * prm.hd + d0 + j] = acc[j];
    }
    if (lane == 0u) tg_ml[sg] = float2(cur_m, cur_l);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mg = -1e30f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        if (ml.y > 0.0f) mg = max(mg, ml.x);
    }
    float wgt[8];
    float lg = 0.0f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        wgt[s2] = (ml.y > 0.0f) ? exp(ml.x - mg) : 0.0f;
        lg += ml.y * wgt[s2];
    }
    const uint tdim = nsg << 5u;
    for (uint d = tid; d < prm.hd; d += tdim) {
        float a = 0.0f;
        for (uint s2 = 0u; s2 < nsg; s2++) a += ta[s2 * prm.hd + d] * wgt[s2];
        o_out[ulong(slot) * prm.hd + d] = a;
    }
    if (tid == 0u) ml_out[slot] = float2(mg, lg);
}

// PHASE23: FA decode v3 DIRECT-OUTPUT for short lengths
// (UNDERKEEL_FA_DECODE=4, active_len <= cutoff). One threadgroup
// per head runs the v3 shape over the FULL active range — no
// split dimension, no partial buffer, no attn_splitk_p2 dispatch:
// the threadgroup merge writes the NORMALIZED output directly
// (p2's final operation internalized: out = merged_acc / l).
// Removes the p2 dispatch and the splitk_buf round-trip at short
// lengths, where Phase 22 priced p2 at ~0.14-0.16 ms/tok.
// Accumulation order differs from the split path by design (one
// merge level fewer): KL-class, fagate-gated under mode 4.
// Encoder-gated to hd%32==0 && hd<=256, F32/F16 KV only.
kernel void attn_fa3_direct(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant SplitKP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint kvh_i = head / prm.group;
    const ulong kvh_off = ulong(kvh_i) * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    const uint nsg = prm.nsg;
    threadgroup float4 tg_acc[512]; // [sg][hd] partial O (hd <= 256)
    threadgroup float2 tg_ml[8];
    threadgroup float* ta = (threadgroup float*)tg_acc;
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.hd == 128u) {
        float4 qv = *(device const float4*)(q + ulong(head) * prm.hd + lane * 4u);
        float4 acc = float4(0.0f);
        for (uint p = win_start + sg; p < prm.npos; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + lane * 4u;
            float4 k4 = *(device const float4*)(kc + ro);
            float s = simd_sum(dot(qv, k4)) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            float4 v4 = *(device const float4*)(vc + ro);
            acc = acc * alpha + w * v4;
        }
        tg_acc[sg * 32u + lane] = acc;
    } else {
        const uint D = prm.hd >> 5u;
        const uint d0 = lane * D;
        float qv[8];
        float acc[8];
        device const float* qs = q + ulong(head) * prm.hd + d0;
        for (uint j = 0u; j < D; j++) { qv[j] = qs[j]; acc[j] = 0.0f; }
        for (uint p = win_start + sg; p < prm.npos; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + d0;
            device const float* kp = kc + ro;
            float s = 0.0f;
            for (uint j = 0u; j < D; j++) s += qv[j] * kp[j];
            s = simd_sum(s) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            device const float* vp = vc + ro;
            for (uint j = 0u; j < D; j++) acc[j] = acc[j] * alpha + w * vp[j];
        }
        for (uint j = 0u; j < D; j++) ta[sg * prm.hd + d0 + j] = acc[j];
    }
    if (lane == 0u) tg_ml[sg] = float2(cur_m, cur_l);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mg = -1e30f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        if (ml.y > 0.0f) mg = max(mg, ml.x);
    }
    float wgt[8];
    float lg = 0.0f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        wgt[s2] = (ml.y > 0.0f) ? exp(ml.x - mg) : 0.0f;
        lg += ml.y * wgt[s2];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const uint tdim = nsg << 5u;
    for (uint d = tid; d < prm.hd; d += tdim) {
        float a = 0.0f;
        for (uint s2 = 0u; s2 < nsg; s2++) a += ta[s2 * prm.hd + d] * wgt[s2];
        out[ulong(head) * prm.hd + d] = a * inv_l;
    }
}

kernel void attn_fa3_direct_f16(
    device const float* q [[buffer(0)]],
    device const half* kc [[buffer(1)]],
    device const half* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant SplitKP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint kvh_i = head / prm.group;
    const ulong kvh_off = ulong(kvh_i) * prm.hd;
    const ulong qstride = ulong(prm.qkv_dim);
    const uint nsg = prm.nsg;
    threadgroup float4 tg_acc[512]; // [sg][hd] partial O (hd <= 256)
    threadgroup float2 tg_ml[8];
    threadgroup float* ta = (threadgroup float*)tg_acc;
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.hd == 128u) {
        float4 qv = *(device const float4*)(q + ulong(head) * prm.hd + lane * 4u);
        float4 acc = float4(0.0f);
        for (uint p = win_start + sg; p < prm.npos; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + lane * 4u;
            float4 k4 = float4(*(device const half4*)(kc + ro));
            float s = simd_sum(dot(qv, k4)) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            float4 v4 = float4(*(device const half4*)(vc + ro));
            acc = acc * alpha + w * v4;
        }
        tg_acc[sg * 32u + lane] = acc;
    } else {
        const uint D = prm.hd >> 5u;
        const uint d0 = lane * D;
        float qv[8];
        float acc[8];
        device const float* qs = q + ulong(head) * prm.hd + d0;
        for (uint j = 0u; j < D; j++) { qv[j] = qs[j]; acc[j] = 0.0f; }
        for (uint p = win_start + sg; p < prm.npos; p += nsg) {
            ulong ro = ulong(p) * qstride + kvh_off + d0;
            device const half* kp = kc + ro;
            float s = 0.0f;
            for (uint j = 0u; j < D; j++) s += qv[j] * float(kp[j]);
            s = simd_sum(s) * prm.scale;
            float nm = max(cur_m, s);
            float alpha = (cur_l > 0.0f) ? exp(cur_m - nm) : 0.0f;
            float w = exp(s - nm);
            cur_l = cur_l * alpha + w;
            cur_m = nm;
            device const half* vp = vc + ro;
            for (uint j = 0u; j < D; j++) acc[j] = acc[j] * alpha + w * float(vp[j]);
        }
        for (uint j = 0u; j < D; j++) ta[sg * prm.hd + d0 + j] = acc[j];
    }
    if (lane == 0u) tg_ml[sg] = float2(cur_m, cur_l);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mg = -1e30f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        if (ml.y > 0.0f) mg = max(mg, ml.x);
    }
    float wgt[8];
    float lg = 0.0f;
    for (uint s2 = 0u; s2 < nsg; s2++) {
        float2 ml = tg_ml[s2];
        wgt[s2] = (ml.y > 0.0f) ? exp(ml.x - mg) : 0.0f;
        lg += ml.y * wgt[s2];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const uint tdim = nsg << 5u;
    for (uint d = tid; d < prm.hd; d += tdim) {
        float a = 0.0f;
        for (uint s2 = 0u; s2 < nsg; s2++) a += ta[s2 * prm.hd + d] * wgt[s2];
        out[ulong(head) * prm.hd + d] = a * inv_l;
    }
}

kernel void attn_splitk_p1_q8(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device float2* ml_out [[buffer(3)]],
    device float* o_out [[buffer(4)]],
    constant SplitKP& prm [[buffer(5)]],
    device const float* sinks [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, sp = tg.y, tid = tid2.x;
    uint win_start = (prm.win != 0u && prm.pos + 1u > prm.win) ? (prm.pos + 1u - prm.win) : 0u;
    uint total_len = prm.npos - win_start;
    uint chunk = (total_len + prm.n_splits - 1u) / prm.n_splits;
    uint p_beg = win_start + sp * chunk;
    uint p_end = min(p_beg + chunk, prm.npos);
    uint slot = head * prm.n_splits + sp;
    if (p_beg >= p_end) {
        if (tid == 0u) ml_out[slot] = (prm.has_sink != 0u && sp == 0u) ? float2(sinks[head], 1.0f) : float2(-1e30f, 0.0f);
        if (tid < prm.hd) o_out[ulong(slot) * prm.hd + tid] = 0.0f;
        if (tid + 256u < prm.hd) o_out[ulong(slot) * prm.hd + tid + 256u] = 0.0f;
        return;
    }
    threadgroup float qsh[512];
    threadgroup float scores[64];
    threadgroup float red[2];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(head) * prm.hd;
    if (tid < prm.hd) qsh[tid] = qs[tid];
    if (tid + 256u < prm.hd) qsh[tid + 256u] = qs[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nblk = prm.hd >> 5u;
    const ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul;
    const ulong head_off = ulong(kvh_i) * ulong(nblk) * 36ul;
    float cur_m = -1e30f, cur_l = 0.0f;
    if (prm.has_sink != 0u && sp == 0u) { cur_m = sinks[head]; cur_l = 1.0f; }
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint base = p_beg; base < p_end; base += 64u) {
        uint tlen = min(64u, p_end - base);
        for (uint t = sg; t < tlen; t += 8u) {
            device const uchar* khead = kc + ulong(base + t) * row_bytes + head_off;
            float s = 0.0f;
            for (uint b = 0u; b < nblk; b++) {
                device const uchar* kb = khead + ulong(b) * 36ul;
                float d = *(device const float*)kb;
                char qv = ((device const char*)(kb + 4u))[lane];
                s += (d * float(qv)) * qsh[b * 32u + lane];
            }
            float tot = simd_sum(s);
            if (lane == 0u) scores[t] = tot * prm.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tv = (tid < tlen) ? scores[tid] : -1e30f;
        float sm = simd_max(tv);
        if (lane == 0u && sg < 2u) red[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(red[0], red[1]);
        float new_m = max(cur_m, tile_m);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f;

        float wv = (tid < tlen) ? exp(scores[tid] - new_m) : 0.0f;
        if (tid < tlen) scores[tid] = wv;
        float sl = simd_sum(wv);
        // ROUND12 fix: all threads must finish reading red[] for
        // tile_m before lane 0 overwrites it with the tile_l partials
        // (missing barrier = the batched-flash nondeterminism).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && sg < 2u) red[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = red[0] + red[1];
        cur_l = cur_l * alpha + tile_l;
        cur_m = new_m;

        if (tid < prm.hd) {
            uint blk_i = tid >> 5u, in_b = tid & 31u;
            device const uchar* vp = vc + ulong(base) * row_bytes + head_off + ulong(blk_i) * 36ul;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) {
                device const uchar* vb = vp + ulong(t) * row_bytes;
                float dv = *(device const float*)vb;
                sumv += scores[t] * (dv * float(((device const char*)(vb + 4u))[in_b]));
            }
            acc0 = acc0 * alpha + sumv;
        }
        if (tid + 256u < prm.hd) {
            uint d2 = tid + 256u;
            uint blk_i = d2 >> 5u, in_b = d2 & 31u;
            device const uchar* vp = vc + ulong(base) * row_bytes + head_off + ulong(blk_i) * 36ul;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) {
                device const uchar* vb = vp + ulong(t) * row_bytes;
                float dv = *(device const float*)vb;
                sumv += scores[t] * (dv * float(((device const char*)(vb + 4u))[in_b]));
            }
            acc1 = acc1 * alpha + sumv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) ml_out[slot] = float2(cur_m, cur_l);
    if (tid < prm.hd) o_out[ulong(slot) * prm.hd + tid] = acc0;
    if (tid + 256u < prm.hd) o_out[ulong(slot) * prm.hd + tid + 256u] = acc1;
}

kernel void attn_flash_b_q8(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnFlashBP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tg.x, bp = tg.y, tid = tid2.x;
    ulong tmask_all = ulong(prm.tree_mask_lo) | (ulong(prm.tree_mask_hi) << 32ul);
    bool use_tree = (tmask_all != 0ul);
    uint bp_mask = use_tree ? uint((tmask_all >> (bp * 8u)) & 0xFFul) : 0u;
    uint cur_pos = prm.start_pos + bp;
    uint npos = use_tree ? (prm.start_pos + prm.k_batch) : (cur_pos + 1u);
    uint win_start = (prm.win != 0u && cur_pos + 1u > prm.win) ? (cur_pos + 1u - prm.win) : 0u;

    threadgroup float qsh[512];
    threadgroup float scores[64];
    threadgroup float red[2];
    uint kvh_i = head / prm.group;
    device const float* qs = q + ulong(bp) * prm.q_stride + ulong(head) * prm.hd;
    if (tid < prm.hd) qsh[tid] = qs[tid];
    if (tid + 256u < prm.hd) qsh[tid + 256u] = qs[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nblk = prm.hd >> 5u;
    const ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul;
    const ulong head_off = ulong(kvh_i) * ulong(nblk) * 36ul;
    float cur_m = -1e30f, cur_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint base = win_start; base < npos; base += 64u) {
        uint tlen = min(64u, npos - base);
        for (uint t = sg; t < tlen; t += 8u) {
            uint p = base + t;
            bool ok = true;
            if (use_tree && p >= prm.start_pos) {
                uint rel = p - prm.start_pos;
                ok = ((bp_mask >> rel) & 1u) != 0u;
            }
            if (!ok) {
                if (lane == 0u) scores[t] = -1e30f;
                continue;
            }
            device const uchar* khead = kc + ulong(p) * row_bytes + head_off;
            float s = 0.0f;
            for (uint b = 0u; b < nblk; b++) {
                device const uchar* kb = khead + ulong(b) * 36ul;
                float d = *(device const float*)kb;
                char qv = ((device const char*)(kb + 4u))[lane];
                s += (d * float(qv)) * qsh[b * 32u + lane];
            }
            float tot = simd_sum(s);
            if (lane == 0u) scores[t] = tot * prm.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tv = (tid < tlen) ? scores[tid] : -1e30f;
        float sm = simd_max(tv);
        if (lane == 0u && sg < 2u) red[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_m = max(red[0], red[1]);
        float new_m = max(cur_m, tile_m);
        float alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f;

        float wv = (tid < tlen && scores[tid] > -1e29f) ? exp(scores[tid] - new_m) : 0.0f;
        if (tid < tlen) scores[tid] = wv;
        float sl = simd_sum(wv);
        // ROUND12 fix: all threads must finish reading red[] for
        // tile_m before lane 0 overwrites it with the tile_l partials
        // (missing barrier = the batched-flash nondeterminism).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && sg < 2u) red[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_l = red[0] + red[1];
        cur_l = cur_l * alpha + tile_l;
        cur_m = new_m;

        if (tid < prm.hd) {
            uint blk_i = tid >> 5u, in_b = tid & 31u;
            device const uchar* vp = vc + ulong(base) * row_bytes + head_off + ulong(blk_i) * 36ul;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) {
                device const uchar* vb = vp + ulong(t) * row_bytes;
                float dv = *(device const float*)vb;
                sumv += scores[t] * (dv * float(((device const char*)(vb + 4u))[in_b]));
            }
            acc0 = acc0 * alpha + sumv;
        }
        if (tid + 256u < prm.hd) {
            uint d2 = tid + 256u;
            uint blk_i = d2 >> 5u, in_b = d2 & 31u;
            device const uchar* vp = vc + ulong(base) * row_bytes + head_off + ulong(blk_i) * 36ul;
            float sumv = 0.0f;
            for (uint t = 0u; t < tlen; t++) {
                device const uchar* vb = vp + ulong(t) * row_bytes;
                float dv = *(device const float*)vb;
                sumv += scores[t] * (dv * float(((device const char*)(vb + 4u))[in_b]));
            }
            acc1 = acc1 * alpha + sumv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (cur_l > 0.0f) ? (1.0f / cur_l) : 0.0f;
    device float* os = out + ulong(bp) * prm.out_stride + ulong(head) * prm.hd;
    if (tid < prm.hd) os[tid] = acc0 * inv_l;
    if (tid + 256u < prm.hd) os[tid + 256u] = acc1 * inv_l;
}

// Q-tiled FlashAttention-2 (BQ=8 queries/TG, BK=32 KV tile in 16KB SRAM, pure FP32 math):
// Cuts DRAM KV bandwidth by 8x and replaces strided scalar V loads with 100% coalesced
// 32-lane loads into bank-conflict-free threadgroup SRAM. Supports hd == 64 or 128.
#define DEFINE_ATTN_QT(NAME, KV_TYPE, LOAD_K, LOAD_V) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const KV_TYPE* kc [[buffer(1)]], \
    device const KV_TYPE* vc [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant AttnFlashBP& prm [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    const uint head = tg.x; \
    const uint bp_base = tg.y * 8u; \
    const uint bp = bp_base + sg; \
    const bool active = (bp < prm.k_batch); \
    const uint cur_pos = prm.start_pos + min(bp, prm.k_batch - 1u); \
    const uint max_pos_tg = prm.start_pos + min(bp_base + 7u, prm.k_batch - 1u); \
    const uint min_pos_tg = prm.start_pos + bp_base; \
    const uint win_start_tg = (prm.win != 0u && min_pos_tg + 1u > prm.win) ? (min_pos_tg + 1u - prm.win) : 0u; \
    const uint win_start_me = (prm.win != 0u && cur_pos + 1u > prm.win) ? (cur_pos + 1u - prm.win) : 0u; \
    const uint npos_tg = max_pos_tg + 1u; \
    const uint kvh_i = head / prm.group; \
    const uint nblk = prm.hd >> 5u; \
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    if (active) { \
        device const float* qs = q + ulong(bp) * prm.q_stride + ulong(head) * prm.hd; \
        for (uint b = 0u; b < nblk; b++) qv[b] = qs[b * 32u + lane]; \
    } \
    threadgroup float kv_sh[32 * 128]; \
    threadgroup float scores[8][32]; \
    float cur_m = -1e30f, cur_l = 0.0f; \
    for (uint base = win_start_tg; base < npos_tg; base += 32u) { \
        uint tlen = min(32u, npos_tg - base); \
        LOAD_K; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float alpha = 0.0f; \
        if (active) { \
            float my_s = -1e30f; \
            for (uint t = 0u; t < tlen; t++) { \
                uint p = base + t; \
                float sc = -1e30f; \
                if (p >= win_start_me && p <= cur_pos) { \
                    float s = qv[0] * kv_sh[t * 128u + lane] \
                            + qv[1] * kv_sh[t * 128u + 32u + lane]; \
                    if (nblk == 4u) { \
                        s += qv[2] * kv_sh[t * 128u + 64u + lane] \
                           + qv[3] * kv_sh[t * 128u + 96u + lane]; \
                    } \
                    sc = simd_sum(s) * prm.scale; \
                } \
                if (lane == t) my_s = sc; \
            } \
            float tile_m = simd_max(my_s); \
            float new_m = max(cur_m, tile_m); \
            alpha = (cur_l > 0.0f) ? exp(cur_m - new_m) : 0.0f; \
            float my_w = (lane < tlen && my_s > -1e29f) ? exp(my_s - new_m) : 0.0f; \
            scores[sg][lane] = my_w; \
            float tile_l = simd_sum(my_w); \
            cur_l = cur_l * alpha + tile_l; \
            cur_m = new_m; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        LOAD_V; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (active) { \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint t = 0u; t < tlen; t++) { \
                float w = scores[sg][t]; \
                uint off = t * 128u + lane; \
                a0 += w * kv_sh[off]; \
                a1 += w * kv_sh[off + 32u]; \
                if (nblk == 4u) { \
                    a2 += w * kv_sh[off + 64u]; \
                    a3 += w * kv_sh[off + 96u]; \
                } \
            } \
            ov[0] = ov[0] * alpha + a0; \
            ov[1] = ov[1] * alpha + a1; \
            if (nblk == 4u) { \
                ov[2] = ov[2] * alpha + a2; \
                ov[3] = ov[3] * alpha + a3; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (active) { \
        float inv_l = (cur_l > 0.0f) ? (1.0f / cur_l) : 0.0f; \
        device float* os = out + ulong(bp) * prm.out_stride + ulong(head) * prm.hd; \
        for (uint b = 0u; b < nblk; b++) os[b * 32u + lane] = ov[b] * inv_l; \
    } \
}

DEFINE_ATTN_QT(
    attn_flash_qt_f32, float,
    {
        for (uint t = sg; t < tlen; t += 8u) {
            device const float* kp = kc + ulong(base + t) * prm.qkv_dim + ulong(kvh_i) * prm.hd;
            for (uint b = 0u; b < nblk; b++) kv_sh[t * 128u + b * 32u + lane] = kp[b * 32u + lane];
        }
    },
    {
        for (uint t = sg; t < tlen; t += 8u) {
            device const float* vp = vc + ulong(base + t) * prm.qkv_dim + ulong(kvh_i) * prm.hd;
            for (uint b = 0u; b < nblk; b++) kv_sh[t * 128u + b * 32u + lane] = vp[b * 32u + lane];
        }
    }
)

DEFINE_ATTN_QT(
    attn_flash_qt_f16, half,
    {
        for (uint t = sg; t < tlen; t += 8u) {
            device const half* kp = kc + ulong(base + t) * prm.qkv_dim + ulong(kvh_i) * prm.hd;
            for (uint b = 0u; b < nblk; b++) kv_sh[t * 128u + b * 32u + lane] = float(kp[b * 32u + lane]);
        }
    },
    {
        for (uint t = sg; t < tlen; t += 8u) {
            device const half* vp = vc + ulong(base + t) * prm.qkv_dim + ulong(kvh_i) * prm.hd;
            for (uint b = 0u; b < nblk; b++) kv_sh[t * 128u + b * 32u + lane] = float(vp[b * 32u + lane]);
        }
    }
)

DEFINE_ATTN_QT(
    attn_flash_qt_q8, uchar,
    {
        const ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul;
        const ulong head_off = ulong(kvh_i) * ulong(nblk) * 36ul;
        for (uint t = sg; t < tlen; t += 8u) {
            device const uchar* kp = kc + ulong(base + t) * row_bytes + head_off;
            for (uint b = 0u; b < nblk; b++) {
                device const uchar* kb = kp + ulong(b) * 36ul;
                float d = *(device const float*)kb;
                char qx = ((device const char*)(kb + 4u))[lane];
                kv_sh[t * 128u + b * 32u + lane] = d * float(qx);
            }
        }
    },
    {
        const ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul;
        const ulong head_off = ulong(kvh_i) * ulong(nblk) * 36ul;
        for (uint t = sg; t < tlen; t += 8u) {
            device const uchar* vp = vc + ulong(base + t) * row_bytes + head_off;
            for (uint b = 0u; b < nblk; b++) {
                device const uchar* vb = vp + ulong(b) * 36ul;
                float d = *(device const float*)vb;
                char qx = ((device const char*)(vb + 4u))[lane];
                kv_sh[t * 128u + b * 32u + lane] = d * float(qx);
            }
        }
    }
)

// Hardware simdgroup_half8x8 -> simdgroup_float8x8 FlashAttention-2 (BQ=32, BK=32, NSG=4):
// - 14 KB (hd=128) / 10 KB (hd=64) threadgroup SRAM via skv/s_s aliasing -> 2-3 TGs/core!
// - Reverse tg.y dispatch schedules longest causal rows first to eliminate tail load imbalance.
// - 4-wide (8x32) rescaling and 128B coalesced output writes with Apple7-safe simdgroup barriers.
// - Full sliding-window (prm.win) and F32 / F16 / Q8_0 (36B block) KV cache support.
#define FA2_MMA_RESCALE_4(O0, O1, O2, O3) \
    simdgroup_store(O0, so_sg + 0u,  32u); \
    simdgroup_store(O1, so_sg + 8u,  32u); \
    simdgroup_store(O2, so_sg + 16u, 32u); \
    simdgroup_store(O3, so_sg + 24u, 32u); \
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    for (uint r = 0u; r < 8u; r++) { so_sg[r * 32u + lane] *= alpha[r]; } \
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    simdgroup_load(O0, so_sg + 0u,  32u); \
    simdgroup_load(O1, so_sg + 8u,  32u); \
    simdgroup_load(O2, so_sg + 16u, 32u); \
    simdgroup_load(O3, so_sg + 24u, 32u);

#define FA2_MMA_FINALIZE_4(O0, O1, O2, O3, HD_U, DOFF) \
    simdgroup_store(O0, so_sg + 0u,  32u); \
    simdgroup_store(O1, so_sg + 8u,  32u); \
    simdgroup_store(O2, so_sg + 16u, 32u); \
    simdgroup_store(O3, so_sg + 24u, 32u); \
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    for (uint r = 0u; r < 8u; r++) { \
        uint qp = q_sg_base + r; \
        if (qp < k_batch) out[ulong(qp) * prm.out_stride + ulong(head) * HD_U + (DOFF) + lane] = so_sg[r * 32u + lane] * row_l[r]; \
    } \
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

#define FA2_MMA_QK_CHUNK(HD_U, DBASE) \
    if (sg_active && tile_active) { \
        for (uint d = 0u; d < 64u; d += 8u) { \
            simdgroup_half8x8 mq, mk; \
            simdgroup_load(mq, sq + (sg * 8u) * HD_U + (DBASE) + d, HD_U); \
            simdgroup_load(mk, skv + 0u  * 64u + d, 64u, ulong2(0), true); simdgroup_multiply_accumulate(s0, mq, mk, s0); \
            simdgroup_load(mk, skv + 8u  * 64u + d, 64u, ulong2(0), true); simdgroup_multiply_accumulate(s1, mq, mk, s1); \
            simdgroup_load(mk, skv + 16u * 64u + d, 64u, ulong2(0), true); simdgroup_multiply_accumulate(s2, mq, mk, s2); \
            simdgroup_load(mk, skv + 24u * 64u + d, 64u, ulong2(0), true); simdgroup_multiply_accumulate(s3, mq, mk, s3); \
        } \
    }

#define FA2_MMA_PV_CHUNK(O0, O1, O2, O3, O4, O5, O6, O7) \
    if (sg_active && tile_active) { \
        for (uint k8 = 0u; k8 < 32u; k8 += 8u) { \
            simdgroup_half8x8 mp, mv; \
            simdgroup_load(mp, sp_sg + k8, 32u); \
            simdgroup_load(mv, skv + k8 * 64u + 0u,  64u); simdgroup_multiply_accumulate(O0, mp, mv, O0); \
            simdgroup_load(mv, skv + k8 * 64u + 8u,  64u); simdgroup_multiply_accumulate(O1, mp, mv, O1); \
            simdgroup_load(mv, skv + k8 * 64u + 16u, 64u); simdgroup_multiply_accumulate(O2, mp, mv, O2); \
            simdgroup_load(mv, skv + k8 * 64u + 24u, 64u); simdgroup_multiply_accumulate(O3, mp, mv, O3); \
            simdgroup_load(mv, skv + k8 * 64u + 32u, 64u); simdgroup_multiply_accumulate(O4, mp, mv, O4); \
            simdgroup_load(mv, skv + k8 * 64u + 40u, 64u); simdgroup_multiply_accumulate(O5, mp, mv, O5); \
            simdgroup_load(mv, skv + k8 * 64u + 48u, 64u); simdgroup_multiply_accumulate(O6, mp, mv, O6); \
            simdgroup_load(mv, skv + k8 * 64u + 56u, 64u); simdgroup_multiply_accumulate(O7, mp, mv, O7); \
        } \
    }

#define DEFINE_ATTN_FA2_MMA_128(NAME, KV_TYPE, LOAD_K_CH, LOAD_V_CH) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const KV_TYPE* kc [[buffer(1)]], \
    device const KV_TYPE* vc [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant AttnFlashBP& prm [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint2 ntg [[threadgroups_per_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint2 tid2 [[thread_position_in_threadgroup]]) \
{ \
    const uint tid = tid2.x; \
    const uint head = tg.x; \
    const uint q_blk = (ntg.y - 1u) - tg.y; \
    const uint q_base = q_blk * 32u; \
    const uint k_batch = prm.k_batch; \
    if (q_base >= k_batch) return; \
    const uint kvh_i = head / prm.group; \
    const uint q_sg_base = q_base + sg * 8u; \
    const bool sg_active = q_sg_base < k_batch; \
    const uint min_pos_tg = prm.start_pos + q_base; \
    const uint max_pos_tg = prm.start_pos + min(q_base + 31u, k_batch - 1u); \
    const uint win_start_tg = (prm.win != 0u && min_pos_tg + 1u > prm.win) ? (min_pos_tg + 1u - prm.win) : 0u; \
    const uint k_lim = max_pos_tg + 1u; \
    threadgroup half sq[32 * 128]; \
    threadgroup float4 shared4k[256]; \
    threadgroup half s_p[4 * 256]; \
    threadgroup half* skv = (threadgroup half*)shared4k; \
    threadgroup float* ss_sg = ((threadgroup float*)shared4k) + sg * 256u; \
    threadgroup float* so_sg = ss_sg; \
    threadgroup half* sp_sg = s_p + sg * 256u; \
    for (uint it = 0u; it < 8u; it++) { \
        uint idx = tid + it * 128u; \
        uint qr = idx >> 5u, d4 = (idx & 31u) << 2u; \
        uint qp = q_base + qr; \
        *(threadgroup half4*)(sq + qr * 128u + d4) = (qp < k_batch) \
            ? half4(*(device const float4*)(q + ulong(qp) * prm.q_stride + ulong(head) * 128ul + d4)) \
            : half4(0.0h); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float row_m[8], row_l[8]; \
    for (uint r = 0u; r < 8u; r++) { row_m[r] = -1e30f; row_l[r] = 0.0f; } \
    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f); \
    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f); \
    simdgroup_float8x8 o8(0.0f), o9(0.0f), o10(0.0f), o11(0.0f); \
    simdgroup_float8x8 o12(0.0f), o13(0.0f), o14(0.0f), o15(0.0f); \
    for (uint k_tile = win_start_tg; k_tile < k_lim; k_tile += 32u) { \
        bool tile_active = k_tile <= (prm.start_pos + q_sg_base + 7u); \
        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f); \
        { const uint d_base = 0u; LOAD_K_CH; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        FA2_MMA_QK_CHUNK(128u, 0u); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        { const uint d_base = 64u; LOAD_K_CH; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        FA2_MMA_QK_CHUNK(128u, 64u); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active && tile_active) { \
            simdgroup_store(s0, ss_sg + 0u,  32u); \
            simdgroup_store(s1, ss_sg + 8u,  32u); \
            simdgroup_store(s2, ss_sg + 16u, 32u); \
            simdgroup_store(s3, ss_sg + 24u, 32u); \
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
            bool full_unmasked = (prm.win == 0u) && ((k_tile + 31u) <= (prm.start_pos + q_sg_base)); \
            float alpha[8]; \
            bool need_rescale = false; \
            for (uint r = 0u; r < 8u; r++) { \
                uint q_abs = prm.start_pos + q_sg_base + r; \
                uint ws_r = (prm.win != 0u && q_abs + 1u > prm.win) ? (q_abs + 1u - prm.win) : 0u; \
                uint kp = k_tile + lane; \
                bool valid = full_unmasked || (kp >= ws_r && kp <= q_abs); \
                float s = valid ? (ss_sg[r * 32u + lane] * prm.scale) : -1e30f; \
                float m_tile = simd_max(s); \
                float m_old = row_m[r]; \
                if (m_tile > -1e29f) { \
                    float m_new = max(m_old, m_tile); \
                    float a = (m_new > m_old) ? exp(m_old - m_new) : 1.0f; \
                    if (m_new > m_old && m_old > -1e29f) need_rescale = true; \
                    alpha[r] = a; \
                    float p = valid ? exp(s - m_new) : 0.0f; \
                    float l_tile = simd_sum(p); \
                    row_m[r] = m_new; \
                    row_l[r] = row_l[r] * a + l_tile; \
                    sp_sg[r * 32u + lane] = half(p); \
                } else { \
                    alpha[r] = 1.0f; \
                    sp_sg[r * 32u + lane] = 0.0h; \
                } \
            } \
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
            if (need_rescale) { \
                FA2_MMA_RESCALE_4(o0, o1, o2, o3); \
                FA2_MMA_RESCALE_4(o4, o5, o6, o7); \
                FA2_MMA_RESCALE_4(o8, o9, o10, o11); \
                FA2_MMA_RESCALE_4(o12, o13, o14, o15); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        { const uint d_base = 0u; LOAD_V_CH; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        FA2_MMA_PV_CHUNK(o0, o1, o2, o3, o4, o5, o6, o7); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        { const uint d_base = 64u; LOAD_V_CH; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        FA2_MMA_PV_CHUNK(o8, o9, o10, o11, o12, o13, o14, o15); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (sg_active) { \
        for (uint r = 0u; r < 8u; r++) { row_l[r] = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f; } \
        FA2_MMA_FINALIZE_4(o0, o1, o2, o3, 128ul, 0u); \
        FA2_MMA_FINALIZE_4(o4, o5, o6, o7, 128ul, 32u); \
        FA2_MMA_FINALIZE_4(o8, o9, o10, o11, 128ul, 64u); \
        FA2_MMA_FINALIZE_4(o12, o13, o14, o15, 128ul, 96u); \
    } \
}

#define DEFINE_ATTN_FA2_MMA_64(NAME, KV_TYPE, LOAD_K_CH, LOAD_V_CH) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const KV_TYPE* kc [[buffer(1)]], \
    device const KV_TYPE* vc [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant AttnFlashBP& prm [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint2 ntg [[threadgroups_per_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint2 tid2 [[thread_position_in_threadgroup]]) \
{ \
    const uint tid = tid2.x; \
    const uint head = tg.x; \
    const uint q_blk = (ntg.y - 1u) - tg.y; \
    const uint q_base = q_blk * 32u; \
    const uint k_batch = prm.k_batch; \
    if (q_base >= k_batch) return; \
    const uint kvh_i = head / prm.group; \
    const uint q_sg_base = q_base + sg * 8u; \
    const bool sg_active = q_sg_base < k_batch; \
    const uint min_pos_tg = prm.start_pos + q_base; \
    const uint max_pos_tg = prm.start_pos + min(q_base + 31u, k_batch - 1u); \
    const uint win_start_tg = (prm.win != 0u && min_pos_tg + 1u > prm.win) ? (min_pos_tg + 1u - prm.win) : 0u; \
    const uint k_lim = max_pos_tg + 1u; \
    threadgroup half sq[32 * 64]; \
    threadgroup float4 shared4k[256]; \
    threadgroup half s_p[4 * 256]; \
    threadgroup half* skv = (threadgroup half*)shared4k; \
    threadgroup float* ss_sg = ((threadgroup float*)shared4k) + sg * 256u; \
    threadgroup float* so_sg = ss_sg; \
    threadgroup half* sp_sg = s_p + sg * 256u; \
    for (uint it = 0u; it < 4u; it++) { \
        uint idx = tid + it * 128u; \
        uint qr = idx >> 4u, d4 = (idx & 15u) << 2u; \
        uint qp = q_base + qr; \
        *(threadgroup half4*)(sq + qr * 64u + d4) = (qp < k_batch) \
            ? half4(*(device const float4*)(q + ulong(qp) * prm.q_stride + ulong(head) * 64ul + d4)) \
            : half4(0.0h); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float row_m[8], row_l[8]; \
    for (uint r = 0u; r < 8u; r++) { row_m[r] = -1e30f; row_l[r] = 0.0f; } \
    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f); \
    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f); \
    for (uint k_tile = win_start_tg; k_tile < k_lim; k_tile += 32u) { \
        bool tile_active = k_tile <= (prm.start_pos + q_sg_base + 7u); \
        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f); \
        { const uint d_base = 0u; LOAD_K_CH; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        FA2_MMA_QK_CHUNK(64u, 0u); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active && tile_active) { \
            simdgroup_store(s0, ss_sg + 0u,  32u); \
            simdgroup_store(s1, ss_sg + 8u,  32u); \
            simdgroup_store(s2, ss_sg + 16u, 32u); \
            simdgroup_store(s3, ss_sg + 24u, 32u); \
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
            bool full_unmasked = (prm.win == 0u) && ((k_tile + 31u) <= (prm.start_pos + q_sg_base)); \
            float alpha[8]; \
            bool need_rescale = false; \
            for (uint r = 0u; r < 8u; r++) { \
                uint q_abs = prm.start_pos + q_sg_base + r; \
                uint ws_r = (prm.win != 0u && q_abs + 1u > prm.win) ? (q_abs + 1u - prm.win) : 0u; \
                uint kp = k_tile + lane; \
                bool valid = full_unmasked || (kp >= ws_r && kp <= q_abs); \
                float s = valid ? (ss_sg[r * 32u + lane] * prm.scale) : -1e30f; \
                float m_tile = simd_max(s); \
                float m_old = row_m[r]; \
                if (m_tile > -1e29f) { \
                    float m_new = max(m_old, m_tile); \
                    float a = (m_new > m_old) ? exp(m_old - m_new) : 1.0f; \
                    if (m_new > m_old && m_old > -1e29f) need_rescale = true; \
                    alpha[r] = a; \
                    float p = valid ? exp(s - m_new) : 0.0f; \
                    float l_tile = simd_sum(p); \
                    row_m[r] = m_new; \
                    row_l[r] = row_l[r] * a + l_tile; \
                    sp_sg[r * 32u + lane] = half(p); \
                } else { \
                    alpha[r] = 1.0f; \
                    sp_sg[r * 32u + lane] = 0.0h; \
                } \
            } \
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
            if (need_rescale) { \
                FA2_MMA_RESCALE_4(o0, o1, o2, o3); \
                FA2_MMA_RESCALE_4(o4, o5, o6, o7); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        { const uint d_base = 0u; LOAD_V_CH; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        FA2_MMA_PV_CHUNK(o0, o1, o2, o3, o4, o5, o6, o7); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (sg_active) { \
        for (uint r = 0u; r < 8u; r++) { row_l[r] = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f; } \
        FA2_MMA_FINALIZE_4(o0, o1, o2, o3, 64ul, 0u); \
        FA2_MMA_FINALIZE_4(o4, o5, o6, o7, 64ul, 32u); \
    } \
}

#define FA2_LOAD_KV_F32(BUF, HD_UL) \
    for (uint it = 0u; it < 4u; it++) { \
        uint idx = tid + it * 128u; \
        uint kr = idx >> 4u, d4 = (idx & 15u) << 2u; \
        uint kv_pos = k_tile + kr; \
        *(threadgroup half4*)(skv + kr * 64u + d4) = (kv_pos < k_lim) \
            ? half4(*(device const float4*)(BUF + ulong(kv_pos) * prm.qkv_dim + ulong(kvh_i) * HD_UL + d_base + d4)) \
            : half4(0.0h); \
    }

#define FA2_LOAD_KV_F16(BUF, HD_UL) \
    for (uint it = 0u; it < 4u; it++) { \
        uint idx = tid + it * 128u; \
        uint kr = idx >> 4u, d4 = (idx & 15u) << 2u; \
        uint kv_pos = k_tile + kr; \
        *(threadgroup half4*)(skv + kr * 64u + d4) = (kv_pos < k_lim) \
            ? *(device const half4*)(BUF + ulong(kv_pos) * prm.qkv_dim + ulong(kvh_i) * HD_UL + d_base + d4) \
            : half4(0.0h); \
    }

#define FA2_LOAD_KV_Q8(BUF, NBLK_UL) \
    { \
        const ulong row_bytes = ulong(prm.qkv_dim >> 5u) * 36ul; \
        const ulong head_off = ulong(kvh_i) * NBLK_UL * 36ul; \
        for (uint it = 0u; it < 4u; it++) { \
            uint idx = tid + it * 128u; \
            uint kr = idx >> 4u, d4 = (idx & 15u) << 2u; \
            uint kv_pos = k_tile + kr; \
            if (kv_pos < k_lim) { \
                uint d_abs = d_base + d4; \
                device const uchar* kb = BUF + ulong(kv_pos) * row_bytes + head_off + ulong(d_abs >> 5u) * 36ul; \
                half dsc = half(*(device const float*)kb); \
                char4 q4 = *(device const char4*)(kb + 4u + (d_abs & 31u)); \
                *(threadgroup half4*)(skv + kr * 64u + d4) = half4(q4) * dsc; \
            } else { \
                *(threadgroup half4*)(skv + kr * 64u + d4) = half4(0.0h); \
            } \
        } \
    }

DEFINE_ATTN_FA2_MMA_128(attn_fa2_mma_f32_128, float, FA2_LOAD_KV_F32(kc, 128ul), FA2_LOAD_KV_F32(vc, 128ul))
DEFINE_ATTN_FA2_MMA_128(attn_fa2_mma_f16_128, half,  FA2_LOAD_KV_F16(kc, 128ul), FA2_LOAD_KV_F16(vc, 128ul))
DEFINE_ATTN_FA2_MMA_128(attn_fa2_mma_q8_128,  uchar, FA2_LOAD_KV_Q8(kc, 4ul),    FA2_LOAD_KV_Q8(vc, 4ul))
DEFINE_ATTN_FA2_MMA_64(attn_fa2_mma_f32_64,   float, FA2_LOAD_KV_F32(kc, 64ul),  FA2_LOAD_KV_F32(vc, 64ul))
DEFINE_ATTN_FA2_MMA_64(attn_fa2_mma_f16_64,   half,  FA2_LOAD_KV_F16(kc, 64ul),  FA2_LOAD_KV_F16(vc, 64ul))
DEFINE_ATTN_FA2_MMA_64(attn_fa2_mma_q8_64,    uchar, FA2_LOAD_KV_Q8(kc, 2ul),    FA2_LOAD_KV_Q8(vc, 2ul))

#define FA2_LOAD_NONE(BUF, HD_UL)
DEFINE_ATTN_FA2_MMA_128(attn_fa2_mma_f32_128_nl, float, FA2_LOAD_NONE(kc, 128ul), FA2_LOAD_NONE(vc, 128ul))

// PHASE39 pricing arms (TIMING ONLY - outputs are garbage; selected
// by UNDERKEEL_P39_ARM in encode_attn_fa2_mma; never a config).
kernel void attn_fa2_mma_f32_128_nr(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnFlashBP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    const uint tid = tid2.x;
    const uint head = tg.x;
    const uint q_blk = (ntg.y - 1u) - tg.y;
    const uint q_base = q_blk * 32u;
    const uint k_batch = prm.k_batch;
    if (q_base >= k_batch) return;
    const uint kvh_i = head / prm.group;
    const uint q_sg_base = q_base + sg * 8u;
    const bool sg_active = q_sg_base < k_batch;
    const uint min_pos_tg = prm.start_pos + q_base;
    const uint max_pos_tg = prm.start_pos + min(q_base + 31u, k_batch - 1u);
    const uint win_start_tg = (prm.win != 0u && min_pos_tg + 1u > prm.win) ? (min_pos_tg + 1u - prm.win) : 0u;
    const uint k_lim = max_pos_tg + 1u;
    threadgroup half sq[32 * 128];
    threadgroup float4 shared4k[256];
    threadgroup half s_p[4 * 256];
    threadgroup half* skv = (threadgroup half*)shared4k;
    threadgroup float* ss_sg = ((threadgroup float*)shared4k) + sg * 256u;
    threadgroup float* so_sg = ss_sg;
    threadgroup half* sp_sg = s_p + sg * 256u;
    for (uint it = 0u; it < 8u; it++) {
        uint idx = tid + it * 128u;
        uint qr = idx >> 5u, d4 = (idx & 31u) << 2u;
        uint qp = q_base + qr;
        *(threadgroup half4*)(sq + qr * 128u + d4) = (qp < k_batch)
            ? half4(*(device const float4*)(q + ulong(qp) * prm.q_stride + ulong(head) * 128ul + d4))
            : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_m[8], row_l[8];
    for (uint r = 0u; r < 8u; r++) { row_m[r] = -1e30f; row_l[r] = 0.0f; }
    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);
    simdgroup_float8x8 o8(0.0f), o9(0.0f), o10(0.0f), o11(0.0f);
    simdgroup_float8x8 o12(0.0f), o13(0.0f), o14(0.0f), o15(0.0f);
    for (uint k_tile = win_start_tg; k_tile < k_lim; k_tile += 32u) {
        bool tile_active = k_tile <= (prm.start_pos + q_sg_base + 7u);
        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        { const uint d_base = 0u; FA2_LOAD_KV_F32(kc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_QK_CHUNK(128u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint d_base = 64u; FA2_LOAD_KV_F32(kc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_QK_CHUNK(128u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active && tile_active) {
            simdgroup_store(s0, ss_sg + 0u,  32u);
            simdgroup_store(s1, ss_sg + 8u,  32u);
            simdgroup_store(s2, ss_sg + 16u, 32u);
            simdgroup_store(s3, ss_sg + 24u, 32u);
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            bool full_unmasked = (prm.win == 0u) && ((k_tile + 31u) <= (prm.start_pos + q_sg_base));
            float alpha[8];
            bool need_rescale = false;
            for (uint r = 0u; r < 8u; r++) {
                uint q_abs = prm.start_pos + q_sg_base + r;
                uint ws_r = (prm.win != 0u && q_abs + 1u > prm.win) ? (q_abs + 1u - prm.win) : 0u;
                uint kp = k_tile + lane;
                bool valid = full_unmasked || (kp >= ws_r && kp <= q_abs);
                float s = valid ? (ss_sg[r * 32u + lane] * prm.scale) : -1e30f;
                float m_tile = simd_max(s);
                float m_old = row_m[r];
                if (m_tile > -1e29f) {
                    float m_new = max(m_old, m_tile);
                    float a = (m_new > m_old) ? exp(m_old - m_new) : 1.0f;
                    if (m_new > m_old && m_old > -1e29f) need_rescale = true;
                    alpha[r] = a;
                    float p = valid ? exp(s - m_new) : 0.0f;
                    float l_tile = simd_sum(p);
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * a + l_tile;
                    sp_sg[r * 32u + lane] = half(p);
                } else {
                    alpha[r] = 1.0f;
                    sp_sg[r * 32u + lane] = 0.0h;
                }
            }
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            // P39 ARM-NR: rescale round-trip removed (timing only)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint d_base = 0u; FA2_LOAD_KV_F32(vc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_PV_CHUNK(o0, o1, o2, o3, o4, o5, o6, o7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint d_base = 64u; FA2_LOAD_KV_F32(vc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_PV_CHUNK(o8, o9, o10, o11, o12, o13, o14, o15);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_active) {
        for (uint r = 0u; r < 8u; r++) { row_l[r] = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f; }
        FA2_MMA_FINALIZE_4(o0, o1, o2, o3, 128ul, 0u);
        FA2_MMA_FINALIZE_4(o4, o5, o6, o7, 128ul, 32u);
        FA2_MMA_FINALIZE_4(o8, o9, o10, o11, 128ul, 64u);
        FA2_MMA_FINALIZE_4(o12, o13, o14, o15, 128ul, 96u);
    }
}

kernel void attn_fa2_mma_f32_128_ns(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnFlashBP& prm [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    const uint tid = tid2.x;
    const uint head = tg.x;
    const uint q_blk = (ntg.y - 1u) - tg.y;
    const uint q_base = q_blk * 32u;
    const uint k_batch = prm.k_batch;
    if (q_base >= k_batch) return;
    const uint kvh_i = head / prm.group;
    const uint q_sg_base = q_base + sg * 8u;
    const bool sg_active = q_sg_base < k_batch;
    const uint min_pos_tg = prm.start_pos + q_base;
    const uint max_pos_tg = prm.start_pos + min(q_base + 31u, k_batch - 1u);
    const uint win_start_tg = (prm.win != 0u && min_pos_tg + 1u > prm.win) ? (min_pos_tg + 1u - prm.win) : 0u;
    const uint k_lim = max_pos_tg + 1u;
    threadgroup half sq[32 * 128];
    threadgroup float4 shared4k[256];
    threadgroup half s_p[4 * 256];
    threadgroup half* skv = (threadgroup half*)shared4k;
    threadgroup float* ss_sg = ((threadgroup float*)shared4k) + sg * 256u;
    threadgroup float* so_sg = ss_sg;
    threadgroup half* sp_sg = s_p + sg * 256u;
    for (uint it = 0u; it < 8u; it++) {
        uint idx = tid + it * 128u;
        uint qr = idx >> 5u, d4 = (idx & 31u) << 2u;
        uint qp = q_base + qr;
        *(threadgroup half4*)(sq + qr * 128u + d4) = (qp < k_batch)
            ? half4(*(device const float4*)(q + ulong(qp) * prm.q_stride + ulong(head) * 128ul + d4))
            : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_m[8], row_l[8];
    for (uint r = 0u; r < 8u; r++) { row_m[r] = -1e30f; row_l[r] = 0.0f; }
    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);
    simdgroup_float8x8 o8(0.0f), o9(0.0f), o10(0.0f), o11(0.0f);
    simdgroup_float8x8 o12(0.0f), o13(0.0f), o14(0.0f), o15(0.0f);
    for (uint k_tile = win_start_tg; k_tile < k_lim; k_tile += 32u) {
        bool tile_active = k_tile <= (prm.start_pos + q_sg_base + 7u);
        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        { const uint d_base = 0u; FA2_LOAD_KV_F32(kc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_QK_CHUNK(128u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint d_base = 64u; FA2_LOAD_KV_F32(kc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_QK_CHUNK(128u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // P39 ARM-NS: scalar softmax block removed (timing only)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint d_base = 0u; FA2_LOAD_KV_F32(vc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_PV_CHUNK(o0, o1, o2, o3, o4, o5, o6, o7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint d_base = 64u; FA2_LOAD_KV_F32(vc, 128ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FA2_MMA_PV_CHUNK(o8, o9, o10, o11, o12, o13, o14, o15);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_active) {
        for (uint r = 0u; r < 8u; r++) { row_l[r] = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f; }
        FA2_MMA_FINALIZE_4(o0, o1, o2, o3, 128ul, 0u);
        FA2_MMA_FINALIZE_4(o4, o5, o6, o7, 128ul, 32u);
        FA2_MMA_FINALIZE_4(o8, o9, o10, o11, 128ul, 64u);
        FA2_MMA_FINALIZE_4(o12, o13, o14, o15, 128ul, 96u);
    }
}

"#;

const MSL_KV_SHIFT: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct KvShiftP {
    uint kvh;
    uint hd;
    uint src_base;
    uint dst_base;
    uint delta;
    uint rope_neox;
    uint rope_hf;
};

kernel void kv_shift_rope_f32(
    device float* kc [[buffer(0)]],
    device float* vc [[buffer(1)]],
    device const float* fr [[buffer(2)]],
    constant KvShiftP& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint r = tg.x, j = tg.y, tid = tid2.x, nt = nt2.x;
    uint qkv_dim = prm.kvh * prm.hd;
    ulong src_off = ulong(prm.src_base + j) * ulong(qkv_dim) + ulong(r) * prm.hd;
    ulong dst_off = ulong(prm.dst_base + j) * ulong(qkv_dim) + ulong(r) * prm.hd;
    for (uint i = tid; i < prm.hd; i += nt) {
        vc[dst_off + i] = vc[src_off + i];
    }
    uint hf = prm.rope_hf;
    if (prm.rope_neox) {
        for (uint i = tid; i < hf; i += nt) {
            float ang = -float(prm.delta) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = kc[src_off + i], b = kc[src_off + i + hf];
            kc[dst_off + i]      = a * cs - b * sn;
            kc[dst_off + i + hf] = a * sn + b * cs;
        }
    } else {
        for (uint i = tid; i < hf; i += nt) {
            float ang = -float(prm.delta) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = kc[src_off + 2u * i], b = kc[src_off + 2u * i + 1u];
            kc[dst_off + 2u * i]      = a * cs - b * sn;
            kc[dst_off + 2u * i + 1u] = a * sn + b * cs;
        }
    }
    for (uint i = 2u * hf + tid; i < prm.hd; i += nt) {
        kc[dst_off + i] = kc[src_off + i];
    }
}

kernel void kv_shift_rope_f16(
    device half* kc [[buffer(0)]],
    device half* vc [[buffer(1)]],
    device const float* fr [[buffer(2)]],
    constant KvShiftP& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint r = tg.x, j = tg.y, tid = tid2.x, nt = nt2.x;
    uint qkv_dim = prm.kvh * prm.hd;
    ulong src_off = ulong(prm.src_base + j) * ulong(qkv_dim) + ulong(r) * prm.hd;
    ulong dst_off = ulong(prm.dst_base + j) * ulong(qkv_dim) + ulong(r) * prm.hd;
    for (uint i = tid; i < prm.hd; i += nt) {
        vc[dst_off + i] = vc[src_off + i];
    }
    uint hf = prm.rope_hf;
    if (prm.rope_neox) {
        for (uint i = tid; i < hf; i += nt) {
            float ang = -float(prm.delta) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = float(kc[src_off + i]), b = float(kc[src_off + i + hf]);
            kc[dst_off + i]      = half(a * cs - b * sn);
            kc[dst_off + i + hf] = half(a * sn + b * cs);
        }
    } else {
        for (uint i = tid; i < hf; i += nt) {
            float ang = -float(prm.delta) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = float(kc[src_off + 2u * i]), b = float(kc[src_off + 2u * i + 1u]);
            kc[dst_off + 2u * i]      = half(a * cs - b * sn);
            kc[dst_off + 2u * i + 1u] = half(a * sn + b * cs);
        }
    }
    for (uint i = 2u * hf + tid; i < prm.hd; i += nt) {
        kc[dst_off + i] = kc[src_off + i];
    }
}

kernel void kv_shift_rope_q8(
    device uchar* kc [[buffer(0)]],
    device uchar* vc [[buffer(1)]],
    device const float* fr [[buffer(2)]],
    constant KvShiftP& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint r = tg.x, j = tg.y, tid = tid2.x, nt = nt2.x;
    uint nblk = prm.hd >> 5u;
    ulong head_bytes = ulong(nblk) * 36ul;
    ulong row_bytes = ulong(prm.kvh) * head_bytes;
    ulong src_off = ulong(prm.src_base + j) * row_bytes + ulong(r) * head_bytes;
    ulong dst_off = ulong(prm.dst_base + j) * row_bytes + ulong(r) * head_bytes;

    // Copy V blocks directly (4-byte aligned).
    uint v_u32 = uint(head_bytes >> 2u);
    device const uint* vs = (device const uint*)(vc + src_off);
    device uint* vd = (device uint*)(vc + dst_off);
    for (uint i = tid; i < v_u32; i += nt) vd[i] = vs[i];

    // Dequantize K -> apply inverse delta-RoPE -> re-quantize Q8_0 into dst_off.
    threadgroup float kbuf[512];
    for (uint i = tid; i < prm.hd; i += nt) {
        uint bi = i >> 5u, ib = i & 31u;
        device const uchar* kb = kc + src_off + ulong(bi) * 36ul;
        float d = *(device const float*)kb;
        kbuf[i] = d * float(((device const char*)(kb + 4u))[ib]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hf = prm.rope_hf;
    if (prm.rope_neox) {
        for (uint i = tid; i < hf; i += nt) {
            float ang = -float(prm.delta) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = kbuf[i], b = kbuf[i + hf];
            kbuf[i] = a * cs - b * sn;
            kbuf[i + hf] = a * sn + b * cs;
        }
    } else {
        for (uint i = tid; i < hf; i += nt) {
            float ang = -float(prm.delta) * fr[i];
            float sn = sin(ang), cs = cos(ang);
            float a = kbuf[2u * i], b = kbuf[2u * i + 1u];
            kbuf[2u * i] = a * cs - b * sn;
            kbuf[2u * i + 1u] = a * sn + b * cs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = nt >> 5u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    for (uint b = sg; b < nblk; b += nsg) {
        float kv = kbuf[b * 32u + lane];
        float amax = simd_max(fabs(kv));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        device uchar* dst_kb = kc + dst_off + ulong(b) * 36ul;
        if (lane == 0u) *(device float*)dst_kb = d;
        ((device char*)(dst_kb + 4u))[lane] = char(clamp(rint(kv * id), -127.0f, 127.0f));
    }
}
"#;

const MSL_ARGMAX: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct ArgmaxP { uint n; };
kernel void argmax_p1(
    device const float* x [[buffer(0)]],
    device float* pv [[buffer(1)]],
    device uint* pi [[buffer(2)]],
    constant ArgmaxP& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]],
    uint nt [[threads_per_threadgroup]])
{
    float bv = -INFINITY;
    uint bi = 0u;
    const uint stride = ntg * nt;
    for (uint i = tg * nt + tid; i < prm.n; i += stride) {
        float v = x[i];
        if (v > bv) { bv = v; bi = i; }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = bv;
    si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sv[tid + s];
            uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi > si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        pv[tg] = sv[0];
        pi[tg] = si[0];
    }
}
kernel void argmax_p2(
    device const float* pv [[buffer(0)]],
    device const uint* pi [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = pv[tid];
    si[tid] = pi[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sv[tid + s];
            uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi > si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_id[0] = si[0];
    }
}
struct SlotP { uint slot; };
kernel void argmax_p2_slot(
    device const float* pv [[buffer(0)]],
    device const uint* pi [[buffer(1)]],
    device uint* cur_id [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    constant SlotP& prm [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sv[256];
    threadgroup uint si[256];
    float my_v = pv[tid];
    uint my_i = pi[tid];
    sv[tid] = my_v;
    si[tid] = my_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sv[tid + s];
            uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi > si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint best = si[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sv[tid] = (my_i == best) ? -INFINITY : my_v;
    si[tid] = my_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sv[tid + s];
            uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi > si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        cur_id[0] = best;
        out_ids[prm.slot] = best;
        out_ids[512u + prm.slot] = si[0];
    }
}
struct EmbedQ6P { ulong base_off; uint blocks; float scale; };
kernel void embed_q6k_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg) * 210ul;
    uint half_idx = tid >> 5u;
    uint l = tid & 31u;
    device const uchar* ql = blk + half_idx * 64u;
    device const uchar* qh = blk + 128u + half_idx * 32u;
    device const char* sc = (device const char*)(blk + 192u + half_idx * 8u);
    float d = float(*(device const half*)(blk + 208u)) * prm.scale;
    uint is = l >> 4u;
    float d1 = d * float(sc[is]);
    float d2 = d * float(sc[is + 2u]);
    float d3 = d * float(sc[is + 4u]);
    float d4 = d * float(sc[is + 6u]);
    uint ql0 = ql[l];
    uint ql32 = ql[l + 32u];
    uint qhl = qh[l];
    float q1 = float(int((ql0 & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32);
    float q2 = float(int((ql32 & 0x0Fu) | (((qhl >> 2u) & 0x03u) << 4)) - 32);
    float q3 = float(int((ql0 >> 4u) | (((qhl >> 4u) & 0x03u) << 4)) - 32);
    float q4 = float(int((ql32 >> 4u) | (((qhl >> 6u) & 0x03u) << 4)) - 32);
    uint base = tg * 256u + half_idx * 128u + l;
    out[base]       = d1 * q1;
    out[base + 32u] = d2 * q2;
    out[base + 64u] = d3 * q3;
    out[base + 96u] = d4 * q4;
}
kernel void embed_q6k_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg.x) * 210ul;
    uint half_idx = tid >> 5u;
    uint l = tid & 31u;
    device const uchar* ql = blk + half_idx * 64u;
    device const uchar* qh = blk + 128u + half_idx * 32u;
    device const char* sc = (device const char*)(blk + 192u + half_idx * 8u);
    float d = float(*(device const half*)(blk + 208u)) * prm.scale;
    uint is = l >> 4u;
    float d1 = d * float(sc[is]);
    float d2 = d * float(sc[is + 2u]);
    float d3 = d * float(sc[is + 4u]);
    float d4 = d * float(sc[is + 6u]);
    uint ql0 = ql[l];
    uint ql32 = ql[l + 32u];
    uint qhl = qh[l];
    float q1 = float(int((ql0 & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32);
    float q2 = float(int((ql32 & 0x0Fu) | (((qhl >> 2u) & 0x03u) << 4)) - 32);
    float q3 = float(int((ql0 >> 4u) | (((qhl >> 4u) & 0x03u) << 4)) - 32);
    float q4 = float(int((ql32 >> 4u) | (((qhl >> 6u) & 0x03u) << 4)) - 32);
    ulong base = ulong(p) * ulong(prm.blocks * 256u) + ulong(tg.x) * 256u + half_idx * 128u + l;
    out[base]       = d1 * q1;
    out[base + 32u] = d2 * q2;
    out[base + 64u] = d3 * q3;
    out[base + 96u] = d4 * q4;
}
kernel void embed_q4k_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 144ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg) * 144ul;
    half2 dm = *(device const half2*)blk;
    float d = float(dm.x) * prm.scale;
    float dmin = float(dm.y) * prm.scale;
    uint c = tid >> 5u;
    uint l = tid & 31u;
    device const uchar* sc = blk + 4u;
    uint is0 = 2u * c, is1 = is0 + 1u;
    uint sc0, m0, sc1, m1;
    if (is0 < 4u) {
        sc0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u;
        sc1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u;
    } else {
        sc0 = (sc[is0 + 4u] & 0x0Fu) | ((sc[is0 - 4u] >> 6u) << 4u);
        m0  = (sc[is0 + 4u] >> 4u)   | ((sc[is0] >> 6u) << 4u);
        sc1 = (sc[is1 + 4u] & 0x0Fu) | ((sc[is1 - 4u] >> 6u) << 4u);
        m1  = (sc[is1 + 4u] >> 4u)   | ((sc[is1] >> 6u) << 4u);
    }
    uint qb = blk[16u + c * 32u + l];
    uint base = tg * 256u + c * 64u + l;
    out[base]       = d * float(sc0) * float(qb & 0x0Fu) - dmin * float(m0);
    out[base + 32u] = d * float(sc1) * float(qb >> 4u)   - dmin * float(m1);
}
kernel void embed_q4k_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 144ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg.x) * 144ul;
    half2 dm = *(device const half2*)blk;
    float d = float(dm.x) * prm.scale;
    float dmin = float(dm.y) * prm.scale;
    uint c = tid >> 5u;
    uint l = tid & 31u;
    device const uchar* sc = blk + 4u;
    uint is0 = 2u * c, is1 = is0 + 1u;
    uint sc0, m0, sc1, m1;
    if (is0 < 4u) {
        sc0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u;
        sc1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u;
    } else {
        sc0 = (sc[is0 + 4u] & 0x0Fu) | ((sc[is0 - 4u] >> 6u) << 4u);
        m0  = (sc[is0 + 4u] >> 4u)   | ((sc[is0] >> 6u) << 4u);
        sc1 = (sc[is1 + 4u] & 0x0Fu) | ((sc[is1 - 4u] >> 6u) << 4u);
        m1  = (sc[is1 + 4u] >> 4u)   | ((sc[is1] >> 6u) << 4u);
    }
    uint qb = blk[16u + c * 32u + l];
    ulong base = ulong(p) * ulong(prm.blocks * 256u) + ulong(tg.x) * 256u + c * 64u + l;
    out[base]       = d * float(sc0) * float(qb & 0x0Fu) - dmin * float(m0);
    out[base + 32u] = d * float(sc1) * float(qb >> 4u)   - dmin * float(m1);
}
kernel void embed_q8_0_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 34ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg) * 34ul;
    float d = float(*(device const half*)blk) * prm.scale;
    out[tg * 32u + tid] = d * float(char(blk[2u + tid]));
}
kernel void embed_q8_0_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 34ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg.x) * 34ul;
    float d = float(*(device const half*)blk) * prm.scale;
    out[ulong(p) * ulong(prm.blocks * 32u) + ulong(tg.x) * 32u + tid] = d * float(char(blk[2u + tid]));
}
kernel void embed_q4_0_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 18ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg) * 18ul;
    float d = float(*(device const half*)blk) * prm.scale;
    uint byte = blk[2u + tid];
    uint base = tg * 32u + tid;
    out[base]       = d * float(int(byte & 0x0Fu) - 8);
    out[base + 16u] = d * float(int(byte >> 4u) - 8);
}
kernel void embed_q4_0_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 18ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg.x) * 18ul;
    float d = float(*(device const half*)blk) * prm.scale;
    uint byte = blk[2u + tid];
    ulong base = ulong(p) * ulong(prm.blocks * 32u) + ulong(tg.x) * 32u + tid;
    out[base]       = d * float(int(byte & 0x0Fu) - 8);
    out[base + 16u] = d * float(int(byte >> 4u) - 8);
}
kernel void embed_q5k_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 176ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg) * 176ul;
    half2 dm = *(device const half2*)blk;
    float d = float(dm.x) * prm.scale;
    float dmin = float(dm.y) * prm.scale;
    uint c = tid >> 5u;
    uint l = tid & 31u;
    device const uchar* sc = blk + 4u;
    uint is0 = 2u * c, is1 = is0 + 1u;
    uint sc0, m0, sc1, m1;
    if (is0 < 4u) {
        sc0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u;
        sc1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u;
    } else {
        sc0 = (sc[is0 + 4u] & 0x0Fu) | ((sc[is0 - 4u] >> 6u) << 4u);
        m0  = (sc[is0 + 4u] >> 4u)   | ((sc[is0] >> 6u) << 4u);
        sc1 = (sc[is1 + 4u] & 0x0Fu) | ((sc[is1 - 4u] >> 6u) << 4u);
        m1  = (sc[is1 + 4u] >> 4u)   | ((sc[is1] >> 6u) << 4u);
    }
    uint hb = blk[16u + l];
    uint qb = blk[48u + c * 32u + l];
    uint q0 = (qb & 0x0Fu) + (((hb >> (2u * c)) & 1u) << 4u);
    uint q1 = (qb >> 4u)   + (((hb >> (2u * c + 1u)) & 1u) << 4u);
    uint base = tg * 256u + c * 64u + l;
    out[base]       = d * float(sc0) * float(q0) - dmin * float(m0);
    out[base + 32u] = d * float(sc1) * float(q1) - dmin * float(m1);
}
kernel void embed_q5k_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 176ul;
    device const uchar* blk = w + prm.base_off + ulong(tok) * row_bytes + ulong(tg.x) * 176ul;
    half2 dm = *(device const half2*)blk;
    float d = float(dm.x) * prm.scale;
    float dmin = float(dm.y) * prm.scale;
    uint c = tid >> 5u;
    uint l = tid & 31u;
    device const uchar* sc = blk + 4u;
    uint is0 = 2u * c, is1 = is0 + 1u;
    uint sc0, m0, sc1, m1;
    if (is0 < 4u) {
        sc0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u;
        sc1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u;
    } else {
        sc0 = (sc[is0 + 4u] & 0x0Fu) | ((sc[is0 - 4u] >> 6u) << 4u);
        m0  = (sc[is0 + 4u] >> 4u)   | ((sc[is0] >> 6u) << 4u);
        sc1 = (sc[is1 + 4u] & 0x0Fu) | ((sc[is1 - 4u] >> 6u) << 4u);
        m1  = (sc[is1 + 4u] >> 4u)   | ((sc[is1] >> 6u) << 4u);
    }
    uint hb = blk[16u + l];
    uint qb = blk[48u + c * 32u + l];
    uint q0 = (qb & 0x0Fu) + (((hb >> (2u * c)) & 1u) << 4u);
    uint q1 = (qb >> 4u)   + (((hb >> (2u * c + 1u)) & 1u) << 4u);
    ulong base = ulong(p) * ulong(prm.blocks * 256u) + ulong(tg.x) * 256u + c * 64u + l;
    out[base]       = d * float(sc0) * float(q0) - dmin * float(m0);
    out[base + 32u] = d * float(sc1) * float(q1) - dmin * float(m1);
}
kernel void embed_f16_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 64ul;
    device const half* row = (device const half*)(w + prm.base_off + ulong(tok) * row_bytes);
    uint idx = tg * 32u + tid;
    out[idx] = float(row[idx]) * prm.scale;
}
kernel void embed_f16_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 64ul;
    device const half* row = (device const half*)(w + prm.base_off + ulong(tok) * row_bytes);
    uint idx = tg.x * 32u + tid;
    out[ulong(p) * ulong(prm.blocks * 32u) + ulong(idx)] = float(row[idx]) * prm.scale;
}
kernel void embed_bf16_g(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint tok = tok_buf[0];
    ulong row_bytes = ulong(prm.blocks) * 64ul;
    device const ushort* row = (device const ushort*)(w + prm.base_off + ulong(tok) * row_bytes);
    uint idx = tg * 32u + tid;
    out[idx] = as_type<float>(uint(row[idx]) << 16u) * prm.scale;
}
kernel void embed_bf16_b(
    device const uchar* w [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedQ6P& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint p = tg.y;
    uint tok = tok_buf[p];
    ulong row_bytes = ulong(prm.blocks) * 64ul;
    device const ushort* row = (device const ushort*)(w + prm.base_off + ulong(tok) * row_bytes);
    uint idx = tg.x * 32u + tid;
    out[ulong(p) * ulong(prm.blocks * 32u) + ulong(idx)] = as_type<float>(uint(row[idx]) << 16u) * prm.scale;
}
kernel void argmax_p1_b(
    device const float* x [[buffer(0)]],
    device float* pv [[buffer(1)]],
    device uint* pi [[buffer(2)]],
    constant ArgmaxP& prm [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 nt2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, nt = nt2.x;
    uint bp = tg.y;
    device const float* xp = x + ulong(bp) * ulong(prm.n);
    float bv = -INFINITY;
    uint bi = 0u;
    const uint stride = ntg.x * nt;
    for (uint i = tg.x * nt + tid; i < prm.n; i += stride) {
        float v = xp[i];
        if (v > bv) { bv = v; bi = i; }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = bv;
    si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sv[tid + s];
            uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi > si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        pv[bp * 256u + tg.x] = sv[0];
        pi[bp * 256u + tg.x] = si[0];
    }
}
kernel void argmax_p2_b(
    device const float* pv [[buffer(0)]],
    device const uint* pi [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint bp = tg.y;
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = pv[bp * 256u + tid];
    si[tid] = pi[bp * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sv[tid + s];
            uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi > si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_ids[bp] = si[0];
    }
}
"#;

#[cfg(target_os = "macos")]
pub struct Runtime {
    device: Device,
    queue: CommandQueue,
    pipes: Pipes,
    q4v2_on: bool,
    q4v3_on: bool,
    q6v2_on: bool,
    q6v3_on: bool,
    q6v5_on: bool,
    q2v2_on: bool,
    q2v3_on: bool,
    keel_pipe: std::cell::RefCell<Option<(ComputePipelineState, usize)>>,     // (pipeline, rows_per_tg) for Op::KeelMlp
    keel_dual_pipe: std::cell::RefCell<Option<ComputePipelineState>>, // lazy pipeline for Op::KeelDual
    keel_q4_on: bool, // GEMMA_KEEL_Q4: Keel-generated Q4_0 kernel for plain Gemma matvecs
    keel_q4_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>, // lazy per-(out,inn) Keel Q4 pipelines
    keel_q6k_on: bool, // GEMMA_KEEL_Q6K: Keel-generated Q6_K kernel for lm_head
    keel_q6k_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u32), ComputePipelineState>>, // lazy per-(out,inn,cap_bits) Keel Q6_K pipelines
    keel_q4_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), ComputePipelineState>>,
    keel_q6k_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u32, usize, bool, bool), ComputePipelineState>>,
    keel_q4k_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q4k_geo_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize), ComputePipelineState>>, // ROUND15: per-(out,inn,nsg,nr) Q4_K geometry-variant pipelines
    keel_qkv_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), ComputePipelineState>>, // ROUND12: lazy per-(qk_rows,v_rows,inn) fused QKV pipelines
    keel_q4k_id_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q6k_id_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q5k_id_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q4k_dual_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q8_0_id_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q6k_vec_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u32), ComputePipelineState>>, // ROUND8 vec variant
    keel_q6k_id_vec_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>, // ROUND8 vec variant
    keel_q6k_id_rpt_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>, // ROUND8 rpt4 variant
    keel_q6k_id_fma_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>, // ROUND11 fma variant
    keel_q6k_id_tpk_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>, // ROUND14 transposed-layout (repack) variant
    keel_q6k_id_gsw_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64, usize), ComputePipelineState>>, // ROUND13 gsw variant
    keel_q6k_id_gpf_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>, // ROUND13 gpf variant
    keel_q4k_dual_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q4k_dual_sel_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q4k_dual_sel_wide_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q4k_idx3_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q4k_dual_v_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    keel_q4k_dual_sel_v_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64, usize), ComputePipelineState>>,
    keel_q4k_grp_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_grp_b_pipes: std::cell::RefCell<std::collections::HashMap<(u8, usize, usize, u32, bool), ComputePipelineState>>, // PHASE37: grouped-expert DIRECT_B MMA pipes, per (fmt tag, out, inn, cap bits, PHASE40 exit flag)
    keel_q4k_bw_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), ComputePipelineState>>, // Q4-D S9: weight-residual DIRECT_B pipes, per (out, inn, k key)
    keel_q6k_bw_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u32, usize), ComputePipelineState>>, // Q4-D S9: per (out, inn, cap bits, k key)
    keel_q8_0_bw_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), ComputePipelineState>>, // Q4-D S9: per (out, inn, k key)
    keel_grp_bw_pipes: std::cell::RefCell<std::collections::HashMap<(u8, usize, usize, u32, bool), ComputePipelineState>>, // Q4-D S9: grouped-expert weight-residual pipes, keyed like keel_grp_b_pipes
    keel_q4k_bw3_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), ComputePipelineState>>, // Q4-D S10: fused 3-product weight-residual pipes
    keel_q6k_bw3_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u32, usize), ComputePipelineState>>,
    keel_q8_0_bw3_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), ComputePipelineState>>,
    keel_grp_bw3_pipes: std::cell::RefCell<std::collections::HashMap<(u8, usize, usize, u32, bool), ComputePipelineState>>, // Q4-D S10: grouped fused 3-product pipes
    keel_q4k_comb_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q6k_comb_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>,
    moe_route_pipe: std::cell::RefCell<Option<(ComputePipelineState, ComputePipelineState)>>,
    moe_fma_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_silu_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    p39_arm_pipes: std::cell::RefCell<Vec<Option<ComputePipelineState>>>,
    moe_gather_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_bcombine_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_combine_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_route1_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_fma0_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_topk2_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_dot2_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_dot2w_pipes: std::cell::RefCell<std::collections::HashMap<u32, ComputePipelineState>>, // ROUND12: dot2 per-TG-width variants
    q6k_v5_idx_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    pub(crate) moe_argmax_fresh: std::cell::Cell<bool>,
    moe_topk3_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_dot2f_pipe: std::cell::RefCell<Option<ComputePipelineState>>, // ROUND12: fused dot2+topk (last-TG selection)
    moe_dot2b_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    moe_topk3b_pipe: std::cell::RefCell<Option<ComputePipelineState>>,
    keel_q4k_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), ComputePipelineState>>,
    keel_q5k_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q5k_geo_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize), ComputePipelineState>>, // ROUND12: per-(out,inn,nsg,nr) Q5_K geometry-variant pipelines
    keel_q5k_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), ComputePipelineState>>,
    keel_q8_0_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q2k_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_q2k_idx_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), ComputePipelineState>>, // Q4-D stage 8: indexed (grouped) Q2_K pipes, keyed (rows, cols, x_stride)
    keel_f32_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    q4x_pipes: std::cell::RefCell<std::collections::HashMap<&'static str, ComputePipelineState>>,
    keel_mxfp4_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_mxfp4_grp_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize, u8), ComputePipelineState>>, // PHASE26: grouped MXFP4 MoE (rows, cols, nsg, nr, kind 0=gateup 1=down)
    keel_q8_0_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), ComputePipelineState>>,
    keel_f16_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_f16_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), ComputePipelineState>>,
    keel_bf16_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize), ComputePipelineState>>,
    keel_bf16_b_pipes: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), ComputePipelineState>>,
    pub prefill_fp16_mma: bool, // UNDERKEEL_PREFILL_FP32=1 disables FP16-MMA prefill for k>=9
    keel_attn_on: bool, // GEMMA_KEEL_ATTN: coalesced attn_g_v2 (f32 + f16)
    arena_private_on: bool, // GEMMA_ARENA_PRIVATE: StorageModePrivate weight arena via blit staging
    arena_stage: Option<Buffer>, // temporary 64 MiB staging buffer during private arena load
    embed_q6k: Option<(TensorRef, usize, f32)>, // (wemb, hidden, embed_scale) for GPU embed
    argmax_buf: Buffer, // 256*f32 + 256*u32 + cur_id + out_ids[1024] scratch for GPU argmax
    batch_buf: Buffer,  // 72 KiB scratch for batched embed (k<=512) + argmax_b
    x_ht_buf: Option<Buffer>, // lazy private scratch for DIRECT_B transposed-half activations x_ht[cols][k_pad]
    splitk_buf: Buffer, // 2 MiB scratch for Split-K FlashDecoding (ml + partial O)
    splitk_on: bool,    // LLM_SPLITK: Split-K FlashDecoding at npos >= 256 (default ON)
    fa_mode: std::sync::atomic::AtomicU32, // PHASE21/22/23: UNDERKEEL_FA_DECODE mode (0=off, 1=v1 serial chain, 3=v3 parallel shape, 4=v3 + direct-output short lengths; KL-class config, default off)
    fa_sel: u32, // PHASE22: env-selected FA version that set_fa_decode(true) restores
    untracked_on: bool,
    concurrent_on: bool,
    /// PHASE27: shared-event chain for async submission — the core
    /// buffers are hazard-untracked, so command buffers on the queue
    /// do NOT serialize against each other; chained buffers wait /
    /// signal this event to restore exact ordering (see
    /// chain_cmd_begin). chain_val = last signaled value (0 = none).
    chain_event: Option<SharedEvent>,
    chain_val: u64,
    arena: Option<Buffer>,
    arena_cap: u64,
    arena_cur: u64,
    act: Option<Buffer>,
    act_cap: u64,
    act_cur: u64,
    /// Bounded expert staging buffer (Qwen3.5-122B): the current
    /// layer's selected experts, pread per token by the driver.
    stage_buf: Option<Buffer>,
    /// Recurrent-state buffer (DeltaNet state + conv state),
    /// zeroed by the driver at cache creation.
    state_buf: Option<Buffer>,
    /// Snapshot copy of the recurrent-state buffer (spec-decode
    /// Stage 4): blit-copied to/from `state_buf` by
    /// snapshot_state/restore_state.
    state_snap: Option<Buffer>,
    /// Model key the current arena + graph were built for.
    pub graph_key: usize,
    pub graph: Option<Graph>,
    pub stat_enc: f64,
    pub stat_wall: f64,
    pub stat_n: u64,
}

/// Point a Keel matvec at every selected expert in one launch. Grid depth
/// is the expert count: threadgroup z selects `eid[z]`, and that expert's
/// rows land at `y[z * rows + row]`. One small expert cannot fill the GPU,
/// so the eight selected experts share the dispatch.
fn indexed_expert_msl(src: String, stride: u64, rows: u64, x_stride: u64, groups: u64) -> String {
    let src = src.replacen(
        "device const uchar* w [[buffer(0)]],",
        "device const uchar* w_base [[buffer(0)]],",
        1,
    );
    let src = src.replacen(
        "device const float* x [[buffer(1)]],",
        "device const float* x_base [[buffer(1)]],",
        1,
    );
    let src = src.replacen(
        "device float* y [[buffer(2)]],",
        "device float* y_base [[buffer(2)]],\n    device const uint* eid [[buffer(3)]],",
        1,
    );
    let needle = "uint tg [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]])\n{";
    let insert = format!(
        "uint tg_lin [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]])\n{{\n    uint slot = tg_lin / {groups}u;\n    uint tg = tg_lin - slot * {groups}u;\n    device const uchar* w = w_base + ulong(eid[slot]) * {stride}ul;\n    device const float* x = x_base + ulong(slot) * {x_stride}ul;\n    device float* y = y_base + ulong(slot) * {rows}ul;"
    );
    assert!(
        src.contains(needle),
        "Keel matvec source did not match the indexed-expert header"
    );
    src.replacen(needle, &insert, 1)
}

/// PHASE37: grouped-expert variant of a keel DIRECT_B batch (FP16-MMA)
/// kernel. The stock batch kernel multiplies ONE weight matrix by a
/// [k][inn] activation batch whose transpose lives in x_ht. The grouped
/// form multiplies, in ONE dispatch, every active expert's matrix by
/// that expert's contiguous slice of the grouped activation rows:
/// threadgroup z selects the group, buffer(4) carries the same
/// (eid, first row, count) descriptors the CPU grouping already
/// writes, k_len becomes the group's own count, the weight base gains
/// eid * stride, and every x_ht / y token index gains the group's
/// first row. Unlike the ROUND10 grouped-tile kernel — scalar FP32
/// math, gate/up only, weight dequantized per 4-row sub-batch — this
/// is the tensor-core DIRECT_B body verbatim, applied to all three
/// expert projections; the only new arithmetic is index arithmetic.
/// Reduction order per output is the DIRECT_B order (KL-class, the
/// Phase 36 class), not the indexed kernel's.
/// PHASE40: fagate override for the grouped-body early exit
/// (-1 = env, 0 = off, 1 = on). Mirrors the Phase 39 hybrid
/// override pattern, but lives here: the flag is consumed at
/// grouped-pipe build time in this module.
static P40_EXIT_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_p40_exit_override(v: i32) {
    P40_EXIT_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn p40_exit_override() -> i32 {
    P40_EXIT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// PHASE40 (promoted): override wins; otherwise the env
/// (UNDERKEEL_P40_EXIT defaults ON as the scoped MoE prefill
/// default; =0 opts out to the Phase 39 class exactly, since the
/// exit only skips threadgroups that write nothing).
fn p40_exit_enabled() -> bool {
    match p40_exit_override() {
        0 => false,
        1 => true,
        _ => std::env::var("UNDERKEEL_P40_EXIT").map(|v| v != "0").unwrap_or(true),
    }
}

fn grouped_expert_mma_msl(src: String, stride: u64) -> String {
    // PHASE40: when enabled, add an early return for threadgroups
    // whose token tile starts beyond the group count (they would
    // otherwise run the full dequant+MMA loop and write nothing;
    // n_lim == 0 in the epilogue, so this is bit-identical).
    let p40_exit = p40_exit_enabled();
    let needle = "    constant uint2& kp [[buffer(3)]],";
    assert!(src.contains(needle), "grouped MMA: kp buffer needle");
    let src = src.replacen(
        needle,
        "    constant uint2& kp [[buffer(3)]],\n    device const uint* groups [[buffer(4)]],",
        1,
    );
    let needle = "    uint2 tg [[threadgroup_position_in_grid]],";
    assert!(src.contains(needle), "grouped MMA: tg needle");
    let src = src.replacen(needle, "    uint3 tg [[threadgroup_position_in_grid]],", 1);
    let needle = "    uint2 tid2 [[thread_position_in_threadgroup]])";
    assert!(src.contains(needle), "grouped MMA: tid2 needle");
    let src = src.replacen(needle, "    uint3 tid2 [[thread_position_in_threadgroup]])", 1);
    let needle = "    const uint k_len = kp.x;";
    assert!(src.contains(needle), "grouped MMA: k_len needle");
    let exit_line = if p40_exit {
        "\n    if (tg.y * 64u >= k_len) return;"
    } else {
        ""
    };
    let src = src.replacen(
        needle,
        &format!("    const uint grp = tg.z;\n    const uint eid = groups[grp * 3u];\n    const uint tok_base = groups[grp * 3u + 1u];\n    const uint k_len = groups[grp * 3u + 2u];{exit_line}"),
        1,
    );
    let needle = "    device const uchar* row_p = w + ulong(min(tg_row + r_loc,";
    assert!(src.contains(needle), "grouped MMA: row_p needle");
    let src = src.replacen(
        needle,
        &format!("    device const uchar* row_p = w + ulong(eid) * {stride}ul + ulong(min(tg_row + r_loc,"),
        1,
    );
    assert!(src.contains("* k_pad + n_base"), "grouped MMA: x_ht needle");
    let src = src.replace("* k_pad + n_base", "* k_pad + tok_base + n_base");
    assert!(src.contains("y[ulong(n_base + pl)"), "grouped MMA: y needle");
    src.replace("y[ulong(n_base + pl)", "y[ulong(tok_base + n_base + pl)")
}

/// ROUND13 (copy-only): slot-interleaved variant of indexed_expert_msl.
/// Stock mapping is slot-major (slot = tg_lin / groups): one expert's
/// whole row range streams before the next expert's TGs issue. This
/// variant interleaves: slot = tg_lin % slots, tg = tg_lin / slots, so
/// concurrently-issued TGs span all selected experts at once. Only the
/// (slot, tg) assignment to linear TG ids changes; every (slot, row)
/// output element is computed by identical arithmetic and written to
/// the identical y slot, so results are bit-identical by construction.
fn indexed_expert_msl_gsw(src: String, stride: u64, rows: u64, x_stride: u64, slots: u64) -> String {
    let src = src.replacen(
        "device const uchar* w [[buffer(0)]],",
        "device const uchar* w_base [[buffer(0)]],",
        1,
    );
    let src = src.replacen(
        "device const float* x [[buffer(1)]],",
        "device const float* x_base [[buffer(1)]],",
        1,
    );
    let src = src.replacen(
        "device float* y [[buffer(2)]],",
        "device float* y_base [[buffer(2)]],\n    device const uint* eid [[buffer(3)]],",
        1,
    );
    let needle = "uint tg [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]])\n{";
    let insert = format!(
        "uint tg_lin [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]])\n{{\n    uint slot = tg_lin % {slots}u;\n    uint tg = tg_lin / {slots}u;\n    device const uchar* w = w_base + ulong(eid[slot]) * {stride}ul;\n    device const float* x = x_base + ulong(slot) * {x_stride}ul;\n    device float* y = y_base + ulong(slot) * {rows}ul;"
    );
    assert!(
        src.contains(needle),
        "Keel matvec source did not match the indexed-expert header (gsw)"
    );
    src.replacen(needle, &insert, 1)
}

/// PHASE26: geometry for the grouped MXFP4 MoE kernels (simdgroups per
/// threadgroup, rows per simdgroup). UNDERKEEL_MXFP4_GEO="nsg,nr"
/// overrides the default for screening. Per-row math is independent
/// of (nsg, nr) — see mxfp4_grp_src.
/// PHASE27: default flipped (4, 4) -> (2, 2). On the chained async
/// path, three paired rotations (11/11 pairs positive for every
/// sub-16-rows/TG variant) priced fewer rows per threadgroup at
/// ~+1.5%: (2,2) paired deltas +0.84/+1.04 (median +0.94) over the
/// (4,4) control. Phase 26's sync-path screen could not separate
/// these cells from drift; the async path's rotations could.
pub(crate) fn mxfp4_grp_geo() -> (usize, usize) {
    static G: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        let raw = std::env::var("UNDERKEEL_MXFP4_GEO").unwrap_or_default();
        let mut it = raw.split(',').filter_map(|s| s.trim().parse::<usize>().ok());
        match (it.next(), it.next()) {
            (Some(a), Some(b)) if (1..=8).contains(&a) && (1..=16).contains(&b) => (a, b),
            _ => (2, 2),
        }
    })
}

/// PHASE26: MSL for the grouped MXFP4 MoE kernels. kind 0 = gateup
/// (dual matrix + biases + clamped SwigluOAI), kind 1 = down (single
/// matrix + bias, slot-strided x/y). The accumulation body is a
/// line-mirror of keel's msl_mxfp4: lane>>2 block stride 8, 4 lanes per
/// block, per-row simd_sum — bit-identical per-row results.
fn mxfp4_grp_src(rows: usize, cols: usize, nsg: usize, nr: usize, kind: u8) -> String {
    let nb = cols / 32;
    let row_bytes = nb * 17;
    // PHASE27 (screened, REJECTED): an integer decode of this table
    // (v = m0 for e=0, (2+m0)<<(e-1) for e>=1) is bit-exact but
    // measured ~19% SLOWER than the select chain (49.4-50.8 vs
    // 61.7-63.6 paired) — the uint->float conversions cost more
    // than the selects they replaced. Do not re-attempt without a
    // conversion-free form.
    // PHASE28 (timing-only ablation arms, output garbage by design):
    // UNDERKEEL_MXFP4_ABLATE=decode swaps the select-chain tab for a
    // bare conversion (prices the decode ALU share); =loads pins
    // every block load to block 0 (prices the DRAM weight-traffic
    // share). Never set outside a pricing run.
    let ablate = std::env::var("UNDERKEEL_MXFP4_ABLATE").unwrap_or_default();
    // PHASE28 candidate C2: UNDERKEEL_MXFP4_TAB=lut stages the 16
    // unscaled table constants in threadgroup memory once per
    // threadgroup; keel_mxfp4_tab becomes a single TG load. The
    // per-block scale d stays outside the dot, so values and
    // accumulation order are unchanged (bit-identical by
    // construction). (A simd_shuffle register table was rejected
    // at design time: the b-loop trip count is per-lane, and a
    // shuffle sourcing an exited lane is undefined.)
    // PHASE28: the LUT decode is the grouped kernels' DEFAULT
    // (paired screen: +11.2 tok/s median over the select chain,
    // 15/15 runs separated; bit-identical per-row math, greedy
    // md5 unchanged). UNDERKEEL_MXFP4_TAB=stock restores the
    // select-chain tab for A/B purposes.
    let lut_tab = ablate != "decode"
        && std::env::var("UNDERKEEL_MXFP4_TAB").map(|v| v != "stock").unwrap_or(true);
    let lut_fill = if lut_tab {
        "    threadgroup float mxfp4_lut[16];\n    { uint tid_tg = sg * 32u + lane; if (tid_tg < 16u) { mxfp4_lut[tid_tg] = keel_mxfp4_tab_scalar(tid_tg); } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    } else {
        ""
    };
    let tab = if ablate == "decode" {
        r#"inline float keel_mxfp4_tab(uint nib) {
    return float(nib);
}
"#
    } else if lut_tab {
        r#"inline float keel_mxfp4_tab_scalar(uint nib) {
    uint m = nib & 7u;
    float v = m <= 4u ? float(m) : (m == 5u ? 6.0f : (m == 6u ? 8.0f : 12.0f));
    return (nib & 8u) != 0u ? -v : v;
}
inline float keel_mxfp4_tab(uint nib, threadgroup float* lut) {
    return lut[nib];
}
"#
    } else {
        r#"inline float keel_mxfp4_tab(uint nib) {
    uint m = nib & 7u;
    float v = m <= 4u ? float(m) : (m == 5u ? 6.0f : (m == 6u ? 8.0f : 12.0f));
    return (nib & 8u) != 0u ? -v : v;
}
"#
    };
    let blkoff = if ablate == "loads" { "0ul" } else { "ulong(b) * 17ul" };
    // Per-row body for one matrix whose row-block base is `rows_v`
    // (a device uchar* at first_row), accumulating into sum{sfx}{r}.
    let row_body = |rows_v: &str, sfx: &str| -> String {
        let mut s = String::new();
        for r in 0..nr {
            s.push_str(&format!(
                r#"        {{
            device const uchar* rb = {rows_v} + {r}ul * {row_bytes}ul + {blkoff};
            uint e = rb[0];
            float d = e < 2u ? as_type<float>(0x00200000u << e) : as_type<float>((e - 1u) << 23u);
            packed_uchar4 q0 = *(device const packed_uchar4*)(rb + 1u + qoff);
            packed_uchar4 q1 = *(device const packed_uchar4*)(rb + 5u + qoff);
            float4 t0 = float4(keel_mxfp4_tab((uint(q0.x) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q0.y) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q0.z) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q0.w) >> qsh) & 0xFu));
            float4 t1 = float4(keel_mxfp4_tab((uint(q1.x) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q1.y) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q1.z) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q1.w) >> qsh) & 0xFu));
            sum{sfx}{r} += d * (dot(t0, x0) + dot(t1, x1));
        }}
"#
            ));
        }
        if lut_tab {
            s = s.replace("& 0xFu)", "& 0xFu, mxfp4_lut)");
        }
        s
    };
    let sums_decl = |sfx: &str| -> String {
        let parts: Vec<String> = (0..nr).map(|r| format!("sum{sfx}{r} = 0.0f")).collect();
        format!("    float {};\n", parts.join(", "))
    };
    let simd_sums = |sfx: &str| -> String {
        (0..nr)
            .map(|r| format!("    float t{sfx}{r} = simd_sum(sum{sfx}{r});\n"))
            .collect()
    };
    if kind == 0 {
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
{tab}// Keel MXFP4 grouped gate+up (PHASE26): slot-major grid over the
// selected experts; per-row accumulation identical to msl_mxfp4.
// y[slot] = SwigluOAI(gate_e . x + gbias_e, up_e . x + ubias_e).
struct GrpP {{ uint groups; uint has_gb; uint has_ub; }};
kernel void keel_mxfp4_gateup(
    device const uchar* wg [[buffer(0)]],
    device const uchar* wu [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* eid [[buffer(4)]],
    device const float* gb [[buffer(5)]],
    device const float* ub [[buffer(6)]],
    constant GrpP& prm [[buffer(7)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint slot = tg_lin / prm.groups;
    const uint tg = tg_lin - slot * prm.groups;
    const uint e = eid[slot];
    device const uchar* wgs = wg + ulong(e) * {erows}ul;
    device const uchar* wus = wu + ulong(e) * {erows}ul;
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 3u;
    const uint qoff = il & 15u;
    const uint qsh = il >= 16u ? 4u : 0u;
{lut_fill}    device const uchar* rows_g = wgs + ulong(first_row) * {row_bytes}ul;
    device const uchar* rows_u = wus + ulong(first_row) * {row_bytes}ul;
{sg_decl}{su_decl}    for (uint b = ix; b < {nb}u; b += 8u) {{
        device const float* xb = x + b * 32u + il;
        float4 x0 = *(device const float4*)(xb);
        float4 x1 = *(device const float4*)(xb + 4u);
{body_g}{body_u}    }}
{simd_g}{simd_u}    if (lane == 0u) {{
{writes}    }}
}}
"#,
            tab = tab,
            lut_fill = lut_fill,
            erows = rows * row_bytes,
            nsg = nsg,
            nr = nr,
            row_bytes = row_bytes,
            nb = nb,
            sg_decl = sums_decl("g"),
            su_decl = sums_decl("u"),
            body_g = row_body("rows_g", "g"),
            body_u = row_body("rows_u", "u"),
            simd_g = simd_sums("g"),
            simd_u = simd_sums("u"),
            writes = (0..nr)
                .map(|r| format!(
                    "        {{ uint row = first_row + {r}u; float gv = tg{r} + (prm.has_gb ? gb[ulong(e) * {rows}u + row] : 0.0f); float uv = tu{r} + (prm.has_ub ? ub[ulong(e) * {rows}u + row] : 0.0f); float xx = min(gv, 7.0f); float yy = clamp(uv, -7.0f, 7.0f); y[ulong(slot) * {rows}u + row] = (xx / (1.0f + exp(-1.702f * xx))) * (yy + 1.0f); }}\n",
                    rows = rows
                ))
                .collect::<String>()
        )
    } else {
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
{tab}// Keel MXFP4 grouped down (PHASE26): slot-major grid; x/y are
// slot-strided (x = slot_m, y = slot_o). y[slot] = down_e . x[slot]
// + dbias_e.
struct GrpP {{ uint groups; uint has_b; uint pad; }};
kernel void keel_mxfp4_down(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    device const uint* eid [[buffer(3)]],
    device const float* db [[buffer(4)]],
    constant GrpP& prm [[buffer(5)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint slot = tg_lin / prm.groups;
    const uint tg = tg_lin - slot * prm.groups;
    const uint e = eid[slot];
    device const uchar* ws = w + ulong(e) * {erows}ul;
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 3u;
    const uint qoff = il & 15u;
    const uint qsh = il >= 16u ? 4u : 0u;
{lut_fill}    device const uchar* rows_w = ws + ulong(first_row) * {row_bytes}ul;
    device const float* xs = x + ulong(slot) * {cols}u;
{s_decl}    for (uint b = ix; b < {nb}u; b += 8u) {{
        device const float* xb = xs + b * 32u + il;
        float4 x0 = *(device const float4*)(xb);
        float4 x1 = *(device const float4*)(xb + 4u);
{body}    }}
{simd}    if (lane == 0u) {{
{writes}    }}
}}
"#,
            tab = tab,
            lut_fill = lut_fill,
            erows = rows * row_bytes,
            nsg = nsg,
            nr = nr,
            row_bytes = row_bytes,
            nb = nb,
            cols = cols,
            s_decl = sums_decl(""),
            body = row_body("rows_w", ""),
            simd = simd_sums(""),
            writes = (0..nr)
                .map(|r| format!(
                    "        {{ uint row = first_row + {r}u; y[ulong(slot) * {rows}u + row] = t{r} + (prm.has_b ? db[ulong(e) * {rows}u + row] : 0.0f); }}\n",
                    rows = rows
                ))
                .collect::<String>()
        )
    }
}


#[cfg(target_os = "macos")]
fn pipe(device: &Device, lib_src: &str, func: &str) -> Result<ComputePipelineState, String> {
    let lib = device
        .new_library_with_source(lib_src, &CompileOptions::new())
        .map_err(|e| format!("library for {func}: {e:?}"))?;
    let f = lib.get_function(func, None).map_err(|e| format!("{func}: {e:?}"))?;
    device
        .new_compute_pipeline_state_with_function(&f)
        .map_err(|e| format!("pipeline {func}: {e:?}"))
}

#[cfg(target_os = "macos")]
fn pipe_opt(device: &Device, lib_src: &str, func: &str) -> Option<ComputePipelineState> {
    match pipe(device, lib_src, func) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("CORE pipeline {func} unavailable ({e}); fallback kernel stands");
            None
        }
    }
}


/// ROUND6 (copy-only): build the fused gate+up+SiLU indexed-expert kernel
/// from the stock Keel Q4_K matvec source (8 SG x 4 rows geometry).
/// The merged kernel loads the shared activation transforms (ya/yb/sa/sb)
/// once per superblock and runs the per-row dot body twice — once against
/// the gate weights (blk) and once against the up weights (blk_u) — then
/// writes silu(gate) * up straight to the output. Needles are asserted so
/// a generator-format drift panics at pipeline build, never silently.
/// ROUND6 (copy-only): build the down-projection + weighted-combine
/// kernel from an indexed-expert Keel source (Q4_K rpt or Q6_K). The
/// threadgroup grid covers the output rows ONCE; an inner loop over the
/// k selected experts re-derives w/x per slot and accumulates
/// scales[slot] * dot into registers, so the per-slot output buffer and
/// the separate FMA pass disappear. Needles asserted.
#[cfg(target_os = "macos")]
fn combine_indexed_expert_msl(src: String, stride: u64, rows: u64, x_stride: u64, groups: u64, q6k: bool) -> String {
    let src = indexed_expert_msl(src, stride, rows, x_stride, groups);
    let needle = "    device const uint* eid [[buffer(3)]],";
    assert!(src.contains(needle), "comb: eid needle");
    let src = src.replacen(needle, "    device const uint* eid [[buffer(3)]],\n    device const float* scales [[buffer(4)]],\n    constant uint& p_k [[buffer(5)]],", 1);
    let deriv = format!(
        "    uint slot = tg_lin / {groups}u;\n    uint tg = tg_lin - slot * {groups}u;\n    device const uchar* w = w_base + ulong(eid[slot]) * {stride}ul;\n    device const float* x = x_base + ulong(slot) * {x_stride}ul;\n    device float* y = y_base + ulong(slot) * {rows}ul;"
    );
    assert!(src.contains(&deriv), "comb: deriv needle");
    let (acc_decl, write_old, write_new) = if q6k {
        (
            "    float accf0 = 0.0f, accf1 = 0.0f;".to_string(),
            format!("    if (lane == 0u) {{\n        if (first_row < {rows}u) y[first_row] = t0;\n        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;\n    }}"),
            format!("    accf0 += scales[slot] * t0;\n    accf1 += scales[slot] * t1;\n    }} // slot loop\n    if (lane == 0u) {{\n        if (first_row < {rows}u) y[first_row] = accf0;\n        if (first_row + 1u < {rows}u) y[first_row + 1u] = accf1;\n    }}"),
        )
    } else {
        (
            "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;".to_string(),
            "    if (lane == 0u) {\n        y[first_row + 0u] = t0;\n        y[first_row + 1u] = t1;\n        y[first_row + 2u] = t2;\n        y[first_row + 3u] = t3;\n    }".to_string(),
            "    acc0 += scales[slot] * t0;\n    acc1 += scales[slot] * t1;\n    acc2 += scales[slot] * t2;\n    acc3 += scales[slot] * t3;\n    } // slot loop\n    if (lane == 0u) {\n        y[first_row + 0u] = acc0;\n        y[first_row + 1u] = acc1;\n        y[first_row + 2u] = acc2;\n        y[first_row + 3u] = acc3;\n    }".to_string(),
        )
    };
    let new_deriv = format!(
        "    uint tg = tg_lin;\n    device const uchar* w = w_base;\n    device const float* x = x_base;\n    device float* y = y_base;\n{acc_decl}"
    );
    let src = src.replacen(&deriv, &new_deriv, 1);
    // Open the slot loop right after first_row is declared (it must stay
    // in scope for the post-loop write). rows_p/rows and the accumulators
    // are declared after it, so they reset per slot as required.
    let fr_line = if q6k {
        let nsg = if rows % 8 == 0 { 4 } else { 2 };
        format!("    const uint first_row = (tg * {nsg}u + sg) * 2u;")
    } else {
        format!("    const uint first_row = (tg * {}u + sg) * 4u;", crate::keel::idx_nsg())
    };
    assert!(src.contains(&fr_line), "comb: first_row needle");
    let loop_open = format!(
        "{fr_line}\n    for (uint slot = 0u; slot < p_k; ++slot) {{\n    w = w_base + ulong(eid[slot]) * {stride}ul;\n    x = x_base + ulong(slot) * {x_stride}ul;"
    );
    let src = src.replacen(&fr_line, &loop_open, 1);
    assert!(src.contains(&write_old), "comb: write needle");
    src.replacen(&write_old, &write_new, 1)
}


/// ROUND10 (copy-only): grouped-tile Q4_K expert kernel for MoE prefill.
/// A threadgroup covers 32 output rows of ONE expert group; the group's
/// rows (same expert, contiguous in grouped order) run in sub-batches of
/// 4. Per superblock, the weight block data (dm, scale unpack, qs words)
/// is loaded and unpacked ONCE and reused across the sub-batch rows —
/// the stock indexed kernel re-loads and re-unpacks it for every row.
/// The per-row dot body is the stock msl_q4k_rpt body verbatim (same
/// lane->superblock mapping, same per-lane accumulation order, same
/// simd_sum reduction), so each output is bit-identical to
/// encode_q4k_indexed's. `groups` is a [ngroups][3] u32 buffer of
/// (expert id, first grouped row, row count).
fn q4k_grouped_msl(rows: usize, cols: usize) -> String {
    assert!(cols % 256 == 0, "q4k grouped cols must be a multiple of 256");
    assert!(rows % 32 == 0, "q4k grouped rows must be a multiple of 32");
    let nb = cols / 256;
    let row_bytes = nb * 144;
    let stride = rows * row_bytes;
    let mut load = String::new();
    for j in 0..4 {
        load.push_str(&format!(
            "            device const uchar* rb{j} = rows_p + {jrow}ul + ulong(b) * 144ul;\n            half2 dm{j} = *(device const half2*)rb{j};\n            uint sj{j}a = *(device const uint*)(rb{j} + 4u);\n            uint sj{j}b = *(device const uint*)(rb{j} + 8u);\n            uint sj{j}c = *(device const uint*)(rb{j} + 12u);\n            uint pj{j}0 = sj{j}a >> sh, pj{j}1 = sj{j}b >> sh, pj{j}2 = sj{j}c >> sh;\n            float fs{j}lo = float(is_lo ? (pj{j}0 & 0x3Fu) : ((pj{j}2 & 0x0Fu) | ((pj{j}0 >> 2u) & 0x30u)));\n            float fs{j}hi = float(is_lo ? ((pj{j}0 >> 8u) & 0x3Fu) : (((pj{j}2 >> 8u) & 0x0Fu) | ((pj{j}0 >> 10u) & 0x30u)));\n            float fm{j}lo = float(is_lo ? (pj{j}1 & 0x3Fu) : (((pj{j}2 >> 4u) & 0x0Fu) | ((pj{j}1 >> 2u) & 0x30u)));\n            float fm{j}hi = float(is_lo ? ((pj{j}1 >> 8u) & 0x3Fu) : (((pj{j}2 >> 12u) & 0x0Fu) | ((pj{j}1 >> 10u) & 0x30u)));\n            float fd{j} = float(dm{j}.x);\n            float fdm{j} = float(dm{j}.y);\n            device const ushort4* qp{j} = (device const ushort4*)(rb{j} + q_off);\n            ushort4 qa{j} = qp{j}[0];\n            ushort4 qb{j} = qp{j}[1];\n",
            j = j,
            jrow = j * row_bytes,
        ));
    }
    let mut body = String::new();
    for s in 0..4 {
        let mut dots = String::new();
        for j in 0..4 {
            dots.push_str(&format!(
                "                float dlo{j} = (ya0 * float(qa{j}.x & 0x000Fu) + ya1 * float(qa{j}.x & 0x0F00u))\n                      + (ya2 * float(qa{j}.y & 0x000Fu) + ya3 * float(qa{j}.y & 0x0F00u))\n                      + (ya4 * float(qa{j}.z & 0x000Fu) + ya5 * float(qa{j}.z & 0x0F00u))\n                      + (ya6 * float(qa{j}.w & 0x000Fu) + ya7 * float(qa{j}.w & 0x0F00u))\n                      + (ya8 * float(qb{j}.x & 0x000Fu) + ya9 * float(qb{j}.x & 0x0F00u))\n                      + (ya10 * float(qb{j}.y & 0x000Fu) + ya11 * float(qb{j}.y & 0x0F00u))\n                      + (ya12 * float(qb{j}.z & 0x000Fu) + ya13 * float(qb{j}.z & 0x0F00u))\n                      + (ya14 * float(qb{j}.w & 0x000Fu) + ya15 * float(qb{j}.w & 0x0F00u));\n                float dhi{j} = (yb0 * float(qa{j}.x & 0x00F0u) + yb1 * float(qa{j}.x & 0xF000u))\n                      + (yb2 * float(qa{j}.y & 0x00F0u) + yb3 * float(qa{j}.y & 0xF000u))\n                      + (yb4 * float(qa{j}.z & 0x00F0u) + yb5 * float(qa{j}.z & 0xF000u))\n                      + (yb6 * float(qa{j}.w & 0x00F0u) + yb7 * float(qa{j}.w & 0xF000u))\n                      + (yb8 * float(qb{j}.x & 0x00F0u) + yb9 * float(qb{j}.x & 0xF000u))\n                      + (yb10 * float(qb{j}.y & 0x00F0u) + yb11 * float(qb{j}.y & 0xF000u))\n                      + (yb12 * float(qb{j}.z & 0x00F0u) + yb13 * float(qb{j}.z & 0xF000u))\n                      + (yb14 * float(qb{j}.w & 0x00F0u) + yb15 * float(qb{j}.w & 0xF000u));\n                acc{s}_{j} += fd{j} * (dlo{j} * fs{j}lo + dhi{j} * fs{j}hi) - fdm{j} * (sa * fm{j}lo + sb * fm{j}hi);\n",
                s = s,
                j = j,
            ));
        }
        body.push_str(&format!(
            "            if ({s}u < scnt) {{\n                device const float* xb = x + ulong(r0 + sb0 + {s}u) * {cols}ul + ulong(b) * 256ul + x_off;\n                float4 xa0 = *(device const float4*)(xb);\n                float4 xa1 = *(device const float4*)(xb + 4u);\n                float4 xa2 = *(device const float4*)(xb + 8u);\n                float4 xa3 = *(device const float4*)(xb + 12u);\n                float4 xb0 = *(device const float4*)(xb + 32u);\n                float4 xb1 = *(device const float4*)(xb + 36u);\n                float4 xb2 = *(device const float4*)(xb + 40u);\n                float4 xb3 = *(device const float4*)(xb + 44u);\n                float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w)+(xa2.x+xa2.y+xa2.z+xa2.w)+(xa3.x+xa3.y+xa3.z+xa3.w);\n                float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w)+(xb2.x+xb2.y+xb2.z+xb2.w)+(xb3.x+xb3.y+xb3.z+xb3.w);\n                float ya0=xa0.x, ya1=xa0.y*0.00390625f, ya2=xa0.z, ya3=xa0.w*0.00390625f;\n                float ya4=xa1.x, ya5=xa1.y*0.00390625f, ya6=xa1.z, ya7=xa1.w*0.00390625f;\n                float ya8=xa2.x, ya9=xa2.y*0.00390625f, ya10=xa2.z, ya11=xa2.w*0.00390625f;\n                float ya12=xa3.x, ya13=xa3.y*0.00390625f, ya14=xa3.z, ya15=xa3.w*0.00390625f;\n                float yb0=xb0.x*0.0625f, yb1=xb0.y*0.000244140625f, yb2=xb0.z*0.0625f, yb3=xb0.w*0.000244140625f;\n                float yb4=xb1.x*0.0625f, yb5=xb1.y*0.000244140625f, yb6=xb1.z*0.0625f, yb7=xb1.w*0.000244140625f;\n                float yb8=xb2.x*0.0625f, yb9=xb2.y*0.000244140625f, yb10=xb2.z*0.0625f, yb11=xb2.w*0.000244140625f;\n                float yb12=xb3.x*0.0625f, yb13=xb3.y*0.000244140625f, yb14=xb3.z*0.0625f, yb15=xb3.w*0.000244140625f;\n{dots}            }}\n",
            s = s,
            cols = cols,
            dots = dots,
        ));
    }
    let mut writes = String::new();
    for s in 0..4 {
        writes.push_str(&format!(
            "        if ({s}u < scnt) {{\n            float t{s}0 = simd_sum(acc{s}_0);\n            float t{s}1 = simd_sum(acc{s}_1);\n            float t{s}2 = simd_sum(acc{s}_2);\n            float t{s}3 = simd_sum(acc{s}_3);\n            if (lane == 0u) {{\n                device float* yr = y + ulong(r0 + sb0 + {s}u) * {rows}ul + first_row;\n                yr[0] = t{s}0;\n                yr[1] = t{s}1;\n                yr[2] = t{s}2;\n                yr[3] = t{s}3;\n            }}\n        }}\n",
            s = s,
            rows = rows,
        ));
    }
    format!(
        r#"#include <metal_stdlib>
using namespace metal;
// ROUND10 grouped-tile Q4_K: 8 simdgroups x 4 rows per TG over one
// expert group; weight blocks dequantized once per sub-batch of 4 rows.
kernel void keel_q4k_grouped(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    device const uint* groups [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint gob = {gob}u;
    const uint g = tg / gob;
    const uint blk = tg - g * gob;
    const uint eid = groups[g * 3u];
    const uint r0 = groups[g * 3u + 1u];
    const uint cnt = groups[g * 3u + 2u];
    device const uchar* we = w + ulong(eid) * {stride}ul;
    const uint first_row = (blk * 8u + sg) * 4u;
    const uint ix = lane >> 3u;
    const uint lt = lane & 7u;
    const uint ic = lt >> 1u;
    const uint il = lt & 1u;
    const uint q_off = 16u + (ic << 5u) + (il << 4u);
    const uint x_off = (ic << 6u) + (il << 4u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
    device const uchar* rows_p = we + ulong(first_row) * {row_bytes}ul;
    for (uint sb0 = 0u; sb0 < cnt; sb0 += 4u) {{
        const uint scnt = min(4u, cnt - sb0);
        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
        float acc2_0 = 0.0f, acc2_1 = 0.0f, acc2_2 = 0.0f, acc2_3 = 0.0f;
        float acc3_0 = 0.0f, acc3_1 = 0.0f, acc3_2 = 0.0f, acc3_3 = 0.0f;
        for (uint b = ix; b < {nb}u; b += 4u) {{
{load}{body}        }}
{writes}    }}
}}
"#,
        gob = rows / 32,
        stride = stride,
        row_bytes = row_bytes,
        nb = nb,
        load = load,
        body = body,
        writes = writes,
    )
}

fn dual_indexed_expert_msl(src: String, stride: u64, rows: u64, x_stride: u64) -> String {
    dual_indexed_expert_msl_n(src, stride, rows, x_stride, crate::keel::idx_nsg(), 4)
}

fn dual_indexed_expert_msl_n(src: String, stride: u64, rows: u64, x_stride: u64, nsg: usize, nr: usize) -> String {
    let groups = (rows as usize).div_ceil(nsg * nr) as u64;
    let src = indexed_expert_msl(src, stride, rows, x_stride, groups);
    // Second weight base (the up projection) on buffer(4).
    let needle = "    device const uint* eid [[buffer(3)]],";
    assert!(src.contains(needle), "dual: eid buffer needle");
    let src = src.replacen(needle, "    device const uint* eid [[buffer(3)]],\n    device const uchar* w2_base [[buffer(4)]],", 1);
    let needle = format!("    device const float* x = x_base + ulong(slot) * {x_stride}ul;");
    assert!(src.contains(&needle), "dual: x needle");
    let src = src.replacen(&needle, &format!("    device const uchar* w2 = w2_base + ulong(eid[slot]) * {stride}ul;\n{needle}"), 1);
    // Up rows pointer next to the gate rows pointer.
    let needle = "    device const uchar* rows_p = w + ulong(first_row)";
    assert!(src.contains(needle), "dual: rows_p needle");
    let line_end = src[needle_start(&src, needle)..].find('\n').unwrap() + needle_start(&src, needle);
    let rows_line = src[needle_start(&src, needle)..=line_end].to_string();
    let rows_u = rows_line.replace("rows_p = w +", "rows_p_u = w2 +");
    let src = format!("{}{}\n{}", &src[..=line_end], rows_u, &src[line_end + 1..]);
    // Second accumulator set.
    let needle = "float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;";
    assert!(src.contains(needle), "dual: sum needle");
    let src = src.replacen(needle, "float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;\n    float sumu0 = 0.0f, sumu1 = 0.0f, sumu2 = 0.0f, sumu3 = 0.0f;", 1);
    // Up blk pointer inside the superblock loop.
    let needle = "device const uchar* blk = rows_p + ulong(b) * 144ul;";
    assert!(src.contains(needle), "dual: blk needle");
    let src = src.replacen(needle, "device const uchar* blk = rows_p + ulong(b) * 144ul;\n        device const uchar* blk_u = rows_p_u + ulong(b) * 144ul;", 1);
    // Extract the four per-row gate blocks and append a renamed up twin
    // after each. A block starts at the marker and ends at its closing
    // brace line.
    let marker = "\n        {\n            device const uchar* rb = blk + ";
    let mut starts = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = src[from..].find(marker) {
        starts.push(from + rel);
        from += rel + marker.len();
    }
    assert_eq!(starts.len(), nr, "dual: expected nr row blocks");
    let mut out = src.clone();
    for (bi, &st) in starts.iter().enumerate().rev() {
        let end_rel = out[st..].find("\n        }\n").expect("dual: block end");
        let end = st + end_rel + "\n        }\n".len();
        let block = out[st..end].to_string();
        let mut up = block.clone();
        up = up.replace("device const uchar* rb = blk +", "device const uchar* rbu = blk_u +");
        up = up.replace("(rb +", "(rbu +");
        up = up.replace("*)rb;", "*)rbu;");
        up = up.replace("half2 dm =", "half2 dmu =");
        up = up.replace("float(dm.x)", "float(dmu.x)");
        up = up.replace("float(dm.y)", "float(dmu.y)");
        up = up.replace("uint s0 =", "uint su0 =");
        up = up.replace("uint s1 =", "uint su1 =");
        up = up.replace("uint s2 =", "uint su2 =");
        up = up.replace("s0 >> sh", "su0 >> sh");
        up = up.replace("s1 >> sh", "su1 >> sh");
        up = up.replace("s2 >> sh", "su2 >> sh");
        up = up.replace("p0", "pu0").replace("p1", "pu1").replace("p2", "pu2");
        up = up.replace("sc_lo", "sc_lou").replace("sc_hi", "sc_hiu");
        up = up.replace("m_lo", "m_lou").replace("m_hi", "m_hiu");
        up = up.replace("qa", "qau").replace("qb", "qbu");
        up = up.replace("qp", "qpu");
        up = up.replace("dlo", "dlou").replace("dhi", "dhiu");
        up = up.replace(&format!("sum{bi} +="), &format!("sumu{bi} +="));
        assert!(up.contains("sumu"), "dual: up block rename");
        out.insert_str(end, &up);
    }
    // Reductions + fused write: y = silu(gate) * up.
    let needle = "    float t3 = simd_sum(sum3);";
    assert!(out.contains(needle), "dual: t3 needle");
    let out = out.replacen(needle, "    float t3 = simd_sum(sum3);\n    float tu0 = simd_sum(sumu0);\n    float tu1 = simd_sum(sumu1);\n    float tu2 = simd_sum(sumu2);\n    float tu3 = simd_sum(sumu3);", 1);
    let mut out = out;
    for r in 0..nr {
        let w = format!("y[first_row + {r}u] = t{r};");
        assert!(out.contains(&w), "dual: write needle {r}");
        out = out.replacen(&w, &format!("y[first_row + {r}u] = (t{r} / (1.0f + exp(-t{r}))) * tu{r};"), 1);
    }
    out
}


/// ROUND13 (copy-only): Phase 9 router-topk elimination variant of the
/// dual gate+up kernel. The standalone topk3 dispatch (~0.83 ms/token
/// of launch + serialization latency, Phase 8 attribution) leaves the
/// critical path: dot2 stays its own hazard-ordered dispatch, and this
/// kernel computes topk3's selection REDUNDANTLY in simdgroup 0 of
/// every threadgroup, directly from the logits buffer (complete by
/// dispatch ordering — no atomics, no cross-TG communication). TG0
/// additionally writes ids/scales to the stock buffers as a side
/// effect, so the downstream readers (indexed down, fma0) are
/// unchanged. The selection code is the moe_route_topk3 body verbatim
/// (same lane layout, same simd reductions, same lowest-index
/// tie-break), so the derived ids are bit-identical to topk3's.
fn dual_sel_indexed_expert_msl(src: String, stride: u64, rows: u64, x_stride: u64) -> String {
    dual_sel_indexed_expert_msl_n(src, stride, rows, x_stride, crate::keel::idx_nsg(), 4)
}

/// PHASE33: 2-slot-wide variant of the dual-sel source. The
/// selection prologue (identical for every TG) runs once, then
/// the post-barrier body executes twice, once per owned slot,
/// with per-slot accumulators re-initialised inside the loop.
/// Every row keeps its exact stock arithmetic (independent
/// accumulators, same block order, same reduction), so the
/// variant is bit-exact by construction. Requires x_stride==0
/// (the decode sel pipe always bakes 0).
fn dual_sel_wide_msl(src: String, groups: u64, rows: u64) -> String {
    let decl_old = format!(
        "uint slot = tg_lin / {groups}u;\n    uint tg = tg_lin - slot * {groups}u;"
    );
    assert!(src.contains(&decl_old), "wide: slot decl needle");
    let src = src.replacen(
        &decl_old,
        &format!(
            "uint slotp = tg_lin / {groups}u;\n    uint tg = tg_lin - slotp * {groups}u;\n    uint slot = slotp * 2u;"
        ),
        1,
    );
    let barrier = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    assert!(src.contains(barrier), "wide: barrier needle");
    let src = src.replacen(
        barrier,
        &format!(
            "{barrier}    for (uint sw = 0u; sw < 2u; sw++) {{\n    uint slot_w = slot + sw;"
        ),
        1,
    );
    assert!(src.contains("tg_sel_id[slot]"), "wide: eid needle");
    let src = src.replace("tg_sel_id[slot]", "tg_sel_id[slot_w]");
    let y_old = format!("ulong(slot) * {rows}ul");
    assert!(src.contains(&y_old), "wide: y needle");
    let src = src.replace(&y_old, &format!("ulong(slot_w) * {rows}ul"));
    assert!(src.contains("ulong(slot) * 0ul"), "wide: x needle (x_stride must be 0)");
    let src = src.replace("ulong(slot) * 0ul", "ulong(slot_w) * 0ul");
    let trimmed = src.trim_end();
    assert!(trimmed.ends_with('}'), "wide: kernel must end with a brace");
    format!("{}\n    }}\n}}\n", &trimmed[..trimmed.len() - 1])
}

fn dual_sel_indexed_expert_msl_n(src: String, stride: u64, rows: u64, x_stride: u64, nsg: usize, nr: usize) -> String {
    let groups = (rows as usize).div_ceil(nsg * nr) as u64;
    let src = dual_indexed_expert_msl_n(src, stride, rows, x_stride, nsg, nr);
    // RouteP13 struct at file scope, before the kernel.
    let needle = "kernel void keel_q4k_matvec_q4k(";
    assert!(src.contains(needle), "dual-sel: kernel needle");
    let src = src.replacen(
        needle,
        "struct RouteP13 { uint n_expert; uint hidden; uint k; uint norm; float scale; };\n\nkernel void keel_q4k_matvec_q4k(",
        1,
    );
    // Extra bindings after w2_base (buffer 4): logits, ids out,
    // scales out, route constants.
    let needle = "    device const uchar* w2_base [[buffer(4)]],";
    assert!(src.contains(needle), "dual-sel: w2_base needle");
    let src = src.replacen(
        needle,
        "    device const uchar* w2_base [[buffer(4)]],\n    device const float* lg13 [[buffer(5)]],\n    device uint* ids_out13 [[buffer(6)]],\n    device float* scales_out13 [[buffer(7)]],\n    constant RouteP13& rp13 [[buffer(8)]],",
        1,
    );
    // Selection prologue right after the tg derivation, before the
    // gate weight pointer is derived from the selected expert.
    let w_old = format!(
        "    device const uchar* w = w_base + ulong(eid[slot]) * {stride}ul;"
    );
    assert!(src.contains(&w_old), "dual-sel: w deriv needle");
    let prologue = r#"    threadgroup uint tg_sel_id[8];
    if (sg == 0u) {
        float pr[4];
        uint id[4];
        float mx = -1.0e30f;
        for (uint j = 0u; j < 4u; j++) {
            uint e = lane + j * 32u;
            id[j] = e;
            pr[j] = e < rp13.n_expert ? lg13[e] : -1.0e30f;
            mx = max(mx, pr[j]);
        }
        mx = simd_max(mx);
        float sm = 0.0f;
        for (uint j = 0u; j < 4u; j++) {
            pr[j] = (id[j] < rp13.n_expert) ? exp(pr[j] - mx) : 0.0f;
            sm += pr[j];
        }
        sm = simd_sum(sm);
        float inv = sm > 0.0f ? 1.0f / sm : 0.0f;
        for (uint j = 0u; j < 4u; j++) pr[j] *= inv;
        uint sel_id[8];
        float sel_sc[8];
        for (uint s = 0u; s < rp13.k; s++) {
            float cand = pr[0];
            uint cid = id[0];
            for (uint j = 1u; j < 4u; j++) {
                if (pr[j] > cand) { cand = pr[j]; cid = id[j]; }
            }
            float mv = simd_max(cand);
            uint mi = simd_min(cand == mv ? cid : 255u);
            sel_id[s] = mi;
            sel_sc[s] = mv;
            for (uint j = 0u; j < 4u; j++) {
                if (id[j] == mi) pr[j] = -1.0f;
            }
        }
        if (lane == 0u) {
            if (rp13.norm != 0u) {
                float ssum = 0.0f;
                for (uint s = 0u; s < rp13.k; s++) ssum += sel_sc[s];
                float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
                for (uint s = 0u; s < rp13.k; s++) sel_sc[s] *= invs;
            }
            for (uint s = 0u; s < rp13.k; s++) {
                tg_sel_id[s] = sel_id[s];
                if (tg_lin == 0u) {
                    ids_out13[s] = sel_id[s];
                    scales_out13[s] = sel_sc[s] * rp13.scale;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"#;
    let src = src.replacen(
        &w_old,
        &format!(
            "{prologue}    device const uchar* w = w_base + ulong(tg_sel_id[slot]) * {stride}ul;"
        ),
        1,
    );
    // Up projection derives from the same redundant selection.
    let w2_old = format!(
        "    device const uchar* w2 = w2_base + ulong(eid[slot]) * {stride}ul;"
    );
    assert!(src.contains(&w2_old), "dual-sel: w2 deriv needle");
    let src = src.replacen(
        &w2_old,
        &format!(
            "    device const uchar* w2 = w2_base + ulong(tg_sel_id[slot]) * {stride}ul;"
        ),
        1,
    );
    let _ = groups; // grid geometry is baked by indexed_expert_msl already
    src
}

/// SPEC-VERIFY M2: grouped variant of the sel-dual transform for the
/// batched verify path. Slots are GLOBAL (slot = token * topk + j) over
/// gathered rows: each threadgroup derives its token row
/// (vrow = slot / topk) and within-token slot (lslot = slot % topk),
/// recomputes that token's topk3 selection from the batched logits
/// buffer (prouter rows) with the verbatim topk3 body used by
/// dual_sel_indexed_expert_msl_n (same lane layout, same simd
/// reductions, same lowest-index tie-break, so the derived ids/scales
/// are bit-identical to topk3b's), and the first TG of each token
/// writes ids/scales into the batched pbids/pbscales layout for the
/// downstream readers (indexed down, bcombine).
fn dual_sel_grouped_msl_n(src: String, stride: u64, rows: u64, x_stride: u64, nsg: usize, nr: usize, topk: usize) -> String {
    let groups = (rows as usize).div_ceil(nsg * nr) as u64;
    let span = (topk as u64) * groups;
    let src = dual_indexed_expert_msl_n(src, stride, rows, x_stride, nsg, nr);
    // RouteP13 struct at file scope, before the kernel.
    let needle = "kernel void keel_q4k_matvec_q4k(";
    assert!(src.contains(needle), "dual-sel-g: kernel needle");
    let src = src.replacen(
        needle,
        "struct RouteP13 { uint n_expert; uint hidden; uint k; uint norm; float scale; };\n\nkernel void keel_q4k_matvec_q4k(",
        1,
    );
    // Extra bindings after w2_base (buffer 4): logits, ids out,
    // scales out, route constants.
    let needle = "    device const uchar* w2_base [[buffer(4)]],";
    assert!(src.contains(needle), "dual-sel-g: w2_base needle");
    let src = src.replacen(
        needle,
        "    device const uchar* w2_base [[buffer(4)]],\n    device const float* lg13 [[buffer(5)]],\n    device uint* ids_out13 [[buffer(6)]],\n    device float* scales_out13 [[buffer(7)]],\n    constant RouteP13& rp13 [[buffer(8)]],",
        1,
    );
    // Grouped selection prologue right after the tg derivation, before
    // the gate weight pointer is derived from the selected expert.
    let w_old = format!(
        "    device const uchar* w = w_base + ulong(eid[slot]) * {stride}ul;"
    );
    assert!(src.contains(&w_old), "dual-sel-g: w deriv needle");
    let prologue = r#"    uint vrow = slot / TOPKU;
    uint lslot = slot - vrow * TOPKU;
    threadgroup uint tg_sel_id[8];
    if (sg == 0u) {
        float pr[4];
        uint id[4];
        float mx = -1.0e30f;
        for (uint j = 0u; j < 4u; j++) {
            uint e = lane + j * 32u;
            id[j] = e;
            pr[j] = e < rp13.n_expert ? lg13[ulong(vrow) * ulong(rp13.n_expert) + e] : -1.0e30f;
            mx = max(mx, pr[j]);
        }
        mx = simd_max(mx);
        float sm = 0.0f;
        for (uint j = 0u; j < 4u; j++) {
            pr[j] = (id[j] < rp13.n_expert) ? exp(pr[j] - mx) : 0.0f;
            sm += pr[j];
        }
        sm = simd_sum(sm);
        float inv = sm > 0.0f ? 1.0f / sm : 0.0f;
        for (uint j = 0u; j < 4u; j++) pr[j] *= inv;
        uint sel_id[8];
        float sel_sc[8];
        for (uint s = 0u; s < rp13.k; s++) {
            float cand = pr[0];
            uint cid = id[0];
            for (uint j = 1u; j < 4u; j++) {
                if (pr[j] > cand) { cand = pr[j]; cid = id[j]; }
            }
            float mv = simd_max(cand);
            uint mi = simd_min(cand == mv ? cid : 255u);
            sel_id[s] = mi;
            sel_sc[s] = mv;
            for (uint j = 0u; j < 4u; j++) {
                if (id[j] == mi) pr[j] = -1.0f;
            }
        }
        if (lane == 0u) {
            if (rp13.norm != 0u) {
                float ssum = 0.0f;
                for (uint s = 0u; s < rp13.k; s++) ssum += sel_sc[s];
                float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
                for (uint s = 0u; s < rp13.k; s++) sel_sc[s] *= invs;
            }
            for (uint s = 0u; s < rp13.k; s++) {
                tg_sel_id[s] = sel_id[s];
                if (tg_lin == vrow * SPANU) {
                    ids_out13[vrow * TOPKU + s] = sel_id[s];
                    scales_out13[vrow * TOPKU + s] = sel_sc[s] * rp13.scale;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"#;
    let prologue = prologue
        .replace("TOPKU", &format!("{topk}u"))
        .replace("SPANU", &format!("{span}u"));
    let src = src.replacen(
        &w_old,
        &format!(
            "{prologue}    device const uchar* w = w_base + ulong(tg_sel_id[lslot]) * {stride}ul;"
        ),
        1,
    );
    // Up projection derives from the same redundant selection.
    let w2_old = format!(
        "    device const uchar* w2 = w2_base + ulong(eid[slot]) * {stride}ul;"
    );
    assert!(src.contains(&w2_old), "dual-sel-g: w2 deriv needle");
    let src = src.replacen(
        &w2_old,
        &format!(
            "    device const uchar* w2 = w2_base + ulong(tg_sel_id[lslot]) * {stride}ul;"
        ),
        1,
    );
    src
}

fn needle_start(src: &str, needle: &str) -> usize {
    src.find(needle).expect("needle")
}

/// One resource interval touched by an op (dependency leveling for
/// the concurrent encoder). Spaces: 0 = activation arena (byte
/// intervals), 1/2 = per-layer KV K/V regions (interval [l, l+1)),
/// 3 = expert staging buffer (whole). In-place ops are modeled as
/// writes only: a write conflicts with earlier reads AND writes and
/// with later reads AND writes, which covers the read side exactly.
#[cfg(target_os = "macos")]
struct Acc {
    space: u8,
    lo: u64,
    hi: u64,
    write: bool,
}

#[cfg(target_os = "macos")]
fn acc_act(v: &mut Vec<Acc>, off: u64, bytes: u64, write: bool) {
    v.push(Acc { space: 0, lo: off, hi: off + bytes, write });
}

/// Fill `v` with the op's resource accesses. Returns true when the
/// op must act as a full barrier: its accesses are not modeled
/// exactly (DeltaStep / HeadPrep state machinery, prologue matvecs),
/// so nothing may overlap it in a concurrent dispatch stream.
#[cfg(target_os = "macos")]
fn op_access(op: &Op, pos: usize, v: &mut Vec<Acc>) -> bool {
    match op {
        Op::Matvec { x, y, inn, out, pro, .. } => {
            if !matches!(pro, Prologue::None) {
                return true;
            }
            acc_act(v, *x, (inn * 4) as u64, false);
            acc_act(v, *y, (out * 4) as u64, true);
            false
        }
        Op::KeelDual { x, o, inn, out, .. } => {
            acc_act(v, *x, (inn * 4) as u64, false);
            acc_act(v, *o, (out * 4) as u64, true);
            false
        }
        Op::KeelMlp { x, o, inn, out, .. } => {
            acc_act(v, *x, (inn * 4) as u64, false);
            acc_act(v, *o, (out * 4) as u64, true);
            false
        }
        Op::MatvecMlx { x, y, inn, out, buf, .. } => {
            acc_act(v, *x, (inn * 4) as u64, false);
            acc_act(v, *y, (out * 4) as u64, true);
            if *buf == WBuf::Stage {
                v.push(Acc { space: 3, lo: 0, hi: u64::MAX, write: false });
            }
            false
        }
        Op::RmsNorm { x, y, rows, n, .. } => {
            let bytes = (rows * n * 4) as u64;
            acc_act(v, *x, bytes, false);
            acc_act(v, *y, bytes, true);
            false
        }
        Op::Rope { v: slot, heads, hd, .. } => {
            acc_act(v, *slot, (heads * hd * 4) as u64, true);
            false
        }
        Op::Attn { q, k, v: vv, layer, out, heads, hd, kvh, prep, .. } => {
            let qbytes = (heads * hd * 4) as u64;
            acc_act(v, *q, qbytes, false);
            acc_act(v, *out, qbytes, true);
            let kw = prep.is_some();
            v.push(Acc { space: 1, lo: *layer as u64, hi: *layer as u64 + 1, write: kw });
            v.push(Acc { space: 2, lo: *layer as u64, hi: *layer as u64 + 1, write: kw });
            if prep.is_some() {
                let kvbytes = (kvh * hd * 4) as u64;
                acc_act(v, *k, kvbytes, true);
                acc_act(v, *vv, kvbytes, true);
            }
            false
        }
        Op::Chain { ba, bx, bh, n, .. } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *ba, bytes, true);
            acc_act(v, *bx, bytes, false);
            acc_act(v, *bh, bytes, true);
            false
        }
        Op::Tail { bf, bx, n, .. } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *bf, bytes, true);
            acc_act(v, *bx, bytes, true);
            false
        }
        Op::TailNorm { bf, bx, bh, n, .. } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *bf, bytes, true);
            acc_act(v, *bx, bytes, true);
            acc_act(v, *bh, bytes, true);
            false
        }
        Op::Prep { .. } | Op::StdPrep { .. } => true,
        Op::ResNorm { bf, bx, bh, n, .. } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *bf, bytes, false);
            acc_act(v, *bx, bytes, true);
            acc_act(v, *bh, bytes, true);
            false
        }
        Op::AddBias { v: slot, n, .. } => {
            acc_act(v, *slot, (*n * 4) as u64, true);
            false
        }
        Op::DeltaStepX { qkv, z, a, b, out, k_heads, v_heads, lin_dim, .. } => {
            let conv_dim = (2 * k_heads + v_heads) * lin_dim;
            acc_act(v, *qkv, (conv_dim * 4) as u64, true);
            acc_act(v, *z, (v_heads * lin_dim * 4) as u64, false);
            acc_act(v, *a, (*v_heads * 4) as u64, false);
            acc_act(v, *b, (*v_heads * 4) as u64, false);
            acc_act(v, *out, (v_heads * lin_dim * 4) as u64, true);
            false
        }
        Op::HcMixLo { li, lo, inject, low_rank, streams } => {
            acc_act(v, *li, ((low_rank + streams) * 4) as u64, false);
            acc_act(v, *lo, (*low_rank * 4) as u64, true);
            if let Some(inj) = inject {
                acc_act(v, *inj, (*streams * 4) as u64, true);
            }
            false
        }
        Op::HcMixMean { xn, gate, out, hidden, streams } => {
            acc_act(v, *xn, (*streams * *hidden * 4) as u64, false);
            acc_act(v, *gate, (*streams * *hidden * 4) as u64, false);
            acc_act(v, *out, (*hidden * 4) as u64, true);
            false
        }
        Op::HcCombine { res, out, inject, hidden, streams } => {
            acc_act(v, *res, (*streams * *hidden * 4) as u64, true);
            acc_act(v, *out, (*hidden * 4) as u64, false);
            acc_act(v, *inject, (*streams * 4) as u64, false);
            false
        }
        Op::PleGate { key, query, value, gated, hidden, streams } => {
            acc_act(v, *key, (*streams * *hidden * 4) as u64, false);
            acc_act(v, *query, (*streams * *hidden * 4) as u64, false);
            acc_act(v, *value, (*hidden * 4) as u64, false);
            acc_act(v, *gated, (*streams * *hidden * 4) as u64, true);
            false
        }
        Op::PleConv { normed, gated, res, channels, .. } => {
            acc_act(v, *normed, (*channels * 4) as u64, false);
            acc_act(v, *gated, (*channels * 4) as u64, false);
            acc_act(v, *res, (*channels * 4) as u64, true);
            false
        }
        Op::NormRope { x, heads, n, .. } => {
            acc_act(v, *x, (*heads * *n * 4) as u64, true);
            false
        }
        Op::HeadPrepX { qp, q, gate, kk, vv, heads, kvh, hd, .. } => {
            acc_act(v, *qp, (*heads * 2 * *hd * 4) as u64, false);
            acc_act(v, *q, (*heads * *hd * 4) as u64, true);
            acc_act(v, *gate, (*heads * *hd * 4) as u64, true);
            acc_act(v, *kk, (*kvh * *hd * 4) as u64, false);
            acc_act(v, *vv, (*kvh * *hd * 4) as u64, false);
            false
        }
        Op::AttnGather { q, out, heads, hd, idx, n_idx, .. } => {
            acc_act(v, *q, (*heads * *hd * 4) as u64, false);
            acc_act(v, *idx, (*n_idx * 4) as u64, false);
            acc_act(v, *out, (*heads * *hd * 4) as u64, true);
            false
        }
        Op::StreamEmbedX { emb, res, hidden, streams } => {
            acc_act(v, *emb, (*hidden * 4) as u64, false);
            acc_act(v, *res, (*streams * *hidden * 4) as u64, true);
            false
        }
        Op::DeltaStepXB { qkv, z, a, b, out, k_heads, v_heads, lin_dim, k, .. } => {
            let conv_dim = (2 * k_heads + v_heads) * lin_dim;
            let vdim = v_heads * lin_dim;
            acc_act(v, *qkv, (*k * (conv_dim + vdim) * 4) as u64, true);
            acc_act(v, *z, (*k * vdim * 4) as u64, false);
            acc_act(v, *a, (*k * *v_heads * 4) as u64, false);
            acc_act(v, *b, (*k * *v_heads * 4) as u64, false);
            acc_act(v, *out, (*k * vdim * 4) as u64, true);
            false
        }
        Op::HeadPrepXB { qp, q, gate, kk, vv, heads, kvh, hd, k, .. } => {
            acc_act(v, *qp, (*k * *heads * 2 * *hd * 4) as u64, false);
            acc_act(v, *q, (*k * *heads * *hd * 4) as u64, true);
            acc_act(v, *gate, (*k * *heads * *hd * 4) as u64, true);
            acc_act(v, *kk, (*k * *kvh * *hd * 4) as u64, false);
            acc_act(v, *vv, (*k * *kvh * *hd * 4) as u64, false);
            false
        }
        Op::HcMixLoB { li, lo, inject, low_rank, streams, rows } => {
            acc_act(v, *li, (*rows * (low_rank + streams) * 4) as u64, false);
            acc_act(v, *lo, (*rows * *low_rank * 4) as u64, true);
            if let Some(inj) = inject {
                acc_act(v, *inj, (*rows * *streams * 4) as u64, true);
            }
            false
        }
        Op::HcMixMeanB { xn, gate, out, hidden, streams, rows } => {
            acc_act(v, *xn, (*streams * *rows * *hidden * 4) as u64, false);
            acc_act(v, *gate, (*rows * *streams * *hidden * 4) as u64, false);
            acc_act(v, *out, (*rows * *hidden * 4) as u64, true);
            false
        }
        Op::HcCombineB { res, out, inject, hidden, streams, rows } => {
            acc_act(v, *res, (*streams * *rows * *hidden * 4) as u64, true);
            acc_act(v, *out, (*rows * *hidden * 4) as u64, false);
            acc_act(v, *inject, (*rows * *streams * 4) as u64, false);
            false
        }
        Op::StreamEmbedXB { emb, res, hidden, streams, rows } => {
            acc_act(v, *emb, (*rows * *hidden * 4) as u64, false);
            acc_act(v, *res, (*streams * *rows * *hidden * 4) as u64, true);
            false
        }
        Op::StreamTranspose { x, y, hidden, streams, rows } => {
            acc_act(v, *x, (*rows * *streams * *hidden * 4) as u64, false);
            acc_act(v, *y, (*streams * *rows * *hidden * 4) as u64, true);
            false
        }
        Op::StreamTransposePm { x, y, hidden, streams, rows } => {
            acc_act(v, *x, (*rows * *streams * *hidden * 4) as u64, false);
            acc_act(v, *y, (*streams * *rows * *hidden * 4) as u64, true);
            false
        }
        Op::PleGateB { key, query, value, gated, hidden, streams, rows } => {
            acc_act(v, *key, (*streams * *rows * *hidden * 4) as u64, false);
            acc_act(v, *query, (*streams * *rows * *hidden * 4) as u64, false);
            acc_act(v, *value, (*rows * *hidden * 4) as u64, false);
            acc_act(v, *gated, (*streams * *rows * *hidden * 4) as u64, true);
            false
        }
        Op::PleConvB { normed, gated, res, channels, rows, .. } => {
            acc_act(v, *normed, (*channels * *rows * 4) as u64, false);
            acc_act(v, *gated, (*channels * *rows * 4) as u64, false);
            acc_act(v, *res, (*channels * *rows * 4) as u64, true);
            false
        }
        Op::NormRopeB { x, heads, n, rows, .. } => {
            acc_act(v, *x, (*rows * *heads * *n * 4) as u64, true);
            false
        }
        Op::ScaleRows { x, f, n, rows } => {
            acc_act(v, *x, (*rows * *n * 4) as u64, true);
            acc_act(v, *f, (*rows * 4) as u64, false);
            false
        }
        Op::GroupedRmsNorm { x, y, streams, rows, n, .. } => {
            let bytes = (*streams as u64 * *rows as u64 * *n as u64) * 4;
            acc_act(v, *x, bytes, false);
            acc_act(v, *y, bytes, true);
            false
        }
        Op::FmaScaled { x, f, s, n, rows } => {
            let bytes = (*rows * *n * 4) as u64;
            acc_act(v, *x, bytes, true);
            acc_act(v, *f, bytes, false);
            acc_act(v, *s, (*rows * 4) as u64, false);
            false
        }
        Op::RouteTopk { logits, cur, ids, gather_idx, slotrow, scales, sg, n_expert, topk, hidden, .. } => {
            acc_act(v, *logits, (*n_expert * 4) as u64, false);
            acc_act(v, *cur, (*hidden * 4) as u64, false);
            acc_act(v, *ids, (*topk * 4) as u64, true);
            acc_act(v, *gather_idx, (*topk * 4) as u64, true);
            acc_act(v, *slotrow, (*topk * 4) as u64, true);
            acc_act(v, *scales, (*topk * 4) as u64, true);
            acc_act(v, *sg, 4, true);
            false
        }
        Op::MoeGrouped { x, ids, gather_idx, slotrow, scales, gx, gg, gu, gm, go, out, hidden, eff, topk, .. } => {
            acc_act(v, *x, (*hidden * 4) as u64, false);
            acc_act(v, *ids, (*topk * 4) as u64, false);
            acc_act(v, *gather_idx, (*topk * 4) as u64, false);
            acc_act(v, *slotrow, (*topk * 4) as u64, false);
            acc_act(v, *scales, (*topk * 4) as u64, false);
            acc_act(v, *gx, (*topk * *hidden * 4) as u64, true);
            acc_act(v, *gg, (*topk * *eff * 4) as u64, true);
            acc_act(v, *gu, (*topk * *eff * 4) as u64, true);
            acc_act(v, *gm, (*topk * *eff * 4) as u64, true);
            acc_act(v, *go, (*topk * *hidden * 4) as u64, true);
            acc_act(v, *out, (*hidden * 4) as u64, true);
            false
        }
        Op::RouteMoeGrouped { logits, cur, x, ids, gather_idx, slotrow, scales, sg, gx, gg, gu, gm, go, out, hidden, eff, topk, n_expert, .. } => {
            acc_act(v, *logits, (*n_expert * 4) as u64, false);
            acc_act(v, *cur, (*hidden * 4) as u64, false);
            acc_act(v, *x, (*hidden * 4) as u64, false);
            acc_act(v, *ids, (*topk * 4) as u64, true);
            acc_act(v, *gather_idx, (*topk * 4) as u64, true);
            acc_act(v, *slotrow, (*topk * 4) as u64, true);
            acc_act(v, *scales, (*topk * 4) as u64, true);
            acc_act(v, *sg, 4, true);
            acc_act(v, *gx, (*topk * *hidden * 4) as u64, true);
            acc_act(v, *gg, (*topk * *eff * 4) as u64, true);
            acc_act(v, *gu, (*topk * *eff * 4) as u64, true);
            acc_act(v, *gm, (*topk * *eff * 4) as u64, true);
            acc_act(v, *go, (*topk * *hidden * 4) as u64, true);
            acc_act(v, *out, (*hidden * 4) as u64, true);
            false
        }
        Op::Act { g, u, o, n } | Op::SiluMul { g, u, o, n } | Op::SiluMulOai { g, u, o, n } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *g, bytes, false);
            acc_act(v, *u, bytes, false);
            acc_act(v, *o, bytes, true);
            false
        }
        Op::Add { x, a, n } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *x, bytes, true);
            acc_act(v, *a, bytes, false);
            false
        }
        Op::Adds { x, f, n, .. } | Op::Fma { x, f, n, .. } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *x, bytes, true);
            acc_act(v, *f, bytes, false);
            false
        }
        Op::Copy { src, dst, n, dst_per_pos } => {
            let nbytes = (*n * 4) as u64;
            match src {
                Addr::Act(a) => acc_act(v, *a, nbytes, false),
                Addr::KvK(l) => v.push(Acc { space: 1, lo: *l as u64, hi: *l as u64 + 1, write: false }),
                Addr::KvV(l) => v.push(Acc { space: 2, lo: *l as u64, hi: *l as u64 + 1, write: false }),
            }
            let dbytes = ((*n + dst_per_pos * pos) * 4) as u64;
            match dst {
                Addr::Act(a) => acc_act(v, *a, dbytes, true),
                Addr::KvK(l) => v.push(Acc { space: 1, lo: *l as u64, hi: *l as u64 + 1, write: true }),
                Addr::KvV(l) => v.push(Acc { space: 2, lo: *l as u64, hi: *l as u64 + 1, write: true }),
            }
            false
        }
        Op::Softcap { v: slot, n, .. } => {
            acc_act(v, *slot, (*n * 4) as u64, true);
            false
        }
        Op::GateMul { x, gate, n } => {
            let bytes = (*n * 4) as u64;
            acc_act(v, *x, bytes, true);
            acc_act(v, *gate, bytes, false);
            false
        }
        Op::ScaleSigmoid { x, logit, n } => {
            acc_act(v, *x, (*n * 4) as u64, true);
            acc_act(v, *logit, 4, false);
            false
        }
        Op::Zero { x, n } => {
            acc_act(v, *x, (*n * 4) as u64, true);
            false
        }
        Op::MatvecMlxB { x, y, inn, out, k, buf, .. } => {
            acc_act(v, *x, (inn * k * 4) as u64, false);
            acc_act(v, *y, (out * k * 4) as u64, true);
            if *buf == WBuf::Stage {
                v.push(Acc { space: 3, lo: 0, hi: u64::MAX, write: false });
            }
            false
        }
        Op::AttnB { q, out, layer, heads, hd, k, .. } => {
            let qbytes = (heads * hd * k * 4) as u64;
            acc_act(v, *q, qbytes, false);
            acc_act(v, *out, qbytes, true);
            v.push(Acc { space: 1, lo: *layer as u64, hi: *layer as u64 + 1, write: false });
            v.push(Acc { space: 2, lo: *layer as u64, hi: *layer as u64 + 1, write: false });
            false
        }
        Op::DeltaStep { .. } | Op::HeadPrep { .. } | Op::DeltaStepB { .. } | Op::HeadPrepB { .. } => true,
    }
}

/// Dependency levels for one segment: level(op) = 1 + max level of
/// any earlier op it conflicts with (RAW / WAR / WAW over resource
/// intervals), tracked with a small merged region table (the same
/// slots recur every layer, so the table stays tiny). Barrier ops
/// take a level above everything before them and raise the floor
/// for everything after. Ops sharing a level have no conflicts and
/// may execute concurrently; the encoder separates levels with
/// explicit buffer barriers.
#[cfg(target_os = "macos")]
fn op_levels(ops: &[Op], pos: usize) -> Vec<u32> {
    // (space, lo, hi, last write level, last read level)
    let mut regions: Vec<(u8, u64, u64, i64, i64)> = Vec::new();
    let mut levels: Vec<u32> = Vec::with_capacity(ops.len());
    let mut acc: Vec<Acc> = Vec::new();
    let mut max_level: i64 = -1;
    let mut floor: i64 = 0;
    for op in ops {
        acc.clear();
        let barrier = op_access(op, pos, &mut acc);
        let level: i64 = if barrier {
            max_level + 1
        } else {
            let mut dep: i64 = -1;
            for a in &acc {
                for r in &regions {
                    if r.0 == a.space && a.lo < r.2 && r.1 < a.hi {
                        dep = dep.max(r.3);
                        if a.write {
                            dep = dep.max(r.4);
                        }
                    }
                }
            }
            (dep + 1).max(floor)
        };
        for a in &acc {
            if a.write {
                let mut lo = a.lo;
                let mut hi = a.hi;
                let mut i = 0;
                while i < regions.len() {
                    let r = regions[i];
                    if r.0 == a.space && lo < r.2 && r.1 < hi {
                        lo = lo.min(r.1);
                        hi = hi.max(r.2);
                        regions.remove(i);
                    } else {
                        i += 1;
                    }
                }
                regions.push((a.space, lo, hi, level, -1));
            } else {
                let mut hit = false;
                for r in regions.iter_mut() {
                    if r.0 == a.space && a.lo < r.2 && r.1 < a.hi {
                        r.4 = r.4.max(level);
                        hit = true;
                    }
                }
                if !hit {
                    regions.push((a.space, a.lo, a.hi, -1, level));
                }
            }
        }
        if barrier {
            floor = level + 1;
            regions.clear();
        }
        max_level = max_level.max(level);
        levels.push(level as u32);
    }
    levels
}

#[cfg(target_os = "macos")]
impl Runtime {
    pub fn new() -> Option<Runtime> {
        use crate::gemma::metal_q4::{MSL, MSL_GPU, MSL_Q4V2, MSL_Q4V3, MSL_Q6K, MSL_Q6KV2, MSL_Q6KV3, MSL_Q6KV5};
        let device = match Device::system_default() {
            Some(d) => d,
            None => {
                eprintln!("CORE init failed: no system default Metal device");
                return None;
            }
        };
        let queue = device.new_command_queue();
        let build = |device: &Device| -> Result<Pipes, String> {
            Ok(Pipes {
                q4v1: pipe(device, MSL, "matvec_q4_0")?,
                q4v2: pipe_opt(device, MSL_Q4V2, "matvec_q4_0_v2"),
                q4v3: pipe_opt(device, MSL_Q4V3, "matvec_q4_0_v3"),
                q4v2r: pipe_opt(device, MSL_Q4V2R, "matvec_q4_0_v2r"),
                q4v2a: pipe_opt(device, MSL_Q4V2A, "matvec_q4_0_v2a"),
                attn_prep: pipe_opt(device, MSL_ATTN_PREP, "attn_prep_g"),
                q6v1: pipe(device, MSL_Q6K, "matvec_q6_k")?,
                q6v2: pipe_opt(device, MSL_Q6KV2, "matvec_q6_k_v2"),
                q6v2r: pipe_opt(device, MSL_Q6KV2R, "matvec_q6_k_v2r"),
                q6v3: pipe_opt(device, MSL_Q6KV3, "matvec_q6_k_v3"),
                q6v5: pipe_opt(device, MSL_Q6KV5, "matvec_q6_k_v5"),
                rms: pipe(device, MSL_GPU, "rms_norm_g")?,
                rope: pipe(device, MSL_GPU, "rope_g")?,
                attn: pipe(device, MSL_GPU, "attn_g")?,
                add: pipe(device, MSL_GPU, "add_g")?,
                adds: pipe(device, MSL_GPU, "adds_g")?,
                act: pipe(device, MSL_GPU, "act_g")?,
                copy: pipe(device, MSL_GPU, "copy_g")?,
                cap: pipe(device, MSL_GPU, "softcap_g")?,
                prep: pipe(device, MSL_GPU, "prep_g")?,
                chain: pipe(device, MSL_GPU, "chain_g")?,
                tail: pipe(device, MSL_GPU, "tail_g")?,
                mlxq4: pipe_opt(device, MSL_MLXQ4, "matvec_mlx_q4"),
                mlxq2: pipe_opt(device, MSL_MLXQ2, "matvec_mlx_q2"),
                mlxq2v2: pipe_opt(device, MSL_MLXQ2V2, "matvec_mlx_q2_v2"),
                mlxq2v3: pipe_opt(device, MSL_MLXQ2V3, "matvec_mlx_q2_v3"),
                mlxq2b: pipe_opt(device, MSL_MLXQ2B, "matvec_mlx_q2_b"),
                attnb: pipe_opt(device, MSL_ATTN_B, "attn_g_b"),
                delta_conv: pipe_opt(device, MSL_DELTA, "delta_conv_g"),
                delta_norm_qk: pipe_opt(device, MSL_DELTA, "delta_norm_qk_g"),
                delta_step: pipe_opt(device, MSL_DELTA, "delta_step_g"),
                delta_gnorm: pipe_opt(device, MSL_DELTA, "delta_gnorm_g"),
                head_prep: pipe_opt(device, MSL_HEADPREP, "head_prep_g"),
                silu_mul: pipe_opt(device, MSL_SMALL2, "silu_mul_g"),
                silu_mul_oai: pipe_opt(device, MSL_SMALL2, "silu_mul_oai_g"),
                gate_mul: pipe_opt(device, MSL_SMALL2, "gate_mul_g"),
                scale_sigmoid: pipe_opt(device, MSL_SMALL2, "scale_sigmoid_g"),
                fma: pipe_opt(device, MSL_SMALL2, "fma_g"),
                zero: pipe_opt(device, MSL_SMALL2, "zero_g"),
                attn_f16: pipe_opt(device, MSL_KVF16, "attn_g_f16"),
                attn_prep_f16: pipe_opt(device, MSL_KVF16, "attn_prep_g_f16"),
                copy_f16: pipe_opt(device, MSL_KVF16, "copy_f16_g"),
                argmax_p1: pipe_opt(device, MSL_ARGMAX, "argmax_p1"),
                argmax_p2: pipe_opt(device, MSL_ARGMAX, "argmax_p2"),
                argmax_p2_slot: pipe_opt(device, MSL_ARGMAX, "argmax_p2_slot"),
                embed_q6k: pipe_opt(device, MSL_ARGMAX, "embed_q6k_g"),
                tail_norm: pipe_opt(device, MSL_GPU, "tail_norm_g"),
                attn_v2: pipe_opt(device, MSL_GPU, "attn_g_v2"),
                attn_v2_f16: pipe_opt(device, MSL_KVF16, "attn_g_v2_f16"),
                prep_f16: pipe_opt(device, MSL_KVF16, "prep_g_f16"),
                rms_b: pipe_opt(device, MSL_GPU, "rms_norm_g_b"),
                prep_b: pipe_opt(device, MSL_GPU, "prep_g_b"),
                attn_v2_b: pipe_opt(device, MSL_GPU, "attn_g_v2_b"),
                chain_b: pipe_opt(device, MSL_GPU, "chain_g_b"),
                tail_norm_b: pipe_opt(device, MSL_GPU, "tail_norm_g_b"),
                act_b: pipe_opt(device, MSL_GPU, "act_g_b"),
                embed_q6k_b: pipe_opt(device, MSL_ARGMAX, "embed_q6k_b"),
                embed_q4k: pipe_opt(device, MSL_ARGMAX, "embed_q4k_g"),
                embed_q4k_b: pipe_opt(device, MSL_ARGMAX, "embed_q4k_b"),
                embed_q5k: pipe_opt(device, MSL_ARGMAX, "embed_q5k_g"),
                embed_q5k_b: pipe_opt(device, MSL_ARGMAX, "embed_q5k_b"),
                embed_q8_0: pipe_opt(device, MSL_ARGMAX, "embed_q8_0_g"),
                embed_q8_0_b: pipe_opt(device, MSL_ARGMAX, "embed_q8_0_b"),
                embed_q4_0: pipe_opt(device, MSL_ARGMAX, "embed_q4_0_g"),
                embed_q4_0_b: pipe_opt(device, MSL_ARGMAX, "embed_q4_0_b"),
                embed_f16: pipe_opt(device, MSL_ARGMAX, "embed_f16_g"),
                embed_f16_b: pipe_opt(device, MSL_ARGMAX, "embed_f16_b"),
                embed_bf16: pipe_opt(device, MSL_ARGMAX, "embed_bf16_g"),
                embed_bf16_b: pipe_opt(device, MSL_ARGMAX, "embed_bf16_b"),
                argmax_p1_b: pipe_opt(device, MSL_ARGMAX, "argmax_p1_b"),
                argmax_p2_b: pipe_opt(device, MSL_ARGMAX, "argmax_p2_b"),
                std_prep: pipe_opt(device, MSL_STD_LLM, "std_prep_g"),
                std_prep_b: pipe_opt(device, MSL_STD_LLM, "std_prep_g_b"),
                std_prep_f16: pipe_opt(device, MSL_STD_LLM, "std_prep_g_f16"),
                std_prep_b_f16: pipe_opt(device, MSL_STD_LLM, "std_prep_g_b_f16"),
                std_prep_q8: pipe_opt(device, MSL_STD_LLM, "std_prep_g_q8"),
                std_prep_b_q8: pipe_opt(device, MSL_STD_LLM, "std_prep_g_b_q8"),
                res_norm: pipe_opt(device, MSL_STD_LLM, "res_norm_g"),
                res_norm_b: pipe_opt(device, MSL_STD_LLM, "res_norm_g_b"),
                add_bias: pipe_opt(device, MSL_STD_LLM, "add_bias_g"),
                add_bias_b: pipe_opt(device, MSL_STD_LLM, "add_bias_g_b"),
                silu_mul_b: pipe_opt(device, MSL_STD_LLM, "silu_mul_g_b"),
                attn_splitk_p1: pipe_opt(device, MSL_FLASH_ATTN, "attn_splitk_p1"),
                attn_splitk_p1_f16: pipe_opt(device, MSL_FLASH_ATTN, "attn_splitk_p1_f16"),
                attn_splitk_p1_q8: pipe_opt(device, MSL_FLASH_ATTN, "attn_splitk_p1_q8"),
                attn_fa_p1: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa_p1"),
                attn_fa_p1_f16: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa_p1_f16"),
                attn_fa3_p1: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa3_p1"),
                attn_fa3_p1_f16: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa3_p1_f16"),
                attn_fa3_direct: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa3_direct"),
                attn_fa3_direct_f16: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa3_direct_f16"),
                attn_splitk_p2: pipe_opt(device, MSL_FLASH_ATTN, "attn_splitk_p2"),
                attn_flash_b: pipe_opt(device, MSL_FLASH_ATTN, "attn_flash_b"),
                attn_flash_b_f16: pipe_opt(device, MSL_FLASH_ATTN, "attn_flash_b_f16"),
                attn_flash_b_q8: pipe_opt(device, MSL_FLASH_ATTN, "attn_flash_b_q8"),
                attn_flash_qt_f32: pipe_opt(device, MSL_FLASH_ATTN, "attn_flash_qt_f32"),
                attn_flash_qt_f16: pipe_opt(device, MSL_FLASH_ATTN, "attn_flash_qt_f16"),
                attn_flash_qt_q8: pipe_opt(device, MSL_FLASH_ATTN, "attn_flash_qt_q8"),
                attn_fa2_mma_f32_128: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa2_mma_f32_128"),
                attn_fa2_mma_f16_128: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa2_mma_f16_128"),
                attn_fa2_mma_q8_128: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa2_mma_q8_128"),
                attn_fa2_mma_f32_64: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa2_mma_f32_64"),
                attn_fa2_mma_f16_64: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa2_mma_f16_64"),
                attn_fa2_mma_q8_64: pipe_opt(device, MSL_FLASH_ATTN, "attn_fa2_mma_q8_64"),
                f32_to_f16_t: pipe_opt(device, crate::keel::MSL_F32_TO_F16_T, "keel_f32_to_f16_t"),
                f32_to_f16_t2: pipe_opt(device, crate::keel::MSL_F32_TO_F16_T2, "keel_f32_to_f16_t2"),
                kv_shift_rope_f32: pipe_opt(device, MSL_KV_SHIFT, "kv_shift_rope_f32"),
                kv_shift_rope_f16: pipe_opt(device, MSL_KV_SHIFT, "kv_shift_rope_f16"),
                kv_shift_rope_q8: pipe_opt(device, MSL_KV_SHIFT, "kv_shift_rope_q8"),
            })
        };
        let pipes = match build(&device) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("CORE init failed: {e}");
                return None;
            }
        };
        // Same env contract as the hand-rolled path (SPEED phases 4/5):
        // v2 kernels are the compiled-in defaults; =off/0 forces v1.
        let q4v2_on = match std::env::var("GEMMA_Q4_V2") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        // SPEED round 4: Q4_0 v3 kernel (current-ggml re-port,
        // 4-accumulator dot). Default OFF until it wins the bench
        // gate AND the in-stream gate; GEMMA_Q4_V3=1 selects it
        // over v2.
        let q4v3_on = match std::env::var("GEMMA_Q4_V3") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => false,
        };
        // KEEL Q4 v1: Keel-generated GGUF Q4_0 kernel
        // (Stage::Q4MatVec, v1 tiling — prescaled-activation mask
        // dot, shapes baked in). It won the isolated bench gate
        // against q4v2/q4v3 (EXPERIMENT log, KEEL Q4 OPT lane);
        // default OFF until the in-stream gate arbitrates;
        // GEMMA_KEEL_Q4=1 selects it over v3/v2 for plain
        // (no-prologue) Q4_0 matvecs.
        // KEEL Q4 v3 + Keel Q6_K v2 + coalesced Attn + Private arena:
        // Proven +22% over v2 baseline and +9.4% over LM Studio (22.63 tok/s F64,
        // 23.92 tok/s BOS, 31/31 tests, BOS/F64/F256 EXACT) -> compiled-in DEFAULT;
        // set =0 or =off to revert any lever independently for A/B checks.
        let keel_q4_on = match std::env::var("GEMMA_KEEL_Q4") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        let keel_q6k_on = match std::env::var("GEMMA_KEEL_Q6K") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => keel_q4_on,
        };
        let keel_attn_on = match std::env::var("GEMMA_KEEL_ATTN") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => keel_q4_on,
        };
        let arena_private_on = match std::env::var("GEMMA_ARENA_PRIVATE") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        let q6v2_on = match std::env::var("GEMMA_Q6K_V2") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        // GEMMA GAP phase, step 3: Q6_K v3 kernel (ushort-load
        // mapping). Default OFF until it wins the microbench AND the
        // in-stream gate; GEMMA_Q6K_V3=1 selects it over v2.
        let q6v3_on = match std::env::var("GEMMA_Q6K_V3") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => false,
        };
        // SPEED round 4: Q6_K v5 kernel (ggml mul_mv load-structure
        // port). It won the bench gate (152.2 GB/s at the head
        // shape) AND the in-stream gate (+2.03 ms/token, gates
        // EXACT), so it is the compiled-in DEFAULT;
        // GEMMA_Q6K_V5=0 (or =off) falls back to v2/v3.
        let q6v5_on = match std::env::var("GEMMA_Q6K_V5") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        // Bonsai kernel round (2026-11-30): matvec_mlx_q2_v2,
        // the simdgroup-cooperative quarter-group restructure of
        // the 2-bit MLX matvec. Default OFF until it passes the
        // Mac gate + bench; BONSAI_Q2_V2=1 selects it over v1.
        let q2v2_on = match std::env::var("BONSAI_Q2_V2") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => false,
        };
        // Bonsai kernel round (2026-11-30): matvec_mlx_q2_v3 —
        // v2's mapping plus mask extraction with prescaled
        // activations (the rest of the matvec_q4_0_v2 pattern).
        // It won the Mac A/B decisively (10.767 vs v2 9.004 vs
        // v1 7.847 tok/s interleaved means, gate-exact), so it
        // is the compiled-in DEFAULT; BONSAI_Q2_V3=0 (or =off)
        // opts out to v2 (if BONSAI_Q2_V2=1) or v1.
        let q2v3_on = match std::env::var("BONSAI_Q2_V3") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        // GEMMA GAP phase, step 2: hazard-tracking experiment. When on,
        // every core buffer is created with
        // MTLHazardTrackingModeUntracked (the ggml-metal
        // configuration): the driver then inserts no per-resource
        // dependency barriers between dispatches, and ordering rests
        // on in-encoder dispatch order — the token gates are the
        // judge. Measured 2026-11-30: gate-clean in every window
        // (BOS + France + France-256 exact) and non-negative on
        // speed in all three windows (+0.19 in the batch-A A/B), so
        // it is now the compiled-in DEFAULT; GEMMA_CORE_UNTRACKED=0
        // (or =off) restores the tracked historical behavior.
        let untracked_on = match std::env::var("GEMMA_CORE_UNTRACKED") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        // DIAGNOSTIC sequence (2026-11-30): concurrent dispatch type
        // for the token encoder (the ggml-metal configuration whose
        // A/B cost llama.cpp ~0.46 tok/s in step A1). The scheduler
        // computes dependency LEVELS from the ops' arena intervals
        // and inserts explicit buffer barriers between levels; ops
        // whose accesses are not modeled exactly (DeltaStep,
        // HeadPrep, prologue matvecs) act as full barriers. Default
        // OFF; GEMMA_CORE_CONCURRENT=1 enables.
        let concurrent_on = match std::env::var("GEMMA_CORE_CONCURRENT") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => false,
        };
        let splitk_on = match std::env::var("LLM_SPLITK") {
            Ok(v) => v != "off" && v != "0",
            Err(_) => true,
        };
        let fa_env = std::env::var("UNDERKEEL_FA_DECODE").ok();
        let fa_sel: u32 = match fa_env.as_deref() {
            Some("4") => 4,
            Some("3") => 3,
            _ => 1,
        };
        let fa_mode = std::sync::atomic::AtomicU32::new(match fa_env.as_deref() {
            Some(v) if v != "0" => fa_sel,
            _ => 0,
        });
        let prefill_fp16_mma = match std::env::var("UNDERKEEL_PREFILL_FP32") {
            Ok(v) => v == "0" || v == "off" || v == "false",
            Err(_) => true,
        };
        if std::env::var("UNDERKEEL_DEBUG").is_ok() {
            eprintln!("CORE runtime active (device: {})", device.name());
        }
        let argmax_buf = device.new_buffer(8192, MTLResourceOptions::StorageModeShared);
        let batch_buf = device.new_buffer(73728, MTLResourceOptions::StorageModeShared);
        let splitk_buf = device.new_buffer(
            2_105_344,
            MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked,
        );
        Some(Runtime {
            device,
            queue,
            pipes,
            q4v2_on,
            q4v3_on,
            q6v2_on,
            q6v3_on,
            q6v5_on,
            q2v2_on,
            q2v3_on,
            keel_pipe: std::cell::RefCell::new(None),  // lazy: (pipeline, rpt)
            keel_dual_pipe: std::cell::RefCell::new(None),
            keel_q4_on,
            keel_q4_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_on,
            keel_q6k_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_geo_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_qkv_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_id_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q5k_id_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_dual_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q8_0_id_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_vec_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_vec_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_rpt_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_fma_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_tpk_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_gsw_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_id_gpf_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_dual_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_dual_sel_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_dual_sel_wide_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_idx3_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_dual_v_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_dual_sel_v_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_grp_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_grp_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_bw_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_bw_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q8_0_bw_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_grp_bw_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_bw3_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_bw3_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q8_0_bw3_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_grp_bw3_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q4k_comb_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q6k_comb_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            moe_route_pipe: std::cell::RefCell::new(None),
            moe_fma_pipe: std::cell::RefCell::new(None),
            moe_silu_pipe: std::cell::RefCell::new(None),
            p39_arm_pipes: std::cell::RefCell::new(vec![None, None, None]),
            moe_gather_pipe: std::cell::RefCell::new(None),
            moe_bcombine_pipe: std::cell::RefCell::new(None),
            moe_combine_pipe: std::cell::RefCell::new(None),
            moe_route1_pipe: std::cell::RefCell::new(None),
            moe_fma0_pipe: std::cell::RefCell::new(None),
            moe_topk2_pipe: std::cell::RefCell::new(None),
            moe_dot2_pipe: std::cell::RefCell::new(None),
            moe_dot2w_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            q6k_v5_idx_pipe: std::cell::RefCell::new(None),
            moe_argmax_fresh: std::cell::Cell::new(false),
            moe_topk3_pipe: std::cell::RefCell::new(None),
            moe_dot2f_pipe: std::cell::RefCell::new(None),
            moe_dot2b_pipe: std::cell::RefCell::new(None),
            moe_topk3b_pipe: std::cell::RefCell::new(None),
            keel_q4k_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q5k_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q5k_geo_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q5k_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q8_0_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q2k_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q2k_idx_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_f32_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            q4x_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_mxfp4_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_mxfp4_grp_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_q8_0_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_f16_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_f16_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_bf16_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            keel_bf16_b_pipes: std::cell::RefCell::new(std::collections::HashMap::new()),
            prefill_fp16_mma,
            keel_attn_on,
            arena_private_on,
            arena_stage: None,
            embed_q6k: None,
            argmax_buf,
            batch_buf,
            x_ht_buf: None,
            splitk_buf,
            splitk_on,
            fa_mode,
            fa_sel,
            untracked_on,
            concurrent_on,
            chain_event: None,
            chain_val: 0,
            arena: None,
            arena_cap: 0,
            arena_cur: 0,
            act: None,
            act_cap: 0,
            act_cur: 0,
            stage_buf: None,
            state_buf: None,
            state_snap: None,
            graph_key: 0,
            graph: None,
            stat_enc: 0.0,
            stat_wall: 0.0,
            stat_n: 0,
        })
    }

    /// Resource options for every core buffer: shared storage, plus
    /// untracked hazard mode unless GEMMA_CORE_UNTRACKED=0 opted out.
    fn buf_opts(&self) -> MTLResourceOptions {
        let mut opts = MTLResourceOptions::StorageModeShared;
        if self.untracked_on {
            opts |= MTLResourceOptions::HazardTrackingModeUntracked;
        }
        opts
    }

    /// (Re)allocate the weight and activation arenas for a model build.
    /// Called once per model per process in practice; a rebuild (after
    /// a failed build, or a different model) starts from clean buffers.
    pub fn begin_model(&mut self, weight_bytes: u64, act_bytes: u64) -> Result<(), String> {
        // Metal refuses any single buffer larger than the device's
        // max_buffer_length, and the metal crate surfaces that refusal
        // silently: the arena slot comes back None, or holding a buffer
        // that reports length 0. Before this check, the first stage()
        // then panicked with the misleading "stage before begin_model".
        // The limit is a fixed per-device property (9,534,832,640 bytes
        // on a 16 GB M1 Pro), not a free-RAM threshold: a 12.2 GB weight
        // arena can never be a single buffer there, however much memory
        // is free. Refuse up front, in plain words, instead.
        let max_buffer = self.device.max_buffer_length();
        let gb = |b: u64| b as f64 / 1_000_000_000.0;
        if weight_bytes > max_buffer || act_bytes > max_buffer {
            let (what, need) = if weight_bytes > max_buffer {
                ("weights", weight_bytes)
            } else {
                ("activations", act_bytes)
            };
            return Err(format!(
                "model too large for this GPU: its {what} need a single {:.2} GB Metal buffer \
                 ({need} bytes), but {} allows at most {:.2} GB per buffer ({max_buffer} bytes). \
                 This model cannot be loaded on this device.",
                gb(need),
                self.device.name(),
                gb(max_buffer),
            ));
        }
        let arena_opts = if self.arena_private_on {
            let mut o = MTLResourceOptions::StorageModePrivate;
            if self.untracked_on {
                o |= MTLResourceOptions::HazardTrackingModeUntracked;
            }
            o
        } else {
            self.buf_opts()
        };
        self.arena = Some(self.device.new_buffer(weight_bytes.max(1), arena_opts));
        self.arena_cap = weight_bytes;
        self.arena_cur = 0;
        self.arena_stage = if self.arena_private_on {
            Some(self.device.new_buffer(64 << 20, MTLResourceOptions::StorageModeShared))
        } else {
            None
        };
        self.embed_q6k = None;
        self.act = Some(self.device.new_buffer(act_bytes.max(1), self.buf_opts()));
        self.act_cap = act_bytes;
        self.act_cur = 0;
        // At or under the limit an allocation can still come back
        // unusable (see above). Verify the arenas really hold what was
        // requested instead of letting a later stage() trip over it.
        let usable = |slot: &Option<Buffer>, need: u64| {
            slot.as_ref().map(|b| b.length() >= need.max(1)).unwrap_or(false)
        };
        if !usable(&self.arena, weight_bytes) || !usable(&self.act, act_bytes) {
            let (what, need) = if !usable(&self.arena, weight_bytes) {
                ("weights", weight_bytes)
            } else {
                ("activations", act_bytes)
            };
            self.arena = None;
            self.act = None;
            return Err(format!(
                "GPU buffer allocation failed: Metal could not provide a usable {:.2} GB buffer \
                 for the model's {what} on {} (device per-buffer limit {:.2} GB). \
                 This model cannot be loaded on this device.",
                gb(need),
                self.device.name(),
                gb(max_buffer),
            ));
        }
        Ok(())
    }

    /// Free the temporary blit-staging buffer after model weight staging completes.
    pub fn finish_staging(&mut self) {
        self.arena_stage = None;
    }

    /// Register embedding table (Q6_K, Q4_K, Q8_0, or Q4_0) in the weight arena for GPU lookup.
    pub fn set_embed(&mut self, wemb: TensorRef, hidden: usize, scale: f32) {
        self.embed_q6k = Some((wemb, hidden, scale));
    }

    /// Back-compat alias for Gemma's Q6_K embedding registration.
    pub fn set_embed_q6k(&mut self, wemb: TensorRef, hidden: usize, scale: f32) {
        self.set_embed(wemb, hidden, scale);
    }

    /// Stage one weight tensor into the arena (one-time memcpy or chunked blit for Private).
    pub fn stage(&mut self, bytes: &[u8], fmt: Fmt, rows: u64, cols: u64) -> TensorRef {
        let off = align256(self.arena_cur);
        let end = off + bytes.len() as u64;
        assert!(end <= self.arena_cap, "core arena overflow: {end} > {}", self.arena_cap);
        let arena = self.arena.as_ref().expect("stage before begin_model");
        if let Some(stg) = self.arena_stage.as_ref() {
            let cap = stg.length() as usize;
            let mut done = 0usize;
            while done < bytes.len() {
                let chunk = (bytes.len() - done).min(cap);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr().add(done),
                        stg.contents() as *mut u8,
                        chunk,
                    );
                }
                let cmd = self.queue.new_command_buffer();
                let blit = cmd.new_blit_command_encoder();
                blit.copy_from_buffer(stg, 0, arena, off + done as u64, chunk as u64);
                blit.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                done += chunk;
            }
        } else {
            unsafe {
                let dst = (arena.contents() as *mut u8).add(off as usize);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            }
        }
        self.arena_cur = end;
        TensorRef { off, len: bytes.len() as u64, fmt, rows, cols }
    }

    /// Allocate one activation slot (byte offset into the act arena).
    pub fn act_alloc(&mut self, bytes: u64) -> Act {
        let off = align256(self.act_cur);
        let end = off + bytes;
        assert!(end <= self.act_cap, "core act arena overflow: {end} > {}", self.act_cap);
        self.act_cur = end;
        off
    }

    /// True when all three f16-KV pipelines compiled (round 3). The
    /// state owner checks this before selecting f16 storage.
    pub fn kv_f16_ok(&self) -> bool {
        self.pipes.attn_f16.is_some() && self.pipes.attn_prep_f16.is_some() && self.pipes.copy_f16.is_some()
    }

    pub fn alloc_kv(&self, total_bytes: u64) -> Option<Buffer> {
        Some(self.device.new_buffer(total_bytes.max(1), self.buf_opts()))
    }

    pub fn write_act(&self, off: Act, data: &[f32]) {
        let act = self.act.as_ref().expect("write_act before begin_model");
        unsafe {
            let dst = (act.contents() as *mut u8).add(off as usize) as *mut f32;
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
    }

    /// Host-view an activation slot. Valid until the next call that rewrites it.
    pub fn act_slice(&self, off: Act, n: usize) -> &[f32] {
        let act = self.act.as_ref().expect("act_slice before begin_model");
        unsafe {
            let ptr = (act.contents() as *const u8).add(off as usize) as *const f32;
            std::slice::from_raw_parts(ptr, n)
        }
    }

    /// Host-read an activation slot (router logits, gate checks).
    pub fn read_act(&self, off: Act, dst: &mut [f32]) {
        let act = self.act.as_ref().expect("read_act before begin_model");
        unsafe {
            let src = (act.contents() as *const u8).add(off as usize) as *const f32;
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
    }

    /// Allocate the bounded expert staging buffer (host-visible;
    /// the driver preads the current layer's experts into it).
    pub fn begin_stage(&mut self, bytes: u64) {
        self.stage_buf = Some(self.device.new_buffer(bytes.max(1), self.buf_opts()));
    }

    /// Raw pointer to the staging buffer (for pread by the driver).
    pub fn stage_ptr(&self) -> Option<*mut u8> {
        self.stage_buf.as_ref().map(|b| b.contents() as *mut u8)
    }

    pub fn stage_len(&self) -> u64 {
        self.stage_buf.as_ref().map(|b| b.length()).unwrap_or(0)
    }

    /// Host-read the recurrent-state buffer (op unit checks).
    pub fn read_state(&self, off: u64, dst: &mut [f32]) {
        let buf = self.state_buf.as_ref().expect("read_state before begin_state");
        unsafe {
            let src = (buf.contents() as *const u8).add(off as usize) as *const f32;
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
    }

    /// Allocate the recurrent-state buffer, zeroed.
    pub fn begin_state(&mut self, bytes: u64) {
        let buf = self.device.new_buffer(bytes.max(1), self.buf_opts());
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, bytes as usize);
        }
        self.state_buf = Some(buf);
    }

    /// Zero the whole activation arena in place (diagnostic:
    /// converts an uninitialized-read in the act arena into a
    /// deterministic value; Q4-D stage 12 root-cause work).
    pub fn zero_act_all(&self) {
        let act = self.act.as_ref().expect("zero_act_all before begin_model");
        unsafe {
            std::ptr::write_bytes(act.contents() as *mut u8, 0, act.length() as usize);
        }
    }

    /// Zero the recurrent-state buffer in place (fresh sequence on
    /// the same staged weights; used by multi-prompt drivers).
    pub fn zero_state(&self) {
        let buf = self.state_buf.as_ref().expect("zero_state before begin_state");
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, buf.length() as usize);
        }
    }

    /// Snapshot the recurrent-state buffer into a same-size side
    /// buffer (GPU blit; spec-decode Stage 4 rollback). Allocates
    /// the side buffer on first use.
    pub fn snapshot_state(&mut self) {
        let len = self.state_buf.as_ref().expect("snapshot_state before begin_state").length();
        if self.state_snap.as_ref().map(|b| b.length()) != Some(len) {
            self.state_snap = Some(self.device.new_buffer(len.max(1), self.buf_opts()));
        }
        let src = self.state_buf.as_ref().unwrap().clone();
        let dst = self.state_snap.as_ref().unwrap().clone();
        self.blit_copy(&src, &dst, len);
    }

    /// Restore the recurrent-state buffer from the snapshot.
    pub fn restore_state(&mut self) {
        let src = self.state_snap.as_ref().expect("restore_state before snapshot_state").clone();
        let dst = self.state_buf.as_ref().expect("restore_state before begin_state").clone();
        let len = src.length();
        self.blit_copy(&src, &dst, len);
    }

    fn blit_copy(&self, src: &Buffer, dst: &Buffer, len: u64) {
        let cmd = self.queue.new_command_buffer();
        let blit = cmd.new_blit_command_encoder();
        blit.copy_from_buffer(src, 0, dst, 0, len);
        blit.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Is the Q4_0 v2 kernel active for a matvec of this output size?
    pub fn q4v2_active(&self, out: usize) -> bool {
        self.q4v2_on && self.pipes.q4v2.is_some() && out % 8 == 0
    }

    pub fn q4v3_active(&self, out: usize) -> bool {
        self.q4v3_on && self.pipes.q4v3.is_some() && out % 8 == 0
    }

    /// Is the Keel Q4 v1 kernel selected for a plain Q4_0 matvec
    /// of this output size? (The v1 tiling needs out % 8 == 0;
    /// other sizes keep the v3/v2/v1 incumbent path.)
    pub fn keel_q4_active(&self, out: usize) -> bool {
        self.keel_q4_on && out % 8 == 0
    }

    /// Lazy per-shape pipeline for the Keel-generated Q4_0
    /// kernel (src/keel.rs `msl_q4`, statically specialized on
    /// (rows = out, cols = inn); compiled on first use of a
    /// shape and cached for the life of the runtime).
    fn keel_q4_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q4_matvec_program().msl_q4(rows, cols);
        let p = pipe(&self.device, &src, "keel_q4_matvec_q4").expect("keel q4 pipeline");
        if std::env::var("UNDERKEEL_DEBUG").is_ok() {
            eprintln!("KEEL_Q4 pipe compiled: out={rows} inn={cols}");
        }
        self.keel_q4_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    pub fn keel_q6k_active(&self, out: usize) -> bool {
        self.keel_q6k_on && out % 4 == 0
    }

    fn keel_q6k_pipe(&self, rows: usize, cols: usize, cap: f32) -> ComputePipelineState {
        let key = (rows, cols, cap.to_bits());
        // ROUND8 (copy-only): UNDERKEEL_Q6K_VEC routes through the
        // vectorized-load generator, cached in its own map.
        if crate::keel::q6k_vec_enabled() {
            if let Some(p) = self.keel_q6k_vec_pipes.borrow().get(&key) {
                return p.clone();
            }
            let src = crate::keel::q6k_matvec_program().msl_q6k_vec(rows, cols, cap);
            let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").expect("keel q6k vec pipeline");
            self.keel_q6k_vec_pipes.borrow_mut().insert(key, p.clone());
            return p;
        }
        if let Some(p) = self.keel_q6k_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q6k_matvec_program().msl_q6k(rows, cols, cap);
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").expect("keel q6k pipeline");
        if std::env::var("UNDERKEEL_DEBUG").is_ok() {
            eprintln!("KEEL_Q6K pipe compiled: out={rows} inn={cols} cap={cap}");
        }
        self.keel_q6k_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q4_b_pipe(&self, rows: usize, cols: usize, k: usize, fp16_act: bool) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, k_key, if k >= 9 { true } else { fp16_act });
        if let Some(p) = self.keel_q4_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q4_matvec_program().msl_q4_batch(rows, cols, k_key, fp16_act);
        let p = pipe(&self.device, &src, "keel_q4_matvec_q4_b").expect("keel q4 batch pipeline");
        self.keel_q4_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q6k_b_pipe(&self, rows: usize, cols: usize, cap: f32, k: usize, fp16_act: bool, fp16_mma: bool) -> ComputePipelineState {
        let k_key = if k >= 9 && fp16_mma { 64 } else { k };
        let key = (rows, cols, cap.to_bits(), k_key, if k >= 9 && fp16_mma { false } else { fp16_act }, fp16_mma);
        if let Some(p) = self.keel_q6k_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q6k_matvec_program().msl_q6k_batch_ex(rows, cols, cap, k_key, fp16_act, fp16_mma);
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k_b").expect("keel q6k batch pipeline");
        self.keel_q6k_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q4k_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k(rows, cols);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("keel q4k pipeline");
        self.keel_q4k_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    /// ROUND15: Q4_K pipe honoring `q4k_geo_for`, paired with
    /// `q4k_geo_grid`; falls back to the stock pipe when no geo
    /// geometry applies. Indexed/batched Q4_K paths keep stock pipes.
    fn keel_q4k_pipe_geo(&self, rows: usize, cols: usize) -> ComputePipelineState {
        let Some((nsg, nr)) = crate::keel::q4k_geo_for(rows) else {
            return self.keel_q4k_pipe(rows, cols);
        };
        let key = (rows, cols, nsg, nr);
        if let Some(p) = self.keel_q4k_geo_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, nsg, nr);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("keel q4k geo pipeline");
        self.keel_q4k_geo_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q4k_b_pipe(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> ComputePipelineState {
        let k_key = if k >= 9 && fp16_mma { 64 } else { k };
        let key = (rows, cols, k_key, fp16_mma);
        if let Some(p) = self.keel_q4k_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_batch_ex(rows, cols, k_key, fp16_mma);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k_b").expect("keel q4k batch pipeline");
        self.keel_q4k_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q8_0_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q8_0_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q8_0_matvec_program().msl_q8_0(rows, cols);
        let p = pipe(&self.device, &src, "keel_q8_0_matvec_q8_0").expect("keel q8_0 pipeline");
        self.keel_q8_0_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn keel_mxfp4_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_mxfp4_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::mxfp4_matvec_program().msl_mxfp4(rows, cols);
        let p = pipe(&self.device, &src, "keel_mxfp4_matvec_mxfp4").expect("keel mxfp4 pipeline");
        self.keel_mxfp4_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn keel_q2k_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q2k_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q2k_matvec_program().msl_q2k(rows, cols);
        let p = pipe(&self.device, &src, "keel_q2k_matvec_q2k").expect("keel q2k pipeline");
        self.keel_q2k_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn keel_f32_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_f32_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::f32_matvec_program("f32_matvec").msl_f32(rows, cols);
        let fn_name = if cols % 32 != 0 { "keel_f32_matvec_f32s" } else { "keel_f32_matvec_f32" };
        let p = pipe(&self.device, &src, fn_name).expect("keel f32 pipeline");
        self.keel_f32_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    /// Lazy pipelines for the Q4-D stage-6 parameterized graph
    /// epilogues (MSL_Q4X): one compile per kernel name, cached.
    fn q4x_pipe(&self, name: &'static str) -> ComputePipelineState {
        if let Some(p) = self.q4x_pipes.borrow().get(name) {
            return p.clone();
        }
        let p = pipe(&self.device, MSL_Q4X, name).expect("q4x pipeline");
        self.q4x_pipes.borrow_mut().insert(name, p.clone());
        p
    }

    fn keel_q8_0_b_pipe(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> ComputePipelineState {
        let k_key = if k >= 9 && fp16_mma { 64 } else { k };
        let key = (rows, cols, k_key, fp16_mma);
        if let Some(p) = self.keel_q8_0_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q8_0_matvec_program().msl_q8_0_batch_ex(rows, cols, k_key, fp16_mma);
        let p = pipe(&self.device, &src, "keel_q8_0_matvec_q8_0_b").expect("keel q8_0 batch pipeline");
        self.keel_q8_0_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q5k_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q5k_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q5k_matvec_program().msl_q5k(rows, cols);
        let p = pipe(&self.device, &src, "keel_q5k_matvec_q5k").expect("keel q5k pipeline");
        self.keel_q5k_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    /// ROUND12 (copy-only): Q5_K pipe honoring the UNDERKEEL_Q5K_GEO
    /// geometry override for this row count (falls back to the stock
    /// pipe when no geometry applies). Used ONLY by the plain
    /// `enc_matvec` path, paired with `q5k_geo_grid`; the indexed and
    /// batched Q5_K paths keep the stock pipe/grid.
    fn keel_q5k_pipe_geo(&self, rows: usize, cols: usize) -> ComputePipelineState {
        let Some((nsg, nr)) = crate::keel::q5k_geo_for(rows) else {
            return self.keel_q5k_pipe(rows, cols);
        };
        let key = (rows, cols, nsg, nr);
        if let Some(p) = self.keel_q5k_geo_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q5k_matvec_program().msl_q5k_rpt(rows, cols, nsg, nr);
        let p = pipe(&self.device, &src, "keel_q5k_matvec_q5k").expect("keel q5k geo pipeline");
        self.keel_q5k_geo_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q5k_b_pipe(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> ComputePipelineState {
        let k_key = if k >= 9 && fp16_mma { 64 } else { k };
        let key = (rows, cols, k_key, fp16_mma);
        if let Some(p) = self.keel_q5k_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q5k_matvec_program().msl_q5k_batch_ex(rows, cols, k_key, fp16_mma);
        let p = pipe(&self.device, &src, "keel_q5k_matvec_q5k_b").expect("keel q5k batch pipeline");
        self.keel_q5k_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_f16_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_f16_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::f16_matvec_program().msl_f16(rows, cols);
        let p = pipe(&self.device, &src, "keel_f16_matvec_f16").expect("keel f16 pipeline");
        self.keel_f16_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn keel_f16_b_pipe(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> ComputePipelineState {
        let k_key = if k >= 9 && fp16_mma { 64 } else { k };
        let key = (rows, cols, k_key, fp16_mma);
        if let Some(p) = self.keel_f16_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::f16_matvec_program().msl_f16_batch_ex(rows, cols, k_key, fp16_mma);
        let p = pipe(&self.device, &src, "keel_f16_matvec_f16_b").expect("keel f16 batch pipeline");
        self.keel_f16_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_bf16_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_bf16_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::bf16_matvec_program().msl_bf16(rows, cols);
        let p = pipe(&self.device, &src, "keel_bf16_matvec_bf16").expect("keel bf16 pipeline");
        self.keel_bf16_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn keel_bf16_b_pipe(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> ComputePipelineState {
        let k_key = if k >= 9 && fp16_mma { 64 } else { k };
        let key = (rows, cols, k_key, fp16_mma);
        if let Some(p) = self.keel_bf16_b_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::bf16_matvec_program().msl_bf16_batch_ex(rows, cols, k_key, fp16_mma);
        let p = pipe(&self.device, &src, "keel_bf16_matvec_bf16_b").expect("keel bf16 batch pipeline");
        self.keel_bf16_b_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    /// Pre-compile all n=1 Keel pipelines for a graph ahead of timed decode.
    pub fn prewarm_n1_pipes(&self, g: &Graph) {
        for op in &g.ops {
            if let Op::Matvec { w, inn, out, pro: Prologue::None, cap, .. } = op {
                match w.fmt {
                    Fmt::Q4_0 if self.keel_q4_active(*out) => { let _ = self.keel_q4_pipe(*out, *inn); }
                    Fmt::Q6_K if self.keel_q6k_active(*out) => { let _ = self.keel_q6k_pipe(*out, *inn, *cap); }
                    Fmt::Q4_K => { let _ = self.keel_q4k_pipe_geo(*out, *inn); }
                    Fmt::Q5_K => { let _ = self.keel_q5k_pipe(*out, *inn); }
                    Fmt::Q8_0 => { let _ = self.keel_q8_0_pipe(*out, *inn); }
                    Fmt::Mxfp4 => { let _ = self.keel_mxfp4_pipe(*out, *inn); }
                    Fmt::F16 => { let _ = self.keel_f16_pipe(*out, *inn); }
                    Fmt::BF16 => { let _ = self.keel_bf16_pipe(*out, *inn); }
                    _ => {}
                }
            }
        }
    }

    /// Is the Q6_K v2 kernel active for a matvec of this output size?
    pub fn q6k_v2_active(&self, out: usize) -> bool {
        self.q6v2_on && self.pipes.q6v2.is_some() && out % 8 == 0
    }

    pub fn q6k_v3_active(&self, out: usize) -> bool {
        self.q6v3_on && self.pipes.q6v3.is_some() && out % 8 == 0
    }

    pub fn q6k_v5_active(&self, out: usize) -> bool {
        self.q6v5_on && self.pipes.q6v5.is_some() && out % 4 == 0
    }

    fn resolve(&self, kv: &KvState, addr: Addr) -> (Buffer, u64) {
        match addr {
            Addr::Act(off) => (self.act.as_ref().expect("act arena").clone(), off),
            Addr::KvK(l) => (kv.buf.as_ref().expect("kv buffer").clone(), kv.k_off[l]),
            Addr::KvV(l) => (kv.buf.as_ref().expect("kv buffer").clone(), kv.v_off[l]),
        }
    }

    /// Pre-encode support audit: every op/prologue in the graph must be
    /// encodable by this runtime, so a decline never happens mid-token.
    fn graph_supported(&self, g: &Graph) -> bool {
        self.ops_supported(&g.ops)
    }

    /// Support audit over an op slice (whole graphs and segments).
    pub fn ops_supported(&self, ops: &[Op]) -> bool {
        for op in ops {
            match op {
                Op::Matvec { w, inn, out, pro, .. } => {
                    match pro {
                        Prologue::None => {}
                        // An Rms prologue has no fallback: the norm
                        // stage does not exist in the graph, so the
                        // v2r kernel must be live for this shape.
                        Prologue::Rms { .. } => match w.fmt {
                            Fmt::Q4_0 => {
                                if !(self.q4v2_on && self.pipes.q4v2r.is_some() && *out % 8 == 0) {
                                    return false;
                                }
                            }
                            Fmt::Q6_K => {
                                if !(self.q6v2_on && self.pipes.q6v2r.is_some() && *out % 8 == 0) {
                                    return false;
                                }
                            }
                            Fmt::Q4_K | Fmt::Q5_K | Fmt::Q8_0 | Fmt::Q2K | Fmt::Mxfp4 | Fmt::F16 | Fmt::BF16 => return false,
                            Fmt::MlxQ4 => return false,
                            Fmt::MlxQ2 => return false,
                            Fmt::F32 => return false,
                        },
                        Prologue::ActPair { .. } => {
                            if w.fmt != Fmt::Q4_0
                                || !(self.q4v2_on && self.pipes.q4v2a.is_some() && *out % 8 == 0)
                            {
                                return false;
                            }
                        }
                    }
                    match w.fmt {
                        Fmt::Q4_0 => {
                            // The v1 fallback kernel's partials array is
                            // 512 wide: blocks (inn/32) must fit when
                            // neither v2 nor v3 is active for this shape.
                            if !self.keel_q4_active(*out) && !self.q4v2_active(*out) && !self.q4v3_active(*out) && *inn / 32 > 512 {
                                return false;
                            }
                        }
                        Fmt::Q4_K | Fmt::Q5_K => {
                            if *inn % 256 != 0 {
                                return false;
                            }
                        }
                        Fmt::Q8_0 | Fmt::Mxfp4 | Fmt::F16 | Fmt::BF16 => {
                            if *inn % 32 != 0 {
                                return false;
                            }
                        }
                        Fmt::Q2K => {
                            if *inn % 256 != 0 {
                                return false;
                            }
                        }
                        Fmt::Q6_K => {}
                        Fmt::F32 => {}
                        Fmt::MlxQ4 => return false,
                        Fmt::MlxQ2 => return false,
                    }
                }
                Op::StdPrep { .. } => {
                    if self.pipes.std_prep.is_none() {
                        return false;
                    }
                }
                Op::ResNorm { .. } => {
                    if self.pipes.res_norm.is_none() {
                        return false;
                    }
                }
                Op::AddBias { .. } => {
                    if self.pipes.add_bias.is_none() {
                        return false;
                    }
                }
                Op::DeltaStepX { .. } | Op::PleConv { .. } => {
                    if self.state_buf.is_none() {
                        return false;
                    }
                }
                Op::HcMixLo { .. }
                | Op::HcMixMean { .. }
                | Op::HcCombine { .. }
                | Op::PleGate { .. }
                | Op::NormRope { .. }
                | Op::HeadPrepX { .. }
                | Op::AttnGather { .. }
                | Op::StreamEmbedX { .. } => {}
                Op::Attn { prep, .. } => {
                    if prep.is_some() && self.pipes.attn_prep.is_none() {
                        return false;
                    }
                }
                Op::MatvecMlx { w, buf, .. } => {
                    let ok = match w.fmt {
                        Fmt::MlxQ4 => self.pipes.mlxq4.is_some(),
                        Fmt::MlxQ2 => {
                            self.pipes.mlxq2.is_some()
                                || (self.q2v2_on && self.pipes.mlxq2v2.is_some())
                                || (self.q2v3_on && self.pipes.mlxq2v3.is_some())
                        }
                        _ => false,
                    };
                    if !ok {
                        return false;
                    }
                    if *buf == WBuf::Stage && self.stage_buf.is_none() {
                        return false;
                    }
                }
                Op::DeltaStep { .. } => {
                    if self.pipes.delta_conv.is_none()
                        || self.pipes.delta_norm_qk.is_none()
                        || self.pipes.delta_step.is_none()
                        || self.pipes.delta_gnorm.is_none()
                        || self.state_buf.is_none()
                    {
                        return false;
                    }
                }
                Op::KeelDual { gw, gs, gb, uw, us, ub, .. } => {
                    if gw.fmt != Fmt::MlxQ2
                        || gs.fmt != Fmt::MlxQ2
                        || gb.fmt != Fmt::MlxQ2
                        || uw.fmt != Fmt::MlxQ2
                        || us.fmt != Fmt::MlxQ2
                        || ub.fmt != Fmt::MlxQ2
                    {
                        return false;
                    }
                }
                Op::KeelMlp { gw, gs, uw, us, .. } => {
                    if gw.fmt != Fmt::MlxQ2
                        || gs.fmt != Fmt::MlxQ2
                        || uw.fmt != Fmt::MlxQ2
                        || us.fmt != Fmt::MlxQ2
                    {
                        return false;
                    }
                }
                Op::MatvecMlxB { w, buf, k, .. } => {
                    // The batched kernel exists only for MlxQ2.
                    if w.fmt != Fmt::MlxQ2 || *k == 0 || *k > 8 || self.pipes.mlxq2b.is_none() {
                        return false;
                    }
                    if *buf == WBuf::Stage && self.stage_buf.is_none() {
                        return false;
                    }
                }
                Op::DeltaStepB { .. } => {
                    if self.pipes.delta_conv.is_none()
                        || self.pipes.delta_norm_qk.is_none()
                        || self.pipes.delta_step.is_none()
                        || self.pipes.delta_gnorm.is_none()
                        || self.state_buf.is_none()
                    {
                        return false;
                    }
                }
                Op::HeadPrepB { .. } => {
                    if self.pipes.head_prep.is_none() {
                        return false;
                    }
                }
                Op::AttnB { .. } => {
                    if self.pipes.attnb.is_none() {
                        return false;
                    }
                }
                Op::HeadPrep { .. } => {
                    if self.pipes.head_prep.is_none() {
                        return false;
                    }
                }
                Op::GateMul { .. } => {
                    if self.pipes.gate_mul.is_none() {
                        return false;
                    }
                }
                Op::SiluMul { .. } => {
                    if self.pipes.silu_mul.is_none() {
                        return false;
                    }
                }
                Op::SiluMulOai { .. } => {
                    if self.pipes.silu_mul_oai.is_none() {
                        return false;
                    }
                }
                Op::ScaleSigmoid { .. } => {
                    if self.pipes.scale_sigmoid.is_none() {
                        return false;
                    }
                }
                Op::Fma { .. } => {
                    if self.pipes.fma.is_none() {
                        return false;
                    }
                }
                Op::Zero { .. } => {
                    if self.pipes.zero.is_none() {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// Encode and run one token from the graph; returns the logits.
    pub fn encode_token(&mut self, g: &Graph, kv: &KvState, pos: usize) -> Option<Vec<f32>> {
        if !self.encode_segment(&g.ops, kv, pos) {
            return None;
        }
        let act = self.act.as_ref()?;
        let mut out = vec![0f32; g.vocab];
        read_buffer_f32(act, g.logits, &mut out);
        Some(out)
    }

    /// Encode and run one token + 2-stage GPU argmax in ONE command buffer;
    /// reads back only 4 bytes (the winning token id), avoiding the 1 MB CPU
    /// logits copy and scan on greedy decode.
    pub fn encode_token_argmax(&mut self, g: &Graph, kv: &KvState, pos: usize) -> Option<u32> {
        let p1 = self.pipes.argmax_p1.as_ref()?;
        let p2 = self.pipes.argmax_p2.as_ref()?;
        if kv.buf.is_none() || !self.ops_supported(&g.ops) {
            return None;
        }
        let act = self.act.as_ref()?;
        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            for op in &g.ops {
                self.encode_op(&enc, op, kv, pos);
            }
            #[repr(C)]
            struct P { n: u32 }
            let prm = P { n: g.vocab as u32 };
            enc.set_compute_pipeline_state(p1);
            enc.set_buffer(0, Some(act), g.logits);
            enc.set_buffer(1, Some(&self.argmax_buf), 0);
            enc.set_buffer(2, Some(&self.argmax_buf), 1024);
            enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: 256, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.set_compute_pipeline_state(p2);
            enc.set_buffer(0, Some(&self.argmax_buf), 0);
            enc.set_buffer(1, Some(&self.argmax_buf), 1024);
            enc.set_buffer(2, Some(&self.argmax_buf), 2048);
            enc.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let ptr = unsafe { (self.argmax_buf.contents() as *const u8).add(2048) as *const u32 };
        Some(unsafe { *ptr })
    }

    /// Zero-bubble pipelined greedy decode: runs `count` consecutive decode tokens
    /// entirely on GPU (GPU Q6_K embedding lookup reading `cur_id` + graph ops +
    /// 2-stage GPU argmax writing `cur_id` and `out_ids[step]`), batched into
    /// async-committed Metal command buffers (default 8 tokens/CB) so GPU stays
    /// 100% saturated with zero CPU-GPU sync bubbles between tokens.
    /// Returns the `count` generated tokens `[first_tok, pred_0, ..., pred_{count-2}]`.
    fn embed_1_spec(&self, wemb: TensorRef, hidden: usize) -> Option<(ComputePipelineState, u32, u64)> {
        match wemb.fmt {
            Fmt::Q6_K if hidden % 256 == 0 => Some((self.pipes.embed_q6k.as_ref()?.clone(), (hidden / 256) as u32, 64)),
            Fmt::Q4_K if hidden % 256 == 0 => Some((self.pipes.embed_q4k.as_ref()?.clone(), (hidden / 256) as u32, 128)),
            Fmt::Q5_K if hidden % 256 == 0 => Some((self.pipes.embed_q5k.as_ref()?.clone(), (hidden / 256) as u32, 128)),
            Fmt::Q8_0 if hidden % 32 == 0 => Some((self.pipes.embed_q8_0.as_ref()?.clone(), (hidden / 32) as u32, 32)),
            Fmt::Q4_0 if hidden % 32 == 0 => Some((self.pipes.embed_q4_0.as_ref()?.clone(), (hidden / 32) as u32, 16)),
            Fmt::F16 if hidden % 32 == 0 => Some((self.pipes.embed_f16.as_ref()?.clone(), (hidden / 32) as u32, 32)),
            Fmt::BF16 if hidden % 32 == 0 => Some((self.pipes.embed_bf16.as_ref()?.clone(), (hidden / 32) as u32, 32)),
            _ => None,
        }
    }

    fn embed_b_spec(&self, wemb: TensorRef, hidden: usize) -> Option<(ComputePipelineState, u32, u64)> {
        match wemb.fmt {
            Fmt::Q6_K if hidden % 256 == 0 => Some((self.pipes.embed_q6k_b.as_ref()?.clone(), (hidden / 256) as u32, 64)),
            Fmt::Q4_K if hidden % 256 == 0 => Some((self.pipes.embed_q4k_b.as_ref()?.clone(), (hidden / 256) as u32, 128)),
            Fmt::Q5_K if hidden % 256 == 0 => Some((self.pipes.embed_q5k_b.as_ref()?.clone(), (hidden / 256) as u32, 128)),
            Fmt::Q8_0 if hidden % 32 == 0 => Some((self.pipes.embed_q8_0_b.as_ref()?.clone(), (hidden / 32) as u32, 32)),
            Fmt::Q4_0 if hidden % 32 == 0 => Some((self.pipes.embed_q4_0_b.as_ref()?.clone(), (hidden / 32) as u32, 16)),
            Fmt::F16 if hidden % 32 == 0 => Some((self.pipes.embed_f16_b.as_ref()?.clone(), (hidden / 32) as u32, 32)),
            Fmt::BF16 if hidden % 32 == 0 => Some((self.pipes.embed_bf16_b.as_ref()?.clone(), (hidden / 32) as u32, 32)),
            _ => None,
        }
    }

    /// Run a single token forward with GPU embedding lookup + GPU argmax (zero CPU embedding copy).
    pub fn encode_token_gpu_embed_argmax(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        tok: u32,
    ) -> Option<u32> {
        self.arena_stage = None;
        let p1 = self.pipes.argmax_p1.as_ref()?;
        let p2 = self.pipes.argmax_p2.as_ref()?;
        let (wemb, hidden, scale) = self.embed_q6k?;
        let (p_emb, emb_blocks, emb_nt) = self.embed_1_spec(wemb, hidden)?;
        if kv.buf.is_none() || pos >= kv.cap || !self.ops_supported(&g.ops) {
            return None;
        }
        let arena = self.arena.as_ref()?;
        let act = self.act.as_ref()?;
        unsafe {
            let dst = (self.argmax_buf.contents() as *mut u8).add(2048) as *mut u32;
            *dst = tok;
        }
        #[repr(C)]
        struct EmbedP { base_off: u64, blocks: u32, scale: f32 }
        #[repr(C)]
        struct ArgP { n: u32 }
        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        let arg_prm = ArgP { n: g.vocab as u32 };
        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&p_emb);
            enc.set_buffer(0, Some(arena), 0);
            enc.set_buffer(1, Some(&self.argmax_buf), 2048);
            enc.set_buffer(2, Some(act), g.x);
            enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const EmbedP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
                MTLSize { width: emb_nt, height: 1, depth: 1 },
            );
            for op in &g.ops {
                self.encode_op(&enc, op, kv, pos);
            }
            enc.set_compute_pipeline_state(p1);
            enc.set_buffer(0, Some(act), g.logits);
            enc.set_buffer(1, Some(&self.argmax_buf), 0);
            enc.set_buffer(2, Some(&self.argmax_buf), 1024);
            enc.set_bytes(3, std::mem::size_of::<ArgP>() as u64, &arg_prm as *const ArgP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: 256, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.set_compute_pipeline_state(p2);
            enc.set_buffer(0, Some(&self.argmax_buf), 0);
            enc.set_buffer(1, Some(&self.argmax_buf), 1024);
            enc.set_buffer(2, Some(&self.argmax_buf), 2048);
            enc.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let tok_out = unsafe { *((self.argmax_buf.contents() as *const u8).add(2048) as *const u32) };
        Some(tok_out)
    }

    /// Run a single token forward with GPU embedding lookup and return a zero-copy
    /// `&[f32]` logits slice directly from unified memory (for temperature/top-p/min-p sampling).
    pub fn encode_token_gpu_embed_logits(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        tok: u32,
    ) -> Option<&[f32]> {
        self.arena_stage = None;
        let (wemb, hidden, scale) = self.embed_q6k?;
        let (p_emb, emb_blocks, emb_nt) = self.embed_1_spec(wemb, hidden)?;
        if kv.buf.is_none() || pos >= kv.cap || !self.ops_supported(&g.ops) {
            return None;
        }
        let arena = self.arena.as_ref()?;
        let act = self.act.as_ref()?;
        unsafe {
            let dst = (self.argmax_buf.contents() as *mut u8).add(2048) as *mut u32;
            *dst = tok;
        }
        #[repr(C)]
        struct EmbedP { base_off: u64, blocks: u32, scale: f32 }
        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&p_emb);
            enc.set_buffer(0, Some(arena), 0);
            enc.set_buffer(1, Some(&self.argmax_buf), 2048);
            enc.set_buffer(2, Some(act), g.x);
            enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const EmbedP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
                MTLSize { width: emb_nt, height: 1, depth: 1 },
            );
            for op in &g.ops {
                self.encode_op(&enc, op, kv, pos);
            }
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let act_ref = self.act.as_ref()?;
        let ptr = unsafe { (act_ref.contents() as *const u8).add(g.logits as usize) as *const f32 };
        Some(unsafe { std::slice::from_raw_parts(ptr, g.vocab) })
    }

    /// Embed `tok` into `g.x` and run `ops` in one command buffer.
    /// Used by the MoE driver, which splits a token into an attention
    /// segment and a data-dependent expert segment.
    pub fn encode_embed_ops(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        tok: u32,
        ops: &[Op],
    ) -> bool {
        self.arena_stage = None;
        let (wemb, hidden, scale) = match self.embed_q6k {
            Some(v) => v,
            None => return false,
        };
        let (p_emb, emb_blocks, emb_nt) = match self.embed_1_spec(wemb, hidden) {
            Some(v) => v,
            None => return false,
        };
        if kv.buf.is_none() || pos >= kv.cap || !self.ops_supported(ops) {
            return false;
        }
        let arena = match self.arena.as_ref() {
            Some(a) => a,
            None => return false,
        };
        let act = match self.act.as_ref() {
            Some(a) => a,
            None => return false,
        };
        unsafe {
            let dst = (self.argmax_buf.contents() as *mut u8).add(2048) as *mut u32;
            *dst = tok;
        }
        #[repr(C)]
        struct EmbedP {
            base_off: u64,
            blocks: u32,
            scale: f32,
        }
        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&p_emb);
            enc.set_buffer(0, Some(arena), 0);
            enc.set_buffer(1, Some(&self.argmax_buf), 2048);
            enc.set_buffer(2, Some(act), g.x);
            enc.set_bytes(
                3,
                std::mem::size_of::<EmbedP>() as u64,
                &emb_prm as *const EmbedP as *const std::ffi::c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
                MTLSize { width: emb_nt, height: 1, depth: 1 },
            );
            for op in ops {
                self.encode_op(&enc, op, kv, pos);
            }
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        true
    }


    // PHASE17 (timing-only): dense ablation harness for the async greedy
    // decode path. UNDERKEEL_DENSE_DUMP=1 prints a one-shot classified
    // op-graph dump; UNDERKEEL_DENSE_ABLATE=<arm[,arm...]> skips encode_op
    // for ops of the named classes in encode_tokens_greedy_async only.
    // Skips exist to price slices; their outputs are garbage by design and
    // no default behavior changes when the envs are unset.
    fn dense_class_names() -> [&'static str; 16] {
        ["NONE", "Q", "K", "V", "O", "GATE", "UP", "DOWN", "HEAD", "ATTN",
         "PREP", "NORM", "ACT", "OTHER", "QKVF", "QK"]
    }

    fn dense_mv_out(op: &Op) -> Option<usize> {
        match op {
            Op::Matvec { out, .. } => Some(*out),
            Op::MatvecMlx { out, .. } => Some(*out),
            _ => None,
        }
    }

    fn dense_classify(ops: &[Op], logits: Act) -> Vec<u8> {
        // Shape-primary classification, derived from the graph itself:
        // qdim/kvdim from the first Attn op, hidden H from the head's inn,
        // FFN intermediate F from the down-projection's inn. Position is
        // used only for the K/V and gate/up tie-breaks inside a segment.
        // PHASE17 revision: the Qwen3 graph fuses Q+K (out=qdim+kvdim) on
        // half its layers and Q+K+V (out=qdim+2*kvdim) on the other half,
        // and fuses gate+up (out=2F) on all layers — the first positional
        // classifier misread it; shapes are the ground truth (dump-verified).
        const Q: u8 = 1; const K: u8 = 2; const V: u8 = 3; const O: u8 = 4;
        const GATE: u8 = 5; const UP: u8 = 6; const DOWN: u8 = 7;
        const HEAD: u8 = 8; const ATTN: u8 = 9; const PREP: u8 = 10;
        const NORM: u8 = 11; const ACT: u8 = 12; const OTHER: u8 = 13;
        const QKVF: u8 = 14; const QK: u8 = 15;
        let mut cls = vec![0u8; ops.len()];
        let (mut qdim, mut kvdim) = (0usize, 0usize);
        let mut attn_out = u64::MAX;
        for op in ops {
            if let Op::Attn { heads, hd, kvh, out, .. } = op {
                qdim = heads * hd;
                kvdim = kvh * hd;
                attn_out = *out;
                break;
            }
        }
        let mut hidden = 0usize;
        for op in ops {
            match op {
                Op::Matvec { inn, y, .. } if *y == logits => hidden = *inn,
                Op::MatvecMlx { inn, y, .. } if *y == logits => hidden = *inn,
                _ => {}
            }
        }
        // F: inn of a matvec with out == hidden whose inn is neither the
        // attention width (O-proj) nor hidden itself.
        let mut f_dim = 0usize;
        for op in ops {
            let (inn, out, y) = match op {
                Op::Matvec { inn, out, y, .. } => (*inn, *out, *y),
                Op::MatvecMlx { inn, out, y, .. } => (*inn, *out, *y),
                _ => continue,
            };
            if y != logits && out == hidden && inn != qdim && inn != hidden {
                f_dim = inn;
            }
        }
        let mut seg_fused_qkv = false;
        let mut kv_seen = 0usize;
        let mut f_seen = 0usize;
        for (i, op) in ops.iter().enumerate() {
            match op {
                Op::Matvec { inn, out, x, y, .. } | Op::MatvecMlx { inn, out, x, y, .. } => {
                    let (inn, out) = (*inn, *out);
                    cls[i] = if *y == logits {
                        HEAD
                    } else if *x == attn_out {
                        O // consumes the Attn op's out slot — exact at any shape
                    } else if qdim > 0 && out == qdim + 2 * kvdim {
                        seg_fused_qkv = true;
                        QKVF
                    } else if qdim > 0 && out == qdim + kvdim {
                        seg_fused_qkv = true;
                        QK
                    } else if f_dim > 0 && inn == f_dim {
                        DOWN
                    } else if out == qdim {
                        Q
                    } else if out == kvdim {
                        if seg_fused_qkv {
                            V
                        } else {
                            kv_seen += 1;
                            if kv_seen == 1 { K } else { V }
                        }
                    } else if inn == qdim && out == hidden {
                        O
                    } else if f_dim > 0 && out == 2 * f_dim {
                        GATE // fused gate+up (desc shows out=2F)
                    } else if f_dim > 0 && out == f_dim {
                        f_seen += 1;
                        if f_seen == 1 { GATE } else { UP }
                    } else {
                        OTHER
                    };
                }
                Op::KeelDual { .. } => {
                    cls[i] = GATE;
                }
                Op::Attn { .. } | Op::AttnB { .. } => {
                    seg_fused_qkv = false;
                    kv_seen = 0;
                    f_seen = 0;
                    cls[i] = ATTN;
                }
                Op::Prep { .. } | Op::StdPrep { .. } | Op::Rope { .. } => {
                    cls[i] = PREP;
                }
                Op::RmsNorm { .. } | Op::Chain { .. } | Op::Tail { .. }
                | Op::TailNorm { .. } | Op::ResNorm { .. } => {
                    cls[i] = NORM;
                }
                Op::Act { .. } | Op::SiluMul { .. } | Op::SiluMulOai { .. } | Op::GateMul { .. } => {
                    cls[i] = ACT;
                }
                _ => {
                    cls[i] = OTHER;
                }
            }
        }
        cls
    }

    fn dense_arm_mask(arm: &str) -> u32 {
        const Q: u8 = 1; const K: u8 = 2; const V: u8 = 3; const O: u8 = 4;
        const GATE: u8 = 5; const UP: u8 = 6; const DOWN: u8 = 7;
        const HEAD: u8 = 8; const ATTN: u8 = 9; const PREP: u8 = 10;
        const NORM: u8 = 11; const ACT: u8 = 12;
        const QKVF: u8 = 14; const QK: u8 = 15;
        let bit = |c: u8| 1u32 << c;
        match arm {
            "noq" => bit(Q),
            "nok" => bit(K),
            "nov" => bit(V),
            "nokv" => bit(K) | bit(V),
            "noqk" => bit(QK),
            "noqkvf" => bit(QKVF),
            "noqkv" => bit(QKVF) | bit(QK) | bit(V),
            "noattnmatvec" => bit(Q) | bit(K) | bit(V) | bit(O) | bit(QKVF) | bit(QK),
            "noo" => bit(O),
            "nogate" => bit(GATE),
            "noup" => bit(UP),
            "nogu" => bit(GATE) | bit(UP),
            "nodown" => bit(DOWN),
            "noffn" => bit(GATE) | bit(UP) | bit(DOWN) | bit(ACT),
            "noact" => bit(ACT),
            "noattncore" => bit(ATTN),
            "noprep" => bit(PREP),
            "nonorm" => bit(NORM),
            "nolmhead" => bit(HEAD),
            "noattnseg" => bit(Q) | bit(K) | bit(V) | bit(O) | bit(ATTN) | bit(PREP) | bit(QKVF) | bit(QK),
            "noall" => {
                bit(Q) | bit(K) | bit(V) | bit(O) | bit(GATE) | bit(UP)
                    | bit(DOWN) | bit(HEAD) | bit(ATTN) | bit(PREP) | bit(NORM)
                    | bit(ACT) | bit(QKVF) | bit(QK) | (1u32 << 13)
            }
            _ => 0,
        }
    }

    fn dense_op_desc(op: &Op) -> String {
        match op {
            Op::Matvec { w, x, y, inn, out, pro, cap } => {
                let pro = match pro {
                    Prologue::None => "None",
                    Prologue::Rms { .. } => "Rms",
                    Prologue::ActPair { .. } => "ActPair",
                };
                format!("Matvec fmt={:?} rows={} cols={} len={} inn={} out={} x={} y={} pro={} cap={}",
                    w.fmt, w.rows, w.cols, w.len, inn, out, x, y, pro, cap)
            }
            Op::MatvecMlx { w, inn, out, x, y, .. } => {
                format!("MatvecMlx fmt={:?} rows={} cols={} inn={} out={} x={} y={}",
                    w.fmt, w.rows, w.cols, inn, out, x, y)
            }
            Op::RmsNorm { rows, n, w, .. } => {
                format!("RmsNorm rows={} n={} w={}", rows, n, w.is_some())
            }
            Op::Attn { layer, heads, hd, kvh, win, prep, .. } => {
                format!("Attn layer={} heads={} hd={} kvh={} win={} prep={}",
                    layer, heads, hd, kvh, win, prep.is_some())
            }
            Op::Prep { layer, heads, kvh, hd, .. } => {
                format!("Prep layer={} heads={} kvh={} hd={}", layer, heads, kvh, hd)
            }
            Op::StdPrep { .. } => "StdPrep".to_string(),
            Op::ResNorm { .. } => "ResNorm".to_string(),
            Op::Chain { n, .. } => format!("Chain n={}", n),
            Op::Tail { n, .. } => format!("Tail n={}", n),
            Op::TailNorm { n, .. } => format!("TailNorm n={}", n),
            Op::Rope { heads, hd, .. } => format!("Rope heads={} hd={}", heads, hd),
            Op::Act { n, .. } => format!("Act n={}", n),
            Op::Add { n, .. } => format!("Add n={}", n),
            Op::Adds { n, .. } => format!("Adds n={}", n),
            Op::Copy { n, dst_per_pos, .. } => {
                format!("Copy n={} dst_per_pos={}", n, dst_per_pos)
            }
            Op::Softcap { n, cap, .. } => format!("Softcap n={} cap={}", n, cap),
            Op::KeelDual { inn, out, .. } => format!("KeelDual inn={} out={}", inn, out),
            Op::KeelMlp { inn, out, .. } => format!("KeelMlp inn={} out={}", inn, out),
            Op::MatvecMlxB { inn, out, k, .. } => {
                format!("MatvecMlxB inn={} out={} k={}", inn, out, k)
            }
            Op::AttnB { layer, heads, hd, kvh, k, .. } => {
                format!("AttnB layer={} heads={} hd={} kvh={} k={}", layer, heads, hd, kvh, k)
            }
            Op::HeadPrep { layer, heads, kvh, hd, .. } => {
                format!("HeadPrep layer={} heads={} kvh={} hd={}", layer, heads, kvh, hd)
            }
            Op::HeadPrepB { layer, heads, kvh, hd, k, .. } => {
                format!("HeadPrepB layer={} heads={} kvh={} hd={} k={}", layer, heads, kvh, hd, k)
            }
            Op::DeltaStep { .. } => "DeltaStep".to_string(),
            Op::DeltaStepB { .. } => "DeltaStepB".to_string(),
            Op::GateMul { .. } => "GateMul".to_string(),
            Op::SiluMul { .. } => "SiluMul".to_string(),
            Op::SiluMulOai { .. } => "SiluMulOai".to_string(),
            Op::ScaleSigmoid { .. } => "ScaleSigmoid".to_string(),
            Op::Fma { .. } => "Fma".to_string(),
            Op::Zero { .. } => "Zero".to_string(),
            Op::AddBias { .. } => "AddBias".to_string(),
            Op::DeltaStepX { .. } => "DeltaStepX".to_string(),
            Op::HcMixLo { .. } => "HcMixLo".to_string(),
            Op::HcMixMean { .. } => "HcMixMean".to_string(),
            Op::HcCombine { .. } => "HcCombine".to_string(),
            Op::PleGate { .. } => "PleGate".to_string(),
            Op::PleConv { .. } => "PleConv".to_string(),
            Op::NormRope { .. } => "NormRope".to_string(),
            Op::HeadPrepX { .. } => "HeadPrepX".to_string(),
            Op::AttnGather { .. } => "AttnGather".to_string(),
            Op::DeltaStepXB { .. } => "DeltaStepXB".to_string(),
            Op::HeadPrepXB { .. } => "HeadPrepXB".to_string(),
            Op::HcMixLoB { .. } => "HcMixLoB".to_string(),
            Op::HcMixMeanB { .. } => "HcMixMeanB".to_string(),
            Op::HcCombineB { .. } => "HcCombineB".to_string(),
            Op::StreamEmbedXB { .. } => "StreamEmbedXB".to_string(),
            Op::StreamTranspose { .. } => "StreamTranspose".to_string(),
            Op::StreamTransposePm { .. } => "StreamTransposePm".to_string(),
            Op::PleGateB { .. } => "PleGateB".to_string(),
            Op::PleConvB { .. } => "PleConvB".to_string(),
            Op::NormRopeB { .. } => "NormRopeB".to_string(),
            Op::ScaleRows { .. } => "ScaleRows".to_string(),
            Op::GroupedRmsNorm { .. } => "GroupedRmsNorm".to_string(),
            Op::FmaScaled { .. } => "FmaScaled".to_string(),
            Op::RouteTopk { .. } => "RouteTopk".to_string(),
            Op::MoeGrouped { .. } => "MoeGrouped".to_string(),
            Op::RouteMoeGrouped { .. } => "RouteMoeGrouped".to_string(),
            Op::StreamEmbedX { .. } => "StreamEmbedX".to_string(),
        }
    }

    pub fn encode_tokens_greedy_async(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        first_tok: u32,
        count: usize,
    ) -> Option<Vec<u32>> {
        self.arena_stage = None;
        if count == 0 || count > 1024 || start_pos + count > kv.cap {
            return None;
        }
        let p1 = self.pipes.argmax_p1.as_ref()?;
        let p2s = self.pipes.argmax_p2_slot.as_ref()?;
        let (wemb, hidden, scale) = self.embed_q6k?;
        let (p_emb, emb_blocks, emb_nt) = self.embed_1_spec(wemb, hidden)?;
        if kv.buf.is_none() || !self.ops_supported(&g.ops) {
            return None;
        }
        let arena = self.arena.as_ref()?;
        let act = self.act.as_ref()?;

        // Seed cur_id = first_tok (4 bytes)
        unsafe {
            let dst = (self.argmax_buf.contents() as *mut u8).add(2048) as *mut u32;
            *dst = first_tok;
        }

        let chunk: usize = std::env::var("GEMMA_ASYNC_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
            .clamp(1, 64);

        #[repr(C)]
        struct EmbedP { base_off: u64, blocks: u32, scale: f32 }
        #[repr(C)]
        struct ArgP { n: u32 }
        #[repr(C)]
        struct SlotP { slot: u32 }

        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        let arg_prm = ArgP { n: g.vocab as u32 };

        // PHASE17 (timing-only): dense ablation setup. Inert unless the
        // DENSE envs are set: mask 0 keeps the stock op loop byte-identical.
        let dense_env = std::env::var("UNDERKEEL_DENSE_ABLATE").unwrap_or_default();
        let dense_dump = std::env::var("UNDERKEEL_DENSE_DUMP").is_ok();
        let dense_cls: Vec<u8> = if !dense_env.is_empty() || dense_dump {
            Self::dense_classify(&g.ops, g.logits)
        } else {
            Vec::new()
        };
        let mut dense_mask: u32 = 0;
        for arm in dense_env.split(',') {
            dense_mask |= Self::dense_arm_mask(arm.trim());
        }
        if dense_dump {
            static DUMPED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            let _ = DUMPED.get_or_init(|| {
                let names = Self::dense_class_names();
                let mut counts = [0usize; 16];
                for c in &dense_cls {
                    counts[*c as usize] += 1;
                }
                eprintln!("[dense-dump] ops={} x={} logits={} vocab={}",
                    g.ops.len(), g.x, g.logits, g.vocab);
                for (name, n) in names.iter().zip(counts.iter()) {
                    if *n > 0 {
                        eprintln!("[dense-dump] class {} count {}", name, n);
                    }
                }
                for (i, op) in g.ops.iter().enumerate() {
                    eprintln!("[dense-dump] {:4} {:5} {}", i, names[dense_cls[i] as usize],
                        Self::dense_op_desc(op));
                }
            });
        }

        let t_wall0 = std::time::Instant::now();
        let mut last_cmd: Option<CommandBuffer> = None;
        let mut step = 0usize;
        while step < count {
            let end = (step + chunk).min(count);
            let t_enc0 = std::time::Instant::now();
            let cmd = self.queue.new_command_buffer().to_owned();
            {
                let enc = cmd.new_compute_command_encoder();
                for s in step..end {
                    let pos = start_pos + s;
                    // 1. GPU embedding lookup reading cur_id at argmax_buf[2048]
                    enc.set_compute_pipeline_state(&p_emb);
                    enc.set_buffer(0, Some(arena), 0);
                    enc.set_buffer(1, Some(&self.argmax_buf), 2048);
                    enc.set_buffer(2, Some(act), g.x);
                    enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const EmbedP as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
                        MTLSize { width: emb_nt, height: 1, depth: 1 },
                    );
                    // 2. Full transformer forward graph at `pos`
                    for (oi, op) in g.ops.iter().enumerate() {
                        // PHASE17 (timing-only): dense ablation skip arms.
                        if dense_mask != 0 && (dense_mask >> dense_cls[oi]) & 1 == 1 {
                            continue;
                        }
                        self.encode_op(&enc, op, kv, pos);
                    }
                    // 3. 2-stage GPU argmax -> updates cur_id and out_ids[s]
                    enc.set_compute_pipeline_state(p1);
                    enc.set_buffer(0, Some(act), g.logits);
                    enc.set_buffer(1, Some(&self.argmax_buf), 0);
                    enc.set_buffer(2, Some(&self.argmax_buf), 1024);
                    enc.set_bytes(3, std::mem::size_of::<ArgP>() as u64, &arg_prm as *const ArgP as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: 256, height: 1, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                    let slot_prm = SlotP { slot: s as u32 };
                    enc.set_compute_pipeline_state(p2s);
                    enc.set_buffer(0, Some(&self.argmax_buf), 0);
                    enc.set_buffer(1, Some(&self.argmax_buf), 1024);
                    enc.set_buffer(2, Some(&self.argmax_buf), 2048);
                    enc.set_buffer(3, Some(&self.argmax_buf), 4096);
                    enc.set_bytes(4, std::mem::size_of::<SlotP>() as u64, &slot_prm as *const SlotP as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: 1, height: 1, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                }
                enc.end_encoding();
            }
            self.stat_enc += t_enc0.elapsed().as_secs_f64();
            cmd.commit();
            last_cmd = Some(cmd);
            step = end;
        }
        if let Some(cmd) = last_cmd {
            cmd.wait_until_completed();
        }
        self.stat_wall += t_wall0.elapsed().as_secs_f64();
        self.stat_n += count as u64;

        let mut out = Vec::with_capacity(count);
        out.push(first_tok);
        let preds = unsafe {
            std::slice::from_raw_parts((self.argmax_buf.contents() as *const u8).add(4096) as *const u32, count)
        };
        if count > 1 {
            out.extend_from_slice(&preds[..count - 1]);
        }
        Some(out)
    }

    /// Read the final prediction (`preds[count - 1]`) written by the most recent
    /// `encode_tokens_greedy_async(..., count)` call.
    pub fn last_async_pred(&self, count: usize) -> u32 {
        unsafe {
            let base = (self.argmax_buf.contents() as *const u8).add(4096) as *const u32;
            *base.add(count - 1)
        }
    }

    /// Run `draft_n` greedy draft steps in ONE Metal command buffer starting from
    /// `cur_tok` at `start_pos`, with optional 1-token KV catch-up (`catchup_tok`
    /// at `start_pos - 1`, skipping `lm_head` + `argmax`).
    /// Returns `[cur_tok, draft_1, ..., draft_{draft_n}]` (length `draft_n + 1`).
    pub fn encode_draft_k(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        catchup_tok: Option<u32>,
        cur_tok: u32,
        draft_n: usize,
    ) -> Option<Vec<u32>> {
        self.arena_stage = None;
        if draft_n == 0 || draft_n > 8 || start_pos + draft_n > kv.cap {
            return None;
        }
        let p1 = self.pipes.argmax_p1.as_ref()?;
        let p2s = self.pipes.argmax_p2_slot.as_ref()?;
        let (wemb, hidden, scale) = self.embed_q6k?;
        let (p_emb, emb_blocks, emb_nt) = self.embed_1_spec(wemb, hidden)?;
        if kv.buf.is_none() || !self.ops_supported(&g.ops) {
            return None;
        }
        let arena = self.arena.as_ref()?;
        let act = self.act.as_ref()?;
        unsafe {
            let base = (self.argmax_buf.contents() as *mut u8).add(2048) as *mut u32;
            if let Some(ct) = catchup_tok {
                *base = ct;
                *base.add(1) = cur_tok;
            } else {
                *base = cur_tok;
            }
        }
        #[repr(C)]
        struct EmbedP { base_off: u64, blocks: u32, scale: f32 }
        #[repr(C)]
        struct ArgP { n: u32 }
        #[repr(C)]
        struct SlotP { slot: u32 }
        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        let arg_prm = ArgP { n: g.vocab as u32 };

        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            // Optional 1-token KV catch-up at start_pos - 1 (skip lm_head & argmax!)
            if catchup_tok.is_some() {
                let cpos = start_pos - 1;
                enc.set_compute_pipeline_state(&p_emb);
                enc.set_buffer(0, Some(arena), 0);
                enc.set_buffer(1, Some(&self.argmax_buf), 2048);
                enc.set_buffer(2, Some(act), g.x);
                enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
                    MTLSize { width: emb_nt, height: 1, depth: 1 },
                );
                for op in &g.ops {
                    if let Op::Matvec { y, .. } = op {
                        if *y == g.logits {
                            continue;
                        }
                    }
                    self.encode_op(&enc, op, kv, cpos);
                }
            }
            for s in 0..draft_n {
                let pos = start_pos + s;
                let tok_off: u64 = if s == 0 && catchup_tok.is_some() { 2052 } else { 2048 };
                enc.set_compute_pipeline_state(&p_emb);
                enc.set_buffer(0, Some(arena), 0);
                enc.set_buffer(1, Some(&self.argmax_buf), tok_off);
                enc.set_buffer(2, Some(act), g.x);
                enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
                    MTLSize { width: emb_nt, height: 1, depth: 1 },
                );
                for op in &g.ops {
                    self.encode_op(&enc, op, kv, pos);
                }
                enc.set_compute_pipeline_state(p1);
                enc.set_buffer(0, Some(act), g.logits);
                enc.set_buffer(1, Some(&self.argmax_buf), 0);
                enc.set_buffer(2, Some(&self.argmax_buf), 1024);
                enc.set_bytes(3, std::mem::size_of::<ArgP>() as u64, &arg_prm as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize { width: 256, height: 1, depth: 1 },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );
                let slot_prm = SlotP { slot: s as u32 };
                enc.set_compute_pipeline_state(p2s);
                enc.set_buffer(0, Some(&self.argmax_buf), 0);
                enc.set_buffer(1, Some(&self.argmax_buf), 1024);
                enc.set_buffer(2, Some(&self.argmax_buf), 2048);
                enc.set_buffer(3, Some(&self.argmax_buf), 4096);
                enc.set_bytes(4, std::mem::size_of::<SlotP>() as u64, &slot_prm as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize { width: 1, height: 1, depth: 1 },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );
            }
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += (draft_n + catchup_tok.is_some() as usize) as u64;

        let preds = unsafe {
            std::slice::from_raw_parts((self.argmax_buf.contents() as *const u8).add(4096) as *const u32, draft_n)
        };
        let mut out = Vec::with_capacity(draft_n + 1);
        out.push(cur_tok);
        out.extend_from_slice(preds);
        Some(out)
    }

    /// Read the 2nd-best token IDs captured by `argmax_p2_slot` during the most recent `encode_draft_k`.
    pub fn last_draft_top2(&self, draft_n: usize) -> Vec<u32> {
        unsafe {
            std::slice::from_raw_parts(
                (self.argmax_buf.contents() as *const u8).add(4096 + 512 * 4) as *const u32,
                draft_n,
            )
            .to_vec()
        }
    }

    /// Pre-compile batched Keel pipelines for batch sizes `ks` ahead of timed decode.
    pub fn prewarm_batch_pipes(&self, g: &Graph, ks: &[usize]) {
        let fp16_act = std::env::var("GEMMA_BATCH_FP16")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false);
        let max_k = if self.prefill_fp16_mma { 512 } else { 32 };
        for &k in ks {
            if k < 2 || k > max_k { continue; }
            for op in &g.ops {
                if let Op::Matvec { w, inn, out, pro: Prologue::None, cap, .. } = op {
                    match w.fmt {
                        Fmt::Q4_0 if (k >= 9 && self.prefill_fp16_mma && inn % 32 == 0) || (k <= 8 && inn % 256 == 0 && out % 16 == 0) => {
                            let _ = self.keel_q4_b_pipe(*out, *inn, k, fp16_act);
                        }
                        Fmt::Q6_K if inn % 256 == 0 && out % 4 == 0 && (k >= 5 || out % 8 == 0) => {
                            let _ = self.keel_q6k_b_pipe(*out, *inn, *cap, k, fp16_act, self.prefill_fp16_mma);
                        }
                        Fmt::Q4_K if inn % 256 == 0 => {
                            let _ = self.keel_q4k_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                        }
                        Fmt::Q5_K if inn % 256 == 0 => {
                            let _ = self.keel_q5k_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                        }
                        Fmt::Q8_0 if inn % 32 == 0 => {
                            let _ = self.keel_q8_0_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                        }
                        Fmt::F16 if inn % 32 == 0 => {
                            let _ = self.keel_f16_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                        }
                        Fmt::BF16 if inn % 32 == 0 => {
                            let _ = self.keel_bf16_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Batched Metal forward for `k` tokens (`k` in 2..=8) starting at `start_pos`.
    /// Works for Gemma-4 AND standard Transformers (Llama / Qwen2 / Qwen3 / Mistral).
    /// Appends all `k` KV entries causally (`pos = start_pos..start_pos+k-1`).
    /// - `all_logits = false` (batched prefill): runs `lm_head` (`*y == g.logits`) + argmax
    ///   ONLY on the final token `k - 1`, returning `vec![pred_last]`.
    /// - `all_logits = true` (speculative `verify(k)`): runs batched `lm_head` + argmax
    ///   on all `k` positions, returning `vec![pred_0, ..., pred_{k-1}]`.
    pub fn encode_batch_greedy(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        tokens: &[u32],
        all_logits: bool,
    ) -> Option<Vec<u32>> {
        self.encode_batch_greedy_ex(g, kv, start_pos, tokens, all_logits, 0, 0)
    }

    /// Extended batched Metal forward supporting:
    /// - `f32` and `f16` KV cache
    /// - Unlimited context length (`attn_flash_b` / `attn_flash_b_f16`, no 2048 ceiling)
    /// - Optional Tree-Attention speculative verification (`pos_offs` 8x4-bit RoPE depths,
    ///   `tree_mask` 8x8-bit intra-batch causal bitmask).
    pub fn encode_batch_greedy_ex(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        tokens: &[u32],
        all_logits: bool,
        pos_offs: u32,
        tree_mask: u64,
    ) -> Option<Vec<u32>> {
        self.arena_stage = None;
        let k = tokens.len();
        let max_k = if self.prefill_fp16_mma { 512 } else { 32 };
        if k < 2 || k > max_k || (all_logits && k > 8) || kv.buf.is_none() || start_pos + k > kv.cap {
            return None;
        }
        let (wemb, hidden, scale) = self.embed_q6k?;
        let (p_emb, emb_blocks, emb_nt) = self.embed_b_spec(wemb, hidden)?;
        let p_rms = self.pipes.rms_b.as_ref()?;
        let p_prep = self.pipes.prep_b.as_ref()?;
        let p_std_prep = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.std_prep_b.as_ref()?,
            KvFmt::F16 => self.pipes.std_prep_b_f16.as_ref()?,
            KvFmt::Q8_0 => self.pipes.std_prep_b_q8.as_ref()?,
        };
        let p_attn = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.attn_flash_b.as_ref()?,
            KvFmt::F16 => self.pipes.attn_flash_b_f16.as_ref()?,
            KvFmt::Q8_0 => self.pipes.attn_flash_b_q8.as_ref()?,
        };
        let p_attn_qt = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.attn_flash_qt_f32.as_ref(),
            KvFmt::F16 => self.pipes.attn_flash_qt_f16.as_ref(),
            KvFmt::Q8_0 => self.pipes.attn_flash_qt_q8.as_ref(),
        };
        let p_attn_mma_128 = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.attn_fa2_mma_f32_128.as_ref(),
            KvFmt::F16 => self.pipes.attn_fa2_mma_f16_128.as_ref(),
            KvFmt::Q8_0 => self.pipes.attn_fa2_mma_q8_128.as_ref(),
        };
        let p_attn_mma_64 = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.attn_fa2_mma_f32_64.as_ref(),
            KvFmt::F16 => self.pipes.attn_fa2_mma_f16_64.as_ref(),
            KvFmt::Q8_0 => self.pipes.attn_fa2_mma_q8_64.as_ref(),
        };
        let p_f32_to_f16_t = self.pipes.f32_to_f16_t.as_ref();
        let p_chain = self.pipes.chain_b.as_ref()?;
        let p_tn = self.pipes.tail_norm_b.as_ref()?;
        let p_rn = self.pipes.res_norm_b.as_ref()?;
        let p_ab = self.pipes.add_bias_b.as_ref()?;
        let p_act = self.pipes.act_b.as_ref()?;
        let p_silu = self.pipes.silu_mul_b.as_ref()?;
        let p_a1 = self.pipes.argmax_p1_b.as_ref()?;
        let p_a2 = self.pipes.argmax_p2_b.as_ref()?;
        // Pre-validate every op in the graph is batch-supported
        for op in &g.ops {
            match op {
                Op::Prep { .. } => {
                    if kv.kv_fmt != KvFmt::F32 {
                        return None;
                    }
                }
                Op::RmsNorm { rows: 1, .. }
                | Op::StdPrep { .. }
                | Op::Attn { prep: None, .. }
                | Op::Chain { .. }
                | Op::TailNorm { .. }
                | Op::ResNorm { .. }
                | Op::AddBias { .. }
                | Op::Act { .. }
                | Op::SiluMul { .. } => {}
                Op::Matvec { w, inn, out, pro: Prologue::None, .. } => match w.fmt {
                    Fmt::Q4_0 => {
                        if k >= 9 {
                            if !self.prefill_fp16_mma || inn % 32 != 0 {
                                return None;
                            }
                        } else if inn % 256 != 0 || out % 16 != 0 {
                            return None;
                        }
                    }
                    Fmt::Q6_K => {
                        if inn % 256 != 0 || (k <= 4 && out % 8 != 0) || out % 4 != 0 {
                            return None;
                        }
                    }
                    Fmt::Q4_K | Fmt::Q5_K => {
                        if inn % 256 != 0 {
                            return None;
                        }
                    }
                    Fmt::Q8_0 | Fmt::F16 | Fmt::BF16 => {
                        if inn % 32 != 0 {
                            return None;
                        }
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
        // Ensure private x_ht scratch buffer is sized for DIRECT_B FP16-MMA prefill (`k >= 9`).
        let k_pad = (k + 63) & !63;
        if k >= 9 && self.prefill_fp16_mma {
            p_f32_to_f16_t?;
            let max_inn = g.ops.iter().filter_map(|op| match op {
                Op::Matvec { inn, .. } => Some(*inn),
                _ => None,
            }).max().unwrap_or(0);
            let need_xht = (max_inn * k_pad * 2).max(256) as u64;
            let grow = self.x_ht_buf.as_ref().map_or(true, |b| b.length() < need_xht);
            if grow {
                self.x_ht_buf = Some(self.device.new_buffer(need_xht, MTLResourceOptions::StorageModePrivate));
            }
        }
        let x_ht_buf = self.x_ht_buf.as_ref();
        let arena = self.arena.as_ref()?;
        let act = self.act.as_ref()?;
        let kvbuf = kv.buf.as_ref()?;
        // Default to 100% exact FP32 for batched verify(k); GEMMA_BATCH_FP16=1 opts into half4.
        let fp16_act = std::env::var("GEMMA_BATCH_FP16")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false);

        // Write `tokens[0..k]` to batch_buf at byte offset 65536 (up to 512 * 4 = 2048 B)
        unsafe {
            let dst = (self.batch_buf.contents() as *mut u8).add(65536) as *mut u32;
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), dst, k);
        }

        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            // 1. Batched GPU embedding lookup -> g.x [k][hidden]
            #[repr(C)]
            struct EmbedP { base_off: u64, blocks: u32, scale: f32 }
            let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
            enc.set_compute_pipeline_state(&p_emb);
            enc.set_buffer(0, Some(arena), 0);
            enc.set_buffer(1, Some(&self.batch_buf), 65536);
            enc.set_buffer(2, Some(act), g.x);
            enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const _ as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: emb_blocks as u64, height: k as u64, depth: 1 },
                MTLSize { width: emb_nt, height: 1, depth: 1 },
            );

            // 2. Encode batched graph ops (with shared x_ht[cols][k_pad] transpose caching across Q/K/V and Gate/Up!)
            let mut last_qkv_stride: usize = 0;
            let mut cached_xht: Option<(u64, usize)> = None;
            let kp_2d = [k as u32, k_pad as u32];
            for op in &g.ops {
                match op {
                    Op::RmsNorm { x, y, w, rows, n, eps } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct P { n: u32, use_w: u32, eps: f32 }
                        let prm = P { n: *n as u32, use_w: w.is_some() as u32, eps: *eps };
                        enc.set_compute_pipeline_state(p_rms);
                        enc.set_buffer(0, Some(act), *x);
                        enc.set_buffer(1, Some(act), *y);
                        match w {
                            Some(wr) => enc.set_buffer(2, Some(arena), wr.off),
                            None => enc.set_buffer(2, Some(act), 0),
                        }
                        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize { width: *rows as u64, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::Matvec { w, x, y, inn, out, cap, .. } => {
                        let is_lm_head = *y == g.logits;
                        let single_last = is_lm_head && !all_logits;
                        let x_off = if single_last { *x + ((k - 1) * *inn * 4) as u64 } else { *x };
                        let use_2d_mma = !single_last && k >= 9 && self.prefill_fp16_mma;
                        if use_2d_mma && cached_xht != Some((*x, *inn)) {
                            let tr_dims = [k as u32, *inn as u32, k_pad as u32];
                            enc.set_compute_pipeline_state(p_f32_to_f16_t.unwrap());
                            enc.set_buffer(0, Some(act), *x);
                            enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                            enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
                            enc.dispatch_thread_groups(
                                MTLSize { width: (*inn).div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
                                MTLSize { width: 32, height: 8, depth: 1 },
                            );
                            cached_xht = Some((*x, *inn));
                        }
                        match w.fmt {
                            Fmt::Q4_0 => {
                                if single_last {
                                    let kp = self.keel_q4_pipe(*out, *inn);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(1, Some(act), x_off);
                                    enc.set_buffer(2, Some(act), *y);
                                    let (groups, threads) = crate::keel::q4_grid(*out);
                                    enc.dispatch_thread_groups(
                                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                                    );
                                } else {
                                    let kp = self.keel_q4_b_pipe(*out, *inn, k, fp16_act);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(2, Some(act), *y);
                                    if use_2d_mma {
                                        enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                                        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
                                        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                                            MTLSize { width: th as u64, height: 1, depth: 1 },
                                        );
                                    } else {
                                        enc.set_buffer(1, Some(act), *x);
                                        let (groups, threads) = crate::keel::q4_batch_grid(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: groups as u64, height: 1, depth: 1 },
                                            MTLSize { width: threads as u64, height: 1, depth: 1 },
                                        );
                                    }
                                }
                                last_qkv_stride = *out;
                            }
                            Fmt::Q6_K => {
                                if single_last {
                                    let kp = self.keel_q6k_pipe(*out, *inn, *cap);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(1, Some(act), x_off);
                                    enc.set_buffer(2, Some(act), *y);
                                    let (groups, threads) = crate::keel::q6k_grid(*out);
                                    enc.dispatch_thread_groups(
                                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                                    );
                                } else {
                                    let kp = self.keel_q6k_b_pipe(*out, *inn, *cap, k, fp16_act, self.prefill_fp16_mma);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(2, Some(act), *y);
                                    if use_2d_mma {
                                        enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                                        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
                                        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                                            MTLSize { width: th as u64, height: 1, depth: 1 },
                                        );
                                    } else {
                                        enc.set_buffer(1, Some(act), *x);
                                        let (groups, threads) = crate::keel::q6k_batch_grid(*out, k, fp16_act);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: groups as u64, height: 1, depth: 1 },
                                            MTLSize { width: threads as u64, height: 1, depth: 1 },
                                        );
                                    }
                                }
                                last_qkv_stride = *out;
                            }
                            Fmt::Q4_K => {
                                if single_last {
                                    let kp = self.keel_q4k_pipe_geo(*out, *inn);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(1, Some(act), x_off);
                                    enc.set_buffer(2, Some(act), *y);
                                    let (groups, threads) = crate::keel::q4k_geo_grid(*out);
                                    enc.dispatch_thread_groups(
                                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                                    );
                                } else {
                                    let kp = self.keel_q4k_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(2, Some(act), *y);
                                    if use_2d_mma {
                                        enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                                        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
                                        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                                            MTLSize { width: th as u64, height: 1, depth: 1 },
                                        );
                                    } else {
                                        enc.set_buffer(1, Some(act), *x);
                                        let (groups, threads) = crate::keel::q4k_batch_grid(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: groups as u64, height: 1, depth: 1 },
                                            MTLSize { width: threads as u64, height: 1, depth: 1 },
                                        );
                                    }
                                }
                                last_qkv_stride = *out;
                            }
                            Fmt::Q8_0 => {
                                if single_last {
                                    let kp = self.keel_q8_0_pipe(*out, *inn);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(1, Some(act), x_off);
                                    enc.set_buffer(2, Some(act), *y);
                                    let (groups, threads) = crate::keel::q8_0_grid(*out);
                                    enc.dispatch_thread_groups(
                                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                                    );
                                } else {
                                    let kp = self.keel_q8_0_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(2, Some(act), *y);
                                    if use_2d_mma {
                                        enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                                        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
                                        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                                            MTLSize { width: th as u64, height: 1, depth: 1 },
                                        );
                                    } else {
                                        enc.set_buffer(1, Some(act), *x);
                                        let (groups, threads) = crate::keel::q8_0_batch_grid(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: groups as u64, height: 1, depth: 1 },
                                            MTLSize { width: threads as u64, height: 1, depth: 1 },
                                        );
                                    }
                                }
                                last_qkv_stride = *out;
                            }
                            Fmt::Q5_K => {
                                if single_last {
                                    let kp = self.keel_q5k_pipe(*out, *inn);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(1, Some(act), x_off);
                                    enc.set_buffer(2, Some(act), *y);
                                    let (groups, threads) = crate::keel::q5k_grid(*out);
                                    enc.dispatch_thread_groups(
                                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                                    );
                                } else {
                                    let kp = self.keel_q5k_b_pipe(*out, *inn, k, self.prefill_fp16_mma);
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(2, Some(act), *y);
                                    if use_2d_mma {
                                        enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                                        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
                                        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                                            MTLSize { width: th as u64, height: 1, depth: 1 },
                                        );
                                    } else {
                                        enc.set_buffer(1, Some(act), *x);
                                        let (groups, threads) = crate::keel::q5k_batch_grid(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: groups as u64, height: 1, depth: 1 },
                                            MTLSize { width: threads as u64, height: 1, depth: 1 },
                                        );
                                    }
                                }
                                last_qkv_stride = *out;
                            }
                            Fmt::F16 | Fmt::BF16 => {
                                let is_bf16 = w.fmt == Fmt::BF16;
                                if single_last {
                                    let kp = if is_bf16 {
                                        self.keel_bf16_pipe(*out, *inn)
                                    } else {
                                        self.keel_f16_pipe(*out, *inn)
                                    };
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(1, Some(act), x_off);
                                    enc.set_buffer(2, Some(act), *y);
                                    let (groups, threads) = crate::keel::f16_grid(*out);
                                    enc.dispatch_thread_groups(
                                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                                    );
                                } else {
                                    let kp = if is_bf16 {
                                        self.keel_bf16_b_pipe(*out, *inn, k, self.prefill_fp16_mma)
                                    } else {
                                        self.keel_f16_b_pipe(*out, *inn, k, self.prefill_fp16_mma)
                                    };
                                    enc.set_compute_pipeline_state(&kp);
                                    enc.set_buffer(0, Some(arena), w.off);
                                    enc.set_buffer(2, Some(act), *y);
                                    if use_2d_mma {
                                        enc.set_buffer(1, Some(x_ht_buf.unwrap()), 0);
                                        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
                                        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                                            MTLSize { width: th as u64, height: 1, depth: 1 },
                                        );
                                    } else {
                                        enc.set_buffer(1, Some(act), *x);
                                        let (groups, threads) = crate::keel::f16_batch_grid(*out, k);
                                        enc.dispatch_thread_groups(
                                            MTLSize { width: groups as u64, height: 1, depth: 1 },
                                            MTLSize { width: threads as u64, height: 1, depth: 1 },
                                        );
                                    }
                                }
                                last_qkv_stride = *out;
                            }
                            _ => unreachable!(),
                        }
                        if cached_xht.map(|(cx, _)| cx == *y).unwrap_or(false) {
                            cached_xht = None;
                        }
                    }
                    Op::Prep { q, k: bk, v: bv, layer, nq, nk, fr, heads, kvh, hd, swa, eps } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct PrepBP {
                            hd: u32, heads: u32, kvh: u32, qkv_dim: u32,
                            start_pos: u32, swa: u32, eps: f32, qkv_stride: u32,
                        }
                        let qkv_stride = if last_qkv_stride >= *heads * *hd + *kvh * *hd {
                            last_qkv_stride
                        } else {
                            *heads * *hd + if *swa { 2 * *kvh * *hd } else { *kvh * *hd }
                        };
                        let prm = PrepBP {
                            hd: *hd as u32,
                            heads: *heads as u32,
                            kvh: *kvh as u32,
                            qkv_dim: (*kvh * *hd) as u32,
                            start_pos: start_pos as u32,
                            swa: *swa as u32,
                            eps: *eps,
                            qkv_stride: qkv_stride as u32,
                        };
                        enc.set_compute_pipeline_state(p_prep);
                        enc.set_buffer(0, Some(act), *q);
                        enc.set_buffer(1, Some(act), *bk);
                        enc.set_buffer(2, Some(act), *bv);
                        enc.set_buffer(3, Some(kvbuf), kv.k_off[*layer]);
                        enc.set_buffer(4, Some(kvbuf), kv.v_off[*layer]);
                        enc.set_buffer(5, Some(arena), nq.off);
                        enc.set_buffer(6, Some(arena), nk.off);
                        enc.set_buffer(7, Some(arena), fr.off);
                        enc.set_bytes(8, std::mem::size_of::<PrepBP>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize { width: (*heads + *kvh) as u64, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::StdPrep { q, k: bk, v: bv, layer, nq, nk, fr, heads, kvh, hd, rope_dim, rope_neox, eps } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct StdPrepP {
                            hd: u32, heads: u32, kvh: u32, qkv_dim: u32,
                            pos: u32, has_nq: u32, has_nk: u32, rope_neox: u32,
                            eps: f32, q_stride: u32, k_stride: u32, v_stride: u32,
                            pos_offs: u32, rope_hf: u32,
                        }
                        let q_dim = *heads * *hd;
                        let kv_dim = *kvh * *hd;
                        let stacked_qk = *bk == *q + (q_dim * 4) as u64;
                        let stacked_qkv = stacked_qk && *bv == *bk + (kv_dim * 4) as u64;
                        let q_stride = if stacked_qkv {
                            q_dim + 2 * kv_dim
                        } else if stacked_qk {
                            q_dim + kv_dim
                        } else {
                            q_dim
                        };
                        let k_stride = if stacked_qk { q_stride } else { kv_dim };
                        let v_stride = if stacked_qkv { q_stride } else { kv_dim };
                        let prm = StdPrepP {
                            hd: *hd as u32,
                            heads: *heads as u32,
                            kvh: *kvh as u32,
                            qkv_dim: kv_dim as u32,
                            pos: start_pos as u32,
                            has_nq: nq.is_some() as u32,
                            has_nk: nk.is_some() as u32,
                            rope_neox: *rope_neox as u32,
                            eps: *eps,
                            q_stride: q_stride as u32,
                            k_stride: k_stride as u32,
                            v_stride: v_stride as u32,
                            pos_offs,
                            rope_hf: ((*rope_dim).min(*hd) / 2) as u32,
                        };
                        enc.set_compute_pipeline_state(p_std_prep);
                        enc.set_buffer(0, Some(act), *q);
                        enc.set_buffer(1, Some(act), *bk);
                        enc.set_buffer(2, Some(act), *bv);
                        enc.set_buffer(3, Some(kvbuf), kv.k_off[*layer]);
                        enc.set_buffer(4, Some(kvbuf), kv.v_off[*layer]);
                        match nq {
                            Some(wr) => enc.set_buffer(5, Some(arena), wr.off),
                            None => enc.set_buffer(5, Some(act), 0),
                        }
                        match nk {
                            Some(wr) => enc.set_buffer(6, Some(arena), wr.off),
                            None => enc.set_buffer(6, Some(act), 0),
                        }
                        enc.set_buffer(7, Some(arena), fr.off);
                        enc.set_bytes(8, std::mem::size_of::<StdPrepP>() as u64, &prm as *const _ as *const _);
                        let nt = if *hd <= 128 { 128 } else { 256 };
                        enc.dispatch_thread_groups(
                            MTLSize { width: (*heads + *kvh) as u64, height: k as u64, depth: 1 },
                            MTLSize { width: nt as u64, height: 1, depth: 1 },
                        );
                        last_qkv_stride = q_stride;
                    }
                    Op::Attn { q, k: bk, layer, out, heads, hd, kvh, win, scale, .. } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct AttnFlashBP {
                            hd: u32, qkv_dim: u32, group: u32, start_pos: u32,
                            win: u32, scale: f32, q_stride: u32, out_stride: u32,
                            k_batch: u32, tree_mask_lo: u32, tree_mask_hi: u32, _pad: u32,
                        }
                        let interleaved_qkv = *bk == *q + (*heads * *hd * 4) as u64
                            && last_qkv_stride >= *heads * *hd + *kvh * *hd;
                        let q_stride = if interleaved_qkv {
                            last_qkv_stride
                        } else {
                            *heads * *hd
                        };
                        let prm = AttnFlashBP {
                            hd: *hd as u32,
                            qkv_dim: (*kvh * *hd) as u32,
                            group: (*heads / *kvh) as u32,
                            start_pos: start_pos as u32,
                            win: *win as u32,
                            scale: *scale,
                            q_stride: q_stride as u32,
                            out_stride: (*heads * *hd) as u32,
                            k_batch: k as u32,
                            tree_mask_lo: (tree_mask & 0xFFFF_FFFF) as u32,
                            tree_mask_hi: (tree_mask >> 32) as u32,
                            _pad: 0,
                        };
                        let mma_pipe = if tree_mask == 0 && k >= 32 && self.prefill_fp16_mma {
                            match *hd {
                                128 => p_attn_mma_128,
                                64 => p_attn_mma_64,
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let use_qt = mma_pipe.is_none()
                            && tree_mask == 0
                            && k >= 8
                            && (*hd == 64 || *hd == 128)
                            && p_attn_qt.is_some();
                        if let Some(mp) = mma_pipe {
                            enc.set_compute_pipeline_state(mp);
                        } else if use_qt {
                            enc.set_compute_pipeline_state(p_attn_qt.unwrap());
                        } else {
                            enc.set_compute_pipeline_state(p_attn);
                        }
                        enc.set_buffer(0, Some(act), *q);
                        enc.set_buffer(1, Some(kvbuf), kv.k_off[*layer]);
                        enc.set_buffer(2, Some(kvbuf), kv.v_off[*layer]);
                        enc.set_buffer(3, Some(act), *out);
                        enc.set_bytes(4, std::mem::size_of::<AttnFlashBP>() as u64, &prm as *const _ as *const _);
                        let (grid_y, nt) = if mma_pipe.is_some() {
                            (k.div_ceil(32), 128u64)
                        } else if use_qt {
                            (k.div_ceil(8), 256u64)
                        } else {
                            (k, 256u64)
                        };
                        enc.dispatch_thread_groups(
                            MTLSize { width: *heads as u64, height: grid_y as u64, depth: 1 },
                            MTLSize { width: nt, height: 1, depth: 1 },
                        );
                    }
                    Op::Chain { ba, bx, bh, wpa, wff, n, eps } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct P { n: u32, eps: f32 }
                        let prm = P { n: *n as u32, eps: *eps };
                        enc.set_compute_pipeline_state(p_chain);
                        enc.set_buffer(0, Some(act), *ba);
                        enc.set_buffer(1, Some(act), *bx);
                        enc.set_buffer(2, Some(act), *bh);
                        enc.set_buffer(3, Some(arena), wpa.off);
                        enc.set_buffer(4, Some(arena), wff.off);
                        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize { width: 1, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::Act { g: bg, u: bu, o: bo, n } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct ActBP { n: u32, gu_stride: u32 }
                        let gu_stride = if *bu == *bg + (*n * 4) as u64 { 2 * *n } else { *n };
                        let prm = ActBP { n: *n as u32, gu_stride: gu_stride as u32 };
                        enc.set_compute_pipeline_state(p_act);
                        enc.set_buffer(0, Some(act), *bg);
                        enc.set_buffer(1, Some(act), *bu);
                        enc.set_buffer(2, Some(act), *bo);
                        enc.set_bytes(3, std::mem::size_of::<ActBP>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_threads(
                            MTLSize { width: ((*n + 3) / 4) as u64, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::SiluMul { g: bg, u: bu, o: bo, n } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct SiluBP { n: u32, gu_stride: u32 }
                        let gu_stride = if *bu == *bg + (*n * 4) as u64 { 2 * *n } else { *n };
                        let prm = SiluBP { n: *n as u32, gu_stride: gu_stride as u32 };
                        enc.set_compute_pipeline_state(p_silu);
                        enc.set_buffer(0, Some(act), *bg);
                        enc.set_buffer(1, Some(act), *bu);
                        enc.set_buffer(2, Some(act), *bo);
                        enc.set_bytes(3, std::mem::size_of::<SiluBP>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_threads(
                            MTLSize { width: ((*n + 3) / 4) as u64, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::TailNorm { bf, bx, bh, wpf, wnext, n, eps, los } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct P { n: u32, eps: f32, los: f32 }
                        let prm = P { n: *n as u32, eps: *eps, los: *los };
                        enc.set_compute_pipeline_state(p_tn);
                        enc.set_buffer(0, Some(act), *bf);
                        enc.set_buffer(1, Some(act), *bx);
                        enc.set_buffer(2, Some(act), *bh);
                        enc.set_buffer(3, Some(arena), wpf.off);
                        enc.set_buffer(4, Some(arena), wnext.off);
                        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize { width: 1, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::ResNorm { bf, bx, bh, wnext, n, eps } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct P { n: u32, eps: f32 }
                        let prm = P { n: *n as u32, eps: *eps };
                        enc.set_compute_pipeline_state(p_rn);
                        enc.set_buffer(0, Some(act), *bf);
                        enc.set_buffer(1, Some(act), *bx);
                        enc.set_buffer(2, Some(act), *bh);
                        enc.set_buffer(3, Some(arena), wnext.off);
                        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize { width: 1, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    Op::AddBias { v, b, n } => {
                        cached_xht = None;
                        #[repr(C)]
                        struct P { n: u32 }
                        let prm = P { n: *n as u32 };
                        enc.set_compute_pipeline_state(p_ab);
                        enc.set_buffer(0, Some(act), *v);
                        enc.set_buffer(1, Some(arena), b.off);
                        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
                        enc.dispatch_threads(
                            MTLSize { width: *n as u64, height: k as u64, depth: 1 },
                            MTLSize { width: 256, height: 1, depth: 1 },
                        );
                    }
                    _ => unreachable!(),
                }
            }

            // 3. Batched 2-stage GPU Argmax
            let n_arg = if all_logits { k } else { 1 };
            #[repr(C)]
            struct ArgP { n: u32 }
            let arg_prm = ArgP { n: g.vocab as u32 };
            enc.set_compute_pipeline_state(p_a1);
            enc.set_buffer(0, Some(act), g.logits);
            enc.set_buffer(1, Some(&self.batch_buf), 0);
            enc.set_buffer(2, Some(&self.batch_buf), 32768);
            enc.set_bytes(3, std::mem::size_of::<ArgP>() as u64, &arg_prm as *const _ as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: 256, height: n_arg as u64, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.set_compute_pipeline_state(p_a2);
            enc.set_buffer(0, Some(&self.batch_buf), 0);
            enc.set_buffer(1, Some(&self.batch_buf), 32768);
            enc.set_buffer(2, Some(&self.batch_buf), 65536 + 2048);
            enc.dispatch_thread_groups(
                MTLSize { width: 1, height: n_arg as u64, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += k as u64;

        let n_arg = if all_logits { k } else { 1 };
        let preds = unsafe {
            std::slice::from_raw_parts((self.batch_buf.contents() as *const u8).add(65536 + 2048) as *const u32, n_arg)
        };
        Some(preds.to_vec())
    }

    /// Compact selected KV cache positions `[(src_pos, dst_pos), ...]` across all layers
    /// in ONE Metal blit command buffer (used by Tree-Attention speculative verification).
    pub fn copy_kv_slots(&self, kv: &KvState, kv_dim: usize, moves: &[(usize, usize)]) {
        if moves.is_empty() {
            return;
        }
        let kvbuf = match kv.buf.as_ref() {
            Some(b) => b,
            None => return,
        };
        let slot_bytes = kv.kv_fmt.slot_bytes(kv_dim) as u64;
        let cmd = self.queue.new_command_buffer();
        let blit = cmd.new_blit_command_encoder();
        for &(src, dst) in moves {
            if src == dst {
                continue;
            }
            let src_b = src as u64 * slot_bytes;
            let dst_b = dst as u64 * slot_bytes;
            for l in 0..kv.layers {
                blit.copy_from_buffer(kvbuf, kv.k_off[l] + src_b, kvbuf, kv.k_off[l] + dst_b, slot_bytes);
                blit.copy_from_buffer(kvbuf, kv.v_off[l] + src_b, kvbuf, kv.v_off[l] + dst_b, slot_bytes);
            }
        }
        blit.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// RoPE-aware Attention-Sink KV cache shift (StreamingLLM):
    /// keeps `[0 .. n_keep)`, discards `[n_keep .. n_keep + n_discard)`, and shifts
    /// `[n_keep + n_discard .. cur_pos)` left to `[n_keep .. cur_pos - n_discard)`
    /// while rotating every shifted K vector by `-n_discard * fr[i]` on GPU in ONE
    /// Metal command buffer (zero extra VRAM, race-free chunked for any `n_discard >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn shift_kv_rope(
        &self,
        kv: &KvState,
        fr: TensorRef,
        kvh: usize,
        hd: usize,
        rope_dim: usize,
        rope_neox: bool,
        n_keep: usize,
        n_discard: usize,
        cur_pos: usize,
    ) -> bool {
        if n_discard == 0 || n_keep + n_discard > cur_pos {
            return false;
        }
        let n_move = cur_pos - (n_keep + n_discard);
        if n_move == 0 {
            return true;
        }
        let kvbuf = match kv.buf.as_ref() {
            Some(b) => b,
            None => return false,
        };
        let arena = match self.arena.as_ref() {
            Some(a) => a,
            None => return false,
        };
        let pipe = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.kv_shift_rope_f32.as_ref(),
            KvFmt::F16 => self.pipes.kv_shift_rope_f16.as_ref(),
            KvFmt::Q8_0 => self.pipes.kv_shift_rope_q8.as_ref(),
        };
        let pipe = match pipe {
            Some(p) => p,
            None => return false,
        };
        #[repr(C)]
        struct KvShiftP {
            kvh: u32,
            hd: u32,
            src_base: u32,
            dst_base: u32,
            delta: u32,
            rope_neox: u32,
            rope_hf: u32,
        }
        let nt: u64 = if hd <= 128 { 128 } else { 256 };
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        // Chunk by `n_discard` so src and dst ranges never overlap inside a dispatch.
        let mut moved = 0usize;
        while moved < n_move {
            let chunk = (n_move - moved).min(n_discard);
            let prm = KvShiftP {
                kvh: kvh as u32,
                hd: hd as u32,
                src_base: (n_keep + n_discard + moved) as u32,
                dst_base: (n_keep + moved) as u32,
                delta: n_discard as u32,
                rope_neox: rope_neox as u32,
                rope_hf: (rope_dim.min(hd) / 2) as u32,
            };
            for l in 0..kv.layers {
                enc.set_buffer(0, Some(kvbuf), kv.k_off[l]);
                enc.set_buffer(1, Some(kvbuf), kv.v_off[l]);
                enc.set_buffer(2, Some(arena), fr.off);
                enc.set_bytes(3, std::mem::size_of::<KvShiftP>() as u64, &prm as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize { width: kvh as u64, height: chunk as u64, depth: 1 },
                    MTLSize { width: nt, height: 1, depth: 1 },
                );
            }
            moved += chunk;
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        true
    }

    /// PHASE27: encode one SEGMENT of ops into a fresh command buffer
    /// WITHOUT committing it. Returns None — encoding nothing — when
    /// the segment is unsupported. The caller owns commit/wait policy:
    /// encode_segment (commit+wait, the standing behavior) and
    /// encode_segment_async (commit, no wait) are both built on this.
    fn build_segment_buffer(&mut self, ops: &[Op], kv: &KvState, pos: usize) -> Option<CommandBuffer> {
        use metal::foreign_types::ForeignTypeRef as _;
        self.arena_stage = None;
        if kv.buf.is_none() || !self.ops_supported(ops) {
            return None;
        }
        let cmd = self.queue.new_command_buffer().to_owned();
        self.encode_ops_into(&cmd, ops, kv, pos);
        Some(cmd)
    }

    /// PHASE27: the encode half of build_segment_buffer, against a
    /// caller-provided command buffer (used by the chained submit).
    fn encode_ops_into(&mut self, cmd: &CommandBufferRef, ops: &[Op], kv: &KvState, pos: usize) {
        let t_enc0 = std::time::Instant::now();
        if self.concurrent_on {
            // Concurrent dispatch (diagnostic sequence): encode the
            // segment grouped by dependency level (op_levels), with
            // an explicit buffer barrier between levels. Ops in one
            // level have no resource conflicts and may overlap on
            // the GPU; the barriers are the only ordering (core
            // buffers are untracked by default). Reordering by level
            // is safe: any pair whose order matters conflicts, hence
            // sits in different levels with the dependent op higher.
            let levels = op_levels(ops, pos);
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            let mut order: Vec<usize> = (0..ops.len()).collect();
            order.sort_by_key(|&i| levels[i]);
            let mut cur: i64 = -1;
            for &i in &order {
                if cur >= 0 && levels[i] as i64 != cur {
                    let mut res: Vec<&ResourceRef> = Vec::with_capacity(4);
                    if let Some(b) = self.act.as_ref() {
                        res.push(&**b);
                    }
                    if let Some(b) = kv.buf.as_ref() {
                        res.push(&**b);
                    }
                    if let Some(b) = self.stage_buf.as_ref() {
                        res.push(&**b);
                    }
                    if let Some(b) = self.state_buf.as_ref() {
                        res.push(&**b);
                    }
                    if !res.is_empty() {
                        enc.memory_barrier_with_resources(&res);
                    }
                }
                cur = levels[i] as i64;
                self.encode_op(&enc, &ops[i], kv, pos);
            }
            enc.end_encoding();
        } else {
            let enc = cmd.new_compute_command_encoder();
            for op in ops {
                self.encode_op(&enc, op, kv, pos);
            }
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
    }

    /// Encode and run one SEGMENT of ops as its own command buffer
    /// (commit + wait). Whole-token graphs use this once per token;
    /// the Qwen3.5-122B driver uses it per layer phase because its
    /// expert staging is data-dependent on router logits that only
    /// exist after the dense segment completes (scheduler delta,
    /// logged in the experiment log 2026-11-29). Returns false —
    /// encoding nothing — when the segment is unsupported.
    pub fn encode_segment(&mut self, ops: &[Op], kv: &KvState, pos: usize) -> bool {
        let Some(cmd) = self.build_segment_buffer(ops, kv, pos) else {
            return false;
        };
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        true
    }

    /// PHASE27: encode a segment and commit it WITHOUT waiting.
    /// Returns the owned command buffer so the caller can wait on
    /// it later. NOTE: with hazard-untracked core buffers this
    /// provides NO ordering against other in-flight buffers — a
    /// later buffer's GPU work may start before this one finishes.
    /// Callers that need ordering must use the chained variants
    /// (encode_segment_chained / submit_encoder_chained). Returns
    /// None — encoding nothing — when the segment is unsupported.
    pub fn encode_segment_async(&mut self, ops: &[Op], kv: &KvState, pos: usize) -> Option<CommandBuffer> {
        let cmd = self.build_segment_buffer(ops, kv, pos)?;
        cmd.commit();
        self.stat_n += 1;
        Some(cmd)
    }

    /// PHASE27: begin a chained command buffer — it waits on the
    /// chain event's last signaled value, so its GPU work cannot
    /// start until the previous chained buffer's GPU work has
    /// finished. Measured necessity (Phase 27 bisect): with
    /// hazard-untracked core buffers, an unchained later buffer
    /// starts on the GPU while the previous one is still running
    /// (23/23 layers overlapped), corrupting every buffer handoff.
    /// Pair with chain_cmd_commit.
    fn chain_cmd_begin(&mut self) -> CommandBuffer {
        use metal::foreign_types::ForeignTypeRef as _;
        if self.chain_event.is_none() {
            self.chain_event = Some(self.device.new_shared_event());
        }
        let cmd = self.queue.new_command_buffer().to_owned();
        if self.chain_val > 0 {
            let ev = self.chain_event.as_ref().unwrap();
            cmd.encode_wait_for_event(ev, self.chain_val);
        }
        cmd
    }

    /// PHASE27: signal the chain event at the end of a chained
    /// buffer, commit it, and return it for later CPU waits.
    fn chain_cmd_commit(&mut self, cmd: CommandBuffer) -> CommandBuffer {
        let val = self.chain_val + 1;
        {
            let ev = self.chain_event.as_ref().expect("chain event");
            cmd.encode_signal_event(ev, val);
        }
        cmd.commit();
        self.chain_val = val;
        self.stat_n += 1;
        cmd
    }

    /// PHASE29 (harness-only): micro-price of the command-buffer
    /// handoff components on this runtime, decomposed. Variants
    /// (k buffers each, reps+1 runs, first discarded as warmup;
    /// medians reported in µs per unit):
    ///   E  — chained empty buffers (event wait + signal, no
    ///        encoder): the chain's fixed per-buffer floor.
    ///   EE — chained buffers with ONE empty compute encoder:
    ///        E + encoder lifecycle inside a chained buffer.
    ///   U  — unchained empty buffers committed back to back:
    ///        E − U isolates the event wait/signal share.
    ///   S  — k empty encoders inside ONE buffer: per-encoder
    ///        cost with no buffer boundary at all.
    /// GPU-timestamp handoff gaps (start[i+1] − end[i]) are
    /// reported for E/EE/U. No model work is encoded; these are
    /// floors the real path's per-handoff price is read against.
    pub fn chain_probe(&mut self, k: usize, reps: usize) {
        use metal::foreign_types::ForeignTypeRef as _;
        fn med(v: &mut Vec<f64>) -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if v.is_empty() { -1.0 } else { v[v.len() / 2] }
        }
        let wall_us = |t0: std::time::Instant| t0.elapsed().as_secs_f64() / k as f64 * 1e6;
        // E: chained, no encoder.
        let (mut es, mut egaps) = (Vec::new(), Vec::new());
        for r in 0..=reps {
            let t0 = std::time::Instant::now();
            let mut bufs: Vec<CommandBuffer> = Vec::with_capacity(k);
            for _ in 0..k {
                let cmd = self.chain_cmd_begin();
                bufs.push(self.chain_cmd_commit(cmd));
            }
            bufs.last().unwrap().wait_until_completed();
            if r == 0 { continue; }
            es.push(wall_us(t0));
            let times: Vec<(f64, f64)> = bufs.iter().map(|b| Self::cmd_gpu_times(b)).collect();
            let mut gaps: Vec<f64> = times
                .windows(2)
                .filter(|w| w[0].1 > 0.0 && w[1].0 > 0.0)
                .map(|w| (w[1].0 - w[0].1) * 1e6)
                .collect();
            egaps.push(med(&mut gaps));
        }
        // EE: chained, one empty encoder per buffer.
        let (mut ees, mut eegaps) = (Vec::new(), Vec::new());
        for r in 0..=reps {
            let t0 = std::time::Instant::now();
            let mut bufs: Vec<CommandBuffer> = Vec::with_capacity(k);
            for _ in 0..k {
                let cmd = self.chain_cmd_begin();
                {
                    let enc = cmd.new_compute_command_encoder();
                    enc.end_encoding();
                }
                bufs.push(self.chain_cmd_commit(cmd));
            }
            bufs.last().unwrap().wait_until_completed();
            if r == 0 { continue; }
            ees.push(wall_us(t0));
            let times: Vec<(f64, f64)> = bufs.iter().map(|b| Self::cmd_gpu_times(b)).collect();
            let mut gaps: Vec<f64> = times
                .windows(2)
                .filter(|w| w[0].1 > 0.0 && w[1].0 > 0.0)
                .map(|w| (w[1].0 - w[0].1) * 1e6)
                .collect();
            eegaps.push(med(&mut gaps));
        }
        // U: unchained, no encoder.
        let (mut us, mut ugaps) = (Vec::new(), Vec::new());
        for r in 0..=reps {
            let t0 = std::time::Instant::now();
            let mut bufs: Vec<CommandBuffer> = Vec::with_capacity(k);
            for _ in 0..k {
                let cmd = self.queue.new_command_buffer().to_owned();
                cmd.commit();
                bufs.push(cmd);
            }
            bufs.last().unwrap().wait_until_completed();
            if r == 0 { continue; }
            us.push(wall_us(t0));
            let times: Vec<(f64, f64)> = bufs.iter().map(|b| Self::cmd_gpu_times(b)).collect();
            let mut gaps: Vec<f64> = times
                .windows(2)
                .filter(|w| w[0].1 > 0.0 && w[1].0 > 0.0)
                .map(|w| (w[1].0 - w[0].1) * 1e6)
                .collect();
            ugaps.push(med(&mut gaps));
        }
        // S: one buffer, k empty encoders.
        let mut ss = Vec::new();
        for r in 0..=reps {
            let t0 = std::time::Instant::now();
            let cmd = self.queue.new_command_buffer().to_owned();
            for _ in 0..k {
                let enc = cmd.new_compute_command_encoder();
                enc.end_encoding();
            }
            cmd.commit();
            cmd.wait_until_completed();
            if r == 0 { continue; }
            ss.push(wall_us(t0));
        }
        println!(
            "CHAINPROBE k={k} reps={reps} (median µs per unit): E chained-empty={:.2} (gpu-gap {:.2}) | EE chained+enc={:.2} (gpu-gap {:.2}) | U unchained-empty={:.2} (gpu-gap {:.2}) | S per-encoder-in-one-buffer={:.2}",
            med(&mut es),
            med(&mut egaps),
            med(&mut ees),
            med(&mut eegaps),
            med(&mut us),
            med(&mut ugaps),
            med(&mut ss),
        );
    }

    /// PHASE27: encode_segment on the shared-event chain — commit
    /// without waiting, GPU-ordered against the previous chained
    /// buffer by the event. Returns None — encoding nothing and
    /// leaving the chain untouched — when the segment is
    /// unsupported (the caller's sync fallback is then responsible
    /// for draining ordering itself, which its wait does).
    pub fn encode_segment_chained(&mut self, ops: &[Op], kv: &KvState, pos: usize) -> Option<CommandBuffer> {
        self.arena_stage = None;
        if kv.buf.is_none() || !self.ops_supported(ops) {
            return None;
        }
        let cmd = self.chain_cmd_begin();
        self.encode_ops_into(&cmd, ops, kv, pos);
        Some(self.chain_cmd_commit(cmd))
    }

    /// PHASE27: wait for a previously committed async buffer and
    /// apply the standing error policy (a failed MoE command buffer
    /// is fatal, same message as submit_encoder).
    pub fn wait_cmd(&self, cmd: &CommandBufferRef) {
        cmd.wait_until_completed();
        if cmd.status() == MTLCommandBufferStatus::Error {
            panic!("MoE command buffer failed");
        }
    }

    /// PHASE27: non-blocking error check for an async buffer whose
    /// completion is already implied by a later buffer's wait.
    pub fn cmd_errored(cmd: &CommandBufferRef) -> bool {
        cmd.status() == MTLCommandBufferStatus::Error
    }


    // ROUND7 (copy-only): two-stage GPU argmax over the act-arena logits,
    // mirroring encode_token_argmax's dispatches; result lands in
    // argmax_buf+2048. Returns false when the pipes are unavailable.
    pub(crate) fn encode_argmax_logits(&self, enc: &ComputeCommandEncoderRef, logits: Act, vocab: usize) -> bool {
        let (Some(p1), Some(p2)) = (self.pipes.argmax_p1.as_ref(), self.pipes.argmax_p2.as_ref()) else {
            return false;
        };
        let act = match self.act.as_ref() {
            Some(a) => a,
            None => return false,
        };
        #[repr(C)]
        struct P {
            n: u32,
        }
        let prm = P { n: vocab as u32 };
        enc.set_compute_pipeline_state(p1);
        enc.set_buffer(0, Some(act), logits);
        enc.set_buffer(1, Some(&self.argmax_buf), 0);
        enc.set_buffer(2, Some(&self.argmax_buf), 1024);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 256, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        enc.set_compute_pipeline_state(p2);
        enc.set_buffer(0, Some(&self.argmax_buf), 0);
        enc.set_buffer(1, Some(&self.argmax_buf), 1024);
        enc.set_buffer(2, Some(&self.argmax_buf), 2048);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    pub(crate) fn argmax_result(&self) -> u32 {
        let ptr = unsafe { (self.argmax_buf.contents() as *const u8).add(2048) as *const u32 };
        unsafe { *ptr }
    }

    pub fn submit_encoder<F>(&mut self, f: F) -> bool
    where
        F: FnOnce(&Runtime, &ComputeCommandEncoderRef),
    {
        self.arena_stage = None;
        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            f(self, &enc);
            enc.end_encoding();
        }
        let enc_s = t_enc0.elapsed().as_secs_f64();
        self.stat_enc += enc_s;
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        if cmd.status() == MTLCommandBufferStatus::Error {
            panic!("MoE command buffer failed");
        }
        let wall_s = t0.elapsed().as_secs_f64();
        self.stat_wall += wall_s;
        // ROUND16 (harness-only): BARE-floor probe -- per-submit
        // (enc, wall, gpu_span) samples under UNDERKEEL_BARE_PROBE.
        static PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PROBE.get_or_init(|| std::env::var("UNDERKEEL_BARE_PROBE").is_ok()) {
            let (gs, ge): (f64, f64) = unsafe {
                #[allow(unused_imports)]
                use metal::foreign_types::{ForeignType as _, ForeignTypeRef as _};
                use metal::objc::{msg_send, sel, sel_impl};
                let p = cmd.as_ptr() as *mut metal::objc::runtime::Object;
                let ok: bool = msg_send![p, respondsToSelector: sel!(GPUStartTime)];
                if ok {
                    (msg_send![p, GPUStartTime], msg_send![p, GPUEndTime])
                } else {
                    (0.0, -1.0)
                }
            };
            let span = if ge > gs { ge - gs } else { -1.0 };
            crate::gguf_llm::probe_push(enc_s, wall_s, span);
        }
        self.stat_n += 1;
        true
    }

    /// PHASE27: submit_encoder without the wait — encode via the
    /// closure, commit, and return the owned command buffer so the
    /// caller can overlap further CPU encode with this buffer's GPU
    /// execution and wait later (see wait_cmd). Error status is the
    /// caller's responsibility at its wait point.
    pub fn submit_encoder_async<F>(&mut self, f: F) -> Option<CommandBuffer>
    where
        F: FnOnce(&Runtime, &ComputeCommandEncoderRef),
    {
        self.arena_stage = None;
        let t_enc0 = std::time::Instant::now();
        let cmd = self.queue.new_command_buffer().to_owned();
        {
            let enc = cmd.new_compute_command_encoder();
            f(self, &enc);
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        cmd.commit();
        self.stat_n += 1;
        Some(cmd)
    }

    /// PHASE27: submit_encoder on the shared-event chain — encode
    /// via the closure into a chained buffer (waits on the previous
    /// chained buffer's signal, signals its own at the end), commit
    /// without a CPU wait, and return the buffer.
    pub fn submit_encoder_chained<F>(&mut self, f: F) -> Option<CommandBuffer>
    where
        F: FnOnce(&Runtime, &ComputeCommandEncoderRef),
    {
        self.arena_stage = None;
        let t_enc0 = std::time::Instant::now();
        let cmd = self.chain_cmd_begin();
        {
            let enc = cmd.new_compute_command_encoder();
            f(self, &enc);
            enc.end_encoding();
        }
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        Some(self.chain_cmd_commit(cmd))
    }

    /// PHASE29: encode a segment's ops into a CALLER-PROVIDED
    /// command buffer (one serial encoder), for merged submits.
    /// Returns false — encoding nothing — when the segment is
    /// unsupported, so callers pre-check every segment before
    /// opening a merged buffer. Does not touch the chain.
    pub fn encode_segment_into(&mut self, cmd: &CommandBufferRef, ops: &[Op], kv: &KvState, pos: usize) -> bool {
        if kv.buf.is_none() || !self.ops_supported(ops) {
            return false;
        }
        self.encode_ops_into(cmd, ops, kv, pos);
        true
    }

    /// PHASE29 (v2): encode a segment's ops onto a CALLER-OWNED
    /// serial encoder (shared with whatever the caller encodes
    /// next on the same encoder). The merged submit shapes put
    /// the attention segment and the experts body on ONE encoder
    /// because cross-encoder order inside a buffer is NOT a
    /// serialization mechanism for hazard-untracked resources
    /// (measured: two-encoder merge corrupts output while
    /// running faster — the encoders overlapped). Returns false
    /// — encoding nothing — when the segment is unsupported or
    /// the concurrent-encoder diagnostic is active (whose
    /// level/barrier structure this flat loop does not
    /// reproduce); callers pre-check with merged_segment_ok.
    pub fn encode_segment_on(&self, enc: &ComputeCommandEncoderRef, ops: &[Op], kv: &KvState, pos: usize) -> bool {
        if self.concurrent_on || kv.buf.is_none() || !self.ops_supported(ops) {
            return false;
        }
        for op in ops {
            self.encode_op(enc, op, kv, pos);
        }
        true
    }

    /// PHASE29: admission predicate for the merged submit
    /// shapes — every segment must be flat-encodable on a shared
    /// serial encoder (see encode_segment_on).
    pub fn merged_segment_ok(&self, ops: &[Op], kv: &KvState) -> bool {
        !self.concurrent_on && kv.buf.is_some() && self.ops_supported(ops)
    }

    /// PHASE29: ONE chained command buffer whose contents the
    /// closure builds — any mix of encode_segment_into calls and
    /// caller-created encoders, in order. Ordering against the
    /// previous chained buffer is the shared-event chain, exactly
    /// as submit_encoder_chained; ordering WITHIN the buffer is
    /// the serial-encoder model every sync path relies on. The
    /// caller must only encode pre-checked segments
    /// (encode_segment_into reports false for unsupported ones):
    /// a partial encode followed by a fallback would execute the
    /// encoded prefix twice.
    pub fn submit_chained_multi<F>(&mut self, f: F) -> Option<CommandBuffer>
    where
        F: FnOnce(&mut Runtime, &CommandBufferRef),
    {
        self.arena_stage = None;
        let t_enc0 = std::time::Instant::now();
        let cmd = self.chain_cmd_begin();
        f(self, &cmd);
        self.stat_enc += t_enc0.elapsed().as_secs_f64();
        Some(self.chain_cmd_commit(cmd))
    }

    /// PHASE27 (harness-only): absolute GPU (start, end) timestamps
    /// of a completed command buffer. (0, -1) when unavailable.
    pub fn cmd_gpu_times(cmd: &CommandBufferRef) -> (f64, f64) {
        unsafe {
            #[allow(unused_imports)]
            use metal::foreign_types::{ForeignType as _, ForeignTypeRef as _};
            use metal::objc::{msg_send, sel, sel_impl};
            let p = cmd.as_ptr() as *mut metal::objc::runtime::Object;
            let ok: bool = msg_send![p, respondsToSelector: sel!(GPUStartTime)];
            if ok {
                let gs: f64 = msg_send![p, GPUStartTime];
                let ge: f64 = msg_send![p, GPUEndTime];
                (gs, ge)
            } else {
                (0.0, -1.0)
            }
        }
    }

    /// PHASE27 (harness-only): GPU execution span (seconds) of a
    /// completed command buffer, via the same GPUStartTime/GPUEndTime
    /// properties the BARE probe reads. -1.0 when unavailable.
    pub fn cmd_gpu_span(cmd: &CommandBufferRef) -> f64 {
        unsafe {
            #[allow(unused_imports)]
            use metal::foreign_types::{ForeignType as _, ForeignTypeRef as _};
            use metal::objc::{msg_send, sel, sel_impl};
            let p = cmd.as_ptr() as *mut metal::objc::runtime::Object;
            let ok: bool = msg_send![p, respondsToSelector: sel!(GPUStartTime)];
            if ok {
                let gs: f64 = msg_send![p, GPUStartTime];
                let ge: f64 = msg_send![p, GPUEndTime];
                if ge > gs { ge - gs } else { -1.0 }
            } else {
                -1.0
            }
        }
    }


    /// ROUND9 (copy-only): batched embedding lookup for a whole chunk:
    /// ids staged once into batch_buf@65536 (the monolith's slot), one
    /// dispatch writes x[t] = embed[ids[t]] for all t. Unlike
    /// encode_embed (shared single-token CPU slot), safe to encode once
    /// per submit for many tokens.
    pub(crate) fn encode_embed_b(&self, enc: &ComputeCommandEncoderRef, ids: &[u32], x: Act) -> bool {
        let (wemb, hidden, scale) = match self.embed_q6k {
            Some(v) => v,
            None => return false,
        };
        let (p_emb, emb_blocks, emb_nt) = match self.embed_b_spec(wemb, hidden) {
            Some(v) => v,
            None => return false,
        };
        if ids.is_empty() || ids.len() > 512 {
            return false;
        }
        unsafe {
            let dst = (self.batch_buf.contents() as *mut u8).add(65536) as *mut u32;
            std::ptr::copy_nonoverlapping(ids.as_ptr(), dst, ids.len());
        }
        #[repr(C)]
        struct EmbedP {
            base_off: u64,
            blocks: u32,
            scale: f32,
        }
        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&p_emb);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_buffer(1, Some(&self.batch_buf), 65536);
        enc.set_buffer(2, Some(act), x);
        enc.set_bytes(3, std::mem::size_of::<EmbedP>() as u64, &emb_prm as *const EmbedP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: emb_blocks as u64, height: ids.len() as u64, depth: 1 },
            MTLSize { width: emb_nt, height: 1, depth: 1 },
        );
        true
    }

    pub(crate) fn encode_embed(&self, enc: &ComputeCommandEncoderRef, x: Act, tok: u32) -> bool {
        let (wemb, hidden, scale) = match self.embed_q6k {
            Some(v) => v,
            None => return false,
        };
        let (p_emb, emb_blocks, emb_nt) = match self.embed_1_spec(wemb, hidden) {
            Some(v) => v,
            None => return false,
        };
        let arena = match self.arena.as_ref() {
            Some(a) => a,
            None => return false,
        };
        let act = match self.act.as_ref() {
            Some(a) => a,
            None => return false,
        };
        unsafe {
            let dst = (self.argmax_buf.contents() as *mut u8).add(2048) as *mut u32;
            *dst = tok;
        }
        #[repr(C)]
        struct EmbedP {
            base_off: u64,
            blocks: u32,
            scale: f32,
        }
        let emb_prm = EmbedP { base_off: wemb.off, blocks: emb_blocks, scale };
        enc.set_compute_pipeline_state(&p_emb);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_buffer(1, Some(&self.argmax_buf), 2048);
        enc.set_buffer(2, Some(act), x);
        enc.set_bytes(
            3,
            std::mem::size_of::<EmbedP>() as u64,
            &emb_prm as *const EmbedP as *const std::ffi::c_void,
        );
        enc.dispatch_thread_groups(
            MTLSize { width: emb_blocks as u64, height: 1, depth: 1 },
            MTLSize { width: emb_nt, height: 1, depth: 1 },
        );
        true
    }

    fn q4k_indexed_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_id_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 144;
        let groups = crate::keel::q4k_indexed_grid(rows).0 as u64;
        let src = indexed_expert_msl(
            crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::idx_nsg(), 4),
            stride,
            rows as u64,
            x_stride,
            groups,
        );
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").unwrap_or_else(|e| {
            panic!("indexed Q4_K pipeline: {e}\n{src}")
        });
        self.keel_q4k_id_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    fn q6k_indexed_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        // ROUND11 (copy-only): UNDERKEEL_Q6K_FMA routes through the
        // raw-mask dual-FMA generator (same transform contract).
        if crate::keel::q6k_fma_enabled() {
            if let Some(p) = self.keel_q6k_id_fma_pipes.borrow().get(&(rows, cols, x_stride)) {
                return p.clone();
            }
            let stride = (rows as u64) * ((cols as u64) / 256) * 210;
            let groups = crate::keel::q6k_grid(rows).0 as u64;
            let src = indexed_expert_msl(
                crate::keel::q6k_matvec_program().msl_q6k_fma(rows, cols, 0.0),
                stride,
                rows as u64,
                x_stride,
                groups,
            );
            let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
                panic!("indexed Q6_K fma pipeline: {e}\n{src}")
            });
            self.keel_q6k_id_fma_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
            return p;
        }
        // ROUND8 (copy-only): UNDERKEEL_Q6K_RPT4 routes through the
        // 4-rows-per-simdgroup geometry (indexed path only).
        if crate::keel::q6k_rpt4_enabled() && rows % 8 == 0 {
            if let Some(p) = self.keel_q6k_id_rpt_pipes.borrow().get(&(rows, cols, x_stride)) {
                return p.clone();
            }
            let stride = (rows as u64) * ((cols as u64) / 256) * 210;
            let nsg: u64 = if rows % 16 == 0 { 4 } else { 2 };
            let groups = (rows as u64) / (nsg * 4);
            let src = indexed_expert_msl(
                crate::keel::q6k_matvec_program().msl_q6k_rpt(rows, cols),
                stride,
                rows as u64,
                x_stride,
                groups,
            );
            let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
                panic!("indexed Q6_K rpt pipeline: {e}\n{src}")
            });
            self.keel_q6k_id_rpt_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
            return p;
        }
        // ROUND8 (copy-only): UNDERKEEL_Q6K_VEC routes through the
        // vectorized-load generator (same transform contract).
        if crate::keel::q6k_vec_enabled() {
            if let Some(p) = self.keel_q6k_id_vec_pipes.borrow().get(&(rows, cols, x_stride)) {
                return p.clone();
            }
            let stride = (rows as u64) * ((cols as u64) / 256) * 210;
            let groups = crate::keel::q6k_grid(rows).0 as u64;
            let src = indexed_expert_msl(
                crate::keel::q6k_matvec_program().msl_q6k_vec(rows, cols, 0.0),
                stride,
                rows as u64,
                x_stride,
                groups,
            );
            let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
                panic!("indexed Q6_K vec pipeline: {e}\n{src}")
            });
            self.keel_q6k_id_vec_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
            return p;
        }
        if let Some(p) = self.keel_q6k_id_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 210;
        let groups = crate::keel::q6k_grid(rows).0 as u64;
        let src = indexed_expert_msl(
            crate::keel::q6k_matvec_program().msl_q6k(rows, cols, 0.0),
            stride,
            rows as u64,
            x_stride,
            groups,
        );
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
            panic!("indexed Q6_K pipeline: {e}\n{src}")
        });
        self.keel_q6k_id_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    // ROUND14 (copy-only): TPACK pipe for the load-time Q6_K repack.
    // Deliberately a SEPARATE getter, reachable only from the two
    // expert-down encode call sites via encode_q6k_indexed(.., tpk):
    // the transposed layout is a property of the down-stack tensors,
    // not of Q6_K in general — the generic indexed path (Submit A
    // segment matvecs: K/V projections are Q6_K too) must never see it.
    fn q6k_indexed_pipe_tpk(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q6k_id_tpk_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 210;
        let groups = crate::keel::q6k_grid(rows).0 as u64;
        let src = indexed_expert_msl(
            crate::keel::q6k_matvec_program().msl_q6k_tpk(rows, cols, 0.0),
            stride,
            rows as u64,
            x_stride,
            groups,
        );
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
            panic!("indexed Q6_K tpk pipeline: {e}\n{src}")
        });
        self.keel_q6k_id_tpk_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    // ROUND13 (copy-only): slot-interleaved gather pipe for the
    // indexed Q6_K expert path (UNDERKEEL_Q6K_GSW).
    fn q6k_indexed_pipe_gsw(&self, rows: usize, cols: usize, x_stride: u64, k: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q6k_id_gsw_pipes.borrow().get(&(rows, cols, x_stride, k)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 210;
        let src = indexed_expert_msl_gsw(
            crate::keel::q6k_matvec_program().msl_q6k(rows, cols, 0.0),
            stride,
            rows as u64,
            x_stride,
            k as u64,
        );
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
            panic!("indexed Q6_K gsw pipeline: {e}\n{src}")
        });
        self.keel_q6k_id_gsw_pipes.borrow_mut().insert((rows, cols, x_stride, k), p.clone());
        p
    }

    // ROUND13 (copy-only): load-ahead gather pipe for the indexed
    // Q6_K expert path (UNDERKEEL_Q6K_GPF).
    fn q6k_indexed_pipe_gpf(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q6k_id_gpf_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 210;
        let groups = crate::keel::q6k_grid(rows).0 as u64;
        let src = indexed_expert_msl(
            crate::keel::q6k_matvec_program().msl_q6k_gpf(rows, cols, 0.0),
            stride,
            rows as u64,
            x_stride,
            groups,
        );
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").unwrap_or_else(|e| {
            panic!("indexed Q6_K gpf pipeline: {e}\n{src}")
        });
        self.keel_q6k_id_gpf_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    // ROUND6 (copy-only): down+combine pipes (Q4_K and Q6_K variants).
    fn q4k_comb_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_comb_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 144;
        let groups = crate::keel::q4k_indexed_grid(rows).0 as u64;
        let src = combine_indexed_expert_msl(
            crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::idx_nsg(), 4),
            stride, rows as u64, cols as u64, groups, false,
        );
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k combine pipeline");
        self.keel_q4k_comb_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn q6k_comb_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q6k_comb_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 210;
        let groups = crate::keel::q6k_grid(rows).0 as u64;
        let src = combine_indexed_expert_msl(
            crate::keel::q6k_matvec_program().msl_q6k(rows, cols, 0.0),
            stride, rows as u64, x_stride, groups, true,
        );
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k").expect("q6k combine pipeline");
        self.keel_q6k_comb_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    /// ROUND6 (copy-only): down-projection for all k experts with the
    /// scale-weighted sum folded in: out[r] = sum_s scales[s] *
    /// (down[expert_s] . x_s)[r]. Replaces the indexed down dispatch
    /// plus the separate FMA pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_down_combine(
        &self,
        enc: &ComputeCommandEncoderRef,
        down_off: u64,
        q6k: bool,
        ids: Act,
        scales: Act,
        x: Act,
        out: Act,
        rows: usize,
        cols: usize,
        k: usize,
    ) {
        let (p, groups, threads) = if q6k {
            let p = self.q6k_comb_pipe(rows, cols, cols as u64);
            let (g, t) = crate::keel::q6k_grid(rows);
            (p, g as u64, t as u64)
        } else {
            let p = self.q4k_comb_pipe(rows, cols);
            let (g, t) = crate::keel::q4k_indexed_grid(rows);
            (p, g as u64, t as u64)
        };
        enc.set_compute_pipeline_state(&p);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_buffer(0, Some(arena), down_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), out);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(act), scales);
        let kk = k as u32;
        enc.set_bytes(5, 4, &kk as *const u32 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: groups, height: 1, depth: 1 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
    }

    // ROUND6 (copy-only): fused gate+up+SiLU indexed-expert pipe.
    fn q4k_dual_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_dual_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let stride = (rows * (cols / 256) * 144) as u64;
        let src = dual_indexed_expert_msl_n(src, stride, rows as u64, 0, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k dual indexed pipeline");
        self.keel_q4k_dual_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    /// ROUND6 (copy-only): one dispatch computing silu(gate·x) * (up·x)
    /// for all k selected experts: y[slot*rows + r]. rows%16==0 and
    /// cols%256==0 are the caller's responsibility (fallback path exists).
    #[allow(clippy::too_many_arguments)]
    /// ROUND12 (copy-only): pipeline for the fused mixed-format QKV
    /// kernel (`KernelProgram::msl_qkv_fused`).
    fn keel_qkv_pipe(&self, qk_rows: usize, v_rows: usize, cols: usize) -> ComputePipelineState {
        let key = (qk_rows, v_rows, cols);
        if let Some(p) = self.keel_qkv_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_qkv_fused(qk_rows, v_rows, cols);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_qkvf").expect("keel qkv fused pipeline");
        self.keel_qkv_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    /// ROUND12 (copy-only): ONE dispatch for the Q4_K Q|K projection
    /// plus the Q6_K V projection from the same x (decode QKV fusion).
    /// Outputs land in exactly the slots the two stock dispatches
    /// write. Returns false (caller falls back to the stock ops) when
    /// the shapes are outside the fused kernel's geometry.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enc_matvec_qkv_fused(
        &self,
        enc: &ComputeCommandEncoderRef,
        wqk: &TensorRef,
        wv: &TensorRef,
        x: Act,
        yqk: Act,
        yv: Act,
        inn: usize,
        qk_rows: usize,
        v_rows: usize,
    ) -> bool {
        if qk_rows == 0 || v_rows == 0 || v_rows % 8 != 0 || inn % 256 != 0 {
            return false;
        }
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let kpipe = self.keel_qkv_pipe(qk_rows, v_rows, inn);
        enc.set_compute_pipeline_state(&kpipe);
        enc.set_buffer(0, Some(arena), wqk.off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), yqk);
        enc.set_buffer(3, Some(arena), wv.off);
        enc.set_buffer(4, Some(act), yv);
        let (groups, threads) = crate::keel::qkv_fused_grid(qk_rows, v_rows);
        enc.dispatch_thread_groups(
            MTLSize { width: groups as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
        true
    }

    pub(crate) fn encode_q4k_dual_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_off: u64,
        up_off: u64,
        ids: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
    ) {
        let p = self.q4k_dual_pipe(rows, cols);
        enc.set_compute_pipeline_state(&p);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_buffer(0, Some(arena), gate_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(arena), up_off);
        let (groups, threads) = crate::keel::q4k_dual_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    // ROUND13 (copy-only): sel-dual pipe (dual gate+up kernel with the
    // redundant in-kernel topk selection; see dual_sel_indexed_expert_msl).
    // PHASE33: wide (2-slot) dual-sel pipe, env UNDERKEEL_DUAL_WIDE=2.
    fn q4k_dual_sel_wide_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_dual_sel_wide_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let stride = (rows * (cols / 256) * 144) as u64;
        let src = dual_sel_indexed_expert_msl_n(src, stride, rows as u64, 0, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let groups = crate::keel::q4k_dual_grid(rows).0 as u64;
        let src = dual_sel_wide_msl(src, groups, rows as u64);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k dual-sel wide pipeline");
        self.keel_q4k_dual_sel_wide_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    fn q4k_dual_sel_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_dual_sel_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let stride = (rows * (cols / 256) * 144) as u64;
        let src = dual_sel_indexed_expert_msl_n(src, stride, rows as u64, 0, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        if std::env::var("UNDERKEEL_DUMP_MSL").is_ok() {
            eprintln!("===DUALSEL MSL BEGIN===\n{src}\n===DUALSEL MSL END===");
        }
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k dual-sel indexed pipeline");
        self.keel_q4k_dual_sel_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    /// ROUND13 (copy-only): dual gate+up+SiLU dispatch that derives the
    /// expert selection itself from the router logits (buffer 5) and
    /// writes ids/scales (buffers 6/7) for the stock downstream readers.
    /// Caller must have encoded dot2 (and NOT topk3) for this layer and
    /// must gate on the topk3 conditions (k <= 8, n_expert <= 128).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_dual_sel_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_off: u64,
        up_off: u64,
        ids: Act,
        scales: Act,
        logits: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        n_expert: usize,
        norm: bool,
        scale: f32,
    ) {
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: cols as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let wide = crate::keel::dual_wide() == 2 && k % 2 == 0;
        let kpipe = if wide {
            self.q4k_dual_sel_wide_pipe(rows, cols)
        } else {
            self.q4k_dual_sel_pipe(rows, cols)
        };
        enc.set_compute_pipeline_state(&kpipe);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_buffer(0, Some(arena), gate_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(arena), up_off);
        enc.set_buffer(5, Some(act), logits);
        enc.set_buffer(6, Some(act), ids);
        enc.set_buffer(7, Some(act), scales);
        enc.set_bytes(8, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        let (groups, threads) = if wide {
            crate::keel::q4k_dual_wide_grid(rows, k)
        } else {
            let (g, t) = crate::keel::q4k_dual_grid(rows);
            (g * k, t)
        };
        enc.dispatch_thread_groups(
            MTLSize { width: groups as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    // SPEC-VERIFY M2: strided-x variant of the decode dual pipe (SAME
    // geometry as q4k_dual_pipe — dual_nsg_for/dual_nr_for — so each
    // slot's accumulation matches decode's dual bit for bit; only the
    // per-slot x row changes: x = x_base + slot * x_stride, the grouped
    // verify layout over gathered rows).
    fn q4k_dual_v_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_dual_v_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let stride = (rows * (cols / 256) * 144) as u64;
        let src = dual_indexed_expert_msl_n(src, stride, rows as u64, x_stride, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k dual-v indexed pipeline");
        self.keel_q4k_dual_v_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    /// SPEC-VERIFY M2: dual gate+up+SiLU over `slots` gathered rows in
    /// ONE dispatch (slot = global grouped row; ids at buffer 3 are the
    /// batched pbids; x rows at x_stride in the gathered buffer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_dual_v(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_off: u64,
        up_off: u64,
        ids: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        slots: usize,
        x_stride: u64,
    ) {
        let p = self.q4k_dual_v_pipe(rows, cols, x_stride);
        enc.set_compute_pipeline_state(&p);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_buffer(0, Some(arena), gate_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(arena), up_off);
        let (groups, threads) = crate::keel::q4k_dual_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * slots) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    // SPEC-VERIFY M2: grouped sel-dual pipe (decode dual geometry +
    // strided x + in-kernel per-token selection from batched logits).
    fn q4k_dual_sel_v_pipe(&self, rows: usize, cols: usize, x_stride: u64, topk: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_dual_sel_v_pipes.borrow().get(&(rows, cols, x_stride, topk)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows));
        let stride = (rows * (cols / 256) * 144) as u64;
        let src = dual_sel_grouped_msl_n(src, stride, rows as u64, x_stride, crate::keel::dual_nsg_for(rows), crate::keel::dual_nr_for(rows), topk);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k dual-sel-v indexed pipeline");
        self.keel_q4k_dual_sel_v_pipes.borrow_mut().insert((rows, cols, x_stride, topk), p.clone());
        p
    }

    /// SPEC-VERIFY M2: grouped dual gate+up+SiLU that derives each
    /// token's topk selection itself from the batched router logits
    /// (buffer 5, prouter rows) and writes ids/scales (buffers 6/7 =
    /// pbids/pbscales) for the downstream readers. Caller must have
    /// encoded dot2b (and NOT topk3b) for this layer and must gate on
    /// the topk3 conditions (topk <= 8, n_expert <= 128).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_dual_sel_v(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_off: u64,
        up_off: u64,
        ids: Act,
        scales: Act,
        logits: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        slots: usize,
        x_stride: u64,
        n_expert: usize,
        topk: usize,
        norm: bool,
        scale: f32,
    ) {
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: cols as u32,
            k: topk as u32,
            norm: u32::from(norm),
            scale,
        };
        let kpipe = self.q4k_dual_sel_v_pipe(rows, cols, x_stride, topk);
        enc.set_compute_pipeline_state(&kpipe);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_buffer(0, Some(arena), gate_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(arena), up_off);
        enc.set_buffer(5, Some(act), logits);
        enc.set_buffer(6, Some(act), ids);
        enc.set_buffer(7, Some(act), scales);
        enc.set_bytes(8, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        let (groups, threads) = crate::keel::q4k_dual_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * slots) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    /// ROUND13 (copy-only): ONLY the dot2 half of encode_moe_route
    /// (router logits, no selection dispatch). Pairs with
    /// encode_q4k_dual_sel_indexed. Returns false when the route2
    /// (dot2/topk3) path is not the active one, so the caller falls
    /// back to the full stock route.
    pub(crate) fn encode_moe_route_dot2(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_off: u64,
        x: Act,
        logits_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
    ) -> bool {
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        static ROUTE2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let route2 = *ROUTE2.get_or_init(|| std::env::var("UNDERKEEL_ROUTE2").map(|v| v != "0").unwrap_or(true));
        if !route2 {
            return false;
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let dotw = Self::route_dotw();
        let dot2 = if dotw == 256 { self.moe_dot2_pipeline() } else { self.moe_dot2_pipeline_w(dotw) };
        enc.set_compute_pipeline_state(&dot2);
        enc.set_buffer(0, Some(arena), router_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), logits_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: n_expert as u64, height: 1, depth: 1 },
            MTLSize { width: dotw as u64, height: 1, depth: 1 },
        );
        true
    }

    /// PHASE28: ONLY the topk3 half of encode_moe_route (selection
    /// from precomputed logits). Pairs with encode_moe_route_dot2
    /// so a caller can interpose work (the gpt-oss router-bias add)
    /// between the dot and the selection. Returns false when the
    /// route2 path is not active or the shape escapes topk3's
    /// envelope, so the caller falls back to the stock route.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_route_topk3_only(
        &self,
        enc: &ComputeCommandEncoderRef,
        logits_off: Act,
        ids_off: Act,
        scales_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
    ) -> bool {
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        static ROUTE2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let route2 = *ROUTE2.get_or_init(|| std::env::var("UNDERKEEL_ROUTE2").map(|v| v != "0").unwrap_or(true));
        if !route2 || k == 0 || k > 8 || n_expert == 0 || n_expert > 128 {
            return false;
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let act = self.act.as_ref().expect("act arena");
        let topk3 = self.moe_topk3_pipeline();
        enc.set_compute_pipeline_state(&topk3);
        enc.set_buffer(0, Some(act), logits_off);
        enc.set_buffer(1, Some(act), ids_off);
        enc.set_buffer(2, Some(act), scales_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        true
    }

    // ROUND9c (copy-only): strided-x variant of the fused dual
    // gate+up+SiLU indexed kernel for grouped prefill rows: slot =
    // grouped row, x = x_base + slot * x_stride (each row's own
    // gathered activation), y = silu(gate.x) * (up.x) at slot * rows.
    fn q4k_dual_b_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_dual_b_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_rpt(rows, cols, crate::keel::idx_nsg(), 4);
        let stride = (rows * (cols / 256) * 144) as u64;
        let src = dual_indexed_expert_msl(src, stride, rows as u64, x_stride);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").expect("q4k dual-b indexed pipeline");
        self.keel_q4k_dual_b_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_dual_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate_off: u64,
        up_off: u64,
        ids: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        x_stride: u64,
    ) {
        let p = self.q4k_dual_b_pipe(rows, cols, x_stride);
        enc.set_compute_pipeline_state(&p);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_buffer(0, Some(arena), gate_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(arena), up_off);
        let (groups, threads) = crate::keel::q4k_indexed_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    // PHASE33: repartitioned indexed Q4_K pipe (nb==3 only),
    // env UNDERKEEL_Q4K_IDX3=1.
    fn q4k_idx3_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_idx3_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let groups = crate::keel::q4k_indexed_grid(rows).0;
        let src = crate::keel::msl_q4k_idx3(rows, cols, crate::keel::idx_nsg(), groups, x_stride);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k").unwrap_or_else(|e| {
            panic!("idx3 Q4_K pipeline: {e}\n{src}")
        });
        self.keel_q4k_idx3_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    pub(crate) fn encode_q4k_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        base_off: u64,
        ids_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        x_stride: u64,
    ) {
        let kpipe = if crate::keel::q4k_idx3_enabled() && cols == 768 {
            self.q4k_idx3_pipe(rows, cols, x_stride)
        } else {
            self.q4k_indexed_pipe(rows, cols, x_stride)
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&kpipe);
        enc.set_buffer(0, Some(arena), base_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids_off);
        let (groups, threads) = crate::keel::q4k_indexed_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }




    // ROUND10 (copy-only): grouped-tile Q4_K expert pipe + encoder.
    fn q4k_grouped_pipe(&self, rows: usize, cols: usize) -> ComputePipelineState {
        if let Some(p) = self.keel_q4k_grp_pipes.borrow().get(&(rows, cols)) {
            return p.clone();
        }
        let src = q4k_grouped_msl(rows, cols);
        let p = pipe(&self.device, &src, "keel_q4k_grouped").unwrap_or_else(|e| {
            panic!("grouped Q4_K pipeline: {e}\n{src}")
        });
        self.keel_q4k_grp_pipes.borrow_mut().insert((rows, cols), p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_grouped(
        &self,
        enc: &ComputeCommandEncoderRef,
        base_off: u64,
        groups_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        ngroups: usize,
    ) {
        let kpipe = self.q4k_grouped_pipe(rows, cols);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&kpipe);
        enc.set_buffer(0, Some(arena), base_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), groups_off);
        enc.dispatch_thread_groups(
            MTLSize { width: (ngroups * (rows / 32)) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    // ROUND9b (copy-only): indexed variants of the Q5_K / Q8_0 keel
    // matvecs (same indexed_expert_msl transform contract as Q4_K/Q6_K).
    // Used by grouped/batched MoE prefill: slot = grouped row (or prompt
    // token with an all-zero eid buffer for plain segment projections).
    fn q5k_indexed_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q5k_id_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 256) * 176;
        let groups = crate::keel::q5k_grid(rows).0 as u64;
        let src = indexed_expert_msl(
            crate::keel::q5k_matvec_program().msl_q5k(rows, cols),
            stride,
            rows as u64,
            x_stride,
            groups,
        );
        let p = pipe(&self.device, &src, "keel_q5k_matvec_q5k").unwrap_or_else(|e| {
            panic!("indexed Q5_K pipeline: {e}\n{src}")
        });
        self.keel_q5k_id_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q5k_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        base_off: u64,
        ids_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        x_stride: u64,
    ) {
        let kpipe = self.q5k_indexed_pipe(rows, cols, x_stride);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&kpipe);
        enc.set_buffer(0, Some(arena), base_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids_off);
        let (groups, threads) = crate::keel::q5k_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    fn q8_0_indexed_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        if let Some(p) = self.keel_q8_0_id_pipes.borrow().get(&(rows, cols, x_stride)) {
            return p.clone();
        }
        let stride = (rows as u64) * ((cols as u64) / 32) * 34;
        let groups = crate::keel::q8_0_grid(rows).0 as u64;
        let src = indexed_expert_msl(
            crate::keel::q8_0_matvec_program().msl_q8_0(rows, cols),
            stride,
            rows as u64,
            x_stride,
            groups,
        );
        let p = pipe(&self.device, &src, "keel_q8_0_matvec_q8_0").unwrap_or_else(|e| {
            panic!("indexed Q8_0 pipeline: {e}\n{src}")
        });
        self.keel_q8_0_id_pipes.borrow_mut().insert((rows, cols, x_stride), p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q8_0_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        base_off: u64,
        ids_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        x_stride: u64,
    ) {
        let kpipe = self.q8_0_indexed_pipe(rows, cols, x_stride);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&kpipe);
        enc.set_buffer(0, Some(arena), base_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids_off);
        let (groups, threads) = crate::keel::q8_0_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }
    // PHASE26: grouped MXFP4 MoE kernels (gpt-oss Milestone B lever 1).
    // One dispatch covers all k selected experts of a layer: threadgroup
    // tg_lin maps to (slot = tg_lin / groups, tg = tg_lin % groups) and
    // the slot's expert row-block base is eid[slot] * rows * row_bytes
    // into the stacked expert tensor. The per-row accumulation mirrors
    // keel's msl_mxfp4 EXACTLY (same block stride-8 lane split, same
    // simd_sum tree), so per-row results are bit-identical to the plain
    // per-expert matvecs; geometry (nsg, nr) does not change per-row
    // math. gateup fuses the gate/up bias adds and the clamped
    // SwigluOAI activation (the exact silu_mul_oai_g formula); down
    // fuses the down bias add. Bias adds happen at the same point as
    // the generic path's separate AddBias ops (on the rounded matvec
    // output, before activation / combine).
    fn mxfp4_grp_pipe(&self, rows: usize, cols: usize, nsg: usize, nr: usize, kind: u8) -> ComputePipelineState {
        let key = (rows, cols, nsg, nr, kind);
        if let Some(p) = self.keel_mxfp4_grp_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = mxfp4_grp_src(rows, cols, nsg, nr, kind);
        let name = if kind == 0 { "keel_mxfp4_gateup" } else { "keel_mxfp4_down" };
        let p = pipe(&self.device, &src, name).expect("mxfp4 grouped pipeline");
        self.keel_mxfp4_grp_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mxfp4_gateup(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate: &TensorRef,
        up: &TensorRef,
        gate_bias: Option<&TensorRef>,
        up_bias: Option<&TensorRef>,
        ids: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
    ) -> bool {
        let (nsg, nr) = mxfp4_grp_geo();
        if rows % (nsg * nr) != 0 || cols % 32 != 0 || k == 0 || k > 8 {
            return false;
        }
        #[repr(C)]
        struct GrpP { groups: u32, b0: u32, b1: u32 }
        let groups = rows / (nsg * nr);
        let prm = GrpP {
            groups: groups as u32,
            b0: gate_bias.is_some() as u32,
            b1: up_bias.is_some() as u32,
        };
        let pipe = self.mxfp4_grp_pipe(rows, cols, nsg, nr, 0);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(arena), gate.off);
        enc.set_buffer(1, Some(arena), up.off);
        enc.set_buffer(2, Some(act), x);
        enc.set_buffer(3, Some(act), y);
        enc.set_buffer(4, Some(act), ids);
        enc.set_buffer(5, Some(arena), gate_bias.map(|b| b.off).unwrap_or(0));
        enc.set_buffer(6, Some(arena), up_bias.map(|b| b.off).unwrap_or(0));
        enc.set_bytes(7, std::mem::size_of::<GrpP>() as u64, &prm as *const GrpP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: (nsg * 32) as u64, height: 1, depth: 1 },
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mxfp4_down(
        &self,
        enc: &ComputeCommandEncoderRef,
        down: &TensorRef,
        down_bias: Option<&TensorRef>,
        ids: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
    ) -> bool {
        let (nsg, nr) = mxfp4_grp_geo();
        if rows % (nsg * nr) != 0 || cols % 32 != 0 || k == 0 || k > 8 {
            return false;
        }
        #[repr(C)]
        struct GrpP { groups: u32, b0: u32, b1: u32 }
        let groups = rows / (nsg * nr);
        let prm = GrpP { groups: groups as u32, b0: down_bias.is_some() as u32, b1: 0 };
        let pipe = self.mxfp4_grp_pipe(rows, cols, nsg, nr, 1);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(arena), down.off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(arena), down_bias.map(|b| b.off).unwrap_or(0));
        enc.set_bytes(5, std::mem::size_of::<GrpP>() as u64, &prm as *const GrpP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: (nsg * 32) as u64, height: 1, depth: 1 },
        );
        true
    }

    // ROUND7 (copy-only): indexed-expert variant of the gemma Q6_K v5
    // matvec (ggml geometry, float4 x loads), env UNDERKEEL_Q6V5_IDX=1.
    // Same slot semantics as indexed_expert_msl: slot = tg_lin / groups,
    // w = w_base + eid[slot]*stride, x = x_base + slot*x_stride,
    // y = y_base + slot*out_rows. Params at buffer(4); eid at buffer(3).
    fn q6k_v5_indexed_pipe(&self) -> ComputePipelineState {
        if let Some(p) = self.q6k_v5_idx_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct IdxP { ulong stride; uint blocks; uint out_rows; uint x_stride; uint groups; };
kernel void keel_q6k_v5_indexed(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_base [[buffer(1)]],
    device float* y_base [[buffer(2)]],
    device const uint* eid [[buffer(3)]],
    constant IdxP& prm [[buffer(4)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint slot = tg_lin / prm.groups;
    uint tg = tg_lin - slot * prm.groups;
    device const uchar* w = w_base + ulong(eid[slot]) * prm.stride;
    device const float* x = x_base + ulong(slot) * prm.x_stride;
    device float* y = y_base + ulong(slot) * prm.out_rows;
    const uint first_row = (tg * 2u + sg) * 2u;
    const ulong row_bytes = ulong(prm.blocks) * 210ul;
    device const uchar* rows = w + ulong(first_row) * row_bytes;
    const uint tid = lane / 2u;
    const uint ix  = lane % 2u;
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (uint i = ix; i < prm.blocks; i += 2u) {
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
        device const uchar* blk = rows + ulong(i) * 210ul;
        #pragma unroll
        for (uint row = 0u; row < 2u; row++) {
            device const uchar* rb = blk + ulong(row) * row_bytes;
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32u;
            device const uchar* qh = rb + 128u + q_off_h;
            device const char* sc = (device const char*)(rb + 192u + is);
            float d = float(*(device const half*)(rb + 208u));
            float4 sums = float4(0.0f);
            #pragma unroll
            for (uint l = 0u; l < 4u; l++) {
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
            if (row == 0u) { sumf0 += tot; } else { sumf1 += tot; }
        }
    }
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    if (lane == 0u) {
        if (first_row < prm.out_rows) y[first_row] = t0;
        if (first_row + 1u < prm.out_rows) y[first_row + 1u] = t1;
    }
}
"#;
        let p = pipe(&self.device, src, "keel_q6k_v5_indexed").expect("q6k v5 indexed pipeline");
        *self.q6k_v5_idx_pipe.borrow_mut() = Some(p.clone());
        p
    }

    pub(crate) fn encode_q6k_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        base_off: u64,
        ids_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        x_stride: u64,
        tpk: bool,
    ) {
        // ROUND14 (copy-only): tpk=true ONLY from the expert-down call
        // sites when the loader repacked the down stacks
        // (UNDERKEEL_Q6K_REPACK). Stock grid, TPACK pipe, no variants.
        if tpk {
            let kpipe = self.q6k_indexed_pipe_tpk(rows, cols, x_stride);
            let arena = self.arena.as_ref().expect("weight arena");
            let act = self.act.as_ref().expect("act arena");
            enc.set_compute_pipeline_state(&kpipe);
            enc.set_buffer(0, Some(arena), base_off);
            enc.set_buffer(1, Some(act), x);
            enc.set_buffer(2, Some(act), y);
            enc.set_buffer(3, Some(act), ids_off);
            let (groups, threads) = crate::keel::q6k_grid(rows);
            enc.dispatch_thread_groups(
                MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
                MTLSize { width: threads as u64, height: 1, depth: 1 },
            );
            return;
        }
        // ROUND7 (copy-only): UNDERKEEL_Q6V5_IDX=1 routes Q6_K expert
        // downs through the v5-geometry indexed kernel.
        static Q6V5IDX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *Q6V5IDX.get_or_init(|| std::env::var("UNDERKEEL_Q6V5_IDX").is_ok_and(|v| v != "0")) {
            #[repr(C)]
            struct IdxP {
                stride: u64,
                blocks: u32,
                out_rows: u32,
                x_stride: u32,
                groups: u32,
            }
            let prm = IdxP {
                stride: (rows as u64) * ((cols as u64) / 256) * 210,
                blocks: (cols / 256) as u32,
                out_rows: rows as u32,
                x_stride: x_stride as u32,
                groups: (rows / 4) as u32,
            };
            let arena = self.arena.as_ref().expect("weight arena");
            let act = self.act.as_ref().expect("act arena");
            enc.set_compute_pipeline_state(&self.q6k_v5_indexed_pipe());
            enc.set_buffer(0, Some(arena), base_off);
            enc.set_buffer(1, Some(act), x);
            enc.set_buffer(2, Some(act), y);
            enc.set_buffer(3, Some(act), ids_off);
            enc.set_bytes(4, std::mem::size_of::<IdxP>() as u64, &prm as *const IdxP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: ((rows / 4) * k) as u64, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 },
            );
            return;
        }
        let kpipe = if crate::keel::q6k_gpf_enabled() {
            self.q6k_indexed_pipe_gpf(rows, cols, x_stride)
        } else if crate::keel::q6k_gsw_enabled() {
            self.q6k_indexed_pipe_gsw(rows, cols, x_stride, k)
        } else {
            self.q6k_indexed_pipe(rows, cols, x_stride)
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&kpipe);
        enc.set_buffer(0, Some(arena), base_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids_off);
        let (groups, threads) = if crate::keel::q6k_rpt4_enabled() && rows % 8 == 0 {
            let nsg: usize = if rows % 16 == 0 { 4 } else { 2 };
            (rows / (nsg * 4), nsg * 32)
        } else {
            crate::keel::q6k_grid(rows)
        };
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    fn moe_route_pipeline(&self) -> (ComputePipelineState, ComputePipelineState) {
        if let Some(p) = self.moe_route_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_dot(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]])
{
    uint eid = tg * 32u + sg;
    if (eid >= p.n_expert) return;
    device const float* row = w + eid * p.hidden;
    float4 acc = float4(0.0f);
    uint h4 = p.hidden >> 2u;
    for (uint i = lane; i < h4; i += 32u) {
        acc += ((device const float4*)row)[i] * ((device const float4*)x)[i];
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    s = simd_sum(s);
    if (lane == 0u) logits[eid] = s;
}
kernel void moe_route_topk(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float probs[256];
    if (tid != 0u) return;
    float m = -1.0e30f;
    for (uint i = 0u; i < p.n_expert; i++) m = max(m, logits[i]);
    float sum = 0.0f;
    for (uint i = 0u; i < p.n_expert; i++) {
        float e = exp(logits[i] - m);
        probs[i] = e;
        sum += e;
    }
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (uint i = 0u; i < p.n_expert; i++) probs[i] *= inv;
    for (uint s = 0u; s < p.k; s++) {
        uint best = 0u;
        float bv = -1.0f;
        for (uint i = 0u; i < p.n_expert; i++) {
            if (probs[i] > bv) { bv = probs[i]; best = i; }
        }
        ids[s] = best;
        scales[s] = bv;
        probs[best] = -1.0f;
    }
    if (p.norm != 0u) {
        float ssum = 0.0f;
        for (uint s = 0u; s < p.k; s++) ssum += scales[s];
        float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
        for (uint s = 0u; s < p.k; s++) scales[s] *= invs;
    }
    for (uint s = 0u; s < p.k; s++) scales[s] *= p.scale;
}
"#;
        let dot = pipe(&self.device, src, "moe_route_dot").expect("moe route dot pipeline");
        let topk = pipe(&self.device, src, "moe_route_topk").expect("moe route topk pipeline");
        *self.moe_route_pipe.borrow_mut() = Some((dot.clone(), topk.clone()));
        (dot, topk)
    }

    fn moe_fma_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_fma_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct FmaKP { uint n; uint k; };
kernel void moe_fma(
    device float* y [[buffer(0)]],
    device const float* f [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant FmaKP& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) {
        float a = 0.0f;
        for (uint s = 0u; s < p.k; s++) a += scales[s] * f[s * p.n + tid];
        y[tid] += a;
    }
}
"#;
        let p = pipe(&self.device, src, "moe_fma").expect("moe fma pipeline");
        *self.moe_fma_pipe.borrow_mut() = Some(p.clone());
        p
    }

    // ROUND6 (copy-only): parallel top-k. The stock moe_route_topk runs its
    // whole softmax + selection on ONE thread and measured ~94 us/layer
    // (~4.5 ms/token — the entire "skeleton" bucket). This version: one
    // thread per expert, tree reductions for max/sum, and per-slot parallel
    // argmax with the same tie-breaking (lowest index wins). k <= 8 only;
    // encode falls back to the stock kernel otherwise.
    fn moe_topk2_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_topk2_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_topk2(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // ROUND6 v3 (copy-only): simdgroup reductions. 128 threads, one per
    // expert (n_expert <= 128 is the caller's gate); cross-simdgroup
    // combines go through 4 threadgroup slots. The v1 tree-reduction
    // version measured ~35 us/layer; the serial stock kernel ~94.
    threadgroup float redv[4];
    threadgroup uint redi[4];
    threadgroup float bcast_v[1];
    threadgroup uint bcast_i[1];
    bool live = tid < p.n_expert;
    float v = live ? logits[tid] : -1.0e30f;
    float mx = simd_max(v);
    if (lane == 0u) redv[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = redv[0];
        m = max(m, redv[1]); m = max(m, redv[2]); m = max(m, redv[3]);
        bcast_v[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = bcast_v[0];
    float e = live ? exp(v - mx) : 0.0f;
    float sm = simd_sum(e);
    if (lane == 0u) redv[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) bcast_v[0] = redv[0] + redv[1] + redv[2] + redv[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = bcast_v[0];
    float prob = e * (sum > 0.0f ? 1.0f / sum : 0.0f);
    float sel_sc[8];
    uint sel_id[8];
    for (uint s = 0u; s < p.k; s++) {
        float mv = simd_max(prob);
        uint mi = simd_min(prob == mv ? tid : 255u);
        if (lane == 0u) { redv[sg] = mv; redi[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = redv[0]; uint bi = redi[0];
            for (uint g = 1u; g < 4u; g++) {
                if (redv[g] > bv || (redv[g] == bv && redi[g] < bi)) { bv = redv[g]; bi = redi[g]; }
            }
            sel_id[s] = bi; sel_sc[s] = bv;
            bcast_i[0] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == bcast_i[0]) prob = -1.0f;
    }
    if (tid == 0u) {
        if (p.norm != 0u) {
            float ssum = 0.0f;
            for (uint s = 0u; s < p.k; s++) ssum += sel_sc[s];
            float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
            for (uint s = 0u; s < p.k; s++) sel_sc[s] *= invs;
        }
        for (uint s = 0u; s < p.k; s++) {
            ids[s] = sel_id[s];
            scales[s] = sel_sc[s] * p.scale;
        }
    }
}
"#;
        let p = pipe(&self.device, src, "moe_route_topk2").expect("moe topk2 pipeline");
        *self.moe_topk2_pipe.borrow_mut() = Some(p.clone());
        p
    }


    // ROUND7 (copy-only): barrier-light router pair, env UNDERKEEL_ROUTE2=1.
    // dot2: one TG per expert (128 TGs x 256 thr, one threadgroup barrier).
    // topk3: ONE simdgroup, zero threadgroup barriers (simd reductions only).
    fn moe_dot2_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_dot2_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_dot2(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]])
{
    threadgroup float part[8];
    device const float* row = w + ulong(tg) * p.hidden;
    uint h4 = p.hidden >> 2u;
    float4 acc = float4(0.0f);
    for (uint i = sg * 32u + lane; i < h4; i += 256u) {
        acc += ((device const float4*)row)[i] * ((device const float4*)x)[i];
    }
    float ssum = acc.x + acc.y + acc.z + acc.w;
    ssum = simd_sum(ssum);
    if (lane == 0u) part[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint g = 0u; g < 8u; g++) t += part[g];
        logits[tg] = t;
    }
}
"#;
        let p = pipe(&self.device, src, "moe_route_dot2").expect("moe dot2 pipeline");
        *self.moe_dot2_pipe.borrow_mut() = Some(p.clone());
        p
    }

    // ROUND12 (copy-only): dot2 with a parameterized threadgroup
    // width (`width` threads = width/32 simdgroups per expert TG).
    // Stock is 256; the dot itself is 2048 elements, so narrower TGs
    // trade per-thread serial iterations against barrier/scheduling
    // cost. Selected by UNDERKEEL_ROUTE_DOTW (default 256 = stock).
    fn moe_dot2_pipeline_w(&self, width: u32) -> ComputePipelineState {
        if let Some(p) = self.moe_dot2w_pipes.borrow().get(&width) {
            return p.clone();
        }
        let nsg = width / 32;
        let src = format!(r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP {{ uint n_expert; uint hidden; uint k; uint norm; float scale; }};
kernel void moe_route_dot2w(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]])
{{
    threadgroup float part[8];
    device const float* row = w + ulong(tg) * p.hidden;
    uint h4 = p.hidden >> 2u;
    float4 acc = float4(0.0f);
    for (uint i = tid; i < h4; i += {width}u) {{
        acc += ((device const float4*)row)[i] * ((device const float4*)x)[i];
    }}
    float ssum = acc.x + acc.y + acc.z + acc.w;
    ssum = simd_sum(ssum);
    if (lane == 0u) part[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        float t = 0.0f;
        for (uint g = 0u; g < {nsg}u; g++) t += part[g];
        logits[tg] = t;
    }}
}}
"#);
        let p = pipe(&self.device, &src, "moe_route_dot2w").expect("moe dot2w pipeline");
        self.moe_dot2w_pipes.borrow_mut().insert(width, p.clone());
        p
    }

    /// ROUND12 (copy-only): UNDERKEEL_ROUTE_DOTW (32|64|128|256;
    /// default 256 = stock dot2).
    fn route_dotw() -> u32 {
        static W: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *W.get_or_init(|| {
            std::env::var("UNDERKEEL_ROUTE_DOTW")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&w| matches!(w, 32 | 64 | 128 | 256))
                .unwrap_or(256)
        })
    }

    fn moe_topk3_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_topk3_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_topk3(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]])
{
    // One simdgroup; lane holds experts lane, lane+32, lane+64, lane+96.
    // Metal simd reductions return the reduced value to every lane, so all
    // lanes track the selection identically with zero barriers. Tie-break:
    // lowest expert index wins, matching the stock kernel.
    float pr[4];
    uint id[4];
    float mx = -1.0e30f;
    for (uint j = 0u; j < 4u; j++) {
        uint e = lane + j * 32u;
        id[j] = e;
        pr[j] = e < p.n_expert ? logits[e] : -1.0e30f;
        mx = max(mx, pr[j]);
    }
    mx = simd_max(mx);
    float sm = 0.0f;
    for (uint j = 0u; j < 4u; j++) {
        pr[j] = (id[j] < p.n_expert) ? exp(pr[j] - mx) : 0.0f;
        sm += pr[j];
    }
    sm = simd_sum(sm);
    float inv = sm > 0.0f ? 1.0f / sm : 0.0f;
    for (uint j = 0u; j < 4u; j++) pr[j] *= inv;
    uint sel_id[8];
    float sel_sc[8];
    for (uint s = 0u; s < p.k; s++) {
        float cand = pr[0];
        uint cid = id[0];
        for (uint j = 1u; j < 4u; j++) {
            if (pr[j] > cand) { cand = pr[j]; cid = id[j]; }
        }
        float mv = simd_max(cand);
        uint mi = simd_min(cand == mv ? cid : 255u);
        sel_id[s] = mi;
        sel_sc[s] = mv;
        for (uint j = 0u; j < 4u; j++) {
            if (id[j] == mi) pr[j] = -1.0f;
        }
    }
    if (lane == 0u) {
        if (p.norm != 0u) {
            float ssum = 0.0f;
            for (uint s = 0u; s < p.k; s++) ssum += sel_sc[s];
            float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
            for (uint s = 0u; s < p.k; s++) sel_sc[s] *= invs;
        }
        for (uint s = 0u; s < p.k; s++) {
            ids[s] = sel_id[s];
            scales[s] = sel_sc[s] * p.scale;
        }
    }
}
"#;
        let p = pipe(&self.device, src, "moe_route_topk3").expect("moe topk3 pipeline");
        *self.moe_topk3_pipe.borrow_mut() = Some(p.clone());
        p
    }

    // ROUND12 (copy-only): fused router -- dot2's 128 expert TGs each
    // atomically count themselves in; the LAST TG's first simdgroup
    // then runs the topk3 selection body verbatim as an epilogue.
    // This removes the standalone topk dispatch (measured ~0.83
    // ms/token of launch + serialization latency in Phase 8) from
    // the critical path. The counter lives in a dedicated act slot,
    // zero at arena creation, and every fused dispatch adds exactly
    // n_expert, so `prev % n_expert == n_expert - 1` identifies the
    // last TG of every dispatch for the process lifetime (the fused
    // path is the counter's only writer). Ordering argument: this
    // SDK's device atomics are relaxed-only, so the pattern relies
    // on (a) per-thread program order -- tid0's logit store issues
    // before its counter RMW -- and (b) the RMW chain through the
    // coherent L2 serializing the TGs, i.e. the classic
    // threadfence-reduction argument. It is NOT spec-guaranteed by
    // the Metal memory model, so the gate ships only with the
    // Phase 8 empirical bar: bit-identical generation vs stock over
    // long runs and repeated stress (see ROUND12 report).
    fn moe_route_fused_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_dot2f_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_dot2f(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    device atomic_uint* ctr [[buffer(4)]],
    device uint* ids [[buffer(5)]],
    device float* scales [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]])
{
    threadgroup float part[8];
    threadgroup uint last_flag;
    device const float* row = w + ulong(tg) * p.hidden;
    uint h4 = p.hidden >> 2u;
    float4 acc = float4(0.0f);
    for (uint i = sg * 32u + lane; i < h4; i += 256u) {
        acc += ((device const float4*)row)[i] * ((device const float4*)x)[i];
    }
    float ssum = acc.x + acc.y + acc.z + acc.w;
    ssum = simd_sum(ssum);
    if (lane == 0u) part[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint g = 0u; g < 8u; g++) t += part[g];
        logits[tg] = t;
        uint prev = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        last_flag = (prev % p.n_expert == p.n_expert - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last_flag != 0u && sg == 0u) {
        // topk3 selection body, verbatim (single simdgroup).
        float pr[4];
        uint id[4];
        float mx = -1.0e30f;
        for (uint j = 0u; j < 4u; j++) {
            uint e = lane + j * 32u;
            id[j] = e;
            pr[j] = e < p.n_expert ? logits[e] : -1.0e30f;
            mx = max(mx, pr[j]);
        }
        mx = simd_max(mx);
        float sm = 0.0f;
        for (uint j = 0u; j < 4u; j++) {
            pr[j] = (id[j] < p.n_expert) ? exp(pr[j] - mx) : 0.0f;
            sm += pr[j];
        }
        sm = simd_sum(sm);
        float inv = sm > 0.0f ? 1.0f / sm : 0.0f;
        for (uint j = 0u; j < 4u; j++) pr[j] *= inv;
        uint sel_id[8];
        float sel_sc[8];
        for (uint s = 0u; s < p.k; s++) {
            float cand = pr[0];
            uint cid = id[0];
            for (uint j = 1u; j < 4u; j++) {
                if (pr[j] > cand) { cand = pr[j]; cid = id[j]; }
            }
            float mv = simd_max(cand);
            uint mi = simd_min(cand == mv ? cid : 255u);
            sel_id[s] = mi;
            sel_sc[s] = mv;
            for (uint j = 0u; j < 4u; j++) {
                if (id[j] == mi) pr[j] = -1.0f;
            }
        }
        if (lane == 0u) {
            if (p.norm != 0u) {
                float ssum2 = 0.0f;
                for (uint s = 0u; s < p.k; s++) ssum2 += sel_sc[s];
                float invs = ssum2 > 0.0f ? 1.0f / ssum2 : 0.0f;
                for (uint s = 0u; s < p.k; s++) sel_sc[s] *= invs;
            }
            for (uint s = 0u; s < p.k; s++) {
                ids[s] = sel_id[s];
                scales[s] = sel_sc[s] * p.scale;
            }
        }
    }
}
"#;
        let p = pipe(&self.device, src, "moe_route_dot2f").expect("moe dot2f pipeline");
        *self.moe_dot2f_pipe.borrow_mut() = Some(p.clone());
        p
    }

    /// ROUND12 (copy-only): the fused route (dot + selection in ONE
    /// dispatch). Returns false when the shape is outside the fused
    /// kernel's envelope (caller falls back to `encode_moe_route`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_route_fused(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_off: u64,
        x: Act,
        logits_off: Act,
        ids_off: Act,
        scales_off: Act,
        ctr_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
    ) -> bool {
        if k > 8 || n_expert > 128 || n_expert == 0 || hidden % 4 != 0 {
            return false;
        }
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let pipe = self.moe_route_fused_pipeline();
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(arena), router_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), logits_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.set_buffer(4, Some(act), ctr_off);
        enc.set_buffer(5, Some(act), ids_off);
        enc.set_buffer(6, Some(act), scales_off);
        enc.dispatch_thread_groups(
            MTLSize { width: n_expert as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    pub(crate) fn encode_moe_route(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_off: u64,
        x: Act,
        logits_off: Act,
        ids_off: Act,
        scales_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
    ) {
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let (dot, topk) = self.moe_route_pipeline();
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        assert!(hidden % 4 == 0, "MoE router hidden {hidden} must be a multiple of 4");
        assert!(n_expert <= 256 && n_expert > 0, "MoE router supports 1 to 256 experts");
        // ROUND6 (copy-only) micro-ablation: UNDERKEEL_ROUTE_ABLATE=nodot|notopk
        static RABL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let rabl = RABL.get_or_init(|| std::env::var("UNDERKEEL_ROUTE_ABLATE").unwrap_or_default()).as_str();
        let groups = n_expert.div_ceil(32);
        // ROUND7 (copy-only): UNDERKEEL_ROUTE2=1 swaps in dot2/topk3.
        static ROUTE2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let route2 = *ROUTE2.get_or_init(|| std::env::var("UNDERKEEL_ROUTE2").map(|v| v != "0").unwrap_or(true));
        if route2 && rabl != "nodot" {
        let dotw = Self::route_dotw();
        let dot2 = if dotw == 256 { self.moe_dot2_pipeline() } else { self.moe_dot2_pipeline_w(dotw) };
        enc.set_compute_pipeline_state(&dot2);
        enc.set_buffer(0, Some(arena), router_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), logits_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: n_expert as u64, height: 1, depth: 1 },
            MTLSize { width: dotw as u64, height: 1, depth: 1 },
        );
        } else if rabl != "nodot" {
        enc.set_compute_pipeline_state(&dot);
        enc.set_buffer(0, Some(arena), router_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), logits_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: groups as u64, height: 1, depth: 1 },
            MTLSize { width: 1024, height: 1, depth: 1 },
        );
        } // rabl != nodot
        if rabl != "notopk" {
        if route2 && k <= 8 && p.n_expert <= 128 {
            let topk3 = self.moe_topk3_pipeline();
            enc.set_compute_pipeline_state(&topk3);
            enc.set_buffer(0, Some(act), logits_off);
            enc.set_buffer(1, Some(act), ids_off);
            enc.set_buffer(2, Some(act), scales_off);
            enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        } else if k <= 8 && p.n_expert <= 128 {
            let topk2 = self.moe_topk2_pipeline();
            enc.set_compute_pipeline_state(&topk2);
            enc.set_buffer(0, Some(act), logits_off);
            enc.set_buffer(1, Some(act), ids_off);
            enc.set_buffer(2, Some(act), scales_off);
            enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
        } else {
        enc.set_compute_pipeline_state(&topk);
        enc.set_buffer(0, Some(act), logits_off);
        enc.set_buffer(1, Some(act), ids_off);
        enc.set_buffer(2, Some(act), scales_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        } // k > 8 stock topk
        } // rabl != notopk
    }


    // ROUND10 (copy-only): batched MoE router for prefill chunks. One
    // dot2_b dispatch (grid = n_expert x T) + one topk3_b dispatch
    // (grid = T) replace the 2T per-token dispatches of encode_moe_route.
    // Kernel math is the ROUND7 dot2/topk3 math verbatim, re-indexed by
    // token, so results are bit-identical to the per-token route2 path.
    fn moe_dot2b_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_dot2b_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_dot2_b(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    threadgroup float part[8];
    device const float* row = w + ulong(tg.x) * p.hidden;
    device const float* xr = x + ulong(tg.y) * p.hidden;
    uint h4 = p.hidden >> 2u;
    float4 acc = float4(0.0f);
    for (uint i = sg * 32u + lane; i < h4; i += 256u) {
        acc += ((device const float4*)row)[i] * ((device const float4*)xr)[i];
    }
    float ssum = acc.x + acc.y + acc.z + acc.w;
    ssum = simd_sum(ssum);
    if (lane == 0u) part[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; g++) tot += part[g];
        logits[ulong(tg.y) * p.n_expert + tg.x] = tot;
    }
}
"#;
        let p = pipe(&self.device, src, "moe_route_dot2_b").expect("moe dot2_b pipeline");
        *self.moe_dot2b_pipe.borrow_mut() = Some(p.clone());
        p
    }

    fn moe_topk3b_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_topk3b_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route_topk3_b(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant RouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]])
{
    logits += ulong(tg) * p.n_expert;
    ids += ulong(tg) * p.k;
    scales += ulong(tg) * p.k;
    float pr[4];
    uint id[4];
    float mx = -1.0e30f;
    for (uint j = 0u; j < 4u; j++) {
        uint e = lane + j * 32u;
        id[j] = e;
        pr[j] = e < p.n_expert ? logits[e] : -1.0e30f;
        mx = max(mx, pr[j]);
    }
    mx = simd_max(mx);
    float sm = 0.0f;
    for (uint j = 0u; j < 4u; j++) {
        pr[j] = (id[j] < p.n_expert) ? exp(pr[j] - mx) : 0.0f;
        sm += pr[j];
    }
    sm = simd_sum(sm);
    float inv = sm > 0.0f ? 1.0f / sm : 0.0f;
    for (uint j = 0u; j < 4u; j++) pr[j] *= inv;
    uint sel_id[8];
    float sel_sc[8];
    for (uint s = 0u; s < p.k; s++) {
        float cand = pr[0];
        uint cid = id[0];
        for (uint j = 1u; j < 4u; j++) {
            if (pr[j] > cand) { cand = pr[j]; cid = id[j]; }
        }
        float mv = simd_max(cand);
        uint mi = simd_min(cand == mv ? cid : 255u);
        sel_id[s] = mi;
        sel_sc[s] = mv;
        for (uint j = 0u; j < 4u; j++) {
            if (id[j] == mi) pr[j] = -1.0f;
        }
    }
    if (lane == 0u) {
        if (p.norm != 0u) {
            float ssum = 0.0f;
            for (uint s = 0u; s < p.k; s++) ssum += sel_sc[s];
            float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
            for (uint s = 0u; s < p.k; s++) sel_sc[s] *= invs;
        }
        for (uint s = 0u; s < p.k; s++) {
            ids[s] = sel_id[s];
            scales[s] = sel_sc[s] * p.scale;
        }
    }
}
"#;
        let p = pipe(&self.device, src, "moe_route_topk3_b").expect("moe topk3_b pipeline");
        *self.moe_topk3b_pipe.borrow_mut() = Some(p.clone());
        p
    }

    /// ROUND10: batched counterpart of encode_moe_route for a chunk of
    /// t_n tokens whose activations are rows of stride `hidden` starting
    /// at `x` (logits rows stride n_expert; ids/scales rows stride k).
    /// Returns false when the fast-path preconditions (the same ones the
    /// per-token route2 path uses) do not hold; caller falls back.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_route_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_off: u64,
        x: Act,
        logits_off: Act,
        ids_off: Act,
        scales_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
        t_n: usize,
    ) -> bool {
        if hidden % 4 != 0 || n_expert == 0 || n_expert > 128 || k > 8 || t_n == 0 {
            return false;
        }
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        if t_n >= 8 && std::env::var("UNDERKEEL_ROUTE_DOT2").map_or(true, |v| v == "0") {
            self.encode_f32_gemm_b(enc, router_off, x, logits_off, t_n, n_expert, hidden);
        } else {
            let dot2b = self.moe_dot2b_pipeline();
            enc.set_compute_pipeline_state(&dot2b);
            enc.set_buffer(0, Some(arena), router_off);
            enc.set_buffer(1, Some(act), x);
            enc.set_buffer(2, Some(act), logits_off);
            enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: n_expert as u64, height: t_n as u64, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        let topk3b = self.moe_topk3b_pipeline();
        enc.set_compute_pipeline_state(&topk3b);
        enc.set_buffer(0, Some(act), logits_off);
        enc.set_buffer(1, Some(act), ids_off);
        enc.set_buffer(2, Some(act), scales_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: t_n as u64, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        true
    }

    /// SPEC-VERIFY M2: ONLY the dot2b half of encode_moe_route_b
    /// (batched router logits into prouter rows, no topk3b). Pairs with
    /// encode_q4k_dual_sel_v, whose in-kernel selection consumes the
    /// logits directly. Same guards and RouteP layout as route_b.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_route_dot2b(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_off: u64,
        x: Act,
        logits_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
        t_n: usize,
    ) -> bool {
        if hidden % 4 != 0 || n_expert == 0 || n_expert > 128 || k > 8 || t_n == 0 {
            return false;
        }
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let dot2b = self.moe_dot2b_pipeline();
        enc.set_compute_pipeline_state(&dot2b);
        enc.set_buffer(0, Some(arena), router_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), logits_off);
        enc.set_bytes(3, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: n_expert as u64, height: t_n as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// ROUND10: batched StdPrep for a prefill chunk — the monolith batch
    /// executor's std_prep_g_b kernel driven from the MoE chunk layout:
    /// token rows are strided (q/k/v strides in elems, derived by the
    /// caller from its offset map), positions are start_pos + row, and
    /// K/V append into the KV cache exactly as enc_std_prep does per
    /// token. Returns false if the batch pipe is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_std_prep_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        kv: &KvState,
        q: Act,
        k: Act,
        v: Act,
        layer: usize,
        nq: Option<TensorRef>,
        nk: Option<TensorRef>,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        rope_dim: usize,
        rope_neox: bool,
        eps: f32,
        start_pos: usize,
        t_n: usize,
        q_stride: usize,
        k_stride: usize,
        v_stride: usize,
    ) -> bool {
        let pipe = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.std_prep_b.as_ref(),
            KvFmt::F16 => self.pipes.std_prep_b_f16.as_ref(),
            KvFmt::Q8_0 => self.pipes.std_prep_b_q8.as_ref(),
        };
        let Some(pipe) = pipe else { return false };
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct StdPrepP {
            hd: u32, heads: u32, kvh: u32, qkv_dim: u32,
            pos: u32, has_nq: u32, has_nk: u32, rope_neox: u32,
            eps: f32, q_stride: u32, k_stride: u32, v_stride: u32,
            pos_offs: u32, rope_hf: u32,
        }
        let prm = StdPrepP {
            hd: hd as u32,
            heads: heads as u32,
            kvh: kvh as u32,
            qkv_dim: (kvh * hd) as u32,
            pos: start_pos as u32,
            has_nq: nq.is_some() as u32,
            has_nk: nk.is_some() as u32,
            rope_neox: rope_neox as u32,
            eps,
            q_stride: q_stride as u32,
            k_stride: k_stride as u32,
            v_stride: v_stride as u32,
            pos_offs: 0,
            rope_hf: (rope_dim.min(hd) / 2) as u32,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(act), q);
        enc.set_buffer(1, Some(act), k);
        enc.set_buffer(2, Some(act), v);
        enc.set_buffer(3, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(4, Some(kvbuf), kv.v_off[layer]);
        match nq {
            Some(wr) => enc.set_buffer(5, Some(arena), wr.off),
            None => enc.set_buffer(5, Some(act), 0),
        }
        match nk {
            Some(wr) => enc.set_buffer(6, Some(arena), wr.off),
            None => enc.set_buffer(6, Some(act), 0),
        }
        enc.set_buffer(7, Some(arena), fr.off);
        enc.set_bytes(8, std::mem::size_of::<StdPrepP>() as u64, &prm as *const _ as *const _);
        let nt = if hd <= 128 { 128 } else { 256 };
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: t_n as u64, depth: 1 },
            MTLSize { width: nt as u64, height: 1, depth: 1 },
        );
        true
    }

    /// ROUND10: batched flash attention for a prefill chunk — the
    /// monolith batch executor's attn_flash_b kernel driven from the MoE
    /// chunk layout (q rows strided in PQ, out rows strided in BA;
    /// token row bp attends causally to [0, start_pos + bp], K/V read
    /// from the cache the batched StdPrep just appended). Plain flash
    /// pipe only (no qt/mma variants). Returns false if unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_attn_flash_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: Act,
        kv: &KvState,
        layer: usize,
        out: Act,
        heads: usize,
        hd: usize,
        kvh: usize,
        win: usize,
        scale: f32,
        start_pos: usize,
        t_n: usize,
        q_stride: usize,
        out_stride: usize,
    ) -> bool {
        let pipe = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.attn_flash_b.as_ref(),
            KvFmt::F16 => self.pipes.attn_flash_b_f16.as_ref(),
            KvFmt::Q8_0 => self.pipes.attn_flash_b_q8.as_ref(),
        };
        let Some(pipe) = pipe else { return false };
        let act = self.act.as_ref().expect("act arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct AttnFlashBP {
            hd: u32, qkv_dim: u32, group: u32, start_pos: u32,
            win: u32, scale: f32, q_stride: u32, out_stride: u32,
            k_batch: u32, tree_mask_lo: u32, tree_mask_hi: u32, _pad: u32,
        }
        let prm = AttnFlashBP {
            hd: hd as u32,
            qkv_dim: (kvh * hd) as u32,
            group: (heads / kvh) as u32,
            start_pos: start_pos as u32,
            win: win as u32,
            scale,
            q_stride: q_stride as u32,
            out_stride: out_stride as u32,
            k_batch: t_n as u32,
            tree_mask_lo: 0,
            tree_mask_hi: 0,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(act), q);
        enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(3, Some(act), out);
        enc.set_bytes(4, std::mem::size_of::<AttnFlashBP>() as u64, &prm as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: heads as u64, height: t_n as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// PHASE38: batched flash attention (FA2 MMA pipes) for a
    /// prefill chunk - the monolith batch executor attn_fa2_mma
    /// kernels driven from the MoE chunk layout under the same
    /// AttnFlashBP contract as encode_attn_flash_b. BQ=32 query
    /// rows per threadgroup, BK=32 KV tiles, simdgroup half->float
    /// MMA for QK^T and PV with online softmax; reads the KV cache
    /// exactly as std_prep writes it. KL-class numerics by
    /// construction (half-fragment staging). Returns false when no
    /// pipe exists for this (KV format, head dim) so the caller
    /// falls back to attn_flash_b.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_attn_fa2_mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: Act,
        kv: &KvState,
        layer: usize,
        out: Act,
        heads: usize,
        hd: usize,
        kvh: usize,
        win: usize,
        scale: f32,
        start_pos: usize,
        t_n: usize,
        q_stride: usize,
        out_stride: usize,
    ) -> bool {
        // PHASE39 pricing arms (TIMING ONLY - outputs are garbage;
        // never a config): UNDERKEEL_P39_ARM swaps in a gutted
        // clone of the f32/128 FA2 kernel.
        let arm_pipe = if kv.kv_fmt == KvFmt::F32 && hd == 128 { self.p39_arm_pipe() } else { None };
        let pipe = match &arm_pipe {
            Some(p) => Some(p),
            None => match (kv.kv_fmt, hd) {
                (KvFmt::F32, 128) => self.pipes.attn_fa2_mma_f32_128.as_ref(),
                (KvFmt::F16, 128) => self.pipes.attn_fa2_mma_f16_128.as_ref(),
                (KvFmt::Q8_0, 128) => self.pipes.attn_fa2_mma_q8_128.as_ref(),
                (KvFmt::F32, 64) => self.pipes.attn_fa2_mma_f32_64.as_ref(),
                (KvFmt::F16, 64) => self.pipes.attn_fa2_mma_f16_64.as_ref(),
                (KvFmt::Q8_0, 64) => self.pipes.attn_fa2_mma_q8_64.as_ref(),
                _ => None,
            },
        };
        let Some(pipe) = pipe else { return false };
        let act = self.act.as_ref().expect("act arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct AttnFlashBP {
            hd: u32, qkv_dim: u32, group: u32, start_pos: u32,
            win: u32, scale: f32, q_stride: u32, out_stride: u32,
            k_batch: u32, tree_mask_lo: u32, tree_mask_hi: u32, _pad: u32,
        }
        let prm = AttnFlashBP {
            hd: hd as u32,
            qkv_dim: (kvh * hd) as u32,
            group: (heads / kvh) as u32,
            start_pos: start_pos as u32,
            win: win as u32,
            scale,
            q_stride: q_stride as u32,
            out_stride: out_stride as u32,
            k_batch: t_n as u32,
            tree_mask_lo: 0,
            tree_mask_hi: 0,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(act), q);
        enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(3, Some(act), out);
        enc.set_bytes(4, std::mem::size_of::<AttnFlashBP>() as u64, &prm as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: heads as u64, height: t_n.div_ceil(32) as u64, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        true
    }

    /// PHASE39 pricing arms: lazily built pipes for the gutted
    /// attn_fa2_mma_f32_128 clones (env UNDERKEEL_P39_ARM =
    /// nr|ns|nl). TIMING ONLY - the arm kernels produce garbage.
    fn p39_arm_pipe(&self) -> Option<ComputePipelineState> {
        let arm = match std::env::var("UNDERKEEL_P39_ARM").as_deref() {
            Ok("nr") => 0usize,
            Ok("ns") => 1usize,
            Ok("nl") => 2usize,
            _ => return None,
        };
        let mut cache = self.p39_arm_pipes.borrow_mut();
        if cache[arm].is_none() {
            let name = ["attn_fa2_mma_f32_128_nr", "attn_fa2_mma_f32_128_ns", "attn_fa2_mma_f32_128_nl"][arm];
            cache[arm] = pipe_opt(&self.device, MSL_FLASH_ATTN, name);
        }
        cache[arm].clone()
    }

    fn moe_silu_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_silu_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct SiluKP { uint n; uint k; };
kernel void moe_silu_k(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant SiluKP& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.n * p.k;
    if (tid < total) {
        float x = g[tid];
        o[tid] = (x / (1.0f + exp(-x))) * u[tid];
    }
}
"#;
        let p = pipe(&self.device, src, "moe_silu_k").expect("moe silu pipeline");
        *self.moe_silu_pipe.borrow_mut() = Some(p.clone());
        p
    }

    // ROUND6 v2 (copy-only): like encode_moe_fma but OVERWRITES y instead of
    // accumulating, so the fused MoE path needs no separate Zero dispatch.
    fn moe_fma0_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_fma0_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct FmaKP { uint n; uint k; };
kernel void moe_fma0(
    device float* y [[buffer(0)]],
    device const float* f [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant FmaKP& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) {
        float a = 0.0f;
        for (uint s = 0u; s < p.k; s++) a += scales[s] * f[s * p.n + tid];
        y[tid] = a;
    }
}
"#;
        let p = pipe(&self.device, src, "moe_fma0").expect("moe fma0 pipeline");
        *self.moe_fma0_pipe.borrow_mut() = Some(p.clone());
        p
    }

    pub(crate) fn encode_moe_fma0(
        &self,
        enc: &ComputeCommandEncoderRef,
        y: Act,
        f: Act,
        scales_off: Act,
        n: usize,
        k: usize,
    ) {
        #[repr(C)]
        struct FmaKP { n: u32, k: u32 }
        let p = FmaKP { n: n as u32, k: k as u32 };
        let pipe = self.moe_fma0_pipeline();
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(act), y);
        enc.set_buffer(1, Some(act), f);
        enc.set_buffer(2, Some(act), scales_off);
        enc.set_bytes(3, std::mem::size_of::<FmaKP>() as u64, &p as *const FmaKP as *const std::ffi::c_void);
        let groups = n.div_ceil(256);
        enc.dispatch_thread_groups(
            MTLSize { width: groups as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    pub(crate) fn encode_moe_silu(
        &self,
        enc: &ComputeCommandEncoderRef,
        g: Act,
        u: Act,
        o: Act,
        n: usize,
        k: usize,
    ) {
        #[repr(C)]
        struct SiluKP {
            n: u32,
            k: u32,
        }
        let p = SiluKP { n: n as u32, k: k as u32 };
        let pipe = self.moe_silu_pipeline();
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(act), g);
        enc.set_buffer(1, Some(act), u);
        enc.set_buffer(2, Some(act), o);
        enc.set_bytes(
            3,
            std::mem::size_of::<SiluKP>() as u64,
            &p as *const SiluKP as *const std::ffi::c_void,
        );
        let groups = (n * k).div_ceil(256);
        enc.dispatch_thread_groups(
            MTLSize { width: groups as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    // ROUND9 (copy-only): grouped/batched MoE prefill encoders. The *_b
    // helpers wrap the same pipelines the dense batched executor uses
    // (FP32 paths only: keel batch kernels with fp16_mma = false, batch
    // rows in 2..=32); gather/bcombine are new small kernels for the
    // grouped expert stage (gather token activations into expert-major
    // rows, then weighted-combine per token over its k slots).

    fn moe_gather_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_gather_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct GatherP { uint rows; uint n; };
kernel void moe_gather_k(
    device const float* x [[buffer(0)]],
    device const uint* idx [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GatherP& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.rows * p.n;
    if (tid < total) {
        uint r = tid / p.n;
        uint c = tid - r * p.n;
        y[tid] = x[uint(idx[r]) * p.n + c];
    }
}
"#;
        let p = pipe(&self.device, src, "moe_gather_k").expect("moe gather pipeline");
        *self.moe_gather_pipe.borrow_mut() = Some(p.clone());
        p
    }

    pub(crate) fn encode_gather_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: Act,
        idx: Act,
        y: Act,
        rows: usize,
        n: usize,
    ) {
        #[repr(C)]
        struct GatherP {
            rows: u32,
            n: u32,
        }
        let p = GatherP { rows: rows as u32, n: n as u32 };
        let pipe = self.moe_gather_pipeline();
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), idx);
        enc.set_buffer(2, Some(act), y);
        enc.set_bytes(3, std::mem::size_of::<GatherP>() as u64, &p as *const GatherP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (rows * n) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn moe_bcombine_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_bcombine_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct CombP { uint hidden; uint k; uint tokens; };
kernel void moe_bcombine_k(
    device const float* go [[buffer(0)]],
    device const uint* slotrow [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CombP& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.tokens * p.hidden;
    if (tid < total) {
        uint t = tid / p.hidden;
        uint c = tid - t * p.hidden;
        float a = 0.0f;
        for (uint s = 0u; s < p.k; s++) {
            uint slot = t * p.k + s;
            a += scales[slot] * go[uint(slotrow[slot]) * p.hidden + c];
        }
        out[tid] = a;
    }
}
"#;
        let p = pipe(&self.device, src, "moe_bcombine_k").expect("moe bcombine pipeline");
        *self.moe_bcombine_pipe.borrow_mut() = Some(p.clone());
        p
    }

    pub(crate) fn encode_bcombine(
        &self,
        enc: &ComputeCommandEncoderRef,
        go: Act,
        slotrow: Act,
        scales: Act,
        out: Act,
        hidden: usize,
        k: usize,
        tokens: usize,
    ) {
        #[repr(C)]
        struct CombP {
            hidden: u32,
            k: u32,
            tokens: u32,
        }
        let p = CombP { hidden: hidden as u32, k: k as u32, tokens: tokens as u32 };
        let pipe = self.moe_bcombine_pipeline();
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(act), go);
        enc.set_buffer(1, Some(act), slotrow);
        enc.set_buffer(2, Some(act), scales);
        enc.set_buffer(3, Some(act), out);
        enc.set_bytes(4, std::mem::size_of::<CombP>() as u64, &p as *const CombP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (tokens * hidden) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Batched RMSNorm over `batch` rows of `n` (rms_norm_g_b, as in the
    /// dense batched executor's RmsNorm arm with rows = 1).
    pub(crate) fn encode_rms_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: Act,
        y: Act,
        w: Option<TensorRef>,
        n: usize,
        eps: f32,
        batch: usize,
    ) -> bool {
        let Some(p) = self.pipes.rms_b.as_ref() else { return false };
        #[repr(C)]
        struct P {
            n: u32,
            use_w: u32,
            eps: f32,
        }
        let prm = P { n: n as u32, use_w: w.is_some() as u32, eps };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), y);
        match w {
            Some(wr) => enc.set_buffer(2, Some(arena), wr.off),
            None => enc.set_buffer(2, Some(act), 0),
        }
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: batch as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// Batched ResNorm over `batch` rows (res_norm_g_b): bx += bf (well,
    /// bx = bx + bf per the kernel), bh = rmsnorm(bx) * wnext.
    pub(crate) fn encode_resnorm_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        bf: Act,
        bx: Act,
        bh: Act,
        wnext: TensorRef,
        n: usize,
        eps: f32,
        batch: usize,
    ) -> bool {
        let Some(p) = self.pipes.res_norm_b.as_ref() else { return false };
        #[repr(C)]
        struct P {
            n: u32,
            eps: f32,
        }
        let prm = P { n: n as u32, eps };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(act), bf);
        enc.set_buffer(1, Some(act), bx);
        enc.set_buffer(2, Some(act), bh);
        enc.set_buffer(3, Some(arena), wnext.off);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: batch as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// Batched AddBias over `batch` rows of `n` (add_bias_g_b).
    pub(crate) fn encode_addbias_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        v: Act,
        b: TensorRef,
        n: usize,
        batch: usize,
    ) -> bool {
        let Some(p) = self.pipes.add_bias_b.as_ref() else { return false };
        #[repr(C)]
        struct P {
            n: u32,
        }
        let prm = P { n: n as u32 };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(act), v);
        enc.set_buffer(1, Some(arena), b.off);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: batch as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// Batched SiluMul over `batch` rows of `n` with separate gate/up
    /// buffers (gu_stride = n), as in the executor's SiluMul arm.
    pub(crate) fn encode_silu_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        g: Act,
        u: Act,
        o: Act,
        n: usize,
        batch: usize,
    ) -> bool {
        let Some(p) = self.pipes.silu_mul_b.as_ref() else { return false };
        #[repr(C)]
        struct SiluBP {
            n: u32,
            gu_stride: u32,
        }
        let prm = SiluBP { n: n as u32, gu_stride: n as u32 };
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(act), g);
        enc.set_buffer(1, Some(act), u);
        enc.set_buffer(2, Some(act), o);
        enc.set_bytes(3, std::mem::size_of::<SiluBP>() as u64, &prm as *const SiluBP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: ((n + 3) / 4) as u64, height: batch as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// Batched matvec over `rows` activation rows (2..=32), FP32 keel
    /// batch kernels only (fp16_mma = false, fp16_act = false): x is
    /// [rows][inn] f32 at act offset `x`, y is [rows][out] at `y`.
    /// Returns false for formats without a verified FP32 batch path.
    pub(crate) fn encode_matvec_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: TensorRef,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        cap: f32,
        rows: usize,
    ) -> bool {
        if rows < 2 || rows > 32 {
            return false;
        }
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        match w.fmt {
            Fmt::Q4_K => {
                let kp = self.keel_q4k_b_pipe(out, inn, rows, false);
                enc.set_compute_pipeline_state(&kp);
                enc.set_buffer(0, Some(arena), w.off);
                enc.set_buffer(1, Some(act), x);
                enc.set_buffer(2, Some(act), y);
                let (groups, threads) = crate::keel::q4k_batch_grid(out, rows);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
            }
            Fmt::Q6_K => {
                let kp = self.keel_q6k_b_pipe(out, inn, cap, rows, false, false);
                enc.set_compute_pipeline_state(&kp);
                enc.set_buffer(0, Some(arena), w.off);
                enc.set_buffer(1, Some(act), x);
                enc.set_buffer(2, Some(act), y);
                let (groups, threads) = crate::keel::q6k_batch_grid(out, rows, false);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
            }
            Fmt::Q5_K => {
                let kp = self.keel_q5k_b_pipe(out, inn, rows, false);
                enc.set_compute_pipeline_state(&kp);
                enc.set_buffer(0, Some(arena), w.off);
                enc.set_buffer(1, Some(act), x);
                enc.set_buffer(2, Some(act), y);
                let (groups, threads) = crate::keel::q5k_batch_grid(out, rows);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
            }
            Fmt::Q8_0 => {
                let kp = self.keel_q8_0_b_pipe(out, inn, rows, false);
                enc.set_compute_pipeline_state(&kp);
                enc.set_buffer(0, Some(arena), w.off);
                enc.set_buffer(1, Some(act), x);
                enc.set_buffer(2, Some(act), y);
                let (groups, threads) = crate::keel::q8_0_batch_grid(out, rows);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
            }
            Fmt::F16 => {
                let kp = self.keel_f16_b_pipe(out, inn, rows, false);
                enc.set_compute_pipeline_state(&kp);
                enc.set_buffer(0, Some(arena), w.off);
                enc.set_buffer(1, Some(act), x);
                enc.set_buffer(2, Some(act), y);
                let (groups, threads) = crate::keel::f16_batch_grid(out, rows);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
            }
            Fmt::BF16 => {
                let kp = self.keel_bf16_b_pipe(out, inn, rows, false);
                enc.set_compute_pipeline_state(&kp);
                enc.set_buffer(0, Some(arena), w.off);
                enc.set_buffer(1, Some(act), x);
                enc.set_buffer(2, Some(act), y);
                let (groups, threads) = crate::keel::f16_batch_grid(out, rows);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
            }
            _ => return false,
        }
        true
    }

    /// PHASE36: grow the private DIRECT_B x_ht scratch to at
    /// least `bytes`. Called from &mut contexts before
    /// submit_encoder (whose closure only receives &Runtime).
    pub fn ensure_x_ht(&mut self, bytes: u64) {
        let grow = self.x_ht_buf.as_ref().map_or(true, |b| b.length() < bytes);
        if grow {
            self.x_ht_buf = Some(self.device.new_buffer(
                bytes.max(256),
                MTLResourceOptions::StorageModePrivate,
            ));
        }
    }

    /// PHASE36: batched GEMM for one Matvec over `k` batch rows,
    /// via the keel DIRECT_B FP16-MMA pipes (the dense prefill
    /// path's kernels): transpose x [k][inn] f32 -> x_ht[inn][k_pad]
    /// f16, then the 2D MMA kernel writing y [k][out]. The caller
    /// guarantees x rows are inn-contiguous, y rows are
    /// out-contiguous, and ensure_x_ht covered inn * k_pad * 2.
    /// Returns false when the format/shape has no MMA variant
    /// (k < 9, K-format inn % 256 != 0, pipe or scratch missing,
    /// FP16-MMA prefill disabled) — the caller falls back.
    pub(crate) fn encode_matvec_gemm(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: TensorRef,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        cap: f32,
        k: usize,
    ) -> bool {
        if k < 9 || !self.prefill_fp16_mma {
            return false;
        }
        let Some(p_tr) = self.pipes.f32_to_f16_t.as_ref() else {
            return false;
        };
        let Some(x_ht) = self.x_ht_buf.as_ref() else {
            return false;
        };
        let k_pad = (k + 63) & !63;
        if (inn * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let kp = match w.fmt {
            Fmt::Q4_K if inn % 256 == 0 => self.keel_q4k_b_pipe(out, inn, k, true),
            Fmt::Q5_K if inn % 256 == 0 => self.keel_q5k_b_pipe(out, inn, k, true),
            Fmt::Q6_K if inn % 256 == 0 => self.keel_q6k_b_pipe(out, inn, cap, k, false, true),
            Fmt::Q8_0 if inn % 32 == 0 => self.keel_q8_0_b_pipe(out, inn, k, true),
            _ => return false,
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [k as u32, inn as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: inn.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        enc.set_compute_pipeline_state(&kp);
        enc.set_buffer(0, Some(arena), w.off);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_buffer(2, Some(act), y);
        let kp_2d = [k as u32, k_pad as u32];
        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(out, k);
        enc.dispatch_thread_groups(
            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
            MTLSize { width: th as u64, height: 1, depth: 1 },
        );
        true
    }

    /// Q4-D S9: weight-residual DIRECT_B pipes (the `bw`
    /// generators in keel.rs). Separate caches and sources from
    /// the stock `b` pipes, which stay byte-identical.
    fn keel_q4k_bw_pipe(&self, rows: usize, cols: usize, k: usize) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, k_key);
        if let Some(p) = self.keel_q4k_bw_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_batch_w(rows, cols, k_key);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k_bw").expect("keel q4k wres batch pipeline");
        self.keel_q4k_bw_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q6k_bw_pipe(&self, rows: usize, cols: usize, cap: f32, k: usize) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, cap.to_bits(), k_key);
        if let Some(p) = self.keel_q6k_bw_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q6k_matvec_program().msl_q6k_batch_w(rows, cols, cap, k_key);
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k_bw").expect("keel q6k wres batch pipeline");
        self.keel_q6k_bw_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q8_0_bw_pipe(&self, rows: usize, cols: usize, k: usize) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, k_key);
        if let Some(p) = self.keel_q8_0_bw_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q8_0_matvec_program().msl_q8_0_batch_w(rows, cols, k_key);
        let p = pipe(&self.device, &src, "keel_q8_0_matvec_q8_0_bw").expect("keel q8_0 wres batch pipeline");
        self.keel_q8_0_bw_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    /// Q4-D S9: grouped-expert weight-residual pipe — the `bw`
    /// batch source lowered through the same
    /// grouped_expert_mma_msl transform as the stock grouped
    /// pipes (its needles are all in the shared kernel
    /// header/epilogue/x_ht addressing, which the `bw`
    /// generators keep intact).
    fn keel_grouped_bw_pipe(&self, fmt: Fmt, rows: usize, cols: usize, cap: f32) -> Option<ComputePipelineState> {
        let (tag, stride): (u8, u64) = match fmt {
            Fmt::Q4_K if cols % 256 == 0 => (4, (rows * (cols / 256) * 144) as u64),
            Fmt::Q6_K if cols % 256 == 0 => (6, (rows * (cols / 256) * 210) as u64),
            _ => return None,
        };
        let key = (tag, rows, cols, cap.to_bits(), p40_exit_enabled());
        if let Some(p) = self.keel_grp_bw_pipes.borrow().get(&key) {
            return Some(p.clone());
        }
        let src = match fmt {
            Fmt::Q4_K => crate::keel::q4k_matvec_program().msl_q4k_batch_w(rows, cols, 64),
            Fmt::Q6_K => crate::keel::q6k_matvec_program().msl_q6k_batch_w(rows, cols, cap, 64),
            _ => unreachable!(),
        };
        let src = grouped_expert_mma_msl(src, stride);
        let fn_name = match fmt {
            Fmt::Q4_K => "keel_q4k_matvec_q4k_bw",
            _ => "keel_q6k_matvec_q6k_bw",
        };
        let p = pipe(&self.device, &src, fn_name).unwrap_or_else(|e| panic!("grouped expert wres MMA pipeline: {e}\n{src}"));
        self.keel_grp_bw_pipes.borrow_mut().insert(key, p.clone());
        Some(p)
    }

    pub(crate) fn grouped_wres_pipe_ready(&self, fmt: Fmt, rows: usize, cols: usize, cap: f32) -> bool {
        self.keel_grouped_bw_pipe(fmt, rows, cols, cap).is_some()
    }

    /// Q4-D stage 10: fused 3-product weight-residual pipes
    /// (the `bw3` generators: one dispatch, 3 MMA chunks per
    /// tile, one dequant pass).
    fn keel_q4k_bw3_pipe(&self, rows: usize, cols: usize, k: usize) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, k_key);
        if let Some(p) = self.keel_q4k_bw3_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q4k_matvec_program().msl_q4k_batch_w3(rows, cols, k_key);
        let p = pipe(&self.device, &src, "keel_q4k_matvec_q4k_bw3").expect("keel q4k wres3 batch pipeline");
        self.keel_q4k_bw3_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q6k_bw3_pipe(&self, rows: usize, cols: usize, cap: f32, k: usize) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, cap.to_bits(), k_key);
        if let Some(p) = self.keel_q6k_bw3_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q6k_matvec_program().msl_q6k_batch_w3(rows, cols, cap, k_key);
        let p = pipe(&self.device, &src, "keel_q6k_matvec_q6k_bw3").expect("keel q6k wres3 batch pipeline");
        self.keel_q6k_bw3_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    fn keel_q8_0_bw3_pipe(&self, rows: usize, cols: usize, k: usize) -> ComputePipelineState {
        let k_key = if k >= 9 { 64 } else { k };
        let key = (rows, cols, k_key);
        if let Some(p) = self.keel_q8_0_bw3_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q8_0_matvec_program().msl_q8_0_batch_w3(rows, cols, k_key);
        let p = pipe(&self.device, &src, "keel_q8_0_matvec_q8_0_bw3").expect("keel q8_0 wres3 batch pipeline");
        self.keel_q8_0_bw3_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    /// Q4-D stage 10: grouped-expert fused 3-product pipe —
    /// the `bw3` batch source through the same
    /// grouped_expert_mma_msl transform as the `bw` grouped
    /// pipes.
    fn keel_grouped_bw3_pipe(&self, fmt: Fmt, rows: usize, cols: usize, cap: f32) -> Option<ComputePipelineState> {
        let (tag, stride): (u8, u64) = match fmt {
            Fmt::Q4_K if cols % 256 == 0 => (4, (rows * (cols / 256) * 144) as u64),
            Fmt::Q6_K if cols % 256 == 0 => (6, (rows * (cols / 256) * 210) as u64),
            _ => return None,
        };
        let key = (tag, rows, cols, cap.to_bits(), p40_exit_enabled());
        if let Some(p) = self.keel_grp_bw3_pipes.borrow().get(&key) {
            return Some(p.clone());
        }
        let src = match fmt {
            Fmt::Q4_K => crate::keel::q4k_matvec_program().msl_q4k_batch_w3(rows, cols, 64),
            Fmt::Q6_K => crate::keel::q6k_matvec_program().msl_q6k_batch_w3(rows, cols, cap, 64),
            _ => unreachable!(),
        };
        let src = grouped_expert_mma_msl(src, stride);
        let fn_name = match fmt {
            Fmt::Q4_K => "keel_q4k_matvec_q4k_bw3",
            _ => "keel_q6k_matvec_q6k_bw3",
        };
        let p = pipe(&self.device, &src, fn_name).unwrap_or_else(|e| panic!("grouped expert wres3 MMA pipeline: {e}\n{src}"));
        self.keel_grp_bw3_pipes.borrow_mut().insert(key, p.clone());
        Some(p)
    }

    pub(crate) fn grouped_wres3_pipe_ready(&self, fmt: Fmt, rows: usize, cols: usize, cap: f32) -> bool {
        self.keel_grouped_bw3_pipe(fmt, rows, cols, cap).is_some()
    }

    /// PHASE37: grouped-expert DIRECT_B MMA pipe for one expert
    /// projection format/shape. Source is the stock batch kernel
    /// (k normalized to 64, as in keel_q4k_b_pipe) lowered through
    /// grouped_expert_mma_msl.
    fn keel_grouped_b_pipe(&self, fmt: Fmt, rows: usize, cols: usize, cap: f32) -> Option<ComputePipelineState> {
        let (tag, stride): (u8, u64) = match fmt {
            Fmt::Q4_K if cols % 256 == 0 => (4, (rows * (cols / 256) * 144) as u64),
            Fmt::Q6_K if cols % 256 == 0 => (6, (rows * (cols / 256) * 210) as u64),
            _ => return None,
        };
        let key = (tag, rows, cols, cap.to_bits(), p40_exit_enabled());
        if let Some(p) = self.keel_grp_b_pipes.borrow().get(&key) {
            return Some(p.clone());
        }
        let src = match fmt {
            Fmt::Q4_K => crate::keel::q4k_matvec_program().msl_q4k_batch_ex(rows, cols, 64, true),
            Fmt::Q6_K => crate::keel::q6k_matvec_program().msl_q6k_batch_ex(rows, cols, cap, 64, false, true),
            _ => unreachable!(),
        };
        let src = grouped_expert_mma_msl(src, stride);
        let fn_name = match fmt {
            Fmt::Q4_K => "keel_q4k_matvec_q4k_b",
            _ => "keel_q6k_matvec_q6k_b",
        };
        let p = pipe(&self.device, &src, fn_name).unwrap_or_else(|e| {
            panic!("grouped expert MMA pipeline: {e}\n{src}")
        });
        self.keel_grp_b_pipes.borrow_mut().insert(key, p.clone());
        Some(p)
    }

    /// PHASE37: grouped expert GEMM for one projection over the
    /// whole grouped row set: transpose x [total][inn] f32 ->
    /// x_ht[inn][k_pad] f16 once, then ONE grouped DIRECT_B dispatch
    /// (grid depth = active groups; each z-slice multiplies its
    /// expert's matrix by its own rows). `groups_off` carries
    /// (eid, first row, count) u32 triples; `max_cnt` bounds the
    /// token-tile grid height. Returns false when the format/shape
    /// has no grouped MMA variant or scratch is missing — the
    /// caller falls back to the indexed path for the whole stage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_expert_grouped_gemm(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: TensorRef,
        groups_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        cap: f32,
        ngroups: usize,
        total_rows: usize,
        max_cnt: usize,
    ) -> bool {
        if total_rows < 9 || ngroups == 0 || max_cnt == 0 || !self.prefill_fp16_mma {
            return false;
        }
        let Some(p_tr) = self.pipes.f32_to_f16_t.as_ref() else {
            return false;
        };
        let Some(x_ht) = self.x_ht_buf.as_ref() else {
            return false;
        };
        let k_pad = (total_rows + 63) & !63;
        if (cols * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = self.keel_grouped_b_pipe(w.fmt, rows, cols, cap) else {
            return false;
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [total_rows as u32, cols as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: cols.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        self.encode_expert_grouped_gemm_ht(enc, &kp, w, groups_off, y, rows, ngroups, max_cnt, total_rows, k_pad)
    }

    /// PHASE37: the grouped DIRECT_B dispatch alone, against an
    /// x_ht transpose already encoded by
    /// encode_expert_grouped_gemm (same encoder, earlier). Lets the
    /// gate and up projections share ONE transpose of the gathered
    /// activations instead of paying it per projection.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_expert_grouped_gemm_ht(
        &self,
        enc: &ComputeCommandEncoderRef,
        kp: &ComputePipelineState,
        w: TensorRef,
        groups_off: Act,
        y: Act,
        rows: usize,
        ngroups: usize,
        max_cnt: usize,
        total_rows: usize,
        k_pad: usize,
    ) -> bool {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let Some(x_ht) = self.x_ht_buf.as_ref() else {
            return false;
        };
        enc.set_compute_pipeline_state(kp);
        enc.set_buffer(0, Some(arena), w.off);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_buffer(2, Some(act), y);
        let kp_2d = [total_rows as u32, k_pad as u32];
        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
        enc.set_buffer(4, Some(act), groups_off);
        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(rows, max_cnt);
        enc.dispatch_thread_groups(
            MTLSize { width: gx as u64, height: gy as u64, depth: ngroups as u64 },
            MTLSize { width: th as u64, height: 1, depth: 1 },
        );
        true
    }

    /// PHASE37: gate+up pair sharing one activation transpose:
    /// transpose x once, then two grouped DIRECT_B dispatches
    /// (gate -> y1, up -> y2) against the same x_ht.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_expert_grouped_gemm_pair(
        &self,
        enc: &ComputeCommandEncoderRef,
        w1: TensorRef,
        w2: TensorRef,
        groups_off: Act,
        x: Act,
        y1: Act,
        y2: Act,
        rows: usize,
        cols: usize,
        ngroups: usize,
        total_rows: usize,
        max_cnt: usize,
    ) -> bool {
        if total_rows < 9 || ngroups == 0 || max_cnt == 0 || !self.prefill_fp16_mma {
            return false;
        }
        let Some(p_tr) = self.pipes.f32_to_f16_t.as_ref() else {
            return false;
        };
        let Some(x_ht) = self.x_ht_buf.as_ref() else {
            return false;
        };
        let k_pad = (total_rows + 63) & !63;
        if (cols * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp1) = self.keel_grouped_b_pipe(w1.fmt, rows, cols, 0.0) else {
            return false;
        };
        let Some(kp2) = self.keel_grouped_b_pipe(w2.fmt, rows, cols, 0.0) else {
            return false;
        };
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [total_rows as u32, cols as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: cols.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        self.encode_expert_grouped_gemm_ht(enc, &kp1, w1, groups_off, y1, rows, ngroups, max_cnt, total_rows, k_pad)
            && self.encode_expert_grouped_gemm_ht(enc, &kp2, w2, groups_off, y2, rows, ngroups, max_cnt, total_rows, k_pad)
    }

    pub(crate) fn encode_moe_fma(
        &self,
        enc: &ComputeCommandEncoderRef,
        y: Act,
        f: Act,
        scales_off: Act,
        n: usize,
        k: usize,
    ) {
        #[repr(C)]
        struct FmaKP {
            n: u32,
            k: u32,
        }
        let p = FmaKP { n: n as u32, k: k as u32 };
        let pipe = self.moe_fma_pipeline();
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(act), y);
        enc.set_buffer(1, Some(act), f);
        enc.set_buffer(2, Some(act), scales_off);
        enc.set_bytes(
            3,
            std::mem::size_of::<FmaKP>() as u64,
            &p as *const FmaKP as *const std::ffi::c_void,
        );
        let groups = n.div_ceil(256);
        enc.dispatch_thread_groups(
            MTLSize { width: groups as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    // ROUND6 (copy-only): fused MoE combine+ResNorm. Replaces the three
    // dispatches Zero(bacc) + moe_fma(bacc += scales*bo) + ResNorm with one:
    // v = bx + sum_s scales[s]*bo[s*n+i]; bx = v; bh = v * rmsinv(v) * wn.
    // Arithmetic order matches the unfused path (slots accumulated in order).
    fn moe_combine_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_combine_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct CombineP { uint n; uint k; float eps; };
kernel void moe_combine_norm(
    device float* bx [[buffer(0)]],
    device const float* f [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* bh [[buffer(3)]],
    device const float* wn [[buffer(4)]],
    constant CombineP& prm [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup float red[8];
    threadgroup float bc[1];
    float reg[16];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint i = tid; i < prm.n; i += nt) {
        float a = 0.0f;
        for (uint s = 0u; s < prm.k; s++) a += scales[s] * f[s * prm.n + i];
        float v = bx[i] + a;
        bx[i] = v;
        reg[cnt++] = v;
        ss += v * v;
    }
    float sg = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float s = 0.0f; for (uint i = 0; i < 8; i++) s += red[i]; bc[0] = 1.0f / sqrt(s / float(prm.n) + prm.eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = bc[0];
    cnt = 0u;
    for (uint i = tid; i < prm.n; i += nt) {
        bh[i] = reg[cnt++] * inv * wn[i];
    }
}
"#;
        let p = pipe(&self.device, src, "moe_combine_norm").expect("moe combine pipeline");
        *self.moe_combine_pipe.borrow_mut() = Some(p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_combine_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        bx: Act,
        f: Act,
        scales_off: Act,
        bh: Act,
        wnext: TensorRef,
        n: usize,
        k: usize,
        eps: f32,
    ) {
        #[repr(C)]
        struct CombineP { n: u32, k: u32, eps: f32 }
        assert!(n <= 256 * 16, "moe_combine_norm n {n} too large for register file");
        let p = CombineP { n: n as u32, k: k as u32, eps };
        let pipe = self.moe_combine_pipeline();
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(act), bx);
        enc.set_buffer(1, Some(act), f);
        enc.set_buffer(2, Some(act), scales_off);
        enc.set_buffer(3, Some(act), bh);
        enc.set_buffer(4, Some(arena), wnext.off);
        enc.set_bytes(5, std::mem::size_of::<CombineP>() as u64, &p as *const CombineP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    // ROUND6 (copy-only): single-dispatch MoE router. One threadgroup:
    // 2 threads per expert (each dots half the hidden row, float4), partials
    // combined in threadgroup memory, then thread 0 runs the exact same
    // softmax + top-k selection as moe_route_topk. Replaces route_dot +
    // route_topk (2 dispatches + a global logits round-trip) with 1 dispatch.
    fn moe_route1_pipeline(&self) -> ComputePipelineState {
        if let Some(p) = self.moe_route1_pipe.borrow().clone() {
            return p;
        }
        let src = r#"
#include <metal_stdlib>
using namespace metal;
struct RouteP { uint n_expert; uint hidden; uint k; uint norm; float scale; };
kernel void moe_route1(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device uint* ids [[buffer(2)]],
    device float* scales [[buffer(3)]],
    constant RouteP& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float part[512];
    threadgroup float probs[256];
    uint e = tid >> 1u;
    uint hf = tid & 1u;
    float acc = 0.0f;
    if (e < p.n_expert) {
        uint h2 = p.hidden >> 1u;
        device const float4* row = (device const float4*)(w + e * p.hidden + hf * h2);
        device const float4* xv = (device const float4*)(x + hf * h2);
        uint n4 = h2 >> 2u;
        float4 a4 = float4(0.0f);
        for (uint i = 0; i < n4; i++) a4 += row[i] * xv[i];
        acc = a4.x + a4.y + a4.z + a4.w;
    }
    part[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hf == 0u && e < p.n_expert) probs[e] = part[tid] + part[tid + 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    float m = -1.0e30f;
    for (uint i = 0; i < p.n_expert; i++) m = max(m, probs[i]);
    float sum = 0.0f;
    for (uint i = 0; i < p.n_expert; i++) {
        float ev = exp(probs[i] - m);
        probs[i] = ev;
        sum += ev;
    }
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (uint i = 0; i < p.n_expert; i++) probs[i] *= inv;
    for (uint s = 0u; s < p.k; s++) {
        uint best = 0u;
        float bv = -1.0f;
        for (uint i = 0; i < p.n_expert; i++) {
            if (probs[i] > bv) { bv = probs[i]; best = i; }
        }
        ids[s] = best;
        scales[s] = bv;
        probs[best] = -1.0f;
    }
    if (p.norm != 0u) {
        float ssum = 0.0f;
        for (uint s = 0u; s < p.k; s++) ssum += scales[s];
        float invs = ssum > 0.0f ? 1.0f / ssum : 0.0f;
        for (uint s = 0u; s < p.k; s++) scales[s] *= invs;
    }
    for (uint s = 0u; s < p.k; s++) scales[s] *= p.scale;
}
"#;
        let p = pipe(&self.device, src, "moe_route1").expect("moe route1 pipeline");
        *self.moe_route1_pipe.borrow_mut() = Some(p.clone());
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_route1(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_off: u64,
        x: Act,
        ids_off: Act,
        scales_off: Act,
        n_expert: usize,
        hidden: usize,
        k: usize,
        norm: bool,
        scale: f32,
    ) {
        #[repr(C)]
        struct RouteP {
            n_expert: u32,
            hidden: u32,
            k: u32,
            norm: u32,
            scale: f32,
        }
        let p = RouteP {
            n_expert: n_expert as u32,
            hidden: hidden as u32,
            k: k as u32,
            norm: u32::from(norm),
            scale,
        };
        assert!(hidden % 8 == 0, "MoE route1 hidden {hidden} must be a multiple of 8");
        assert!(n_expert <= 256 && n_expert > 0, "MoE route1 supports 1 to 256 experts");
        let pipe = self.moe_route1_pipeline();
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(arena), router_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), ids_off);
        enc.set_buffer(3, Some(act), scales_off);
        enc.set_bytes(4, std::mem::size_of::<RouteP>() as u64, &p as *const RouteP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: (n_expert * 2) as u64, height: 1, depth: 1 },
        );
    }

    pub(crate) fn encode_op(&self, enc: &ComputeCommandEncoderRef, op: &Op, kv: &KvState, pos: usize) {
        match op {
            Op::Matvec { w, x, y, inn, out, pro, cap } => {
                self.enc_matvec(enc, w, *x, *y, *inn, *out, *cap, pro);
            }
            Op::RmsNorm { x, y, w, rows, n, eps } => {
                self.enc_rms(enc, *x, *y, *w, *rows, *n, *eps);
            }
            Op::Rope { v, fr, heads, hd } => {
                self.enc_rope(enc, *v, *fr, *heads, *hd, pos);
            }
            Op::Attn { q, k, v, layer, out, heads, hd, kvh, win, scale, prep, sinks } => {
                self.enc_attn(enc, *q, *k, *v, kv, *layer, *out, *heads, *hd, *kvh, *win, *scale, prep, sinks, pos);
            }
            Op::Chain { ba, bx, bh, wpa, wff, n, eps } => {
                self.enc_chain(enc, *ba, *bx, *bh, *wpa, *wff, *n, *eps);
            }
            Op::Tail { bf, bx, wpf, n, eps, los } => {
                self.enc_tail(enc, *bf, *bx, *wpf, *n, *eps, *los);
            }
            Op::TailNorm { bf, bx, bh, wpf, wnext, n, eps, los } => {
                self.enc_tail_norm(enc, *bf, *bx, *bh, *wpf, *wnext, *n, *eps, *los);
            }
            Op::Prep { q, k, v, layer, nq, nk, fr, heads, kvh, hd, swa, eps } => {
                self.enc_prep(enc, kv, *q, *k, *v, *layer, *nq, *nk, *fr, *heads, *kvh, *hd, *swa, *eps, pos);
            }
            Op::Act { g, u, o, n } => self.enc_act(enc, *g, *u, *o, *n),
            Op::Add { x, a, n } => self.enc_add(enc, *x, *a, *n),
            Op::Adds { x, f, n, s } => self.enc_adds(enc, *x, *f, *n, *s),
            Op::Copy { src, dst, n, dst_per_pos } => {
                self.enc_copy(enc, kv, *src, *dst, *n, pos * dst_per_pos);
            }
            Op::Softcap { v, n, cap } => self.enc_softcap(enc, *v, *n, *cap),
            Op::MatvecMlx { w, s, b, buf, x, y, inn, out } => {
                self.enc_matvec_mlx(enc, w, s, b, *buf, *x, *y, *inn, *out);
            }
            Op::MatvecMlxB { w, s, b, buf, x, y, inn, out, k } => {
                self.enc_matvec_mlx_b(enc, w, s, b, *buf, *x, *y, *inn, *out, *k);
            }
            Op::KeelDual { x, gw, gs, gb, uw, us, ub, o, inn, out } => {
                self.enc_keel_dual(enc, gw, gs, gb, uw, us, ub, *x, *o, *inn, *out);
            }
            Op::KeelMlp { x, w_norm, gw, gs, uw, us, o, inn, out } => {
                self.enc_keel_mlp(enc, gw, gs, uw, us, w_norm, *x, *o, *inn, *out);
            }
            Op::DeltaStepB { qkv, z, a, b, out, state_off, conv_w, a_log, dt_bias, norm_w, k_heads, v_heads, lin_dim, k } => {
                let conv_dim = (2 * k_heads + v_heads) * lin_dim;
                let vdim = v_heads * lin_dim;
                for j in 0..*k {
                    let jj = j as u64;
                    self.enc_delta(
                        enc,
                        qkv + jj * conv_dim as u64 * 4,
                        z + jj * vdim as u64 * 4,
                        a + jj * *v_heads as u64 * 4,
                        b + jj * *v_heads as u64 * 4,
                        out + jj * vdim as u64 * 4,
                        *state_off,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        *k_heads,
                        *v_heads,
                        *lin_dim,
                    );
                }
            }
            Op::HeadPrepB { qp, q, gate, kk, vv, layer, nq, nk, fr, heads, kvh, hd, eps, k } => {
                let qdim = heads * hd;
                let kvdim = kvh * hd;
                for j in 0..*k {
                    let jj = j as u64;
                    self.enc_head_prep(
                        enc,
                        qp + jj * (2 * qdim) as u64 * 4,
                        q + jj * qdim as u64 * 4,
                        gate + jj * qdim as u64 * 4,
                        kk + jj * kvdim as u64 * 4,
                        vv + jj * kvdim as u64 * 4,
                        kv,
                        *layer,
                        nq,
                        nk,
                        fr,
                        *heads,
                        *kvh,
                        *hd,
                        *eps,
                        pos + j,
                    );
                }
            }
            Op::AttnB { q, out, layer, heads, hd, kvh, scale, k } => {
                self.enc_attn_b(enc, *q, kv, *layer, *out, *heads, *hd, *kvh, *scale, *k, pos);
            }
            Op::DeltaStep { qkv, z, a, b, out, state_off, conv_w, a_log, dt_bias, norm_w, k_heads, v_heads, lin_dim } => {
                self.enc_delta(enc, *qkv, *z, *a, *b, *out, *state_off, conv_w, a_log, dt_bias, norm_w, *k_heads, *v_heads, *lin_dim);
            }
            Op::HeadPrep { qp, q, gate, kk, vv, layer, nq, nk, fr, heads, kvh, hd, eps } => {
                self.enc_head_prep(enc, *qp, *q, *gate, *kk, *vv, kv, *layer, nq, nk, fr, *heads, *kvh, *hd, *eps, pos);
            }
            Op::GateMul { x, gate, n } => self.enc_small2(enc, 1, *x, *gate, 0, *n, 0.0),
            Op::SiluMul { g, u, o, n } => self.enc_small2(enc, 0, *g, *u, *o, *n, 0.0),
            Op::SiluMulOai { g, u, o, n } => self.enc_small2(enc, 5, *g, *u, *o, *n, 0.0),
            Op::ScaleSigmoid { x, logit, n } => self.enc_small2(enc, 2, *x, *logit, 0, *n, 0.0),
            Op::Fma { x, f, n, s } => self.enc_small2(enc, 3, *x, *f, 0, *n, *s),
            Op::Zero { x, n } => self.enc_small2(enc, 4, *x, 0, 0, *n, 0.0),
            Op::StdPrep { q, k, v, layer, nq, nk, fr, heads, kvh, hd, rope_dim, rope_neox, eps } => {
                self.enc_std_prep(enc, kv, *q, *k, *v, *layer, *nq, *nk, *fr, *heads, *kvh, *hd, *rope_dim, *rope_neox, *eps, pos);
            }
            Op::ResNorm { bf, bx, bh, wnext, n, eps } => {
                self.enc_res_norm(enc, *bf, *bx, *bh, *wnext, *n, *eps);
            }
            Op::AddBias { v, b, n } => {
                self.enc_add_bias(enc, *v, *b, *n);
            }
            Op::DeltaStepX { qkv, z, a, b, out, state_off, conv_w, ssm_a, dt_bias, norm_w, k_heads, v_heads, lin_dim, conv_kernel, eps, sigmoid_gate, tiled } => {
                self.enc_delta_x(enc, *qkv, *z, *a, *b, *out, *state_off, conv_w, ssm_a, dt_bias, norm_w, *k_heads, *v_heads, *lin_dim, *conv_kernel, *eps, *sigmoid_gate, *tiled);
            }
            Op::DeltaStepXB { qkv, z, a, b, out, state_off, conv_w, ssm_a, dt_bias, norm_w, k_heads, v_heads, lin_dim, conv_kernel, eps, sigmoid_gate, tiled, k } => {
                if *lin_dim == 128 && *conv_kernel <= 9 && std::env::var("UNDERKEEL_DELTA_SEQ").map_or(true, |v| v == "0") {
                    self.enc_delta_x_b(enc, *qkv, *z, *a, *b, *out, *state_off, conv_w, ssm_a, dt_bias, norm_w, *k_heads, *v_heads, *lin_dim, *conv_kernel, *eps, *sigmoid_gate, *tiled, *k);
                } else {
                    let conv_dim = (2 * k_heads + v_heads) * lin_dim;
                    let vdim = v_heads * lin_dim;
                    let row_qkv = (conv_dim + vdim) as u64 * 4;
                    for j in 0..*k {
                        let jj = j as u64;
                        self.enc_delta_x(
                            enc,
                            qkv + jj * row_qkv,
                            z + jj * row_qkv,
                            a + jj * (2 * v_heads) as u64 * 4,
                            b + jj * (2 * v_heads) as u64 * 4,
                            out + jj * vdim as u64 * 4,
                            *state_off,
                            conv_w,
                            ssm_a,
                            dt_bias,
                            norm_w,
                            *k_heads,
                            *v_heads,
                            *lin_dim,
                            *conv_kernel,
                            *eps,
                            *sigmoid_gate,
                            *tiled,
                        );
                    }
                }
            }
            Op::HeadPrepXB { qp, q, gate, kk, vv, layer, q_norm, k_norm, fr, heads, kvh, hd, rope_dim, eps, k } => {
                self.enc_head_prep_x_b(enc, *qp, *q, *gate, *kk, *vv, kv, *layer, q_norm, k_norm, fr, *heads, *kvh, *hd, *rope_dim, *eps, pos, *k);
            }
            Op::HcMixLoB { li, lo, inject, low_rank, streams, rows } => {
                self.enc_hc_lo_b(enc, *li, *lo, *inject, *low_rank, *streams, *rows);
            }
            Op::HcMixMeanB { xn, gate, out, hidden, streams, rows } => {
                self.enc_hc_mean_b(enc, *xn, *gate, *out, *hidden, *streams, *rows);
            }
            Op::HcCombineB { res, out, inject, hidden, streams, rows } => {
                self.enc_hc_combine_b(enc, *res, *out, *inject, *hidden, *streams, *rows);
            }
            Op::StreamEmbedXB { emb, res, hidden, streams, rows } => {
                self.enc_stream_embed_b(enc, *emb, *res, *hidden, *streams, *rows);
            }
            Op::StreamTranspose { x, y, hidden, streams, rows } => {
                self.enc_stream_transpose(enc, *x, *y, *hidden, *streams, *rows);
            }
            Op::StreamTransposePm { x, y, hidden, streams, rows } => {
                self.enc_stream_transpose_pm(enc, *x, *y, *hidden, *streams, *rows);
            }
            Op::PleGateB { key, query, value, gated, hidden, streams, rows } => {
                self.enc_ple_gate_b(enc, *key, *query, *value, *gated, *hidden, *streams, *rows);
            }
            Op::PleConvB { normed, gated, res, state_off, conv_w, channels, kernel, dilation, hidden, rows } => {
                self.enc_ple_conv_b(enc, *normed, *gated, *res, *state_off, conv_w, *channels, *kernel, *dilation, *hidden, *rows);
            }
            Op::NormRopeB { x, w, fr, heads, n, rope_dim, eps, rows } => {
                self.enc_norm_rope_b(enc, *x, w, fr, *heads, *n, *rope_dim, *eps, *rows, pos);
            }
            Op::ScaleRows { x, f, n, rows } => {
                self.enc_scale_rows(enc, *x, *f, *n, *rows);
            }
            Op::GroupedRmsNorm { x, y, w, streams, rows, n, eps } => {
                self.enc_grouped_rms(enc, *x, *y, w, *streams, *rows, *n, *eps);
            }
            Op::FmaScaled { x, f, s, n, rows } => {
                self.enc_fma_scaled(enc, *x, *f, *s, *n, *rows);
            }
            Op::RouteTopk { logits, cur, gate_inp, ids, gather_idx, slotrow, scales, sg, n_expert, topk, floor, hidden } => {
                self.enc_route_topk(enc, *logits, *cur, *gate_inp, *ids, *gather_idx, *slotrow, *scales, *sg, *n_expert, *topk, *floor, *hidden);
            }
            Op::MoeGrouped { gate, up, down, x, ids, gather_idx, slotrow, scales, gx, gg, gu, gm, go, out, hidden, eff, topk } => {
                self.enc_moe_grouped(enc, gate, up, down, *x, *ids, *gather_idx, *slotrow, *scales, *gx, *gg, *gu, *gm, *go, *out, *hidden, *eff, *topk);
            }
            Op::RouteMoeGrouped { logits, cur, gate_inp, gate, up, down, x, ids, gather_idx, slotrow, scales, sg, gx, gg, gu, gm, go, out, n_expert, topk, floor, hidden, eff } => {
                self.enc_route_moe_grouped(enc, gate, up, down, *logits, *cur, *gate_inp, *x, *ids, *gather_idx, *slotrow, *scales, *sg, *gx, *gg, *gu, *gm, *go, *out, *n_expert, *topk, *floor, *hidden, *eff);
            }
            Op::HcMixLo { li, lo, inject, low_rank, streams } => {
                self.enc_hc_lo(enc, *li, *lo, *inject, *low_rank, *streams);
            }
            Op::HcMixMean { xn, gate, out, hidden, streams } => {
                self.enc_hc_mean(enc, *xn, *gate, *out, *hidden, *streams);
            }
            Op::HcCombine { res, out, inject, hidden, streams } => {
                self.enc_hc_combine(enc, *res, *out, *inject, *hidden, *streams);
            }
            Op::PleGate { key, query, value, gated, hidden, streams } => {
                self.enc_ple_gate(enc, *key, *query, *value, *gated, *hidden, *streams);
            }
            Op::PleConv { normed, gated, res, state_off, conv_w, channels, kernel, dilation } => {
                self.enc_ple_conv(enc, *normed, *gated, *res, *state_off, conv_w, *channels, *kernel, *dilation);
            }
            Op::NormRope { x, w, fr, heads, n, rope_dim, eps } => {
                self.enc_norm_rope(enc, *x, w, fr, *heads, *n, *rope_dim, *eps, pos);
            }
            Op::HeadPrepX { qp, q, gate, kk, vv, layer, q_norm, k_norm, fr, heads, kvh, hd, rope_dim, eps } => {
                self.enc_head_prep_x(enc, *qp, *q, *gate, *kk, *vv, kv, *layer, q_norm, k_norm, fr, *heads, *kvh, *hd, *rope_dim, *eps, pos);
            }
            Op::AttnGather { q, layer, out, heads, hd, kvh, scale, idx, n_idx } => {
                self.enc_attn_gather(enc, *q, kv, *layer, *out, *heads, *hd, *kvh, *scale, *idx, *n_idx);
            }
            Op::StreamEmbedX { emb, res, hidden, streams } => {
                self.enc_stream_embed(enc, *emb, *res, *hidden, *streams);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_std_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        kv: &KvState,
        q: Act,
        k: Act,
        v: Act,
        layer: usize,
        nq: Option<TensorRef>,
        nk: Option<TensorRef>,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        rope_dim: usize,
        rope_neox: bool,
        eps: f32,
        pos: usize,
    ) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct StdPrepP {
            hd: u32, heads: u32, kvh: u32, qkv_dim: u32,
            pos: u32, has_nq: u32, has_nk: u32, rope_neox: u32,
            eps: f32, q_stride: u32, k_stride: u32, v_stride: u32,
            pos_offs: u32, rope_hf: u32,
        }
        let prm = StdPrepP {
            hd: hd as u32,
            heads: heads as u32,
            kvh: kvh as u32,
            qkv_dim: (kvh * hd) as u32,
            pos: pos as u32,
            has_nq: nq.is_some() as u32,
            has_nk: nk.is_some() as u32,
            rope_neox: rope_neox as u32,
            eps,
            q_stride: (heads * hd) as u32,
            k_stride: (kvh * hd) as u32,
            v_stride: (kvh * hd) as u32,
            pos_offs: 0,
            rope_hf: (rope_dim.min(hd) / 2) as u32,
        };
        let pipe = match kv.kv_fmt {
            KvFmt::F32 => self.pipes.std_prep.as_ref().unwrap(),
            KvFmt::F16 => self.pipes.std_prep_f16.as_ref().unwrap(),
            KvFmt::Q8_0 => self.pipes.std_prep_q8.as_ref().unwrap(),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(act), q);
        enc.set_buffer(1, Some(act), k);
        enc.set_buffer(2, Some(act), v);
        enc.set_buffer(3, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(4, Some(kvbuf), kv.v_off[layer]);
        match nq {
            Some(wr) => enc.set_buffer(5, Some(arena), wr.off),
            None => enc.set_buffer(5, Some(act), 0),
        }
        match nk {
            Some(wr) => enc.set_buffer(6, Some(arena), wr.off),
            None => enc.set_buffer(6, Some(act), 0),
        }
        enc.set_buffer(7, Some(arena), fr.off);
        enc.set_bytes(8, std::mem::size_of::<StdPrepP>() as u64, &prm as *const _ as *const _);
        let nt = if hd <= 128 { 128 } else { 256 };
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: 1, depth: 1 },
            MTLSize { width: nt as u64, height: 1, depth: 1 },
        );
    }

    fn enc_res_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        bf: Act,
        bx: Act,
        bh: Act,
        wnext: TensorRef,
        n: usize,
        eps: f32,
    ) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        #[repr(C)]
        struct P { n: u32, eps: f32 }
        let prm = P { n: n as u32, eps };
        enc.set_compute_pipeline_state(self.pipes.res_norm.as_ref().unwrap());
        enc.set_buffer(0, Some(act), bf);
        enc.set_buffer(1, Some(act), bx);
        enc.set_buffer(2, Some(act), bh);
        enc.set_buffer(3, Some(arena), wnext.off);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    // ---- Q4-D stage 6 encoders (MSL_Q4X) ----

    fn enc_hc_lo(&self, enc: &ComputeCommandEncoderRef, li: Act, lo: Act, inject: Option<Act>, low_rank: u32, streams: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { lr: u32, streams: u32, inv: f32, has_inj: u32 }
        let prm = P { lr: low_rank, streams, inv: 1.0 / streams as f32, has_inj: inject.is_some() as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_hc_lo"));
        enc.set_buffer(0, Some(act), li);
        enc.set_buffer(1, Some(act), lo);
        enc.set_buffer(2, Some(act), inject.unwrap_or(lo));
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (low_rank + streams) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_hc_mean(&self, enc: &ComputeCommandEncoderRef, xn: Act, gate: Act, out: Act, hidden: u32, streams: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32, inv: f32 }
        let prm = P { hidden, streams, inv: 1.0 / streams as f32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_hc_mean"));
        enc.set_buffer(0, Some(act), xn);
        enc.set_buffer(1, Some(act), gate);
        enc.set_buffer(2, Some(act), out);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: hidden as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_hc_combine(&self, enc: &ComputeCommandEncoderRef, res: Act, out: Act, inject: Act, hidden: u32, streams: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32 }
        let prm = P { hidden, streams };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_hc_combine"));
        enc.set_buffer(0, Some(act), res);
        enc.set_buffer(1, Some(act), out);
        enc.set_buffer(2, Some(act), inject);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * streams) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_stream_embed(&self, enc: &ComputeCommandEncoderRef, emb: Act, res: Act, hidden: u32, streams: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32 }
        let prm = P { hidden, streams };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_stream_embed"));
        enc.set_buffer(0, Some(act), emb);
        enc.set_buffer(1, Some(act), res);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * streams) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_ple_gate(&self, enc: &ComputeCommandEncoderRef, key: Act, query: Act, value: Act, gated: Act, hidden: u32, streams: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32 }
        let prm = P { hidden };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_ple_gate"));
        enc.set_buffer(0, Some(act), key);
        enc.set_buffer(1, Some(act), query);
        enc.set_buffer(2, Some(act), value);
        enc.set_buffer(3, Some(act), gated);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: streams as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_ple_conv(&self, enc: &ComputeCommandEncoderRef, normed: Act, gated: Act, res: Act, state_off: u64, conv_w: &TensorRef, channels: u32, kernel: u32, dilation: u32) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let state = self.state_buf.as_ref().expect("state buffer");
        #[repr(C)]
        struct P { ch: u32, kern: u32, dil: u32, hist: u32 }
        let prm = P { ch: channels, kern: kernel, dil: dilation, hist: (kernel - 1) * dilation };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_ple_conv"));
        enc.set_buffer(0, Some(act), normed);
        enc.set_buffer(1, Some(act), gated);
        enc.set_buffer(2, Some(act), res);
        enc.set_buffer(3, Some(state), state_off);
        enc.set_buffer(4, Some(arena), conv_w.off);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: channels as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_delta_x(&self, enc: &ComputeCommandEncoderRef, qkv: Act, z: Act, a: Act, b: Act, out: Act, state_off: u64, conv_w: &TensorRef, ssm_a: &TensorRef, dt_bias: &TensorRef, norm_w: &TensorRef, k_heads: u32, v_heads: u32, lin_dim: u32, conv_kernel: u32, eps: f32, sigmoid_gate: bool, tiled: bool) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let state = self.state_buf.as_ref().expect("state buffer");
        let conv_dim = (2 * k_heads + v_heads) * lin_dim;
        // 1. causal conv over the qkv stream (in place, silu).
        #[repr(C)]
        struct CP { conv_dim: u32, kern: u32 }
        let cp = CP { conv_dim, kern: conv_kernel };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_conv"));
        enc.set_buffer(0, Some(act), qkv);
        enc.set_buffer(1, Some(state), state_off);
        enc.set_buffer(2, Some(arena), conv_w.off);
        enc.set_bytes(3, std::mem::size_of::<CP>() as u64, &cp as *const CP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: conv_dim as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        // 2. L2 norms of q and k (q also scaled by 1/sqrt(lin_dim)).
        #[repr(C)]
        struct NP { k_heads: u32, lin_dim: u32, eps: f32 }
        let np = NP { k_heads, lin_dim, eps };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_norm_qk"));
        enc.set_buffer(0, Some(act), qkv);
        enc.set_bytes(1, std::mem::size_of::<NP>() as u64, &np as *const NP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (2 * k_heads) as u64, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        // 3. the recurrent step proper.
        if lin_dim == 128 && std::env::var("UNDERKEEL_DELTA_SEQ").map_or(true, |v| v == "0") {
            let vdim = v_heads * lin_dim;
            #[repr(C)]
            struct SPB { state_off: u64, k_base: u32, v_base: u32, nk: u32, ratio: u32, lin_dim: u32, tiled: u32, k: u32, row_qkv: u32, ba_stride: u32, vdim: u32 }
            let sp = SPB {
                state_off: ((conv_kernel - 1) * conv_dim) as u64,
                k_base: k_heads * lin_dim,
                v_base: 2 * k_heads * lin_dim,
                nk: k_heads,
                ratio: if k_heads > 0 { v_heads / k_heads } else { 1 },
                lin_dim,
                tiled: tiled as u32,
                k: 1,
                row_qkv: conv_dim + vdim,
                ba_stride: 2 * v_heads,
                vdim,
            };
            enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_step_b128"));
            enc.set_buffer(0, Some(act), qkv);
            enc.set_buffer(1, Some(act), a);
            enc.set_buffer(2, Some(act), b);
            enc.set_buffer(3, Some(state), state_off);
            enc.set_buffer(4, Some(arena), ssm_a.off);
            enc.set_buffer(5, Some(arena), dt_bias.off);
            enc.set_buffer(6, Some(act), out);
            enc.set_bytes(7, std::mem::size_of::<SPB>() as u64, &sp as *const SPB as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: (vdim as u64).div_ceil(4), height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
        } else {
            #[repr(C)]
            struct SP { state_off: u64, k_base: u32, v_base: u32, nk: u32, ratio: u32, lin_dim: u32, tiled: u32 }
            let sp = SP {
                state_off: ((conv_kernel - 1) * conv_dim) as u64,
                k_base: k_heads * lin_dim,
                v_base: 2 * k_heads * lin_dim,
                nk: k_heads,
                ratio: if k_heads > 0 { v_heads / k_heads } else { 1 },
                lin_dim,
                tiled: tiled as u32,
            };
            enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_step"));
            enc.set_buffer(0, Some(act), qkv);
            enc.set_buffer(1, Some(act), a);
            enc.set_buffer(2, Some(act), b);
            enc.set_buffer(3, Some(state), state_off);
            enc.set_buffer(4, Some(arena), ssm_a.off);
            enc.set_buffer(5, Some(arena), dt_bias.off);
            enc.set_buffer(6, Some(act), out);
            enc.set_bytes(7, std::mem::size_of::<SP>() as u64, &sp as *const SP as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: (v_heads * lin_dim) as u64, height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
        }
        // 4. gated RMS norm over the step output.
        #[repr(C)]
        struct GP { lin_dim: u32, eps: f32, sigmoid_gate: u32 }
        let gp = GP { lin_dim, eps, sigmoid_gate: sigmoid_gate as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_gnorm"));
        enc.set_buffer(0, Some(act), out);
        enc.set_buffer(1, Some(act), z);
        enc.set_buffer(2, Some(arena), norm_w.off);
        enc.set_bytes(3, std::mem::size_of::<GP>() as u64, &gp as *const GP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: v_heads as u64, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    fn enc_norm_rope(&self, enc: &ComputeCommandEncoderRef, x: Act, w: &TensorRef, fr: &TensorRef, heads: u32, n: u32, rope_dim: u32, eps: f32, pos: usize) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        #[repr(C)]
        struct P { n: u32, rope_dim: u32, eps: f32, pos: u32 }
        let prm = P { n, rope_dim, eps, pos: pos as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_norm_rope"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(arena), w.off);
        enc.set_buffer(2, Some(arena), fr.off);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: heads as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_head_prep_x(&self, enc: &ComputeCommandEncoderRef, qp: Act, q: Act, gate: Act, kk: Act, vv: Act, kv: &KvState, layer: usize, q_norm: &TensorRef, k_norm: &TensorRef, fr: &TensorRef, heads: u32, kvh: u32, hd: u32, rope_dim: u32, eps: f32, pos: usize) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct P { pos: u32, heads: u32, kvh: u32, hd: u32, qkv_dim: u32, eps: f32, rope_dim: u32 }
        let prm = P { pos: pos as u32, heads, kvh, hd, qkv_dim: kvh * hd, eps, rope_dim };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_head_prep"));
        enc.set_buffer(0, Some(act), qp);
        enc.set_buffer(1, Some(act), q);
        enc.set_buffer(2, Some(act), gate);
        enc.set_buffer(3, Some(act), kk);
        enc.set_buffer(4, Some(act), vv);
        enc.set_buffer(5, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(6, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(7, Some(arena), q_norm.off);
        enc.set_buffer(8, Some(arena), k_norm.off);
        enc.set_buffer(9, Some(arena), fr.off);
        enc.set_bytes(10, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_delta_x_b(&self, enc: &ComputeCommandEncoderRef, qkv: Act, z: Act, a: Act, b: Act, out: Act, state_off: u64, conv_w: &TensorRef, ssm_a: &TensorRef, dt_bias: &TensorRef, norm_w: &TensorRef, k_heads: u32, v_heads: u32, lin_dim: u32, conv_kernel: u32, eps: f32, sigmoid_gate: bool, tiled: bool, k: u32) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let state = self.state_buf.as_ref().expect("state buffer");
        let conv_dim = (2 * k_heads + v_heads) * lin_dim;
        let vdim = v_heads * lin_dim;
        let row_qkv = conv_dim + vdim;
        // 1. batched causal conv over all k rows in registers.
        #[repr(C)]
        struct CBP { conv_dim: u32, kern: u32, k: u32, row_qkv: u32 }
        let cp = CBP { conv_dim, kern: conv_kernel, k, row_qkv };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_conv_b"));
        enc.set_buffer(0, Some(act), qkv);
        enc.set_buffer(1, Some(state), state_off);
        enc.set_buffer(2, Some(arena), conv_w.off);
        enc.set_bytes(3, std::mem::size_of::<CBP>() as u64, &cp as *const CBP as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: conv_dim as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        // 2. batched L2 norms of q and k over all k rows.
        #[repr(C)]
        struct NBP { k_heads: u32, lin_dim: u32, eps: f32, row_qkv: u32 }
        let np = NBP { k_heads, lin_dim, eps, row_qkv };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_norm_qk_b"));
        enc.set_buffer(0, Some(act), qkv);
        enc.set_bytes(1, std::mem::size_of::<NBP>() as u64, &np as *const NBP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (2 * k_heads) as u64, height: k as u64, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        // 3. register-resident chunked recurrence (loads S once, steps k tokens, stores S once).
        #[repr(C)]
        struct SPB { state_off: u64, k_base: u32, v_base: u32, nk: u32, ratio: u32, lin_dim: u32, tiled: u32, k: u32, row_qkv: u32, ba_stride: u32, vdim: u32 }
        let sp = SPB {
            state_off: ((conv_kernel - 1) * conv_dim) as u64,
            k_base: k_heads * lin_dim,
            v_base: 2 * k_heads * lin_dim,
            nk: k_heads,
            ratio: if k_heads > 0 { v_heads / k_heads } else { 1 },
            lin_dim,
            tiled: tiled as u32,
            k,
            row_qkv,
            ba_stride: 2 * v_heads,
            vdim,
        };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_step_b128"));
        enc.set_buffer(0, Some(act), qkv);
        enc.set_buffer(1, Some(act), a);
        enc.set_buffer(2, Some(act), b);
        enc.set_buffer(3, Some(state), state_off);
        enc.set_buffer(4, Some(arena), ssm_a.off);
        enc.set_buffer(5, Some(arena), dt_bias.off);
        enc.set_buffer(6, Some(act), out);
        enc.set_bytes(7, std::mem::size_of::<SPB>() as u64, &sp as *const SPB as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (vdim as u64).div_ceil(4), height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        // 4. batched gated RMS norm over all k rows.
        #[repr(C)]
        struct GBP { lin_dim: u32, eps: f32, sigmoid_gate: u32, row_qkv: u32, vdim: u32 }
        let gp = GBP { lin_dim, eps, sigmoid_gate: sigmoid_gate as u32, row_qkv, vdim };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_delta_gnorm_b"));
        enc.set_buffer(0, Some(act), out);
        enc.set_buffer(1, Some(act), z);
        enc.set_buffer(2, Some(arena), norm_w.off);
        enc.set_bytes(3, std::mem::size_of::<GBP>() as u64, &gp as *const GBP as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: v_heads as u64, height: k as u64, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_head_prep_x_b(&self, enc: &ComputeCommandEncoderRef, qp: Act, q: Act, gate: Act, kk: Act, vv: Act, kv: &KvState, layer: usize, q_norm: &TensorRef, k_norm: &TensorRef, fr: &TensorRef, heads: u32, kvh: u32, hd: u32, rope_dim: u32, eps: f32, pos0: usize, k: u32) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct P { pos0: u32, heads: u32, kvh: u32, hd: u32, qkv_dim: u32, eps: f32, rope_dim: u32 }
        let prm = P { pos0: pos0 as u32, heads, kvh, hd, qkv_dim: kvh * hd, eps, rope_dim };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_head_prep_b"));
        enc.set_buffer(0, Some(act), qp);
        enc.set_buffer(1, Some(act), q);
        enc.set_buffer(2, Some(act), gate);
        enc.set_buffer(3, Some(act), kk);
        enc.set_buffer(4, Some(act), vv);
        enc.set_buffer(5, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(6, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(7, Some(arena), q_norm.off);
        enc.set_buffer(8, Some(arena), k_norm.off);
        enc.set_buffer(9, Some(arena), fr.off);
        enc.set_bytes(10, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: k as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_grouped_rms(&self, enc: &ComputeCommandEncoderRef, x: Act, y: Act, w: &TensorRef, streams: u32, rows: u32, n: u32, eps: f32) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        #[repr(C)]
        struct P { n: u32, eps: f32, rows: u32 }
        let prm = P { n, eps, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_grouped_rms"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), y);
        enc.set_buffer(2, Some(arena), w.off);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: streams as u64, height: rows as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_fma_scaled(&self, enc: &ComputeCommandEncoderRef, x: Act, f: Act, s: Act, n: usize, rows: usize) {
        let act = self.act.as_ref().expect("act arena");
        let total = (rows * n) as u32;
        #[repr(C)]
        struct P { n: u32, total: u32 }
        let prm = P { n: n as u32, total };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_fma_scaled"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), f);
        enc.set_buffer(2, Some(act), s);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: total as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Exact FP32 tiled GEMM: Y[m][n] = X[m][k] * W[n][k]^T (W in weight arena).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_f32_gemm_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        x: Act,
        y: Act,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { m: u32, n: u32, k: u32 }
        let prm = P { m: m as u32, n: n as u32, k: k as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_f32_gemm_b"));
        enc.set_buffer(0, Some(arena), w_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: n.div_ceil(32) as u64, height: m.div_ceil(32) as u64, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Exact FP32 tiled GEMM for BF16 weights: Y[m][n] = X[m][k] * BF16(W[n][k])^T.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bf16_gemm_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        x: Act,
        y: Act,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { m: u32, n: u32, k: u32 }
        let prm = P { m: m as u32, n: n as u32, k: k as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_bf16_gemm_b"));
        enc.set_buffer(0, Some(arena), w_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: n.div_ceil(32) as u64, height: m.div_ceil(32) as u64, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Exact FP32 tiled GEMM for Q8_0 weights (k % 32 == 0): Y[m][n] = X[m][k] * Q8_0(W[n][k])^T.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q8_0_gemm_f32_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        x: Act,
        y: Act,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { m: u32, n: u32, k: u32 }
        let prm = P { m: m as u32, n: n as u32, k: k as u32 };
        if m >= 48 && n >= 64 {
            enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_q8_0_gemm_f32_b64"));
            enc.set_buffer(0, Some(arena), w_off);
            enc.set_buffer(1, Some(act), x);
            enc.set_buffer(2, Some(act), y);
            enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: n.div_ceil(64) as u64, height: m.div_ceil(64) as u64, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        } else {
            enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_q8_0_gemm_f32_b"));
            enc.set_buffer(0, Some(arena), w_off);
            enc.set_buffer(1, Some(act), x);
            enc.set_buffer(2, Some(act), y);
            enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: n.div_ceil(32) as u64, height: m.div_ceil(32) as u64, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
        }
    }

    /// Exact FP32 grouped Q4_K expert GEMM (BM_tok=16, BN_out=32, BK=32) using simdgroup_float8x8.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_grouped_f32(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        groups_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        ngroups: usize,
        max_cnt: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let stride = (rows as u64) * ((cols as u64) / 256) * 144;
        #[repr(C)]
        struct P { rows: u32, cols: u32, stride: u64 }
        let prm = P { rows: rows as u32, cols: cols as u32, stride };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_q4k_grouped_f32"));
        enc.set_buffer(0, Some(arena), w_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), groups_off);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows.div_ceil(32) as u64, height: max_cnt.div_ceil(16) as u64, depth: ngroups as u64 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Exact FP32 fused Gate+Up+SiLU grouped Q4_K expert GEMM (BM_tok=16, BN_out=32, BK=32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4k_grouped_dual_f32(
        &self,
        enc: &ComputeCommandEncoderRef,
        wg_off: u64,
        wu_off: u64,
        groups_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        ngroups: usize,
        max_cnt: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let stride = (rows as u64) * ((cols as u64) / 256) * 144;
        #[repr(C)]
        struct P { rows: u32, cols: u32, stride: u64 }
        let prm = P { rows: rows as u32, cols: cols as u32, stride };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_q4k_grouped_dual_f32"));
        enc.set_buffer(0, Some(arena), wg_off);
        enc.set_buffer(1, Some(arena), wu_off);
        enc.set_buffer(2, Some(act), x);
        enc.set_buffer(3, Some(act), y);
        enc.set_buffer(4, Some(act), groups_off);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows.div_ceil(32) as u64, height: max_cnt.div_ceil(16) as u64, depth: ngroups as u64 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Batched exact FP32 router softmax + top-k + renorm on GPU (n_expert <= 256, topk <= 16).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q4x_route_topk_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        logits: Act,
        ids_out: Act,
        scales_out: Act,
        t: usize,
        n_expert: usize,
        topk: usize,
        floor: f32,
    ) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { t: u32, n_expert: u32, topk: u32, floor: f32 }
        let prm = P { t: t as u32, n_expert: n_expert as u32, topk: topk as u32, floor };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_route_topk_b"));
        enc.set_buffer(0, Some(act), logits);
        enc.set_buffer(1, Some(act), ids_out);
        enc.set_buffer(2, Some(act), scales_out);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: t.div_ceil(4) as u64, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Flat-tile FP16-MMA fused Gate+Up+SiLU Q4_K expert GEMM (BM_tok=32, BN_out=64, BK=32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_q4k_tile32_dual_f16mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        wg_off: u64,
        wu_off: u64,
        tiles_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        ntiles: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let stride = (rows as u64) * ((cols as u64) / 256) * 144;
        #[repr(C)]
        struct P { rows: u32, cols: u32, stride: u64 }
        let prm = P { rows: rows as u32, cols: cols as u32, stride };
        enc.set_compute_pipeline_state(&self.q4x_pipe("moe_q4k_tile32_dual_f16mma"));
        enc.set_buffer(0, Some(arena), wg_off);
        enc.set_buffer(1, Some(arena), wu_off);
        enc.set_buffer(2, Some(act), x);
        enc.set_buffer(3, Some(act), y);
        enc.set_buffer(4, Some(act), tiles_off);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows.div_ceil(64) as u64, height: ntiles as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Flat-tile FP16-MMA single Q4_K or Q6_K expert GEMM (BM_tok=32, BN_out=64, BK=32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_moe_tile32_f16mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: TensorRef,
        tiles_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        ntiles: usize,
    ) -> bool {
        let (fn_name, bpb) = match w.fmt {
            Fmt::Q4_K if cols % 256 == 0 => ("moe_q4k_tile32_f16mma", 144u64),
            Fmt::Q6_K if cols % 256 == 0 => ("moe_q6k_tile32_f16mma", 210u64),
            _ => return false,
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let stride = (rows as u64) * ((cols as u64) / 256) * bpb;
        #[repr(C)]
        struct P { rows: u32, cols: u32, stride: u64 }
        let prm = P { rows: rows as u32, cols: cols as u32, stride };
        enc.set_compute_pipeline_state(&self.q4x_pipe(fn_name));
        enc.set_buffer(0, Some(arena), w.off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), tiles_off);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows.div_ceil(64) as u64, height: ntiles as u64, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    /// Batched shared-expert gate on GPU: out[t] = sigmoid(dot(cur[t], gate_inp)).
    pub(crate) fn encode_shared_gate_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        cur: Act,
        gate_inp_off: u64,
        out: Act,
        hidden: usize,
        rows: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32 }
        let prm = P { hidden: hidden as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_shared_gate_b"));
        enc.set_buffer(0, Some(act), cur);
        enc.set_buffer(1, Some(arena), gate_inp_off);
        enc.set_buffer(2, Some(act), out);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    // ---- Q4-D stage 7 encoders (batched Q4X forms) ----

    fn enc_hc_lo_b(&self, enc: &ComputeCommandEncoderRef, li: Act, lo: Act, inject: Option<Act>, low_rank: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { lr: u32, streams: u32, inv: f32, has_inj: u32, rows: u32 }
        let prm = P { lr: low_rank, streams, inv: 1.0 / streams as f32, has_inj: inject.is_some() as u32, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_hc_lo_b"));
        enc.set_buffer(0, Some(act), li);
        enc.set_buffer(1, Some(act), lo);
        enc.set_buffer(2, Some(act), inject.unwrap_or(lo));
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: ((low_rank + streams) * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_hc_mean_b(&self, enc: &ComputeCommandEncoderRef, xn: Act, gate: Act, out: Act, hidden: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32, inv: f32, rows: u32 }
        let prm = P { hidden, streams, inv: 1.0 / streams as f32, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_hc_mean_b"));
        enc.set_buffer(0, Some(act), xn);
        enc.set_buffer(1, Some(act), gate);
        enc.set_buffer(2, Some(act), out);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_hc_combine_b(&self, enc: &ComputeCommandEncoderRef, res: Act, out: Act, inject: Act, hidden: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32, rows: u32 }
        let prm = P { hidden, streams, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_hc_combine_b"));
        enc.set_buffer(0, Some(act), res);
        enc.set_buffer(1, Some(act), out);
        enc.set_buffer(2, Some(act), inject);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * streams * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_stream_embed_b(&self, enc: &ComputeCommandEncoderRef, emb: Act, res: Act, hidden: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32, rows: u32 }
        let prm = P { hidden, streams, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_stream_embed_b"));
        enc.set_buffer(0, Some(act), emb);
        enc.set_buffer(1, Some(act), res);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * streams * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_stream_transpose_pm(&self, enc: &ComputeCommandEncoderRef, x: Act, y: Act, hidden: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32, rows: u32 }
        let prm = P { hidden, streams, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_stream_transpose_pm"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), y);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * streams * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Q4-D stage 8: Op::RouteTopk — device-side MoE routing
    /// (see the q4x_route_topk kernel). `gate_inp` is the
    /// shared-gate vector in the weight arena; None writes
    /// sg = 0.
    #[allow(clippy::too_many_arguments)]
    fn enc_route_topk(
        &self,
        enc: &ComputeCommandEncoderRef,
        logits: Act,
        cur: Act,
        gate_inp: Option<TensorRef>,
        ids: Act,
        gather_idx: Act,
        slotrow: Act,
        scales: Act,
        sg: Act,
        n_expert: u32,
        topk: u32,
        floor: f32,
        hidden: u32,
    ) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { n_expert: u32, topk: u32, floor: f32, hidden: u32, has_sg: u32 }
        let prm = P { n_expert, topk, floor, hidden, has_sg: u32::from(gate_inp.is_some()) };
        // Q4-D stage 9: UNDERKEEL_Q4_TOPK2=1 selects the
        // two-level selection kernel (bitwise-identical
        // outputs; see q4x_route_topk2). Default off until its
        // formal lands.
        let pipe_name = if std::env::var("UNDERKEEL_Q4_TOPK2").map_or(false, |v| v == "1") {
            "q4x_route_topk2"
        } else {
            "q4x_route_topk"
        };
        enc.set_compute_pipeline_state(&self.q4x_pipe(pipe_name));
        enc.set_buffer(0, Some(act), logits);
        enc.set_buffer(1, Some(act), cur);
        match gate_inp {
            Some(t) => {
                let arena = self.arena.as_ref().expect("weight arena");
                enc.set_buffer(2, Some(arena), t.off);
            }
            None => enc.set_buffer(2, Some(act), 0),
        }
        enc.set_buffer(3, Some(act), ids);
        enc.set_buffer(4, Some(act), gather_idx);
        enc.set_buffer(5, Some(act), slotrow);
        enc.set_buffer(6, Some(act), scales);
        enc.set_buffer(7, Some(act), sg);
        enc.set_bytes(8, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Q4-D stage 8: Op::MoeGrouped — the grouped expert stage
    /// over device routing buffers, composed from the same
    /// indexed kernels the batched prefill path uses.
    #[allow(clippy::too_many_arguments)]
    fn enc_moe_grouped(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate: &TensorRef,
        up: &TensorRef,
        down: &TensorRef,
        x: Act,
        ids: Act,
        _gather_idx: Act,
        slotrow: Act,
        scales: Act,
        _gx: Act,
        gg: Act,
        gu: Act,
        gm: Act,
        go: Act,
        out: Act,
        hidden: u32,
        eff: u32,
        topk: u32,
    ) {
        let (hidden, eff, topk) = (hidden as usize, eff as usize, topk as usize);
        // Batch-1 decode: every expert reads the same single source row `x`
        // (x_stride = 0), avoiding the redundant topk-way gather copy.
        match (gate.fmt, up.fmt) {
            (Fmt::Q4_K, Fmt::Q4_K) => {
                self.encode_q4k_dual_b(enc, gate.off, up.off, ids, x, gm, eff, hidden, topk, 0);
            }
            (Fmt::Q2K, Fmt::Q2K) => {
                self.encode_q2k_indexed(enc, gate.off, ids, x, gg, eff, hidden, topk, 0);
                self.encode_q2k_indexed(enc, up.off, ids, x, gu, eff, hidden, topk, 0);
                self.encode_silu_b(enc, gg, gu, gm, eff, topk);
            }
            _ => panic!("MoeGrouped: unsupported gate/up formats {:?}/{:?}", gate.fmt, up.fmt),
        }
        let nsg_rows = crate::keel::idx_nsg() * 4;
        if down.fmt == Fmt::Q4_K && hidden % nsg_rows == 0 && eff % 256 == 0 {
            self.encode_down_combine(enc, down.off, false, ids, scales, gm, out, hidden, eff, topk);
        } else {
            match down.fmt {
                Fmt::Q4_K => {
                    self.encode_q4k_indexed(enc, down.off, ids, gm, go, hidden, eff, topk, eff as u64);
                }
                Fmt::Q6_K => {
                    self.encode_q6k_indexed(enc, down.off, ids, gm, go, hidden, eff, topk, eff as u64, crate::keel::q6k_repack_enabled());
                }
                _ => panic!("MoeGrouped: unsupported down format {:?}", down.fmt),
            }
            self.encode_bcombine(enc, go, slotrow, scales, out, hidden, topk, 1);
        }
    }

    /// The MoeGrouped body after the gather: indexed
    /// gate+up, indexed down, weighted combine — driven
    /// entirely by the routing buffers (ids / slotrow /
    /// scales), however they were produced (Op::RouteTopk's
    /// kernel, or the fused q4x_gather_routed prologue).
    #[allow(clippy::too_many_arguments)]
    fn enc_moe_grouped_tail(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate: &TensorRef,
        up: &TensorRef,
        down: &TensorRef,
        ids: Act,
        slotrow: Act,
        scales: Act,
        gx: Act,
        gg: Act,
        gu: Act,
        gm: Act,
        go: Act,
        out: Act,
        hidden: usize,
        eff: usize,
        topk: usize,
    ) {
        match (gate.fmt, up.fmt) {
            (Fmt::Q4_K, Fmt::Q4_K) => {
                self.encode_q4k_dual_b(enc, gate.off, up.off, ids, gx, gm, eff, hidden, topk, hidden as u64);
            }
            (Fmt::Q2K, Fmt::Q2K) => {
                self.encode_q2k_indexed(enc, gate.off, ids, gx, gg, eff, hidden, topk, hidden as u64);
                self.encode_q2k_indexed(enc, up.off, ids, gx, gu, eff, hidden, topk, hidden as u64);
                self.encode_silu_b(enc, gg, gu, gm, eff, topk);
            }
            _ => panic!("MoeGrouped: unsupported gate/up formats {:?}/{:?}", gate.fmt, up.fmt),
        }
        match down.fmt {
            Fmt::Q4_K => {
                self.encode_q4k_indexed(enc, down.off, ids, gm, go, hidden, eff, topk, eff as u64);
            }
            Fmt::Q6_K => {
                self.encode_q6k_indexed(enc, down.off, ids, gm, go, hidden, eff, topk, eff as u64, crate::keel::q6k_repack_enabled());
            }
            _ => panic!("MoeGrouped: unsupported down format {:?}", down.fmt),
        }
        self.encode_bcombine(enc, go, slotrow, scales, out, hidden, topk, 1);
    }

    /// Q4-D stage 11: the fused routing + gather dispatch
    /// (see the q4x_gather_routed kernel): MoeGrouped's
    /// gather with RouteTopk's epilogue computed in
    /// registers by threadgroup 0's simdgroup 0. `gate_inp`
    /// is the shared-gate vector in the weight arena; None
    /// writes sg = 0.
    #[allow(clippy::too_many_arguments)]
    fn enc_gather_routed(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: Act,
        y: Act,
        logits: Act,
        cur: Act,
        gate_inp: Option<TensorRef>,
        ids: Act,
        gather_idx: Act,
        slotrow: Act,
        scales: Act,
        sg: Act,
        n_expert: u32,
        topk: u32,
        floor: f32,
        hidden: u32,
    ) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { n_expert: u32, topk: u32, floor: f32, hidden: u32, has_sg: u32 }
        let prm = P { n_expert, topk, floor, hidden, has_sg: u32::from(gate_inp.is_some()) };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_gather_routed"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), y);
        enc.set_buffer(2, Some(act), logits);
        enc.set_buffer(3, Some(act), cur);
        match gate_inp {
            Some(t) => {
                let arena = self.arena.as_ref().expect("weight arena");
                enc.set_buffer(4, Some(arena), t.off);
            }
            None => enc.set_buffer(4, Some(act), 0),
        }
        enc.set_buffer(5, Some(act), ids);
        enc.set_buffer(6, Some(act), gather_idx);
        enc.set_buffer(7, Some(act), slotrow);
        enc.set_buffer(8, Some(act), scales);
        enc.set_buffer(9, Some(act), sg);
        enc.set_bytes(10, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (topk * hidden) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Q4-D stage 11: Op::RouteMoeGrouped — the fused
    /// decode MoE stage: the routed gather, then the grouped
    /// tail MoeGrouped runs after its own gather.
    #[allow(clippy::too_many_arguments)]
    fn enc_route_moe_grouped(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate: &TensorRef,
        up: &TensorRef,
        down: &TensorRef,
        logits: Act,
        cur: Act,
        gate_inp: Option<TensorRef>,
        x: Act,
        ids: Act,
        gather_idx: Act,
        slotrow: Act,
        scales: Act,
        sg: Act,
        gx: Act,
        gg: Act,
        gu: Act,
        gm: Act,
        go: Act,
        out: Act,
        n_expert: u32,
        topk: u32,
        floor: f32,
        hidden: u32,
        eff: u32,
    ) {
        self.enc_gather_routed(enc, x, gx, logits, cur, gate_inp, ids, gather_idx, slotrow, scales, sg, n_expert, topk, floor, hidden);
        self.enc_moe_grouped_tail(enc, gate, up, down, ids, slotrow, scales, gx, gg, gu, gm, go, out, hidden as usize, eff as usize, topk as usize);
    }

    /// Q4-D stage 8: indexed Q2_K matvec pipe — the stock
    /// q2k_matvec_program MSL run through the same
    /// indexed_expert_msl transform as the Q4_K/Q6_K indexed
    /// family (84 B per 256-element block; threadgroups per
    /// slot from keel::q2k_grid).
    fn q2k_indexed_pipe(&self, rows: usize, cols: usize, x_stride: u64) -> ComputePipelineState {
        let key = (rows, cols, x_stride);
        if let Some(p) = self.keel_q2k_idx_pipes.borrow().get(&key) {
            return p.clone();
        }
        let src = crate::keel::q2k_matvec_program().msl_q2k(rows, cols);
        let stride = (rows * (cols / 256) * 84) as u64;
        let groups = crate::keel::q2k_grid(rows).0 as u64;
        let src = indexed_expert_msl(src, stride, rows as u64, x_stride, groups);
        let p = pipe(&self.device, &src, "keel_q2k_matvec_q2k").expect("keel q2k indexed pipeline");
        self.keel_q2k_idx_pipes.borrow_mut().insert(key, p.clone());
        p
    }

    /// Q4-D stage 8: indexed Q2_K matvec over `k` expert
    /// slots: y[slot] = W[ids[slot]] . x[slot], x rows
    /// `x_stride` floats apart. Mirrors encode_q4k_indexed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_q2k_indexed(
        &self,
        enc: &ComputeCommandEncoderRef,
        base_off: u64,
        ids_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        k: usize,
        x_stride: u64,
    ) {
        let p = self.q2k_indexed_pipe(rows, cols, x_stride);
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&p);
        enc.set_buffer(0, Some(arena), base_off);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_buffer(3, Some(act), ids_off);
        let (groups, threads) = crate::keel::q2k_grid(rows);
        enc.dispatch_thread_groups(
            MTLSize { width: (groups * k) as u64, height: 1, depth: 1 },
            MTLSize { width: threads as u64, height: 1, depth: 1 },
        );
    }

    /// Q4-D stage 8: does the grouped DIRECT_B pipe exist for
    /// this (format, shape)? Lets a caller probe all three
    /// expert projections before encoding any of them.
    pub(crate) fn grouped_pipe_ready(&self, fmt: Fmt, rows: usize, cols: usize, cap: f32) -> bool {
        self.keel_grouped_b_pipe(fmt, rows, cols, cap).is_some()
    }

    /// Byte length of the x_ht scratch buffer (0 when absent).
    pub(crate) fn x_ht_len(&self) -> u64 {
        self.x_ht_buf.as_ref().map_or(0, |b| b.length())
    }

    /// Q4-D stage 9: one weight-residual DIRECT_B dispatch
    /// against the x_ht plane at `ht_off` (the dispatch body of
    /// encode_matvec_gemm_split, factored for the `bw` pipes).
    #[allow(clippy::too_many_arguments)]
    fn enc_direct_bw(
        &self,
        enc: &ComputeCommandEncoderRef,
        kp: &ComputePipelineState,
        w: &TensorRef,
        ht_off: u64,
        y: Act,
        out: usize,
        k: usize,
        k_pad: usize,
        cap: f32,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let x_ht = self.x_ht_buf.as_ref().expect("x_ht scratch");
        let kp_bytes = [k as u32, k_pad as u32, cap.to_bits()];
        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(out, k);
        enc.set_compute_pipeline_state(kp);
        enc.set_buffer(0, Some(arena), w.off);
        enc.set_buffer(1, Some(x_ht), ht_off);
        enc.set_buffer(2, Some(act), y);
        enc.set_bytes(3, 12, kp_bytes.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
            MTLSize { width: th as u64, height: 1, depth: 1 },
        );
    }

    /// Q4-D stage 9: weight-residual compensated GEMM — the
    /// DIRECT_B weight planes are split hi/lo in-kernel (the
    /// `bw` generators), attacking the fp16 weight-tile error
    /// stage 8 isolated as the dominant residual (activation
    /// splitting alone cut the projection error only 3x, to
    /// 0.746). With `act_split`, the activations ALSO go through
    /// the stage-8 split transpose and the caller adds y_lo
    /// (the kernel runs 4 MMA passes per tile); without it, the
    /// stock single-plane transpose feeds one `bw` pass writing
    /// y directly (2 MMA passes). Formats without a `bw`
    /// generator (Q5_K) decline. NOT gated on prefill_fp16_mma —
    /// same policy ownership as the stage-8 split tier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_matvec_gemm_wres(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        x: Act,
        y: Act,
        y_lo: Act,
        inn: usize,
        out: usize,
        cap: f32,
        k: usize,
        act_split: bool,
    ) -> bool {
        if k < 9 {
            return false;
        }
        let Some(x_ht) = self.x_ht_buf.as_ref() else { return false };
        let k_pad = (k + 63) & !63;
        let planes = if act_split { 2usize } else { 1usize };
        if (planes * inn * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = (match w.fmt {
            Fmt::Q4_K if inn % 256 == 0 => Some(self.keel_q4k_bw_pipe(out, inn, k)),
            Fmt::Q6_K if inn % 256 == 0 => Some(self.keel_q6k_bw_pipe(out, inn, cap, k)),
            Fmt::Q8_0 if inn % 32 == 0 => Some(self.keel_q8_0_bw_pipe(out, inn, k)),
            _ => None,
        }) else {
            return false;
        };
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [k as u32, inn as u32, k_pad as u32];
        if act_split {
            let Some(p_tr) = self.pipes.f32_to_f16_t2.as_ref() else { return false };
            enc.set_compute_pipeline_state(p_tr);
            enc.set_buffer(0, Some(act), x);
            enc.set_buffer(1, Some(x_ht), 0);
            enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: inn.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            self.enc_direct_bw(enc, &kp, w, 0, y, out, k, k_pad, cap);
            self.enc_direct_bw(enc, &kp, w, (inn * k_pad * 2) as u64, y_lo, out, k, k_pad, cap);
        } else {
            let Some(p_tr) = self.pipes.f32_to_f16_t.as_ref() else { return false };
            enc.set_compute_pipeline_state(p_tr);
            enc.set_buffer(0, Some(act), x);
            enc.set_buffer(1, Some(x_ht), 0);
            enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: inn.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            self.enc_direct_bw(enc, &kp, w, 0, y, out, k, k_pad, cap);
        }
        true
    }

    /// Q4-D stage 9: weight-residual grouped GEMM — the grouped
    /// counterpart of encode_matvec_gemm_wres, over the grouped
    /// `bw` pipes. With `act_split` the split transpose feeds
    /// both planes (y / y_lo, caller adds); without it a single
    /// stock transpose feeds one pass writing y directly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_expert_grouped_gemm_wres(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        groups_off: Act,
        x: Act,
        y: Act,
        y_lo: Act,
        rows: usize,
        cols: usize,
        cap: f32,
        ngroups: usize,
        total_rows: usize,
        max_cnt: usize,
        act_split: bool,
    ) -> bool {
        if total_rows < 9 {
            return false;
        }
        let Some(x_ht) = self.x_ht_buf.as_ref() else { return false };
        let k_pad = (total_rows + 63) & !63;
        let planes = if act_split { 2usize } else { 1usize };
        if (planes * cols * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = self.keel_grouped_bw_pipe(w.fmt, rows, cols, cap) else {
            return false;
        };
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [total_rows as u32, cols as u32, k_pad as u32];
        if act_split {
            let Some(p_tr) = self.pipes.f32_to_f16_t2.as_ref() else { return false };
            enc.set_compute_pipeline_state(p_tr);
            enc.set_buffer(0, Some(act), x);
            enc.set_buffer(1, Some(x_ht), 0);
            enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: cols.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            self.encode_expert_grouped_gemm_ht_off(enc, &kp, w, groups_off, y, rows, ngroups, max_cnt, total_rows, k_pad, 0)
                && self.encode_expert_grouped_gemm_ht_off(enc, &kp, w, groups_off, y_lo, rows, ngroups, max_cnt, total_rows, k_pad, (cols * k_pad * 2) as u64)
        } else {
            let Some(p_tr) = self.pipes.f32_to_f16_t.as_ref() else { return false };
            enc.set_compute_pipeline_state(p_tr);
            enc.set_buffer(0, Some(act), x);
            enc.set_buffer(1, Some(x_ht), 0);
            enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: cols.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            self.encode_expert_grouped_gemm_ht_off(enc, &kp, w, groups_off, y, rows, ngroups, max_cnt, total_rows, k_pad, 0)
        }
    }

    /// Q4-D stage 10: fused 3-product compensated GEMM — the
    /// stage-9 combo-B product set (split activations x split
    /// weights) with the second-order lo_w.x_lo term dropped,
    /// computed by ONE `bw3` dispatch: the split transpose runs
    /// once, the kernel dequantizes each weight tile once and
    /// accumulates all three first-order products into y
    /// directly (no y_lo, no caller add). Same policy ownership
    /// as the stage-9 tier: NOT gated on prefill_fp16_mma.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_matvec_gemm_wres3(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        cap: f32,
        k: usize,
    ) -> bool {
        if k < 9 {
            return false;
        }
        let Some(x_ht) = self.x_ht_buf.as_ref() else { return false };
        let k_pad = (k + 63) & !63;
        if (2 * inn * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = (match w.fmt {
            Fmt::Q4_K if inn % 256 == 0 => Some(self.keel_q4k_bw3_pipe(out, inn, k)),
            Fmt::Q6_K if inn % 256 == 0 => Some(self.keel_q6k_bw3_pipe(out, inn, cap, k)),
            Fmt::Q8_0 if inn % 32 == 0 => Some(self.keel_q8_0_bw3_pipe(out, inn, k)),
            _ => None,
        }) else {
            return false;
        };
        let Some(p_tr) = self.pipes.f32_to_f16_t2.as_ref() else { return false };
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [k as u32, inn as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: inn.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        self.enc_direct_bw(enc, &kp, w, 0, y, out, k, k_pad, cap);
        true
    }

    /// Q4-D stage 10: grouped counterpart of
    /// encode_matvec_gemm_wres3 — one split transpose + one
    /// grouped `bw3` dispatch per projection, y written
    /// directly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_expert_grouped_gemm_wres3(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        groups_off: Act,
        x: Act,
        y: Act,
        rows: usize,
        cols: usize,
        cap: f32,
        ngroups: usize,
        total_rows: usize,
        max_cnt: usize,
    ) -> bool {
        if total_rows < 9 {
            return false;
        }
        let Some(x_ht) = self.x_ht_buf.as_ref() else { return false };
        let k_pad = (total_rows + 63) & !63;
        if (2 * cols * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = self.keel_grouped_bw3_pipe(w.fmt, rows, cols, cap) else {
            return false;
        };
        let Some(p_tr) = self.pipes.f32_to_f16_t2.as_ref() else { return false };
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [total_rows as u32, cols as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: cols.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        self.encode_expert_grouped_gemm_ht_off(enc, &kp, w, groups_off, y, rows, ngroups, max_cnt, total_rows, k_pad, 0)
    }

    /// Q4-D stage 8: error-compensated split-activation GEMM —
    /// the fp16-MMA DIRECT_B tier run twice, over the hi and lo
    /// fp16 planes of the split transpose
    /// (keel_f32_to_f16_t2): y gets W.x_hi, y_lo gets W.x_lo,
    /// and the caller adds them. NOT gated on prefill_fp16_mma:
    /// this tier exists precisely where the plain fp16 tier is
    /// policy-off for exactness; the caller owns that policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_matvec_gemm_split(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        x: Act,
        y: Act,
        y_lo: Act,
        inn: usize,
        out: usize,
        cap: f32,
        k: usize,
    ) -> bool {
        if k < 9 {
            return false;
        }
        let Some(p_tr) = self.pipes.f32_to_f16_t2.as_ref() else { return false };
        let Some(x_ht) = self.x_ht_buf.as_ref() else { return false };
        let k_pad = (k + 63) & !63;
        if (2 * inn * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = (match w.fmt {
            Fmt::Q4_K if inn % 256 == 0 => Some(self.keel_q4k_b_pipe(out, inn, k, true)),
            Fmt::Q5_K if inn % 256 == 0 => Some(self.keel_q5k_b_pipe(out, inn, k, true)),
            Fmt::Q6_K if inn % 256 == 0 => Some(self.keel_q6k_b_pipe(out, inn, cap, k, false, true)),
            Fmt::Q8_0 if inn % 32 == 0 => Some(self.keel_q8_0_b_pipe(out, inn, k, true)),
            _ => None,
        }) else {
            return false;
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [k as u32, inn as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: inn.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        let kp_bytes = [k as u32, k_pad as u32, cap.to_bits()];
        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(out, k);
        for (plane_off, dst) in [(0u64, y), ((inn * k_pad * 2) as u64, y_lo)] {
            enc.set_compute_pipeline_state(&kp);
            enc.set_buffer(0, Some(arena), w.off);
            enc.set_buffer(1, Some(x_ht), plane_off);
            enc.set_buffer(2, Some(act), dst);
            enc.set_bytes(3, 12, kp_bytes.as_ptr() as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: gx as u64, height: gy as u64, depth: 1 },
                MTLSize { width: th as u64, height: 1, depth: 1 },
            );
        }
        true
    }

    /// Q4-D stage 8: the grouped DIRECT_B dispatch against an
    /// x_ht plane at a byte offset (the stock
    /// encode_expert_grouped_gemm_ht reads plane 0).
    #[allow(clippy::too_many_arguments)]
    fn encode_expert_grouped_gemm_ht_off(
        &self,
        enc: &ComputeCommandEncoderRef,
        kp: &ComputePipelineState,
        w: &TensorRef,
        groups_off: Act,
        y: Act,
        rows: usize,
        ngroups: usize,
        max_cnt: usize,
        total_rows: usize,
        k_pad: usize,
        ht_off: u64,
    ) -> bool {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let Some(x_ht) = self.x_ht_buf.as_ref() else {
            return false;
        };
        enc.set_compute_pipeline_state(kp);
        enc.set_buffer(0, Some(arena), w.off);
        enc.set_buffer(1, Some(x_ht), ht_off);
        enc.set_buffer(2, Some(act), y);
        let kp_2d = [total_rows as u32, k_pad as u32];
        enc.set_bytes(3, 8, kp_2d.as_ptr() as *const _);
        enc.set_buffer(4, Some(act), groups_off);
        let (gx, gy, th) = crate::keel::mma_f16_grid_2d(rows, max_cnt);
        enc.dispatch_thread_groups(
            MTLSize { width: gx as u64, height: gy as u64, depth: ngroups as u64 },
            MTLSize { width: th as u64, height: 1, depth: 1 },
        );
        true
    }

    /// Q4-D stage 8: error-compensated split-activation grouped
    /// GEMM — encode_expert_grouped_gemm with the split
    /// transpose and both planes accumulated separately (y gets
    /// the hi pass, y_lo the lo pass; the caller adds).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_expert_grouped_gemm_split(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        groups_off: Act,
        x: Act,
        y: Act,
        y_lo: Act,
        rows: usize,
        cols: usize,
        cap: f32,
        ngroups: usize,
        total_rows: usize,
        max_cnt: usize,
    ) -> bool {
        if total_rows < 9 {
            return false;
        }
        let Some(p_tr) = self.pipes.f32_to_f16_t2.as_ref() else { return false };
        let Some(x_ht) = self.x_ht_buf.as_ref() else { return false };
        let k_pad = (total_rows + 63) & !63;
        if (2 * cols * k_pad * 2) as u64 > x_ht.length() {
            return false;
        }
        let Some(kp) = self.keel_grouped_b_pipe(w.fmt, rows, cols, cap) else {
            return false;
        };
        let act = self.act.as_ref().expect("act arena");
        let tr_dims = [total_rows as u32, cols as u32, k_pad as u32];
        enc.set_compute_pipeline_state(p_tr);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(x_ht), 0);
        enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            MTLSize { width: cols.div_ceil(32) as u64, height: (k_pad / 32) as u64, depth: 1 },
            MTLSize { width: 32, height: 8, depth: 1 },
        );
        self.encode_expert_grouped_gemm_ht_off(enc, &kp, w, groups_off, y, rows, ngroups, max_cnt, total_rows, k_pad, 0)
            && self.encode_expert_grouped_gemm_ht_off(enc, &kp, w, groups_off, y_lo, rows, ngroups, max_cnt, total_rows, k_pad, (cols * k_pad * 2) as u64)
    }

    fn enc_stream_transpose(&self, enc: &ComputeCommandEncoderRef, x: Act, y: Act, hidden: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, streams: u32, rows: u32 }
        let prm = P { hidden, streams, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_stream_transpose"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), y);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (hidden * streams * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_ple_gate_b(&self, enc: &ComputeCommandEncoderRef, key: Act, query: Act, value: Act, gated: Act, hidden: u32, streams: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { hidden: u32, rows: u32 }
        let prm = P { hidden, rows };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_ple_gate_b"));
        enc.set_buffer(0, Some(act), key);
        enc.set_buffer(1, Some(act), query);
        enc.set_buffer(2, Some(act), value);
        enc.set_buffer(3, Some(act), gated);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (streams * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_ple_conv_b(&self, enc: &ComputeCommandEncoderRef, normed: Act, gated: Act, res: Act, state_off: u64, conv_w: &TensorRef, channels: u32, kernel: u32, dilation: u32, hidden: u32, rows: u32) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let state = self.state_buf.as_ref().expect("state buffer");
        #[repr(C)]
        struct P { ch: u32, kern: u32, dil: u32, hist: u32, rows: u32, hidden: u32 }
        let prm = P { ch: channels, kern: kernel, dil: dilation, hist: (kernel - 1) * dilation, rows, hidden };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_ple_conv_b"));
        enc.set_buffer(0, Some(act), normed);
        enc.set_buffer(1, Some(act), gated);
        enc.set_buffer(2, Some(act), res);
        enc.set_buffer(3, Some(state), state_off);
        enc.set_buffer(4, Some(arena), conv_w.off);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: channels as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_norm_rope_b(&self, enc: &ComputeCommandEncoderRef, x: Act, w: &TensorRef, fr: &TensorRef, heads: u32, n: u32, rope_dim: u32, eps: f32, rows: u32, pos: usize) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        #[repr(C)]
        struct P { n: u32, rope_dim: u32, eps: f32, pos0: u32, rows: u32, heads: u32 }
        let prm = P { n, rope_dim, eps, pos0: pos as u32, rows, heads };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_norm_rope_b"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(arena), w.off);
        enc.set_buffer(2, Some(arena), fr.off);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_scale_rows(&self, enc: &ComputeCommandEncoderRef, x: Act, f: Act, n: usize, rows: usize) {
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P { n: u32 }
        let prm = P { n: n as u32 };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_scale_rows"));
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), f);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (n * rows) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_attn_gather(&self, enc: &ComputeCommandEncoderRef, q: Act, kv: &KvState, layer: usize, out: Act, heads: u32, hd: u32, kvh: u32, scale: f32, idx: Act, n_idx: u32) {
        let act = self.act.as_ref().expect("act arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct P { n_idx: u32, hd: u32, kvh: u32, grp: u32, scale: f32 }
        let prm = P { n_idx, hd, kvh, grp: heads / kvh, scale };
        enc.set_compute_pipeline_state(&self.q4x_pipe("q4x_attn_gather"));
        enc.set_buffer(0, Some(act), q);
        enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(3, Some(act), idx);
        enc.set_buffer(4, Some(act), out);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: heads as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_add_bias(
        &self,
        enc: &ComputeCommandEncoderRef,
        v: Act,
        b: TensorRef,
        n: usize,
    ) {
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        #[repr(C)]
        struct P { n: u32 }
        let prm = P { n: n as u32 };
        enc.set_compute_pipeline_state(self.pipes.add_bias.as_ref().unwrap());
        enc.set_buffer(0, Some(act), v);
        enc.set_buffer(1, Some(arena), b.off);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256.min(n).max(1) as u64, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_matvec_mlx(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        s: &TensorRef,
        b: &TensorRef,
        buf: WBuf,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
    ) {
        let wbuf = match buf {
            WBuf::Arena => self.arena.as_ref().expect("weight arena"),
            WBuf::Stage => self.stage_buf.as_ref().expect("stage buffer"),
        };
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P {
            w_off: u64,
            s_off: u64,
            b_off: u64,
            groups: u32,
            out_rows: u32,
        }
        let (pipe, groups) = match w.fmt {
            Fmt::MlxQ4 => (self.pipes.mlxq4.as_ref().unwrap(), (inn / 64) as u32),
            Fmt::MlxQ2 => {
                let p = if self.q2v3_on && self.pipes.mlxq2v3.is_some() {
                    self.pipes.mlxq2v3.as_ref().unwrap()
                } else if self.q2v2_on && self.pipes.mlxq2v2.is_some() {
                    self.pipes.mlxq2v2.as_ref().unwrap()
                } else {
                    self.pipes.mlxq2.as_ref().unwrap()
                };
                (p, (inn / 128) as u32)
            }
            _ => panic!("enc_matvec_mlx on non-MLX format"),
        };
        let prm = P {
            w_off: w.off,
            s_off: s.off,
            b_off: b.off,
            groups,
            out_rows: out as u32,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(wbuf), 0);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        let tg = ((out + 7) / 8).max(1) as u64;
        enc.dispatch_thread_groups(MTLSize { width: tg, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
    }

    #[allow(clippy::too_many_arguments)]
    /// Keel v10 dual matvec (Op::KeelDual): gate + up in one
    /// barrier-free dispatch, silu_mul epilogue. Pipeline compiled
    /// lazily from the Keel-generated source (msl_v10) on first
    /// use. Buffer layout follows the generated kernel: 0 weight
    /// arena (offsets in the params struct), 1 x, 2 out, 3 params.
    #[allow(clippy::too_many_arguments)]
    fn enc_keel_dual(
        &self,
        enc: &ComputeCommandEncoderRef,
        gw: &TensorRef,
        gs: &TensorRef,
        gb: &TensorRef,
        uw: &TensorRef,
        us: &TensorRef,
        ub: &TensorRef,
        x: Act,
        o: Act,
        inn: usize,
        out: usize,
    ) {
        let pipe = {
            let mut slot = self.keel_dual_pipe.borrow_mut();
            if let Some(p) = slot.as_ref() {
                p.clone()
            } else {
                let src = crate::keel::dual_silu_program().msl_v10();
                let p = pipe(&self.device, &src, "keel_dual_silu_v10")
                    .expect("keel dual pipeline");
                *slot = Some(p.clone());
                p
            }
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P10 {
            gw: u64,
            gs: u64,
            gb: u64,
            uw: u64,
            us: u64,
            ub: u64,
            groups: u32,
            out_rows: u32,
        }
        let prm = P10 {
            gw: gw.off,
            gs: gs.off,
            gb: gb.off,
            uw: uw.off,
            us: us.off,
            ub: ub.off,
            groups: (inn / 128) as u32,
            out_rows: out as u32,
        };
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), o);
        enc.set_bytes(
            3,
            std::mem::size_of::<P10>() as u64,
            &prm as *const P10 as *const std::ffi::c_void,
        );
        enc.dispatch_thread_groups(
            MTLSize { width: ((out + 7) / 8) as u64, height: 1, depth: 1 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
    }

    /// Keel fused MLP block (Op::KeelMlp): one dispatch computing
    /// silu(rms(x, w_norm) * Wg) * (rms(x, w_norm) * Wu) for MLX-Q2
    /// gate/up. The pipeline is compiled lazily from the
    /// Keel-generated source (v3e: the v3r32 schedule retargeted to
    /// f16 arena scales) on first use, specialized to the op's
    /// dims; graphs that never carry the op never pay for it.
    /// Buffer layout follows the generated kernel: 0/1 gate
    /// packed/scales, 2/3 up packed/scales, 4 x, 5 norm weight,
    /// 6 out. The MLX bias tensors are not bound: b == -s exactly
    /// on the Bonsai tensors, so the kernel's s*(code-1) already
    /// includes them.
    #[allow(clippy::too_many_arguments)]
    fn enc_keel_mlp(
        &self,
        enc: &ComputeCommandEncoderRef,
        gw: &TensorRef,
        gs: &TensorRef,
        uw: &TensorRef,
        us: &TensorRef,
        w_norm: &TensorRef,
        x: Act,
        o: Act,
        inn: usize,
        out: usize,
    ) {
        let (pipe, rpt) = {
            let mut slot = self.keel_pipe.borrow_mut();
            if let Some((p, r)) = slot.as_ref() {
                (p.clone(), *r)
            } else {
                let rpt: usize = std::env::var("KEEL_RPT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|r| [8usize, 16, 32].contains(r))
                    .unwrap_or(32);
                let src = crate::keel::mlp_block_program().msl_v3_engine(out, inn, rpt);
                let p = pipe(&self.device, &src, "keel_mlp_block_v3e")
                    .expect("keel mlp pipeline");
                *slot = Some((p.clone(), rpt));
                (p, rpt)
            }
        };
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(arena), gw.off);
        enc.set_buffer(1, Some(arena), gs.off);
        enc.set_buffer(2, Some(arena), uw.off);
        enc.set_buffer(3, Some(arena), us.off);
        enc.set_buffer(4, Some(act), x);
        enc.set_buffer(5, Some(arena), w_norm.off);
        enc.set_buffer(6, Some(act), o);
        enc.dispatch_thread_groups(
            MTLSize { width: (out / rpt) as u64, height: 1, depth: 1 },
            MTLSize { width: (rpt * 32) as u64, height: 1, depth: 1 },
        );
    }

    fn enc_matvec_mlx_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        s: &TensorRef,
        b: &TensorRef,
        buf: WBuf,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        k: usize,
    ) {
        let wbuf = match buf {
            WBuf::Arena => self.arena.as_ref().expect("weight arena"),
            WBuf::Stage => self.stage_buf.as_ref().expect("stage buffer"),
        };
        let act = self.act.as_ref().expect("act arena");
        #[repr(C)]
        struct P {
            w_off: u64,
            s_off: u64,
            b_off: u64,
            groups: u32,
            out_rows: u32,
            inn: u32,
            k: u32,
        }
        assert_eq!(w.fmt, Fmt::MlxQ2, "enc_matvec_mlx_b on non-Q2 format");
        let prm = P {
            w_off: w.off,
            s_off: s.off,
            b_off: b.off,
            groups: (inn / 128) as u32,
            out_rows: out as u32,
            inn: inn as u32,
            k: k as u32,
        };
        enc.set_compute_pipeline_state(self.pipes.mlxq2b.as_ref().unwrap());
        enc.set_buffer(0, Some(wbuf), 0);
        enc.set_buffer(1, Some(act), x);
        enc.set_buffer(2, Some(act), y);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        let tg = ((out + 7) / 8).max(1) as u64;
        enc.dispatch_thread_groups(MTLSize { width: tg, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_attn_b(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: Act,
        kv: &KvState,
        layer: usize,
        out: Act,
        heads: usize,
        hd: usize,
        kvh: usize,
        scale: f32,
        k: usize,
        pos: usize,
    ) {
        #[repr(C)]
        struct P {
            hd: u32,
            qkv_dim: u32,
            group: u32,
            pos0: u32,
            k: u32,
            heads: u32,
            scale: f32,
        }
        let prm = P {
            hd: hd as u32,
            qkv_dim: (kvh * hd) as u32,
            group: (heads / kvh) as u32,
            pos0: pos as u32,
            k: k as u32,
            heads: heads as u32,
            scale,
        };
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        enc.set_compute_pipeline_state(self.pipes.attnb.as_ref().unwrap());
        enc.set_buffer(0, Some(self.act.as_ref().expect("act arena")), q);
        enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(3, Some(self.act.as_ref().expect("act arena")), out);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads * k) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_delta(
        &self,
        enc: &ComputeCommandEncoderRef,
        qkv: Act,
        z: Act,
        a: Act,
        b: Act,
        out: Act,
        state_off: u64,
        conv_w: &TensorRef,
        a_log: &TensorRef,
        dt_bias: &TensorRef,
        norm_w: &TensorRef,
        k_heads: usize,
        v_heads: usize,
        lin_dim: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let state = self.state_buf.as_ref().expect("state buffer");
        let conv_dim = (2 * k_heads + v_heads) * lin_dim;
        let conv_off = (state_off / 4) as u64; // in floats
        let delta_off = conv_off + 3 * conv_dim as u64;
        // 1) conv + SiLU, in place on the qkv slot.
        #[repr(C)]
        struct P1 {
            conv_off: u64,
            conv_dim: u32,
        }
        let p1 = P1 { conv_off, conv_dim: conv_dim as u32 };
        enc.set_compute_pipeline_state(self.pipes.delta_conv.as_ref().unwrap());
        enc.set_buffer(0, Some(act), qkv);
        enc.set_buffer(1, Some(state), 0);
        enc.set_buffer(2, Some(arena), conv_w.off);
        enc.set_bytes(3, std::mem::size_of::<P1>() as u64, &p1 as *const P1 as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: conv_dim as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        // 2) normalize_qk.
        #[repr(C)]
        struct P2 {
            k_heads: u32,
            lin_dim: u32,
        }
        let p2 = P2 { k_heads: k_heads as u32, lin_dim: lin_dim as u32 };
        enc.set_compute_pipeline_state(self.pipes.delta_norm_qk.as_ref().unwrap());
        enc.set_buffer(0, Some(act), qkv);
        enc.set_bytes(1, std::mem::size_of::<P2>() as u64, &p2 as *const P2 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(MTLSize { width: (2 * k_heads) as u64, height: 1, depth: 1 }, MTLSize { width: lin_dim as u64, height: 1, depth: 1 });
        // 3) recurrence.
        #[repr(C)]
        struct P3 {
            state_off: u64,
            k_base: u32,
            v_base: u32,
            ratio: u32,
            lin_dim: u32,
        }
        let p3 = P3 {
            state_off: delta_off,
            k_base: (k_heads * lin_dim) as u32,
            v_base: (2 * k_heads * lin_dim) as u32,
            ratio: (v_heads / k_heads) as u32,
            lin_dim: lin_dim as u32,
        };
        enc.set_compute_pipeline_state(self.pipes.delta_step.as_ref().unwrap());
        enc.set_buffer(0, Some(act), qkv);
        enc.set_buffer(1, Some(act), a);
        enc.set_buffer(2, Some(act), b);
        enc.set_buffer(3, Some(state), 0);
        enc.set_buffer(4, Some(arena), a_log.off);
        enc.set_buffer(5, Some(arena), dt_bias.off);
        enc.set_buffer(6, Some(act), out);
        enc.set_bytes(7, std::mem::size_of::<P3>() as u64, &p3 as *const P3 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(MTLSize { width: (v_heads * lin_dim) as u64, height: 1, depth: 1 }, MTLSize { width: lin_dim as u64, height: 1, depth: 1 });
        // 4) gated norm (z is bound for the norm dispatch).
        #[repr(C)]
        struct P4 {
            lin_dim: u32,
        }
        let p4 = P4 { lin_dim: lin_dim as u32 };
        enc.set_compute_pipeline_state(self.pipes.delta_gnorm.as_ref().unwrap());
        enc.set_buffer(0, Some(act), out);
        enc.set_buffer(1, Some(act), z);
        enc.set_buffer(2, Some(arena), norm_w.off);
        enc.set_bytes(3, std::mem::size_of::<P4>() as u64, &p4 as *const P4 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(MTLSize { width: v_heads as u64, height: 1, depth: 1 }, MTLSize { width: lin_dim as u64, height: 1, depth: 1 });
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_head_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        qp: Act,
        q: Act,
        gate: Act,
        kk: Act,
        vv: Act,
        kv: &KvState,
        layer: usize,
        nq: &TensorRef,
        nk: &TensorRef,
        fr: &TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        eps: f32,
        pos: usize,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        #[repr(C)]
        struct P {
            pos: u32,
            heads: u32,
            kvh: u32,
            hd: u32,
            qkv_dim: u32,
            eps: f32,
        }
        let prm = P {
            pos: pos as u32,
            heads: heads as u32,
            kvh: kvh as u32,
            hd: hd as u32,
            qkv_dim: (kvh * hd) as u32,
            eps,
        };
        enc.set_compute_pipeline_state(self.pipes.head_prep.as_ref().unwrap());
        enc.set_buffer(0, Some(act), qp);
        enc.set_buffer(1, Some(act), q);
        enc.set_buffer(2, Some(act), gate);
        enc.set_buffer(3, Some(act), kk);
        enc.set_buffer(4, Some(act), vv);
        enc.set_buffer(5, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(6, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(7, Some(arena), nq.off);
        enc.set_buffer(8, Some(arena), nk.off);
        enc.set_buffer(9, Some(arena), fr.off);
        enc.set_bytes(10, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Elementwise small ops: kind 0 SiluMul, 1 GateMul,
    /// 2 ScaleSigmoid, 3 Fma, 4 Zero, 5 SiluMulOai.
    #[allow(clippy::too_many_arguments)]
    fn enc_small2(
        &self,
        enc: &ComputeCommandEncoderRef,
        kind: u8,
        x: Act,
        f: Act,
        o: Act,
        n: usize,
        s: f32,
    ) {
        let act = self.act.as_ref().expect("act arena");
        let threads = MTLSize { width: n as u64, height: 1, depth: 1 };
        let tg = MTLSize { width: 256, height: 1, depth: 1 };
        match kind {
            0 => {
                #[repr(C)]
                struct P {
                    n: u32,
                }
                let prm = P { n: n as u32 };
                enc.set_compute_pipeline_state(self.pipes.silu_mul.as_ref().unwrap());
                enc.set_buffer(0, Some(act), x);
                enc.set_buffer(1, Some(act), f);
                enc.set_buffer(2, Some(act), o);
                enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            }
            5 => {
                #[repr(C)]
                struct P {
                    n: u32,
                }
                let prm = P { n: n as u32 };
                enc.set_compute_pipeline_state(self.pipes.silu_mul_oai.as_ref().unwrap());
                enc.set_buffer(0, Some(act), x);
                enc.set_buffer(1, Some(act), f);
                enc.set_buffer(2, Some(act), o);
                enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            }
            1 | 2 => {
                #[repr(C)]
                struct P {
                    n: u32,
                }
                let prm = P { n: n as u32 };
                let pipe = if kind == 1 {
                    self.pipes.gate_mul.as_ref().unwrap()
                } else {
                    self.pipes.scale_sigmoid.as_ref().unwrap()
                };
                enc.set_compute_pipeline_state(pipe);
                enc.set_buffer(0, Some(act), x);
                enc.set_buffer(1, Some(act), f);
                enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            }
            3 => {
                #[repr(C)]
                struct P {
                    n: u32,
                    s: f32,
                }
                let prm = P { n: n as u32, s };
                enc.set_compute_pipeline_state(self.pipes.fma.as_ref().unwrap());
                enc.set_buffer(0, Some(act), x);
                enc.set_buffer(1, Some(act), f);
                enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            }
            _ => {
                #[repr(C)]
                struct P {
                    n: u32,
                }
                let prm = P { n: n as u32 };
                enc.set_compute_pipeline_state(self.pipes.zero.as_ref().unwrap());
                enc.set_buffer(0, Some(act), x);
                enc.set_bytes(1, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            }
        }
        enc.dispatch_threads(threads, tg);
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_matvec(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &TensorRef,
        x: Act,
        y: Act,
        inn: usize,
        out: usize,
        cap: f32,
        pro: &Prologue,
    ) {
        let arena = self.arena.as_ref().expect("weight arena");
        let act = self.act.as_ref().expect("act arena");
        // Prologue::Rms reads its input from pro.src, not from x.
        let xoff = match pro {
            Prologue::Rms { src, .. } => *src,
            _ => x,
        };
        enc.set_buffer(0, Some(arena), 0);
        enc.set_buffer(1, Some(act), xoff);
        enc.set_buffer(2, Some(act), y);
        match w.fmt {
            Fmt::MlxQ4 => return,
            Fmt::MlxQ2 => return,
            Fmt::Q4_K => {
                let kpipe = self.keel_q4k_pipe_geo(out, inn);
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::q4k_geo_grid(out);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
            Fmt::Q5_K => {
                let kpipe = self.keel_q5k_pipe_geo(out, inn);
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::q5k_geo_grid(out);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
            Fmt::Q8_0 => {
                let kpipe = self.keel_q8_0_pipe(out, inn);
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::q8_0_grid(out);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
            Fmt::Mxfp4 => {
                let kpipe = self.keel_mxfp4_pipe(out, inn);
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::mxfp4_grid(out);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
            Fmt::F16 | Fmt::BF16 => {
                let kpipe = if w.fmt == Fmt::BF16 {
                    self.keel_bf16_pipe(out, inn)
                } else {
                    self.keel_f16_pipe(out, inn)
                };
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::f16_grid(out);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
            Fmt::Q4_0 => {
                if let Prologue::ActPair { up, .. } = pro {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                    }
                    let prm = P { base_off: w.off, blocks: (inn / 32) as u32, out_rows: out as u32 };
                    enc.set_compute_pipeline_state(self.pipes.q4v2a.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.set_buffer(4, Some(act), *up);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else if let Prologue::Rms { w: nw, eps, .. } = pro {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                        inn: u32,
                        eps: f32,
                    }
                    let prm = P {
                        base_off: w.off,
                        blocks: (inn / 32) as u32,
                        out_rows: out as u32,
                        inn: inn as u32,
                        eps: *eps,
                    };
                    enc.set_compute_pipeline_state(self.pipes.q4v2r.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.set_buffer(4, Some(arena), nw.off);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else if self.keel_q4_active(out) {
                    // Keel Q4 v1: the generated kernel is
                    // statically specialized on (out, inn) and
                    // takes the weight tensor at the buffer base,
                    // so rebind buffer 0 at the tensor's arena
                    // offset (x/y keep their act-arena offsets,
                    // set above). No Params buffer.
                    let kpipe = self.keel_q4_pipe(out, inn);
                    enc.set_compute_pipeline_state(&kpipe);
                    enc.set_buffer(0, Some(arena), w.off);
                    let (groups, threads) = crate::keel::q4_grid(out);
                    enc.dispatch_thread_groups(
                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                    );
                } else if self.q4v3_active(out) {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                    }
                    let prm = P { base_off: w.off, blocks: (inn / 32) as u32, out_rows: out as u32 };
                    enc.set_compute_pipeline_state(self.pipes.q4v3.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else if self.q4v2_active(out) {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                    }
                    let prm = P { base_off: w.off, blocks: (inn / 32) as u32, out_rows: out as u32 };
                    enc.set_compute_pipeline_state(self.pipes.q4v2.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                    }
                    let prm = P { base_off: w.off, blocks: (inn / 32) as u32 };
                    enc.set_compute_pipeline_state(&self.pipes.q4v1);
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: out as u64, height: 1, depth: 1 },
                        MTLSize { width: (inn / 32) as u64, height: 1, depth: 1 },
                    );
                }
            }
            Fmt::Q6_K => {
                if let Prologue::Rms { w: nw, eps, .. } = pro {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                        cap: f32,
                        sg_per_tg: u32,
                        inn: u32,
                        eps: f32,
                    }
                    let prm = P {
                        base_off: w.off,
                        blocks: (inn / 256) as u32,
                        out_rows: out as u32,
                        cap,
                        sg_per_tg: 2,
                        inn: inn as u32,
                        eps: *eps,
                    };
                    enc.set_compute_pipeline_state(self.pipes.q6v2r.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.set_buffer(4, Some(arena), nw.off);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else if self.keel_q6k_active(out) {
                    let kpipe = self.keel_q6k_pipe(out, inn, cap);
                    enc.set_compute_pipeline_state(&kpipe);
                    enc.set_buffer(0, Some(arena), w.off);
                    let (groups, threads) = crate::keel::q6k_grid(out);
                    enc.dispatch_thread_groups(
                        MTLSize { width: groups as u64, height: 1, depth: 1 },
                        MTLSize { width: threads as u64, height: 1, depth: 1 },
                    );
                } else if self.q6k_v5_active(out) {
                    // v5: 2 simdgroups x 2 rows = 4 rows per
                    // threadgroup (ggml N_R0=2 geometry).
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                        cap: f32,
                        sg_per_tg: u32,
                    }
                    let prm = P {
                        base_off: w.off,
                        blocks: (inn / 256) as u32,
                        out_rows: out as u32,
                        cap,
                        sg_per_tg: 2,
                    };
                    enc.set_compute_pipeline_state(self.pipes.q6v5.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 4) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else if self.q6k_v3_active(out) {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                        cap: f32,
                        sg_per_tg: u32,
                    }
                    let prm = P {
                        base_off: w.off,
                        blocks: (inn / 256) as u32,
                        out_rows: out as u32,
                        cap,
                        sg_per_tg: 2,
                    };
                    enc.set_compute_pipeline_state(self.pipes.q6v3.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else if self.q6k_v2_active(out) {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                        out_rows: u32,
                        cap: f32,
                        sg_per_tg: u32,
                    }
                    let prm = P {
                        base_off: w.off,
                        blocks: (inn / 256) as u32,
                        out_rows: out as u32,
                        cap,
                        sg_per_tg: 2,
                    };
                    enc.set_compute_pipeline_state(self.pipes.q6v2.as_ref().unwrap());
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (out / 8) as u64, height: 1, depth: 1 },
                        MTLSize { width: 64, height: 1, depth: 1 },
                    );
                } else {
                    #[repr(C)]
                    struct P {
                        base_off: u64,
                        blocks: u32,
                    }
                    let prm = P { base_off: w.off, blocks: (inn / 256) as u32 };
                    enc.set_compute_pipeline_state(&self.pipes.q6v1);
                    enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
                    enc.dispatch_threads(
                        MTLSize { width: (out * 256) as u64, height: 1, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                }
            }
            Fmt::Q2K => {
                let kpipe = self.keel_q2k_pipe(out, inn);
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::q2k_grid(out);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
            Fmt::F32 => {
                let kpipe = self.keel_f32_pipe(out, inn);
                enc.set_compute_pipeline_state(&kpipe);
                enc.set_buffer(0, Some(arena), w.off);
                let (groups, threads) = crate::keel::f32_grid(out, inn);
                enc.dispatch_thread_groups(
                    MTLSize { width: groups as u64, height: 1, depth: 1 },
                    MTLSize { width: threads as u64, height: 1, depth: 1 },
                );
                return;
            }
        }
    }

    fn enc_rms(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: Act,
        y: Act,
        w: Option<TensorRef>,
        rows: usize,
        n: usize,
        eps: f32,
    ) {
        #[repr(C)]
        struct P {
            n: u32,
            use_w: u32,
            eps: f32,
        }
        let act = self.act.as_ref().expect("act arena");
        let prm = P { n: n as u32, use_w: w.is_some() as u32, eps };
        enc.set_compute_pipeline_state(&self.pipes.rms);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), y);
        match w {
            Some(wr) => enc.set_buffer(2, Some(self.arena.as_ref().expect("weight arena")), wr.off),
            // Weightless norm: the weight buffer is never read (use_w=0);
            // bind the act arena as a dummy, mirroring the resident path.
            None => enc.set_buffer(2, Some(act), 0),
        }
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: rows as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_rope(&self, enc: &ComputeCommandEncoderRef, v: Act, fr: TensorRef, heads: usize, hd: usize, pos: usize) {
        #[repr(C)]
        struct P {
            hd: u32,
            pos: u32,
        }
        let prm = P { hd: hd as u32, pos: pos as u32 };
        enc.set_compute_pipeline_state(&self.pipes.rope);
        enc.set_buffer(0, Some(self.act.as_ref().expect("act arena")), v);
        enc.set_buffer(1, Some(self.arena.as_ref().expect("weight arena")), fr.off);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: (heads * hd / 2) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    /// PHASE21: runtime toggle for the KL-class flash-decode
    /// config. CLI/server runs take the initial value from
    /// UNDERKEEL_FA_DECODE; the fagate harness flips it between
    /// record/replay phases in-process.
    pub fn set_fa_decode(&self, on: bool) {
        self.fa_mode.store(
            if on { self.fa_sel } else { 0 },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn fa_decode(&self) -> bool {
        self.fa_version() != 0
    }

    /// PHASE22/23: active FA version (0 = off, 1 = v1 serial-chain,
    /// 3 = v3 parallel shape, 4 = v3 + direct-output at short
    /// lengths). The version is chosen once from
    /// UNDERKEEL_FA_DECODE at startup; set_fa_decode only flips
    /// between 0 and that version (the fagate harness relies on
    /// this: its FA arms run the env-selected version).
    pub fn fa_version(&self) -> u32 {
        self.fa_mode.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn enc_attn(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: Act,
        k: Act,
        v: Act,
        kv: &KvState,
        layer: usize,
        out: Act,
        heads: usize,
        hd: usize,
        kvh: usize,
        win: usize,
        scale: f32,
        prep: &Option<AttnPrep>,
        sinks: &Option<TensorRef>,
        pos: usize,
    ) {
        if let Some(p) = prep {
            #[repr(C)]
            struct P {
                pos: u32,
                npos: u32,
                hd: u32,
                group: u32,
                kvh: u32,
                qkv_dim: u32,
                win: u32,
                scale: f32,
                v_from_k: u32,
                eps: f32,
                v_norm: u32,
            }
            let prm = P {
                pos: pos as u32,
                npos: (pos + 1) as u32,
                hd: hd as u32,
                group: (heads / kvh) as u32,
                kvh: kvh as u32,
                qkv_dim: (kvh * hd) as u32,
                win: win as u32,
                scale,
                v_from_k: p.v_from_k as u32,
                eps: p.eps,
                v_norm: p.v_norm as u32,
            };
            let kvbuf = kv.buf.as_ref().expect("kv buffer");
            let arena = self.arena.as_ref().expect("weight arena");
            let act = self.act.as_ref().expect("act arena");
            if kv.is_f16() {
                enc.set_compute_pipeline_state(self.pipes.attn_prep_f16.as_ref().expect("attn_prep_f16 pipeline"));
            } else {
                enc.set_compute_pipeline_state(self.pipes.attn_prep.as_ref().unwrap());
            }
            enc.set_buffer(0, Some(act), q);
            enc.set_buffer(1, Some(act), k);
            enc.set_buffer(2, Some(act), v);
            enc.set_buffer(3, Some(kvbuf), kv.k_off[layer]);
            enc.set_buffer(4, Some(kvbuf), kv.v_off[layer]);
            enc.set_buffer(5, Some(act), out);
            enc.set_buffer(6, Some(arena), p.fr.off);
            enc.set_buffer(7, Some(arena), p.nq.off);
            enc.set_buffer(8, Some(arena), p.nk.off);
            enc.set_bytes(9, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            enc.dispatch_thread_groups(
                MTLSize { width: heads as u64, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            return;
        }
        #[repr(C)]
        struct P {
            hd: u32,
            qkv_dim: u32,
            group: u32,
            npos: u32,
            pos: u32,
            win: u32,
            scale: f32,
        }
        let prm = P {
            hd: hd as u32,
            qkv_dim: (kvh * hd) as u32,
            group: (heads / kvh) as u32,
            npos: (pos + 1) as u32,
            pos: pos as u32,
            win: win as u32,
            scale,
        };
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        let npos = pos + 1;
        let active_len = if win != 0 && npos > win { win } else { npos };
        let use_splitk = (kv.is_q8() || sinks.is_some() || (self.splitk_on && active_len >= {
            // ROUND7 (copy-only): UNDERKEEL_SPLITK_MIN overrides the floor.
            // PHASE14: default floor 128 -> 32 (short-prompt split-K with
            // count 4 won its A/B at prompt 32, 4/5 pairs; count 1 at short
            // lengths loses, which is what the old table gave below 128).
            static SKMIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SKMIN.get_or_init(|| std::env::var("UNDERKEEL_SPLITK_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
        }) || npos > 2048)
            && hd % 4 == 0
            && hd <= 512
            && heads <= 64
            && self.pipes.attn_splitk_p1.is_some()
            && self.pipes.attn_splitk_p2.is_some();
        if use_splitk {
            // PHASE14 (copy-only): UNDERKEEL_SPLITK_N overrides the split
            // count (screening); unset = the stock length table below.
            static SKN: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
            // PHASE23: FA-specific split table. Phase 22/23 screens
            // found v3's optimum BELOW the stock table in every band
            // (v3's per-position work is cheaper; each split costs a
            // partial slot plus a p2 merge share): [128,256) 6->4,
            // [512,1024) 8->4, [1024,2048) 16->8, >=2048 16->12;
            // [32,128) and [256,512) stay 4. Applies only when the
            // v3 pipes will actually run (the use_fa predicate,
            // hoisted); the stock table is untouched for the stock
            // path and v1, and SPLITK_N still overrides both.
            let fa3_shape = self.fa_version() >= 3
                && sinks.is_none()
                && hd % 32 == 0
                && hd <= 256
                && match kv.kv_fmt {
                    KvFmt::F32 => self.pipes.attn_fa3_p1.is_some(),
                    KvFmt::F16 => self.pipes.attn_fa3_p1_f16.is_some(),
                    KvFmt::Q8_0 => false,
                };
            let n_splits: u32 = match *SKN.get_or_init(|| {
                std::env::var("UNDERKEEL_SPLITK_N")
                    .ok()
                    .and_then(|v| v.parse().ok())
            }) {
                Some(n) => n.max(1),
                None => {
                    if fa3_shape {
                        if active_len >= 2048 {
                            12
                        } else if active_len >= 1024 {
                            8
                        } else if active_len >= 32 {
                            4
                        } else {
                            1
                        }
                    } else if active_len >= 1024 {
                        16
                    } else if active_len >= 512 {
                        8
                    } else if active_len >= 256 {
                        4
                    } else if active_len >= 128 {
                        // PHASE14: 6 splits won 6/6 interleaved A/B pairs
                        // at prompt 128 (medians 529.2 vs 535.2 ms/64tok),
                        // md5/KL exact. The [256,512) band keeps 4: it was
                        // not in the measured window.
                        6
                    } else if active_len >= 32 {
                        // PHASE14: short-prompt band, count 4 (see floor
                        // note above); below 32 the plain kernel runs.
                        4
                    } else {
                        1
                    }
                }
            };
            // PHASE19 (copy-only): attention-core decomposition arms +
            // 128-thread split-K screening gate (see the dispatch block
            // below). Hoisted here because sprm carries nsg.
            static AABL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            let aabl = AABL.get_or_init(|| std::env::var("UNDERKEEL_ATTN_ABLATE").unwrap_or_default()).as_str();
            static T128: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let t128 = *T128.get_or_init(|| std::env::var("UNDERKEEL_SPLITK_T128").map(|v| v != "0").unwrap_or(false))
                && hd <= 128
                && matches!(kv.kv_fmt, KvFmt::F32);
            let tw: u64 = if t128 { 128 } else { 256 };
            #[repr(C)]
            struct SplitKP {
                hd: u32,
                qkv_dim: u32,
                group: u32,
                npos: u32,
                pos: u32,
                win: u32,
                scale: f32,
                n_splits: u32,
                nsg: u32,
                has_sink: u32,
            }
            let sprm = SplitKP {
                hd: hd as u32,
                qkv_dim: (kvh * hd) as u32,
                group: (heads / kvh) as u32,
                npos: npos as u32,
                pos: pos as u32,
                win: win as u32,
                scale,
                n_splits,
                nsg: (tw >> 5) as u32,
                has_sink: sinks.is_some() as u32,
            };
            // PHASE21: UNDERKEEL_FA_DECODE swaps split-K p1 for
            // the fused flash-style kernel (same partial contract;
            // p2 merge unchanged). KL-class config, default off.
            // Q8 KV and hd not divisible by 32 keep split-K.
            // PHASE22: mode 3 selects the v3 parallel-shape kernel
            // (256-thread threadgroups, per-simdgroup online state,
            // threadgroup merge); hd > 256 keeps stock under v3.
            let fa_mode = self.fa_version();
            let v3 = fa_mode >= 3;
            // PHASE25 (merge adaptation): sinks-bearing layers
            // (gpt-oss) NEVER take an FA p1 - the FA kernels carry
            // no sink seeding; the sink-seeded split-K p1 is the
            // only correct path when sinks are present. (On the
            // phase21 line no loadable arch had sinks, so the
            // predicate did not need the clause; the mainline
            // SplitKP has_sink field is layout-compatible -
            // appended last in both the Rust and MSL structs -
            // so the FA kernels read their 9-field prefix
            // unchanged.)
            let use_fa = fa_mode != 0
                && sinks.is_none()
                && hd % 32 == 0
                && match kv.kv_fmt {
                    KvFmt::F32 => {
                        if v3 {
                            hd <= 256 && self.pipes.attn_fa3_p1.is_some()
                        } else {
                            self.pipes.attn_fa_p1.is_some()
                        }
                    }
                    KvFmt::F16 => {
                        if v3 {
                            hd <= 256 && self.pipes.attn_fa3_p1_f16.is_some()
                        } else {
                            self.pipes.attn_fa_p1_f16.is_some()
                        }
                    }
                    KvFmt::Q8_0 => false,
                };
            let p1 = if use_fa {
                match (v3, kv.kv_fmt) {
                    (true, KvFmt::F32) => self.pipes.attn_fa3_p1.as_ref().unwrap(),
                    (true, _) => self.pipes.attn_fa3_p1_f16.as_ref().unwrap(),
                    (false, KvFmt::F32) => self.pipes.attn_fa_p1.as_ref().unwrap(),
                    (false, _) => self.pipes.attn_fa_p1_f16.as_ref().unwrap(),
                }
            } else {
                match kv.kv_fmt {
                    KvFmt::F32 => self.pipes.attn_splitk_p1.as_ref().unwrap(),
                    KvFmt::F16 => self.pipes.attn_splitk_p1_f16.as_ref().unwrap(),
                    KvFmt::Q8_0 => self.pipes.attn_splitk_p1_q8.as_ref().unwrap(),
                }
            };
            let p1_tw: u64 = if use_fa && !v3 { 32 } else { tw };
            let p2 = self.pipes.attn_splitk_p2.as_ref().unwrap();
            let act = self.act.as_ref().expect("act arena");
            // PHASE23: mode 4 (v3 + direct-output) — at short active
            // lengths, dispatch the direct kernel and skip BOTH the
            // partial-writing p1 and the p2 merge dispatch. Cutoff
            // from the Phase 23 sweep (default 256; the p128 record
            // regime's active range is 128..191);
            // UNDERKEEL_FA_DIRECT_MAX overrides it for screening.
            static DMAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let direct = fa_mode >= 4
                && use_fa
                && active_len <= *DMAX.get_or_init(|| {
                    std::env::var("UNDERKEEL_FA_DIRECT_MAX")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(256)
                })
                && match kv.kv_fmt {
                    KvFmt::F32 => self.pipes.attn_fa3_direct.is_some(),
                    KvFmt::F16 => self.pipes.attn_fa3_direct_f16.is_some(),
                    KvFmt::Q8_0 => false,
                };
            if direct {
                let dp = match kv.kv_fmt {
                    KvFmt::F32 => self.pipes.attn_fa3_direct.as_ref().unwrap(),
                    _ => self.pipes.attn_fa3_direct_f16.as_ref().unwrap(),
                };
                enc.set_compute_pipeline_state(dp);
                enc.set_buffer(0, Some(act), q);
                enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
                enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
                enc.set_buffer(3, Some(act), out);
                enc.set_bytes(4, std::mem::size_of::<SplitKP>() as u64, &sprm as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize { width: heads as u64, height: 1, depth: 1 },
                    MTLSize { width: tw, height: 1, depth: 1 },
                );
                return;
            }
            // UNDERKEEL_ATTN_ABLATE=nop1|nop2 skips one split-K phase
            // (timing-only; output garbage). tw comes from the hoisted
            // gate above (UNDERKEEL_SPLITK_T128, F32 KV + hd<=128).
            if aabl != "nop1" {
            enc.set_compute_pipeline_state(p1);
            enc.set_buffer(0, Some(act), q);
            enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
            enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
            enc.set_buffer(3, Some(&self.splitk_buf), 0);
            enc.set_buffer(4, Some(&self.splitk_buf), 8192);
            enc.set_bytes(5, std::mem::size_of::<SplitKP>() as u64, &sprm as *const _ as *const _);
            // Attention sinks live in the weight arena (buffer 6); bound
            // unconditionally (offset 0, has_sink=0) so stock split-K
            // dispatches are unchanged in behavior.
            enc.set_buffer(6, Some(self.arena.as_ref().expect("weight arena")), sinks.map(|s| s.off).unwrap_or(0));
            enc.dispatch_thread_groups(
                MTLSize { width: heads as u64, height: n_splits as u64, depth: 1 },
                MTLSize { width: p1_tw, height: 1, depth: 1 },
            );
            }
            if aabl != "nop2" {
            enc.set_compute_pipeline_state(p2);
            enc.set_buffer(0, Some(&self.splitk_buf), 0);
            enc.set_buffer(1, Some(&self.splitk_buf), 8192);
            enc.set_buffer(2, Some(act), out);
            enc.set_bytes(3, std::mem::size_of::<SplitKP>() as u64, &sprm as *const _ as *const _);
            enc.dispatch_thread_groups(
                MTLSize { width: heads as u64, height: 1, depth: 1 },
                MTLSize { width: tw, height: 1, depth: 1 },
            );
            }
            return;
        }
        if kv.is_f16() {
            if self.keel_attn_on && hd % 4 == 0 && hd <= 512 {
                enc.set_compute_pipeline_state(self.pipes.attn_v2_f16.as_ref().expect("attn_v2_f16 pipeline"));
            } else {
                enc.set_compute_pipeline_state(self.pipes.attn_f16.as_ref().expect("attn_f16 pipeline"));
            }
        } else if self.keel_attn_on && hd % 4 == 0 && hd <= 512 {
            enc.set_compute_pipeline_state(self.pipes.attn_v2.as_ref().expect("attn_v2 pipeline"));
        } else {
            enc.set_compute_pipeline_state(&self.pipes.attn);
        }
        enc.set_buffer(0, Some(self.act.as_ref().expect("act arena")), q);
        enc.set_buffer(1, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(2, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(3, Some(self.act.as_ref().expect("act arena")), out);
        enc.set_bytes(4, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: heads as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_chain(
        &self,
        enc: &ComputeCommandEncoderRef,
        ba: Act,
        bx: Act,
        bh: Act,
        wpa: TensorRef,
        wff: TensorRef,
        n: usize,
        eps: f32,
    ) {
        #[repr(C)]
        struct P {
            n: u32,
            eps: f32,
        }
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let prm = P { n: n as u32, eps };
        enc.set_compute_pipeline_state(&self.pipes.chain);
        enc.set_buffer(0, Some(act), ba);
        enc.set_buffer(1, Some(act), bx);
        enc.set_buffer(2, Some(act), bh);
        enc.set_buffer(3, Some(arena), wpa.off);
        enc.set_buffer(4, Some(arena), wff.off);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_tail(
        &self,
        enc: &ComputeCommandEncoderRef,
        bf: Act,
        bx: Act,
        wpf: TensorRef,
        n: usize,
        eps: f32,
        los: f32,
    ) {
        #[repr(C)]
        struct P {
            n: u32,
            eps: f32,
            los: f32,
        }
        let act = self.act.as_ref().expect("act arena");
        let prm = P { n: n as u32, eps, los };
        enc.set_compute_pipeline_state(&self.pipes.tail);
        enc.set_buffer(0, Some(act), bf);
        enc.set_buffer(1, Some(act), bx);
        enc.set_buffer(2, Some(self.arena.as_ref().expect("weight arena")), wpf.off);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_tail_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        bf: Act,
        bx: Act,
        bh: Act,
        wpf: TensorRef,
        wnext: TensorRef,
        n: usize,
        eps: f32,
        los: f32,
    ) {
        #[repr(C)]
        struct P {
            n: u32,
            eps: f32,
            los: f32,
        }
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let prm = P { n: n as u32, eps, los };
        enc.set_compute_pipeline_state(self.pipes.tail_norm.as_ref().expect("tail_norm pipeline"));
        enc.set_buffer(0, Some(act), bf);
        enc.set_buffer(1, Some(act), bx);
        enc.set_buffer(2, Some(act), bh);
        enc.set_buffer(3, Some(arena), wpf.off);
        enc.set_buffer(4, Some(arena), wnext.off);
        enc.set_bytes(5, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        kv: &KvState,
        q: Act,
        k: Act,
        v: Act,
        layer: usize,
        nq: TensorRef,
        nk: TensorRef,
        fr: TensorRef,
        heads: usize,
        kvh: usize,
        hd: usize,
        swa: bool,
        eps: f32,
        pos: usize,
    ) {
        #[repr(C)]
        struct P {
            hd: u32,
            heads: u32,
            kvh: u32,
            qkv_dim: u32,
            pos: u32,
            swa: u32,
            eps: f32,
        }
        let act = self.act.as_ref().expect("act arena");
        let arena = self.arena.as_ref().expect("weight arena");
        let kvbuf = kv.buf.as_ref().expect("kv buffer");
        let prm = P {
            hd: hd as u32,
            heads: heads as u32,
            kvh: kvh as u32,
            qkv_dim: (kvh * hd) as u32,
            pos: pos as u32,
            swa: swa as u32,
            eps,
        };
        if kv.is_f16() {
            enc.set_compute_pipeline_state(self.pipes.prep_f16.as_ref().expect("prep_f16 pipeline"));
        } else {
            enc.set_compute_pipeline_state(&self.pipes.prep);
        }
        enc.set_buffer(0, Some(act), q);
        enc.set_buffer(1, Some(act), k);
        enc.set_buffer(2, Some(act), v);
        enc.set_buffer(3, Some(kvbuf), kv.k_off[layer]);
        enc.set_buffer(4, Some(kvbuf), kv.v_off[layer]);
        enc.set_buffer(5, Some(arena), nq.off);
        enc.set_buffer(6, Some(arena), nk.off);
        enc.set_buffer(7, Some(arena), fr.off);
        enc.set_bytes(8, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: (heads + kvh) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_act(&self, enc: &ComputeCommandEncoderRef, g: Act, u: Act, o: Act, n: usize) {
        #[repr(C)]
        struct P {
            n: u32,
        }
        let act = self.act.as_ref().expect("act arena");
        let prm = P { n: n as u32 };
        enc.set_compute_pipeline_state(&self.pipes.act);
        enc.set_buffer(0, Some(act), g);
        enc.set_buffer(1, Some(act), u);
        enc.set_buffer(2, Some(act), o);
        enc.set_bytes(3, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: ((n + 3) / 4) as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_add(&self, enc: &ComputeCommandEncoderRef, x: Act, a: Act, n: usize) {
        #[repr(C)]
        struct P {
            n: u32,
        }
        let act = self.act.as_ref().expect("act arena");
        let prm = P { n: n as u32 };
        enc.set_compute_pipeline_state(&self.pipes.add);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), a);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_adds(&self, enc: &ComputeCommandEncoderRef, x: Act, f: Act, n: usize, s: f32) {
        #[repr(C)]
        struct P {
            n: u32,
            s: f32,
        }
        let act = self.act.as_ref().expect("act arena");
        let prm = P { n: n as u32, s };
        enc.set_compute_pipeline_state(&self.pipes.adds);
        enc.set_buffer(0, Some(act), x);
        enc.set_buffer(1, Some(act), f);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_copy(
        &self,
        enc: &ComputeCommandEncoderRef,
        kv: &KvState,
        src: Addr,
        dst: Addr,
        n: usize,
        dst_elem_off: usize,
    ) {
        #[repr(C)]
        struct P {
            n: u32,
            doff: u32,
        }
        let prm = P { n: n as u32, doff: dst_elem_off as u32 };
        let (sb, soff) = self.resolve(kv, src);
        let (db, doff) = self.resolve(kv, dst);
        if kv.is_f16() && matches!(dst, Addr::KvK(_) | Addr::KvV(_)) {
            // f16 KV append (round 3): src is an f32 activation slot,
            // dst is the layer's half-precision KV region. doff stays
            // in ELEMENTS (halves), so the per-position stride the
            // caller computed is unchanged.
            enc.set_compute_pipeline_state(self.pipes.copy_f16.as_ref().expect("copy_f16 pipeline"));
            enc.set_buffer(0, Some(&sb), soff);
            enc.set_buffer(1, Some(&db), doff);
            enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
            enc.dispatch_threads(
                MTLSize { width: n as u64, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            return;
        }
        enc.set_compute_pipeline_state(&self.pipes.copy);
        enc.set_buffer(0, Some(&sb), soff);
        enc.set_buffer(1, Some(&db), doff);
        enc.set_bytes(2, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    fn enc_softcap(&self, enc: &ComputeCommandEncoderRef, v: Act, n: usize, cap: f32) {
        #[repr(C)]
        struct P {
            n: u32,
            cap: f32,
        }
        let prm = P { n: n as u32, cap };
        enc.set_compute_pipeline_state(&self.pipes.cap);
        enc.set_buffer(0, Some(self.act.as_ref().expect("act arena")), v);
        enc.set_bytes(1, std::mem::size_of::<P>() as u64, &prm as *const P as *const std::ffi::c_void);
        enc.dispatch_threads(
            MTLSize { width: n as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }
}

/// The shared core runtime (one per process, like the hand-rolled
/// path's Ctx). `None` inside = Metal unavailable; the core declines.
#[cfg(target_os = "macos")]
pub fn runtime() -> &'static std::sync::Mutex<Option<Runtime>> {
    static RT: std::sync::OnceLock<std::sync::Mutex<Option<Runtime>>> = std::sync::OnceLock::new();
    RT.get_or_init(|| std::sync::Mutex::new(Runtime::new()))
}

#[cfg(all(test, target_os = "macos"))]
mod kv_tests {
    use super::*;

    #[test]
    fn kv_q8_and_rope_shift_match_reference() {
        let mut rt = match Runtime::new() {
            Some(r) => r,
            None => return,
        };
        let (heads, kvh, hd, cap) = (4usize, 2usize, 64usize, 32usize);
        let q_dim = heads * hd;
        let kv_dim = kvh * hd;
        let hf = hd / 2;
        let fr_vec: Vec<f32> = (0..hf)
            .map(|i| 10000.0f64.powf(-2.0 * (i as f64) / (hd as f64)) as f32)
            .collect();
        let fr_bytes = unsafe {
            std::slice::from_raw_parts(fr_vec.as_ptr() as *const u8, fr_vec.len() * 4)
        };
        rt.begin_model(align256(fr_bytes.len() as u64) + 1024, 65536).unwrap();
        let fr_ref = rt.stage(fr_bytes, Fmt::F32, 1, hf as u64);
        rt.finish_staging();

        let bq = rt.act_alloc((q_dim * 4) as u64);
        let bk = rt.act_alloc((kv_dim * 4) as u64);
        let bv = rt.act_alloc((kv_dim * 4) as u64);
        let bout = rt.act_alloc((q_dim * 4) as u64);

        let make_kv = |rt: &Runtime, fmt: KvFmt| -> KvState {
            let reg = align256((cap * fmt.slot_bytes(kv_dim)) as u64);
            let buf = rt.alloc_kv(reg * 2).unwrap();
            KvState { buf: Some(buf), k_off: vec![0], v_off: vec![reg], cap, layers: 1, dead: false, kv_fmt: fmt }
        };

        let q_in: Vec<f32> = (0..q_dim).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.08).collect();
        let make_k = |p: usize| -> Vec<f32> {
            (0..kv_dim).map(|i| (((i * 17 + p * 7) % 31) as f32 - 15.0) * 0.08).collect()
        };
        let make_v = |p: usize| -> Vec<f32> {
            (0..kv_dim).map(|i| (((i * 23 + p * 11) % 37) as f32 - 18.0) * 0.07).collect()
        };

        for &rope_neox in &[true, false] {
            // 1) Compare F32 vs F16 vs Q8_0 attention output over 10 tokens.
            let mut outs = Vec::new();
            for &fmt in &[KvFmt::F32, KvFmt::F16, KvFmt::Q8_0] {
                let kv = make_kv(&rt, fmt);
                let ops = vec![
                    Op::StdPrep { q: bq, k: bk, v: bv, layer: 0, nq: None, nk: None, fr: fr_ref, heads, kvh, hd, rope_dim: hd, rope_neox, eps: 1e-6 },
                    Op::Attn { q: bq, k: bk, v: bv, layer: 0, out: bout, heads, hd, kvh, win: 0, scale: 1.0 / (hd as f32).sqrt(), prep: None, sinks: None },
                ];
                for p in 0..10 {
                    rt.write_act(bq, &q_in);
                    rt.write_act(bk, &make_k(p));
                    rt.write_act(bv, &make_v(p));
                    assert!(rt.encode_segment(&ops, &kv, p));
                }
                let mut o = vec![0f32; q_dim];
                rt.read_act(bout, &mut o);
                outs.push(o);
            }
            let diff_f16 = outs[0].iter().zip(&outs[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let diff_q8 = outs[0].iter().zip(&outs[2]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff_f16 < 2e-3, "kv f16 attn diff={diff_f16} (neox={rope_neox})");
            assert!(diff_q8 < 2e-2, "kv q8_0 attn diff={diff_q8} (neox={rope_neox})");

            // 2) Verify GPU delta-RoPE KV shift (`n_keep=2, n_discard=3` on 10 tokens -> 7 tokens)
            //    matches fresh evaluation of kept tokens [0, 1, 5, 6, 7, 8, 9] at positions 0..7!
            let kept_src = [0usize, 1, 5, 6, 7, 8, 9];
            for &fmt in &[KvFmt::F32, KvFmt::F16, KvFmt::Q8_0] {
                let kv_shift = make_kv(&rt, fmt);
                let kv_fresh = make_kv(&rt, fmt);
                let ops_prep = vec![
                    Op::StdPrep { q: bq, k: bk, v: bv, layer: 0, nq: None, nk: None, fr: fr_ref, heads, kvh, hd, rope_dim: hd, rope_neox, eps: 1e-6 },
                ];
                let ops_both = vec![
                    Op::StdPrep { q: bq, k: bk, v: bv, layer: 0, nq: None, nk: None, fr: fr_ref, heads, kvh, hd, rope_dim: hd, rope_neox, eps: 1e-6 },
                    Op::Attn { q: bq, k: bk, v: bv, layer: 0, out: bout, heads, hd, kvh, win: 0, scale: 1.0 / (hd as f32).sqrt(), prep: None, sinks: None },
                ];
                // Populate 0..10 into kv_shift, then shift (n_keep=2, n_discard=3 -> len 7).
                for p in 0..10 {
                    rt.write_act(bq, &q_in);
                    rt.write_act(bk, &make_k(p));
                    rt.write_act(bv, &make_v(p));
                    assert!(rt.encode_segment(&ops_prep, &kv_shift, p));
                }
                assert!(rt.shift_kv_rope(&kv_shift, fr_ref, kvh, hd, hd, rope_neox, 2, 3, 10));
                // Now evaluate token 10 at pos=7 on kv_shift.
                rt.write_act(bq, &q_in);
                rt.write_act(bk, &make_k(10));
                rt.write_act(bv, &make_v(10));
                assert!(rt.encode_segment(&ops_both, &kv_shift, 7));
                let mut o_shift = vec![0f32; q_dim];
                rt.read_act(bout, &mut o_shift);

                // Populate fresh [0, 1, 5, 6, 7, 8, 9] at pos 0..7 + token 10 at pos 7.
                for (new_p, &orig_p) in kept_src.iter().enumerate() {
                    rt.write_act(bq, &q_in);
                    rt.write_act(bk, &make_k(orig_p));
                    rt.write_act(bv, &make_v(orig_p));
                    assert!(rt.encode_segment(&ops_prep, &kv_fresh, new_p));
                }
                rt.write_act(bq, &q_in);
                rt.write_act(bk, &make_k(10));
                rt.write_act(bv, &make_v(10));
                assert!(rt.encode_segment(&ops_both, &kv_fresh, 7));
                let mut o_fresh = vec![0f32; q_dim];
                rt.read_act(bout, &mut o_fresh);

                let max_d = o_shift.iter().zip(&o_fresh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let tol = match fmt {
                    KvFmt::F32 => 1e-5,
                    KvFmt::F16 => 3e-3,
                    KvFmt::Q8_0 => 2e-2,
                };
                assert!(max_d < tol, "shift_kv_rope({:?}, neox={rope_neox}) max_diff={max_d} >= {tol}", fmt);
            }
        }
    }
}
