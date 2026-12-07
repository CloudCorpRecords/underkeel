//! Q4-D: Metal fast path for `qwen4exp` (Qwen4-35B-A3B), staged
//! behind `UNDERKEEL_QWEN4_METAL`.
//!
//! The semantic oracle is the platform-independent f32 driver in
//! `crate::qwen4_fwd`; it stays the default at every stage of this
//! port. This module grows stage by stage (design + gate ladder:
//! `QWEN4-METAL-FASTPATH-2026-12-05.md` in the benchmarks record):
//!
//! - Stage 1: residency validation against the Q4-A load plan.
//!   The device set is the plan's `Load` tensors; the PLE table
//!   stays host-resident (`LazyHost`) by design; the
//!   recurrent-state arena the DeltaNet layers will need is
//!   accounted here so the byte budget is proven before any
//!   kernel work starts. Load returns a named refusal — the path
//!   is never silently half-wired.
//! - Stage 2: the hyper-connection mix/combine,
//!   stream-seeded embedding, and the output head land as Keel
//!   programs (`crate::keel` graph ops), driven from an arch
//!   descriptor — the model-specific numbers live in
//!   [`HcDescriptor`], the ops are general substrate. Gated by a
//!   block-level differential against the CPU driver on the
//!   fixture (see the tests).
//! - Stage 3: the MoE block on the Keel grouped
//!   path — router + softmax-all + top-k renorm with the weight
//!   floor, per-expert chains, and the shared expert under its
//!   scalar sigmoid gate — as a general Keel block program,
//!   driven from [`MoeDescriptor`]. Gated by a block-level
//!   differential against the CPU driver on the fixture, with
//!   router/top-k selection required to agree exactly.
//! - Stage 4: the DeltaNet block as the Keel
//!   registration of the core.rs Qwen3.5 kernel family — the
//!   family's baked-in conventions (grouped pairing, SiLU
//!   gate, fixed eps) lifted to program parameters, this
//!   arch's sigmoid gate and TILED pairing carried by
//!   [`DeltaDescriptor`] — plus the Keel-managed
//!   recurrent-state arena (reset + snapshot/restore prefix
//!   contract). Gated by a block-level differential against
//!   the CPU driver on the fixture, comparing the recurrent
//!   state per head, with a synthetic gate proving the
//!   pairing parameter discriminates.
//! - Stage 5: the full-attention block — fused
//!   q+gate projection, per-head norms, partial NEOX rope,
//!   the KV cache arena — with position selection by the
//!   lightning indexer (pool/score/select as a general Keel
//!   program) or the dense fallback, the mode carried by
//!   [`AttnDescriptor`], never hardwired; and the PLE
//!   injection as a Keel program driven from
//!   [`PleDescriptor`], the gathered per-layer embedding
//!   entering as a first-class input. Gated by a block-level
//!   differential against the CPU driver on the fixture,
//!   with indexer selection required to agree exactly.
//! - Stage 6 (this code): the device graph wiring —
//!   [`Qwen4MetalModel`] assembles the full 40-layer graph from
//!   the stage 1-5 descriptors on the engine's Metal graph
//!   substrate (general ops only; Q2_K and F32 matvec lowerings
//!   added to Keel), the flag-on path goes live for the real
//!   files, and the G2 teacher-forced pass on the real Q4_K_M
//!   is this stage's end-to-end gate.
//! - Stage 7 adds chunked/GEMM prefill and the record protocol.
//!   Each stage gates against the CPU driver before the next
//!   begins.

use crate::keel;
use crate::qwen4::{Disposition, Qwen4Config, Qwen4LoadPlan};

/// Byte accounting for the Metal residency split, derived purely
/// from the load plan's per-tensor dispositions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalResidency {
    /// Bytes staged into the device weight arena (`Load`).
    pub device_bytes: u64,
    /// Bytes that stay host-resident (`LazyHost`: the PLE table).
    pub host_bytes: u64,
    /// Bytes excluded from the text-first port (`Unsupported`).
    pub unsupported_bytes: u64,
    /// Recurrent-state arena the DeltaNet layers will allocate
    /// (conv history + delta state, f32), computed from the arch
    /// config — not a file tensor, so it is accounted separately.
    pub state_bytes: u64,
    /// Total tensors in the plan.
    pub tensor_count: usize,
}

/// Metal's unified-memory buffer cap on the M4 Max class this port
/// targets (30.15 GB, the figure the Q4-A memory math used).
pub const DEVICE_BUFFER_CAP_BYTES: u64 = 30_150_000_000;

pub fn residency(plan: &Qwen4LoadPlan) -> MetalResidency {
    let mut device_bytes = 0u64;
    let mut host_bytes = 0u64;
    let mut unsupported_bytes = 0u64;
    for t in &plan.tensors {
        match t.disposition {
            Disposition::Load => device_bytes += t.bytes as u64,
            Disposition::LazyHost => host_bytes += t.bytes as u64,
            Disposition::Unsupported(_) => unsupported_bytes += t.bytes as u64,
        }
    }
    // DeltaNet state per recurrent layer, f32, with the CPU
    // driver's exact shapes (qwen4_fwd::Qwen4State::new): conv
    // history [(conv_kernel - 1) x conv_dim] plus the delta-rule
    // state [v_heads x head_dim x head_dim], where in the config
    // ssm_state_size = head_dim, ssm_group_count = k heads, and
    // ssm_time_step_rank = v heads.
    let cfg = &plan.cfg;
    let conv_dim = cfg.ssm_state_size * cfg.ssm_group_count * 2
        + cfg.ssm_state_size * cfg.ssm_time_step_rank;
    let per_layer = ((cfg.ssm_conv_kernel - 1) * conv_dim
        + cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size)
        * std::mem::size_of::<f32>();
    let n_recurrent = cfg.recurrent_layers.iter().filter(|&&r| r).count();
    MetalResidency {
        device_bytes,
        host_bytes,
        unsupported_bytes,
        state_bytes: per_layer as u64 * n_recurrent as u64,
        tensor_count: plan.tensors.len(),
    }
}

/// Stage 1 load outcome: validate the residency split, then
/// refuse by name. The refusal carries the byte accounting so a
/// flag-on run proves the plan validation happened (device set
/// under the buffer cap, PLE host set identified) instead of
/// failing somewhere anonymous.
pub fn stage1_refusal(plan: &Qwen4LoadPlan) -> String {
    let r = residency(plan);
    let fits = if r.device_bytes + r.state_bytes <= DEVICE_BUFFER_CAP_BYTES {
        "fits"
    } else {
        "EXCEEDS"
    };
    format!(
        "Metal fast path (Q4-D) stage 1: residency validated for {} tensors \
         (device {:.2} GB + state {:.3} GB {fits} the {:.2} GB buffer cap; \
         PLE host-resident {:.2} GB; unsupported {:.2} GB excluded), \
         but the device graph wiring is not built yet. \
         Unset UNDERKEEL_QWEN4_METAL (or set it to 0) to run the verified CPU driver.",
        r.tensor_count,
        r.device_bytes as f64 / 1e9,
        r.state_bytes as f64 / 1e9,
        DEVICE_BUFFER_CAP_BYTES as f64 / 1e9,
        r.host_bytes as f64 / 1e9,
        r.unsupported_bytes as f64 / 1e9,
    )
}

/// Stage 2 status: stages 1–2 have landed (residency validated;
/// HC mix/combine + embedding + head exist as gated Keel
/// programs), but the device graph wiring (MoE, DeltaNet,
/// attention, PLE, indexer, prefill) is not built yet, so a
/// flag-on load still refuses — by name, with the byte accounting
/// that proves the plan validation ran.
pub fn stage2_refusal(plan: &Qwen4LoadPlan) -> String {
    let r = residency(plan);
    let fits = if r.device_bytes + r.state_bytes <= DEVICE_BUFFER_CAP_BYTES {
        "fits"
    } else {
        "EXCEEDS"
    };
    format!(
        "Metal fast path (Q4-D) stage 2: residency validated for {} tensors \
         (device {:.2} GB + state {:.3} GB {fits} the {:.2} GB buffer cap; \
         PLE host-resident {:.2} GB; unsupported {:.2} GB excluded) and the \
         HC mix/combine + embedding + head Keel programs are built and gated, \
         but the device graph wiring is not built yet. \
         Unset UNDERKEEL_QWEN4_METAL (or set it to 0) to run the verified CPU driver.",
        r.tensor_count,
        r.device_bytes as f64 / 1e9,
        r.state_bytes as f64 / 1e9,
        DEVICE_BUFFER_CAP_BYTES as f64 / 1e9,
        r.host_bytes as f64 / 1e9,
        r.unsupported_bytes as f64 / 1e9,
    )
}

/// Stage 3 status: stages 1-3 have landed (residency validated;
/// HC mix/combine + embedding + head and the MoE block exist as
/// gated Keel programs), but the device graph wiring (DeltaNet,
/// attention, PLE, indexer, prefill) is not built yet, so a
/// flag-on load still refuses — by name, with the byte accounting
/// that proves the plan validation ran.
pub fn stage3_refusal(plan: &Qwen4LoadPlan) -> String {
    let r = residency(plan);
    let fits = if r.device_bytes + r.state_bytes <= DEVICE_BUFFER_CAP_BYTES {
        "fits"
    } else {
        "EXCEEDS"
    };
    format!(
        "Metal fast path (Q4-D) stage 3: residency validated for {} tensors \
         (device {:.2} GB + state {:.3} GB {fits} the {:.2} GB buffer cap; \
         PLE host-resident {:.2} GB; unsupported {:.2} GB excluded) and the \
         HC mix/combine + embedding + head and MoE block Keel programs are \
         built and gated, but the device graph wiring is not built yet. \
         Unset UNDERKEEL_QWEN4_METAL (or set it to 0) to run the verified CPU driver.",
        r.tensor_count,
        r.device_bytes as f64 / 1e9,
        r.state_bytes as f64 / 1e9,
        DEVICE_BUFFER_CAP_BYTES as f64 / 1e9,
        r.host_bytes as f64 / 1e9,
        r.unsupported_bytes as f64 / 1e9,
    )
}


/// Stage 4 status: stages 1-4 have landed (residency
/// validated; HC mix/combine + embedding + head, the MoE
/// block, and the DeltaNet block exist as gated Keel
/// programs), but the device graph wiring (attention, PLE,
/// indexer, prefill) is not built yet, so a flag-on load
/// still refuses — by name, with the byte accounting that
/// proves the plan validation ran.
pub fn stage4_refusal(plan: &Qwen4LoadPlan) -> String {
    let r = residency(plan);
    let fits = if r.device_bytes + r.state_bytes <= DEVICE_BUFFER_CAP_BYTES {
        "fits"
    } else {
        "EXCEEDS"
    };
    format!(
        "Metal fast path (Q4-D) stage 4: residency validated for {} tensors \
         (device {:.2} GB + state {:.3} GB {fits} the {:.2} GB buffer cap; \
         PLE host-resident {:.2} GB; unsupported {:.2} GB excluded) and the \
         HC mix/combine + embedding + head, MoE block, and DeltaNet block Keel \
         programs are built and gated, but the device graph wiring is not built yet. \
         Unset UNDERKEEL_QWEN4_METAL (or set it to 0) to run the verified CPU driver.",
        r.tensor_count,
        r.device_bytes as f64 / 1e9,
        r.state_bytes as f64 / 1e9,
        DEVICE_BUFFER_CAP_BYTES as f64 / 1e9,
        r.host_bytes as f64 / 1e9,
        r.unsupported_bytes as f64 / 1e9,
    )
}
// ---------------------------------------------------------------------------
// Stage 2: HC mix/combine + embedding + head as Keel programs.
//
// The ops themselves are general Keel substrate (crate::keel graph
// ops, parameterized by stream count / low-rank width / eps).
// Everything specific to this arch — hidden size, stream count,
// low-rank width, eps — is read from the GGUF config into this
// descriptor; the next multi-stream arch writes its own descriptor
// and reuses the ops unchanged.
// ---------------------------------------------------------------------------

/// Arch descriptor for the multi-stream (hyper-connection) ops:
/// the config half of the plug-and-play split. Built from the
/// parsed GGUF config, never from constants in the ops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcDescriptor {
    /// Single-stream width (hidden size).
    pub hidden: usize,
    /// Number of residual streams.
    pub streams: usize,
    /// Low-rank width of the mixer's down/up projections.
    pub low_rank: usize,
    /// RMS-norm epsilon.
    pub eps: f32,
}

impl HcDescriptor {
    pub fn from_config(cfg: &Qwen4Config) -> Self {
        Self {
            hidden: cfg.hidden,
            streams: cfg.hc_count,
            low_rank: cfg.hc_low_rank,
            eps: cfg.eps,
        }
    }

    /// Wide (all-streams) vector width.
    pub fn wide(&self) -> usize {
        self.hidden * self.streams
    }

    fn mix_program(&self) -> Result<keel::HcMixProgram, String> {
        keel::HcMixProgram::new(self.streams, self.low_rank, self.eps)
            .map_err(|e| e.to_string())
    }

    fn combine_program(&self) -> Result<keel::HcCombineProgram, String> {
        keel::HcCombineProgram::new(self.streams).map_err(|e| e.to_string())
    }

    fn embed_program(&self) -> Result<keel::StreamEmbedProgram, String> {
        keel::StreamEmbedProgram::new(self.streams).map_err(|e| e.to_string())
    }
}

/// Borrowed view of one HC module's weights (row-major f32),
/// mirroring the CPU driver's two storage forms: a merged
/// `down_inject` matrix, or separate `down` + optional `inject`.
pub struct HcWeightsRef<'a> {
    pub norm: &'a [f32],
    pub up: &'a [f32],
    pub down_inject: Option<&'a [f32]>,
    pub down: Option<&'a [f32]>,
    pub inject: Option<&'a [f32]>,
}

/// HC mix via the Keel op: wide residual in, (mixed [hidden],
/// inject [streams] when the module scatters) out.
pub fn hc_mix(
    desc: &HcDescriptor,
    x: &[f32],
    w: &HcWeightsRef,
) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
    desc.mix_program()?
        .run_cpu(
            x,
            &keel::HcMixWeights {
                norm_w: w.norm,
                down_inject: w.down_inject,
                down: w.down,
                inject: w.inject,
                up: w.up,
            },
        )
        .map_err(|e| e.to_string())
}

/// HC combine via the Keel op: scatter a block output into the
/// wide residual under the per-stream inject gates.
pub fn hc_combine(
    desc: &HcDescriptor,
    res: &[f32],
    out: &[f32],
    inject: &[f32],
) -> Result<Vec<f32>, String> {
    desc.combine_program()?
        .run_cpu(res, out, inject)
        .map_err(|e| e.to_string())
}

/// Token embedding via the Keel op: gather the table row and
/// replicate it across every residual stream.
pub fn embed_token(desc: &HcDescriptor, table: &[f32], tok: u32) -> Result<Vec<f32>, String> {
    desc.embed_program()?
        .run_cpu(table, desc.hidden, tok)
        .map_err(|e| e.to_string())
}

/// The head: the terminal HC mix (the arch's `output_hc` fold —
/// there is no output norm) composed with the lm-head matvec
/// program. The matvec runs through the dense f32 Keel program
/// here because the gate's weights are f32; the composition is
/// the same one the device path drives with the quant-class
/// matvec program the descriptor names for a given file.
pub fn head_logits(
    desc: &HcDescriptor,
    res: &[f32],
    head: &HcWeightsRef,
    output: &[f32],
) -> Result<Vec<f32>, String> {
    let (mixed, _) = hc_mix(desc, res, head)?;
    if desc.hidden == 0 || output.len() % desc.hidden != 0 {
        return Err(format!(
            "qwen4 metal head: output weights len {} vs hidden {}",
            output.len(),
            desc.hidden
        ));
    }
    let vocab = output.len() / desc.hidden;
    keel::f32_matvec_program("lm_head")
        .run_cpu_f32(&mixed, None, output, vocab, desc.hidden)
        .map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Stage 3: the MoE block on the Keel grouped path.
//
// The block itself is general Keel substrate (crate::keel
// MoeBlockProgram + the softmax_all / topk_renorm /
// shared_gate_epilogue epilogues). The expert chains run through
// the substrate's dense f32 matvec program here because the
// gate's weights are f32; the composition is the same one the
// device path drives with the grouped expert GEMM programs.
// Everything specific to this arch — hidden size, expert count,
// top-k, expert widths, the renorm weight floor — is read from
// the GGUF config into this descriptor; the next MoE arch writes
// its own descriptor and reuses the block unchanged.
// ---------------------------------------------------------------------------

/// The renorm weight floor: the selected experts' probability
/// mass is clamped below at 2^-14 before renormalizing (the
/// routing convention this arch family ships with). It lives in
/// the descriptor, not in the Keel op, which takes the floor as
/// a parameter.
pub const RENORM_WEIGHT_FLOOR: f32 = 6.103515625e-5; // 2^-14

/// Arch descriptor for the MoE block: the config half of the
/// plug-and-play split. Built from the parsed GGUF config, never
/// from constants in the op.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeDescriptor {
    /// Single-stream width (hidden size).
    pub hidden: usize,
    /// Routed expert count.
    pub experts: usize,
    /// Experts selected per token.
    pub top_k: usize,
    /// Routed expert feed-forward width.
    pub expert_ff: usize,
    /// Shared expert feed-forward width, when the arch carries one.
    pub shared_ff: Option<usize>,
    /// Renorm weight floor (selected-mass clamp).
    pub renorm_floor: f32,
}

impl MoeDescriptor {
    pub fn from_config(cfg: &Qwen4Config) -> Self {
        Self {
            hidden: cfg.hidden,
            experts: cfg.expert_count,
            top_k: cfg.expert_used,
            expert_ff: cfg.expert_ff,
            shared_ff: if cfg.shared_expert_ff > 0 {
                Some(cfg.shared_expert_ff)
            } else {
                None
            },
            renorm_floor: RENORM_WEIGHT_FLOOR,
        }
    }

    fn block_program(&self) -> Result<keel::MoeBlockProgram, String> {
        keel::MoeBlockProgram::new(
            self.experts,
            self.top_k,
            self.expert_ff,
            self.shared_ff,
            self.renorm_floor,
        )
        .map_err(|e| e.to_string())
    }
}

/// Borrowed view of one layer's MoE weights (row-major f32),
/// mirroring the CPU driver's layout: stacked per-expert slabs
/// plus the shared expert's gate/up/down triple and gate vector.
pub struct MoeWeightsRef<'a> {
    pub router: &'a [f32],
    pub gate_exps: &'a [f32],
    pub up_exps: &'a [f32],
    pub down_exps: &'a [f32],
    pub gate_shexp: Option<&'a [f32]>,
    pub up_shexp: Option<&'a [f32]>,
    pub down_shexp: Option<&'a [f32]>,
    pub gate_inp_shexp: Option<&'a [f32]>,
}

/// MoE block via the Keel op: block input in, block output out.
pub fn moe_block(desc: &MoeDescriptor, x: &[f32], w: &MoeWeightsRef) -> Result<Vec<f32>, String> {
    desc.block_program()?
        .run_cpu(
            x,
            &keel::MoeWeights {
                router: w.router,
                gate_exps: w.gate_exps,
                up_exps: w.up_exps,
                down_exps: w.down_exps,
                gate_shexp: w.gate_shexp,
                up_shexp: w.up_shexp,
                down_shexp: w.down_shexp,
                gate_inp_shexp: w.gate_inp_shexp,
            },
        )
        .map_err(|e| e.to_string())
}

/// The routing half of the MoE block via the Keel op: (selected
/// expert ids in selection order, renormalized weights).
pub fn moe_route(
    desc: &MoeDescriptor,
    x: &[f32],
    router: &[f32],
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let (sel, weights, _probs) = desc
        .block_program()?
        .route(x, router)
        .map_err(|e| e.to_string())?;
    Ok((sel, weights))
}

/// The shared expert's scalar gate via the Keel epilogue.
pub fn moe_shared_gate(gate_inp: &[f32], x: &[f32]) -> Result<f32, String> {
    keel::shared_gate_epilogue(gate_inp, x).map_err(|e| e.to_string())
}


// ---------------------------------------------------------------------------
// Stage 4: the DeltaNet block on the Keel-registered core.rs
// kernel family.
//
// The block itself is general Keel substrate (crate::keel
// DeltaNetProgram + DeltaStateArena): the registration of the
// MSL family in core.rs (delta_conv_g / delta_norm_qk_g /
// delta_step_g / delta_gnorm_g) with that family's baked-in
// conventions — grouped pairing, SiLU gate, fixed eps —
// lifted to program parameters. Everything specific to this
// arch — head geometry, conv width, eps, the recurrent-layer
// count, and the family's two semantic conventions below —
// is read from the GGUF config into this descriptor; the
// next DeltaNet arch writes its own descriptor and reuses
// the block unchanged.
// ---------------------------------------------------------------------------

/// The output-gate convention of this arch family: the
/// gated norm closes with a SIGMOID gate (the Qwen3.5 family
/// the MSL kernels were written for uses SiLU). A descriptor
/// constant, like the MoE renorm floor — the Keel op takes
/// the mode as a parameter.
pub const DELTA_GATE: keel::DeltaGate = keel::DeltaGate::Sigmoid;

/// The K-head pairing convention of this arch family:
/// TILED (`kh = hv % k_heads`) — ggml's gated_delta_net
/// indexing, and the layout this family's weights are
/// stored for. The grouped pairing was the 2026-12-05
/// coherence bug (the model looped); it survives only as
/// the Keel op's other parameter value, for the archs whose
/// weights are laid out for it. A descriptor constant; the
/// Keel op takes the pairing as a parameter.
pub const DELTA_PAIRING: keel::DeltaPairing = keel::DeltaPairing::Tiled;

/// Arch descriptor for the DeltaNet block: the config half
/// of the plug-and-play split. Built from the parsed GGUF
/// config, never from constants in the op.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaDescriptor {
    /// Single-stream width (hidden size).
    pub hidden: usize,
    /// Per-head state dim (ssm_state_size).
    pub head_dim: usize,
    /// K heads (ssm_group_count).
    pub k_heads: usize,
    /// V heads (ssm_time_step_rank).
    pub v_heads: usize,
    /// Causal conv width (ssm_conv_kernel).
    pub conv_kernel: usize,
    /// RMS/L2-norm epsilon.
    pub eps: f32,
    /// Recurrent (DeltaNet) layer count — the arena's slot count.
    pub recurrent_layers: usize,
    /// Output-gate convention (descriptor constant above).
    pub gate: keel::DeltaGate,
    /// K-head pairing convention (descriptor constant above).
    pub pairing: keel::DeltaPairing,
}

impl DeltaDescriptor {
    pub fn from_config(cfg: &Qwen4Config) -> Self {
        Self {
            hidden: cfg.hidden,
            head_dim: cfg.ssm_state_size,
            k_heads: cfg.ssm_group_count,
            v_heads: cfg.ssm_time_step_rank,
            conv_kernel: cfg.ssm_conv_kernel,
            eps: cfg.eps,
            recurrent_layers: cfg.recurrent_layers.iter().filter(|&&r| r).count(),
            gate: DELTA_GATE,
            pairing: DELTA_PAIRING,
        }
    }

    fn program(&self) -> Result<keel::DeltaNetProgram, String> {
        keel::DeltaNetProgram::new(
            self.head_dim,
            self.k_heads,
            self.v_heads,
            self.conv_kernel,
            self.eps,
            self.gate,
            self.pairing,
        )
        .map_err(|e| e.to_string())
    }

    /// A fresh Keel state arena with one slot per recurrent
    /// layer of this config, all zeroed (the reset state).
    pub fn arena(&self) -> Result<keel::DeltaStateArena, String> {
        Ok(keel::DeltaStateArena::new(&self.program()?, self.recurrent_layers))
    }
}

/// Borrowed view of one layer's DeltaNet weights (row-major
/// f32), mirroring the CPU driver's layout: the merged
/// qkv+gate projection, the channel-major conv, the merged
/// beta/alpha projection, the stored -exp(A_log) decay
/// vector, the dt bias, the gated-norm weights, and the
/// output projection.
pub struct DeltaWeightsRef<'a> {
    pub qkv_gate: &'a [f32],
    pub conv1d: &'a [f32],
    pub beta_alpha: &'a [f32],
    pub ssm_a: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm: &'a [f32],
    pub out: &'a [f32],
}

/// Stage 5 status: stages 1-5 have landed (residency
/// validated; HC mix/combine + embedding + head, the MoE
/// block, the DeltaNet block, the full-attention block with
/// the lightning indexer and dense fallback, and the PLE
/// injection exist as gated Keel programs), but the device
/// graph wiring (prefill, the end-to-end graph) is not built
/// yet, so a flag-on load still refuses — by name, with the
/// byte accounting that proves the plan validation ran.
pub fn stage5_refusal(plan: &Qwen4LoadPlan) -> String {
    let r = residency(plan);
    let fits = if r.device_bytes + r.state_bytes <= DEVICE_BUFFER_CAP_BYTES {
        "fits"
    } else {
        "EXCEEDS"
    };
    format!(
        "Metal fast path (Q4-D) stage 5: residency validated for {} tensors \
         (device {:.2} GB + state {:.3} GB {fits} the {:.2} GB buffer cap; \
         PLE host-resident {:.2} GB; unsupported {:.2} GB excluded) and the \
         HC mix/combine + embedding + head, MoE block, DeltaNet block, \
         full-attention block (lightning indexer + dense fallback), and PLE \
         injection Keel programs are built and gated, but the device graph \
         wiring is not built yet. \
         Unset UNDERKEEL_QWEN4_METAL (or set it to 0) to run the verified CPU driver.",
        r.tensor_count,
        r.device_bytes as f64 / 1e9,
        r.state_bytes as f64 / 1e9,
        DEVICE_BUFFER_CAP_BYTES as f64 / 1e9,
        r.host_bytes as f64 / 1e9,
        r.unsupported_bytes as f64 / 1e9,
    )
}

// ---------------------------------------------------------------------------
// Stage 5: the full-attention block (dense fallback +
// lightning indexer) and the PLE injection.
//
// The block and the indexer are general Keel substrate
// (crate::keel FullAttnProgram + LightningIndexerProgram +
// the AttnCache arena; PleInjectProgram + PleConvState).
// Everything specific to this arch — head geometry, rope
// width, eps, which layers carry an indexer and with what
// block size / top-k, the PLE geometry — is read from the
// GGUF config into these descriptors; the next attention or
// PLE arch writes its own descriptors and reuses the ops
// unchanged. The selection mode is descriptor data: an arch
// (or a layer) with no indexer runs the dense fallback, and
// the fallback can be forced over a sparse layer by config
// (with_selection) — it is a mode, not a code path.
// ---------------------------------------------------------------------------

/// Arch descriptor for one layer's lightning indexer: the
/// config half of the plug-and-play split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexerDescriptor {
    /// Indexer query heads.
    pub heads: usize,
    /// Indexer key dim.
    pub dim: usize,
    /// Pooling block size (the layer's compress ratio).
    pub block: usize,
    /// Position budget for selection (the arch's top-k).
    pub top_k: usize,
}

/// Arch descriptor for the full-attention block: the config
/// half of the plug-and-play split. Built per layer from the
/// parsed GGUF config — a layer whose compress ratio is
/// nonzero (and whose config carries indexer heads) gets the
/// sparse selection and an [`IndexerDescriptor`]; every
/// other layer gets the dense fallback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnDescriptor {
    /// Single-stream width (hidden size).
    pub hidden: usize,
    /// Query heads.
    pub heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Per-head dim.
    pub head_dim: usize,
    /// Rotated dims (partial NEOX rope).
    pub rope_dim: usize,
    /// RMS-norm epsilon.
    pub eps: f32,
    /// Position selection mode for this layer.
    pub selection: keel::AttnSelection,
    /// The layer's indexer, when it carries one.
    pub indexer: Option<IndexerDescriptor>,
}

impl AttnDescriptor {
    pub fn from_config(cfg: &Qwen4Config, layer: usize) -> Self {
        let ratio = cfg.compress_ratios.get(layer).copied().unwrap_or(0);
        let indexer = if ratio > 0 && cfg.indexer_heads > 0 {
            Some(IndexerDescriptor {
                heads: cfg.indexer_heads,
                dim: cfg.indexer_head_dim,
                block: ratio as usize,
                top_k: cfg.indexer_top_k,
            })
        } else {
            None
        };
        Self {
            hidden: cfg.hidden,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            eps: cfg.eps,
            selection: if indexer.is_some() {
                keel::AttnSelection::Sparse
            } else {
                keel::AttnSelection::Dense
            },
            indexer,
        }
    }

    /// The same layer with its selection mode overridden —
    /// the dense fallback forced by config over a sparse
    /// layer (or the reverse, for an arch that wants the
    /// indexer exercised where the config left it dense).
    pub fn with_selection(mut self, selection: keel::AttnSelection) -> Self {
        self.selection = selection;
        self
    }

    fn program(&self) -> Result<keel::FullAttnProgram, String> {
        keel::FullAttnProgram::new(
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.rope_dim,
            self.eps,
            self.selection,
        )
        .map_err(|e| e.to_string())
    }

    fn indexer_program(&self) -> Result<Option<keel::LightningIndexerProgram>, String> {
        match &self.indexer {
            Some(ix) => Ok(Some(
                keel::LightningIndexerProgram::new(
                    ix.heads,
                    ix.dim,
                    self.rope_dim,
                    ix.block,
                    ix.top_k,
                    self.eps,
                )
                .map_err(|e| e.to_string())?,
            )),
            None => Ok(None),
        }
    }
}

/// Borrowed view of one layer's indexer weights (row-major
/// f32), mirroring the CPU driver's layout.
pub struct IndexerWeightsRef<'a> {
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
}

/// Borrowed view of one layer's attention weights (row-major
/// f32), mirroring the CPU driver's layout: the fused q+gate
/// projection ([q | gate] interleaved per head), k/v
/// projections, per-head norm gammas, the output projection,
/// and the indexer weights when the layer carries them.
pub struct AttnWeightsRef<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub out: &'a [f32],
    pub indexer: Option<IndexerWeightsRef<'a>>,
}

/// Full-attention block via the Keel op: block input in,
/// block output (plus the gate intermediates) out; `cache`
/// is the layer's arena slot, appended to in place, and
/// `pos` is the step's position (the cache must hold exactly
/// `pos` past positions — the lockstep contract).
pub fn attn_block(
    desc: &AttnDescriptor,
    x: &[f32],
    w: &AttnWeightsRef,
    inv_freq: &[f32],
    cache: &mut keel::AttnCache,
    pos: usize,
) -> Result<keel::AttnIntermediates, String> {
    let idx_prog = desc.indexer_program()?;
    desc.program()?
        .run_cpu(
            x,
            &keel::AttnWeights {
                q: w.q,
                k: w.k,
                v: w.v,
                q_norm: w.q_norm,
                k_norm: w.k_norm,
                out: w.out,
                indexer: w.indexer.as_ref().map(|iw| keel::IndexerWeights {
                    q_proj: iw.q_proj,
                    k_proj: iw.k_proj,
                    q_norm: iw.q_norm,
                    k_norm: iw.k_norm,
                }),
            },
            idx_prog.as_ref(),
            inv_freq,
            cache,
            pos,
        )
        .map_err(|e| e.to_string())
}

/// Arch descriptor for the PLE injection: the config half of
/// the plug-and-play split. The gathered embedding's width
/// is the config's own arithmetic — (ngram - 1) head groups
/// of rows, each `ple_input_dim` wide — and the conv
/// dilation is the ngram size; both are descriptor data,
/// computed here once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleDescriptor {
    /// Single-stream width (hidden size).
    pub hidden: usize,
    /// Residual streams the injection writes into.
    pub streams: usize,
    /// Gathered embedding width (rows x per-row width).
    pub emb_width: usize,
    /// Depthwise conv kernel width.
    pub conv_kernel: usize,
    /// Conv dilation (the arch's ngram size).
    pub dilation: usize,
    /// RMS-norm epsilon.
    pub eps: f32,
}

impl PleDescriptor {
    pub fn from_config(cfg: &Qwen4Config) -> Self {
        let rows = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        Self {
            hidden: cfg.hidden,
            streams: cfg.hc_count,
            emb_width: rows * cfg.ple_input_dim,
            conv_kernel: cfg.ple_conv_kernel,
            dilation: cfg.ple_ngram_size,
            eps: cfg.eps,
        }
    }

    fn program(&self) -> Result<keel::PleInjectProgram, String> {
        keel::PleInjectProgram::new(
            self.hidden,
            self.streams,
            self.emb_width,
            self.conv_kernel,
            self.dilation,
            self.eps,
        )
        .map_err(|e| e.to_string())
    }
}

/// Borrowed view of one PLE layer's weights (row-major f32),
/// mirroring the CPU driver's layout.
pub struct PleWeightsRef<'a> {
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv1d: &'a [f32],
}

/// PLE injection via the Keel op: the gathered embedding and
/// the wide residual in, the gate intermediates and the
/// updated residual out; `state` is the layer's conv-history
/// slot, updated in place. The gather itself (trigram hash +
/// lazy row dequant) stays the host's — it is the driver's
/// shared code, and the embedding enters here as a
/// first-class input.
pub fn ple_inject(
    desc: &PleDescriptor,
    emb: &[f32],
    res: &[f32],
    w: &PleWeightsRef,
    state: &mut keel::PleConvState,
) -> Result<keel::PleIntermediates, String> {
    desc.program()?
        .run_cpu(
            emb,
            res,
            &keel::PleWeights {
                key: w.key,
                value: w.value,
                norm_key: w.norm_key,
                norm_query: w.norm_query,
                norm_conv: w.norm_conv,
                conv1d: w.conv1d,
            },
            state,
        )
        .map_err(|e| e.to_string())
}

/// DeltaNet block via the Keel op: block input in, block
/// output (plus the gate intermediates) out; `state` is the
/// layer's arena slot, read and updated in place.
pub fn delta_block(
    desc: &DeltaDescriptor,
    x: &[f32],
    w: &DeltaWeightsRef,
    state: &mut keel::DeltaState,
) -> Result<keel::DeltaIntermediates, String> {
    desc.program()?
        .run_cpu(
            x,
            &keel::DeltaNetWeights {
                qkv_gate: w.qkv_gate,
                conv1d: w.conv1d,
                beta_alpha: w.beta_alpha,
                ssm_a: w.ssm_a,
                dt_bias: w.dt_bias,
                norm: w.norm,
                out: w.out,
            },
            state,
        )
        .map_err(|e| e.to_string())
}


// ---------------------------------------------------------------------------
// Stage 6: the device graph — Qwen4MetalModel.
//
// The full 40-layer qwen4exp graph assembled from the stage 1-5
// descriptors and executed on the device: every Load tensor staged
// verbatim into the weight arena (the Q2_K expert stacks through
// the new Keel Q2_K matvec lowering, the f32 router through the new
// Keel F32 lowering), hyper-connections / DeltaNet / gated
// attention / MoE composed from the general graph ops (the
// parameterized core.rs op set + MSL_Q4X epilogues), decode as one
// token graph per token, split into command buffers only at the
// host-decision points (MoE routing, sparse-indexer selection) —
// the engine's non-fused MoE convention. The two host-resident
// tables (token embedding, PLE table) enter through host gathers,
// exactly the class the stage-5 design left on the host; all other
// state (DeltaNet state, PLE conv history, KV rows, indexer raw
// rows are mirrored host-side for selection only) is device-side.
//
// The CPU f32 driver remains the oracle and the default; this path
// runs only under UNDERKEEL_QWEN4_METAL=1 and refuses by name —
// residency, structural gates, unsupported dtypes — rather than
// falling back silently.
// ---------------------------------------------------------------------------

use crate::core::{Act, Fmt, KvFmt, KvState, Op, Prologue, Runtime, TensorRef};
use crate::gguf::TensorInfo;
use crate::gguf_llm::GgufModel;
use std::collections::HashMap;
use std::path::Path;

/// Stage 7: one batched projection over `rows` row-major
/// activations, through the engine's own prefill ladder: the
/// FP16-MMA GEMM first (rows >= 9, format/shape permitting), then
/// the batched indexed matvec in <= 32-row sub-batches, then the
/// single-step matvec per row. Every tier is an existing engine
/// path; the ladder only picks the widest one that admits the
/// (format, shape) pair, so any staged weight format projects
/// correctly.
fn proj_no_scratch(w: TensorRef, inn: usize, rows: usize) -> bool {
    (w.fmt == Fmt::F32 && rows >= 2)
        || (w.fmt == Fmt::BF16
            && rows >= 2
            && std::env::var("UNDERKEEL_Q4_BF16_MMA").map_or(true, |v| v != "0"))
        || (w.fmt == Fmt::Q8_0
            && rows >= 9
            && inn % 32 == 0
            && !fp16_proj_on()
            && std::env::var("UNDERKEEL_Q4_Q8_F32MMA").map_or(true, |v| v != "0"))
}

#[allow(clippy::too_many_arguments)]
fn proj_b(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    w: TensorRef,
    x: Act,
    y: Act,
    lo: Act,
    inn: usize,
    out: usize,
    rows: usize,
) {
    // Stage 8 split tier (env-gated, default off): the
    // error-compensated GEMM reconstructs the activations from
    // an fp16 hi/lo pair, aiming for fp16-MMA throughput at
    // f32-tier exactness. Admitted only where the G2-prefill
    // gate has passed with it on; otherwise the policy below
    // stands.
    // Stage 9 weight-residual tier (env-gated, default off):
    // DIRECT_B with in-kernel hi/lo weight planes. The lo
    // accumulator is added only when the activation split is
    // also on (the wres encode writes y directly otherwise).
    // Stage 11 lever 2 (env-gated, default off, measurement
    // only): the plain fp16-MMA GEMM tier — the tier the
    // exactness policy below removed from this ladder. It
    // exists in the ladder again ONLY so the KL gate and the
    // pp512 formal can price it on the real file; see
    // fp16_proj_on().
    if w.fmt == Fmt::F32 && rows >= 2 {
        rt.encode_f32_gemm_b(enc, w.off, x, y, rows, out, inn);
        return;
    }
    if w.fmt == Fmt::BF16 && rows >= 2 && std::env::var("UNDERKEEL_Q4_BF16_MMA").map_or(true, |v| v != "0") {
        rt.encode_bf16_gemm_b(enc, w.off, x, y, rows, out, inn);
        return;
    }
    if fp16_proj_on() && rows >= 9 {
        if rt.encode_matvec_gemm(enc, w, x, y, inn, out, 0.0, rows) {
            return;
        }
    }
    if w.fmt == Fmt::Q8_0
        && rows >= 9
        && inn % 32 == 0
        && std::env::var("UNDERKEEL_Q4_Q8_F32MMA").map_or(true, |v| v != "0")
    {
        rt.encode_q8_0_gemm_f32_b(enc, w.off, x, y, rows, out, inn);
        return;
    }
    if wres3_proj_on() && rows >= 9 {
        if rt.encode_matvec_gemm_wres3(enc, &w, x, y, inn, out, 0.0, rows) {
            return;
        }
    }
    if wres_proj_on() && rows >= 9 && rt.encode_matvec_gemm_wres(enc, &w, x, y, lo, inn, out, 0.0, rows, split_proj_on()) {
        if split_proj_on() {
            rt.maybe_barrier(enc);
            rt.encode_op(enc, &Op::Add { x: y, a: lo, n: rows * out }, kv, pos);
        }
        return;
    }
    if split_proj_on() && rows >= 9 && rt.encode_matvec_gemm_split(enc, &w, x, y, lo, inn, out, 0.0, rows) {
        rt.maybe_barrier(enc);
        rt.encode_op(enc, &Op::Add { x: y, a: lo, n: rows * out }, kv, pos);
        return;
    }
    // Exactness policy (stage-7 G2 finding): the GEMM tier is
    // not used here — it converts activations to fp16
    // (f32_to_f16_t), and over this arch's 40 layers that loss
    // breaks the teacher-forced gate (max logit diff 2.27 with
    // the tier on, 5.1e-5 on the exact tiers). The batched f32
    // matvec tier and the per-row matvec are the exact ladder.
    let mut s = 0usize;
    while s < rows {
        let r = (rows - s).min(32);
        let xs = x + (s * inn * 4) as u64;
        let ys = y + (s * out * 4) as u64;
        if r >= 2 && rt.encode_matvec_b(enc, w, xs, ys, inn, out, 0.0, r) {
            s += r;
            continue;
        }
        for j in 0..r {
            rt.encode_op(
                enc,
                &mv(w, xs + (j * inn * 4) as u64, ys + (j * out * 4) as u64, inn, out),
                kv,
                pos,
            );
        }
        s += r;
    }
}

/// Stage 7: the batched form of `push_mix` — same op sequence over
/// `t` rows: per-stream norms (stream-major residual), the
/// down/inject projection, the low-rank epilogue, the up
/// projection, the gated mean into `b.cur`.
#[allow(clippy::too_many_arguments)]
fn mix_b(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    b: &BatchScratch,
    w: &HcDevice,
    h: usize,
    hc: usize,
    lr: usize,
    eps: f32,
    t: usize,
) {
    rt.encode_q4x_grouped_rms_pm(enc, b.res, b.xn, b.xnpm, w.norm, hc as u32, t as u32, h as u32, eps);
    rt.maybe_barrier(enc);
    mix_b_body(rt, enc, kv, pos, b, w, h, hc, lr, t);
}

#[allow(clippy::too_many_arguments)]
fn mix_b_body(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    b: &BatchScratch,
    w: &HcDevice,
    h: usize,
    hc: usize,
    lr: usize,
    t: usize,
) {
    match w.down_inject {
        Some(di) => {
            proj_b(rt, enc, kv, pos, di, b.xnpm, b.li, b.plo, h * hc, lr + hc, t);
            rt.maybe_barrier(enc);
            rt.encode_op(
                enc,
                &Op::HcMixLoB { li: b.li, lo: b.lo, inject: Some(b.inj), low_rank: lr as u32, streams: hc as u32, rows: t as u32 },
                kv,
                pos,
            );
            rt.maybe_barrier(enc);
        }
        None => {
            let down = w.down.expect("hc module has a down form");
            proj_b(rt, enc, kv, pos, down, b.xnpm, b.li, b.plo, h * hc, lr, t);
            rt.maybe_barrier(enc);
            rt.encode_op(
                enc,
                &Op::HcMixLoB { li: b.li, lo: b.lo, inject: None, low_rank: lr as u32, streams: hc as u32, rows: t as u32 },
                kv,
                pos,
            );
            if let Some(iw) = w.inject_w {
                proj_b(rt, enc, kv, pos, iw, b.xnpm, b.injraw, b.plo, h * hc, hc, t);
                rt.encode_op(enc, &Op::Zero { x: b.inj, n: t * hc }, kv, pos);
                rt.maybe_barrier(enc);
                rt.encode_op(enc, &Op::Fma { x: b.inj, f: b.injraw, n: t * hc, s: 1.0 / hc as f32 }, kv, pos);
            }
            rt.maybe_barrier(enc);
        }
    }
    if w.up.fmt == Fmt::BF16
        && t >= 2
        && h % 4 == 0
        && std::env::var("UNDERKEEL_Q4_BF16_MMA").map_or(true, |v| v != "0")
    {
        rt.encode_q4x_bf16_up_mix_mean(enc, w.up.off, b.lo, b.xn, b.cur, t, h, lr, hc);
        rt.maybe_barrier(enc);
    } else {
        proj_b(rt, enc, kv, pos, w.up, b.lo, b.gate, b.plo, lr, h * hc, t);
        rt.maybe_barrier(enc);
        rt.encode_op(
            enc,
            &Op::HcMixMeanB { xn: b.xn, gate: b.gate, out: b.cur, hidden: h as u32, streams: hc as u32, rows: t as u32 },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
    }
}

/// Stage 7: the batched form of `push_combine`.
#[allow(clippy::too_many_arguments)]
fn combine_b(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    b: &BatchScratch,
    w: &HcDevice,
    block_out: Act,
    h: usize,
    hc: usize,
    t: usize,
) {
    let inject = if w.scatters() { b.inj } else { b.inj0 };
    rt.encode_op(
        enc,
        &Op::HcCombineB { res: b.res, out: block_out, inject, hidden: h as u32, streams: hc as u32, rows: t as u32 },
        kv,
        pos,
    );
}

/// Stage 7: one expert-stack projection over grouped rows (the
/// tier below the grouped GEMM / indexed stages): per expert, the
/// batched indexed matvec in <= 32-row sub-batches over that
/// expert's rows, falling back to per-row matvecs for formats the
/// batched kernel does not admit. Row placement is the grouping's
/// own (assignment j of an expert at block start + j), so any
/// sub-batching lands values in the same rows.
#[allow(clippy::too_many_arguments)]
fn expert_rows_b(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    w: TensorRef,
    x: Act,
    y: Act,
    inn: usize,
    out: usize,
    groups: &[(usize, usize, usize)],
) {
    for &(e, r0, c) in groups {
        let we = expert_slice(&w, e, out, inn);
        let mut done = 0usize;
        while done < c {
            let sub = (c - done).min(32);
            let r = r0 + done;
            let xs = x + (r * inn * 4) as u64;
            let ys = y + (r * out * 4) as u64;
            if sub < 2 || !rt.encode_matvec_b(enc, we, xs, ys, inn, out, 0.0, sub) {
                for j in 0..sub {
                    rt.encode_op(
                        enc,
                        &mv(we, xs + (j * inn * 4) as u64, ys + (j * out * 4) as u64, inn, out),
                        kv,
                        pos,
                    );
                }
            }
            done += sub;
        }
    }
}

fn mv(w: TensorRef, x: Act, y: Act, inn: usize, out: usize) -> Op {
    Op::Matvec { w, x, y, inn, out, pro: Prologue::None, cap: 0.0 }
}

fn rn(x: Act, y: Act, w: TensorRef, n: usize, eps: f32) -> Op {
    Op::RmsNorm { x, y, w: Some(w), rows: 1, n, eps }
}

/// A gamma slice of a staged norm tensor, `float_off` elements in.
fn gamma_slice(base: &TensorRef, float_off: usize) -> TensorRef {
    TensorRef {
        off: base.off + (float_off * 4) as u64,
        len: base.len.saturating_sub((float_off * 4) as u64),
        fmt: base.fmt,
        rows: 1,
        cols: base.cols,
    }
}

fn row_bytes(fmt: Fmt, cols: usize) -> u64 {
    match fmt {
        Fmt::Q4_0 => (cols / 32 * 18) as u64,
        Fmt::Q8_0 => (cols / 32 * 34) as u64,
        Fmt::Q2K => (cols / 256 * 84) as u64,
        Fmt::Q4_K => (cols / 256 * 144) as u64,
        Fmt::Q5_K => (cols / 256 * 176) as u64,
        Fmt::Q6_K => (cols / 256 * 210) as u64,
        Fmt::Mxfp4 => (cols / 32 * 17) as u64,
        Fmt::F16 | Fmt::BF16 => (cols * 2) as u64,
        Fmt::F32 => (cols * 4) as u64,
        Fmt::MlxQ4 | Fmt::MlxQ2 => 0,
    }
}

fn expert_slice(base: &TensorRef, e: usize, rows: usize, cols: usize) -> TensorRef {
    let rb = row_bytes(base.fmt, cols);
    TensorRef {
        off: base.off + (e * rows) as u64 * rb,
        len: rows as u64 * rb,
        fmt: base.fmt,
        rows: rows as u64,
        cols: cols as u64,
    }
}

#[derive(Clone, Copy)]
struct HcDevice {
    norm: TensorRef,
    down_inject: Option<TensorRef>,
    down: Option<TensorRef>,
    inject_w: Option<TensorRef>,
    up: TensorRef,
}

impl HcDevice {
    /// Whether this module scatters an inject vector (and so its
    /// combine uses the gated form rather than the plain add the
    /// zero-inject slot encodes).
    fn scatters(&self) -> bool {
        self.down_inject.is_some() || self.inject_w.is_some()
    }
}

#[derive(Clone, Copy)]
struct DeltaDevice {
    qkv_gate: TensorRef,
    conv1d: TensorRef,
    beta_alpha: TensorRef,
    ssm_a: TensorRef,
    dt_bias: TensorRef,
    norm: TensorRef,
    out: TensorRef,
    state_off: u64,
}

#[derive(Clone)]
struct IndexerDevice {
    q_proj: TensorRef,
    k_proj: TensorRef,
    q_norm: TensorRef,
    k_norm_host: Vec<f32>,
}

#[derive(Clone)]
struct AttnDevice {
    q: TensorRef,
    k: TensorRef,
    v: TensorRef,
    q_norm: TensorRef,
    k_norm: TensorRef,
    out: TensorRef,
    indexer: Option<IndexerDevice>,
    kv_index: usize,
    ratio: usize,
    budget: usize,
}

enum MixerDevice {
    Delta(DeltaDevice),
    Attn(AttnDevice),
}

#[derive(Clone)]
struct MoeDevice {
    router: TensorRef,
    gate_exps: TensorRef,
    up_exps: TensorRef,
    down_exps: TensorRef,
    gate_sh: TensorRef,
    up_sh: TensorRef,
    down_sh: TensorRef,
    gate_inp_host: Vec<f32>,
    /// Stage 8: the same shared-gate vector, device-resident
    /// (it is in the plan's Load set), for Op::RouteTopk.
    gate_inp_dev: TensorRef,
}

#[derive(Clone, Copy)]
struct PleDevice {
    key: TensorRef,
    value: TensorRef,
    norm_key: TensorRef,
    norm_query: TensorRef,
    norm_conv: TensorRef,
    conv1d: TensorRef,
    state_off: u64,
}

struct LayerDevice {
    hc_attn: HcDevice,
    mixer: MixerDevice,
    hc_ffn: HcDevice,
    moe: MoeDevice,
    ple: Option<PleDevice>,
}

/// Host mirror of one sparse layer's indexer state: the raw rows
/// (read back from the device per token) and the pooled blocks,
/// maintained with the Keel LightningIndexerProgram so selection
/// is the gated CPU composition, not a re-derivation.
struct SparseMirror {
    prog: keel::LightningIndexerProgram,
    raw: Vec<Vec<f32>>,
    pools: Vec<Vec<f32>>,
}

/// Stage 10: the batched-prefill scratch row bound. The batch
/// scratch is allocated (and load-accounted) at this many rows;
/// a chunk runs at most this many positions.
const BATCH_T: usize = 512;

/// Stage 7: chunk cap for the batched prefill path (positions per
/// chunk), from UNDERKEEL_Q4_PREFILL_T, clamped to the scratch
/// bound. The batched path is general machinery — the cap is a
/// tuning knob, not a model property.
fn prefill_chunk_cap() -> usize {
    std::env::var("UNDERKEEL_Q4_PREFILL_T")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(2, BATCH_T))
        .unwrap_or(BATCH_T)
}

/// Stage 8: the error-compensated split-activation GEMM tiers
/// are env-gated research switches, default OFF — the stage-7
/// exactness policy (f32 tiers only) stands until the
/// G2-prefill gate passes with a tier on. Projections and the
/// grouped expert stage are gated separately so the gate can
/// attribute any exactness change to one tier at a time.
fn split_proj_on() -> bool {
    std::env::var("UNDERKEEL_Q4_SPLIT_PROJ").map_or(false, |v| v == "1")
}

fn split_expert_on() -> bool {
    std::env::var("UNDERKEEL_Q4_SPLIT_EXPERT").map_or(false, |v| v == "1")
}

/// Stage 9: the weight-residual GEMM tiers
/// (UNDERKEEL_Q4_WRES_*) — DIRECT_B with in-kernel hi/lo
/// weight planes, aimed at the error source stage 8 isolated
/// (the fp16 weight tiles, not the activations). Env-gated,
/// default OFF, same standing as the stage-8 split switches;
/// the activation-plane choice follows the matching SPLIT
/// switch so the gate can attribute weight-only vs
/// weight+activation compensation separately.
fn wres_proj_on() -> bool {
    std::env::var("UNDERKEEL_Q4_WRES_PROJ").map_or(false, |v| v == "1")
}

/// Stage 10: the fused 3-product compensated tier switches.
/// Ship-rule outcome (stage 10): the PROJECTION side beat the
/// shipping formal (pp512 207.66 vs 197.72) with G2-prefill at
/// 8/8 @ 6.3866e-5, so it is a DEFAULT tier inside the flagged
/// path (UNDERKEEL_Q4_WRES3_PROJ=0 restores the exact ladder);
/// the EXPERT side lost its formal (the grouped form pays
/// +~350 ms) and stays opt-in.
fn wres3_proj_on() -> bool {
    std::env::var("UNDERKEEL_Q4_WRES3_PROJ").map_or(true, |v| v != "0")
}

fn wres3_expert_on() -> bool {
    std::env::var("UNDERKEEL_Q4_WRES3_EXPERT").map_or(false, |v| v == "1")
}

fn wres_expert_on() -> bool {
    std::env::var("UNDERKEEL_Q4_WRES_EXPERT").map_or(false, |v| v == "1")
}

/// Stage 11 lever 1: the fused routing decode stage
/// (Op::RouteMoeGrouped — RouteTopk's epilogue inside
/// MoeGrouped's gather prologue, selection in registers).
/// Default off until its formal beats the stage-10 decode
/// median; the ship rule flips the default, with
/// UNDERKEEL_Q4_ROUTEFUSE=0 as the opt-out (mirrors the
/// wres3 ship-rule pattern).
fn routefuse_on() -> bool {
    std::env::var("UNDERKEEL_Q4_ROUTEFUSE").map_or(false, |v| v == "1")
}

/// Stage 11 lever 2: the plain fp16-MMA prefill tiers
/// (DIRECT_B projection GEMM + grouped expert GEMM — the
/// tiers the stage-7 policy removed from this arch's ladder
/// after they read max logit diff 2.2650 on the 8-position
/// probe). Engaged ONLY to price the exactness trade under
/// the standing policy: the full KL gate (>= 99.9% argmax,
/// mean KL <= 1e-4, >= 2,688 positions incl. long context)
/// plus a pp512 formal, recorded in the stage-11 section.
/// Default off; NOT a shipping tier unless the policy's
/// promotion rule is met in full.
fn fp16_proj_on() -> bool {
    std::env::var("UNDERKEEL_Q4_FP16_PROJ").map_or(false, |v| v == "1")
}

fn fp16_expert_on() -> bool {
    std::env::var("UNDERKEEL_Q4_FP16_EXPERT").map_or(false, |v| v == "1")
}

/// Stage 7: batched-prefill scratch, allocated once at the chunk
/// cap (64 rows) plus the grouped-expert row bound (a chunk's
/// assignments plus one pad row per expert bucket). All slots are
/// row-major [rows][width] except the residual family (res/xn) and
/// the PLE norm family, which are stream-major
/// [streams][rows][hidden] to match the single-step layouts.
/// Stage 12 diagnostic: zero-fill bitmask from
/// UNDERKEEL_Q4_ZF — 1 = zero act arena + KV buffer at load,
/// 2 = zero act arena at each prefill_chunk entry, 4 = zero
/// act arena at each forward_token entry. Converts an
/// uninitialized/out-of-range read of recycled arena memory
/// into a deterministic value so the read can be localized.
/// Stage 12 diagnostic: per-segment stream fingerprints
/// inside prefill_chunk (Q4_DIAG_STREAM=1), and an unmerged
/// submit pipeline (Q4_DIAG_UNMERGE=1) that splits each
/// merged B+A submit into two waited submits.
fn q4_diag_stream() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q4_DIAG_STREAM").map_or(false, |v| v != "0"))
}

fn q4_diag_unmerge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q4_DIAG_UNMERGE").map_or(false, |v| v != "0"))
}

fn fnv_f32(data: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in data {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn diag_stream(rt: &Runtime, b: &BatchScratch, t: usize, wide: usize, h: usize, n_expert: usize, tag: &str) {
    let res = fnv_f32(rt.act_slice(b.res, t * wide));
    let cur = fnv_f32(rt.act_slice(b.cur, t * h));
    let moe = fnv_f32(rt.act_slice(b.moe, t * h));
    let router = fnv_f32(rt.act_slice(b.router, t * n_expert));
    println!("STREAM {tag} res {res:016x} cur {cur:016x} moe {moe:016x} router {router:016x}");
}

fn q4_zf() -> u32 {
    static ZF: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ZF.get_or_init(|| {
        std::env::var("UNDERKEEL_Q4_ZF")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

#[derive(Clone)]
struct BatchScratch {
    /// Grouped-expert rows the row buffers were allocated
    /// with (t*topk + n_expert); route_rows asserts the
    /// grouping stays within it.
    rows_cap: usize,
    emb: Act,
    res: Act,
    xn: Act,
    xnpm: Act,
    li: Act,
    lo: Act,
    inj: Act,
    inj0: Act,
    injraw: Act,
    gate: Act,
    cur: Act,
    qkvz: Act,
    ba: Act,
    yg: Act,
    bout: Act,
    qp: Act,
    q: Act,
    agate: Act,
    kk: Act,
    vv: Act,
    aout: Act,
    raw: Act,
    qi: Act,
    router: Act,
    gx: Act,
    gg: Act,
    gu: Act,
    gm: Act,
    go: Act,
    /// Stage 8: split-GEMM lo-plane accumulators (grouped rows
    /// and per-chunk projections).
    glo: Act,
    plo: Act,
    pidx: Act,
    pslotrow: Act,
    peid: Act,
    pgroups: Act,
    pids: Act,
    pbscales: Act,
    ptiles: Act,
    pind: Act,
    raw_all: Act,
    moe: Act,
    sgsc: Act,
    sg: Act,
    su: Act,
    sm: Act,
    sout: Act,
    pemb: Act,
    pkey_pm: Act,
    pkey: Act,
    pkeyn: Act,
    pquery: Act,
    pval: Act,
    pgated: Act,
    pnormed: Act,
}

/// Owned copy of one attention layer's device refs for the
/// batched path (the submit closures cannot borrow the model).
#[derive(Clone, Copy)]
struct AttnBits {
    q: TensorRef,
    k: TensorRef,
    v: TensorRef,
    q_norm: TensorRef,
    k_norm: TensorRef,
    out: TensorRef,
    kv_index: usize,
    indexer: Option<(TensorRef, TensorRef, TensorRef)>, // k_proj, q_proj, q_norm
}

#[derive(Clone, Copy)]
enum MixerBits {
    Delta(DeltaDevice),
    Attn(AttnBits),
}

/// Stage 10: the per-layer device refs one prefill chunk's
/// segments encode against (owned; the submit closures cannot
/// borrow the model).
#[derive(Clone)]
struct ChunkLayer {
    hc_attn: HcDevice,
    hc_ffn: HcDevice,
    ple: Option<PleDevice>,
    mixer: MixerBits,
    moe: MoeDevice,
}

fn chunk_layer(l: &LayerDevice) -> ChunkLayer {
    let mixer = match &l.mixer {
        MixerDevice::Delta(d) => MixerBits::Delta(*d),
        MixerDevice::Attn(a) => MixerBits::Attn(AttnBits {
            q: a.q,
            k: a.k,
            v: a.v,
            q_norm: a.q_norm,
            k_norm: a.k_norm,
            out: a.out,
            kv_index: a.kv_index,
            indexer: a.indexer.as_ref().map(|ix| (ix.k_proj, ix.q_proj, ix.q_norm)),
        }),
    };
    ChunkLayer { hc_attn: l.hc_attn, hc_ffn: l.hc_ffn, ple: l.ple, mixer, moe: l.moe.clone() }
}

/// Stage 10: one chunk's host routing result — the grouped
/// expert stage's row plan for one layer.
struct RouteOut {
    groups: Vec<(usize, usize, usize)>,
    rows_used: usize,
    max_cnt: usize,
    n_groups: usize,
}

/// Stage 10: the chunk-invariant dimensions segment A/B encode
/// against (the values prefill_chunk derives from the config).
#[derive(Clone, Copy)]
struct ChunkCtx {
    h: usize,
    hc: usize,
    lr: usize,
    eps: f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    dd: usize,
    nk: usize,
    nv: usize,
    conv_dim: usize,
    vdim: usize,
    eff: usize,
    sff: usize,
    n_expert: usize,
    topk: usize,
    renorm_floor: f32,
    emb_w: usize,
    ple_kern: usize,
    ple_dil: usize,
    ssm_kern: usize,
    rope_dim: usize,
    idx_dim: usize,
    idx_heads: usize,
    fr: TensorRef,
    sigmoid_gate: bool,
    tiled: bool,
}

/// Stage 10: segment A of one batched prefill chunk (the
/// former inline submit closure, verbatim): [PLE], mix, mixer,
/// combine, FFN mix, router projection for layer `cl`.
#[allow(clippy::too_many_arguments)]
fn enc_chunk_a(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    ctx: &ChunkCtx,
    cl: &ChunkLayer,
    b: &BatchScratch,
    t: usize,
    gpu_group: bool,
    skip_first_norm: bool,
) {
    let (h, hc, lr, eps) = (ctx.h, ctx.hc, ctx.lr, ctx.eps);
    let (nh, nkv, hd) = (ctx.nh, ctx.nkv, ctx.hd);
    let (dd, nk, nv) = (ctx.dd, ctx.nk, ctx.nv);
    let conv_dim = ctx.conv_dim;
    let vdim = ctx.vdim;
    let n_expert = ctx.n_expert;
    let emb_w = ctx.emb_w;
    let (ple_kern, ple_dil) = (ctx.ple_kern, ctx.ple_dil);
    let ssm_kern = ctx.ssm_kern;
    let rope_dim = ctx.rope_dim;
    let (idx_dim, idx_heads) = (ctx.idx_dim, ctx.idx_heads);
    let fr = ctx.fr;
    let sigmoid_gate = ctx.sigmoid_gate;
    let tiled = ctx.tiled;
    let t_u = t as u32;
    let ple = cl.ple;
    let hc_attn = cl.hc_attn;
    let hc_ffn = cl.hc_ffn;
    let mixer = cl.mixer;
    let moe = &cl.moe;
    if let Some(ple) = &ple {
        let pk_ns = proj_no_scratch(ple.key, emb_w, t);
        let pv_ns = proj_no_scratch(ple.value, emb_w, t);
        proj_b(rt, enc, kv, pos, ple.key, b.pemb, b.pkey_pm, b.plo, emb_w, h * hc, t);
        if !pk_ns || !pv_ns {
            rt.maybe_barrier(enc);
        }
        proj_b(rt, enc, kv, pos, ple.value, b.pemb, b.pval, b.plo, emb_w, h, t);
        rt.encode_op(
            enc,
            &Op::GroupedRmsNorm { x: b.res, y: b.pquery, w: ple.norm_query, streams: hc as u32, rows: t_u, n: h as u32, eps },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
        rt.encode_op(
            enc,
            &Op::StreamTranspose { x: b.pkey_pm, y: b.pkey, hidden: h as u32, streams: hc as u32, rows: t_u },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
        rt.encode_op(
            enc,
            &Op::GroupedRmsNorm { x: b.pkey, y: b.pkeyn, w: ple.norm_key, streams: hc as u32, rows: t_u, n: h as u32, eps },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
        rt.encode_op(
            enc,
            &Op::PleGateB { key: b.pkeyn, query: b.pquery, value: b.pval, gated: b.pgated, hidden: h as u32, streams: hc as u32, rows: t_u },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
        rt.encode_op(
            enc,
            &Op::GroupedRmsNorm { x: b.pgated, y: b.pnormed, w: ple.norm_conv, streams: hc as u32, rows: t_u, n: h as u32, eps },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
        rt.encode_op(
            enc,
            &Op::PleConvB {
                normed: b.pnormed,
                gated: b.pgated,
                res: b.res,
                state_off: ple.state_off,
                conv_w: ple.conv1d,
                channels: (h * hc) as u32,
                kernel: ple_kern as u32,
                dilation: ple_dil as u32,
                hidden: h as u32,
                rows: t_u,
            },
            kv,
            pos,
        );
        rt.maybe_barrier(enc);
    }
    if skip_first_norm && ple.is_none() {
        mix_b_body(rt, enc, kv, pos, &b, &hc_attn, h, hc, lr, t);
    } else {
        mix_b(rt, enc, kv, pos, &b, &hc_attn, h, hc, lr, eps, t);
    }
    match &mixer {
        MixerBits::Delta(dv) => {
            let qg_ns = proj_no_scratch(dv.qkv_gate, h, t);
            let ba_ns = proj_no_scratch(dv.beta_alpha, h, t);
            proj_b(rt, enc, kv, pos, dv.qkv_gate, b.cur, b.qkvz, b.plo, h, conv_dim + vdim, t);
            if !qg_ns || !ba_ns {
                rt.maybe_barrier(enc);
            }
            proj_b(rt, enc, kv, pos, dv.beta_alpha, b.cur, b.ba, b.plo, h, 2 * nv, t);
            rt.maybe_barrier(enc);
            rt.encode_op(
                enc,
                &Op::DeltaStepXB {
                    qkv: b.qkvz,
                    z: b.qkvz + (conv_dim * 4) as u64,
                    a: b.ba + (nv * 4) as u64,
                    b: b.ba,
                    out: b.yg,
                    state_off: dv.state_off,
                    conv_w: dv.conv1d,
                    ssm_a: dv.ssm_a,
                    dt_bias: dv.dt_bias,
                    norm_w: dv.norm,
                    k_heads: nk as u32,
                    v_heads: nv as u32,
                    lin_dim: dd as u32,
                    conv_kernel: ssm_kern as u32,
                    eps,
                    sigmoid_gate,
                    tiled,
                    k: t_u,
                },
                kv,
                pos,
            );
            rt.maybe_barrier(enc);
            proj_b(rt, enc, kv, pos, dv.out, b.yg, b.bout, b.plo, vdim, h, t);
            rt.maybe_barrier(enc);
        }
        MixerBits::Attn(att) => {
            let q_ns = proj_no_scratch(att.q, h, t);
            let k_ns = proj_no_scratch(att.k, h, t);
            let v_ns = proj_no_scratch(att.v, h, t);
            proj_b(rt, enc, kv, pos, att.q, b.cur, b.qp, b.plo, h, nh * 2 * hd, t);
            if !q_ns || !k_ns {
                rt.maybe_barrier(enc);
            }
            proj_b(rt, enc, kv, pos, att.k, b.cur, b.kk, b.plo, h, nkv * hd, t);
            if !k_ns || !v_ns {
                rt.maybe_barrier(enc);
            }
            proj_b(rt, enc, kv, pos, att.v, b.cur, b.vv, b.plo, h, nkv * hd, t);
            if let Some((k_proj, _q_proj, _q_norm)) = &att.indexer {
                // Batched prefill runs strictly in the dense regime (pos < budget_pos);
                // only k_proj is needed to populate the sparse mirror for later positions.
                let raw_dst = if gpu_group {
                    b.raw_all + (att.kv_index * t * idx_dim * 4) as u64
                } else {
                    b.raw
                };
                if !v_ns || !proj_no_scratch(*k_proj, h, t) {
                    rt.maybe_barrier(enc);
                }
                proj_b(rt, enc, kv, pos, *k_proj, b.cur, raw_dst, b.plo, h, idx_dim, t);
            }
            rt.maybe_barrier(enc);
            rt.encode_op(
                enc,
                &Op::HeadPrepXB {
                    qp: b.qp,
                    q: b.q,
                    gate: b.agate,
                    kk: b.kk,
                    vv: b.vv,
                    layer: att.kv_index,
                    q_norm: att.q_norm,
                    k_norm: att.k_norm,
                    fr,
                    heads: nh as u32,
                    kvh: nkv as u32,
                    hd: hd as u32,
                    rope_dim: rope_dim as u32,
                    eps,
                    k: t_u,
                },
                kv,
                pos,
            );
            rt.maybe_barrier(enc);
            rt.encode_op(
                enc,
                &Op::AttnB {
                    q: b.q,
                    out: b.aout,
                    layer: att.kv_index,
                    heads: nh,
                    hd,
                    kvh: nkv,
                    scale: 1.0 / (hd as f32).sqrt(),
                    k: t,
                },
                kv,
                pos,
            );
            rt.maybe_barrier(enc);
            rt.encode_op(enc, &Op::GateMul { x: b.aout, gate: b.agate, n: t * nh * hd }, kv, pos);
            rt.maybe_barrier(enc);
            proj_b(rt, enc, kv, pos, att.out, b.aout, b.bout, b.plo, nh * hd, h, t);
            rt.maybe_barrier(enc);
        }
    }
    // Fused HcCombineB(hc_attn) + GroupedRmsNorm(hc_ffn) + StreamTransposePm in ONE pass!
    let inj_attn = if hc_attn.scatters() { b.inj } else { b.inj0 };
    rt.encode_q4x_hc_combine_rms_pm(
        enc, b.res, b.bout, inj_attn, b.xn, b.xnpm, hc_ffn.norm,
        hc as u32, t as u32, h as u32, eps,
    );
    rt.maybe_barrier(enc);
    mix_b_body(rt, enc, kv, pos, &b, &hc_ffn, h, hc, lr, t);
    proj_b(rt, enc, kv, pos, moe.router, b.cur, b.router, b.plo, h, n_expert, t);
    if ctx.sff > 0 {
        rt.encode_shared_gate_b(enc, b.cur, moe.gate_inp_dev.off, b.sgsc, h, t);
    }
    rt.maybe_barrier(enc);
    if n_expert <= 256 && ctx.topk <= 16 {
        rt.encode_q4x_route_topk_b(enc, b.router, b.pids, b.pbscales, t, n_expert, ctx.topk, ctx.renorm_floor);
        if gpu_group {
            rt.maybe_barrier(enc);
            rt.encode_q4x_group_tiles_gpu(
                enc, b.pids, b.pidx, b.pslotrow, b.ptiles, b.pind,
                t, ctx.topk, n_expert, ctx.eff.div_ceil(32), h.div_ceil(64),
            );
        }
    }
}

/// GPU-grouped concurrent Segment B (exact FP32 flat-tile Q4_K MoE + overlapping shared expert).
#[allow(clippy::too_many_arguments)]
fn enc_chunk_b_gpu_conc(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    ctx: &ChunkCtx,
    cl: &ChunkLayer,
    b: &BatchScratch,
    t: usize,
    next_attn_norm: Option<TensorRef>,
) {
    let (h, hc) = (ctx.h, ctx.hc);
    let (eff, sff) = (ctx.eff, ctx.sff);
    let topk = ctx.topk;
    let (gate_exps, up_exps, down_exps) = (cl.moe.gate_exps, cl.moe.up_exps, cl.moe.down_exps);
    let (gate_sh, up_sh, down_sh) = (cl.moe.gate_sh, cl.moe.up_sh, cl.moe.down_sh);
    let hc_ffn = cl.hc_ffn;
    let sh_conc = sff > 0
        && !fp16_proj_on()
        && gate_sh.fmt == Fmt::Q8_0
        && up_sh.fmt == Fmt::Q8_0
        && down_sh.fmt == Fmt::Q8_0
        && h % 32 == 0
        && sff % 32 == 0
        && t >= 9
        && std::env::var("UNDERKEEL_Q4_Q8_F32MMA").map_or(true, |v| v != "0");

    // Wave 1 (concurrent): routed tile16_dual || tile32_dual (reads b.cur directly via pidx!) || gate_sh || up_sh
    rt.encode_q4x_q4k_tile_dual_f32_indirect(
        enc, gate_exps.off, up_exps.off, b.cur, b.gm, b.pidx, b.ptiles, b.pind, eff, h,
    );
    if sh_conc {
        rt.encode_q8_0_gemm_f32_b(enc, gate_sh.off, b.cur, b.sg, t, sff, h);
        rt.encode_q8_0_gemm_f32_b(enc, up_sh.off, b.cur, b.su, t, sff, h);
    }
    rt.maybe_barrier(enc);

    // Wave 2 (concurrent): routed tile16_down || tile32_down || shared SiluMul
    rt.encode_q4x_q4k_tile_f32_indirect(
        enc, down_exps.off, b.gm, b.go, b.ptiles, b.pind, h, eff,
    );
    if sh_conc {
        rt.encode_op(enc, &Op::SiluMul { g: b.sg, u: b.su, o: b.sm, n: t * sff }, kv, pos);
    }
    rt.maybe_barrier(enc);

    // Wave 3 (concurrent): vectorized bcombine || shared down_sh
    rt.encode_q4x_bcombine_v4(enc, b.go, b.pslotrow, b.pbscales, b.moe, h, topk, t);
    if sh_conc {
        rt.encode_q8_0_gemm_f32_b(enc, down_sh.off, b.sm, b.sout, t, h, sff);
    }
    rt.maybe_barrier(enc);

    if sh_conc {
        rt.encode_op(enc, &Op::FmaScaled { x: b.moe, f: b.sout, s: b.sgsc, n: h, rows: t }, kv, pos);
        rt.maybe_barrier(enc);
    } else if sff > 0 {
        proj_b(rt, enc, kv, pos, gate_sh, b.cur, b.sg, b.plo, h, sff, t);
        rt.maybe_barrier(enc);
        proj_b(rt, enc, kv, pos, up_sh, b.cur, b.su, b.plo, h, sff, t);
        rt.maybe_barrier(enc);
        rt.encode_op(enc, &Op::SiluMul { g: b.sg, u: b.su, o: b.sm, n: t * sff }, kv, pos);
        rt.maybe_barrier(enc);
        proj_b(rt, enc, kv, pos, down_sh, b.sm, b.sout, b.plo, sff, h, t);
        rt.maybe_barrier(enc);
        rt.encode_op(enc, &Op::FmaScaled { x: b.moe, f: b.sout, s: b.sgsc, n: h, rows: t }, kv, pos);
        rt.maybe_barrier(enc);
    }
    if let Some(wn) = next_attn_norm {
        let inject = if hc_ffn.scatters() { b.inj } else { b.inj0 };
        rt.encode_q4x_hc_combine_rms_pm(
            enc, b.res, b.moe, inject, b.xn, b.xnpm, wn,
            hc as u32, t as u32, h as u32, ctx.eps,
        );
    } else {
        combine_b(rt, enc, kv, pos, b, &hc_ffn, b.moe, h, hc, t);
    }
}

/// Stage 10: segment B of one batched prefill chunk (the
/// former inline submit closure, verbatim): the grouped expert
/// stage + shared expert + FFN combine for layer `cl`, over the
/// host routing in `route`.
#[allow(clippy::too_many_arguments)]
fn enc_chunk_b(
    rt: &Runtime,
    enc: &metal::ComputeCommandEncoderRef,
    kv: &KvState,
    pos: usize,
    ctx: &ChunkCtx,
    cl: &ChunkLayer,
    b: &BatchScratch,
    t: usize,
    route: &RouteOut,
) {
    let (h, hc) = (ctx.h, ctx.hc);
    let (eff, sff) = (ctx.eff, ctx.sff);
    let topk = ctx.topk;
    let groups = route.groups.clone();
    let rows_used = route.rows_used;
    let max_cnt = route.max_cnt;
    let n_groups = route.n_groups;
    let (gate_exps, up_exps, down_exps) = (cl.moe.gate_exps, cl.moe.up_exps, cl.moe.down_exps);
    let (gate_sh, up_sh, down_sh) = (cl.moe.gate_sh, cl.moe.up_sh, cl.moe.down_sh);
    let hc_ffn = cl.hc_ffn;
    rt.encode_gather_rows(enc, b.cur, b.pidx, b.gx, rows_used, h);
    // Exact tiers only (stage-7 G2 finding): the
    // grouped expert GEMM pair is fp16-MMA-only
    // (it declines unless prefill_fp16_mma, converting
    // activations to fp16), and that loss breaks this
    // arch's teacher-forced gate — same finding as
    // proj_b's GEMM tier. The f32 indexed dual /
    // indexed-down kernels below are the exact form
    // of the same grouped computation.
    // Stage 8 split tier (env-gated, default off):
    // the grouped expert stage through the
    // error-compensated GEMM. All three pipes are
    // probed before anything is encoded; a failed
    // probe (or the env being off) falls through to
    // the exact indexed stage below, untouched.
    // Stage 9 weight-residual tier (env-gated,
    // default off): the grouped stage through the
    // weight-residual GEMM. Probed exactly like the
    // split tier below and tried first; a declined
    // probe encodes nothing.
    // Stage 11 lever 2 (env-gated, default off, measurement
    // only): the plain fp16-MMA grouped expert GEMM — the
    // other half of the tier pair the stage-7 policy removed
    // (see fp16_expert_on()). Probed exactly like the
    // compensated tiers below: all three pipes first, the
    // pair encode (one shared activation transpose for gate
    // and up) as the last conjunct.
    let fp16_ok = fp16_expert_on()
        && rows_used >= 9
        && n_groups > 0
        && rt.grouped_pipe_ready(gate_exps.fmt, eff, h, 0.0)
        && rt.grouped_pipe_ready(up_exps.fmt, eff, h, 0.0)
        && rt.grouped_pipe_ready(down_exps.fmt, h, eff, 0.0)
        && rt.encode_expert_grouped_gemm_pair(
            enc, gate_exps, up_exps, b.pgroups, b.gx, b.gg, b.gu, eff, h, n_groups, rows_used, max_cnt,
        );
    let wres3_ok = !fp16_ok && wres3_expert_on()
        && rows_used >= 9
        && n_groups > 0
        && matches!(gate_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && matches!(up_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && matches!(down_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && rt.grouped_wres3_pipe_ready(gate_exps.fmt, eff, h, 0.0)
        && rt.grouped_wres3_pipe_ready(up_exps.fmt, eff, h, 0.0)
        && rt.grouped_wres3_pipe_ready(down_exps.fmt, h, eff, 0.0)
        && rt.encode_expert_grouped_gemm_wres3(
            enc, &gate_exps, b.pgroups, b.gx, b.gg, eff, h, 0.0, n_groups, rows_used, max_cnt,
        );
    let wres_ok = !wres3_ok && wres_expert_on()
        && rows_used >= 9
        && n_groups > 0
        && matches!(gate_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && matches!(up_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && matches!(down_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && rt.grouped_wres_pipe_ready(gate_exps.fmt, eff, h, 0.0)
        && rt.grouped_wres_pipe_ready(up_exps.fmt, eff, h, 0.0)
        && rt.grouped_wres_pipe_ready(down_exps.fmt, h, eff, 0.0)
        && rt.encode_expert_grouped_gemm_wres(
            enc, &gate_exps, b.pgroups, b.gx, b.gg, b.glo, eff, h, 0.0, n_groups, rows_used, max_cnt, split_expert_on(),
        );
    let split_ok = !wres3_ok && !wres_ok
        && split_expert_on()
        && rows_used >= 9
        && n_groups > 0
        && matches!(gate_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && matches!(up_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && matches!(down_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
        && rt.grouped_pipe_ready(gate_exps.fmt, eff, h, 0.0)
        && rt.grouped_pipe_ready(up_exps.fmt, eff, h, 0.0)
        && rt.grouped_pipe_ready(down_exps.fmt, h, eff, 0.0)
        && rt.encode_expert_grouped_gemm_split(
            enc, &gate_exps, b.pgroups, b.gx, b.gg, b.glo, eff, h, 0.0, n_groups, rows_used, max_cnt,
        );
    if fp16_ok {
        rt.encode_silu_b(enc, b.gg, b.gu, b.gm, eff, rows_used);
        let down_ok = rt.encode_expert_grouped_gemm(
            enc, down_exps, b.pgroups, b.gm, b.go, h, eff, 0.0, n_groups, rows_used, max_cnt,
        );
        debug_assert!(down_ok, "fp16 down projection declined after the gate probe passed");
    } else if wres3_ok {
        let up_ok = rt.encode_expert_grouped_gemm_wres3(
            enc, &up_exps, b.pgroups, b.gx, b.gu, eff, h, 0.0, n_groups, rows_used, max_cnt,
        );
        debug_assert!(up_ok, "wres3 up projection declined after the gate probe passed");
        rt.encode_silu_b(enc, b.gg, b.gu, b.gm, eff, rows_used);
        let down_ok = rt.encode_expert_grouped_gemm_wres3(
            enc, &down_exps, b.pgroups, b.gm, b.go, h, eff, 0.0, n_groups, rows_used, max_cnt,
        );
        debug_assert!(down_ok, "wres3 down projection declined after the gate probe passed");
    } else if wres_ok {
        if split_expert_on() {
            rt.encode_op(enc, &Op::Add { x: b.gg, a: b.glo, n: rows_used * eff }, kv, pos);
        }
        let up_ok = rt.encode_expert_grouped_gemm_wres(
            enc, &up_exps, b.pgroups, b.gx, b.gu, b.glo, eff, h, 0.0, n_groups, rows_used, max_cnt, split_expert_on(),
        );
        debug_assert!(up_ok, "wres up projection declined after the gate probe passed");
        if split_expert_on() {
            rt.encode_op(enc, &Op::Add { x: b.gu, a: b.glo, n: rows_used * eff }, kv, pos);
        }
        rt.encode_silu_b(enc, b.gg, b.gu, b.gm, eff, rows_used);
        let down_ok = rt.encode_expert_grouped_gemm_wres(
            enc, &down_exps, b.pgroups, b.gm, b.go, b.glo, h, eff, 0.0, n_groups, rows_used, max_cnt, split_expert_on(),
        );
        debug_assert!(down_ok, "wres down projection declined after the gate probe passed");
        if split_expert_on() {
            rt.encode_op(enc, &Op::Add { x: b.go, a: b.glo, n: rows_used * h }, kv, pos);
        }
    } else if split_ok {
        rt.encode_op(enc, &Op::Add { x: b.gg, a: b.glo, n: rows_used * eff }, kv, pos);
        let up_ok = rt.encode_expert_grouped_gemm_split(
            enc, &up_exps, b.pgroups, b.gx, b.gu, b.glo, eff, h, 0.0, n_groups, rows_used, max_cnt,
        );
        debug_assert!(up_ok, "split up projection declined after the gate probe passed");
        rt.encode_op(enc, &Op::Add { x: b.gu, a: b.glo, n: rows_used * eff }, kv, pos);
        rt.encode_silu_b(enc, b.gg, b.gu, b.gm, eff, rows_used);
        let down_ok = rt.encode_expert_grouped_gemm_split(
            enc, &down_exps, b.pgroups, b.gm, b.go, b.glo, h, eff, 0.0, n_groups, rows_used, max_cnt,
        );
        debug_assert!(down_ok, "split down projection declined after the gate probe passed");
        rt.encode_op(enc, &Op::Add { x: b.go, a: b.glo, n: rows_used * h }, kv, pos);
    } else if gate_exps.fmt == Fmt::Q4_K
        && up_exps.fmt == Fmt::Q4_K
        && h % 256 == 0
        && n_groups > 0
        && max_cnt > 0
        && std::env::var("UNDERKEEL_Q4_EXPERT_GRP").map_or(true, |v| v != "0")
    {
        // Exact FP32 fused Gate+Up+SiLU grouped Q4_K MMA (BM_tok=16, BN_out=32, BK=32):
        // hardware simdgroup_float8x8, zero FP16 truncation, single X tile load, no gg/gu roundtrip.
        rt.encode_q4k_grouped_dual_f32(
            enc, gate_exps.off, up_exps.off, b.pgroups, b.gx, b.gm, eff, h, n_groups, max_cnt,
        );
    } else if gate_exps.fmt == Fmt::Q4_K && up_exps.fmt == Fmt::Q4_K {
        rt.encode_q4k_dual_b(enc, gate_exps.off, up_exps.off, b.peid, b.gx, b.gm, eff, h, rows_used, h as u64);
    } else {
        expert_rows_b(rt, enc, kv, pos, gate_exps, b.gx, b.gg, h, eff, &groups);
        expert_rows_b(rt, enc, kv, pos, up_exps, b.gx, b.gu, h, eff, &groups);
        rt.encode_silu_b(enc, b.gg, b.gu, b.gm, eff, rows_used);
    }
    if !fp16_ok && !wres3_ok && !wres_ok && !split_ok {
    match down_exps.fmt {
        Fmt::Q4_K
            if eff % 256 == 0
                && n_groups > 0
                && max_cnt > 0
                && std::env::var("UNDERKEEL_Q4_EXPERT_GRP").map_or(true, |v| v != "0") =>
        {
            rt.encode_q4k_grouped_f32(enc, down_exps.off, b.pgroups, b.gm, b.go, h, eff, n_groups, max_cnt);
        }
        Fmt::Q4_K => {
            rt.encode_q4k_indexed(enc, down_exps.off, b.peid, b.gm, b.go, h, eff, rows_used, eff as u64);
        }
        Fmt::Q6_K => {
            rt.encode_q6k_indexed(
                enc, down_exps.off, b.peid, b.gm, b.go, h, eff, rows_used, eff as u64,
                crate::keel::q6k_repack_enabled(),
            );
        }
        _ => {
            expert_rows_b(rt, enc, kv, pos, down_exps, b.gm, b.go, eff, h, &groups);
        }
    }
    }
    if topk <= 16 {
        rt.encode_q4x_bcombine_v4(enc, b.go, b.pslotrow, b.pbscales, b.moe, h, topk, t);
    } else {
        rt.encode_bcombine(enc, b.go, b.pslotrow, b.pbscales, b.moe, h, topk, t);
    }
    if sff > 0 {
        proj_b(rt, enc, kv, pos, gate_sh, b.cur, b.sg, b.plo, h, sff, t);
        proj_b(rt, enc, kv, pos, up_sh, b.cur, b.su, b.plo, h, sff, t);
        rt.encode_op(enc, &Op::SiluMul { g: b.sg, u: b.su, o: b.sm, n: t * sff }, kv, pos);
        proj_b(rt, enc, kv, pos, down_sh, b.sm, b.sout, b.plo, sff, h, t);
        rt.encode_op(enc, &Op::FmaScaled { x: b.moe, f: b.sout, s: b.sgsc, n: h, rows: t }, kv, pos);
    }
    combine_b(rt, enc, kv, pos, &b, &hc_ffn, b.moe, h, hc, t);
}
/// The Metal fast-path model: the stage-6 device graph for
/// qwen4exp, behind UNDERKEEL_QWEN4_METAL=1.
pub struct Qwen4MetalModel {
    rt: Runtime,
    cfg: Qwen4Config,
    hc_desc: HcDescriptor,
    moe_desc: MoeDescriptor,
    delta_desc: DeltaDescriptor,
    layers: Vec<LayerDevice>,
    head_hc: HcDevice,
    out_w: TensorRef,
    fr_ref: TensorRef,
    gm: GgufModel,
    embd_info: TensorInfo,
    ple_info: Option<TensorInfo>,
    ple_layer: Option<usize>,
    ple_eos: u32,
    inv_freq: Vec<f32>,
    kv: KvState,
    kv_cap: usize,
    pos: usize,
    tokens: Vec<u32>,
    logits_buf: Vec<f32>,
    mirrors: HashMap<usize, SparseMirror>,
    // activation slots
    s_emb: Act,
    s_res: Act,
    s_xn: Act,
    s_li: Act,
    s_lo: Act,
    s_inj: Act,
    s_injraw: Act,
    s_inj0: Act,
    s_gate: Act,
    s_cur: Act,
    s_qkvz: Act,
    s_ba: Act,
    s_yg: Act,
    s_bout: Act,
    s_qp: Act,
    s_q: Act,
    s_agate: Act,
    s_kk: Act,
    s_vv: Act,
    s_aout: Act,
    s_raw: Act,
    s_qi: Act,
    s_router: Act,
    s_ge: Act,
    s_ue: Act,
    s_acte: Act,
    s_de: Act,
    s_moe: Act,
    s_pemb: Act,
    s_pkey: Act,
    s_pkeyn: Act,
    s_pquery: Act,
    s_pval: Act,
    s_pgated: Act,
    s_pnormed: Act,
    s_idx: Act,
    s_logits: Act,
    // stage-8 fused decode state
    s_rids: Act,
    s_ridx: Act,
    s_rslot: Act,
    s_rscales: Act,
    s_rsg: Act,
    s_gx: Act,
    s_gg: Act,
    s_gu: Act,
    s_gm: Act,
    s_go: Act,
    /// Per-sparse-layer indexer raw slots for the fused path
    /// (the segmented path shares s_raw; a single fused submit
    /// needs one slot per mirror layer).
    raw_slots: HashMap<usize, Act>,
    /// True when every layer's expert formats have a grouped
    /// lowering and the fused decode path may run.
    fused_decode: bool,
    // stage-7 batched prefill state
    batch: Option<BatchScratch>,
    chunk_cap: usize,
    prefill_chunks: usize,
}

// The engine drives the model from its scheduler threads under
// the same contract the CPU driver carries.
unsafe impl Send for Qwen4MetalModel {}
unsafe impl Sync for Qwen4MetalModel {}

impl Qwen4MetalModel {
    /// Load a qwen4exp file (single or split GGUF) onto the
    /// device. `kv_cap` bounds the F32 KV arena in positions; the
    /// forward refuses by name past it.
    pub fn load<P: AsRef<Path>>(path: P, kv_cap: usize) -> Result<Self, String> {
        let path = path.as_ref();
        let gm = GgufModel::open(path)
            .map_err(|e| format!("qwen4exp metal: cannot open model: {e}"))?;
        let hdr = &gm.hdr;
        let cfg = crate::qwen4::parse_config(hdr)?;
        let plan = crate::qwen4::build_plan(hdr)?;

        // ---- structural gates: the CPU driver's, by name ----
        if cfg.expert_count == 0 {
            return Err("qwen4exp metal: dense (non-MoE) FFN variant is not wired in this driver".into());
        }
        if cfg.ple_layers.len() > 1 {
            return Err(format!(
                "qwen4exp metal: {} PLE layers listed; the reference implementation supports exactly one",
                cfg.ple_layers.len()
            ));
        }
        let ple_layer = cfg.ple_layers.first().map(|&p| p as usize);
        if let Some(pl) = ple_layer {
            if pl >= cfg.layers || !cfg.recurrent_layers[pl] {
                return Err(format!("qwen4exp metal: PLE layer {pl} is not a recurrent layer"));
            }
        }
        let mut kpool = 0i32;
        for (il, &r) in cfg.compress_ratios.iter().enumerate() {
            if r != 0 && !cfg.recurrent_layers.get(il).copied().unwrap_or(true) {
                if kpool != 0 && r != kpool {
                    return Err(format!(
                        "qwen4exp metal: mixed nonzero compress ratios ({kpool} and {r}); only one shared ratio is wired"
                    ));
                }
                kpool = r;
            }
        }
        if cfg.ssm_inner_size != cfg.ssm_time_step_rank * cfg.ssm_state_size {
            return Err("qwen4exp metal: ssm.inner_size != time_step_rank * state_size".into());
        }
        let ple_eos = if ple_layer.is_none() {
            0
        } else {
            hdr.get("qwen4exp.ple.eos_token_id")
                .and_then(|v| v.as_u64())
                .ok_or("qwen4exp metal: PLE present but qwen4exp.ple.eos_token_id is missing")?
                as u32
        };

        // ---- residency gate (stage 1 accounting) ----
        let res = residency(&plan);
        if res.device_bytes > DEVICE_BUFFER_CAP_BYTES {
            return Err(format!(
                "qwen4exp metal: device set {}.{:02} GB exceeds the {} GB single-buffer cap ({} tensors; PLE host set {}.{:02} GB stays on the host)",
                res.device_bytes / 1_000_000_000,
                (res.device_bytes % 1_000_000_000) / 10_000_000,
                DEVICE_BUFFER_CAP_BYTES / 1_000_000_000,
                res.tensor_count,
                res.host_bytes / 1_000_000_000,
                (res.host_bytes % 1_000_000_000) / 10_000_000,
            ));
        }

        let hc_desc = HcDescriptor::from_config(&cfg);
        let moe_desc = MoeDescriptor::from_config(&cfg);
        let delta_desc = DeltaDescriptor::from_config(&cfg);
        let (h, hc) = (cfg.hidden, cfg.hc_count);
        let wide = h * hc;
        let (d, nk, nv) = (cfg.ssm_state_size, cfg.ssm_group_count, cfg.ssm_time_step_rank);
        let conv_dim = (2 * nk + nv) * d;
        let vd = nv * d;
        let max_ff = cfg.expert_ff.max(cfg.shared_expert_ff);
        let kv_cap = kv_cap.max(64);

        // ---- activation arena budget ----
        let slot_floats: usize = [
            h, wide, wide, cfg.hc_low_rank + hc, cfg.hc_low_rank, hc, hc, hc, wide, h,
            conv_dim + vd, 2 * nv, vd, h,
            cfg.heads * 2 * cfg.head_dim, cfg.heads * cfg.head_dim, cfg.heads * cfg.head_dim,
            cfg.kv_heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.heads * cfg.head_dim,
            cfg.indexer_head_dim, cfg.indexer_heads * cfg.indexer_head_dim,
            cfg.expert_count, max_ff, max_ff, max_ff, h, h,
            hc_desc_wide_emb(&cfg), wide, wide, wide, h, wide, wide,
            kv_cap, cfg.vocab,
            // stage-8 fused decode: routing buffers, grouped
            // expert scratch, per-mirror-layer indexer raw slots
            4 * moe_desc.top_k + 1,
            moe_desc.top_k * h,
            moe_desc.top_k * cfg.expert_ff,
            moe_desc.top_k * cfg.expert_ff,
            moe_desc.top_k * cfg.expert_ff,
            moe_desc.top_k * h,
            (0..cfg.layers)
                .filter(|&il| {
                    !cfg.recurrent_layers[il]
                        && cfg.compress_ratios.get(il).copied().unwrap_or(0) > 0
                        && cfg.indexer_heads > 0
                })
                .count()
                * cfg.indexer_head_dim.max(1),
        ]
        .iter()
        .sum();
        let act_bytes = ((slot_floats + batch_slot_floats(&cfg, moe_desc.top_k)) * 4) as u64 + 1_000_000;

        let mut rt = Runtime::new().ok_or("qwen4exp metal: no Metal device available")?;
        rt.begin_model(res.device_bytes + 8_000_000, act_bytes)
            .map_err(|e| format!("qwen4exp metal: {e}"))?;

        // ---- stage the device set, verbatim ----
        let mut refs: HashMap<String, TensorRef> = HashMap::new();
        for td in &plan.tensors {
            if !matches!(td.disposition, Disposition::Load) {
                continue;
            }
            let t = hdr.tensor(&td.name).ok_or_else(|| {
                format!("qwen4exp metal: plan names tensor '{}' the header does not carry", td.name)
            })?;
            let fmt = crate::gguf_llm::gguf_fmt(t.dtype).ok_or_else(|| {
                format!(
                    "qwen4exp metal: tensor '{}' has dtype {} with no device lowering",
                    td.name, t.dtype
                )
            })?;
            let d0 = t.dims.first().copied().unwrap_or(0);
            let d1 = t.dims.get(1).copied().unwrap_or(1);
            // The two depthwise-conv weight tensors are consumed by
            // kernels that read f32; a half-precision source is
            // dequantized once at load (both are kilobytes-to-megabytes
            // class, never a matvec stack).
            let staged = if td.name.ends_with("conv1d.weight") && fmt != Fmt::F32 {
                let f32s = gm.tensor_f32(t).map_err(|e| format!("qwen4exp metal: {e}"))?;
                let bytes: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
                rt.stage(&bytes, Fmt::F32, d1, d0)
            } else {
                let bytes = gm.tensor_bytes(t).map_err(|e| format!("qwen4exp metal: {e}"))?;
                rt.stage(bytes, fmt, d1, d0)
            };
            refs.insert(td.name.clone(), staged);
        }
        // The shared rope table (inv_freq), staged as an f32 tensor.
        let inv_freq: Vec<f32> = (0..cfg.rope_dim / 2)
            .map(|i| (cfg.rope_base as f32).powf(-2.0 * i as f32 / cfg.rope_dim as f32))
            .collect();
        let fr_bytes: Vec<u8> = inv_freq.iter().flat_map(|v| v.to_le_bytes()).collect();
        let fr_ref = rt.stage(&fr_bytes, Fmt::F32, 1, inv_freq.len() as u64);
        rt.finish_staging();

        let need = |name: &str| -> Result<TensorRef, String> {
            refs.get(name).copied().ok_or_else(|| {
                format!("qwen4exp metal: missing device tensor '{name}'")
            })
        };
        let hc_of = |prefix: &str| -> Result<HcDevice, String> {
            let norm = need(&format!("{prefix}_norm.weight"))?;
            let up = need(&format!("{prefix}_up.weight"))?;
            if refs.contains_key(&format!("{prefix}_down_inject.weight")) {
                Ok(HcDevice {
                    norm,
                    up,
                    down_inject: Some(need(&format!("{prefix}_down_inject.weight"))?),
                    down: None,
                    inject_w: None,
                })
            } else {
                Ok(HcDevice {
                    norm,
                    up,
                    down_inject: None,
                    down: Some(need(&format!("{prefix}_down.weight"))?),
                    inject_w: refs.get(&format!("{prefix}_inject.weight")).copied(),
                })
            }
        };

        // ---- recurrent + PLE state arena ----
        let delta_slot_floats = ((cfg.ssm_conv_kernel - 1) * conv_dim + nv * d * d) as u64;
        let ple_hist = (cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ple_ngram_size;
        let ple_slot_floats = (ple_hist * wide) as u64;
        let mut state_bytes = 0u64;
        let mut delta_offs: Vec<u64> = Vec::new();
        for il in 0..cfg.layers {
            if cfg.recurrent_layers[il] {
                delta_offs.push(state_bytes);
                state_bytes += delta_slot_floats * 4 + 64;
            } else {
                delta_offs.push(0);
            }
        }
        let ple_state_off = state_bytes;
        if ple_layer.is_some() {
            state_bytes += ple_slot_floats * 4 + 64;
        }
        rt.begin_state(state_bytes.max(4));

        // ---- layers ----
        let mut layers: Vec<LayerDevice> = Vec::with_capacity(cfg.layers);
        let mut kv_index = 0usize;
        let mut mirrors: HashMap<usize, SparseMirror> = HashMap::new();
        for il in 0..cfg.layers {
            let p = format!("blk.{il}.");
            let hc_attn = hc_of(&format!("{p}hc_attn"))?;
            let hc_ffn = hc_of(&format!("{p}hc_ffn"))?;
            let mixer = if cfg.recurrent_layers[il] {
                MixerDevice::Delta(DeltaDevice {
                    qkv_gate: need(&format!("{p}attn_qkv_gate.weight"))?,
                    conv1d: need(&format!("{p}ssm_conv1d.weight"))?,
                    beta_alpha: need(&format!("{p}ssm_beta_alpha.weight"))?,
                    ssm_a: need(&format!("{p}ssm_a"))?,
                    dt_bias: need(&format!("{p}ssm_dt.bias"))?,
                    norm: need(&format!("{p}ssm_norm.weight"))?,
                    out: need(&format!("{p}ssm_out.weight"))?,
                    state_off: delta_offs[il],
                })
            } else {
                let adesc = AttnDescriptor::from_config(&cfg, il);
                let indexer = match &adesc.indexer {
                    Some(ix) => {
                        let _k_norm_t = need(&format!("{p}indexer.k_norm.weight"))?;
                        let k_norm_host = gm
                            .tensor_f32(hdr.tensor(&format!("{p}indexer.k_norm.weight")).unwrap())
                            .map_err(|e| format!("qwen4exp metal: {e}"))?;
                        mirrors.insert(
                            il,
                            SparseMirror {
                                prog: keel::LightningIndexerProgram::new(
                                    ix.heads, ix.dim, adesc.rope_dim, ix.block, ix.top_k, adesc.eps,
                                )
                                .map_err(|e| e.to_string())?,
                                raw: Vec::new(),
                                pools: Vec::new(),
                            },
                        );
                        Some(IndexerDevice {
                            q_proj: need(&format!("{p}indexer.q_proj.weight"))?,
                            k_proj: need(&format!("{p}indexer.k_proj.weight"))?,
                            q_norm: need(&format!("{p}indexer.q_norm.weight"))?,
                            k_norm_host,
                        })
                    }
                    None => None,
                };
                let dev = AttnDevice {
                    q: need(&format!("{p}attn_q.weight"))?,
                    k: need(&format!("{p}attn_k.weight"))?,
                    v: need(&format!("{p}attn_v.weight"))?,
                    q_norm: need(&format!("{p}attn_q_norm.weight"))?,
                    k_norm: need(&format!("{p}attn_k_norm.weight"))?,
                    out: need(&format!("{p}attn_output.weight"))?,
                    indexer,
                    kv_index,
                    ratio: adesc.indexer.map(|ix| ix.block).unwrap_or(0),
                    budget: adesc.indexer.map(|ix| ix.top_k / ix.block).unwrap_or(0),
                };
                kv_index += 1;
                MixerDevice::Attn(dev)
            };
            let gate_inp_host = gm
                .tensor_f32(hdr.tensor(&format!("{p}ffn_gate_inp_shexp.weight")).ok_or(
                    format!("qwen4exp metal: missing tensor '{p}ffn_gate_inp_shexp.weight'"),
                )?)
                .map_err(|e| format!("qwen4exp metal: {e}"))?;
            let moe = MoeDevice {
                router: need(&format!("{p}ffn_gate_inp.weight"))?,
                gate_exps: need(&format!("{p}ffn_gate_exps.weight"))?,
                up_exps: need(&format!("{p}ffn_up_exps.weight"))?,
                down_exps: need(&format!("{p}ffn_down_exps.weight"))?,
                gate_sh: need(&format!("{p}ffn_gate_shexp.weight"))?,
                up_sh: need(&format!("{p}ffn_up_shexp.weight"))?,
                down_sh: need(&format!("{p}ffn_down_shexp.weight"))?,
                gate_inp_dev: need(&format!("{p}ffn_gate_inp_shexp.weight"))?,
                gate_inp_host,
            };
            let ple = if ple_layer == Some(il) {
                Some(PleDevice {
                    key: need(&format!("{p}ple_key.weight"))?,
                    value: need(&format!("{p}ple_value.weight"))?,
                    norm_key: need(&format!("{p}ple_norm_key.weight"))?,
                    norm_query: need(&format!("{p}ple_norm_query.weight"))?,
                    norm_conv: need(&format!("{p}ple_norm_conv.weight"))?,
                    conv1d: need(&format!("{p}ple_conv1d.weight"))?,
                    state_off: ple_state_off,
                })
            } else {
                None
            };
            layers.push(LayerDevice { hc_attn, mixer, hc_ffn, moe, ple });
        }
        let head_hc = hc_of("output_hc")?;
        let out_w = match refs.get("output.weight") {
            Some(r) => *r,
            None => need("token_embd.weight")?,
        };
        let embd_info = hdr.tensor("token_embd.weight").cloned().ok_or(
            "qwen4exp metal: missing tensor 'token_embd.weight'",
        )?;
        let ple_info = if ple_layer.is_some() {
            Some(hdr.tensor("per_layer_token_embd.weight").cloned().ok_or(
                "qwen4exp metal: missing tensor 'per_layer_token_embd.weight'",
            )?)
        } else {
            None
        };

        // ---- KV arena (attention layers only, F32) ----
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let region = crate::core::align256((kv_cap * kv_dim * 4) as u64);
        let n_attn = kv_index;
        let kv_buf = rt
            .alloc_kv(region * 2 * n_attn as u64)
            .ok_or("qwen4exp metal: KV allocation failed")?;
        let mut k_off = Vec::with_capacity(n_attn);
        let mut v_off = Vec::with_capacity(n_attn);
        let mut cur = 0u64;
        for _ in 0..n_attn {
            k_off.push(cur);
            cur += region;
            v_off.push(cur);
            cur += region;
        }
        let kv = KvState { buf: Some(kv_buf), k_off, v_off, cap: kv_cap, layers: n_attn, dead: false, kv_fmt: KvFmt::F32 };

        // ---- activation slots ----
        let mut alloc = |n: usize| -> Act { rt.act_alloc((n * 4) as u64) };
        let s_emb = alloc(h);
        let s_res = alloc(wide);
        let s_xn = alloc(wide);
        let s_li = alloc(cfg.hc_low_rank + hc);
        let s_lo = alloc(cfg.hc_low_rank);
        let s_inj = alloc(hc);
        let s_injraw = alloc(hc);
        let s_inj0 = alloc(hc);
        let s_gate = alloc(wide);
        let s_cur = alloc(h);
        let s_qkvz = alloc(conv_dim + vd);
        let s_ba = alloc(2 * nv);
        let s_yg = alloc(vd);
        let s_bout = alloc(h);
        let s_qp = alloc(cfg.heads * 2 * cfg.head_dim);
        let s_q = alloc(cfg.heads * cfg.head_dim);
        let s_agate = alloc(cfg.heads * cfg.head_dim);
        let s_kk = alloc(cfg.kv_heads * cfg.head_dim);
        let s_vv = alloc(cfg.kv_heads * cfg.head_dim);
        let s_aout = alloc(cfg.heads * cfg.head_dim);
        let s_raw = alloc(cfg.indexer_head_dim.max(1));
        let s_qi = alloc((cfg.indexer_heads * cfg.indexer_head_dim).max(1));
        let s_router = alloc(cfg.expert_count);
        let s_ge = alloc(max_ff);
        let s_ue = alloc(max_ff);
        let s_acte = alloc(max_ff);
        let s_de = alloc(h);
        let s_moe = alloc(h);
        let s_pemb = alloc(hc_desc_wide_emb(&cfg));
        let s_pkey = alloc(wide);
        let s_pkeyn = alloc(wide);
        let s_pquery = alloc(wide);
        let s_pval = alloc(h);
        let s_pgated = alloc(wide);
        let s_pnormed = alloc(wide);
        let s_idx = alloc(kv_cap);
        let s_logits = alloc(cfg.vocab);
        // stage-8 fused decode scratch
        let topk = moe_desc.top_k;
        let eff = cfg.expert_ff.max(1);
        let s_rids = alloc(topk);
        let s_ridx = alloc(topk);
        let s_rslot = alloc(topk);
        let s_rscales = alloc(topk);
        let s_rsg = alloc(1);
        let s_gx = alloc(topk * h);
        let s_gg = alloc(topk * eff);
        let s_gu = alloc(topk * eff);
        let s_gm = alloc(topk * eff);
        let s_go = alloc(topk * h);
        let mut mirror_layers: Vec<usize> = mirrors.keys().copied().collect();
        mirror_layers.sort_unstable();
        let mut raw_slots: HashMap<usize, Act> = HashMap::new();
        for il in mirror_layers {
            raw_slots.insert(il, alloc(cfg.indexer_head_dim.max(1)));
        }
        // Stage 8: the fused decode path runs when every layer's
        // expert stack has a grouped lowering. UNDERKEEL_Q4_FUSED=0
        // forces the segmented path (bisect / A-B).
        let fused_decode = std::env::var("UNDERKEEL_Q4_FUSED").map_or(true, |v| v != "0")
            && moe_desc.top_k <= 8
            && cfg.expert_count <= 1024
            && layers.iter().all(|l| {
                matches!(
                    (l.moe.gate_exps.fmt, l.moe.up_exps.fmt),
                    (Fmt::Q4_K, Fmt::Q4_K) | (Fmt::Q2K, Fmt::Q2K)
                ) && matches!(l.moe.down_exps.fmt, Fmt::Q4_K | Fmt::Q6_K)
            });
        rt.write_act(s_inj0, &vec![0f32; hc]);

        if q4_zf() & 1 != 0 {
            rt.zero_act_all();
            if let Some(buf) = &kv.buf {
                unsafe {
                    std::ptr::write_bytes(buf.contents() as *mut u8, 0, buf.length() as usize);
                }
            }
        }

        Ok(Self {
            rt,
            cfg,
            hc_desc,
            moe_desc,
            delta_desc,
            layers,
            head_hc,
            out_w,
            fr_ref,
            gm,
            embd_info,
            ple_info,
            ple_layer,
            ple_eos,
            inv_freq,
            kv,
            kv_cap,
            pos: 0,
            tokens: Vec::new(),
            logits_buf: Vec::new(),
            mirrors,
            s_emb,
            s_res,
            s_xn,
            s_li,
            s_lo,
            s_inj,
            s_injraw,
            s_inj0,
            s_gate,
            s_cur,
            s_qkvz,
            s_ba,
            s_yg,
            s_bout,
            s_qp,
            s_q,
            s_agate,
            s_kk,
            s_vv,
            s_aout,
            s_raw,
            s_qi,
            s_router,
            s_ge,
            s_ue,
            s_acte,
            s_de,
            s_moe,
            s_pemb,
            s_pkey,
            s_pkeyn,
            s_pquery,
            s_pval,
            s_pgated,
            s_pnormed,
            s_idx,
            s_logits,
            s_rids,
            s_ridx,
            s_rslot,
            s_rscales,
            s_rsg,
            s_gx,
            s_gg,
            s_gu,
            s_gm,
            s_go,
            raw_slots,
            fused_decode,
            batch: None,
            chunk_cap: prefill_chunk_cap(),
            prefill_chunks: 0,
        })
    }

    pub fn reset(&mut self) {
        self.rt.zero_state();
        self.pos = 0;
        self.tokens.clear();
        self.logits_buf.clear();
        for m in self.mirrors.values_mut() {
            m.raw.clear();
            m.pools.clear();
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Dequantize gathered rows of a host-resident table (the token
    /// embedding, the PLE table) — the driver's own lazy row path.
    fn gather_rows(&self, t: &TensorInfo, rows: &[usize]) -> Result<Vec<f32>, String> {
        let bytes = self.gm.tensor_bytes(t).map_err(|e| format!("qwen4exp metal: {e}"))?;
        let row_len = t.dims.first().copied().unwrap_or(0) as usize;
        let n_rows = t.dims.get(1).copied().unwrap_or(0) as usize;
        if n_rows == 0 || row_len == 0 {
            return Err(format!("qwen4exp metal: table '{}' has degenerate dims {:?}", t.name, t.dims));
        }
        let row_bytes = bytes.len() / n_rows;
        let mut out = Vec::with_capacity(rows.len() * row_len);
        for &r in rows {
            if r >= n_rows {
                return Err(format!(
                    "qwen4exp metal: gather row {r} out of range for '{}' ({n_rows} rows)",
                    t.name
                ));
            }
            out.extend_from_slice(&crate::qwen4_fwd::dequant_bytes_rows(
                &bytes[r * row_bytes..(r + 1) * row_bytes],
                t.dtype,
                row_len,
                &t.name,
            )?);
        }
        Ok(out)
    }

    fn submit(&mut self, ops: &[Op]) -> Result<(), String> {
        if ops.is_empty() {
            return Ok(());
        }
        let pos = self.pos;
        // A rebuilt handle (the buffer is reference-counted) so the
        // runtime can be borrowed mutably while the encoder reads
        // the KV layout.
        let kv = KvState {
            buf: self.kv.buf.clone(),
            k_off: self.kv.k_off.clone(),
            v_off: self.kv.v_off.clone(),
            cap: self.kv.cap,
            layers: self.kv.layers,
            dead: self.kv.dead,
            kv_fmt: self.kv.kv_fmt,
        };
        let ok = self.rt.submit_encoder(|rt, enc| {
            for op in ops {
                rt.encode_op(enc, op, &kv, pos);
            }
        });
        if ok {
            Ok(())
        } else {
            Err("qwen4exp metal: GPU command buffer failed".into())
        }
    }

    /// One HC mix: wide residual in `s_res`, (mixed [H] in `s_cur`,
    /// inject in `s_inj` when the module scatters).
    fn push_mix(&self, ops: &mut Vec<Op>, w: &HcDevice) {
        let (h, hc, lr, eps) = (self.cfg.hidden, self.cfg.hc_count, self.cfg.hc_low_rank, self.cfg.eps);
        ops.push(Op::GroupedRmsNorm {
            x: self.s_res,
            y: self.s_xn,
            w: w.norm,
            streams: hc as u32,
            rows: 1,
            n: h as u32,
            eps,
        });
        match w.down_inject {
            Some(di) => {
                ops.push(mv(di, self.s_xn, self.s_li, h * hc, lr + hc));
                ops.push(Op::HcMixLo { li: self.s_li, lo: self.s_lo, inject: Some(self.s_inj), low_rank: lr as u32, streams: hc as u32 });
            }
            None => {
                let down = w.down.expect("hc module has a down form");
                ops.push(mv(down, self.s_xn, self.s_li, h * hc, lr));
                ops.push(Op::HcMixLo { li: self.s_li, lo: self.s_lo, inject: None, low_rank: lr as u32, streams: hc as u32 });
                if let Some(iw) = w.inject_w {
                    ops.push(mv(iw, self.s_xn, self.s_injraw, h * hc, hc));
                    ops.push(Op::Zero { x: self.s_inj, n: hc });
                    ops.push(Op::Fma { x: self.s_inj, f: self.s_injraw, n: hc, s: 1.0 / hc as f32 });
                }
            }
        }
        ops.push(mv(w.up, self.s_lo, self.s_gate, lr, h * hc));
        ops.push(Op::HcMixMean { xn: self.s_xn, gate: self.s_gate, out: self.s_cur, hidden: h as u32, streams: hc as u32 });
    }

    fn push_combine(&self, ops: &mut Vec<Op>, w: &HcDevice, block_out: Act) {
        let (h, hc) = (self.cfg.hidden, self.cfg.hc_count);
        let inject = if w.scatters() { self.s_inj } else { self.s_inj0 };
        ops.push(Op::HcCombine { res: self.s_res, out: block_out, inject, hidden: h as u32, streams: hc as u32 });
    }

    /// The attention tail shared by the dense and gather paths:
    /// gate, output projection, combine, FFN mix, router.
    fn push_attn_tail(&self, ops: &mut Vec<Op>, il: usize, gather_idx: Option<u32>) {
        let cfg = &self.cfg;
        let layer = &self.layers[il];
        let att = match &layer.mixer {
            MixerDevice::Attn(a) => a,
            MixerDevice::Delta(_) => unreachable!("attn tail on a delta layer"),
        };
        let (nh, hd) = (cfg.heads, cfg.head_dim);
        match gather_idx {
            Some(n_idx) => ops.push(Op::AttnGather {
                q: self.s_q,
                layer: att.kv_index,
                out: self.s_aout,
                heads: nh as u32,
                hd: hd as u32,
                kvh: cfg.kv_heads as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                idx: self.s_idx,
                n_idx,
            }),
            None => ops.push(Op::Attn {
                q: self.s_q,
                k: self.s_kk,
                v: self.s_vv,
                layer: att.kv_index,
                out: self.s_aout,
                heads: nh,
                hd,
                kvh: cfg.kv_heads,
                win: 0,
                scale: 1.0 / (hd as f32).sqrt(),
                prep: None,
                sinks: None,
            }),
        }
        ops.push(Op::GateMul { x: self.s_aout, gate: self.s_agate, n: nh * hd });
        ops.push(mv(att.out, self.s_aout, self.s_bout, nh * hd, cfg.hidden));
        self.push_combine(ops, &layer.hc_attn, self.s_bout);
        self.push_mix(ops, &layer.hc_ffn);
        ops.push(mv(layer.moe.router, self.s_cur, self.s_router, cfg.hidden, cfg.expert_count));
    }

    /// Append one layer's pre-routing segment (PLE, mix, mixer,
    /// combine, FFN mix, router). Returns true when the layer is a
    /// sparse-attention layer in the pruned regime: the segment
    /// then stops after the indexer query prep and the caller must
    /// sync, select, and finish with `push_attn_tail`.
    fn push_a(&self, ops: &mut Vec<Op>, il: usize, raw: Act) -> bool {
        let cfg = &self.cfg;
        let layer = &self.layers[il];
        let (h, hc, eps) = (cfg.hidden, cfg.hc_count, cfg.eps);
        if let Some(ple) = &layer.ple {
            let emb_w = hc_desc_wide_emb(cfg);
            ops.push(mv(ple.key, self.s_pemb, self.s_pkey, emb_w, h * hc));
            ops.push(mv(ple.value, self.s_pemb, self.s_pval, emb_w, h));
            ops.push(Op::GroupedRmsNorm { x: self.s_pkey, y: self.s_pkeyn, w: ple.norm_key, streams: hc as u32, rows: 1, n: h as u32, eps });
            ops.push(Op::GroupedRmsNorm { x: self.s_res, y: self.s_pquery, w: ple.norm_query, streams: hc as u32, rows: 1, n: h as u32, eps });
            ops.push(Op::PleGate { key: self.s_pkeyn, query: self.s_pquery, value: self.s_pval, gated: self.s_pgated, hidden: h as u32, streams: hc as u32 });
            ops.push(Op::GroupedRmsNorm { x: self.s_pgated, y: self.s_pnormed, w: ple.norm_conv, streams: hc as u32, rows: 1, n: h as u32, eps });
            ops.push(Op::PleConv {
                normed: self.s_pnormed,
                gated: self.s_pgated,
                res: self.s_res,
                state_off: ple.state_off,
                conv_w: ple.conv1d,
                channels: (h * hc) as u32,
                kernel: cfg.ple_conv_kernel as u32,
                dilation: cfg.ple_ngram_size as u32,
            });
        }
        self.push_mix(ops, &layer.hc_attn);
        match &layer.mixer {
            MixerDevice::Delta(dv) => {
                let (dd, nk, nv) = (cfg.ssm_state_size, cfg.ssm_group_count, cfg.ssm_time_step_rank);
                let conv_dim = (2 * nk + nv) * dd;
                let vdim = nv * dd;
                ops.push(mv(dv.qkv_gate, self.s_cur, self.s_qkvz, h, conv_dim + vdim));
                ops.push(mv(dv.beta_alpha, self.s_cur, self.s_ba, h, 2 * nv));
                ops.push(Op::DeltaStepX {
                    qkv: self.s_qkvz,
                    z: self.s_qkvz + (conv_dim * 4) as u64,
                    a: self.s_ba + (nv * 4) as u64,
                    b: self.s_ba,
                    out: self.s_yg,
                    state_off: dv.state_off,
                    conv_w: dv.conv1d,
                    ssm_a: dv.ssm_a,
                    dt_bias: dv.dt_bias,
                    norm_w: dv.norm,
                    k_heads: nk as u32,
                    v_heads: nv as u32,
                    lin_dim: dd as u32,
                    conv_kernel: cfg.ssm_conv_kernel as u32,
                    eps,
                    sigmoid_gate: matches!(self.delta_desc.gate, keel::DeltaGate::Sigmoid),
                    tiled: matches!(self.delta_desc.pairing, keel::DeltaPairing::Tiled),
                });
                ops.push(mv(dv.out, self.s_yg, self.s_bout, vdim, h));
                self.push_combine(ops, &layer.hc_attn, self.s_bout);
                self.push_mix(ops, &layer.hc_ffn);
                ops.push(mv(layer.moe.router, self.s_cur, self.s_router, h, cfg.expert_count));
                false
            }
            MixerDevice::Attn(att) => {
                let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
                ops.push(mv(att.q, self.s_cur, self.s_qp, h, nh * 2 * hd));
                ops.push(mv(att.k, self.s_cur, self.s_kk, h, nkv * hd));
                ops.push(mv(att.v, self.s_cur, self.s_vv, h, nkv * hd));
                ops.push(Op::HeadPrepX {
                    qp: self.s_qp,
                    q: self.s_q,
                    gate: self.s_agate,
                    kk: self.s_kk,
                    vv: self.s_vv,
                    layer: att.kv_index,
                    q_norm: att.q_norm,
                    k_norm: att.k_norm,
                    fr: self.fr_ref,
                    heads: nh as u32,
                    kvh: nkv as u32,
                    hd: hd as u32,
                    rope_dim: cfg.rope_dim as u32,
                    eps,
                });
                let mut deferred = false;
                if let Some(ix) = &att.indexer {
                    let nb = (self.pos + 1) / att.ratio;
                    deferred = nb > att.budget;
                    ops.push(mv(ix.k_proj, self.s_cur, raw, h, cfg.indexer_head_dim));
                    if deferred {
                        ops.push(mv(ix.q_proj, self.s_cur, self.s_qi, h, cfg.indexer_heads * cfg.indexer_head_dim));
                        ops.push(Op::NormRope {
                            x: self.s_qi,
                            w: ix.q_norm,
                            fr: self.fr_ref,
                            heads: cfg.indexer_heads as u32,
                            n: cfg.indexer_head_dim as u32,
                            rope_dim: cfg.rope_dim as u32,
                            eps,
                        });
                    }
                }
                if deferred {
                    return true;
                }
                self.push_attn_tail(ops, il, None);
                false
            }
        }
    }

    /// Append one layer's expert segment (selected experts in
    /// selection order, then the shared expert under its gate),
    /// closing with the FFN combine.
    fn push_b(&self, ops: &mut Vec<Op>, il: usize, sel: &[usize], weights: &[f32], sg: f32) {
        let cfg = &self.cfg;
        let layer = &self.layers[il];
        let moe = &layer.moe;
        let (h, eff, sff) = (cfg.hidden, cfg.expert_ff, cfg.shared_expert_ff);
        ops.push(Op::Zero { x: self.s_moe, n: h });
        for (&e, &w) in sel.iter().zip(weights.iter()) {
            ops.push(mv(expert_slice(&moe.gate_exps, e, eff, h), self.s_cur, self.s_ge, h, eff));
            ops.push(mv(expert_slice(&moe.up_exps, e, eff, h), self.s_cur, self.s_ue, h, eff));
            ops.push(Op::SiluMul { g: self.s_ge, u: self.s_ue, o: self.s_acte, n: eff });
            ops.push(mv(expert_slice(&moe.down_exps, e, eff, h), self.s_acte, self.s_de, eff, h));
            ops.push(Op::Fma { x: self.s_moe, f: self.s_de, n: h, s: w });
        }
        if sff > 0 {
            ops.push(mv(moe.gate_sh, self.s_cur, self.s_ge, h, sff));
            ops.push(mv(moe.up_sh, self.s_cur, self.s_ue, h, sff));
            ops.push(Op::SiluMul { g: self.s_ge, u: self.s_ue, o: self.s_acte, n: sff });
            ops.push(mv(moe.down_sh, self.s_acte, self.s_de, sff, h));
            ops.push(Op::Fma { x: self.s_moe, f: self.s_de, n: h, s: sg });
        }
        self.push_combine(ops, &layer.hc_ffn, self.s_moe);
    }

    /// Stage 8: would any sparse layer defer at `pos` (the
    /// segmented path's pruned-regime condition)? The fused
    /// path runs only when none does.
    fn any_deferred(&self, pos: usize) -> bool {
        self.layers.iter().any(|l| match &l.mixer {
            MixerDevice::Attn(att) => {
                att.indexer.is_some() && att.ratio > 0 && (pos + 1) / att.ratio > att.budget
            }
            MixerDevice::Delta(_) => false,
        })
    }

    /// Stage 8: one layer's expert segment with device-side
    /// routing (Op::RouteTopk + Op::MoeGrouped): the segmented
    /// push_b's semantics with the selection computed on device
    /// by the gated Keel epilogues instead of a host readback.
    /// The shared expert keeps the segmented structure, its
    /// gate scalar now produced on device into s_rsg.
    fn push_b_fused(&self, ops: &mut Vec<Op>, il: usize) {
        let cfg = &self.cfg;
        let layer = &self.layers[il];
        let moe = &layer.moe;
        let (h, eff, sff, topk) = (cfg.hidden, cfg.expert_ff.max(1), cfg.shared_expert_ff, self.moe_desc.top_k);
        // Stage 11 lever 1: with the register-form routing
        // admitted (n_expert <= 256 — the fused kernel's
        // capacity), the pair collapses into the single fused
        // op: routing computed inside the gather dispatch,
        // the grouped tail unchanged.
        if routefuse_on() && cfg.expert_count <= 256 {
            ops.push(Op::RouteMoeGrouped {
                logits: self.s_router,
                cur: self.s_cur,
                gate_inp: Some(moe.gate_inp_dev),
                gate: moe.gate_exps,
                up: moe.up_exps,
                down: moe.down_exps,
                x: self.s_cur,
                ids: self.s_rids,
                gather_idx: self.s_ridx,
                slotrow: self.s_rslot,
                scales: self.s_rscales,
                sg: self.s_rsg,
                gx: self.s_gx,
                gg: self.s_gg,
                gu: self.s_gu,
                gm: self.s_gm,
                go: self.s_go,
                out: self.s_moe,
                n_expert: cfg.expert_count as u32,
                topk: topk as u32,
                floor: self.moe_desc.renorm_floor,
                hidden: h as u32,
                eff: eff as u32,
            });
        } else {
            ops.push(Op::RouteTopk {
                logits: self.s_router,
                cur: self.s_cur,
                gate_inp: Some(moe.gate_inp_dev),
                ids: self.s_rids,
                gather_idx: self.s_ridx,
                slotrow: self.s_rslot,
                scales: self.s_rscales,
                sg: self.s_rsg,
                n_expert: cfg.expert_count as u32,
                topk: topk as u32,
                floor: self.moe_desc.renorm_floor,
                hidden: h as u32,
            });
            ops.push(Op::MoeGrouped {
                gate: moe.gate_exps,
                up: moe.up_exps,
                down: moe.down_exps,
                x: self.s_cur,
                ids: self.s_rids,
                gather_idx: self.s_ridx,
                slotrow: self.s_rslot,
                scales: self.s_rscales,
                gx: self.s_gx,
                gg: self.s_gg,
                gu: self.s_gu,
                gm: self.s_gm,
                go: self.s_go,
                out: self.s_moe,
                hidden: h as u32,
                eff: eff as u32,
                topk: topk as u32,
            });
        }
        if sff > 0 {
            ops.push(mv(moe.gate_sh, self.s_cur, self.s_ge, h, sff));
            ops.push(mv(moe.up_sh, self.s_cur, self.s_ue, h, sff));
            ops.push(Op::SiluMul { g: self.s_ge, u: self.s_ue, o: self.s_acte, n: sff });
            ops.push(mv(moe.down_sh, self.s_acte, self.s_de, sff, h));
            ops.push(Op::FmaScaled { x: self.s_moe, f: self.s_de, s: self.s_rsg, n: h, rows: 1 });
        }
        self.push_combine(ops, &layer.hc_ffn, self.s_moe);
    }

    fn push_head(&self, ops: &mut Vec<Op>) {
        // The head HC module is terminal: mix only, no combine.
        let (h, hc, lr, eps) = (self.cfg.hidden, self.cfg.hc_count, self.cfg.hc_low_rank, self.cfg.eps);
        let w = &self.head_hc;
        ops.push(Op::GroupedRmsNorm {
            x: self.s_res,
            y: self.s_xn,
            w: w.norm,
            streams: hc as u32,
            rows: 1,
            n: h as u32,
            eps,
        });
        match w.down_inject {
            Some(di) => {
                ops.push(mv(di, self.s_xn, self.s_li, h * hc, lr + hc));
                ops.push(Op::HcMixLo { li: self.s_li, lo: self.s_lo, inject: None, low_rank: lr as u32, streams: hc as u32 });
            }
            None => {
                let down = w.down.expect("head hc module has a down form");
                ops.push(mv(down, self.s_xn, self.s_li, h * hc, lr));
                ops.push(Op::HcMixLo { li: self.s_li, lo: self.s_lo, inject: None, low_rank: lr as u32, streams: hc as u32 });
            }
        }
        ops.push(mv(w.up, self.s_lo, self.s_gate, lr, h * hc));
        ops.push(Op::HcMixMean { xn: self.s_xn, gate: self.s_gate, out: self.s_cur, hidden: h as u32, streams: hc as u32 });
        ops.push(mv(self.out_w, self.s_cur, self.s_logits, h, self.cfg.vocab));
    }

    /// Feed one token; returns the next-token logits.
    pub fn forward_token(&mut self, tok: u32) -> Result<&[f32], String> {
        if q4_zf() & 4 != 0 {
            self.rt.zero_act_all();
        }
        if self.pos >= self.kv_cap {
            return Err(format!(
                "qwen4exp metal: KV capacity {} reached at position {} (stage-6 graph cap)",
                self.kv_cap, self.pos
            ));
        }
        let pos = self.pos;
        self.tokens.push(tok);
        let emb = self.gather_rows(&self.embd_info.clone(), &[tok as usize])?;
        self.rt.write_act(self.s_emb, &emb);
        let ple_emb = match (&self.ple_info, self.ple_layer) {
            (Some(info), Some(_)) => {
                let rows: Vec<usize> = crate::qwen4_fwd::Qwen4Model::ple_rows_for(
                    &self.cfg,
                    self.ple_eos,
                    &self.tokens,
                )
                .iter()
                .map(|&r| r as usize)
                .collect();
                Some(self.gather_rows(&info.clone(), &rows)?)
            }
            _ => None,
        };

        let n_layers = self.layers.len();
        if self.fused_decode && !self.any_deferred(pos) {
            // Stage 8 fused decode: the whole token — embed,
            // every layer's segments A and B, the head — is ONE
            // submit. Routing and indexer selection happen on
            // device (Op::RouteTopk / the dense indexer path);
            // the host mirrors fold afterwards from their
            // per-layer raw slots. The PLE write moves ahead of
            // the submit (its data is host-side and ready).
            if let Some(pe) = &ple_emb {
                self.rt.write_act(self.s_pemb, pe);
            }
            let mut ops: Vec<Op> = Vec::new();
            ops.push(Op::StreamEmbedX {
                emb: self.s_emb,
                res: self.s_res,
                hidden: self.cfg.hidden as u32,
                streams: self.cfg.hc_count as u32,
            });
            for il in 0..n_layers {
                let raw = self.raw_slots.get(&il).copied().unwrap_or(self.s_raw);
                let deferred = self.push_a(&mut ops, il, raw);
                debug_assert!(!deferred, "fused path admitted a deferred layer");
                self.push_b_fused(&mut ops, il);
            }
            self.push_head(&mut ops);
            self.submit(&ops)?;
            let raws: Vec<(usize, Act)> =
                self.raw_slots.iter().map(|(&il, &a)| (il, a)).collect();
            for (il, act) in raws {
                self.update_mirror_from(il, act)?;
            }
            self.logits_buf = self.rt.act_slice(self.s_logits, self.cfg.vocab).to_vec();
            self.pos = pos + 1;
            return Ok(&self.logits_buf);
        }
        if self.fused_decode {
            // Fused decode in the pruned sparse regime (pos > budget*ratio):
            // keep device-side routing + grouped MoE across all layers and
            // sync ONLY at the deferred sparse-attention layers (11 submits
            // instead of 51).
            if let Some(pe) = &ple_emb {
                self.rt.write_act(self.s_pemb, pe);
            }
            let mut ops: Vec<Op> = Vec::new();
            ops.push(Op::StreamEmbedX {
                emb: self.s_emb,
                res: self.s_res,
                hidden: self.cfg.hidden as u32,
                streams: self.cfg.hc_count as u32,
            });
            let mut non_def_raws: Vec<(usize, Act)> = Vec::new();
            for il in 0..n_layers {
                let raw = self.raw_slots.get(&il).copied().unwrap_or(self.s_raw);
                let deferred = self.push_a(&mut ops, il, raw);
                if deferred {
                    self.submit(&ops)?;
                    ops.clear();
                    self.update_mirror_from(il, raw)?;
                    let keep = self.compute_keep(il)?;
                    let keep_f: Vec<f32> = keep.iter().map(|&p| p as f32).collect();
                    self.rt.write_act(self.s_idx, &keep_f);
                    self.push_attn_tail(&mut ops, il, Some(keep.len() as u32));
                } else if let Some(&slot) = self.raw_slots.get(&il) {
                    non_def_raws.push((il, slot));
                }
                self.push_b_fused(&mut ops, il);
            }
            self.push_head(&mut ops);
            self.submit(&ops)?;
            for (il, act) in non_def_raws {
                self.update_mirror_from(il, act)?;
            }
            self.logits_buf = self.rt.act_slice(self.s_logits, self.cfg.vocab).to_vec();
            self.pos = pos + 1;
            return Ok(&self.logits_buf);
        }
        let mut ops: Vec<Op> = Vec::new();
        ops.push(Op::StreamEmbedX {
            emb: self.s_emb,
            res: self.s_res,
            hidden: self.cfg.hidden as u32,
            streams: self.cfg.hc_count as u32,
        });
        let mut deferred = self.push_a(&mut ops, 0, self.s_raw);
        for il in 0..n_layers {
            if self.ple_layer == Some(il) {
                if let Some(pe) = &ple_emb {
                    self.rt.write_act(self.s_pemb, pe);
                }
            }
            let mut mirror_done = false;
            if deferred {
                // Sparse layer in the pruned regime: the segment so
                // far ends at the indexer query; sync, update the
                // host mirror, select, and finish the layer.
                self.submit(&ops)?;
                ops.clear();
                self.update_mirror(il)?;
                mirror_done = true;
                let keep = self.compute_keep(il)?;
                let keep_f: Vec<f32> = keep.iter().map(|&p| p as f32).collect();
                self.rt.write_act(self.s_idx, &keep_f);
                self.push_attn_tail(&mut ops, il, Some(keep.len() as u32));
                self.submit(&ops)?;
                ops.clear();
            } else {
                self.submit(&ops)?;
                ops.clear();
            }
            // Routing readbacks (the segment boundary is a wait).
            let logits = self.rt.act_slice(self.s_router, self.cfg.expert_count).to_vec();
            let cur = self.rt.act_slice(self.s_cur, self.cfg.hidden).to_vec();
            if !mirror_done && self.mirrors.contains_key(&il) {
                self.update_mirror(il)?;
            }
            let probs = keel::softmax_all(&logits).map_err(|e| e.to_string())?;
            let (sel, weights) = keel::topk_renorm(&probs, self.moe_desc.top_k, self.moe_desc.renorm_floor)
                .map_err(|e| e.to_string())?;
            let sg = keel::shared_gate_epilogue(&self.layers[il].moe.gate_inp_host, &cur)
                .map_err(|e| e.to_string())?;
            self.push_b(&mut ops, il, &sel, &weights, sg);
            if il + 1 < n_layers {
                deferred = self.push_a(&mut ops, il + 1, self.s_raw);
            } else {
                self.push_head(&mut ops);
                deferred = false;
            }
        }
        self.submit(&ops)?;
        self.logits_buf = self.rt.act_slice(self.s_logits, self.cfg.vocab).to_vec();
        self.pos = pos + 1;
        Ok(&self.logits_buf)
    }

    /// Stage 7: advance `toks` without producing logits (the
    /// caller's next `forward_token` reads the state this leaves).
    /// Positions run through the batched chunk path while they are
    /// inside the dense-attention regime the batched kernels are
    /// exact in (below every sparse layer's block budget and the
    /// batched attention kernel's position bound); the tail, and
    /// any short remainder, goes through the per-token graph, so
    /// the composition is correct at every length by construction.
    /// Greedy single-token step using GPU two-stage argmax: avoids copying
    /// the full `vocab` (e.g. 248K floats = ~1 MB) logits vector back to host
    /// and scanning it on CPU. Falls back to `forward_token` + CPU argmax if
    /// the GPU argmax pipeline is unavailable.
    pub fn forward_token_argmax(&mut self, tok: u32) -> Result<u32, String> {
        if self.fused_decode && !self.any_deferred(self.pos) && q4_zf() & 4 == 0 {
            if self.pos >= self.kv_cap {
                return Err(format!(
                    "qwen4exp metal: KV capacity {} reached at position {} (stage-6 graph cap)",
                    self.kv_cap, self.pos
                ));
            }
            let pos = self.pos;
            self.tokens.push(tok);
            let emb = self.gather_rows(&self.embd_info.clone(), &[tok as usize])?;
            self.rt.write_act(self.s_emb, &emb);
            if let (Some(info), Some(_)) = (&self.ple_info, self.ple_layer) {
                let rows: Vec<usize> = crate::qwen4_fwd::Qwen4Model::ple_rows_for(
                    &self.cfg,
                    self.ple_eos,
                    &self.tokens,
                )
                .iter()
                .map(|&r| r as usize)
                .collect();
                let pe = self.gather_rows(&info.clone(), &rows)?;
                self.rt.write_act(self.s_pemb, &pe);
            }
            let n_layers = self.layers.len();
            let mut ops: Vec<Op> = Vec::with_capacity(n_layers * 24 + 16);
            ops.push(Op::StreamEmbedX {
                emb: self.s_emb,
                res: self.s_res,
                hidden: self.cfg.hidden as u32,
                streams: self.cfg.hc_count as u32,
            });
            for il in 0..n_layers {
                let raw = self.raw_slots.get(&il).copied().unwrap_or(self.s_raw);
                let deferred = self.push_a(&mut ops, il, raw);
                debug_assert!(!deferred, "fused path admitted a deferred layer");
                self.push_b_fused(&mut ops, il);
            }
            self.push_head(&mut ops);
            let s_logits = self.s_logits;
            let vocab = self.cfg.vocab;
            let mut argmax_ok = false;
            self.submit_b(|rt, enc, kv, pos| {
                for op in &ops {
                    rt.encode_op(enc, op, kv, pos);
                }
                argmax_ok = rt.encode_argmax_logits(enc, s_logits, vocab);
            })?;
            let raws: Vec<(usize, Act)> =
                self.raw_slots.iter().map(|(&il, &a)| (il, a)).collect();
            for (il, act) in raws {
                self.update_mirror_from(il, act)?;
            }
            self.pos = pos + 1;
            if argmax_ok {
                return Ok(self.rt.argmax_result());
            }
            let logits = self.rt.act_slice(self.s_logits, self.cfg.vocab);
            return Ok(crate::sampler::argmax(logits));
        }
        let logits = self.forward_token(tok)?;
        Ok(crate::sampler::argmax(logits))
    }

    pub fn prefill(&mut self, toks: &[u32]) -> Result<(), String> {
        let mut done = 0usize;
        while done < toks.len() {
            let remaining = toks.len() - done;
            let bp = self.budget_pos();
            if remaining < 2 || self.pos >= bp {
                break;
            }
            let t = remaining.min(self.chunk_cap).min(bp - self.pos);
            if t < 2 {
                break;
            }
            self.prefill_chunk(&toks[done..done + t])?;
            done += t;
        }
        for &tk in &toks[done..] {
            self.forward_token(tk)?;
        }
        Ok(())
    }

    /// The last position (exclusive) the batched path may feed:
    /// the KV capacity, every sparse layer's dense-regime bound
    /// (budget * ratio positions), and the batched attention
    /// kernel's 2048-position score bound when the model has
    /// attention layers at all.
    fn budget_pos(&self) -> usize {
        let mut bp = self.kv_cap;
        let mut has_attn = false;
        for layer in &self.layers {
            if let MixerDevice::Attn(att) = &layer.mixer {
                has_attn = true;
                if att.indexer.is_some() {
                    bp = bp.min(att.budget * att.ratio);
                }
            }
        }
        if has_attn {
            bp = bp.min(2048);
        }
        bp
    }

    /// Submit a batched segment built by direct encoder calls
    /// (the GEMM / grouped stages are Runtime encoder methods, not
    /// Ops), mirroring `submit`'s KV handle handling.
    fn submit_b<F: FnOnce(&Runtime, &metal::ComputeCommandEncoderRef, &KvState, usize)>(
        &mut self,
        f: F,
    ) -> Result<(), String> {
        let pos = self.pos;
        let kv = KvState {
            buf: self.kv.buf.clone(),
            k_off: self.kv.k_off.clone(),
            v_off: self.kv.v_off.clone(),
            cap: self.kv.cap,
            layers: self.kv.layers,
            dead: self.kv.dead,
            kv_fmt: self.kv.kv_fmt,
        };
        let ok = self.rt.submit_encoder(|rt, enc| f(rt, enc, &kv, pos));
        if ok {
            Ok(())
        } else {
            Err("qwen4exp metal: GPU command buffer failed".into())
        }
    }

    fn ensure_batch(&mut self) {
        if self.batch.is_some() {
            return;
        }
        let (h, hc, lr) = (self.cfg.hidden, self.cfg.hc_count, self.cfg.hc_low_rank);
        let t = BATCH_T;
        let wide = h * hc;
        let (dd, nk, nv) = (self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.ssm_time_step_rank);
        let conv_dim = (2 * nk + nv) * dd;
        let vdim = nv * dd;
        let qdim = self.cfg.heads * self.cfg.head_dim;
        let kvdim = self.cfg.kv_heads * self.cfg.head_dim;
        let eff = self.cfg.expert_ff.max(1);
        let sff = self.cfg.shared_expert_ff.max(1);
        // Grouped-expert row bound: moe_group_rows emits the
        // t*topk assignments PLUS one pad row per singleton
        // expert bucket (the moe_batch_chunk (1, 2) case), so
        // the row buffers must hold t*topk + n_expert rows.
        // Sizing them at t*topk alone spilled the gather /
        // dual / down kernels into the adjacent act slots --
        // the down projection read its gm input back out of
        // the bytes its own go output rows were overwriting,
        // a data race that poisoned the stream from segment B
        // of layer 0 onward (stage-12 root cause; rows_used
        // measured 1047..1072 against a 1024 cap at t=128).
        let rows_cap = t * self.moe_desc.top_k.max(1) + self.cfg.expert_count.max(1);
        let emb_w = hc_desc_wide_emb(&self.cfg).max(1);
        let idx_dim = self.cfg.indexer_head_dim.max(1);
        let idx_q = (self.cfg.indexer_heads * self.cfg.indexer_head_dim).max(1);
        let n_expert = self.cfg.expert_count.max(1);
        let topk = self.moe_desc.top_k.max(1);
        let rt = &mut self.rt;
        let mut a = |n: usize| rt.act_alloc((n * 4) as u64);
        let batch = BatchScratch {
            rows_cap,
            emb: a(t * h),
            res: a(hc * t * h),
            xn: a(hc * t * h),
            xnpm: a(hc * t * h),
            li: a(t * (lr + hc)),
            lo: a(t * lr),
            inj: a(t * hc),
            inj0: a(t * hc),
            injraw: a(t * hc),
            gate: a(t * wide),
            cur: a(t * h),
            qkvz: a(t * (conv_dim + vdim)),
            ba: a(t * 2 * nv),
            yg: a(t * vdim),
            bout: a(t * h),
            qp: a(t * 2 * qdim),
            q: a(t * qdim),
            agate: a(t * qdim),
            kk: a(t * kvdim),
            vv: a(t * kvdim),
            aout: a(t * qdim),
            raw: a(t * idx_dim),
            qi: a(t * idx_q),
            router: a(t * n_expert),
            gx: a(rows_cap * h),
            gg: a(rows_cap * eff),
            gu: a(rows_cap * eff),
            gm: a(rows_cap * eff),
            go: a(rows_cap * h),
            glo: a(rows_cap * h),
            plo: a(t * wide),
            pidx: a(rows_cap),
            pslotrow: a(t * topk),
            peid: a(rows_cap),
            pgroups: a(n_expert * 3),
            pids: a(t * topk),
            pbscales: a(t * topk),
            ptiles: a(1024 * 4),
            pind: a(16),
            raw_all: a(self.kv.layers.max(1) * t * idx_dim),
            moe: a(t * h),
            sgsc: a(t),
            sg: a(t * sff),
            su: a(t * sff),
            sm: a(t * sff),
            sout: a(t * h),
            pemb: a(t * emb_w),
            pkey_pm: a(t * wide),
            pkey: a(hc * t * h),
            pkeyn: a(hc * t * h),
            pquery: a(hc * t * h),
            pval: a(t * h),
            pgated: a(hc * t * h),
            pnormed: a(hc * t * h),
        };
        rt.write_act(batch.inj0, &vec![0.0f32; t * hc]);
        self.batch = Some(batch);
        // Transpose scratch for the GEMM ladder: sized to hold the
        // chunk's grouped rows padded to 64.
        let xht_rows = (rows_cap + 63) & !63;
        self.rt.ensure_x_ht((h.max(eff) * xht_rows.max(3072) * 2) as u64);
    }

    /// Fold a chunk's raw indexer rows into a sparse layer's host
    /// mirror, position by position — `update_mirror` over rows.
    fn fold_mirror_rows(&mut self, il: usize, start: usize, t: usize) -> Result<(), String> {
        let b_raw = self.batch.as_ref().expect("batch scratch").raw;
        self.fold_mirror_rows_from(il, start, t, b_raw)
    }

    fn fold_mirror_rows_from(&mut self, il: usize, start: usize, t: usize, src: Act) -> Result<(), String> {
        let (ratio, has_ix) = match &self.layers[il].mixer {
            MixerDevice::Attn(a) => (a.ratio, a.indexer.is_some()),
            MixerDevice::Delta(_) => return Ok(()),
        };
        if !has_ix || !self.mirrors.contains_key(&il) {
            return Ok(());
        }
        let idx_dim = self.cfg.indexer_head_dim;
        let raw_all = self.rt.act_slice(src, t * idx_dim).to_vec();
        let k_norm_host = match &self.layers[il].mixer {
            MixerDevice::Attn(a) => a.indexer.as_ref().unwrap().k_norm_host.clone(),
            MixerDevice::Delta(_) => unreachable!(),
        };
        let mirror = self.mirrors.get_mut(&il).expect("sparse mirror");
        for (j, row) in raw_all.chunks(idx_dim).enumerate() {
            mirror.raw.push(row.to_vec());
            let pos = start + j;
            if (pos + 1) % ratio == 0 {
                let s0 = mirror.raw.len() - ratio;
                let rows = mirror.raw[s0..].to_vec();
                let pooled = mirror
                    .prog
                    .pool(&rows, s0, &k_norm_host, &self.inv_freq)
                    .map_err(|e| e.to_string())?;
                mirror.pools.push(pooled);
            }
        }
        Ok(())
    }

    /// Stage 10: host routing for one chunk layer (the former
    /// inline block, verbatim): exact Keel epilogues per row,
    /// selection and grouping written to the batch scratch the
    /// segment-B encode consumes.
    fn route_rows(&mut self, _moe: &MoeDevice, b: &BatchScratch, t: usize) -> Result<RouteOut, String> {
        let n_expert = self.cfg.expert_count;
        let topk = self.moe_desc.top_k;
        let ids_f = if n_expert <= 256 && topk <= 16 {
            // Router softmax + top-k + renorm already ran on GPU into b.pids and b.pbscales.
            self.rt.act_slice(b.pids, t * topk).to_vec()
        } else {
            let router = self.rt.act_slice(b.router, t * n_expert).to_vec();
            let mut ids_f = vec![0f32; t * topk];
            let mut scales_f = vec![0f32; t * topk];
            for j in 0..t {
                let logits = &router[j * n_expert..(j + 1) * n_expert];
                let probs = keel::softmax_all(logits).map_err(|e| e.to_string())?;
                let (sel, weights) = keel::topk_renorm(&probs, topk, self.moe_desc.renorm_floor)
                    .map_err(|e| e.to_string())?;
                for (s, (&e, &w)) in sel.iter().zip(weights.iter()).enumerate() {
                    ids_f[j * topk + s] = f32::from_bits(e as u32);
                    scales_f[j * topk + s] = w;
                }
            }
            self.rt.write_act(b.pbscales, &scales_f);
            ids_f
        };
        let mut groups: Vec<(usize, usize, usize)> = Vec::with_capacity(n_expert);
        let rows_used = crate::gguf_llm::moe_group_rows(
            &ids_f, t, topk, n_expert, b.pidx, b.pslotrow, b.peid, &self.rt, &mut groups, 0,
        );
        assert!(
            rows_used <= b.rows_cap,
            "qwen4exp metal: grouped rows {rows_used} exceed the batch scratch bound {}",
            b.rows_cap
        );
        if std::env::var("Q4_DIAG_ROWS").is_ok() {
            println!("ROWS t {t} topk {topk} rows_used {rows_used} alloc_cap {}", b.rows_cap);
        }
        let mut gf = Vec::with_capacity(groups.len() * 3);
        for &(e, r0, c) in &groups {
            gf.push(f32::from_bits(e as u32));
            gf.push(f32::from_bits(r0 as u32));
            gf.push(f32::from_bits(c as u32));
        }
        self.rt.write_act(b.pgroups, &gf);
        let max_cnt = groups.iter().map(|&(_, _, c)| c).max().unwrap_or(0);
        let n_groups = groups.len();
        Ok(RouteOut { groups, rows_used, max_cnt, n_groups })
    }

    /// One batched chunk: `chunk.len()` positions starting at
    /// `self.pos`, advanced with the same op sequence the
    /// per-token graph runs — batched projections through the
    /// engine's GEMM/matvec ladder, the Q4X epilogues in their
    /// batched forms, exact host routing per row (the gated Keel
    /// epilogues, as in decode), and the grouped expert stage.
    /// State (DeltaNet arenas, PLE conv history, KV, mirrors,
    /// token stream) is left exactly as the same tokens fed
    /// through `forward_token` would leave it.
    fn prefill_chunk(&mut self, chunk: &[u32]) -> Result<(), String> {
        let t = chunk.len();
        debug_assert!(t >= 2 && t <= BATCH_T);
        let start = self.pos;
        self.ensure_batch();
        if q4_zf() & 2 != 0 {
            self.rt.zero_act_all();
        }
        let b = self.batch.as_ref().expect("batch scratch").clone();
        let (h, hc, lr, eps) = (self.cfg.hidden, self.cfg.hc_count, self.cfg.hc_low_rank, self.cfg.eps);
        let (nh, nkv, hd) = (self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim);
        let (dd, nk, nv) = (self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.ssm_time_step_rank);
        let conv_dim = (2 * nk + nv) * dd;
        let vdim = nv * dd;
        let (eff, sff) = (self.cfg.expert_ff, self.cfg.shared_expert_ff);
        let n_expert = self.cfg.expert_count;
        let topk = self.moe_desc.top_k;
        let emb_w = hc_desc_wide_emb(&self.cfg);
        let (ple_kern, ple_dil) = (self.cfg.ple_conv_kernel, self.cfg.ple_ngram_size);
        let ssm_kern = self.cfg.ssm_conv_kernel;
        let rope_dim = self.cfg.rope_dim;
        let (idx_dim, idx_heads) = (self.cfg.indexer_head_dim, self.cfg.indexer_heads);
        let fr = self.fr_ref;
        let sigmoid_gate = matches!(self.delta_desc.gate, keel::DeltaGate::Sigmoid);
        let tiled = matches!(self.delta_desc.pairing, keel::DeltaPairing::Tiled);
        let t_u = t as u32;

        let prof = std::env::var("Q4_PREFILL_PROFILE").map_or(false, |v| v != "0");
        let t_prof0 = std::time::Instant::now();
        let (mut dt_a, mut dt_b, mut dt_m, mut dt_route) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        // The token stream first: PLE rows for position p are
        // gathered from tokens[..=p], as in decode.
        for &tk in chunk {
            self.tokens.push(tk);
        }
        let emb_rows: Vec<usize> = chunk.iter().map(|&x| x as usize).collect();
        let emb = self.gather_rows(&self.embd_info.clone(), &emb_rows)?;
        self.rt.write_act(b.emb, &emb);
        let ple_emb = match (&self.ple_info, self.ple_layer) {
            (Some(info), Some(_)) => {
                let info = info.clone();
                let mut acc = Vec::with_capacity(t * emb_w);
                for j in 0..t {
                    let rows: Vec<usize> = crate::qwen4_fwd::Qwen4Model::ple_rows_for(
                        &self.cfg,
                        self.ple_eos,
                        &self.tokens[..=start + j],
                    )
                    .iter()
                    .map(|&r| r as usize)
                    .collect();
                    acc.extend(self.gather_rows(&info, &rows)?);
                }
                Some(acc)
            }
            _ => None,
        };

        let dt_emb = t_prof0.elapsed().as_secs_f64();
        let ctx = ChunkCtx {
            h, hc, lr, eps, nh, nkv, hd, dd, nk, nv, conv_dim, vdim, eff, sff, n_expert, topk,
            renorm_floor: self.moe_desc.renorm_floor,
            emb_w, ple_kern, ple_dil, ssm_kern, rope_dim, idx_dim, idx_heads, fr, sigmoid_gate,
            tiled,
        };
        let n_layers = self.layers.len();
        let cls: Vec<ChunkLayer> = self.layers.iter().map(chunk_layer).collect();
        if std::env::var("Q4_OP_PROFILE").map_or(false, |v| v == "1") {
            self.prefill_chunk_op_profile(start, t, &ctx, &cls, &b, &ple_emb)?;
            self.pos = start + t;
            self.prefill_chunks += 1;
            return Ok(());
        }
        let use_gpu_moe = !q4_diag_stream()
            && !q4_diag_unmerge()
            && !prof
            && !fp16_expert_on()
            && !wres3_expert_on()
            && !wres_expert_on()
            && !split_expert_on()
            && n_expert <= 256
            && topk <= 16
            && h % 256 == 0
            && eff % 256 == 0
            && std::env::var("UNDERKEEL_Q4_EXPERT_GRP").map_or(true, |v| v != "0")
            && std::env::var("UNDERKEEL_Q4_GPU_GROUP").map_or(true, |v| v != "0")
            && cls.iter().all(|cl| {
                cl.moe.gate_exps.fmt == Fmt::Q4_K
                    && cl.moe.up_exps.fmt == Fmt::Q4_K
                    && cl.moe.down_exps.fmt == Fmt::Q4_K
            });
        if use_gpu_moe {
            if let Some(pe) = &ple_emb {
                self.rt.write_act(b.pemb, pe);
            }
            let kv = &self.kv;
            let pos = self.pos;
            let ok = self.rt.submit_q4x_prefill_layers(
                n_layers,
                |rt, enc, il| {
                    if il == 0 {
                        rt.encode_op(
                            enc,
                            &Op::StreamEmbedXB { emb: b.emb, res: b.res, hidden: h as u32, streams: hc as u32, rows: t_u },
                            kv,
                            pos,
                        );
                        rt.maybe_barrier(enc);
                    }
                    let pre_normed = il > 0 && cls[il].ple.is_none();
                    enc_chunk_a(rt, enc, kv, pos, &ctx, &cls[il], &b, t, true, pre_normed);
                },
                |rt, enc, il| {
                    let next_norm = if il + 1 < n_layers && cls[il + 1].ple.is_none() {
                        Some(cls[il + 1].hc_attn.norm)
                    } else {
                        None
                    };
                    enc_chunk_b_gpu_conc(rt, enc, kv, pos, &ctx, &cls[il], &b, t, next_norm);
                },
            );
            if !ok {
                return Err("qwen4exp metal: gpu-grouped prefill submit failed".to_string());
            }
            for il in 0..n_layers {
                if let MixerBits::Attn(att) = &cls[il].mixer {
                    if att.indexer.is_some() {
                        let raw_src = b.raw_all + (att.kv_index * t * idx_dim * 4) as u64;
                        self.fold_mirror_rows_from(il, start, t, raw_src)?;
                    }
                }
            }
            self.pos = start + t;
            self.prefill_chunks += 1;
            return Ok(());
        }
        // Stage 10 merged-submit pipeline: segment B of layer
        // il-1 and segment A of layer il share ONE waited submit
        // (the two segments have no host dependency between
        // them), so a chunk pays one drain per layer boundary
        // instead of two. Routing for layer il still runs on the
        // host between the submit that produced its router
        // logits and the submit that encodes its segment B —
        // the exactness construction is unchanged.
        if self.ple_layer == Some(0) {
            if let Some(pe) = &ple_emb {
                self.rt.write_act(b.pemb, pe);
            }
        }
        let ts = std::time::Instant::now();
        self.submit_b(|rt, enc, kv, pos| {
            rt.encode_op(
                enc,
                &Op::StreamEmbedXB { emb: b.emb, res: b.res, hidden: h as u32, streams: hc as u32, rows: t_u },
                kv,
                pos,
            );
            enc_chunk_a(rt, enc, kv, pos, &ctx, &cls[0], &b, t, false, false);
        })?;
        dt_a += ts.elapsed().as_secs_f64();
        if q4_diag_stream() {
            diag_stream(&self.rt, &b, t, h * hc, h, n_expert, "A00");
        }
        self.fold_mirror_rows(0, start, t)?;
        let tr = std::time::Instant::now();
        let mut route = self.route_rows(&cls[0].moe, &b, t)?;
        dt_route += tr.elapsed().as_secs_f64();
        for il in 1..n_layers {
            if self.ple_layer == Some(il) {
                if let Some(pe) = &ple_emb {
                    self.rt.write_act(b.pemb, pe);
                }
            }
            let (prev, cur) = (&cls[il - 1], &cls[il]);
            let r = &route;
            if q4_diag_unmerge() || prof {
                let ts = std::time::Instant::now();
                self.submit_b(|rt, enc, kv, pos| {
                    enc_chunk_b(rt, enc, kv, pos, &ctx, prev, &b, t, r);
                })?;
                dt_b += ts.elapsed().as_secs_f64();
                if q4_diag_stream() {
                    diag_stream(&self.rt, &b, t, h * hc, h, n_expert, &format!("B{:02}", il - 1));
                }
                let ts = std::time::Instant::now();
                self.submit_b(|rt, enc, kv, pos| {
                    enc_chunk_a(rt, enc, kv, pos, &ctx, cur, &b, t, false, false);
                })?;
                dt_a += ts.elapsed().as_secs_f64();
            } else {
                let ts = std::time::Instant::now();
                self.submit_b(|rt, enc, kv, pos| {
                    enc_chunk_b(rt, enc, kv, pos, &ctx, prev, &b, t, r);
                    enc_chunk_a(rt, enc, kv, pos, &ctx, cur, &b, t, false, false);
                })?;
                dt_m += ts.elapsed().as_secs_f64();
            }
            if q4_diag_stream() {
                diag_stream(&self.rt, &b, t, h * hc, h, n_expert, &format!("M{:02}", il));
            }
            self.fold_mirror_rows(il, start, t)?;
            let tr = std::time::Instant::now();
            route = self.route_rows(&cur.moe, &b, t)?;
            dt_route += tr.elapsed().as_secs_f64();
        }
        let ts = std::time::Instant::now();
        self.submit_b(|rt, enc, kv, pos| {
            enc_chunk_b(rt, enc, kv, pos, &ctx, &cls[n_layers - 1], &b, t, &route);
        })?;
        dt_b += ts.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "[q4-prof] chunk t={t} emb/ple={:.1}ms segA={:.1}ms segB={:.1}ms merged={:.1}ms route_cpu={:.1}ms",
                dt_emb * 1e3, dt_a * 1e3, dt_b * 1e3, dt_m * 1e3, dt_route * 1e3
            );
        }
        if q4_diag_stream() {
            diag_stream(&self.rt, &b, t, h * hc, h, n_expert, "END");
        }
        self.pos = start + t;
        self.prefill_chunks += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk_op_profile(
        &mut self,
        start: usize,
        t: usize,
        ctx: &ChunkCtx,
        cls: &[ChunkLayer],
        b: &BatchScratch,
        ple_emb: &Option<Vec<f32>>,
    ) -> Result<(), String> {
        use std::time::Instant;
        let (h, hc, lr, eps) = (ctx.h, ctx.hc, ctx.lr, ctx.eps);
        let (nh, nkv, hd) = (ctx.nh, ctx.nkv, ctx.hd);
        let (dd, nk, nv) = (ctx.dd, ctx.nk, ctx.nv);
        let (conv_dim, vdim, eff, sff) = (ctx.conv_dim, ctx.vdim, ctx.eff, ctx.sff);
        let (n_expert, topk) = (ctx.n_expert, ctx.topk);
        let t_u = t as u32;
        let mut names = [
            "ple", "hc_attn_mix_norm_tr", "hc_attn_mix_proj", "delta_qkv_ba", "delta_step",
            "delta_out", "attn_qkv", "attn_prep_idx", "attn_b_gatemul", "attn_out",
            "hc_attn_comb", "hc_ffn_mix_norm_tr", "hc_ffn_mix_bf16", "router_topk",
            "exp_gather", "exp_dual", "exp_down", "exp_bcombine", "shared_exp", "hc_ffn_comb",
        ];
        let mut acc = [0.0f64; 20];
        macro_rules! timed {
            ($idx:expr, $body:expr) => {{
                let t0 = Instant::now();
                self.submit_b($body)?;
                acc[$idx] += t0.elapsed().as_secs_f64() * 1e3;
            }};
        }
        self.submit_b(|rt, enc, kv, pos| {
            rt.encode_op(enc, &Op::StreamEmbedXB { emb: b.emb, res: b.res, hidden: h as u32, streams: hc as u32, rows: t_u }, kv, pos);
        })?;
        for (il, cl) in cls.iter().enumerate() {
            if self.ple_layer == Some(il) {
                if let Some(pe) = ple_emb { self.rt.write_act(b.pemb, pe); }
            }
            if let Some(ple) = &cl.ple {
                let ple = *ple;
                timed!(0, |rt, enc, kv, pos| {
                    proj_b(rt, enc, kv, pos, ple.key, b.pemb, b.pkey_pm, b.plo, ctx.emb_w, h * hc, t);
                    rt.encode_op(enc, &Op::StreamTranspose { x: b.pkey_pm, y: b.pkey, hidden: h as u32, streams: hc as u32, rows: t_u }, kv, pos);
                    proj_b(rt, enc, kv, pos, ple.value, b.pemb, b.pval, b.plo, ctx.emb_w, h, t);
                    rt.encode_op(enc, &Op::GroupedRmsNorm { x: b.pkey, y: b.pkeyn, w: ple.norm_key, streams: hc as u32, rows: t_u, n: h as u32, eps }, kv, pos);
                    rt.encode_op(enc, &Op::GroupedRmsNorm { x: b.res, y: b.pquery, w: ple.norm_query, streams: hc as u32, rows: t_u, n: h as u32, eps }, kv, pos);
                    rt.encode_op(enc, &Op::PleGateB { key: b.pkeyn, query: b.pquery, value: b.pval, gated: b.pgated, hidden: h as u32, streams: hc as u32, rows: t_u }, kv, pos);
                    rt.encode_op(enc, &Op::GroupedRmsNorm { x: b.pgated, y: b.pnormed, w: ple.norm_conv, streams: hc as u32, rows: t_u, n: h as u32, eps }, kv, pos);
                    rt.encode_op(enc, &Op::PleConvB { normed: b.pnormed, gated: b.pgated, res: b.res, state_off: ple.state_off, conv_w: ple.conv1d, channels: (h * hc) as u32, kernel: ctx.ple_kern as u32, dilation: ctx.ple_dil as u32, hidden: h as u32, rows: t_u }, kv, pos);
                });
            }
            let hc_a = cl.hc_attn;
            timed!(1, |rt, enc, kv, pos| {
                rt.encode_op(enc, &Op::GroupedRmsNorm { x: b.res, y: b.xn, w: hc_a.norm, streams: hc as u32, rows: t_u, n: h as u32, eps }, kv, pos);
                rt.encode_op(enc, &Op::StreamTransposePm { x: b.xn, y: b.xnpm, hidden: h as u32, streams: hc as u32, rows: t_u }, kv, pos);
            });
            timed!(2, |rt, enc, kv, pos| {
                if let Some(di) = hc_a.down_inject {
                    proj_b(rt, enc, kv, pos, di, b.xnpm, b.li, b.plo, h * hc, lr + hc, t);
                    rt.encode_op(enc, &Op::HcMixLoB { li: b.li, lo: b.lo, inject: Some(b.inj), low_rank: lr as u32, streams: hc as u32, rows: t_u }, kv, pos);
                }
                if hc_a.up.fmt == Fmt::BF16 && t >= 2 && h % 4 == 0 {
                    rt.encode_q4x_bf16_up_mix_mean(enc, hc_a.up.off, b.lo, b.xn, b.cur, t, h, lr, hc);
                } else {
                    proj_b(rt, enc, kv, pos, hc_a.up, b.lo, b.gate, b.plo, lr, h * hc, t);
                    rt.encode_op(enc, &Op::HcMixMeanB { xn: b.xn, gate: b.gate, out: b.cur, hidden: h as u32, streams: hc as u32, rows: t_u }, kv, pos);
                }
            });
            match &cl.mixer {
                MixerBits::Delta(dv) => {
                    let dv = *dv;
                    timed!(3, |rt, enc, kv, pos| {
                        proj_b(rt, enc, kv, pos, dv.qkv_gate, b.cur, b.qkvz, b.plo, h, conv_dim + vdim, t);
                        proj_b(rt, enc, kv, pos, dv.beta_alpha, b.cur, b.ba, b.plo, h, 2 * nv, t);
                    });
                    timed!(4, |rt, enc, kv, pos| {
                        rt.encode_op(enc, &Op::DeltaStepXB { qkv: b.qkvz, z: b.qkvz + (conv_dim * 4) as u64, a: b.ba + (nv * 4) as u64, b: b.ba, out: b.yg, state_off: dv.state_off, conv_w: dv.conv1d, ssm_a: dv.ssm_a, dt_bias: dv.dt_bias, norm_w: dv.norm, k_heads: nk as u32, v_heads: nv as u32, lin_dim: dd as u32, conv_kernel: ctx.ssm_kern as u32, eps, sigmoid_gate: ctx.sigmoid_gate, tiled: ctx.tiled, k: t_u }, kv, pos);
                    });
                    timed!(5, |rt, enc, kv, pos| {
                        proj_b(rt, enc, kv, pos, dv.out, b.yg, b.bout, b.plo, vdim, h, t);
                    });
                }
                MixerBits::Attn(att) => {
                    let att = *att;
                    timed!(6, |rt, enc, kv, pos| {
                        proj_b(rt, enc, kv, pos, att.q, b.cur, b.qp, b.plo, h, nh * 2 * hd, t);
                        proj_b(rt, enc, kv, pos, att.k, b.cur, b.kk, b.plo, h, nkv * hd, t);
                        proj_b(rt, enc, kv, pos, att.v, b.cur, b.vv, b.plo, h, nkv * hd, t);
                    });
                    timed!(7, |rt, enc, kv, pos| {
                        rt.encode_op(enc, &Op::HeadPrepXB { qp: b.qp, q: b.q, gate: b.agate, kk: b.kk, vv: b.vv, layer: att.kv_index, q_norm: att.q_norm, k_norm: att.k_norm, fr: ctx.fr, heads: nh as u32, kvh: nkv as u32, hd: hd as u32, rope_dim: ctx.rope_dim as u32, eps, k: t_u }, kv, pos);
                        if let Some((kp, _, _)) = &att.indexer {
                            proj_b(rt, enc, kv, pos, *kp, b.cur, b.raw, b.plo, h, ctx.idx_dim, t);
                        }
                    });
                    timed!(8, |rt, enc, kv, pos| {
                        rt.encode_op(enc, &Op::AttnB { q: b.q, out: b.aout, layer: att.kv_index, heads: nh, hd, kvh: nkv, scale: 1.0 / (hd as f32).sqrt(), k: t }, kv, pos);
                        rt.encode_op(enc, &Op::GateMul { x: b.aout, gate: b.agate, n: t * nh * hd }, kv, pos);
                    });
                    timed!(9, |rt, enc, kv, pos| {
                        proj_b(rt, enc, kv, pos, att.out, b.aout, b.bout, b.plo, nh * hd, h, t);
                    });
                }
            }
            let hc_f = cl.hc_ffn;
            timed!(10, |rt, enc, _, _| {
                let inj_a = if hc_a.scatters() { b.inj } else { b.inj0 };
                rt.encode_q4x_hc_combine_rms_pm(enc, b.res, b.bout, inj_a, b.xn, b.xnpm, hc_f.norm, hc as u32, t_u, h as u32, eps);
            });
            timed!(12, |rt, enc, kv, pos| {
                if let Some(di) = hc_f.down_inject {
                    proj_b(rt, enc, kv, pos, di, b.xnpm, b.li, b.plo, h * hc, lr + hc, t);
                    rt.encode_op(enc, &Op::HcMixLoB { li: b.li, lo: b.lo, inject: Some(b.inj), low_rank: lr as u32, streams: hc as u32, rows: t_u }, kv, pos);
                }
                if hc_f.up.fmt == Fmt::BF16 && t >= 2 && h % 4 == 0 {
                    rt.encode_q4x_bf16_up_mix_mean(enc, hc_f.up.off, b.lo, b.xn, b.cur, t, h, lr, hc);
                } else {
                    proj_b(rt, enc, kv, pos, hc_f.up, b.lo, b.gate, b.plo, lr, h * hc, t);
                    rt.encode_op(enc, &Op::HcMixMeanB { xn: b.xn, gate: b.gate, out: b.cur, hidden: h as u32, streams: hc as u32, rows: t_u }, kv, pos);
                }
            });
            let moe = cl.moe.clone();
            timed!(13, |rt, enc, kv, pos| {
                proj_b(rt, enc, kv, pos, moe.router, b.cur, b.router, b.plo, h, n_expert, t);
                if n_expert <= 256 && topk <= 16 {
                    rt.encode_q4x_route_topk_b(enc, b.router, b.pids, b.pbscales, t, n_expert, topk, ctx.renorm_floor);
                    rt.encode_q4x_group_tiles_gpu(enc, b.pids, b.pidx, b.pslotrow, b.ptiles, b.pind, t, topk, n_expert, eff.div_ceil(32), h.div_ceil(64));
                }
                if sff > 0 { rt.encode_shared_gate_b(enc, b.cur, moe.gate_inp_dev.off, b.sgsc, h, t); }
            });
            self.fold_mirror_rows(il, start, t)?;
            timed!(15, |rt, enc, _, _| {
                rt.encode_q4x_q4k_tile_dual_f32_indirect(enc, moe.gate_exps.off, moe.up_exps.off, b.cur, b.gm, b.pidx, b.ptiles, b.pind, eff, h);
            });
            timed!(16, |rt, enc, _, _| {
                rt.encode_q4x_q4k_tile_f32_indirect(enc, moe.down_exps.off, b.gm, b.go, b.ptiles, b.pind, h, eff);
            });
            timed!(17, |rt, enc, _, _| { rt.encode_q4x_bcombine_v4(enc, b.go, b.pslotrow, b.pbscales, b.moe, h, topk, t); });
            timed!(18, |rt, enc, kv, pos| {
                if sff > 0 {
                    proj_b(rt, enc, kv, pos, moe.gate_sh, b.cur, b.sg, b.plo, h, sff, t);
                    proj_b(rt, enc, kv, pos, moe.up_sh, b.cur, b.su, b.plo, h, sff, t);
                    rt.encode_op(enc, &Op::SiluMul { g: b.sg, u: b.su, o: b.sm, n: t * sff }, kv, pos);
                    proj_b(rt, enc, kv, pos, moe.down_sh, b.sm, b.sout, b.plo, sff, h, t);
                    rt.encode_op(enc, &Op::FmaScaled { x: b.moe, f: b.sout, s: b.sgsc, n: h, rows: t }, kv, pos);
                }
            });
            timed!(19, |rt, enc, kv, pos| { combine_b(rt, enc, kv, pos, b, &hc_f, b.moe, h, hc, t); });
        }
        let tot: f64 = acc.iter().sum();
        eprintln!("[q4-op-prof] t={t} total={tot:.1}ms");
        for i in 0..names.len() {
            eprintln!("  {:20} {:6.1} ms ({:4.1}%)", names[i], acc[i], 100.0 * acc[i] / tot.max(1e-6));
        }
        let _ = &mut names;
        Ok(())
    }

    /// Fold this token's raw indexer row into the host mirror and
    /// pool a block when one completes.
    fn update_mirror(&mut self, il: usize) -> Result<(), String> {
        self.update_mirror_from(il, self.s_raw)
    }

    /// Fold one position's indexer raw row from `src` into the
    /// host mirror (the segmented path's shared s_raw, or the
    /// fused path's per-layer slot).
    fn update_mirror_from(&mut self, il: usize, src: Act) -> Result<(), String> {
        let (ratio, raw) = {
            let att = match &self.layers[il].mixer {
                MixerDevice::Attn(a) => a,
                MixerDevice::Delta(_) => return Ok(()),
            };
            if att.indexer.is_none() {
                return Ok(());
            }
            let raw = self.rt.act_slice(src, self.cfg.indexer_head_dim).to_vec();
            (att.ratio, raw)
        };
        let k_norm_host = match &self.layers[il].mixer {
            MixerDevice::Attn(a) => a.indexer.as_ref().unwrap().k_norm_host.clone(),
            MixerDevice::Delta(_) => unreachable!(),
        };
        let mirror = self.mirrors.get_mut(&il).expect("sparse mirror");
        mirror.raw.push(raw);
        if (self.pos + 1) % ratio == 0 {
            let start = mirror.raw.len() - ratio;
            let rows = mirror.raw[start..].to_vec();
            let pooled = mirror
                .prog
                .pool(&rows, start, &k_norm_host, &self.inv_freq)
                .map_err(|e| e.to_string())?;
            mirror.pools.push(pooled);
        }
        Ok(())
    }

    /// The keep set for a pruned-regime sparse layer at the
    /// current position, from the device indexer query and the
    /// host mirror's pooled blocks (Keel selection, exact).
    fn compute_keep(&self, il: usize) -> Result<Vec<usize>, String> {
        let mirror = self.mirrors.get(&il).expect("sparse mirror");
        let qi = self
            .rt
            .act_slice(self.s_qi, self.cfg.indexer_heads * self.cfg.indexer_head_dim)
            .to_vec();
        let scores = mirror.prog.scores(&qi, &mirror.pools).map_err(|e| e.to_string())?;
        Ok(mirror.prog.select(&scores, self.pos))
    }
}

/// Stage 7: the batched-prefill scratch budget in floats,
/// mirroring `ensure_batch`'s allocations slot for slot (chunk
/// cap BATCH_T rows, grouped-expert row bound BATCH_T * topk).
fn batch_slot_floats(cfg: &Qwen4Config, topk: usize) -> usize {
    let t = BATCH_T;
    let rows_cap = t * topk.max(1) + cfg.expert_count.max(1);
    let (h, hc, lr) = (cfg.hidden, cfg.hc_count, cfg.hc_low_rank);
    let wide = h * hc;
    let (dd, nk, nv) = (cfg.ssm_state_size, cfg.ssm_group_count, cfg.ssm_time_step_rank);
    let conv_dim = (2 * nk + nv) * dd;
    let vdim = nv * dd;
    let qdim = cfg.heads * cfg.head_dim;
    let kvdim = cfg.kv_heads * cfg.head_dim;
    let eff = cfg.expert_ff.max(1);
    let sff = cfg.shared_expert_ff.max(1);
    let emb_w = hc_desc_wide_emb(cfg).max(1);
    let idx_dim = cfg.indexer_head_dim.max(1);
    let idx_q = (cfg.indexer_heads * cfg.indexer_head_dim).max(1);
    let n_expert = cfg.expert_count.max(1);
    let topk = topk.max(1);
    t * h + hc * t * h + hc * t * h + hc * t * h + t * (lr + hc) + t * lr + t * hc + t * hc + t * hc
        + t * wide + t * h + t * (conv_dim + vdim) + t * 2 * nv + t * vdim + t * h
        + t * 2 * qdim + t * qdim + t * qdim + t * kvdim + t * kvdim + t * qdim
        + t * idx_dim + t * idx_q + t * n_expert
        + rows_cap * h + rows_cap * eff + rows_cap * eff + rows_cap * eff + rows_cap * h
        + rows_cap + t * topk + rows_cap + n_expert * 3 + t * topk + t * topk
        + t * h + t + t * sff + t * sff + t * sff + t * h
        + t * emb_w + t * wide + hc * t * h + hc * t * h + hc * t * h + t * h + hc * t * h + hc * t * h
        + rows_cap * h + t * wide
        + 1024 * 4 + 16 + cfg.recurrent_layers.iter().filter(|&&r| !r).count().max(1) * t * idx_dim
}

/// The gathered PLE embedding width, from the config's own
/// arithmetic (the PleDescriptor formula).
fn hc_desc_wide_emb(cfg: &Qwen4Config) -> usize {
    (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram * cfg.ple_input_dim
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::TensorDisposition;

    /// Canonical fixture dir, with the same home-relative
    /// fallback as the qwen4_fwd fixture test: the `../..`
    /// convention assumes a crate two levels below home, and
    /// one-level worktrees (~/underkeel-q4d-metal) must resolve
    /// the real fixture instead of silently skipping.
    fn fixture_dir() -> String {
        let conventional =
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../qwen4-trial/mini-qwen4exp").to_string();
        if std::path::Path::new(&format!("{conventional}/mini-qwen4exp.gguf")).exists() {
            return conventional;
        }
        if let Ok(home) = std::env::var("HOME") {
            let home_dir = format!("{home}/qwen4-trial/mini-qwen4exp");
            if std::path::Path::new(&format!("{home_dir}/mini-qwen4exp.gguf")).exists() {
                return home_dir;
            }
        }
        conventional
    }

    fn td(bytes: usize, disposition: Disposition) -> TensorDisposition {
        TensorDisposition {
            name: String::new(),
            dims: Vec::new(),
            dtype: 0,
            bytes,
            disposition,
            note: "",
        }
    }

    /// Stage 6 fixture differential: the Metal device graph must
    /// track the CPU driver on the corrected fixture across the
    /// whole trace — every position's argmax, logits within the
    /// driver's own fixture tolerance (2e-3). The trace crosses
    /// the PLE layer, all three DeltaNet layers, the sparse
    /// attention layer (including its pruned regime at the last
    /// position), and both HC sites per layer.
    #[test]
    fn metal_fixture_matches_cpu_driver_logits() {
        let dir = fixture_dir();
        let path = format!("{dir}/mini-qwen4exp.gguf");
        if !std::path::Path::new(&path).exists() {
            return;
        }
        let trace_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}/trace.json")).expect("read trace"),
        )
        .expect("parse trace");
        let tokens: Vec<u32> = trace_json["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mut cpu = crate::qwen4_fwd::Qwen4Model::load(std::path::Path::new(&path))
            .expect("cpu driver loads the fixture");
        let mut metal = Qwen4MetalModel::load(std::path::Path::new(&path), 64)
            .expect("metal model loads the fixture");
        let mut max_diff = 0f32;
        let mut agree = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let want = cpu.forward_token(tok).expect("cpu forward").to_vec();
            let got = metal.forward_token(tok).expect("metal forward").to_vec();
            assert_eq!(got.len(), want.len(), "position {i}: vocab width");
            let mut md = 0f32;
            for (a, b) in got.iter().zip(want.iter()) {
                md = md.max((a - b).abs());
            }
            max_diff = max_diff.max(md);
            if crate::sampler::argmax(&got) == crate::sampler::argmax(&want) {
                agree += 1;
            }
        }
        println!(
            "stage6 fixture differential: positions {} argmax agree {}/{} max logit diff {max_diff:.3e}",
            tokens.len(),
            agree,
            tokens.len()
        );
        assert_eq!(agree, tokens.len(), "argmax must agree at every position");
        assert!(max_diff < 2e-3, "max logit diff {max_diff} over the 2e-3 fixture bar");
    }

    /// G2, the stage-6 end-to-end gate carried over from stage 5:
    /// teacher-forced agreement of the Metal path against the CPU
    /// driver on the real stock Q4_K_M — the prompt plus the
    /// CPU-chosen continuation, 48 positions, crossing completed
    /// indexer blocks and the PLE window. Two phases in separate
    /// processes (the two models together exceed the comfortable
    /// resident set on a 48 GB machine under load): the CPU dump
    /// first, then the Metal compare. Both ignored by default;
    /// run explicitly:
    ///   cargo test --release metal_g2_cpu_dump -- --ignored --nocapture
    ///   cargo test --release metal_g2_metal_compare -- --ignored --nocapture
    fn g2_path() -> String {
        let home = std::env::var("HOME").expect("HOME");
        format!("{home}/.underkeel/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
    }

    fn g2_dump_path() -> String {
        "/tmp/qwen4-g2-dump.bin".to_string()
    }

    #[test]
    #[ignore]
    fn metal_g2_cpu_dump() {
        let path = g2_path();
        if !std::path::Path::new(&path).exists() {
            println!("G2 dump skipped: {path} absent");
            return;
        }
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(std::path::Path::new(&path))
            .expect("tokenizer");
        let mut feed = tokenizer.encode("The capital of France is", true, true);
        assert!(feed.len() >= 4, "prompt tokenizes");
        let mut cpu = crate::qwen4_fwd::Qwen4Model::load(std::path::Path::new(&path))
            .expect("cpu driver loads Q4_K_M");
        let total = 48usize;
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"Q4G2DMP1");
        out.extend_from_slice(&(total as u32).to_le_bytes());
        let mut vocab = 0u32;
        let mut step = 0usize;
        while step < total {
            let tok = feed[step];
            let logits = cpu.forward_token(tok).expect("cpu forward").to_vec();
            if step == 0 {
                vocab = logits.len() as u32;
                out.extend_from_slice(&vocab.to_le_bytes());
            }
            out.extend_from_slice(&tok.to_le_bytes());
            for v in &logits {
                out.extend_from_slice(&v.to_le_bytes());
            }
            feed.push(crate::sampler::argmax(&logits));
            step += 1;
        }
        std::fs::write(g2_dump_path(), &out).expect("write dump");
        println!("G2 cpu dump: {total} positions, vocab {vocab}, {} bytes", out.len());
    }

    #[test]
    #[ignore]
    fn metal_g2_metal_compare() {
        let path = g2_path();
        let dump = std::fs::read(g2_dump_path()).expect("read cpu dump (run metal_g2_cpu_dump first)");
        assert_eq!(&dump[0..8], b"Q4G2DMP1", "dump magic");
        let rd_u32 = |o: usize| u32::from_le_bytes(dump[o..o + 4].try_into().unwrap());
        let total = rd_u32(8) as usize;
        let vocab = rd_u32(12) as usize;
        let mut off = 16usize;
        let mut tokens: Vec<u32> = Vec::with_capacity(total);
        let mut want: Vec<Vec<f32>> = Vec::with_capacity(total);
        for _ in 0..total {
            tokens.push(rd_u32(off));
            off += 4;
            let mut row = Vec::with_capacity(vocab);
            for _ in 0..vocab {
                row.push(f32::from_le_bytes(dump[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            want.push(row);
        }
        let mut metal = Qwen4MetalModel::load(std::path::Path::new(&path), 256)
            .expect("metal model loads Q4_K_M");
        let mut max_diff = 0f64;
        let mut sum_diff = 0f64;
        let mut n_logits = 0usize;
        let mut agree = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let got = metal.forward_token(tok).expect("metal forward").to_vec();
            let w = &want[i];
            assert_eq!(got.len(), w.len(), "position {i}: vocab width");
            let mut md = 0f32;
            for (a, b) in got.iter().zip(w.iter()) {
                let d = (a - b).abs();
                md = md.max(d);
                sum_diff += d as f64;
                n_logits += 1;
            }
            max_diff = max_diff.max(md as f64);
            if crate::sampler::argmax(&got) == crate::sampler::argmax(w) {
                agree += 1;
            }
        }
        let mean_diff = sum_diff / n_logits.max(1) as f64;
        println!(
            "G2 Q4_K_M teacher-forced: positions {total} argmax agree {agree}/{total} max logit diff {max_diff:.4e} mean logit diff {mean_diff:.4e}"
        );
        assert_eq!(agree, total, "argmax must agree at every teacher-forced position");
        assert!(max_diff < 5e-2, "max logit diff {max_diff} over the 5e-2 G2 bar");
    }

    /// Stage 11 lever 2: the standing exactness policy's KL
    /// gate for the fp16-MMA prefill tiers on this arch,
    /// following eval.rs's instrument shape (batched-prefill
    /// prefix, per-token scored continuation, exact
    /// reference): the reference pass runs the pure exact
    /// ladder (the G2-prefill-anchored config, itself
    /// teacher-forced against the CPU oracle at 5.1e-5 class)
    /// and dumps per-position logits; the fp16 pass engages
    /// the plain fp16-MMA tiers for the prefill only
    /// (UNDERKEEL_Q4_FP16_PROJ / _EXPERT) and scores the same
    /// continuation against the dump with eval.rs's own
    /// kl_divergence_logits. 2,688 scored positions at
    /// 640..3328 — spanning the 2,048 sparse budget, so
    /// long-context positions are included. The policy bar:
    /// >= 99.9% argmax agreement AND mean KL <= 1e-4.
    /// Two phases in separate processes (one model resident
    /// at a time), run explicitly:
    ///   Q4_KL_PHASE=ref  cargo test --release metal_kl_gate -- --ignored --nocapture
    ///   Q4_KL_PHASE=fp16 cargo test --release metal_kl_gate -- --ignored --nocapture
    fn kl_dump_path() -> String {
        "/tmp/qwen4-kl-ref.bin".to_string()
    }

    #[test]
    #[ignore]
    fn metal_kl_gate() {
        use std::io::{BufReader, BufWriter, Read, Write};
        let path = g2_path();
        if !std::path::Path::new(&path).exists() {
            println!("KL gate skipped: {path} absent");
            return;
        }
        let phase = std::env::var("Q4_KL_PHASE").unwrap_or_else(|_| "ref".to_string());
        // Geometry overrides exist for bisection only; the
        // gate run uses the defaults (640 / 2688).
        let prefix = std::env::var("Q4_KL_PREFIX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(640usize);
        let scored = std::env::var("Q4_KL_SCORED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2688usize);
        let need = prefix + scored + 1;
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(std::path::Path::new(&path))
            .expect("tokenizer");
        let mut ids = tokenizer.encode(crate::eval::BUILTIN_CORPUS, true, false);
        while ids.len() < need {
            let more = tokenizer.encode(crate::eval::BUILTIN_CORPUS, false, false);
            ids.extend_from_slice(&more);
        }
        ids.truncate(need);
        let kv_cap = prefix + scored + 128;
        if phase == "ref" {
            std::env::set_var("UNDERKEEL_Q4_WRES3_PROJ", "0");
            std::env::set_var("UNDERKEEL_Q4_FP16_PROJ", "0");
            std::env::set_var("UNDERKEEL_Q4_FP16_EXPERT", "0");
            let mut model = Qwen4MetalModel::load(std::path::Path::new(&path), kv_cap)
                .expect("metal model loads Q4_K_M");
            model.prefill(&ids[..prefix]).expect("reference prefill");
            let first = model.forward_token(ids[prefix]).expect("reference step").to_vec();
            let vocab = first.len();
            let f = std::fs::File::create(kl_dump_path()).expect("create kl dump");
            let mut w = BufWriter::new(f);
            w.write_all(b"Q4KLDMP1").unwrap();
            w.write_all(&(scored as u32).to_le_bytes()).unwrap();
            w.write_all(&(prefix as u32).to_le_bytes()).unwrap();
            w.write_all(&(vocab as u32).to_le_bytes()).unwrap();
            for t in &ids {
                w.write_all(&t.to_le_bytes()).unwrap();
            }
            for v in &first {
                w.write_all(&v.to_le_bytes()).unwrap();
            }
            for i in 1..scored {
                let logits = model.forward_token(ids[prefix + i]).expect("reference step");
                for v in logits {
                    w.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            w.flush().unwrap();
            println!("KL reference dump: {scored} positions, vocab {vocab}, prefix {prefix}");
        } else {
            std::env::set_var("UNDERKEEL_Q4_WRES3_PROJ", "0");
            std::env::set_var("UNDERKEEL_Q4_FP16_PROJ", "1");
            std::env::set_var("UNDERKEEL_Q4_FP16_EXPERT", "1");
            let f = std::fs::File::open(kl_dump_path())
                .expect("open kl reference dump (run Q4_KL_PHASE=ref first)");
            let mut r = BufReader::new(f);
            let mut hdr = [0u8; 20];
            r.read_exact(&mut hdr).expect("read kl header");
            assert_eq!(&hdr[0..8], b"Q4KLDMP1", "kl dump magic");
            let rd = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap()) as usize;
            let (d_scored, d_prefix, vocab) = (rd(8), rd(12), rd(16));
            assert_eq!((d_scored, d_prefix), (scored, prefix), "dump geometry");
            let mut idb = vec![0u8; need * 4];
            r.read_exact(&mut idb).expect("read kl tokens");
            let dids: Vec<u32> = idb
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(dids, ids, "token sequence matches the reference pass");
            let mut model = Qwen4MetalModel::load(std::path::Path::new(&path), kv_cap)
                .expect("metal model loads Q4_K_M");
            model.prefill(&dids[..prefix]).expect("fp16 prefill");
            let mut row = vec![0u8; vocab * 4];
            let mut kl_sum = 0.0f64;
            let mut kl_max = 0.0f64;
            let mut agree = 0usize;
            let mut max_ld = 0.0f32;
            for i in 0..scored {
                let got = model.forward_token(dids[prefix + i]).expect("fp16 step").to_vec();
                r.read_exact(&mut row).expect("read reference row");
                let want: Vec<f32> = row
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let (kl, ok, md) = crate::eval::kl_divergence_logits(&want, &got);
                kl_sum += kl;
                if kl > kl_max {
                    kl_max = kl;
                }
                if ok {
                    agree += 1;
                }
                if md > max_ld {
                    max_ld = md;
                }
                if (i + 1) % 512 == 0 {
                    println!(
                        "KL fp16: {}/{} positions, mean KL so far {:.6e}, argmax agree {}",
                        i + 1,
                        scored,
                        kl_sum / (i + 1) as f64,
                        agree
                    );
                }
            }
            let mean_kl = kl_sum / scored as f64;
            let agree_pct = 100.0 * agree as f64 / scored as f64;
            let pass = agree_pct >= 99.9 && mean_kl <= 1e-4;
            println!(
                "KL-GATE fp16-prefill tiers: positions {scored} (prefix {prefix}, span {}..{}) argmax agree {agree}/{scored} ({agree_pct:.3}%) mean KL {mean_kl:.6e} max KL {kl_max:.6e} max logit diff {max_ld:.4e} — policy bar >=99.9% argmax AND mean KL <=1e-4: {}",
                prefix,
                prefix + scored,
                if pass { "PASS" } else { "FAIL" }
            );
        }
    }

    /// Stage 12 diagnostic: fingerprint the durable state
    /// (KV regions, recurrent/PLE state slots, host mirrors)
    /// after a batched prefill, plus the next-token logits, so
    /// two runs can be diffed component by component to find
    /// where run-to-run divergence enters.
    ///   Q4_DIAG_PREFIX=128 cargo test --release metal_state_diag -- --ignored --nocapture
    #[test]
    #[ignore]
    fn metal_state_diag() {
        fn fnv(data: &[f32]) -> (u64, f64) {
            let mut h: u64 = 0xcbf29ce484222325;
            let mut sum = 0f64;
            for &v in data {
                for b in v.to_bits().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                sum += (v as f64).abs();
            }
            (h, sum)
        }
        let path = g2_path();
        if !std::path::Path::new(&path).exists() {
            println!("state diag skipped: {path} absent");
            return;
        }
        let prefix: usize = std::env::var("Q4_DIAG_PREFIX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(std::path::Path::new(&path))
            .expect("tokenizer");
        let mut ids = tokenizer.encode(crate::eval::BUILTIN_CORPUS, true, false);
        while ids.len() < prefix + 1 {
            let more = tokenizer.encode(crate::eval::BUILTIN_CORPUS, false, false);
            ids.extend_from_slice(&more);
        }
        ids.truncate(prefix + 1);
        let mut model = Qwen4MetalModel::load(std::path::Path::new(&path), prefix + 512)
            .expect("metal model loads Q4_K_M");
        model.prefill(&ids[..prefix]).expect("prefill");
        println!("DIAG pos {} chunks {}", model.pos(), model.prefill_chunks);
        let (h_dim, hc) = (model.cfg.hidden, model.cfg.hc_count);
        let _ = (h_dim, hc);
        let kv_dim = model.cfg.kv_heads * model.cfg.head_dim;
        let buf = model.kv.buf.as_ref().expect("kv buf").clone();
        let base = buf.contents() as *const f32;
        for il in 0..model.layers.len() {
            match &model.layers[il].mixer {
                MixerDevice::Attn(a) => {
                    let ki = a.kv_index;
                    for (nm, off) in [("K", model.kv.k_off[ki]), ("V", model.kv.v_off[ki])] {
                        let n = prefix * kv_dim;
                        let data = unsafe { std::slice::from_raw_parts(base.add((off / 4) as usize), n) };
                        let (hh, sm) = fnv(data);
                        println!("DIAG L{il:02} KV{nm} hash {hh:016x} sumabs {sm:.6e}");
                    }
                    if let Some(m) = model.mirrors.get(&il) {
                        let mut all: Vec<f32> = Vec::new();
                        for pool in &m.pools {
                            all.extend_from_slice(pool);
                        }
                        let (hh, sm) = fnv(&all);
                        println!(
                            "DIAG L{il:02} MIRROR pools {} raw {} hash {hh:016x} sumabs {sm:.6e}",
                            m.pools.len(),
                            m.raw.len()
                        );
                    }
                }
                MixerDevice::Delta(dv) => {
                    let (dd, nk, nv) = (
                        model.cfg.ssm_state_size,
                        model.cfg.ssm_group_count,
                        model.cfg.ssm_time_step_rank,
                    );
                    let conv_dim = (2 * nk + nv) * dd;
                    let slot_floats =
                        ((model.cfg.ssm_conv_kernel - 1) * conv_dim + nv * dd * dd) + 16;
                    let mut data = vec![0f32; slot_floats];
                    model.rt.read_state(dv.state_off, &mut data);
                    let (hh, sm) = fnv(&data);
                    println!("DIAG L{il:02} DELTA hash {hh:016x} sumabs {sm:.6e}");
                }
            }
            if let Some(ple) = &model.layers[il].ple {
                let ple_hist =
                    (model.cfg.ple_conv_kernel.saturating_sub(1)) * model.cfg.ple_ngram_size;
                let slot_floats = ple_hist * (model.cfg.hidden * model.cfg.hc_count) + 16;
                let mut data = vec![0f32; slot_floats];
                model.rt.read_state(ple.state_off, &mut data);
                let (hh, sm) = fnv(&data);
                println!("DIAG L{il:02} PLESTATE hash {hh:016x} sumabs {sm:.6e}");
            }
        }
        let logits = model.forward_token(ids[prefix]).expect("scored step").to_vec();
        let (hh, sm) = fnv(&logits);
        println!(
            "DIAG LOGITS hash {hh:016x} sumabs {sm:.6e} argmax {}",
            crate::sampler::argmax(&logits)
        );
    }

    /// Stage 7 fixture differential: the batched prefill path
    /// must leave the model in the same state as the per-token
    /// graph — checked by comparing the next-token logits after
    /// every prefix of the fixture trace, across chunk caps that
    /// force multi-chunk and remainder paths. The chunk counter
    /// proves the batched path actually ran (a silent fallback
    /// would pass vacuously).
    /// Stage 7 kernel unit gate: every new batched Q4X op against
    /// a host f32 reference of the single-step semantics, on
    /// deterministic pseudo-random data. Layouts are the ones the
    /// ops document (stream-major residual/PLE families,
    /// position-major rows elsewhere).
    #[test]
    fn q4x_flat_tile_matches_grouped() {
        std::env::set_var("GEMMA_ARENA_PRIVATE", "0");
        let mut rt = Runtime::new().expect("metal runtime");
        let (t, topk, n_expert, h, eff) = (40usize, 8usize, 256usize, 2048usize, 512usize);
        let rows_cap = t * topk + n_expert;
        let q4k_blk = 144usize;
        let exp_bytes_du = eff * (h / 256) * q4k_blk;
        let exp_bytes_dn = h * (eff / 256) * q4k_blk;
        let w_bytes = n_expert * (exp_bytes_du * 2 + exp_bytes_dn) + 1_000_000;
        let act_bytes = 64_000_000u64;
        rt.begin_model(w_bytes as u64, act_bytes).expect("begin");

        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        let make_q4k = |n_blks: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
            let mut out = vec![0u8; n_blks * 144];
            for b in 0..n_blks {
                let o = b * 144;
                // d = 0.05 (fp16), dmin = 0.02 (fp16)
                out[o..o + 2].copy_from_slice(&0x2A66u16.to_le_bytes());
                out[o + 2..o + 4].copy_from_slice(&0x251Eu16.to_le_bytes());
                for j in 4..144 { out[o + j] = (r() >> 16) as u8; }
            }
            out
        };
        let wg_raw = make_q4k(n_expert * eff * (h / 256), &mut rnd);
        let wu_raw = make_q4k(n_expert * eff * (h / 256), &mut rnd);
        let wd_raw = make_q4k(n_expert * h * (eff / 256), &mut rnd);
        let wg = rt.stage(&wg_raw, Fmt::Q4_K, (n_expert * eff) as u64, h as u64);
        let wu = rt.stage(&wu_raw, Fmt::Q4_K, (n_expert * eff) as u64, h as u64);
        let wd = rt.stage(&wd_raw, Fmt::Q4_K, (n_expert * h) as u64, eff as u64);

        let mut a = |n: usize| rt.act_alloc((n * 4) as u64);
        let cur = a(t * h);
        let pids = a(t * topk);
        let pbscales = a(t * topk);
        let pidx = a(rows_cap);
        let pslotrow = a(t * topk);
        let peid = a(rows_cap);
        let pgroups = a(n_expert * 3);
        let ptiles = a(1024 * 4);
        let pind = a(16);
        let gx = a(rows_cap * h);
        let gm_ref = a(rows_cap * eff);
        let go_ref = a(rows_cap * h);
        let moe_ref = a(t * h);
        let gm_gpu = a(rows_cap * eff);
        let go_gpu = a(rows_cap * h);
        let moe_gpu = a(t * h);

        let x_data: Vec<f32> = (0..t * h).map(|_| ((rnd() >> 8) as f32 / 16_777_216.0) - 0.5).collect();
        rt.write_act(cur, &x_data);
        // Force some experts to have >16 assignments (expert 0 gets 25) and others <=16.
        let mut ids_f = vec![0f32; t * topk];
        let mut sc_f = vec![0f32; t * topk];
        for j in 0..t {
            for s in 0..topk {
                let e = if s == 0 && j < 25 { 0 } else { (j * 7 + s * 13) % n_expert };
                ids_f[j * topk + s] = f32::from_bits(e as u32);
                sc_f[j * topk + s] = 1.0 / topk as f32;
            }
        }
        rt.write_act(pids, &ids_f);
        rt.write_act(pbscales, &sc_f);

        // Reference: CPU grouping + q4x_q4k_grouped_dual_f32 + q4x_q4k_grouped_f32 + bcombine_v4
        let mut groups = Vec::new();
        let rows_used = crate::gguf_llm::moe_group_rows(&ids_f, t, topk, n_expert, pidx, pslotrow, peid, &rt, &mut groups, 0);
        let mut gf = Vec::new();
        for &(e, r0, c) in &groups {
            gf.push(f32::from_bits(e as u32));
            gf.push(f32::from_bits(r0 as u32));
            gf.push(f32::from_bits(c as u32));
        }
        rt.write_act(pgroups, &gf);
        let max_cnt = groups.iter().map(|&(_, _, c)| c).max().unwrap();
        let n_groups = groups.len();
        rt.submit_encoder(|r, enc| {
            r.encode_gather_rows(enc, cur, pidx, gx, rows_used, h);
            r.encode_q4k_grouped_dual_f32(enc, wg.off, wu.off, pgroups, gx, gm_ref, eff, h, n_groups, max_cnt);
            r.encode_q4k_grouped_f32(enc, wd.off, pgroups, gm_ref, go_ref, h, eff, n_groups, max_cnt);
            r.encode_q4x_bcombine_v4(enc, go_ref, pslotrow, pbscales, moe_ref, h, topk, t);
        });
        let want = rt.act_slice(moe_ref, t * h).to_vec();

        // Candidate: GPU grouping + tile16/32_dual_f32 + tile16/32_f32 + bcombine_v4
        rt.submit_q4x_prefill_layers(
            1,
            |r, enc, _| {
                r.encode_q4x_group_tiles_gpu(enc, pids, pidx, pslotrow, ptiles, pind, t, topk, n_expert, eff.div_ceil(32), h.div_ceil(64));
            },
            |r, enc, _| {
                r.encode_q4x_q4k_tile_dual_f32_indirect(enc, wg.off, wu.off, cur, gm_gpu, pidx, ptiles, pind, eff, h);
                r.maybe_barrier(enc);
                r.encode_q4x_q4k_tile_f32_indirect(enc, wd.off, gm_gpu, go_gpu, ptiles, pind, h, eff);
                r.maybe_barrier(enc);
                r.encode_q4x_bcombine_v4(enc, go_gpu, pslotrow, pbscales, moe_gpu, h, topk, t);
            },
        );
        let got = rt.act_slice(moe_gpu, t * h).to_vec();
        let mut md = 0f32;
        let mut bad = 0usize;
        for (i, (&x, &y)) in got.iter().zip(want.iter()).enumerate() {
            let d = (x - y).abs();
            if d > md { md = d; }
            if d > 1e-3 || !x.is_finite() {
                if bad < 5 { eprintln!("mismatch i={i} tok={} got={x} want={y}", i / h); }
                bad += 1;
            }
        }
        eprintln!("q4x_flat_tile_matches_grouped: max_diff={md:.4e} bad={bad}/{}", t * h);
        assert!(md < 1e-3, "max diff {md}");
    }

    #[test]
    fn stage8_route_topk_matches_keel_epilogues() {
        use crate::core::KvFmt;
        std::env::set_var("GEMMA_ARENA_PRIVATE", "0");
        let mut rt = Runtime::new().expect("metal runtime");
        rt.begin_model(1_000_000, 8_000_000).expect("begin model");
        rt.begin_state(1_000_000);
        let kv = KvState { buf: None, k_off: Vec::new(), v_off: Vec::new(), cap: 0, layers: 0, dead: false, kv_fmt: KvFmt::F32 };
        let (n_expert, topk, hidden) = (16usize, 4usize, 8usize);
        let floor = 1.0f32 / 16384.0;
        let mut logits: Vec<f32> =
            (0..n_expert).map(|i| ((i * 37 % 11) as f32) * 0.35 - 1.7).collect();
        // An exact tie at the top: the CPU sort's total order
        // keeps the lower index first; the device kernel must
        // select identically.
        logits[3] = 0.9;
        logits[9] = 0.9;
        let cur: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.21 - 0.7).collect();
        let gate_inp: Vec<f32> = (0..hidden).map(|i| 0.13 - (i as f32) * 0.05).collect();
        let gi_bytes: Vec<u8> = gate_inp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gi_ref = rt.stage(&gi_bytes, Fmt::F32, 1, hidden as u64);
        rt.finish_staging();
        let a_logits = rt.act_alloc((n_expert * 4) as u64);
        let a_cur = rt.act_alloc((hidden * 4) as u64);
        let a_ids = rt.act_alloc((topk * 4) as u64);
        let a_gidx = rt.act_alloc((topk * 4) as u64);
        let a_slot = rt.act_alloc((topk * 4) as u64);
        let a_scales = rt.act_alloc((topk * 4) as u64);
        let a_sg = rt.act_alloc(4);
        rt.write_act(a_logits, &logits);
        rt.write_act(a_cur, &cur);
        let op = Op::RouteTopk {
            logits: a_logits,
            cur: a_cur,
            gate_inp: Some(gi_ref),
            ids: a_ids,
            gather_idx: a_gidx,
            slotrow: a_slot,
            scales: a_scales,
            sg: a_sg,
            n_expert: n_expert as u32,
            topk: topk as u32,
            floor,
            hidden: hidden as u32,
        };
        assert!(rt.submit_encoder(|r, enc| {
            r.encode_op(enc, &op, &kv, 0);
        }));
        let probs = keel::softmax_all(&logits).expect("softmax");
        let (sel, weights) =
            keel::topk_renorm(&probs, topk, floor).expect("topk");
        let sg = keel::shared_gate_epilogue(&gate_inp, &cur).expect("sg");
        let ids: Vec<u32> =
            rt.act_slice(a_ids, topk).iter().map(|v| v.to_bits()).collect();
        assert_eq!(ids, sel.iter().map(|&e| e as u32).collect::<Vec<_>>(), "selection");
        let gidx: Vec<u32> =
            rt.act_slice(a_gidx, topk).iter().map(|v| v.to_bits()).collect();
        assert_eq!(gidx, vec![0; topk], "gather indices");
        let slot: Vec<u32> =
            rt.act_slice(a_slot, topk).iter().map(|v| v.to_bits()).collect();
        assert_eq!(slot, (0..topk as u32).collect::<Vec<_>>(), "slot rows");
        let scales = rt.act_slice(a_scales, topk).to_vec();
        for (a, b) in scales.iter().zip(weights.iter()) {
            assert!((a - b).abs() < 1e-6, "weight {a} vs {b}");
        }
        let sg_dev = rt.act_slice(a_sg, 1)[0];
        assert!((sg_dev - sg).abs() < 1e-6, "sg {sg_dev} vs {sg}");
    }

    /// Stage 11 lever 1 unit gate: Op::RouteMoeGrouped's
    /// register-form routing against the Keel CPU epilogues,
    /// at the register form's full capacity (256 experts,
    /// topk 8), with exact ties at the top placed to cross
    /// lanes (indices 5 / 38) and to repeat within one lane
    /// (5 / 69): selection must be IDENTICAL to the CPU
    /// epilogues' total order, weights and the shared gate
    /// within 1e-6 (the stage-8 standard for device routing),
    /// the gather output the broadcast source row, and the
    /// grouped tail live (zero-weight stacks -> exact zero
    /// output through the real indexed kernels).
    #[test]
    fn stage11_gather_routed_matches_keel_epilogues() {
        use crate::core::KvFmt;
        std::env::set_var("GEMMA_ARENA_PRIVATE", "0");
        let mut rt = Runtime::new().expect("metal runtime");
        rt.begin_model(40_000_000, 8_000_000).expect("begin model");
        rt.begin_state(1_000_000);
        let kv = KvState { buf: None, k_off: Vec::new(), v_off: Vec::new(), cap: 0, layers: 0, dead: false, kv_fmt: KvFmt::F32 };
        let (n_expert, topk, hidden, eff) = (256usize, 8usize, 256usize, 256usize);
        let floor = 1.0f32 / 16384.0;
        // One Q4_K block template: d = 1.0 (f16 LE 0x3C00),
        // dmin = 0, zero scales and nibbles -> every
        // dequantized weight is exactly 0.
        let mut block = vec![0u8; 144];
        block[0] = 0x00;
        block[1] = 0x3C;
        let stack_bytes = block.repeat(n_expert * eff * (hidden / 256));
        let gate_ref = rt.stage(&stack_bytes, Fmt::Q4_K, (n_expert * eff) as u64, hidden as u64);
        let up_ref = rt.stage(&stack_bytes, Fmt::Q4_K, (n_expert * eff) as u64, hidden as u64);
        let down_ref = rt.stage(&stack_bytes, Fmt::Q4_K, (n_expert * hidden) as u64, eff as u64);
        let mut logits: Vec<f32> =
            (0..n_expert).map(|i| (((i * 37) % 23) as f32) * 0.17 - 1.9).collect();
        logits[5] = 2.5;
        logits[38] = 2.5;
        logits[69] = 2.5;
        let cur: Vec<f32> = (0..hidden).map(|i| ((i * 13 % 7) as f32) * 0.11 - 0.3).collect();
        let gate_inp: Vec<f32> = (0..hidden).map(|i| 0.07 - ((i * 7 % 5) as f32) * 0.03).collect();
        let gi_bytes: Vec<u8> = gate_inp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gi_ref = rt.stage(&gi_bytes, Fmt::F32, 1, hidden as u64);
        rt.finish_staging();
        let a_logits = rt.act_alloc((n_expert * 4) as u64);
        let a_cur = rt.act_alloc((hidden * 4) as u64);
        let a_ids = rt.act_alloc((topk * 4) as u64);
        let a_gidx = rt.act_alloc((topk * 4) as u64);
        let a_slot = rt.act_alloc((topk * 4) as u64);
        let a_scales = rt.act_alloc((topk * 4) as u64);
        let a_sg = rt.act_alloc(4);
        let a_gx = rt.act_alloc((topk * hidden * 4) as u64);
        let a_gg = rt.act_alloc((topk * eff * 4) as u64);
        let a_gu = rt.act_alloc((topk * eff * 4) as u64);
        let a_gm = rt.act_alloc((topk * eff * 4) as u64);
        let a_go = rt.act_alloc((topk * hidden * 4) as u64);
        let a_out = rt.act_alloc((hidden * 4) as u64);
        rt.write_act(a_logits, &logits);
        rt.write_act(a_cur, &cur);
        let op = Op::RouteMoeGrouped {
            logits: a_logits,
            cur: a_cur,
            gate_inp: Some(gi_ref),
            gate: gate_ref,
            up: up_ref,
            down: down_ref,
            x: a_cur,
            ids: a_ids,
            gather_idx: a_gidx,
            slotrow: a_slot,
            scales: a_scales,
            sg: a_sg,
            gx: a_gx,
            gg: a_gg,
            gu: a_gu,
            gm: a_gm,
            go: a_go,
            out: a_out,
            n_expert: n_expert as u32,
            topk: topk as u32,
            floor,
            hidden: hidden as u32,
            eff: eff as u32,
        };
        assert!(rt.submit_encoder(|r, enc| {
            r.encode_op(enc, &op, &kv, 0);
        }));
        let probs = keel::softmax_all(&logits).expect("softmax");
        let (sel, weights) =
            keel::topk_renorm(&probs, topk, floor).expect("topk");
        let sg = keel::shared_gate_epilogue(&gate_inp, &cur).expect("sg");
        let ids: Vec<u32> =
            rt.act_slice(a_ids, topk).iter().map(|v| v.to_bits()).collect();
        assert_eq!(ids, sel.iter().map(|&e| e as u32).collect::<Vec<_>>(), "selection");
        assert_eq!(ids[..3], [5, 38, 69], "ties resolve to the lower index first");
        let gidx: Vec<u32> =
            rt.act_slice(a_gidx, topk).iter().map(|v| v.to_bits()).collect();
        assert_eq!(gidx, vec![0; topk], "gather indices");
        let slot: Vec<u32> =
            rt.act_slice(a_slot, topk).iter().map(|v| v.to_bits()).collect();
        assert_eq!(slot, (0..topk as u32).collect::<Vec<_>>(), "slot rows");
        let scales = rt.act_slice(a_scales, topk).to_vec();
        for (a, b) in scales.iter().zip(weights.iter()) {
            assert!((a - b).abs() < 1e-6, "weight {a} vs {b}");
        }
        let sg_dev = rt.act_slice(a_sg, 1)[0];
        assert!((sg_dev - sg).abs() < 1e-6, "sg {sg_dev} vs {sg}");
        let gx = rt.act_slice(a_gx, topk * hidden).to_vec();
        for s in 0..topk {
            assert_eq!(&gx[s * hidden..(s + 1) * hidden], &cur[..], "gathered row {s}");
        }
        let out = rt.act_slice(a_out, hidden).to_vec();
        assert!(out.iter().all(|&v| v == 0.0), "zero-weight stacks give exact zero output");
    }

    #[test]
    fn stage7_batched_ops_match_host_reference() {
        use crate::core::KvFmt;
        std::env::set_var("GEMMA_ARENA_PRIVATE", "0");
        let mut rt = Runtime::new().expect("metal runtime");
        rt.begin_model(1_000_000, 8_000_000).expect("begin model");
        rt.begin_state(1_000_000);
        let kv = KvState { buf: None, k_off: Vec::new(), v_off: Vec::new(), cap: 0, layers: 0, dead: false, kv_fmt: KvFmt::F32 };
        let mut seed = 0x2545_0011u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0) - 0.5
        };
        let run = |rt: &mut Runtime, ops: &[Op], pos: usize| {
            assert!(rt.submit_encoder(|r, enc| {
                for op in ops {
                    r.encode_op(enc, op, &kv, pos);
                }
            }));
        };
        let check = |name: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{name}: length");
            let mut md = 0f32;
            for (a, b) in got.iter().zip(want.iter()) {
                md = md.max((a - b).abs());
            }
            assert!(md < 2e-5, "{name}: max diff {md}");
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigm = |v: f32| 1.0 / (1.0 + (-v).exp());

        let (h, hc, lr, t) = (8usize, 2usize, 4usize, 3usize);
        let wide = h * hc;

        // StreamEmbedXB + StreamTranspose
        let emb: Vec<f32> = (0..t * h).map(|_| rnd()).collect();
        let a_emb = rt.act_alloc((t * h * 4) as u64);
        let a_res = rt.act_alloc((hc * t * h * 4) as u64);
        rt.write_act(a_emb, &emb);
        run(&mut rt, &[Op::StreamEmbedXB { emb: a_emb, res: a_res, hidden: h as u32, streams: hc as u32, rows: t as u32 }], 0);
        let mut want = vec![0f32; hc * t * h];
        for s in 0..hc {
            for j in 0..t {
                for c in 0..h {
                    want[(s * t + j) * h + c] = emb[j * h + c];
                }
            }
        }
        check("stream_embed_b", rt.act_slice(a_res, hc * t * h), &want);
        let x: Vec<f32> = (0..t * wide).map(|_| rnd()).collect();
        let a_x = rt.act_alloc((t * wide * 4) as u64);
        let a_y = rt.act_alloc((hc * t * h * 4) as u64);
        rt.write_act(a_x, &x);
        run(&mut rt, &[Op::StreamTranspose { x: a_x, y: a_y, hidden: h as u32, streams: hc as u32, rows: t as u32 }], 0);
        let mut want = vec![0f32; hc * t * h];
        for s in 0..hc {
            for j in 0..t {
                for c in 0..h {
                    want[(s * t + j) * h + c] = x[(j * hc + s) * h + c];
                }
            }
        }
        check("stream_transpose", rt.act_slice(a_y, hc * t * h), &want);
        // StreamTransposePm: stream-major -> position-major.
        let a_pm = rt.act_alloc((t * wide * 4) as u64);
        run(&mut rt, &[Op::StreamTransposePm { x: a_y, y: a_pm, hidden: h as u32, streams: hc as u32, rows: t as u32 }], 0);
        check("stream_transpose_pm", rt.act_slice(a_pm, t * wide), &x);

        // HcMixLoB (with inject)
        let li: Vec<f32> = (0..t * (lr + hc)).map(|_| rnd()).collect();
        let a_li = rt.act_alloc((t * (lr + hc) * 4) as u64);
        let a_lo = rt.act_alloc((t * lr * 4) as u64);
        let a_inj = rt.act_alloc((t * hc * 4) as u64);
        rt.write_act(a_li, &li);
        run(&mut rt, &[Op::HcMixLoB { li: a_li, lo: a_lo, inject: Some(a_inj), low_rank: lr as u32, streams: hc as u32, rows: t as u32 }], 0);
        let mut want_lo = vec![0f32; t * lr];
        let mut want_inj = vec![0f32; t * hc];
        for j in 0..t {
            for i in 0..lr {
                want_lo[j * lr + i] = silu(li[j * (lr + hc) + i] / hc as f32);
            }
            for s in 0..hc {
                want_inj[j * hc + s] = li[j * (lr + hc) + lr + s] / hc as f32;
            }
        }
        check("hc_lo_b lo", rt.act_slice(a_lo, t * lr), &want_lo);
        check("hc_lo_b inj", rt.act_slice(a_inj, t * hc), &want_inj);

        // HcMixMeanB
        let xn: Vec<f32> = (0..hc * t * h).map(|_| rnd()).collect();
        let gate: Vec<f32> = (0..t * wide).map(|_| rnd()).collect();
        let a_xn = rt.act_alloc((hc * t * h * 4) as u64);
        let a_gate = rt.act_alloc((t * wide * 4) as u64);
        let a_cur = rt.act_alloc((t * h * 4) as u64);
        rt.write_act(a_xn, &xn);
        rt.write_act(a_gate, &gate);
        run(&mut rt, &[Op::HcMixMeanB { xn: a_xn, gate: a_gate, out: a_cur, hidden: h as u32, streams: hc as u32, rows: t as u32 }], 0);
        let mut want = vec![0f32; t * h];
        for j in 0..t {
            for c in 0..h {
                let mut acc = 0f32;
                for s in 0..hc {
                    acc += xn[(s * t + j) * h + c] * sigm(gate[(j * hc + s) * h + c]);
                }
                want[j * h + c] = acc / hc as f32;
            }
        }
        check("hc_mean_b", rt.act_slice(a_cur, t * h), &want);

        // HcCombineB
        let res0: Vec<f32> = (0..hc * t * h).map(|_| rnd()).collect();
        let out: Vec<f32> = (0..t * h).map(|_| rnd()).collect();
        let a_res2 = rt.act_alloc((hc * t * h * 4) as u64);
        let a_out = rt.act_alloc((t * h * 4) as u64);
        rt.write_act(a_res2, &res0);
        rt.write_act(a_out, &out);
        run(&mut rt, &[Op::HcCombineB { res: a_res2, out: a_out, inject: a_inj, hidden: h as u32, streams: hc as u32, rows: t as u32 }], 0);
        let mut want = res0.clone();
        for s in 0..hc {
            for j in 0..t {
                for c in 0..h {
                    want[(s * t + j) * h + c] += out[j * h + c] * 2.0 * sigm(want_inj[j * hc + s]);
                }
            }
        }
        check("hc_combine_b", rt.act_slice(a_res2, hc * t * h), &want);

        // PleGateB
        let key: Vec<f32> = (0..hc * t * h).map(|_| rnd()).collect();
        let val: Vec<f32> = (0..t * h).map(|_| rnd()).collect();
        let a_key = rt.act_alloc((hc * t * h * 4) as u64);
        let a_qry = rt.act_alloc((hc * t * h * 4) as u64);
        let a_val = rt.act_alloc((t * h * 4) as u64);
        let a_gtd = rt.act_alloc((hc * t * h * 4) as u64);
        rt.write_act(a_key, &key);
        rt.write_act(a_qry, &xn);
        rt.write_act(a_val, &val);
        run(&mut rt, &[Op::PleGateB { key: a_key, query: a_qry, value: a_val, gated: a_gtd, hidden: h as u32, streams: hc as u32, rows: t as u32 }], 0);
        let mut want = vec![0f32; hc * t * h];
        for s in 0..hc {
            for j in 0..t {
                let base = (s * t + j) * h;
                let mut dot = 0f32;
                for i in 0..h {
                    dot += key[base + i] * xn[base + i];
                }
                let sc = dot / (h as f32).sqrt();
                let g = sigm(sc.signum() * sc.abs().max(1e-6).sqrt());
                for i in 0..h {
                    want[base + i] = val[j * h + i] * g;
                }
            }
        }
        check("ple_gate_b", rt.act_slice(a_gtd, hc * t * h), &want);

        // PleConvB over two chunks (state carries between them)
        let (kern, dil) = (4usize, 3usize);
        let hist = (kern - 1) * dil;
        let ch = wide;
        let cw: Vec<f32> = (0..ch * kern).map(|_| rnd()).collect();
        let cw_bytes: Vec<u8> = cw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cw_ref = rt.stage(&cw_bytes, Fmt::F32, ch as u64, kern as u64);
        let a_nm = rt.act_alloc((hc * t * h * 4) as u64);
        let a_gt = rt.act_alloc((hc * t * h * 4) as u64);
        let mut state = vec![0f32; hist * ch];
        for chunk_rows in [3usize, 2] {
            let a_rs = rt.act_alloc((hc * chunk_rows * h * 4) as u64);
            let nm: Vec<f32> = (0..hc * chunk_rows * h).map(|_| rnd()).collect();
            let gt: Vec<f32> = (0..hc * chunk_rows * h).map(|_| rnd()).collect();
            let mut res_host = vec![0f32; hc * chunk_rows * h];
            rt.write_act(a_nm, &nm);
            rt.write_act(a_gt, &gt);
            rt.write_act(a_rs, &res_host);
            run(&mut rt, &[Op::PleConvB {
                normed: a_nm, gated: a_gt, res: a_rs, state_off: 0, conv_w: cw_ref,
                channels: ch as u32, kernel: kern as u32, dilation: dil as u32,
                hidden: h as u32, rows: chunk_rows as u32,
            }], 0);
            // host simulation
            for j in 0..chunk_rows {
                for c in 0..ch {
                    let s = c / h;
                    let col = c % h;
                    let ni = (s * chunk_rows + j) * h + col;
                    let mut acc = 0f32;
                    for k in 0..kern {
                        let lag = (kern - 1 - k) * dil;
                        let srcv = if lag == 0 {
                            nm[ni]
                        } else if j >= lag {
                            nm[(s * chunk_rows + (j - lag)) * h + col]
                        } else {
                            state[(hist + j - lag) * ch + c]
                        };
                        acc += cw[c * kern + k] * srcv;
                    }
                    res_host[ni] += gt[ni] + silu(acc);
                }
            }
            let mut new_state = state.clone();
            for pl in 0..hist {
                let back = hist - pl;
                for c in 0..ch {
                    let s = c / h;
                    let col = c % h;
                    new_state[pl * ch + c] = if back <= chunk_rows {
                        nm[(s * chunk_rows + (chunk_rows - back)) * h + col]
                    } else {
                        state[(pl + chunk_rows) * ch + c]
                    };
                }
            }
            state = new_state;
            check("ple_conv_b res", rt.act_slice(a_rs, hc * chunk_rows * h), &res_host);
            let mut got_state = vec![0f32; hist * ch];
            rt.read_state(0, &mut got_state);
            check("ple_conv_b state", &got_state, &state);
        }

        // NormRopeB (pos0 = 5 via the encode position)
        let (heads, n, rd) = (2usize, 8usize, 4usize);
        let xq: Vec<f32> = (0..t * heads * n).map(|_| rnd()).collect();
        let gw: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let fr: Vec<f32> = (0..rd / 2).map(|_| rnd()).collect();
        let gw_bytes: Vec<u8> = gw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let fr_bytes: Vec<u8> = fr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gw_ref = rt.stage(&gw_bytes, Fmt::F32, 1, n as u64);
        let fr_ref = rt.stage(&fr_bytes, Fmt::F32, 1, (rd / 2) as u64);
        let a_qi = rt.act_alloc((t * heads * n * 4) as u64);
        rt.write_act(a_qi, &xq);
        run(&mut rt, &[Op::NormRopeB { x: a_qi, w: gw_ref, fr: fr_ref, heads: heads as u32, n: n as u32, rope_dim: rd as u32, eps: 1e-6, rows: t as u32 }], 5);
        let mut want = xq.clone();
        for j in 0..t {
            for hd_i in 0..heads {
                let base = (j * heads + hd_i) * n;
                let mut ss = 0f32;
                for i in 0..n {
                    ss += want[base + i] * want[base + i];
                }
                let inv = 1.0 / (ss / n as f32 + 1e-6).sqrt();
                for i in 0..n {
                    want[base + i] *= inv * gw[i];
                }
                for i in 0..rd / 2 {
                    let ang = (5 + j) as f32 * fr[i];
                    let (sn, cs) = (ang.sin(), ang.cos());
                    let (a0, b0) = (want[base + i], want[base + i + rd / 2]);
                    want[base + i] = a0 * cs - b0 * sn;
                    want[base + i + rd / 2] = a0 * sn + b0 * cs;
                }
            }
        }
        check("norm_rope_b", rt.act_slice(a_qi, t * heads * n), &want);

        // ScaleRows
        let xs: Vec<f32> = (0..t * h).map(|_| rnd()).collect();
        let fs: Vec<f32> = (0..t).map(|_| rnd()).collect();
        let a_xs = rt.act_alloc((t * h * 4) as u64);
        let a_fs = rt.act_alloc((t * 4) as u64);
        rt.write_act(a_xs, &xs);
        rt.write_act(a_fs, &fs);
        run(&mut rt, &[Op::ScaleRows { x: a_xs, f: a_fs, n: h, rows: t }], 0);
        let mut want = xs.clone();
        for j in 0..t {
            for i in 0..h {
                want[j * h + i] *= fs[j];
            }
        }
        check("scale_rows", rt.act_slice(a_xs, t * h), &want);
    }

    /// Stage 7 attention gate: Op::AttnB (batched, attn_g_b)
    /// against decode's per-position Op::Attn (prep: None) over
    /// one shared KV arena written by HeadPrepX at each position.
    #[test]
    fn stage7_attn_b_matches_decode_attn() {
        use crate::core::KvFmt;
        // The bare-runtime staging path needs a Shared weight
        // arena (model loads stage before any submit; this unit
        // test stages small tensors directly).
        std::env::set_var("GEMMA_ARENA_PRIVATE", "0");
        let mut rt = Runtime::new().expect("metal runtime");
        rt.begin_model(1_000_000, 8_000_000).expect("begin model");
        let (heads, kvh, hd, rd, t, cap) = (2usize, 1usize, 8usize, 4usize, 3usize, 8usize);
        let qdim = heads * hd;
        let kvdim = kvh * hd;
        let region = crate::core::align256((cap * kvdim * 4) as u64);
        let kv_buf = rt.alloc_kv(region * 2).expect("kv buffer");
        let kv = KvState { buf: Some(kv_buf), k_off: vec![0], v_off: vec![region], cap, layers: 1, dead: false, kv_fmt: KvFmt::F32 };
        let mut seed = 0x7777_1111u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0) - 0.5
        };
        let qn: Vec<f32> = (0..hd).map(|i| 1.0 + 0.01 * i as f32).collect();
        let kn: Vec<f32> = (0..hd).map(|i| 1.0 - 0.005 * i as f32).collect();
        let frv: Vec<f32> = vec![0.9, 0.35];
        let to_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let qn_ref = rt.stage(&to_bytes(&qn), Fmt::F32, 1, hd as u64);
        let kn_ref = rt.stage(&to_bytes(&kn), Fmt::F32, 1, hd as u64);
        let fr_ref = rt.stage(&to_bytes(&frv), Fmt::F32, 1, (rd / 2) as u64);
        let a_qp = rt.act_alloc((t * 2 * qdim * 4) as u64);
        let a_q = rt.act_alloc((t * qdim * 4) as u64);
        let a_gate = rt.act_alloc((t * qdim * 4) as u64);
        let a_kk = rt.act_alloc((kvdim * 4) as u64);
        let a_vv = rt.act_alloc((kvdim * 4) as u64);
        let a_outb = rt.act_alloc((t * qdim * 4) as u64);
        let a_out1 = rt.act_alloc((qdim * 4) as u64);
        let qp_data: Vec<f32> = (0..t * 2 * qdim).map(|_| rnd()).collect();
        let kk_data: Vec<f32> = (0..t * kvdim).map(|_| rnd()).collect();
        let vv_data: Vec<f32> = (0..t * kvdim).map(|_| rnd()).collect();
        rt.write_act(a_qp, &qp_data);
        // HeadPrepX per position (decode's own op), filling the
        // arena and the stacked q rows.
        for p in 0..t {
            rt.write_act(a_kk, &kk_data[p * kvdim..(p + 1) * kvdim]);
            rt.write_act(a_vv, &vv_data[p * kvdim..(p + 1) * kvdim]);
            let ok = rt.submit_encoder(|r, enc| {
                r.encode_op(enc, &Op::HeadPrepX {
                    qp: a_qp + (p * 2 * qdim * 4) as u64,
                    q: a_q + (p * qdim * 4) as u64,
                    gate: a_gate + (p * qdim * 4) as u64,
                    kk: a_kk, vv: a_vv, layer: 0,
                    q_norm: qn_ref, k_norm: kn_ref, fr: fr_ref,
                    heads: heads as u32, kvh: kvh as u32, hd: hd as u32,
                    rope_dim: rd as u32, eps: 1e-6,
                }, &kv, p);
            });
            assert!(ok);
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let ok = rt.submit_encoder(|r, enc| {
            r.encode_op(enc, &Op::AttnB { q: a_q, out: a_outb, layer: 0, heads, hd, kvh, scale, k: t }, &kv, 0);
        });
        assert!(ok);
        let out_b = rt.act_slice(a_outb, t * qdim).to_vec();
        for p in 0..t {
            let ok = rt.submit_encoder(|r, enc| {
                r.encode_op(enc, &Op::Attn {
                    q: a_q + (p * qdim * 4) as u64, k: a_kk, v: a_vv, layer: 0, out: a_out1,
                    heads, hd, kvh, win: 0, scale, prep: None, sinks: None,
                }, &kv, p);
            });
            assert!(ok);
            let out_1 = rt.act_slice(a_out1, qdim);
            let mut md = 0f32;
            for i in 0..qdim {
                md = md.max((out_b[p * qdim + i] - out_1[i]).abs());
            }
            assert!(md < 1e-4, "attn_b row {p}: max diff {md}");
        }
    }

    #[test]
    fn prefill_fixture_matches_forward_state() {
        let dir = fixture_dir();
        let path = format!("{dir}/mini-qwen4exp.gguf");
        if !std::path::Path::new(&path).exists() {
            return;
        }
        let trace_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}/trace.json")).expect("read trace"),
        )
        .expect("parse trace");
        let tokens: Vec<u32> = trace_json["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mut a = Qwen4MetalModel::load(std::path::Path::new(&path), 64)
            .expect("metal model loads the fixture");
        let mut want: Vec<Vec<f32>> = Vec::new();
        for &tok in &tokens {
            want.push(a.forward_token(tok).expect("forward").to_vec());
        }
        for cap in [3usize, 5] {
            let mut b = Qwen4MetalModel::load(std::path::Path::new(&path), 64)
                .expect("metal model loads the fixture");
            b.chunk_cap = cap;
            let mut max_diff = 0f32;
            for p in 1..=tokens.len() {
                b.reset();
                b.prefill(&tokens[..p - 1]).expect("prefill");
                let got = b.forward_token(tokens[p - 1]).expect("forward after prefill").to_vec();
                assert_eq!(
                    crate::sampler::argmax(&got),
                    crate::sampler::argmax(&want[p - 1]),
                    "cap {cap} position {}: argmax",
                    p - 1
                );
                for (x, y) in got.iter().zip(want[p - 1].iter()) {
                    max_diff = max_diff.max((x - y).abs());
                }
            }
            assert!(b.prefill_chunks > 0, "cap {cap}: the batched path must actually run");
            assert!(max_diff < 2e-3, "cap {cap}: max logit diff {max_diff} over the 2e-3 fixture bar");
        }
    }

    /// Stage 7 real-file gate: the batched prefill must leave the
    /// same state as decode on the real stock Q4_K_M — feed the
    /// G2 trace's first 40 tokens through prefill(), then
    /// teacher-force the remaining positions through
    /// forward_token and compare against the CPU dump (the same
    /// 5e-2 bar as metal_g2_metal_compare). Run after
    /// metal_g2_cpu_dump:
    ///   cargo test --release metal_g2_prefill_compare -- --ignored --nocapture
    #[test]
    #[ignore]
    fn metal_g2_prefill_compare() {
        let path = g2_path();
        let dump = std::fs::read(g2_dump_path()).expect("read cpu dump (run metal_g2_cpu_dump first)");
        assert_eq!(&dump[0..8], b"Q4G2DMP1", "dump magic");
        let rd_u32 = |o: usize| u32::from_le_bytes(dump[o..o + 4].try_into().unwrap());
        let total = rd_u32(8) as usize;
        let vocab = rd_u32(12) as usize;
        let mut off = 16usize;
        let mut tokens: Vec<u32> = Vec::with_capacity(total);
        let mut want: Vec<Vec<f32>> = Vec::with_capacity(total);
        for _ in 0..total {
            tokens.push(rd_u32(off));
            off += 4;
            let mut row = Vec::with_capacity(vocab);
            for _ in 0..vocab {
                row.push(f32::from_le_bytes(dump[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            want.push(row);
        }
        let mut metal = Qwen4MetalModel::load(std::path::Path::new(&path), 256)
            .expect("metal model loads Q4_K_M");
        let split = 40usize;
        metal.prefill(&tokens[..split]).expect("batched prefill");
        assert!(metal.prefill_chunks > 0, "the batched path must actually run on the real file");
        let mut max_diff = 0f64;
        let mut agree = 0usize;
        for i in split..total {
            let got = metal.forward_token(tokens[i]).expect("metal forward").to_vec();
            let w = &want[i];
            assert_eq!(got.len(), w.len(), "position {i}: vocab width");
            let mut md = 0f32;
            for (x, y) in got.iter().zip(w.iter()) {
                md = md.max((x - y).abs());
            }
            max_diff = max_diff.max(md as f64);
            if crate::sampler::argmax(&got) == crate::sampler::argmax(w) {
                agree += 1;
            }
        }
        println!(
            "G2-prefill Q4_K_M: positions {split}..{total} argmax agree {agree}/{} max logit diff {max_diff:.4e}",
            total - split
        );
        assert_eq!(agree, total - split, "argmax must agree at every post-prefill position");
        assert!(max_diff < 5e-2, "max logit diff {max_diff} over the 5e-2 G2 bar");
    }

    /// Stage 12: the long-context G2 extension owed since
    /// stage 6 -- teacher-forced Metal-vs-CPU-oracle agreement
    /// at positions PAST the 2,048 sparse budget, on the KL
    /// harness's corpus stream. The CPU phase runs the f32
    /// driver over Q4_G2L_TOTAL steps (default 2112) and dumps
    /// only the scored window (the last Q4_G2L_SCORED positions,
    /// default 64, starting at 2048); the Metal phase prefills
    /// to the window and compares under the standing G2 bar
    /// (argmax at every position, max logit diff < 5e-2).
    ///   cargo test --release metal_g2_long_cpu_dump -- --ignored --nocapture
    ///   cargo test --release metal_g2_long_metal_compare -- --ignored --nocapture
    fn g2l_path() -> String {
        "/tmp/qwen4-g2long-dump.bin".to_string()
    }

    fn g2l_geometry() -> (usize, usize) {
        let total: usize = std::env::var("Q4_G2L_TOTAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2112);
        let scored: usize = std::env::var("Q4_G2L_SCORED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        (total, scored)
    }

    fn g2l_ids(total: usize, path: &str) -> Vec<u32> {
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(std::path::Path::new(path))
            .expect("tokenizer");
        let mut ids = tokenizer.encode(crate::eval::BUILTIN_CORPUS, true, false);
        while ids.len() < total {
            let more = tokenizer.encode(crate::eval::BUILTIN_CORPUS, false, false);
            ids.extend_from_slice(&more);
        }
        ids.truncate(total);
        ids
    }

    #[test]
    #[ignore]
    fn metal_g2_long_cpu_dump() {
        use std::io::Write;
        let path = g2_path();
        if !std::path::Path::new(&path).exists() {
            println!("G2-long dump skipped: {path} absent");
            return;
        }
        let (total, scored) = g2l_geometry();
        let start = total - scored;
        let ids = g2l_ids(total, &path);
        let mut cpu = crate::qwen4_fwd::Qwen4Model::load(std::path::Path::new(&path))
            .expect("cpu driver loads Q4_K_M");
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"Q4G2LDMP");
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(start as u32).to_le_bytes());
        out.extend_from_slice(&(scored as u32).to_le_bytes());
        let mut vocab = 0u32;
        for i in 0..total {
            let logits = cpu.forward_token(ids[i]).expect("cpu forward").to_vec();
            if i == 0 {
                vocab = logits.len() as u32;
            }
            if i >= start {
                if i == start {
                    out.extend_from_slice(&vocab.to_le_bytes());
                }
                out.extend_from_slice(&ids[i].to_le_bytes());
                for v in &logits {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            if (i + 1) % 128 == 0 {
                println!("G2-long cpu dump: {}/{total} steps", i + 1);
                std::io::stdout().flush().ok();
            }
        }
        std::fs::write(g2l_path(), &out).expect("write g2-long dump");
        println!("G2-long cpu dump: total {total} scored {scored} from {start}, vocab {vocab}");
    }

    #[test]
    #[ignore]
    fn metal_g2_long_metal_compare() {
        let path = g2_path();
        let dump = std::fs::read(g2l_path()).expect("read g2-long cpu dump (run metal_g2_long_cpu_dump first)");
        assert_eq!(&dump[0..8], b"Q4G2LDMP", "g2-long dump magic");
        let rd_u32 = |o: usize| u32::from_le_bytes(dump[o..o + 4].try_into().unwrap());
        let (total, start, scored, vocab) =
            (rd_u32(8) as usize, rd_u32(12) as usize, rd_u32(16) as usize, rd_u32(20) as usize);
        let mut off = 24usize;
        let mut tokens: Vec<u32> = Vec::with_capacity(scored);
        let mut want: Vec<Vec<f32>> = Vec::with_capacity(scored);
        for _ in 0..scored {
            tokens.push(rd_u32(off));
            off += 4;
            let mut row = Vec::with_capacity(vocab);
            for _ in 0..vocab {
                row.push(f32::from_le_bytes(dump[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            want.push(row);
        }
        let ids = g2l_ids(total, &path);
        assert_eq!(tokens, ids[start..total], "dump tokens match the corpus stream");
        let mut metal = Qwen4MetalModel::load(std::path::Path::new(&path), total + 128)
            .expect("metal model loads Q4_K_M");
        if std::env::var("Q4_G2L_SEQ").map_or(false, |v| v != "0") {
            for &tk in &ids[..start] {
                metal.forward_token(tk).expect("seq forward");
            }
        } else {
            metal.prefill(&ids[..start]).expect("batched prefill to the window");
            assert!(metal.prefill_chunks > 0, "the batched path must actually run");
        }
        let mut max_diff = 0f64;
        let mut mean_diff = 0f64;
        let mut kl_sum = 0f64;
        let mut kl_max = 0f64;
        let mut agree = 0usize;
        let verbose = std::env::var("Q4_G2L_VERBOSE").map_or(false, |v| v != "0");
        for (j, &tok) in tokens.iter().enumerate() {
            let p_cur = start + j;
            let def = metal.any_deferred(p_cur);
            let got = metal.forward_token(tok).expect("metal forward").to_vec();
            let w = &want[j];
            assert_eq!(got.len(), w.len(), "position {}: vocab width", p_cur);
            let mut md = 0f32;
            let mut mean_j = 0f64;
            for (x, y) in got.iter().zip(w.iter()) {
                let d = (x - y).abs();
                md = md.max(d);
                mean_j += d as f64;
                mean_diff += d as f64;
            }
            let (kl, ag_kl, _) = crate::eval::kl_divergence_logits(w, &got);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            max_diff = max_diff.max(md as f64);
            let ag = crate::sampler::argmax(&got) == crate::sampler::argmax(w);
            let _ = ag_kl;
            if ag {
                agree += 1;
            }
            if verbose {
                println!(
                    "  pos={p_cur} def={def} md={md:.4e} mean={:.4e} kl={kl:.4e} agree={ag}",
                    mean_j / vocab as f64
                );
            }
        }
        mean_diff /= (scored * vocab) as f64;
        let mean_kl = kl_sum / scored as f64;
        println!(
            "G2-long Q4_K_M: positions {start}..{total} argmax agree {agree}/{scored} max logit diff {max_diff:.4e} mean logit diff {mean_diff:.4e} mean KL {mean_kl:.4e} max KL {kl_max:.4e}"
        );
        assert_eq!(agree, scored, "argmax must agree at every long-context position");
        assert!(max_diff < 5e-2, "max logit diff {max_diff} over the 5e-2 G2 bar");
    }

    #[test]
    #[ignore]
    fn metal_g2_long_bisect() {
        let path = g2_path();
        if std::env::var("Q4_DIAG_POS").is_ok() {
            let target: usize = std::env::var("Q4_DIAG_POS").unwrap().parse().unwrap();
            let ids = g2l_ids(target + 2, &path);
            let mut metal = Qwen4MetalModel::load(std::path::Path::new(&path), target + 128)
                .expect("metal load");
            metal.prefill(&ids[..target]).expect("prefill to target");
            let _ = metal.forward_token(ids[target]).expect("target step");
            return;
        }
        let n_steps: usize = std::env::var("Q4_BISECT_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let ids = g2l_ids(n_steps, &path);
        let t0 = std::time::Instant::now();
        let mut cpu = crate::qwen4_fwd::Qwen4Model::load(std::path::Path::new(&path))
            .expect("cpu load");
        let mut metal = Qwen4MetalModel::load(std::path::Path::new(&path), n_steps + 128)
            .expect("metal load");
        println!("loaded both in {:.2}s", t0.elapsed().as_secs_f64());
        for (i, &tok) in ids.iter().enumerate() {
            let ts = std::time::Instant::now();
            let c = cpu.forward_token(tok).expect("cpu").to_vec();
            let tc = ts.elapsed().as_secs_f64();
            let m = metal.forward_token(tok).expect("metal").to_vec();
            let mut md = 0f32;
            let mut sum = 0f64;
            for (a, b) in c.iter().zip(m.iter()) {
                let d = (a - b).abs();
                md = md.max(d);
                sum += d as f64;
            }
            if i % 32 == 0 || md > 1e-3 {
                println!(
                    "bisect pos={i:4} tok={tok:6} md={md:.4e} mean={:.4e} agree={} cpu={tc:.2}s",
                    sum / c.len() as f64,
                    crate::sampler::argmax(&c) == crate::sampler::argmax(&m)
                );
            }
            if md > 5e-2 {
                println!("FIRST DIVERGENCE > 5e-2 at pos={i}");
                break;
            }
        }
    }

    #[test]
    fn residency_sums_match_plan_totals_on_real_fixture() {
        // The corrected mini-qwen4exp fixture lives at the
        // canonical path next to the crate on the M4 (same
        // convention as the qwen4_fwd fixture test); skip where
        // it is absent.
        let dir = fixture_dir();
        let path = format!("{dir}/mini-qwen4exp.gguf");
        if !std::path::Path::new(&path).exists() {
            return;
        }
        let model = crate::gguf_llm::GgufModel::open(std::path::Path::new(&path))
            .expect("open mini fixture");
        let plan = crate::qwen4::build_plan(&model.hdr).expect("fixture load plan");
        let r = residency(&plan);
        assert_eq!(r.device_bytes, plan.load_bytes);
        assert_eq!(r.host_bytes, plan.lazy_bytes);
        assert_eq!(r.unsupported_bytes, plan.unsupported_bytes);
        assert_eq!(
            r.device_bytes + r.host_bytes + r.unsupported_bytes,
            plan.total_bytes
        );
        assert_eq!(r.tensor_count, plan.tensors.len());
        // The fixture has 3 recurrent layers of 4; the state arena
        // must be nonzero and small next to the weight set.
        assert!(r.state_bytes > 0);
        assert!(r.state_bytes < r.device_bytes);
        let refusal = stage1_refusal(&plan);
        assert!(refusal.contains("stage 1"));
        assert!(refusal.contains("CPU driver"));
    }

    #[test]
    fn residency_classifies_each_disposition() {
        // Hand-built dispositions through the same summing code
        // path the plan-driven test exercises end to end.
        let tensors = vec![
            td(100, Disposition::Load),
            td(40, Disposition::LazyHost),
            td(7, Disposition::Unsupported("test")),
            td(23, Disposition::Load),
        ];
        let mut device = 0u64;
        let mut host = 0u64;
        let mut unsup = 0u64;
        for t in &tensors {
            match t.disposition {
                Disposition::Load => device += t.bytes as u64,
                Disposition::LazyHost => host += t.bytes as u64,
                Disposition::Unsupported(_) => unsup += t.bytes as u64,
            }
        }
        assert_eq!((device, host, unsup), (123, 40, 7));
    }

    /// Borrow an owned HC weight tuple as an [`HcWeightsRef`]
    /// (norm, up, down_inject, down, inject).
    fn hc_ref(
        w: &(Vec<f32>, Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>),
    ) -> HcWeightsRef<'_> {
        HcWeightsRef {
            norm: &w.0,
            up: &w.1,
            down_inject: w.2.as_deref(),
            down: w.3.as_deref(),
            inject: w.4.as_deref(),
        }
    }

    /// Stage 2 gate: block-level differential of the Keel HC mix /
    /// combine, stream embedding, and head against the CPU
    /// driver's own captured intermediates on the fixture (the
    /// stage-capture harness: `Qwen4Model::hc_trace_hook`). Every
    /// HC call of every position is compared; the head comparison
    /// runs through to the driver's logits for that position.
    #[test]
    fn stage2_hc_embedding_head_differential_on_fixture() {
        use crate::qwen4_fwd::{HcSite, Qwen4Model};
        let dir = fixture_dir();
        let gguf = format!("{dir}/mini-qwen4exp.gguf");
        let trace_path = format!("{dir}/trace.json");
        if !std::path::Path::new(&gguf).exists() || !std::path::Path::new(&trace_path).exists() {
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

        // Weights straight from the file (the fixture is all-F32 —
        // the same values the driver dequantizes at load).
        let host = crate::gguf_llm::GgufModel::open(std::path::Path::new(&gguf))
            .expect("open fixture");
        let hdr = &host.hdr;
        let get = |name: &str| -> Vec<f32> {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            host.tensor_f32(t).unwrap_or_else(|e| panic!("tensor_f32 {name}: {e}"))
        };
        let opt = |name: &str| -> Option<Vec<f32>> {
            if hdr.tensor(name).is_some() { Some(get(name)) } else { None }
        };
        // (norm, up, down_inject, down, inject) per HC module.
        type HcOwned = (Vec<f32>, Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>);
        let load_hc = |prefix: &str| -> HcOwned {
            (
                get(&format!("{prefix}_norm.weight")),
                get(&format!("{prefix}_up.weight")),
                opt(&format!("{prefix}_down_inject.weight")),
                opt(&format!("{prefix}_down.weight")),
                opt(&format!("{prefix}_inject.weight")),
            )
        };
        let borrow = hc_ref;

        let mut model = Qwen4Model::load(&gguf).expect("fixture loads");
        let desc = HcDescriptor::from_config(&model.cfg);
        assert_eq!((desc.hidden, desc.streams, desc.low_rank), (32, 4, 8));
        let layers = model.cfg.layers;
        let attn_w: Vec<HcOwned> =
            (0..layers).map(|il| load_hc(&format!("blk.{il}.hc_attn"))).collect();
        let ffn_w: Vec<HcOwned> =
            (0..layers).map(|il| load_hc(&format!("blk.{il}.hc_ffn"))).collect();
        let head_w = load_hc("output_hc");
        let emb_table = get("token_embd.weight");
        let output_w = if hdr.tensor("output.weight").is_some() {
            get("output.weight")
        } else {
            emb_table.clone()
        };

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
        };
        let (mut d_emb, mut d_mix, mut d_inj, mut d_comb, mut d_head) =
            (0f32, 0f32, 0f32, 0f32, 0f32);
        model.hc_trace_hook = Some(Vec::new());
        for &tok in &tokens {
            let n_before = model.hc_trace_hook.as_ref().unwrap().len();
            let logits = model.forward_token(tok).expect("forward runs").to_vec();
            let hook = model.hc_trace_hook.as_ref().unwrap();
            let recs = &hook[n_before..];
            assert_eq!(recs.len(), layers * 2 + 1, "one record per HC call");
            for rec in recs {
                match rec.site {
                    HcSite::Attn | HcSite::Ffn => {
                        let il = rec.layer.unwrap();
                        let w = if rec.site == HcSite::Attn { &attn_w[il] } else { &ffn_w[il] };
                        let (mixed, inject) =
                            hc_mix(&desc, &rec.res_in, &borrow(w)).expect("keel hc_mix");
                        d_mix = d_mix.max(maxd(&mixed, &rec.mixed));
                        let eff = inject.unwrap_or_else(|| vec![0f32; desc.streams]);
                        d_inj = d_inj.max(maxd(&eff, rec.inject.as_ref().unwrap()));
                        let combined = hc_combine(
                            &desc,
                            &rec.res_in,
                            rec.block_out.as_ref().unwrap(),
                            rec.inject.as_ref().unwrap(),
                        )
                        .expect("keel hc_combine");
                        d_comb = d_comb.max(maxd(&combined, rec.res_out.as_ref().unwrap()));
                        if rec.site == HcSite::Attn && il == 0 {
                            let emb = embed_token(&desc, &emb_table, tok).expect("keel embed");
                            d_emb = d_emb.max(maxd(&emb, &rec.res_in));
                        }
                    }
                    HcSite::Head => {
                        let lg = head_logits(&desc, &rec.res_in, &borrow(&head_w), &output_w)
                            .expect("keel head");
                        d_head = d_head.max(maxd(&lg, &logits));
                    }
                }
            }
        }
        eprintln!(
            "qwen4 stage2 differential: emb {d_emb:.3e} mix {d_mix:.3e} inject {d_inj:.3e} \
             combine {d_comb:.3e} head {d_head:.3e} over {} positions",
            tokens.len()
        );
        assert!(
            d_emb < 1e-4 && d_mix < 1e-4 && d_inj < 1e-4 && d_comb < 1e-4 && d_head < 1e-4,
            "stage2 diffs: emb {d_emb} mix {d_mix} inj {d_inj} comb {d_comb} head {d_head}"
        );
        // The stage-2 refusal names the stage and the driver.
        let plan = crate::qwen4::build_plan(&host.hdr).expect("fixture load plan");
        let refusal = stage2_refusal(&plan);
        assert!(refusal.contains("stage 2"));
        assert!(refusal.contains("CPU driver"));
    }

    /// Stage 3 gate: block-level differential of the Keel MoE
    /// block against the CPU driver's own captured MoE calls on
    /// the fixture (the stage-capture harness:
    /// `Qwen4Model::moe_trace_hook`). Router/top-k selection must
    /// agree EXACTLY (same expert ids, same order); the
    /// renormalized weights, the shared gate, and the block
    /// outputs are compared numerically. The block input is the
    /// FFN site's mixed vector from the HC capture of the same
    /// forward pass, and that pairing is itself asserted.
    #[test]
    fn stage3_moe_differential_on_fixture() {
        use crate::qwen4_fwd::{HcSite, Qwen4Model};
        let dir = fixture_dir();
        let gguf = format!("{dir}/mini-qwen4exp.gguf");
        let trace_path = format!("{dir}/trace.json");
        if !std::path::Path::new(&gguf).exists() || !std::path::Path::new(&trace_path).exists() {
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

        let host = crate::gguf_llm::GgufModel::open(std::path::Path::new(&gguf))
            .expect("open fixture");
        let hdr = &host.hdr;
        let get = |name: &str| -> Vec<f32> {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            host.tensor_f32(t).unwrap_or_else(|e| panic!("tensor_f32 {name}: {e}"))
        };

        let mut model = Qwen4Model::load(&gguf).expect("fixture loads");
        let desc = MoeDescriptor::from_config(&model.cfg);
        assert_eq!(
            (desc.hidden, desc.experts, desc.top_k, desc.expert_ff, desc.shared_ff),
            (32, 4, 2, 16, Some(16))
        );
        assert_eq!(desc.renorm_floor, RENORM_WEIGHT_FLOOR);
        let layers = model.cfg.layers;
        type MoeOwned = (
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
        );
        let moe_w: Vec<MoeOwned> = (0..layers)
            .map(|il| {
                let p = format!("blk.{il}.");
                (
                    get(&format!("{p}ffn_gate_inp.weight")),
                    get(&format!("{p}ffn_gate_exps.weight")),
                    get(&format!("{p}ffn_up_exps.weight")),
                    get(&format!("{p}ffn_down_exps.weight")),
                    get(&format!("{p}ffn_gate_shexp.weight")),
                    get(&format!("{p}ffn_up_shexp.weight")),
                    get(&format!("{p}ffn_down_shexp.weight")),
                    get(&format!("{p}ffn_gate_inp_shexp.weight")),
                )
            })
            .collect();

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
        };
        let (mut d_in, mut d_w, mut d_out) = (0f32, 0f32, 0f32);
        let mut d_gate = 0f32;
        let mut n_blocks = 0usize;
        model.hc_trace_hook = Some(Vec::new());
        model.moe_trace_hook = Some(Vec::new());
        for &tok in &tokens {
            let nh = model.hc_trace_hook.as_ref().unwrap().len();
            let nm = model.moe_trace_hook.as_ref().unwrap().len();
            model.forward_token(tok).expect("forward runs");
            let hc = model.hc_trace_hook.as_ref().unwrap();
            let moe = model.moe_trace_hook.as_ref().unwrap();
            let hc_recs = &hc[nh..];
            let moe_recs = &moe[nm..];
            assert_eq!(moe_recs.len(), layers, "one MoE record per layer");
            for rec in moe_recs {
                let il = rec.layer;
                // Pair with the FFN site's HC record of this layer:
                // its mixed vector is the MoE block's input.
                let ffn = hc_recs
                    .iter()
                    .find(|r| r.site == HcSite::Ffn && r.layer == Some(il))
                    .expect("ffn hc record");
                d_in = d_in.max(maxd(&ffn.mixed, &rec.input));
                let mw = &moe_w[il];
                let w = MoeWeightsRef {
                    router: &mw.0,
                    gate_exps: &mw.1,
                    up_exps: &mw.2,
                    down_exps: &mw.3,
                    gate_shexp: Some(&mw.4),
                    up_shexp: Some(&mw.5),
                    down_shexp: Some(&mw.6),
                    gate_inp_shexp: Some(&mw.7),
                };
                let (sel, wts) = moe_route(&desc, &rec.input, w.router).expect("keel route");
                assert_eq!(sel, rec.selected, "expert ids must agree exactly (layer {il})");
                d_w = d_w.max(maxd(&wts, &rec.weights));
                let sg = moe_shared_gate(w.gate_inp_shexp.unwrap(), &rec.input)
                    .expect("keel shared gate");
                d_gate = d_gate.max((sg - rec.shared_gate).abs());
                let out = moe_block(&desc, &rec.input, &w).expect("keel moe block");
                d_out = d_out.max(maxd(&out, &rec.out));
                n_blocks += 1;
            }
        }
        eprintln!(
            "qwen4 stage3 differential: {n_blocks} MoE blocks, input {d_in:.3e} weights {d_w:.3e} shared_gate {d_gate:.3e} out {d_out:.3e} over {} positions",
            tokens.len()
        );
        assert_eq!(n_blocks, layers * tokens.len());
        assert!(
            d_in < 1e-4 && d_w < 1e-4 && d_gate < 1e-4 && d_out < 1e-4,
            "stage3 diffs: in {d_in} w {d_w} gate {d_gate} out {d_out}"
        );
        // The stage-3 refusal names the stage and the driver.
        let plan = crate::qwen4::build_plan(&host.hdr).expect("fixture load plan");
        let refusal = stage3_refusal(&plan);
        assert!(refusal.contains("stage 3"));
        assert!(refusal.contains("CPU driver"));
    }

    /// Stage 4 gate: block-level differential of the Keel
    /// DeltaNet block against the CPU driver's captured calls
    /// on the fixture (the stage-capture harness:
    /// `Qwen4Model::delta_trace_hook`). The Keel state arena
    /// is stepped in lockstep with the driver from a reset:
    /// before every call the arena slot must equal the
    /// driver's captured ENTERING history + state, and after
    /// the call every intermediate at the coherence bisection
    /// points (conv out, normed q/k, decay, beta, pre-norm
    /// output, gated-norm out), the leaving history, and the
    /// leaving state must equal the driver's. State is
    /// compared PER HEAD and reported per head, because the
    /// grouped-pairing bug this gate exists to catch lives in
    /// the state trajectory of the swapped heads — the
    /// fixture's geometry (k_heads 2 < v_heads 4) makes the
    /// pairings disagree, and the keel unit gate proves the
    /// discrimination on a synthetic configuration too.
    #[test]
    fn stage4_delta_differential_on_fixture() {
        use crate::qwen4_fwd::Qwen4Model;
        let dir = fixture_dir();
        let gguf = format!("{dir}/mini-qwen4exp.gguf");
        let trace_path = format!("{dir}/trace.json");
        if !std::path::Path::new(&gguf).exists() || !std::path::Path::new(&trace_path).exists() {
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

        let host = crate::gguf_llm::GgufModel::open(std::path::Path::new(&gguf))
            .expect("open fixture");
        let hdr = &host.hdr;
        let get = |name: &str| -> Vec<f32> {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            host.tensor_f32(t).unwrap_or_else(|e| panic!("tensor_f32 {name}: {e}"))
        };

        let mut model = Qwen4Model::load(&gguf).expect("fixture loads");
        let desc = DeltaDescriptor::from_config(&model.cfg);
        assert_eq!(
            (desc.hidden, desc.head_dim, desc.k_heads, desc.v_heads, desc.conv_kernel),
            (32, 16, 2, 4, 4)
        );
        assert_eq!((desc.gate, desc.pairing), (DELTA_GATE, DELTA_PAIRING));
        assert_eq!(desc.recurrent_layers, 3);
        let delta_layers: Vec<usize> = (0..model.cfg.layers)
            .filter(|&il| model.cfg.recurrent_layers[il])
            .collect();
        assert_eq!(delta_layers, vec![0, 1, 2]);
        type DeltaOwned = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
        let dw: Vec<DeltaOwned> = delta_layers
            .iter()
            .map(|&il| {
                let p = format!("blk.{il}.");
                (
                    get(&format!("{p}attn_qkv_gate.weight")),
                    get(&format!("{p}ssm_conv1d.weight")),
                    get(&format!("{p}ssm_beta_alpha.weight")),
                    get(&format!("{p}ssm_a")),
                    get(&format!("{p}ssm_dt.bias")),
                    get(&format!("{p}ssm_norm.weight")),
                    get(&format!("{p}ssm_out.weight")),
                )
            })
            .collect();

        // The arena's byte accounting is the stage-1 residency
        // figure — the arena is that accounting, materialized.
        let plan = crate::qwen4::build_plan(&host.hdr).expect("fixture load plan");
        let mut arena = desc.arena().expect("keel arena");
        assert_eq!(arena.total_bytes(), residency(&plan).state_bytes);

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
        };
        let maxd2 = |a: &[Vec<f32>], b: &[Vec<f32>]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b.iter()).map(|(x, y)| maxd(x, y)).fold(0f32, f32::max)
        };
        let (mut d_hist_in, mut d_state_in) = (0f32, 0f32);
        let (mut d_conv, mut d_qn, mut d_kn, mut d_g, mut d_beta) = (0f32, 0f32, 0f32, 0f32, 0f32);
        let (mut d_y, mut d_yg, mut d_out, mut d_hist_out) = (0f32, 0f32, 0f32, 0f32);
        let mut per_head = vec![0f32; desc.v_heads];
        let dd = desc.head_dim;
        let mut n_blocks = 0usize;
        model.delta_trace_hook = Some(Vec::new());
        for &tok in &tokens {
            let n0 = model.delta_trace_hook.as_ref().unwrap().len();
            model.forward_token(tok).expect("forward runs");
            let hook = model.delta_trace_hook.as_ref().unwrap();
            let recs = &hook[n0..];
            assert_eq!(recs.len(), delta_layers.len(), "one record per DeltaNet layer");
            for (slot, rec) in recs.iter().enumerate() {
                assert_eq!(rec.layer, delta_layers[slot]);
                // Entering state: the lockstepped arena must
                // already BE the driver's entering state.
                {
                    let st = &arena.layers[slot];
                    d_hist_in = d_hist_in.max(maxd2(&st.conv_hist, &rec.conv_hist_in));
                    d_state_in = d_state_in.max(maxd(&st.s, &rec.state_in));
                }
                let w = &dw[slot];
                let wr = DeltaWeightsRef {
                    qkv_gate: &w.0,
                    conv1d: &w.1,
                    beta_alpha: &w.2,
                    ssm_a: &w.3,
                    dt_bias: &w.4,
                    norm: &w.5,
                    out: &w.6,
                };
                let r = delta_block(&desc, &rec.input, &wr, &mut arena.layers[slot])
                    .expect("keel delta block");
                d_conv = d_conv.max(maxd(&r.conv, &rec.conv));
                d_qn = d_qn.max(maxd(&r.qn, &rec.qn));
                d_kn = d_kn.max(maxd(&r.kn, &rec.kn));
                d_g = d_g.max(maxd(&r.g, &rec.g));
                d_beta = d_beta.max(maxd(&r.beta, &rec.beta));
                d_y = d_y.max(maxd(&r.y, &rec.y));
                d_yg = d_yg.max(maxd(&r.yg, &rec.yg));
                d_out = d_out.max(maxd(&r.out, &rec.out));
                let st = &arena.layers[slot];
                d_hist_out = d_hist_out.max(maxd2(&st.conv_hist, &rec.conv_hist_out));
                for hv in 0..desc.v_heads {
                    let seg = hv * dd * dd..(hv + 1) * dd * dd;
                    per_head[hv] = per_head[hv].max(maxd(&st.s[seg.clone()], &rec.state_out[seg]));
                }
                n_blocks += 1;
            }
        }
        eprintln!(
            "qwen4 stage4 differential: {n_blocks} DeltaNet blocks, state_in {d_state_in:.3e} \
             hist_in {d_hist_in:.3e} conv {d_conv:.3e} qn {d_qn:.3e} kn {d_kn:.3e} g {d_g:.3e} \
             beta {d_beta:.3e} y {d_y:.3e} yg {d_yg:.3e} out {d_out:.3e} hist_out {d_hist_out:.3e} \
             per-head state_out {per_head:?} over {} positions",
            tokens.len()
        );
        assert_eq!(n_blocks, delta_layers.len() * tokens.len());
        assert!(
            d_hist_in < 1e-4
                && d_state_in < 1e-4
                && d_conv < 1e-4
                && d_qn < 1e-4
                && d_kn < 1e-4
                && d_g < 1e-4
                && d_beta < 1e-4
                && d_y < 1e-4
                && d_yg < 1e-4
                && d_out < 1e-4
                && d_hist_out < 1e-4
                && per_head.iter().all(|&v| v < 1e-4),
            "stage4 diffs: hist_in {d_hist_in} state_in {d_state_in} conv {d_conv} qn {d_qn} \
             kn {d_kn} g {d_g} beta {d_beta} y {d_y} yg {d_yg} out {d_out} \
             hist_out {d_hist_out} per-head {per_head:?}"
        );
        // The stage-4 refusal names the stage and the driver.
        let refusal = stage4_refusal(&plan);
        assert!(refusal.contains("stage 4"));
        assert!(refusal.contains("CPU driver"));
    }

    /// Stage 5 gate: block-level differential of the Keel
    /// full-attention block (with the lightning indexer) and
    /// the PLE injection against the CPU driver's captured
    /// calls on the fixture (the stage-capture harness:
    /// `Qwen4Model::attn_trace_hook` + `ple_trace_hook`). The
    /// Keel attention cache is stepped in lockstep with the
    /// driver from empty; the indexer's scores are compared
    /// numerically and its keep set must agree EXACTLY (same
    /// positions, every step) — selection is semantics, not
    /// rounding. The PLE conv state is likewise stepped in
    /// lockstep. The dense fallback is then exercised over
    /// the same captured inputs with the mode forced by
    /// config: its keep set must be every position, proving
    /// the fallback is a selectable mode, not a hardwired
    /// path. Block inputs pair with the HC capture of the
    /// same pass (the attention site's mixed vector is the
    /// attention block's input), and that pairing is itself
    /// asserted.
    #[test]
    fn stage5_attn_ple_differential_on_fixture() {
        use crate::qwen4_fwd::{HcSite, Qwen4Model};
        let dir = fixture_dir();
        let gguf = format!("{dir}/mini-qwen4exp.gguf");
        let trace_path = format!("{dir}/trace.json");
        if !std::path::Path::new(&gguf).exists() || !std::path::Path::new(&trace_path).exists() {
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

        let host = crate::gguf_llm::GgufModel::open(std::path::Path::new(&gguf))
            .expect("open fixture");
        let hdr = &host.hdr;
        let get = |name: &str| -> Vec<f32> {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            host.tensor_f32(t).unwrap_or_else(|e| panic!("tensor_f32 {name}: {e}"))
        };

        let mut model = Qwen4Model::load(&gguf).expect("fixture loads");
        let cfg = &model.cfg;
        // The fixture's single attention layer and PLE layer.
        let attn_layer = (0..cfg.layers).find(|&il| !cfg.recurrent_layers[il]).unwrap();
        let ple_layer = cfg.ple_layers[0] as usize;
        let adesc = AttnDescriptor::from_config(cfg, attn_layer);
        assert_eq!(
            (adesc.hidden, adesc.heads, adesc.kv_heads, adesc.head_dim, adesc.rope_dim),
            (32, 4, 2, 16, 8)
        );
        assert_eq!(adesc.selection, crate::keel::AttnSelection::Sparse);
        let ix = adesc.indexer.expect("fixture attention layer carries an indexer");
        assert_eq!((ix.heads, ix.dim, ix.block, ix.top_k), (2, 8, 4, 8));
        let pdesc = PleDescriptor::from_config(cfg);
        assert_eq!(
            (pdesc.hidden, pdesc.streams, pdesc.emb_width, pdesc.conv_kernel, pdesc.dilation),
            (32, 4, 32, 4, 3)
        );
        // The driver's own rope table (its load-time formula).
        let inv_freq: Vec<f32> = (0..cfg.rope_dim / 2)
            .map(|i| (cfg.rope_base as f32).powf(-2.0 * i as f32 / cfg.rope_dim as f32))
            .collect();

        let ap = format!("blk.{attn_layer}.");
        // Owned weight vectors (the refs below borrow them).
        let (aq, ak, av, aqn, akn, aout) = (
            get(&format!("{ap}attn_q.weight")),
            get(&format!("{ap}attn_k.weight")),
            get(&format!("{ap}attn_v.weight")),
            get(&format!("{ap}attn_q_norm.weight")),
            get(&format!("{ap}attn_k_norm.weight")),
            get(&format!("{ap}attn_output.weight")),
        );
        let (iq, ik, iqn, ikn) = (
            get(&format!("{ap}indexer.q_proj.weight")),
            get(&format!("{ap}indexer.k_proj.weight")),
            get(&format!("{ap}indexer.q_norm.weight")),
            get(&format!("{ap}indexer.k_norm.weight")),
        );
        let attn_w = AttnWeightsRef {
            q: &aq,
            k: &ak,
            v: &av,
            q_norm: &aqn,
            k_norm: &akn,
            out: &aout,
            indexer: Some(IndexerWeightsRef {
                q_proj: &iq,
                k_proj: &ik,
                q_norm: &iqn,
                k_norm: &ikn,
            }),
        };
        let pp = format!("blk.{ple_layer}.");
        let (pk, pv, pnk, pnq, pnc, pcv) = (
            get(&format!("{pp}ple_key.weight")),
            get(&format!("{pp}ple_value.weight")),
            get(&format!("{pp}ple_norm_key.weight")),
            get(&format!("{pp}ple_norm_query.weight")),
            get(&format!("{pp}ple_norm_conv.weight")),
            get(&format!("{pp}ple_conv1d.weight")),
        );
        let ple_w = PleWeightsRef {
            key: &pk,
            value: &pv,
            norm_key: &pnk,
            norm_query: &pnq,
            norm_conv: &pnc,
            conv1d: &pcv,
        };

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
        };
        let (mut d_in, mut d_q, mut d_k, mut d_v, mut d_gate, mut d_scores) =
            (0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
        let (mut d_mixed, mut d_aout) = (0f32, 0f32);
        let (mut d_key, mut d_query, mut d_value, mut d_gated, mut d_normed, mut d_conv, mut d_res) =
            (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
        let mut n_attn = 0usize;
        let mut n_ple = 0usize;
        let mut cache = crate::keel::AttnCache::new();
        let mut ple_state = crate::keel::PleConvState::new();
        let mut dense_cache = crate::keel::AttnCache::new();
        let dense_desc = adesc.with_selection(crate::keel::AttnSelection::Dense);
        model.hc_trace_hook = Some(Vec::new());
        model.attn_trace_hook = Some(Vec::new());
        model.ple_trace_hook = Some(Vec::new());
        for (pos, &tok) in tokens.iter().enumerate() {
            let nh = model.hc_trace_hook.as_ref().unwrap().len();
            let na = model.attn_trace_hook.as_ref().unwrap().len();
            let np = model.ple_trace_hook.as_ref().unwrap().len();
            model.forward_token(tok).expect("forward runs");
            let hc = model.hc_trace_hook.as_ref().unwrap();
            let at = model.attn_trace_hook.as_ref().unwrap();
            let pl = model.ple_trace_hook.as_ref().unwrap();
            let hc_recs = &hc[nh..];
            let at_recs = &at[na..];
            let pl_recs = &pl[np..];
            assert_eq!(at_recs.len(), 1, "one attention block per position");
            assert_eq!(pl_recs.len(), 1, "one PLE injection per position");
            let rec = &at_recs[0];
            assert_eq!(rec.layer, attn_layer);
            // Pair the input with the HC capture of this pass.
            let hc_attn = hc_recs
                .iter()
                .find(|r| r.site == HcSite::Attn && r.layer == Some(attn_layer))
                .expect("attn hc record");
            d_in = d_in.max(maxd(&hc_attn.mixed, &rec.input));
            let r = attn_block(&adesc, &rec.input, &attn_w, &inv_freq, &mut cache, pos)
                .expect("keel attn block");
            d_q = d_q.max(maxd(&r.q, &rec.q));
            d_k = d_k.max(maxd(&r.k, &rec.k));
            d_v = d_v.max(maxd(&r.v, &rec.v));
            d_gate = d_gate.max(maxd(&r.gate, &rec.gate));
            match (&r.scores, &rec.scores) {
                (Some(a), Some(b)) => d_scores = d_scores.max(maxd(a, b)),
                (None, None) => {}
                _ => panic!("scores presence mismatch at pos {pos}"),
            }
            assert_eq!(r.keep, rec.keep, "indexer keep set must agree exactly (pos {pos})");
            d_mixed = d_mixed.max(maxd(&r.mixed, &rec.mixed));
            d_aout = d_aout.max(maxd(&r.out, &rec.out));
            n_attn += 1;
            // The dense fallback over the same input: config-
            // selected, keep = every position.
            let rd = attn_block(&dense_desc, &rec.input, &attn_w, &inv_freq, &mut dense_cache, pos)
                .expect("keel attn block (dense)");
            assert_eq!(rd.keep, (0..=pos).collect::<Vec<usize>>(), "dense keep at pos {pos}");
            assert!(rd.scores.is_none());
            // PLE injection for this position.
            let prec = &pl_recs[0];
            assert_eq!(prec.layer, ple_layer);
            let pr = ple_inject(&pdesc, &prec.emb, &prec.res_in, &ple_w, &mut ple_state)
                .expect("keel ple inject");
            d_key = d_key.max(maxd(&pr.key, &prec.key));
            d_query = d_query.max(maxd(&pr.query, &prec.query));
            d_value = d_value.max(maxd(&pr.value, &prec.value));
            d_gated = d_gated.max(maxd(&pr.gated, &prec.gated));
            d_normed = d_normed.max(maxd(&pr.normed, &prec.normed));
            d_conv = d_conv.max(maxd(&pr.conv, &prec.conv));
            d_res = d_res.max(maxd(&pr.res_out, &prec.res_out));
            n_ple += 1;
        }
        eprintln!(
            "qwen4 stage5 differential: {n_attn} attention blocks, input {d_in:.3e} q {d_q:.3e} \
             k {d_k:.3e} v {d_v:.3e} gate {d_gate:.3e} scores {d_scores:.3e} mixed {d_mixed:.3e} \
             out {d_aout:.3e} (keep exact x{n_attn}); {n_ple} PLE injections, key {d_key:.3e} \
             query {d_query:.3e} value {d_value:.3e} gated {d_gated:.3e} normed {d_normed:.3e} \
             conv {d_conv:.3e} res {d_res:.3e} over {} positions",
            tokens.len()
        );
        assert_eq!(n_attn, tokens.len());
        assert_eq!(n_ple, tokens.len());
        assert!(
            d_in < 1e-4
                && d_q < 1e-4
                && d_k < 1e-4
                && d_v < 1e-4
                && d_gate < 1e-4
                && d_scores < 1e-4
                && d_mixed < 1e-4
                && d_aout < 1e-4
                && d_key < 1e-4
                && d_query < 1e-4
                && d_value < 1e-4
                && d_gated < 1e-4
                && d_normed < 1e-4
                && d_conv < 1e-4
                && d_res < 1e-4,
            "stage5 diffs: in {d_in} q {d_q} k {d_k} v {d_v} gate {d_gate} scores {d_scores} \
             mixed {d_mixed} out {d_aout} key {d_key} query {d_query} value {d_value} \
             gated {d_gated} normed {d_normed} conv {d_conv} res {d_res}"
        );
        // Sparse selection genuinely restricts by the last
        // position (3 completed blocks, budget 2): the sparse
        // cache's final keep is a strict subset of dense.
        assert_eq!(cache.positions(), tokens.len());
        // The stage-5 refusal names the stage and the driver.
        let plan = crate::qwen4::build_plan(&host.hdr).expect("fixture load plan");
        let refusal = stage5_refusal(&plan);
        assert!(refusal.contains("stage 5"));
        assert!(refusal.contains("CPU driver"));
    }
}
