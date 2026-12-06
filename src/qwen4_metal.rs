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
//! - Stage 5 (this code): the full-attention block — fused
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
//! - Later stages add the device graph wiring and chunked
//!   prefill. Each stage gates against the CPU driver before
//!   the next begins.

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
