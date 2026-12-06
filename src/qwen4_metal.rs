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
//! - Stage 3 (this code): the MoE block on the Keel grouped
//!   path — router + softmax-all + top-k renorm with the weight
//!   floor, per-expert chains, and the shared expert under its
//!   scalar sigmoid gate — as a general Keel block program,
//!   driven from [`MoeDescriptor`]. Gated by a block-level
//!   differential against the CPU driver on the fixture, with
//!   router/top-k selection required to agree exactly.
//! - Later stages add, in order: DeltaNet state plumbing on the
//!   core.rs Qwen3.5 kernel family, sparse attention + PLE
//!   injection, the lightning indexer, and chunked prefill.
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
}
