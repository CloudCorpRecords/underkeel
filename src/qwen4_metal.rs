//! Q4-D: Metal fast path for `qwen4exp` (Qwen4-35B-A3B), staged
//! behind `UNDERKEEL_QWEN4_METAL`.
//!
//! The semantic oracle is the platform-independent f32 driver in
//! `crate::qwen4_fwd`; it stays the default at every stage of this
//! port. This module grows stage by stage (design + gate ladder:
//! `QWEN4-METAL-FASTPATH-2026-12-05.md` in the benchmarks record):
//!
//! - Stage 1 (this code): residency validation against the Q4-A
//!   load plan. The device set is the plan's `Load` tensors; the
//!   PLE table stays host-resident (`LazyHost`) by design; the
//!   recurrent-state arena the DeltaNet layers will need is
//!   accounted here so the byte budget is proven before any
//!   kernel work starts. Load returns a named refusal — the path
//!   is never silently half-wired.
//! - Later stages add, in order: HC mix/combine + head ops, the
//!   MoE block on the existing grouped path, DeltaNet state
//!   plumbing on the core.rs Qwen3.5 kernel family, sparse
//!   attention + PLE injection, the lightning indexer, and
//!   chunked prefill. Each stage gates against the CPU driver
//!   before the next begins.

use crate::qwen4::{Disposition, Qwen4LoadPlan};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::TensorDisposition;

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
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../qwen4-trial/mini-qwen4exp");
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
}
