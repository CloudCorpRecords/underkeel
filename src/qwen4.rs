//! QWEN4 SUPPORT — Milestone Q4-A: loader admission for `qwen4exp`
//! (Qwen4-35B-A3B). The loader fully parses the architecture's metadata
//! dialect and tensor inventory and accounts for every tensor with a
//! disposition; forward execution is Q4-B/Q4-C work and is reported as a
//! named gap list instead of the generic "not a supported chat
//! Transformer" refusal. Scoping: QWEN4-35B-TRIAL.md §4 item 1.

use crate::gguf::{dtype_byte_len, dtype_name, TypedHeader, Value};

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub layers: usize,
    pub hidden: usize,
    pub context_length: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f64,
    /// Rotated dims of the 256-wide head (partial rotary 0.25 -> 64).
    pub rope_dim: usize,
    pub rope_sections: Vec<i32>,
    pub expert_count: usize,
    pub expert_used: usize,
    pub expert_ff: usize,
    pub shared_expert_ff: usize,
    /// Per-layer: true = Gated DeltaNet (recurrent), false = full attention.
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<i32>,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub ple_layers: Vec<i64>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_input_dim: usize,
    pub vocab: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition {
    /// Staged into the weight arena by the standard loader path once the
    /// forward consumer exists (Q4-B/Q4-C).
    Load,
    /// Read from the host mapping on demand by design (the PLE table:
    /// 20.5B params that llama.cpp also keeps out of the device arena).
    LazyHost,
    /// Not part of the text-first port; the reason names the exclusion.
    Unsupported(&'static str),
}

#[derive(Debug, Clone)]
pub struct TensorDisposition {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub bytes: usize,
    pub disposition: Disposition,
    pub note: &'static str,
}

#[derive(Debug, Clone)]
pub struct Qwen4LoadPlan {
    pub cfg: Qwen4Config,
    pub tensors: Vec<TensorDisposition>,
    pub forward_gaps: Vec<String>,
    pub total_bytes: u64,
    pub load_bytes: u64,
    pub lazy_bytes: u64,
    pub unsupported_bytes: u64,
}

fn req_u64(hdr: &TypedHeader, key: &str) -> Result<u64, String> {
    hdr.get(key)
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("qwen4exp: missing or non-integer metadata key '{key}'"))
}

pub fn parse_config(hdr: &TypedHeader) -> Result<Qwen4Config, String> {
    let arch = hdr
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if arch != "qwen4exp" {
        return Err(format!("qwen4exp: not a qwen4exp file (arch '{arch}')"));
    }
    let u = |suffix: &str| req_u64(hdr, &format!("qwen4exp.{suffix}"));
    let recurrent_layers = match hdr.get("qwen4exp.attention.recurrent_layers") {
        Some(Value::ArrBool(v)) => v.clone(),
        _ => return Err("qwen4exp: missing qwen4exp.attention.recurrent_layers".into()),
    };
    let arr_i32 = |key: &str| -> Vec<i32> {
        match hdr.get(key) {
            Some(Value::ArrI32(v)) => v.clone(),
            Some(Value::ArrI64(v)) => v.iter().map(|&x| x as i32).collect(),
            _ => Vec::new(),
        }
    };
    let arr_i64 = |key: &str| -> Vec<i64> {
        match hdr.get(key) {
            Some(Value::ArrI64(v)) => v.clone(),
            Some(Value::ArrI32(v)) => v.iter().map(|&x| x as i64).collect(),
            _ => Vec::new(),
        }
    };
    let arr_u64 = |key: &str| -> Vec<u64> {
        match hdr.get(key) {
            Some(Value::ArrU64(v)) => v.clone(),
            Some(Value::ArrU32(v)) => v.iter().map(|&x| x as u64).collect(),
            Some(Value::ArrI64(v)) => v.iter().map(|&x| x as u64).collect(),
            _ => Vec::new(),
        }
    };
    let emb = hdr
        .tensor("token_embd.weight")
        .ok_or("qwen4exp: missing token_embd.weight")?;
    Ok(Qwen4Config {
        layers: u("block_count")? as usize,
        hidden: u("embedding_length")? as usize,
        context_length: u("context_length").unwrap_or(0) as usize,
        heads: u("attention.head_count")? as usize,
        kv_heads: u("attention.head_count_kv")? as usize,
        head_dim: u("attention.key_length")? as usize,
        eps: hdr
            .get("qwen4exp.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32,
        rope_base: hdr
            .get("qwen4exp.rope.freq_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000_000.0),
        rope_dim: u("rope.dimension_count").unwrap_or(64) as usize,
        rope_sections: arr_i32("qwen4exp.rope.dimension_sections"),
        expert_count: u("expert_count")? as usize,
        expert_used: u("expert_used_count")? as usize,
        expert_ff: u("expert_feed_forward_length")? as usize,
        shared_expert_ff: u("expert_shared_feed_forward_length").unwrap_or(0) as usize,
        recurrent_layers,
        full_attention_interval: u("full_attention_interval").unwrap_or(4) as usize,
        ssm_conv_kernel: u("ssm.conv_kernel")? as usize,
        ssm_state_size: u("ssm.state_size")? as usize,
        ssm_group_count: u("ssm.group_count")? as usize,
        ssm_time_step_rank: u("ssm.time_step_rank")? as usize,
        ssm_inner_size: u("ssm.inner_size")? as usize,
        indexer_heads: u("attention.indexer.head_count").unwrap_or(0) as usize,
        indexer_head_dim: u("attention.indexer.key_length").unwrap_or(0) as usize,
        indexer_top_k: u("attention.indexer.top_k").unwrap_or(0) as usize,
        compress_ratios: arr_i32("qwen4exp.attention.compress_ratios"),
        hc_count: u("hyper_connection.count")? as usize,
        hc_low_rank: u("hyper_connection.low_rank")? as usize,
        ple_layers: arr_i64("qwen4exp.ple.layers"),
        ple_ngram_size: u("ple.ngram_size").unwrap_or(3) as usize,
        ple_heads_per_ngram: u("ple.heads_per_ngram").unwrap_or(0) as usize,
        ple_conv_kernel: u("ple.conv_kernel").unwrap_or(0) as usize,
        ple_layer_multipliers: arr_u64("qwen4exp.ple.layer_multipliers"),
        ple_head_offsets: arr_u64("qwen4exp.ple.head_offsets"),
        ple_head_vocab_sizes: arr_u64("qwen4exp.ple.head_vocab_sizes"),
        ple_input_dim: u("embedding_length_per_layer_input").unwrap_or(0) as usize,
        vocab: emb.dims[1] as usize,
    })
}

fn classify(name: &str) -> (Disposition, &'static str) {
    // MTP drafter block (bartowski inlines it as blk.40.nextn.*; the
    // official repo ships it as a separate file) and the vision tower are
    // outside the text-first port.
    if name.contains(".nextn.") || name.starts_with("vis.") || name.contains(".vis.") {
        return (
            Disposition::Unsupported("MTP drafter / vision tower — out of scope for the text-first port"),
            "mtp/vision",
        );
    }
    match name {
        "per_layer_token_embd.weight" => {
            (Disposition::LazyHost, "PLE n-gram table — host-resident by design (Q4-B)")
        }
        "token_embd.weight" => (Disposition::Load, "token embedding"),
        "output.weight" => (Disposition::Load, "lm head (untied)"),
        "output_hc_up.weight" | "output_hc_norm.weight" | "output_hc_down.weight" => {
            (Disposition::Load, "final hyper-connection fold")
        }
        _ => {
            if name.contains(".ssm_") || name.contains(".attn_qkv_gate.") {
                (Disposition::Load, "Gated DeltaNet layer (Q4-C)")
            } else if name.contains(".indexer.") {
                (Disposition::Load, "sparse-attention lightning indexer (Q4-C)")
            } else if name.contains(".ple_") {
                (Disposition::Load, "PLE support (Q4-B)")
            } else if name.contains(".hc_") {
                (Disposition::Load, "hyper-connection (Q4-B/C)")
            } else if name.contains("_exps.") || name.contains("_shexp.") || name.contains("ffn_gate_inp") {
                (Disposition::Load, "MoE experts / router (Q4-C)")
            } else if name.contains(".attn_") {
                (Disposition::Load, "full-attention layer (Q4-C)")
            } else {
                (
                    Disposition::Unsupported("unrecognized tensor name — not in the qwen4exp inventory"),
                    "unknown",
                )
            }
        }
    }
}

/// Build the full load plan: every tensor in the (merged) header is
/// accounted for exactly once.
pub fn build_plan(hdr: &TypedHeader) -> Result<Qwen4LoadPlan, String> {
    let cfg = parse_config(hdr)?;
    if cfg.recurrent_layers.len() != cfg.layers {
        return Err(format!(
            "qwen4exp: recurrent_layers has {} entries for {} layers",
            cfg.recurrent_layers.len(),
            cfg.layers
        ));
    }
    let mut tensors = Vec::with_capacity(hdr.tensors.len());
    let (mut total, mut load, mut lazy, mut unsup) = (0u64, 0u64, 0u64, 0u64);
    for t in &hdr.tensors {
        let nelem: u64 = t.dims.iter().product();
        let bytes = dtype_byte_len(t.dtype, nelem).ok_or_else(|| {
            format!(
                "qwen4exp: tensor '{}' has unaccountable dtype {} ({})",
                t.name,
                t.dtype,
                dtype_name(t.dtype)
            )
        })?;
        let (disposition, note) = classify(&t.name);
        match disposition {
            Disposition::Load => load += bytes as u64,
            Disposition::LazyHost => lazy += bytes as u64,
            Disposition::Unsupported(_) => unsup += bytes as u64,
        }
        total += bytes as u64;
        tensors.push(TensorDisposition {
            name: t.name.clone(),
            dims: t.dims.clone(),
            dtype: t.dtype,
            bytes,
            disposition,
            note,
        });
    }
    let n_recurrent = cfg.recurrent_layers.iter().filter(|&&r| r).count();
    let n_full = cfg.layers - n_recurrent;
    let forward_gaps = vec![
        format!(
            "Gated DeltaNet recurrent layers ({n_recurrent} of {}): ssm_conv1d/ssm_a/ssm_dt/ssm_beta_alpha/ssm_norm/ssm_out + attn_qkv_gate have no GGUF graph driver (kernels exist in core.rs from the Qwen3.5 line; wiring is Q4-C)",
            cfg.layers
        ),
        format!(
            "sparse full attention ({n_full} layers): lightning indexer ({} heads x {}, compress ratios per layer, top-k {}) selection + partial rotary {}/{} with mrope sections {:?} not implemented (Q4-C)",
            cfg.indexer_heads, cfg.indexer_head_dim, cfg.indexer_top_k, cfg.rope_dim, cfg.head_dim, cfg.rope_sections
        ),
        format!(
            "PLE injection at layers {:?}: trigram (n={}) hashing over the per-layer table ({} heads, multipliers {:?}), conv-{} and ple_* support tensors parsed but not executed (Q4-B)",
            cfg.ple_layers, cfg.ple_ngram_size, cfg.ple_head_vocab_sizes.len(), cfg.ple_layer_multipliers, cfg.ple_conv_kernel
        ),
        format!(
            "hyper-connections: {}-wide residual streams with low-rank {} up/norm per sub-layer; the graph driver is single-stream today (Q4-B/C)",
            cfg.hc_count, cfg.hc_low_rank
        ),
        format!(
            "shared-expert MoE: ffn_*_shexp stacks ({} experts, top-{}, shared ff {}) — detect_moe currently refuses shared experts; rides the MoE milestone (Q4-C)",
            cfg.expert_count, cfg.expert_used, cfg.shared_expert_ff
        ),
    ];
    Ok(Qwen4LoadPlan {
        cfg,
        tensors,
        forward_gaps,
        total_bytes: total,
        load_bytes: load,
        lazy_bytes: lazy,
        unsupported_bytes: unsup,
    })
}

/// The admission report that replaces the generic refusal for qwen4exp.
pub fn admission_message(plan: &Qwen4LoadPlan) -> String {
    let n = plan.tensors.len();
    let n_load = plan.tensors.iter().filter(|t| t.disposition == Disposition::Load).count();
    let n_lazy = plan.tensors.iter().filter(|t| t.disposition == Disposition::LazyHost).count();
    let n_unsup = plan.tensors.iter().filter(|t| matches!(t.disposition, Disposition::Unsupported(_))).count();
    let mut s = format!(
        "qwen4exp loader admission OK (Q4-A): {n} tensors accounted for ({n_load} load, {n_lazy} lazy-host, {n_unsup} unsupported), {:.2} GB total. Forward execution is not implemented yet; missing pieces:\n",
        plan.total_bytes as f64 / 1e9
    );
    for (i, g) in plan.forward_gaps.iter().enumerate() {
        s.push_str(&format!("  {}. {g}\n", i + 1));
    }
    s.push_str("Generation lands with milestones Q4-B/Q4-C.");
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::SplitSet;

    /// Plan over the real official split headers (env-gated like the
    /// gguf-level parse test).
    #[test]
    fn official_q2k_plan_accounts_every_tensor() {
        let Ok(dir) = std::env::var("UNDERKEEL_QWEN4_SPLITDIR") else { return };
        let first = std::path::Path::new(&dir).join("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf");
        let set = SplitSet::open(&first).unwrap().unwrap();
        let (merged, _) = set.merged_header().unwrap();
        let plan = build_plan(&merged).unwrap();
        assert_eq!(plan.tensors.len(), 882);
        assert_eq!(plan.cfg.layers, 40);
        assert_eq!(plan.cfg.recurrent_layers.iter().filter(|&&r| r).count(), 30);
        assert_eq!(plan.cfg.expert_count, 256);
        assert_eq!(plan.cfg.expert_used, 8);
        // No tensor may fall into the unknown bucket.
        let unknown: Vec<_> = plan
            .tensors
            .iter()
            .filter(|t| t.note == "unknown")
            .map(|t| t.name.clone())
            .collect();
        assert!(unknown.is_empty(), "unclassified tensors: {unknown:?}");
        let ple = plan.tensors.iter().find(|t| t.name == "per_layer_token_embd.weight").unwrap();
        assert_eq!(ple.disposition, Disposition::LazyHost);
        assert_eq!(ple.dtype, 20); // IQ4_NL in the official Q2_K build
        // [128, 160003584] = 20.48B elements at 18 B / 32 el.
        assert_eq!(ple.bytes, 11_520_258_048);
        // PLE head tables survived the typed parse (u64 arrays).
        assert_eq!(plan.cfg.ple_head_vocab_sizes.len(), 16);
        assert_eq!(plan.cfg.ple_layer_multipliers.len(), 3);
        assert_eq!(plan.forward_gaps.len(), 5);
        let msg = admission_message(&plan);
        assert!(msg.contains("882 tensors accounted for"));
    }

    /// The bartowski single file (control case): same plan machinery over
    /// a non-split header, incl. its inlined MTP block classified
    /// Unsupported. Env-gated on UNDERKEEL_QWEN4_BART_HEADER (a header
    /// prefix of the file is enough — parse only reads the directory).
    #[test]
    fn bartowski_single_file_plan() {
        let Ok(path) = std::env::var("UNDERKEEL_QWEN4_BART_HEADER") else { return };
        let mut f = std::fs::File::open(&path).unwrap();
        let hdr = crate::gguf::parse_typed(&mut f).unwrap();
        let plan = build_plan(&hdr).unwrap();
        assert_eq!(plan.tensors.len(), 912);
        let nextn: Vec<_> = plan
            .tensors
            .iter()
            .filter(|t| t.name.contains(".nextn."))
            .collect();
        assert!(!nextn.is_empty());
        assert!(nextn.iter().all(|t| matches!(t.disposition, Disposition::Unsupported(_))));
        let ple = plan.tensors.iter().find(|t| t.name == "per_layer_token_embd.weight").unwrap();
        assert_eq!(ple.dtype, 2); // bartowski stores the PLE table as Q4_0
    }
}
