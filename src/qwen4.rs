//! Qwen4 (GGUF architecture `qwen4exp`) loader gates. Milestone Q4-A of the
//! Qwen4 support program: admission before execution.
//!
//! Qwen4 is not a Qwen3 variant. Its 40 layers repeat a pattern of 3 Gated
//! DeltaNet linear-attention layers and 1 sparse full-attention layer (with a
//! lightning indexer), every layer carries an MoE block (256 experts, top 8,
//! plus a shared expert) and hyper-connection residual plumbing, and a
//! per-layer n-gram embedding (PLE) table of about 20.5B parameters feeds one
//! layer. Before this milestone the loader refused the architecture with a
//! generic "missing standard attention/FFN tensors" message that named none
//! of this.
//!
//! What lives here, and only here:
//!   1. `Qwen4Config`: the full `qwen4exp.*` metadata dialect parsed into a
//!      typed config, with errors that name the offending key.
//!   2. `expected_tensors` / `build_inventory`: the exact tensor set the
//!      config implies, compared against the file (or split shard set) so a
//!      load attempt reports precisely which tensors are present, missing,
//!      dimension-mismatched, or unexpected.
//!   3. `check_tokenizer`: the tokenizer gate (gpt2 BPE vocab, `qwen4`
//!      pre-tokenizer; the encode side lives in `tokenizer.rs`).
//!   4. The named forward gate: when all three pass, loading stops at
//!      `forward_gate_message` instead of the old generic refusal. The
//!      forward pass itself is milestone Q4-C and is NOT implemented here.

use crate::gguf::{TensorInfo, TypedHeader, Value};
use std::path::{Path, PathBuf};

pub const ARCH: &str = "qwen4exp";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention (recurrent state, no KV cache).
    DeltaNet,
    /// Sparse full attention with the lightning indexer.
    SparseAttention,
}

/// Typed `qwen4exp.*` configuration. Every field comes from a named metadata
/// key; `from_header` fails with the key name when a required key is absent,
/// mistyped, or inconsistent with the rest of the dialect.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub layers: usize,
    pub hidden: usize,
    pub context_length: usize,
    pub vocab: usize,
    // Attention (sparse full-attention layers).
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rms_eps: f32,
    /// Per-layer pattern: true = Gated DeltaNet (recurrent), false = sparse
    /// full attention. Length must equal `layers`.
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,
    /// Per-layer indexer compression ratios; 0 on recurrent layers, the
    /// compression factor on full-attention layers. Length equals `layers`.
    pub compress_ratios: Vec<u32>,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    // Gated DeltaNet (SSM block).
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    // MoE (every layer, plus a shared expert).
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_feed_forward_length: usize,
    pub expert_shared_feed_forward_length: usize,
    // Per-layer n-gram embeddings (PLE).
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_layers: Vec<usize>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_layer_multipliers: Vec<u64>,
    /// `qwen4exp.embedding_length_per_layer_input`: width of one PLE row.
    pub ple_embed_dim: usize,
    pub ple_eos_token_id: Option<u32>,
    // Hyper-connections.
    pub hyper_connection_count: usize,
    pub hyper_connection_low_rank: usize,
    // Rotary (partial: only `rope_dimension_count` of `key_length` rotates).
    pub rope_dimension_count: usize,
    pub rope_dimension_sections: Vec<u32>,
    pub rope_freq_base: f64,
}

impl Qwen4Config {
    pub fn layer_kind(&self, layer: usize) -> LayerKind {
        if self.recurrent_layers[layer] {
            LayerKind::DeltaNet
        } else {
            LayerKind::SparseAttention
        }
    }
    pub fn recurrent_count(&self) -> usize {
        self.recurrent_layers.iter().filter(|r| **r).count()
    }
    pub fn full_attention_count(&self) -> usize {
        self.layers - self.recurrent_count()
    }
    /// Width of the hyper-connection residual stream (hc_count streams of
    /// `hidden`, concatenated).
    pub fn hc_width(&self) -> usize {
        self.hidden * self.hyper_connection_count
    }
    /// Total key width inside one DeltaNet layer (group_count * state_size).
    pub fn ssm_key_total(&self) -> usize {
        self.ssm_group_count * self.ssm_state_size
    }
    /// Number of PLE n-gram tables (one per head per n-gram order above 1).
    pub fn ple_table_count(&self) -> usize {
        self.ple_head_vocab_sizes.len()
    }
    /// Total rows across all PLE tables (the second dim of
    /// `per_layer_token_embd.weight`).
    pub fn ple_total_rows(&self) -> u64 {
        match (self.ple_head_offsets.last(), self.ple_head_vocab_sizes.last()) {
            (Some(o), Some(s)) => o + s,
            _ => 0,
        }
    }
    /// Rows the PLE tensor carries when the converter pads each head table
    /// up to a multiple of 64 rows. The official ggml-org conversion does
    /// this (verified 2026-12-04 against the real Q2_K file: the 16 head
    /// sizes' per-head 64-row padding sums to exactly the 498 extra rows
    /// its `per_layer_token_embd.weight` carries over the logical total),
    /// while the trial lane's mini fixture packs its tables unpadded. The
    /// inventory accepts either exact total; Q4-C must determine which
    /// layout a given file uses before trusting offset addressing.
    pub fn ple_padded_rows(&self) -> u64 {
        self.ple_head_vocab_sizes
            .iter()
            .map(|s| s.div_ceil(64) * 64)
            .sum()
    }
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::U8(_) | Value::U16(_) | Value::U32(_) | Value::U64(_) => "an unsigned integer",
        Value::I8(_) | Value::I16(_) | Value::I32(_) | Value::I64(_) => "a signed integer",
        Value::F32(_) | Value::F64(_) => "a float",
        Value::Bool(_) => "a bool",
        Value::Str(_) => "a string",
        Value::ArrU32(_) | Value::ArrI32(_) | Value::ArrI64(_) | Value::ArrU64(_) => "an integer array",
        Value::ArrF64(_) => "a float array",
        Value::ArrBool(_) => "a bool array",
        Value::ArrStr(_) => "a string array",
    }
}

fn as_u64_vec(v: &Value) -> Option<Vec<u64>> {
    match v {
        Value::ArrU64(a) => Some(a.clone()),
        Value::ArrU32(a) => Some(a.iter().map(|x| *x as u64).collect()),
        Value::ArrI32(a) => Some(a.iter().map(|x| *x as u64).collect()),
        Value::ArrI64(a) => Some(a.iter().map(|x| *x as u64).collect()),
        _ => None,
    }
}

impl Qwen4Config {
    pub fn from_header(hdr: &TypedHeader) -> Result<Qwen4Config, String> {
        let arch = hdr
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != ARCH {
            return Err(format!(
                "qwen4exp config: general.architecture is '{arch}', not '{ARCH}'"
            ));
        }
        let get = |suffix: &str| hdr.get(&format!("{ARCH}.{suffix}"));
        let req_u64 = |suffix: &str| -> Result<u64, String> {
            match get(suffix) {
                None => Err(format!(
                    "qwen4exp config: missing required metadata key '{ARCH}.{suffix}'"
                )),
                Some(v) => v.as_u64().ok_or_else(|| {
                    format!(
                        "qwen4exp config: metadata key '{ARCH}.{suffix}' must be an integer, found {}",
                        kind_of(v)
                    )
                }),
            }
        };
        let req_usize = |suffix: &str| -> Result<usize, String> {
            Ok(req_u64(suffix)? as usize)
        };
        let req_u64_vec = |suffix: &str| -> Result<Vec<u64>, String> {
            match get(suffix) {
                None => Err(format!(
                    "qwen4exp config: missing required metadata key '{ARCH}.{suffix}'"
                )),
                Some(v) => as_u64_vec(v).ok_or_else(|| {
                    format!(
                        "qwen4exp config: metadata key '{ARCH}.{suffix}' must be an integer array, found {}",
                        kind_of(v)
                    )
                }),
            }
        };

        let layers = req_usize("block_count")?;
        if layers == 0 {
            return Err("qwen4exp config: 'qwen4exp.block_count' is 0".to_string());
        }
        let hidden = req_usize("embedding_length")?;
        let context_length = req_usize("context_length")?;

        // Vocab comes from the tokenizer token table (its count survives the
        // typed parse as ArrStr(n)); the dialect has no vocab_size key.
        let vocab = match hdr.get("tokenizer.ggml.tokens") {
            Some(Value::ArrStr(n)) => *n,
            Some(v) => {
                return Err(format!(
                    "qwen4exp config: 'tokenizer.ggml.tokens' must be a string array, found {}",
                    kind_of(v)
                ))
            }
            None => {
                return Err(
                    "qwen4exp config: missing 'tokenizer.ggml.tokens' (needed for the vocab size)"
                        .to_string(),
                )
            }
        };
        if vocab == 0 {
            return Err("qwen4exp config: 'tokenizer.ggml.tokens' is empty".to_string());
        }

        let head_count = req_usize("attention.head_count")?;
        let head_count_kv = req_usize("attention.head_count_kv")?;
        let key_length = req_usize("attention.key_length")?;
        // `attention.value_length` is optional in the GGUF convention: when
        // the key is absent the value length equals the key length (the
        // trial lane's mini fixture omits it; the official file carries it
        // explicitly, equal to its key length). A file whose V projections
        // genuinely differ in width still fails the tensor inventory by
        // name, because the expected dims derive from this value.
        let value_length = match get("attention.value_length") {
            Some(v) => v.as_u64().ok_or_else(|| {
                format!(
                    "qwen4exp config: metadata key '{ARCH}.attention.value_length' must be an integer, found {}",
                    kind_of(v)
                )
            })? as usize,
            None => key_length,
        };
        let rms_eps = match get("attention.layer_norm_rms_epsilon") {
            Some(v) => v.as_f64().ok_or_else(|| {
                format!(
                    "qwen4exp config: metadata key '{ARCH}.attention.layer_norm_rms_epsilon' must be a float, found {}",
                    kind_of(v)
                )
            })? as f32,
            None => {
                return Err(format!(
                    "qwen4exp config: missing required metadata key '{ARCH}.attention.layer_norm_rms_epsilon'"
                ))
            }
        };

        let recurrent_layers = match get("attention.recurrent_layers") {
            None => {
                return Err(format!(
                    "qwen4exp config: missing required metadata key '{ARCH}.attention.recurrent_layers'"
                ))
            }
            Some(Value::ArrBool(a)) => a.clone(),
            Some(v) => {
                return Err(format!(
                    "qwen4exp config: metadata key '{ARCH}.attention.recurrent_layers' must be a bool array, found {}",
                    kind_of(v)
                ))
            }
        };
        if recurrent_layers.len() != layers {
            return Err(format!(
                "qwen4exp config: '{ARCH}.attention.recurrent_layers' has {} entries but '{ARCH}.block_count' is {layers}",
                recurrent_layers.len()
            ));
        }
        let full_attention_interval = req_usize("full_attention_interval")?;
        if full_attention_interval == 0 {
            return Err(format!(
                "qwen4exp config: '{ARCH}.full_attention_interval' is 0"
            ));
        }
        for (i, rec) in recurrent_layers.iter().enumerate() {
            let expect_full = (i + 1) % full_attention_interval == 0;
            if *rec == expect_full {
                return Err(format!(
                    "qwen4exp config: layer {i} contradicts the layer pattern: \
                     '{ARCH}.attention.recurrent_layers' marks it {} but \
                     '{ARCH}.full_attention_interval' = {full_attention_interval} implies {}",
                    if *rec { "recurrent (DeltaNet)" } else { "full attention" },
                    if expect_full { "full attention" } else { "recurrent (DeltaNet)" },
                ));
            }
        }
        let compress_ratios: Vec<u32> = req_u64_vec("attention.compress_ratios")?
            .into_iter()
            .map(|x| x as u32)
            .collect();
        if compress_ratios.len() != layers {
            return Err(format!(
                "qwen4exp config: '{ARCH}.attention.compress_ratios' has {} entries but '{ARCH}.block_count' is {layers}",
                compress_ratios.len()
            ));
        }
        for (i, (rec, ratio)) in recurrent_layers.iter().zip(&compress_ratios).enumerate() {
            if *rec && *ratio != 0 {
                return Err(format!(
                    "qwen4exp config: layer {i} is recurrent but '{ARCH}.attention.compress_ratios' is {ratio} there (must be 0 on DeltaNet layers)"
                ));
            }
            if !*rec && *ratio == 0 {
                return Err(format!(
                    "qwen4exp config: layer {i} is a full-attention layer but '{ARCH}.attention.compress_ratios' is 0 there (the indexer needs a compression ratio)"
                ));
            }
        }

        let indexer_head_count = req_usize("attention.indexer.head_count")?;
        let indexer_key_length = req_usize("attention.indexer.key_length")?;
        let indexer_top_k = req_usize("attention.indexer.top_k")?;

        let ssm_conv_kernel = req_usize("ssm.conv_kernel")?;
        let ssm_group_count = req_usize("ssm.group_count")?;
        let ssm_inner_size = req_usize("ssm.inner_size")?;
        let ssm_state_size = req_usize("ssm.state_size")?;
        let ssm_time_step_rank = req_usize("ssm.time_step_rank")?;
        if ssm_inner_size != ssm_time_step_rank * ssm_state_size {
            return Err(format!(
                "qwen4exp config: '{ARCH}.ssm.inner_size' is {ssm_inner_size} but \
                 '{ARCH}.ssm.time_step_rank' * '{ARCH}.ssm.state_size' is {}",
                ssm_time_step_rank * ssm_state_size
            ));
        }

        let expert_count = req_usize("expert_count")?;
        let expert_used_count = req_usize("expert_used_count")?;
        if expert_used_count == 0 || expert_used_count > expert_count {
            return Err(format!(
                "qwen4exp config: '{ARCH}.expert_used_count' is {expert_used_count}, outside 1..={expert_count} ('{ARCH}.expert_count')"
            ));
        }
        let expert_feed_forward_length = req_usize("expert_feed_forward_length")?;
        let expert_shared_feed_forward_length = req_usize("expert_shared_feed_forward_length")?;

        let ple_ngram_size = req_usize("ple.ngram_size")?;
        if ple_ngram_size < 2 {
            return Err(format!(
                "qwen4exp config: '{ARCH}.ple.ngram_size' is {ple_ngram_size} (must be at least 2)"
            ));
        }
        let ple_heads_per_ngram = req_usize("ple.heads_per_ngram")?;
        let ple_conv_kernel = req_usize("ple.conv_kernel")?;
        let ple_layers: Vec<usize> = req_u64_vec("ple.layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        if ple_layers.is_empty() {
            return Err(format!(
                "qwen4exp config: '{ARCH}.ple.layers' is empty (the dialect always names at least one PLE layer)"
            ));
        }
        for l in &ple_layers {
            if *l >= layers {
                return Err(format!(
                    "qwen4exp config: '{ARCH}.ple.layers' names layer {l} but '{ARCH}.block_count' is {layers}"
                ));
            }
        }
        let ple_head_vocab_sizes = req_u64_vec("ple.head_vocab_sizes")?;
        let ple_head_offsets = req_u64_vec("ple.head_offsets")?;
        let expect_tables = ple_heads_per_ngram * (ple_ngram_size - 1);
        if ple_head_vocab_sizes.len() != expect_tables {
            return Err(format!(
                "qwen4exp config: '{ARCH}.ple.head_vocab_sizes' has {} entries but \
                 '{ARCH}.ple.heads_per_ngram' * ('{ARCH}.ple.ngram_size' - 1) is {expect_tables}",
                ple_head_vocab_sizes.len()
            ));
        }
        if ple_head_offsets.len() != ple_head_vocab_sizes.len() {
            return Err(format!(
                "qwen4exp config: '{ARCH}.ple.head_offsets' has {} entries but '{ARCH}.ple.head_vocab_sizes' has {}",
                ple_head_offsets.len(),
                ple_head_vocab_sizes.len()
            ));
        }
        for w in ple_head_offsets.windows(2) {
            if w[1] <= w[0] {
                return Err(format!(
                    "qwen4exp config: '{ARCH}.ple.head_offsets' is not strictly increasing ({} then {})",
                    w[0], w[1]
                ));
            }
        }
        for k in 0..ple_head_offsets.len() - 1 {
            if ple_head_offsets[k] + ple_head_vocab_sizes[k] > ple_head_offsets[k + 1] {
                return Err(format!(
                    "qwen4exp config: PLE table {k} (offset {} + size {}) overruns the next table's offset {}",
                    ple_head_offsets[k],
                    ple_head_vocab_sizes[k],
                    ple_head_offsets[k + 1]
                ));
            }
        }
        let ple_layer_multipliers = req_u64_vec("ple.layer_multipliers")?;
        if ple_layer_multipliers.len() != ple_ngram_size {
            return Err(format!(
                "qwen4exp config: '{ARCH}.ple.layer_multipliers' has {} entries but '{ARCH}.ple.ngram_size' is {ple_ngram_size}",
                ple_layer_multipliers.len()
            ));
        }
        let ple_embed_dim = req_usize("embedding_length_per_layer_input")?;
        let ple_eos_token_id = get("ple.eos_token_id")
            .and_then(|v| v.as_u64())
            .map(|x| x as u32);

        let hyper_connection_count = req_usize("hyper_connection.count")?;
        if hyper_connection_count == 0 {
            return Err(format!(
                "qwen4exp config: '{ARCH}.hyper_connection.count' is 0"
            ));
        }
        let hyper_connection_low_rank = req_usize("hyper_connection.low_rank")?;

        let rope_dimension_count = req_usize("rope.dimension_count")?;
        let rope_dimension_sections: Vec<u32> = match get("rope.dimension_sections") {
            Some(v) => as_u64_vec(v)
                .ok_or_else(|| {
                    format!(
                        "qwen4exp config: metadata key '{ARCH}.rope.dimension_sections' must be an integer array, found {}",
                        kind_of(v)
                    )
                })?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
            None => Vec::new(),
        };
        if !rope_dimension_sections.is_empty() && rope_dimension_sections.len() != 4 {
            return Err(format!(
                "qwen4exp config: '{ARCH}.rope.dimension_sections' has {} entries (mrope always carries 4)",
                rope_dimension_sections.len()
            ));
        }
        let rope_freq_base = match get("rope.freq_base") {
            Some(v) => v.as_f64().ok_or_else(|| {
                format!(
                    "qwen4exp config: metadata key '{ARCH}.rope.freq_base' must be a float, found {}",
                    kind_of(v)
                )
            })?,
            None => {
                return Err(format!(
                    "qwen4exp config: missing required metadata key '{ARCH}.rope.freq_base'"
                ))
            }
        };

        Ok(Qwen4Config {
            layers,
            hidden,
            context_length,
            vocab,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            rms_eps,
            recurrent_layers,
            full_attention_interval,
            compress_ratios,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            ssm_conv_kernel,
            ssm_group_count,
            ssm_inner_size,
            ssm_state_size,
            ssm_time_step_rank,
            expert_count,
            expert_used_count,
            expert_feed_forward_length,
            expert_shared_feed_forward_length,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_layers,
            ple_head_vocab_sizes,
            ple_head_offsets,
            ple_layer_multipliers,
            ple_embed_dim,
            ple_eos_token_id,
            hyper_connection_count,
            hyper_connection_low_rank,
            rope_dimension_count,
            rope_dimension_sections,
            rope_freq_base,
        })
    }
}

// ---------------------------------------------------------------------------
// Tensor inventory
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorClass {
    Global,
    /// Present in every layer: hyper-connection plumbing plus the MoE block.
    LayerCommon,
    /// Gated DeltaNet layers only.
    DeltaNet,
    /// Sparse full-attention layers only (attention plus lightning indexer).
    SparseAttention,
    /// The PLE support tensors, on the layers named by `ple.layers`.
    Ple,
}

#[derive(Debug, Clone)]
pub struct ExpectedTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub class: TensorClass,
}

/// The exact tensor set a `qwen4exp` file with this config must carry, with
/// the dimensions the config implies. Derived from the architecture, and
/// verified name-for-name and dim-for-dim against the official
/// ggml-org Q2_K file (882 tensors) and the trial lane's mini fixture
/// (99 tensors) before this code was written.
pub fn expected_tensors(cfg: &Qwen4Config) -> Vec<ExpectedTensor> {
    let h = cfg.hidden as u64;
    let hcw = cfg.hc_width() as u64;
    let lr = cfg.hyper_connection_low_rank as u64;
    let hc = cfg.hyper_connection_count as u64;
    let vocab = cfg.vocab as u64;
    let mut out: Vec<ExpectedTensor> = Vec::new();
    let mut add = |name: String, dims: Vec<u64>, class: TensorClass| {
        out.push(ExpectedTensor { name, dims, class });
    };

    add("token_embd.weight".into(), vec![h, vocab], TensorClass::Global);
    add("output.weight".into(), vec![h, vocab], TensorClass::Global);
    add("output_hc_up.weight".into(), vec![lr, hcw], TensorClass::Global);
    add("output_hc_down.weight".into(), vec![hcw, lr], TensorClass::Global);
    add("output_hc_norm.weight".into(), vec![hcw], TensorClass::Global);
    add(
        "per_layer_token_embd.weight".into(),
        vec![cfg.ple_embed_dim as u64, cfg.ple_total_rows()],
        TensorClass::Global,
    );

    let key_total = cfg.ssm_key_total() as u64;
    let inner = cfg.ssm_inner_size as u64;
    for i in 0..cfg.layers {
        let p = format!("blk.{i}.");
        let common = TensorClass::LayerCommon;
        add(format!("{p}hc_attn_up.weight"), vec![lr, hcw], common);
        add(format!("{p}hc_attn_norm.weight"), vec![hcw], common);
        add(format!("{p}hc_attn_down_inject.weight"), vec![hcw, lr + hc], common);
        add(format!("{p}hc_ffn_up.weight"), vec![lr, hcw], common);
        add(format!("{p}hc_ffn_norm.weight"), vec![hcw], common);
        add(format!("{p}hc_ffn_down_inject.weight"), vec![hcw, lr + hc], common);
        add(
            format!("{p}ffn_gate_inp.weight"),
            vec![h, cfg.expert_count as u64],
            common,
        );
        add(
            format!("{p}ffn_gate_exps.weight"),
            vec![h, cfg.expert_feed_forward_length as u64, cfg.expert_count as u64],
            common,
        );
        add(
            format!("{p}ffn_up_exps.weight"),
            vec![h, cfg.expert_feed_forward_length as u64, cfg.expert_count as u64],
            common,
        );
        add(
            format!("{p}ffn_down_exps.weight"),
            vec![cfg.expert_feed_forward_length as u64, h, cfg.expert_count as u64],
            common,
        );
        add(
            format!("{p}ffn_gate_shexp.weight"),
            vec![h, cfg.expert_shared_feed_forward_length as u64],
            common,
        );
        add(
            format!("{p}ffn_up_shexp.weight"),
            vec![h, cfg.expert_shared_feed_forward_length as u64],
            common,
        );
        add(
            format!("{p}ffn_down_shexp.weight"),
            vec![cfg.expert_shared_feed_forward_length as u64, h],
            common,
        );
        add(format!("{p}ffn_gate_inp_shexp.weight"), vec![h], common);

        match cfg.layer_kind(i) {
            LayerKind::DeltaNet => {
                let d = TensorClass::DeltaNet;
                add(
                    format!("{p}attn_qkv_gate.weight"),
                    vec![h, 2 * key_total + 2 * inner],
                    d,
                );
                add(
                    format!("{p}ssm_conv1d.weight"),
                    vec![cfg.ssm_conv_kernel as u64, 2 * key_total + inner],
                    d,
                );
                add(format!("{p}ssm_a"), vec![cfg.ssm_time_step_rank as u64], d);
                add(format!("{p}ssm_dt.bias"), vec![cfg.ssm_time_step_rank as u64], d);
                add(
                    format!("{p}ssm_beta_alpha.weight"),
                    vec![h, 2 * cfg.ssm_time_step_rank as u64],
                    d,
                );
                add(format!("{p}ssm_norm.weight"), vec![cfg.ssm_state_size as u64], d);
                add(format!("{p}ssm_out.weight"), vec![inner, h], d);
            }
            LayerKind::SparseAttention => {
                let a = TensorClass::SparseAttention;
                let qdim = (cfg.head_count * cfg.key_length) as u64;
                add(format!("{p}attn_q.weight"), vec![h, 2 * qdim], a);
                add(
                    format!("{p}attn_k.weight"),
                    vec![h, (cfg.head_count_kv * cfg.key_length) as u64],
                    a,
                );
                add(
                    format!("{p}attn_v.weight"),
                    vec![h, (cfg.head_count_kv * cfg.value_length) as u64],
                    a,
                );
                add(format!("{p}attn_q_norm.weight"), vec![cfg.key_length as u64], a);
                add(format!("{p}attn_k_norm.weight"), vec![cfg.key_length as u64], a);
                add(format!("{p}attn_output.weight"), vec![qdim, h], a);
                add(
                    format!("{p}indexer.q_proj.weight"),
                    vec![h, (cfg.indexer_head_count * cfg.indexer_key_length) as u64],
                    a,
                );
                add(
                    format!("{p}indexer.q_norm.weight"),
                    vec![cfg.indexer_key_length as u64],
                    a,
                );
                add(
                    format!("{p}indexer.k_proj.weight"),
                    vec![h, cfg.indexer_key_length as u64],
                    a,
                );
                add(
                    format!("{p}indexer.k_norm.weight"),
                    vec![cfg.indexer_key_length as u64],
                    a,
                );
            }
        }

        if cfg.ple_layers.contains(&i) {
            let pl = TensorClass::Ple;
            add(format!("{p}ple_key.weight"), vec![h, hcw], pl);
            add(format!("{p}ple_value.weight"), vec![h, h], pl);
            add(
                format!("{p}ple_conv1d.weight"),
                vec![cfg.ple_conv_kernel as u64, hcw],
                pl,
            );
            add(format!("{p}ple_norm_key.weight"), vec![hcw], pl);
            add(format!("{p}ple_norm_query.weight"), vec![hcw], pl);
            add(format!("{p}ple_norm_conv.weight"), vec![hcw], pl);
        }
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct TensorInventory {
    pub expected: usize,
    pub present: usize,
    pub missing: Vec<String>,
    /// (name, expected dims, actual dims)
    pub dim_mismatches: Vec<(String, Vec<u64>, Vec<u64>)>,
    pub unexpected: Vec<String>,
}

impl TensorInventory {
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty() && self.dim_mismatches.is_empty() && self.unexpected.is_empty()
    }

    /// One-line-per-problem report, naming every offending tensor.
    pub fn problems(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if !self.missing.is_empty() {
            parts.push(format!(
                "{} expected tensors missing [{}]",
                self.missing.len(),
                self.missing.join(", ")
            ));
        }
        if !self.dim_mismatches.is_empty() {
            let list: Vec<String> = self
                .dim_mismatches
                .iter()
                .map(|(n, e, a)| format!("{n}: expected {e:?}, found {a:?}"))
                .collect();
            parts.push(format!(
                "{} dimension mismatches [{}]",
                list.len(),
                list.join("; ")
            ));
        }
        if !self.unexpected.is_empty() {
            parts.push(format!(
                "{} unexpected tensors [{}]",
                self.unexpected.len(),
                self.unexpected.join(", ")
            ));
        }
        parts.join("; ")
    }
}

pub fn build_inventory(cfg: &Qwen4Config, tensors: &[TensorInfo]) -> TensorInventory {
    let expected = expected_tensors(cfg);
    let mut inv = TensorInventory {
        expected: expected.len(),
        ..Default::default()
    };
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for e in &expected {
        match tensors.iter().find(|t| t.name == e.name) {
            None => inv.missing.push(e.name.clone()),
            Some(t) => {
                seen.insert(t.name.as_str());
                // The PLE table is the one tensor whose row count depends
                // on the converter's packing: the logical total (offsets
                // and sizes) or the per-head 64-row padded total both
                // occur in real files, so either exact value passes. Any
                // other row count is still a named mismatch.
                let ple_packed_variant = e.name == "per_layer_token_embd.weight"
                    && t.dims.len() == 2
                    && t.dims[0] == e.dims[0]
                    && t.dims[1] == cfg.ple_padded_rows();
                if t.dims == e.dims || ple_packed_variant {
                    inv.present += 1;
                } else {
                    inv.dim_mismatches
                        .push((e.name.clone(), e.dims.clone(), t.dims.clone()));
                }
            }
        }
    }
    for t in tensors {
        if !seen.contains(t.name.as_str())
            && !expected.iter().any(|e| e.name == t.name)
        {
            inv.unexpected.push(t.name.clone());
        }
    }
    inv.unexpected.sort();
    inv
}

// ---------------------------------------------------------------------------
// Tokenizer gate
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TokenizerGate {
    pub model: String,
    pub pre: String,
    pub vocab: usize,
    pub merges: usize,
    pub eos_token_id: u32,
}

/// The qwen4 tokenizer contract, checked from metadata alone:
///   * `tokenizer.ggml.model` is `gpt2` (a byte-level BPE vocab);
///   * `tokenizer.ggml.pre` is `qwen4`. llama.cpp maps that name to its
///     QWEN35 splitter (letter runs include Unicode combining marks) with
///     ignore_merges set, meaning a pre-tokenized piece that is itself a
///     vocab token is emitted whole and merges only segment pieces the
///     vocab does not contain. Underkeel's encode path already looks each
///     piece up in the vocab before falling back to merges, and
///     `tokenizer.rs` implements the QWEN35 split for this name; this gate
///     is what keeps a file with a different pre-tokenizer from silently
///     taking that path.
///   * the token table matches the config vocab, and an EOS id exists.
/// The merges table is deliberately NOT required: under ignore_merges
/// semantics it is only a fallback for out-of-vocab pieces.
pub fn check_tokenizer(hdr: &TypedHeader, vocab: usize) -> Result<TokenizerGate, String> {
    let model = match hdr.get("tokenizer.ggml.model") {
        Some(v) => v.as_str().ok_or_else(|| {
            format!(
                "qwen4exp tokenizer gate: 'tokenizer.ggml.model' must be a string, found {}",
                kind_of(v)
            )
        })?,
        None => {
            return Err(
                "qwen4exp tokenizer gate: missing 'tokenizer.ggml.model' (expected 'gpt2')"
                    .to_string(),
            )
        }
    };
    if model != "gpt2" {
        return Err(format!(
            "qwen4exp tokenizer gate: 'tokenizer.ggml.model' is '{model}', expected 'gpt2' (the qwen4 vocab is a byte-level BPE)"
        ));
    }
    let pre = match hdr.get("tokenizer.ggml.pre") {
        Some(v) => v.as_str().ok_or_else(|| {
            format!(
                "qwen4exp tokenizer gate: 'tokenizer.ggml.pre' must be a string, found {}",
                kind_of(v)
            )
        })?,
        None => {
            return Err(
                "qwen4exp tokenizer gate: missing 'tokenizer.ggml.pre' (expected 'qwen4'; without it the encode split is guesswork)"
                    .to_string(),
            )
        }
    };
    if pre != "qwen4" {
        return Err(format!(
            "qwen4exp tokenizer gate: 'tokenizer.ggml.pre' is '{pre}', expected 'qwen4' (the QWEN35 split implemented in tokenizer.rs)"
        ));
    }
    let merges = match hdr.get("tokenizer.ggml.merges") {
        Some(Value::ArrStr(n)) => *n,
        Some(v) => {
            return Err(format!(
                "qwen4exp tokenizer gate: 'tokenizer.ggml.merges' must be a string array, found {}",
                kind_of(v)
            ))
        }
        None => 0,
    };
    let eos_token_id = match hdr.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()) {
        Some(id) => id as u32,
        None => {
            return Err(
                "qwen4exp tokenizer gate: missing 'tokenizer.ggml.eos_token_id'".to_string(),
            )
        }
    };
    Ok(TokenizerGate {
        model: model.to_string(),
        pre: pre.to_string(),
        vocab,
        merges,
        eos_token_id,
    })
}

// ---------------------------------------------------------------------------
// Split-set tensor directory
// ---------------------------------------------------------------------------

/// The tensor directory for a possibly split GGUF. Single-file models return
/// the header's own tensors. For a split set (`split.count` above 1) the
/// sibling shard names are derived from the first file's name (the
/// `-00001-of-00003.gguf` pattern), each sibling's header is parsed, and the
/// directories are merged. This is directory merging only: no tensor bytes
/// are read, and byte routing across shards belongs to whichever milestone
/// first stages weights (Q4-B/Q4-C).
pub fn merged_tensor_infos(path: &Path, hdr: &TypedHeader) -> Result<Vec<TensorInfo>, String> {
    let count = hdr
        .get("split.count")
        .and_then(|v| v.as_u64())
        .unwrap_or(1);
    if count <= 1 {
        return Ok(hdr.tensors.clone());
    }
    let count = count as usize;
    let mut all: Vec<TensorInfo> = Vec::new();
    for idx in 0..count {
        if idx == 0 {
            all.extend(hdr.tensors.iter().cloned());
            continue;
        }
        let shard = split_sibling_path(path, idx, count)?;
        let mut f = std::fs::File::open(&shard).map_err(|e| {
            format!(
                "qwen4exp split set: cannot open shard {} of {} at {}: {e}",
                idx + 1,
                count,
                shard.display()
            )
        })?;
        let shdr = crate::gguf::parse_typed(&mut f).map_err(|e| {
            format!(
                "qwen4exp split set: cannot parse shard {} of {} at {}: {e}",
                idx + 1,
                count,
                shard.display()
            )
        })?;
        if let Some(no) = shdr.get("split.no").and_then(|v| v.as_u64()) {
            if no as usize != idx {
                return Err(format!(
                    "qwen4exp split set: {} declares split.no {no}, expected {idx}",
                    shard.display()
                ));
            }
        }
        all.extend(shdr.tensors.iter().cloned());
    }
    if let Some(total) = hdr.get("split.tensors.count").and_then(|v| v.as_u64()) {
        if all.len() as u64 != total {
            return Err(format!(
                "qwen4exp split set: merged directory holds {} tensors but 'split.tensors.count' declares {total} (a shard is missing or wrong)",
                all.len()
            ));
        }
    }
    Ok(all)
}

fn split_sibling_path(path: &Path, idx: usize, count: usize) -> Result<PathBuf, String> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("qwen4exp split set: bad file name {}", path.display()))?;
    // Pattern: <stem>-NNNNN-of-NNNNN.gguf with 1-based numbering.
    let bad = || {
        format!(
            "qwen4exp split set: file name '{name}' does not carry the -NNNNN-of-NNNNN split pattern"
        )
    };
    let stem = name.strip_suffix(".gguf").ok_or_else(bad)?;
    let (head, tail) = stem.rsplit_once("-of-").ok_or_else(bad)?;
    if tail.len() != 5 || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let (stem2, _num) = head.rsplit_once('-').ok_or_else(bad)?;
    if _num.len() != 5 || !_num.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let sibling = format!("{stem2}-{:05}-of-{:05}.gguf", idx + 1, count);
    Ok(path.with_file_name(sibling))
}

// ---------------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------------

/// Run all Q4-A gates over an already-merged tensor directory. `Ok` means
/// the file is a well-formed qwen4exp whose only remaining blocker is the
/// forward pass; `Err` is the precise gate failure to surface.
pub fn check_gates(
    hdr: &TypedHeader,
    tensors: &[TensorInfo],
) -> Result<(Qwen4Config, TensorInventory), String> {
    let cfg = Qwen4Config::from_header(hdr)?;
    check_tokenizer(hdr, cfg.vocab)?;
    let inv = build_inventory(&cfg, tensors);
    if !inv.is_complete() {
        return Err(format!(
            "qwen4exp tensor inventory failed: {}. The file does not match the qwen4exp layout its own metadata declares.",
            inv.problems()
        ));
    }
    Ok((cfg, inv))
}

pub fn check_gates_for_path(
    path: &Path,
    hdr: &TypedHeader,
) -> Result<(Qwen4Config, TensorInventory), String> {
    let tensors = merged_tensor_infos(path, hdr)?;
    check_gates(hdr, &tensors)
}

/// The message a load attempt surfaces when every Q4-A gate passes. This is
/// the named gate that replaces the old generic refusal: it states what was
/// verified and exactly which milestones still stand between here and a
/// runnable model.
pub fn forward_gate_message(cfg: &Qwen4Config, inv: &TensorInventory) -> String {
    format!(
        "qwen4exp loader admission (Q4-A): config parsed ({} layers: {} Gated DeltaNet + {} sparse attention, \
         {} experts top-{} plus a shared expert per layer, PLE with {} tables feeding layer(s) {:?}, \
         hyper-connections x{}), tokenizer gate passed (gpt2 BPE, pre 'qwen4'), and the tensor inventory is \
         complete ({} of {} expected tensors present, 0 missing, 0 unexpected). Loading stops here: the \
         qwen4exp forward pass is not implemented yet. Remaining work: PLE residency and injection (Q4-B), \
         then the forward pass itself (Q4-C: Gated DeltaNet wiring, sparse attention with the lightning \
         indexer, hyper-connection residual streams, shared-expert MoE).",
        cfg.layers,
        cfg.recurrent_count(),
        cfg.full_attention_count(),
        cfg.expert_count,
        cfg.expert_used_count,
        cfg.ple_table_count(),
        cfg.ple_layers,
        cfg.hyper_connection_count,
        inv.present,
        inv.expected,
    )
}

/// The full admission message for a load attempt on `path`: the precise gate
/// failure when a gate fails, the named forward gate when all gates pass.
pub fn admission_message(path: &Path, hdr: &TypedHeader) -> String {
    match check_gates_for_path(path, hdr) {
        Ok((cfg, inv)) => forward_gate_message(&cfg, &inv),
        Err(msg) => msg,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parse_typed;
    use std::io::Cursor;

    enum TestVal {
        Str(&'static str),
        U32(u32),
        F32(f32),
        BoolArr(Vec<bool>),
        U32Arr(Vec<u32>),
        U64Arr(Vec<u64>),
        StrArr(Vec<String>),
    }

    fn w_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn w_val(out: &mut Vec<u8>, v: &TestVal) {
        match v {
            TestVal::Str(s) => w_str(out, s),
            TestVal::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
            TestVal::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
            TestVal::BoolArr(a) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for b in a {
                    out.push(if *b { 1 } else { 0 });
                }
            }
            TestVal::U32Arr(a) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for x in a {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            TestVal::U64Arr(a) => {
                out.extend_from_slice(&10u32.to_le_bytes());
                out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for x in a {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            TestVal::StrArr(a) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for s in a {
                    w_str(out, s);
                }
            }
        }
    }

    fn val_type(v: &TestVal) -> u32 {
        match v {
            TestVal::Str(_) => 8,
            TestVal::U32(_) => 4,
            TestVal::F32(_) => 6,
            TestVal::BoolArr(_) | TestVal::U32Arr(_) | TestVal::U64Arr(_) | TestVal::StrArr(_) => 9,
        }
    }

    /// Serialize a GGUF v3 file with the given KVs and F32 tensors (zero data).
    fn write_gguf(kvs: &[(&str, TestVal)], tensors: &[(&str, Vec<u64>)]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            w_str(&mut out, k);
            out.extend_from_slice(&val_type(v).to_le_bytes());
            w_val(&mut out, v);
        }
        // Tensor infos with 32-byte-aligned offsets into the data section.
        let mut offset: u64 = 0;
        let mut offsets: Vec<u64> = Vec::new();
        for (_, dims) in tensors {
            offsets.push(offset);
            let n: u64 = dims.iter().product();
            offset += n * 4;
            offset = (offset + 31) / 32 * 32;
        }
        for (idx, (name, dims)) in tensors.iter().enumerate() {
            w_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offsets[idx].to_le_bytes());
        }
        while (out.len() as u64) % 32 != 0 {
            out.push(0);
        }
        // Tensor data: zeros, sized to the last tensor's end.
        let total: u64 = tensors
            .iter()
            .map(|(_, dims)| dims.iter().product::<u64>() * 4)
            .sum();
        out.extend(std::iter::repeat(0u8).take(total as usize));
        out
    }

    /// The mini dialect: the trial lane's mini-qwen4exp config, scaled down
    /// (4 layers, hidden 32, vocab 96). Its expected tensor count is 99,
    /// matching the independently generated mini fixture file.
    fn mini_kvs() -> Vec<(&'static str, TestVal)> {
        vec![
            ("general.architecture", TestVal::Str("qwen4exp")),
            ("general.name", TestVal::Str("qwen4exp-test-fixture")),
            ("qwen4exp.block_count", TestVal::U32(4)),
            ("qwen4exp.embedding_length", TestVal::U32(32)),
            ("qwen4exp.context_length", TestVal::U32(4096)),
            ("qwen4exp.attention.head_count", TestVal::U32(4)),
            ("qwen4exp.attention.head_count_kv", TestVal::U32(2)),
            ("qwen4exp.attention.key_length", TestVal::U32(16)),
            ("qwen4exp.attention.value_length", TestVal::U32(16)),
            ("qwen4exp.attention.layer_norm_rms_epsilon", TestVal::F32(1e-6)),
            (
                "qwen4exp.attention.recurrent_layers",
                TestVal::BoolArr(vec![true, true, true, false]),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                TestVal::U32Arr(vec![0, 0, 0, 4]),
            ),
            ("qwen4exp.full_attention_interval", TestVal::U32(4)),
            ("qwen4exp.attention.indexer.head_count", TestVal::U32(2)),
            ("qwen4exp.attention.indexer.key_length", TestVal::U32(8)),
            ("qwen4exp.attention.indexer.top_k", TestVal::U32(8)),
            ("qwen4exp.ssm.conv_kernel", TestVal::U32(4)),
            ("qwen4exp.ssm.group_count", TestVal::U32(2)),
            ("qwen4exp.ssm.inner_size", TestVal::U32(64)),
            ("qwen4exp.ssm.state_size", TestVal::U32(16)),
            ("qwen4exp.ssm.time_step_rank", TestVal::U32(4)),
            ("qwen4exp.expert_count", TestVal::U32(4)),
            ("qwen4exp.expert_used_count", TestVal::U32(2)),
            ("qwen4exp.expert_feed_forward_length", TestVal::U32(16)),
            ("qwen4exp.expert_shared_feed_forward_length", TestVal::U32(16)),
            ("qwen4exp.embedding_length_per_layer_input", TestVal::U32(8)),
            ("qwen4exp.ple.ngram_size", TestVal::U32(3)),
            ("qwen4exp.ple.heads_per_ngram", TestVal::U32(2)),
            ("qwen4exp.ple.conv_kernel", TestVal::U32(4)),
            ("qwen4exp.ple.layers", TestVal::U32Arr(vec![1])),
            (
                "qwen4exp.ple.head_vocab_sizes",
                TestVal::U64Arr(vec![37, 41, 43, 47]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                TestVal::U64Arr(vec![0, 37, 78, 121]),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                TestVal::U64Arr(vec![23703573157769, 20109073645365, 8052911324071]),
            ),
            ("qwen4exp.ple.eos_token_id", TestVal::U32(2)),
            ("qwen4exp.hyper_connection.count", TestVal::U32(4)),
            ("qwen4exp.hyper_connection.low_rank", TestVal::U32(8)),
            ("qwen4exp.rope.dimension_count", TestVal::U32(8)),
            (
                "qwen4exp.rope.dimension_sections",
                TestVal::U32Arr(vec![2, 1, 1, 0]),
            ),
            ("qwen4exp.rope.freq_base", TestVal::F32(10000.0)),
            ("tokenizer.ggml.model", TestVal::Str("gpt2")),
            ("tokenizer.ggml.pre", TestVal::Str("qwen4")),
            (
                "tokenizer.ggml.tokens",
                TestVal::StrArr((0..96).map(|i| format!("t{i}")).collect()),
            ),
            (
                "tokenizer.ggml.merges",
                TestVal::StrArr(vec!["t0 t1".to_string()]),
            ),
            ("tokenizer.ggml.eos_token_id", TestVal::U32(1)),
        ]
    }

    fn parse(bytes: &[u8]) -> TypedHeader {
        let mut cur = Cursor::new(bytes.to_vec());
        parse_typed(&mut cur).expect("fixture must parse")
    }

    fn mini_config() -> Qwen4Config {
        let hdr = parse(&write_gguf(&mini_kvs(), &[]));
        Qwen4Config::from_header(&hdr).expect("mini config must parse")
    }

    fn expected_mini_tensors() -> Vec<(String, Vec<u64>)> {
        expected_tensors(&mini_config())
            .into_iter()
            .map(|e| (e.name, e.dims))
            .collect()
    }

    fn full_mini_bytes() -> Vec<u8> {
        let tensors = expected_mini_tensors();
        let refs: Vec<(&str, Vec<u64>)> = tensors
            .iter()
            .map(|(n, d)| (n.as_str(), d.clone()))
            .collect();
        write_gguf(&mini_kvs(), &refs)
    }

    #[test]
    fn config_parse_mini() {
        let cfg = mini_config();
        assert_eq!(cfg.layers, 4);
        assert_eq!(cfg.hidden, 32);
        assert_eq!(cfg.vocab, 96);
        assert_eq!(cfg.recurrent_count(), 3);
        assert_eq!(cfg.full_attention_count(), 1);
        assert_eq!(cfg.layer_kind(0), LayerKind::DeltaNet);
        assert_eq!(cfg.layer_kind(3), LayerKind::SparseAttention);
        assert_eq!(cfg.expert_count, 4);
        assert_eq!(cfg.expert_used_count, 2);
        assert_eq!(cfg.ple_table_count(), 4);
        assert_eq!(cfg.ple_total_rows(), 168);
        assert_eq!(cfg.hc_width(), 128);
        assert_eq!(cfg.ssm_key_total(), 32);
        assert_eq!(cfg.ple_layers, vec![1]);
    }

    #[test]
    fn inventory_complete_mini() {
        let hdr = parse(&full_mini_bytes());
        let (cfg, inv) = check_gates(&hdr, &hdr.tensors).expect("gates must pass");
        assert_eq!(cfg.layers, 4);
        assert_eq!(inv.expected, 99);
        assert_eq!(inv.present, 99);
        assert!(inv.is_complete());
    }

    #[test]
    fn inventory_missing_tensor_is_named() {
        let tensors: Vec<(String, Vec<u64>)> = expected_mini_tensors()
            .into_iter()
            .filter(|(n, _)| n != "blk.2.ssm_out.weight")
            .collect();
        let refs: Vec<(&str, Vec<u64>)> = tensors
            .iter()
            .map(|(n, d)| (n.as_str(), d.clone()))
            .collect();
        let hdr = parse(&write_gguf(&mini_kvs(), &refs));
        let err = check_gates(&hdr, &hdr.tensors).unwrap_err();
        assert!(err.contains("blk.2.ssm_out.weight"), "error must name the tensor: {err}");
        assert!(err.contains("missing"), "error must say missing: {err}");
    }

    #[test]
    fn inventory_unexpected_tensor_is_named() {
        let mut tensors = expected_mini_tensors();
        tensors.push(("blk.4.nextn.enorm.weight".to_string(), vec![32]));
        let refs: Vec<(&str, Vec<u64>)> = tensors
            .iter()
            .map(|(n, d)| (n.as_str(), d.clone()))
            .collect();
        let hdr = parse(&write_gguf(&mini_kvs(), &refs));
        let err = check_gates(&hdr, &hdr.tensors).unwrap_err();
        assert!(
            err.contains("blk.4.nextn.enorm.weight"),
            "error must name the tensor: {err}"
        );
        assert!(err.contains("unexpected"), "error must say unexpected: {err}");
    }

    #[test]
    fn inventory_dim_mismatch_is_named() {
        let mut tensors = expected_mini_tensors();
        for t in tensors.iter_mut() {
            if t.0 == "blk.0.ffn_gate_exps.weight" {
                t.1 = vec![32, 16, 3];
            }
        }
        let refs: Vec<(&str, Vec<u64>)> = tensors
            .iter()
            .map(|(n, d)| (n.as_str(), d.clone()))
            .collect();
        let hdr = parse(&write_gguf(&mini_kvs(), &refs));
        let err = check_gates(&hdr, &hdr.tensors).unwrap_err();
        assert!(
            err.contains("blk.0.ffn_gate_exps.weight"),
            "error must name the tensor: {err}"
        );
        assert!(err.contains("dimension mismatch"), "error must say so: {err}");
    }

    #[test]
    fn forward_gate_is_the_named_stop() {
        let hdr = parse(&full_mini_bytes());
        let (cfg, inv) = check_gates(&hdr, &hdr.tensors).expect("gates must pass");
        let msg = forward_gate_message(&cfg, &inv);
        assert!(msg.contains("not implemented yet"), "gate must say so: {msg}");
        assert!(msg.contains("Q4-C"), "gate must name the milestone: {msg}");
        assert!(msg.contains("99 of 99"), "gate must quote the inventory: {msg}");
    }

    #[test]
    fn config_errors_name_the_key() {
        // Missing ssm.inner_size.
        let kvs: Vec<(&str, TestVal)> = mini_kvs()
            .into_iter()
            .filter(|(k, _)| *k != "qwen4exp.ssm.inner_size")
            .collect();
        let hdr = parse(&write_gguf(&kvs, &[]));
        let err = Qwen4Config::from_header(&hdr).unwrap_err();
        assert!(err.contains("qwen4exp.ssm.inner_size"), "must name the key: {err}");

        // recurrent_layers shorter than block_count.
        let mut kvs2 = mini_kvs();
        for (k, v) in kvs2.iter_mut() {
            if *k == "qwen4exp.attention.recurrent_layers" {
                *v = TestVal::BoolArr(vec![true, true, true]);
            }
        }
        let hdr2 = parse(&write_gguf(&kvs2, &[]));
        let err2 = Qwen4Config::from_header(&hdr2).unwrap_err();
        assert!(
            err2.contains("recurrent_layers"),
            "must name the key: {err2}"
        );
    }

    #[test]
    fn tokenizer_gate_rejects_wrong_pre() {
        let mut kvs = mini_kvs();
        for (k, v) in kvs.iter_mut() {
            if *k == "tokenizer.ggml.pre" {
                *v = TestVal::Str("qwen2");
            }
        }
        let hdr = parse(&write_gguf(&kvs, &[]));
        let err = check_gates(&hdr, &hdr.tensors).unwrap_err();
        assert!(err.contains("tokenizer.ggml.pre"), "must name the key: {err}");
        assert!(err.contains("qwen2"), "must name the found value: {err}");
    }

    #[test]
    fn split_set_admission_reaches_forward_gate() {
        let tensors = expected_mini_tensors();
        let (first, rest) = tensors.split_at(40);
        let mut kvs1 = mini_kvs();
        kvs1.push(("split.count", TestVal::U32(2)));
        kvs1.push(("split.no", TestVal::U32(0)));
        kvs1.push(("split.tensors.count", TestVal::U32(99)));
        let refs1: Vec<(&str, Vec<u64>)> = first
            .iter()
            .map(|(n, d)| (n.as_str(), d.clone()))
            .collect();
        let bytes1 = write_gguf(&kvs1, &refs1);
        let kvs2: Vec<(&str, TestVal)> = vec![
            ("general.architecture", TestVal::Str("qwen4exp")),
            ("split.count", TestVal::U32(2)),
            ("split.no", TestVal::U32(1)),
        ];
        let refs2: Vec<(&str, Vec<u64>)> = rest
            .iter()
            .map(|(n, d)| (n.as_str(), d.clone()))
            .collect();
        let bytes2 = write_gguf(&kvs2, &refs2);

        let dir = std::env::temp_dir().join(format!(
            "underkeel-qwen4-split-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let p1 = dir.join("fixture-00001-of-00002.gguf");
        let p2 = dir.join("fixture-00002-of-00002.gguf");
        std::fs::write(&p1, &bytes1).expect("write shard 1");
        std::fs::write(&p2, &bytes2).expect("write shard 2");

        let mut f = std::fs::File::open(&p1).expect("open shard 1");
        let hdr = parse_typed(&mut f).expect("parse shard 1");
        drop(f);
        let msg = admission_message(&p1, &hdr);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(msg.contains("not implemented yet"), "must reach the gate: {msg}");
        assert!(msg.contains("99 of 99"), "must merge both shards: {msg}");
    }

    /// The trial lane's independently generated mini fixture (Python writer):
    /// set UNDERKEEL_QWEN4_MINI to its path to run. Its config and inventory
    /// must check out exactly (99 tensors). The full admission is not run
    /// against it: the fixture predates the tokenizer gate and carries no
    /// `tokenizer.ggml.pre` key.
    #[test]
    fn staged_mini_fixture_checks_out() {
        let Ok(path) = std::env::var("UNDERKEEL_QWEN4_MINI") else {
            return;
        };
        let mut f = std::fs::File::open(&path).expect("open staged mini fixture");
        let hdr = parse_typed(&mut f).expect("parse staged mini fixture");
        let cfg = Qwen4Config::from_header(&hdr).expect("mini config must parse");
        let inv = build_inventory(&cfg, &hdr.tensors);
        assert_eq!(inv.expected, 99);
        assert!(
            inv.is_complete(),
            "staged mini inventory must be complete: {}",
            inv.problems()
        );
    }

    /// The official ggml-org Q2_K split headers staged by the benchmark lane:
    /// set UNDERKEEL_QWEN4_SPLITDIR to the directory holding the three
    /// `-0000N-of-00003.gguf` header files to run. All Q4-A gates must pass
    /// and the inventory must account for all 882 tensors of the real model.
    #[test]
    fn staged_real_split_headers_pass_all_gates() {
        let Ok(dir) = std::env::var("UNDERKEEL_QWEN4_SPLITDIR") else {
            return;
        };
        let mut shard1: Option<PathBuf> = None;
        for entry in std::fs::read_dir(&dir).expect("read split dir") {
            let p = entry.expect("dir entry").path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.contains("-00001-of-"))
                .unwrap_or(false)
            {
                shard1 = Some(p);
            }
        }
        let shard1 = shard1.expect("split dir must hold a -00001-of- shard");
        let mut f = std::fs::File::open(&shard1).expect("open shard 1");
        let hdr = parse_typed(&mut f).expect("parse shard 1");
        drop(f);
        let (cfg, inv) = check_gates_for_path(&shard1, &hdr)
            .expect("the real file must pass every Q4-A gate");
        assert_eq!(cfg.layers, 40);
        assert_eq!(cfg.recurrent_count(), 30);
        assert_eq!(cfg.full_attention_count(), 10);
        assert_eq!(cfg.vocab, 248320);
        assert_eq!(cfg.ple_total_rows(), 160003086);
        assert_eq!(cfg.ple_padded_rows(), 160003584);
        assert_eq!(inv.expected, 882);
        assert_eq!(inv.present, 882);
    }
}
