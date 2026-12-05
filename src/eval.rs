//! Researcher verification & evaluation suite (`underkeel eval`):
//! - Perplexity (`ppl`): exact full-sequence & second-half NLL / PPL (apples-to-apples with `llama-perplexity`)
//! - KL-Divergence (`kl`): exact `D_KL(P_ref || P_test)` + top-1 agreement across `F32`/`F16`/`Q8_0` KV and FP16-MMA prefill
//! - Needle-in-a-Haystack (`niah`): long-context exact passkey retrieval across 2K/4K/8K/16K+ tokens
//! - KV-Shift Overflow Survival (`shift`): forces GPU delta-RoPE Attention-Sink KV shifting past `max_ctx`

use crate::core::KvFmt;
use crate::engine::{GenerateOptions, UnderkeelEngine};
use crate::gguf_llm::GgufLlm;
use crate::sampler::SamplingParams;
use crate::tokenizer::{ChatMessage, Tokenizer};
use std::path::Path;

/// Built-in curated encyclopedic prose corpus (~700 tokens) for deterministic, offline
/// perplexity & KL-divergence evaluation without external dataset downloads.
pub const BUILTIN_CORPUS: &str = r#"The architecture of modern unified-memory processors fundamentally alters the performance bottlenecks of autoregressive neural network inference. In traditional discrete graphics systems, host memory and device memory reside across a peripheral interconnect whose bandwidth is an order of magnitude lower than local video memory. By contrast, unified memory architectures place both central processing cores and graphics compute units on a single coherent memory fabric with shared L2 caches and high-bandwidth LPDDR channels.

During large language model generation, the forward pass decomposes into two distinct computational regimes. The first regime, prompt prefill, evaluates hundreds or thousands of input tokens simultaneously. Because matrix multiplications scale in arithmetic intensity with the batch dimension, prefill transitions quickly from memory-bandwidth bound to compute bound, benefiting dramatically from hardware matrix-multiply-accumulate instructions such as Apple Silicon simdgroup matrices. The second regime, autoregressive token decode, processes a single token at a time while streaming the entire parameter set from main memory. In this decode regime, every redundant synchronization barrier, uncoalesced memory transaction, or unnecessary intermediate activation store directly degrades achieved memory bandwidth.

Quantization mitigates the memory wall by compressing neural network weights from sixteen-bit floating point down to four, five, six, or eight bits per parameter using block-wise scales and offsets. Formats such as Q4_K and Q6_K organize weights into super-blocks of two hundred fifty-six elements, pairing fine-grained sub-block scales with compact nibble packing to preserve perplexity close to full precision. However, compressing weights alone does not solve long-context memory growth: as sequences extend to eight thousand, sixteen thousand, or thirty-two thousand tokens, the key-value attention cache expands linearly with sequence length and layer count. Quantizing the KV cache to symmetric eight-bit blocks reduces cache footprint by more than three and a half times relative to single precision while preserving attention scores with negligible divergence.

Rotary Position Embeddings encode relative token distances by applying position-dependent two-dimensional rotations to query and key projections prior to dot-product attention. When a streaming session exceeds its allocated context budget, naive truncation invalidates previously rotated keys because their relative angles no longer reflect contiguous positions. Attention-sink KV shifting resolves this by retaining the initial sink tokens at positions zero through three, discarding older middle tokens, shifting surviving tail entries leftward in memory, and applying an exact inverse delta-rotation on the GPU so relative rotary phases remain mathematically exact.

Together, fused Metal compute kernels, tiled half-precision matrix prefill with single-precision accumulation, quantized KV caches, and RoPE-aware cache shifting allow consumer laptops to serve multi-billion-parameter language models locally with low latency, high throughput, and verifiable numerical fidelity."#;

/// Diverse factual haystack paragraphs (cycled with unique section headers & indices so the
/// model cannot rely on verbatim repetition shortcuts).
const HAYSTACK_FACTS: &[&str] = &[
    "Maritime navigation in the sixteenth century relied heavily on magnetic compasses, cross-staffs, and dead reckoning across open ocean currents.",
    "Botanical gardens in temperate climates catalog perennial specimens according to soil acidity, annual rainfall, and frost tolerance zones.",
    "Acoustic engineers design concert halls by balancing early lateral sound reflections with controlled reverberation times across mid-frequency bands.",
    "Geothermal power plants extract subterranean thermal energy through deep injection wells drilled into fractured volcanic rock formations.",
    "Watchmakers calibrate mechanical escapements using temperature-compensated hairsprings to minimize isochronism drift across positions.",
    "Cartographic projections inevitably trade off conformality against area preservation when mapping ellipsoidal planetary surfaces onto flat sheets.",
    "Metallurgists control steel toughness by tailoring austenite-to-martensite cooling curves followed by precision tempering cycles.",
    "Atmospheric scientists monitor stratospheric ozone concentrations using Dobson spectrophotometers and high-altitude weather balloons.",
    "Archival librarians preserve nineteenth-century manuscripts by maintaining low relative humidity and acid-free calcium-buffered enclosures.",
    "Hydroelectric turbines convert gravitational head into rotational torque, achieving hydraulic efficiencies exceeding ninety percent at rated flow.",
    "Radio astronomers synthesize virtual apertures spanning continents through very-long-baseline interferometry synchronized by atomic clocks.",
    "Ceramic kilns rely on pyrometric cones and thermocouple feedback loops to ensure uniform vitrification across porcelain glazes.",
    "Civil engineers inspect suspension bridge cables using magnetic flux leakage sensors to detect internal wire corrosion before fatigue occurs.",
    "Marine biologists track pelagic migrations by attaching archival pop-up satellite tags that record depth, ambient light, and water temperature.",
    "Typography designers refine optical kerning pairs so diagonal letterforms maintain even visual rhythm at both display and footnote sizes.",
    "Seismologists distinguish compressional P-waves from shear S-waves to triangulate earthquake hypocenters and infer crustal velocity layers.",
];

/// Compute exact `f64` negative log-likelihood `-log softmax(logits)[target]` and argmax token.
pub fn log_softmax_nll(logits: &[f32], target: u32) -> (f64, u32) {
    let mut max_v = f64::NEG_INFINITY;
    let mut best_i = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        let vf = v as f64;
        if vf > max_v {
            max_v = vf;
            best_i = i as u32;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v as f64) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    let t_logit = logits.get(target as usize).copied().unwrap_or(f32::NEG_INFINITY) as f64;
    (lse - t_logit, best_i)
}

/// Compute exact `f64` KL-divergence `D_KL(P_ref || P_test) = sum_v P_ref(v) * (log P_ref(v) - log P_test(v))`
/// along with `(top1_match, max_abs_logit_diff)`.
pub fn kl_divergence_logits(ref_logits: &[f32], test_logits: &[f32]) -> (f64, bool, f32) {
    assert_eq!(ref_logits.len(), test_logits.len());
    let mut r_max = f64::NEG_INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut r_arg = 0usize;
    let mut t_arg = 0usize;
    let mut max_diff = 0.0f32;
    for i in 0..ref_logits.len() {
        let rv = ref_logits[i] as f64;
        let tv = test_logits[i] as f64;
        if rv > r_max {
            r_max = rv;
            r_arg = i;
        }
        if tv > t_max {
            t_max = tv;
            t_arg = i;
        }
        let d = (ref_logits[i] - test_logits[i]).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    let mut r_sum = 0.0f64;
    let mut t_sum = 0.0f64;
    for i in 0..ref_logits.len() {
        r_sum += ((ref_logits[i] as f64) - r_max).exp();
        t_sum += ((test_logits[i] as f64) - t_max).exp();
    }
    let r_lse = r_max + r_sum.ln();
    let t_lse = t_max + t_sum.ln();
    let mut kl = 0.0f64;
    for i in 0..ref_logits.len() {
        let log_p = (ref_logits[i] as f64) - r_lse;
        let p = log_p.exp();
        if p > 1e-18 {
            let log_q = (test_logits[i] as f64) - t_lse;
            kl += p * (log_p - log_q);
        }
    }
    (kl.max(0.0), r_arg == t_arg, max_diff)
}

#[derive(Debug, Clone)]
pub struct PplReport {
    pub tokens_evaluated: usize,
    pub full_ppl: f64,
    pub full_stderr: f64,
    pub second_half_ppl: f64,
    pub second_half_stderr: f64,
    pub top1_acc: f64,
    pub elapsed_s: f64,
}

fn ppl_and_stderr(nlls: &[f64]) -> (f64, f64) {
    if nlls.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let n = nlls.len() as f64;
    let mean = nlls.iter().sum::<f64>() / n;
    let var = nlls.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
    let se_nll = (var / n).sqrt();
    let ppl = mean.exp();
    (ppl, ppl * se_nll)
}

/// Evaluate exact Perplexity on `text` (up to `max_tokens` tokens).
pub fn run_eval_ppl(
    model_path: &Path,
    model_name: &str,
    text: &str,
    max_tokens: usize,
    kv_fmt: KvFmt,
) -> std::io::Result<PplReport> {
    let tok = Tokenizer::from_gguf(model_path)?;
    let mut ids = tok.encode(text, true, false);
    if ids.len() > max_tokens {
        ids.truncate(max_tokens);
    }
    if ids.len() < 4 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Corpus must tokenize to at least 4 tokens",
        ));
    }
    let ctx = (ids.len() + 64).max(512);
    let mut llm = GgufLlm::load_with_kv(model_path, ctx, kv_fmt)?;
    llm.reset();

    let t0 = std::time::Instant::now();
    let mut nlls = Vec::with_capacity(ids.len() - 1);
    let mut top1_hits = 0usize;
    for i in 0..ids.len() - 1 {
        let logits = llm.forward_logits(ids[i]);
        let target = ids[i + 1];
        let (nll, arg) = log_softmax_nll(logits, target);
        nlls.push(nll);
        if arg == target {
            top1_hits += 1;
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let (full_ppl, full_stderr) = ppl_and_stderr(&nlls);
    let half = (ids.len() / 2).min(nlls.len());
    let (second_half_ppl, second_half_stderr) = ppl_and_stderr(&nlls[half..]);
    let top1_acc = 100.0 * (top1_hits as f64) / (nlls.len() as f64);

    println!(
        "=== Underkeel Perplexity Eval ({model_name}, kv={}) ===",
        kv_fmt.as_str()
    );
    println!("  Tokens scored:      {} (total ctx={})", nlls.len(), ids.len());
    println!("  Full-sequence PPL:  {:.4} +/- {:.4}", full_ppl, full_stderr);
    println!("  Second-half PPL:    {:.4} +/- {:.4}  (matches llama-perplexity window)", second_half_ppl, second_half_stderr);
    println!("  Next-token Top-1:   {:.2}%", top1_acc);
    println!("  Elapsed:            {:.2}s ({:.1} tok/s)", elapsed_s, nlls.len() as f64 / elapsed_s.max(1e-9));

    Ok(PplReport {
        tokens_evaluated: nlls.len(),
        full_ppl,
        full_stderr,
        second_half_ppl,
        second_half_stderr,
        top1_acc,
        elapsed_s,
    })
}

#[derive(Debug, Clone)]
pub struct KlConfigResult {
    pub label: String,
    pub kv_fmt: KvFmt,
    pub fp16_mma_prefill: bool,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub top1_agree_pct: f64,
    pub max_logit_diff: f32,
    pub ppl: f64,
    pub kv_ram_ratio: f64,
}

/// Evaluate exact `D_KL(P_ref || P_test)` across KV cache formats (`F16`, `Q8_0`) and
/// `FP16-MMA` batched prefill relative to the pure-FP32 reference (`F32 KV + FP32 prefill`).
pub fn run_eval_kl(
    model_path: &Path,
    model_name: &str,
    prefix_len: usize,
    eval_len: usize,
) -> std::io::Result<Vec<KlConfigResult>> {
    let tok = Tokenizer::from_gguf(model_path)?;
    let mut ids = tok.encode(BUILTIN_CORPUS, true, false);
    let need = prefix_len + eval_len + 1;
    while ids.len() < need {
        let more = tok.encode(BUILTIN_CORPUS, false, false);
        ids.extend_from_slice(&more);
    }
    ids.truncate(need);
    let prefix = &ids[..prefix_len];
    let eval_seq = &ids[prefix_len..prefix_len + eval_len + 1];

    let max_ctx = (need + 64).max(512);
    let mut llm = GgufLlm::load_with_kv(model_path, max_ctx, KvFmt::F32)?;

    // Reference pass: F32 KV + pure-FP32 prefill (`prefill_fp16_mma = false`)
    llm.set_kv_fmt(KvFmt::F32);
    llm.set_prefill_fp16_mma(false);
    llm.prefill(prefix, true);
    let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(eval_len);
    let mut ref_nlls = Vec::with_capacity(eval_len);
    for i in 0..eval_len {
        let logits = llm.forward_logits(eval_seq[i]).to_vec();
        let (nll, _) = log_softmax_nll(&logits, eval_seq[i + 1]);
        ref_nlls.push(nll);
        ref_logits.push(logits);
    }
    let (ref_ppl, _) = ppl_and_stderr(&ref_nlls);

    let configs: &[(&str, KvFmt, bool, f64)] = &[
        ("F32 KV + FP32 prefill (ref)", KvFmt::F32, false, 1.00),
        ("F16 KV + FP32 prefill", KvFmt::F16, false, 2.00),
        ("Q8_0 KV + FP32 prefill", KvFmt::Q8_0, false, 3.56),
        ("F32 KV + FP16-MMA prefill", KvFmt::F32, true, 1.00),
        ("Q8_0 KV + FP16-MMA prefill", KvFmt::Q8_0, true, 3.56),
    ];

    println!("=== Underkeel KL-Divergence Eval ({model_name}) ===");
    println!("  Prefix: {prefix_len} tokens (batched prefill) | Scored continuation: {eval_len} tokens (n=1 decode)");
    println!("  Reference PPL: {:.4}\n", ref_ppl);
    println!(
        "  {:<28} {:>11} {:>11} {:>9} {:>10} {:>9} {:>7}",
        "Configuration", "Mean D_KL", "Max D_KL", "Top-1 %", "Max|dLog|", "PPL", "KV RAM"
    );
    println!("  {}", "-".repeat(90));

    let mut results = Vec::new();
    for &(label, kv_fmt, mma, ratio) in configs {
        let res = if kv_fmt == KvFmt::F32 && !mma {
            KlConfigResult {
                label: label.to_string(),
                kv_fmt,
                fp16_mma_prefill: mma,
                mean_kl: 0.0,
                max_kl: 0.0,
                top1_agree_pct: 100.0,
                max_logit_diff: 0.0,
                ppl: ref_ppl,
                kv_ram_ratio: ratio,
            }
        } else {
            llm.set_kv_fmt(kv_fmt);
            llm.set_prefill_fp16_mma(mma);
            llm.prefill(prefix, true);
            let mut kl_sum = 0.0f64;
            let mut kl_max = 0.0f64;
            let mut agree = 0usize;
            let mut max_ld = 0.0f32;
            let mut nlls = Vec::with_capacity(eval_len);
            for i in 0..eval_len {
                let logits = llm.forward_logits(eval_seq[i]);
                let (nll, _) = log_softmax_nll(logits, eval_seq[i + 1]);
                nlls.push(nll);
                let (kl, ok, md) = kl_divergence_logits(&ref_logits[i], logits);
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
            }
            let (ppl, _) = ppl_and_stderr(&nlls);
            KlConfigResult {
                label: label.to_string(),
                kv_fmt,
                fp16_mma_prefill: mma,
                mean_kl: kl_sum / eval_len as f64,
                max_kl: kl_max,
                top1_agree_pct: 100.0 * agree as f64 / eval_len as f64,
                max_logit_diff: max_ld,
                ppl,
                kv_ram_ratio: ratio,
            }
        };
        println!(
            "  {:<28} {:>11.6} {:>11.6} {:>8.1}% {:>10.4} {:>9.4} {:>6.2}x",
            res.label,
            res.mean_kl,
            res.max_kl,
            res.top1_agree_pct,
            res.max_logit_diff,
            res.ppl,
            1.0 / res.kv_ram_ratio,
        );
        results.push(res);
    }

    Ok(results)
}

#[derive(Debug, Clone)]
pub struct NiahPoint {
    pub target_len: usize,
    pub actual_tokens: usize,
    pub passkey: String,
    pub passed: bool,
    pub prefill_s: f64,
    pub decode_tps: f64,
    pub answer: String,
}

/// Build a Needle-in-a-Haystack user message of roughly `target_tokens` tokens with `passkey`
/// embedded at `depth` (`0.0..=1.0`).
fn build_niah_prompt(tok: &Tokenizer, target_tokens: usize, depth: f64, passkey: &str) -> String {
    let needle = format!(
        "\n[Archive Note #409] The annual botanical catalog reference number for the Alpine Iris is {passkey}. Record catalog number {passkey} under section B.\n"
    );
    let question = "\nBased strictly on the archive notes above, what is the annual botanical catalog reference number for the Alpine Iris? Reply with ONLY the 6-digit number.";
    let overhead = tok.encode(&needle, false, false).len() + tok.encode(question, false, false).len() + 48;
    let filler_budget = target_tokens.saturating_sub(overhead);
    let before_budget = ((filler_budget as f64) * depth.clamp(0.05, 0.95)) as usize;
    let after_budget = filler_budget.saturating_sub(before_budget);

    let mut before = String::new();
    let mut after = String::new();
    let mut idx = 0usize;
    let mut cur_toks = 0usize;
    while cur_toks < before_budget {
        let para = format!(
            "[Entry {}] {}\n",
            idx + 1,
            HAYSTACK_FACTS[idx % HAYSTACK_FACTS.len()]
        );
        cur_toks += tok.encode(&para, false, false).len();
        before.push_str(&para);
        idx += 1;
    }
    let mut after_toks = 0usize;
    while after_toks < after_budget {
        let para = format!(
            "[Entry {}] {}\n",
            idx + 1,
            HAYSTACK_FACTS[idx % HAYSTACK_FACTS.len()]
        );
        after_toks += tok.encode(&para, false, false).len();
        after.push_str(&para);
        idx += 1;
    }
    format!("{before}{needle}{after}{question}")
}

/// Run Needle-in-a-Haystack retrieval across multiple context lengths (e.g. `2048, 4096, 8192, 16384`).
pub fn run_eval_niah(
    model_path: &Path,
    model_name: &str,
    lengths: &[usize],
    depth: f64,
    kv_fmt: KvFmt,
) -> std::io::Result<Vec<NiahPoint>> {
    let max_len = lengths.iter().copied().max().unwrap_or(2048);
    let max_ctx = max_len + 512;
    let mut eng = UnderkeelEngine::load_with_kv(model_path, model_name, max_ctx, kv_fmt)?;
    eng.set_prefix_cache(false);

    let passkeys = ["472915", "839204", "615482", "294718", "751063", "904328"];
    println!(
        "=== Underkeel Needle-in-a-Haystack Eval ({model_name}, kv={}, depth={:.0}%) ===",
        eng.kv_fmt.as_str(),
        depth * 100.0
    );
    println!(
        "  {:>8} {:>9} {:>10} {:>11} {:>11} {:>8}  {}",
        "Target", "PromptTok", "Passkey", "Prefill", "Decode", "Result", "Answer"
    );
    println!("  {}", "-".repeat(80));

    let opts = GenerateOptions {
        max_tokens: 24,
        sampling: SamplingParams::greedy(),
        ..Default::default()
    };

    let mut out = Vec::new();
    for (i, &len) in lengths.iter().enumerate() {
        let passkey = passkeys[i % passkeys.len()];
        let user_text = build_niah_prompt(&eng.tokenizer, len, depth, passkey);
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are a precise assistant. Answer concisely using facts from the user's text.".into(),
            },
            ChatMessage { role: "user".into(), content: user_text },
        ];
        eng.reset();
        let rep = eng.chat_stream(&msgs, &opts, |_| true);
        let passed = rep.text.contains(passkey);
        let pf_tps = rep.prompt_tokens as f64 / rep.prefill_s.max(1e-9);
        let dec_tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
        let clean_ans = rep.text.trim().replace('\n', " ");
        println!(
            "  {:>8} {:>9} {:>10} {:>7.0}t/s {:>7.1}t/s {:>8}  {:?}",
            len,
            rep.prompt_tokens,
            passkey,
            pf_tps,
            dec_tps,
            if passed { "PASS" } else { "FAIL" },
            clean_ans
        );
        out.push(NiahPoint {
            target_len: len,
            actual_tokens: rep.prompt_tokens,
            passkey: passkey.to_string(),
            passed,
            prefill_s: rep.prefill_s,
            decode_tps: dec_tps,
            answer: clean_ans,
        });
    }
    let pass_cnt = out.iter().filter(|p| p.passed).count();
    println!("  Summary: {pass_cnt}/{} NIAH lengths PASSED", out.len());
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct ShiftReport {
    pub max_ctx: usize,
    pub prompt_tokens: usize,
    pub kv_shifts: usize,
    pub passed: bool,
    pub decode_tps: f64,
    pub answer: String,
}

/// Force GPU RoPE-aware Attention-Sink KV shifting by feeding `feed_tokens > max_ctx`
/// and verifying zero crash, `kv_shifts > 0`, and coherent factual post-shift recall.
pub fn run_eval_shift(
    model_path: &Path,
    model_name: &str,
    max_ctx: usize,
    feed_tokens: usize,
    kv_fmt: KvFmt,
) -> std::io::Result<ShiftReport> {
    let mut eng = UnderkeelEngine::load_with_kv(model_path, model_name, max_ctx, kv_fmt)?;
    eng.set_prefix_cache(false);

    // Place filler well beyond max_ctx, followed by a recent fact + question so the shifted
    // KV tail retains full coherence and answers accurately.
    let passkey = "583921";
    let mut filler = String::new();
    let mut idx = 0usize;
    let mut cur_toks = 0usize;
    let target_filler = feed_tokens.saturating_sub(80);
    while cur_toks < target_filler {
        let para = format!("[Log {}] {}\n", idx + 1, HAYSTACK_FACTS[idx % HAYSTACK_FACTS.len()]);
        cur_toks += eng.tokenizer.encode(&para, false, false).len();
        filler.push_str(&para);
        idx += 1;
    }
    let user_msg = format!(
        "{filler}\n[Latest Update] The capital of Japan is Tokyo and the active session code is {passkey}.\n\
         Question: What is the capital of Japan and what is the active session code?"
    );
    let msgs = vec![ChatMessage { role: "user".into(), content: user_msg }];
    let opts = GenerateOptions {
        max_tokens: 48,
        sampling: SamplingParams::greedy(),
        ..Default::default()
    };
    eng.reset();
    let rep = eng.chat_stream(&msgs, &opts, |_| true);
    let dec_tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
    let clean = rep.text.trim().replace('\n', " ");
    let passed = rep.kv_shifts > 0
        && clean.to_ascii_lowercase().contains("tokyo")
        && clean.contains(passkey);

    println!(
        "=== Underkeel GPU Delta-RoPE KV-Shift Overflow Test ({model_name}, kv={}) ===",
        eng.kv_fmt.as_str()
    );
    println!("  Window max_ctx:  {max_ctx} tokens");
    println!("  Prompt fed:      {} tokens (overflow = +{} tokens)", rep.prompt_tokens, rep.prompt_tokens.saturating_sub(max_ctx));
    println!("  GPU KV shifts:   {}", rep.kv_shifts);
    println!("  Decode speed:    {:.2} tok/s", dec_tps);
    println!("  Post-shift ans:  {:?}", clean);
    println!("  Result:          {}", if passed { "PASS" } else { "FAIL" });

    Ok(ShiftReport {
        max_ctx,
        prompt_tokens: rep.prompt_tokens,
        kv_shifts: rep.kv_shifts,
        passed,
        decode_tps: dec_tps,
        answer: clean,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppl_and_kl_math_are_exact() {
        // Uniform distribution over 4 tokens -> NLL = ln(4), PPL = 4.0
        let unif = vec![0.0f32; 4];
        let (nll, _) = log_softmax_nll(&unif, 2);
        assert!((nll - 4.0f64.ln()).abs() < 1e-12);
        let (ppl, _) = ppl_and_stderr(&[nll, nll, nll]);
        assert!((ppl - 4.0).abs() < 1e-9);

        // Identical logits -> D_KL = 0.0, top1 match = true
        let a = vec![1.0f32, 3.0, -2.0, 0.5];
        let (kl0, same, md) = kl_divergence_logits(&a, &a);
        assert!(kl0 < 1e-12);
        assert!(same);
        assert!(md == 0.0);

        // Analytical 2-state KL: P = [0.5, 0.5] (logits [0, 0]), Q = softmax([0, ln(3)]) = [0.25, 0.75]
        // D_KL(P||Q) = 0.5*ln(0.5/0.25) + 0.5*ln(0.5/0.75) = 0.5*ln(2) + 0.5*ln(2/3) = 0.5*ln(4/3)
        let p = vec![0.0f32, 0.0];
        let q = vec![0.0f32, 3.0f32.ln()];
        let (kl, _, _) = kl_divergence_logits(&p, &q);
        let expected = 0.5 * (4.0f64 / 3.0).ln();
        assert!((kl - expected).abs() < 1e-6, "got {kl}, expected {expected}");
    }
}
