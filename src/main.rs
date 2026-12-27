//! Underkeel CLI — Ollama-style local LLM runner & OpenAI-compatible server for Apple Silicon.

use std::io::{self, BufRead, Write};
use underkeel::core::KvFmt;
use underkeel::engine::{GenerateOptions, UnderkeelEngine};
use underkeel::eval::{run_eval_kl, run_eval_niah, run_eval_ppl, run_eval_shift, BUILTIN_CORPUS};
use underkeel::registry::{import_local_gguf, list_local_models, pull_model, resolve_local, ALIASES};
use underkeel::server::run_server;
use underkeel::tokenizer::{ChatMessage, Tokenizer};

fn print_help() {
    println!(
        r#"underkeel {} — Apple Silicon Metal LLM runtime & Desktop Studio (powered by Keel)

USAGE:
  underkeel ui [options]                      Launch local infra server & open Underkeel Studio UI
  underkeel run <model> [prompt] [options]    Run one-shot prompt or interactive chat
  underkeel serve [options]                   Start OpenAI + Ollama + Studio HTTP server
  underkeel pull <model>                      Download a GGUF model from Hugging Face
  underkeel import <path.gguf> [--copy]       Import a local .gguf model into Underkeel
  underkeel list                              List local models & built-in aliases
  underkeel bench <model> [options]           Benchmark decode & prefill throughput
  underkeel eval <mode> <model> [options]     Researcher eval: ppl | kl | niah | shift | all
  underkeel tokenize <model> <text>           Inspect native GGUF token IDs
  underkeel inspect <path.gguf>               Parse a GGUF (split-aware) and report its inventory / load plan

OPTIONS:
  --max-tokens <n>      Max generated tokens (default: 512)
  --temp <f>            Sampling temperature (default: 0.0 = exact greedy)
  --top-p <f>           Nucleus sampling p (default: 0.95)
  --top-k <n>           Top-k sampling (default: 40)
  --repeat-penalty <f>  Repetition penalty (default: 1.0)
  --ngram <k>           Enable zero-RAM lossless N-gram speculation (k=2..8)
  --ctx <n>             Max context window (default: 4096)
  --kv <fmt>            KV cache format: f32 (exact) | f16 (2x) | q8_0 (3.6x RAM savings)
  --kv-f16              Shorthand for --kv f16
  --compact             Auto-compact older conversation turns at 85% context
  --json                Constrained RFC-8259 JSON-object output mode
  --thinking            Enable Qwen3 <think> reasoning mode
  --raw                 Send raw prompt without chat template
  --host <addr>         Server bind host (default: 127.0.0.1)
  --port <n>            Server port (default: 11434)
  --model <model>       Preload a model when starting `serve` or `ui`

EXAMPLES:
  underkeel ui
  underkeel pull phi4:mini
  underkeel import ~/Downloads/model.gguf
  underkeel run qwen3:8b "Explain Metal simdgroup matrices concisely."
  underkeel serve --model qwen3:8b --port 11434"#,
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    // Enable Metal CORE defaults automatically for Gemma-4 too.
    std::env::set_var("GEMMA_METAL", "1");
    std::env::set_var("GEMMA_CORE", "1");

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_help();
        return;
    }

    match args[1].as_str() {
        "-V" | "--version" | "version" => {
            println!("underkeel {}", env!("CARGO_PKG_VERSION"));
        }
        "list" | "ls" => {
            let locals = list_local_models();
            println!("LOCAL MODELS ({}):", locals.len());
            if locals.is_empty() {
                println!("  (none found — run `underkeel pull qwen3:8b` or `underkeel import <file.gguf>`)");
            } else {
                for m in &locals {
                    println!(
                        "  {:28} {:6.2} GB  {:8} {:7} [{:9}]  {}",
                        m.name,
                        m.size_bytes as f64 / 1e9,
                        m.arch,
                        m.quant,
                        m.source,
                        m.path.display()
                    );
                }
            }
            println!("\nBUILT-IN PULL ALIASES ({}):", ALIASES.len());
            for a in ALIASES {
                println!(
                    "  {:18} {:11} {:5.2} GB  {}",
                    a.name, a.family, a.size_gb, a.description
                );
            }
        }
        "import" => {
            if args.len() < 3 {
                eprintln!("Usage: underkeel import <path/to/model.gguf> [--copy]");
                std::process::exit(1);
            }
            let copy_file = args.iter().any(|a| a == "--copy");
            match import_local_gguf(std::path::Path::new(&args[2]), copy_file) {
                Ok(m) => {
                    println!(
                        "Imported {} ({}, {}, {:.2} GB) -> {}",
                        m.name,
                        m.arch,
                        m.quant,
                        m.size_bytes as f64 / 1e9,
                        m.path.display()
                    );
                }
                Err(e) => {
                    eprintln!("Import failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        "pull" => {
            if args.len() < 3 {
                eprintln!("Usage: underkeel pull <model-alias | hf:org/repo:file.gguf>");
                std::process::exit(1);
            }
            if let Err(e) = pull_model(&args[2]) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "inspect" => {
            if args.len() < 3 {
                eprintln!("Usage: underkeel inspect <path.gguf>");
                std::process::exit(1);
            }
            let path = std::path::Path::new(&args[2]);
            let model = underkeel::gguf_llm::GgufModel::open(path).unwrap_or_else(|e| {
                eprintln!("inspect: cannot open {}: {e}", path.display());
                std::process::exit(1);
            });
            let arch = model
                .hdr
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            println!("arch: {arch}");
            println!("shards: {}", model.shard_count());
            println!("tensors: {}", model.hdr.tensors.len());
            if arch == "qwen4exp" {
                match underkeel::qwen4::build_plan(&model.hdr) {
                    Ok(plan) => {
                        println!(
                            "layers: {} ({} recurrent / {} full-attention), experts {} top-{}, vocab {}",
                            plan.cfg.layers,
                            plan.cfg.recurrent_layers.iter().filter(|&&r| r).count(),
                            plan.cfg.recurrent_layers.iter().filter(|&&r| !r).count(),
                            plan.cfg.expert_count,
                            plan.cfg.expert_used,
                            plan.cfg.vocab
                        );
                        println!(
                            "bytes: total {:.2} GB (load {:.2}, lazy-host {:.2}, unsupported {:.2})",
                            plan.total_bytes as f64 / 1e9,
                            plan.load_bytes as f64 / 1e9,
                            plan.lazy_bytes as f64 / 1e9,
                            plan.unsupported_bytes as f64 / 1e9
                        );
                        println!("forward gaps:");
                        for (i, g) in plan.forward_gaps.iter().enumerate() {
                            println!("  {}. {g}", i + 1);
                        }
                    }
                    Err(e) => {
                        eprintln!("inspect: qwen4exp plan failed: {e}");
                        std::process::exit(1);
                    }
                }
            }
        }
        "tokenize" => {
            if args.len() < 4 {
                eprintln!("Usage: underkeel tokenize <model> <text> [--no-bos]");
                std::process::exit(1);
            }
            let path = resolve_local(&args[2]).unwrap_or_else(|| {
                eprintln!("Model '{}' not found locally.", args[2]);
                std::process::exit(1);
            });
            let add_bos = !args.iter().any(|a| a == "--no-bos");
            let tok = Tokenizer::from_gguf(&path).expect("load tokenizer");
            let ids = tok.encode(&args[3], add_bos, true);
            println!("IDS {:?}", ids);
            println!("DECODED {:?}", tok.decode(&ids, false));
        }
        "serve" | "ui" => {
            // Leave desktop headroom on the dedicated Windows CPU fallback.
            #[cfg(windows)]
            if underkeel::cuda_guard::active() {
                eprintln!("[underkeel] CUDA disabled after a prior GPU failure. Check .underkeel/cuda-fault.txt");
            }
            #[cfg(windows)]
            if (cfg!(feature = "disable-cuda") || underkeel::cuda_guard::active())
                && std::env::var_os("RAYON_NUM_THREADS").is_none() {
                let available = std::thread::available_parallelism().map_or(1, |n| n.get());
                let workers = (available / 2).clamp(1, 6);
                if let Err(err) = rayon::ThreadPoolBuilder::new().num_threads(workers).build_global() {
                    eprintln!("[underkeel] could not set CPU worker limit: {err}");
                }
            }
            let open_ui = args[1] == "ui";
            let mut host = "127.0.0.1".to_string();
            let mut port: u16 = 11434;
            let mut preload: Option<String> = None;
            let mut max_ctx: usize = 16384;
            let mut ngram_k: Option<usize> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" => { i += 1; host = args[i].clone(); }
                    "--port" => { i += 1; port = args[i].parse().expect("--port"); }
                    "--model" => { i += 1; preload = Some(args[i].clone()); }
                    "--ctx" => { i += 1; max_ctx = args[i].parse().expect("--ctx"); }
                    "--ngram" => { i += 1; ngram_k = Some(args[i].parse().expect("--ngram")); }
                    "--kv" => { i += 1; std::env::set_var("UNDERKEEL_KV", &args[i]); }
                    "--kv-f16" => { std::env::set_var("UNDERKEEL_KV", "f16"); }
                    "--compact" => { std::env::set_var("UNDERKEEL_AUTO_COMPACT", "1"); }
                    other => { eprintln!("Unknown flag: {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            if open_ui {
                let url = format!("http://{host}:{port}/");
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(350));
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    let _ = std::process::Command::new("open").arg(&url).status();
                    #[cfg(target_os = "windows")]
                    let _ = std::process::Command::new("cmd").args(["/C", "start", "", &url]).status();
                    #[cfg(all(unix, not(any(target_os = "macos", target_os = "ios"))))]
                    let _ = std::process::Command::new("xdg-open").arg(&url).status();
                });
            }
            if let Err(e) = run_server(&host, port, preload.as_deref(), max_ctx, ngram_k) {
                eprintln!("Server error: {e}");
                std::process::exit(1);
            }
        }
        "chainprobe" => {
            // PHASE29 (harness-only): micro-price of command-buffer
            // handoff components; see Runtime::chain_probe.
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                let k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(470);
                let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
                let mut rt = underkeel::core::Runtime::new().expect("Metal CORE runtime init failed");
                rt.chain_probe(k, reps);
            }
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            {
                eprintln!("chainprobe is a Metal harness probe; not available in this build");
                std::process::exit(1);
            }
        }
        "bench" => {
            if args.len() < 3 {
                eprintln!("Usage: underkeel bench <model> [--gen 64] [--prompt-len 32] [--ngram 2] [--kv f32|f16|q8_0]");
                std::process::exit(1);
            }
            let model_spec = &args[2];
            let mut gen = 64usize;
            let mut prompt_len = 5usize;
            let mut ngram_k: Option<usize> = None;
            let mut repeats = 2usize;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--gen" => { i += 1; gen = args[i].parse().expect("--gen"); }
                    "--prompt-len" => { i += 1; prompt_len = args[i].parse().expect("--prompt-len"); }
                    "--ngram" => { i += 1; ngram_k = Some(args[i].parse().expect("--ngram")); }
                    "--repeats" => { i += 1; repeats = args[i].parse().expect("--repeats"); }
                    "--kv" => { i += 1; std::env::set_var("UNDERKEEL_KV", &args[i]); }
                    "--kv-f16" => { std::env::set_var("UNDERKEEL_KV", "f16"); }
                    other => { eprintln!("Unknown flag: {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            let path = resolve_local(model_spec).unwrap_or_else(|| {
                eprintln!("Model '{model_spec}' not found locally. Run `underkeel pull {model_spec}`.");
                std::process::exit(1);
            });
            let max_ctx = (prompt_len + gen + 128).max(512);
            let t_load = std::time::Instant::now();
            let mut eng = match UnderkeelEngine::load(&path, model_spec, max_ctx) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            println!(
                "Loaded {} (arch={}, {:.2} GB) in {:.2}s",
                eng.model_name,
                eng.arch,
                eng.weight_bytes as f64 / 1e9,
                t_load.elapsed().as_secs_f64()
            );
            let seed_ids = eng.tokenizer.encode("The capital of France is", true, true);
            let mut prompt_ids = Vec::with_capacity(prompt_len);
            while prompt_ids.len() < prompt_len {
                prompt_ids.push(seed_ids[prompt_ids.len() % seed_ids.len()]);
            }
            let mut best = 0.0f64;
            for r in 0..repeats {
                let (pf, dc, n) = eng.bench_n1(&prompt_ids, gen, ngram_k);
                let tps = n as f64 / dc.max(1e-9);
                best = best.max(tps);
                println!(
                    "  run[{r}] prompt={prompt_len} gen={n} prefill={:.1}ms decode={:.1}ms ({:.2} tok/s)",
                    pf * 1e3,
                    dc * 1e3,
                    tps
                );
            }
            println!("Best decode throughput: {:.2} tok/s", best);
        }
        "fagate" => {
            // PHASE21 gate harness: decode-path KL gate (M2
            // instrument). Records greedy chains under the stock
            // config and replays them under the f16-KV and FA
            // configs in-process. See engine.rs fa_gate_run.
            if args.len() < 3 {
                eprintln!("Usage: underkeel fagate <model> [--gen 448] [--short-len 128] [--short-n 4] [--long-lens 1024,2048]");
                std::process::exit(1);
            }
            let model_spec = &args[2];
            let mut gen = 448usize;
            let mut short_len = 128usize;
            let mut short_n = 4usize;
            let mut long_lens: Vec<usize> = vec![1024, 2048];
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--gen" => { i += 1; gen = args[i].parse().expect("--gen"); }
                    "--short-len" => { i += 1; short_len = args[i].parse().expect("--short-len"); }
                    "--short-n" => { i += 1; short_n = args[i].parse().expect("--short-n"); }
                    "--long-lens" => {
                        i += 1;
                        long_lens = args[i]
                            .split(',')
                            .map(|s| s.trim().parse().expect("--long-lens"))
                            .collect();
                    }
                    other => { eprintln!("Unknown flag: {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            let path = resolve_local(model_spec).unwrap_or_else(|| {
                eprintln!("Model '{model_spec}' not found locally.");
                std::process::exit(1);
            });
            let max_long = long_lens.iter().max().cloned().unwrap_or(short_len);
            let max_ctx = (max_long + gen + 128).max(512);
            let mut eng = match UnderkeelEngine::load(&path, model_spec, max_ctx) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            println!("Loaded {} (arch={})", eng.model_name, eng.arch);
            let seeds = [
                "The capital of France is",
                "In a shocking turn of events, the committee announced",
                "The history of the steam engine begins in the first century",
                "The quick brown fox jumps over the lazy dog near the river bank",
                "Scientists at the university published a study showing that",
                "To make the sauce, first melt the butter in a large pan over medium heat",
            ];
            let mut prompts: Vec<Vec<u32>> = Vec::new();
            let mut build = |seed_idx: usize, len: usize| {
                let seed_ids = eng.tokenizer.encode(seeds[seed_idx % seeds.len()], true, true);
                let mut ids = Vec::with_capacity(len);
                while ids.len() < len {
                    ids.push(seed_ids[ids.len() % seed_ids.len()]);
                }
                prompts.push(ids);
            };
            for s in 0..short_n {
                build(s, short_len);
            }
            for (j, len) in long_lens.iter().enumerate() {
                build(j + 2, *len);
            }
            let total = prompts.len() * gen;
            println!(
                "fagate: {} prompts x {} gen = {} positions (short {}x{}, long {:?})",
                prompts.len(),
                gen,
                total,
                short_n,
                short_len,
                long_lens
            );
            eng.fa_gate_run(&prompts, gen);
        }
        "specverify" => {
            // SPEC-VERIFY M1 (prototype harness): env-gated end to end.
            if std::env::var("UNDERKEEL_SPEC_VERIFY").map(|v| v != "1").unwrap_or(true) {
                eprintln!("specverify requires UNDERKEEL_SPEC_VERIFY=1");
                std::process::exit(1);
            }
            if args.len() < 3 {
                eprintln!("Usage: underkeel specverify <model> [--k 2] [--mode check|bench|checkbig] [--prompt-len 128] [--passes 2] [--gen 64]");
                std::process::exit(1);
            }
            let model_spec = &args[2];
            let mut k = 2usize;
            let mut mode = "check".to_string();
            let mut prompt_len = 128usize;
            let mut passes = 2usize;
            let mut gen = 64usize;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--k" => { i += 1; k = args[i].parse().expect("--k"); }
                    "--mode" => { i += 1; mode = args[i].clone(); }
                    "--prompt-len" => { i += 1; prompt_len = args[i].parse().expect("--prompt-len"); }
                    "--passes" => { i += 1; passes = args[i].parse().expect("--passes"); }
                    "--gen" => { i += 1; gen = args[i].parse().expect("--gen"); }
                    "--kv" => { i += 1; std::env::set_var("UNDERKEEL_KV", &args[i]); }
                    other => { eprintln!("Unknown flag: {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            let path = resolve_local(model_spec).unwrap_or_else(|| {
                eprintln!("Model '{model_spec}' not found locally.");
                std::process::exit(1);
            });
            let max_ctx = (prompt_len + gen + 128).max(512);
            let mut eng = match UnderkeelEngine::load(&path, model_spec, max_ctx) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            println!("Loaded {} (arch={})", eng.model_name, eng.arch);
            let seeds = [
                "The capital of France is",
                "In a shocking turn of events, the committee announced",
                "The history of the steam engine begins in the first century",
                "The quick brown fox jumps over the lazy dog near the river bank",
                "Scientists at the university published a study showing that",
                "To make the sauce, first melt the butter in a large pan over medium heat",
            ];
            let mut prompts: Vec<Vec<u32>> = Vec::new();
            for s in seeds {
                let seed_ids = eng.tokenizer.encode(s, true, true);
                let mut ids = Vec::with_capacity(prompt_len);
                while ids.len() < prompt_len {
                    ids.push(seed_ids[ids.len() % seed_ids.len()]);
                }
                prompts.push(ids);
            }
            eng.spec_verify_run(&prompts, k, &mode, passes, gen);
        }
        "logitdump" => {
            // GPT-OSS Milestone A gate harness: env-gated end to end.
            if std::env::var("UNDERKEEL_LOGITDUMP").map(|v| v != "1").unwrap_or(true) {
                eprintln!("logitdump requires UNDERKEEL_LOGITDUMP=1");
                std::process::exit(1);
            }
            if args.len() < 5 {
                eprintln!("Usage: underkeel logitdump <model> <tokens.txt> <out.bin>");
                std::process::exit(1);
            }
            let path = resolve_local(&args[2]).unwrap_or_else(|| {
                eprintln!("Model '{}' not found locally.", args[2]);
                std::process::exit(1);
            });
            let text = std::fs::read_to_string(&args[3]).expect("read tokens file");
            let tokens: Vec<u32> = text
                .split_whitespace()
                .map(|s| s.parse().expect("token id"))
                .collect();
            let max_ctx = (tokens.len() + 128).max(512);
            let mut eng = match UnderkeelEngine::load(&path, &args[2], max_ctx) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            println!("Loaded {} (arch={})", eng.model_name, eng.arch);
            eng.logit_dump(&tokens, &args[4]);
        }

        "eval" => {
            if args.len() < 4 {
                eprintln!(
                    "Usage: underkeel eval <ppl|kl|niah|shift|all> <model> [options]\n\
                     Options:\n\
                       --file <path>          Text file for `ppl` (default: built-in corpus)\n\
                       --max-tokens <n>       Tokens for `ppl` (default: 512)\n\
                       --prefix-len <n>       Prefill tokens for `kl` (default: 128)\n\
                       --eval-tokens <n>      Scored tokens for `kl` (default: 32)\n\
                       --lengths <a,b,c>      Token lengths for `niah` (default: 2048,4096,8192)\n\
                       --depth <0..1>         Needle depth for `niah` (default: 0.5)\n\
                       --ctx <n>              Window size for `shift` (default: 512)\n\
                       --feed <n>             Overflow tokens for `shift` (default: 800)\n\
                       --kv <f32|f16|q8_0>    KV cache format (default: f32 for ppl, q8_0 for niah/shift)"
                );
                std::process::exit(1);
            }
            let mode = args[2].as_str();
            let model_spec = &args[3];
            let mut file_path: Option<String> = None;
            let mut max_tokens = 512usize;
            let mut prefix_len = 128usize;
            let mut eval_tokens = 32usize;
            let mut lengths: Vec<usize> = vec![2048, 4096, 8192];
            let mut depth = 0.5f64;
            let mut shift_ctx = 512usize;
            let mut shift_feed = 800usize;
            let mut kv_override: Option<KvFmt> = None;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--file" => { i += 1; file_path = Some(args[i].clone()); }
                    "--max-tokens" => { i += 1; max_tokens = args[i].parse().expect("--max-tokens"); }
                    "--prefix-len" => { i += 1; prefix_len = args[i].parse().expect("--prefix-len"); }
                    "--eval-tokens" => { i += 1; eval_tokens = args[i].parse().expect("--eval-tokens"); }
                    "--lengths" => {
                        i += 1;
                        lengths = args[i]
                            .split(',')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.trim().parse::<usize>().expect("--lengths"))
                            .collect();
                    }
                    "--depth" => { i += 1; depth = args[i].parse().expect("--depth"); }
                    "--ctx" => { i += 1; shift_ctx = args[i].parse().expect("--ctx"); }
                    "--feed" => { i += 1; shift_feed = args[i].parse().expect("--feed"); }
                    "--kv" => {
                        i += 1;
                        kv_override = Some(KvFmt::parse(&args[i]).unwrap_or_else(|| {
                            eprintln!("Invalid --kv '{}': expected f32, f16, or q8_0", args[i]);
                            std::process::exit(1);
                        }));
                    }
                    other => { eprintln!("Unknown flag: {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            let path = resolve_local(model_spec).unwrap_or_else(|| {
                eprintln!("Model '{model_spec}' not found locally. Run `underkeel pull {model_spec}`.");
                std::process::exit(1);
            });
            let corpus = match file_path {
                Some(fp) => std::fs::read_to_string(&fp).expect("read --file"),
                None => BUILTIN_CORPUS.to_string(),
            };
            match mode {
                "ppl" => {
                    let kv = kv_override.unwrap_or(KvFmt::F32);
                    if let Err(e) = run_eval_ppl(&path, model_spec, &corpus, max_tokens, kv) {
                        eprintln!("Eval error: {e}");
                        std::process::exit(1);
                    }
                }
                "kl" => {
                    if let Err(e) = run_eval_kl(&path, model_spec, prefix_len, eval_tokens) {
                        eprintln!("Eval error: {e}");
                        std::process::exit(1);
                    }
                }
                "niah" => {
                    let kv = kv_override.unwrap_or(KvFmt::Q8_0);
                    if let Err(e) = run_eval_niah(&path, model_spec, &lengths, depth, kv) {
                        eprintln!("Eval error: {e}");
                        std::process::exit(1);
                    }
                }
                "shift" => {
                    let kv = kv_override.unwrap_or(KvFmt::Q8_0);
                    if let Err(e) = run_eval_shift(&path, model_spec, shift_ctx, shift_feed, kv) {
                        eprintln!("Eval error: {e}");
                        std::process::exit(1);
                    }
                }
                "all" => {
                    let _ = run_eval_ppl(&path, model_spec, &corpus, max_tokens, kv_override.unwrap_or(KvFmt::F32));
                    println!();
                    let _ = run_eval_kl(&path, model_spec, prefix_len, eval_tokens);
                    println!();
                    let _ = run_eval_niah(&path, model_spec, &lengths, depth, kv_override.unwrap_or(KvFmt::Q8_0));
                    println!();
                    let _ = run_eval_shift(&path, model_spec, shift_ctx, shift_feed, kv_override.unwrap_or(KvFmt::Q8_0));
                }
                other => {
                    eprintln!("Unknown eval mode '{other}': expected ppl, kl, niah, shift, or all");
                    std::process::exit(1);
                }
            }
        }
        "run" => {
            if args.len() < 3 {
                eprintln!("Usage: underkeel run <model> [prompt] [options]");
                std::process::exit(1);
            }
            let model_spec = &args[2];
            let mut prompt_arg: Option<String> = None;
            let mut opts = GenerateOptions::default();
            let mut max_ctx = 4096usize;
            let mut raw_mode = false;
            let mut system_msg: Option<String> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--max-tokens" => { i += 1; opts.max_tokens = args[i].parse().expect("--max-tokens"); }
                    "--temp" => { i += 1; opts.sampling.temperature = args[i].parse().expect("--temp"); }
                    "--top-p" => { i += 1; opts.sampling.top_p = args[i].parse().expect("--top-p"); }
                    "--top-k" => { i += 1; opts.sampling.top_k = args[i].parse().expect("--top-k"); }
                    "--min-p" => { i += 1; opts.sampling.min_p = args[i].parse().expect("--min-p"); }
                    "--repeat-penalty" => { i += 1; opts.sampling.repeat_penalty = args[i].parse().expect("--repeat-penalty"); }
                    "--ngram" => { i += 1; opts.ngram_k = Some(args[i].parse().expect("--ngram")); }
                    "--ctx" => { i += 1; max_ctx = args[i].parse().expect("--ctx"); }
                    "--system" => { i += 1; system_msg = Some(args[i].clone()); }
                    "--thinking" => { opts.thinking = true; }
                    "--raw" => { raw_mode = true; }
                    "--kv" => { i += 1; std::env::set_var("UNDERKEEL_KV", &args[i]); }
                    "--kv-f16" => { std::env::set_var("UNDERKEEL_KV", "f16"); }
                    "--compact" => { opts.auto_compact = true; }
                    "--json" => { opts.json_mode = true; }
                    other if other.starts_with("--") => {
                        eprintln!("Unknown flag: {other}");
                        std::process::exit(1);
                    }
                    text => {
                        if let Some(ref mut p) = prompt_arg {
                            p.push(' ');
                            p.push_str(text);
                        } else {
                            prompt_arg = Some(text.to_string());
                        }
                    }
                }
                i += 1;
            }
            let path = match resolve_local(model_spec) {
                Some(p) => p,
                None => {
                    eprintln!("Model '{model_spec}' not found locally — pulling from Hugging Face...");
                    match pull_model(model_spec) {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("Error: {e}");
                            std::process::exit(1);
                        }
                    }
                }
            };
            let t_load = std::time::Instant::now();
            let mut eng = match UnderkeelEngine::load(&path, model_spec, max_ctx) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            eprintln!(
                "[underkeel] ready: {} ({}, {:.2} GB) in {:.2}s",
                eng.model_name,
                eng.arch,
                eng.weight_bytes as f64 / 1e9,
                t_load.elapsed().as_secs_f64()
            );

            if let Some(prompt) = prompt_arg {
                let mut stdout = io::stdout();
                let rep = if raw_mode {
                    eng.generate_stream(&prompt, &opts, |s| {
                        let _ = stdout.write_all(s.as_bytes());
                        let _ = stdout.flush();
                        true
                    })
                } else {
                    let mut msgs = Vec::new();
                    if let Some(sys) = system_msg {
                        msgs.push(ChatMessage { role: "system".into(), content: sys });
                    }
                    msgs.push(ChatMessage { role: "user".into(), content: prompt });
                    eng.chat_stream(&msgs, &opts, |s| {
                        let _ = stdout.write_all(s.as_bytes());
                        let _ = stdout.flush();
                        true
                    })
                };
                println!();
                let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                eprintln!(
                    "[underkeel] {} tok | {:.2} tok/s | prefill {:.0}ms (cache hits: {})",
                    rep.generated_tokens,
                    tps,
                    rep.prefill_s * 1e3,
                    rep.prefix_hits
                );
            } else {
                // Interactive multi-turn REPL with automatic KV prefix caching!
                println!("Interactive chat with {} (type /reset or /exit)\n", eng.model_name);
                let mut messages: Vec<ChatMessage> = Vec::new();
                if let Some(sys) = system_msg {
                    messages.push(ChatMessage { role: "system".into(), content: sys });
                }
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                loop {
                    print!(">>> ");
                    let _ = stdout.flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let input = line.trim();
                    if input.is_empty() {
                        continue;
                    }
                    if input == "/exit" || input == "/quit" {
                        break;
                    }
                    if input == "/reset" {
                        messages.clear();
                        eng.reset();
                        println!("[cleared conversation & KV cache]");
                        continue;
                    }
                    if input == "/compact" {
                        let (compacted, did) = eng.compact_messages_force(&messages);
                        if did {
                            messages = compacted;
                            println!("[compacted earlier turns into summary & refreshed KV cache]");
                        } else {
                            println!("[need at least 4 turns to compact]");
                        }
                        continue;
                    }
                    messages.push(ChatMessage { role: "user".into(), content: input.to_string() });
                    let rep = eng.chat_stream(&messages, &opts, |s| {
                        let _ = stdout.write_all(s.as_bytes());
                        let _ = stdout.flush();
                        true
                    });
                    println!();
                    let tps = rep.generated_tokens as f64 / rep.decode_s.max(1e-9);
                    eprintln!(
                        "[underkeel] {} tok | {:.2} tok/s | prefill {:.0}ms (kv hits: {}/{})\n",
                        rep.generated_tokens,
                        tps,
                        rep.prefill_s * 1e3,
                        rep.prefix_hits,
                        rep.prompt_tokens
                    );
                    messages.push(ChatMessage { role: "assistant".into(), content: rep.text });
                }
            }
        }
        other => {
            eprintln!("Unknown command: '{other}'\n");
            print_help();
            std::process::exit(1);
        }
    }
}
