# Underkeel Tool #2 — Quantization-mix designer ("bytes diet")

Rene asked (2026-12-03) whether the math tools can help *create* new
math that makes things better, not just measure faster. Tool #1
(roofline) measures a mix; this tool **designs** one: given a
bytes/token budget, it assigns a quantization format to every tensor
class so the predicted error is minimized — aimed at the two proven
bytes walls:

- **M1 Pro / Llama 3.2 3B:** GGUF moves 2.014 GB/token and already
  runs at ~91% of its effective-rate ceiling (Tool #1 validation).
  Kernel tuning is done there; fewer bytes is the only road.
- **Steam Deck / Gemma 4 12B:** 6.928 GB/token; at llama.cpp's
  sustained ~67 GB/s the ceiling is 9.67 tok/s, *below* the 10.37
  bar. Beating the bar at that rate needs ≤ ~6.46 GB/token.

Pure Python stdlib core (`mixdesign.py`), two front ends: CLI and
MCP server (`mixdesign_mcp.py`), sharing the one core — the Tool #1
pattern, held (see MCP-TEST.md: both routes, all agreement checks
PASS). **All format math and model configs are imported from Tool
#1** (`../roofline/roofline.py` + `models.json`); nothing is
duplicated.

## CLI

```
cd ~/workspace/underkeel-tools/mixdesign

python3 mixdesign.py census  --model llama-3.2-3b
python3 mixdesign.py design  --model llama-3.2-3b --device m1pro --cut-pct 10
python3 mixdesign.py design  --model gemma-4-12b  --device deck  --target-gb 6.46
python3 mixdesign.py design  --model qwen3-moe-30b --device m4max --target-toks 130
python3 mixdesign.py validate
python3 mixdesign.py list
```

`design` takes exactly one budget form: `--target-gb`,
`--cut-pct`, or `--target-toks` (+ `--device`, whose effective rate
from Tool #1 converts tok/s ↔ bytes/token).

## How it works

**Classes.** The model's per-token weight reads are split into
tensor classes (lm_head; attention q/k/v/o; FFN gate+up split
first/mid/last layer; FFN down split by the config's format groups;
MoE: router, expert gate+up first/mid/last, expert down groups).
Class byte counts are built from the same weight counts Tool #1's
`decode_components` uses, so the stock census reproduces Tool #1's
total exactly (validation (a), all five models, PASS). KV-cache
reads are a fixed term no requant can change and are carried
separately. The MoE router ships F32 — off the ladder — so it is
*pinned*: counted, never requantized by the solver.

**Ladder.** Only formats with a real dequant/matvec path in the
engine source (Step-0 snapshot census, 2026-12-03): **Q4_0, Q4_K,
Q5_K, Q6_K, Q8_0** (`keel.rs dequant_*_row` for q4_0/q4k/q5k/q6k/
q8_0; `gemma.rs` Q4_0/Q6_K; Deck `gpu.rs` the same family).
**Excluded, honestly:** Q5_0/Q5_1/Q4_1 (named in `gguf.rs`
`dtype_name`, no kernel) and IQ4_XS/Q3_K/Q2_K (names in
`registry.rs` only, no kernel). Consequence: the engine has
**nothing below 4.5 bpw today**, and both headline designs hit
exactly that floor — see below. Q4_0 and Q4_K tie at 4.5 bpw;
Q4_K dominates on prior error, so the solver takes the free
same-bytes Q4_0→Q4_K upgrade first.

**Solver.** Start every class on the cheapest rung; then a greedy
Lagrangian pass repeatedly buys the one-rung upgrade with the best
predicted error-reduction per extra byte until nothing else fits
the budget. (Greedy, not provably optimal — the ladder is 5 rungs,
the classes ~10, and every assignment is printed for audit.)

**Weights — labelled, editable; priors where unmeasured, MEASURED
where the campaign has measured.** Error-cost = Σ weights ×
sensitivity(class) × error(format), all from `sensitivity.json`.
The error priors (Q4_0 1.00, Q4_K 0.62, Q5_K 0.35, Q6_K 0.18, Q8_0
0.06) and most sensitivity weights are PRIORs encoding established
quantization practice. **Two classes are no longer priors:**
DIET-VERIFY-R1/R2 measured the Q6_K→Q4_K move per class on the M1
(lm_head 0.0719 KL/GB, ffn_down 0.2906 KL/GB — the down move costs
4.0× the head move per byte, the *reverse* of the prior, which
feared lm_head most), and `sensitivity_measured` now overrides
those two weights (lm_head 0.72, ffn_down 2.91, labelled MEASURED
with sources; the superseded priors are kept in
`sensitivity.priors-2026-12-03.json`). Every output prints each
class's weight with its basis. Error-cost is a ranking proxy — it
is NOT a predicted KL or perplexity. The verification protocol's
step 5 is how the next prior gets replaced. Full trail:
`../CALIBRATION.md`.

**Speed predictor — CALIBRATED haircut.** The design's tok/s is
predicted three ways: raw ceiling, uniform-efficiency (stock
pair's demonstrated efficiency applied unchanged), and calibrated:
uniform × (1 − a − b × down_share), a = 0.00708, b = 0.04460,
fitted on R1/R2's two measured diets (head-only held efficiency,
miss −0.71%; the down-containing diet slipped, miss −2.81%).
Labelled CALIBRATED — 2 points, 2 parameters, exact fit by
construction; a hypothesis the next diet measurement tests, not a
law. `validate` check (c) replays both cases permanently.

## Validation (run 2026-12-03)

- **(a) Stock reproduction — PASS, all 5 models.** Forced-stock
  census == Tool #1 total exactly: gemma-4-12b 6.9279, llama-3.1-8b
  4.6997, llama-3.2-3b 2.0142, qwen3-8b 4.7643, qwen3-moe-30b
  1.9878 GB/token. (The MoE census IS complete enough to design
  against — its classes come straight from Tool #1's census; its
  router is pinned F32.)
- **(b) Monotonicity — PASS.** Sweeping the target from 0% to 20%
  cut on both headline models: tightening never decreases predicted
  error-cost and never increases bytes; both sweeps flatten exactly
  at the ladder floor (1.822 / 6.668 GB/token) and stay there.
- **(c) Predictor calibration replay — PASS** (added 2026-12-03,
  calibration pass 1). The R1 combined and R2 V-HEAD assignments
  replayed through the predictor: uniform misses −2.81% / −0.71%
  shrink to −0.00% / +0.00% under the CALIBRATED haircut (exact on
  its own two fit points by construction — the check guards the
  machinery, not the law).
- **MCP — PASS both routes** (SDK in `.venv`, stdlib fallback):
  initialize, tools/list, one call per tool, clean `isError` on a
  bad model, and byte-level CLI-vs-MCP agreement on every call.
  See MCP-TEST.md.

## The two headline designs — BOTH TARGETS UNREACHABLE, loudly

This is the tool's most valuable output so far, and it is a
negative: **neither wall can be dieted past with the formats the
engine implements today.** Both models already sit at 4.5 bpw
almost everywhere; the only heavier classes are their Q6_K pieces.

### M1 — Llama 3.2 3B at a 10% cut (target 1.813 GB/token)

**Closest achievable: 1.822 GB/token (−9.6%)** — misses by 0.5%.
The whole diet is two moves; everything else is already at the
floor:

| class | stock | design | GB/token |
|---|---|---|---|
| lm_head (tied embd) | Q6_K 0.323 | Q4_K | 0.222 |
| ffn_down_g1 (14 layers) | Q6_K 0.289 | Q4_K | 0.198 |
| all other classes | Q4_K | Q4_K (unchanged) | 1.387 |
| fixed KV reads | — | — | 0.015 |

PREDICTED: ceiling 76.85 tok/s at the M1's 140 GB/s effective rate;
**70.2 tok/s if the pair's demonstrated 91% efficiency holds**
(stock verified 63.5); **68.23 tok/s under the CALIBRATED haircut**
— which is what R1 then measured, this design being calibration
point B. Error-cost vs stock: **+33.7% under the original priors;
+22.9% under the MEASURED weights** (calibration pass 1,
`../CALIBRATION.md`) — the diet's quality price, now known to sit
~80% in the down move, not the head move the priors feared, which
is why the KL gate decides whether this mix lives.

> **VERIFIED ON HARDWARE 2026-12-03 — REJECTED as designed**
> (~/workspace/underkeel-benchmarks/m1pro-2026-12-02/DIET-VERIFY-R1.md).
> Realized mix census/hash-proven exact (15 tensors changed, all other
> 240 byte-identical to stock); realized bytes 1.8191 GB/token weights
> (−9.57%, design −9.6%). QUALITY: mean D_KL(stock‖diet) = 0.032964,
> PPL +3.21% (14.4423 → 14.9064) — exceeds the PROPOSED tolerance
> below (0.02 / +2%), so the KL gate fails the mix; coherence PASS.
> SPEED: median 68.23 tok/s (4 interleaved sessions) — beats stock
> (+7.4% vs verified 63.5) but MISSES the 70.2 prediction by −2.8%
> because the 91% efficiency did not hold (88.8% realized; implied
> rate 127.9 → 124.3 GB/s). MLX record 74.6 still not broken
> (gap 1.17× → 1.09×).

> **R2 BISECTION 2026-12-03 — the damage is the down move's**
> (~/workspace/underkeel-benchmarks/m1pro-2026-12-02/DIET-VERIFY-R2.md).
> Each move built alone, census/hash-proven exact (V-HEAD: 1 tensor
> changed, 254 byte-identical; V-DOWN: 14 changed, 241 identical),
> same corpus/logits reference, self-KL floor re-verified at 0.
> V-HEAD (lm_head only, 1.9126 GB/token): mean D_KL = 0.007310,
> PPL +0.55% — PASSES the PROPOSED tolerance on both terms; raced:
> median 66.40 tok/s (+4.6% vs verified 63.5), efficiency 90.7%
> (the ~91% held; naive prediction missed by only −0.7%).
> V-DOWN (ffn_down Q6_K half only, 1.9233 GB/token): mean D_KL =
> 0.026419, PPL +2.66% — fails both proposed terms; not raced.
> The split is ADDITIVE (singles sum to 102% of the combined KL;
> PPL deltas sum exactly): ffn_down ≈ 80% of the damage, lm_head
> ≈ 22% — per byte saved the down move costs 4.0× the head move
> (0.291 vs 0.072 KL/GB), inverting this doc's sensitivity prior,
> which feared lm_head most (flagged, not applied). Coherence PASS
> for both singles. No tolerance ratified, no variant shipped;
> the design predictions above remain untouched.

> **CALIBRATION APPLIED 2026-12-03** (Rene's order; trail in
> `../CALIBRATION.md`): the flagged prior inversion above is now
> applied — lm_head/ffn_down carry MEASURED weights in
> `sensitivity.json` — and the R1/R2 efficiency split is encoded as
> the predictor's CALIBRATED haircut. Still no tolerance ratified,
> no variant shipped; and per Rene's 2026-12-03 ruling the races
> stay on stock files regardless.

### Deck — Gemma 4 12B at ≤ 6.46 GB/token (the bar-beating budget)

**Closest achievable: 6.668 GB/token (−3.8%)** — misses by 3.2%.
One real move plus a free one:

| class | stock | design | GB/token |
|---|---|---|---|
| lm_head (tied embd) | Q6_K 0.826 | Q4_K | 0.566 |
| every weight class | Q4_0 | Q4_K (same bytes, lower prior error) | 5.552 |
| fixed KV reads | — | — | 0.050 |

PREDICTED: ceiling 10.05 tok/s at llama.cpp's 67 GB/s — **still
below the 10.37 bar even at the floor**; 5.66 tok/s if Underkeel's
demonstrated 56% efficiency holds (stock verified 5.45), 5.62
under the CALIBRATED haircut (this design removes no down bytes,
so only the intercept applies). Two
honest consequences: (1) the Q4_0→Q4_K reclass is a free quality
upgrade (design error-cost −27.9% vs stock under the original
priors; **−36.0% under the MEASURED weights**, since Gemma's large
down class now weighs 2.91) at zero
bytes — worth doing on its own; (2) **beating the Deck bar needs a
sub-4.5-bpw format the engine doesn't have** (IQ4_XS at 4.25 bpw
would put ~6.3 GB/token in reach) or a better in-situ rate — an
engine project, not a requant. The bytes road and the megakernel
road are now both mapped to their ends; the remaining Deck road is
rate (in-situ 37.8 vs 67 GB/s), which no diet fixes.

## Verification protocol (printed with every design)

A design is a plan until, on-device: (1) re-quantize with
llama.cpp quantize per-tensor overrides and diff the realized mix
against the design; (2) KL gate by the campaign's method
(`eval kl --prefix-len 300 --eval-tokens 48` vs the stock file) —
**proposed tolerance: PPL shift ≤ +2%, mean D_KL ≤ 0.02, labelled
PROPOSED because the campaign's exactness bars were written for
kernel changes (weights unchanged); no requant tolerance exists
yet and this one must be ratified before use**; generation md5
*will* differ — expected, not a failure; (3) 256-token greedy
coherence read by a human; (4) re-race under the model's campaign
protocol — the mix counts only if its median beats the stock
mix's verified number; (5) any failed gate refutes the mix, gets
recorded with its KL number, and raises that class's sensitivity
weight in `sensitivity.json` — a measurement replacing a prior.

## MCP server

`mixdesign_mcp.py` exposes `mixdesign_census`, `mixdesign_design`,
`mixdesign_validate`, `mixdesign_list` over stdio. SDK-first
(official `mcp` in `.venv`) with the stdlib JSON-RPC fallback in
the same file — Tool #1's pattern, held.

```json
{
  "mcpServers": {
    "underkeel-mixdesign": {
      "command": "/home/hatch/workspace/underkeel-tools/mixdesign/.venv/bin/python",
      "args": ["/home/hatch/workspace/underkeel-tools/mixdesign/mixdesign_mcp.py"]
    }
  }
}
```

SDK-free variant: replace the command with `/usr/bin/python3`.
Honest limit (same as Tool #1): registering the snippet is a
per-harness step; the CLI is the always-works fallback, and both
share one core so they cannot drift.
