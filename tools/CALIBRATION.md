# Underkeel tools — calibration log

Rene's rule (2026-12-03 13:55 PT): "anything we learned that didn't
hit right because the tool was wrong, we adjust the tool so it
becomes more correct." The code in these tools executes exactly;
what drifts is the constants and priors inside them. Every
tool-vs-device disagreement gets an entry here and a tool update in
the same pass — or an explicit no-change note with the reason.
Standing rule also at the top of TOOLS-ROADMAP.md.

---

## 2026-12-03 — Calibration pass 1 (sources: DIET-VERIFY-R1.md, DIET-VERIFY-R2.md, M1 Pro)

### Entry 1 — mixdesign sensitivity priors were INVERTED (lm_head vs ffn_down)

- **What the tool said:** `sensitivity.json` priors feared lm_head
  most (3.0) and rated ffn_down at 1.8. The M1 headline design's
  predicted error-cost (+33.7%) leaned on the head move being the
  expensive one.
- **What the device measured:** R2 bisected the two moves on the M1.
  Per GB/token saved, lm_head costs 0.0719 KL/GB (D_KL 0.007310 over
  0.1016 GB) and ffn_down costs 0.2906 KL/GB (D_KL 0.026419 over
  0.0909 GB) — **the down move is 4.0× more expensive per byte**;
  damage split ~80/20 down/head; additivity confirmed (singles sum
  to 102% of the combined KL, PPL deltas sum exactly).
- **What changed:** `mixdesign/sensitivity.json` gained a
  `sensitivity_measured` section: lm_head weight 3.0 (PRIOR) →
  **0.72 (MEASURED)**, ffn_down 1.8 (PRIOR) → **2.91 (MEASURED)**,
  each = measured KL/GB × 10 (a pure rescale; only ratios carry
  information in the solver), each labelled MEASURED with its R2
  source line. Measured entries override priors in `mixdesign.py`
  (`sens_weight`/`sens_basis`); every output now prints each class's
  weight with its basis. All other classes keep PRIOR labels —
  including `experts_down`: the measurement was dense ffn_down on
  Llama 3.2 3B, and an MoE expert-down class is not the same tensor
  class, so it stays PRIOR until its own measurement exists. The old
  priors are preserved in `sensitivity.priors-2026-12-03.json`.
- **Effect, re-derived:** both headline targets sit below the ladder
  floor, so their assignments are floor-bound and unchanged
  (M1 closest 1.822 GB/token; Deck Gemma closest 6.668) — but the
  predicted prices moved: M1 design error-cost **+33.7% → +22.9%**;
  Gemma design error-cost **−27.9% → −36.0%** (the free Q4_0→Q4_K
  upgrade on Gemma's large down class is worth more now that down
  weighs 2.91). At a budget where the solver actually chooses (M1,
  cut 0% = stock bytes), the behaviour flips exactly as the
  measurement says it should: under the old priors the solver bought
  lm_head back to Q5_K and left ffn_down_g1 at Q5_K; under measured
  weights it leaves lm_head at Q4_K (the cheap move) and restores
  ffn_down_g1 fully to Q6_K, g2 to Q5_K — **it now protects the down
  move and spends the head move**, the reverse of the prior design.
- **Regression:** census still reproduces Tool #1's totals exactly
  for all 5 models (the census is bytes; weights never touch it);
  monotonicity sweeps pass on both headline models, flattening at
  the same floors (1.822 / 6.668); MCP tests green (below).

### Entry 2 — roofline M4 effective-rate constant was stale (390 → 414 GB/s)

- **What the tool said:** `roofline/models.json` carried
  `m4max.effective_gbs = 390`, "best demonstrated whole-model
  in-graph rate (dense 8B, Phase 3 report)" — and its own validation
  caught the contradiction: Qwen3 8B's current verified 86.87 tok/s
  implies 413.9 GB/s whole-model, *above* the constant (predict
  showed the absurd "106% of ceiling").
- **What the device measured:** Phase 11's dense spot
  (ROUND15-PHASE11-REPORT.md): Qwen3 8B verified median 86.87 tok/s
  on the current build × Tool #1's modelled 4.764 GB/token =
  **413.9 GB/s whole-model**. Phases 12–14 produced no fresher
  whole-model dense rate (Phase 12's ~295 GB/s is a gate+up kernel
  figure, a different quantity; Phase 13/14 formals are the MoE,
  whose whole-token average is lower by construction). Llama 3.1
  8B's implied ~423.5 GB/s (90.11 tok/s, same Phase 11 report)
  corroborates the class but rests on the same assumed Q4_K_M
  recipe, so the validation-flagged 414 is the defensible figure.
- **What changed:** `effective_gbs` 390 → **414**, label rewritten
  with source + date, a 414 entry added to `observed[]`, and a
  `calibration_note` field recording the change. **The old value is
  not deleted:** the Phase 3 390 observation remains in `observed[]`
  with its source — it was a true measurement of an older build.
- **Effect (predict deltas, M4):** MoE effective ceiling
  196.20 → **208.27 tok/s**, verified 119.05 now **57%** of it
  (was 61%); Qwen3 8B ceiling 81.86 → **86.90**, verified share
  106% → **100%** (by construction — it is the source point);
  Llama 3.1 8B ceiling 82.98 → **88.09**, share 109% → **102%**
  (still >100%: Llama's implied 423 exceeds the chosen constant —
  stated, not smoothed over). Deck/M1 constants untouched; Deck
  predict output byte-identical.
- **Regression:** roofline validations (a)/(b)/(c) re-run — all
  bytes-based and identical: MoE total 1.988 GB/token, modelled file
  −0.2% vs recorded; gate+up pairing 352 GB/s (published ~354);
  Q6_K down 0.2477 GB at the Phase 3/7 marginal → 170.8 GB/s (the
  wall), at Phase 11's 0.77 ms skip → 321.7 (the known time-basis
  disagreement, unchanged — it was never a bytes error); M1 3B
  census 2.014 GB/token. MCP tests green (below).

### Entry 3 — mixdesign speed predictor assumed uniform efficiency (now CALIBRATED haircut)

- **What the tool said:** `predicted_tok_s_if_efficiency_holds`
  scaled the design ceiling by the stock pair's demonstrated
  efficiency, uniformly — implicitly assuming a diet keeps the
  stock efficiency (~91% on the M1 pair).
- **What the device measured:** R2's head-only diet held efficiency
  (90.7%; prediction 66.87 vs measured 66.40, miss **−0.71%**).
  R1's combined diet slipped (88.8%; prediction 70.21 vs measured
  68.23, miss **−2.81%**). The haircut lives in the down move: its
  removed bytes were Q6_K (not the fastest-streaming class) and the
  fixed non-bytes slice dilutes the win (Amdahl) — R1's own
  decomposition.
- **What changed:** `sensitivity.json` gained
  `predictor_calibration`: factor = 1 − a − b × down_share, with
  a = 0.00708, b = 0.04460 fitted on the two points (down_share =
  share of removed weight bytes from down-projection classes;
  V-HEAD 0.000, combined 0.4725). `api_design` now also emits
  `predicted_tok_s_calibrated` with the factor and down_share
  shown, labelled **CALIBRATED (2 points — a hypothesis, not a
  law: two points, two parameters, exact fit by construction)**.
  The uniform prediction is still printed beside it.
- **Effect (replay through the calibrated predictor):** V-HEAD
  66.87 → **66.40** (miss −0.71% → **+0.00%**); combined 70.21 →
  **68.23** (miss −2.81% → **−0.00%**). The misses shrink to zero
  *because the fit is exact on its own two points* — the honest
  claim is narrower: the predictor now has the right *form*
  (an intercept plus a down-share slope), and the next diet
  measurement will test it rather than be explained by it. The
  replay is a permanent check: `mixdesign.py validate` check (c)
  fails if the calibrated miss ever stops beating the uniform miss
  on these two cases. Side effect on the live designs: the M1
  headline design's calibrated prediction is 68.23 tok/s (vs
  uniform 70.21) — matching what R1 actually measured, as it must,
  since that design IS calibration point B; Gemma's design removes
  no down bytes (down_share 0), so only the intercept applies:
  5.66 → 5.62 tok/s.

### Entry 4 — verdict tool: CHECKED, NO CHANGE

- Tool #4's four validations all *agreed* with the campaign's own
  conclusions under its pre-fixed constants (Phase 13 anomaly
  flagged at z = 10.52; both NOISE cases reproduced; the Phase 12
  WIN reproduced; formal NO-RECORD on 119.05 vs bar 122.32). No
  device measurement contradicts any verdict-tool constant, so
  there is nothing to calibrate. **No change made** — recorded here
  so the absence of an edit is a decision, not an oversight.

---

## 2026-12-03 — Calibration pass 2 (source: ROUND21-PHASE17-REPORT.md, M4 Max)

### Entry 5 — roofline dense-8B O-proj format was a recipe assumption (Q5_K → Q4_K, both files)

- **What the tool said:** `roofline/models.json` modelled both dense
  8B files' O-projection as Q5_K (0.6875 B/w) from the assumed
  Q4_K_M recipe class: Qwen3 8B attention_o **0.415 GB**, total
  **4.764 GB/token**; Llama 3.1 8B attention_o **0.369 GB**, total
  **4.700 GB/token**. Phase 17's slice tables used graph-exact bytes
  and flagged the tool total as +1.2% over the Qwen census.
- **What the device measured:** Phase 17's op-graph census (the
  shipped dense ablation harness dumping the real decode graphs,
  counts exact, OTHER 0) read the files' O bytes directly:
  Qwen3 8B O = **0.340 GB** and Llama 3.1 8B O = **0.302 GB** —
  both are Q4_K (0.5625 B/w) in the actual files. The tool's
  down/head/gate+up components matched the census exactly, so this
  was a config error in one entry, not a method error. The mandate
  named Qwen3 8B; Llama carried the identical error from the
  identical assumption and the same census measured both, so both
  are fixed in this pass.
- **What changed:** `o_fmt` Q5_K → **Q4_K** in the `qwen3-8b` and
  `llama-3.1-8b` entries; both `source` strings now mark the O
  entry RECORD (Phase 17 census) with this entry cited. Nothing
  else in the configs moved.
- **Effect:** Qwen3 8B total **4.764 → 4.689 GB/token**
  (attention_o 0.415 → 0.340, census-exact); Llama 3.1 8B total
  **4.700 → 4.633** (attention_o 0.369 → 0.302, census-exact).
  Against the graph censuses (4.709 / 4.650) both totals now sit
  −0.4% under, and the residual is fully attributed: the tool
  models Q+KV at 0.510 vs the census's 0.529 (Llama 0.453 vs
  0.470) because 18 of Qwen's (16 of Llama's) V tensors are Q6_K —
  the split-parity layers — and the schema's single `v_fmt` cannot
  express the parity split. **Named residual, not hidden:** closing
  it needs a byte-model schema extension (per-parity V formats),
  not a constant tweak. Predict knock-on (M4): Qwen3 8B effective
  ceiling 86.90 → **88.3 tok/s**; Llama 88.09 → **89.4**. One
  interaction with Entry 2, stated plainly: the 414 GB/s constant
  was derived as 86.87 tok/s × the *old* 4.764 GB/token; with
  corrected bytes Qwen's implied whole-model rate is ~407
  (graph-exact 408 in Phase 17) and Llama's ~417 — the constant
  now sits between two census-corrected measurements instead of
  on one. **No change to 414 this pass** (Phase 17's own tables
  cross-validated against it at 408/417); flagged here as a watch
  item for the next calibration pass. Mixdesign's census follows
  automatically — it shares Tool #1's core, so its dense-8B totals
  move with this fix and cannot drift from it.
- **Regression:** roofline validations (a)/(b)/(c) re-run after the
  fix — all PASS, byte-identical where the fix does not reach:
  (a) MoE total 1.9878 GB/token, gate+up @1.93 ms → 352.1 GB/s,
  whole token @8.81 ms → 225.6; (b) M1 3B total 2.0142 GB/token;
  (c) Q6_K down 0.2477 GB → 170.8 GB/s @1.45 ms (the wall) and
  321.7 @0.77 ms (the known time-basis disagreement, unchanged —
  never a bytes error).

### MCP regression (pass 1 — both touched tools, re-run 2026-12-03 after pass 1)

- **roofline:** SDK route and stdlib route — all four agreement
  checks PASS (predict == CLI core, now at ceiling 208.27 with the
  414 constant flowing identically through both front ends; bytes,
  implied, formats PASS); the deliberate bad-model call returns a
  clean `isError` on both routes. (Pass 2 changed config data only,
  no code; the CLI checks above exercise the same core the MCP
  server wraps.)
- **mixdesign:** SDK route and stdlib route — ALL PASS: list,
  census, both headline designs, and validate (which now includes
  calibration replay check (c)) agree byte-level with the CLI; bad
  call returns a clean `isError`.
- **verdict:** untouched by this pass (Entry 4).

### Campaign context note

Rene ruled (2026-12-03 13:54 PT) that races stay on stock files.
Nothing in this pass ships a diet or changes a race configuration:
mixdesign remains a knowledge/design tool, and this calibration is
about its correctness — the next time it prices a move, it prices
it with measurements where measurements exist.

---

## 2026-12-03 — Calibration pass 3 (source: SPECULATIVE-LITMUS.md + SPEC-VERIFY-M1.md, via Tool #7 specsim validation)

### Entry 6 — the premise "empirical E ≤ iid E always" is FALSE; the litmus's arithmetic is verified correct

- **What was assumed:** specsim's commissioning brief specified a
  validation check (d): the empirical expected-tokens estimate must
  never exceed the iid geometric estimate on the litmus profiles,
  "because the decay makes iid optimistic" — an exceedance was to
  be treated as an implementation bug.
- **What the source data says:** the litmus's own §3 documents the
  opposite for one pair: for Llama 8B + 3.2 1B, the geometric
  formula *understates* E (iid 1.83 vs empirical 2.36 at k=8),
  because one of the 11 measured blocks was a full accept
  (run = 8) — a heavy tail the iid model cannot represent at
  α = 0.455. Empirical also exceeds iid at k=4 for that pair
  (2.00 vs 1.80). For the MoE and Llama+3B pairs the assumed
  direction does hold at every k (empirical ≤ iid), because their
  conditional acceptance decays below α throughout.
- **What changed:** no litmus number changed — specsim's
  validation *reproduces* every published litmus/M1 figure within
  0.4% (best cell 67.97 vs 68.0; empirical table 54.25 vs 54.3;
  counterfactual 151.72 vs 151.8 and 95.27 vs 95.2; M1 reality
  check 95.13 vs ~95; break-even spots 10.94/0.112/13.14/−18.76
  vs the litmus's 0.1 ms-rounded 10.9/0.1/13.1/−18.8), so the
  litmus's arithmetic is verified, not corrected. What changed is
  the rule the tooling carries: **neither estimator is a bound on
  the other.** specsim's check (d) passes iff the tool reproduces
  the source's documented per-pair relationship, and both
  estimators are always reported side by side, never blended and
  never clamped. Recorded here because the falsified premise was
  written into a tool brief — exactly the class of stale constant
  this log exists to catch; the constant was in the instructions,
  not the code.
- **MCP regression (pass 3):** specsim — SDK route and stdlib
  route, ALL PASS: profiles, predict (linear-fit and table
  variants), breakeven, and validate agree byte-level with the
  CLI; the deliberate bad-profile call returns a clean `isError`
  on both routes. (Pass 3 touched no earlier tool.)

---

## 2026-12-03 — Calibration pass 4 (source: SPEC-VERIFY-M2.md / spec-verify-m2/PROGRESS.md, M4 Max measurements)

### Entry 7 — the M2 pricing priors misjudged both steps, in opposite directions; the batch-kernel small-rows rate is now a measured constant

- **What was assumed (M1 §4 / M2 pricing, written before M2 was
  built):** (a) union grouping would save −0.4…−0.8 ms at k=2,
  pricing the win as dispatch-count only; (b) the batch matvec
  would stream the shared matrices at the demonstrated 390–414
  GB/s class, putting Step 2 at 262–287 GB/s — on the 285 flip
  line.
- **What the device says (M4 Max, 2026-12-03, idle-gated pooled
  medians + an interleaved same-window A/B):** (a) grouping saved
  **−1.59 ms** at k=2 (14.890 → 13.299 ms) — roughly 2–4× the
  priced range; the per-slot indexed dual+down dispatches were
  costing latency the dispatch count alone did not capture.
  (b) The keel `*_batch` kernels at verify row counts (3 rows at
  k=2, 5 at k=4) run at an effective **~235 GB/s (k=2) / ~255
  GB/s (k=4)** on the shared stream — not 390–414. Their win is
  real but smaller than priced: −0.70 ms at k=2, −3.56 ms at k=4
  (same-window A/B deltas). Final k=2 verify: 13.09 ms = 234.5
  GB/s vs the priced 262–287 range.
- **What changed:** no tool code — the miss was in the pricing
  priors M1 §4 handed to M2, not in roofline/specsim arithmetic
  (specsim replays the litmus and the measured M2 curve
  consistently; Entry 6 stands). The constants this log now
  carries for any future verify pricing: **batch-kernel
  effective rate at rows ≤5 ≈ 235–255 GB/s on M4 Max** (prefill
  tile geometry underfills at small row counts; do not price
  small-rows batch work at the 414 ceiling), and **grouped-dual
  dispatch savings at k=2 ≈ −1.6 ms per pass** on this pass
  shape (scale by slot count, not by dispatch count alone).
  The 285 GB/s flip threshold itself was NOT recalibrated: it is
  derived from the draft/baseline economics (specsim break-even
  vs the 122.32 bar at k=2 is 12.57 ms iid / 10.75 ms empirical),
  and the measured 13.09 ms misses even the iid break-even — the
  threshold did its job.

## 2026-12-03 — Calibration pass 5 (source: ROUND27-PHASE23-REPORT.md, M4 Max measurements)

- **What the tool said:** verdict `formal` mode, given the mode-4
  session medians {121.20, 119.01, 121.64}, returned **RECORD**
  against the standing 120.84 bar (median 121.20 > 120.84, no
  anomalous sessions). The same tool's `compare` on the paired
  session series returned WIN for both FA configs vs stock and
  NOISE between them.
- **What the device says:** the formal ran in a window whose
  same-evening stock formal was **119.29** — 1.3% below the
  window the 120.84 bar was booked in (stock bookends
  119.61 → 119.72, stable, AC at both ends; the window was
  slower, not contaminated). The mode-4 median is real but
  window-relative; its paired median against the simpler mode 3
  is negative (−1.03) and the pair series disagrees in sign with
  the unpaired median (the tool's own drift-artifact class).
- **What changed:** no tool code. Booking rule recorded: a
  `formal`-vs-bar verdict is a claim only when the window's
  control (stock) series reproduces the bar's class; otherwise
  it books as WINDOW-RELATIVE and the paired `compare` verdict
  is the phase's result — which is the primacy the tool's own
  README already states ("the primary statistic is the paired
  delta"). Named future tool revision (not built): `formal`
  accepts a `--control` series and downgrades RECORD to
  WINDOW-RELATIVE when the control median misses the bar by
  more than the pair noise band.
- **Ablation-harness note (no tool code — the Phase 17/19 skip
  arms are driven by hand):** single-invocation skip-arm deltas
  for sub-0.3 ms slices are window-state noise on this machine.
  Stock p2 at p128 priced 0.138 (Phase 22), 0.777, and 0.206
  ms/tok in three windows tonight; the 0.777 arm stepped
  mid-run. Interleaved paired rotations bound p2 at 0.14–0.21
  in two of three windows and reproduce Phase 22's v3 slices
  (p1 0.45, p2 0.17). Rule for future phases: sub-0.3 ms
  slices require paired rotations with bookends; a
  single-invocation delta is an upper-bound screen only, and
  all ablation deltas are bounds on a critical-path position
  (latency re-hides), never a partition of the token.

## 2026-12-03 — Calibration pass 6 (source: Phase 24 window work, M4 Max measurements)

- **What the standing assumption said:** Phase 23's report left
  the evening window oscillation (~7% bimodal at minute scale,
  three contamination episodes) with a leading hypothesis of
  battery-on-AC power-state oscillation (adapter unable to hold
  charge under sustained GPU load at 34-41% charge), no
  co-resident process ever caught.
- **What the device says:** in a verified-clean window (14
  stock iterations, 21:47-21:54 PT) readings are flat — medians
  118.8-121.3, no bimodality, no drift with time-under-load —
  while charge ROSE steadily (42->44%; 34->48% across the
  evening). The power-state hypothesis is not supported. Every
  Phase 24 episode instead has a named sibling-lane cause,
  caught live: (1) 21:45, 45-58 tok/s — the gpt-oss lane's
  `ref_logits_u1` reference job (13 GB RSS, ~4 min lifetime);
  (2) 22:02, 21-27 tok/s — the memory-H2H lane's 32k-context
  q8_0 bench, later proven HUNG in
  `-[_MTLCommandBuffer waitUntilCompleted]` (1502/1503 samples,
  CPU time frozen at 0:17 across 14 min) — a saturated GPU
  behind a never-completing command buffer. Both jobs are
  minutes-long and begin/end between periodic ps checks, which
  is why Phase 23 never caught one. Three lanes share this
  machine (kernel line, gpt-oss A, memory H2H); their jobs ARE
  the window weather.
- **What changed:** no tool code. Booking discipline recorded:
  (a) before any booked set, sweep ps for sibling-lane
  signatures (`footwrap`, `memdriver`, `ref_logits`, foreign
  `underkeel bench/run`) — a clean sweep plus agreeing
  bookends is the window proof, replacing the charge-% watch;
  (b) charge % is not a usable covariate on this machine at
  minute scale (gauge jumped 34->42% in 9 min under load);
  (c) a co-resident HUNG command buffer is a distinct failure
  class from a busy one: it does not clear on the job's own
  schedule, and ps alone cannot distinguish it — CPU-time
  frozen across minutes plus a `sample` stack in
  waitUntilCompleted can. Do not book into it; do not kill
  another lane's process; report it to the parent with the
  evidence.

## 2026-12-04 — Calibration pass 7 (source: ROUND31-PHASE27-GPTOSS-B2-REPORT.md, M4 Max measurements)

- **What the standing assumption said:** command buffers on a
  single Metal queue execute in commit order, so an async submit
  path only needs CPU waits where the CPU consumes GPU results
  (the router's read of the post-attention hidden).
- **What the device says:** false for this engine's buffers. The
  core buffers are created HazardTrackingModeUntracked
  (buf_opts/untracked_on), and with untracked resources the queue
  provides NO cross-buffer ordering: in the unchained async build,
  GPU timestamps showed the attention buffer's GPUStartTime
  preceding the previous experts buffer's GPUEndTime in 1472/1472
  checks (23 per token — every layer), and generation corrupted
  NONDETERMINISTICALLY (two runs, two wrong md5s; Gate 2 argmax
  ~20%). The sync design's correctness came from its CPU waits,
  not from the queue. Bisect record: waiting the experts buffer
  before encoding attention restored byte-identity; waiting the
  attention buffer after commit did not. A shared-event chain
  (each buffer waits the previous buffer's signal, signals its
  own at the end) restored exact ordering — 0 overlaps — with
  the async structure's gains intact.
- **What changed:** no tool code. Rules recorded: (a) any future
  async/overlapped submission on untracked buffers must carry an
  explicit ordering mechanism (event chain or waits) and prove
  it with GPU-timestamp overlap counts, not with output checks
  alone — the corrupt build still produced coherent text for
  ~6 tokens; (b) segment "wall" prices from the sync path
  (P26TIMING) conflate GPU span with serialization: attention
  priced 5.5 ms by wall was 2.1 ms of GPU span. Segment prices
  quoted for lever selection must come from GPU spans
  (GPUStartTime/GPUEndTime) once an async path exists, or be
  labelled wall-with-serialization.

## 2026-12-04 — Calibration pass 8 (source: ROUND35-PHASE31 report, M4 Max measurements)

- **What the tool said:** verdict `formal` returned NO-RECORD for
  the Phase 31 flipped-default set at every size tried — n=3
  (flags 122.92, z=60), n=4 (same session, z=11.4), the
  3-session subset without that session (flags its own new max,
  122.12, z=6.07), and n=7 (flags a different session, 123.80,
  z=5.04). The same day's Qwen3-8B dense set flagged its max
  session too (87.41, z=4.38).
- **What the device says:** every flagged session's raw runs are
  uniform (no single-run spike), adjacent arms in the same
  minutes are normal or equally warm, sweeps are clean, AC at
  both ends. This is Phase 30's documented tight-cluster failure
  mode, now with a phase's worth of instances: when a series'
  session medians sit within ~0.5 tok/s of each other, robust-z
  flags whichever point deviates most, at any n, and extending
  the set just moves the flag to the new max.
- **What changed:** no tool code. The refusal is the safe
  direction (a formal that cannot rest on a flagged session
  should not book), and booking discipline absorbed it: no
  Phase 31 booking rests on a flagged set — the keeper stands
  on its paired screen evidence, the bar did not move, and the
  formal is a named remainder. Named future revisions (not
  built): pass 5's `formal --control` downgrade, and an
  IQR/MAD floor below which the anomaly scan reports
  UNINFORMATIVE instead of flagging a session. Until one is
  built, the standing cure is Phase 30's: answer a flag with a
  contamination check and disclose it wherever the number is
  discussed — and accept NO-RECORD when the flag persists.
