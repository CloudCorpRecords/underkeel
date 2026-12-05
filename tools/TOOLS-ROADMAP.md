# Underkeel tools roadmap

**STANDING CALIBRATION RULE (Rene, 2026-12-03):** every
tool-vs-device disagreement gets a calibration entry in
`CALIBRATION.md` and a tool update in the same pass — or an
explicit no-change note saying why. The code executes exactly;
what drifts is the constants and priors inside the tools, and a
measurement always outranks a prior. Calibration pass 1
(2026-12-03) corrected mixdesign's inverted sensitivity priors
and its uniform-efficiency predictor, and roofline's stale M4
effective rate (390 → 414 GB/s); the verdict tool was checked and
needed no change. See `CALIBRATION.md` for the full trail.

Tool #1 (roofline / bytes-moved calculator) is built:
`roofline/roofline.py` (CLI) + `roofline/roofline_mcp.py` (MCP).

Tool #2 (quantization-mix designer, "bytes diet") is built:
`mixdesign/mixdesign.py` (CLI) + `mixdesign/mixdesign_mcp.py`
(MCP) — the generative counterpart to Tool #1, importing Tool #1's
core for all format math. The CLI+MCP-over-one-core pattern held
unchanged (both MCP routes pass, byte-level CLI agreement). First
finding: both headline bytes targets (M1 3B −10%, Deck Gemma
≤6.46 GB/token) are UNREACHABLE inside the engine's implemented
format ladder — nothing below 4.5 bpw exists in the engine today;
closest achievable 1.822 and 6.668 GB/token. See mixdesign/README.md.

Tool #4 (A/B verdict statistics with anomaly flagging — candidate
#4 below; numbering follows this roadmap, not build order) is
built: `verdict/verdict.py` (CLI) + `verdict/verdict_mcp.py`
(MCP). The pattern held again (both MCP routes pass, byte-level
CLI agreement). It mechanicalizes the campaign's A/B protocol:
paired-delta verdicts (WIN/LOSS/NOISE/INSUFFICIENT) against a
MAD noise band, robust-z anomaly flagging that blocks a clean
win on a contaminated side (the Phase 13 509.9 ms fake-record
print is validation case (a)), and the formal RECORD/NO-RECORD
protocol — which, run on the current sessions, returns NO-RECORD
(119.05 vs bar 122.32), matching the campaign. See
verdict/README.md.

Tool #7 (speculative-decoding round simulator, "specsim" — a new
candidate added when the speculative axis became an iteration
loop; numbering follows this roadmap, not build order: it is the
fifth tool built, and slots #3/#5/#6 below stay reserved for
their named candidates) is built: `specsim/specsim.py` (CLI) +
`specsim/specsim_mcp.py` (MCP). The pattern held again (both
MCP routes pass, byte-level CLI agreement). It prices a
speculative round from a measured verify curve (linear fit or
ms-per-k table) and a measured acceptance profile, under BOTH
estimators side by side — iid geometric and empirical
run-distribution — because the litmus proved the iid formula
misprices in both directions (overstates MoE 2.70 vs 2.00,
understates Llama+1B 1.83 vs 2.36). The litmus's three measured
profiles ship as presets in `specsim/profiles.json`. Validation
reproduces every published litmus/M1 number within 0.4% (best
cell 68.0, counterfactual 151.8, M1 ~95, the break-even table);
the one disagreement was with the commissioning brief's premise
that empirical ≤ iid always — falsified by the source data and
logged in CALIBRATION.md pass 3. See specsim/README.md.

**Standing pattern for every tool below (set by Tool #1):** one core
module with `api_*` functions returning structured results; a CLI for
humans and scripts; an MCP wrapper over the same core (official `mcp`
SDK in a per-tool venv when importable, hand-rolled stdlib JSON-RPC
fallback otherwise); a real client test proving CLI and MCP agree.
No tool ships as MCP-only or CLI-only, and no logic is ever duplicated
between the two front ends.

## Next candidates (not built yet)

- **Tool #3 — Geometry screen runner.** Drives the rows/threadgroup/
  simdgroup screens (Q4_K/Q5_K/dual geometry, split-K counts) as one
  declarative sweep with bookends interleaved by construction, instead
  of a hand-written shell driver per phase. Value: every phase since
  Phase 8 re-invents the same screen driver, and the one invalid
  micro-bench (Phase 4) happened precisely because the harness was ad
  hoc.

- **Tool #4 — A/B verdict statistics with anomaly flagging. BUILT**
  (see the built list above and `verdict/README.md`).

- **Tool #5 — Slice-table reconciler.** Diffs two phases' ablation
  tables, separates shipped-keeper deltas from interaction
  redistribution, and refuses to let a component claim a win the
  token total didn't see. Value: Phase 10 did this reconciliation by
  hand (it caught the router marginal being misread as a sel win);
  Phases 11+ keep producing sub-splits whose skip-deltas overlap, and
  the Q6_K 0.77 ms misreading the roofline validation caught is
  exactly the error this tool exists to prevent.

- **Tool #6 — Occupancy estimator.** Given a kernel's threadgroup
  size, register/threadgroup-memory class, and grid, estimates
  co-resident waves per GPU and flags grids above the measured
  ceilings (Deck fat-kernel ~64 waves, M4 spin-contention onset
  >768 TG). Value: both megakernel milestones spent their first days
  rediscovering residency limits empirically — one of them by losing
  the device four times.

- **Tool #7 — Speculative-decoding round simulator (specsim).
  BUILT** (see the built list above and `specsim/README.md`).
