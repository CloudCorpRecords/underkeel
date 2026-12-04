# Underkeel Tool #7 (roadmap) — specsim: speculative-decoding round simulator

The fifth tool built. Numbering follows the roadmap, not build
order: roadmap slots #3 (geometry screen runner), #5 (slice-table
reconciler) and #6 (occupancy estimator) are reserved for their
named candidates, so specsim takes **#7** — the same convention
that made the verdict tool #4 while third built.

**Why it exists.** The speculative axis is now an iteration loop
(verify-path milestones on the M4), and every iteration needs the
end-to-end prediction recomputed the moment a new verify curve is
measured. The litmus did this math by hand, twice, under two
estimators — because the naive iid acceptance formula misprices
badly. Measured conditional acceptance decays hard (for the MoE
pair, P(run≥2 | run≥1) = 0.29 against α = 0.636), so expected
tokens per round must come from the **empirical run-length
distribution** wherever one was measured — and the iid number must
still be shown, because the gap between the two estimators is
itself information. specsim makes the pricing mechanical: verify
curve in, both estimators out, in seconds.

Pure Python stdlib core (`specsim.py`), two front ends: CLI and
MCP server (`specsim_mcp.py`), sharing the one core — the
Tool #1/#2/#4 pattern, held (see MCP-TEST.md: both routes, all
agreement checks PASS).

## The accounting (the litmus's, exactly)

```
round cost  = k * draft_ms_per_token + verify(k)
tokens out  = E[min(run, k)] + 1        <- the +1 is the bonus token
predicted tok/s = 1000 * E / round cost
break-even verify budget(k) = E * baseline_ms - k * draft_ms
```

The **bonus token**: a verify pass always yields one token beyond
the accepted drafts — the target's own corrected token at the
first rejection position, or one extra token after a full accept.
Its logits are computed by the same pass, so it costs no extra
draft or verify time. This is SPECULATIVE-LITMUS §3/§4's
accounting (`E_emp = mean(min(run,k)) + 1`), not a new choice.

**Estimators, always side by side, never blended:**

- **iid** — runs geometric with P(run≥j) = α^j:
  E = (1 − α^(k+1)) / (1 − α). Supports an `alpha_offset`
  (the litmus's α ± 0.1 sensitivity), applied to iid only.
- **empirical** — E = 1 + Σ_{j≤k} P(run≥j), survival taken from
  recorded runs, a survival vector, or a conditional-acceptance
  vector.

Neither estimator is a bound on the other — see validation (d).

## CLI

```
cd ~/workspace/underkeel-tools/specsim

# the M1 situation: prototype verify fit, MoE + 0.6B draft
python3 specsim.py predict --profile moe-qwen3-0.6b \
    --verify-fixed 3.2 --verify-marginal 5.9 --k 2,4,8

# an explicit measured verify table, with the alpha+0.1 iid view
python3 specsim.py predict --profile moe-qwen3-0.6b \
    --verify-table 2:29.4,4:36.6,8:50.5 --alpha-offset 0.1

# the litmus's most-used number: how much verify budget is there?
python3 specsim.py breakeven --profile moe-qwen3-0.6b --k 2,4,8

python3 specsim.py profiles     # the three measured presets
python3 specsim.py validate     # the checks below
```

`--json` as the first argument prints the full result object
(that is what the MCP agreement test compares). Custom profiles
can be given inline instead of a preset: `--runs 4,0,1,...`,
`--survival ...`, `--conditional ...`, or `--alpha ...`, with
`--draft-ms`, `--baseline-ms`, `--bar` overrides.

**Verify input** is either a linear fit `{fixed_ms, marginal_ms}`
(verify(k) = fixed + marginal·k — the form M1's decomposition
produced) or an explicit `{table_ms}` (a missing k is an error,
never an interpolation).

## Acceptance profiles (`profiles.json`)

Data files, not code — future lanes load measurements instead of
retyping them. All three are the litmus's measured pairs
(SPECULATIVE-LITMUS §2/§3, 11 corpus-anchored blocks each, with
the run distributions recorded verbatim):

| Preset | Target + draft | α | Draft ms/tok | Baseline |
|---|---|---|---|---|
| `moe-qwen3-0.6b` | Qwen3-MoE 30B + Qwen3 0.6B | 0.636 | 2.056 | 8.28 ms (bar 122.32) |
| `llama8b-llama1b` | Llama 3.1 8B + Llama 3.2 1B | 0.455 | 2.514 | 11.10 ms (bar 99.03) |
| `llama8b-llama3b` | Llama 3.1 8B + Llama 3.2 3B | 0.636 | 5.498 | 11.10 ms (bar 99.03) |

## Validation (run 2026-12-03, `specsim.py validate` — ALL PASS)

References are SPECULATIVE-LITMUS.md and SPEC-VERIFY-M1.md; the
tool was checked against their published numbers, never the
reverse.

- **(a) Litmus best cell — PASS.** Prefill verify table
  (29.4 ms @k=2), MoE profile, iid at α+0.1: tool **67.97**
  vs litmus **68.0** tok/s (Δ −0.05%).
- **(a2) Litmus empirical table — PASS.** Same inputs, empirical
  estimator: **54.25** vs **54.3** (Δ −0.08%).
- **(b) Litmus counterfactual — PASS.** Bytes-floor verify at
  390 GB/s, empirical: k=2 **151.72** vs **151.8** (Δ −0.05%),
  k=4 **95.27** vs **95.2** (Δ +0.07%). **Input reconstruction,
  disclosed:** the litmus publishes verify *bytes* (union model:
  3.07 GB @k=2, 4.98 @k=4) and a rounded floor (7.9 ms @k=2);
  the tool's ms inputs are reconstructed as bytes·1000/390
  (7.87 ms @k=2). No other inputs needed reconstruction.
- **(c) M1 reality check — PASS.** M1's measured verify fit
  (fixed 3.2 + marginal 5.9/row → 15.0 ms @k=2), empirical:
  **95.13** tok/s vs the ~95 M1 quoted (Δ +0.14%; against M1's
  measured-point variant, 14.94 ms → 95.5, the delta is −0.4%).
- **(d) Estimator relationship — PASS, and read this one.**
  The commissioning premise for this check was "empirical ≤ iid
  on the litmus profiles, because the decay makes iid
  optimistic." **The source data falsifies that as a universal.**
  The tool reproduces the litmus's own documented relationship
  exactly: empirical ≤ iid for MoE (k=8: 2.00 vs 2.70) and
  Llama+3B (2.27 vs 2.70) at every k — but empirical **exceeds**
  iid for Llama+1B at k=4 (2.00 vs 1.80) and k=8 (**2.36 vs
  1.83**), because one of its 11 blocks was a full accept
  (run = 8) and the iid formula has no way to know. The litmus
  says this itself (§3: the geometric formula "understates it
  for the 1B pair (1.83 vs 2.36 — one full-accept block)").
  So check (d) passes iff the tool matches the *source*, and
  the falsified premise is recorded here and in CALIBRATION.md
  rather than enforced. A simulator that clamped empirical to
  iid would be wrong in the direction the data already refuted.
- **(e) Break-even budgets — PASS.** Against the litmus §4
  table (empirical): MoE k=2 **10.94** vs 10.9 ms; MoE k=8
  **0.112** vs 0.1; Llama+1B k=2 **13.14** vs 13.1; Llama+3B
  k=8 **−18.76** vs −18.8. (The litmus publishes budgets
  rounded to 0.1 ms, so spots pass within 5% relative or
  0.06 ms absolute; the MoE k=8 "12% delta" is the litmus's
  own rounding of the exact 0.112 the tool computes.)

**Disagreements with the campaign record: none in the record
itself** — every published litmus/M1 number is reproduced within
0.4%. The one disagreement is with the *brief's* premise (d),
resolved in the source's favour and logged (CALIBRATION.md,
pass 3).

## MCP server

`specsim_mcp.py` exposes `specsim_predict`, `specsim_breakeven`,
`specsim_profiles`, `specsim_validate` over stdio. SDK-first
(official `mcp` in `.venv`) with the stdlib JSON-RPC fallback in
the same file — the established pattern, held.

```json
{
  "mcpServers": {
    "underkeel-specsim": {
      "command": "/home/hatch/workspace/underkeel-tools/specsim/.venv/bin/python",
      "args": ["/home/hatch/workspace/underkeel-tools/specsim/specsim_mcp.py"]
    }
  }
}
```

SDK-free variant: replace the command with `/usr/bin/python3`.
Honest limit (same as Tools #1/#2/#4): registering the snippet
is a per-harness step; the CLI is the always-works fallback, and
both share one core so they cannot drift.
