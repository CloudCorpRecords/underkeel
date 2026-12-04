# Underkeel Tool #4 (roadmap) — Bench verdict statistics

The third tool built; it is candidate **#4** on the roadmap (the
geometry screen runner keeps #3 — numbering follows the roadmap,
not build order). Rene's standing rule is that a result counts only
on read-back, and the campaign's A/B protocol — interleaved cycles,
bookends, pair-win counting, median-of-sessions formals — was
hand-rolled by every M4 phase, with anomalies caught by human eyes.
Phase 13's 509.9 ms bookend (125.50 tok/s during a cargo-build
window, against a 122.32 bar) would have been a **fake record** if
quoted. This tool makes the verdict mechanical: the same checks,
run the same way, every time.

Pure Python stdlib core (`verdict.py`), two front ends: CLI and MCP
server (`verdict_mcp.py`), sharing the one core — the Tool #1/#2
pattern, held (see MCP-TEST.md: both routes, all agreement checks
PASS).

## CLI

```
cd ~/workspace/underkeel-tools/verdict

python3 verdict.py compare --a @stock.txt --b "538.7,541.1,544.4,548.0,547.7" --metric lower
python3 verdict.py compare --a "119.0,118.7,120.5" --b "121.0,120.8,121.4" --metric higher
python3 verdict.py compare --a ... --b ... --metric lower --acknowledge-anomalies
python3 verdict.py anomaly --series "539.6,548.9,509.9,549.2,551.4" --metric lower
python3 verdict.py formal  --sessions "119.05,118.72,120.49" --bar 122.32 --metric higher
python3 verdict.py formal  --sessions "..." --vs-sessions "..." --metric higher
python3 verdict.py validate
```

Series input: comma/whitespace numbers inline, a JSON array, or
`@file` (CSV / whitespace / JSON). `--metric higher` = tok/s,
`--metric lower` = ms. `--json` as the first argument prints the
full result object (that is what the MCP agreement test compares).

## How the verdict works

All thresholds are constants at the top of `verdict.py`, in one
place: `MIN_PAIRS=3`, `MIN_SESSIONS=3`, `WIN_PAIR_FRACTION=0.6`,
`TIE_EPS_REL=0.0005` (a pair delta within 0.05% of scale is a tie),
`ANOMALY_Z=3.5`, `WARMUP_RUN=3`.

**`compare`** pairs the series by position (the interleaved cycle
order). The primary statistic is the **paired delta** — per-cycle
B−A, signed so positive means B is better — because pairing cancels
cycle drift (thermal/order effects hit both sides of a cycle
together). Verdict vocabulary, fixed:

- **WIN** — median paired delta exceeds the pair noise band (the
  MAD of the paired deltas) AND pair wins are a majority
  (≥60% of decided pairs) AND the unpaired median delta agrees in
  sign. **LOSS** is the mirror.
- **NOISE** — the delta is inside the noise band, or the pair wins
  split, or the paired and unpaired medians disagree in sign (the
  drift-artifact class: Phase 13's NSG1, whose unpaired median said
  "better" while its paired median said "worse").
- **INSUFFICIENT** — fewer than `MIN_PAIRS` pairs and the delta is
  *outside* the within-side noise band (IQR): interesting, but a
  screen of single bests can never call a win. (With too few pairs
  and a delta *inside* the IQR band, the verdict is NOISE — the
  formal version of the campaign's screen-level "inside noise".)

**Anomaly gate.** Both sides are scanned (robust z via median/MAD,
flag at z > 3.5; MAD=0 falls back to 0.1% of |median|). Anomalies
are reported, never dropped. If the *winning* side carries an
unacknowledged anomaly, a clean WIN/LOSS is **refused**: the
verdict becomes `ANOMALY-PRESENT` with the would-be verdict kept in
the output. With `--acknowledge-anomalies` the verdict stands and
is stamped `ANOMALY-PRESENT`. A side benefit of the median/MAD
design, verified while building this: a *lone* anomalous point in
an interleaved series usually cannot manufacture a win by itself —
the median paired delta resists it — it can only block one. The
fake-record risk lives in single prints and session medians, which
is what `anomaly` and `formal` guard.

**Warmup drift** (softer warning, reported alongside): ≥3
same-sign successive differences at the head of a series while the
head point sits outside the series' IQR band.

**`formal`** is the record protocol: **RECORD** only if the median
of ≥3 session medians beats the bar (a `--bar` value or the median
of `--vs-sessions`) AND no session is anomalous; else **NO-RECORD**
with the reason(s).

## Validation (run 2026-12-03, `verdict.py validate` — ALL PASS)

Every series below is copied from the cited campaign report; no
threshold was tuned after seeing the outcomes — the constants above
were fixed before the validation ran, and all four campaign cases
landed with margin.

- **(a) Phase 13 anomaly — PASS.** Bookend series assembled from
  ROUND17-PHASE13-REPORT.md (NR-screen stock bookend endpoints
  539.6 / 551.4, Q5K-screen bookend 548.9, the anomalous **509.9**,
  immediate re-runs 549.2 / 551.4): the scan flags **509.9 only**
  (robust z = 10.52); the 539.6 endpoint sits at z = 2.51, under
  the bar. Companion check (a2): a candidate series carrying 509.9
  gets **no clean verdict** unacknowledged (`ANOMALY-PRESENT`,
  would-be WIN preserved), and proceeds **stamped** when
  acknowledged.
- **(b) NOISE — PASS, twice.**
  (b1) Phase 13 Q5_K O-proj 2×2, the campaign's "inside noise"
  call. The screen recorded single invocation bests, so side A is
  **reconstructed** from the default-config bookends recorded in
  the same report (539.6 / 548.9 / 549.2 / 551.4) and side B is the
  single recorded 2×2 best (547.8) — stated plainly: this is a
  reconstruction, not a recorded paired series. Tool: median delta
  **1.25 ms** inside the within-side IQR band **±3.18 ms** →
  **NOISE**. (b2) Phase 13 NR2_NSG1 vs NR2, a fully recorded
  interleaved A/B the campaign called "inside its own variance":
  paired median delta **−4.2 ms** (it actually favors NR2) inside
  the pair band **±6.5 ms**, pair wins 2–3, and the unpaired/paired
  sign disagreement fires too → **NOISE**.
- **(c) WIN — PASS.** Phase 12 dual NSG2 vs stock, recorded
  interleaved A/B (ROUND16-PHASE12-REPORT.md): stock [559.1,
  559.9, 558.0, 551.6, 551.9] vs NSG2 [538.7, 541.1, 544.4, 548.0,
  547.7] ms/64tok. Tool: pair wins **5–0**, median paired delta
  **+13.6 ms (+2.44%)** vs pair noise band **±6.8** → **WIN** —
  the keeper the campaign shipped (formal median 115.36 → 117.25).
- **(d) Formal — PASS.** Current record state: Underkeel MoE
  sessions 119.05 / 118.72 / 120.49 vs bar 122.32 → median
  **119.05**, no anomalous sessions (largest session z = 2.94) →
  **NO-RECORD**, matching the campaign's standing verdict.
- **(e) Warmup — PASS (SYNTHETIC, labelled).** No recorded
  campaign series isolates warmup drift, so the check runs on a
  synthetic settling series; it is a self-test of the detector,
  not campaign evidence.

**Disagreements with the campaign: none.** All four campaign cases
reproduce the campaign's own conclusions under the pre-fixed
constants. The one judgment the tool *sharpens*: the Q5_K screen's
"inside noise" was called on single bests — under this protocol
that evidence class can produce NOISE or INSUFFICIENT, never a
win, which is exactly how the campaign treated it (no A/B was
spent). No threshold changes were needed or made.

## MCP server

`verdict_mcp.py` exposes `verdict_compare`, `verdict_anomaly`,
`verdict_formal`, `verdict_validate` over stdio. SDK-first
(official `mcp` in `.venv`) with the stdlib JSON-RPC fallback in
the same file — the Tool #1/#2 pattern, held.

```json
{
  "mcpServers": {
    "underkeel-verdict": {
      "command": "/home/hatch/workspace/underkeel-tools/verdict/.venv/bin/python",
      "args": ["/home/hatch/workspace/underkeel-tools/verdict/verdict_mcp.py"]
    }
  }
}
```

SDK-free variant: replace the command with `/usr/bin/python3`.
Honest limit (same as Tools #1/#2): registering the snippet is a
per-harness step; the CLI is the always-works fallback, and both
share one core so they cannot drift.
