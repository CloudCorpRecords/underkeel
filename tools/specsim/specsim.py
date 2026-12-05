#!/usr/bin/env python3
"""Underkeel Tool #7 (roadmap) - specsim: speculative-decoding round simulator.

Numbering follows TOOLS-ROADMAP.md, not build order: this is the
fifth tool built, but roadmap slots #3 (geometry screen runner),
#5 (slice-table reconciler) and #6 (occupancy estimator) are
reserved for their named candidates, so specsim takes #7 - the
same convention that made the verdict tool #4 while third built.

WHY THIS EXISTS: the speculative axis is now an iteration loop
(verify-path milestones on the M4). Every iteration measures a
verify-cost curve and needs the end-to-end prediction recomputed
instantly. The litmus (SPECULATIVE-LITMUS.md) did this math by
hand, twice, under two estimators - because the naive iid formula
misprices badly: measured conditional acceptance decays hard
(P(run>=2 | run>=1) = 0.29-0.43, well below alpha), so expected
tokens per round must come from the EMPIRICAL run-length
distribution wherever one was measured. This tool makes the
pricing mechanical and keeps both estimators side by side, never
blended.

THE ACCOUNTING (identical to the litmus, sections 3-4):
  round cost  = k * draft_ms_per_token + verify(k)
  tokens out  = E[min(run, k)] + 1
The +1 is the BONUS TOKEN: the verify pass always yields one
additional token beyond the accepted drafts - the target's own
corrected token at the first rejection position, or one extra
token after a full accept. It is produced by the same verify pass
(the logits at that position are already computed), so no extra
draft or verify cost is charged for it. verify(k) is the marginal
cost of scoring the k drafted positions in one pass.
  predicted tok/s = 1000 * E / round_cost_ms
  break-even verify budget(k) = E * baseline_ms_per_token
                                - k * draft_ms_per_token
(the largest verify(k) that still ties the baseline; against a
bar, baseline_ms_per_token is replaced by 1000 / bar_tok_s).

ESTIMATORS:
  iid       - run lengths geometric with P(run>=j) = alpha^j:
              E = (1 - alpha^(k+1)) / (1 - alpha).
  empirical - run lengths from a measured distribution:
              E = 1 + sum_{j=1..k} P(run>=j), with the survival
              probabilities taken from recorded runs, a survival
              vector, or a conditional-acceptance vector.
Neither estimator is treated as a bound on the other. The litmus
documents iid OVERSTATING the MoE pair (2.70 vs 2.00 at k=8) and
UNDERSTATING the Llama+1B pair (1.83 vs 2.36 - one full-accept
block in n=11). Any tool that silently picked one would inherit
one of those errors; specsim always shows both.

Pure Python stdlib. One core (the api_* functions), two front
ends: this CLI and specsim_mcp.py. They share the core, so they
can never disagree (proven in MCP-TEST.md).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES_PATH = os.path.join(HERE, "profiles.json")
DEFAULT_KS = (2, 4, 8)


# ------------------------------------------------------------------
# Acceptance profiles
# ------------------------------------------------------------------
def _load_presets():
    with open(PROFILES_PATH) as f:
        data = json.load(f)
    return {p["name"]: p for p in data["profiles"]}


def api_profiles():
    """List the shipped measured acceptance profiles (metadata)."""
    presets = _load_presets()
    out = []
    for name in sorted(presets):
        p = presets[name]
        out.append({
            "name": name,
            "label": p.get("label"),
            "target": p.get("target"),
            "draft": p.get("draft"),
            "alpha": p.get("alpha"),
            "n_blocks": p.get("n_blocks"),
            "draft_ms_per_token": p.get("draft_ms_per_token"),
            "baseline_ms_per_token": p.get("baseline_ms_per_token"),
            "bar_tok_s": p.get("bar_tok_s"),
            "source": p.get("source"),
        })
    return {"profiles": out}


def api_profile(name):
    """One preset, in full (including its run distribution)."""
    presets = _load_presets()
    if name not in presets:
        raise ValueError(
            f"unknown profile '{name}'; known: {sorted(presets)}")
    return presets[name]


def _resolve_profile(profile):
    """A profile may be a preset name (string) or a dict with any of
    alpha / runs / survival / conditional, plus optional cost fields."""
    if profile is None:
        raise ValueError("a profile is required (preset name or dict)")
    if isinstance(profile, str):
        return api_profile(profile)
    if isinstance(profile, dict):
        return dict(profile)
    raise ValueError("profile must be a preset name or an object")


def _survival(profile, kmax):
    """P(run >= j) for j = 1..kmax, from runs / survival / conditional.

    Returns None if the profile carries no empirical distribution.
    Runs were measured with a cap (the litmus used k=8 blocks), so
    for j beyond the largest recorded run the survival is 0 - the
    same convention the litmus's E_emp uses (mean(min(run,k)) + 1).
    """
    runs = profile.get("runs")
    if runs:
        runs = [int(r) for r in runs]
        n = len(runs)
        return [sum(1 for r in runs if r >= j) / n
                for j in range(1, kmax + 1)]
    surv = profile.get("survival")
    if surv:
        surv = [float(s) for s in surv]
        return [surv[j - 1] if j <= len(surv) else 0.0
                for j in range(1, kmax + 1)]
    cond = profile.get("conditional")
    if cond:
        cond = [float(c) for c in cond]
        out, acc = [], 1.0
        for j in range(1, kmax + 1):
            acc *= cond[j - 1] if j <= len(cond) else cond[-1]
            out.append(acc)
        return out
    return None


def _alpha_of(profile, survival):
    """alpha = P(run >= 1): explicit field wins; else survival[0]."""
    if profile.get("alpha") is not None:
        return float(profile["alpha"])
    if survival:
        return survival[0]
    return None


def _estimator_Es(profile, ks, alpha_offset=0.0):
    """Expected tokens/round per estimator per k.

    Returns {"iid": {k: E} or None, "empirical": {k: E} or None,
    "alpha": alpha used for iid (after offset), "alpha_base": ...,
    "survival": [P(run>=j)] or None, "conditional": [...] or None}.
    """
    kmax = max(ks)
    survival = _survival(profile, kmax)
    alpha_base = _alpha_of(profile, survival)
    out = {"iid": None, "empirical": None, "survival": survival,
           "alpha_base": alpha_base, "alpha": None, "conditional": None}
    if survival:
        out["empirical"] = {
            k: 1.0 + sum(survival[:k]) for k in ks}
        cond = []
        prev = 1.0
        for s in survival:
            cond.append(s / prev if prev > 0 else 0.0)
            prev = s
        out["conditional"] = cond
    if alpha_base is not None:
        alpha = min(max(alpha_base + alpha_offset, 0.0), 0.999999)
        out["alpha"] = alpha
        if alpha <= 0:
            out["iid"] = {k: 1.0 for k in ks}
        else:
            out["iid"] = {
                k: (1.0 - alpha ** (k + 1)) / (1.0 - alpha) for k in ks}
    return out


# ------------------------------------------------------------------
# Verify cost
# ------------------------------------------------------------------
def _verify_fn(verify):
    """verify spec -> function of k returning ms.

    {"fixed_ms": F, "marginal_ms": M}  -> F + M*k
    {"table_ms": {k: ms, ...}}        -> exact lookup (missing k is
                                         an error, never interpolated)
    """
    if not isinstance(verify, dict):
        raise ValueError("verify must be an object: "
                         "{fixed_ms, marginal_ms} or {table_ms}")
    if "table_ms" in verify and verify["table_ms"] is not None:
        table = {int(k): float(v) for k, v in verify["table_ms"].items()}

        def from_table(k):
            if k not in table:
                raise ValueError(
                    f"verify table has no entry for k={k} "
                    f"(has {sorted(table)})")
            return table[k]
        return from_table, {"kind": "table", "table_ms":
                            {str(k): v for k, v in sorted(table.items())}}
    if "fixed_ms" in verify or "marginal_ms" in verify:
        fixed = float(verify.get("fixed_ms", 0.0))
        marginal = float(verify.get("marginal_ms", 0.0))

        def linear(k):
            return fixed + marginal * k
        return linear, {"kind": "fixed+marginal", "fixed_ms": fixed,
                        "marginal_ms": marginal}
    raise ValueError("verify must carry fixed_ms/marginal_ms or table_ms")


def _pick(explicit, profile, field):
    if explicit is not None:
        return float(explicit)
    if profile.get(field) is not None:
        return float(profile[field])
    raise ValueError(f"{field} not given and the profile does not carry it")


def _verdict(tok_s, baseline_tok_s, bar_tok_s):
    if bar_tok_s is not None and tok_s > bar_tok_s:
        return "BEATS-BAR"
    if tok_s > baseline_tok_s:
        return "BEATS-BASELINE"
    return "BELOW-BASELINE"


def _r(x):
    return round(float(x), 4) if x is not None else None


# ------------------------------------------------------------------
# predict
# ------------------------------------------------------------------
def api_predict(verify=None, draft_ms_per_token=None, profile=None,
                ks=None, baseline_ms_per_token=None, bar_tok_s=None,
                alpha_offset=0.0):
    """Price speculative rounds for each k, per estimator.

    verify: {fixed_ms, marginal_ms} or {table_ms: {k: ms}}.
    profile: preset name or acceptance-profile dict. draft and
    baseline fall back to the profile's measured fields. bar_tok_s
    is the verdict bar (e.g. the MLX median); the baseline is the
    target's own current median. alpha_offset shifts alpha for the
    iid estimator only (the litmus's alpha +/- 0.1 sensitivity);
    the empirical estimator always uses the measured distribution.
    """
    prof = _resolve_profile(profile)
    ks = [int(k) for k in (ks if ks else DEFAULT_KS)]
    if any(k < 1 for k in ks):
        raise ValueError("k values must be >= 1")
    draft = _pick(draft_ms_per_token, prof, "draft_ms_per_token")
    base_ms = _pick(baseline_ms_per_token, prof, "baseline_ms_per_token")
    if bar_tok_s is None and prof.get("bar_tok_s") is not None:
        bar_tok_s = float(prof["bar_tok_s"])
    bar_tok_s = float(bar_tok_s) if bar_tok_s is not None else None
    vfn, vspec = _verify_fn(verify)
    est = _estimator_Es(prof, ks, alpha_offset)
    base_tok_s = 1000.0 / base_ms
    bar_ms = 1000.0 / bar_tok_s if bar_tok_s else None

    rows = []
    for k in ks:
        vms = vfn(k)
        draft_cost = k * draft
        row = {"k": k, "verify_ms": _r(vms),
               "draft_cost_ms": _r(draft_cost),
               "estimators": {}}
        for name in ("iid", "empirical"):
            es = est[name]
            if es is None:
                row["estimators"][name] = None
                continue
            e = es[k]
            cost = draft_cost + vms
            tok_s = 1000.0 * e / cost
            row["estimators"][name] = {
                "expected_tokens_per_round": _r(e),
                "round_cost_ms": _r(cost),
                "predicted_tok_s": _r(tok_s),
                "predicted_ms_per_token": _r(cost / e),
                "speedup_vs_baseline": _r(base_ms / (cost / e)),
                "verdict_vs_bar": _verdict(tok_s, base_tok_s, bar_tok_s),
                "breakeven_verify_ms": _r(e * base_ms - draft_cost),
                "breakeven_verify_ms_bar": _r(
                    e * bar_ms - draft_cost) if bar_ms else None,
            }
        rows.append(row)
    return {
        "profile": prof.get("name") or prof.get("label") or "custom",
        "profile_source": prof.get("source"),
        "verify": vspec,
        "draft_ms_per_token": draft,
        "baseline_ms_per_token": base_ms,
        "baseline_tok_s": _r(base_tok_s),
        "bar_tok_s": bar_tok_s,
        "alpha_base": est["alpha_base"],
        "alpha_iid": est["alpha"],
        "alpha_offset": alpha_offset,
        "survival": [_r(s) for s in est["survival"]]
                    if est["survival"] else None,
        "conditional_acceptance": [_r(c) for c in est["conditional"]]
                    if est["conditional"] else None,
        "rows": rows,
    }


# ------------------------------------------------------------------
# breakeven
# ------------------------------------------------------------------
def api_breakeven(draft_ms_per_token=None, profile=None, ks=None,
                  baseline_ms_per_token=None, bar_tok_s=None,
                  alpha_offset=0.0):
    """The largest verify(k) in ms that still wins, per k per
    estimator: E * baseline_ms - k * draft_ms (and the bar variant).
    A negative budget means the draft steps alone overspend the
    round - no verify cost, not even zero, can save that k."""
    prof = _resolve_profile(profile)
    ks = [int(k) for k in (ks if ks else DEFAULT_KS)]
    draft = _pick(draft_ms_per_token, prof, "draft_ms_per_token")
    base_ms = _pick(baseline_ms_per_token, prof, "baseline_ms_per_token")
    if bar_tok_s is None and prof.get("bar_tok_s") is not None:
        bar_tok_s = float(prof["bar_tok_s"])
    bar_tok_s = float(bar_tok_s) if bar_tok_s is not None else None
    bar_ms = 1000.0 / bar_tok_s if bar_tok_s else None
    est = _estimator_Es(prof, ks, alpha_offset)
    rows = []
    for k in ks:
        row = {"k": k, "draft_cost_ms": _r(k * draft), "estimators": {}}
        for name in ("iid", "empirical"):
            es = est[name]
            if es is None:
                row["estimators"][name] = None
                continue
            e = es[k]
            row["estimators"][name] = {
                "expected_tokens_per_round": _r(e),
                "breakeven_verify_ms": _r(e * base_ms - k * draft),
                "breakeven_verify_ms_bar": _r(
                    e * bar_ms - k * draft) if bar_ms else None,
            }
        rows.append(row)
    return {
        "profile": prof.get("name") or prof.get("label") or "custom",
        "profile_source": prof.get("source"),
        "draft_ms_per_token": draft,
        "baseline_ms_per_token": base_ms,
        "baseline_tok_s": _r(1000.0 / base_ms),
        "bar_tok_s": bar_tok_s,
        "alpha_base": est["alpha_base"],
        "alpha_iid": est["alpha"],
        "alpha_offset": alpha_offset,
        "rows": rows,
    }


# ------------------------------------------------------------------
# Validation against the litmus + M1 reports (see README.md).
# ------------------------------------------------------------------
def _close(got, want, tol_pct):
    return abs(got - want) <= abs(want) * tol_pct / 100.0, \
        round(100.0 * (got - want) / want, 2)


def api_validate():
    checks = []
    moe = api_profile("moe-qwen3-0.6b")
    l1b = api_profile("llama8b-llama1b")
    l3b = api_profile("llama8b-llama3b")
    prefill_table = {"table_ms": {"1": 25.1, "2": 29.4, "4": 36.6,
                                  "8": 50.5}}

    # (a) The litmus's best cell: prefill-path verify, MoE + 0.6B,
    # k=2, iid at alpha+0.1 -> 68.0 tok/s (SPECULATIVE-LITMUS s.4).
    a = api_predict(verify=prefill_table, profile=moe, ks=[2],
                    alpha_offset=0.1)
    a_iid = a["rows"][0]["estimators"]["iid"]["predicted_tok_s"]
    ok, d = _close(a_iid, 68.0, 3.0)
    checks.append({
        "case": "(a) litmus best cell: MoE k=2, iid alpha+0.1, "
                "prefill verify table",
        "got_tok_s": a_iid, "litmus_tok_s": 68.0, "delta_pct": d,
        "pass": ok, "expect": "within 3% of 68.0"})

    # (a2) Same inputs, empirical estimator -> 54.3 tok/s (litmus s.4
    # empirical table, MoE k=2).
    a_emp = a["rows"][0]["estimators"]["empirical"]["predicted_tok_s"]
    ok, d = _close(a_emp, 54.3, 3.0)
    checks.append({
        "case": "(a2) litmus empirical table: MoE k=2, prefill verify",
        "got_tok_s": a_emp, "litmus_tok_s": 54.3, "delta_pct": d,
        "pass": ok, "expect": "within 3% of 54.3"})

    # (b) The litmus counterfactual: bytes-floor verify at 390 GB/s.
    # The litmus publishes verify BYTES (union model, s.5: k=2 3.07
    # GB, k=4 4.98, k=8 8.17) and rounded floor ms (7.9 at k=2);
    # the ms inputs here are RECONSTRUCTED as bytes*1000/390.
    floor_table = {"table_ms": {
        "2": 3070.0 / 390.0, "4": 4980.0 / 390.0, "8": 8170.0 / 390.0}}
    b = api_predict(verify=floor_table, profile=moe, ks=[2, 4])
    b2 = b["rows"][0]["estimators"]["empirical"]["predicted_tok_s"]
    b4 = b["rows"][1]["estimators"]["empirical"]["predicted_tok_s"]
    ok2, d2 = _close(b2, 151.8, 3.0)
    ok4, d4 = _close(b4, 95.2, 3.0)
    checks.append({
        "case": "(b) litmus counterfactual: bytes-floor verify "
                "@390 GB/s, MoE empirical",
        "got_tok_s": {"k2": b2, "k4": b4},
        "litmus_tok_s": {"k2": 151.8, "k4": 95.2},
        "delta_pct": {"k2": d2, "k4": d4},
        "input_reconstruction": "verify ms = litmus s.5 union bytes "
                                "(3.07/4.98 GB) * 1000 / 390 GB/s; "
                                "litmus's own rounded floor at k=2 "
                                "is 7.9 ms vs the reconstructed 7.87",
        "pass": ok2 and ok4,
        "expect": "within 3% of 151.8 (k=2) and 95.2 (k=4)"})

    # (c) M1's reality check: SPEC-VERIFY-M1's measured verify fit
    # (fixed 3.2 ms + marginal 5.9 ms/row) + 0.6B draft, empirical
    # -> the ~95 tok/s end-to-end estimate M1 quoted (its measured
    # k=2 point, 14.94 ms, gives 95.5; the fit gives 15.0 ms).
    c = api_predict(verify={"fixed_ms": 3.2, "marginal_ms": 5.9},
                    profile=moe, ks=[2])
    c_emp = c["rows"][0]["estimators"]["empirical"]["predicted_tok_s"]
    ok, d = _close(c_emp, 95.0, 3.0)
    checks.append({
        "case": "(c) M1 verify fit (3.2 + 5.9/row), MoE k=2 empirical",
        "got_tok_s": c_emp, "m1_tok_s": 95.0, "delta_pct": d,
        "pass": ok, "expect": "within 3% of ~95"})

    # (d) Estimator relationship, AS DOCUMENTED BY THE SOURCE.
    # The commissioning premise was 'empirical <= iid always (iid is
    # optimistic)'. The litmus's own data falsifies that as a
    # universal: iid overstates MoE and 3B at every k, but
    # UNDERSTATES Llama+1B at k>=4 (one full-accept block, run=8,
    # in n=11). This check passes iff the tool reproduces the
    # source's documented relationship exactly - it does not force
    # the falsified premise.
    rel = {}
    all_rel_ok = True
    for prof, tag in ((moe, "moe"), (l1b, "llama1b"), (l3b, "llama3b")):
        est = _estimator_Es(prof, [2, 4, 8])
        rel[tag] = {}
        for k in (2, 4, 8):
            emp, iid = est["empirical"][k], est["iid"][k]
            rel[tag][f"k{k}"] = {
                "empirical_E": _r(emp), "iid_E": _r(iid),
                "empirical_le_iid": emp <= iid + 1e-12}
    for tag in ("moe", "llama3b"):
        for k in ("k2", "k4", "k8"):
            all_rel_ok &= rel[tag][k]["empirical_le_iid"]
    # Llama+1B: emp <= iid at k=2, emp > iid at k=4 and k=8 - the
    # documented understatement (litmus s.3: iid 1.83 vs emp 2.36).
    all_rel_ok &= rel["llama1b"]["k2"]["empirical_le_iid"]
    all_rel_ok &= not rel["llama1b"]["k4"]["empirical_le_iid"]
    all_rel_ok &= not rel["llama1b"]["k8"]["empirical_le_iid"]
    ok_1b, _ = _close(rel["llama1b"]["k8"]["iid_E"], 1.83, 3.0)
    ok_1e, _ = _close(rel["llama1b"]["k8"]["empirical_E"], 2.36, 3.0)
    checks.append({
        "case": "(d) estimator relationship reproduces the litmus "
                "(NOT the falsified 'empirical <= iid always' "
                "premise - see README)",
        "relationships": rel,
        "pass": bool(all_rel_ok) and ok_1b and ok_1e,
        "expect": "emp<=iid for MoE + 3B at k=2/4/8; emp>iid for "
                  "Llama+1B at k=4/8 (iid 1.83 vs emp 2.36 at k=8)"})

    # (e) Break-even budgets vs the litmus s.4 table (empirical E).
    be = api_breakeven(profile=moe, ks=[2, 8])
    be3 = api_breakeven(profile=l3b, ks=[8])
    be1 = api_breakeven(profile=l1b, ks=[2])
    spots = [
        ("MoE k=2", be["rows"][0]["estimators"]["empirical"]
         ["breakeven_verify_ms"], 10.9),
        ("MoE k=8", be["rows"][1]["estimators"]["empirical"]
         ["breakeven_verify_ms"], 0.1),
        ("Llama+1B k=2", be1["rows"][0]["estimators"]["empirical"]
         ["breakeven_verify_ms"], 13.1),
        ("Llama+3B k=8", be3["rows"][0]["estimators"]["empirical"]
         ["breakeven_verify_ms"], -18.8),
    ]
    spot_out, spot_ok = {}, True
    for tag, got, want in spots:
        # The litmus publishes budgets rounded to 0.1 ms, so a spot
        # passes within 5% relative OR 0.06 ms absolute (half the
        # litmus's last digit, plus fit slack) - a purely relative
        # test would fail the MoE k=8 budget (exact 0.112 ms, which
        # the litmus itself rounded to 0.1) on rounding alone.
        ok = abs(got - want) <= max(abs(want) * 0.05, 0.06)
        d = round(100.0 * (got - want) / want, 2) if want else None
        spot_out[tag] = {"got_ms": got, "litmus_ms": want,
                         "delta_pct": d, "pass": ok}
        spot_ok &= ok
    checks.append({
        "case": "(e) break-even verify budgets vs litmus s.4 table",
        "spots": spot_out, "pass": spot_ok,
        "expect": "each within 5% relative or 0.06 ms absolute of "
                  "the litmus's published (0.1 ms-rounded) budget"})

    return {"checks": checks,
            "all_pass": all(x["pass"] for x in checks)}


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def _parse_kv_table(text):
    """'2:29.4,4:36.6' -> {'2': 29.4, '4': 36.6}"""
    out = {}
    for part in text.replace(" ", "").split(","):
        k, v = part.split(":")
        out[str(int(k))] = float(v)
    return out


def _profile_from_args(opt, flag):
    name = opt("--profile")
    if name:
        return name
    prof = {}
    if opt("--runs"):
        prof["runs"] = [int(x) for x in
                        opt("--runs").replace(",", " ").split()]
    if opt("--survival"):
        prof["survival"] = [float(x) for x in
                            opt("--survival").replace(",", " ").split()]
    if opt("--conditional"):
        prof["conditional"] = [float(x) for x in
                               opt("--conditional").replace(",", " ").split()]
    if opt("--alpha"):
        prof["alpha"] = float(opt("--alpha"))
    if not prof:
        raise ValueError("give --profile NAME or --runs/--survival/"
                         "--conditional/--alpha")
    return prof


def _fmt_predict(out):
    print(f"profile: {out['profile']}  draft {out['draft_ms_per_token']} "
          f"ms/tok  baseline {out['baseline_ms_per_token']} ms/tok "
          f"({out['baseline_tok_s']} tok/s)"
          + (f"  bar {out['bar_tok_s']} tok/s" if out["bar_tok_s"] else ""))
    if out["conditional_acceptance"]:
        print("conditional acceptance P(run>=j+1 | run>=j): "
              + ", ".join(f"{c:.3f}" for c in out["conditional_acceptance"]))
    for row in out["rows"]:
        print(f"k={row['k']}: verify {row['verify_ms']} ms, "
              f"draft {row['draft_cost_ms']} ms")
        for name in ("iid", "empirical"):
            e = row["estimators"][name]
            if e is None:
                print(f"  {name:9s}: (no data)")
                continue
            print(f"  {name:9s}: E={e['expected_tokens_per_round']} tok, "
                  f"round {e['round_cost_ms']} ms -> "
                  f"{e['predicted_tok_s']} tok/s "
                  f"({e['speedup_vs_baseline']}x baseline, "
                  f"{e['verdict_vs_bar']}), break-even verify "
                  f"{e['breakeven_verify_ms']} ms"
                  + (f" / vs bar {e['breakeven_verify_ms_bar']} ms"
                     if e["breakeven_verify_ms_bar"] is not None else ""))


def main(argv):
    as_json = False
    if argv and argv[0] == "--json":
        as_json = True
        argv = argv[1:]
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]

    def opt(name, default=None):
        if name in rest:
            i = rest.index(name)
            return rest[i + 1]
        return default

    def flag(name):
        return name in rest

    try:
        if cmd == "profiles":
            out = api_profiles()
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                for p in out["profiles"]:
                    print(f"{p['name']}: {p['label']}  alpha={p['alpha']} "
                          f"draft={p['draft_ms_per_token']} ms/tok "
                          f"baseline={p['baseline_ms_per_token']} ms/tok")
                    print(f"  source: {p['source']}")
            return 0
        if cmd == "predict":
            prof = _profile_from_args(opt, flag)
            if opt("--verify-table"):
                verify = {"table_ms": _parse_kv_table(opt("--verify-table"))}
            elif opt("--verify-fixed") is not None or \
                    opt("--verify-marginal") is not None:
                verify = {"fixed_ms": float(opt("--verify-fixed", 0.0)),
                          "marginal_ms": float(opt("--verify-marginal", 0.0))}
            else:
                raise ValueError("predict needs --verify-fixed/"
                                 "--verify-marginal or --verify-table")
            ks = [int(x) for x in opt("--k", "2,4,8").replace(",", " ").split()]
            out = api_predict(
                verify=verify,
                draft_ms_per_token=float(opt("--draft-ms"))
                if opt("--draft-ms") else None,
                profile=prof, ks=ks,
                baseline_ms_per_token=float(opt("--baseline-ms"))
                if opt("--baseline-ms") else None,
                bar_tok_s=float(opt("--bar")) if opt("--bar") else None,
                alpha_offset=float(opt("--alpha-offset", 0.0)))
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                _fmt_predict(out)
            return 0
        if cmd == "breakeven":
            prof = _profile_from_args(opt, flag)
            ks = [int(x) for x in opt("--k", "2,4,8").replace(",", " ").split()]
            out = api_breakeven(
                draft_ms_per_token=float(opt("--draft-ms"))
                if opt("--draft-ms") else None,
                profile=prof, ks=ks,
                baseline_ms_per_token=float(opt("--baseline-ms"))
                if opt("--baseline-ms") else None,
                bar_tok_s=float(opt("--bar")) if opt("--bar") else None,
                alpha_offset=float(opt("--alpha-offset", 0.0)))
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                print(f"profile: {out['profile']}  draft "
                      f"{out['draft_ms_per_token']} ms/tok  baseline "
                      f"{out['baseline_ms_per_token']} ms/tok")
                for row in out["rows"]:
                    for name in ("iid", "empirical"):
                        e = row["estimators"][name]
                        if e is None:
                            continue
                        print(f"k={row['k']} {name:9s}: E="
                              f"{e['expected_tokens_per_round']} tok, "
                              f"break-even verify "
                              f"{e['breakeven_verify_ms']} ms"
                              + (f" / vs bar "
                                 f"{e['breakeven_verify_ms_bar']} ms"
                                 if e["breakeven_verify_ms_bar"] is not None
                                 else ""))
            return 0
        if cmd == "validate":
            out = api_validate()
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                for x in out["checks"]:
                    print(f"{'PASS' if x['pass'] else 'FAIL'}  {x['case']} "
                          f"(expect: {x['expect']})")
                print(f"ALL PASS: {out['all_pass']}")
            return 0 if out["all_pass"] else 1
        print(f"unknown command '{cmd}'", file=sys.stderr)
        return 2
    except (ValueError, TypeError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
