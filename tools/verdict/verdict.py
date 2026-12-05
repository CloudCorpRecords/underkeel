#!/usr/bin/env python3
"""Underkeel Tool #4 (roadmap) - bench verdict statistics.

The campaign's A/B protocol, made mechanical: interleaved pairs,
pair-win counting, median-of-sessions formals, and anomaly flagging.
Every M4 phase hand-rolled this; the two anomalies a human caught by
eye (Phase 13's 509.9 ms bookend during a cargo-build window - a
would-be FAKE RECORD at 125.50 tok/s vs the 122.32 bar) are exactly
the checks this tool performs on every call.

Pure Python stdlib. One core (the api_* functions below), two front
ends: this CLI and verdict_mcp.py. They share the core, so they can
never disagree (proven in MCP-TEST.md).

Verdict vocabulary (fixed): WIN, LOSS, NOISE, INSUFFICIENT, plus the
formal pair RECORD / NO-RECORD, and the stamp ANOMALY-PRESENT.

Method, in one paragraph: for interleaved pairs the primary statistic
is the PAIRED delta (per-cycle B-minus-A, signed so positive means B
is better). Pairing removes cycle drift (thermal/order effects hit
both sides of a cycle together). A WIN requires the median paired
delta to exceed the pair-delta noise band (the MAD of the paired
deltas) AND a pair-win majority AND the unpaired median delta to
agree in sign - the Phase 13 NSG1 case (unpaired median said better,
paired median said worse) is why the sign check exists. With too few
pairs, a delta inside the within-side noise band (IQR) is NOISE and
anything larger is INSUFFICIENT - a screen of single bests can call
"inside noise" but can never call a win.
"""

import json
import math
import sys

# ------------------------------------------------------------------
# Constants - every threshold the verdicts use, in ONE place.
# ------------------------------------------------------------------
MIN_PAIRS = 3            # below this, no WIN/LOSS is possible
MIN_SESSIONS = 3         # formal protocol: session medians per side
WIN_PAIR_FRACTION = 0.6  # wins / (wins + losses) must reach this
TIE_EPS_REL = 0.0005     # pair delta within 0.05% of scale = tie
ANOMALY_Z = 3.5          # robust z (median/MAD) above this = anomaly
WARMUP_RUN = 3           # >= this many same-sign successive diffs at
                         # the head of a series, with the head point
                         # outside the IQR band, = warmup-drift warning

VERDICTS = ("WIN", "LOSS", "NOISE", "INSUFFICIENT")


# ------------------------------------------------------------------
# Robust statistics helpers (stdlib only).
# ------------------------------------------------------------------
def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("empty series")
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2.0


def _quantile(sorted_xs, q):
    """Linear-interpolation quantile of an already-sorted list."""
    n = len(sorted_xs)
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1 - frac) + sorted_xs[hi] * frac


def _iqr(xs):
    s = sorted(xs)
    return _quantile(s, 0.75) - _quantile(s, 0.25)


def _mad(xs, center=None):
    c = _median(xs) if center is None else center
    return _median([abs(x - c) for x in xs])


def _summary(xs):
    return {
        "n": len(xs),
        "median": _median(xs),
        "mean": sum(xs) / len(xs),
        "min": min(xs),
        "max": max(xs),
        "iqr": _iqr(xs),
        "mad": _mad(xs),
    }


def _sign(x):
    return (x > 0) - (x < 0)


# ------------------------------------------------------------------
# Anomaly scan: robust z via median/MAD, plus warmup-drift warning.
# ------------------------------------------------------------------
def api_anomaly(series, metric="higher"):
    """Scan one series for points that break its own pattern.

    Returns {anomalies: [{index, value, robust_z}], warmup_drift:
    bool, median, mad}. Anomalies are REPORTED, never dropped.
    If MAD is 0 (a series of near-identical values), the scale falls
    back to 0.1% of |median| so a lone wild point still flags.
    """
    xs = [float(v) for v in series]
    if len(xs) < 3:
        raise ValueError("anomaly scan needs at least 3 points")
    med = _median(xs)
    mad = _mad(xs, med)
    scale = mad if mad > 0 else max(abs(med) * 0.001, 1e-12)
    anomalies = []
    for i, x in enumerate(xs):
        z = 0.6745 * abs(x - med) / scale
        if z > ANOMALY_Z:
            anomalies.append({"index": i, "value": x,
                              "robust_z": round(z, 2)})
    # Warmup drift: the head of the series marches monotonically
    # while sitting outside the series' own IQR band.
    warmup = False
    diffs = [xs[i + 1] - xs[i] for i in range(min(len(xs) - 1, 4))]
    run = 0
    for d in diffs:
        if d != 0 and (run == 0 or _sign(d) == _sign(diffs[0])):
            run += 1
        else:
            break
    if run >= WARMUP_RUN and abs(xs[0] - med) > _iqr(xs):
        warmup = True
    return {
        "n": len(xs),
        "median": med,
        "mad": mad,
        "anomalies": anomalies,
        "warmup_drift": warmup,
        "threshold_z": ANOMALY_Z,
    }


# ------------------------------------------------------------------
# Compare: the interleaved A/B verdict.
# ------------------------------------------------------------------
def _paired_deltas(a, b, metric):
    """Per-pair delta signed so POSITIVE means side B is better."""
    if metric == "higher":
        return [bv - av for av, bv in zip(a, b)]
    return [av - bv for av, bv in zip(a, b)]


def api_compare(a, b, metric="higher", acknowledge_anomalies=False):
    """Verdict on two run series (lists of numbers).

    metric: "higher" (tok/s - higher is better) or "lower" (ms).
    Series are paired by position up to the shorter length; unpaired
    medians are always reported too. See the module docstring for
    the verdict rules and README.md for the campaign validations.
    """
    if metric not in ("higher", "lower"):
        raise ValueError("metric must be 'higher' or 'lower'")
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    if not a or not b:
        raise ValueError("both series need at least one value")

    sa, sb = _summary(a), _summary(b)
    n_pairs = min(len(a), len(b))
    deltas = _paired_deltas(a, b, metric)
    scale = max(abs(sa["median"]), abs(sb["median"]), 1e-12)
    tie_eps = TIE_EPS_REL * scale
    wins = sum(1 for d in deltas if d > tie_eps)
    losses = sum(1 for d in deltas if d < -tie_eps)
    ties = n_pairs - wins - losses

    # Unpaired median delta, same sign convention (positive = B better).
    if metric == "higher":
        unpaired = sb["median"] - sa["median"]
    else:
        unpaired = sa["median"] - sb["median"]
    unpaired_pct = 100.0 * unpaired / scale

    result = {
        "metric": metric,
        "a": sa,
        "b": sb,
        "n_pairs": n_pairs,
        "pair_wins": {"b_wins": wins, "a_wins": losses, "ties": ties},
        "unpaired_median_delta": unpaired,
        "unpaired_median_delta_pct": round(unpaired_pct, 3),
        "acknowledge_anomalies": bool(acknowledge_anomalies),
        "stamp": None,
    }

    if n_pairs >= MIN_PAIRS:
        med_d = _median(deltas)
        mad_d = _mad(deltas, med_d)
        band_d = max(mad_d, tie_eps)
        result["paired_median_delta"] = med_d
        result["paired_median_delta_pct"] = round(100.0 * med_d / scale, 3)
        result["pair_delta_noise_band"] = band_d
        decided = wins + losses
        frac_b = (wins / decided) if decided else 0.0
        frac_a = (losses / decided) if decided else 0.0
        sign_agree = _sign(unpaired) == 0 or _sign(med_d) == 0 \
            or _sign(unpaired) == _sign(med_d)
        reasons = []
        if med_d > band_d and frac_b >= WIN_PAIR_FRACTION \
                and wins > losses and sign_agree:
            verdict = "WIN"
            reasons.append(
                f"median paired delta {med_d:+.4g} exceeds pair noise "
                f"band {band_d:.4g}; pair wins {wins}-{losses}")
        elif med_d < -band_d and frac_a >= WIN_PAIR_FRACTION \
                and losses > wins and sign_agree:
            verdict = "LOSS"
            reasons.append(
                f"median paired delta {med_d:+.4g} exceeds pair noise "
                f"band {band_d:.4g} against B; pair wins {wins}-{losses}")
        else:
            verdict = "NOISE"
            if abs(med_d) <= band_d:
                reasons.append(
                    f"median paired delta {med_d:+.4g} inside pair "
                    f"noise band +/-{band_d:.4g}")
            if not sign_agree:
                reasons.append(
                    "unpaired and paired median deltas disagree in "
                    "sign (cycle-drift artifact class)")
            if wins == losses:
                reasons.append(f"pair wins split {wins}-{losses}")
            elif max(frac_b, frac_a) < WIN_PAIR_FRACTION:
                reasons.append(
                    f"pair-win fraction {max(frac_b, frac_a):.2f} "
                    f"below {WIN_PAIR_FRACTION}")
        result["reasons"] = reasons
    else:
        # Too few pairs for a win claim, ever. A delta inside the
        # within-side IQR band is NOISE (the screen verdict); a delta
        # outside it is INSUFFICIENT - interesting, unproven.
        band = max(sa["iqr"], sb["iqr"])
        result["within_side_noise_band"] = band
        if abs(unpaired) <= band:
            verdict = "NOISE"
            result["reasons"] = [
                f"median delta {unpaired:+.4g} inside within-side "
                f"noise band +/-{band:.4g} (IQR); only {n_pairs} "
                f"pair(s), below MIN_PAIRS={MIN_PAIRS}"]
        else:
            verdict = "INSUFFICIENT"
            result["reasons"] = [
                f"median delta {unpaired:+.4g} outside within-side "
                f"noise band +/-{band:.4g} but only {n_pairs} "
                f"pair(s), below MIN_PAIRS={MIN_PAIRS}"]

    # Anomaly gate: scan both sides (n>=3). An unacknowledged anomaly
    # on the WINNING side blocks a clean WIN/LOSS; with the
    # acknowledge flag the verdict stands but is stamped.
    scans = {}
    for name, xs in (("a", a), ("b", b)):
        if len(xs) >= 3:
            scans[name] = api_anomaly(xs, metric)
    result["anomalies"] = {
        name: s["anomalies"] for name, s in scans.items() if s["anomalies"]
    }
    result["warmup_drift"] = {
        name: s["warmup_drift"] for name, s in scans.items()
        if s["warmup_drift"]
    }
    winner_side = {"WIN": "b", "LOSS": "a"}.get(verdict)
    if winner_side and result["anomalies"].get(winner_side):
        if acknowledge_anomalies:
            result["stamp"] = "ANOMALY-PRESENT"
            result["reasons"] = result.get("reasons", []) + [
                "winning side contains acknowledged anomalies: "
                + ", ".join(
                    f"{winner_side}[{x['index']}]={x['value']:g} "
                    f"(z={x['robust_z']})"
                    for x in result["anomalies"][winner_side])]
        else:
            result["would_be_verdict"] = verdict
            verdict = "ANOMALY-PRESENT"
            result["stamp"] = "ANOMALY-PRESENT"
            result["reasons"] = result.get("reasons", []) + [
                "clean verdict REFUSED: winning side contains "
                "unacknowledged anomalies: "
                + ", ".join(
                    f"{winner_side}[{x['index']}]={x['value']:g} "
                    f"(z={x['robust_z']})"
                    for x in result["anomalies"][winner_side])
                + "; re-run with acknowledge_anomalies to proceed"]
    result["verdict"] = verdict
    return result


# ------------------------------------------------------------------
# Formal: the campaign record protocol.
# ------------------------------------------------------------------
def api_formal(sessions, metric="higher", bar=None, vs_sessions=None):
    """RECORD only if the median of >= MIN_SESSIONS session medians
    beats the bar (a value, or the median of vs_sessions) AND no
    session is anomalous. Otherwise NO-RECORD, with the reason.
    """
    if metric not in ("higher", "lower"):
        raise ValueError("metric must be 'higher' or 'lower'")
    s = [float(v) for v in sessions]
    if bar is None and vs_sessions is None:
        raise ValueError("formal needs a bar value or vs_sessions")
    bar_val = float(bar) if bar is not None else _median(
        [float(v) for v in vs_sessions])
    result = {
        "metric": metric,
        "sessions": s,
        "bar": bar_val,
        "n_sessions": len(s),
    }
    if len(s) < MIN_SESSIONS:
        result["verdict"] = "NO-RECORD"
        result["reasons"] = [
            f"only {len(s)} session(s), below MIN_SESSIONS="
            f"{MIN_SESSIONS}"]
        return result
    med = _median(s)
    result["median_of_sessions"] = med
    scan = api_anomaly(s, metric)
    result["anomalies"] = scan["anomalies"]
    beats = med > bar_val if metric == "higher" else med < bar_val
    reasons = []
    if scan["anomalies"]:
        reasons.append(
            "anomalous session(s) present: "
            + ", ".join(f"[{x['index']}]={x['value']:g} "
                        f"(z={x['robust_z']})" for x in scan["anomalies"])
            + " - a formal cannot rest on a contaminated session")
    if not beats:
        reasons.append(
            f"median of sessions {med:g} does not beat bar "
            f"{bar_val:g} ({metric}-better)")
    result["verdict"] = "RECORD" if beats and not scan["anomalies"] \
        else "NO-RECORD"
    result["reasons"] = reasons or [
        f"median of sessions {med:g} beats bar {bar_val:g}; "
        "no anomalous sessions"]
    return result


# ------------------------------------------------------------------
# Validation against the campaign's own record (see README.md).
# All series below are copied from the cited reports.
# ------------------------------------------------------------------
def api_validate():
    checks = []

    # (a) Phase 13 anomaly: default bookends on the consolidated
    # build, ROUND17-PHASE13-REPORT.md - NR-screen stock bookend
    # range endpoints 539.6 / 551.4, Q5K-screen bookend 548.9, the
    # anomalous 509.9, immediate re-runs 549.2 / 551.4 (ms/64tok).
    s_a = [539.6, 548.9, 509.9, 549.2, 551.4]
    scan = api_anomaly(s_a, "lower")
    flagged = [x["value"] for x in scan["anomalies"]]
    checks.append({
        "case": "(a) Phase 13 anomaly scan",
        "series": s_a,
        "flagged": flagged,
        "pass": flagged == [509.9],
        "expect": "509.9 flagged, nothing else",
    })

    # (a2) The same point as a fake candidate in a compare: stock
    # bookends vs a 'candidate' carrying 509.9 must NOT get a clean
    # WIN; with acknowledgement it proceeds, stamped.
    fake = api_compare([549.2, 551.4, 548.9, 550.0, 549.8],
                       [540.0, 509.9, 541.0, 539.0, 542.0],
                       metric="lower")
    fake_ack = api_compare([549.2, 551.4, 548.9, 550.0, 549.8],
                           [540.0, 509.9, 541.0, 539.0, 542.0],
                           metric="lower", acknowledge_anomalies=True)
    checks.append({
        "case": "(a2) anomaly blocks a clean verdict",
        "unacknowledged_verdict": fake["verdict"],
        "acknowledged_verdict": fake_ack["verdict"],
        "acknowledged_stamp": fake_ack["stamp"],
        "pass": fake["verdict"] == "ANOMALY-PRESENT"
                and fake.get("would_be_verdict") == "WIN"
                and fake_ack["verdict"] == "WIN"
                and fake_ack["stamp"] == "ANOMALY-PRESENT",
        "expect": "unacknowledged -> ANOMALY-PRESENT (no clean "
                  "verdict); acknowledged -> stamped",
    })

    # (b) NOISE, two recorded instances.
    # (b1) Phase 13 Q5_K O-proj 2x2 "inside noise": the screen ran
    # single invocation bests, so side A is RECONSTRUCTED from the
    # default-config bookends recorded in the same report (539.6 /
    # 551.4 NR-screen endpoints, 548.9 Q5K bookend, 549.2 re-run)
    # and side B is the single recorded 2x2 best, 547.8.
    b1 = api_compare([539.6, 548.9, 549.2, 551.4], [547.8],
                     metric="lower")
    checks.append({
        "case": "(b1) Phase 13 Q5_K 2x2 inside noise (reconstructed)",
        "verdict": b1["verdict"],
        "unpaired_median_delta": b1["unpaired_median_delta"],
        "within_side_noise_band": b1["within_side_noise_band"],
        "pass": b1["verdict"] == "NOISE",
        "expect": "NOISE",
    })
    # (b2) Phase 13 NR2_NSG1 vs NR2 interleaved A/B: full recorded
    # series; the campaign's verdict was 'median edge inside its
    # own variance' (NOISE class) - and its unpaired/paired medians
    # disagree in sign.
    b2 = api_compare([538.4, 528.5, 542.7, 529.0, 536.5],
                     [520.3, 532.7, 548.7, 539.7, 531.4],
                     metric="lower")
    checks.append({
        "case": "(b2) Phase 13 NR2_NSG1 vs NR2 (recorded A/B)",
        "verdict": b2["verdict"],
        "paired_median_delta": b2.get("paired_median_delta"),
        "pair_delta_noise_band": b2.get("pair_delta_noise_band"),
        "pair_wins": b2["pair_wins"],
        "pass": b2["verdict"] == "NOISE",
        "expect": "NOISE",
    })

    # (c) WIN: Phase 12 dual NSG2 vs stock interleaved A/B, 5
    # cycles, recorded pairs (NSG2 first in the report's listing):
    # NSG2 [538.7, 541.1, 544.4, 548.0, 547.7], stock [559.1,
    # 559.9, 558.0, 551.6, 551.9] ms/64tok. Campaign: 5/5 pair
    # wins, keeper, formal median moved 115.36 -> 117.25.
    c = api_compare([559.1, 559.9, 558.0, 551.6, 551.9],
                    [538.7, 541.1, 544.4, 548.0, 547.7],
                    metric="lower")
    checks.append({
        "case": "(c) Phase 12 dual NSG2 vs stock (recorded A/B)",
        "verdict": c["verdict"],
        "paired_median_delta": c.get("paired_median_delta"),
        "pair_delta_noise_band": c.get("pair_delta_noise_band"),
        "pair_wins": c["pair_wins"],
        "pass": c["verdict"] == "WIN",
        "expect": "WIN",
    })

    # (d) Formal: the current record state. Underkeel MoE sessions
    # 119.05 / 118.72 / 120.49 (Phase 13 formal) vs MLX bar 122.32.
    d = api_formal([119.05, 118.72, 120.49], metric="higher",
                   bar=122.32)
    checks.append({
        "case": "(d) formal record check, Phase 13 sessions vs bar",
        "verdict": d["verdict"],
        "median_of_sessions": d.get("median_of_sessions"),
        "bar": d["bar"],
        "anomalies": d["anomalies"],
        "pass": d["verdict"] == "NO-RECORD" and not d["anomalies"],
        "expect": "NO-RECORD (median 119.05 < 122.32, no anomalies)",
    })

    # (e) SYNTHETIC warmup check (labelled synthetic - no campaign
    # series isolates warmup): a series settling from a cold start.
    syn = api_anomaly([620.0, 585.0, 560.0, 549.0, 548.5, 549.2,
                       548.8], "lower")
    checks.append({
        "case": "(e) SYNTHETIC warmup drift",
        "warmup_drift": syn["warmup_drift"],
        "pass": syn["warmup_drift"] is True,
        "expect": "warmup_drift True",
    })

    return {"checks": checks,
            "all_pass": all(x["pass"] for x in checks)}


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def _parse_series(text):
    """Numbers from a CLI string: commas and/or whitespace separated,
    or a JSON array."""
    text = text.strip()
    if text.startswith("["):
        return [float(v) for v in json.loads(text)]
    return [float(v) for v in text.replace(",", " ").split()]


def _read_series(spec):
    """A series spec is either inline numbers or @path to a file
    (CSV / whitespace / JSON array)."""
    if spec.startswith("@"):
        with open(spec[1:]) as f:
            return _parse_series(f.read())
    return _parse_series(spec)


def _fmt_summary(name, s):
    return (f"{name}: n={s['n']} median={s['median']:.4g} "
            f"mean={s['mean']:.4g} min={s['min']:.4g} "
            f"max={s['max']:.4g} iqr={s['iqr']:.4g}")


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
        if cmd == "compare":
            a = _read_series(opt("--a"))
            b = _read_series(opt("--b"))
            out = api_compare(a, b, opt("--metric", "higher"),
                              flag("--acknowledge-anomalies"))
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                print(_fmt_summary("A", out["a"]))
                print(_fmt_summary("B", out["b"]))
                pw = out["pair_wins"]
                print(f"pairs={out['n_pairs']} B-wins={pw['b_wins']} "
                      f"A-wins={pw['a_wins']} ties={pw['ties']}")
                if "paired_median_delta" in out:
                    print(f"paired median delta (B-A signed) = "
                          f"{out['paired_median_delta']:+.4g} "
                          f"({out['paired_median_delta_pct']:+.2f}%), "
                          f"noise band +/-{out['pair_delta_noise_band']:.4g}")
                print(f"unpaired median delta = "
                      f"{out['unpaired_median_delta']:+.4g} "
                      f"({out['unpaired_median_delta_pct']:+.2f}%)")
                for side, xs in out["anomalies"].items():
                    for x in xs:
                        print(f"ANOMALY {side}[{x['index']}] = "
                              f"{x['value']:g} (robust z={x['robust_z']})")
                for r in out.get("reasons", []):
                    print(f"  - {r}")
                print(f"VERDICT: {out['verdict']}"
                      + (f" [{out['stamp']}]" if out["stamp"] else ""))
            return 0
        if cmd == "anomaly":
            xs = _read_series(opt("--series"))
            out = api_anomaly(xs, opt("--metric", "higher"))
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                print(f"n={out['n']} median={out['median']:.4g} "
                      f"mad={out['mad']:.4g}")
                for x in out["anomalies"]:
                    print(f"ANOMALY [{x['index']}] = {x['value']:g} "
                          f"(robust z={x['robust_z']})")
                if not out["anomalies"]:
                    print("no anomalies")
                if out["warmup_drift"]:
                    print("WARNING: warmup drift at series head")
            return 0
        if cmd == "formal":
            s = _read_series(opt("--sessions"))
            bar = opt("--bar")
            vs = opt("--vs-sessions")
            out = api_formal(
                s, opt("--metric", "higher"),
                bar=float(bar) if bar is not None else None,
                vs_sessions=_read_series(vs) if vs else None)
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                if "median_of_sessions" in out:
                    print(f"median of sessions = "
                          f"{out['median_of_sessions']:.4g} vs bar "
                          f"{out['bar']:.4g}")
                for r in out["reasons"]:
                    print(f"  - {r}")
                print(f"VERDICT: {out['verdict']}")
            return 0
        if cmd == "validate":
            out = api_validate()
            if as_json:
                print(json.dumps(out, indent=1))
            else:
                for x in out["checks"]:
                    print(f"{'PASS' if x['pass'] else 'FAIL'}  "
                          f"{x['case']} (expect: {x['expect']})")
                print(f"ALL PASS: {out['all_pass']}")
            return 0 if out["all_pass"] else 1
        print(f"unknown command '{cmd}'", file=sys.stderr)
        return 2
    except (ValueError, TypeError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
