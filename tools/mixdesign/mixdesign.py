#!/usr/bin/env python3
"""Underkeel Tool #2 - quantization-mix designer ("bytes diet").

The generative counterpart to Tool #1 (roofline). Tool #1 measures:
given a mix, how many bytes/token, what ceiling. This tool designs:
given a bytes/token budget, which per-tensor-class quantization mix
minimizes predicted error - and prints the verification protocol that
would make the design real.

It imports Tool #1's core (~/workspace/underkeel-tools/roofline) for
ALL format math and model configs. Nothing about formats or shapes is
duplicated here; if roofline's numbers move, this tool's move with it.

HONESTY CONTRACT (enforced in every output):
- Every predicted number is labelled PREDICTED.
- Sensitivity / error weights live in the editable sensitivity.json
  and are echoed in design outputs with their basis. Most are PRIORs
  (heuristics from established quantization practice). Two classes
  (lm_head, ffn_down) are MEASURED - DIET-VERIFY-R1/R2 replaced
  their priors with on-device KL measurements on 2026-12-03, and a
  measured entry overrides the prior for that class. The speed
  predictor's efficiency haircut is CALIBRATED on those same two
  measurements (2 points - a hypothesis, not a law). Trail:
  ../CALIBRATION.md.
- The solver's "error-cost" is a ranking proxy built from priors. It
  is NOT a predicted KL or perplexity. Only the on-device gates in the
  verification protocol can say what a mix does to quality.
- A design is a PLAN. Nothing here is a result.

SOLVER (one paragraph): classes start on the cheapest rung of the
engine's format ladder (Q4_K and Q4_0 tie at 4.5 bpw; Q4_K dominates
on prior error, so free same-bytes upgrades to Q4_K are applied
first). Then a greedy Lagrangian pass repeatedly buys the single
upgrade (one class, one rung up) with the best predicted
error-reduction per extra byte, until no further upgrade fits the
budget (target bytes/token minus the fixed KV-read term, which no
requant can change). Greedy is not provably optimal for this
knapsack, but the ladder is short (5 rungs), the classes are few,
and the marginal ratios are well separated; the design output shows
the full assignment so a human can audit every choice.

FORMAT LADDER: only formats with a real dequant/matvec path in the
engine source (Step-0 snapshot census, 2026-12-03): Q4_0, Q4_K,
Q5_K, Q6_K, Q8_0 (keel.rs dequant_*_row; gemma.rs Q4_0/Q6_K; Deck
gpu.rs same family). EXCLUDED, honestly: Q5_0/Q5_1/Q4_1 (named in
gguf.rs dtype_name, no kernel), IQ4_XS / Q3_K / Q2_K (names in
registry.rs only, no kernel). Consequence: nothing below 4.5 bpw
exists in this engine today, and the solver will say so when a
target needs it.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOFLINE_DIR = os.path.join(HERE, "..", "roofline")
sys.path.insert(0, os.path.abspath(ROOFLINE_DIR))
import roofline  # noqa: E402  (Tool #1 core - the only format math)

DEFAULT_SENS = os.path.join(HERE, "sensitivity.json")
GB = 1e9

# The engine's ladder, cheapest first. Q4_0 and Q4_K tie on bytes;
# ordering between them is by prior error (Q4_K dominates).
LADDER = ["Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]


def load_sensitivity(path):
    with open(path) as f:
        return json.load(f)


def sens_weight(sens, key):
    """Effective sensitivity weight for a class: a MEASURED entry
    (sensitivity_measured, from on-device KL work) overrides the
    PRIOR for that class; everything else uses the prior."""
    meas = sens.get("sensitivity_measured", {})
    if key in meas:
        return meas[key]["weight"]
    return sens["sensitivity_prior"][key]


def sens_basis(sens, key):
    return ("MEASURED" if key in sens.get("sensitivity_measured", {})
            else "PRIOR")


def haircut_factor(sens, classes, stock_assign, design_assign, cfg):
    """CALIBRATED efficiency haircut for the speed predictor.
    Returns (factor, down_share): the uniform-efficiency prediction
    is multiplied by factor = 1 - a - b * down_share, where
    down_share is the share of removed weight bytes that came from
    down-projection classes. a/b are the 2-point R1/R2 fit in
    sensitivity.json (CALIBRATED - a hypothesis, not a law)."""
    cal = sens.get("predictor_calibration", {})
    a, b = cal.get("a", 0.0), cal.get("b", 0.0)
    removed = down_removed = 0.0
    for c in classes:
        r = (class_bytes(cfg, c, stock_assign[c["name"]])
             - class_bytes(cfg, c, design_assign[c["name"]]))
        if r > 0:
            removed += r
            if c["sensitivity_key"] in ("ffn_down", "experts_down"):
                down_removed += r
    share = (down_removed / removed) if removed > 0 else 0.0
    return 1.0 - a - b * share, share


def gb(x):
    return x / GB


# ---------------------------------------------------------------- census

def build_classes(cfg, m):
    """Per-token-read tensor classes: name, weights read per decode
    token, stock format, sensitivity key. Weights are COUNTS (the
    same counts Tool #1's decode_components uses), so class bytes at
    stock formats + kv_reads reproduce Tool #1's total exactly."""
    L, H = m["layers"], m["hidden"]
    a = m["attn"]
    classes = []

    def add(name, weights, fmt, skey):
        classes.append({"name": name, "weights": int(weights),
                        "stock_fmt": fmt, "sensitivity_key": skey,
                        # A class whose stock format is off-ladder
                        # (the MoE router ships F32) is pinned: the
                        # solver never requantizes it.
                        "pinned": fmt not in LADDER})

    add("lm_head", m["vocab"] * H, m["lm_head_fmt"], "lm_head")
    add("attn_q", L * H * a["q_dim"], a["q_fmt"], "attn_q")
    add("attn_k", L * H * a["kv_dim"], a["k_fmt"], "attn_k")
    add("attn_v", L * H * a["kv_dim"], a["v_fmt"], "attn_v")
    add("attn_o", L * a["q_dim"] * H, a["o_fmt"], "attn_o")
    if "moe" in m:
        moe = m["moe"]
        add("router", L * H * moe["experts"], moe["router_fmt"], "router")
        tk, ff = moe["topk"], moe["ff"]
        if L >= 3:
            add("experts_gate_up_first", tk * 2 * H * ff,
                moe["gate_up_fmt"], "experts_gate_up_first")
            add("experts_gate_up_last", tk * 2 * H * ff,
                moe["gate_up_fmt"], "experts_gate_up_last")
            add("experts_gate_up_mid", (L - 2) * tk * 2 * H * ff,
                moe["gate_up_fmt"], "experts_gate_up_mid")
        else:
            add("experts_gate_up", L * tk * 2 * H * ff,
                moe["gate_up_fmt"], "experts_gate_up")
        for i, g in enumerate(moe["down_layers"]):
            add(f"experts_down_g{i + 1} ({g['layers']} layers)",
                g["layers"] * tk * ff * H, g["fmt"], "experts_down")
    else:
        ff = m["ff"]
        if L >= 3:
            add("ffn_gate_up_first", 2 * H * ff, m["ff_fmt"],
                "ffn_gate_up_first")
            add("ffn_gate_up_last", 2 * H * ff, m["ff_fmt"],
                "ffn_gate_up_last")
            add("ffn_gate_up_mid", (L - 2) * 2 * H * ff, m["ff_fmt"],
                "ffn_gate_up_mid")
        else:
            add("ffn_gate_up", L * 2 * H * ff, m["ff_fmt"], "ffn_gate_up")
        for i, g in enumerate(m["ff_down_layers"]):
            add(f"ffn_down_g{i + 1} ({g['layers']} layers)",
                g["layers"] * H * ff, g["fmt"], "ffn_down")
    return classes


def fixed_bytes(cfg, m, prompt_len):
    """Bytes/token no requant can change: KV-cache reads (Tool #1)."""
    comp, _total = roofline.decode_components(cfg, m, prompt_len)
    return comp["kv_reads"]


def class_bytes(cfg, cls, fmt):
    return cls["weights"] * roofline.bpw(cfg, fmt)


def error_cost(cfg, sens, classes, assignment):
    """PREDICTED error-cost (ranking proxy built from the sensitivity
    weights - MEASURED where the campaign has measured a class,
    PRIOR elsewhere - unitless). NOT a KL or perplexity prediction."""
    err = sens["error_prior"]
    # Pinned classes (off-ladder stock, e.g. the F32 router) contribute
    # a constant under every assignment; they are excluded so stock and
    # design costs stay comparable.
    return sum(c["weights"] * sens_weight(sens, c["sensitivity_key"])
               * err[assignment[c["name"]]]
               for c in classes if not c["pinned"])


# ---------------------------------------------------------------- solver

def solve(cfg, sens, classes, budget_bytes):
    """Greedy Lagrangian upgrades from the ladder floor.
    Returns (assignment, total_weight_bytes, feasible_floor_bytes)."""
    err = sens["error_prior"]
    # Floor: cheapest bpw rung per class; ties (Q4_0/Q4_K) -> lower prior error.
    assignment = {}
    for c in classes:
        if c["pinned"]:
            assignment[c["name"]] = c["stock_fmt"]
            continue
        floor = min(LADDER, key=lambda f: (roofline.bpw(cfg, f), err[f]))
        assignment[c["name"]] = floor
    total = sum(class_bytes(cfg, c, assignment[c["name"]]) for c in classes)
    floor_total = total
    if total > budget_bytes:
        return assignment, total, floor_total
    # Greedy upgrades: best error-reduction per extra byte, while it fits.
    while True:
        best = None  # (ratio, cls, next_fmt, d_bytes)
        for c in classes:
            if c["pinned"]:
                continue
            cur = assignment[c["name"]]
            i = LADDER.index(cur)
            if i + 1 >= len(LADDER):
                continue
            nxt = LADDER[i + 1]
            d_bytes = class_bytes(cfg, c, nxt) - class_bytes(cfg, c, cur)
            d_err = (c["weights"] * sens_weight(sens, c["sensitivity_key"])
                     * (err[cur] - err[nxt]))
            if d_bytes <= 0:  # free upgrade (Q4_0 -> Q4_K): always take it
                ratio = float("inf") if d_err > 0 else 0.0
            else:
                ratio = d_err / d_bytes
            if total + max(d_bytes, 0) <= budget_bytes and d_err > 0:
                if best is None or ratio > best[0]:
                    best = (ratio, c, nxt, d_bytes)
        if best is None:
            break
        _r, c, nxt, d_bytes = best
        assignment[c["name"]] = nxt
        total += d_bytes
    return assignment, total, floor_total


# ---------------------------------------------------------------- api

def _round(x, n=4):
    return round(float(x), n)


def _model(cfg, model):
    if model not in cfg["models"]:
        raise ValueError(f"unknown model '{model}' "
                         f"(have: {', '.join(sorted(cfg['models']))})")
    return cfg["models"][model]


def api_census(cfg, sens, model, prompt_len=roofline.DEFAULT_PROMPT):
    m = _model(cfg, model)
    classes = build_classes(cfg, m)
    fixed = fixed_bytes(cfg, m, prompt_len)
    rows = []
    wtot = 0.0
    for c in classes:
        b = class_bytes(cfg, c, c["stock_fmt"])
        wtot += b
        rows.append({
            "class": c["name"], "weights_per_token": c["weights"],
            "stock_fmt": c["stock_fmt"],
            "stock_gb": _round(gb(b), 4),
            "sensitivity_key": c["sensitivity_key"],
            "sensitivity_weight": sens_weight(sens, c["sensitivity_key"]),
            "sensitivity_basis": sens_basis(sens, c["sensitivity_key"]),
            "pinned_off_ladder": c["pinned"],
        })
    _comp, roof_total = roofline.decode_components(cfg, m, prompt_len)
    return {
        "model": model, "name": m["name"], "prompt_len": prompt_len,
        "classes": rows,
        "fixed_kv_reads_gb": _round(gb(fixed), 4),
        "stock_weight_gb_per_token": _round(gb(wtot), 4),
        "stock_total_gb_per_token": _round(gb(wtot + fixed), 4),
        "roofline_total_gb_per_token": _round(gb(roof_total), 4),
        "census_matches_roofline": abs(wtot + fixed - roof_total) < 1e-6,
        "tied_embeddings": bool(m.get("tied")),
        "note": "Sensitivity weights are from sensitivity.json, each "
                "labelled by basis: MEASURED (lm_head, ffn_down - "
                "DIET-VERIFY-R1/R2 on-device KL, 2026-12-03) or PRIOR "
                "(heuristic, unverified). Embedding rows are not read per "
                "token (one row); for tied models the lm_head tensor IS "
                "the embedding tensor and is counted once, as lm_head.",
    }


def verification_protocol(model_key, device_key):
    """The gates that would make a design real. KL tolerance is a
    PROPOSED gate: the campaign's exactness bars were written for
    kernel changes (weights unchanged, KL exactly stock). A requant
    changes the weights, so no campaign tolerance exists yet - this
    one must be ratified before it is used to pass/fail a mix."""
    return {
        "label": "VERIFICATION PROTOCOL (the design is a plan until "
                 "every step passes on-device)",
        "steps": [
            "1. Re-quantize the stock GGUF with llama.cpp quantize "
            "using per-tensor type overrides to realize the class "
            "assignment (tensor-type rules file; class granularity = "
            "tensor groups, so map classes to tensor name patterns "
            "first and diff the realized mix against the design).",
            "2. KL gate (campaign method): eval kl --prefix-len 300 "
            "--eval-tokens 48 against the STOCK file's reference. "
            "PROPOSED tolerance (not a campaign standard - ratify "
            "before use): production-row PPL shift <= +2% and mean "
            "D_KL <= 0.02 vs stock. Generation md5 WILL differ from "
            "stock - that is expected and is not a failure.",
            "3. Coherence gate (campaign method): 256-token greedy "
            "generation, --temp 0, read by a human; must be clean, "
            "on-topic text with no looping or degradation.",
            "4. Re-race: same protocol as the model's campaign race "
            "(same machine, same prompt/gen settings, interleaved "
            "sessions, median wins). The design only counts if the "
            "re-race median beats the stock mix's verified number.",
            "5. If any gate fails: the mix is refuted, record it in "
            "the device report with the KL number, and the next "
            "design iteration raises the failed class's sensitivity "
            "weight in sensitivity.json - a MEASUREMENT replacing a "
            "prior, which is the point of the tool.",
        ],
        "model": model_key, "device": device_key,
    }


def api_design(cfg, sens, model, device=None, target_gb=None, cut_pct=None,
               target_toks=None, prompt_len=roofline.DEFAULT_PROMPT):
    m = _model(cfg, model)
    classes = build_classes(cfg, m)
    fixed = fixed_bytes(cfg, m, prompt_len)
    stock_assign = {c["name"]: c["stock_fmt"] for c in classes}
    stock_w = sum(class_bytes(cfg, c, c["stock_fmt"]) for c in classes)
    stock_total = stock_w + fixed
    stock_err = error_cost(cfg, sens, classes, stock_assign)

    dev = None
    rate = None
    if device:
        if device not in cfg["devices"]:
            raise ValueError(f"unknown device '{device}' "
                             f"(have: {', '.join(sorted(cfg['devices']))})")
        dev = cfg["devices"][device]
        rate = dev["effective_gbs"]
    given = [x for x in (target_gb, cut_pct, target_toks) if x is not None]
    if len(given) != 1:
        raise ValueError("give exactly one of target_gb, cut_pct, "
                         "target_toks (+device)")
    if target_gb is not None:
        target = target_gb * GB
        target_desc = f"{target_gb} GB/token"
    elif cut_pct is not None:
        target = stock_total * (1.0 - cut_pct / 100.0)
        target_desc = f"{cut_pct}% below stock ({gb(target):.3f} GB/token)"
    else:
        if rate is None:
            raise ValueError("target_toks requires a device (its "
                             "effective rate converts tok/s to bytes)")
        target = rate * GB / target_toks
        target_desc = (f"{target_toks} tok/s at {device} effective "
                       f"{rate} GB/s -> {gb(target):.3f} GB/token")

    budget = target - fixed
    assignment, w_bytes, floor_w = solve(cfg, sens, classes, budget)
    total = w_bytes + fixed
    feasible = floor_w + fixed <= target
    err = error_cost(cfg, sens, classes, assignment)

    rows = []
    for c in classes:
        rows.append({
            "class": c["name"],
            "weights_per_token": c["weights"],
            "stock_fmt": c["stock_fmt"],
            "design_fmt": assignment[c["name"]],
            "stock_gb": _round(gb(class_bytes(cfg, c, c["stock_fmt"])), 4),
            "design_gb": _round(gb(class_bytes(cfg, c, assignment[c["name"]])), 4),
            "sensitivity_weight": sens_weight(sens, c["sensitivity_key"]),
            "sensitivity_basis": sens_basis(sens, c["sensitivity_key"]),
        })
    out = {
        "label": "DESIGN - all numbers PREDICTED, priors labelled; "
                 "this is a plan, not a result",
        "model": model, "name": m["name"],
        "device": device, "prompt_len": prompt_len,
        "target": target_desc,
        "target_gb_per_token": _round(gb(target), 4),
        "feasible_within_engine_ladder": feasible,
        "stock_total_gb_per_token": _round(gb(stock_total), 4),
        "design_total_gb_per_token": _round(gb(total), 4),
        "design_delta_vs_stock_pct": _round(
            100.0 * (total - stock_total) / stock_total, 2),
        "fixed_kv_reads_gb": _round(gb(fixed), 4),
        "assignment": rows,
        "error_cost_stock_units": _round(stock_err / 1e9, 3),
        "error_cost_design_units": _round(err / 1e9, 3),
        "error_cost_delta_pct": _round(
            100.0 * (err - stock_err) / stock_err, 2) if stock_err else 0.0,
        "error_cost_note": "Error-cost is a ranking proxy built from "
                           "sensitivity.json weights (MEASURED for "
                           "lm_head/ffn_down, PRIOR elsewhere), NOT a "
                           "predicted KL/PPL.",
        "verification_protocol": verification_protocol(model, device),
    }
    if not feasible:
        out["closest_achievable_gb_per_token"] = _round(gb(floor_w + fixed), 4)
        out["feasibility_note"] = (
            "TARGET UNREACHABLE inside the engine's format ladder: "
            "even with every class on the cheapest implemented rung "
            "(4.5 bpw) the mix is "
            f"{gb(floor_w + fixed):.3f} GB/token. Going lower needs a "
            "sub-4.5-bpw format the engine does not implement today "
            "(IQ4_XS 4.25 bpw / Q3_K class) - an engine project, not "
            "a requant. The assignment shown IS the closest "
            "achievable mix.")
    if dev is not None:
        ceil_toks = rate / gb(total)
        out["predicted_ceiling_tok_s_at_effective_rate"] = _round(ceil_toks, 2)
        out["effective_rate_gbs"] = rate
        out["effective_rate_label"] = dev["effective_label"]
        cur = dev.get("campaign_current", {}).get(model)
        if cur:
            stock_ceil = rate / gb(stock_total)
            eff_frac = cur / stock_ceil
            out["campaign_verified_tok_s_stock_mix"] = cur
            out["demonstrated_efficiency_of_ceiling_pct"] = _round(
                100.0 * eff_frac, 1)
            uniform = ceil_toks * eff_frac
            out["predicted_tok_s_if_efficiency_holds"] = _round(uniform, 2)
            factor, share = haircut_factor(
                sens, classes, stock_assign, assignment, cfg)
            cal = sens.get("predictor_calibration", {})
            out["predicted_tok_s_calibrated"] = _round(uniform * factor, 2)
            out["efficiency_haircut"] = {
                "label": "CALIBRATED (2 points, DIET-VERIFY-R1/R2 - "
                         "a hypothesis, not a law)",
                "a": cal.get("a", 0.0), "b": cal.get("b", 0.0),
                "down_share_of_removed_bytes": _round(share, 4),
                "factor": _round(factor, 5),
            }
            out["efficiency_note"] = (
                "PREDICTED three ways: the raw ceiling if the design "
                "ran at the device's effective rate end-to-end; the "
                "same ceiling scaled by this model+device pair's "
                "demonstrated efficiency (verified / stock ceiling) - "
                "the uniform-efficiency prediction; and that number "
                "times the CALIBRATED haircut factor, which prices "
                "R1/R2's finding that a diet's realized efficiency "
                "slips when the removed bytes come from the down "
                "classes (Q6_K streams slower; the fixed non-bytes "
                "slice dilutes the win). The calibrated number is "
                "the honest planning number; the ceiling is the bound.")
    return out


def api_validate(cfg, sens):
    """Tool self-validation: (a) stock reproduction vs Tool #1 for
    every configured model; (b) monotonicity sweep on the two
    headline models."""
    checks = []
    for key in sorted(cfg["models"]):
        cen = api_census(cfg, sens, key)
        ok = cen["census_matches_roofline"]
        checks.append({
            "check": f"(a) stock census == roofline total [{key}]",
            "pass": bool(ok),
            "detail": f"census {cen['stock_total_gb_per_token']} vs "
                      f"roofline {cen['roofline_total_gb_per_token']} "
                      "GB/token",
        })
    mono = {}
    for key in ("llama-3.2-3b", "gemma-4-12b"):
        m = cfg["models"][key]
        classes = build_classes(cfg, m)
        fixed = fixed_bytes(cfg, m, roofline.DEFAULT_PROMPT)
        stock_total = sum(class_bytes(cfg, c, c["stock_fmt"])
                          for c in classes) + fixed
        prev_err, prev_bytes, ok = None, None, True
        detail = []
        for cut in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0):
            target = stock_total * (1 - cut / 100.0)
            a, w, _f = solve(cfg, sens, classes, target - fixed)
            e = error_cost(cfg, sens, classes, a)
            tot = w + fixed
            detail.append(f"cut {cut:.0f}%: {gb(tot):.3f} GB, "
                          f"err {e / 1e9:.2f}")
            if prev_err is not None:
                # tightening (larger cut) must never DECREASE error-cost
                if e < prev_err - 1e-6:
                    ok = False
                # ...and never increase bytes
                if tot > prev_bytes + 1e-6:
                    ok = False
            prev_err, prev_bytes = e, tot
        mono[key] = {"pass": ok, "sweep": detail}
        checks.append({"check": f"(b) monotonicity sweep [{key}]",
                       "pass": ok, "detail": "; ".join(detail)})
    # (c) Calibration replay: the two on-device diet measurements
    # (R1 combined, R2 V-HEAD; M1 Pro, llama-3.2-3b) run through the
    # uniform predictor and the CALIBRATED haircut predictor. The
    # calibrated miss must be smaller than the uniform miss on both.
    # (2 points, 2 parameters - the fit is exact by construction;
    # this check guards the machinery, it does not confirm the law.)
    key = "llama-3.2-3b"
    m = cfg["models"][key]
    classes = build_classes(cfg, m)
    fixed = fixed_bytes(cfg, m, roofline.DEFAULT_PROMPT)
    stock_assign = {c["name"]: c["stock_fmt"] for c in classes}
    stock_total = sum(class_bytes(cfg, c, c["stock_fmt"])
                      for c in classes) + fixed
    verified = cfg["devices"]["m1pro"]["campaign_current"][key]
    cases = []
    for label, mutate, measured, src in (
            ("V-HEAD (lm_head only)",
             lambda a: a.update({"lm_head": "Q4_K"}), 66.40,
             "DIET-VERIFY-R2.md"),
            ("combined (head + ffn_down Q6_K group)",
             lambda a: (a.update({"lm_head": "Q4_K"}),
                        a.update({c["name"]: "Q4_K" for c in classes
                                  if c["sensitivity_key"] == "ffn_down"
                                  and c["stock_fmt"] == "Q6_K"})),
             68.23, "DIET-VERIFY-R1.md")):
        assign = dict(stock_assign)
        mutate(assign)
        tot = sum(class_bytes(cfg, c, assign[c["name"]])
                  for c in classes) + fixed
        uniform = verified * stock_total / tot
        factor, share = haircut_factor(sens, classes, stock_assign,
                                       assign, cfg)
        calib = uniform * factor
        cases.append((label, uniform, calib, measured, share, src))
    ok = all(abs(cal / meas - 1) < abs(uni / meas - 1)
             for _l, uni, cal, meas, _s, _src in cases)
    detail = "; ".join(
        f"{l}: uniform {u:.2f} (miss {100 * (meas / u - 1):+.2f}%) -> "
        f"calibrated {cal:.2f} (miss {100 * (meas / cal - 1):+.2f}%), "
        f"down_share {s:.3f}, measured {meas} [{src}]"
        for l, u, cal, meas, s, src in cases)
    checks.append({"check": "(c) predictor calibration replay "
                            "[llama-3.2-3b R1/R2 diets]",
                   "pass": bool(ok), "detail": detail})
    return {"all_pass": all(c["pass"] for c in checks), "checks": checks}


def api_list(cfg, sens):
    return {
        "models": {k: v["name"] for k, v in cfg["models"].items()},
        "devices": {k: {"name": v["name"],
                        "effective_gbs": v["effective_gbs"]}
                    for k, v in cfg["devices"].items()},
        "ladder_engine_implemented": LADDER,
        "ladder_excluded_no_kernel": ["Q5_0", "Q5_1", "Q4_1",
                                      "IQ4_XS", "Q3_K", "Q2_K"],
        "sensitivity_note": "Sensitivity/error weights are in "
                            "sensitivity.json (editable): MEASURED for "
                            "lm_head/ffn_down (DIET-VERIFY-R1/R2), "
                            "PRIOR for all other classes.",
    }


# ---------------------------------------------------------------- cli

def _print_design(d):
    print(d["label"])
    print(f"{d['name']}  (target: {d['target']})")
    print(f"stock {d['stock_total_gb_per_token']:.3f} GB/token -> "
          f"design {d['design_total_gb_per_token']:.3f} GB/token "
          f"({d['design_delta_vs_stock_pct']:+.1f}%; fixed KV reads "
          f"{d['fixed_kv_reads_gb']:.3f} GB)")
    print(f"feasible within engine ladder: "
          f"{d['feasible_within_engine_ladder']}")
    if not d["feasible_within_engine_ladder"]:
        print(f"CLOSEST ACHIEVABLE: "
              f"{d['closest_achievable_gb_per_token']:.3f} GB/token")
        print(d["feasibility_note"])
    w = max(len(r["class"]) for r in d["assignment"])
    for r in d["assignment"]:
        print(f"  {r['class']:<{w}}  {r['stock_fmt']:>5} "
              f"{r['stock_gb']:7.3f} -> {r['design_fmt']:>5} "
              f"{r['design_gb']:7.3f} GB   (sens {r['sensitivity_weight']} "
              f"{r['sensitivity_basis']})")
    print(f"error-cost (weighted units): stock "
          f"{d['error_cost_stock_units']} -> design "
          f"{d['error_cost_design_units']} "
          f"({d['error_cost_delta_pct']:+.1f}%) - ranking proxy, "
          f"NOT a KL prediction")
    if "predicted_ceiling_tok_s_at_effective_rate" in d:
        print(f"PREDICTED ceiling at effective rate: "
              f"{d['predicted_ceiling_tok_s_at_effective_rate']} tok/s")
        if "predicted_tok_s_if_efficiency_holds" in d:
            print(f"PREDICTED if demonstrated efficiency holds: "
                  f"{d['predicted_tok_s_if_efficiency_holds']} tok/s "
                  f"(stock verified: "
                  f"{d['campaign_verified_tok_s_stock_mix']})")
        if "predicted_tok_s_calibrated" in d:
            h = d["efficiency_haircut"]
            print(f"PREDICTED calibrated (haircut x{h['factor']}, "
                  f"down_share {h['down_share_of_removed_bytes']}): "
                  f"{d['predicted_tok_s_calibrated']} tok/s "
                  f"[CALIBRATED, 2 points]")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=roofline.DEFAULT_CONFIG,
                    help="roofline models.json (Tool #1 config)")
    ap.add_argument("--sensitivity", default=DEFAULT_SENS)
    ap.add_argument("--json", action="store_true",
                    help="print the api result as JSON")
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("census")
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", type=int, default=roofline.DEFAULT_PROMPT)
    p = sub.add_parser("design")
    p.add_argument("--model", required=True)
    p.add_argument("--device")
    p.add_argument("--target-gb", type=float)
    p.add_argument("--cut-pct", type=float)
    p.add_argument("--target-toks", type=float)
    p.add_argument("--prompt", type=int, default=roofline.DEFAULT_PROMPT)
    sub.add_parser("validate")
    sub.add_parser("list")
    args = ap.parse_args()
    cfg = roofline.load_config(args.config)
    sens = load_sensitivity(args.sensitivity)
    try:
        if args.mode == "census":
            out = api_census(cfg, sens, args.model, args.prompt)
        elif args.mode == "design":
            out = api_design(cfg, sens, args.model, device=args.device,
                             target_gb=args.target_gb,
                             cut_pct=args.cut_pct,
                             target_toks=args.target_toks,
                             prompt_len=args.prompt)
        elif args.mode == "validate":
            out = api_validate(cfg, sens)
        else:
            out = api_list(cfg, sens)
    except ValueError as e:
        print(f"error: {e}")
        sys.exit(2)
    if args.json or args.mode in ("validate", "list"):
        print(json.dumps(out, indent=1))
    elif args.mode == "census":
        print(f"{out['name']} - class census (prompt {out['prompt_len']})")
        for r in out["classes"]:
            print(f"  {r['class']:<38} {r['weights_per_token']:>13,} w  "
                  f"{r['stock_fmt']:>5}  {r['stock_gb']:7.3f} GB  "
                  f"sens {r['sensitivity_weight']} "
                  f"{r['sensitivity_basis']}")
        print(f"  fixed KV reads: {out['fixed_kv_reads_gb']:.3f} GB")
        print(f"  TOTAL {out['stock_total_gb_per_token']:.3f} GB/token "
              f"(roofline: {out['roofline_total_gb_per_token']:.3f}, "
              f"match: {out['census_matches_roofline']})")
    else:
        _print_design(out)


if __name__ == "__main__":
    main()
