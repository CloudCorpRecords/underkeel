#!/usr/bin/env python3
"""Underkeel roofline / bytes-moved calculator.

Pure arithmetic, stdlib only. Answers three questions for the kernel
campaign:

  bytes    how many bytes must stream per generated token, by component?
  implied  a measured ms figure -> what GB/s does that imply per component?
  predict  if every component ran at a device's bandwidth, what tok/s
           ceiling follows, and how far is the verified number from it?

Config (formats, devices, models) lives in models.json beside this file.
Every config value carries its source; shapes not in the campaign records
are marked ASSUMED there, never silently invented here.

Units: decimal throughout (1 GB = 1e9 bytes, 1 GB/s = 1e9 B/s), matching
the campaign reports. Bytes/token counts weight reads + KV-cache reads
for one decode step; the embedding row read is ~hidden bytes and is not
counted in decode (it is counted in the file-size cross-check).
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "models.json")
DEFAULT_PROMPT = 128  # the campaign's record operating point


def load_config(path):
    with open(path) as f:
        return json.load(f)


def bpw(cfg, fmt):
    """Bytes per weight for a quant format."""
    f = cfg["formats"][fmt]
    return f["bytes_per_block"] / f["weights_per_block"]


def fmt_bytes(cfg, n_weights, fmt):
    return n_weights * bpw(cfg, fmt)


def split_by_layers(cfg, groups, weights_per_layer):
    """groups: [{fmt, layers}] -> {fmt: total_bytes} for a per-layer tensor."""
    out = {}
    for g in groups:
        b = fmt_bytes(cfg, weights_per_layer * g["layers"], g["fmt"])
        out[g["fmt"]] = out.get(g["fmt"], 0.0) + b
    return out


def decode_components(cfg, m, prompt_len):
    """Bytes moved per decode token, by component. Returns (dict, total)."""
    L, H = m["layers"], m["hidden"]
    a = m["attn"]
    kv_bpw = bpw(cfg, m["kv_format"])
    comp = {}
    comp["attention_q"] = fmt_bytes(cfg, L * H * a["q_dim"], a["q_fmt"])
    comp["attention_kv_weights"] = fmt_bytes(
        cfg, L * H * a["kv_dim"], a["k_fmt"]) + fmt_bytes(
        cfg, L * H * a["kv_dim"], a["v_fmt"])
    comp["attention_o"] = fmt_bytes(cfg, L * a["q_dim"] * H, a["o_fmt"])
    # KV cache reads: for each layer, read K and V for every past position.
    comp["kv_reads"] = L * prompt_len * a["kv_dim"] * 2 * kv_bpw
    if "moe" in m:
        moe = m["moe"]
        comp["router"] = fmt_bytes(cfg, L * H * moe["experts"],
                                   moe["router_fmt"])
        comp["experts_gate_up"] = fmt_bytes(
            cfg, L * moe["topk"] * 2 * H * moe["ff"], moe["gate_up_fmt"])
        down = split_by_layers(
            cfg, moe["down_layers"], moe["topk"] * moe["ff"] * H)
        for fmt, b in down.items():
            comp["experts_down_" + fmt.lower()] = b
    else:
        comp["ffn_gate_up"] = fmt_bytes(cfg, L * 2 * H * m["ff"], m["ff_fmt"])
        down = split_by_layers(cfg, m["ff_down_layers"], H * m["ff"])
        for fmt, b in down.items():
            comp["ffn_down_" + fmt.lower()] = b
    comp["lm_head"] = fmt_bytes(cfg, m["vocab"] * H, m["lm_head_fmt"])
    return comp, sum(comp.values())


def file_size_bytes(cfg, m):
    """Modelled GGUF weight bytes (all tensors, all experts)."""
    L, H = m["layers"], m["hidden"]
    a = m["attn"]
    total = 0.0
    total += fmt_bytes(cfg, L * H * a["q_dim"], a["q_fmt"])
    total += fmt_bytes(cfg, L * H * a["kv_dim"], a["k_fmt"])
    total += fmt_bytes(cfg, L * H * a["kv_dim"], a["v_fmt"])
    total += fmt_bytes(cfg, L * a["q_dim"] * H, a["o_fmt"])
    if "moe" in m:
        moe = m["moe"]
        total += fmt_bytes(cfg, L * H * moe["experts"], moe["router_fmt"])
        total += fmt_bytes(cfg, L * moe["experts"] * 2 * H * moe["ff"],
                           moe["gate_up_fmt"])
        down = split_by_layers(
            cfg, moe["down_layers"], moe["experts"] * moe["ff"] * H)
        total += sum(down.values())
    else:
        total += fmt_bytes(cfg, L * 2 * H * m["ff"], m["ff_fmt"])
        down = split_by_layers(cfg, m["ff_down_layers"], H * m["ff"])
        total += sum(down.values())
    # Embeddings; if tied, the lm_head tensor IS the embedding tensor.
    total += fmt_bytes(cfg, m["vocab"] * H, m["embd_fmt"])
    if not m.get("tied"):
        total += fmt_bytes(cfg, m["vocab"] * H, m["lm_head_fmt"])
    return total


def prefill_bytes(cfg, m, chunk, position):
    """Bytes for one prefill chunk of `chunk` tokens at prompt `position`.

    Weights are read once per chunk. For an MoE model a 128-token chunk
    is assumed to touch every expert (labelled in the output). KV writes
    cover the chunk's new positions; KV reads approximate attention over
    position + chunk/2 past positions per new token.
    """
    L = m["layers"]
    a = m["attn"]
    kv_bpw = bpw(cfg, m["kv_format"])
    # All weights are read once per chunk (for an MoE model a 128-token
    # chunk is assumed to touch every expert; the head is read for the
    # chunk's logits). Embedding row reads are negligible and included
    # in the file-size figure used here.
    weights = file_size_bytes(cfg, m)
    kv_write = chunk * L * a["kv_dim"] * 2 * kv_bpw
    kv_read = chunk * (position + chunk / 2.0) * L * a["kv_dim"] * 2 * kv_bpw
    total = weights + kv_write + kv_read
    parts = {
        "weights_once (all experts if MoE)": weights,
        "kv_writes": kv_write,
        "kv_reads": kv_read,
    }
    return parts, total


def gb(x):
    return x / 1e9


def print_table(rows, total=None):
    w = max(len(r[0]) for r in rows)
    for name, b in rows:
        share = f"{100.0 * b / total:5.1f}%" if total else ""
        print(f"  {name:<{w}}  {gb(b):9.3f} GB  {share}")
    if total:
        print(f"  {'TOTAL':<{w}}  {gb(total):9.3f} GB")


def cmd_formats(cfg, _args):
    print(f"{'format':<8} {'B/block':>8} {'w/block':>8} {'B/weight':>9} "
          f"{'bits/weight':>12}")
    for name in sorted(k for k in cfg["formats"] if not k.startswith("_")):
        f = cfg["formats"][name]
        b = f["bytes_per_block"] / f["weights_per_block"]
        print(f"{name:<8} {f['bytes_per_block']:>8} {f['weights_per_block']:>8}"
              f" {b:>9.4f} {8 * b:>12.3f}")


def cmd_bytes(cfg, args):
    m = cfg["models"][args.model]
    comp, total = decode_components(cfg, m, args.prompt)
    print(f"{m['name']}")
    print(f"decode bytes/token at prompt {args.prompt} "
          f"(KV {m['kv_format']}):")
    print_table(sorted(comp.items(), key=lambda kv: -kv[1]), total)
    fs = file_size_bytes(cfg, m)
    rec = m.get("file_gb_recorded")
    note = ""
    if rec:
        note = (f"  (recorded file {rec:.2f} GB, modelled "
                f"{100.0 * gb(fs) / rec - 100:+.1f}%)")
    print(f"modelled file size: {gb(fs):.2f} GB{note}")
    parts, ptotal = prefill_bytes(cfg, m, args.chunk, args.prompt)
    print(f"prefill chunk of {args.chunk} tokens at position {args.prompt}:")
    print_table(list(parts.items()), ptotal)
    print(f"  = {gb(ptotal) / args.chunk:.3f} GB/token over the chunk")


def cmd_implied(cfg, args):
    m = cfg["models"][args.model]
    comp, total = decode_components(cfg, m, args.prompt)
    dev = cfg["devices"].get(args.device) if args.device else None
    if args.ms:
        gbs = gb(total) / (args.ms / 1000.0)
        line = (f"whole token: {gb(total):.3f} GB in {args.ms} ms "
                f"-> {gbs:.1f} GB/s")
        if dev:
            line += f" = {100.0 * gbs / dev['peak_gbs']:.0f}% of " \
                    f"{dev['name']} spec peak ({dev['peak_gbs']} GB/s)"
        print(line)
    for s in args.slice or []:
        name, _, ms = s.partition("=")
        if name not in comp:
            print(f"unknown component '{name}' "
                  f"(have: {', '.join(sorted(comp))})")
            sys.exit(2)
        ms = float(ms)
        gbs = gb(comp[name]) / (ms / 1000.0)
        line = f"{name}: {gb(comp[name]):.3f} GB in {ms} ms -> {gbs:.1f} GB/s"
        if dev:
            line += f" ({100.0 * gbs / dev['peak_gbs']:.0f}% of spec peak)"
        print(line)


def cmd_predict(cfg, args):
    m = cfg["models"][args.model]
    dev = cfg["devices"][args.device]
    comp, total = decode_components(cfg, m, args.prompt)
    b = gb(total)
    print(f"{m['name']} on {dev['name']}")
    print(f"bytes/token: {b:.3f} GB (prompt {args.prompt})")
    for label, rate in (("spec peak", dev["peak_gbs"]),
                        ("effective in-graph", dev["effective_gbs"])):
        ceil = rate / b
        print(f"  ceiling at {label} {rate} GB/s: {ceil:.2f} tok/s")
    cur = dev.get("campaign_current", {}).get(args.model)
    if cur:
        eff = dev["effective_gbs"]
        ceil = eff / b
        implied = b * cur
        print(f"  campaign verified: {cur} tok/s "
              f"(implies {implied:.1f} GB/s whole-token average)")
        print(f"  gap to the effective-rate ceiling: "
              f"{ceil - cur:.2f} tok/s ({100.0 * cur / ceil:.0f}% of it)")
        print(f"  note: the gap is time NOT explained by weight streaming "
              f"at the best demonstrated in-graph rate - dispatch, "
              f"attention-core, and non-overlapped work live there.")
    else:
        print("  no campaign verified number for this model on this device.")


def _round(x, n=4):
    return round(float(x), n)


def api_formats(cfg):
    out = {}
    for name in sorted(k for k in cfg["formats"] if not k.startswith("_")):
        f = cfg["formats"][name]
        b = f["bytes_per_block"] / f["weights_per_block"]
        out[name] = {"bytes_per_block": f["bytes_per_block"],
                     "weights_per_block": f["weights_per_block"],
                     "bytes_per_weight": _round(b),
                     "bits_per_weight": _round(8 * b, 3)}
    return out


def api_list(cfg):
    return {
        "models": {k: v["name"] for k, v in cfg["models"].items()},
        "devices": {k: {"name": v["name"], "peak_gbs": v["peak_gbs"],
                        "effective_gbs": v["effective_gbs"]}
                    for k, v in cfg["devices"].items()},
        "formats": sorted(k for k in cfg["formats"]
                          if not k.startswith("_")),
    }


def _model(cfg, model):
    if model not in cfg["models"]:
        raise ValueError(f"unknown model '{model}' "
                         f"(have: {', '.join(sorted(cfg['models']))})")
    return cfg["models"][model]


def _device(cfg, device):
    if device not in cfg["devices"]:
        raise ValueError(f"unknown device '{device}' "
                         f"(have: {', '.join(sorted(cfg['devices']))})")
    return cfg["devices"][device]


def api_bytes(cfg, model, prompt_len=DEFAULT_PROMPT, chunk=128):
    m = _model(cfg, model)
    comp, total = decode_components(cfg, m, prompt_len)
    parts, ptotal = prefill_bytes(cfg, m, chunk, prompt_len)
    return {
        "model": model,
        "name": m["name"],
        "prompt_len": prompt_len,
        "kv_format": m["kv_format"],
        "decode_bytes_per_token": {k: _round(gb(v), 4)
                                   for k, v in sorted(comp.items())},
        "decode_gb_per_token": _round(gb(total), 4),
        "modelled_file_gb": _round(gb(file_size_bytes(cfg, m)), 3),
        "recorded_file_gb": m.get("file_gb_recorded"),
        "prefill_chunk": {
            "chunk_tokens": chunk,
            "position": prompt_len,
            "parts_gb": {k: _round(gb(v), 4) for k, v in parts.items()},
            "total_gb": _round(gb(ptotal), 3),
            "gb_per_token": _round(gb(ptotal) / chunk, 4),
        },
    }


def api_implied(cfg, model, ms=None, component=None, component_ms=None,
                device=None, prompt_len=DEFAULT_PROMPT):
    m = _model(cfg, model)
    comp, total = decode_components(cfg, m, prompt_len)
    out = {"model": model, "prompt_len": prompt_len}
    dev = _device(cfg, device) if device else None
    if ms:
        g = gb(total) / (ms / 1000.0)
        out["whole_token"] = {"ms": ms, "gb": _round(gb(total), 4),
                              "gb_per_s": _round(g, 1)}
        if dev:
            out["whole_token"]["pct_of_spec_peak"] = _round(
                100.0 * g / dev["peak_gbs"], 1)
    if component:
        if component not in comp:
            raise ValueError(f"unknown component '{component}' "
                             f"(have: {', '.join(sorted(comp))})")
        if component_ms is None:
            raise ValueError("component_ms is required with component")
        g = gb(comp[component]) / (component_ms / 1000.0)
        out["component"] = {"name": component, "ms": component_ms,
                            "gb": _round(gb(comp[component]), 4),
                            "gb_per_s": _round(g, 1)}
        if dev:
            out["component"]["pct_of_spec_peak"] = _round(
                100.0 * g / dev["peak_gbs"], 1)
    if not ms and not component:
        raise ValueError("give ms (whole token) and/or component+component_ms")
    return out


def api_predict(cfg, model, device, prompt_len=DEFAULT_PROMPT):
    m = _model(cfg, model)
    dev = _device(cfg, device)
    comp, total = decode_components(cfg, m, prompt_len)
    b = gb(total)
    out = {
        "model": model,
        "device": device,
        "name": m["name"],
        "on": dev["name"],
        "prompt_len": prompt_len,
        "gb_per_token": _round(b, 4),
        "ceiling_spec_peak_tok_s": _round(dev["peak_gbs"] / b, 2),
        "ceiling_effective_tok_s": _round(dev["effective_gbs"] / b, 2),
        "effective_gbs": dev["effective_gbs"],
        "effective_label": dev["effective_label"],
        "spec_peak_gbs": dev["peak_gbs"],
    }
    cur = dev.get("campaign_current", {}).get(model)
    if cur:
        ceil = dev["effective_gbs"] / b
        out["campaign_verified_tok_s"] = cur
        out["implied_gb_per_s_at_verified"] = _round(b * cur, 1)
        out["gap_to_effective_ceiling_tok_s"] = _round(ceil - cur, 2)
        out["pct_of_effective_ceiling"] = _round(100.0 * cur / ceil, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("formats", help="print the quant format table")
    for name in ("bytes", "implied", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--prompt", type=int, default=DEFAULT_PROMPT,
                       help="prompt length for KV reads (default 128)")
        if name == "bytes":
            p.add_argument("--chunk", type=int, default=128,
                           help="prefill chunk size (default 128)")
        if name == "implied":
            p.add_argument("--ms", type=float,
                           help="measured whole-token ms")
            p.add_argument("--slice", action="append", metavar="NAME=MS",
                           help="component ms, repeatable; names from "
                                "`bytes` output")
            p.add_argument("--device")
        if name == "predict":
            p.add_argument("--device", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mode == "formats":
        cmd_formats(cfg, args)
    elif args.mode == "bytes":
        cmd_bytes(cfg, args)
    elif args.mode == "implied":
        cmd_implied(cfg, args)
    elif args.mode == "predict":
        cmd_predict(cfg, args)


if __name__ == "__main__":
    main()
