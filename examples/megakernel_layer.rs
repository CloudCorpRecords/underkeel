// Megakernel milestone 1 (Round 10): ONE full Gemma 4 layer (layer 0,
// SWA) as ONE persistent dispatch — 16 workgroups x 256 threads = 64
// waves (pre-flighted budget: 128 waves safe at this footprint class,
// 192 loses the device). Phases separated by the Round 9 epoch spin
// barrier; ALL cross-workgroup data travels as atomics or stays in
// one workgroup's slice (Round 9 visibility rule): the whole state
// lives in one atomic<u32> buffer and every access is atomicLoad /
// atomicStore. Standalone example; engine untouched.
//
// Modes:
//   gate   POS   reference (real fused chains) vs persistent kernel,
//                elementwise taps + final, determinism re-run
//   stress POS   48 sequential persistent dispatches, ring checked
//   timing POS   in-situ per-layer timing: reference composition vs
//                persistent dispatch, labelled extrapolation
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use underkeel::gemma::{rms_norm, rope_freqs, GemmaModel};
use underkeel::gpu::{matvec_attn, matvec_ffn, AttnArgs};

// ---- STATE layout (u32 words in the atomic state buffer) ----
const X: u32 = 0; // 3840 residual stream
const H: u32 = 3840; // 3840 normed input (h, then h2)
const AO: u32 = 7680; // 4096 attention output
const OO: u32 = 11776; // 3840 o-proj out, then down out
const QV: u32 = 15616; // 4096 Q after prep
const KC: u32 = 19712; // 2048 current K after prep
const VC: u32 = 21760; // 2048 current V after prep
const W_AN: u32 = 23808; // 3840 attn_norm
const W_PAN: u32 = 27648; // 3840 post_attn_norm
const W_FN: u32 = 31488; // 3840 ffn_norm
const W_PFN: u32 = 35328; // 3840 post_ffw_norm
const W_QN: u32 = 39168; // 256 q_norm
const W_KN: u32 = 39424; // 256 k_norm
const FREQ: u32 = 39680; // 128 rope freqs (swa)
const XQ1: u32 = 39808; // 1320: packed 960 | xs 120 | sums 240
const XQ2: u32 = 41128; // 1408: packed 1024 | xs 128 | sums 256
const XQA: u32 = 42536; // 5280: packed 3840 | xs 480 | sums 960
const GATE: u32 = 47816; // 15360
const UP: u32 = 63176; // 15360
const PART: u32 = 78536; // 64 partial-sum slots
const CTR: u32 = 78600; // [0] arrive [1] done [2] spinout
const RING: u32 = 78608; // 16*64 phase stamps
const KVR: u32 = 80656; // 256*2048 K ring
const VR: u32 = 614944; // 256*2048 V ring
const ATTNP: u32 = 1139232; // 16 heads x 2 halves x (256 acc + scalars)
const TAPO: u32 = 1147488; // 3840 tap: o-proj output copy
const TAPH: u32 = 1151328; // 3840 tap: h (first norm output) copy
const TOTAL: u32 = 1155168; // words

const LAYER_WGSL: &str = r#"
struct Params {
  nwg: u32, pos: u32, win: i32, spinlim: u32,
  eps: f32, los: f32, hd: u32, heads: u32,
  kvh: u32, group: u32, hidden: u32, inter: u32,
  kvdim: u32, cap: u32, w1q: u32, w1k: u32,
  w1v: u32, w1o: u32, w1d: u32, w2g: u32,
  w2u: u32, _p0: u32, _p1: u32, _p2: u32,
};
@group(0) @binding(0) var<storage, read> W1: array<u32>;
@group(0) @binding(1) var<storage, read> W2: array<u32>;
@group(0) @binding(2) var<storage, read_write> S: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;
var<workgroup> tile: array<u32, 240>;
var<workgroup> tile_xs: array<f32, 30>;
var<workgroup> tile_sums: array<i32, 60>;
var<workgroup> qv: array<f32, 256>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> vals: array<f32, 512>;
var<workgroup> shf: f32;
var<private> wg: u32;
var<private> t: u32;
var<private> warp: u32;
var<private> lane: u32;
var<private> qpw: u32;
var<private> qnb: u32;

const SX: u32 = 0u;
const SH: u32 = 3840u;
const SAO: u32 = 7680u;
const SOO: u32 = 11776u;
const SQV: u32 = 15616u;
const SKC: u32 = 19712u;
const SVC: u32 = 21760u;
const SW_AN: u32 = 23808u;
const SW_PAN: u32 = 27648u;
const SW_FN: u32 = 31488u;
const SW_PFN: u32 = 35328u;
const SW_QN: u32 = 39168u;
const SW_KN: u32 = 39424u;
const SFREQ: u32 = 39680u;
const SXQ1: u32 = 39808u;
const SXQ2: u32 = 41128u;
const SXQA: u32 = 42536u;
const SGATE: u32 = 47816u;
const SUP: u32 = 63176u;
const SPART: u32 = 78536u;
const SCTR: u32 = 78600u;
const SRING: u32 = 78608u;
const SKVR: u32 = 80656u;
const SVR: u32 = 614944u;
const SATTNP: u32 = 1139232u;
const STAPO: u32 = 1147488u;
const STAPH: u32 = 1151328u;

fn ld(a: u32) -> f32 { return bitcast<f32>(atomicLoad(&S[a])); }
fn st(a: u32, v: f32) { atomicStore(&S[a], bitcast<u32>(v)); }
fn raway(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
fn gelu_tanh_w(g: f32) -> f32 {
    return 0.5 * g * (1.0 + tanh(0.7978846 * (g + 0.044715 * g * g * g)));
}

fn gbar(epoch: u32) {
    if (t == 0u) {
        atomicStore(&S[SRING + wg * 64u + (epoch & 63u)], epoch + 1u);
        atomicAdd(&S[SCTR], 1u);
        let tgt = (epoch + 1u) * P.nwg;
        var spin = 0u;
        loop {
            if (atomicLoad(&S[SCTR]) >= tgt) { break; }
            spin = spin + 1u;
            if (spin > P.spinlim) { atomicStore(&S[SCTR + 2u], 1u); break; }
        }
    }
    workgroupBarrier();
}

// partial sumsq of S[base..base+n) over this WG's element slice ->
// PART[wg]; caller grid-barriers, then combined_inv().
fn partial_sumsq(base: u32, n: u32) {
    let lo = n * wg / P.nwg;
    let hi = n * (wg + 1u) / P.nwg;
    var ss = 0.0;
    for (var i = lo + t; i < hi; i += 256u) { let v = ld(base + i); ss += v * v; }
    partials[t] = ss;
    workgroupBarrier();
    if (t == 0u) {
        var s2 = 0.0;
        for (var i = 0u; i < 256u; i++) { s2 += partials[i]; }
        atomicStore(&S[SPART + wg], bitcast<u32>(s2));
    }
    workgroupBarrier();
}
fn combined_inv(n: u32) -> f32 {
    var ss = 0.0;
    for (var w = 0u; w < P.nwg; w++) { ss += bitcast<f32>(atomicLoad(&S[SPART + w])); }
    return 1.0 / sqrt(ss / f32(n) + P.eps);
}

// one 32-block of Q8 quantization (engine-exact: amax/127,
// round-half-away, clamp +-127, per-16 sums), written atomically.
fn quantize_block(xq: u32, b: u32, vals: array<f32, 32>) {
    var amax = 0.0;
    for (var j = 0u; j < 32u; j++) { amax = max(amax, abs(vals[j])); }
    let d = amax / 127.0;
    let pw = qpw; // packed words of the region (global set by caller)
    atomicStore(&S[xq + pw + b], bitcast<u32>(d));
    var s0 = 0;
    var s1 = 0;
    if (d != 0.0) {
        let id = 1.0 / d;
        for (var k = 0u; k < 8u; k++) {
            var w = 0u;
            for (var j = 0u; j < 4u; j++) {
                let q = i32(clamp(raway(vals[k * 4u + j] * id), -127.0, 127.0));
                w |= u32(q & 0xff) << (8u * j);
                if (k < 4u) { s0 += q; } else { s1 += q; }
            }
            atomicStore(&S[xq + b * 8u + k], w);
        }
    } else {
        for (var k = 0u; k < 8u; k++) { atomicStore(&S[xq + b * 8u + k], 0u); }
    }
    atomicStore(&S[xq + pw + qnb + b * 2u], bitcast<u32>(s0));
    atomicStore(&S[xq + pw + qnb + b * 2u + 1u], bitcast<u32>(s1));
}

fn quantize_range(src: u32, xq: u32, n: u32) {
    let nb = n / 32u;
    qpw = nb * 8u;
    qnb = nb;
    for (var b = wg * 256u + t; b < nb; b += P.nwg * 256u) {
        var vals: array<f32, 32>;
        for (var j = 0u; j < 32u; j++) { vals[j] = ld(src + b * 32u + j); }
        quantize_block(xq, b, vals);
    }
}

fn act_range() {
    let nb = P.inter / 32u;
    qpw = nb * 8u;
    qnb = nb;
    for (var b = wg * 256u + t; b < nb; b += P.nwg * 256u) {
        var vals: array<f32, 32>;
        for (var j = 0u; j < 32u; j++) {
            let g = ld(SGATE + b * 32u + j);
            let u = ld(SUP + b * 32u + j);
            vals[j] = gelu_tanh_w(g) * u;
        }
        quantize_block(SXQA, b, vals);
    }
}

// I8_V2 matvec body over staged tiles. Rows [lo,hi) of the tensor at
// word offset woff in WBUF; input is region xq (layout: packed | xs |
// sums); output rows -> S[ybase + row] via atomicStore.
fn mv_body(woff: u32, ybase: u32, xq: u32, inn: u32, lo: u32, hi: u32, use2: bool) {
    let blocks = inn / 32u;
    let pw = blocks * 8u;
    for (var r0 = lo; r0 < hi; r0 += 32u) {
        let row = r0 + warp;
        var acc = 0.0;
        for (var tile0 = 0u; tile0 < blocks; tile0 += 30u) {
            let tb = min(30u, blocks - tile0);
            for (var i = t; i < tb * 8u; i += 256u) { tile[i] = atomicLoad(&S[xq + tile0 * 8u + i]); }
            for (var i = t; i < tb; i += 256u) { tile_xs[i] = bitcast<f32>(atomicLoad(&S[xq + pw + tile0 + i])); }
            for (var i = t; i < tb * 2u; i += 256u) { tile_sums[i] = bitcast<i32>(atomicLoad(&S[xq + pw + blocks + tile0 * 2u + i])); }
            workgroupBarrier();
            if (row < hi) {
                let base = row * blocks;
                for (var b = tile0 + lane; b < tile0 + tb; b += 8u) {
                    let blk = base + b;
                    let boff = blk * 18u;
                    let w0 = boff >> 2u;
                    var v0: u32; var v1: u32; var v2: u32; var v3: u32; var v4: u32;
                    if (use2) {
                        v0 = W2[woff + w0]; v1 = W2[woff + w0 + 1u]; v2 = W2[woff + w0 + 2u]; v3 = W2[woff + w0 + 3u]; v4 = W2[woff + w0 + 4u];
                    } else {
                        v0 = W1[woff + w0]; v1 = W1[woff + w0 + 1u]; v2 = W1[woff + w0 + 2u]; v3 = W1[woff + w0 + 3u]; v4 = W1[woff + w0 + 4u];
                    }
                    let sh = (boff & 3u) * 8u;
                    var u0 = v0; var u1 = v1; var u2 = v2; var u3 = v3; var u4 = v4;
                    if (sh == 16u) {
                        u0 = (v0 >> 16u) | (v1 << 16u);
                        u1 = (v1 >> 16u) | (v2 << 16u);
                        u2 = (v2 >> 16u) | (v3 << 16u);
                        u3 = (v3 >> 16u) | (v4 << 16u);
                        u4 = v4 >> 16u;
                    }
                    let d = unpack2x16float(u0 & 0xffffu).x;
                    let ga = (u0 >> 16u) | (u1 << 16u);
                    let gb = (u1 >> 16u) | (u2 << 16u);
                    let gc = (u2 >> 16u) | (u3 << 16u);
                    let ge = (u3 >> 16u) | (u4 << 16u);
                    let lb = b - tile0;
                    let xb = lb * 8u;
                    var idot = 0;
                    idot += dot4I8Packed(ga & 0x0f0f0f0fu, tile[xb]);
                    idot += dot4I8Packed(gb & 0x0f0f0f0fu, tile[xb + 1u]);
                    idot += dot4I8Packed(gc & 0x0f0f0f0fu, tile[xb + 2u]);
                    idot += dot4I8Packed(ge & 0x0f0f0f0fu, tile[xb + 3u]);
                    idot += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, tile[xb + 4u]);
                    idot += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, tile[xb + 5u]);
                    idot += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, tile[xb + 6u]);
                    idot += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, tile[xb + 7u]);
                    idot -= 8 * (tile_sums[lb * 2u] + tile_sums[lb * 2u + 1u]);
                    acc += d * tile_xs[lb] * f32(idot);
                }
            }
            workgroupBarrier();
        }
        partials[t] = acc;
        workgroupBarrier();
        if (lane == 0u && row < hi) {
            var sum = 0.0;
            for (var i = 0u; i < 8u; i++) { sum += partials[warp * 8u + i]; }
            atomicStore(&S[ybase + row], bitcast<u32>(sum));
        }
        workgroupBarrier();
    }
}

fn blk_lo(n: u32) -> u32 { return (n / 32u) * wg / P.nwg * 32u; }
fn blk_hi(n: u32) -> u32 { return (n / 32u) * (wg + 1u) / P.nwg * 32u; }

// per-head prep: rms norm (weighted for Q/K, weightless for V) +
// neox RoPE for Q/K, in place on S[base + head*hd ..]
fn prep_head(base: u32, wbase: u32, weighted: bool, rope: bool) {
    let hd = P.hd;
    let off = base + wg * hd;
    for (var d = t; d < hd; d += 256u) { vals[d] = ld(off + d); }
    workgroupBarrier();
    if (t == 0u) {
        var ss = 0.0;
        for (var d = 0u; d < hd; d++) { ss += vals[d] * vals[d]; }
        shf = 1.0 / sqrt(ss / f32(hd) + P.eps);
    }
    workgroupBarrier();
    let inv = shf;
    if (weighted) {
        for (var d = t; d < hd; d += 256u) { vals[d] = vals[d] * inv * ld(wbase + d); }
    } else {
        for (var d = t; d < hd; d += 256u) { vals[d] = vals[d] * inv; }
    }
    workgroupBarrier();
    if (rope) {
        let half = hd / 2u;
        for (var i = t; i < half; i += 256u) {
            let ang = f32(P.pos) * ld(SFREQ + i);
            let c = cos(ang);
            let s = sin(ang);
            let a = vals[i];
            let b = vals[i + half];
            vals[i] = a * c - b * s;
            vals[i + half] = a * s + b * c;
        }
        workgroupBarrier();
    }
    for (var d = t; d < hd; d += 256u) { st(off + d, vals[d]); }
}

// ---- Round 11 (32-WG path): split-head prep ----
// Head h is owned by WG pair (2h, 2h+1); half = wg&1 owns dims
// [half*128, half*128+128). partials: caller computes sumsq of its
// half into PART[slot+wg]; grid barrier; then apply32 reads the
// pair's two slots. RoPE reads both halves back from STATE after
// a grid barrier (pair (i, i+128) crosses the halves).
fn half_sumsq(base: u32, head: u32, half: u32, slot: u32) {
    let off = base + head * P.hd + half * 128u;
    var ss = 0.0;
    for (var d = t; d < 128u; d += 256u) { let v = ld(off + d); ss += v * v; }
    partials[t] = ss;
    workgroupBarrier();
    if (t == 0u) {
        var s2 = 0.0;
        for (var i = 0u; i < 256u; i++) { s2 += partials[i]; }
        atomicStore(&S[SPART + slot + wg], bitcast<u32>(s2));
    }
    workgroupBarrier();
}
fn apply32(base: u32, wbase: u32, weighted: bool, head: u32, half: u32, slot: u32) {
    let pair = wg & ~1u;
    let ss = bitcast<f32>(atomicLoad(&S[SPART + slot + pair])) + bitcast<f32>(atomicLoad(&S[SPART + slot + pair + 1u]));
    let inv = 1.0 / sqrt(ss / f32(P.hd) + P.eps);
    let off = base + head * P.hd + half * 128u;
    if (weighted) {
        for (var d = t; d < 128u; d += 256u) { st(off + d, ld(off + d) * inv * ld(wbase + half * 128u + d)); }
    } else {
        for (var d = t; d < 128u; d += 256u) { st(off + d, ld(off + d) * inv); }
    }
}
fn rope32(base: u32, head: u32, half: u32) {
    let boff = base + head * P.hd;
    for (var i = t; i < 128u; i += 256u) {
        let ang = f32(P.pos) * ld(SFREQ + i);
        let c = cos(ang);
        let s = sin(ang);
        let a = ld(boff + i);
        let b = ld(boff + i + 128u);
        if (half == 0u) { st(boff + i, a * c - b * s); }
        else { st(boff + i + 128u, a * s + b * c); }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    wg = wid.x;
    t = lid.x;
    warp = t >> 3u;
    lane = t & 7u;
    let hidden = P.hidden;
    var epoch = 0u;
    // ---- NORM1: h = rms_norm(x, attn_norm) ----
    partial_sumsq(SX, hidden);
    gbar(epoch); epoch += 1u;
    {
        let inv = combined_inv(hidden);
        let lo = hidden * wg / P.nwg;
        let hi = hidden * (wg + 1u) / P.nwg;
        for (var i = lo + t; i < hi; i += 256u) { st(SH + i, ld(SX + i) * inv * ld(SW_AN + i)); }
    }
    gbar(epoch); epoch += 1u;
    for (var i = wg * 256u + t; i < 3840u; i += P.nwg * 256u) { st(STAPH + i, ld(SH + i)); }
    quantize_range(SH, SXQ1, hidden);
    gbar(epoch); epoch += 1u;
    // ---- QKV matvecs ----
    if (P.nwg == 32u) {
        mv_body(P.w1q, SQV, SXQ1, hidden, wg * 128u, wg * 128u + 128u, false);
        if (wg < 16u) {
            mv_body(P.w1k, SKC, SXQ1, hidden, wg * 128u, wg * 128u + 128u, false);
        } else {
            mv_body(P.w1v, SVC, SXQ1, hidden, (wg - 16u) * 128u, (wg - 16u) * 128u + 128u, false);
        }
        gbar(epoch); epoch += 1u;
        // ---- PREP32: split-head partials (Q in PART[wg], K/V in PART[32+wg]) ----
        {
            let head = wg / 2u;
            let half = wg & 1u;
            half_sumsq(SQV, head, half, 0u);
            if (wg < 16u) { half_sumsq(SKC, head, half, 32u); }
            else { half_sumsq(SVC, head - 8u, half, 32u); }
        }
        gbar(epoch); epoch += 1u;
        {
            let head = wg / 2u;
            let half = wg & 1u;
            apply32(SQV, SW_QN, true, head, half, 0u);
            if (wg < 16u) { apply32(SKC, SW_KN, true, head, half, 32u); }
            else { apply32(SVC, SW_QN, false, head - 8u, half, 32u); }
        }
        gbar(epoch); epoch += 1u;
        {
            let head = wg / 2u;
            let half = wg & 1u;
            rope32(SQV, head, half);
            if (wg < 16u) {
                rope32(SKC, head, half);
                let slot = SKVR + (P.pos % P.cap) * P.kvdim + head * P.hd + half * 128u;
                let src = SKC + head * P.hd + half * 128u;
                for (var d = t; d < 128u; d += 256u) { st(slot + d, ld(src + d)); }
            } else {
                let vh = head - 8u;
                let slot = SVR + (P.pos % P.cap) * P.kvdim + vh * P.hd + half * 128u;
                let src = SVC + vh * P.hd + half * 128u;
                for (var d = t; d < 128u; d += 256u) { st(slot + d, ld(src + d)); }
            }
        }
    } else {
    mv_body(P.w1q, SQV, SXQ1, hidden, wg * 256u, wg * 256u + 256u, false);
    if (wg < P.kvh) {
        mv_body(P.w1k, SKC, SXQ1, hidden, wg * 256u, wg * 256u + 256u, false);
    } else {
        mv_body(P.w1v, SVC, SXQ1, hidden, (wg - P.kvh) * 256u, (wg - P.kvh) * 256u + 256u, false);
    }
    // ---- PREP: Q (all WGs = heads), K (wg<kvh), V (wg>=kvh) ----
    prep_head(SQV, SW_QN, true, true);
    if (wg < P.kvh) {
        prep_head(SKC, SW_KN, true, true);
        let slot = SKVR + (P.pos % P.cap) * P.kvdim + wg * P.hd;
        for (var d = t; d < P.hd; d += 256u) { st(slot + d, ld(SKC + wg * P.hd + d)); }
    } else {
        let vh = wg - P.kvh;
        // V prep is indexed by V-head, but prep_head uses wg as the
        // head index; V heads live in SVC[vh*hd..], handled inline:
        let hd = P.hd;
        let off = SVC + vh * hd;
        for (var d = t; d < hd; d += 256u) { vals[d] = ld(off + d); }
        workgroupBarrier();
        if (t == 0u) {
            var ss = 0.0;
            for (var d = 0u; d < hd; d++) { ss += vals[d] * vals[d]; }
            shf = 1.0 / sqrt(ss / f32(hd) + P.eps);
        }
        workgroupBarrier();
        let inv = shf;
        for (var d = t; d < hd; d += 256u) { vals[d] = vals[d] * inv; }
        workgroupBarrier();
        for (var d = t; d < hd; d += 256u) { st(off + d, vals[d]); }
        let slot = SVR + (P.pos % P.cap) * P.kvdim + vh * P.hd;
        for (var d = t; d < P.hd; d += 256u) { st(slot + d, ld(off + d)); }
    }
    }
    gbar(epoch); epoch += 1u;
    // ---- ATTN ----
    if (P.nwg == 32u) {
        // split-position: pair per head, two-pass softmax merge
        let hd = P.hd;
        let npos = P.pos + 1u;
        let head = wg / 2u;
        let half = wg & 1u;
        let kb = (head / P.group) * hd;
        for (var d = t; d < hd; d += 256u) { qv[d] = ld(SQV + head * hd + d); }
        workgroupBarrier();
        let mid = (npos + 1u) / 2u;
        let p0 = half * mid;
        let p1 = select(p0 + mid, npos, half == 1u);
        let cnt = p1 - p0;
        if (t < cnt) {
            let pi = p0 + t;
            var sv = -1e30;
            let masked = P.win >= 0 && pi + u32(P.win) <= P.pos;
            if (!masked) {
                var p = 0.0;
                let koff = SKVR + (pi % P.cap) * P.kvdim + kb;
                for (var d = 0u; d < hd; d++) { p += qv[d] * ld(koff + d); }
                sv = p;
            }
            sc[t] = sv;
        }
        workgroupBarrier();
        if (t == 0u) {
            var mx = -1e30;
            for (var i = 0u; i < cnt; i++) { mx = max(mx, sc[i]); }
            var sum = 0.0;
            for (var i = 0u; i < cnt; i++) {
                if (sc[i] <= -1e29) { sc[i] = 0.0; }
                else { let w = exp(sc[i] - mx); sc[i] = w; sum += w; }
            }
            atomicStore(&S[SATTNP + 8192u + head * 4u + half * 2u], bitcast<u32>(mx));
            atomicStore(&S[SATTNP + 8192u + head * 4u + half * 2u + 1u], bitcast<u32>(sum));
            shf = mx;
        }
        workgroupBarrier();
        {
            let ab = SATTNP + head * 512u + half * 256u;
            for (var d = t; d < hd; d += 256u) {
                var acc = 0.0;
                for (var i = 0u; i < cnt; i++) {
                    let w = sc[i];
                    if (w == 0.0) { continue; }
                    acc += w * ld(SVR + ((p0 + i) % P.cap) * P.kvdim + kb + d);
                }
                atomicStore(&S[ab + d], bitcast<u32>(acc));
            }
        }
        gbar(epoch); epoch += 1u;
        if (half == 0u) {
            let m0 = ld(SATTNP + 8192u + head * 4u);
            let s0 = ld(SATTNP + 8192u + head * 4u + 1u);
            let m1 = ld(SATTNP + 8192u + head * 4u + 2u);
            let s1 = ld(SATTNP + 8192u + head * 4u + 3u);
            let gm = max(m0, m1);
            var e0 = 0.0;
            var e1 = 0.0;
            if (s0 > 0.0) { e0 = exp(m0 - gm); }
            if (s1 > 0.0) { e1 = exp(m1 - gm); }
            let tot = s0 * e0 + s1 * e1;
            for (var d = t; d < hd; d += 256u) {
                let a0 = ld(SATTNP + head * 512u + d);
                let a1 = ld(SATTNP + head * 512u + 256u + d);
                st(SAO + head * hd + d, (a0 * e0 + a1 * e1) / tot);
            }
        }
    } else {
    {
        let hd = P.hd;
        let npos = P.pos + 1u;
        let kb = (wg / P.group) * hd;
        for (var d = t; d < hd; d += 256u) { qv[d] = ld(SQV + wg * hd + d); }
        workgroupBarrier();
        if (t < npos) {
            let pi = t;
            var s = -1e30;
            let masked = P.win >= 0 && pi + u32(P.win) <= P.pos;
            if (!masked) {
                var p = 0.0;
                let koff = SKVR + (pi % P.cap) * P.kvdim + kb;
                for (var d = 0u; d < hd; d++) { p += qv[d] * ld(koff + d); }
                s = p;
            }
            sc[pi] = s;
        }
        workgroupBarrier();
        if (t == 0u) {
            var mx = -1e30;
            for (var pi = 0u; pi < npos; pi++) { mx = max(mx, sc[pi]); }
            var sum = 0.0;
            for (var pi = 0u; pi < npos; pi++) {
                if (sc[pi] <= -1e29) { sc[pi] = 0.0; }
                else { let w = exp(sc[pi] - mx); sc[pi] = w; sum += w; }
            }
            shf = sum;
        }
        workgroupBarrier();
        let sum = shf;
        for (var d = t; d < hd; d += 256u) {
            var acc = 0.0;
            for (var pi = 0u; pi < npos; pi++) {
                let w = sc[pi];
                if (w == 0.0) { continue; }
                acc += w * ld(SVR + (pi % P.cap) * P.kvdim + kb + d);
            }
            st(SAO + wg * hd + d, acc / sum);
        }
    }
    }

    gbar(epoch); epoch += 1u;
    quantize_range(SAO, SXQ2, 4096u);
    gbar(epoch); epoch += 1u;
    // ---- O projection + tap copy ----
    mv_body(P.w1o, SOO, SXQ2, 4096u, blk_lo(3840u), blk_hi(3840u), false);
    gbar(epoch); epoch += 1u;
    for (var i = wg * 256u + t; i < 3840u; i += P.nwg * 256u) { st(STAPO + i, ld(SOO + i)); }
    // ---- POSTNORM1 + residual ----
    partial_sumsq(SOO, hidden);
    gbar(epoch); epoch += 1u;
    {
        let inv = combined_inv(hidden);
        let lo = hidden * wg / P.nwg;
        let hi = hidden * (wg + 1u) / P.nwg;
        for (var i = lo + t; i < hi; i += 256u) { st(SX + i, ld(SX + i) + ld(SOO + i) * inv * ld(SW_PAN + i)); }
    }
    gbar(epoch); epoch += 1u;
    // ---- NORM2: h = rms_norm(x, ffn_norm) ----
    partial_sumsq(SX, hidden);
    gbar(epoch); epoch += 1u;
    {
        let inv = combined_inv(hidden);
        let lo = hidden * wg / P.nwg;
        let hi = hidden * (wg + 1u) / P.nwg;
        for (var i = lo + t; i < hi; i += 256u) { st(SH + i, ld(SX + i) * inv * ld(SW_FN + i)); }
    }
    gbar(epoch); epoch += 1u;
    quantize_range(SH, SXQ1, hidden);
    gbar(epoch); epoch += 1u;
    // ---- FFN gate/up, ACT, down ----
    mv_body(P.w2g, SGATE, SXQ1, hidden, blk_lo(P.inter), blk_hi(P.inter), true);
    mv_body(P.w2u, SUP, SXQ1, hidden, blk_lo(P.inter), blk_hi(P.inter), true);
    gbar(epoch); epoch += 1u;
    act_range();
    gbar(epoch); epoch += 1u;
    mv_body(P.w1d, SOO, SXQA, P.inter, blk_lo(3840u), blk_hi(3840u), false);
    gbar(epoch); epoch += 1u;
    // ---- POSTNORM2 + residual + los ----
    partial_sumsq(SOO, hidden);
    gbar(epoch); epoch += 1u;
    {
        let inv = combined_inv(hidden);
        let lo = hidden * wg / P.nwg;
        let hi = hidden * (wg + 1u) / P.nwg;
        for (var i = lo + t; i < hi; i += 256u) {
            st(SX + i, (ld(SX + i) + ld(SOO + i) * inv * ld(SW_PFN + i)) * P.los);
        }
    }
    if (t == 0u) { atomicAdd(&S[SCTR + 1u], 1u); }
}
"#;

// ---------------- host side ----------------

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn setup() -> Gpu {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("adapter");
    let alim = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("megakernel-layer"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits {
            max_buffer_size: alim.max_buffer_size,
            max_storage_buffer_binding_size: alim.max_storage_buffer_binding_size,
            ..wgpu::Limits::downlevel_defaults()
        },
        ..Default::default()
    }))
    .expect("device");
    device.on_uncaptured_error(std::sync::Arc::new(|e| {
        eprintln!("UNCAPTURED_ERROR: {e}");
    }));
    Gpu { device, queue }
}

fn wait_done(g: &Gpu, deadline: Duration) -> bool {
    let (tx, rx) = channel();
    g.queue.on_submitted_work_done(move || {
        let _ = tx.send(());
    });
    let t0 = Instant::now();
    loop {
        let _ = g.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_millis(100)),
        });
        if rx.try_recv().is_ok() {
            return true;
        }
        if t0.elapsed() > deadline {
            return rx.try_recv().is_ok();
        }
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn sbuf(g: &Gpu, bytes: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

fn readback(g: &Gpu, src: &wgpu::Buffer, off: u64, bytes: u64) -> Option<Vec<u32>> {
    let stage = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(src, off, &stage, 0, bytes);
    g.queue.submit(Some(enc.finish()));
    let slice = stage.slice(..);
    let (tx, rx) = channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    rx.recv().ok()?.ok()?;
    let data = slice.get_mapped_range();
    let mut v = Vec::with_capacity((bytes / 4) as usize);
    for i in 0..(bytes / 4) as usize {
        v.push(u32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]));
    }
    drop(data);
    stage.unmap();
    Some(v)
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}
fn as_f32(words: &[u32]) -> Vec<f32> {
    words.iter().map(|w| f32::from_bits(*w)).collect()
}

// deterministic PRNG inputs (xorshift64)
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        let u = ((x >> 40) as f32) / ((1u64 << 24) as f32);
        u * 3.0 - 1.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn f32_tensor(m: &GemmaModel, name: &str) -> Vec<f32> {
    m.tensor_bytes(name)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn raw_tensor<'m>(m: &'m GemmaModel, name: &str) -> (&'m [u8], usize, usize) {
    let info = m.tensor_info(name);
    (m.tensor_bytes(name), info.dims[0] as usize, info.dims[1] as usize)
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    post_attn: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    los: f32,
}

struct Ref {
    x_test: Vec<f32>,
    h_test: Vec<f32>,
    o_ref: Vec<f32>,
    f_ref: Vec<f32>,
    x2_ref: Vec<f32>,
    kv_k: Vec<f32>, // dump, (pos+1) x 2048 slot-major
    kv_v: Vec<f32>,
    w: LayerWeights,
}

const MODEL: &str = "/home/bazzite/.underkeel/models/gemma-4-12B-it-QAT-Q4_0.gguf";
const EPS: f32 = 1e-6;
const CACHE_ID: u64 = 987_654;

fn build_reference(pos: usize) -> (GemmaModel, Ref) {
    let m = GemmaModel::load(MODEL);
    let w = LayerWeights {
        attn_norm: f32_tensor(&m, "blk.0.attn_norm.weight"),
        post_attn: f32_tensor(&m, "blk.0.post_attention_norm.weight"),
        ffn_norm: f32_tensor(&m, "blk.0.ffn_norm.weight"),
        post_ffw: f32_tensor(&m, "blk.0.post_ffw_norm.weight"),
        q_norm: f32_tensor(&m, "blk.0.attn_q_norm.weight"),
        k_norm: f32_tensor(&m, "blk.0.attn_k_norm.weight"),
        los: f32_tensor(&m, "blk.0.layer_output_scale.weight")[0],
    };
    let (qraw, qinn, qout) = raw_tensor(&m, "blk.0.attn_q.weight");
    let (kraw, kinn, kout) = raw_tensor(&m, "blk.0.attn_k.weight");
    let (vraw, vinn, vout) = raw_tensor(&m, "blk.0.attn_v.weight");
    let (oraw, oinn, oout) = raw_tensor(&m, "blk.0.attn_output.weight");
    let (graw, ginn, gout) = raw_tensor(&m, "blk.0.ffn_gate.weight");
    let (uraw, uinn, uout) = raw_tensor(&m, "blk.0.ffn_up.weight");
    let (draw, dinn, dout) = raw_tensor(&m, "blk.0.ffn_down.weight");
    let freqs = rope_freqs(10000.0, 256);
    let args = |p: usize| AttnArgs {
        cache_id: CACHE_ID,
        layer: 0,
        heads: 16,
        kvh: 8,
        hd: 256,
        pos: p,
        win: 1024,
        eps: EPS,
        swa: true,
    };
    let mut rng = Rng(0x5eed_0001);
    // prefix: fill the GPU KV ring for positions 0..pos with chain calls
    for p in 0..pos {
        let hp = rng.vec(3840);
        let r = matvec_attn(
            &args(p),
            ("blk.0.attn_q.weight", qraw, qinn, qout),
            ("blk.0.attn_k.weight", kraw, kinn, kout),
            Some(("blk.0.attn_v.weight", vraw, vinn, vout)),
            ("blk.0.attn_output.weight", oraw, oinn, oout),
            &hp,
            &w.q_norm,
            &w.k_norm,
            &freqs,
        );
        assert!(r.is_some(), "reference prefix attn chain failed at pos {p}");
    }
    // test position
    let x_test = rng.vec(3840);
    let h_test = rms_norm(&x_test, &w.attn_norm, EPS);
    let o_ref = matvec_attn(
        &args(pos),
        ("blk.0.attn_q.weight", qraw, qinn, qout),
        ("blk.0.attn_k.weight", kraw, kinn, kout),
        Some(("blk.0.attn_v.weight", vraw, vinn, vout)),
        ("blk.0.attn_output.weight", oraw, oinn, oout),
        &h_test,
        &w.q_norm,
        &w.k_norm,
        &freqs,
    )
    .expect("reference attn chain failed at test pos");
    let a_ref = rms_norm(&o_ref, &w.post_attn, EPS);
    let mut x1 = x_test.clone();
    for i in 0..3840 {
        x1[i] += a_ref[i];
    }
    let h2_ref = rms_norm(&x1, &w.ffn_norm, EPS);
    let f_ref = matvec_ffn(
        ("blk.0.ffn_gate.weight", graw, ginn, gout),
        ("blk.0.ffn_up.weight", uraw, uinn, uout),
        ("blk.0.ffn_down.weight", draw, dinn, dout),
        &h2_ref,
    )
    .expect("reference ffn chain failed");
    let f_post = rms_norm(&f_ref, &w.post_ffw, EPS);
    let mut x2_ref = x1.clone();
    for i in 0..3840 {
        x2_ref[i] = (x2_ref[i] + f_post[i]) * w.los;
    }
    let (kv_k, kv_v) = underkeel::gpu::attn_kv_dump(CACHE_ID, 0).expect("attn_kv_dump failed");
    assert_eq!(kv_k.len(), (pos + 1) * 2048, "dump K size");
    (
        m,
        Ref { x_test, h_test, o_ref, f_ref, x2_ref, kv_k, kv_v, w },
    )
}

// ---- persistent kernel runner ----
struct Layer {
    nwg: u32,
    g: Gpu,
    pipe: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    state: wgpu::Buffer,
    params: wgpu::Buffer,
    image: Vec<u32>,
}

fn words_of(bytes: &[u8]) -> u32 {
    (bytes.len() / 4) as u32
}

fn build_layer(m: &GemmaModel, r: &Ref, pos: usize, nwg: u32) -> Layer {
    let g = setup();
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mega-layer"),
        source: wgpu::ShaderSource::Wgsl(LAYER_WGSL.into()),
    });
    let bgl = g.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mega_bgl"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), uniform_entry(3)],
    });
    let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mega_pll"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mega_pipe"),
        layout: Some(&pll),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // weights: W1 = q|k|v|o|down, W2 = gate|up (raw GGUF bytes)
    let names1 = [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_down.weight",
    ];
    let names2 = ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"];
    let mut w1: Vec<u8> = Vec::new();
    let mut off1: Vec<u32> = Vec::new();
    for n in names1 {
        off1.push(words_of(&w1));
        w1.extend_from_slice(m.tensor_bytes(n));
    }
    let mut w2: Vec<u8> = Vec::new();
    let mut off2: Vec<u32> = Vec::new();
    for n in names2 {
        off2.push(words_of(&w2));
        w2.extend_from_slice(m.tensor_bytes(n));
    }
    let w1buf = sbuf(&g, w1.len() as u64, wgpu::BufferUsages::COPY_DST);
    g.queue.write_buffer(&w1buf, 0, &w1);
    let w2buf = sbuf(&g, w2.len() as u64, wgpu::BufferUsages::COPY_DST);
    g.queue.write_buffer(&w2buf, 0, &w2);
    // STATE image
    let mut img = vec![0u32; TOTAL as usize];
    let put = |img: &mut Vec<u32>, base: u32, v: &[f32]| {
        for (i, x) in v.iter().enumerate() {
            img[(base as usize) + i] = x.to_bits();
        }
    };
    put(&mut img, X, &r.x_test);
    put(&mut img, W_AN, &r.w.attn_norm);
    put(&mut img, W_PAN, &r.w.post_attn);
    put(&mut img, W_FN, &r.w.ffn_norm);
    put(&mut img, W_PFN, &r.w.post_ffw);
    put(&mut img, W_QN, &r.w.q_norm);
    put(&mut img, W_KN, &r.w.k_norm);
    put(&mut img, FREQ, &rope_freqs(10000.0, 256));
    // KV prefill: slots 0..pos from the reference dump (slot-major)
    for p in 0..pos {
        let src = p * 2048;
        for i in 0..2048 {
            img[(KVR as usize) + p * 2048 + i] = r.kv_k[src + i].to_bits();
            img[(VR as usize) + p * 2048 + i] = r.kv_v[src + i].to_bits();
        }
    }
    let state = sbuf(&g, TOTAL as u64 * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
    g.queue.write_buffer(&state, 0, &u32_bytes(&img));
    // params
    let params: [u32; 24] = [
        nwg,
        pos as u32,
        1024i32 as u32,
        50_000_000,
        EPS.to_bits(),
        r.w.los.to_bits(),
        256,
        16,
        8,
        2,
        3840,
        15360,
        2048,
        256,
        off1[0],
        off1[1],
        off1[2],
        off1[3],
        off1[4],
        off2[0],
        off2[1],
        0,
        0,
        0,
    ];
    let pb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 96,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    g.queue.write_buffer(&pb, 0, &u32_bytes(&params));
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: w1buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: w2buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: state.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: pb.as_entire_binding() },
        ],
    });
    Layer { nwg, g, pipe, bg, state, params: pb, image: img }
}

impl Layer {
    // reset state to the pristine image, zero control, one dispatch.
    fn run(&self) -> Option<Duration> {
        self.g.queue.write_buffer(&self.state, 0, &u32_bytes(&self.image));
        self.dispatch()
    }
    // dispatch on current state (CTR zeroed first).
    fn dispatch(&self) -> Option<Duration> {
        self.g.queue.write_buffer(&self.state, CTR as u64 * 4, &u32_bytes(&[0, 0, 0]));
        let mut enc = self.g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(self.nwg, 1, 1);
        }
        let t0 = Instant::now();
        self.g.queue.submit(Some(enc.finish()));
        if !wait_done(&self.g, Duration::from_secs(30)) {
            return None;
        }
        Some(t0.elapsed())
    }
    fn read_state(&self) -> Vec<u32> {
        readback(&self.g, &self.state, 0, TOTAL as u64 * 4).unwrap_or_default()
    }
    fn read_ctrl(&self) -> Vec<u32> {
        readback(&self.g, &self.state, CTR as u64 * 4, (4 + 2048) * 4).unwrap_or_default()
    }
}

fn cmp(name: &str, got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len(), "{name} len");
    let mut maxd = 0f32;
    let mut se = 0f64;
    let mut sw = 0f64;
    for (a, b) in got.iter().zip(want.iter()) {
        let d = (a - b).abs();
        if d > maxd {
            maxd = d;
        }
        se += (a - b) as f64 * (a - b) as f64;
        sw += *b as f64 * *b as f64;
    }
    let rms_rel = (se / got.len() as f64).sqrt() / (sw / want.len() as f64).sqrt().max(1e-30);
    println!("CMP {name}: max_abs_diff={maxd:.6} rms_rel_diff={rms_rel:.6}");
    (maxd, rms_rel)
}

fn epochs_for(nwg: u32) -> u32 { if nwg == 32 { 20 } else { 16 } }

fn check_ctrl(ctrl: &[u32], tag: &str, nwg: u32) -> bool {
    let ep = epochs_for(nwg);
    let arrive = ctrl.first().copied().unwrap_or(0);
    let done = ctrl.get(1).copied().unwrap_or(0);
    let spinout = ctrl.get(2).copied().unwrap_or(0);
    let mut min_stamp = u32::MAX;
    for w in 0..nwg as usize {
        let s = ctrl.get(8 + w * 64 + (ep - 1) as usize).copied().unwrap_or(0);
        min_stamp = min_stamp.min(s);
    }
    let arrive_w = ep * nwg;
    println!("CTRL {tag}: arrive={arrive} (want {arrive_w}) wgs_done={done} (want {nwg}) spinout={spinout} min_stamp_last={min_stamp} (want {ep})");
    arrive == arrive_w && done == nwg && spinout == 0 && min_stamp == ep
}

fn region(words: &[u32], base: u32, n: usize) -> Vec<f32> {
    as_f32(&words[base as usize..base as usize + n])
}

fn run_gate(pos: usize, nwg: u32) {
    println!("== building reference (pos={pos}) ==");
    let (m, r) = build_reference(pos);
    println!("== building persistent layer ==");
    let layer = build_layer(&m, &r, pos, nwg);
    let t = layer.run().expect("persistent dispatch HOST_TIMEOUT/device lost");
    println!("persistent dispatch wall: {:.3} ms", t.as_secs_f64() * 1e3);
    let words = layer.read_state();
    let ctrl = layer.read_ctrl();
    let ok_ctrl = check_ctrl(&ctrl, "run1", nwg);
    // taps
    cmp("H (normed input)", &region(&words, TAPH, 3840), &r.h_test);
    let slot_k = region(&words, KVR + pos as u32 * 2048, 2048);
    let slot_v = region(&words, VR + pos as u32 * 2048, 2048);
    cmp("KV slot K (prep tap)", &slot_k, &r.kv_k[pos * 2048..(pos + 1) * 2048]);
    cmp("KV slot V (prep tap)", &slot_v, &r.kv_v[pos * 2048..(pos + 1) * 2048]);
    cmp("O-proj out (tap)", &region(&words, TAPO, 3840), &r.o_ref);
    cmp("FFN down out", &region(&words, OO, 3840), &r.f_ref);
    let (mx, rr) = cmp("FINAL x_out", &region(&words, X, 3840), &r.x2_ref);
    // determinism: second run from the pristine image, bit-compare
    let t2 = layer.run().expect("persistent dispatch 2 HOST_TIMEOUT");
    println!("persistent dispatch 2 wall: {:.3} ms", t2.as_secs_f64() * 1e3);
    let words2 = layer.read_state();
    let x1: Vec<u32> = words[X as usize..(X + 3840) as usize].to_vec();
    let x2: Vec<u32> = words2[X as usize..(X + 3840) as usize].to_vec();
    let bitdiff = x1.iter().zip(x2.iter()).filter(|(a, b)| a != b).count();
    println!("DETERMINISM: final-x bit-differences run1 vs run2: {bitdiff} / 3840");
    println!("GATE: ctrl_ok={ok_ctrl} final_max_abs={mx:.6} final_rms_rel={rr:.6}");
}

fn run_stress(pos: usize, nwg: u32) {
    println!("== building reference (pos={pos}) ==");
    let (m, r) = build_reference(pos);
    let layer = build_layer(&m, &r, pos, nwg);
    // pristine state once; then 48 back-to-back dispatches (x evolves)
    layer.g.queue.write_buffer(&layer.state, 0, &u32_bytes(&layer.image));
    let mut anomalies = 0;
    for i in 0..48 {
        match layer.dispatch() {
            None => {
                println!("stress dispatch {i}: HOST_TIMEOUT/device lost");
                anomalies += 1;
                break;
            }
            Some(d) => {
                let ctrl = layer.read_ctrl();
                let arrive = ctrl.first().copied().unwrap_or(0);
                let done = ctrl.get(1).copied().unwrap_or(0);
                let spinout = ctrl.get(2).copied().unwrap_or(0);
                let ep = epochs_for(nwg);
                let mut min_stamp = u32::MAX;
                for w in 0..nwg as usize {
                    let s = ctrl.get(8 + w * 64 + (ep - 1) as usize).copied().unwrap_or(0);
                    min_stamp = min_stamp.min(s);
                }
                let ok = arrive == ep * nwg && done == nwg && spinout == 0 && min_stamp == ep;
                if !ok {
                    anomalies += 1;
                }
                println!("stress {i}: wall={:.3} ms arrive={arrive} done={done} spinout={spinout} min_stamp={min_stamp} ok={ok}", d.as_secs_f64() * 1e3);
            }
        }
    }
    println!("STRESS: anomalies={anomalies} / 48");
}

fn run_timing(pos: usize, nwg: u32) {
    println!("== building reference (pos={pos}) ==");
    let (m, r) = build_reference(pos);
    let layer = build_layer(&m, &r, pos, nwg);
    // warm + verify once
    let _ = layer.run().expect("warm dispatch failed");
    // persistent timing: 20 dispatches from pristine image
    let mut ts = Vec::new();
    for _ in 0..20 {
        let d = layer.run().expect("timed dispatch failed");
        ts.push(d.as_secs_f64() * 1e3);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_p = ts[ts.len() / 2];
    let mean_p: f64 = ts.iter().sum::<f64>() / ts.len() as f64;
    println!("PERSISTENT layer: median={med_p:.3} ms mean={mean_p:.3} ms min={:.3} max={:.3} (n=20)", ts[0], ts[ts.len() - 1]);
    // reference composition timing: rebuild inputs each time (fresh
    // cache id per call so KV state does not accumulate cost)
    let (qraw, qinn, qout) = raw_tensor(&m, "blk.0.attn_q.weight");
    let (kraw, kinn, kout) = raw_tensor(&m, "blk.0.attn_k.weight");
    let (vraw, vinn, vout) = raw_tensor(&m, "blk.0.attn_v.weight");
    let (oraw, oinn, oout) = raw_tensor(&m, "blk.0.attn_output.weight");
    let (graw, ginn, gout) = raw_tensor(&m, "blk.0.ffn_gate.weight");
    let (uraw, uinn, uout) = raw_tensor(&m, "blk.0.ffn_up.weight");
    let (draw, dinn, dout) = raw_tensor(&m, "blk.0.ffn_down.weight");
    let freqs = rope_freqs(10000.0, 256);
    let mut rs = Vec::new();
    for i in 0..20 {
        let cid = 555_000 + i as u64;
        // prime this cache id's ring at pos-1 equivalent: run prefix
        // positions 0..pos quickly is too slow; instead prime with
        // pos calls of the test h itself (KV content differs from
        // the gate run; timing only needs the same shapes).
        let t0 = Instant::now();
        for p in 0..pos {
            let a = AttnArgs { cache_id: cid, layer: 0, heads: 16, kvh: 8, hd: 256, pos: p, win: 1024, eps: EPS, swa: true };
            let _ = matvec_attn(&a, ("q", qraw, qinn, qout), ("k", kraw, kinn, kout), Some(("v", vraw, vinn, vout)), ("o", oraw, oinn, oout), &r.h_test, &r.w.q_norm, &r.w.k_norm, &freqs);
        }
        let prime = t0.elapsed();
        let t1 = Instant::now();
        let a = AttnArgs { cache_id: cid, layer: 0, heads: 16, kvh: 8, hd: 256, pos, win: 1024, eps: EPS, swa: true };
        let o = matvec_attn(&a, ("q", qraw, qinn, qout), ("k", kraw, kinn, kout), Some(("v", vraw, vinn, vout)), ("o", oraw, oinn, oout), &r.h_test, &r.w.q_norm, &r.w.k_norm, &freqs).expect("timing attn");
        let a2 = rms_norm(&o, &r.w.post_attn, EPS);
        let mut x1 = r.x_test.clone();
        for j in 0..3840 {
            x1[j] += a2[j];
        }
        let h2 = rms_norm(&x1, &r.w.ffn_norm, EPS);
        let f = matvec_ffn(("g", graw, ginn, gout), ("u", uraw, uinn, uout), ("d", draw, dinn, dout), &h2).expect("timing ffn");
        let _ = rms_norm(&f, &r.w.post_ffw, EPS);
        let dt = t1.elapsed().as_secs_f64() * 1e3;
        rs.push(dt);
        println!("ref run {i}: layer={dt:.3} ms (prime {:.1} ms excluded)", prime.as_secs_f64() * 1e3);
    }
    rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_r = rs[rs.len() / 2];
    let mean_r: f64 = rs.iter().sum::<f64>() / rs.len() as f64;
    println!("REFERENCE layer composition: median={med_r:.3} ms mean={mean_r:.3} ms (n=20)");
    // extrapolation (labelled): real token (Round 5 in-situ) ~186 ms;
    // rest = 186 - 48*ref_layer anchors the non-layer remainder.
    let rest = 186.0 - 48.0 * med_r;
    let tok_p = 48.0 * med_p + rest;
    let tok_r = 48.0 * med_r + rest;
    println!("EXTRAPOLATION: rest_of_token={rest:.1} ms (anchored to 186 ms real token minus 48x reference layer)");
    println!("EXTRAPOLATION: implied token with persistent layers = {tok_p:.1} ms -> {:.2} tok/s (vs {:.2} tok/s at reference layer time)", 1000.0 / tok_p, 1000.0 / tok_r);
}

fn main() {
    std::env::set_var("UNDERKEEL_GPU", "1");
    std::env::set_var("UNDERKEEL_GPU_Q4_I8", "1");
    std::env::set_var("UNDERKEEL_GPU_Q6K_I8", "1");
    std::env::set_var("UNDERKEEL_GPU_FUSE_TOKEN", "1");
    std::env::set_var("UNDERKEEL_GPU_FUSE_ATTN", "1");
    std::env::set_var("UNDERKEEL_GPU_Q4_I8_V2", "1");
    std::env::set_var("UNDERKEEL_GPU_Q6K_I8_V2", "1");
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("gate");
    let pos: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(37);
    let nwg: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    assert!(nwg == 16 || nwg == 32, "nwg must be 16 or 32");
    println!("megakernel_layer mode={mode} pos={pos} nwg={nwg}");
    match mode {
        "gate" => run_gate(pos, nwg),
        "stress" => run_stress(pos, nwg),
        "timing" => run_timing(pos, nwg),
        _ => {
            eprintln!("usage: megakernel_layer gate|stress|timing POS [NWG]");
            std::process::exit(2);
        }
    }
}
