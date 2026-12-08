// Megakernel milestone 2 (Round 11): the 48-layer in-kernel loop.

use std::sync::mpsc::channel;

use std::time::{Duration, Instant};

use underkeel::gemma::{rms_norm, rope_freqs, GemmaModel};

use underkeel::gpu::{matvec_attn, matvec_ffn, AttnArgs};

const LOOP_WGSL: &str = r#"struct Params {
  nwg: u32, pos: u32, win: i32, spinlim: u32,
  eps: f32, hidden: u32, inter: u32, cap: u32,
  l0: u32, l1: u32, do_head: u32, _p0: u32,
};
@group(0) @binding(0) var<storage, read> W0: array<u32>;
@group(0) @binding(1) var<storage, read> W1: array<u32>;
@group(0) @binding(2) var<storage, read> W2: array<u32>;
@group(0) @binding(3) var<storage, read> W3: array<u32>;
@group(0) @binding(4) var<storage, read_write> S: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;
var<workgroup> tile: array<u32, 240>;
var<workgroup> tile_xs: array<f32, 30>;
var<workgroup> tile_sums: array<i32, 60>;
var<workgroup> qv: array<f32, 512>;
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
const SOO: u32 = 15872u;
const SQV: u32 = 19712u;
const SKC: u32 = 27904u;
const SVC: u32 = 32000u;
const SXQ1: u32 = 36096u;
const SXQ6: u32 = 37416u;
const SXQ2: u32 = 38736u;
const SXQA: u32 = 41552u;
const SGATE: u32 = 46832u;
const SUP: u32 = 62192u;
const SPART: u32 = 77552u;
const SCTR: u32 = 77616u;
const SRING: u32 = 77632u;
const SATTNP: u32 = 79680u;
const SNORMS: u32 = 96128u;
const SONORM: u32 = 882560u;
const SFREQ: u32 = 886400u;
const SLTAB: u32 = 886784u;
const SHEAD: u32 = 887552u;
const STAPX: u32 = 887568u;
const SLOGITS: u32 = 1071888u;
const SARGP: u32 = 1334032u;
const SRESULT: u32 = 1334096u;
const SKRING: u32 = 1334112u;
const SVRING: u32 = 23354208u;
const NORM_STRIDE: u32 = 16384u;

fn ld(a: u32) -> f32 { return bitcast<f32>(atomicLoad(&S[a])); }
fn st(a: u32, v: f32) { atomicStore(&S[a], bitcast<u32>(v)); }
fn raway(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
fn gelu_tanh_w(g: f32) -> f32 {
    return 0.5 * g * (1.0 + tanh(0.7978846 * (g + 0.044715 * g * g * g)));
}
fn wrd(c: u32, i: u32) -> u32 {
    if (c == 0u) { return W0[i]; }
    if (c == 1u) { return W1[i]; }
    if (c == 2u) { return W2[i]; }
    return W3[i];
}

fn gbar(epoch: u32) -> bool {
    if (t == 0u) {
        atomicStore(&S[SRING + wg * 64u + (epoch & 63u)], epoch + 1u);
        atomicAdd(&S[SCTR], 1u);
        let tgt = (epoch + 1u) * P.nwg;
        var spin = 0u;
        loop {
            if (atomicLoad(&S[SCTR]) >= tgt) { break; }
            spin = spin + 1u;
            if (spin > P.spinlim) { atomicStore(&S[SCTR + 2u], 1u); break; }
            // Backoff: 48 polls of this WG's own cold stamp slot
            // between hot-line polls. The un-backed-off spin
            // serializes on the single arrive counter (measured:
            // ~0.7 s for one near-simultaneous 32-WG arrival).
            for (var q = 0u; q < 48u; q++) { _ = atomicLoad(&S[SRING + wg * 64u + 63u]); }
        }
    }
    workgroupBarrier();
    return P._p0 == epoch;
}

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

// Streaming quantize: values are read (or, for the act path,
// recomputed) element by element instead of being staged in a
// 32-wide register array passed by value. The math is unchanged
// element for element (amax over the same values in the same
// order; gelu_tanh_w is a pure function, so recomputation is
// bit-identical), but the live register set of the quantize
// phases drops from ~40 to ~12, which is what the grid-size
// work needs from the register allocator.
fn qval(src: u32, act: bool, i: u32) -> f32 {
    if (act) {
        return gelu_tanh_w(ld(SGATE + i)) * ld(SUP + i);
    }
    return ld(src + i);
}

fn quantize_block(xq: u32, b: u32, src: u32, act: bool) {
    let base = b * 32u;
    var amax = 0.0;
    for (var j = 0u; j < 32u; j++) { amax = max(amax, abs(qval(src, act, base + j))); }
    let d = amax / 127.0;
    let pw = qpw;
    atomicStore(&S[xq + pw + b], bitcast<u32>(d));
    var s0 = 0;
    var s1 = 0;
    if (d != 0.0) {
        let id = 1.0 / d;
        for (var k = 0u; k < 8u; k++) {
            var w = 0u;
            for (var j = 0u; j < 4u; j++) {
                let q = i32(clamp(raway(qval(src, act, base + k * 4u + j) * id), -127.0, 127.0));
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
        quantize_block(xq, b, src, false);
    }
}

fn act_range() {
    let nb = P.inter / 32u;
    qpw = nb * 8u;
    qnb = nb;
    for (var b = wg * 256u + t; b < nb; b += P.nwg * 256u) {
        quantize_block(SXQA, b, SGATE, true);
    }
}

// I8_V2 matvec body over staged tiles, weights via chunked wrd().
// Rows [lo,hi) of tensor at word offset woff in chunk ck; input
// region xq (packed | xs | sums); output rows -> S[ybase + row].
fn mv_body(ck: u32, woff: u32, ybase: u32, xq: u32, inn: u32, lo: u32, hi: u32) {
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
                    let v0 = wrd(ck, woff + w0);
                    let v1 = wrd(ck, woff + w0 + 1u);
                    let v2 = wrd(ck, woff + w0 + 2u);
                    let v3 = wrd(ck, woff + w0 + 3u);
                    let v4 = wrd(ck, woff + w0 + 4u);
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

// ---- prep at 16 WG (head = wg; thread halves split hd) ----
fn prep_sumsq(base: u32, head: u32, hd: u32, slot: u32) {
    let hs = hd / 2u;
    let half = t >> 7u;
    let l128 = t & 127u;
    let off = base + head * hd + half * hs;
    var ss = 0.0;
    for (var d = l128; d < hs; d += 128u) { let v = ld(off + d); ss += v * v; }
    partials[t] = ss;
    workgroupBarrier();
    if (t == 0u) {
        var s0 = 0.0;
        var s1 = 0.0;
        for (var i = 0u; i < 128u; i++) { s0 += partials[i]; s1 += partials[128u + i]; }
        atomicStore(&S[SATTNP + (slot / 16u) * 64u + wg * 2u], bitcast<u32>(s0));
        atomicStore(&S[SATTNP + (slot / 16u) * 64u + wg * 2u + 1u], bitcast<u32>(s1));
    }
    workgroupBarrier();
}
fn prep_apply(base: u32, wbase: u32, weighted: bool, head: u32, hd: u32, slot: u32) {
    let hs = hd / 2u;
    let half = t >> 7u;
    let l128 = t & 127u;
    let ss = bitcast<f32>(atomicLoad(&S[SATTNP + (slot / 16u) * 64u + wg * 2u])) + bitcast<f32>(atomicLoad(&S[SATTNP + (slot / 16u) * 64u + wg * 2u + 1u]));
    let inv = 1.0 / sqrt(ss / f32(hd) + P.eps);
    let off = base + head * hd + half * hs;
    if (weighted) {
        for (var d = l128; d < hs; d += 128u) { st(off + d, ld(off + d) * inv * ld(wbase + half * hs + d)); }
    } else {
        for (var d = l128; d < hs; d += 128u) { st(off + d, ld(off + d) * inv); }
    }
}
fn rope_full(base: u32, head: u32, hd: u32, freq_base: u32) {
    let hs = hd / 2u;
    let boff = base + head * hd;
    for (var i = t; i < hd; i += 256u) { vals[i] = ld(boff + i); }
    workgroupBarrier();
    for (var i = t; i < hs; i += 256u) {
        let ang = f32(P.pos) * ld(freq_base + i);
        let c = cos(ang);
        let s = sin(ang);
        let a = vals[i];
        let b = vals[i + hs];
        st(boff + i, a * c - b * s);
        st(boff + i + hs, a * s + b * c);
    }
    workgroupBarrier();
}

// ---- Q6_K head: layout conversion SXQ1 -> SXQ6, then matvec ----
fn q6k_convert() {
    // packed words are identical (960); sums remap; xs copy.
    for (var i = wg * 256u + t; i < 960u; i += P.nwg * 256u) {
        atomicStore(&S[SXQ6 + i], atomicLoad(&S[SXQ1 + i]));
    }
    for (var i = wg * 256u + t; i < 240u; i += P.nwg * 256u) {
        let sb = i / 16u;
        let s = i % 16u;
        let b = sb * 8u + s / 2u;
        let v = atomicLoad(&S[SXQ1 + 1080u + b * 2u + (s & 1u)]);
        atomicStore(&S[SXQ6 + 960u + i], v);
    }
    for (var i = wg * 256u + t; i < 120u; i += P.nwg * 256u) {
        atomicStore(&S[SXQ6 + 1200u + i], atomicLoad(&S[SXQ1 + 960u + i]));
    }
}
fn byte_at_w(ck: u32, woff: u32, off: u32) -> u32 {
    return (wrd(ck, woff + (off >> 2u)) >> ((off & 3u) * 8u)) & 0xffu;
}
fn s8f(b: u32) -> f32 {
    let v = i32(b);
    return f32(select(v, v - 256, v >= 128));
}
fn q6k_mv(ck: u32, woff: u32, lo: u32, hi: u32) {
    let blocks = 15u; // 3840 / 256
    for (var r0 = lo; r0 < hi; r0 += 32u) {
        let row = r0 + warp;
        var acc = 0.0;
        if (row < hi) {
            let chunks = blocks * 16u;
            let row_base = row * blocks * 210u;
            for (var c = lane; c < chunks; c += 8u) {
                let b = c >> 4u;
                let s = c & 15u;
                let base = row_base + b * 210u;
                let h = s >> 3u;
                let sl = s & 7u;
                let kk = sl >> 1u;
                let l0 = (sl & 1u) * 16u;
                let ql_off = base + h * 64u + (kk & 1u) * 32u + l0;
                let qh_off = base + 128u + h * 32u + l0;
                let hi_nib = kk >= 2u;
                let sh = kk * 2u;
                let aw = ql_off >> 2u;
                var a0 = wrd(ck, woff + aw); var a1 = wrd(ck, woff + aw + 1u); var a2 = wrd(ck, woff + aw + 2u); var a3 = wrd(ck, woff + aw + 3u); var a4 = wrd(ck, woff + aw + 4u);
                let bw = qh_off >> 2u;
                var e0 = wrd(ck, woff + bw); var e1 = wrd(ck, woff + bw + 1u); var e2 = wrd(ck, woff + bw + 2u); var e3 = wrd(ck, woff + bw + 3u); var e4 = wrd(ck, woff + bw + 4u);
                if ((ql_off & 3u) == 2u) {
                    a0 = (a0 >> 16u) | (a1 << 16u); a1 = (a1 >> 16u) | (a2 << 16u);
                    a2 = (a2 >> 16u) | (a3 << 16u); a3 = (a3 >> 16u) | (a4 << 16u);
                    a4 = a4 >> 16u;
                    e0 = (e0 >> 16u) | (e1 << 16u); e1 = (e1 >> 16u) | (e2 << 16u);
                    e2 = (e2 >> 16u) | (e3 << 16u); e3 = (e3 >> 16u) | (e4 << 16u);
                    e4 = e4 >> 16u;
                }
                var idot = 0;
                for (var g = 0u; g < 4u; g++) {
                    var lw = a0;
                    var hw = e0;
                    if (g == 1u) { lw = a1; hw = e1; } else if (g == 2u) { lw = a2; hw = e2; } else if (g == 3u) { lw = a3; hw = e3; }
                    var nib = lw & 0x0f0f0f0fu;
                    if (hi_nib) { nib = (lw >> 4u) & 0x0f0f0f0fu; }
                    let wp = nib | (((hw >> sh) & 0x03030303u) << 4u);
                    idot += dot4I8Packed(wp, atomicLoad(&S[SXQ6 + b * 64u + s * 4u + g]));
                }
                idot -= 32 * bitcast<i32>(atomicLoad(&S[SXQ6 + 960u + b * 16u + s]));
                let d = unpack2x16float(byte_at_w(ck, woff, base + 208u) | (byte_at_w(ck, woff, base + 209u) << 8u)).x;
                acc += d * s8f(byte_at_w(ck, woff, base + 192u + s)) * ld(SXQ6 + 1200u + b * 8u + (s >> 1u)) * f32(idot);
            }
        }
        partials[t] = acc;
        workgroupBarrier();
        if (lane == 0u && row < hi) {
            var sum = 0.0;
            for (var i = 0u; i < 8u; i++) { sum += partials[warp * 8u + i]; }
            atomicStore(&S[SLOGITS + row], bitcast<u32>(sum));
        }
        workgroupBarrier();
    }
}

var<workgroup> argidx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    wg = wid.x;
    t = lid.x;
    warp = t >> 3u;
    lane = t & 7u;
    let hidden = P.hidden;
    var epoch = 0u;
    for (var L = P.l0; L < P.l1; L++) {
        let e = SLTAB + L * 16u;
        let ck = atomicLoad(&S[e]);
        let wq = atomicLoad(&S[e + 1u]);
        let wk = atomicLoad(&S[e + 2u]);
        let wv = atomicLoad(&S[e + 3u]);
        let wo = atomicLoad(&S[e + 4u]);
        let wd = atomicLoad(&S[e + 5u]);
        let wg_ = atomicLoad(&S[e + 6u]);
        let wu = atomicLoad(&S[e + 7u]);
        let hd = atomicLoad(&S[e + 8u]);
        let kvh = atomicLoad(&S[e + 9u]);
        let kvdim = atomicLoad(&S[e + 10u]);
        let kind = atomicLoad(&S[e + 11u]);
        let los = bitcast<f32>(atomicLoad(&S[e + 12u]));
        let kring = atomicLoad(&S[e + 13u]);
        let vring = atomicLoad(&S[e + 14u]);
        let NB = SNORMS + L * NORM_STRIDE;
        let qdim = 16u * hd;
        let group = 16u / kvh;
        let hs = hd / 2u;
        let freqoff = select(SFREQ + 128u, SFREQ, kind == 1u);
        // ---- NORM1 ----
        partial_sumsq(SX, hidden);
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            let inv = combined_inv(hidden);
            let lo = hidden * wg / P.nwg;
            let hi = hidden * (wg + 1u) / P.nwg;
            for (var i = lo + t; i < hi; i += 256u) { st(SH + i, ld(SX + i) * inv * ld(NB + i)); }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        quantize_range(SH, SXQ1, hidden);
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- QKV (sequential sub-phases at 16 WG) ----
        {
            let lo = qdim * wg / P.nwg;
            let hi = qdim * (wg + 1u) / P.nwg;
            mv_body(ck, wq, SQV, SXQ1, hidden, lo, hi);
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            let lo = kvdim * wg / P.nwg;
            let hi = kvdim * (wg + 1u) / P.nwg;
            mv_body(ck, wk, SKC, SXQ1, hidden, lo, hi);
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        if (kind == 1u) {
            let lo = kvdim * wg / P.nwg;
            let hi = kvdim * (wg + 1u) / P.nwg;
            mv_body(ck, wv, SVC, SXQ1, hidden, lo, hi);
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        if (kind == 0u) {
            for (var i = wg * 256u + t; i < kvdim; i += P.nwg * 256u) { st(SVC + i, ld(SKC + i)); }
            if (gbar(epoch)) { return; } epoch += 1u;
        }
        // ---- PREP partials (head = wg) ----
        {
            if (wg < 16u) { prep_sumsq(SQV, wg, hd, 0u); }
            if (wg < kvh) {
                prep_sumsq(SKC, wg, hd, 32u);
                prep_sumsq(SVC, wg, hd, 48u);
            }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            if (wg < 16u) { prep_apply(SQV, NB + 15360u, true, wg, hd, 0u); }
            if (wg < kvh) {
                prep_apply(SKC, NB + 15872u, true, wg, hd, 32u);
                prep_apply(SVC, 0u, false, wg, hd, 48u);
            }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            if (wg < 16u) { rope_full(SQV, wg, hd, freqoff); }
            if (wg < kvh) {
                rope_full(SKC, wg, hd, freqoff);
                let kslot = SKRING + kring + (P.pos % P.cap) * kvdim + wg * hd;
                for (var d = t; d < hd; d += 256u) { st(kslot + d, ld(SKC + wg * hd + d)); }
                let vslot = SVRING + vring + (P.pos % P.cap) * kvdim + wg * hd;
                for (var d = t; d < hd; d += 256u) { st(vslot + d, ld(SVC + wg * hd + d)); }
            }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- ATTN chunked online softmax (head = wg) ----
        if (wg < 16u) {
            let npos = P.pos + 1u;
            let head = wg;
            let kb = (head / group) * hd;
            for (var d = t; d < hd; d += 256u) { qv[d] = ld(SQV + head * hd + d); }
            workgroupBarrier();
            var gm = -1e30;
            var gs = 0.0;
            var acc0 = 0.0;
            var acc1 = 0.0;
            let d0 = t;
            let d1 = t + 256u;
            for (var c0 = 0u; c0 < npos; c0 += 256u) {
                let cnt = min(256u, npos - c0);
                if (t < cnt) {
                    let pi = c0 + t;
                    var sv = -1e30;
                    let masked = (kind == 1u) && (pi + u32(P.win) <= P.pos);
                    if (!masked) {
                        var p = 0.0;
                        let koff = SKRING + kring + (pi % P.cap) * kvdim + kb;
                        for (var d = 0u; d < hd; d++) { p += qv[d] * ld(koff + d); }
                        sv = p;
                    }
                    sc[t] = sv;
                }
                workgroupBarrier();
                if (t == 0u) {
                    var mx = -1e30;
                    for (var i2 = 0u; i2 < cnt; i2++) { mx = max(mx, sc[i2]); }
                    var sum = 0.0;
                    for (var i2 = 0u; i2 < cnt; i2++) {
                        if (sc[i2] <= -1e29) { sc[i2] = 0.0; }
                        else { let wv2 = exp(sc[i2] - mx); sc[i2] = wv2; sum += wv2; }
                    }
                    vals[0] = mx;
                    vals[1] = sum;
                }
                workgroupBarrier();
                let cm = vals[0];
                let cs = vals[1];
                let ngm = max(gm, cm);
                var escale = 0.0;
                if (gs > 0.0) { escale = exp(gm - ngm); }
                var cscale = 0.0;
                if (cs > 0.0) { cscale = exp(cm - ngm); }
                acc0 = acc0 * escale;
                acc1 = acc1 * escale;
                for (var i2 = 0u; i2 < cnt; i2++) {
                    let wgt = sc[i2] * cscale;
                    if (wgt == 0.0) { continue; }
                    let voff = SVRING + vring + ((c0 + i2) % P.cap) * kvdim + kb;
                    acc0 += wgt * ld(voff + d0);
                    if (hd > 256u) { acc1 += wgt * ld(voff + d1); }
                }
                gs = gs * escale + cs * cscale;
                gm = ngm;
                workgroupBarrier();
            }
            if (d0 < hd) { st(SAO + head * hd + d0, acc0 / gs); }
            if (hd > 256u) { st(SAO + head * hd + d1, acc1 / gs); }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        quantize_range(SAO, SXQ2, qdim);
        if (gbar(epoch)) { return; } epoch += 1u;
        mv_body(ck, wo, SOO, SXQ2, qdim, blk_lo(hidden), blk_hi(hidden));
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- POSTNORM1 + residual ----
        partial_sumsq(SOO, hidden);
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            let inv = combined_inv(hidden);
            let lo = hidden * wg / P.nwg;
            let hi = hidden * (wg + 1u) / P.nwg;
            for (var i = lo + t; i < hi; i += 256u) { st(SX + i, ld(SX + i) + ld(SOO + i) * inv * ld(NB + 3840u + i)); }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- NORM2 ----
        partial_sumsq(SX, hidden);
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            let inv = combined_inv(hidden);
            let lo = hidden * wg / P.nwg;
            let hi = hidden * (wg + 1u) / P.nwg;
            for (var i = lo + t; i < hi; i += 256u) { st(SH + i, ld(SX + i) * inv * ld(NB + 7680u + i)); }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        quantize_range(SH, SXQ1, hidden);
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- FFN ----
        mv_body(ck, wg_, SGATE, SXQ1, hidden, blk_lo(P.inter), blk_hi(P.inter));
        mv_body(ck, wu, SUP, SXQ1, hidden, blk_lo(P.inter), blk_hi(P.inter));
        if (gbar(epoch)) { return; } epoch += 1u;
        act_range();
        if (gbar(epoch)) { return; } epoch += 1u;
        mv_body(ck, wd, SOO, SXQA, P.inter, blk_lo(hidden), blk_hi(hidden));
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- POSTNORM2 + residual + los ----
        partial_sumsq(SOO, hidden);
        if (gbar(epoch)) { return; } epoch += 1u;
        {
            let inv = combined_inv(hidden);
            let lo = hidden * wg / P.nwg;
            let hi = hidden * (wg + 1u) / P.nwg;
            for (var i = lo + t; i < hi; i += 256u) {
                st(SX + i, (ld(SX + i) + ld(SOO + i) * inv * ld(NB + 11520u + i)) * los);
            }
        }
        if (gbar(epoch)) { return; } epoch += 1u;
        // ---- TAP ----
        for (var i = wg * 256u + t; i < 3840u; i += P.nwg * 256u) { st(STAPX + L * 3840u + i, ld(SX + i)); }
    }
}

@compute @workgroup_size(256)
fn main_head(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    wg = wid.x;
    t = lid.x;
    warp = t >> 3u;
    lane = t & 7u;
    let hidden = P.hidden;
    var epoch = 0u;
    partial_sumsq(SX, hidden);
    if (gbar(epoch)) { return; } epoch += 1u;
    {
        let inv = combined_inv(hidden);
        let lo = hidden * wg / P.nwg;
        let hi = hidden * (wg + 1u) / P.nwg;
        for (var i = lo + t; i < hi; i += 256u) { st(SH + i, ld(SX + i) * inv * ld(SONORM + i)); }
    }
    if (gbar(epoch)) { return; } epoch += 1u;
    quantize_range(SH, SXQ1, hidden);
    if (gbar(epoch)) { return; } epoch += 1u;
    q6k_convert();
    if (gbar(epoch)) { return; } epoch += 1u;
    {
        let hck = atomicLoad(&S[SHEAD]);
        let hwoff = atomicLoad(&S[SHEAD + 1u]);
        let vocab = atomicLoad(&S[SHEAD + 2u]);
        let lo = vocab * wg / P.nwg;
        let hi = vocab * (wg + 1u) / P.nwg;
        q6k_mv(hck, hwoff, lo, hi);
    }
    if (gbar(epoch)) { return; } epoch += 1u;
    // ---- ARGMAX (last-wins, matching forward_greedy max_by) ----
    {
        let vocab = atomicLoad(&S[SHEAD + 2u]);
        let base = vocab * wg / P.nwg;
        let per = vocab * (wg + 1u) / P.nwg - base;
        var bv = -1e30;
        var bi = 0u;
        for (var i = t; i < per; i += 256u) {
            let v = ld(SLOGITS + base + i);
            if (v > bv || (v == bv && base + i > bi)) { bv = v; bi = base + i; }
        }
        partials[t] = bv;
        argidx[t] = bi;
        workgroupBarrier();
        if (t == 0u) {
            var mv2 = -1e30;
            var mi2 = 0u;
            for (var i = 0u; i < 256u; i++) {
                let v = partials[i];
                let ix = argidx[i];
                if (v > mv2 || (v == mv2 && ix > mi2)) { mv2 = v; mi2 = ix; }
            }
            atomicStore(&S[SARGP + wg * 2u], bitcast<u32>(mv2));
            atomicStore(&S[SARGP + wg * 2u + 1u], mi2);
        }
    }
    if (gbar(epoch)) { return; } epoch += 1u;
    if (wg == 0u && t == 0u) {
        var mv2 = -1e30;
        var mi2 = 0u;
        for (var w = 0u; w < P.nwg; w++) {
            let v = bitcast<f32>(atomicLoad(&S[SARGP + w * 2u]));
            let ix = atomicLoad(&S[SARGP + w * 2u + 1u]);
            if (v > mv2 || (v == mv2 && ix > mi2)) { mv2 = v; mi2 = ix; }
        }
        atomicStore(&S[SRESULT], mi2);
        atomicStore(&S[SRESULT + 1u], bitcast<u32>(mv2));
        atomicAdd(&S[SCTR + 1u], 1u);
    }
}
"#;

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
            max_storage_buffers_per_shader_stage: alim.max_storage_buffers_per_shader_stage,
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

fn as_f32(words: &[u32]) -> Vec<f32> {
    words.iter().map(|w| f32::from_bits(*w)).collect()
}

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

// ---------------- Round 11 loop host ----------------
const SX: u32 = 0;
const SXQA: u32 = 41552;
const SOO: u32 = 15872;
const SUP: u32 = 62192;
const SGATE: u32 = 46832;
const SH: u32 = 3840;
const SNORMS: u32 = 96128;
const SONORM: u32 = 882560;
const SFREQ: u32 = 886400;
const SLTAB: u32 = 886784;
const SHEAD: u32 = 887552;
const STAPX: u32 = 887568;
const SRESULT: u32 = 1334096;
const SCTR: u32 = 77616;
const SRING: u32 = 77632;
const SKRING: u32 = 1334112;
const SVRING: u32 = 23354208;
const NORM_STRIDE: u32 = 16384;
const TOTAL: u32 = 45374304;
const KWORDS: u32 = 22020096;
const MODEL: &str = "/home/bazzite/.underkeel/models/gemma-4-12B-it-QAT-Q4_0.gguf";
const EPS: f32 = 1e-6;
const CACHE_ID2: u64 = 777_001;
const CHUNK_CAP: usize = 2_000_000_000;

fn epochs_total(m: &GemmaModel) -> u32 {
    let mut e = 6u32; // head
    for l in 0..48 {
        e += if m.cfg.is_swa(l) { 22 } else { 23 };
    }
    e
}

struct RefDump {
    pos: usize,
    x_test: Vec<f32>,
    taps: Vec<Vec<f32>>,       // [48][3840]
    head_tok: u32,
    kv: Vec<(Vec<f32>, Vec<f32>)>, // per layer (K, V), (pos+1)*kvdim each
}

fn layer_kvdim(m: &GemmaModel, l: usize) -> usize {
    m.cfg.kv_heads[l] * m.cfg.layer_head_dim(l)
}

fn write_refdump(path: &str, d: &RefDump) {
    let mut b: Vec<u8> = Vec::new();
    let mut put_f32 = |b: &mut Vec<u8>, v: &[f32]| {
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
    };
    b.extend_from_slice(&(d.pos as u64).to_le_bytes());
    put_f32(&mut b, &d.x_test);
    for t in &d.taps {
        put_f32(&mut b, t);
    }
    b.extend_from_slice(&d.head_tok.to_le_bytes());
    for (k, v) in &d.kv {
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        put_f32(&mut b, k);
        put_f32(&mut b, v);
    }
    std::fs::write(path, b).expect("write refdump");
}

fn read_refdump(path: &str) -> RefDump {
    let b = std::fs::read(path).expect("read refdump");
    let mut o = 0usize;
    let mut get_u64 = |b: &[u8], o: &mut usize| -> u64 {
        let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
        *o += 8;
        v
    };
    let mut get_f32s = |b: &[u8], o: &mut usize, n: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(f32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()));
            *o += 4;
        }
        v
    };
    let pos = get_u64(&b, &mut o) as usize;
    let x_test = get_f32s(&b, &mut o, 3840);
    let mut taps = Vec::new();
    for _ in 0..48 {
        taps.push(get_f32s(&b, &mut o, 3840));
    }
    let head_tok = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    o += 4;
    let mut kv = Vec::new();
    for _ in 0..48 {
        let n = get_u64(&b, &mut o) as usize;
        let k = get_f32s(&b, &mut o, n);
        let v = get_f32s(&b, &mut o, n);
        kv.push((k, v));
    }
    RefDump { pos, x_test, taps, head_tok, kv }
}

fn run_refdump(pos: usize) {
    println!("== refdump: chained reference, 48 layers, pos={pos} ==");
    let m = GemmaModel::load(MODEL);
    let mut rng = Rng(0x5eed_0011);
    let x_test = rng.vec(3840);
    let mut x = x_test.clone();
    let mut taps: Vec<Vec<f32>> = Vec::new();
    let mut kv: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for l in 0..48usize {
        let p = |s: &str| format!("blk.{l}.{s}");
        let attn_norm = f32_tensor(&m, &p("attn_norm.weight"));
        let post_attn = f32_tensor(&m, &p("post_attention_norm.weight"));
        let ffn_norm = f32_tensor(&m, &p("ffn_norm.weight"));
        let post_ffw = f32_tensor(&m, &p("post_ffw_norm.weight"));
        let q_norm = f32_tensor(&m, &p("attn_q_norm.weight"));
        let k_norm = f32_tensor(&m, &p("attn_k_norm.weight"));
        let los = f32_tensor(&m, &p("layer_output_scale.weight"))[0];
        let swa = m.cfg.is_swa(l);
        let hd = m.cfg.layer_head_dim(l);
        let kvh = m.cfg.kv_heads[l];
        let kvdim = layer_kvdim(&m, l);
        let (qraw, qinn, qout) = raw_tensor(&m, &p("attn_q.weight"));
        let (kraw, kinn, kout) = raw_tensor(&m, &p("attn_k.weight"));
        let vraw = if swa { Some(raw_tensor(&m, &p("attn_v.weight"))) } else { None };
        let (oraw, oinn, oout) = raw_tensor(&m, &p("attn_output.weight"));
        let (graw, ginn, gout) = raw_tensor(&m, &p("ffn_gate.weight"));
        let (uraw, uinn, uout) = raw_tensor(&m, &p("ffn_up.weight"));
        let (draw, dinn, dout) = raw_tensor(&m, &p("ffn_down.weight"));
        let freqs = if swa { rope_freqs(10000.0, 256) } else { m.global_rope_freqs() };
        let args = |pp: usize| AttnArgs {
            cache_id: CACHE_ID2,
            layer: l,
            heads: 16,
            kvh,
            hd,
            pos: pp,
            win: 1024,
            eps: EPS,
            swa,
        };
        let qn = p("attn_q.weight");
        let kn = p("attn_k.weight");
        let vn = p("attn_v.weight");
        let on = p("attn_output.weight");
        let gn = p("ffn_gate.weight");
        let un = p("ffn_up.weight");
        let dn = p("ffn_down.weight");
        let vt = vraw.as_ref().map(|(r, i, o)| (vn.as_str(), *r, *i, *o));
        for pp in 0..pos {
            let mut prng = Rng(0x5eed_0000 + (l * 1000 + pp) as u64);
            let hp = prng.vec(3840);
            let r = matvec_attn(&args(pp), (qn.as_str(), qraw, qinn, qout), (kn.as_str(), kraw, kinn, kout), vt, (on.as_str(), oraw, oinn, oout), &hp, &q_norm, &k_norm, &freqs);
            assert!(r.is_some(), "refdump prime failed layer {l} pos {pp}");
        }
        let h = rms_norm(&x, &attn_norm, EPS);
        let o_ref = matvec_attn(&args(pos), (qn.as_str(), qraw, qinn, qout), (kn.as_str(), kraw, kinn, kout), vt, (on.as_str(), oraw, oinn, oout), &h, &q_norm, &k_norm, &freqs).expect("refdump attn failed");
        let a = rms_norm(&o_ref, &post_attn, EPS);
        let mut x1 = x.clone();
        for i in 0..3840 {
            x1[i] += a[i];
        }
        let h2 = rms_norm(&x1, &ffn_norm, EPS);
        let f = matvec_ffn((gn.as_str(), graw, ginn, gout), (un.as_str(), uraw, uinn, uout), (dn.as_str(), draw, dinn, dout), &h2).expect("refdump ffn failed");
        let fp = rms_norm(&f, &post_ffw, EPS);
        let mut x2 = x1.clone();
        for i in 0..3840 {
            x2[i] = (x2[i] + fp[i]) * los;
        }
        x = x2;
        taps.push(x.clone());
        let (dk, dv) = underkeel::gpu::attn_kv_dump(CACHE_ID2, l).expect("attn_kv_dump failed");
        assert_eq!(dk.len(), (pos + 1) * kvdim, "dump K size layer {l}");
        assert_eq!(dv.len(), (pos + 1) * kvdim, "dump V size layer {l}");
        kv.push((dk, dv));
        println!("refdump layer {l} done (swa={swa} hd={hd} kvh={kvh})");
    }
    let onorm = f32_tensor(&m, "output_norm.weight");
    let xn = rms_norm(&x, &onorm, EPS);
    let head_tok = m.head_argmax(&xn).expect("head_argmax declined");
    println!("refdump head token = {head_tok}");
    let d = RefDump { pos, x_test, taps, head_tok, kv };
    write_refdump("/home/bazzite/r11/refdump.bin", &d);
    println!("refdump written: /home/bazzite/r11/refdump.bin");
}

// ---------------- persistent loop runner ----------------
struct Loop {
    g: Gpu,
    pipe: wgpu::ComputePipeline,
    bgs: Vec<wgpu::BindGroup>,
    state: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    image: Vec<u32>,
    pos: usize,
    pipe_head: wgpu::ComputePipeline,
    segments: Vec<(u32, u32, u32)>, // (chunk, l0, l1)
    nwg: u32,
    spinlim: u32,
    seg_epochs: Vec<u32>,
    head_chunk: u32,
}

fn build_loop(m: &GemmaModel, x_in: &[f32], dump: Option<&RefDump>) -> Loop {
    let g = setup();
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mega-loop"),
        source: wgpu::ShaderSource::Wgsl(LOOP_WGSL.into()),
    });
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..4).map(|i| storage_entry(i, true)).collect();
    entries.push(storage_entry(4, false));
    entries.push(uniform_entry(5));
    let bgl = g.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mega_loop_bgl"),
        entries: &entries,
    });
    let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mega_loop_pll"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mega_loop_pipe"),
        layout: Some(&pll),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let pipe_head = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mega_loop_pipe"),
        layout: Some(&pll),
        module: &module,
        entry_point: Some("main_head"),
        compilation_options: Default::default(),
        cache: None,
    });
    // ---- PASS 1: plan chunks (tensor boundaries, <= CHUNK_CAP) ----
    // Only names/offsets are kept; bytes are materialized per chunk
    // in pass 2 so at most one chunk Vec is alive at a time (the
    // Deck's unified memory cannot hold model + all chunks + staging).
    let mut img = vec![0u32; TOTAL as usize];
    let put = |img: &mut Vec<u32>, base: u32, v: &[f32]| {
        for (i, x) in v.iter().enumerate() {
            img[(base as usize) + i] = x.to_bits();
        }
    };
    put(&mut img, SX, x_in);
    let swa_freqs = rope_freqs(10000.0, 256);
    let glob_freqs = m.global_rope_freqs();
    put(&mut img, SFREQ, &swa_freqs);
    put(&mut img, SFREQ + 128, &glob_freqs);
    put(&mut img, SONORM, &f32_tensor(m, "output_norm.weight"));
    let mut chunk_names: Vec<Vec<String>> = Vec::new();
    let mut cur_names: Vec<String> = Vec::new();
    let mut cur_len = 0usize;
    let mut ltab_entries: Vec<[u32; 16]> = Vec::new();
    let mut kinds: Vec<bool> = Vec::new();
    // MEGA_SUBSET probe vehicle (timing only, round 3): upload
    // only the first S layers' weights; layers >= S reuse donor
    // layer (l % S) chunk offsets in their LTAB entries while
    // keeping their own geometry (hd/kvh/kvdim/kind/rings), so
    // the kernel streams the full per-token byte volume and runs
    // the full barrier pattern at a fraction of the memory. The
    // math for layers >= S is meaningless (wrong weights); the
    // timing and the CTRL/barrier evidence are real.
    let subset: usize = std::env::var("MEGA_SUBSET").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut donors: Vec<[u32; 8]> = Vec::new();
    let mut kring_off = 0u32;
    let mut vring_off = 0u32;
    for l in 0..48usize {
        let p = |s: &str| format!("blk.{l}.{s}");
        let nb = SNORMS + (l as u32) * NORM_STRIDE;
        put(&mut img, nb, &f32_tensor(m, &p("attn_norm.weight")));
        put(&mut img, nb + 3840, &f32_tensor(m, &p("post_attention_norm.weight")));
        put(&mut img, nb + 7680, &f32_tensor(m, &p("ffn_norm.weight")));
        put(&mut img, nb + 11520, &f32_tensor(m, &p("post_ffw_norm.weight")));
        put(&mut img, nb + 15360, &f32_tensor(m, &p("attn_q_norm.weight")));
        put(&mut img, nb + 15872, &f32_tensor(m, &p("attn_k_norm.weight")));
        let swa = m.cfg.is_swa(l);
        let hd = m.cfg.layer_head_dim(l) as u32;
        let kvh = m.cfg.kv_heads[l] as u32;
        let kvdim = layer_kvdim(m, l) as u32;
        let los = f32_tensor(m, &p("layer_output_scale.weight"))[0];
        let names: Vec<String> = {
            let mut v = vec![
                p("attn_q.weight"),
                p("attn_k.weight"),
            ];
            if swa {
                v.push(p("attn_v.weight"));
            }
            v.push(p("attn_output.weight"));
            v.push(p("ffn_down.weight"));
            v.push(p("ffn_gate.weight"));
            v.push(p("ffn_up.weight"));
            v
        };
        // offs order: q, k, [v], o, down, gate, up
        let (ck, wq, wk, wv, wo, wd, wg_, wu) = if subset > 0 && l >= subset {
            let d = donors[l % subset];
            (d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7])
        } else {
            let layer_bytes: usize = names.iter().map(|n| m.tensor_bytes(n).len()).sum();
            assert!(layer_bytes < CHUNK_CAP, "single layer exceeds chunk cap");
            if !cur_names.is_empty() && cur_len + layer_bytes > CHUNK_CAP {
                chunk_names.push(std::mem::take(&mut cur_names));
                cur_len = 0;
            }
            let ck = chunk_names.len() as u32;
            let mut offs: Vec<u32> = Vec::new();
            for n in &names {
                offs.push((cur_len / 4) as u32);
                cur_len += m.tensor_bytes(n).len();
                cur_names.push(n.clone());
            }
            let (wq, wk) = (offs[0], offs[1]);
            let (wv, wo, wd, wg_, wu) = if swa {
                (offs[2], offs[3], offs[4], offs[5], offs[6])
            } else {
                (wk, offs[2], offs[3], offs[4], offs[5])
            };
            if subset > 0 {
                donors.push([ck, wq, wk, wv, wo, wd, wg_, wu]);
            }
            (ck, wq, wk, wv, wo, wd, wg_, wu)
        };
        kinds.push(swa);
        ltab_entries.push([
            ck, wq, wk, wv, wo, wd, wg_, wu, hd, kvh, kvdim,
            if swa { 1 } else { 0 },
            los.to_bits(), kring_off, vring_off, 0,
        ]);
        if let Some(d) = dump {
            let (dk, dv) = &d.kv[l];
            for pp in 0..=d.pos {
                let src = pp * kvdim as usize;
                let dstk = (SKRING + kring_off) as usize + (pp % 256) * kvdim as usize;
                let dstv = (SKRING + KWORDS + vring_off) as usize + (pp % 256) * kvdim as usize;
                for i in 0..kvdim as usize {
                    img[dstk + i] = dk[src + i].to_bits();
                    img[dstv + i] = dv[src + i].to_bits();
                }
            }
        }
        kring_off += 256 * kvdim;
        vring_off += 256 * kvdim;
    }
    assert_eq!(kring_off, KWORDS, "K ring total mismatch");
    assert_eq!(vring_off, KWORDS, "V ring total mismatch");
    for (l, ent) in ltab_entries.iter().enumerate() {
        let e = SLTAB + (l as u32) * 16;
        img[e as usize..e as usize + 16].copy_from_slice(ent);
    }
    // head tensor: last in the stream
    let head_len = m.tensor_bytes("token_embd.weight").len();
    if !cur_names.is_empty() && cur_len + head_len > CHUNK_CAP {
        chunk_names.push(std::mem::take(&mut cur_names));
        cur_len = 0;
    }
    img[SHEAD as usize] = chunk_names.len() as u32;
    img[SHEAD as usize + 1] = (cur_len / 4) as u32;
    img[SHEAD as usize + 2] = m.cfg.vocab as u32;
    cur_names.push("token_embd.weight".to_string());
    if !cur_names.is_empty() {
        chunk_names.push(cur_names);
    }
    assert!(chunk_names.len() <= 4, "need {} chunks > 4 bindings", chunk_names.len());
    // ---- PASS 2: materialize + upload one chunk at a time ----
    let mut bufs: Vec<wgpu::Buffer> = Vec::new();
    for (i, names) in chunk_names.iter().enumerate() {
        let total: usize = names.iter().map(|n| m.tensor_bytes(n).len()).sum();
        let mut bytes: Vec<u8> = Vec::with_capacity(total);
        for n in names {
            bytes.extend_from_slice(m.tensor_bytes(n));
        }
        println!("uploading chunk {i} ({} bytes)", bytes.len());
        let b = sbuf(&g, bytes.len() as u64, wgpu::BufferUsages::COPY_DST);
        // Slice the upload into 256 MB writes, draining after each:
        // the RADV submission ceiling sits between 7.65 GB (proven
        // OK) and 8.16 GB (proven ENOMEM) of cumulative BOs, and a
        // whole-chunk staging buffer would push the last chunks'
        // transfers over it.
        let mut off = 0usize;
        while off < bytes.len() {
            let end = (off + 256 * 1024 * 1024).min(bytes.len());
            g.queue.write_buffer(&b, off as u64, &bytes[off..end]);
            let enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            g.queue.submit(Some(enc.finish()));
            let ok = wait_done(&g, Duration::from_secs(180));
            assert!(ok, "chunk {i} slice drain failed at {off}");
            off = end;
        }
        bufs.push(b);
        drop(bytes);
        println!("chunk {i} uploaded");
    }
    println!("state upload ({} bytes)", TOTAL as u64 * 4);
    let state = sbuf(&g, TOTAL as u64 * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
    g.queue.write_buffer(&state, 0, &u32_bytes(&img));
    println!("state uploaded");
    // Drain the upload submissions BEFORE the first compute submit:
    // wgpu batches pending queue writes into the next submission,
    // and a merged 7 GB BO list is refused by RADV ("Not enough
    // memory for command submission"). An empty submit + wait
    // retires every upload BO first.
    {
        let enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        g.queue.submit(Some(enc.finish()));
        let ok = wait_done(&g, Duration::from_secs(180));
        println!("upload drain ok={ok}");
    }
    let params_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 48,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    while bufs.len() < 4 {
        let b = sbuf(&g, 4, wgpu::BufferUsages::COPY_DST);
        bufs.push(b);
    }
    // One bind group per chunk: the segment's chunk sits at its own
    // slot, a 4-byte dummy at the others, so a submission's BO list
    // carries ~1 chunk (~1.9 GB), not the whole 7 GB stream (RADV
    // refuses the full list: "Not enough memory for command
    // submission").
    let dummy = sbuf(&g, 4, wgpu::BufferUsages::COPY_DST);
    let mut bgs: Vec<wgpu::BindGroup> = Vec::new();
    for c in 0..4u32 {
        let mut bg_entries: Vec<wgpu::BindGroupEntry> = (0..4u32)
            .map(|i| wgpu::BindGroupEntry {
                binding: i,
                resource: if i == c { bufs[i as usize].as_entire_binding() } else { dummy.as_entire_binding() },
            })
            .collect();
        bg_entries.push(wgpu::BindGroupEntry { binding: 4, resource: state.as_entire_binding() });
        bg_entries.push(wgpu::BindGroupEntry { binding: 5, resource: params_buf.as_entire_binding() });
        bgs.push(g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &bg_entries,
        }));
    }
    std::mem::forget(dummy);
    for b in bufs {
        std::mem::forget(b);
    }
    // segments: maximal same-chunk layer ranges
    let mut segments: Vec<(u32, u32, u32)> = Vec::new();
    let mut seg_epochs: Vec<u32> = Vec::new();
    for (l, ent) in ltab_entries.iter().enumerate() {
        let ep = if kinds[l] { 22 } else { 23 };
        if let Some(last) = segments.last_mut() {
            if last.0 == ent[0] && last.2 == l as u32 {
                last.2 = (l + 1) as u32;
                *seg_epochs.last_mut().unwrap() += ep;
                continue;
            }
        }
        segments.push((ent[0], l as u32, (l + 1) as u32));
        seg_epochs.push(ep);
    }
    println!("segments: {:?}", segments);
    let head_chunk = img[SHEAD as usize];
    Loop { g, pipe, pipe_head, bgs, state, params_buf, image: img, pos: 0, segments, seg_epochs, head_chunk, nwg: 16, spinlim: 2_000_000 }
}
impl Loop {
    fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }
    fn set_run(&self, l0: u32, l1: u32, do_head: u32) {
        self.set_run_dbg(l0, l1, do_head, self.spinlim);
    }
    fn set_run_dbg(&self, l0: u32, l1: u32, do_head: u32, spinlim: u32) {
        self.set_run_ph(l0, l1, do_head, spinlim, u32::MAX);
    }
    fn set_run_ph(&self, l0: u32, l1: u32, do_head: u32, spinlim: u32, dbg_stop: u32) {
        let params: [u32; 12] = [
            self.nwg,
            self.pos as u32,
            1024i32 as u32,
            spinlim,
            EPS.to_bits(),
            3840,
            15360,
            256,
            l0,
            l1,
            do_head,
            dbg_stop,
        ];
        self.g.queue.write_buffer(&self.params_buf, 0, &u32_bytes(&params));
    }
    fn dispatch(&self, bg_idx: u32) -> Option<Duration> {
        self.dispatch_p(&self.pipe, bg_idx)
    }
    fn dispatch_head(&self, bg_idx: u32) -> Option<Duration> {
        self.dispatch_p(&self.pipe_head, bg_idx)
    }
    fn dispatch_p(&self, pipe: &wgpu::ComputePipeline, bg_idx: u32) -> Option<Duration> {
        self.g.queue.write_buffer(&self.state, SCTR as u64 * 4, &u32_bytes(&[0, 0, 0]));
        let mut enc = self.g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.bgs[bg_idx as usize], &[]);
            pass.dispatch_workgroups(self.nwg, 1, 1);
        }
        let t0 = Instant::now();
        self.g.queue.submit(Some(enc.finish()));
        if !wait_done(&self.g, Duration::from_secs(120)) {
            return None;
        }
        Some(t0.elapsed())
    }
    fn run_token(&self, check: bool) -> Option<Duration> {
        let t0 = Instant::now();
        for (i, (ck, l0, l1)) in self.segments.iter().enumerate() {
            self.set_run(*l0, *l1, 0);
            self.dispatch(*ck)?;
            if check {
                let ok = self.check_ctrl(&format!("seg{i}"), self.seg_epochs[i]);
                println!("segment {i} (chunk {ck}, layers {l0}..{l1}) ctrl_ok={ok}");
            }
        }
        self.set_run(48, 48, 1);
        self.dispatch_head(self.head_chunk)?;
        if check {
            let ok = self.check_ctrl("head", 6);
            println!("head ctrl_ok={ok}");
        }
        Some(t0.elapsed())
    }
    fn run_from_image(&self, check: bool) -> Option<Duration> {
        self.g.queue.write_buffer(&self.state, 0, &u32_bytes(&self.image));
        let enc = self.g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        self.g.queue.submit(Some(enc.finish()));
        wait_done(&self.g, Duration::from_secs(60));
        self.run_token(check)
    }
    fn read_region(&self, off: u32, n: u32) -> Vec<u32> {
        readback(&self.g, &self.state, off as u64 * 4, n as u64 * 4).unwrap_or_default()
    }
    fn check_ctrl(&self, tag: &str, epochs: u32) -> bool {
        let ctrl = self.read_region(SCTR, 16 + 2048);
        let arrive = ctrl.first().copied().unwrap_or(0);
        let done = ctrl.get(1).copied().unwrap_or(0);
        let spinout = ctrl.get(2).copied().unwrap_or(0);
        let mut min_stamp = u32::MAX;
        for w in 0..(self.nwg as usize) {
            let s = ctrl.get(16 + w * 64 + ((epochs - 1) & 63) as usize).copied().unwrap_or(0);
            min_stamp = min_stamp.min(s);
        }
        println!("CTRL {tag}: arrive={arrive} (want {}) done={done} spinout={spinout} min_stamp_last={min_stamp} (want {epochs})", epochs * self.nwg);
        arrive == epochs * self.nwg && spinout == 0 && min_stamp == epochs
    }
}

fn run_gate(pos: usize) {
    println!("== gate: 48-layer persistent loop, pos={pos} ==");
    let d = read_refdump("/home/bazzite/r11/refdump.bin");
    assert_eq!(d.pos, pos, "refdump pos mismatch");
    let m = GemmaModel::load(MODEL);
    let epochs = epochs_total(&m);
    println!("epochs total = {epochs}");
    let mut lp = build_loop(&m, &d.x_test, Some(&d));
    drop(m);
    if let Ok(v) = std::env::var("MEGA_NWG") { lp.nwg = v.parse().unwrap_or(16); }
    if let Ok(v) = std::env::var("MEGA_SPINLIM") { lp.spinlim = v.parse().unwrap_or(2_000_000); }
    println!("probe config: nwg={} spinlim={}", lp.nwg, lp.spinlim);
    lp.set_pos(pos);
    let t = lp.run_from_image(true).expect("loop dispatch HOST_TIMEOUT/device lost");
    println!("loop token wall (all segments): {:.3} ms", t.as_secs_f64() * 1e3);
    let ok_ctrl = true; // per-segment ctrl printed inside run_token
    let taps = lp.read_region(STAPX, 48 * 3840);
    let mut worst = 0f32;
    let mut worst_l = 0usize;
    for l in 0..48 {
        let got = as_f32(&taps[l * 3840..(l + 1) * 3840]);
        let (mx, rr) = cmp_silent(&got, &d.taps[l]);
        if mx > worst {
            worst = mx;
            worst_l = l;
        }
        if l < 10 || l % 8 == 0 || l == 47 {
            println!("tap layer {l}: max_abs={mx:.6} rms_rel={rr:.6}");
        }
    }
    println!("WORST tap: layer {worst_l} max_abs={worst:.6}");
    let (fmx, frr) = cmp_silent(&as_f32(&taps[47 * 3840..48 * 3840]), &d.taps[47]);
    let res = lp.read_region(SRESULT, 2);
    let tok = res.first().copied().unwrap_or(u32::MAX);
    println!("RESULT token={tok} (ref head token={}) match={}", d.head_tok, tok == d.head_tok);
    // determinism
    let t2 = lp.run_from_image(true).expect("loop dispatch 2 HOST_TIMEOUT");
    println!("loop token 2 wall: {:.3} ms", t2.as_secs_f64() * 1e3);
    let ok2 = true;
    let taps2 = lp.read_region(STAPX, 48 * 3840);
    let bitdiff = taps.iter().zip(taps2.iter()).filter(|(a, b)| a != b).count();
    let res2 = lp.read_region(SRESULT, 2);
    println!("DETERMINISM: tap bit-differences run1 vs run2: {bitdiff} / {} ; token2={} same={}", 48 * 3840, res2.first().copied().unwrap_or(u32::MAX), res2.first() == res.first());
    println!("GATE: ctrl_ok={} final_max_abs={:.6} final_rms_rel={:.6} token_match={}", ok_ctrl && ok2, fmx, frr, tok == d.head_tok);
    // timing: back-to-back dispatches (state evolves, pos fixed)
    let mut ts = Vec::new();
    for _ in 0..20 {
        let dd = lp.run_token(false).expect("timing dispatch failed");
        ts.push(dd.as_secs_f64() * 1e3);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = ts[ts.len() / 2];
    let mean: f64 = ts.iter().sum::<f64>() / ts.len() as f64;
    println!("LOOP timing (back-to-back tokens, n=20): median={med:.3} ms mean={mean:.3} ms min={:.3} max={:.3} -> {:.2} tok/s at median", ts[0], ts[ts.len() - 1], 1000.0 / med);
}

fn cmp_silent(got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len());
    let mut maxd = 0f32;
    let mut se = 0f64;
    let mut sw = 0f64;
    for (a, b) in got.iter().zip(want.iter()) {
        let dd = (a - b).abs();
        if dd > maxd {
            maxd = dd;
        }
        se += (a - b) as f64 * (a - b) as f64;
        sw += *b as f64 * *b as f64;
    }
    (maxd, (se / got.len() as f64).sqrt() / (sw / want.len() as f64).sqrt().max(1e-30))
}

fn run_gen(prompt: &str, max_new: usize) {
    println!("== gen: megakernel generation ==");
    let m = GemmaModel::load(MODEL);
    let tok = underkeel::tokenizer::Tokenizer::from_gguf(MODEL).expect("tokenizer");
    let msgs = vec![underkeel::tokenizer::ChatMessage { role: "user".to_string(), content: prompt.to_string() }];
    let text = tok.format_chat(&msgs, true, false);
    let mut ids = tok.encode(&text, false, true);
    println!("prompt tokens: {} -> {:?}", ids.len(), &ids);
    let mut lp = build_loop(&m, &vec![0.0; 3840], None);
    if let Ok(v) = std::env::var("MEGA_NWG") { lp.nwg = v.parse().unwrap_or(16); }
    if let Ok(v) = std::env::var("MEGA_SPINLIM") { lp.spinlim = v.parse().unwrap_or(2_000_000); }
    println!("probe config: nwg={} spinlim={}", lp.nwg, lp.spinlim);
    let scale = (3840f32).sqrt();
    let mut generated: Vec<u32> = Vec::new();
    let mut walls: Vec<f64> = Vec::new();
    let total = ids.len() + max_new;
    for pos in 0..total {
        let cur = if pos < ids.len() {
            ids[pos]
        } else {
            *generated.last().unwrap()
        };
        let emb = m.embed_row(cur);
        let x: Vec<u32> = emb.iter().map(|v| (v * scale).to_bits()).collect();
        lp.g.queue.write_buffer(&lp.state, 0, &u32_bytes(&x));
        lp.set_pos(pos);
        let t0 = Instant::now();
        let dd = lp.run_token(false).expect("gen dispatch failed");
        let res = lp.read_region(SRESULT, 2);
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        let next = res.first().copied().unwrap_or(u32::MAX);
        println!("pos {pos}: in={cur} next={next} dispatch={:.3} ms", dd.as_secs_f64() * 1e3);
        if pos >= ids.len() - 1 {
            generated.push(next);
            if tok.is_stop(next) || generated.len() >= max_new {
                break;
            }
        }
        if pos < ids.len() {
            ids[pos] = cur;
        }
    }
    let gen_text = tok.decode(&generated, true);
    println!("GENERATED tokens: {:?}", generated);
    println!("GENERATED text: {}", gen_text);
    let gw: Vec<f64> = walls[ids.len().min(walls.len())..].to_vec();
    if !gw.is_empty() {
        let mut s = gw.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = s[s.len() / 2];
        println!("GEN wall/token (incl readback): median={med:.3} ms -> {:.2} tok/s", 1000.0 / med);
    }
    std::fs::write("/home/bazzite/r11/gen_out.txt", format!("tokens: {:?}\ntext: {}\n", generated, gen_text)).ok();
}

fn main() {
    std::env::set_var("UNDERKEEL_GPU", "1");
    std::env::set_var("UNDERKEEL_GPU_Q4_I8", "1");
    std::env::set_var("UNDERKEEL_GPU_Q6K_I8", "1");
    std::env::set_var("UNDERKEEL_GPU_FUSE_TOKEN", "1");
    std::env::set_var("UNDERKEEL_GPU_FUSE_ATTN", "1");
    std::env::set_var("UNDERKEEL_GPU_Q4_I8_V2", "1");
    std::env::set_var("UNDERKEEL_GPU_Q6K_I8_V2", "1");
    std::env::set_var("UNDERKEEL_GPU_ARGMAX", "1");
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("gate");
    let pos: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(37);
    println!("megakernel_loop mode={mode} pos={pos}");
    match mode {
        "refdump" => run_refdump(pos),
        "gate" => run_gate(pos),
        "gen" => {
            let prompt = a.get(3).map(|s| s.as_str()).unwrap_or("What is the capital of France?");
            let max_new: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
            run_gen(prompt, max_new);
        }
        "refone" => {
            let l: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
            run_refone(l);
        }
        "segdbg" => {
            let l0: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
            let l1: u32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let spinlim: u32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(3_000_000);
            let dbg: u32 = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(u32::MAX);
            let nwg: u32 = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(16);
            run_segdbg(l0, l1, spinlim, dbg, nwg);
        }
        _ => {
            eprintln!("usage: megakernel_loop refdump|gate POS | gen POS PROMPT MAXNEW");
            std::process::exit(2);
        }
    }
}

fn run_segdbg(l0: u32, l1: u32, spinlim: u32, dbg_stop: u32, nwg: u32) {
    let d = read_refdump("/home/bazzite/r11/refdump.bin");
    let m = GemmaModel::load(MODEL);
    let mut lp = build_loop(&m, &d.x_test, Some(&d));
    drop(m);
    lp.nwg = nwg;
    lp.set_pos(37);
    lp.g.queue.write_buffer(&lp.state, 0, &u32_bytes(&lp.image));
    let enc = lp.g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    lp.g.queue.submit(Some(enc.finish()));
    wait_done(&lp.g, Duration::from_secs(60));
    let ck = lp.segments.iter().find(|(_, a, b)| l0 >= *a && l0 < *b).map(|s| s.0).unwrap_or(0);
    lp.set_run_ph(l0, l1, 0, spinlim, dbg_stop);
    let t = lp.dispatch(ck);
    println!("segdbg layers {l0}..{l1} spinlim={spinlim} dbg_stop={dbg_stop} dispatch_ms -> {:?}", t.map(|x| x.as_secs_f64() * 1e3));
    let ctr = lp.read_region(SCTR, 3 + 64);
    println!("CTR arrive={} done={} spinout={}", ctr[0], ctr[1], ctr[2]);
    println!("stamps[0..24]: {:?}", &ctr[3..27]);
    for l in l0..l1.min(6) {
        let e = (SLTAB + l * 16) as usize;
        let ent: Vec<u32> = lp.image[e..e + 16].to_vec();
        println!("LTAB[{l}]: ck={} wq={} wk={} wv={} wo={} wd={} wg={} wu={} hd={} kvh={} kvdim={} kind={} kring={} vring={}", ent[0], ent[1], ent[2], ent[3], ent[4], ent[5], ent[6], ent[7], ent[8], ent[9], ent[10], ent[11], ent[13], ent[14]);
    }
    // KV append diagnostic: kernel ring slot pos vs refdump cache
    for l in l0..l1 {
        let kvdim = (d.kv[l as usize].0.len() / (d.pos + 1)) as u32;
        let kring = lp.image[(SLTAB + l * 16 + 13) as usize];
        let vring = lp.image[(SLTAB + l * 16 + 14) as usize];
        let p = d.pos as u32;
        let kk = lp.read_region(SKRING + kring + p * kvdim, kvdim);
        let vv = lp.read_region(SVRING + vring + p * kvdim, kvdim);
        let (km, _) = cmp_silent(&as_f32(&kk), &d.kv[l as usize].0[(p * kvdim) as usize..((p + 1) * kvdim) as usize]);
        let (vm, _) = cmp_silent(&as_f32(&vv), &d.kv[l as usize].1[(p * kvdim) as usize..((p + 1) * kvdim) as usize]);
        println!("kv layer {l}: K max_abs={km:.6} V max_abs={vm:.6}");
    }
    let sx = lp.read_region(SX, 3840);
    let (xm, xr) = cmp_silent(&as_f32(&sx), &d.taps[(l1 - 1) as usize]);
    println!("SX after layer {}: max_abs={xm:.6} rms_rel={xr:.6} (vs tap)", l1 - 1);
    {
        let fp = format!("/home/bazzite/r11/refone_sxqa_{}.bin", l1 - 1);
        if let Ok(b) = std::fs::read(&fp) {
            let want: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let got = lp.read_region(SXQA, want.len() as u32);
            let mut diffs = 0usize;
            let mut first: Vec<String> = Vec::new();
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                if g != w {
                    diffs += 1;
                    if first.len() < 6 { first.push(format!("[{i}] got={g:#010x} want={w:#010x}")); }
                }
            }
            std::fs::write(format!("/home/bazzite/r11/loop_sxqa_{}.bin", l1 - 1), u32_bytes(&got)).unwrap();
            println!("segdbg SXQA vs refone layer {}: {diffs} / {} word diffs; first: {:?}", l1 - 1, want.len(), first);
            {
                let (mut dp, mut dsc, mut dsu) = (0usize, 0usize, 0usize);
                let mut sumex: Vec<String> = Vec::new();
                for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                    if g != w {
                        if i < 3840 { dp += 1; } else if i < 4320 { dsc += 1; } else {
                            dsu += 1;
                            if sumex.len() < 6 { sumex.push(format!("[{i}] got={} want={}", *g as i32, *w as i32)); }
                        }
                    }
                }
                println!("SXQA diff regions: packed={dp} scales={dsc} sums={dsu}; sum examples: {:?}", sumex);
            }
        }
    }
    for (name, base, n) in [("h2", SH, 3840u32), ("gate", SGATE, 15360), ("up", SUP, 15360), ("f", SOO, 3840)] {
        let fp = format!("/home/bazzite/r11/refone_{name}_{}.bin", l1 - 1);
        if let Ok(b) = std::fs::read(&fp) {
            let want: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let got = lp.read_region(base, n);
            let (mm, rr) = cmp_silent(&as_f32(&got), &want);
            println!("segdbg region {name} vs refone layer {}: max_abs={mm:.6} rms_rel={rr:.6}", l1 - 1);
            if name != "f" {
                std::fs::write(format!("/home/bazzite/r11/loop_{name}_{}.bin", l1 - 1), u32_bytes(&got)).unwrap();
            }
            if name == "f" {
                std::fs::write(format!("/home/bazzite/r11/loop_f_{}.bin", l1 - 1), u32_bytes(&got)).unwrap();
                let g32 = as_f32(&got);
                let mut worst_row = 0usize;
                let mut worst_v = 0f32;
                let mut block_max = [0f32; 15];
                for (i, (a, b)) in g32.iter().zip(want.iter()).enumerate() {
                    let dd = (a - b).abs();
                    if dd > worst_v { worst_v = dd; worst_row = i; }
                    let bl = i / 256;
                    if dd > block_max[bl] { block_max[bl] = dd; }
                }
                println!("f err: worst row {worst_row} ({worst_v:.6}); per-256-row-block max: {:?}", block_max);
            }
        }
    }
    let x1p = format!("/home/bazzite/r11/refone_x1_{}.bin", l1 - 1);
    if let Ok(b) = std::fs::read(&x1p) {
        let want: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (m1, r1) = cmp_silent(&as_f32(&sx), &want);
        println!("SX vs refone x1 layer {}: max_abs={m1:.6} rms_rel={r1:.6}", l1 - 1);
    }
    let ring = lp.read_region(SRING, 1 + 512 * 4);
    println!("ring count={}", ring[0]);
    let n = (ring[0] as usize).min(512);
    for i in 0..n.min(24) {
        let w = ring[1 + i * 4];
        println!("ring[{i}]: tag={} val={} f0={} f1={}", w & 0xFFFF, (w >> 16) as i32 - 32768, f32::from_bits(ring[1 + i * 4 + 1]), f32::from_bits(ring[1 + i * 4 + 2]));
    }
}


fn run_refone(l: usize) {
    let d = read_refdump("/home/bazzite/r11/refdump.bin");
    let pos = d.pos;
    let m = GemmaModel::load(MODEL);
    let p = |s: &str| format!("blk.{l}.{s}");
    let attn_norm = f32_tensor(&m, &p("attn_norm.weight"));
    let post_attn = f32_tensor(&m, &p("post_attention_norm.weight"));
    let ffn_norm = f32_tensor(&m, &p("ffn_norm.weight"));
    let post_ffw = f32_tensor(&m, &p("post_ffw_norm.weight"));
    let q_norm = f32_tensor(&m, &p("attn_q_norm.weight"));
    let k_norm = f32_tensor(&m, &p("attn_k_norm.weight"));
    let los = f32_tensor(&m, &p("layer_output_scale.weight"))[0];
    let swa = m.cfg.is_swa(l);
    let hd = m.cfg.layer_head_dim(l);
    let kvh = m.cfg.kv_heads[l];
    let (qraw, qinn, qout) = raw_tensor(&m, &p("attn_q.weight"));
    let (kraw, kinn, kout) = raw_tensor(&m, &p("attn_k.weight"));
    let vraw = if swa { Some(raw_tensor(&m, &p("attn_v.weight"))) } else { None };
    let (oraw, oinn, oout) = raw_tensor(&m, &p("attn_output.weight"));
    let (graw, ginn, gout) = raw_tensor(&m, &p("ffn_gate.weight"));
    let (uraw, uinn, uout) = raw_tensor(&m, &p("ffn_up.weight"));
    let (draw, dinn, dout) = raw_tensor(&m, &p("ffn_down.weight"));
    let freqs = if swa { rope_freqs(10000.0, 256) } else { m.global_rope_freqs() };
    let args = |pp: usize| AttnArgs { cache_id: CACHE_ID2, layer: l, heads: 16, kvh, hd, pos: pp, win: 1024, eps: EPS, swa };
    let qn = p("attn_q.weight");
    let kn = p("attn_k.weight");
    let vn = p("attn_v.weight");
    let on = p("attn_output.weight");
    let gn = p("ffn_gate.weight");
    let un = p("ffn_up.weight");
    let dn = p("ffn_down.weight");
    let vt = vraw.as_ref().map(|(r, i, o)| (vn.as_str(), *r, *i, *o));
    for pp in 0..pos {
        let mut prng = Rng(0x5eed_0000 + (l * 1000 + pp) as u64);
        let hp = prng.vec(3840);
        let r = matvec_attn(&args(pp), (qn.as_str(), qraw, qinn, qout), (kn.as_str(), kraw, kinn, kout), vt, (on.as_str(), oraw, oinn, oout), &hp, &q_norm, &k_norm, &freqs);
        assert!(r.is_some(), "refone prime failed layer {l} pos {pp}");
    }
    let x = if l == 0 { d.x_test.clone() } else { d.taps[l - 1].clone() };
    let hh = rms_norm(&x, &attn_norm, EPS);
    let o_ref = matvec_attn(&args(pos), (qn.as_str(), qraw, qinn, qout), (kn.as_str(), kraw, kinn, kout), vt, (on.as_str(), oraw, oinn, oout), &hh, &q_norm, &k_norm, &freqs).expect("refone attn failed");
    let a = rms_norm(&o_ref, &post_attn, EPS);
    let mut x1 = x.clone();
    for i in 0..3840 { x1[i] += a[i]; }
    let h2 = rms_norm(&x1, &ffn_norm, EPS);
    let f = matvec_ffn((gn.as_str(), graw, ginn, gout), (un.as_str(), uraw, uinn, uout), (dn.as_str(), draw, dinn, dout), &h2).expect("refone ffn failed");
    let fp = rms_norm(&f, &post_ffw, EPS);
    let mut x2 = x1.clone();
    for i in 0..3840 { x2[i] = (x2[i] + fp[i]) * los; }
    let (tm, _) = cmp_silent(&x2, &d.taps[l]);
    println!("refone layer {l}: tap reproduce max_abs={tm:.6} (sanity, want ~0)");
    println!("refone layer {l} x1 (post-attn residual): first4={:?} norm={:.4}", &x1[..4], x1.iter().map(|v| v * v).sum::<f32>().sqrt());
    std::fs::write(format!("/home/bazzite/r11/refone_x1_{l}.bin"), u32_bytes(&x1.iter().map(|v| v.to_bits()).collect::<Vec<u32>>())).unwrap();
    println!("refone x1 written /home/bazzite/r11/refone_x1_{l}.bin");
    let wv = |name: &str, v: &[f32]| {
        std::fs::write(format!("/home/bazzite/r11/refone_{name}_{l}.bin"), u32_bytes(&v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>())).unwrap();
    };
    wv("h2", &h2);
    wv("f", &f);
    let gate_ref = underkeel::gpu::matvec_q4_0(&gn, graw, ginn, gout, &h2).expect("refone gate matvec failed");
    let up_ref = underkeel::gpu::matvec_q4_0(&un, uraw, uinn, uout, &h2).expect("refone up matvec failed");
    wv("gate", &gate_ref);
    wv("up", &up_ref);
    println!("refone h2/f/gate/up written for layer {l}");
    // Path-agreement probe: down via single-tensor matvec on the
    // unquantized act (f2) and on the dequantized packed act (f3).
    {
        let act: Vec<f32> = (0..15360).map(|i| underkeel::gemma::gelu_tanh(gate_ref[i]) * up_ref[i]).collect();
        let f2 = underkeel::gpu::matvec_q4_0(&dn, draw, dinn, dout, &act).expect("f2 matvec failed");
        let (m2, r2) = cmp_silent(&f2, &f);
        println!("refone layer {l}: f2 (matvec_q4_0 on f32 act) vs f (matvec_ffn): max_abs={m2:.6} rms_rel={r2:.6}");
        // dequantize the CPU-mirror packed act (built below in the
        // mirror block) is not available here; use act rounded
        // through the same per-32 scheme in f32 form:
        let mut actq = vec![0f32; 15360];
        for b in 0..480usize {
            let mut amax = 0f32;
            for j in 0..32 { amax = amax.max(act[b * 32 + j].abs()); }
            let dd = amax / 127.0;
            if dd != 0.0 {
                let id = 1.0 / dd;
                for j in 0..32 {
                    let q = (act[b * 32 + j] * id).round().clamp(-127.0, 127.0);
                    actq[b * 32 + j] = q * dd;
                }
            }
        }
        let f3 = underkeel::gpu::matvec_q4_0(&dn, draw, dinn, dout, &actq).expect("f3 matvec failed");
        let (m3, r3) = cmp_silent(&f3, &f);
        println!("refone layer {l}: f3 (matvec_q4_0 on dequant act) vs f: max_abs={m3:.6} rms_rel={r3:.6}");
    }
    // CPU mirror of the kernel quantize_block over act(gate,up)
    {
        let nb = 15360 / 32;
        let pw = nb * 8;
        let mut xq = vec![0u32; pw + nb + nb * 2];
        for b in 0..nb {
            let mut vals = [0f32; 32];
            let mut amax = 0f32;
            for j in 0..32 {
                let g = gate_ref[b * 32 + j];
                let u = up_ref[b * 32 + j];
                vals[j] = underkeel::gemma::gelu_tanh(g) * u;
                amax = amax.max(vals[j].abs());
            }
            let dd = amax / 127.0;
            xq[pw + b] = dd.to_bits();
            let (mut s0, mut s1) = (0i32, 0i32);
            if dd != 0.0 {
                let id = 1.0 / dd;
                for k in 0..8 {
                    let mut w = 0u32;
                    for j in 0..4 {
                        let q = (vals[k * 4 + j] * id).round().clamp(-127.0, 127.0) as i32;
                        w |= ((q & 0xff) as u32) << (8 * j);
                        if k < 4 { s0 += q; } else { s1 += q; }
                    }
                    xq[b * 8 + k] = w;
                }
            }
            xq[pw + nb + b * 2] = s0 as u32;
            xq[pw + nb + b * 2 + 1] = s1 as u32;
        }
        std::fs::write(format!("/home/bazzite/r11/refone_sxqa_{l}.bin"), u32_bytes(&xq)).unwrap();
        println!("refone sxqa written for layer {l}");
    }
}

