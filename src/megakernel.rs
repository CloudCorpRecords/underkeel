//! Track B4 (Deck): the persistent megakernel, integrated as an
//! engine serve path for the Gemma family.
//!
//! The kernel is the Round 11 persistent loop (48 layers in one
//! STATE image, in-state KV rings, host-stepped segment dispatches,
//! in-kernel argmax head), ported from
//! `examples/megakernel_loop.rs` — the WGSL below is verbatim. What
//! this module adds over the harness is the session discipline the
//! engine needs:
//!
//! - `MegaSession` owns the loop's wgpu device/queue, its weight
//!   chunk buffers and STATE image, and the exact token history
//!   whose K/V the STATE rings hold. It is stored in
//!   `GemmaCache.mega`; `GemmaCache.attn_state == 3` marks the
//!   cache as megakernel-owned (see engine.rs for the ownership
//!   protocol and the reset rule for non-mega requests).
//! - The rings hold exactly `CAP` (256) positions per layer — the
//!   same capacity as the resident path's `gpu::ATTN_CAP`. While a
//!   session's positions stay within the cap, every position's slot
//!   (pos % CAP) is written exactly once and never aliased, so a
//!   rewind to a shared prefix is exact: positions below the rewind
//!   point keep their K/V, positions at or above it are overwritten
//!   as they are re-fed, and the kernel never reads a slot beyond
//!   the current position before that position is written (the A4
//!   argument). Requests that would exceed the cap decline to the
//!   resident path (engine-side eligibility), whose own overflow
//!   behavior is migration to the CPU cache at the same boundary.
//! - The head is an in-kernel argmax. The model's final logit
//!   softcap is monotone, so argmax over the raw logits equals
//!   argmax over the softcapped ones; there are no logits to sample
//!   from, so the engine engages this path for greedy requests
//!   only.
//!
//! Acceptance standard (Rene, 2026-12-07): inter-path agreement —
//! coherence, determinism, factual correctness — the standard the
//! engine's resident and chain paths meet with each other.
//! Token-for-token bit-identity with the resident path is not a
//! property any two distinct f32 implementations in this tree
//! have (§14 of the Deck Vulkan port plan) and is not required.
//!
//! Device ownership: the session creates its own wgpu device, as
//! the proven harness does. Sharing gpu.rs's GpuMatvec device
//! would require refactoring that private global and its whole
//! pipeline/weight cache; that is a separate redesign. A process
//! that exercises both paths therefore carries both weight
//! copies; in the default configuration this path is primary for
//! eligible requests and builds lazily on first use.
//!
//! Determinism within the path: the kernel's global barrier can
//! time out under GPU timing pressure (it stores a flag and
//! proceeds); a timed-out token's accumulation can differ
//! slightly from a clean run, enough to flip a near-tie argmax.
//! feed() checks the flag after every token and recomputes a
//! timed-out token from the same inputs, which restores the
//! run-to-run determinism the harness proved from a frozen image
//! (§14: 0 differing taps across repeated runs).

use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use crate::gemma::{rope_freqs, GemmaModel};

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

// ---------------- host side ----------------
// STATE word offsets (mirror the WGSL constants above).
const SX: u32 = 0;
const SNORMS: u32 = 96128;
const SONORM: u32 = 882560;
const SFREQ: u32 = 886400;
const SLTAB: u32 = 886784;
const SHEAD: u32 = 887552;
const SRESULT: u32 = 1334096;
const SCTR: u32 = 77616;
const NORM_STRIDE: u32 = 16384;
const TOTAL: u32 = 45374304;
const KWORDS: u32 = 22020096;
const EPS: f32 = 1e-6;
const CHUNK_CAP: usize = 2_000_000_000;
/// Positions held in the loop's per-layer KV rings. Equal to
/// `gpu::ATTN_CAP`, the resident path's ring capacity.
pub const CAP: usize = 256;
// The compiled STATE layout's geometry (see geometry_ok).
const GEO_LAYERS: usize = 48;
const GEO_HIDDEN: usize = 3840;
const GEO_FFN: usize = 15360;
const GEO_HEADS: usize = 16;
const GEO_VOCAB_MAX: usize = 262144;
const GEO_WIN: usize = 1024;

fn layer_kvdim(m: &GemmaModel, l: usize) -> usize {
    m.cfg.kv_heads[l] * m.cfg.layer_head_dim(l)
}

fn f32_tensor(m: &GemmaModel, name: &str) -> Vec<f32> {
    m.tensor_bytes(name)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Whether `m` matches the geometry the loop's compiled STATE
/// layout implements. This is a property of the loop artifact, not
/// of one model file: any model with this geometry engages, any
/// other declines to the resident path. Only called on a loaded
/// model (whose block tensors are known to exist).
pub fn geometry_ok(m: &GemmaModel) -> bool {
    let cfg = &m.cfg;
    if cfg.layers != GEO_LAYERS || cfg.hidden != GEO_HIDDEN || cfg.ffn != GEO_FFN {
        return false;
    }
    if cfg.heads != GEO_HEADS || cfg.vocab > GEO_VOCAB_MAX || cfg.sliding_window != GEO_WIN {
        return false;
    }
    if (cfg.rms_eps - EPS).abs() > 1e-7 || (cfg.rope_theta_swa - 10000.0).abs() > 1e-3 {
        return false;
    }
    // Per-layer ring totals must reproduce the layout's KWORDS, and
    // every tensor the kernels consume must carry the dtype they
    // implement (block tensors Q4_0, token_embd Q6_K, norms F32).
    let mut kring_total: u32 = 0;
    let mut chunk_lens: Vec<usize> = Vec::new();
    let mut cur_len = 0usize;
    for l in 0..cfg.layers {
        let kvdim = layer_kvdim(m, l);
        if kvdim == 0 || cfg.layer_head_dim(l) > 512 {
            return false;
        }
        kring_total += (CAP * kvdim) as u32;
        let p = |s: &str| format!("blk.{l}.{s}");
        for n in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "layer_output_scale.weight",
        ] {
            if m.tensor_info(&p(n)).dtype != 0 {
                return false;
            }
        }
        let mut names: Vec<String> = vec![p("attn_q.weight"), p("attn_k.weight")];
        if cfg.is_swa(l) {
            names.push(p("attn_v.weight"));
        }
        names.push(p("attn_output.weight"));
        names.push(p("ffn_down.weight"));
        names.push(p("ffn_gate.weight"));
        names.push(p("ffn_up.weight"));
        let mut layer_bytes = 0usize;
        for n in &names {
            if m.tensor_info(n).dtype != 2 {
                return false;
            }
            layer_bytes += m.tensor_bytes(n).len();
        }
        if layer_bytes >= CHUNK_CAP {
            return false;
        }
        if cur_len > 0 && cur_len + layer_bytes > CHUNK_CAP {
            chunk_lens.push(cur_len);
            cur_len = 0;
        }
        cur_len += layer_bytes;
    }
    if kring_total != KWORDS {
        return false;
    }
    if m.tensor_info("token_embd.weight").dtype != 14 || m.tensor_info("output_norm.weight").dtype != 0 {
        return false;
    }
    if cur_len > 0 {
        chunk_lens.push(cur_len);
    }
    // The head tensor rides in the final chunk (or its own).
    let head_len = m.tensor_bytes("token_embd.weight").len();
    let last = chunk_lens.last().copied().unwrap_or(0);
    let n_chunks = if last > 0 && last + head_len > CHUNK_CAP {
        chunk_lens.len() + 1
    } else {
        chunk_lens.len().max(1)
    };
    n_chunks <= 4
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn setup() -> Option<Gpu> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok()?;
    let alim = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("megakernel"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits {
            max_buffer_size: alim.max_buffer_size,
            max_storage_buffer_binding_size: alim.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: alim.max_storage_buffers_per_shader_stage,
            ..wgpu::Limits::downlevel_defaults()
        },
        ..Default::default()
    }))
    .ok()?;
    device.on_uncaptured_error(std::sync::Arc::new(|e| {
        eprintln!("megakernel uncaptured error: {e}");
    }));
    Some(Gpu { device, queue })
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

/// A built megakernel session: the loop's device, pipelines, weight
/// chunks and STATE image, plus the token history the STATE rings
/// currently hold. See the module docs for the ownership and
/// rewind contract.
pub struct MegaSession {
    g: Gpu,
    pipe: wgpu::ComputePipeline,
    pipe_head: wgpu::ComputePipeline,
    bgs: Vec<wgpu::BindGroup>,
    _bufs: Vec<wgpu::Buffer>,
    _dummy: wgpu::Buffer,
    state: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    segments: Vec<(u32, u32, u32)>, // (chunk, l0, l1)
    head_chunk: u32,
    nwg: u32,
    /// Tokens fed to the loop, in order; the rings hold exactly
    /// these tokens' K/V at positions 0..history.len().
    pub history: Vec<u32>,
    /// Tokens recomputed after a global-barrier timeout (see
    /// feed()): the determinism guard's trip count.
    pub spinout_retries: u64,
}

impl MegaSession {
    /// Build a session for `m` (whose geometry `geometry_ok` has
    /// already accepted): plan the weight chunks, build the STATE
    /// image on host, upload. Returns None on any failure instead
    /// of panicking — the engine falls back to the resident path.
    pub fn build(m: &GemmaModel) -> Option<MegaSession> {
        let g = setup()?;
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
        // ---- PASS 1: plan chunks, build the STATE image ----
        let mut img = vec![0u32; TOTAL as usize];
        let put = |img: &mut Vec<u32>, base: u32, v: &[f32]| {
            for (i, x) in v.iter().enumerate() {
                img[(base as usize) + i] = x.to_bits();
            }
        };
        let swa_freqs = rope_freqs(10000.0, 256);
        let glob_freqs = m.global_rope_freqs();
        put(&mut img, SFREQ, &swa_freqs);
        put(&mut img, SFREQ + 128, &glob_freqs);
        put(&mut img, SONORM, &f32_tensor(m, "output_norm.weight"));
        let mut chunk_names: Vec<Vec<String>> = Vec::new();
        let mut cur_names: Vec<String> = Vec::new();
        let mut cur_len = 0usize;
        let mut ltab_entries: Vec<[u32; 16]> = Vec::new();
        let mut kring_off = 0u32;
        let mut vring_off = 0u32;
        for l in 0..GEO_LAYERS {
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
                let mut v = vec![p("attn_q.weight"), p("attn_k.weight")];
                if swa {
                    v.push(p("attn_v.weight"));
                }
                v.push(p("attn_output.weight"));
                v.push(p("ffn_down.weight"));
                v.push(p("ffn_gate.weight"));
                v.push(p("ffn_up.weight"));
                v
            };
            let layer_bytes: usize = names.iter().map(|n| m.tensor_bytes(n).len()).sum();
            if layer_bytes >= CHUNK_CAP {
                return None;
            }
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
            // offs order: q, k, [v], o, down, gate, up
            let (wq, wk) = (offs[0], offs[1]);
            let (wv, wo, wd, wg_, wu) = if swa {
                (offs[2], offs[3], offs[4], offs[5], offs[6])
            } else {
                (wk, offs[2], offs[3], offs[4], offs[5])
            };
            ltab_entries.push([
                ck, wq, wk, wv, wo, wd, wg_, wu, hd, kvh, kvdim,
                if swa { 1 } else { 0 },
                los.to_bits(), kring_off, vring_off, 0,
            ]);
            kring_off += (CAP as u32) * kvdim;
            vring_off += (CAP as u32) * kvdim;
        }
        if kring_off != KWORDS || vring_off != KWORDS {
            return None;
        }
        for (l, ent) in ltab_entries.iter().enumerate() {
            let e = SLTAB + (l as u32) * 16;
            img[e as usize..e as usize + 16].copy_from_slice(ent);
        }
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
        if chunk_names.len() > 4 {
            return None;
        }
        let head_chunk = img[SHEAD as usize];
        // ---- PASS 2: materialize + upload one chunk at a time ----
        let mut bufs: Vec<wgpu::Buffer> = Vec::new();
        for names in chunk_names.iter() {
            let total: usize = names.iter().map(|n| m.tensor_bytes(n).len()).sum();
            let mut bytes: Vec<u8> = Vec::with_capacity(total);
            for n in names {
                bytes.extend_from_slice(m.tensor_bytes(n));
            }
            let b = sbuf(&g, bytes.len() as u64, wgpu::BufferUsages::COPY_DST);
            // Slice the upload into 256 MB writes, draining after
            // each (the RADV submission ceiling documented in §14:
            // cumulative BOs in one submission list are refused
            // between 7.65 GB proven OK and 8.16 GB proven ENOMEM).
            let mut off = 0usize;
            while off < bytes.len() {
                let end = (off + 256 * 1024 * 1024).min(bytes.len());
                g.queue.write_buffer(&b, off as u64, &bytes[off..end]);
                let enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                g.queue.submit(Some(enc.finish()));
                if !wait_done(&g, Duration::from_secs(180)) {
                    return None;
                }
                off = end;
            }
            bufs.push(b);
            drop(bytes);
        }
        let state = sbuf(&g, TOTAL as u64 * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        g.queue.write_buffer(&state, 0, &u32_bytes(&img));
        drop(img);
        // Drain the upload submissions BEFORE the first compute
        // submit (a merged 7 GB BO list is refused by RADV).
        {
            let enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            g.queue.submit(Some(enc.finish()));
            if !wait_done(&g, Duration::from_secs(180)) {
                return None;
            }
        }
        let params_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        while bufs.len() < 4 {
            bufs.push(sbuf(&g, 4, wgpu::BufferUsages::COPY_DST));
        }
        // One bind group per chunk: the segment's chunk sits at its
        // own slot, a 4-byte dummy at the others, so a submission's
        // BO list carries ~1 chunk, not the whole 7 GB stream.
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
        // segments: maximal same-chunk layer ranges
        let mut segments: Vec<(u32, u32, u32)> = Vec::new();
        for (l, ent) in ltab_entries.iter().enumerate() {
            if let Some(last) = segments.last_mut() {
                if last.0 == ent[0] && last.2 == l as u32 {
                    last.2 = (l + 1) as u32;
                    continue;
                }
            }
            segments.push((ent[0], l as u32, (l + 1) as u32));
        }
        Some(MegaSession {
            g,
            pipe,
            pipe_head,
            bgs,
            _bufs: bufs,
            _dummy: dummy,
            state,
            params_buf,
            segments,
            head_chunk,
            // Round 3 (2026-12-08): 24 workgroups. The
            // streaming-quantize register diet dropped the
            // loop shader's ACO allocation class enough that
            // a 24-WG grid (96 waves) is fully co-resident;
            // at the old class 16 WG was the ceiling and 32
            // still is out of reach (needs the <=64 class).
            // Proven on the gate vehicle: spinout=0 at the
            // production spin limit, taps in the established
            // noise class, ~15% faster than 16 WG.
            nwg: 24,
            history: Vec::new(),
            spinout_retries: 0,
        })
    }

    /// Drop the session's token history (the rings' contents become
    /// unreachable: the kernel only reads positions up to the
    /// current one, and every position is rewritten before it is
    /// read). The GPU buffers survive; the next feed restarts at
    /// position 0.
    pub fn invalidate(&mut self) {
        self.history.clear();
    }

    /// Rewind to the first `n` history tokens (a shared prefix).
    /// Exact under the CAP invariant: positions < n keep their
    /// K/V; positions >= n are re-fed (and rewritten) before any
    /// read can reach them.
    pub fn rewind(&mut self, n: usize) {
        self.history.truncate(n);
    }

    fn set_run(&self, l0: u32, l1: u32, do_head: u32, pos: usize) {
        let params: [u32; 12] = [
            self.nwg,
            pos as u32,
            GEO_WIN as i32 as u32,
            2_000_000,
            EPS.to_bits(),
            GEO_HIDDEN as u32,
            GEO_FFN as u32,
            CAP as u32,
            l0,
            l1,
            do_head,
            u32::MAX,
        ];
        self.g.queue.write_buffer(&self.params_buf, 0, &u32_bytes(&params));
    }

    fn dispatch(&self, pipe: &wgpu::ComputePipeline, bg_idx: u32) -> Option<()> {
        // Reset only the arrive/done counters. The timeout flag
        // (word 2) is cleared once per token in run_token, so a
        // barrier timeout in ANY of the token's dispatches is
        // still visible after the last one.
        self.g.queue.write_buffer(&self.state, SCTR as u64 * 4, &u32_bytes(&[0, 0]));
        let mut enc = self.g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.bgs[bg_idx as usize], &[]);
            pass.dispatch_workgroups(self.nwg, 1, 1);
        }
        self.g.queue.submit(Some(enc.finish()));
        if !wait_done(&self.g, Duration::from_secs(120)) {
            return None;
        }
        Some(())
    }

    /// Run one token at the current position; returns whether
    /// any dispatch's global barrier timed out (the kernel stores
    /// 1 at SCTR+2 and proceeds, which can perturb one f32
    /// accumulation enough to flip a near-tie argmax).
    fn run_token(&self) -> Option<bool> {
        let pos = self.history.len();
        self.g.queue.write_buffer(&self.state, SCTR as u64 * 4, &u32_bytes(&[0, 0, 0]));
        for (ck, l0, l1) in &self.segments {
            self.set_run(*l0, *l1, 0, pos);
            self.dispatch(&self.pipe, *ck)?;
        }
        self.set_run(GEO_LAYERS as u32, GEO_LAYERS as u32, 1, pos);
        self.dispatch(&self.pipe_head, self.head_chunk)?;
        let ctr = readback(&self.g, &self.state, SCTR as u64 * 4, 12)?;
        Some(ctr[2] != 0)
    }

    /// Feed `token` at the next position; returns the in-kernel
    /// argmax prediction for the following token. On failure the
    /// session is invalidated and None is returned — the caller
    /// must not trust any partial state.
    ///
    /// Determinism guard: if any of the token's dispatches hit a
    /// global-barrier timeout, the token is recomputed from the
    /// same inputs (feed is idempotent per position: the loop is
    /// stateless across tokens except the rings, and this
    /// position's slots are rewritten wholesale by the retry).
    /// Without this, a timed-out barrier lets a workgroup read a
    /// partially accumulated value, which flips near-tie argmax
    /// picks between otherwise identical runs (observed live:
    /// 1 flip in 6 identical serve generations). After 3 retries
    /// the result is accepted as-is: the perturbation class is a
    /// near-tie flip between plausible tokens, never garbage.
    pub fn feed(&mut self, m: &GemmaModel, token: u32) -> Option<u32> {
        if self.history.len() >= CAP {
            self.invalidate();
            return None;
        }
        let emb = m.embed_row(token);
        let scale = m.embed_scale();
        let mut x = vec![0u32; GEO_HIDDEN];
        for (i, v) in emb.iter().enumerate() {
            x[i] = (v * scale).to_bits();
        }
        let mut attempt = 0u32;
        loop {
            self.g.queue.write_buffer(&self.state, SX as u64 * 4, &u32_bytes(&x));
            let spinout = match self.run_token() {
                Some(s) => s,
                None => {
                    self.invalidate();
                    return None;
                }
            };
            if spinout && attempt < 3 {
                attempt += 1;
                self.spinout_retries += 1;
                if crate::gpu::debug() {
                    eprintln!(
                        "[mega] barrier timeout at pos {}; recomputing token (attempt {})",
                        self.history.len(),
                        attempt
                    );
                }
                continue;
            }
            let res = match readback(&self.g, &self.state, SRESULT as u64 * 4, 4) {
                Some(r) => r,
                None => {
                    // The loop consumed the token but the result is
                    // unreadable: history no longer describes the
                    // rings, so the session must not be trusted.
                    self.invalidate();
                    return None;
                }
            };
            self.history.push(token);
            return Some(res[0]);
        }
    }
}
