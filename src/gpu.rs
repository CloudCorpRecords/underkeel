//! wgpu (Vulkan) Q4_0 matvec backend — Phase 2 spike, feature `gpu`.
//!
//! Activated at runtime by UNDERKEEL_GPU=1. Weights upload once per tensor
//! into cached GPU buffers; per-tensor activation/output/readback buffers
//! and bind groups are cached too, so a dispatch costs one write_buffer of
//! the input, one submit, and one readback. Any failure returns None and
//! the caller falls back to the CPU path.
//!
//! Kernel shape mirrors the Metal Q4_0 kernel's math (same GGUF block
//! layout and dequant semantics as matvec_q4_0_row): one workgroup per
//! output row, 256 threads striding the row's 32-value blocks, shared
//! -memory tree reduction. Weight bytes are fetched as u32 words loaded
//! once per block into registers (v2 — the per-byte load version measured
//! ~4.6 GB/s; this is the fix).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const WGSL: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;

// v3 (step 2 reshape): no local arrays, no dynamic indexing. Each 18-byte
// block spans exactly 5 u32 words; the byte stream is the word stream
// rotated by sh (0 or 16 bits, since boff % 4 is 0 or 2). Rotated words
// live in registers; nibbles come out via unpack4xU8 with constant lanes.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.out_rows) { return; }
    let t = lid.x;
    var acc0 = 0.0;
    var acc1 = 0.0;
    let base = row * P.blocks;
    for (var b = t; b < P.blocks; b += 256u) {
        let blk = base + b;
        let boff = blk * 18u;
        let w0 = boff >> 2u;
        let v0 = W[w0];
        let v1 = W[w0 + 1u];
        let v2 = W[w0 + 2u];
        let v3 = W[w0 + 3u];
        let v4 = W[w0 + 4u];
        let sh = (boff & 3u) * 8u;
        var u0 = v0;
        var u1 = v1;
        var u2 = v2;
        var u3 = v3;
        var u4 = v4;
        if (sh == 16u) {
            u0 = (v0 >> 16u) | (v1 << 16u);
            u1 = (v1 >> 16u) | (v2 << 16u);
            u2 = (v2 >> 16u) | (v3 << 16u);
            u3 = (v3 >> 16u) | (v4 << 16u);
            u4 = v4 >> 16u;
        }
        let d = unpack2x16float(u0 & 0xffffu).x;
        let xb = b * 32u;
        var s = 0.0;
        // bytes 2,3 -> i = 0,1
        let p0 = unpack4xU8(u0 >> 16u);
        s += (f32(p0.x & 0xfu) - 8.0) * X[xb] + (f32(p0.x >> 4u) - 8.0) * X[xb + 16u];
        s += (f32(p0.y & 0xfu) - 8.0) * X[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * X[xb + 17u];
        // bytes 4..7 -> i = 2..5
        let p1 = unpack4xU8(u1);
        s += (f32(p1.x & 0xfu) - 8.0) * X[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * X[xb + 18u];
        s += (f32(p1.y & 0xfu) - 8.0) * X[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * X[xb + 19u];
        s += (f32(p1.z & 0xfu) - 8.0) * X[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * X[xb + 20u];
        s += (f32(p1.w & 0xfu) - 8.0) * X[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * X[xb + 21u];
        // bytes 8..11 -> i = 6..9
        let p2 = unpack4xU8(u2);
        s += (f32(p2.x & 0xfu) - 8.0) * X[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * X[xb + 22u];
        s += (f32(p2.y & 0xfu) - 8.0) * X[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * X[xb + 23u];
        s += (f32(p2.z & 0xfu) - 8.0) * X[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * X[xb + 24u];
        s += (f32(p2.w & 0xfu) - 8.0) * X[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * X[xb + 25u];
        // bytes 12..15 -> i = 10..13
        let p3 = unpack4xU8(u3);
        s += (f32(p3.x & 0xfu) - 8.0) * X[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * X[xb + 26u];
        s += (f32(p3.y & 0xfu) - 8.0) * X[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * X[xb + 27u];
        s += (f32(p3.z & 0xfu) - 8.0) * X[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * X[xb + 28u];
        s += (f32(p3.w & 0xfu) - 8.0) * X[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * X[xb + 29u];
        // bytes 16,17 -> i = 14,15
        let p4 = unpack4xU8(u4);
        s += (f32(p4.x & 0xfu) - 8.0) * X[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * X[xb + 30u];
        s += (f32(p4.y & 0xfu) - 8.0) * X[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * X[xb + 31u];
        if ((b & 1u) == 0u) { acc0 += d * s; } else { acc1 += d * s; }
    }
    partials[t] = acc0 + acc1;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (t < stride) { partials[t] += partials[t + stride]; }
        workgroupBarrier();
    }
    if (t == 0u) { Y[row] = partials[0]; }
}
"#;


// v4: v3 math with 64-thread workgroups. UNDERKEEL_GPU_Q4_WG=64 selects it.
const WGSL_WG64: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 64>;

// v3 (step 2 reshape): no local arrays, no dynamic indexing. Each 18-byte
// block spans exactly 5 u32 words; the byte stream is the word stream
// rotated by sh (0 or 16 bits, since boff % 4 is 0 or 2). Rotated words
// live in registers; nibbles come out via unpack4xU8 with constant lanes.
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.out_rows) { return; }
    let t = lid.x;
    var acc0 = 0.0;
    var acc1 = 0.0;
    let base = row * P.blocks;
    for (var b = t; b < P.blocks; b += 64u) {
        let blk = base + b;
        let boff = blk * 18u;
        let w0 = boff >> 2u;
        let v0 = W[w0];
        let v1 = W[w0 + 1u];
        let v2 = W[w0 + 2u];
        let v3 = W[w0 + 3u];
        let v4 = W[w0 + 4u];
        let sh = (boff & 3u) * 8u;
        var u0 = v0;
        var u1 = v1;
        var u2 = v2;
        var u3 = v3;
        var u4 = v4;
        if (sh == 16u) {
            u0 = (v0 >> 16u) | (v1 << 16u);
            u1 = (v1 >> 16u) | (v2 << 16u);
            u2 = (v2 >> 16u) | (v3 << 16u);
            u3 = (v3 >> 16u) | (v4 << 16u);
            u4 = v4 >> 16u;
        }
        let d = unpack2x16float(u0 & 0xffffu).x;
        let xb = b * 32u;
        var s = 0.0;
        // bytes 2,3 -> i = 0,1
        let p0 = unpack4xU8(u0 >> 16u);
        s += (f32(p0.x & 0xfu) - 8.0) * X[xb] + (f32(p0.x >> 4u) - 8.0) * X[xb + 16u];
        s += (f32(p0.y & 0xfu) - 8.0) * X[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * X[xb + 17u];
        // bytes 4..7 -> i = 2..5
        let p1 = unpack4xU8(u1);
        s += (f32(p1.x & 0xfu) - 8.0) * X[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * X[xb + 18u];
        s += (f32(p1.y & 0xfu) - 8.0) * X[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * X[xb + 19u];
        s += (f32(p1.z & 0xfu) - 8.0) * X[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * X[xb + 20u];
        s += (f32(p1.w & 0xfu) - 8.0) * X[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * X[xb + 21u];
        // bytes 8..11 -> i = 6..9
        let p2 = unpack4xU8(u2);
        s += (f32(p2.x & 0xfu) - 8.0) * X[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * X[xb + 22u];
        s += (f32(p2.y & 0xfu) - 8.0) * X[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * X[xb + 23u];
        s += (f32(p2.z & 0xfu) - 8.0) * X[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * X[xb + 24u];
        s += (f32(p2.w & 0xfu) - 8.0) * X[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * X[xb + 25u];
        // bytes 12..15 -> i = 10..13
        let p3 = unpack4xU8(u3);
        s += (f32(p3.x & 0xfu) - 8.0) * X[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * X[xb + 26u];
        s += (f32(p3.y & 0xfu) - 8.0) * X[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * X[xb + 27u];
        s += (f32(p3.z & 0xfu) - 8.0) * X[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * X[xb + 28u];
        s += (f32(p3.w & 0xfu) - 8.0) * X[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * X[xb + 29u];
        // bytes 16,17 -> i = 14,15
        let p4 = unpack4xU8(u4);
        s += (f32(p4.x & 0xfu) - 8.0) * X[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * X[xb + 30u];
        s += (f32(p4.y & 0xfu) - 8.0) * X[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * X[xb + 31u];
        if ((b & 1u) == 0u) { acc0 += d * s; } else { acc1 += d * s; }
    }
    partials[t] = acc0 + acc1;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (t < stride) { partials[t] += partials[t + stride]; }
        workgroupBarrier();
    }
    if (t == 0u) { Y[row] = partials[0]; }
}
"#;


// v5: warp-per-row. 8 warps per workgroup, each warp owns one row;
// lanes stride the row's blocks (about 4 each at inn=3840) and reduce
// through shared memory once per workgroup. UNDERKEEL_GPU_Q4_WARP=1.
const WGSL_WARP: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        for (var b = lane; b < P.blocks; b += 32u) {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            let xb = b * 32u;
            var s = 0.0;
            let p0 = unpack4xU8(u0 >> 16u);
            s += (f32(p0.x & 0xfu) - 8.0) * X[xb] + (f32(p0.x >> 4u) - 8.0) * X[xb + 16u];
            s += (f32(p0.y & 0xfu) - 8.0) * X[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * X[xb + 17u];
            let p1 = unpack4xU8(u1);
            s += (f32(p1.x & 0xfu) - 8.0) * X[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * X[xb + 18u];
            s += (f32(p1.y & 0xfu) - 8.0) * X[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * X[xb + 19u];
            s += (f32(p1.z & 0xfu) - 8.0) * X[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * X[xb + 20u];
            s += (f32(p1.w & 0xfu) - 8.0) * X[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * X[xb + 21u];
            let p2 = unpack4xU8(u2);
            s += (f32(p2.x & 0xfu) - 8.0) * X[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * X[xb + 22u];
            s += (f32(p2.y & 0xfu) - 8.0) * X[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * X[xb + 23u];
            s += (f32(p2.z & 0xfu) - 8.0) * X[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * X[xb + 24u];
            s += (f32(p2.w & 0xfu) - 8.0) * X[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * X[xb + 25u];
            let p3 = unpack4xU8(u3);
            s += (f32(p3.x & 0xfu) - 8.0) * X[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * X[xb + 26u];
            s += (f32(p3.y & 0xfu) - 8.0) * X[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * X[xb + 27u];
            s += (f32(p3.z & 0xfu) - 8.0) * X[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * X[xb + 28u];
            s += (f32(p3.w & 0xfu) - 8.0) * X[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * X[xb + 29u];
            let p4 = unpack4xU8(u4);
            s += (f32(p4.x & 0xfu) - 8.0) * X[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * X[xb + 30u];
            s += (f32(p4.y & 0xfu) - 8.0) * X[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * X[xb + 31u];
            acc += d * s;
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 32u; i++) {
            sum += partials[warp * 32u + i];
        }
        Y[row] = sum;
    }
}
"#;


// v6: 8 lanes per row (15 blocks/lane at inn=3840), 32 rows per workgroup.
// UNDERKEEL_GPU_Q4_TILE8=1 selects it.
const WGSL_TILE8: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        for (var b = lane; b < P.blocks; b += 8u) {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            let xb = b * 32u;
            var s0 = 0.0;
            var s1 = 0.0;
            var s2 = 0.0;
            var s3 = 0.0;
            let p0 = unpack4xU8(u0 >> 16u);
            s0 += (f32(p0.x & 0xfu) - 8.0) * X[xb] + (f32(p0.x >> 4u) - 8.0) * X[xb + 16u];
            s0 += (f32(p0.y & 0xfu) - 8.0) * X[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * X[xb + 17u];
            let p1 = unpack4xU8(u1);
            s1 += (f32(p1.x & 0xfu) - 8.0) * X[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * X[xb + 18u];
            s1 += (f32(p1.y & 0xfu) - 8.0) * X[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * X[xb + 19u];
            s1 += (f32(p1.z & 0xfu) - 8.0) * X[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * X[xb + 20u];
            s1 += (f32(p1.w & 0xfu) - 8.0) * X[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * X[xb + 21u];
            let p2 = unpack4xU8(u2);
            s2 += (f32(p2.x & 0xfu) - 8.0) * X[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * X[xb + 22u];
            s2 += (f32(p2.y & 0xfu) - 8.0) * X[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * X[xb + 23u];
            s2 += (f32(p2.z & 0xfu) - 8.0) * X[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * X[xb + 24u];
            s2 += (f32(p2.w & 0xfu) - 8.0) * X[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * X[xb + 25u];
            let p3 = unpack4xU8(u3);
            s3 += (f32(p3.x & 0xfu) - 8.0) * X[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * X[xb + 26u];
            s3 += (f32(p3.y & 0xfu) - 8.0) * X[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * X[xb + 27u];
            s3 += (f32(p3.z & 0xfu) - 8.0) * X[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * X[xb + 28u];
            s3 += (f32(p3.w & 0xfu) - 8.0) * X[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * X[xb + 29u];
            let p4 = unpack4xU8(u4);
            s0 += (f32(p4.x & 0xfu) - 8.0) * X[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * X[xb + 30u];
            s0 += (f32(p4.y & 0xfu) - 8.0) * X[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * X[xb + 31u];
            acc += d * ((s0 + s1) + (s2 + s3));
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;



// v9: INT8 packed-dot Q4_0 kernel. Activations are quantized per 32-block
// on the CPU (same scheme as the CPU Q8 path: i8 + f32 scale) and uploaded
// packed as u32 words; weights stay Q4_0-packed and are repacked to i8
// bytes in registers, then dot4I8Packed does 4 MACs per instruction instead
// of per-nibble f32 convert+FMA. UNDERKEEL_GPU_Q4_I8=1 selects it.
const WGSL_I8: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

fn pk(a: u32, b: u32, c: u32, d: u32) -> u32 {
    return ((a - 8u) & 0xffu) | (((b - 8u) & 0xffu) << 8u) | (((c - 8u) & 0xffu) << 16u) | (((d - 8u) & 0xffu) << 24u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        for (var b = lane; b < P.blocks; b += 8u) {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            let p0 = unpack4xU8(u0 >> 16u);
            let p1 = unpack4xU8(u1);
            let p2 = unpack4xU8(u2);
            let p3 = unpack4xU8(u3);
            let p4 = unpack4xU8(u4);
            let xb = b * 8u;
            var idot = 0;
            idot += dot4I8Packed(pk(p0.x & 0xfu, p0.y & 0xfu, p1.x & 0xfu, p1.y & 0xfu), XQ[xb]);
            idot += dot4I8Packed(pk(p1.z & 0xfu, p1.w & 0xfu, p2.x & 0xfu, p2.y & 0xfu), XQ[xb + 1u]);
            idot += dot4I8Packed(pk(p2.z & 0xfu, p2.w & 0xfu, p3.x & 0xfu, p3.y & 0xfu), XQ[xb + 2u]);
            idot += dot4I8Packed(pk(p3.z & 0xfu, p3.w & 0xfu, p4.x & 0xfu, p4.y & 0xfu), XQ[xb + 3u]);
            idot += dot4I8Packed(pk(p0.x >> 4u, p0.y >> 4u, p1.x >> 4u, p1.y >> 4u), XQ[xb + 4u]);
            idot += dot4I8Packed(pk(p1.z >> 4u, p1.w >> 4u, p2.x >> 4u, p2.y >> 4u), XQ[xb + 5u]);
            idot += dot4I8Packed(pk(p2.z >> 4u, p2.w >> 4u, p3.x >> 4u, p3.y >> 4u), XQ[xb + 6u]);
            idot += dot4I8Packed(pk(p3.z >> 4u, p3.w >> 4u, p4.x >> 4u, p4.y >> 4u), XQ[xb + 7u]);
            acc += d * XS[b] * f32(idot);
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;

// v10: Q6_K lm_head with int8 packed dots. UNDERKEEL_GPU_Q6K_I8=1.
// Same activation Q8 packing as WGSL_I8 (per-32 scales in XS). Q6_K
// weights are exact in i8 (q-32 in [-32,31]); scales are per-16, so the
// work unit is one 16-element chunk (one scale group). Tile8 geometry.
const WGSL_Q6K_I8: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

fn byte_at(off: u32) -> u32 {
    return (W[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}
fn s8f(b: u32) -> f32 {
    let v = i32(b);
    return f32(select(v, v - 256, v >= 128));
}
fn bx(w0: u32, w1: u32, w2: u32, w3: u32, j: u32) -> u32 {
    var w = w0;
    if (j >= 12u) { w = w3; } else if (j >= 8u) { w = w2; } else if (j >= 4u) { w = w1; }
    return (w >> ((j & 3u) * 8u)) & 0xffu;
}
fn qb(qlb: u32, qhb: u32, hi: bool, sh: u32) -> u32 {
    var nib = qlb & 0xfu;
    if (hi) { nib = qlb >> 4u; }
    let q = nib | (((qhb >> sh) & 3u) << 4u);
    return (q - 32u) & 0xffu;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let chunks = P.blocks * 16u;
        let row_base = row * P.blocks * 210u;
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
            let hi = kk >= 2u;
            let sh = kk * 2u;
            // 16 bytes from ql_off / qh_off via 5-word loads + rotate
            // (byte offset mod 4 is 0 or 2 for Q6_K rows: stride 210).
            let aw = ql_off >> 2u;
            var a0 = W[aw]; var a1 = W[aw + 1u]; var a2 = W[aw + 2u]; var a3 = W[aw + 3u]; var a4 = W[aw + 4u];
            let bw = qh_off >> 2u;
            var e0 = W[bw]; var e1 = W[bw + 1u]; var e2 = W[bw + 2u]; var e3 = W[bw + 3u]; var e4 = W[bw + 4u];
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
                let j = g * 4u;
                var wp = qb(bx(a0, a1, a2, a3, j), bx(e0, e1, e2, e3, j), hi, sh);
                wp |= qb(bx(a0, a1, a2, a3, j + 1u), bx(e0, e1, e2, e3, j + 1u), hi, sh) << 8u;
                wp |= qb(bx(a0, a1, a2, a3, j + 2u), bx(e0, e1, e2, e3, j + 2u), hi, sh) << 16u;
                wp |= qb(bx(a0, a1, a2, a3, j + 3u), bx(e0, e1, e2, e3, j + 3u), hi, sh) << 24u;
                idot += dot4I8Packed(wp, XQ[b * 64u + s * 4u + g]);
            }
            let d = unpack2x16float(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
            acc += d * s8f(byte_at(base + 192u + s)) * XS[b * 8u + (s >> 1u)] * f32(idot);
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;

// v11: Q4_0 i8 fast-repack. The packed dot words are built with mask
// tricks instead of per-nibble pk(): for a u32 A holding 4 consecutive
// Q4 payload bytes, (A & 0x0f0f0f0f) is the 4 low-nibble weights as
// bytes and ((A >> 4) & 0x0f0f0f0f) the 4 high-nibble weights — raw
// values 0..15. The -8 offset of Q4_0 is applied ONCE per block in
// exact i32 from the per-16 activation sums, which live in XQ's tail
// region (word offset P.blocks*8 + 2b) because this device allows
// only 4 storage buffers per stage — no fifth binding exists.
// Every quantizer (CPU prep_i8, WGSL_ACT_V2, WGSL_Q8_V2) writes them.
// Integer-exact, so results are bit-identical to WGSL_I8.
// UNDERKEEL_GPU_Q4_I8_V2=1 selects it (requires Q4_I8).
const WGSL_I8_V2: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        for (var b = lane; b < P.blocks; b += 8u) {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            // 4-byte groups of the block's 16 Q4 payload bytes:
            // ga = payload bytes 0..3, gb = 4..7, gc = 8..11, ge = 12..15.
            let ga = (u0 >> 16u) | (u1 << 16u);
            let gb = (u1 >> 16u) | (u2 << 16u);
            let gc = (u2 >> 16u) | (u3 << 16u);
            let ge = (u3 >> 16u) | (u4 << 16u);
            let xb = b * 8u;
            var idot = 0;
            idot += dot4I8Packed(ga & 0x0f0f0f0fu, XQ[xb]);
            idot += dot4I8Packed(gb & 0x0f0f0f0fu, XQ[xb + 1u]);
            idot += dot4I8Packed(gc & 0x0f0f0f0fu, XQ[xb + 2u]);
            idot += dot4I8Packed(ge & 0x0f0f0f0fu, XQ[xb + 3u]);
            idot += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, XQ[xb + 4u]);
            idot += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, XQ[xb + 5u]);
            idot += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, XQ[xb + 6u]);
            idot += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, XQ[xb + 7u]);
            let sb = P.blocks * 8u + b * 2u;
            idot -= 8 * (bitcast<i32>(XQ[sb]) + bitcast<i32>(XQ[sb + 1u]));
            acc += d * XS[b] * f32(idot);
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;

// v11: Q6_K i8 fast-repack. Per 16-element chunk, the 4 packed dot
// words are built from whole ql/qh words: nib = (L & 0x0f0f0f0f) or
// ((L >> 4) & 0x0f0f0f0f) by half, hi bits = ((H >> sh) & 0x03030303)
// << 4 — raw q values 0..63 as bytes; the -32 offset is applied once
// per chunk in exact i32 from the per-16 activation sums in XQ's
// tail region (word offset P.blocks*64 + b*16 + s; the 4-storage-
// buffer stage limit leaves no room for a separate sums binding).
// Scale and d extraction is unchanged from WGSL_Q6K_I8.
// Bit-identical results. UNDERKEEL_GPU_Q6K_I8_V2=1 (requires Q6K_I8).
const WGSL_Q6K_I8_V2: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

fn byte_at(off: u32) -> u32 {
    return (W[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}
fn s8f(b: u32) -> f32 {
    let v = i32(b);
    return f32(select(v, v - 256, v >= 128));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let chunks = P.blocks * 16u;
        let row_base = row * P.blocks * 210u;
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
            let hi = kk >= 2u;
            let sh = kk * 2u;
            // 16 bytes from ql_off / qh_off via 5-word loads + rotate
            // (qh_off has the same mod-4 alignment as ql_off).
            let aw = ql_off >> 2u;
            var a0 = W[aw]; var a1 = W[aw + 1u]; var a2 = W[aw + 2u]; var a3 = W[aw + 3u]; var a4 = W[aw + 4u];
            let bw = qh_off >> 2u;
            var e0 = W[bw]; var e1 = W[bw + 1u]; var e2 = W[bw + 2u]; var e3 = W[bw + 3u]; var e4 = W[bw + 4u];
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
                if (hi) { nib = (lw >> 4u) & 0x0f0f0f0fu; }
                let wp = nib | (((hw >> sh) & 0x03030303u) << 4u);
                idot += dot4I8Packed(wp, XQ[b * 64u + s * 4u + g]);
            }
            idot -= 32 * bitcast<i32>(XQ[P.blocks * 64u + b * 16u + s]);
            let d = unpack2x16float(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
            acc += d * s8f(byte_at(base + 192u + s)) * XS[b * 8u + (s >> 1u)] * f32(idot);
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;


// v12: Q4_0 i8 two-block span. Same mask-trick repack and exact
// per-block sum correction as WGSL_I8_V2, but each lane loads a
// 36-byte span covering TWO consecutive blocks (9 words instead of
// 2x5 scalar loads) and block B's payload words fall out of the span
// verbatim (no funnel shifts). Per-block integer dots are identical
// to v2; only the f32 accumulation partition changes (a lane sums
// block pairs instead of an 8-stride). UNDERKEEL_GPU_Q4_I8_V3=1
// selects it (requires Q4_I8; sums written by the same quantizers).
// Round 7 (kernel-bandwidth pivot): Q4_0 i8 v4 — WGSL_I8_V2 with
// the block loop unrolled x2 (step 16, two independent block
// bodies in flight per lane). Every per-block operation and the
// f32 accumulation ORDER are unchanged from v2, so results are
// bit-identical; the unroll only doubles the independent load
// streams a lane keeps outstanding (latency hiding at the
// sustained ~1040 MHz core clock). UNDERKEEL_GPU_Q4_I8_V4=1.
const WGSL_I8_V4: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        for (var b = lane; b < P.blocks; b += 16u) {
            {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            // 4-byte groups of the block's 16 Q4 payload bytes:
            // ga = payload bytes 0..3, gb = 4..7, gc = 8..11, ge = 12..15.
            let ga = (u0 >> 16u) | (u1 << 16u);
            let gb = (u1 >> 16u) | (u2 << 16u);
            let gc = (u2 >> 16u) | (u3 << 16u);
            let ge = (u3 >> 16u) | (u4 << 16u);
            let xb = b * 8u;
            var idot = 0;
            idot += dot4I8Packed(ga & 0x0f0f0f0fu, XQ[xb]);
            idot += dot4I8Packed(gb & 0x0f0f0f0fu, XQ[xb + 1u]);
            idot += dot4I8Packed(gc & 0x0f0f0f0fu, XQ[xb + 2u]);
            idot += dot4I8Packed(ge & 0x0f0f0f0fu, XQ[xb + 3u]);
            idot += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, XQ[xb + 4u]);
            idot += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, XQ[xb + 5u]);
            idot += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, XQ[xb + 6u]);
            idot += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, XQ[xb + 7u]);
            let sb = P.blocks * 8u + b * 2u;
            idot -= 8 * (bitcast<i32>(XQ[sb]) + bitcast<i32>(XQ[sb + 1u]));
            acc += d * XS[b] * f32(idot);
            }
            if (b + 8u < P.blocks) {
                {
            let blk = base + b + 8u;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            // 4-byte groups of the block's 16 Q4 payload bytes:
            // ga = payload bytes 0..3, gb = 4..7, gc = 8..11, ge = 12..15.
            let ga = (u0 >> 16u) | (u1 << 16u);
            let gb = (u1 >> 16u) | (u2 << 16u);
            let gc = (u2 >> 16u) | (u3 << 16u);
            let ge = (u3 >> 16u) | (u4 << 16u);
            let xb = (b + 8u) * 8u;
            var idot = 0;
            idot += dot4I8Packed(ga & 0x0f0f0f0fu, XQ[xb]);
            idot += dot4I8Packed(gb & 0x0f0f0f0fu, XQ[xb + 1u]);
            idot += dot4I8Packed(gc & 0x0f0f0f0fu, XQ[xb + 2u]);
            idot += dot4I8Packed(ge & 0x0f0f0f0fu, XQ[xb + 3u]);
            idot += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, XQ[xb + 4u]);
            idot += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, XQ[xb + 5u]);
            idot += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, XQ[xb + 6u]);
            idot += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, XQ[xb + 7u]);
            let sb = P.blocks * 8u + (b + 8u) * 2u;
            idot -= 8 * (bitcast<i32>(XQ[sb]) + bitcast<i32>(XQ[sb + 1u]));
            acc += d * XS[b + 8u] * f32(idot);
                }
            }
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;

const WGSL_I8_V3: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        let pairs = (P.blocks + 1u) / 2u;
        for (var p = lane; p < pairs; p += 8u) {
            let b0 = p * 2u;
            let blk = base + b0;
            if (b0 + 1u < P.blocks) {
                let poff = blk * 18u;
                let w0 = poff >> 2u;
                var u0 = W[w0];
                var u1 = W[w0 + 1u];
                var u2 = W[w0 + 2u];
                var u3 = W[w0 + 3u];
                var u4 = W[w0 + 4u];
                var u5 = W[w0 + 5u];
                var u6 = W[w0 + 6u];
                var u7 = W[w0 + 7u];
                var u8 = W[w0 + 8u];
                if ((poff & 3u) == 2u) {
                    let v9 = W[w0 + 9u];
                    u0 = (u0 >> 16u) | (u1 << 16u);
                    u1 = (u1 >> 16u) | (u2 << 16u);
                    u2 = (u2 >> 16u) | (u3 << 16u);
                    u3 = (u3 >> 16u) | (u4 << 16u);
                    u4 = (u4 >> 16u) | (u5 << 16u);
                    u5 = (u5 >> 16u) | (u6 << 16u);
                    u6 = (u6 >> 16u) | (u7 << 16u);
                    u7 = (u7 >> 16u) | (u8 << 16u);
                    u8 = (u8 >> 16u) | (v9 << 16u);
                }
                // Block A: span bytes 0..17 (same extraction as v2).
                let da = unpack2x16float(u0 & 0xffffu).x;
                let ga = (u0 >> 16u) | (u1 << 16u);
                let gb = (u1 >> 16u) | (u2 << 16u);
                let gc = (u2 >> 16u) | (u3 << 16u);
                let ge = (u3 >> 16u) | (u4 << 16u);
                let xa = b0 * 8u;
                var ia = 0;
                ia += dot4I8Packed(ga & 0x0f0f0f0fu, XQ[xa]);
                ia += dot4I8Packed(gb & 0x0f0f0f0fu, XQ[xa + 1u]);
                ia += dot4I8Packed(gc & 0x0f0f0f0fu, XQ[xa + 2u]);
                ia += dot4I8Packed(ge & 0x0f0f0f0fu, XQ[xa + 3u]);
                ia += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, XQ[xa + 4u]);
                ia += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, XQ[xa + 5u]);
                ia += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, XQ[xa + 6u]);
                ia += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, XQ[xa + 7u]);
                let sa = P.blocks * 8u + b0 * 2u;
                ia -= 8 * (bitcast<i32>(XQ[sa]) + bitcast<i32>(XQ[sa + 1u]));
                acc += da * XS[b0] * f32(ia);
                // Block B: span bytes 18..35; d is u4's high half and
                // the payload words are u5..u8 verbatim.
                let db = unpack2x16float(u4 >> 16u).x;
                let xb = xa + 8u;
                var ib = 0;
                ib += dot4I8Packed(u5 & 0x0f0f0f0fu, XQ[xb]);
                ib += dot4I8Packed(u6 & 0x0f0f0f0fu, XQ[xb + 1u]);
                ib += dot4I8Packed(u7 & 0x0f0f0f0fu, XQ[xb + 2u]);
                ib += dot4I8Packed(u8 & 0x0f0f0f0fu, XQ[xb + 3u]);
                ib += dot4I8Packed((u5 >> 4u) & 0x0f0f0f0fu, XQ[xb + 4u]);
                ib += dot4I8Packed((u6 >> 4u) & 0x0f0f0f0fu, XQ[xb + 5u]);
                ib += dot4I8Packed((u7 >> 4u) & 0x0f0f0f0fu, XQ[xb + 6u]);
                ib += dot4I8Packed((u8 >> 4u) & 0x0f0f0f0fu, XQ[xb + 7u]);
                let sb = sa + 2u;
                ib -= 8 * (bitcast<i32>(XQ[sb]) + bitcast<i32>(XQ[sb + 1u]));
                acc += db * XS[b0 + 1u] * f32(ib);
            } else {
                // Odd tail block: the v2 single-block body for b0.
                let boff = blk * 18u;
                let w0 = boff >> 2u;
                let v0 = W[w0];
                let v1 = W[w0 + 1u];
                let v2 = W[w0 + 2u];
                let v3 = W[w0 + 3u];
                let v4 = W[w0 + 4u];
                let sh = (boff & 3u) * 8u;
                var u0 = v0;
                var u1 = v1;
                var u2 = v2;
                var u3 = v3;
                var u4 = v4;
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
                let xb = b0 * 8u;
                var idot = 0;
                idot += dot4I8Packed(ga & 0x0f0f0f0fu, XQ[xb]);
                idot += dot4I8Packed(gb & 0x0f0f0f0fu, XQ[xb + 1u]);
                idot += dot4I8Packed(gc & 0x0f0f0f0fu, XQ[xb + 2u]);
                idot += dot4I8Packed(ge & 0x0f0f0f0fu, XQ[xb + 3u]);
                idot += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, XQ[xb + 4u]);
                idot += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, XQ[xb + 5u]);
                idot += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, XQ[xb + 6u]);
                idot += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, XQ[xb + 7u]);
                let sb = P.blocks * 8u + b0 * 2u;
                idot -= 8 * (bitcast<i32>(XQ[sb]) + bitcast<i32>(XQ[sb + 1u]));
                acc += d * XS[b0] * f32(idot);
            }
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;

// v12: Q6_K i8 with per-block scale/d hoisting. v2 re-fetched d
// (2 byte_at global loads) and the chunk's scale byte (1 byte_at
// load) for EVERY 16-element chunk, though d is per-256-block and
// the 16 scale bytes sit in 4-5 consecutive words. v3 iterates
// block-major (each lane still visits its chunks in exactly v2's
// order: block b ascending, s = lane then lane+8), hoists d once
// per block, and caches the scale window in registers; the scale
// byte is extracted from the cache. Arithmetic per chunk is
// unchanged, so results are bit-identical to WGSL_Q6K_I8_V2.
// UNDERKEEL_GPU_Q6K_I8_V3=1 selects it (requires Q6K_I8).
const WGSL_Q6K_I8_V3: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> XS: array<f32>;
var<workgroup> partials: array<f32, 256>;

fn byte_at(off: u32) -> u32 {
    return (W[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}
fn s8f(b: u32) -> f32 {
    let v = i32(b);
    return f32(select(v, v - 256, v >= 128));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let row_base = row * P.blocks * 210u;
        for (var b = 0u; b < P.blocks; b++) {
            let base = row_base + b * 210u;
            let d = unpack2x16float(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
            let soff = base + 192u;
            let sw0 = soff >> 2u;
            let shb = soff & 3u;
            var scw: array<u32, 5>;
            for (var i = 0u; i < 5u; i++) {
                scw[i] = W[sw0 + i];
            }
            for (var h2 = 0u; h2 < 2u; h2++) {
                let s = lane + h2 * 8u;
                let h = s >> 3u;
                let sl = s & 7u;
                let kk = sl >> 1u;
                let l0 = (sl & 1u) * 16u;
                let ql_off = base + h * 64u + (kk & 1u) * 32u + l0;
                let qh_off = base + 128u + h * 32u + l0;
                let hi = kk >= 2u;
                let sh = kk * 2u;
                let aw = ql_off >> 2u;
                var a0 = W[aw]; var a1 = W[aw + 1u]; var a2 = W[aw + 2u]; var a3 = W[aw + 3u]; var a4 = W[aw + 4u];
                let bw = qh_off >> 2u;
                var e0 = W[bw]; var e1 = W[bw + 1u]; var e2 = W[bw + 2u]; var e3 = W[bw + 3u]; var e4 = W[bw + 4u];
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
                    if (hi) { nib = (lw >> 4u) & 0x0f0f0f0fu; }
                    let wp = nib | (((hw >> sh) & 0x03030303u) << 4u);
                    idot += dot4I8Packed(wp, XQ[b * 64u + s * 4u + g]);
                }
                idot -= 32 * bitcast<i32>(XQ[P.blocks * 64u + b * 16u + s]);
                let pos = shb + s;
                let scb = (scw[pos >> 2u] >> ((pos & 3u) * 8u)) & 0xffu;
                acc += d * s8f(scb) * XS[b * 8u + (s >> 1u)] * f32(idot);
            }
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;

// v7: tile8 + X staged in shared memory (chunked). UNDERKEEL_GPU_Q4_TILE8X=1.
const WGSL_TILE8X: &str = r#"struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;
var<workgroup> xs: array<f32, 3840>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
    let base = row * P.blocks;
    for (var chunk = 0u; chunk < P.blocks; chunk += 120u) {
        let cend = min(chunk + 120u, P.blocks);
        for (var i = t; i < (cend - chunk) * 32u; i += 256u) {
            xs[i] = X[chunk * 32u + i];
        }
        workgroupBarrier();
        if (row < P.out_rows) {
        for (var b = chunk + lane; b < cend; b += 8u) {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            let xb = (b - chunk) * 32u;
            var s = 0.0;
            let p0 = unpack4xU8(u0 >> 16u);
            s += (f32(p0.x & 0xfu) - 8.0) * xs[xb] + (f32(p0.x >> 4u) - 8.0) * xs[xb + 16u];
            s += (f32(p0.y & 0xfu) - 8.0) * xs[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * xs[xb + 17u];
            let p1 = unpack4xU8(u1);
            s += (f32(p1.x & 0xfu) - 8.0) * xs[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * xs[xb + 18u];
            s += (f32(p1.y & 0xfu) - 8.0) * xs[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * xs[xb + 19u];
            s += (f32(p1.z & 0xfu) - 8.0) * xs[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * xs[xb + 20u];
            s += (f32(p1.w & 0xfu) - 8.0) * xs[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * xs[xb + 21u];
            let p2 = unpack4xU8(u2);
            s += (f32(p2.x & 0xfu) - 8.0) * xs[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * xs[xb + 22u];
            s += (f32(p2.y & 0xfu) - 8.0) * xs[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * xs[xb + 23u];
            s += (f32(p2.z & 0xfu) - 8.0) * xs[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * xs[xb + 24u];
            s += (f32(p2.w & 0xfu) - 8.0) * xs[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * xs[xb + 25u];
            let p3 = unpack4xU8(u3);
            s += (f32(p3.x & 0xfu) - 8.0) * xs[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * xs[xb + 26u];
            s += (f32(p3.y & 0xfu) - 8.0) * xs[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * xs[xb + 27u];
            s += (f32(p3.z & 0xfu) - 8.0) * xs[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * xs[xb + 28u];
            s += (f32(p3.w & 0xfu) - 8.0) * xs[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * xs[xb + 29u];
            let p4 = unpack4xU8(u4);
            s += (f32(p4.x & 0xfu) - 8.0) * xs[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * xs[xb + 30u];
            s += (f32(p4.y & 0xfu) - 8.0) * xs[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * xs[xb + 31u];
            acc += d * s;
        }
        }
        workgroupBarrier();
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;


// v8: tile8 + split sums + cross-block prefetch. UNDERKEEL_GPU_Q4_PF=1.
const WGSL_PF: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = (wg.x + wg.y * 65535u) * 32u + warp;
    let t = lid.x;
    var acc = 0.0;
        let base = row * P.blocks;
        if (row < P.out_rows) {
            let b0 = lane;
            var cv0 = 0u; var cv1 = 0u; var cv2 = 0u; var cv3 = 0u; var cv4 = 0u;
            if (b0 < P.blocks) {
                let w0i = ((base + b0) * 18u) >> 2u;
                cv0 = W[w0i]; cv1 = W[w0i + 1u]; cv2 = W[w0i + 2u]; cv3 = W[w0i + 3u]; cv4 = W[w0i + 4u];
            }
            for (var b = lane; b < P.blocks; b += 8u) {
                var nv0 = 0u; var nv1 = 0u; var nv2 = 0u; var nv3 = 0u; var nv4 = 0u;
                let nb = b + 8u;
                if (nb < P.blocks) {
                    let w0n = ((base + nb) * 18u) >> 2u;
                    nv0 = W[w0n]; nv1 = W[w0n + 1u]; nv2 = W[w0n + 2u]; nv3 = W[w0n + 3u]; nv4 = W[w0n + 4u];
                }
            let blk = base + b;
            let boff = blk * 18u;
            let sh = (boff & 3u) * 8u;
            var u0 = cv0;
            var u1 = cv1;
            var u2 = cv2;
            var u3 = cv3;
            var u4 = cv4;
            if (sh == 16u) {
                u0 = (cv0 >> 16u) | (cv1 << 16u);
                u1 = (cv1 >> 16u) | (cv2 << 16u);
                u2 = (cv2 >> 16u) | (cv3 << 16u);
                u3 = (cv3 >> 16u) | (cv4 << 16u);
                u4 = cv4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            let xb = b * 32u;
            var s0 = 0.0;
            var s1 = 0.0;
            var s2 = 0.0;
            var s3 = 0.0;
            let p0 = unpack4xU8(u0 >> 16u);
            s0 += (f32(p0.x & 0xfu) - 8.0) * X[xb] + (f32(p0.x >> 4u) - 8.0) * X[xb + 16u];
            s0 += (f32(p0.y & 0xfu) - 8.0) * X[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * X[xb + 17u];
            let p1 = unpack4xU8(u1);
            s1 += (f32(p1.x & 0xfu) - 8.0) * X[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * X[xb + 18u];
            s1 += (f32(p1.y & 0xfu) - 8.0) * X[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * X[xb + 19u];
            s1 += (f32(p1.z & 0xfu) - 8.0) * X[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * X[xb + 20u];
            s1 += (f32(p1.w & 0xfu) - 8.0) * X[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * X[xb + 21u];
            let p2 = unpack4xU8(u2);
            s2 += (f32(p2.x & 0xfu) - 8.0) * X[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * X[xb + 22u];
            s2 += (f32(p2.y & 0xfu) - 8.0) * X[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * X[xb + 23u];
            s2 += (f32(p2.z & 0xfu) - 8.0) * X[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * X[xb + 24u];
            s2 += (f32(p2.w & 0xfu) - 8.0) * X[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * X[xb + 25u];
            let p3 = unpack4xU8(u3);
            s3 += (f32(p3.x & 0xfu) - 8.0) * X[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * X[xb + 26u];
            s3 += (f32(p3.y & 0xfu) - 8.0) * X[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * X[xb + 27u];
            s3 += (f32(p3.z & 0xfu) - 8.0) * X[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * X[xb + 28u];
            s3 += (f32(p3.w & 0xfu) - 8.0) * X[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * X[xb + 29u];
            let p4 = unpack4xU8(u4);
            s0 += (f32(p4.x & 0xfu) - 8.0) * X[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * X[xb + 30u];
            s0 += (f32(p4.y & 0xfu) - 8.0) * X[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * X[xb + 31u];
            acc += d * ((s0 + s1) + (s2 + s3));
                cv0 = nv0; cv1 = nv1; cv2 = nv2; cv3 = nv3; cv4 = nv4;
            }
        }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        Y[row] = sum;
    }
}
"#;


// Step 5 matmul: tile8 geometry with a token dimension. One workgroup =
// one row x 32 token slots; weights stream once per row for all tokens.
// X is token-major (ntok x inn), Y is token-major (ntok x out), ntok in P._pad.
const WGSL_MM: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x >> 3u;
    let lane = lid.x & 7u;
    let row = wg.x + wg.y * 65535u;
    let t = lid.x;
    var acc = 0.0;
    if (row < P.out_rows) {
        let base = row * P.blocks;
        for (var b = lane; b < P.blocks; b += 8u) {
            let blk = base + b;
            let boff = blk * 18u;
            let w0 = boff >> 2u;
            let v0 = W[w0];
            let v1 = W[w0 + 1u];
            let v2 = W[w0 + 2u];
            let v3 = W[w0 + 3u];
            let v4 = W[w0 + 4u];
            let sh = (boff & 3u) * 8u;
            var u0 = v0;
            var u1 = v1;
            var u2 = v2;
            var u3 = v3;
            var u4 = v4;
            if (sh == 16u) {
                u0 = (v0 >> 16u) | (v1 << 16u);
                u1 = (v1 >> 16u) | (v2 << 16u);
                u2 = (v2 >> 16u) | (v3 << 16u);
                u3 = (v3 >> 16u) | (v4 << 16u);
                u4 = v4 >> 16u;
            }
            let d = unpack2x16float(u0 & 0xffffu).x;
            let xb = warp * P.inn + b * 32u;
            var s0 = 0.0;
            var s1 = 0.0;
            var s2 = 0.0;
            var s3 = 0.0;
            let p0 = unpack4xU8(u0 >> 16u);
            s0 += (f32(p0.x & 0xfu) - 8.0) * X[xb] + (f32(p0.x >> 4u) - 8.0) * X[xb + 16u];
            s0 += (f32(p0.y & 0xfu) - 8.0) * X[xb + 1u] + (f32(p0.y >> 4u) - 8.0) * X[xb + 17u];
            let p1 = unpack4xU8(u1);
            s1 += (f32(p1.x & 0xfu) - 8.0) * X[xb + 2u] + (f32(p1.x >> 4u) - 8.0) * X[xb + 18u];
            s1 += (f32(p1.y & 0xfu) - 8.0) * X[xb + 3u] + (f32(p1.y >> 4u) - 8.0) * X[xb + 19u];
            s1 += (f32(p1.z & 0xfu) - 8.0) * X[xb + 4u] + (f32(p1.z >> 4u) - 8.0) * X[xb + 20u];
            s1 += (f32(p1.w & 0xfu) - 8.0) * X[xb + 5u] + (f32(p1.w >> 4u) - 8.0) * X[xb + 21u];
            let p2 = unpack4xU8(u2);
            s2 += (f32(p2.x & 0xfu) - 8.0) * X[xb + 6u] + (f32(p2.x >> 4u) - 8.0) * X[xb + 22u];
            s2 += (f32(p2.y & 0xfu) - 8.0) * X[xb + 7u] + (f32(p2.y >> 4u) - 8.0) * X[xb + 23u];
            s2 += (f32(p2.z & 0xfu) - 8.0) * X[xb + 8u] + (f32(p2.z >> 4u) - 8.0) * X[xb + 24u];
            s2 += (f32(p2.w & 0xfu) - 8.0) * X[xb + 9u] + (f32(p2.w >> 4u) - 8.0) * X[xb + 25u];
            let p3 = unpack4xU8(u3);
            s3 += (f32(p3.x & 0xfu) - 8.0) * X[xb + 10u] + (f32(p3.x >> 4u) - 8.0) * X[xb + 26u];
            s3 += (f32(p3.y & 0xfu) - 8.0) * X[xb + 11u] + (f32(p3.y >> 4u) - 8.0) * X[xb + 27u];
            s3 += (f32(p3.z & 0xfu) - 8.0) * X[xb + 12u] + (f32(p3.z >> 4u) - 8.0) * X[xb + 28u];
            s3 += (f32(p3.w & 0xfu) - 8.0) * X[xb + 13u] + (f32(p3.w >> 4u) - 8.0) * X[xb + 29u];
            let p4 = unpack4xU8(u4);
            s0 += (f32(p4.x & 0xfu) - 8.0) * X[xb + 14u] + (f32(p4.x >> 4u) - 8.0) * X[xb + 30u];
            s0 += (f32(p4.y & 0xfu) - 8.0) * X[xb + 15u] + (f32(p4.y >> 4u) - 8.0) * X[xb + 31u];
            acc += d * ((s0 + s1) + (s2 + s3));
        }
    }
    partials[t] = acc;
    workgroupBarrier();
    if (lane == 0u && row < P.out_rows) {
        var sum = 0.0;
        for (var i = 0u; i < 8u; i++) {
            sum += partials[warp * 8u + i];
        }
        if (warp < P._pad) { Y[warp * P.out_rows + row] = sum; }
    }
}
"#;


/// Whole-token fusion step (Deck Step 9): FFN activation + Q8 quantize.
/// Reads gate/up matvec outputs from their per-tensor y buffers and writes
/// the activated vector either as packed Q8 (mode 0, into the shared
/// xq/xs buffers the i8 matvec kernels read) or as f32 (mode 1, into the
/// shared x buffer). One workgroup per 32-element block; the gelu formula
/// and the Q8 scheme mirror gemma::gelu_tanh and quantize_q8_packed
/// exactly (round-half-away-from-zero included).
const WGSL_ACT: &str = r#"
struct AParams { n: u32, mode: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> XQ: array<u32>;
@group(0) @binding(3) var<storage, read_write> XS: array<f32>;
@group(0) @binding(4) var<uniform> AP: AParams;
var<workgroup> qs: array<i32, 32>;
var<workgroup> sh: array<f32, 32>;
fn gelu_tanh_w(g: f32) -> f32 {
    return 0.5 * g * (1.0 + tanh(0.7978846 * (g + 0.044715 * g * g * g)));
}
fn raway(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let j = lid.x;
    let idx = b * 32u + j;
    if (idx >= AP.n) { return; }
    let a = gelu_tanh_w(G[idx]) * U[idx];
    sh[j] = abs(a);
    workgroupBarrier();
    if (j == 0u) {
        var m = 0.0;
        for (var t = 0u; t < 32u; t++) { m = max(m, sh[t]); }
        sh[0] = m / 127.0;
        XS[b] = sh[0];
    }
    workgroupBarrier();
    let d = sh[0];
    var q = 0;
    if (d != 0.0) { q = i32(clamp(raway(a * (1.0 / d)), -127.0, 127.0)); }
    qs[j] = q;
    workgroupBarrier();
    if (j % 4u == 0u) {
        var w = 0u;
        for (var t = 0u; t < 4u; t++) { w |= u32(qs[j + t] & 0xff) << (8u * t); }
        XQ[b * 8u + j / 4u] = w;
    }
}
"#;

/// v11: WGSL_ACT + per-16 activation sums written into XQ's tail
/// region (word offset (n/32)*8 + 2b) for the v2 fast-repack matvec
/// kernels — the 4-storage-buffer stage limit forbids a sums binding.
/// Identical math to WGSL_ACT otherwise.
const WGSL_ACT_V2: &str = r#"
struct AParams { n: u32, mode: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> XQ: array<u32>;
@group(0) @binding(3) var<storage, read_write> XS: array<f32>;
@group(0) @binding(4) var<uniform> AP: AParams;
var<workgroup> qs: array<i32, 32>;
var<workgroup> sh: array<f32, 32>;
fn gelu_tanh_w(g: f32) -> f32 {
    return 0.5 * g * (1.0 + tanh(0.7978846 * (g + 0.044715 * g * g * g)));
}
fn raway(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let j = lid.x;
    let idx = b * 32u + j;
    if (idx >= AP.n) { return; }
    let a = gelu_tanh_w(G[idx]) * U[idx];
    sh[j] = abs(a);
    workgroupBarrier();
    if (j == 0u) {
        var m = 0.0;
        for (var t = 0u; t < 32u; t++) { m = max(m, sh[t]); }
        sh[0] = m / 127.0;
        XS[b] = sh[0];
    }
    workgroupBarrier();
    let d = sh[0];
    var q = 0;
    if (d != 0.0) { q = i32(clamp(raway(a * (1.0 / d)), -127.0, 127.0)); }
    qs[j] = q;
    workgroupBarrier();
    if (j % 4u == 0u) {
        var w = 0u;
        for (var t = 0u; t < 4u; t++) { w |= u32(qs[j + t] & 0xff) << (8u * t); }
        XQ[b * 8u + j / 4u] = w;
    }
    if (j == 0u) {
        var s0 = 0;
        var s1 = 0;
        for (var t = 0u; t < 16u; t++) { s0 += qs[t]; s1 += qs[t + 16u]; }
        let so = (AP.n / 32u) * 8u + b * 2u;
        XQ[so] = bitcast<u32>(s0);
        XQ[so + 1u] = bitcast<u32>(s1);
    }
}
"#;

/// Step 10: attention-chain prep for Q/K — per-head RMS norm with the
/// stored per-head weights + neox RoPE, in place. Mirrors
/// gemma::rms_norm (x * inv * w) and rope_apply_mode(.., "neox").
const WGSL_PREP_QK: &str = r#"
struct PParams { pos: u32, eps: f32, half: u32, hd: u32 };
@group(0) @binding(0) var<storage, read_write> D: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<uniform> PP: PParams;
var<workgroup> vals: array<f32, 512>;
var<workgroup> shinv: f32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let seg = wg.x;
    let t = lid.x;
    let hd = PP.hd;
    let base = seg * hd;
    for (var d = t; d < hd; d += 256u) { vals[d] = D[base + d]; }
    workgroupBarrier();
    if (t == 0u) {
        var ss = 0.0;
        for (var d = 0u; d < hd; d++) { ss += vals[d] * vals[d]; }
        shinv = 1.0 / sqrt(ss / f32(hd) + PP.eps);
    }
    workgroupBarrier();
    let inv = shinv;
    for (var d = t; d < hd; d += 256u) { vals[d] = vals[d] * inv * W[d]; }
    workgroupBarrier();
    let half = PP.half;
    for (var i = t; i < half; i += 256u) {
        let ang = f32(PP.pos) * F[i];
        let c = cos(ang);
        let s = sin(ang);
        let a = vals[i];
        let b = vals[i + half];
        vals[i] = a * c - b * s;
        vals[i + half] = a * s + b * c;
    }
    workgroupBarrier();
    for (var d = t; d < hd; d += 256u) { D[base + d] = vals[d]; }
}
"#;

/// Step 10: attention-chain prep for V — WEIGHTLESS per-head RMS norm,
/// in place (mirrors the weightless V norm in gemma::forward). Same
/// bind layout as WGSL_PREP_QK; W/F are bound to a dummy buffer.
const WGSL_PREP_V: &str = r#"
struct PParams { pos: u32, eps: f32, half: u32, hd: u32 };
@group(0) @binding(0) var<storage, read_write> D: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<uniform> PP: PParams;
var<workgroup> vals: array<f32, 512>;
var<workgroup> shinv: f32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let seg = wg.x;
    let t = lid.x;
    let hd = PP.hd;
    let base = seg * hd;
    for (var d = t; d < hd; d += 256u) { vals[d] = D[base + d]; }
    workgroupBarrier();
    if (t == 0u) {
        var ss = 0.0;
        for (var d = 0u; d < hd; d++) { ss += vals[d] * vals[d]; }
        shinv = 1.0 / sqrt(ss / f32(hd) + PP.eps);
    }
    workgroupBarrier();
    let inv = shinv;
    for (var d = t; d < hd; d += 256u) { vals[d] = vals[d] * inv; }
    workgroupBarrier();
    for (var d = t; d < hd; d += 256u) { D[base + d] = vals[d]; }
}
"#;

/// Step 10: single-token attention over the GPU-resident KV ring.
/// One workgroup per query head; thread-per-position scores (parallel),
/// single-thread softmax over the shared scores, thread-per-dim
/// accumulation. Scale is 1.0 and the sliding-window mask matches
/// gemma::forward (pi + win <= pos is excluded). The KV slot for
/// position pi is pi % cap; the caller guarantees npos <= cap (256),
/// so every live position is held exactly and one thread covers one
/// position.
const WGSL_ATTN: &str = r#"
struct AParams { heads: u32, kvh: u32, hd: u32, npos: u32, pos: u32, win: i32, group: u32, kv_dim: u32, cap: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> KC: array<f32>;
@group(0) @binding(2) var<storage, read> VC: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(4) var<uniform> AP: AParams;
var<workgroup> qv: array<f32, 512>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> shsum: f32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    if (h >= AP.heads) { return; }
    let t = lid.x;
    let hd = AP.hd;
    let kb = (h / AP.group) * hd;
    for (var d = t; d < hd; d += 256u) { qv[d] = Q[h * hd + d]; }
    workgroupBarrier();
    if (t < AP.npos) {
        let pi = t;
        var s = -1e30;
        let masked = AP.win >= 0 && pi + u32(AP.win) <= AP.pos;
        if (!masked) {
            var p = 0.0;
            let koff = (pi % AP.cap) * AP.kv_dim + kb;
            for (var d = 0u; d < hd; d++) { p += qv[d] * KC[koff + d]; }
            s = p;
        }
        sc[pi] = s;
    }
    workgroupBarrier();
    if (t == 0u) {
        var mx = -1e30;
        for (var pi = 0u; pi < AP.npos; pi++) { mx = max(mx, sc[pi]); }
        var sum = 0.0;
        for (var pi = 0u; pi < AP.npos; pi++) {
            if (sc[pi] <= -1e29) { sc[pi] = 0.0; }
            else { let w = exp(sc[pi] - mx); sc[pi] = w; sum += w; }
        }
        shsum = sum;
    }
    workgroupBarrier();
    let sum = shsum;
    for (var d = t; d < hd; d += 256u) {
        var acc = 0.0;
        for (var pi = 0u; pi < AP.npos; pi++) {
            let w = sc[pi];
            if (w == 0.0) { continue; }
            acc += w * VC[(pi % AP.cap) * AP.kv_dim + kb + d];
        }
        OUT[h * hd + d] = acc / sum;
    }
}
"#;

/// Step 10: Q8-quantize an f32 activation vector into the shared
/// packed-i8 buffers (mirrors quantize_q8_packed exactly, including
/// round-half-away-from-zero). Feeds the attention output into the
/// i8 o-projection matvec inside the same submit.
const WGSL_Q8: &str = r#"
struct QParams { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> IN: array<f32>;
@group(0) @binding(1) var<storage, read_write> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> XS: array<f32>;
@group(0) @binding(3) var<uniform> QP: QParams;
var<workgroup> qs: array<i32, 32>;
var<workgroup> sh: array<f32, 32>;
fn raway(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let j = lid.x;
    let idx = b * 32u + j;
    if (idx >= QP.n) { return; }
    let a = IN[idx];
    sh[j] = abs(a);
    workgroupBarrier();
    if (j == 0u) {
        var m = 0.0;
        for (var t = 0u; t < 32u; t++) { m = max(m, sh[t]); }
        sh[0] = m / 127.0;
        XS[b] = sh[0];
    }
    workgroupBarrier();
    let d = sh[0];
    var q = 0;
    if (d != 0.0) { q = i32(clamp(raway(a * (1.0 / d)), -127.0, 127.0)); }
    qs[j] = q;
    workgroupBarrier();
    if (j % 4u == 0u) {
        var w = 0u;
        for (var t = 0u; t < 4u; t++) { w |= u32(qs[j + t] & 0xff) << (8u * t); }
        XQ[b * 8u + j / 4u] = w;
    }
}
"#;

/// v11: WGSL_Q8 + per-16 activation sums written into XQ's tail
/// region (word offset (n/32)*8 + 2b) for the v2 fast-repack matvec
/// kernels — no room for a sums binding under the stage limit.
/// Identical math to WGSL_Q8 otherwise.
const WGSL_Q8_V2: &str = r#"
struct QParams { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> IN: array<f32>;
@group(0) @binding(1) var<storage, read_write> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> XS: array<f32>;
@group(0) @binding(3) var<uniform> QP: QParams;
var<workgroup> qs: array<i32, 32>;
var<workgroup> sh: array<f32, 32>;
fn raway(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let j = lid.x;
    let idx = b * 32u + j;
    if (idx >= QP.n) { return; }
    let a = IN[idx];
    sh[j] = abs(a);
    workgroupBarrier();
    if (j == 0u) {
        var m = 0.0;
        for (var t = 0u; t < 32u; t++) { m = max(m, sh[t]); }
        sh[0] = m / 127.0;
        XS[b] = sh[0];
    }
    workgroupBarrier();
    let d = sh[0];
    var q = 0;
    if (d != 0.0) { q = i32(clamp(raway(a * (1.0 / d)), -127.0, 127.0)); }
    qs[j] = q;
    workgroupBarrier();
    if (j % 4u == 0u) {
        var w = 0u;
        for (var t = 0u; t < 4u; t++) { w |= u32(qs[j + t] & 0xff) << (8u * t); }
        XQ[b * 8u + j / 4u] = w;
    }
    if (j == 0u) {
        var s0 = 0;
        var s1 = 0;
        for (var t = 0u; t < 16u; t++) { s0 += qs[t]; s1 += qs[t + 16u]; }
        let so = (QP.n / 32u) * 8u + b * 2u;
        XQ[so] = bitcast<u32>(s0);
        XQ[so + 1u] = bitcast<u32>(s1);
    }
}
"#;

/// Round 6: resident-layer RMS norm. One workgroup (256 threads)
/// reduces sum(x^2) through workgroup memory, then writes
/// B[i] = A[i] * inv * W[i], inv = 1/sqrt(mean(A^2) + eps) — the same
/// formula as gemma::rms_norm, but the reduction ORDER (per-thread
/// strided partials + tree reduction) differs from the CPU sequential
/// sum, so results differ from the CPU path at f32 rounding level.
/// Bindings: 0 = A (read), 1 = B (read_write), 2 = W (read),
/// 3 = params (uniform). The 4-binding stage limit is respected.
const WGSL_LRNORM: &str = r#"
struct LrParams { n: u32, eps: f32, scale: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<uniform> P: LrParams;
var<workgroup> sh: array<f32, 256>;
var<workgroup> shinv: f32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var s = 0.0;
    for (var i = t; i < P.n; i += 256u) { let v = A[i]; s += v * v; }
    sh[t] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (t < st) { sh[t] += sh[t + st]; }
        workgroupBarrier();
    }
    if (t == 0u) { shinv = 1.0 / sqrt(sh[0] / f32(P.n) + P.eps); }
    workgroupBarrier();
    let inv = shinv;
    for (var i = t; i < P.n; i += 256u) { B[i] = A[i] * inv * W[i]; }
}
"#;

/// Round 6: resident-layer normed residual add. Same reduction as
/// WGSL_LRNORM over the branch (binding 0), then
/// B[i] = (B[i] + A[i] * inv * W[i]) * P.scale — scale is 1.0 for the
/// attention add and the layer's los for the FFN add (los_mode "end"
/// placement: the scale multiplies the residual stream once, after
/// both branch adds; the attention add runs with scale 1.0 and the
/// FFN add applies los, which composes to exactly the CPU order).
const WGSL_LRADD: &str = r#"
struct LrParams { n: u32, eps: f32, scale: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<uniform> P: LrParams;
var<workgroup> sh: array<f32, 256>;
var<workgroup> shinv: f32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var s = 0.0;
    for (var i = t; i < P.n; i += 256u) { let v = A[i]; s += v * v; }
    sh[t] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (t < st) { sh[t] += sh[t + st]; }
        workgroupBarrier();
    }
    if (t == 0u) { shinv = 1.0 / sqrt(sh[0] / f32(P.n) + P.eps); }
    workgroupBarrier();
    let inv = shinv;
    for (var i = t; i < P.n; i += 256u) { B[i] = (B[i] + A[i] * inv * W[i]) * P.scale; }
}
"#;

const WGSL_ARGMAX1: &str = r#"
struct AmParams { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(1) var<storage, read_write> pval: array<f32>;
@group(0) @binding(2) var<storage, read_write> pidx: array<u32>;
@group(0) @binding(3) var<uniform> prm: AmParams;
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
fn better(v1: f32, i1: u32, v2: f32, i2: u32) -> bool {
    return v1 > v2 || (v1 == v2 && i1 > i2);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let base = wg.x * 2048u;
    var bv = bitcast<f32>(0xff800000u);
    var bi = 0u;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let i = base + k * 256u + t;
        if (i < prm.n) {
            let v = y[i];
            if (better(v, i, bv, bi)) { bv = v; bi = i; }
        }
    }
    sv[t] = bv; si[t] = bi;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            if (better(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        }
        workgroupBarrier();
    }
    if (t == 0u) { pval[wg.x] = sv[0]; pidx[wg.x] = si[0]; }
}
"#;

const WGSL_ARGMAX2: &str = r#"
struct AmParams { n: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> pval: array<f32>;
@group(0) @binding(1) var<storage, read> pidx: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<u32>;
@group(0) @binding(3) var<uniform> prm: AmParams;
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
fn better(v1: f32, i1: u32, v2: f32, i2: u32) -> bool {
    return v1 > v2 || (v1 == v2 && i1 > i2);
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var bv = bitcast<f32>(0xff800000u);
    var bi = 0u;
    if (t < prm.n) { bv = pval[t]; bi = pidx[t]; }
    sv[t] = bv; si[t] = bi;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            if (better(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        }
        workgroupBarrier();
    }
    if (t == 0u) { res[0] = bitcast<u32>(sv[0]); res[1] = si[0]; }
}
"#;

const WGSL_Q6K: &str = r#"
struct Params { blocks: u32, inn: u32, out_rows: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;

fn byte_at(off: u32) -> u32 {
    return (W[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}
fn s8(b: u32) -> f32 {
    let v = i32(b);
    return f32(select(v, v - 256, v >= 128));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.out_rows) { return; }
    let t = lid.x;
    let units = P.blocks * 64u;
    var acc = 0.0;
    let row_base = row * P.blocks * 210u;
    for (var u = t; u < units; u += 256u) {
        let b = u >> 6u;
        let rem = u & 63u;
        let h = rem >> 5u;
        let l = rem & 31u;
        let base = row_base + b * 210u;
        let ql_off = base + h * 64u;
        let qh_off = base + 128u + h * 32u;
        let sc_off = base + 192u + h * 8u;
        let is = l >> 4u;
        let d = unpack2x16float(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
        let d1 = d * s8(byte_at(sc_off + is));
        let d2 = d * s8(byte_at(sc_off + is + 2u));
        let d3 = d * s8(byte_at(sc_off + is + 4u));
        let d4 = d * s8(byte_at(sc_off + is + 6u));
        let ql0 = byte_at(ql_off + l);
        let ql1 = byte_at(ql_off + 32u + l);
        let qh = byte_at(qh_off + l);
        let q1 = f32(i32((ql0 & 0xfu) | ((qh & 3u) << 4u)) - 32);
        let q2 = f32(i32((ql1 & 0xfu) | (((qh >> 2u) & 3u) << 4u)) - 32);
        let q3 = f32(i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
        let q4 = f32(i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);
        let xb = b * 256u + h * 128u + l;
        acc += d1 * q1 * X[xb] + d2 * q2 * X[xb + 32u] + d3 * q3 * X[xb + 64u] + d4 * q4 * X[xb + 96u];
    }
    partials[t] = acc;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (t < stride) { partials[t] += partials[t + stride]; }
        workgroupBarrier();
    }
    if (t == 0u) { Y[row] = partials[0]; }
}
"#;

pub fn debug() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_DEBUG").map(|v| v == "1").unwrap_or(false))
}

pub fn q4_pf() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_PF").map(|v| v == "1").unwrap_or(false))
}

pub fn q4_tile8x() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_TILE8X").map(|v| v == "1").unwrap_or(false))
}

pub fn q4_tile8() -> bool {
    // Default ON since step 2 close-out: tile8 was the best measured Q4_0
    // shape (13.3 GB/s micro / 15.5 GB/s at 566MB, all-rows exact).
    // UNDERKEEL_GPU_Q4_TILE8=0 opts back into the v3 workgroup-per-row kernel.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_TILE8").map(|v| v != "0").unwrap_or(true))
}

pub fn q4_i8() -> bool {
    // INT8 packed-dot Q4_0 kernel (v9). Default ON since Deck A3
    // (the A2 full-config gate measured this configuration coherent
    // at 4.53 tok/s on the Deck): activation quantization changes
    // numerics (~0.4% per matvec, same trade as the CPU Q8 path).
    // UNDERKEEL_GPU_Q4_I8=0 opts back into the f32 kernel.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_I8").map(|v| v != "0").unwrap_or(true))
}

pub fn q6k_i8() -> bool {
    // INT8 packed-dot Q6_K kernel (v10) for the lm_head. Default ON
    // since Deck A3 (A2 full-config gate): activation quantization
    // changes numerics (~0.4% per matvec, same as the CPU Q8 path).
    // UNDERKEEL_GPU_Q6K_I8=0 opts back into the f32 kernel.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q6K_I8").map(|v| v != "0").unwrap_or(true))
}

pub fn q4_i8_v2() -> bool {
    // v11 fast-repack Q4_0 i8 kernel (mask-trick nibble expansion +
    // exact per-block activation-sum correction; bit-identical to
    // v9). Requires q4_i8() and the per-16 activation sums every
    // quantizer writes into XQ's tail region. Opt-in only:
    // UNDERKEEL_GPU_Q4_I8_V2=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_I8_V2").map(|v| v == "1").unwrap_or(false))
}

pub fn q6k_i8_v2() -> bool {
    // v11 fast-repack Q6_K i8 kernel (bit-identical to v10).
    // Requires q6k_i8(). Opt-in only: UNDERKEEL_GPU_Q6K_I8_V2=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q6K_I8_V2").map(|v| v == "1").unwrap_or(false))
}

pub fn q4_i8_v3() -> bool {
    // v12 two-block-span Q4_0 i8 kernel (per-block integer dots
    // identical to v11; f32 accumulation partition differs).
    // Requires q4_i8() and the same XQ-tail activation sums as v11
    // (the ACT/Q8 quantizer pipelines are selected on v2||v3).
    // Opt-in only: UNDERKEEL_GPU_Q4_I8_V3=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_I8_V3").map(|v| v == "1").unwrap_or(false))
}

pub fn q6k_i8_v3() -> bool {
    // v12 Q6_K i8 kernel with per-block scale/d hoisting
    // (bit-identical to v11). Requires q6k_i8(). Opt-in only:
    // UNDERKEEL_GPU_Q6K_I8_V3=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q6K_I8_V3").map(|v| v == "1").unwrap_or(false))
}

pub fn argmax_enabled() -> bool {
    // GPU argmax for the greedy lm_head (Deck Round 5): the head
    // matvec's logits stay on the GPU, a two-stage reduction reads
    // back only the winning index (8 bytes) instead of the full
    // 262144-f32 logits vector, and the CPU softcap + argmax scan
    // are skipped. Exact for greedy: the final softcap is monotonic,
    // so argmax(raw logits) == argmax(softcapped logits), and the
    // reduction compares the same f32 values the CPU scan would
    // (ties resolve to the LAST index, matching the max_by scan in
    // GemmaModel::forward_greedy). Default ON since Deck A3
    // (A2 full-config gate). UNDERKEEL_GPU_ARGMAX=0 opts out.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_ARGMAX").map(|v| v != "0").unwrap_or(true))
}

pub fn resident_enabled() -> bool {
    // GPU-resident layer loop (Deck Round 6): when a whole token is
    // eligible for both GPU chains, the residual stream stays in a GPU
    // buffer across all layers; the per-layer rms_norms, residual adds
    // and the los scale run as small GPU passes inside ONE submit per
    // layer, and the CPU does no scalar work (and no poll/readback)
    // between submits until the token ends. This removes the sync
    // pipeline starvation measured in Round 5 (GPU busy ~55%).
    // Default ON since Deck A3 (A2 full-config gate).
    // UNDERKEEL_GPU_RESIDENT=0 opts out.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_RESIDENT").map(|v| v != "0").unwrap_or(true))
}

/// True when the shared GpuMatvec device has been created in
/// this process — i.e. the engine's own GPU path has claimed the
/// GPU. Never initializes it. The megakernel session consults
/// this before building: one GPU weight tenant per process (see
/// engine.rs try_mega_gemma4 and §15 of the Deck Vulkan port
/// plan for the two-tenant device loss this prevents).
pub fn device_claimed() -> bool {
    GPU.get().is_some()
}

pub fn megakernel_enabled() -> bool {
    // Track B4 (Deck): the persistent megakernel as an engine serve
    // path for the Gemma family (src/megakernel.rs). Eligible
    // requests (greedy, geometry-matching, within the 256-position
    // ring) run the whole token in 5 dispatches instead of the
    // resident path's 49 submits. Default ON since the B4 gate
    // pass (2026-12-07, §15 of the Deck Vulkan port plan: serve
    // coherence exact, deterministic, 3-request + rewind proof,
    // 220-token inter-path agreement, decode 4.76 vs resident
    // 3.98 tok/s on the same request).
    // UNDERKEEL_GPU_MEGAKERNEL=0 opts out.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_MEGAKERNEL").map(|v| v != "0").unwrap_or(true))
}

pub fn r7_timing() -> bool {
    // Deck Round 7 stall-hunt instrumentation: per-token phase timing
    // for the resident path, printed from resident_end. Opt-in only:
    // UNDERKEEL_GPU_R7_TIMING=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_R7_TIMING").map(|v| v == "1").unwrap_or(false))
}

pub fn one_submit_enabled() -> bool {
    // Deck Round 7: one submit per token. Modifier of the Round 6
    // resident loop (UNDERKEEL_GPU_RESIDENT=1): all 48 layers record
    // into ONE command encoder submitted once at resident_end, using
    // per-layer param buffers. Opt-in only: UNDERKEEL_GPU_ONE_SUBMIT=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_ONE_SUBMIT").map(|v| v == "1").unwrap_or(false))
}

pub fn os_chunk() -> usize {
    // Deck Round 7: layers per submission in one-submit mode
    // (UNDERKEEL_GPU_OS_CHUNK, default 48 = whole token). RADV has a
    // command-submission memory ceiling; chunking trades a few
    // submits per token against staying under it.
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("UNDERKEEL_GPU_OS_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n >= 1).unwrap_or(48))
}

pub fn submitter_enabled() -> bool {
    // Deck Round 8: decoupled submitter thread for the resident
    // path. queue.submit() call time is 80-87% of the resident
    // token (Round 7): wgpu/RADV keeps few submissions in flight,
    // so back-to-back submits on the main thread block until
    // earlier work retires, and a late fence wake drains the queue
    // (the bimodal stall). With SUBMITTER=1 the main thread only
    // encodes (per-layer param buffers, as in one-submit mode) and
    // hands finished command buffers to a dedicated thread that
    // does nothing but recv -> submit, keeping the driver's
    // in-flight window fed with no encode work in the
    // wake -> submit latency. Modifier of the resident loop:
    // requires UNDERKEEL_GPU_RESIDENT=1 and is superseded by
    // ONE_SUBMIT if both are set. Opt-in only:
    // UNDERKEEL_GPU_SUBMITTER=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_SUBMITTER").map(|v| v == "1").unwrap_or(false))
}

pub fn q4_i8_v4() -> bool {
    // Deck Round 7: Q4_0 i8 v4 kernel (v2 unrolled x2). Requires
    // Q4_I8; the v2 quantizers must also run (they write the XQ tail
    // sums v4 reads), so selection sites test v2||v3||v4.
    // Opt-in only: UNDERKEEL_GPU_Q4_I8_V4=1.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_I8_V4").map(|v| v == "1").unwrap_or(false))
}

pub fn fuse_token() -> bool {
    // Whole-token submit fusion (Deck Step 9): the FFN chain
    // (gate/up -> gelu*up -> Q8 quantize -> down) runs as ONE submit.
    // The Q8 quantization mirrors the CPU path exactly; with Q4_I8
    // off the chain still fuses, writing f32 activations instead.
    // Default ON since Deck A3 (A2 gates). UNDERKEEL_GPU_FUSE_TOKEN=0
    // opts out.
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_FUSE_TOKEN").map(|v| v != "0").unwrap_or(true))
}

pub fn fuse_enabled() -> bool {
    enabled() && fuse_token()
}
/// Step 10: attention-chain fusion (QKV matvecs + GPU qk-norm/RoPE/
/// V-norm + GPU-resident KV + GPU attention + o projection in ONE
/// submit). Default ON since Deck A3 (opt out with
/// UNDERKEEL_GPU_FUSE_ATTN=0); the Round 1 FFN fusion is a
/// prerequisite in the target config but not required by this flag
/// itself.
pub fn attn_fuse_token() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_FUSE_ATTN").map(|v| v != "0").unwrap_or(true))
}

pub fn attn_fuse_enabled() -> bool {
    enabled() && attn_fuse_token()
}

/// Positions held exactly in the GPU-resident KV ring per layer.
/// Caches that outgrow it migrate back to the CPU cache (gemma.rs).
pub const ATTN_CAP: usize = 256;

/// Per-layer arguments for one fused attention step.
pub struct AttnArgs {
    pub cache_id: u64,
    pub layer: usize,
    pub heads: usize,
    pub kvh: usize,
    pub hd: usize,
    pub pos: usize,
    /// Sliding window for this layer, or -1 for global attention.
    pub win: i32,
    pub eps: f32,
    pub swa: bool,
}


pub fn q4_warp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_WARP").map(|v| v == "1").unwrap_or(false))
}

pub fn q4_wg64() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU_Q4_WG").map(|v| v == "64").unwrap_or(false))
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_GPU").map(|v| v == "1").unwrap_or(false))
}

struct TensorBufs {
    bg: wgpu::BindGroup,
    bg_i8: wgpu::BindGroup,
    wbuf: wgpu::Buffer,
    ybuf: wgpu::Buffer,
    rbuf: wgpu::Buffer,
    out: usize,
    pbuf: wgpu::Buffer,
}

/// Step 10: GPU-resident KV state for one layer. Buffers are allocated
/// once per layer and reused across caches; `owner` is the GemmaCache
/// id currently entitled to the contents and `filled` the number of
/// positions written contiguously from 0 by that owner. Positions are
/// always written before they are read, so a previous owner's stale
/// contents past `filled` are never observed.
struct AttnKv {
    kbuf: wgpu::Buffer,
    vbuf: wgpu::Buffer,
    filled: usize,
    owner: u64,
    kv_dim: usize,
    cap: usize,
    qnw: Option<wgpu::Buffer>,
    knw: Option<wgpu::Buffer>,
    bg_q: Option<wgpu::BindGroup>,
    bg_k: Option<wgpu::BindGroup>,
    bg_v: Option<wgpu::BindGroup>,
    bg_attn: Option<wgpu::BindGroup>,
    // Round 7 one-submit mode: parallel bind-group cache binding the
    // per-layer param buffers (os_params) instead of the shared ones.
    bg_q1: Option<wgpu::BindGroup>,
    bg_k1: Option<wgpu::BindGroup>,
    bg_v1: Option<wgpu::BindGroup>,
    bg_attn1: Option<wgpu::BindGroup>,
    bg_q8_1: Option<wgpu::BindGroup>,
}

/// Round 7: the four per-call param buffers a chain record writes via
/// queue.write_buffer. Legacy paths pass clones of the shared buffers;
/// one-submit mode passes the layer's own buffers so all 48 layers'
/// params can be queued before a single submit.
#[derive(Clone)]
struct ParamSet {
    prep: wgpu::Buffer,
    attn: wgpu::Buffer,
    q8: wgpu::Buffer,
    act: wgpu::Buffer,
}

/// Round 7: per-layer param buffers for one-submit mode (the four
/// chain params plus the two resident norm/add params).
struct OsParams {
    prep: wgpu::Buffer,
    attn: wgpu::Buffer,
    q8: wgpu::Buffer,
    act: wgpu::Buffer,
    lra: wgpu::Buffer,
    lrb: wgpu::Buffer,
}

/// Round 8: work items for the dedicated submitter thread.
/// Command buffers arrive fully encoded (per-layer param buffers
/// make them independent of main-thread program order); Flush is a
/// FIFO marker whose ack proves every prior buffer was submitted.
enum SubMsg {
    Cb(wgpu::CommandBuffer),
    Flush(std::sync::mpsc::Sender<()>),
}

struct GpuMatvec {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    pipeline_q6k: wgpu::ComputePipeline,
    pipeline_q6k_i8: wgpu::ComputePipeline,
    pipeline_q6k_i8_v2: wgpu::ComputePipeline,
    pipeline_q6k_i8_v3: wgpu::ComputePipeline,
    pipeline_wg64: wgpu::ComputePipeline,
    pipeline_warp: wgpu::ComputePipeline,
    pipeline_tile8: wgpu::ComputePipeline,
    pipeline_tile8x: wgpu::ComputePipeline,
    pipeline_pf: wgpu::ComputePipeline,
    pipeline_mm: wgpu::ComputePipeline,
    pipeline_i8: wgpu::ComputePipeline,
    pipeline_i8_v2: wgpu::ComputePipeline,
    pipeline_i8_v3: wgpu::ComputePipeline,
    pipeline_i8_v4: wgpu::ComputePipeline,
    pipeline_act: wgpu::ComputePipeline,
    pipeline_act_v2: wgpu::ComputePipeline,
    bgl_act: wgpu::BindGroupLayout,
    act_pbuf: wgpu::Buffer,
    pipeline_prep: wgpu::ComputePipeline,
    pipeline_prep_v: wgpu::ComputePipeline,
    pipeline_attn: wgpu::ComputePipeline,
    pipeline_q8: wgpu::ComputePipeline,
    pipeline_q8_v2: wgpu::ComputePipeline,
    bgl_prep: wgpu::BindGroupLayout,
    bgl_attn: wgpu::BindGroupLayout,
    bgl_q8: wgpu::BindGroupLayout,
    prep_pbuf: wgpu::Buffer,
    attn_pbuf: wgpu::Buffer,
    q8_pbuf: wgpu::Buffer,
    attn_dummy: wgpu::Buffer,
    attn_abuf: wgpu::Buffer,
    attn_vscratch: wgpu::Buffer,
    attn_fr_swa: Option<(usize, wgpu::Buffer)>,
    attn_fr_glob: Option<(usize, wgpu::Buffer)>,
    attn_bg_q8: Option<wgpu::BindGroup>,
    attn_dbuf: Option<(u64, wgpu::Buffer)>,
    attn_kv: HashMap<usize, AttnKv>,
    pipeline_am1: wgpu::ComputePipeline,
    pipeline_am2: wgpu::ComputePipeline,
    bgl_am1: wgpu::BindGroupLayout,
    am_pval: wgpu::Buffer,
    am_pidx: wgpu::Buffer,
    am_result: wgpu::Buffer,
    am_rbuf: wgpu::Buffer,
    am_pbuf_a: wgpu::Buffer,
    am_pbuf_b: wgpu::Buffer,
    am_bg2: wgpu::BindGroup,
    am_bg1: HashMap<String, wgpu::BindGroup>,

    pipeline_lr_norm: wgpu::ComputePipeline,
    pipeline_lr_add: wgpu::ComputePipeline,
    bgl_lr: wgpu::BindGroupLayout,
    lr_pbuf_a: wgpu::Buffer,
    lr_pbuf_b: wgpu::Buffer,
    lr_q8_pbuf: wgpu::Buffer,
    lr_q8_n: usize,
    lr_xbuf: Option<wgpu::Buffer>,
    lr_hbuf: Option<wgpu::Buffer>,
    lr_rbuf: Option<wgpu::Buffer>,
    lr_cap: usize,
    lr_gen: u64,
    lr_q8_bg: Option<wgpu::BindGroup>,
    lr_wbufs: HashMap<String, wgpu::Buffer>,
    lr_bgs: HashMap<String, wgpu::BindGroup>,
    os_params: Vec<Option<OsParams>>,
    os_since_submit: u32,
    os_enc: Option<wgpu::CommandEncoder>,
    sub_tx: Option<std::sync::mpsc::SyncSender<SubMsg>>,
    lr_bgs1: HashMap<String, wgpu::BindGroup>,
    r7_tok_start: Option<std::time::Instant>,
    r7_prep_ms: f64,
    r7_enc_ms: f64,
    r7_submit_ms: f64,
    r7_submit_max_ms: f64,
    r7_layers: u32,

    mm_xbuf: Option<wgpu::Buffer>,
    mm_xcap: usize,
    mm_ybuf: Option<wgpu::Buffer>,
    mm_ycap: usize,
    mm_rbuf: Option<wgpu::Buffer>,
    mm_rcap: usize,
    bgl: wgpu::BindGroupLayout,
    bgl_i8: wgpu::BindGroupLayout,
    xbuf: wgpu::Buffer,
    xcap: usize,
    xqbuf: wgpu::Buffer,
    xsbuf: wgpu::Buffer,
    pbuf: wgpu::Buffer,
    tensors: HashMap<String, TensorBufs>,
    cwbuf: Option<wgpu::Buffer>,
    cybuf: Option<wgpu::Buffer>,
    crbuf: Option<wgpu::Buffer>,
    cbg: Option<wgpu::BindGroup>,
    cwcap: usize,
    cycap: usize,
    crcap: usize,
}

static GPU: OnceLock<Mutex<Option<GpuMatvec>>> = OnceLock::new();

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Per-32-block Q8 activation quantization (mirrors gemma::quantize_acts_q8):
/// returns packed i8 words (4 activations per u32, natural order) + scales.
fn quantize_q8_packed(x: &[f32]) -> (Vec<u32>, Vec<f32>, Vec<i32>) {
    let nb = x.len() / 32;
    let mut words = vec![0u32; nb * 8];
    let mut scales = vec![0f32; nb];
    // Per-16 sums of the quantized i8 values (v11 fast-repack kernels
    // apply the Q4_0 -8 / Q6_K -32 offsets from these, exactly).
    let mut sums16 = vec![0i32; nb * 2];
    for b in 0..nb {
        let blk = &x[b * 32..b * 32 + 32];
        let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        scales[b] = d;
        if d == 0.0 {
            continue;
        }
        let id = 1.0 / d;
        for k in 0..8 {
            let mut w = 0u32;
            for j in 0..4 {
                let q = (blk[k * 4 + j] * id).round().clamp(-127.0, 127.0) as i8;
                w |= (q as u8 as u32) << (8 * j);
                sums16[b * 2 + (k / 4)] += q as i32;
            }
            words[b * 8 + k] = w;
        }
    }
    (words, scales, sums16)
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn i32_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

impl GpuMatvec {
    fn new() -> Option<Self> {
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
            label: Some("underkeel-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits {
                max_buffer_size: alim.max_buffer_size,
                max_storage_buffer_binding_size: alim.max_storage_buffer_binding_size,
                ..wgpu::Limits::downlevel_defaults()
            },
            ..Default::default()
        }))
        .ok()?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("q4_0_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("q4_0_pll"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec"),
            layout: Some(&pll),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_q6k = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q6_k_matvec"),
            source: wgpu::ShaderSource::Wgsl(WGSL_Q6K.into()),
        });
        let pipeline_q6k = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q6_k_matvec"),
            layout: Some(&pll),
            module: &module_q6k,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_wg64 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_wg64"),
            source: wgpu::ShaderSource::Wgsl(WGSL_WG64.into()),
        });
        let pipeline_wg64 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_wg64"),
            layout: Some(&pll),
            module: &module_wg64,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_warp = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_warp"),
            source: wgpu::ShaderSource::Wgsl(WGSL_WARP.into()),
        });
        let pipeline_warp = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_warp"),
            layout: Some(&pll),
            module: &module_warp,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_tile8 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_tile8"),
            source: wgpu::ShaderSource::Wgsl(WGSL_TILE8.into()),
        });
        let pipeline_tile8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_tile8"),
            layout: Some(&pll),
            module: &module_tile8,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_tile8x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_tile8x"),
            source: wgpu::ShaderSource::Wgsl(WGSL_TILE8X.into()),
        });
        let pipeline_tile8x = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_tile8x"),
            layout: Some(&pll),
            module: &module_tile8x,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_pf = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_pf"),
            source: wgpu::ShaderSource::Wgsl(WGSL_PF.into()),
        });
        let pipeline_pf = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_pf"),
            layout: Some(&pll),
            module: &module_pf,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_mm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matmul_tokens"),
            source: wgpu::ShaderSource::Wgsl(WGSL_MM.into()),
        });
        let pipeline_mm = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matmul_tokens"),
            layout: Some(&pll),
            module: &module_mm,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // INT8 packed-dot pipeline: its own bind group layout (extra
        // binding 4 = per-block activation scales; binding 1 = packed
        // i8 activations instead of f32 X).
        let bgl_i8 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("q4_0_i8_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let pll_i8 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("q4_0_i8_pll"),
            bind_group_layouts: &[&bgl_i8],
            push_constant_ranges: &[],
        });
        let module_i8 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_i8"),
            source: wgpu::ShaderSource::Wgsl(WGSL_I8.into()),
        });
        let pipeline_i8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_i8"),
            layout: Some(&pll_i8),
            module: &module_i8,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_q6k_i8 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q6k_matvec_i8"),
            source: wgpu::ShaderSource::Wgsl(WGSL_Q6K_I8.into()),
        });
        let pipeline_q6k_i8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q6k_matvec_i8"),
            layout: Some(&pll_i8),
            module: &module_q6k_i8,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // v11 fast-repack pipelines (same layout; shaders add binding 5).
        let module_i8_v2 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_i8_v2"),
            source: wgpu::ShaderSource::Wgsl(WGSL_I8_V2.into()),
        });
        let pipeline_i8_v2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_i8_v2"),
            layout: Some(&pll_i8),
            module: &module_i8_v2,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_q6k_i8_v2 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q6k_matvec_i8_v2"),
            source: wgpu::ShaderSource::Wgsl(WGSL_Q6K_I8_V2.into()),
        });
        let pipeline_q6k_i8_v2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q6k_matvec_i8_v2"),
            layout: Some(&pll_i8),
            module: &module_q6k_i8_v2,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_i8_v3 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_i8_v3"),
            source: wgpu::ShaderSource::Wgsl(WGSL_I8_V3.into()),
        });
        let pipeline_i8_v3 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_i8_v3"),
            layout: Some(&pll_i8),
            module: &module_i8_v3,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_i8_v4 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec_i8_v4"),
            source: wgpu::ShaderSource::Wgsl(WGSL_I8_V4.into()),
        });
        let pipeline_i8_v4 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_i8_v4"),
            layout: Some(&pll_i8),
            module: &module_i8_v4,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let module_q6k_i8_v3 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q6k_matvec_i8_v3"),
            source: wgpu::ShaderSource::Wgsl(WGSL_Q6K_I8_V3.into()),
        });
        let pipeline_q6k_i8_v3 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q6k_matvec_i8_v3"),
            layout: Some(&pll_i8),
            module: &module_q6k_i8_v3,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // Step 9: FFN activation+quantize pipeline (see WGSL_ACT).
        let bgl_act = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("act_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let pll_act = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("act_pll"),
            bind_group_layouts: &[&bgl_act],
            push_constant_ranges: &[],
        });
        let module_act = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("act_gelu_quant"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ACT.into()),
        });
        let pipeline_act = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("act_gelu_quant"),
            layout: Some(&pll_act),
            module: &module_act,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // v11: WGSL_ACT_V2 shares the v1 layout (sums ride in XQ).
        let module_act_v2 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("act_gelu_quant_v2"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ACT_V2.into()),
        });
        let pipeline_act_v2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("act_gelu_quant_v2"),
            layout: Some(&pll_act),
            module: &module_act_v2,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // Step 10: attention-chain pipelines + shared buffers.
        let (bgl_prep, bgl_attn, bgl_q8, pipeline_prep, pipeline_prep_v, pipeline_attn, pipeline_q8, pipeline_q8_v2) = {
            let se = |binding: u32, ro: bool| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let ue = |binding: u32| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let bgl_prep = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("prep_bgl"),
                entries: &[se(0, false), se(1, true), se(2, true), ue(3)],
            });
            let bgl_attn = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("attn_bgl"),
                entries: &[se(0, true), se(1, true), se(2, true), se(3, false), ue(4)],
            });
            let bgl_q8 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("q8_bgl"),
                entries: &[se(0, true), se(1, false), se(2, false), ue(3)],
            });

            let mkpipe = |label: &str, src: &str, bgl: &wgpu::BindGroupLayout| {
                let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[bgl], push_constant_ranges: &[] });
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&pll), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
            };
            let p1 = mkpipe("prep_qk", WGSL_PREP_QK, &bgl_prep);
            let p2 = mkpipe("prep_v", WGSL_PREP_V, &bgl_prep);
            let p3 = mkpipe("attn_chain", WGSL_ATTN, &bgl_attn);
            let p4 = mkpipe("q8_quant", WGSL_Q8, &bgl_q8);
            let p5 = mkpipe("q8_quant_v2", WGSL_Q8_V2, &bgl_q8);
            (bgl_prep, bgl_attn, bgl_q8, p1, p2, p3, p4, p5)
        };
        let prep_pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prep-params"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let attn_pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn-params"), size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let q8_pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q8-params"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let attn_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn-dummy"), size: 2048,
            usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let attn_abuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn-out"), size: 8192 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let attn_vscratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn-vscratch"), size: 2048 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        // Round 5: GPU argmax pipelines + fixed buffers (partials
        // for up to 256 workgroups x 2048 elements; result 8 bytes).
        // No per-tensor or per-token allocation growth.
        let am_pval = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax-partials-val"), size: 256 * 4,
            usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let am_pidx = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax-partials-idx"), size: 256 * 4,
            usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let am_result = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax-result"), size: 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let am_rbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax-readback"), size: 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let am_pbuf_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax-params-a"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let am_pbuf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax-params-b"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let (bgl_am1, bgl_am2, pipeline_am1, pipeline_am2) = {
            let se = |binding: u32, ro: bool| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let ue = |binding: u32| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let bgl_am1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("argmax1_bgl"),
                entries: &[se(0, true), se(1, false), se(2, false), ue(3)],
            });
            let bgl_am2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("argmax2_bgl"),
                entries: &[se(0, true), se(1, true), se(2, false), ue(3)],
            });
            let mkpipe = |label: &str, src: &str, bgl: &wgpu::BindGroupLayout| {
                let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[bgl], push_constant_ranges: &[] });
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&pll), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
            };
            let p1 = mkpipe("argmax_stage1", WGSL_ARGMAX1, &bgl_am1);
            let p2 = mkpipe("argmax_stage2", WGSL_ARGMAX2, &bgl_am2);
            (bgl_am1, bgl_am2, p1, p2)
        };
        let am_bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("argmax2_bg"),
            layout: &bgl_am2,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: am_pval.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: am_pidx.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: am_result.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: am_pbuf_b.as_entire_binding() },
            ],
        });
        // Round 6: resident-layer norm/add pipelines + params buffers.
        // Two params buffers because every pass of one layer submit
        // shares its bound params: pbuf_a carries scale 1.0 (both
        // norms + the attention add), pbuf_b carries the layer's los
        // (the FFN add). lr_q8_pbuf feeds the h/h2 quantize passes
        // (the attention chain's own q8 pass keeps q8_pbuf).
        let (bgl_lr, pipeline_lr_norm, pipeline_lr_add) = {
            let se = |binding: u32, ro: bool| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let ue = |binding: u32| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let bgl_lr = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("lr_bgl"),
                entries: &[se(0, true), se(1, false), se(2, true), ue(3)],
            });
            let mkpipe = |label: &str, src: &str, bgl: &wgpu::BindGroupLayout| {
                let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[bgl], push_constant_ranges: &[] });
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&pll), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
            };
            let p1 = mkpipe("lr_norm", WGSL_LRNORM, &bgl_lr);
            let p2 = mkpipe("lr_add", WGSL_LRADD, &bgl_lr);
            (bgl_lr, p1, p2)
        };
        let lr_pbuf_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lr-params-a"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let lr_pbuf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lr-params-b"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let lr_q8_pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lr-q8-params"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let act_pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("act-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // shared activation buffer: grows to the largest inn seen (<= 262144)
        let xcap = 262144usize;
        let xbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("x-shared"),
            size: (xcap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params-shared"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Packed i8 activations: xcap/4 u32 words; scales: xcap/32 f32.
        let xqbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xq-shared"),
            size: (xcap / 4 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let xsbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xs-shared"),
            size: (xcap / 32 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Some(Self {
            device,
            queue,
            pipeline,
            pipeline_q6k,
            pipeline_q6k_i8,
            pipeline_q6k_i8_v2,
            pipeline_q6k_i8_v3,
            pipeline_wg64,
            pipeline_warp,
            pipeline_tile8,
            pipeline_tile8x,
            pipeline_pf,
            pipeline_mm,
            pipeline_i8,
            pipeline_i8_v2,
            pipeline_i8_v3,
            pipeline_i8_v4,
            pipeline_act,
            pipeline_act_v2,
            bgl_act,
            act_pbuf,
            pipeline_prep,
            pipeline_prep_v,
            pipeline_attn,
            pipeline_q8,
            pipeline_q8_v2,
            bgl_prep,
            bgl_attn,
            bgl_q8,
            prep_pbuf,
            attn_pbuf,
            q8_pbuf,
            attn_dummy,
            attn_abuf,
            attn_vscratch,
            attn_fr_swa: None,
            attn_fr_glob: None,
            attn_bg_q8: None,
            attn_dbuf: None,
            attn_kv: HashMap::new(),
            pipeline_am1,
            pipeline_am2,
            bgl_am1,
            am_pval,
            am_pidx,
            am_result,
            am_rbuf,
            am_pbuf_a,
            am_pbuf_b,
            am_bg2,
            am_bg1: HashMap::new(),
            pipeline_lr_norm,
            pipeline_lr_add,
            bgl_lr,
            lr_pbuf_a,
            lr_pbuf_b,
            lr_q8_pbuf,
            lr_q8_n: 0,
            lr_xbuf: None,
            lr_hbuf: None,
            lr_rbuf: None,
            lr_cap: 0,
            lr_gen: 0,
            lr_q8_bg: None,
            lr_wbufs: HashMap::new(),
            lr_bgs: HashMap::new(),
            os_params: Vec::new(),
            os_since_submit: 0,
            os_enc: None,
            sub_tx: None,
            lr_bgs1: HashMap::new(),
            r7_tok_start: None,
            r7_prep_ms: 0.0,
            r7_enc_ms: 0.0,
            r7_submit_ms: 0.0,
            r7_submit_max_ms: 0.0,
            r7_layers: 0,

            mm_xbuf: None,
            mm_xcap: 0,
            mm_ybuf: None,
            mm_ycap: 0,
            mm_rbuf: None,
            mm_rcap: 0,
            bgl,
            bgl_i8,
            xbuf,
            xcap,
            xqbuf,
            xsbuf,
            pbuf,
            tensors: HashMap::new(),
            cwbuf: None,
            cybuf: None,
            crbuf: None,
            cbg: None,
            cwcap: 0,
            cycap: 0,
            crcap: 0,
        })
    }

    /// Large tensors (the 818 MB Q6_K head) are processed in row chunks
    /// through PERSISTENT chunk buffers: resident Q4_0 weights already
    /// total ~6.2 GB and the Deck's GPU-visible budget cliffs near ~7 GB
    /// (device lost when the head was uploaded whole). Per-chunk buffer
    /// creation/destruction churn measured ~2 s/token, so the chunk weight
    /// buffer is allocated once and refilled via queue.write_buffer; all
    /// chunk dispatches are submitted back-to-back (queue order gives the
    /// write->dispatch->copy->rewrite ordering) and read back with ONE
    /// map+poll at the end. Peak extra allocation ~200 MB.
    /// Quantize x into the shared packed-i8 buffers (once per x).
    fn prep_i8(&self, x: &[f32]) {
        let (words, scales, sums16) = quantize_q8_packed(x);
        self.queue.write_buffer(&self.xqbuf, 0, u32_bytes(&words));
        self.queue.write_buffer(&self.xsbuf, 0, f32_bytes(&scales));
        // v11: per-16 sums ride in XQ's tail region (the stage limit
        // forbids a separate sums binding). Skipped only if a
        // pathological inn would overflow the shared buffer; every
        // real tensor here (inn <= 9216) fits with huge margin.
        if (words.len() + sums16.len()) * 4 <= self.xqbuf.size() as usize {
            self.queue.write_buffer(&self.xqbuf, (words.len() * 4) as u64, i32_bytes(&sums16));
        }
    }

    /// Record one matvec into an existing encoder (no submit/readback).
    fn record_matvec(&self, enc: &mut wgpu::CommandEncoder, key: &str, out: usize, kind: u32) {
        let tb = self.tensors.get(key).expect("tensor registered");
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("matvec-batch"),
                timestamp_writes: None,
            });
            let use_i8 = kind == 0 && q4_i8();
            let use_q6k_i8 = kind == 1 && q6k_i8();
            let use_i8_v2 = use_i8 && q4_i8_v2();
            let use_q6k_v2 = use_q6k_i8 && q6k_i8_v2();
            let use_i8_v3 = use_i8 && q4_i8_v3();
            let use_i8_v4 = use_i8 && q4_i8_v4();
            let use_q6k_v3 = use_q6k_i8 && q6k_i8_v3();
            pass.set_pipeline(if use_i8_v4 { &self.pipeline_i8_v4 } else if use_i8_v3 {
                &self.pipeline_i8_v3
            } else if use_q6k_v3 {
                &self.pipeline_q6k_i8_v3
            } else if use_i8_v2 {
                &self.pipeline_i8_v2
            } else if use_q6k_v2 {
                &self.pipeline_q6k_i8_v2
            } else if use_i8 {
                &self.pipeline_i8
            } else if use_q6k_i8 {
                &self.pipeline_q6k_i8
            } else if kind == 1 {
                &self.pipeline_q6k
            } else if q4_pf() {
                &self.pipeline_pf
            } else if q4_tile8x() {
                &self.pipeline_tile8x
            } else if q4_tile8() {
                &self.pipeline_tile8
            } else if q4_warp() {
                &self.pipeline_warp
            } else if q4_wg64() {
                &self.pipeline_wg64
            } else {
                &self.pipeline
            });
            pass.set_bind_group(0, if use_i8 || use_q6k_i8 { &tb.bg_i8 } else { &tb.bg }, &[]);
            let wgs = if (kind == 0 && (use_i8 || q4_tile8() || q4_tile8x() || q4_pf())) || use_q6k_i8 {
                (out + 31) / 32
            } else if kind == 0 && q4_warp() {
                (out + 7) / 8
            } else {
                out
            };
            let dx = wgs.min(65535) as u32;
            let dy = (wgs as u32 + dx - 1) / dx;
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&tb.ybuf, 0, &tb.rbuf, 0, (out * 4) as u64);
    }

    /// record_matvec without the readback copy (output stays in ybuf for a
    /// later pass in the same encoder — Step 9 FFN chain).
    fn record_matvec_nc(&self, enc: &mut wgpu::CommandEncoder, key: &str, out: usize, kind: u32) {
        let tb = self.tensors.get(key).expect("tensor registered");
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("matvec-chain"),
            timestamp_writes: None,
        });
        let use_i8 = kind == 0 && q4_i8();
        let use_q6k_i8 = kind == 1 && q6k_i8();
        let use_i8_v2 = use_i8 && q4_i8_v2();
        let use_q6k_v2 = use_q6k_i8 && q6k_i8_v2();
        let use_i8_v3 = use_i8 && q4_i8_v3();
        let use_i8_v4 = use_i8 && q4_i8_v4();
        let use_q6k_v3 = use_q6k_i8 && q6k_i8_v3();
        pass.set_pipeline(if use_i8_v4 { &self.pipeline_i8_v4 } else if use_i8_v3 {
            &self.pipeline_i8_v3
        } else if use_q6k_v3 {
            &self.pipeline_q6k_i8_v3
        } else if use_i8_v2 {
            &self.pipeline_i8_v2
        } else if use_q6k_v2 {
            &self.pipeline_q6k_i8_v2
        } else if use_i8 {
            &self.pipeline_i8
        } else if use_q6k_i8 {
            &self.pipeline_q6k_i8
        } else if kind == 1 {
            &self.pipeline_q6k
        } else if q4_pf() {
            &self.pipeline_pf
        } else if q4_tile8x() {
            &self.pipeline_tile8x
        } else if q4_tile8() {
            &self.pipeline_tile8
        } else if q4_warp() {
            &self.pipeline_warp
        } else if q4_wg64() {
            &self.pipeline_wg64
        } else {
            &self.pipeline
        });
        pass.set_bind_group(0, if use_i8 || use_q6k_i8 { &tb.bg_i8 } else { &tb.bg }, &[]);
        let wgs = if (kind == 0 && (use_i8 || q4_tile8() || q4_tile8x() || q4_pf())) || use_q6k_i8 {
            (out + 31) / 32
        } else if kind == 0 && q4_warp() {
            (out + 7) / 8
        } else {
            out
        };
        let dx = wgs.min(65535) as u32;
        let dy = (wgs as u32 + dx - 1) / dx;
        pass.dispatch_workgroups(dx, dy, 1);
    }

    /// Step 9: whole-FFN chain in ONE submit + ONE poll: gate and up
    /// matvecs, the gelu_tanh(gate)*up activation (+ Q8 quantize when the
    /// i8 path is on), then the down matvec — only the down output is
    /// read back. Reqs are (key, raw, inn, out) for gate, up, down; all
    /// Q4_0. Returns the down output, or None on any mismatch/failure.
    fn matvec_ffn(&mut self, gate: (&str, &[u8], usize, usize), up: (&str, &[u8], usize, usize), down: (&str, &[u8], usize, usize), x: &[f32]) -> Option<Vec<f32>> {
        let (gk, graw, ginn, gout) = gate;
        let (uk, uraw, uinn, uout) = up;
        let (dk, draw, dinn, dout) = down;
        if x.len() > self.xcap || ginn != x.len() || uinn != x.len() || gout != uout || dinn != gout || gout % 32 != 0 {
            return None;
        }
        self.ensure_tensor(gk, graw, ginn, gout, 0);
        self.ensure_tensor(uk, uraw, uinn, uout, 0);
        self.ensure_tensor(dk, draw, dinn, dout, 0);
        // The act kernel writes packed-Q8 only (device limit: 4 storage
        // buffers per stage leaves no room for a fifth f32 output), so
        // the chain requires the i8 path; otherwise fall back unfused.
        if !q4_i8() {
            return None;
        }
        self.prep_i8(x);
        self.queue.write_buffer(&self.xbuf, 0, f32_bytes(x));
        let mode: u32 = 0;
        let mut pbytes = Vec::with_capacity(16);
        for v in [gout as u32, mode, 0u32, 0u32] {
            pbytes.extend_from_slice(&v.to_ne_bytes());
        }
        self.queue.write_buffer(&self.act_pbuf, 0, &pbytes);
        let (gybuf, uybuf) = {
            let g = self.tensors.get(gk)?;
            let u = self.tensors.get(uk)?;
            // bind group references the tensors' y buffers; create it from
            // raw pointers via clones of the Arc-like handles is not
            // possible for wgpu::Buffer (it is Clone), so clone handles.
            (g.ybuf.clone(), u.ybuf.clone())
        };
        let act_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("act_bg"),
            layout: &self.bgl_act,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: gybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: uybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.xqbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.xsbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.act_pbuf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ffn-chain-enc"),
        });
        self.record_matvec_nc(&mut enc, gk, gout, 0);
        self.record_matvec_nc(&mut enc, uk, uout, 0);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("act-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if q4_i8_v2() || q4_i8_v3() || q4_i8_v4() { &self.pipeline_act_v2 } else { &self.pipeline_act });
            pass.set_bind_group(0, &act_bg, &[]);
            pass.dispatch_workgroups((gout / 32) as u32, 1, 1);
        }
        self.record_matvec(&mut enc, dk, dout, 0);
        self.queue.submit(Some(enc.finish()));
        let tb = self.tensors.get(dk)?;
        let slice = tb.rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let mut y = vec![0f32; dout];
        for i in 0..dout {
            y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        }
        drop(data);
        tb.rbuf.unmap();
        Some(y)
    }


    /// Step 10: allocate (or reset for a new owner) the GPU-resident KV
    /// state for one layer. Buffers are allocated once per layer; a new
    /// owner resets the fill count and drops cached norm weights / bind
    /// groups (they belong to the previous owner's model).
    fn attn_kv_ensure(&mut self, layer: usize, owner: u64, kv_dim: usize) -> Option<()> {
        let need = match self.attn_kv.get(&layer) {
            Some(kv) => kv.kv_dim != kv_dim,
            None => true,
        };
        if need {
            let bytes = (ATTN_CAP * kv_dim * 4) as u64;
            let su = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
            let kbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attn-k"), size: bytes, usage: su, mapped_at_creation: false,
            });
            let vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attn-v"), size: bytes, usage: su, mapped_at_creation: false,
            });
            self.attn_kv.insert(layer, AttnKv {
                kbuf, vbuf, filled: 0, owner, kv_dim, cap: ATTN_CAP,
                qnw: None, knw: None, bg_q: None, bg_k: None, bg_v: None, bg_attn: None,
                bg_q1: None, bg_k1: None, bg_v1: None, bg_attn1: None, bg_q8_1: None,
            });
        }
        let kv = self.attn_kv.get_mut(&layer)?;
        if kv.owner != owner {
            kv.owner = owner;
            kv.filled = 0;
            kv.qnw = None;
            kv.knw = None;
            kv.bg_q = None;
            kv.bg_k = None;
            kv.bg_v = None;
            kv.bg_attn = None;
            kv.bg_q1 = None;
            kv.bg_k1 = None;
            kv.bg_v1 = None;
            kv.bg_attn1 = None;
            kv.bg_q8_1 = None;
        }
        Some(())
    }

    /// Record one prep pass (qk-norm+RoPE, or V-norm when `is_v`).
    fn record_prep(&self, enc: &mut wgpu::CommandEncoder, is_v: bool, bg: &wgpu::BindGroup, nseg: usize) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("attn-prep"),
            timestamp_writes: None,
        });
        pass.set_pipeline(if is_v { &self.pipeline_prep_v } else { &self.pipeline_prep });
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(nseg as u32, 1, 1);
    }

    /// Step 10: the whole attention block in ONE submit + ONE poll.
    /// Q/K(/V) matvecs (no readback), GPU qk-norm + neox RoPE + V-norm,
    /// KV append into the GPU-resident ring, GPU attention, Q8 quantize
    /// of the attention output, then the o-projection matvec — only the
    /// o output is read back. Mirrors the CPU attention section of
    /// gemma::forward (scale 1.0, window mask, V = raw K on global
    /// layers). Returns None before any GPU work on any mismatch, so a
    /// layer-0 failure is a clean fallback; gemma.rs guarantees the
    /// eligibility pre-check for later layers.
    #[allow(clippy::too_many_arguments)]
    fn matvec_attn(&mut self, a: &AttnArgs, q: (&str, &[u8], usize, usize), k: (&str, &[u8], usize, usize), v: Option<(&str, &[u8], usize, usize)>, o: (&str, &[u8], usize, usize), x: &[f32], qn: &[f32], kn: &[f32], freqs: &[f32]) -> Option<Vec<f32>> {
        use wgpu::util::DeviceExt;
        let (qk, qraw, qinn, qout) = q;
        let (kk, kraw, kinn, kout) = k;
        let (ok, oraw, oinn, oout) = o;
        let heads = a.heads;
        let kvh = a.kvh;
        let hd = a.hd;
        let pos = a.pos;
        let kv_dim = kvh * hd;
        // The chain feeds every matvec from the shared Q8 buffers (the
        // o projection has no f32 staging for a GPU-resident input), so
        // it requires the i8 path — the target config always runs it.
        if !q4_i8() { return None; }
        if hd != 256 && hd != 512 { return None; }
        if qinn != x.len() || kinn != x.len() || qout != heads * hd || kout != kv_dim { return None; }
        if oinn != heads * hd { return None; }
        if pos >= ATTN_CAP { return None; }
        if qn.len() != hd || kn.len() != hd || freqs.len() != hd / 2 { return None; }
        if heads == 0 || kvh == 0 || heads % kvh != 0 { return None; }
        self.attn_kv_ensure(a.layer, a.cache_id, kv_dim)?;
        {
            let kv = self.attn_kv.get_mut(&a.layer)?;
            // Rewind (serve prefix-cache reuse, engine reset): the
            // same owner restarts at an earlier position while the
            // ring still holds its longer previous sequence. A token
            // reads positions 0..=pos only, and each position is
            // appended before it is read, so truncating the fill
            // count to pos is exact. A gap (pos past the fill count)
            // would read unwritten positions: refuse it.
            if kv.filled > pos {
                kv.filled = pos;
            }
            if pos != 0 && kv.filled != pos { return None; }
        }
        self.ensure_tensor(qk, qraw, qinn, qout, 0);
        self.ensure_tensor(kk, kraw, kinn, kout, 0);
        let vkey: Option<(&str, usize)> = match v {
            Some((vk, vraw, vinn, vout)) => {
                if vinn != x.len() || vout != kv_dim { return None; }
                self.ensure_tensor(vk, vraw, vinn, vout, 0);
                Some((vk, vout))
            }
            None => None,
        };
        self.ensure_tensor(ok, oraw, oinn, oout, 0);
        // RoPE freqs buffer for this layer kind (uploaded once).
        let frbuf = if a.swa {
            if self.attn_fr_swa.as_ref().map(|(n, _)| *n) != Some(freqs.len()) {
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rope-fr-swa"), contents: f32_bytes(freqs), usage: wgpu::BufferUsages::STORAGE,
                });
                self.attn_fr_swa = Some((freqs.len(), buf));
            }
            self.attn_fr_swa.as_ref()?.1.clone()
        } else {
            if self.attn_fr_glob.as_ref().map(|(n, _)| *n) != Some(freqs.len()) {
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rope-fr-glob"), contents: f32_bytes(freqs), usage: wgpu::BufferUsages::STORAGE,
                });
                self.attn_fr_glob = Some((freqs.len(), buf));
            }
            self.attn_fr_glob.as_ref()?.1.clone()
        };
        // Per-head norm weights for this layer (uploaded once per owner).
        {
            let kv = self.attn_kv.get_mut(&a.layer)?;
            if kv.qnw.is_none() {
                kv.qnw = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("attn-qn"), contents: f32_bytes(qn), usage: wgpu::BufferUsages::STORAGE,
                }));
                kv.knw = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("attn-kn"), contents: f32_bytes(kn), usage: wgpu::BufferUsages::STORAGE,
                }));
            }
        }
        let qybuf = self.tensors.get(qk)?.ybuf.clone();
        let kybuf = self.tensors.get(kk)?.ybuf.clone();
        let vybuf: Option<wgpu::Buffer> = match vkey {
            Some((vk, _)) => Some(self.tensors.get(vk)?.ybuf.clone()),
            None => None,
        };
        // Bind groups (cached per layer; all bound buffers are resident).
        {
            let kv = self.attn_kv.get_mut(&a.layer)?;
            if kv.bg_q.is_none() {
                kv.bg_q = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("prep-q-bg"),
                    layout: &self.bgl_prep,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: qybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: kv.qnw.as_ref()?.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: frbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.prep_pbuf.as_entire_binding() },
                    ],
                }));
            }
            if kv.bg_k.is_none() {
                kv.bg_k = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("prep-k-bg"),
                    layout: &self.bgl_prep,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: kybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: kv.knw.as_ref()?.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: frbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.prep_pbuf.as_entire_binding() },
                    ],
                }));
            }
            if kv.bg_v.is_none() {
                let vdata = match &vybuf {
                    Some(b) => b.clone(),
                    None => self.attn_vscratch.clone(),
                };
                kv.bg_v = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("prep-v-bg"),
                    layout: &self.bgl_prep,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: vdata.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.attn_dummy.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.attn_dummy.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.prep_pbuf.as_entire_binding() },
                    ],
                }));
            }
            if kv.bg_attn.is_none() {
                kv.bg_attn = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("attn-bg"),
                    layout: &self.bgl_attn,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: qybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: kv.kbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: kv.vbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.attn_abuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: self.attn_pbuf.as_entire_binding() },
                    ],
                }));
            }
        }
        if self.attn_bg_q8.is_none() {
            self.attn_bg_q8 = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("q8-bg"),
                layout: &self.bgl_q8,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.attn_abuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.xqbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.xsbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.q8_pbuf.as_entire_binding() },
                ],
            }));
        }

        let (bg_q, bg_k, bg_v, bg_attn, kv_kbuf, kv_vbuf) = {
            let kv = self.attn_kv.get(&a.layer)?;
            (kv.bg_q.clone()?, kv.bg_k.clone()?, kv.bg_v.clone()?, kv.bg_attn.clone()?, kv.kbuf.clone(), kv.vbuf.clone())
        };
        let bg_q8 = self.attn_bg_q8.clone()?;
        // Params (shared buffers, rewritten per layer call — each submit
        // contains exactly one layer's chain, so sharing is safe).
        {
            let mut pb = Vec::with_capacity(16);
            for v in [pos as u32, a.eps.to_bits(), (hd / 2) as u32, hd as u32] {
                pb.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&self.prep_pbuf, 0, &pb);
            let mut ab = Vec::with_capacity(48);
            for v in [heads as u32, kvh as u32, hd as u32, (pos + 1) as u32, pos as u32, a.win as u32, (heads / kvh) as u32, kv_dim as u32, ATTN_CAP as u32, 0, 0, 0] {
                ab.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&self.attn_pbuf, 0, &ab);
            let mut qb = Vec::with_capacity(16);
            for v in [(heads * hd) as u32, 0, 0, 0] {
                qb.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&self.q8_pbuf, 0, &qb);
        }
        self.prep_i8(x);
        self.queue.write_buffer(&self.xbuf, 0, f32_bytes(x));
        let vsrc: wgpu::Buffer = match &vybuf {
            Some(b) => b.clone(),
            None => self.attn_vscratch.clone(),
        };
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("attn-chain-enc"),
        });
        self.record_matvec_nc(&mut enc, qk, qout, 0);
        self.record_matvec_nc(&mut enc, kk, kout, 0);
        match vkey {
            Some((vk, vout)) => {
                self.record_matvec_nc(&mut enc, vk, vout, 0);
            }
            None => {
                // Global layers: V is the raw K projection.
                enc.copy_buffer_to_buffer(&kybuf, 0, &self.attn_vscratch, 0, (kv_dim * 4) as u64);
            }
        }
        self.record_prep(&mut enc, false, &bg_q, heads);
        self.record_prep(&mut enc, false, &bg_k, kvh);
        self.record_prep(&mut enc, true, &bg_v, kvh);
        let koff = (pos * kv_dim * 4) as u64;
        enc.copy_buffer_to_buffer(&kybuf, 0, &kv_kbuf, koff, (kv_dim * 4) as u64);
        enc.copy_buffer_to_buffer(&vsrc, 0, &kv_vbuf, koff, (kv_dim * 4) as u64);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("attn-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_attn);
            pass.set_bind_group(0, &bg_attn, &[]);
            pass.dispatch_workgroups(heads as u32, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("q8-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if q4_i8_v2() || q4_i8_v3() || q4_i8_v4() { &self.pipeline_q8_v2 } else { &self.pipeline_q8 });
            pass.set_bind_group(0, &bg_q8, &[]);
            pass.dispatch_workgroups(((heads * hd) / 32) as u32, 1, 1);
        }
        self.record_matvec(&mut enc, ok, oout, 0);
        self.queue.submit(Some(enc.finish()));
        let tb = self.tensors.get(ok)?;
        let slice = tb.rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let mut y = vec![0f32; oout];
        for i in 0..oout {
            y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        }
        drop(data);
        tb.rbuf.unmap();
        self.attn_kv.get_mut(&a.layer)?.filled = pos + 1;
        Some(y)
    }

    /// Round 6: the attention chain recorded into a caller-owned
    /// encoder — a line-for-line mirror of matvec_attn's setup and
    /// record sections with three differences: the input arrives
    /// already quantized in the shared XQ/XS buffers (no prep_i8 /
    /// xbuf write), the o projection is recorded WITHOUT the readback
    /// copy (its output stays in the tensor's y buffer for the
    /// resident norm-add pass), and there is no submit/poll/readback.
    /// `inn` is the activation length matvec_attn would read as
    /// x.len(). The KV fill bookkeeping matches matvec_attn's.
    #[allow(clippy::too_many_arguments)]
    fn record_attn_resident(&mut self, enc: &mut wgpu::CommandEncoder, a: &AttnArgs, q: (&str, &[u8], usize, usize), k: (&str, &[u8], usize, usize), v: Option<(&str, &[u8], usize, usize)>, o: (&str, &[u8], usize, usize), qn: &[f32], kn: &[f32], freqs: &[f32], inn: usize, ps: &ParamSet, one: bool) -> Option<()> {
        use wgpu::util::DeviceExt;
        let (qk, qraw, qinn, qout) = q;
        let (kk, kraw, kinn, kout) = k;
        let (ok, oraw, oinn, oout) = o;
        let heads = a.heads;
        let kvh = a.kvh;
        let hd = a.hd;
        let pos = a.pos;
        let kv_dim = kvh * hd;
        if !q4_i8() { return None; }
        if hd != 256 && hd != 512 { return None; }
        if qinn != inn || kinn != inn || qout != heads * hd || kout != kv_dim { return None; }
        if oinn != heads * hd { return None; }
        if pos >= ATTN_CAP { return None; }
        if qn.len() != hd || kn.len() != hd || freqs.len() != hd / 2 { return None; }
        if heads == 0 || kvh == 0 || heads % kvh != 0 { return None; }
        self.attn_kv_ensure(a.layer, a.cache_id, kv_dim)?;
        {
            let kv = self.attn_kv.get_mut(&a.layer)?;
            // Rewind (serve prefix-cache reuse, engine reset): the
            // same owner restarts at an earlier position while the
            // ring still holds its longer previous sequence. A token
            // reads positions 0..=pos only, and each position is
            // appended before it is read, so truncating the fill
            // count to pos is exact. A gap (pos past the fill count)
            // would read unwritten positions: refuse it.
            if kv.filled > pos {
                kv.filled = pos;
            }
            if pos != 0 && kv.filled != pos { return None; }
        }
        self.ensure_tensor(qk, qraw, qinn, qout, 0);
        self.ensure_tensor(kk, kraw, kinn, kout, 0);
        let vkey: Option<(&str, usize)> = match v {
            Some((vk, vraw, vinn, vout)) => {
                if vinn != inn || vout != kv_dim { return None; }
                self.ensure_tensor(vk, vraw, vinn, vout, 0);
                Some((vk, vout))
            }
            None => None,
        };
        self.ensure_tensor(ok, oraw, oinn, oout, 0);
        let frbuf = if a.swa {
            if self.attn_fr_swa.as_ref().map(|(n, _)| *n) != Some(freqs.len()) {
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rope-fr-swa"), contents: f32_bytes(freqs), usage: wgpu::BufferUsages::STORAGE,
                });
                self.attn_fr_swa = Some((freqs.len(), buf));
            }
            self.attn_fr_swa.as_ref()?.1.clone()
        } else {
            if self.attn_fr_glob.as_ref().map(|(n, _)| *n) != Some(freqs.len()) {
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rope-fr-glob"), contents: f32_bytes(freqs), usage: wgpu::BufferUsages::STORAGE,
                });
                self.attn_fr_glob = Some((freqs.len(), buf));
            }
            self.attn_fr_glob.as_ref()?.1.clone()
        };
        {
            let kv = self.attn_kv.get_mut(&a.layer)?;
            if kv.qnw.is_none() {
                kv.qnw = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("attn-qn"), contents: f32_bytes(qn), usage: wgpu::BufferUsages::STORAGE,
                }));
                kv.knw = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("attn-kn"), contents: f32_bytes(kn), usage: wgpu::BufferUsages::STORAGE,
                }));
            }
        }
        let qybuf = self.tensors.get(qk)?.ybuf.clone();
        let kybuf = self.tensors.get(kk)?.ybuf.clone();
        let vybuf: Option<wgpu::Buffer> = match vkey {
            Some((vk, _)) => Some(self.tensors.get(vk)?.ybuf.clone()),
            None => None,
        };
        let (bg_q, bg_k, bg_v, bg_attn, kv_kbuf, kv_vbuf) = {
            let (qnw, knw) = {
                let kv = self.attn_kv.get(&a.layer)?;
                (kv.qnw.clone()?, kv.knw.clone()?)
            };
            let kv = self.attn_kv.get_mut(&a.layer)?;
            let (s_q, s_k, s_v, s_a) = if one {
                (&mut kv.bg_q1, &mut kv.bg_k1, &mut kv.bg_v1, &mut kv.bg_attn1)
            } else {
                (&mut kv.bg_q, &mut kv.bg_k, &mut kv.bg_v, &mut kv.bg_attn)
            };
            if s_q.is_none() {
                *s_q = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("prep-q-bg"),
                    layout: &self.bgl_prep,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: qybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: qnw.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: frbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: ps.prep.as_entire_binding() },
                    ],
                }));
            }
            if s_k.is_none() {
                *s_k = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("prep-k-bg"),
                    layout: &self.bgl_prep,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: kybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: knw.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: frbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: ps.prep.as_entire_binding() },
                    ],
                }));
            }
            if s_v.is_none() {
                let vdata = match &vybuf {
                    Some(b) => b.clone(),
                    None => self.attn_vscratch.clone(),
                };
                *s_v = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("prep-v-bg"),
                    layout: &self.bgl_prep,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: vdata.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.attn_dummy.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.attn_dummy.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: ps.prep.as_entire_binding() },
                    ],
                }));
            }
            if s_a.is_none() {
                *s_a = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("attn-bg"),
                    layout: &self.bgl_attn,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: qybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: kv.kbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: kv.vbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.attn_abuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: ps.attn.as_entire_binding() },
                    ],
                }));
            }
            (s_q.clone()?, s_k.clone()?, s_v.clone()?, s_a.clone()?, kv.kbuf.clone(), kv.vbuf.clone())
        };
        let bg_q8 = if one {
            let kv = self.attn_kv.get_mut(&a.layer)?;
            if kv.bg_q8_1.is_none() {
                kv.bg_q8_1 = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("q8-bg"),
                    layout: &self.bgl_q8,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.attn_abuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.xqbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.xsbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: ps.q8.as_entire_binding() },
                    ],
                }));
            }
            kv.bg_q8_1.clone()?
        } else {
            if self.attn_bg_q8.is_none() {
                self.attn_bg_q8 = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("q8-bg"),
                    layout: &self.bgl_q8,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.attn_abuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.xqbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.xsbuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.q8_pbuf.as_entire_binding() },
                    ],
                }));
            }
            self.attn_bg_q8.clone()?
        };
        {
            let mut pb = Vec::with_capacity(16);
            for v in [pos as u32, a.eps.to_bits(), (hd / 2) as u32, hd as u32] {
                pb.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&ps.prep, 0, &pb);
            let mut ab = Vec::with_capacity(48);
            for v in [heads as u32, kvh as u32, hd as u32, (pos + 1) as u32, pos as u32, a.win as u32, (heads / kvh) as u32, kv_dim as u32, ATTN_CAP as u32, 0, 0, 0] {
                ab.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&ps.attn, 0, &ab);
            let mut qb = Vec::with_capacity(16);
            for v in [(heads * hd) as u32, 0, 0, 0] {
                qb.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&ps.q8, 0, &qb);
        }
        let vsrc: wgpu::Buffer = match &vybuf {
            Some(b) => b.clone(),
            None => self.attn_vscratch.clone(),
        };
        self.record_matvec_nc(enc, qk, qout, 0);
        self.record_matvec_nc(enc, kk, kout, 0);
        match vkey {
            Some((vk, vout)) => {
                self.record_matvec_nc(enc, vk, vout, 0);
            }
            None => {
                enc.copy_buffer_to_buffer(&kybuf, 0, &self.attn_vscratch, 0, (kv_dim * 4) as u64);
            }
        }
        self.record_prep(enc, false, &bg_q, heads);
        self.record_prep(enc, false, &bg_k, kvh);
        self.record_prep(enc, true, &bg_v, kvh);
        let koff = (pos * kv_dim * 4) as u64;
        enc.copy_buffer_to_buffer(&kybuf, 0, &kv_kbuf, koff, (kv_dim * 4) as u64);
        enc.copy_buffer_to_buffer(&vsrc, 0, &kv_vbuf, koff, (kv_dim * 4) as u64);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("attn-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_attn);
            pass.set_bind_group(0, &bg_attn, &[]);
            pass.dispatch_workgroups(heads as u32, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("q8-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if q4_i8_v2() || q4_i8_v3() || q4_i8_v4() { &self.pipeline_q8_v2 } else { &self.pipeline_q8 });
            pass.set_bind_group(0, &bg_q8, &[]);
            pass.dispatch_workgroups(((heads * hd) / 32) as u32, 1, 1);
        }
        self.record_matvec_nc(enc, ok, oout, 0);
        self.attn_kv.get_mut(&a.layer)?.filled = pos + 1;
        Some(())
    }

    /// Round 6: the FFN chain recorded into a caller-owned encoder —
    /// a mirror of matvec_ffn's record section. The input arrives
    /// already quantized in the shared XQ/XS buffers and the down
    /// output stays in its tensor's y buffer (no readback copy).
    fn record_ffn_resident(&mut self, enc: &mut wgpu::CommandEncoder, gate: (&str, &[u8], usize, usize), up: (&str, &[u8], usize, usize), down: (&str, &[u8], usize, usize), inn: usize, ps: &ParamSet) -> Option<()> {
        let (gk, graw, ginn, gout) = gate;
        let (uk, uraw, uinn, uout) = up;
        let (dk, draw, dinn, dout) = down;
        let _ = dout;
        if inn > self.xcap || ginn != inn || uinn != inn || gout != uout || dinn != gout || gout % 32 != 0 {
            return None;
        }
        self.ensure_tensor(gk, graw, ginn, gout, 0);
        self.ensure_tensor(uk, uraw, uinn, uout, 0);
        self.ensure_tensor(dk, draw, dinn, dout, 0);
        if !q4_i8() {
            return None;
        }
        let mode: u32 = 0;
        let mut pbytes = Vec::with_capacity(16);
        for v in [gout as u32, mode, 0u32, 0u32] {
            pbytes.extend_from_slice(&v.to_ne_bytes());
        }
        self.queue.write_buffer(&ps.act, 0, &pbytes);
        let (gybuf, uybuf) = {
            let g = self.tensors.get(gk)?;
            let u = self.tensors.get(uk)?;
            (g.ybuf.clone(), u.ybuf.clone())
        };
        let act_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("act_bg"),
            layout: &self.bgl_act,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: gybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: uybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.xqbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.xsbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ps.act.as_entire_binding() },
            ],
        });
        self.record_matvec_nc(enc, gk, gout, 0);
        self.record_matvec_nc(enc, uk, uout, 0);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("act-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if q4_i8_v2() || q4_i8_v3() || q4_i8_v4() { &self.pipeline_act_v2 } else { &self.pipeline_act });
            pass.set_bind_group(0, &act_bg, &[]);
            pass.dispatch_workgroups((gout / 32) as u32, 1, 1);
        }
        self.record_matvec_nc(enc, dk, dout, 0);
        Some(())
    }

    /// Round 6: allocate/grow the resident activation buffers (sized
    /// to the largest hidden seen; growth invalidates cached bind
    /// groups via lr_gen).
    fn lr_ensure(&mut self, n: usize) {
        if self.lr_xbuf.is_some() && self.lr_cap >= n {
            return;
        }
        let su = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        self.lr_xbuf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lr-x"), size: (n * 4) as u64, usage: su, mapped_at_creation: false,
        }));
        self.lr_hbuf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lr-h"), size: (n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        }));
        self.lr_rbuf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lr-readback"), size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        }));
        self.lr_cap = n;
        self.lr_gen = self.lr_gen.wrapping_add(1);
        self.lr_bgs.clear();
        self.lr_q8_bg = None;
    }

    fn lr_wbuf(&mut self, key: &str, w: &[f32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        if let Some(b) = self.lr_wbufs.get(key) {
            return b.clone();
        }
        let b = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lr-normw"), contents: f32_bytes(w), usage: wgpu::BufferUsages::STORAGE,
        });
        self.lr_wbufs.insert(key.to_string(), b.clone());
        b
    }

    fn lr_bg(&mut self, key: String, a: &wgpu::Buffer, b: &wgpu::Buffer, w: &wgpu::Buffer, p: &wgpu::Buffer, one: bool) -> wgpu::BindGroup {
        let map = if one { &mut self.lr_bgs1 } else { &mut self.lr_bgs };
        if let Some(g) = map.get(&key) {
            return g.clone();
        }
        let g = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lr-bg"),
            layout: &self.bgl_lr,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: p.as_entire_binding() },
            ],
        });
        let map = if one { &mut self.lr_bgs1 } else { &mut self.lr_bgs };
        map.insert(key, g.clone());
        g
    }

    /// Round 7: get-or-create the per-layer param buffers for
    /// one-submit mode (six tiny UNIFORM buffers per layer).
    fn os_params_for(&mut self, layer: usize) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
        while self.os_params.len() <= layer {
            self.os_params.push(None);
        }
        if self.os_params[layer].is_none() {
            let mk = |label: &str, size: u64| self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label), size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            });
            self.os_params[layer] = Some(OsParams {
                prep: mk("os-prep", 16),
                attn: mk("os-attn", 48),
                q8: mk("os-q8", 16),
                act: mk("os-act", 16),
                lra: mk("os-lra", 16),
                lrb: mk("os-lrb", 16),
            });
        }
        let p = self.os_params[layer].as_ref().expect("os params");
        (p.prep.clone(), p.attn.clone(), p.q8.clone(), p.act.clone(), p.lra.clone(), p.lrb.clone())
    }

    fn lr_norm_pass(&self, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lr-norm"), timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline_lr_norm);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    fn lr_add_pass(&self, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lr-add"), timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline_lr_add);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Quantize the resident norm output (lr_hbuf) into the shared
    /// XQ/XS buffers with the same kernel + selection the attention
    /// chain uses for its o-projection input.
    fn lr_quantize_h(&mut self, enc: &mut wgpu::CommandEncoder, n: usize) {
        if self.lr_q8_bg.is_none() {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lr-q8-bg"),
                layout: &self.bgl_q8,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.lr_hbuf.as_ref().expect("lr hbuf").as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.xqbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.xsbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.lr_q8_pbuf.as_entire_binding() },
                ],
            });
            self.lr_q8_bg = Some(bg);
        }
        let bg = self.lr_q8_bg.as_ref().expect("lr q8 bg").clone();
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lr-q8"), timestamp_writes: None,
        });
        pass.set_pipeline(if q4_i8_v2() || q4_i8_v3() || q4_i8_v4() { &self.pipeline_q8_v2 } else { &self.pipeline_q8 });
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((n / 32) as u32, 1, 1);
    }

    /// Round 8: lazily spawn the submitter thread. It owns only a
    /// Queue clone (wgpu 27 handles are thread-safe) and does
    /// nothing but recv -> submit, so the driver's in-flight
    /// window stays fed with no encode work in its loop.
    fn sub_sender(&mut self) -> std::sync::mpsc::SyncSender<SubMsg> {
        if let Some(tx) = &self.sub_tx {
            return tx.clone();
        }
        // Round 8 measured bounds: cap 64 and cap 4 both lost the
        // device (RADV command-submission memory pool exhausted by
        // encoded-but-unretired buffers); cap 1 completes but is
        // slower than legacy (encode-side wgpu calls contend with
        // the blocked queue.submit calls on the submitter thread).
        // Kept at 1: the only bound that does not kill the device.
        let (tx, rx) = std::sync::mpsc::sync_channel::<SubMsg>(1);
        let queue = self.queue.clone();
        std::thread::Builder::new()
            .name("uk-submitter".to_string())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        SubMsg::Cb(cb) => {
                            queue.submit(Some(cb));
                        }
                        SubMsg::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .expect("spawn uk-submitter");
        self.sub_tx = Some(tx.clone());
        tx
    }

    /// Round 8: hand a finished command buffer to the submitter
    /// thread. Falls back to a direct submit if the channel is
    /// gone (thread death), recovering the buffer from the error.
    fn sub_submit(&mut self, cb: wgpu::CommandBuffer) {
        let tx = self.sub_sender();
        match tx.send(SubMsg::Cb(cb)) {
            Ok(()) => {}
            Err(e) => {
                if let SubMsg::Cb(cb2) = e.0 {
                    self.queue.submit(Some(cb2));
                }
            }
        }
    }

    /// Round 8: FIFO flush marker: returns once the submitter
    /// thread has submitted everything queued before it.
    fn sub_flush(&mut self) {
        let tx = self.sub_sender();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
        if tx.send(SubMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }

    /// Round 6: upload the token's residual stream into lr_xbuf.
    fn resident_begin(&mut self, x: &[f32]) -> Option<()> {
        if r7_timing() {
            self.r7_tok_start = Some(std::time::Instant::now());
            self.r7_prep_ms = 0.0;
            self.r7_enc_ms = 0.0;
            self.r7_submit_ms = 0.0;
            self.r7_submit_max_ms = 0.0;
            self.r7_layers = 0;
        }
        if x.len() > self.xcap { return None; }
        self.lr_ensure(x.len());
        if self.lr_q8_n != x.len() {
            let mut qb = Vec::with_capacity(16);
            for v in [x.len() as u32, 0, 0, 0] {
                qb.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&self.lr_q8_pbuf, 0, &qb);
            self.lr_q8_n = x.len();
        }
        let xb = self.lr_xbuf.as_ref()?.clone();
        self.queue.write_buffer(&xb, 0, f32_bytes(x));
        if one_submit_enabled() {
            self.os_since_submit = 0;
            self.os_enc = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("os-token-enc"),
            }));
        }
        Some(())
    }

    /// Round 6: one full layer in ONE submit, no poll, no readback:
    /// norm -> quantize -> attention chain -> normed residual add ->
    /// norm -> quantize -> FFN chain -> normed residual add (x los).
    /// All fallible checks run before anything is recorded; the
    /// caller (gemma::forward_resident) pre-flights every layer and
    /// treats a None here as a mid-token failure.
    #[allow(clippy::too_many_arguments)]
    fn resident_layer(&mut self, a: &AttnArgs, q: (&str, &[u8], usize, usize), k: (&str, &[u8], usize, usize), v: Option<(&str, &[u8], usize, usize)>, o: (&str, &[u8], usize, usize), qn: &[f32], kn: &[f32], freqs: &[f32], gate: (&str, &[u8], usize, usize), up: (&str, &[u8], usize, usize), down: (&str, &[u8], usize, usize), attn_norm: (&str, &[f32]), post_attn_w: (&str, &[f32]), ffn_norm: (&str, &[f32]), post_ffw_w: (&str, &[f32]), los: f32) -> Option<()> {
        let hidden = attn_norm.1.len();
        let r7_t0 = if r7_timing() { Some(std::time::Instant::now()) } else { None };
        if !q4_i8() { return None; }
        if post_attn_w.1.len() != hidden || ffn_norm.1.len() != hidden || post_ffw_w.1.len() != hidden { return None; }
        let (gk, graw, ginn, gout) = gate;
        let (uk, uraw, uinn, uout) = up;
        let (dk, draw, dinn, dout) = down;
        let _ = (uout, dout);
        if ginn != hidden || uinn != hidden || gout != uout || dinn != gout || gout % 32 != 0 { return None; }
        let (qk, qraw, qinn, qout) = q;
        let (kk, kraw, kinn, kout) = k;
        let (ok, oraw, oinn, oout) = o;
        let _ = (qout, kout, oout);
        self.ensure_tensor(qk, qraw, qinn, qout, 0);
        self.ensure_tensor(kk, kraw, kinn, kout, 0);
        if let Some((vk, vraw, vinn, vout)) = v {
            self.ensure_tensor(vk, vraw, vinn, vout, 0);
        }
        self.ensure_tensor(ok, oraw, oinn, oout, 0);
        self.ensure_tensor(gk, graw, ginn, gout, 0);
        self.ensure_tensor(uk, uraw, uinn, uout, 0);
        self.ensure_tensor(dk, draw, dinn, dout, 0);
        let one = one_submit_enabled();
        // Round 8: submitter mode uses the same per-layer param
        // buffers / bg1 caches as one-submit mode (shared param
        // buffers would race once submit order decouples from
        // program order), but encodes a fresh encoder per layer
        // and hands it to the submitter thread.
        let sub = submitter_enabled() && !one;
        let use_os = one || sub;
        let (ps, lra, lrb) = if use_os {
            let t = self.os_params_for(a.layer);
            (ParamSet { prep: t.0, attn: t.1, q8: t.2, act: t.3 }, t.4, t.5)
        } else {
            (ParamSet { prep: self.prep_pbuf.clone(), attn: self.attn_pbuf.clone(), q8: self.q8_pbuf.clone(), act: self.act_pbuf.clone() }, self.lr_pbuf_a.clone(), self.lr_pbuf_b.clone())
        };
        // LR params: pbuf_a scale 1.0 (norms + attention add),
        // pbuf_b scale los (FFN add). Written before this layer's
        // submit; every pass in the submit sees its own buffer.
        {
            let mut pa = Vec::with_capacity(16);
            pa.extend_from_slice(&(hidden as u32).to_ne_bytes());
            pa.extend_from_slice(&a.eps.to_ne_bytes());
            pa.extend_from_slice(&1.0f32.to_ne_bytes());
            pa.extend_from_slice(&0u32.to_ne_bytes());
            self.queue.write_buffer(&lra, 0, &pa);
            let mut pb = Vec::with_capacity(16);
            pb.extend_from_slice(&(hidden as u32).to_ne_bytes());
            pb.extend_from_slice(&a.eps.to_ne_bytes());
            pb.extend_from_slice(&los.to_ne_bytes());
            pb.extend_from_slice(&0u32.to_ne_bytes());
            self.queue.write_buffer(&lrb, 0, &pb);
        }
        let xbuf = self.lr_xbuf.as_ref()?.clone();
        let hbuf = self.lr_hbuf.as_ref()?.clone();
        let oybuf = self.tensors.get(ok)?.ybuf.clone();
        let dybuf = self.tensors.get(dk)?.ybuf.clone();
        let w_attn = self.lr_wbuf(attn_norm.0, attn_norm.1);
        let w_pa = self.lr_wbuf(post_attn_w.0, post_attn_w.1);
        let w_ffn = self.lr_wbuf(ffn_norm.0, ffn_norm.1);
        let w_pf = self.lr_wbuf(post_ffw_w.0, post_ffw_w.1);
        let gen = self.lr_gen;
        let pbuf_a = lra;
        let pbuf_b = lrb;
        let bg_n1 = self.lr_bg(format!("{gen}:n:{}", attn_norm.0), &xbuf, &hbuf, &w_attn, &pbuf_a, use_os);
        let bg_a1 = self.lr_bg(format!("{gen}:a:{ok}:{}", post_attn_w.0), &oybuf, &xbuf, &w_pa, &pbuf_a, use_os);
        let bg_n2 = self.lr_bg(format!("{gen}:n:{}", ffn_norm.0), &xbuf, &hbuf, &w_ffn, &pbuf_a, use_os);
        let bg_a2 = self.lr_bg(format!("{gen}:a:{dk}:{}", post_ffw_w.0), &dybuf, &xbuf, &w_pf, &pbuf_b, use_os);
        let r7_t1 = if r7_timing() { Some(std::time::Instant::now()) } else { None };
        if let (Some(t0), Some(t1)) = (r7_t0, r7_t1) {
            self.r7_prep_ms += t1.duration_since(t0).as_secs_f64() * 1e3;
        }
        let mut enc = if one {
            match self.os_enc.take() {
                Some(e) => e,
                None => return None,
            }
        } else {
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lr-layer-enc"),
            })
        };
        self.lr_norm_pass(&mut enc, &bg_n1);
        self.lr_quantize_h(&mut enc, hidden);
        let rec_ok = self.record_attn_resident(&mut enc, a, q, k, v, o, qn, kn, freqs, hidden, &ps, use_os).is_some();
        if rec_ok {
            self.lr_add_pass(&mut enc, &bg_a1);
            self.lr_norm_pass(&mut enc, &bg_n2);
            self.lr_quantize_h(&mut enc, hidden);
            if self.record_ffn_resident(&mut enc, gate, up, down, hidden, &ps).is_none() {
                if one { self.os_enc = Some(enc); }
                return None;
            }
            self.lr_add_pass(&mut enc, &bg_a2);
        }
        if let Some(t1) = r7_t1 {
            self.r7_enc_ms += t1.elapsed().as_secs_f64() * 1e3;
        }
        if one {
            self.os_enc = Some(enc);
            if r7_timing() { self.r7_layers += 1; }
            if !rec_ok { return None; }
            self.os_since_submit += 1;
            if self.os_since_submit >= os_chunk() as u32 {
                self.os_since_submit = 0;
                if let Some(enc2) = self.os_enc.take() {
                    let r7_ts2 = if r7_timing() { Some(std::time::Instant::now()) } else { None };
                    self.queue.submit(Some(enc2.finish()));
                    if let Some(ts) = r7_ts2 {
                        let d = ts.elapsed().as_secs_f64() * 1e3;
                        self.r7_submit_ms += d;
                        if d > self.r7_submit_max_ms { self.r7_submit_max_ms = d; }
                    }
                }
                self.os_enc = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("os-token-enc"),
                }));
            }
        } else if sub {
            if !rec_ok { return None; }
            // Round 8: the encoder is dropped unsubmitted on the
            // failure path above; on success the finished buffer
            // goes to the submitter thread. The r7 "submit" phase
            // here measures the channel handoff, not queue.submit.
            let r7_ts = if r7_timing() { Some(std::time::Instant::now()) } else { None };
            self.sub_submit(enc.finish());
            if let Some(ts) = r7_ts {
                let d = ts.elapsed().as_secs_f64() * 1e3;
                self.r7_submit_ms += d;
                if d > self.r7_submit_max_ms { self.r7_submit_max_ms = d; }
                self.r7_layers += 1;
            }
        } else {
            if !rec_ok { return None; }
            let r7_ts = if r7_timing() { Some(std::time::Instant::now()) } else { None };
            self.queue.submit(Some(enc.finish()));
            if let Some(ts) = r7_ts {
                let d = ts.elapsed().as_secs_f64() * 1e3;
                self.r7_submit_ms += d;
                if d > self.r7_submit_max_ms { self.r7_submit_max_ms = d; }
                self.r7_layers += 1;
            }
        }
        Some(())
    }

    /// Round 6: read the resident residual stream back (the token's
    /// only poll + map).
    fn resident_end(&mut self, n: usize) -> Option<Vec<f32>> {
        if n > self.lr_cap { return None; }
        // Round 8: submitter mode (superseded by one-submit).
        let sub = submitter_enabled() && !one_submit_enabled();
        if one_submit_enabled() {
            if let Some(enc) = self.os_enc.take() {
                let r7_ts = if r7_timing() { Some(std::time::Instant::now()) } else { None };
                self.queue.submit(Some(enc.finish()));
                if let Some(ts) = r7_ts {
                    let d = ts.elapsed().as_secs_f64() * 1e3;
                    self.r7_submit_ms += d;
                    if d > self.r7_submit_max_ms { self.r7_submit_max_ms = d; }
                }
            }
        }
        let xb = self.lr_xbuf.as_ref()?.clone();
        let rb = self.lr_rbuf.as_ref()?.clone();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lr-end-enc"),
        });
        enc.copy_buffer_to_buffer(&xb, 0, &rb, 0, (n * 4) as u64);
        let r7_tes = if r7_timing() { Some(std::time::Instant::now()) } else { None };
        if sub {
            // Round 8: the readback copy goes through the channel
            // like every layer; the Flush ack proves it (and all
            // 48 layers before it) reached the queue before the
            // poll below. The r7 esub phase measures send + ack.
            self.sub_submit(enc.finish());
            self.sub_flush();
        } else {
            self.queue.submit(Some(enc.finish()));
        }
        let r7_esub_ms = r7_tes.map(|t| t.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let r7_tp = if r7_timing() { Some(std::time::Instant::now()) } else { None };
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let r7_poll_ms = r7_tp.map(|t| t.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
        rx.recv().ok()?.ok()?;
        if r7_timing() {
            if let Some(t0) = self.r7_tok_start.take() {
                eprintln!("R7TOK wall={:.1} prep={:.1} enc={:.1} submit={:.1} smax={:.1} esub={:.1} poll={:.1} layers={}",
                    t0.elapsed().as_secs_f64() * 1e3, self.r7_prep_ms, self.r7_enc_ms,
                    self.r7_submit_ms, self.r7_submit_max_ms, r7_esub_ms, r7_poll_ms, self.r7_layers);
            }
        }
        let data = slice.get_mapped_range();
        let mut y = vec![0f32; n];
        for i in 0..n {
            y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        }
        drop(data);
        rb.unmap();
        Some(y)
    }


    /// Step 10: adopt a CPU-built cache: upload its K/V into the
    /// GPU-resident ring and mark it filled. One-time per cache (e.g.
    /// after CPU prefill, before fused decode takes over).
    fn attn_kv_adopt(&mut self, layer: usize, owner: u64, kv_dim: usize, filled: usize, k: &[f32], v: &[f32]) -> Option<()> {
        if filled > ATTN_CAP { return None; }
        if k.len() != filled * kv_dim || v.len() != filled * kv_dim { return None; }
        self.attn_kv_ensure(layer, owner, kv_dim)?;
        {
            let kv = self.attn_kv.get(&layer)?;
            if kv.owner != owner { return None; }
            if kv.filled != 0 && kv.filled != filled { return None; }
        }
        let (kbuf, vbuf) = {
            let kv = self.attn_kv.get(&layer)?;
            (kv.kbuf.clone(), kv.vbuf.clone())
        };
        if filled > 0 {
            self.queue.write_buffer(&kbuf, 0, f32_bytes(k));
            self.queue.write_buffer(&vbuf, 0, f32_bytes(v));
        }
        self.attn_kv.get_mut(&layer)?.filled = filled;
        Some(())
    }

    /// Read one side (K or V) of a layer's GPU-resident KV back through
    /// the dump buffer. Used once per cache when it outgrows ATTN_CAP.
    fn attn_read_kv(&mut self, layer: usize, is_k: bool, n: usize) -> Option<Vec<f32>> {
        let src = {
            let kv = self.attn_kv.get(&layer)?;
            if is_k { kv.kbuf.clone() } else { kv.vbuf.clone() }
        };
        let need = (n * 4) as u64;
        if self.attn_dbuf.as_ref().map(|(s, _)| *s) < Some(need) {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("attn-dump"), size: need,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            });
            self.attn_dbuf = Some((need, buf));
        }
        let dbuf = self.attn_dbuf.as_ref()?.1.clone();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("attn-dump-enc"),
        });
        enc.copy_buffer_to_buffer(&src, 0, &dbuf, 0, (n * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        let slice = dbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let mut y = vec![0f32; n];
        for i in 0..n {
            y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        }
        drop(data);
        dbuf.unmap();
        Some(y)
    }

    /// Dump a layer's GPU-resident KV (positions 0..filled) for the
    /// one-time migration back to a CPU GemmaCache.
    fn attn_kv_dump(&mut self, layer: usize, owner: u64) -> Option<(Vec<f32>, Vec<f32>)> {
        let n = {
            let kv = self.attn_kv.get(&layer)?;
            if kv.owner != owner { return None; }
            kv.filled * kv.kv_dim
        };
        let k = self.attn_read_kv(layer, true, n)?;
        let v = self.attn_read_kv(layer, false, n)?;
        Some((k, v))
    }

    /// Step 3: several matvecs against the same x in ONE submit + one poll.
    fn matvec_batch(&mut self, reqs: &[(&str, &[u8], usize, usize, u32)], x: &[f32]) -> Option<Vec<Vec<f32>>> {
        if x.len() > self.xcap {
            return None;
        }
        for (key, raw, inn, out, kind) in reqs {
            self.ensure_tensor(key, raw, *inn, *out, *kind);
        }
        if (q4_i8() && reqs.iter().any(|r| r.4 == 0)) || (q6k_i8() && reqs.iter().any(|r| r.4 == 1)) {
            self.prep_i8(x);
        }
        self.queue.write_buffer(&self.xbuf, 0, f32_bytes(x));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("matvec-batch-enc"),
        });
        for (key, _, _, out, kind) in reqs {
            self.record_matvec(&mut enc, key, *out, *kind);
        }
        self.queue.submit(Some(enc.finish()));
        let mut rxs = Vec::with_capacity(reqs.len());
        for (key, _, _, _, _) in reqs {
            let tb = self.tensors.get(*key)?;
            let slice = tb.rbuf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            rxs.push(rx);
        }
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let mut ys = Vec::with_capacity(reqs.len());
        for ((key, _, _, out, _), rx) in reqs.iter().zip(rxs.iter()) {
            rx.recv().ok()?.ok()?;
            let tb = self.tensors.get(*key)?;
            let data = tb.rbuf.slice(..).get_mapped_range();
            let mut y = vec![0f32; *out];
            for i in 0..*out {
                y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
            }
            drop(data);
            tb.rbuf.unmap();
            ys.push(y);
        }
        Some(ys)
    }

    /// Step 5: token-batched matmul for prefill. Several Q4_0 tensors, each
    /// applied to the SAME token-major input `xs` (ntok x inn), in ONE
    /// submit. Returns per-tensor token-major outputs (ntok x out each).
    fn matvec_tokens_multi(&mut self, reqs: &[(&str, &[u8], usize, usize)], xs: &[f32], ntok: usize) -> Option<Vec<Vec<f32>>> {
        if ntok == 0 || ntok > 32 || reqs.is_empty() {
            return None;
        }
        let inn = reqs[0].2;
        if xs.len() != ntok * inn {
            return None;
        }
        for (key, raw, i2, out) in reqs {
            if *i2 != inn {
                return None;
            }
            self.ensure_tensor(key, raw, *i2, *out, 0);
        }
        // token-major input buffer, capacity 32 slots of inn
        if self.mm_xcap < 32 * inn {
            self.mm_xbuf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mm-x"),
                size: (32 * inn * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.mm_xcap = 32 * inn;
        }
        let max_out = reqs.iter().map(|r| r.3).max().unwrap_or(0);
        if self.mm_ycap < 32 * max_out {
            self.mm_ybuf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mm-y"),
                size: (32 * max_out * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.mm_ycap = 32 * max_out;
        }
        let total_out: usize = reqs.iter().map(|r| ntok * r.3).sum();
        if self.mm_rcap < total_out {
            self.mm_rbuf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mm-readback"),
                size: (total_out * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.mm_rcap = total_out;
        }
        let xbuf = self.mm_xbuf.as_ref()?;
        self.queue.write_buffer(xbuf, 0, f32_bytes(xs));
        let ybuf = self.mm_ybuf.as_ref()?.clone();
        let rbuf = self.mm_rbuf.as_ref()?.clone();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mm-enc"),
        });
        let mut roff = 0u64;
        for (key, _, _, out) in reqs {
            let tb = self.tensors.get(*key)?;
            let blocks = (inn / 32) as u32;
            let mut pbytes = Vec::with_capacity(16);
            for v in [blocks, inn as u32, *out as u32, ntok as u32] {
                pbytes.extend_from_slice(&v.to_ne_bytes());
            }
            let pbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mm-params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&pbuf, 0, &pbytes);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mm-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: tb.wbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: xbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: pbuf.as_entire_binding() },
                ],
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mm-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline_mm);
                pass.set_bind_group(0, &bg, &[]);
                let dx = (*out).min(65535) as u32;
                let dy = (*out as u32 + dx - 1) / dx;
                pass.dispatch_workgroups(dx, dy, 1);
            }
            enc.copy_buffer_to_buffer(&ybuf, 0, &rbuf, roff, (ntok * out * 4) as u64);
            roff += (ntok * out * 4) as u64;
        }
        self.queue.submit(Some(enc.finish()));
        let slice = rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let mut outs = Vec::with_capacity(reqs.len());
        let mut off = 0usize;
        for (_, _, _, out) in reqs {
            let n = ntok * out;
            let mut y = vec![0f32; n];
            for i in 0..n {
                let b = (off + i) * 4;
                y[i] = f32::from_le_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
            }
            outs.push(y);
            off += n;
        }
        drop(data);
        rbuf.unmap();
        Some(outs)
    }

    fn matvec_chunked(&mut self, raw: &[u8], inn: usize, out: usize, x: &[f32], kind: u32) -> Option<Vec<f32>> {
        const CHUNK: usize = 192 * 1024 * 1024;
        let row_bytes = raw.len() / out;
        let rows_per = (CHUNK / row_bytes).max(1).min(out);
        let blocks = if kind == 1 { (inn / 256) as u32 } else { (inn / 32) as u32 };
        // (re)allocate persistent chunk buffers if too small
        let need_w = (rows_per * row_bytes + 3) & !3;
        let need_y = rows_per * 4;
        let need_r = out * 4;
        if self.cwbuf.is_none()
            || self.cwcap < need_w
            || self.cycap < need_y
            || self.crcap < need_r
        {
            let wbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk-w-persistent"),
                size: need_w as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let ybuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk-y-persistent"),
                size: need_y as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk-r-persistent"),
                size: need_r as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("chunk-bg-persistent"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.xbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.pbuf.as_entire_binding() },
                ],
            });
            self.cwbuf = Some(wbuf);
            self.cybuf = Some(ybuf);
            self.crbuf = Some(rbuf);
            self.cbg = Some(bg);
            self.cwcap = need_w;
            self.cycap = need_y;
            self.crcap = need_r;
        }
        self.queue.write_buffer(&self.xbuf, 0, f32_bytes(x));
        let dbg = debug();
        let t_all = std::time::Instant::now();
        let mut t_write = 0.0f64;
        let mut t_submit = 0.0f64;
        let mut start = 0usize;
        while start < out {
            let rows = rows_per.min(out - start);
            let slice = &raw[start * row_bytes..(start + rows) * row_bytes];
            let tw0 = std::time::Instant::now();
            let wbuf = self.cwbuf.as_ref()?;
            if slice.len() % 4 == 0 {
                self.queue.write_buffer(wbuf, 0, slice);
            } else {
                let mut padded = slice.to_vec();
                while padded.len() % 4 != 0 {
                    padded.push(0);
                }
                self.queue.write_buffer(wbuf, 0, &padded);
            }
            let mut pbytes = Vec::with_capacity(16);
            for v in [blocks, inn as u32, rows as u32, 0u32] {
                pbytes.extend_from_slice(&v.to_ne_bytes());
            }
            self.queue.write_buffer(&self.pbuf, 0, &pbytes);
            if dbg { t_write += tw0.elapsed().as_secs_f64() * 1e3; }
            let ts0 = std::time::Instant::now();
            let ybuf = self.cybuf.as_ref()?;
            let rbuf = self.crbuf.as_ref()?;
            let bg = self.cbg.as_ref()?;
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("chunk-enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("chunk-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(if kind == 1 { &self.pipeline_q6k } else { &self.pipeline });
                pass.set_bind_group(0, bg, &[]);
                let dx = (rows as u32).min(65535);
                let dy = (rows as u32 + dx - 1) / dx;
                pass.dispatch_workgroups(dx, dy, 1);
            }
            enc.copy_buffer_to_buffer(ybuf, 0, rbuf, (start * 4) as u64, (rows * 4) as u64);
            self.queue.submit(Some(enc.finish()));
            if dbg { t_submit += ts0.elapsed().as_secs_f64() * 1e3; }
            start += rows;
        }
        let tp0 = std::time::Instant::now();
        let rbuf = self.crbuf.as_ref()?;
        let slice_r = rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice_r.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        if dbg {
            eprintln!("[gpu-dbg] chunked: write={:.1}ms submit={:.1}ms poll={:.1}ms total={:.1}ms",
                t_write, t_submit, tp0.elapsed().as_secs_f64() * 1e3, t_all.elapsed().as_secs_f64() * 1e3);
        }
        let data = slice_r.get_mapped_range();
        let mut y = vec![0f32; out];
        for i in 0..out {
            y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        }
        drop(data);
        rbuf.unmap();
        Some(y)
    }

    /// Register a tensor's weight + output buffers (once per key).
    fn ensure_tensor(&mut self, key: &str, raw: &[u8], inn: usize, out: usize, kind: u32) {
        use wgpu::util::DeviceExt;
    if !self.tensors.contains_key(key) {
        let wbuf = if raw.len() > 64 * 1024 * 1024 {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(key),
                size: ((raw.len() + 3) & !3) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let slice_sz = 64 * 1024 * 1024;
            let mut off = 0usize;
            while off < raw.len() {
                let n = slice_sz.min(raw.len() - off);
                self.queue.write_buffer(&buf, off as u64, &raw[off..off + n]);
                off += n;
                // Flush the staging belt every 128 MB so a big upload
                // does not accumulate its own size in staging buffers
                // on top of the resident total (transient-spike OOM).
                if off % (128 * 1024 * 1024) == 0 {
                    self.queue.submit([]);
                    let _ = self.device.poll(wgpu::PollType::Wait {
                        submission_index: None,
                        timeout: None,
                    });
                }
            }
            buf
        } else {
            let mut padded = raw.to_vec();
            while padded.len() % 4 != 0 {
                padded.push(0);
            }
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(key),
                contents: &padded,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let ybuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y"),
            size: (out * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (out * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Per-tensor params, written once: batching several matvecs into
        // one command buffer (step 3) requires params that do not change
        // between passes, so they cannot live in the shared pbuf.
        let blocks0 = if kind == 1 { (inn / 256) as u32 } else { (inn / 32) as u32 };
        let mut pbytes0 = Vec::with_capacity(16);
        for v in [blocks0, inn as u32, out as u32, 0u32] {
            pbytes0.extend_from_slice(&v.to_ne_bytes());
        }
        let pbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tensor-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&pbuf, 0, &pbytes0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("q4_0_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.xbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ybuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pbuf.as_entire_binding(),
                },
            ],
        });
        let bg_i8 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("q4_0_i8_bg"),
            layout: &self.bgl_i8,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.xqbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.xsbuf.as_entire_binding() },
            ],
        });
        self.tensors.insert(
            key.to_string(),
            TensorBufs {
                bg,
                bg_i8,
                wbuf,
                ybuf,
                rbuf,
                out,
                pbuf,
            },
        );
    }
    }


    /// Encode the matvec compute pass for tensor `tb` into `enc`
    /// (pipeline/bind-group selection shared by matvec and
    /// matvec_argmax). Caller handles activation prep + x upload.
    fn encode_matvec(&self, enc: &mut wgpu::CommandEncoder, tb: &TensorBufs, kind: u32) {
        let use_i8 = kind == 0 && q4_i8();
        let use_q6k_i8 = kind == 1 && q6k_i8();
        let use_i8_v2 = use_i8 && q4_i8_v2();
        let use_q6k_v2 = use_q6k_i8 && q6k_i8_v2();
        let use_i8_v3 = use_i8 && q4_i8_v3();
        let use_i8_v4 = use_i8 && q4_i8_v4();
        let use_q6k_v3 = use_q6k_i8 && q6k_i8_v3();
        let out = tb.out;
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("q4_0_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(if use_i8_v4 { &self.pipeline_i8_v4 } else if use_i8_v3 {
            &self.pipeline_i8_v3
        } else if use_q6k_v3 {
            &self.pipeline_q6k_i8_v3
        } else if use_i8_v2 {
            &self.pipeline_i8_v2
        } else if use_q6k_v2 {
            &self.pipeline_q6k_i8_v2
        } else if use_i8 {
            &self.pipeline_i8
        } else if use_q6k_i8 {
            &self.pipeline_q6k_i8
        } else if kind == 1 {
            &self.pipeline_q6k
        } else if q4_pf() {
            &self.pipeline_pf
        } else if q4_tile8x() {
            &self.pipeline_tile8x
        } else if q4_tile8() {
            &self.pipeline_tile8
        } else if q4_warp() {
            &self.pipeline_warp
        } else if q4_wg64() {
            &self.pipeline_wg64
        } else {
            &self.pipeline
        });
        pass.set_bind_group(0, if use_i8 || use_q6k_i8 { &tb.bg_i8 } else { &tb.bg }, &[]);
        let wgs = if (kind == 0 && (use_i8 || q4_tile8() || q4_tile8x() || q4_pf())) || use_q6k_i8 {
            (out + 31) / 32
        } else if kind == 0 && q4_warp() {
            (out + 7) / 8
        } else {
            out
        };
        let dx = wgs.min(65535) as u32;
        let dy = (wgs as u32 + dx - 1) / dx;
        pass.dispatch_workgroups(dx, dy, 1);
    }

    fn matvec(&mut self, key: &str, raw: &[u8], inn: usize, out: usize, x: &[f32], kind: u32) -> Option<Vec<f32>> {
        if inn > self.xcap {
            return None;
        }
        if raw.len() > 192 * 1024 * 1024
            && std::env::var("UNDERKEEL_GPU_CHUNKED").map(|v| v == "1").unwrap_or(false)
        {
            return self.matvec_chunked(raw, inn, out, x, kind);
        }
        self.ensure_tensor(key, raw, inn, out, kind);
        let use_i8 = kind == 0 && q4_i8();
        let use_q6k_i8 = kind == 1 && q6k_i8();
        if use_i8 || use_q6k_i8 {
            self.prep_i8(x);
        }
        self.queue.write_buffer(&self.xbuf, 0, f32_bytes(x));
        let tb = self.tensors.get(key)?;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("q4_0_enc"),
        });
        self.encode_matvec(&mut enc, tb, kind);
        enc.copy_buffer_to_buffer(&tb.ybuf, 0, &tb.rbuf, 0, (out * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        let slice = tb.rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let mut y = vec![0f32; out];
        for i in 0..out {
            y[i] = f32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        }
        drop(data);
        tb.rbuf.unmap();
        Some(y)
    }

    /// Matvec + GPU argmax in ONE submit: the output vector stays in
    /// the tensor's GPU y buffer, a two-stage reduction (2048
    /// elements/workgroup, then one workgroup over <=256 partials)
    /// writes (max bits, index) to an 8-byte result, and only those
    /// 8 bytes are read back. Comparison semantics match a CPU f32
    /// max scan with LAST-index tie-breaking (see argmax_enabled).
    /// None on any failure; the caller falls back to the
    /// full-logits path.
    fn matvec_argmax(&mut self, key: &str, raw: &[u8], inn: usize, out: usize, x: &[f32], kind: u32) -> Option<u32> {
        if inn > self.xcap || out == 0 || out > 2048 * 256 {
            return None;
        }
        if raw.len() > 192 * 1024 * 1024
            && std::env::var("UNDERKEEL_GPU_CHUNKED").map(|v| v == "1").unwrap_or(false)
        {
            return None; // the chunked path has no argmax variant
        }
        self.ensure_tensor(key, raw, inn, out, kind);
        let use_i8 = kind == 0 && q4_i8();
        let use_q6k_i8 = kind == 1 && q6k_i8();
        if use_i8 || use_q6k_i8 {
            self.prep_i8(x);
        }
        self.queue.write_buffer(&self.xbuf, 0, f32_bytes(x));
        let nwg = (out + 2047) / 2048;
        let mut pbytes = Vec::with_capacity(16);
        for v in [out as u32, 0u32, 0u32, 0u32] { pbytes.extend_from_slice(&v.to_ne_bytes()); }
        self.queue.write_buffer(&self.am_pbuf_a, 0, &pbytes);
        let mut pbytes_b = Vec::with_capacity(16);
        for v in [nwg as u32, 0u32, 0u32, 0u32] { pbytes_b.extend_from_slice(&v.to_ne_bytes()); }
        self.queue.write_buffer(&self.am_pbuf_b, 0, &pbytes_b);
        if !self.am_bg1.contains_key(key) {
            let bg = {
                let tb = self.tensors.get(key)?;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("argmax1_bg"),
                    layout: &self.bgl_am1,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: tb.ybuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.am_pval.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.am_pidx.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.am_pbuf_a.as_entire_binding() },
                    ],
                })
            };
            self.am_bg1.insert(key.to_string(), bg);
        }
        let tb = self.tensors.get(key)?;
        let bg1 = self.am_bg1.get(key)?;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("matvec_argmax_enc"),
        });
        self.encode_matvec(&mut enc, tb, kind);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("argmax1_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_am1);
            pass.set_bind_group(0, bg1, &[]);
            pass.dispatch_workgroups(nwg as u32, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("argmax2_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_am2);
            pass.set_bind_group(0, &self.am_bg2, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.am_result, 0, &self.am_rbuf, 0, 8);
        self.queue.submit(Some(enc.finish()));
        let slice = self.am_rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let idx = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        drop(data);
        self.am_rbuf.unmap();
        Some(idx)
    }
}

/// Q4_0 matvec on the GPU. None on any failure (caller falls back to CPU).
pub fn matvec_q4_0(key: &str, raw: &[u8], inn: usize, out: usize, x: &[f32]) -> Option<Vec<f32>> {
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec(key, raw, inn, out, x, 0)
}

/// Q6_K matvec on the GPU. None on any failure (caller falls back to CPU).
/// Batched matvecs against one x: one submit + one poll for the group.
/// `reqs` items are (key, raw, inn, out, kind), kind 0 = Q4_0, 1 = Q6_K.
pub fn matvec_batch(reqs: &[(&str, &[u8], usize, usize, u32)], x: &[f32]) -> Option<Vec<Vec<f32>>> {
    if !enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec_batch(reqs, x)
}

/// Step 9: fused FFN chain (gate/up -> activation -> down), ONE submit.
/// Reqs are (key, raw, inn, out) for gate, up, down — all Q4_0.
pub fn matvec_ffn(gate: (&str, &[u8], usize, usize), up: (&str, &[u8], usize, usize), down: (&str, &[u8], usize, usize), x: &[f32]) -> Option<Vec<f32>> {
    if !enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec_ffn(gate, up, down, x)
}

/// Step 10: fused attention chain (see GpuMatvec::matvec_attn).
/// Returns None when the flag is off, the GPU is unavailable, or the
/// chain rejects the arguments — callers fall back to the CPU path
/// only at token start (layer 0); see gemma::forward.
#[allow(clippy::too_many_arguments)]
pub fn matvec_attn(a: &AttnArgs, q: (&str, &[u8], usize, usize), k: (&str, &[u8], usize, usize), v: Option<(&str, &[u8], usize, usize)>, o: (&str, &[u8], usize, usize), x: &[f32], qn: &[f32], kn: &[f32], freqs: &[f32]) -> Option<Vec<f32>> {
    if !attn_fuse_enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec_attn(a, q, k, v, o, x, qn, kn, freqs)
}

/// Round 6: resident layer loop — upload the token's residual
/// stream (resident_begin), run each layer as ONE submit with the
/// norms/residuals folded in and no poll/readback (resident_layer),
/// then read the stream back once (resident_end). All three return
/// None when the resident flag is off.
pub fn resident_begin(x: &[f32]) -> Option<()> {
    if !resident_enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.resident_begin(x)
}

#[allow(clippy::too_many_arguments)]
pub fn resident_layer(a: &AttnArgs, q: (&str, &[u8], usize, usize), k: (&str, &[u8], usize, usize), v: Option<(&str, &[u8], usize, usize)>, o: (&str, &[u8], usize, usize), qn: &[f32], kn: &[f32], freqs: &[f32], gate: (&str, &[u8], usize, usize), up: (&str, &[u8], usize, usize), down: (&str, &[u8], usize, usize), attn_norm: (&str, &[f32]), post_attn_w: (&str, &[f32]), ffn_norm: (&str, &[f32]), post_ffw_w: (&str, &[f32]), los: f32) -> Option<()> {
    if !resident_enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.resident_layer(a, q, k, v, o, qn, kn, freqs, gate, up, down, attn_norm, post_attn_w, ffn_norm, post_ffw_w, los)
}

pub fn resident_end(n: usize) -> Option<Vec<f32>> {
    if !resident_enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.resident_end(n)
}

/// Step 10: read back one layer's GPU-resident KV for migration to a
/// CPU cache (used when a cache outgrows ATTN_CAP).
pub fn attn_kv_dump(cache_id: u64, layer: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    if !attn_fuse_enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.attn_kv_dump(layer, cache_id)
}


/// Step 10: adopt a CPU-built cache's KV into the GPU-resident ring
/// (one-time upload per layer; see GpuMatvec::attn_kv_adopt).
pub fn attn_kv_adopt(cache_id: u64, layer: usize, kv_dim: usize, filled: usize, k: &[f32], v: &[f32]) -> bool {
    if !attn_fuse_enabled() {
        return false;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = match cell.lock() { Ok(g) => g, Err(_) => return false };
    let g = match guard.as_mut() { Some(g) => g, None => return false };
    g.attn_kv_adopt(layer, cache_id, kv_dim, filled, k, v).is_some()
}

/// Token-batched Q4_0 matmul (prefill): reqs are (key, raw, inn, out) all
/// sharing the token-major input `xs` (ntok x inn). One submit total.
pub fn matvec_tokens_multi(reqs: &[(&str, &[u8], usize, usize)], xs: &[f32], ntok: usize) -> Option<Vec<Vec<f32>>> {
    if !enabled() {
        return None;
    }
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec_tokens_multi(reqs, xs, ntok)
}

pub fn matvec_q6_k(key: &str, raw: &[u8], inn: usize, out: usize, x: &[f32]) -> Option<Vec<f32>> {
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec(key, raw, inn, out, x, 1)
}

/// Q6_K matvec + GPU argmax (Round 5): returns only the winning
/// index; the logits never leave the GPU. See matvec_argmax.
pub fn matvec_q6_k_argmax(key: &str, raw: &[u8], inn: usize, out: usize, x: &[f32]) -> Option<u32> {
    let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
    let mut guard = cell.lock().ok()?;
    let g = guard.as_mut()?;
    g.matvec_argmax(key, raw, inn, out, x, 1)
}

#[cfg(test)]
mod diag_tests {
    use super::*;

    #[test]
    fn diag_submit_overhead() {
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        // (a) empty encoder submit + poll(Wait): the floor of one sync.
        let n = 300;
        let t = std::time::Instant::now();
        for _ in 0..n {
            let enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("diag-empty") });
            g.queue.submit(Some(enc.finish()));
            let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        let empty_ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        // (b) one full small-matvec cycle (submit + kernel + map + poll +
        // copy-out): inn=out=3840 Q4_0 tensor (8.3 MB weights).
        let inn = 3840usize; let out = 3840usize;
        let row = inn / 32 * 18;
        let mut raw = vec![0u8; row * out];
        for i in 0..raw.len() { raw[i] = (i % 251) as u8; }
        for r in 0..out { raw[r * row] = 0x00; raw[r * row + 1] = 0x3c; }
        let x: Vec<f32> = (0..inn).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let _ = g.matvec("diag-sync", &raw, inn, out, &x, 0).expect("warm");
        let n2 = 100;
        let t = std::time::Instant::now();
        for _ in 0..n2 { let _ = g.matvec("diag-sync", &raw, inn, out, &x, 0).expect("matvec"); }
        let cyc_ms = t.elapsed().as_secs_f64() * 1e3 / n2 as f64;
        eprintln!("DIAG submit: empty submit+poll = {:.3} ms/call; small matvec full cycle = {:.3} ms/call (i8={})", empty_ms, cyc_ms, q4_i8());
    }

    fn diag_write_buffer_cost() {
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        let data = vec![0xabu8; 192 * 1024 * 1024];
        let buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-wb"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // warm
        g.queue.write_buffer(&buf, 0, &data);
        g.queue.submit([]);
        let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let t = std::time::Instant::now();
        let n = 5;
        for _ in 0..n {
            g.queue.write_buffer(&buf, 0, &data);
            g.queue.submit([]);
        }
        let tw = t.elapsed().as_secs_f64() / n as f64;
        let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let tt = t.elapsed().as_secs_f64() / n as f64;
        eprintln!("DIAG write_buffer 192MB: enqueue {:.1} ms/call, enqueue+drain {:.1} ms/call", tw * 1e3, tt * 1e3);
    }

    #[test]
    fn diag_stream_strided() {
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        // Same buffer/traffic as diag_stream_ceiling, but each thread reads
        // 5 u32 words per 18-byte block, strided like the Q4_0 kernel:
        // thread t handles blocks t, t+256, ... within its workgroup span.
        const WGSL_STR: &str = r#"
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
var<workgroup> partials: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nw: vec3<u32>) {
    let t = lid.x;
    let nwords = arrayLength(&W);
    let nblocks = nwords * 4u / 18u;
    let wgs_total = nw.x;
    var acc = 0.0;
    // each workgroup takes a contiguous span of blocks
    let per_wg = (nblocks + wgs_total - 1u) / wgs_total;
    let start = wg.x * per_wg;
    let end = min(start + per_wg, nblocks);
    for (var b = start + t; b < end; b += 256u) {
        let boff = b * 18u;
        let w0 = boff >> 2u;
        var v = 0u;
        v += W[w0];
        v += W[w0 + 1u];
        v += W[w0 + 2u];
        v += W[w0 + 3u];
        v += W[w0 + 4u];
        acc += f32(v & 0xffu);
    }
    partials[t] = acc;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (t < st) { partials[t] += partials[t + st]; }
        workgroupBarrier();
    }
    if (t == 0u) { Y[wg.x] = partials[0]; }
}
"#;
        let n = 128 * 1024 * 1024usize; // 512 MB of f32 = 128M u32
        let data = vec![1.0f32; n];
        let wbuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-str-w"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slice_sz = 64 * 1024 * 1024;
        let bytes = f32_bytes(&data);
        let mut off = 0usize;
        while off < bytes.len() {
            let m = slice_sz.min(bytes.len() - off);
            g.queue.write_buffer(&wbuf, off as u64, &bytes[off..off + m]);
            off += m;
            if off % (128 * 1024 * 1024) == 0 {
                g.queue.submit([]);
                let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
        }
        let ybuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-str-y"),
            size: 4 * 1024 * 1024,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diag-str"),
            source: wgpu::ShaderSource::Wgsl(WGSL_STR.into()),
        });
        let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("diag-str-pll"),
            bind_group_layouts: &[&g.bgl],
            push_constant_ranges: &[],
        });
        let pipeline = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diag-str"),
            layout: Some(&pll),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag-str-bg"),
            layout: &g.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g.xbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: g.pbuf.as_entire_binding() },
            ],
        });
        let run = |g: &GpuMatvec, wgs: u32| {
            let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("diag-str-enc") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("diag-str-pass"), timestamp_writes: None });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wgs, 1, 1);
            }
            g.queue.submit(Some(enc.finish()));
            let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        };
        run(g, 8192);
        for wgs in [8192u32, 65535] {
            let t = std::time::Instant::now();
            let iters = 10;
            for _ in 0..iters {
                run(g, wgs);
            }
            let dt = t.elapsed().as_secs_f64() / iters as f64;
            eprintln!("DIAG strided wg={}: {:.2} ms = {:.2} GB/s", wgs, dt * 1e3, (n * 4) as f64 / 1e9 / dt);
        }
    }

    #[test]
    fn diag_stream_ceiling() {
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        const WGSL_SUM: &str = r#"
@group(0) @binding(0) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
var<workgroup> partials: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nw: vec3<u32>) {
    let t = lid.x;
    let total = arrayLength(&W);
    let stride = nw.x * 256u;
    var acc = vec4<f32>(0.0);
    var i = wg.x * 256u + t;
    for (; i < total; i += stride) {
        acc += W[i];
    }
    partials[t] = acc.x + acc.y + acc.z + acc.w;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (t < st) { partials[t] += partials[t + st]; }
        workgroupBarrier();
    }
    if (t == 0u) { Y[wg.x] = partials[0]; }
}
"#;
        let n = 128 * 1024 * 1024usize; // 512 MB of f32
        let data = vec![1.0f32; n];
        let wbuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-stream-w"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slice_sz = 64 * 1024 * 1024;
        let bytes = f32_bytes(&data);
        let mut off = 0usize;
        while off < bytes.len() {
            let m = slice_sz.min(bytes.len() - off);
            g.queue.write_buffer(&wbuf, off as u64, &bytes[off..off + m]);
            off += m;
            if off % (128 * 1024 * 1024) == 0 {
                g.queue.submit([]);
                let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            }
        }
        let ybuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-stream-y"),
            size: 4 * 1024 * 1024,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diag-sum"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SUM.into()),
        });
        let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("diag-sum-pll"),
            bind_group_layouts: &[&g.bgl],
            push_constant_ranges: &[],
        });
        let pipeline = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diag-sum"),
            layout: Some(&pll),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag-sum-bg"),
            layout: &g.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g.xbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: g.pbuf.as_entire_binding() },
            ],
        });
        let run = |g: &GpuMatvec, wgs: u32| {
            let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("diag-sum-enc") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("diag-sum-pass"), timestamp_writes: None });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wgs, 1, 1);
            }
            g.queue.submit(Some(enc.finish()));
            let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        };
        run(g, 8192);
        for wgs in [1024u32, 8192, 65535] {
            let t = std::time::Instant::now();
            let iters = 10;
            for _ in 0..iters {
                run(g, wgs);
            }
            let dt = t.elapsed().as_secs_f64() / iters as f64;
            eprintln!("DIAG stream wg={}: {:.2} ms = {:.2} GB/s", wgs, dt * 1e3, (n * 4) as f64 / 1e9 / dt);
        }
    }

    #[test]
    fn diag_resident_head() {
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        let inn = 3840usize;
        let out = 262144usize;
        let row = inn / 256 * 210;
        let mut raw = vec![0u8; row * out];
        let mut seed = 0x7777abcdu32;
        for v in raw.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed >> 24) as u8;
        }
        for r in 0..out {
            for b in 0..inn / 256 {
                raw[r * row + b * 210 + 208] = 0x00;
                raw[r * row + b * 210 + 209] = 0x3c;
            }
        }
        let mut x = vec![0f32; inn];
        for i in 0..inn {
            x[i] = (((i * 7919) % 200) as f32 / 100.0) - 1.0;
        }
        // resident buffer, uploaded in 64 MB write_buffer slices
        let wbuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-resident-w"),
            size: ((raw.len() + 3) & !3) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let t = std::time::Instant::now();
        let slice_sz = 64 * 1024 * 1024;
        let mut off = 0usize;
        while off < raw.len() {
            let n = slice_sz.min(raw.len() - off);
            g.queue.write_buffer(&wbuf, off as u64, &raw[off..off + n]);
            off += n;
        }
        g.queue.submit([]);
        let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        eprintln!("DIAG resident upload 826MB: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        let ybuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-resident-y"),
            size: (out * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag-resident-r"),
            size: (out * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag-resident-bg"),
            layout: &g.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g.xbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: g.pbuf.as_entire_binding() },
            ],
        });
        let run_once = |g: &GpuMatvec| {
            let mut pbytes = Vec::with_capacity(16);
            for v in [(inn / 256) as u32, inn as u32, out as u32, 0u32] {
                pbytes.extend_from_slice(&v.to_ne_bytes());
            }
            g.queue.write_buffer(&g.pbuf, 0, &pbytes);
            g.queue.write_buffer(&g.xbuf, 0, f32_bytes(&x));
            let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("diag-enc") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("diag-pass"), timestamp_writes: None });
                pass.set_pipeline(&g.pipeline_q6k);
                pass.set_bind_group(0, &bg, &[]);
                let dx = (out as u32).min(65535);
                let dy = (out as u32 + dx - 1) / dx;
                pass.dispatch_workgroups(dx, dy, 1);
            }
            enc.copy_buffer_to_buffer(&ybuf, 0, &rbuf, 0, (out * 4) as u64);
            g.queue.submit(Some(enc.finish()));
            let slice_r = rbuf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice_r.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            rx.recv().unwrap().unwrap();
            let data = slice_r.get_mapped_range();
            let y0 = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            drop(data);
            rbuf.unmap();
            y0
        };
        let y0 = run_once(g);
        eprintln!("DIAG resident head y[0]={:.3}", y0);
        let t = std::time::Instant::now();
        let iters = 10;
        for _ in 0..iters {
            let _ = run_once(g);
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!("DIAG resident head: {:.2} ms/call = {:.2} GB/s", dt * 1e3, (row * out) as f64 / 1e9 / dt);
    }


    #[test]
    fn diag_dot4_packed() {
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        const S: &str = r#"
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(1)
fn main() {
    let a = 0xFC03FE01u;
    let b = 0x08070605u;
    Y[0] = f32(dot4I8Packed(a, b));
    Y[1] = f32(dot4U8Packed(a, b));
}
"#;
        let ybuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dot4-y"), size: 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dot4-r"), size: 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dot4"), source: wgpu::ShaderSource::Wgsl(S.into()),
        });
        let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dot4-pll"), bind_group_layouts: &[&g.bgl], push_constant_ranges: &[],
        });
        let pipeline = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dot4"), layout: Some(&pll), module: &module,
            entry_point: Some("main"), compilation_options: Default::default(), cache: None,
        });
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dot4-bg"), layout: &g.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: g.xbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g.xbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ybuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: g.pbuf.as_entire_binding() },
            ],
        });
        let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dot4-enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("dot4-pass"), timestamp_writes: None });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ybuf, 0, &rbuf, 0, 8);
        g.queue.submit(Some(enc.finish()));
        let slice = rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let y0 = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let y1 = f32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        drop(data);
        rbuf.unmap();
        eprintln!("DIAG dot4: I8={} (want -18) U8={} (want 3566)", y0, y1);
        assert_eq!(y0, -18.0);
        assert_eq!(y1, 3566.0);
    }

    #[test]
    fn i8_matvec_diag() {
        fn f32_to_f16(v: f32) -> u16 {
            let b = v.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = ((b >> 23) & 0xff) as i32 - 112;
            let mant = b & 0x7fffff;
            if exp <= 0 { return sign; }
            if exp >= 31 { return sign | 0x7c00; }
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
        let inn = 3840usize;
        let out = 15360usize;
        let blocks = inn / 32;
        let row = blocks * 18;
        let mut s: u64 = 0x9e3779b97f4a7c15;
        let mut rnd = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let mut raw = vec![0u8; row * out];
        for r in 0..out {
            for b in 0..blocks {
                let o = r * row + b * 18;
                let d = 0.01 + (rnd() % 100) as f32 * 0.0004;
                raw[o..o + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for i in 0..16 {
                    raw[o + 2 + i] = (rnd() & 0xff) as u8;
                }
            }
        }
        let mut x = vec![0f32; inn];
        for v in x.iter_mut() {
            *v = (rnd() % 3000) as f32 / 1000.0 - 1.5;
        }
        // scalar reference, ALL rows (the gate that caught the fake 71 GB/s)
        let mut yref = vec![0f32; out];
        for r in 0..out {
            yref[r] = crate::gemma::matvec_q4_0_row(&raw[r * row..(r + 1) * row], &x);
        }
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        let y = g.matvec("i8diag", &raw, inn, out, &x, 0).expect("gpu matvec");
        let mut sr = 0f64;
        for i in 0..out {
            sr += (yref[i] as f64) * (yref[i] as f64);
        }
        let rms_ref = (sr / out as f64).sqrt() as f32;
        let mut max_abs = 0f32;
        let mut se = 0f64;
        let mut bad = 0usize;
        for i in 0..out {
            let e = (y[i] - yref[i]).abs();
            max_abs = max_abs.max(e);
            se += (e as f64) * (e as f64);
            // bad = error large BOTH vs the row value and vs typical magnitude
            if e > 0.05 * yref[i].abs() + 0.10 * rms_ref { bad += 1; }
        }
        let rms_rel = ((se / out as f64).sqrt() / (sr / out as f64).sqrt()) as f32;
        eprintln!("I8DIAG mode_i8={} rms_ref={:.3} max_abs={:.4} rms_rel={:.5} bad_rows={}/{}", q4_i8(), rms_ref, max_abs, rms_rel, bad, out);
        if q4_i8() {
            assert!(rms_rel < 0.015, "i8 rms_rel too high: {}", rms_rel);
            assert_eq!(bad, 0, "rows beyond tol: {}", bad);
        } else {
            assert!(rms_rel < 0.001, "f32 rms_rel too high: {}", rms_rel);
            assert_eq!(bad, 0, "rows beyond tol: {}", bad);
        }
        // bench
        for _ in 0..3 {
            let _ = g.matvec("i8diag", &raw, inn, out, &x, 0).unwrap();
        }
        let t = std::time::Instant::now();
        let iters = 20;
        for _ in 0..iters {
            let _ = g.matvec("i8diag", &raw, inn, out, &x, 0).unwrap();
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!("I8DIAG bench mode_i8={}: {:.3} ms/call = {:.2} GB/s ({} bytes)", q4_i8(), dt * 1e3, raw.len() as f64 / 1e9 / dt, raw.len());
    }

    #[test]
    fn q6k_i8_matvec_diag() {
        fn f32_to_f16(v: f32) -> u16 {
            let b = v.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = ((b >> 23) & 0xff) as i32 - 112;
            let mant = b & 0x7fffff;
            if exp <= 0 { return sign; }
            if exp >= 31 { return sign | 0x7c00; }
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
        let inn = 3840usize;
        let out = 15360usize;
        let blocks = inn / 256;
        let row = blocks * 210;
        let mut s: u64 = 0x2545f4914f6cdd1d;
        let mut rnd = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let mut raw = vec![0u8; row * out];
        for r in 0..out {
            for b in 0..blocks {
                let o = r * row + b * 210;
                for i in 0..208 {
                    raw[o + i] = (rnd() & 0xff) as u8;
                }
                // scales: small signed values
                for i in 0..16 {
                    raw[o + 192 + i] = ((rnd() % 9) as i32 - 4) as i8 as u8;
                }
                let d = 0.005 + (rnd() % 100) as f32 * 0.0002;
                raw[o + 208..o + 210].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            }
        }
        let mut x = vec![0f32; inn];
        for v in x.iter_mut() {
            *v = (rnd() % 3000) as f32 / 1000.0 - 1.5;
        }
        let mut yref = vec![0f32; out];
        let mut wrow = vec![0f32; inn];
        for r in 0..out {
            // main no longer has gemma::matvec_q6_k_row; the oracle is
            // dequant_q6_k_row + a plain sequential dot (same math and
            // accumulation order as the removed helper).
            crate::gemma::dequant_q6_k_row(&raw[r * row..(r + 1) * row], &mut wrow);
            let mut acc = 0.0f32;
            for i in 0..inn { acc += wrow[i] * x[i]; }
            yref[r] = acc;
        }
        let cell = GPU.get_or_init(|| Mutex::new(GpuMatvec::new()));
        let mut guard = cell.lock().unwrap();
        let g = guard.as_mut().expect("gpu init");
        let y = g.matvec("q6ki8diag", &raw, inn, out, &x, 1).expect("gpu q6k matvec");
        let mut sr = 0f64;
        for i in 0..out {
            sr += (yref[i] as f64) * (yref[i] as f64);
        }
        let rms_ref = (sr / out as f64).sqrt() as f32;
        let mut max_abs = 0f32;
        let mut se = 0f64;
        let mut bad = 0usize;
        for i in 0..out {
            let e = (y[i] - yref[i]).abs();
            max_abs = max_abs.max(e);
            se += (e as f64) * (e as f64);
            if e > 0.05 * yref[i].abs() + 0.10 * rms_ref { bad += 1; }
        }
        let rms_rel = ((se / out as f64).sqrt() / (sr / out as f64).sqrt()) as f32;
        eprintln!("Q6KI8DIAG mode_i8={} rms_ref={:.3} max_abs={:.4} rms_rel={:.5} bad_rows={}/{}", q6k_i8(), rms_ref, max_abs, rms_rel, bad, out);
        if q6k_i8() {
            assert!(rms_rel < 0.015, "q6k i8 rms_rel too high: {}", rms_rel);
            assert_eq!(bad, 0, "rows beyond tol: {}", bad);
        } else {
            assert!(rms_rel < 0.001, "q6k f32 rms_rel too high: {}", rms_rel);
            assert_eq!(bad, 0, "rows beyond tol: {}", bad);
        }
        for _ in 0..3 {
            let _ = g.matvec("q6ki8diag", &raw, inn, out, &x, 1).unwrap();
        }
        let t = std::time::Instant::now();
        let iters = 20;
        for _ in 0..iters {
            let _ = g.matvec("q6ki8diag", &raw, inn, out, &x, 1).unwrap();
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!("Q6KI8DIAG bench mode_i8={}: {:.3} ms/call = {:.2} GB/s ({} bytes)", q6k_i8(), dt * 1e3, raw.len() as f64 / 1e9 / dt, raw.len());
    }
}

