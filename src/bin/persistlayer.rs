// This harness drives the Metal framework directly and is macOS-only;
// off macOS the bin builds as a stub so the workspace compiles.
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn main() {}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod imp {
// ROUND17 Phase 13 — persistent-layer milestone 1 (harness-only, engine untouched).
// One MoE layer's expert block (router -> topk -> dual gate+up -> down ->
// combine -> ResNorm) as a SINGLE persistent dispatch, vs the same phase
// code staged as separate dispatches, vs a CPU reference that dequantizes
// with the engine's own keel::dequant_q4k_row.
// Shapes are the real Qwen3-MoE ones: hidden 2048, ff 768, 128 experts,
// k=8, Q4_K weights (synthetic bytes, valid block structure).
// Cross-threadgroup phase handoff: monotonic atomic counter barrier
// (arrive-and-spin, self-terminating check limit -> stuck flag), seq_cst
// device fence after arrival; ALL cross-phase payloads travel through
// device buffers read only after a barrier (the C4 discipline).
// Usage:
//   persistlayer check            correctness + determinism gates
//   persistlayer stress [n]       n varied-input runs vs CPU reference
//   persistlayer bench [iters]    persistent vs staged median per-layer time
//   persistlayer probe <grid>     one grid size, correctness-lite, RESULT line
use metal::*;
use std::time::Instant;

const HIDDEN: usize = 2048;
const FF: usize = 768;
const NEXP: usize = 128;
const KSEL: usize = 8;
const EPS: f32 = 1e-6;
const ROWB_GATE: usize = (HIDDEN / 256) * 144; // Q4_K bytes per gate/up row
const ROWB_DOWN: usize = (FF / 256) * 144; // Q4_K bytes per down row

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint HIDDEN = 2048u;
constant uint FF = 768u;
constant uint NEXP = 128u;
constant uint KSEL = 8u;

inline float hbits(device const uchar* p) {
    ushort b = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(b));
}
inline void gsm(device const uchar* sc, uint j, thread float& s, thread float& m) {
    if (j < 4u) { s = float(sc[j] & 63); m = float(sc[j + 4] & 63); }
    else {
        s = float((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4));
        m = float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}
// Dot of one Q4_K row-chunk (64 elems of superblock sb) with x.
inline float q4k_chunk_dot(device const uchar* blk, device const float* x, uint chunk) {
    float d = hbits(blk);
    float dmin = hbits(blk + 2);
    device const uchar* sc = blk + 4;
    device const uchar* qs = blk + 16;
    float s0, m0, s1, m1;
    gsm(sc, 2u * chunk, s0, m0);
    gsm(sc, 2u * chunk + 1u, s1, m1);
    float dd1 = d * s0, mm1 = dmin * m0, dd2 = d * s1, mm2 = dmin * m1;
    device const uchar* q = qs + chunk * 32u;
    uint base = chunk * 64u;
    float acc = 0.0f;
    for (uint l = 0u; l < 32u; l++) {
        uchar qb = q[l];
        acc += (dd1 * float(qb & 0xF) - mm1) * x[base + l];
        acc += (dd2 * float(qb >> 4) - mm2) * x[base + 32u + l];
    }
    return acc;
}
// Full row dot by one simdgroup: lane strides over (sb,chunk) items.
inline float q4k_row_dot(device const uchar* w, ulong rowidx, device const float* x, uint nb, uint lane) {
    device const uchar* rowp = w + rowidx * ulong(nb) * 144ul;
    float acc = 0.0f;
    uint items = nb * 4u;
    for (uint it = lane; it < items; it += 32u) {
        uint sb = it >> 2u, chunk = it & 3u;
        acc += q4k_chunk_dot(rowp + ulong(sb) * 144ul, x + sb * 256u, chunk);
    }
    return acc;
}

struct Bufs {
    device const float* x     [[buffer(0)]];
    device const float* bxin  [[buffer(1)]];
    device const float* wr    [[buffer(2)]];
    device const uchar* wg    [[buffer(3)]];
    device const uchar* wu    [[buffer(4)]];
    device const uchar* wd    [[buffer(5)]];
    device const float* wn    [[buffer(6)]];
    device float* logits      [[buffer(7)]];
    device uint* ids          [[buffer(8)]];
    device float* wts         [[buffer(9)]];
    device float* mid         [[buffer(10)]];
    device float* partial     [[buffer(11)]];
    device float* bxout       [[buffer(12)]];
    device float* bhout       [[buffer(13)]];
    device float* pss         [[buffer(14)]];
    device float* invbuf      [[buffer(15)]];
    device atomic_uint* bcnt  [[buffer(16)]];
    device atomic_uint* stuck [[buffer(17)]];
    constant uint& ntg        [[buffer(18)]];
    device float* pss2        [[buffer(19)]];
};

// ---- phases (shared by persistent + staged forms) ----
inline void phase_router(Bufs b, uint tg, uint sg, uint lane) {
    for (uint e2 = tg * 2u + sg; e2 < NEXP; e2 += b.ntg * 2u) {
        device const float* wrow = b.wr + ulong(e2) * HIDDEN;
        float acc = 0.0f;
        for (uint it = lane; it < 32u; it += 32u) {
            uint base = it * 64u;
            for (uint l = 0u; l < 64u; l++) acc += wrow[base + l] * b.x[base + l];
        }
        float v = simd_sum(acc);
        if (lane == 0u) b.logits[e2] = v;
    }
}
inline void phase_topk(Bufs b) {
    // softmax + top-k + renormalize (mirrors gguf_llm::route_topk, scale 1)
    float mx = b.logits[0];
    for (uint i = 1u; i < NEXP; i++) mx = max(mx, b.logits[i]);
    float probs[128];
    float sum = 0.0f;
    for (uint i = 0u; i < NEXP; i++) { probs[i] = exp(b.logits[i] - mx); sum += probs[i]; }
    for (uint i = 0u; i < NEXP; i++) probs[i] /= sum;
    float wsum = 0.0f;
    for (uint k = 0u; k < KSEL; k++) {
        uint best = 0u; float bv = -1.0f;
        for (uint i = 0u; i < NEXP; i++) if (probs[i] > bv) { bv = probs[i]; best = i; }
        b.ids[k] = best; b.wts[k] = bv; wsum += bv; probs[best] = -1.0f;
    }
    for (uint k = 0u; k < KSEL; k++) b.wts[k] /= wsum;
}
inline void phase_dual(Bufs b, uint tg, uint sg, uint lane) {
    const uint units = KSEL * (FF / 8u); // 768 units of 8 rows
    for (uint unit = tg; unit < units; unit += b.ntg) {
        uint s = unit / (FF / 8u);
        uint row0 = (unit % (FF / 8u)) * 8u;
        uint e = b.ids[s];
        for (uint r = 0u; r < 4u; r++) {
            uint row = row0 + sg * 4u + r;
            ulong gi = ulong(e) * FF + row;
            float gp = q4k_row_dot(b.wg, gi, b.x, HIDDEN / 256u, lane);
            float up = q4k_row_dot(b.wu, gi, b.x, HIDDEN / 256u, lane);
            float g = simd_sum(gp), u = simd_sum(up);
            if (lane == 0u) b.mid[s * FF + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}
inline void phase_down(Bufs b, uint tg, uint sg, uint lane) {
    const uint units = KSEL * HIDDEN;
    for (uint unit = tg * 2u + sg; unit < units; unit += b.ntg * 2u) {
        uint s = unit / HIDDEN;
        uint row = unit % HIDDEN;
        uint e = b.ids[s];
        float p = q4k_row_dot(b.wd, ulong(e) * HIDDEN + row, b.mid + s * FF, FF / 256u, lane);
        float v = simd_sum(p);
        if (lane == 0u) b.partial[s * HIDDEN + row] = v;
    }
}
inline void phase_combine_a(Bufs b, uint tg, uint tid) {
    // bxout = bxin + sum_s wts[s]*partial[s]; per-TG partial sumsq -> pss[tg]
    float ss = 0.0f;
    uint gid = tg * 64u + tid;
    if (gid < HIDDEN) {
        float acc = 0.0f;
        for (uint s = 0u; s < KSEL; s++) acc += b.wts[s] * b.partial[s * HIDDEN + gid];
        float v = b.bxin[gid] + acc;
        b.bxout[gid] = v;
        ss = v * v;
    }
    float sg_sum = simd_sum(ss);
    // per-simdgroup partials to distinct device slots (no threadgroup
    // memory in inline functions; slots are race-free by construction)
    if ((tid & 31u) == 0u) b.pss2[tg * 2u + (tid >> 5u)] = sg_sum;
}

// Grid barrier: tid0 arrives (relaxed atomic), spins with a hard check
// limit (deadlock becomes a stuck flag, never a hang), seq_cst fence,
// then a threadgroup barrier releases the rest of the TG.
inline bool grid_barrier(Bufs b, uint tg, uint tid, uint round) {
    // ALL threads of the TG must finish the phase (and issue their
    // device writes) before this TG's arrival is counted — otherwise a
    // fast tid0 can release other TGs while its own SG1 is still writing.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_fetch_add_explicit(b.bcnt, 1u, memory_order_relaxed);
        uint target = b.ntg * (round + 1u);
        uint checks = 0u;
        while (atomic_load_explicit(b.bcnt, memory_order_relaxed) < target) {
            if (atomic_load_explicit(b.stuck, memory_order_relaxed) != 0u) return false;
            checks += 1u;
            if (checks > 3000000u) {
                atomic_store_explicit(b.stuck, 1u, memory_order_relaxed);
                return false;
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return atomic_load_explicit(b.stuck, memory_order_relaxed) == 0u;
}

kernel void layer_persistent(Bufs b,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint sg = tid >> 5u, lane = tid & 31u;
    phase_router(b, tg, sg, lane);
    if (!grid_barrier(b, tg, tid, 0u)) return;
    if (tg == 0u && tid == 0u) phase_topk(b);
    if (!grid_barrier(b, tg, tid, 1u)) return;
    phase_dual(b, tg, sg, lane);
    if (!grid_barrier(b, tg, tid, 2u)) return;
    phase_down(b, tg, sg, lane);
    if (!grid_barrier(b, tg, tid, 3u)) return;
    phase_combine_a(b, tg, tid);
    if (!grid_barrier(b, tg, tid, 4u)) return;
    if (tg == 0u && tid == 0u) {
        float s = 0.0f;
        for (uint i = 0u; i < 2u * b.ntg; i++) s += b.pss2[i];
        b.invbuf[0] = 1.0f / sqrt(s / float(HIDDEN) + 1e-6f);
    }
    if (!grid_barrier(b, tg, tid, 5u)) return;
    uint gid = tg * 64u + tid;
    if (gid < HIDDEN) b.bhout[gid] = b.bxout[gid] * b.invbuf[0] * b.wn[gid];
}

// ---- staged form: identical phase code, separate dispatches ----
kernel void k_router(Bufs b, uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    phase_router(b, tg, tid >> 5u, tid & 31u);
}
kernel void k_topk(Bufs b, uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    if (tg == 0u && tid == 0u) phase_topk(b);
}
kernel void k_dual(Bufs b, uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    phase_dual(b, tg, tid >> 5u, tid & 31u);
}
kernel void k_down(Bufs b, uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    phase_down(b, tg, tid >> 5u, tid & 31u);
}
kernel void k_combine(Bufs b, uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    phase_combine_a(b, tg, tid);
}
kernel void k_norm(Bufs b, uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    float ss = 0.0f;
    for (uint i = tid; i < HIDDEN; i += 64u) { float v = b.bxout[i]; ss += v * v; }
    float sg_sum = simd_sum(ss);
    threadgroup float red[2];
    if (tid == 0u) { red[0] = 0.0f; red[1] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt((red[0] + red[1]) / float(HIDDEN) + 1e-6f);
    for (uint i = tid; i < HIDDEN; i += 64u) b.bhout[i] = b.bxout[i] * inv * b.wn[i];
}
"#;

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }
    fn f32(&mut self) -> f32 {
        ((self.next() % 2001) as f32 - 1000.0) * 0.0005
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00;
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

fn gen_q4k(rng: &mut XorShift, rows: usize, row_bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; rows * row_bytes];
    let nb = row_bytes / 144;
    let d = f32_to_f16_bits(0.002);
    let dmin = f32_to_f16_bits(0.0005);
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 144;
            v[off..off + 2].copy_from_slice(&d.to_le_bytes());
            v[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for i in 4..144 {
                v[off + i] = (rng.next() & 0xff) as u8;
            }
        }
    }
    v
}

struct World {
    dev: Device,
    queue: CommandQueue,
    pipes: std::collections::HashMap<String, ComputePipelineState>,
    bufs: Vec<Buffer>,
    pss2: Buffer,
    wr_cpu: Vec<f32>,
    wg_cpu: Vec<u8>,
    wu_cpu: Vec<u8>,
    wd_cpu: Vec<u8>,
    wn_cpu: Vec<f32>,
}

const NAMES: [&str; 6] = ["layer_persistent", "k_router", "k_topk", "k_dual", "k_down", "k_combine"];
// k_norm handled separately (name list extended below)

impl World {
    fn new() -> World {
        let dev = Device::system_default().expect("no metal device");
        let queue = dev.new_command_queue();
        let lib = dev
            .new_library_with_source(SRC, &CompileOptions::new())
            .expect("library compile failed");
        let mut pipes = std::collections::HashMap::new();
        for n in NAMES.iter().chain(["k_norm"].iter()) {
            let f = lib.get_function(n, None).unwrap_or_else(|_| panic!("function {n}"));
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .unwrap_or_else(|_| panic!("pipeline {n}"));
            pipes.insert(n.to_string(), p);
        }
        let mut rng = XorShift(0x9e3779b97f4a7c15);
        let wr_cpu: Vec<f32> = (0..NEXP * HIDDEN).map(|_| rng.f32() * 0.1).collect();
        let wn_cpu: Vec<f32> = (0..HIDDEN).map(|_| 1.0 + rng.f32() * 0.2).collect();
        let wg_cpu = gen_q4k(&mut rng, NEXP * FF, ROWB_GATE);
        let wu_cpu = gen_q4k(&mut rng, NEXP * FF, ROWB_GATE);
        let wd_cpu = gen_q4k(&mut rng, NEXP * HIDDEN, ROWB_DOWN);
        let mk = |bytes: &[u8]| {
            dev.new_buffer_with_data(
                bytes.as_ptr() as *const _,
                bytes.len() as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let mkf = |v: &[f32]| mk(bytemuck(v));
        let alloc = |nbytes: usize| dev.new_buffer(nbytes as u64, MTLResourceOptions::StorageModeShared);
        // buffer order matches MSL Bufs struct
        let bufs = vec![
            alloc(HIDDEN * 4),            // 0 x
            alloc(HIDDEN * 4),            // 1 bxin
            mkf(&wr_cpu),                 // 2 wr
            mk(&wg_cpu),                  // 3 wg
            mk(&wu_cpu),                  // 4 wu
            mk(&wd_cpu),                  // 5 wd
            mkf(&wn_cpu),                 // 6 wn
            alloc(NEXP * 4),              // 7 logits
            alloc(KSEL * 4),              // 8 ids
            alloc(KSEL * 4),              // 9 wts
            alloc(KSEL * FF * 4),         // 10 mid
            alloc(KSEL * HIDDEN * 4),     // 11 partial
            alloc(HIDDEN * 4),            // 12 bxout
            alloc(HIDDEN * 4),            // 13 bhout
            alloc(4096 * 4),              // 14 pss (max grid 4096)
            alloc(4),                     // 15 invbuf
            alloc(4),                     // 16 bcnt
            alloc(4),                     // 17 stuck
        ];
        let pss2 = dev.new_buffer(8192 * 4, MTLResourceOptions::StorageModeShared);
        World { dev, queue, pipes, bufs, pss2, wr_cpu, wg_cpu, wu_cpu, wd_cpu, wn_cpu }
    }

    fn set_inputs(&self, x: &[f32], bx: &[f32]) {
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.bufs[0].contents() as *mut f32, HIDDEN);
            std::ptr::copy_nonoverlapping(bx.as_ptr(), self.bufs[1].contents() as *mut f32, HIDDEN);
        }
    }
    fn reset_sync(&self) {
        unsafe {
            *(self.bufs[16].contents() as *mut u32) = 0;
            *(self.bufs[17].contents() as *mut u32) = 0;
        }
    }
    fn stuck(&self) -> u32 {
        unsafe { *(self.bufs[17].contents() as *const u32) }
    }
    fn read_out(&self) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        unsafe {
            let bx = std::slice::from_raw_parts(self.bufs[12].contents() as *const f32, HIDDEN).to_vec();
            let bh = std::slice::from_raw_parts(self.bufs[13].contents() as *const f32, HIDDEN).to_vec();
            let ids = std::slice::from_raw_parts(self.bufs[8].contents() as *const u32, KSEL).to_vec();
            (bx, bh, ids)
        }
    }

    fn dispatch(&self, enc: &ComputeCommandEncoderRef, name: &str, grid: u64, ntg: u32) {
        enc.set_compute_pipeline_state(&self.pipes[name]);
        for (i, b) in self.bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.set_buffer(19, Some(&self.pss2), 0);
        enc.set_bytes(18, 4, &ntg as *const u32 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            MTLSize { width: grid, height: 1, depth: 1 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
        enc.end_encoding();
    }
    fn run_persistent(&self, grid: u64) -> Option<f64> {
        self.run_persistent_mode(grid, false)
    }
    fn run_persistent_mode(&self, grid: u64, precise: bool) -> Option<f64> {
        self.reset_sync();
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        self.dispatch(enc, "layer_persistent", grid, grid as u32);
        let t0 = Instant::now();
        cmd.commit();
        if precise {
            cmd.wait_until_completed();
            if cmd.status() == MTLCommandBufferStatus::Error {
                return None;
            }
        } else if !wait(cmd, 30.0) {
            return None;
        }
        Some(t0.elapsed().as_secs_f64() * 1e3)
    }
    fn run_staged(&self, grid: u64) -> Option<f64> {
        self.run_staged_mode(grid, false)
    }
    fn run_staged_mode(&self, grid: u64, precise: bool) -> Option<f64> {
        let cmd = self.queue.new_command_buffer();
        let stages: [(&str, u64); 6] = [
            ("k_router", (NEXP / 2) as u64),
            ("k_topk", 1),
            ("k_dual", grid),
            ("k_down", grid),
            ("k_combine", grid),
            ("k_norm", 1),
        ];
        for (name, g) in stages {
            let enc = cmd.new_compute_command_encoder();
            self.dispatch(enc, name, g, grid as u32);
        }
        let t0 = Instant::now();
        cmd.commit();
        if precise {
            cmd.wait_until_completed();
            if cmd.status() == MTLCommandBufferStatus::Error {
                return None;
            }
        } else if !wait(cmd, 30.0) {
            return None;
        }
        Some(t0.elapsed().as_secs_f64() * 1e3)
    }
}

fn bytemuck(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn wait(cmd: &CommandBufferRef, secs: f64) -> bool {
    let t0 = Instant::now();
    loop {
        match cmd.status() {
            MTLCommandBufferStatus::Completed => return true,
            MTLCommandBufferStatus::Error => return false,
            _ => {
                if t0.elapsed().as_secs_f64() > secs {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }
}

// CPU reference: mirrors route_topk + ResNorm semantics; dequant via engine code.
fn cpu_ref(w: &World, x: &[f32], bx: &[f32]) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut logits = vec![0f32; NEXP];
    for e in 0..NEXP {
        let row = &w.wr_cpu[e * HIDDEN..(e + 1) * HIDDEN];
        logits[e] = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|z| (z - mx).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum;
    }
    let mut idx: Vec<usize> = (0..NEXP).collect();
    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    idx.truncate(KSEL);
    let ssum: f32 = idx.iter().map(|&i| probs[i]).sum();
    let ids: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
    let wts: Vec<f32> = idx.iter().map(|&i| probs[i] / ssum).collect();
    // experts
    let mut acc = vec![0f32; HIDDEN];
    let mut row = vec![0f32; HIDDEN.max(FF)];
    for (s, &e) in idx.iter().enumerate() {
        let e = e as usize;
        let mut mid = vec![0f32; FF];
        for r in 0..FF {
            let grow = &w.wg_cpu[(e * FF + r) * ROWB_GATE..(e * FF + r + 1) * ROWB_GATE];
            underkeel::keel::dequant_q4k_row(grow, &mut row[..HIDDEN]);
            let g: f32 = row[..HIDDEN].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let urow = &w.wu_cpu[(e * FF + r) * ROWB_GATE..(e * FF + r + 1) * ROWB_GATE];
            underkeel::keel::dequant_q4k_row(urow, &mut row[..HIDDEN]);
            let u: f32 = row[..HIDDEN].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (g / (1.0 + (-g).exp())) * u;
        }
        for r in 0..HIDDEN {
            let drow = &w.wd_cpu[(e * HIDDEN + r) * ROWB_DOWN..(e * HIDDEN + r + 1) * ROWB_DOWN];
            underkeel::keel::dequant_q4k_row(drow, &mut row[..FF]);
            let d: f32 = row[..FF].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            acc[r] += wts[s] * d;
        }
    }
    let mut bxout = vec![0f32; HIDDEN];
    for i in 0..HIDDEN {
        bxout[i] = bx[i] + acc[i];
    }
    let ss: f32 = bxout.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / HIDDEN as f32 + EPS).sqrt();
    let bhout: Vec<f32> = (0..HIDDEN).map(|i| bxout[i] * inv * w.wn_cpu[i]).collect();
    (ids, bxout, bhout)
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn gen_inputs(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = XorShift(seed);
    let x: Vec<f32> = (0..HIDDEN).map(|_| rng.f32()).collect();
    let bx: Vec<f32> = (0..HIDDEN).map(|_| rng.f32()).collect();
    (x, bx)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("check");
    let w = World::new();
    match mode {
        "check" => {
            let (x, bx) = gen_inputs(7);
            let (rids, rbx, rbh) = cpu_ref(&w, &x, &bx);
            w.set_inputs(&x, &bx);
            // staged
            let ms = w.run_staged(768).expect("staged timeout/error");
            let (sbx, sbh, sids) = w.read_out();
            println!("STAGED ms={ms:.3} ids_match={} bx_maxdiff={:.6} bh_maxdiff={:.6}",
                sids == rids, maxdiff(&sbx, &rbx), maxdiff(&sbh, &rbh));
            // persistent
            let ms = w.run_persistent(768).expect("persistent timeout/error");
            if w.stuck() != 0 {
                println!("PERSISTENT STUCK stuck={}", w.stuck());
                std::process::exit(2);
            }
            let (pbx, pbh, pids) = w.read_out();
            println!("PERSIST ms={ms:.3} ids_match={} bx_maxdiff={:.6} bh_maxdiff={:.6}",
                pids == rids, maxdiff(&pbx, &rbx), maxdiff(&pbh, &rbh));
            // determinism: 8 reps, bitwise
            let mut det = true;
            for _ in 0..8 {
                w.run_persistent(768).expect("persistent timeout/error");
                let (bx2, bh2, _) = w.read_out();
                if bx2.iter().zip(pbx.iter()).any(|(a, b)| a.to_bits() != b.to_bits())
                    || bh2.iter().zip(pbh.iter()).any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    det = false;
                }
            }
            println!("DETERMINISM bitwise_8reps={det}");
        }
        "stress" => {
            let n: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(48);
            let mut worst = 0f32;
            let mut idfails = 0;
            for i in 0..n {
                let (x, bx) = gen_inputs(1000 + i as u64 * 17);
                let (rids, _rbx, rbh) = cpu_ref(&w, &x, &bx);
                w.set_inputs(&x, &bx);
                if w.run_persistent(768).is_none() || w.stuck() != 0 {
                    println!("STRESS iter={i} FAILED stuck={}", w.stuck());
                    std::process::exit(2);
                }
                let (_bx2, bh2, pids) = w.read_out();
                if pids != rids {
                    idfails += 1;
                }
                worst = worst.max(maxdiff(&bh2, &rbh));
            }
            println!("STRESS n={n} id_fails={idfails} worst_bh_maxdiff={worst:.6}");
        }
        "bench" => {
            let iters: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(200);
            let (x, bx) = gen_inputs(7);
            w.set_inputs(&x, &bx);
            for _ in 0..10 {
                w.run_persistent_mode(768, true);
                w.run_staged_mode(768, true);
            }
            let mut tp = Vec::new();
            let mut ts = Vec::new();
            for _ in 0..iters {
                tp.push(w.run_persistent_mode(768, true).expect("persistent timeout"));
                ts.push(w.run_staged_mode(768, true).expect("staged timeout"));
            }
            println!("BENCH iters={iters} persistent_median_ms={:.4} staged_median_ms={:.4}",
                median(tp), median(ts));
        }
        "benchgrid" => {
            let grid: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(768);
            let iters: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(100);
            let (x, bx) = gen_inputs(7);
            w.set_inputs(&x, &bx);
            for _ in 0..10 {
                w.run_persistent_mode(grid, true);
            }
            if w.stuck() != 0 {
                println!("BENCHGRID grid={grid} STUCK");
                std::process::exit(2);
            }
            let mut tp = Vec::new();
            for _ in 0..iters {
                tp.push(w.run_persistent_mode(grid, true).expect("persistent timeout"));
            }
            println!("BENCHGRID grid={grid} iters={iters} median_ms={:.4} stuck={}", median(tp), w.stuck());
        }
        "probe" => {
            let grid: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(768);
            let (x, bx) = gen_inputs(7);
            let (rids, _rbx, rbh) = cpu_ref(&w, &x, &bx);
            w.set_inputs(&x, &bx);
            match w.run_persistent(grid) {
                None => {
                    println!("RESULT grid={grid} status=TIMEOUT_OR_ERROR stuck={}", w.stuck());
                    std::process::exit(3);
                }
                Some(ms) => {
                    let (_bx2, bh2, pids) = w.read_out();
                    let d = maxdiff(&bh2, &rbh);
                    println!("RESULT grid={grid} status=OK stuck={} ids_match={} bh_maxdiff={:.6} wall_ms={:.3}",
                        w.stuck(), pids == rids, d, ms);
                    if w.stuck() != 0 {
                        std::process::exit(2);
                    }
                }
            }
        }
        _ => {
            eprintln!("unknown mode {mode}");
            std::process::exit(1);
        }
    }
}
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn main() {
    imp::main();
}
