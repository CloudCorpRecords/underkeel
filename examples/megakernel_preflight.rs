// Megakernel milestone-1 occupancy pre-flight (Round 10). Standalone
// example; NOT wired into the engine. A "fat" litmus: the production
// Q4_0 i8 matvec inner loop (WGSL_I8_V2 body, verbatim math) over a
// real-shape dummy tensor (4096 rows x 120 blocks), plus a 32-deep
// live f32 register pad folded into the output, plus the Round 9
// epoch spin barrier between passes. Bisect W (workgroups of 256
// threads) to fix the safe wave budget at a representative register
// footprint BEFORE the real layer kernel is launched at that grid.
//
// usage: megakernel_preflight fat W ROUNDS SPINLIM
//   W       workgroups (256 threads each); waves = W * 4
//   ROUNDS  barrier rounds, one matvec pass before each
// Prints RESULT ... status=COMPLETE|SPINOUT; host timeout / device
// loss surfaces as a nonzero exit or HOST_TIMEOUT line.
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

const FAT_WGSL: &str = r#"
struct Params { nwg: u32, rounds: u32, spinlim: u32, blocks: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read_write> XQ: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> ST: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;
var<workgroup> partials: array<f32, 256>;
var<workgroup> tile: array<u32, 330>;
var<workgroup> shinv: f32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let wg = wid.x;
    let t = lid.x;
    let warp = t >> 3u;
    let lane = t & 7u;
    // register pad: 32 live f32 accumulators, churned by the matvec
    // loop and folded into the output so nothing is elided.
    var pad: array<f32, 32>;
    for (var i = 0u; i < 32u; i++) { pad[i] = f32(i) * 0.001 + f32(wg); }
    var checksum = 0.0;
    for (var r = 0u; r < P.rounds; r++) {
        // ---- one I8_V2-style matvec pass: 32 rows per WG-pass ----
        for (var r0 = wg * 32u; r0 < 4096u; r0 += P.nwg * 32u) {
            let row = r0 + warp;
            var acc = 0.0;
            if (row < 4096u) {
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
                    let xb = b * 8u;
                    var idot = 0;
                    idot += dot4I8Packed(ga & 0x0f0f0f0fu, atomicLoad(&XQ[xb]));
                    idot += dot4I8Packed(gb & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 1u]));
                    idot += dot4I8Packed(gc & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 2u]));
                    idot += dot4I8Packed(ge & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 3u]));
                    idot += dot4I8Packed((ga >> 4u) & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 4u]));
                    idot += dot4I8Packed((gb >> 4u) & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 5u]));
                    idot += dot4I8Packed((gc >> 4u) & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 6u]));
                    idot += dot4I8Packed((ge >> 4u) & 0x0f0f0f0fu, atomicLoad(&XQ[xb + 7u]));
                    let sb = P.blocks * 8u + b * 2u;
                    idot -= 8 * (bitcast<i32>(atomicLoad(&XQ[sb])) + bitcast<i32>(atomicLoad(&XQ[sb + 1u])));
                    let xs = bitcast<f32>(atomicLoad(&XQ[P.blocks * 4u + b]));
                    acc += d * xs * f32(idot);
                    pad[b & 31u] += acc * 0.0000001;
                }
            }
            partials[t] = acc;
            workgroupBarrier();
            if (lane == 0u && row < 4096u) {
                var sum = 0.0;
                for (var i = 0u; i < 8u; i++) { sum += partials[warp * 8u + i]; }
                OUT[row] = sum;
                checksum += sum;
            }
            workgroupBarrier();
        }
        // ---- epoch spin barrier (Round 9 protocol) ----
        if (t == 0u) {
            atomicAdd(&ST[0], 1u);
            let tgt = (r + 1u) * P.nwg;
            var spin = 0u;
            loop {
                if (atomicLoad(&ST[0]) >= tgt) { break; }
                spin = spin + 1u;
                if (spin > P.spinlim) { atomicStore(&ST[2], 1u); break; }
            }
            atomicStore(&ST[16u + wg], r + 1u);
        }
        workgroupBarrier();
        if (atomicLoad(&ST[2]) != 0u) { break; }
    }
    if (t == 0u) {
        var pf = 0.0;
        for (var i = 0u; i < 32u; i++) { pf += pad[i]; }
        OUT[4096u + wg] = checksum + pf;
        atomicAdd(&ST[1], 1u);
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
    println!(
        "LIMITS max_buffer_size={} max_storage_buffer_binding_size={} max_storage_buffers_per_shader_stage={} max_compute_workgroup_storage_size={}",
        alim.max_buffer_size, alim.max_storage_buffer_binding_size,
        alim.max_storage_buffers_per_shader_stage, alim.max_compute_workgroup_storage_size
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("preflight"),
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

fn readback(g: &Gpu, src: &wgpu::Buffer, bytes: u64) -> Option<Vec<u32>> {
    let stage = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(src, 0, &stage, 0, bytes);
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("");
    if mode != "fat" {
        eprintln!("usage: megakernel_preflight fat W ROUNDS SPINLIM");
        std::process::exit(2);
    }
    let p = |i: usize, d: u32| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (w, rounds, spinlim) = (p(2, 16), p(3, 48), p(4, 50_000_000));
    let g = setup();
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fat"),
        source: wgpu::ShaderSource::Wgsl(FAT_WGSL.into()),
    });
    let bgl = g.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fat_bgl"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
        ],
    });
    let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("fat_pll"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fat_pipe"),
        layout: Some(&pll),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // dummy Q4_0 tensor: 4096 rows x 120 blocks x 18 B
    let wbytes: u64 = 4096 * 120 * 18;
    let wbuf = sbuf(&g, wbytes, wgpu::BufferUsages::COPY_DST);
    let mut pattern = vec![0u32; 65536];
    for (i, x) in pattern.iter_mut().enumerate() {
        *x = (i as u32).wrapping_mul(2654435761) ^ 0x3c00_3c00; // f16 scale 1.0-ish low half
    }
    let mut off = 0u64;
    while off < wbytes {
        let n = (pattern.len() as u64 * 4).min(wbytes - off);
        g.queue.write_buffer(&wbuf, off, &u32_bytes(&pattern)[..n as usize]);
        off += n;
    }
    // XQ: 120 blocks -> 960 packed + 120 xs + 240 sums = 1320 words
    let xq = sbuf(&g, 1320 * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
    let mut xv = vec![0u32; 1320];
    for i in 0..960 {
        xv[i] = 0x0101_0101; // i8 lanes all +1
    }
    for i in 0..120 {
        xv[960 + i] = 1.0f32.to_bits();
        xv[1080 + i * 2] = 16i32 as u32;
        xv[1080 + i * 2 + 1] = 16i32 as u32;
    }
    g.queue.write_buffer(&xq, 0, &u32_bytes(&xv));
    let st = sbuf(&g, 4096 * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
    g.queue.write_buffer(&st, 0, &u32_bytes(&vec![0u32; 4096]));
    let outp = sbuf(&g, 8192 * 4, wgpu::BufferUsages::COPY_SRC);
    let params: [u32; 4] = [w, rounds, spinlim, 120];
    let pb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    g.queue.write_buffer(&pb, 0, &u32_bytes(&params));
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: xq.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: st.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: outp.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: pb.as_entire_binding() },
        ],
    });
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w, 1, 1);
    }
    let t0 = Instant::now();
    g.queue.submit(Some(enc.finish()));
    let done = wait_done(&g, Duration::from_secs(60));
    let wall = t0.elapsed();
    if !done {
        println!("RESULT mode=fat W={w} waves={} status=HOST_TIMEOUT wall_ms={:.1}", w * 4, wall.as_secs_f64() * 1e3);
        std::process::exit(3);
    }
    let stv = readback(&g, &st, 4096 * 4).unwrap_or_default();
    let fail = if stv.len() > 2 { stv[2] } else { u32::MAX };
    let wgs_done = if stv.len() > 1 { stv[1] } else { 0 };
    let min_stamp = (0..w as usize).map(|i| if stv.len() > 16 + i { stv[16 + i] } else { 0 }).min().unwrap_or(0);
    println!(
        "RESULT mode=fat W={w} waves={} rounds={rounds} status={} fail_flag={fail} wgs_done={wgs_done} min_stamp={min_stamp} wall_ms={:.1}",
        w * 4,
        if fail == 0 && wgs_done == w && min_stamp == rounds { "COMPLETE" } else { "SPINOUT" },
        wall.as_secs_f64() * 1e3
    );
}
