// Megakernel milestone-zero litmus harness (Round 9). Standalone example;
// NOT wired into the engine. Modes:
//   cores   W SZ ROUNDS SPINLIM   grid spin-barrier co-residency bisect
//   barrier W SZ ROUNDS SPINLIM   same kernel, host-timed barrier cost
//   vis     W SZ ROUNDS SPINLIM   producer/consumer cross-WG visibility
//   burn    ITERS                 full-grid arithmetic burn (duration envelope)
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

const BARRIER_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> st: array<atomic<u32>, 8>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32, 8192>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;
@compute @workgroup_size(SZ)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg = wid.x;
  if (lid.x != 0u) { return; }
  for (var r = 0u; r < P.y; r = r + 1u) {
    let tgt = (r + 1u) * P.x;
    atomicAdd(&st[0], 1u);
    var spin = 0u;
    loop {
      if (atomicLoad(&st[0]) >= tgt) { break; }
      spin = spin + 1u;
      if (spin > P.z) { atomicStore(&st[2], 1u); outp[wg] = r; return; }
    }
    outp[wg] = r + 1u;
  }
  atomicAdd(&st[1], 1u);
}
"#;

const VIS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> st: array<atomic<u32>, 8>;
@group(0) @binding(1) var<storage, read_write> data: array<u32, 65536>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;
@compute @workgroup_size(SZ)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg = wid.x;
  if (lid.x != 0u) { return; }
  for (var r = 0u; r < P.y; r = r + 1u) {
    if (wg == 0u) {
      data[r] = 0xA5000000u + r * 2654435761u;
      storageBarrier();
      atomicStore(&st[1], r + 1u);
    } else {
      var spin = 0u;
      loop {
        if (atomicLoad(&st[1]) >= r + 1u) { break; }
        spin = spin + 1u;
        if (spin > P.z) { atomicStore(&st[3], 1u); return; }
      }
      storageBarrier();
      let v = data[r];
      if (v != 0xA5000000u + r * 2654435761u) { atomicAdd(&st[2], 1u); }
    }
  }
  atomicAdd(&st[0], 1u);
}
"#;


const VIS2_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> st: array<atomic<u32>, 8>;
@group(0) @binding(1) var<storage, read_write> data: array<atomic<u32>, 65536>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;
@compute @workgroup_size(SZ)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg = wid.x;
  if (lid.x != 0u) { return; }
  for (var r = 0u; r < P.y; r = r + 1u) {
    if (wg == 0u) {
      atomicStore(&data[r], 0xA5000000u + r * 2654435761u);
      atomicStore(&st[1], r + 1u);
    } else {
      var spin = 0u;
      loop {
        if (atomicLoad(&st[1]) >= r + 1u) { break; }
        spin = spin + 1u;
        if (spin > P.z) { atomicStore(&st[3], 1u); return; }
      }
      let v = atomicLoad(&data[r]);
      if (v != 0xA5000000u + r * 2654435761u) { atomicAdd(&st[2], 1u); }
    }
  }
  atomicAdd(&st[0], 1u);
}
"#;

const BURN_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> outp: array<u32, 8192>;
@group(0) @binding(1) var<uniform> P: vec4<u32>;
@compute @workgroup_size(SZ)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(num_workgroups) nw: vec3<u32>) {
  var acc = li + wid.x * 7919u + 1u;
  for (var i = 0u; i < P.x; i = i + 1u) {
    acc = acc * 1664525u + 1013904223u + i;
  }
  if (li == 0u) { outp[wid.x] = acc; }
  _ = nw;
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
        label: Some("litmus"),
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

fn make_pipeline(g: &Gpu, src: &str, bgl_entries: &[wgpu::BindGroupLayoutEntry]) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("litmus"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let bgl = g.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("litmus_bgl"),
        entries: bgl_entries,
    });
    let pll = g.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("litmus_pll"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("litmus_pipe"),
        layout: Some(&pll),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipe, bgl)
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

fn run_barrier_like(mode: &str, w: u32, sz: u32, rounds: u32, spinlim: u32) {
    let g = setup();
    let wgsl_tmpl = if mode == "vis" { VIS_WGSL } else if mode == "vis2" { VIS2_WGSL } else { BARRIER_WGSL };
    let src = wgsl_tmpl.replace("SZ", &sz.to_string());
    let (pipe, bgl) = make_pipeline(&g, &src, &[storage_entry(0, false), storage_entry(1, false), uniform_entry(2)]);
    let st = sbuf(&g, 32, wgpu::BufferUsages::COPY_SRC);
    let out_bytes: u64 = if mode == "vis" || mode == "vis2" { 65536 * 4 } else { 8192 * 4 };
    let outp = sbuf(&g, out_bytes, wgpu::BufferUsages::COPY_SRC);
    let params: [u32; 4] = [w, rounds, spinlim, 0];
    let pb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    g.queue.write_buffer(&pb, 0, &bytemuck_u32(&params));
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: st.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: outp.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: pb.as_entire_binding() },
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
    let done = wait_done(&g, Duration::from_secs(120));
    let wall = t0.elapsed();
    if !done {
        println!("RESULT mode={mode} W={w} SZ={sz} rounds={rounds} status=HOST_TIMEOUT wall_ms={:.1}", wall.as_secs_f64() * 1e3);
        std::process::exit(3);
    }
    let stv = readback(&g, &st, 32).unwrap_or_default();
    if mode == "vis" || mode == "vis2" {
        let errors = if stv.len() > 2 { stv[2] } else { u32::MAX };
        let spinout = if stv.len() > 3 { stv[3] } else { u32::MAX };
        let arrived = if stv.is_empty() { 0 } else { stv[0] };
        println!(
            "RESULT mode=vis W={w} SZ={sz} rounds={rounds} status={} errors={errors} spinout_flag={spinout} wgs_done={arrived} wall_ms={:.1}",
            if spinout == 0 && errors == 0 { "COMPLETE_OK" } else { "COMPLETE_WITH_ISSUES" },
            wall.as_secs_f64() * 1e3
        );
    } else {
        let outv = readback(&g, &outp, 8192 * 4).unwrap_or_default();
        let min_rounds = outv.iter().take(w as usize).min().copied().unwrap_or(0);
        let fail = if stv.len() > 2 { stv[2] } else { u32::MAX };
        let wgs_done = if stv.len() > 1 { stv[1] } else { 0 };
        let per_round_us = wall.as_secs_f64() * 1e6 / rounds.max(1) as f64;
        println!(
            "RESULT mode={mode} W={w} SZ={sz} rounds={rounds} status={} min_rounds_done={min_rounds} fail_flag={fail} wgs_done={wgs_done} wall_ms={:.1} us_per_round={per_round_us:.2}",
            if fail == 0 && min_rounds == rounds { "COMPLETE" } else { "SPINOUT" },
            wall.as_secs_f64() * 1e3
        );
    }
}

fn run_burn(w: u32, sz: u32, iters: u32) {
    let g = setup();
    let src = BURN_WGSL.replace("SZ", &sz.to_string());
    let (pipe, bgl) = make_pipeline(&g, &src, &[storage_entry(0, false), uniform_entry(1)]);
    let outp = sbuf(&g, 8192 * 4, wgpu::BufferUsages::COPY_SRC);
    let params: [u32; 4] = [iters, 0, 0, 0];
    let pb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    g.queue.write_buffer(&pb, 0, &bytemuck_u32(&params));
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: outp.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: pb.as_entire_binding() },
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
    let done = wait_done(&g, Duration::from_secs(180));
    let wall = t0.elapsed();
    println!(
        "RESULT mode=burn W={w} SZ={sz} iters={iters} status={} wall_ms={:.1}",
        if done { "COMPLETE" } else { "HOST_TIMEOUT_OR_DEVICE_LOST" },
        wall.as_secs_f64() * 1e3
    );
    if !done {
        std::process::exit(3);
    }
    let _ = readback(&g, &outp, 8192 * 4);
}

fn bytemuck_u32(v: &[u32; 4]) -> [u8; 16] {
    let mut b = [0u8; 16];
    for i in 0..4 {
        b[i * 4..i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
    b
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("");
    let p = |i: usize, d: u32| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    match mode {
        "cores" | "barrier" => run_barrier_like(mode, p(2, 64), p(3, 64), p(4, 48), p(5, 30_000_000)),
        "vis" => run_barrier_like(mode, p(2, 64), p(3, 64), p(4, 1024), p(5, 30_000_000)),
        "vis2" => run_barrier_like(mode, p(2, 64), p(3, 64), p(4, 1024), p(5, 30_000_000)),
        "burn" => run_burn(p(2, 64), p(3, 256), p(4, 10_000_000)),
        _ => {
            eprintln!("usage: megakernel_litmus cores|barrier|vis W SZ ROUNDS SPINLIM | burn W SZ ITERS");
            std::process::exit(2);
        }
    }
}
