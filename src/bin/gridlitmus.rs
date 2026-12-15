// This harness drives the Metal framework directly and is macOS-only;
// off macOS the bin builds as a stub so the workspace compiles.
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn main() {}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod imp {
// ROUND16 Task 3 (harness-only, standalone): Metal grid-sync litmus.
// Question: can N threadgroups of ONE dispatch be simultaneously
// resident and synchronize through device atomics (arrive-and-spin)?
// Each TG arrives once per round (atomic increment of its counter),
// then spins until every counter has passed the round. A check limit
// makes a deadlock EXIT with a stuck flag instead of hanging: if some
// TGs were never scheduled (no co-residency), the resident wave spins
// to the limit, records the stuck round, and returns.
// Usage: gridlitmus <ntg> [threads_per_tg] [rounds]
use metal::*;
use std::time::Instant;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void grid_sync(
    device atomic_uint* cnt [[buffer(0)]],
    device atomic_uint* stuck [[buffer(1)]],
    device uint* progress [[buffer(2)]],
    constant uint& ntg [[buffer(3)]],
    constant uint& rounds [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]])
{
    if (ltid != 0u) return;
    for (uint r = 0u; r < rounds; r++) {
        atomic_fetch_add_explicit(&cnt[tg], 1u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
        uint checks = 0u;
        while (true) {
            uint mn = 4294967295u;
            for (uint i = 0u; i < ntg; i++) {
                uint v = atomic_load_explicit(&cnt[i], memory_order_relaxed);
                mn = min(mn, v);
            }
            if (mn > r) break;
            checks += 1u;
            if (checks > 60000u) {
                atomic_fetch_min_explicit(stuck, tg + 1u, memory_order_relaxed);
                if (tg == 0u) progress[0] = r;
                return;
            }
        }
        if (tg == 0u) progress[0] = r + 1u;
    }
}
"#;

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ntg: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(16);
    let threads: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(256);
    let rounds: u32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(32);

    let device = Device::system_default().expect("no metal device");
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(SRC, &CompileOptions::new())
        .expect("library compile failed");
    let func = lib.get_function("grid_sync", None).expect("function");
    let pipe = device
        .new_compute_pipeline_state_with_function(&func)
        .expect("pipeline");

    let cnt = device.new_buffer(
        (ntg as u64) * 4,
        MTLResourceOptions::StorageModeShared,
    );
    let stuck = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
    let progress = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::write_bytes(cnt.contents() as *mut u8, 0, (ntg as usize) * 4);
        *(stuck.contents() as *mut u32) = u32::MAX;
        *(progress.contents() as *mut u32) = 0;
    }

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe);
    enc.set_buffer(0, Some(&cnt), 0);
    enc.set_buffer(1, Some(&stuck), 0);
    enc.set_buffer(2, Some(&progress), 0);
    enc.set_bytes(3, 4, &ntg as *const u32 as *const std::ffi::c_void);
    enc.set_bytes(4, 4, &rounds as *const u32 as *const std::ffi::c_void);
    enc.dispatch_thread_groups(
        MTLSize { width: ntg as u64, height: 1, depth: 1 },
        MTLSize { width: threads, height: 1, depth: 1 },
    );
    enc.end_encoding();
    let t0 = Instant::now();
    cmd.commit();
    // Poll status with a hard bail so a wedged buffer cannot hang us.
    let deadline = std::time::Duration::from_secs(30);
    loop {
        if cmd.status() == MTLCommandBufferStatus::Completed {
            break;
        }
        if cmd.status() == MTLCommandBufferStatus::Error {
            println!("RESULT ntg={ntg} threads={threads} rounds={rounds} status=ERROR");
            std::process::exit(3);
        }
        if t0.elapsed() > deadline {
            println!("RESULT ntg={ntg} threads={threads} rounds={rounds} status=TIMEOUT wall_ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
            std::process::exit(3);
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let stuck_v = unsafe { *(stuck.contents() as *const u32) };
    let prog = unsafe { *(progress.contents() as *const u32) };
    let mut mn = u32::MAX;
    unsafe {
        let p = cnt.contents() as *const u32;
        for i in 0..ntg as usize {
            mn = mn.min(*p.add(i));
        }
    }
    let clean = stuck_v == u32::MAX && prog == rounds;
    println!(
        "RESULT ntg={ntg} threads={threads} rounds={rounds} clean={} wall_ms={:.2} per_round_us={:.2} stuck_tg={} progress_rounds={} min_counter={}",
        clean,
        wall_ms,
        wall_ms * 1000.0 / rounds as f64,
        if stuck_v == u32::MAX { -1 } else { stuck_v as i64 },
        prog,
        mn
    );
    std::process::exit(if clean { 0 } else { 2 });
}
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn main() {
    imp::main();
}
