//! Keel CUDA GPU Runtime (`#[cfg(not(any(target_os = "macos", target_os = "ios")))]`) — mirrors `core.rs`'s
//! Metal `Runtime` & `KvState` API 1:1 on top of the zero-dependency CUDA Driver API
//! (`nvcuda.dll` / `libcuda.so.1`) and JIT-compiled PTX 7.0 kernels.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

use crate::core::{align256, Act, Addr, Fmt, Graph, KvFmt, Op, TensorRef};
use crate::cuda_driver::{
    cuda_api, get_kernel, launch_kernel, load_ptx_module, query_device_info, CudaApi, CudaBuffer,
    CudaDeviceInfo, CUcontext, CUdevice, CUevent, CUfunction, CUgraph, CUgraphExec, CUmodule, CUstream,
    CUDA_SUCCESS,
};
use crate::cuda_ptx::build_core_ptx;
use crate::cuda_ptx_mma::build_mma_ptx;
use std::os::raw::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub struct KvState {
    pub buf: Option<CudaBuffer>,
    pub k_off: Vec<u64>,
    pub v_off: Vec<u64>,
    pub cap: usize,
    pub layers: usize,
    pub dead: bool,
    pub kv_fmt: KvFmt,
}

impl KvState {
    pub fn dead(layers: usize) -> KvState {
        KvState {
            buf: None,
            k_off: Vec::new(),
            v_off: Vec::new(),
            cap: 0,
            layers,
            dead: true,
            kv_fmt: KvFmt::F32,
        }
    }

    #[inline]
    pub fn is_f16(&self) -> bool {
        self.kv_fmt == KvFmt::F16
    }

    #[inline]
    pub fn is_q8(&self) -> bool {
        self.kv_fmt == KvFmt::Q8_0
    }
}

struct CudaKernels {
    rmsnorm_f32: CUfunction,
    res_norm_f32: CUfunction,
    res_norm_to_f16: CUfunction,
    res_norm_q8_1_f32: CUfunction,
    post_res_norm_f32: CUfunction,
    add_bias_f32: CUfunction,
    silu_mul_f32: CUfunction,
    silu_mul_oai_f32: CUfunction,
    matvec_mxfp4: CUfunction,
    attn_flash_sinks: CUfunction,
    mxfp4_grouped_gateup: CUfunction,
    mxfp4_grouped_down: CUfunction,
    mxfp4_grouped_gateup_lut: CUfunction,
    mxfp4_grouped_down_lut: CUfunction,
    moe_combine_f32: CUfunction,
    moe_route_products: CUfunction,
    moe_route_sum: CUfunction,
    moe_route_products_b: CUfunction,
    moe_route_sum_b: CUfunction,
    gather_rows_b: CUfunction,
    mxfp4_grouped_gemm: CUfunction,
    moe_combine_b: CUfunction,
    add_bias_rows: CUfunction,
    gemm_mma_mxfp4_grouped: Option<CUfunction>,
    gemm_mma_mxfp4_grouped64: Option<CUfunction>,
    silu_mul_to_f16: CUfunction,
    silu_mul_q8_1_f32: CUfunction,
    geglu_f32: CUfunction,
    adds_f32: CUfunction,
    softcap_f32: CUfunction,
    matvec_f32: CUfunction,
    matvec_f16: CUfunction,
    matvec_bf16: CUfunction,
    matvec_q4_0: CUfunction,
    matvec_q4_0_vec: CUfunction,
    matvec_q4_0_dp4a: CUfunction,
    matvec_q4_0_dp4a_v2: Option<CUfunction>,
    matvec_q4_0_b4: CUfunction,
    matvec_q8_0: CUfunction,
    matvec_q8_0_vec: CUfunction,
    matvec_q8_0_dp4a: CUfunction,
    matvec_q8_0_dp4a_s: CUfunction,
    matvec_q8_0_b4: CUfunction,
    matvec_q4_k: CUfunction,
    matvec_q4_k_vec: CUfunction,
    matvec_q4_k_dp4a: CUfunction,
    matvec_q4_k_b4: CUfunction,
    quantize_q8_1: CUfunction,
    matvec_q5_k: CUfunction,
    matvec_q6_k: CUfunction,
    matvec_q6_k_dp4a: CUfunction,
    std_prep: CUfunction,
    attn_flash: CUfunction,
    attn_flash_hd512: CUfunction,
    attn_splitk_p1_hd128: CUfunction,
    attn_splitk_gqa_p1_hd128: CUfunction,
    attn_splitk_p1_hd256: CUfunction,
    attn_splitk_p1_hd512: CUfunction,
    graph_step_commit: CUfunction,
    attn_splitk_p2: CUfunction,
    attn_splitk_p2_q8_1: CUfunction,
    attn_flash_hd128_q8_1: CUfunction,
    attn_prefill_tiled_hd128: CUfunction,
    embed_lookup: CUfunction,
    argmax_f32: CUfunction,
    argmax_tie_f32: CUfunction,
    kv_shift_rope: CUfunction,
    set_u32: CUfunction,
    gemm_mma_q4_k: Option<CUfunction>,
    gemm_mma_q8_0: Option<CUfunction>,
    gemm_mma_q4_0: Option<CUfunction>,
    gemm_mma_q6_k: Option<CUfunction>,
    gemm_mma_q4_k_64: Option<CUfunction>,
    gemm_mma_q6_k_64: Option<CUfunction>,
    gemm_mma_q8_0_64: Option<CUfunction>,
    attn_prefill_mma_hd128: Option<CUfunction>,
    attn_prefill_mma_hd64: Option<CUfunction>,
    cast_f32_to_f16: Option<CUfunction>,
    dequant_q4_k_f16: Option<CUfunction>,
    dequant_q6_k_f16: Option<CUfunction>,
    dequant_q8_0_f16: Option<CUfunction>,
    gemm_f16_128x128_mma: Option<CUfunction>,
    gemm_f16_64x64_mma: Option<CUfunction>,
    gemm_f16_128x64_mma: Option<CUfunction>,
    gemm_f16_128x256_mma: Option<CUfunction>,
    gemm_q4_k_128x256_mma: Option<CUfunction>,
    gemm_q4_k_64x256_mma: Option<CUfunction>,
    gemm_q6_k_64x256_mma: Option<CUfunction>,
}

unsafe impl Send for CudaKernels {}
unsafe impl Sync for CudaKernels {}

pub struct Runtime {
    api: &'static CudaApi,
    ctx: CUcontext,
    stream: CUstream,
    module: CUmodule,
    mma_module: Option<CUmodule>,
    kernels: CudaKernels,
    pub device_info: CudaDeviceInfo,

    arena: Option<CudaBuffer>,
    arena_cur: u64,
    act: Option<CudaBuffer>,
    act_cur: u64,
    tok_buf: CudaBuffer,
    pos_buf: CudaBuffer,
    attn_scratch: CudaBuffer,
    q8_1_buf: CudaBuffer,
    grp_slot_m: Option<CudaBuffer>,
    grp_slot_o: Option<CudaBuffer>,
    grp_sel: Option<CudaBuffer>,
    grp_bias: Option<CudaBuffer>,
    route_prod: Option<CudaBuffer>,
    route_prod_b: Option<CudaBuffer>,
    argmax_out: std::cell::RefCell<Option<CudaBuffer>>,
    f16_w_buf: std::cell::RefCell<Option<CudaBuffer>>,
    f16_x_buf: std::cell::RefCell<Option<CudaBuffer>>,

    decode_graph: Option<(u64, u32, u32, CUgraphExec)>,
    logits_graph: Option<(u64, u32, u32, CUgraphExec)>,

    embed_cfg: Option<(TensorRef, usize, f32)>,
    last_async_tokens: Vec<u32>,
    logits_host: Vec<f32>,

    pub prefill_fp16_mma: bool,
    pub stat_enc: f64,
    pub stat_wall: f64,
    pub stat_n: u64,
    pub graph: Option<Graph>,
    pub graph_key: usize,
}

unsafe impl Send for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.clear_cuda_graphs();
        self.arena = None;
        self.act = None;
        unsafe {
            let _ = (self.api.cuCtxSetCurrent)(self.ctx);
            if let Some(mm) = self.mma_module.take() {
                let _ = (self.api.cuModuleUnload)(mm);
            }
            if !self.module.is_null() {
                let _ = (self.api.cuModuleUnload)(self.module);
            }
            if !self.stream.is_null() {
                let _ = (self.api.cuStreamDestroy_v2)(self.stream);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.cuCtxDestroy_v2)(self.ctx);
            }
        }
    }
}

fn fmt_to_u32(fmt: Fmt) -> Option<u32> {
    match fmt {
        Fmt::Q4_0 => Some(0),
        Fmt::Q4_K => Some(1),
        Fmt::Q5_K => Some(2),
        Fmt::Q6_K => Some(3),
        Fmt::Q8_0 => Some(4),
        Fmt::F16 => Some(5),
        Fmt::BF16 => Some(6),
        Fmt::F32 => Some(7),
        _ => None,
    }
}

/// Wide Split-K FlashDecoding (hd 256/512, Gemma-4) toggle.
/// Default on; UNDERKEEL_CUDA_SPLITK_WIDE=0 restores the fallback kernels.
fn splitk_wide_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_CUDA_SPLITK_WIDE").map(|v| v != "0").unwrap_or(true))
}

/// Q4_0 GEMV v2 (pair-block u32 stream loads) toggle.
/// Default on; UNDERKEEL_Q4_0_GEMV_V2=0 restores the v1 dp4a kernel exactly.
fn q4_0_gemv_v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q4_0_GEMV_V2").map(|v| v != "0").unwrap_or(true))
}

fn kv_fmt_to_u32(kv_fmt: KvFmt) -> u32 {
    match kv_fmt {
        KvFmt::F32 => 0,
        KvFmt::F16 => 1,
        KvFmt::Q8_0 => 2,
    }
}

// Graph commit records the seed plus one token per step after two control words.
fn decode_fits(pos: usize, count: usize, cap: usize, bytes: usize) -> bool {
    count > 0 && count <= cap.saturating_sub(pos)
        && count <= (bytes / 4).saturating_sub(3)
}

#[test]
fn async_decode_reserves_control_words_and_seed() {
    assert!(decode_fits(0, 2045, 4096, 8192));
    assert!(!decode_fits(0, 2046, 4096, 8192));
    assert!(!decode_fits(0, 0, 4096, 8192));
    assert!(!decode_fits(4000, 97, 4096, 8192));
    assert!(!decode_fits(usize::MAX, 2, 4096, 8192));
}

impl Runtime {
    pub fn new() -> Option<Runtime> {
        let api = cuda_api()?;
        let device_info = query_device_info(0).ok()?;
        unsafe {
            let mut dev: CUdevice = 0;
            if (api.cuDeviceGet)(&mut dev, 0) != CUDA_SUCCESS {
                return None;
            }
            let mut ctx: CUcontext = std::ptr::null_mut();
            if (api.cuCtxCreate_v2)(&mut ctx, 0, dev) != CUDA_SUCCESS {
                return None;
            }
            let mut stream: CUstream = std::ptr::null_mut();
            if (api.cuStreamCreate)(&mut stream, 0) != CUDA_SUCCESS {
                let _ = (api.cuCtxDestroy_v2)(ctx);
                return None;
            }
            let ptx = build_core_ptx();
            let module = match load_ptx_module(&ptx) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("[underkeel-cuda] PTX JIT compile failed:\n{e}");
                    let _ = (api.cuStreamDestroy_v2)(stream);
                    let _ = (api.cuCtxDestroy_v2)(ctx);
                    return None;
                }
            };
            // Load Ampere+ Tensor Core MMA module on sm_80+ GPUs
            let (mma_module, gemm_mma_q4_k, gemm_mma_q8_0, gemm_mma_q4_0, gemm_mma_q6_k, gemm_mma_q4_k_64, gemm_mma_q6_k_64, gemm_mma_q8_0_64, attn_prefill_mma_hd128, attn_prefill_mma_hd64, cast_f32_to_f16, dequant_q4_k_f16, dequant_q6_k_f16, dequant_q8_0_f16, gemm_f16_128x128_mma, gemm_f16_64x64_mma, gemm_f16_128x64_mma, gemm_f16_128x256_mma, gemm_q4_k_128x256_mma, gemm_q4_k_64x256_mma, gemm_q6_k_64x256_mma) = if device_info.sm_major >= 8 {
                let mma_ptx = build_mma_ptx();
                match load_ptx_module(&mma_ptx) {
                    Ok(mm) => {
                        let q4k = get_kernel(mm, "gemm_mma_q4_k").ok();
                        let q80 = get_kernel(mm, "gemm_mma_q8_0").ok();
                        let q40 = get_kernel(mm, "gemm_mma_q4_0").ok();
                        let q6k = get_kernel(mm, "gemm_mma_q6_k").ok();
                        let q4k64 = get_kernel(mm, "gemm_mma_q4_k_64").ok();
                        let q6k64 = get_kernel(mm, "gemm_mma_q6_k_64").ok();
                        let q8064 = get_kernel(mm, "gemm_mma_q8_0_64").ok();
                        let famma = get_kernel(mm, "attn_prefill_mma_hd128").ok();
                        let famma64 = get_kernel(mm, "attn_prefill_mma_hd64").ok();
                        let cf16 = get_kernel(mm, "cast_f32_to_f16").ok();
                        let dq4k = get_kernel(mm, "dequant_q4_k_f16").ok();
                        let dq6k = get_kernel(mm, "dequant_q6_k_f16").ok();
                        let dq80 = get_kernel(mm, "dequant_q8_0_f16").ok();
                        let g128 = get_kernel(mm, "gemm_f16_128x128_mma").ok();
                        let g64  = get_kernel(mm, "gemm_f16_64x64_mma").ok();
                        let g128x64 = get_kernel(mm, "gemm_f16_128x64_mma").ok();
                        let g128x256 = get_kernel(mm, "gemm_f16_128x256_mma").ok();
                        let gq4k256 = get_kernel(mm, "gemm_q4_k_128x256_mma").ok();
                        let gq4k64 = get_kernel(mm, "gemm_q4_k_64x256_mma").ok();
                        let gq6k64 = get_kernel(mm, "gemm_q6_k_64x256_mma").ok();
                        // Unlock full 100 KB SMEM carveout on Ampere+ (sm_86) -> 2 CTAs/SM for 48 KB 128x256, 3 CTAs/SM for 32 KB 128x128!
                        for kf in [famma, g128, g64, g128x64, g128x256, gq4k256, gq4k64, gq6k64].into_iter().flatten() {
                            let _ = (api.cuFuncSetAttribute)(kf, 9, 100);
                        }
                        (Some(mm), q4k, q80, q40, q6k, q4k64, q6k64, q8064, famma, famma64, cf16, dq4k, dq6k, dq80, g128, g64, g128x64, g128x256, gq4k256, gq4k64, gq6k64)
                    }
                    Err(e) => {
                        eprintln!("[underkeel-cuda] Tensor Core MMA PTX compile warning: {e}");
                        (None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
                    }
                }
            } else {
                (None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
            };
            let gemm_mma_mxfp4_grouped = mma_module
                .and_then(|mm| get_kernel(mm, "gemm_mma_mxfp4_grouped").ok());
            let gemm_mma_mxfp4_grouped64 = mma_module
                .and_then(|mm| get_kernel(mm, "gemm_mma_mxfp4_grouped64").ok());
            let kernels = match (|| -> Result<CudaKernels, String> {
                Ok(CudaKernels {
                    rmsnorm_f32: get_kernel(module, "rmsnorm_f32")?,
                    res_norm_f32: get_kernel(module, "res_norm_f32")?,
                    res_norm_to_f16: get_kernel(module, "res_norm_to_f16")?,
                    res_norm_q8_1_f32: get_kernel(module, "res_norm_q8_1_f32")?,
                    post_res_norm_f32: get_kernel(module, "post_res_norm_f32")?,
                    add_bias_f32: get_kernel(module, "add_bias_f32")?,
                    silu_mul_f32: get_kernel(module, "silu_mul_f32")?,
                    silu_mul_oai_f32: get_kernel(module, "silu_mul_oai_f32")?,
                    matvec_mxfp4: get_kernel(module, "matvec_mxfp4")?,
                    attn_flash_sinks: get_kernel(module, "attn_flash_sinks")?,
                    mxfp4_grouped_gateup: get_kernel(module, "mxfp4_grouped_gateup")?,
                    mxfp4_grouped_down: get_kernel(module, "mxfp4_grouped_down")?,
                    mxfp4_grouped_gateup_lut: get_kernel(module, "mxfp4_grouped_gateup_lut")?,
                    mxfp4_grouped_down_lut: get_kernel(module, "mxfp4_grouped_down_lut")?,
                    moe_combine_f32: get_kernel(module, "moe_combine_f32")?,
                    moe_route_products: get_kernel(module, "moe_route_products")?,
                    moe_route_sum: get_kernel(module, "moe_route_sum")?,
                    moe_route_products_b: get_kernel(module, "moe_route_products_b")?,
                    moe_route_sum_b: get_kernel(module, "moe_route_sum_b")?,
                    gather_rows_b: get_kernel(module, "gather_rows_b")?,
                    mxfp4_grouped_gemm: get_kernel(module, "mxfp4_grouped_gemm")?,
                    moe_combine_b: get_kernel(module, "moe_combine_b")?,
                    add_bias_rows: get_kernel(module, "add_bias_rows")?,
                    silu_mul_to_f16: get_kernel(module, "silu_mul_to_f16")?,
                    silu_mul_q8_1_f32: get_kernel(module, "silu_mul_q8_1_f32")?,
                    geglu_f32: get_kernel(module, "geglu_f32")?,
                    adds_f32: get_kernel(module, "adds_f32")?,
                    softcap_f32: get_kernel(module, "softcap_f32")?,
                    matvec_f32: get_kernel(module, "matvec_f32")?,
                    matvec_f16: get_kernel(module, "matvec_f16")?,
                    matvec_bf16: get_kernel(module, "matvec_bf16")?,
                    matvec_q4_0: get_kernel(module, "matvec_q4_0")?,
                    matvec_q4_0_vec: get_kernel(module, "matvec_q4_0_vec")?,
                    matvec_q4_0_dp4a: get_kernel(module, "matvec_q4_0_dp4a")?,
                    matvec_q4_0_dp4a_v2: get_kernel(module, "matvec_q4_0_dp4a_v2").ok(),
                    matvec_q4_0_b4: get_kernel(module, "matvec_q4_0_b4")?,
                    matvec_q8_0: get_kernel(module, "matvec_q8_0")?,
                    matvec_q8_0_vec: get_kernel(module, "matvec_q8_0_vec")?,
                    matvec_q8_0_dp4a: get_kernel(module, "matvec_q8_0_dp4a")?,
                    matvec_q8_0_dp4a_s: get_kernel(module, "matvec_q8_0_dp4a_s")?,
                    matvec_q8_0_b4: get_kernel(module, "matvec_q8_0_b4")?,
                    matvec_q4_k: get_kernel(module, "matvec_q4_k")?,
                    matvec_q4_k_vec: get_kernel(module, "matvec_q4_k_vec")?,
                    matvec_q4_k_dp4a: get_kernel(module, "matvec_q4_k_dp4a")?,
                    matvec_q4_k_b4: get_kernel(module, "matvec_q4_k_b4")?,
                    quantize_q8_1: get_kernel(module, "quantize_q8_1")?,
                    matvec_q5_k: get_kernel(module, "matvec_q5_k")?,
                    matvec_q6_k: get_kernel(module, "matvec_q6_k")?,
                    matvec_q6_k_dp4a: get_kernel(module, "matvec_q6_k_dp4a")?,
                    std_prep: get_kernel(module, "std_prep")?,
                    attn_flash: get_kernel(module, "attn_flash")?,
                    attn_flash_hd512: get_kernel(module, "attn_flash_hd512")?,
                    attn_splitk_p1_hd128: get_kernel(module, "attn_splitk_p1_hd128")?,
                    attn_splitk_gqa_p1_hd128: get_kernel(module, "attn_splitk_gqa_p1_hd128")?,
                    attn_splitk_p1_hd256: get_kernel(module, "attn_splitk_p1_hd256")?,
                    attn_splitk_p1_hd512: get_kernel(module, "attn_splitk_p1_hd512")?,
                    graph_step_commit: get_kernel(module, "graph_step_commit")?,
                    attn_splitk_p2: get_kernel(module, "attn_splitk_p2")?,
                    attn_splitk_p2_q8_1: get_kernel(module, "attn_splitk_p2_q8_1")?,
                    attn_flash_hd128_q8_1: get_kernel(module, "attn_flash_hd128_q8_1")?,
                    attn_prefill_tiled_hd128: get_kernel(module, "attn_prefill_tiled_hd128")?,
                    embed_lookup: get_kernel(module, "embed_lookup")?,
                    argmax_f32: get_kernel(module, "argmax_f32")?,
                    argmax_tie_f32: get_kernel(module, "argmax_tie_f32")?,
                    kv_shift_rope: get_kernel(module, "kv_shift_rope")?,
                    set_u32: get_kernel(module, "set_u32")?,
                    gemm_mma_q4_k,
                    gemm_mma_q8_0,
                    gemm_mma_mxfp4_grouped,
                    gemm_mma_mxfp4_grouped64,
                    gemm_mma_q4_0,
                    gemm_mma_q6_k,
                    gemm_mma_q4_k_64,
                    gemm_mma_q6_k_64,
                    gemm_mma_q8_0_64,
                    attn_prefill_mma_hd128,
                    attn_prefill_mma_hd64,
                    cast_f32_to_f16,
                    dequant_q4_k_f16,
                    dequant_q6_k_f16,
                    dequant_q8_0_f16,
                    gemm_f16_128x128_mma,
                    gemm_f16_64x64_mma,
                    gemm_f16_128x64_mma,
                    gemm_f16_128x256_mma,
                    gemm_q4_k_128x256_mma,
                    gemm_q4_k_64x256_mma,
                    gemm_q6_k_64x256_mma,
                })
            })() {
                Ok(k) => k,
                Err(e) => {
                    eprintln!("[underkeel-cuda] kernel lookup failed: {e}");
                    if let Some(mm) = mma_module {
                        let _ = (api.cuModuleUnload)(mm);
                    }
                    let _ = (api.cuModuleUnload)(module);
                    let _ = (api.cuStreamDestroy_v2)(stream);
                    let _ = (api.cuCtxDestroy_v2)(ctx);
                    return None;
                }
            };

            let tok_buf = CudaBuffer::alloc(2048 * 4).ok()?;
            let pos_buf = CudaBuffer::alloc(256).ok()?;
            // Split-K scratch: up to 128 heads * 16 splits * (2 + 128) floats = ~1.06 MB
            let attn_scratch = CudaBuffer::alloc(128 * 16 * 132 * 4).ok()?;
            // Q8_1 activation scratch: up to 65536 elements / 32 * 40 bytes = 80 KB
            let q8_1_buf = CudaBuffer::alloc(524288 * 40).ok()?;
            let has_mma = mma_module.is_some();
            Some(Runtime {
                api,
                ctx,
                stream,
                module,
                mma_module,
                kernels,
                device_info,
                arena: None,
                arena_cur: 0,
                act: None,
                act_cur: 0,
                tok_buf,
                pos_buf,
                attn_scratch,
                q8_1_buf,
                grp_slot_m: None,
                grp_slot_o: None,
                grp_sel: None,
                grp_bias: None,
                route_prod: None,
                route_prod_b: None,
                argmax_out: std::cell::RefCell::new(None),
                f16_w_buf: std::cell::RefCell::new(None),
                f16_x_buf: std::cell::RefCell::new(None),
                decode_graph: None,
                logits_graph: None,
                embed_cfg: None,
                last_async_tokens: Vec::new(),
                logits_host: Vec::new(),
                prefill_fp16_mma: has_mma,
                stat_enc: 0.0,
                stat_wall: 0.0,
                stat_n: 0,
                graph: None,
                graph_key: 0,
            })
        }
    }

    #[inline]
    fn bind_ctx(&self) {
        unsafe {
            let _ = (self.api.cuCtxSetCurrent)(self.ctx);
        }
    }

    #[inline]
    fn sync_stream(&self) {
        let _ = self.stream_ready();
    }

    fn stream_ready(&self) -> bool {
        unsafe {
            let rc = (self.api.cuStreamSynchronize)(self.stream);
            if rc != CUDA_SUCCESS {
                #[cfg(windows)]
                crate::cuda_guard::record(rc);
                eprintln!("[underkeel-cuda] cuStreamSynchronize error {rc}");
                return false;
            }
        }
        true
    }

    fn clear_cuda_graphs(&mut self) {
        unsafe {
            let _ = (self.api.cuCtxSetCurrent)(self.ctx);
            if let Some((_, _, _, exec)) = self.decode_graph.take() {
                let _ = (self.api.cuGraphExecDestroy)(exec);
            }
            if let Some((_, _, _, exec)) = self.logits_graph.take() {
                let _ = (self.api.cuGraphExecDestroy)(exec);
            }
        }
    }

    pub fn begin_model(&mut self, weight_bytes: u64, act_bytes: u64) -> Result<(), String> {
        self.clear_cuda_graphs();
        self.bind_ctx();
        self.arena = None;
        self.act = None;
        let w = CudaBuffer::alloc(align256(weight_bytes.max(4096)))
            .expect("CUDA weight arena alloc failed");
        let a = CudaBuffer::alloc(align256(act_bytes.max(4096)))
            .expect("CUDA activation arena alloc failed");
        a.zero_sync();
        self.arena = Some(w);
        self.arena_cur = 0;
        self.act = Some(a);
        self.act_cur = 0;
        Ok(())
    }

    pub fn finish_staging(&mut self) {
        self.bind_ctx();
        self.sync_stream();
    }

    pub fn set_embed(&mut self, wemb: TensorRef, hidden: usize, scale: f32) {
        self.embed_cfg = Some((wemb, hidden, scale));
    }

    pub fn set_embed_q6k(&mut self, wemb: TensorRef, hidden: usize, scale: f32) {
        self.embed_cfg = Some((wemb, hidden, scale));
    }

    pub fn stage(&mut self, bytes: &[u8], fmt: Fmt, rows: u64, cols: u64) -> TensorRef {
        self.bind_ctx();
        let arena = self.arena.as_ref().expect("begin_model not called");
        let off = align256(self.arena_cur);
        let len = bytes.len() as u64;
        assert!(
            off + len <= arena.len,
            "CUDA weight arena overflow: off={off} len={len} cap={}",
            arena.len
        );
        unsafe {
            let rc = (self.api.cuMemcpyHtoD_v2)(
                arena.ptr + off,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
            );
            assert_eq!(rc, CUDA_SUCCESS, "cuMemcpyHtoD_v2 staging failed: rc={rc}");
        }
        self.arena_cur = off + len;
        TensorRef { off, len, fmt, rows, cols }
    }

    pub fn act_alloc(&mut self, bytes: u64) -> Act {
        let off = align256(self.act_cur);
        let len = align256(bytes.max(256));
        let act = self.act.as_ref().expect("begin_model not called");
        assert!(
            off + len <= act.len,
            "CUDA activation arena overflow: off={off} len={len} cap={}",
            act.len
        );
        self.act_cur = off + len;
        off
    }

    pub fn kv_f16_ok(&self) -> bool {
        true
    }

    pub fn alloc_kv(&self, total_bytes: u64) -> Option<CudaBuffer> {
        self.bind_ctx();
        let buf = CudaBuffer::alloc(align256(total_bytes.max(4096))).ok()?;
        buf.zero_sync();
        Some(buf)
    }

    pub fn write_act(&self, off: Act, data: &[f32]) {
        self.bind_ctx();
        let act = self.act.as_ref().expect("act arena");
        unsafe {
            let rc = (self.api.cuMemcpyHtoD_v2)(
                act.ptr + off,
                data.as_ptr() as *const c_void,
                std::mem::size_of_val(data),
            );
            assert_eq!(rc, CUDA_SUCCESS, "write_act failed: rc={rc}");
        }
    }

    pub fn read_act(&self, off: Act, dst: &mut [f32]) {
        self.bind_ctx();
        let act = self.act.as_ref().expect("act arena");
        unsafe {
            let rc = (self.api.cuMemcpyDtoH_v2)(
                dst.as_mut_ptr() as *mut c_void,
                act.ptr + off,
                std::mem::size_of_val(dst),
            );
            assert_eq!(rc, CUDA_SUCCESS, "read_act failed: rc={rc}");
        }
    }

    pub fn prewarm_n1_pipes(&self, _g: &Graph) {}
    pub fn prewarm_batch_pipes(&self, _g: &Graph, _ks: &[usize]) {}
    pub fn q6k_v2_active(&self, _out: usize) -> bool { false }
    /// FA-decode is a Metal-side attention config; the CUDA path has no
    /// equivalent toggle, so the shared setter is a no-op here (same
    /// pattern as the prewarm stubs above).
    pub fn set_fa_decode(&mut self, _on: bool) {}

    /// FA version on the CUDA path is always 0 (off): flash-decode
    /// is a Metal-side attention config, set_fa_decode above is a
    /// no-op here, and no FA version is ever active. Returning the
    /// honest 0 keeps shared callers correct (the fagate harness
    /// skips its FA>=4-only q8_0 config on CUDA) instead of claiming
    /// a capability this runtime does not have.
    pub fn fa_version(&self) -> u32 {
        0
    }

    pub fn ops_supported(&self, ops: &[Op]) -> bool {
        for op in ops {
            let ok = match op {
                Op::Matvec { w, .. } => {
                    fmt_to_u32(w.fmt).is_some() || w.fmt == Fmt::Mxfp4
                }
                Op::RmsNorm { .. }
                | Op::AddBias { .. }
                | Op::StdPrep { .. }
                | Op::Prep { .. }
                | Op::Copy { .. }
                | Op::Attn { prep: None, .. }
                | Op::Chain { .. }
                | Op::ResNorm { .. }
                | Op::Tail { .. }
                | Op::TailNorm { .. }
                | Op::Act { .. }
                | Op::SiluMul { .. }
                | Op::SiluMulOai { .. }
                | Op::Add { .. }
                | Op::Adds { .. }
                | Op::Fma { .. }
                | Op::Softcap { .. }
                | Op::Zero { .. } => true,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// CUDA counterpart of the Metal segment contract (gguf_llm's MoE
    /// driver): encode one op slice as its own submission and wait.
    /// The CPU router between segments reads activations, so the
    /// stream sync is part of the contract. Returns false, encoding
    /// nothing, when the KV buffer is missing or the slice is
    /// unsupported - the same gate as core.rs's encode_segment.
    pub fn encode_segment(&mut self, ops: &[Op], kv: &KvState, pos: usize) -> bool {
        if kv.buf.is_none() || !self.ops_supported(ops) {
            return false;
        }
        self.bind_ctx();
        let t0 = Instant::now();
        // x/logits are inert for a batch-1 segment encode (the lm-head
        // special cases key off only_last_lm_head, which stays false);
        // u64::MAX keeps the Softcap slot comparison from ever firing.
        let g = Graph { ops: ops.to_vec(), x: 0, logits: u64::MAX, vocab: 0 };
        if self.encode_ops_batch(&g, kv, pos, 1, false).is_err() {
            return false;
        }
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        true
    }

    /// Embed `tok` into `g.x` and run `ops` as one segment - the MoE
    /// driver's layer-0 entry, mirroring core.rs's encode_embed_ops
    /// gates (KV present, pos in range, slice supported).
    pub fn encode_embed_ops(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        tok: u32,
        ops: &[Op],
    ) -> bool {
        if kv.buf.is_none() || pos >= kv.cap || !self.ops_supported(ops) {
            return false;
        }
        self.bind_ctx();
        let t0 = Instant::now();
        let mut p_dst = self.tok_buf.ptr;
        let mut p_val = tok;
        let mut params = [
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_val as *mut _ as *mut c_void,
        ];
        let uploaded = unsafe {
            launch_kernel(
                self.kernels.set_u32,
                (1, 1, 1),
                (1, 1, 1),
                0,
                self.stream,
                &mut params,
            )
            .is_ok()
        };
        if !uploaded || self.launch_embed(self.tok_buf.ptr, g.x, 1).is_err() {
            return false;
        }
        let seg = Graph { ops: ops.to_vec(), x: g.x, logits: u64::MAX, vocab: 0 };
        if self.encode_ops_batch(&seg, kv, pos, 1, false).is_err() {
            return false;
        }
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        true
    }

    /// OPT1: grouped/fused MXFP4 expert segment (the CUDA analog
    /// of Metal Milestone B1). Replaces the generic 34-op expert
    /// segment with three direct kernel launches (grouped gate+up,
    /// grouped down, combine) plus the caller's tail ops (ResNorm,
    /// lm head) encoded into the same stream, under the
    /// encode_segment sync contract (one submission, one wait).
    /// The grouped kernels mirror matvec_mxfp4's per-row
    /// accumulation exactly, so results are bit-identical to the
    /// generic expert_ops path by construction. Returns false when
    /// a prerequisite is missing; the caller then falls back to
    /// expert_ops (which fully overwrites bacc/bh/logits, so even
    /// a mid-encode failure stays correct).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_grouped(
        &mut self,
        kv: &KvState,
        pos: usize,
        x: Act,
        gate: TensorRef,
        up: TensorRef,
        down: TensorRef,
        gate_bias: Option<TensorRef>,
        up_bias: Option<TensorRef>,
        down_bias: Option<TensorRef>,
        sel: &[(usize, f32)],
        ff: usize,
        hidden: usize,
        acc: Act,
        tail: &[Op],
    ) -> bool {
        let k = sel.len();
        self.encode_moe_grouped_impl(
            kv,
            pos,
            x,
            gate,
            up,
            down,
            gate_bias,
            up_bias,
            down_bias,
            sel,
            ff,
            hidden,
            acc,
            tail,
        )
    }

    /// OPT3: compute the MoE router logits on the GPU (the CUDA
    /// analog of Metal B3, split at the exact seam). Two small
    /// kernels -- pure products, then a sequential sum in the CPU
    /// router's exact order, bias folded in -- write n_expert
    /// logits to the `logits` act slot (the plan's brouter); the
    /// split keeps ptxas from contracting mul+add into an fma,
    /// which would shift the logits ~1 ulp off the CPU's. The
    /// caller reads the logits back (128 B class, vs the 11.5 KB
    /// hidden row the CPU route reads) and runs the literal CPU
    /// softmax/top-k over them, so selection weights stay
    /// bitwise. Async on the stream; the caller's blocking
    /// read_act orders after it (legacy default-stream semantics
    /// vs this blocking stream, the read_act contract).
    pub fn encode_route_logits(
        &mut self,
        x: Act,
        router_w: TensorRef,
        router_bias: Option<&[f32]>,
        logits: Act,
        hidden: usize,
        n_expert: usize,
    ) -> bool {
        if router_w.fmt != Fmt::F32 || n_expert == 0 || n_expert > 1024 {
            return false;
        }
        self.bind_ctx();
        let arena_ptr = match self.arena.as_ref() {
            Some(a) => a.ptr,
            None => return false,
        };
        let act_ptr = match self.act.as_ref() {
            Some(a) => a.ptr,
            None => return false,
        };
        let mut bias_dev = 0u64;
        if let Some(bias) = router_bias {
            let need = (n_expert * 4) as u64;
            if self.grp_bias.as_ref().map(|b| b.len) < Some(need) {
                match CudaBuffer::alloc(need) {
                    Ok(b) => self.grp_bias = Some(b),
                    Err(_) => return false,
                }
            }
            bias_dev = self.grp_bias.as_ref().unwrap().ptr;
            unsafe {
                let _ = (self.api.cuMemcpyHtoDAsync_v2)(
                    bias_dev,
                    bias.as_ptr() as *const c_void,
                    need as usize,
                    self.stream,
                );
            }
        }
        // Products scratch: one f32 per (expert, hidden) pair.
        let need = (n_expert * hidden * 4) as u64;
        if self.route_prod.as_ref().map(|b| b.len) < Some(need) {
            match CudaBuffer::alloc(need) {
                Ok(b) => self.route_prod = Some(b),
                Err(_) => return false,
            }
        }
        let prod_ptr = self.route_prod.as_ref().unwrap().ptr;
        let mut p_w = arena_ptr + router_w.off;
        let mut p_x = act_ptr + x;
        let mut p_prod = prod_ptr;
        let mut p_hidden = hidden as u32;
        let mut p_nexp = n_expert as u32;
        let mut params1 = [
            &mut p_w as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_prod as *mut _ as *mut c_void,
            &mut p_hidden as *mut _ as *mut c_void,
            &mut p_nexp as *mut _ as *mut c_void,
        ];
        let blocks_y = (hidden as u32).div_ceil(256);
        unsafe {
            if launch_kernel(
                self.kernels.moe_route_products,
                (n_expert as u32, blocks_y, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut params1,
            )
            .is_err()
            {
                return false;
            }
        }
        let mut q_prod = prod_ptr;
        let mut q_b = bias_dev;
        let mut q_out = act_ptr + logits;
        let mut q_hidden = hidden as u32;
        let mut q_nexp = n_expert as u32;
        let mut params2 = [
            &mut q_prod as *mut _ as *mut c_void,
            &mut q_b as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut q_hidden as *mut _ as *mut c_void,
            &mut q_nexp as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.kernels.moe_route_sum,
                (1, 1, 1),
                (n_expert as u32, 1, 1),
                0,
                self.stream,
                &mut params2,
            )
            .is_ok()
        }
    }


    /// C2: encode a whole op graph at `batch` rows and wait for
    /// completion (the batched MoE prefill segment driver).
    pub fn encode_batch_sync(
        &self,
        g: &Graph,
        kv: &KvState,
        pos0: usize,
        batch: usize,
    ) -> Result<(), String> {
        self.encode_ops_batch(g, kv, pos0, batch, false)?;
        self.sync_stream();
        Ok(())
    }

    /// C2: upload `tokens` and embed them into act slot `dst`
    /// (row t lands at dst + t * hidden * 4 bytes), then wait.
    pub fn embed_tokens_sync(&self, tokens: &[u32], dst: Act) -> Result<(), String> {
        self.bind_ctx();
        if tokens.is_empty() || tokens.len() * 4 > self.tok_buf.len as usize {
            return Err("embed_tokens_sync: token count out of range".to_string());
        }
        let rc = unsafe {
            (self.api.cuMemcpyHtoD_v2)(
                self.tok_buf.ptr,
                tokens.as_ptr() as *const c_void,
                tokens.len() * 4,
            )
        };
        if rc != 0 {
            return Err(format!("embed token upload failed rc={rc}"));
        }
        self.launch_embed(self.tok_buf.ptr, dst, tokens.len())?;
        self.sync_stream();
        Ok(())
    }

    /// C2: batched GPU router logits for `rows` hidden rows at act
    /// slot `x`, written to act slot `out` as [rows][n_expert].
    /// Same exactness construction as encode_route_logits (pure
    /// products, then a strictly ascending sequential sum, bias
    /// added last), one row per grid plane, so the logits are
    /// bitwise the CPU router's. False on any admission or launch
    /// failure; the caller fails loud.
    pub fn encode_route_logits_b(
        &mut self,
        x: Act,
        router_w: TensorRef,
        router_bias: Option<&[f32]>,
        out: Act,
        hidden: usize,
        n_expert: usize,
        rows: usize,
    ) -> bool {
        if router_w.fmt != Fmt::F32 || n_expert == 0 || n_expert > 1024 || rows == 0 {
            return false;
        }
        self.bind_ctx();
        let arena_ptr = match self.arena.as_ref() {
            Some(a) => a.ptr,
            None => return false,
        };
        let act_ptr = match self.act.as_ref() {
            Some(a) => a.ptr,
            None => return false,
        };
        let mut bias_dev = 0u64;
        if let Some(bias) = router_bias {
            let need = (n_expert * 4) as u64;
            if self.grp_bias.as_ref().map(|b| b.len) < Some(need) {
                match CudaBuffer::alloc(need) {
                    Ok(b) => self.grp_bias = Some(b),
                    Err(_) => return false,
                }
            }
            bias_dev = self.grp_bias.as_ref().unwrap().ptr;
            unsafe {
                let _ = (self.api.cuMemcpyHtoDAsync_v2)(
                    bias_dev,
                    bias.as_ptr() as *const c_void,
                    need as usize,
                    self.stream,
                );
            }
        }
        let need = (rows * n_expert * hidden * 4) as u64;
        if self.route_prod_b.as_ref().map(|b| b.len) < Some(need) {
            match CudaBuffer::alloc(need) {
                Ok(b) => self.route_prod_b = Some(b),
                Err(_) => return false,
            }
        }
        let prod_ptr = self.route_prod_b.as_ref().unwrap().ptr;
        let mut p_w = arena_ptr + router_w.off;
        let mut p_x = act_ptr + x;
        let mut p_prod = prod_ptr;
        let mut p_hidden = hidden as u32;
        let mut p_nexp = n_expert as u32;
        let mut params1 = [
            &mut p_w as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_prod as *mut _ as *mut c_void,
            &mut p_hidden as *mut _ as *mut c_void,
            &mut p_nexp as *mut _ as *mut c_void,
        ];
        let blocks_y = (hidden as u32).div_ceil(256);
        unsafe {
            if launch_kernel(
                self.kernels.moe_route_products_b,
                (n_expert as u32, blocks_y, rows as u32),
                (256, 1, 1),
                0,
                self.stream,
                &mut params1,
            )
            .is_err()
            {
                return false;
            }
        }
        let mut q_prod = prod_ptr;
        let mut q_b = bias_dev;
        let mut q_out = act_ptr + out;
        let mut q_hidden = hidden as u32;
        let mut q_nexp = n_expert as u32;
        let mut params2 = [
            &mut q_prod as *mut _ as *mut c_void,
            &mut q_b as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut q_hidden as *mut _ as *mut c_void,
            &mut q_nexp as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.kernels.moe_route_sum_b,
                (rows as u32, 1, 1),
                (n_expert as u32, 1, 1),
                0,
                self.stream,
                &mut params2,
            )
            .is_ok()
        }
    }

    /// C2 helper: one tiled grouped-MXFP4 GEMM launch (tile 16
    /// rows x 128 cols x 32 K over the (eid, r0, cnt) group table).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_gemm_b(
        &self,
        w: TensorRef,
        bias: Option<TensorRef>,
        x: Act,
        y: Act,
        groups: Act,
        eid_rows: Act,
        rows_used: usize,
        inn: usize,
        out: usize,
        n_groups: usize,
        total_mtiles: usize,
        total_mtiles32: usize,
        total_mtiles64: usize,
    ) -> Result<(), String> {
        let arena_ptr = self.arena.as_ref().ok_or("no weight arena")?.ptr;
        let act_ptr = self.act.as_ref().ok_or("no act arena")?.ptr;
        // C2 MMA path: tensor-core grouped GEMM (f16 MMA class)
        // when the kernel is available; bias applied by a separate
        // row kernel since the MMA kernel has no epilogue.
        // UNDERKEEL_C2_MMA=0 forces the SIMT reference kernel.
        if std::env::var("UNDERKEEL_C2_MMA").as_deref() != Ok("0") {
            let k64 = if std::env::var("UNDERKEEL_C2_MMA64").as_deref() != Ok("0") {
                self.kernels.gemm_mma_mxfp4_grouped64
            } else {
                None
            };
            if let Some(k_mma) = k64 {
                let mut p_w = arena_ptr + w.off;
                let mut p_x = act_ptr + x;
                let mut p_y = act_ptr + y;
                let mut p_g = act_ptr + groups;
                let mut p_inn = inn as u32;
                let mut p_out = out as u32;
                let mut p_ng = n_groups as u32;
                let mut params = [
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut p_g as *mut _ as *mut c_void,
                    &mut p_inn as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_ng as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_kernel(
                        k_mma,
                        ((out as u32).div_ceil(64), total_mtiles64 as u32, 1),
                        (256, 1, 1),
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
                if let Some(b) = bias {
                    let mut p_y2 = act_ptr + y;
                    let mut p_b2 = arena_ptr + b.off;
                    let mut p_e2 = act_ptr + eid_rows;
                    let mut p_o2 = out as u32;
                    let mut params2 = [
                        &mut p_y2 as *mut _ as *mut c_void,
                        &mut p_b2 as *mut _ as *mut c_void,
                        &mut p_e2 as *mut _ as *mut c_void,
                        &mut p_o2 as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.add_bias_rows,
                            ((out as u32).div_ceil(256), rows_used as u32, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params2,
                        )?;
                    }
                }
                return Ok(());
            }
            if let Some(k_mma) = self.kernels.gemm_mma_mxfp4_grouped {
                let mut p_w = arena_ptr + w.off;
                let mut p_x = act_ptr + x;
                let mut p_y = act_ptr + y;
                let mut p_g = act_ptr + groups;
                let mut p_inn = inn as u32;
                let mut p_out = out as u32;
                let mut p_ng = n_groups as u32;
                let mut params = [
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut p_g as *mut _ as *mut c_void,
                    &mut p_inn as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_ng as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_kernel(
                        k_mma,
                        ((out as u32).div_ceil(32), total_mtiles32 as u32, 1),
                        (128, 1, 1),
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
                if let Some(b) = bias {
                    let mut p_y2 = act_ptr + y;
                    let mut p_b2 = arena_ptr + b.off;
                    let mut p_e2 = act_ptr + eid_rows;
                    let mut p_o2 = out as u32;
                    let mut params2 = [
                        &mut p_y2 as *mut _ as *mut c_void,
                        &mut p_b2 as *mut _ as *mut c_void,
                        &mut p_e2 as *mut _ as *mut c_void,
                        &mut p_o2 as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.add_bias_rows,
                            ((out as u32).div_ceil(256), rows_used as u32, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params2,
                        )?;
                    }
                }
                return Ok(());
            }
        }
        let mut p_w = arena_ptr + w.off;
        let mut p_x = act_ptr + x;
        let mut p_y = act_ptr + y;
        let mut p_g = act_ptr + groups;
        let mut p_b = bias.map(|b| arena_ptr + b.off).unwrap_or(0);
        let mut p_inn = inn as u32;
        let mut p_out = out as u32;
        let mut p_ng = n_groups as u32;
        let mut params = [
            &mut p_w as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_inn as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_ng as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.kernels.mxfp4_grouped_gemm,
                ((out as u32).div_ceil(128), total_mtiles as u32, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut params,
            )
        }
    }

    /// C2: the batched grouped-expert stage for one layer. Gathers
    /// the grouped rows out of `bh`, runs the gate/up grouped
    /// GEMMs, the SwigluOAI activation, the down grouped GEMM, and
    /// accumulates the routing-weighted sum into `bacc` (zeroed
    /// first). Launches are enqueued on the stream; the caller
    /// syncs (the tail ResNorm encode does).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_experts_b(
        &self,
        gate: TensorRef,
        up: TensorRef,
        down: TensorRef,
        gate_bias: Option<TensorRef>,
        up_bias: Option<TensorRef>,
        down_bias: Option<TensorRef>,
        bh: Act,
        pgx: Act,
        pgg: Act,
        pgu: Act,
        pgm: Act,
        pgo: Act,
        pidx: Act,
        pgroups: Act,
        pslotrow: Act,
        pbscales: Act,
        peid: Act,
        bacc: Act,
        hidden: usize,
        ff: usize,
        rows_used: usize,
        n_groups: usize,
        total_mtiles: usize,
        total_mtiles32: usize,
        total_mtiles64: usize,
        topk: usize,
        t_rows: usize,
    ) -> Result<(), String> {
        self.bind_ctx();
        let act_ptr = self.act.as_ref().ok_or("no act arena")?.ptr;
        unsafe {
            let _ = (self.api.cuMemsetD8Async)(
                act_ptr + bacc,
                0,
                t_rows * hidden * 4,
                self.stream,
            );
        }
        // Gather grouped rows: pgx[r] = bh[pidx[r]].
        {
            let mut p_src = act_ptr + bh;
            let mut p_idx = act_ptr + pidx;
            let mut p_dst = act_ptr + pgx;
            let mut p_hidden = hidden as u32;
            let mut params = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_idx as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut p_hidden as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    self.kernels.gather_rows_b,
                    ((hidden as u32).div_ceil(256), rows_used as u32, 1),
                    (256, 1, 1),
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        self.launch_grouped_gemm_b(
            gate, gate_bias, pgx, pgg, pgroups, peid, rows_used, hidden, ff,
            n_groups, total_mtiles, total_mtiles32, total_mtiles64,
        )?;
        self.launch_grouped_gemm_b(
            up, up_bias, pgx, pgu, pgroups, peid, rows_used, hidden, ff,
            n_groups, total_mtiles, total_mtiles32, total_mtiles64,
        )?;
        // SwigluOAI over the grouped rows.
        {
            let mut p_g = act_ptr + pgg;
            let mut p_u = act_ptr + pgu;
            let mut p_o = act_ptr + pgm;
            let mut p_n = ff as u32;
            let mut params = [
                &mut p_g as *mut _ as *mut c_void,
                &mut p_u as *mut _ as *mut c_void,
                &mut p_o as *mut _ as *mut c_void,
                &mut p_n as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    self.kernels.silu_mul_oai_f32,
                    ((ff as u32).div_ceil(256), rows_used as u32, 1),
                    (256, 1, 1),
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        self.launch_grouped_gemm_b(
            down, down_bias, pgm, pgo, pgroups, peid, rows_used, ff, hidden,
            n_groups, total_mtiles, total_mtiles32, total_mtiles64,
        )?;
        // Combine: bacc[t] += sum_s scale[t,s] * pgo[slotrow[t,s]].
        {
            let mut p_go = act_ptr + pgo;
            let mut p_slot = act_ptr + pslotrow;
            let mut p_sc = act_ptr + pbscales;
            let mut p_acc = act_ptr + bacc;
            let mut p_hidden = hidden as u32;
            let mut p_k = topk as u32;
            let mut params = [
                &mut p_go as *mut _ as *mut c_void,
                &mut p_slot as *mut _ as *mut c_void,
                &mut p_sc as *mut _ as *mut c_void,
                &mut p_acc as *mut _ as *mut c_void,
                &mut p_hidden as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    self.kernels.moe_combine_b,
                    ((hidden as u32).div_ceil(256), t_rows as u32, 1),
                    (256, 1, 1),
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_grouped_impl(
        &mut self,
        kv: &KvState,
        pos: usize,
        x: Act,
        gate: TensorRef,
        up: TensorRef,
        down: TensorRef,
        gate_bias: Option<TensorRef>,
        up_bias: Option<TensorRef>,
        down_bias: Option<TensorRef>,
        sel: &[(usize, f32)],
        ff: usize,
        hidden: usize,
        acc: Act,
        tail: &[Op],
    ) -> bool {
        let k = sel.len();
        if kv.buf.is_none() || k == 0 || k > 8 || !self.ops_supported(tail) {
            return false;
        }
        // OPT2 (shipped): the grouped expert kernels decode MXFP4
        // through a shared-memory E2M1 LUT instead of the arithmetic
        // decode chain. The LUT values are the exact pre-doubled
        // table entries and the accumulation order is unchanged, so
        // the variant is numerics-identical by construction.
        // UNDERKEEL_CUDA_GPTOSS_LUT=0 restores the OPT1 kernels.
        let lut_on = std::env::var("UNDERKEEL_CUDA_GPTOSS_LUT").as_deref() != Ok("0");
        let k_gateup = if lut_on {
            self.kernels.mxfp4_grouped_gateup_lut
        } else {
            self.kernels.mxfp4_grouped_gateup
        };
        let k_down = if lut_on {
            self.kernels.mxfp4_grouped_down_lut
        } else {
            self.kernels.mxfp4_grouped_down
        };
        self.bind_ctx();
        let t0 = Instant::now();
        // Runtime-owned slot scratch, (re)allocated lazily at the
        // largest shape seen; admission caps k at 8.
        let need_m = (8 * ff * 4) as u64;
        let need_o = (8 * hidden * 4) as u64;
        if self.grp_slot_m.as_ref().map(|b| b.len) < Some(need_m) {
            match CudaBuffer::alloc(need_m) {
                Ok(b) => self.grp_slot_m = Some(b),
                Err(_) => return false,
            }
        }
        if self.grp_slot_o.as_ref().map(|b| b.len) < Some(need_o) {
            match CudaBuffer::alloc(need_o) {
                Ok(b) => self.grp_slot_o = Some(b),
                Err(_) => return false,
            }
        }
        if self.grp_sel.is_none() {
            match CudaBuffer::alloc(64) {
                Ok(b) => self.grp_sel = Some(b),
                Err(_) => return false,
            }
        }
        let slot_m = self.grp_slot_m.as_ref().unwrap().ptr;
        let slot_o = self.grp_slot_o.as_ref().unwrap().ptr;
        let sel_ptr = self.grp_sel.as_ref().unwrap().ptr;
        let arena_ptr = match self.arena.as_ref() {
            Some(a) => a.ptr,
            None => return false,
        };
        let act_ptr = match self.act.as_ref() {
            Some(a) => a.ptr,
            None => return false,
        };
        // Stage the selection: [u32 ids x8][f32 weights x8].
        let mut host = [0u8; 64];
        for (i, &(id, w)) in sel.iter().enumerate() {
            host[i * 4..i * 4 + 4].copy_from_slice(&(id as u32).to_le_bytes());
            host[32 + i * 4..32 + i * 4 + 4]
                .copy_from_slice(&w.to_le_bytes());
        }
        unsafe {
            let _ = (self.api.cuMemcpyHtoDAsync_v2)(
                sel_ptr,
                host.as_ptr() as *const c_void,
                64,
                self.stream,
            );
        }
        let bias_ptr =
            |b: Option<TensorRef>| b.map(|t| arena_ptr + t.off).unwrap_or(0);
        unsafe {
            // K1: grouped gate+up -> slot_m.
            let mut p_wg = arena_ptr + gate.off;
            let mut p_wu = arena_ptr + up.off;
            let mut p_x = act_ptr + x;
            let mut p_ym = slot_m;
            let mut p_ids = sel_ptr;
            let mut p_bg = bias_ptr(gate_bias);
            let mut p_bu = bias_ptr(up_bias);
            let mut p_inn = hidden as u32;
            let mut p_out = ff as u32;
            let mut params = [
                &mut p_wg as *mut _ as *mut c_void,
                &mut p_wu as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_ym as *mut _ as *mut c_void,
                &mut p_ids as *mut _ as *mut c_void,
                &mut p_bg as *mut _ as *mut c_void,
                &mut p_bu as *mut _ as *mut c_void,
                &mut p_inn as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
            ];
            if launch_kernel(
                k_gateup,
                (((ff + 3) / 4) as u32, k as u32, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut params,
            )
            .is_err()
            {
                return false;
            }
            // K2: grouped down -> slot_o.
            let mut p_wd = arena_ptr + down.off;
            let mut p_xm = slot_m;
            let mut p_yo = slot_o;
            let mut p_bd = bias_ptr(down_bias);
            let mut p_inn2 = ff as u32;
            let mut p_out2 = hidden as u32;
            let mut params2 = [
                &mut p_wd as *mut _ as *mut c_void,
                &mut p_xm as *mut _ as *mut c_void,
                &mut p_yo as *mut _ as *mut c_void,
                &mut p_ids as *mut _ as *mut c_void,
                &mut p_bd as *mut _ as *mut c_void,
                &mut p_inn2 as *mut _ as *mut c_void,
                &mut p_out2 as *mut _ as *mut c_void,
            ];
            if launch_kernel(
                k_down,
                (((hidden + 3) / 4) as u32, k as u32, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut params2,
            )
            .is_err()
            {
                return false;
            }
            // K3: combine slots -> acc (bacc).
            let mut p_o = slot_o;
            let mut p_w = sel_ptr + 32;
            let mut p_acc = act_ptr + acc;
            let mut p_n = hidden as u32;
            let mut p_k = k as u32;
            let mut params3 = [
                &mut p_o as *mut _ as *mut c_void,
                &mut p_w as *mut _ as *mut c_void,
                &mut p_acc as *mut _ as *mut c_void,
                &mut p_n as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
            ];
            if launch_kernel(
                self.kernels.moe_combine_f32,
                (((hidden + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut params3,
            )
            .is_err()
            {
                return false;
            }
        }
        // Tail ops through the proven encoder, same stream, then
        // the segment contract's single sync.
        let g = Graph {
            ops: tail.to_vec(),
            x: 0,
            logits: u64::MAX,
            vocab: 0,
        };
        if self.encode_ops_batch(&g, kv, pos, 1, false).is_err() {
            return false;
        }
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        true
    }

    fn encode_ops_batch(
        &self,
        g: &Graph,
        kv: &KvState,
        pos0: usize,
        batch: usize,
        only_last_lm_head: bool,
    ) -> Result<(), String> {
        self.encode_ops_batch_ex(g, kv, pos0, batch, only_last_lm_head, 0, None, None)
    }

    fn encode_ops_batch_ex(
        &self,
        g: &Graph,
        kv: &KvState,
        pos0: usize,
        batch: usize,
        only_last_lm_head: bool,
        pos_ptr: u64,
        fixed_nsplits: Option<u32>,
        mut prof: Option<&mut Vec<(String, u64, CUevent, CUevent)>>,
    ) -> Result<(), String> {
        let arena_ptr = self.arena.as_ref().ok_or("no weight arena")?.ptr;
        let act_ptr = self.act.as_ref().ok_or("no act arena")?.ptr;
        let kv_ptr = kv.buf.as_ref().ok_or("no kv buffer")?.ptr;
        let kv_fmt_u32 = kv_fmt_to_u32(kv.kv_fmt);

        // Track last fused output width for batched strides (QKV / Gate+Up)
        let mut last_qkv_stride: u32 = 0;
        let mut last_gu_stride: u32 = 0;
        // Cache last quantized Q8_1 input (p_x, inn) so shared-input matvecs (Q/K/V, gate/up) quantize once!
        let mut last_q8_x: Option<(u64, usize)> = None;
        let mut last_f16_x: Option<(u64, usize)> = None;
        let n_ops = g.ops.len();

        for (op_idx, op) in g.ops.iter().enumerate() {
            let is_last_op = op_idx + 1 == n_ops;
            if !matches!(op, Op::Matvec { .. }) {
                last_q8_x = None; last_f16_x = None;
            }
            let prof_start = if prof.is_some() {
                let mut e: CUevent = std::ptr::null_mut();
                unsafe { let _ = (self.api.cuEventCreate)(&mut e, 0); let _ = (self.api.cuEventRecord)(e, self.stream); }
                Some(e)
            } else { None };
            let _op_res: () = match *op {
                Op::RmsNorm { x, y, w, rows, n, eps } => {
                    let mut p_x = act_ptr + x;
                    let mut p_y = act_ptr + y;
                    let mut p_w = w.map(|t| arena_ptr + t.off).unwrap_or(0u64);
                    let mut p_n = n as u32;
                    let mut p_eps = eps;
                    let total_rows = (rows * batch) as u32;
                    let mut params = [
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_y as *mut _ as *mut c_void,
                        &mut p_w as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_eps as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.rmsnorm_f32,
                            (total_rows, 1, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::Matvec { w, x, y, inn, out, cap, .. } => {
                    let mut p_w = arena_ptr + w.off;
                    let (mut p_x, mut p_y, eff_batch) = if (is_last_op || y == g.logits) && only_last_lm_head && batch > 1 {
                        (
                            act_ptr + x + ((batch - 1) * inn * 4) as u64,
                            act_ptr + y,
                            1u32,
                        )
                    } else {
                        (act_ptr + x, act_ptr + y, batch as u32)
                    };
                    let mut p_inn = inn as u32;
                    let mut p_out = out as u32;
                    let mut p_cap = cap;
                    let gx = ((out + 3) / 4) as u32;

                    // Pure-PTX 2-stage cp.async 128x128x32 FP16 Tensor Core GEMM (for batch >= 64!)
                    let f16_deq_func = if self.prefill_fp16_mma && eff_batch >= 64 && cap == 0.0 && inn % 32 == 0
                        && self.kernels.gemm_f16_128x128_mma.is_some()
                        && self.kernels.cast_f32_to_f16.is_some()
                    {
                        match w.fmt {
                            Fmt::Q4_K if inn % 256 == 0 => self.kernels.dequant_q4_k_f16,
                            Fmt::Q6_K if inn % 256 == 0 => self.kernels.dequant_q6_k_f16,
                            Fmt::Q8_0 => self.kernels.dequant_q8_0_f16,
                            _ => None,
                        }
                    } else {
                        None
                    };
                    // Tensor Core FP16-MMA prefill GEMM: 64x64x32 (8 warps, zero bank conflicts) for batch >= 32, 32x32x32 for 8..31
                    let mma64_func = if f16_deq_func.is_none() && self.prefill_fp16_mma && eff_batch >= 32 && cap == 0.0 && inn % 32 == 0 {
                        match w.fmt {
                            Fmt::Q4_K if inn % 256 == 0 => self.kernels.gemm_mma_q4_k_64,
                            Fmt::Q6_K if inn % 256 == 0 => self.kernels.gemm_mma_q6_k_64,
                            Fmt::Q8_0 => self.kernels.gemm_mma_q8_0_64,
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let mma_func = if f16_deq_func.is_none() && mma64_func.is_none() && self.prefill_fp16_mma && eff_batch >= 8 && cap == 0.0 && inn % 32 == 0 {
                        match w.fmt {
                            Fmt::Q4_K => self.kernels.gemm_mma_q4_k,
                            Fmt::Q8_0 => self.kernels.gemm_mma_q8_0,
                            Fmt::Q4_0 => self.kernels.gemm_mma_q4_0,
                            Fmt::Q6_K if inn % 256 == 0 => self.kernels.gemm_mma_q6_k,
                            _ => None,
                        }
                    } else {
                        None
                    };

                    // 4-token register-tiled prefill for Q4_K / Q8_0 / Q4_0 (batch 4..7 or non-MMA)
                    let b4_func = if f16_deq_func.is_none() && mma64_func.is_none() && mma_func.is_none() && eff_batch >= 4 && cap == 0.0 {
                        match w.fmt {
                            Fmt::Q4_K => Some(self.kernels.matvec_q4_k_b4),
                            Fmt::Q8_0 => Some(self.kernels.matvec_q8_0_b4),
                            Fmt::Q4_0 => Some(self.kernels.matvec_q4_0_b4),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let q4_0_dp4a = if inn % 64 == 0 && q4_0_gemv_v2_enabled() {
                        self.kernels.matvec_q4_0_dp4a_v2.unwrap_or(self.kernels.matvec_q4_0_dp4a)
                    } else {
                        self.kernels.matvec_q4_0_dp4a
                    };
                    let dp4a_func = if eff_batch == 1 && inn >= 512 && inn <= 65536 && inn % 32 == 0 {
                        match w.fmt {
                            Fmt::Q4_K if inn % 256 == 0 => Some(self.kernels.matvec_q4_k_dp4a),
                            Fmt::Q6_K if inn % 256 == 0 => Some(self.kernels.matvec_q6_k_dp4a),
                            Fmt::Q8_0 if inn <= 1024 => Some(self.kernels.matvec_q8_0_dp4a_s),
                            Fmt::Q8_0 => Some(self.kernels.matvec_q8_0_dp4a),
                            Fmt::Q4_0 => Some(q4_0_dp4a),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    if let Some(deq_func) = f16_deq_func {
                        let w_bytes = (out * inn * 2) as u64;
                        let mut p_w16 = {
                            let mut wb = self.f16_w_buf.borrow_mut();
                            if wb.as_ref().map_or(true, |b| b.len < w_bytes) {
                                *wb = Some(CudaBuffer::alloc(w_bytes)?);
                            }
                            wb.as_ref().unwrap().ptr
                        };
                        let x_elems = (eff_batch as usize) * inn;
                        let x_bytes = (x_elems * 2) as u64;
                        let mut p_x16 = {
                            let mut xb = self.f16_x_buf.borrow_mut();
                            if xb.as_ref().map_or(true, |b| b.len < x_bytes) {
                                *xb = Some(CudaBuffer::alloc(x_bytes)?);
                                last_f16_x = None;
                            }
                            xb.as_ref().unwrap().ptr
                        };

                        // 1. Cast X (f32 -> f16), cached across Q/K/V and Gate/Up!
                        if last_f16_x != Some((p_x, x_elems)) {
                            let mut p_nx = x_elems as u32;
                            let mut cparams = [
                                &mut p_x as *mut _ as *mut c_void,
                                &mut p_x16 as *mut _ as *mut c_void,
                                &mut p_nx as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    self.kernels.cast_f32_to_f16.unwrap(),
                                    (((x_elems + 1023) / 1024) as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    self.stream,
                                    &mut cparams,
                                )?;
                            }
                            last_f16_x = Some((p_x, x_elems));
                        }

                        let gx128_pre = ((out + 127) / 128) as u32;
                        let gy256_pre = (eff_batch + 255) / 256;
                        let gy128_pre = (eff_batch + 127) / 128;
                        let sm_count_pre = self.device_info.sm_count.max(1) as u32;
                        let gx64_pre = ((out + 63) / 64) as u32;
                        let _ = gy128_pre;
                        let fused_q4k = if matches!(w.fmt, Fmt::Q4_K) && inn % 256 == 0 && eff_batch >= 192 {
                            if self.kernels.gemm_q4_k_128x256_mma.is_some()
                                && gx128_pre * gy256_pre >= sm_count_pre * 2
                            {
                                Some((self.kernels.gemm_q4_k_128x256_mma.unwrap(), gx128_pre, gy256_pre))
                            } else if self.kernels.gemm_q4_k_64x256_mma.is_some()
                                && gx64_pre * gy256_pre >= sm_count_pre + 32
                            {
                                Some((self.kernels.gemm_q4_k_64x256_mma.unwrap(), gx64_pre, gy256_pre))
                            } else {
                                None
                            }
                        } else if matches!(w.fmt, Fmt::Q6_K)
                            && inn % 256 == 0
                            && eff_batch >= 192
                            && self.kernels.gemm_q6_k_64x256_mma.is_some()
                            && gx64_pre * gy256_pre >= sm_count_pre + 32
                        {
                            Some((self.kernels.gemm_q6_k_64x256_mma.unwrap(), gx64_pre, gy256_pre))
                        } else {
                            None
                        };
                        if let Some((qfn, qgx, qgy)) = fused_q4k {
                            let mut p_b = eff_batch;
                            let mut qparams = [
                                &mut p_w as *mut _ as *mut c_void,
                                &mut p_x16 as *mut _ as *mut c_void,
                                &mut p_y as *mut _ as *mut c_void,
                                &mut p_inn as *mut _ as *mut c_void,
                                &mut p_out as *mut _ as *mut c_void,
                                &mut p_b as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    qfn,
                                    (qgx, qgy, 1),
                                    (256, 1, 1),
                                    0,
                                    self.stream,
                                    &mut qparams,
                                )?;
                            }
                            continue;
                        }

                        // 2. Dequantize W -> FP16 (400+ GB/s warp-coalesced!)
                        let mut p_nblks = match w.fmt {
                            Fmt::Q8_0 => (out * (inn / 32)) as u32,
                            _ => (out * (inn / 256)) as u32,
                        };
                        let mut dparams = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_w16 as *mut _ as *mut c_void,
                            &mut p_nblks as *mut _ as *mut c_void,
                        ];
                        let deq_gx = match w.fmt {
                            Fmt::Q8_0 => (p_nblks + 15) / 16,
                            _ => (p_nblks + 3) / 4,
                        };
                        unsafe {
                            launch_kernel(
                                deq_func,
                                (deq_gx, 1, 1),
                                (128, 1, 1),
                                0,
                                self.stream,
                                &mut dparams,
                            )?;
                        }

                        // 3. Dynamic SM-aware 2-Stage cp.async + ldmatrix.x4 FP16 Tensor Core GEMM!
                        // Choose 128x128 when it saturates >= 2 waves of SMs; else 64x64 (20 KB SMEM, 2x occupancy)!
                        let mut p_b = eff_batch;
                        let mut gparams = [
                            &mut p_w16 as *mut _ as *mut c_void,
                            &mut p_x16 as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_b as *mut _ as *mut c_void,
                        ];
                        let gx128 = ((out + 127) / 128) as u32;
                        let gx64 = ((out + 63) / 64) as u32;
                        let gy128 = (eff_batch + 127) / 128;
                        let gy64 = (eff_batch + 63) / 64;
                        let sm_count = self.device_info.sm_count.max(1) as u32;
                        // Dynamic 3-tier SM + VRAM-bandwidth-aware tile selector:
                        // 1. Large W (> 56 MB, e.g. 16384x3072 = 100 MB) & batch >= 128 -> 128x128 (halves W VRAM reads!)
                        // 2. Medium W filling >= 2 waves of SMs                        -> 128x64  (XOR-swizzled, 3 CTAs/SM!)
                        // 3. Small W (e.g. out=1024)                                   -> 64x64   (20 KB SMEM, fills all SMs!)
                        let gy256 = (eff_batch + 255) / 256;
                        let (gemm_fn, gx_g, gy_g) = if self.kernels.gemm_f16_128x256_mma.is_some() && w_bytes >= 48 * 1024 * 1024 && eff_batch >= 192 && gx128 * gy256 >= sm_count * 2 {
                            (self.kernels.gemm_f16_128x256_mma.unwrap(), gx128, gy256)
                        } else if eff_batch >= 128 && (gx128 * gy128 >= sm_count * 2 || (w_bytes >= 40 * 1024 * 1024 && gx128 * gy128 >= sm_count)) {
                            (self.kernels.gemm_f16_128x128_mma.unwrap(), gx128, gy128)
                        } else if let Some(g128x64) = self.kernels.gemm_f16_128x64_mma {
                            if gx128 * gy64 >= sm_count * 2 || self.kernels.gemm_f16_64x64_mma.is_none() {
                                (g128x64, gx128, gy64)
                            } else {
                                (self.kernels.gemm_f16_64x64_mma.unwrap(), gx64, gy64)
                            }
                        } else {
                            (self.kernels.gemm_f16_128x128_mma.unwrap(), gx128, gy128)
                        };
                        unsafe {
                            launch_kernel(
                                gemm_fn,
                                (gx_g, gy_g, 1),
                                (256, 1, 1),
                                0,
                                self.stream,
                                &mut gparams,
                            )?;
                        }
                    } else if let Some(func) = mma64_func {
                        let mut p_batch = eff_batch;
                        let gx_m = ((out + 63) / 64) as u32;
                        let gy_m = (eff_batch + 63) / 64;
                        let mut params = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_batch as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(func, (gx_m, gy_m, 1), (256, 1, 1), 0, self.stream, &mut params)?;
                        }
                    } else if let Some(func) = mma_func {
                        let mut p_batch = eff_batch;
                        let gx_m = ((out + 31) / 32) as u32;
                        let gy_m = (eff_batch + 31) / 32;
                        let mut params = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_batch as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(func, (gx_m, gy_m, 1), (128, 1, 1), 0, self.stream, &mut params)?;
                        }
                    } else if let Some(func) = b4_func {
                        let mut p_batch = eff_batch;
                        let gy = (eff_batch + 3) / 4;
                        let mut params = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_batch as *mut _ as *mut c_void,
                            &mut p_cap as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(func, (gx, gy, 1), (128, 1, 1), 0, self.stream, &mut params)?;
                        }
                    } else if let Some(func) = dp4a_func {
                        let mut p_q8 = self.q8_1_buf.ptr;
                        if last_q8_x != Some((p_x, inn)) {
                            let mut p_nb = (inn / 32) as u32;
                            let mut qparams = [
                                &mut p_x as *mut _ as *mut c_void,
                                &mut p_q8 as *mut _ as *mut c_void,
                                &mut p_nb as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    self.kernels.quantize_q8_1,
                                    ((p_nb + 3) / 4, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    self.stream,
                                    &mut qparams,
                                )?;
                            }
                            last_q8_x = Some((p_x, inn));
                        }
                        if p_y == p_x {
                            last_q8_x = None; last_f16_x = None;
                        }
                        let mut params = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_q8 as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_cap as *mut _ as *mut c_void,
                        ];
                        let gx_dp4a = match w.fmt {
                            Fmt::Q4_K | Fmt::Q6_K => ((out + 1) / 2) as u32,
                            Fmt::Q4_0 => out as u32,
                            Fmt::Q8_0 if inn <= 1024 => ((out + 7) / 8) as u32,
                            Fmt::Q8_0 => out as u32,
                            _ => gx,
                        };
                        unsafe {
                            launch_kernel(func, (gx_dp4a, 1, 1), (128, 1, 1), 0, self.stream, &mut params)?;
                        }
                    } else {
                        let func = match (w.fmt, eff_batch) {
                            (Fmt::Q4_0, 1) => self.kernels.matvec_q4_0_vec,
                            (Fmt::Q4_0, _) => self.kernels.matvec_q4_0,
                            (Fmt::Q4_K, 1) => self.kernels.matvec_q4_k_vec,
                            (Fmt::Q4_K, _) => self.kernels.matvec_q4_k,
                            (Fmt::Q5_K, _) => self.kernels.matvec_q5_k,
                            (Fmt::Q6_K, _) => self.kernels.matvec_q6_k,
                            (Fmt::Q8_0, 1) => self.kernels.matvec_q8_0_vec,
                            (Fmt::Q8_0, _) => self.kernels.matvec_q8_0,
                            (Fmt::Mxfp4, _) => self.kernels.matvec_mxfp4,
                            (Fmt::F16, _) => self.kernels.matvec_f16,
                            (Fmt::BF16, _) => self.kernels.matvec_bf16,
                            (Fmt::F32, _) => self.kernels.matvec_f32,
                            _ => return Err(format!("Unsupported matvec fmt {:?}", w.fmt)),
                        };
                        let mut params = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_cap as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(func, (gx, eff_batch, 1), (128, 1, 1), 0, self.stream, &mut params)?;
                        }
                    }
                    last_qkv_stride = out as u32;
                    last_gu_stride = out as u32;
                }
                Op::AddBias { v, b, n } => {
                    let mut p_v = act_ptr + v;
                    let mut p_b = arena_ptr + b.off;
                    let mut p_n = n as u32;
                    let mut p_stride = n as u32;
                    let gx = ((n + 255) / 256) as u32;
                    let mut params = [
                        &mut p_v as *mut _ as *mut c_void,
                        &mut p_b as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_stride as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.add_bias_f32,
                            (gx, batch as u32, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::StdPrep {
                    q,
                    k,
                    v,
                    layer,
                    nq,
                    nk,
                    fr,
                    heads,
                    kvh,
                    hd,
                    rope_dim,
                    rope_neox,
                    eps,
                } => {
                    let q_dim = (heads * hd) as u32;
                    let kv_dim = (kvh * hd) as u32;
                    // Detect fused QKV vs QK+V vs separate Q/K/V strides from byte offsets
                    let k_rel = k.saturating_sub(q) / 4;
                    let v_rel = v.saturating_sub(q) / 4;
                    let (qstride, kstride, vstride) = if batch == 1 {
                        (q_dim, kv_dim, kv_dim)
                    } else if k_rel == q_dim as u64 && v_rel == (q_dim + kv_dim) as u64 {
                        let s = q_dim + 2 * kv_dim;
                        (s, s, s)
                    } else if k_rel == q_dim as u64 {
                        let s = q_dim + kv_dim;
                        (s, s, kv_dim)
                    } else {
                        (q_dim, kv_dim, kv_dim)
                    };
                    let _ = last_qkv_stride;

                    let mut p_bq = act_ptr + q;
                    let mut p_bk = act_ptr + k;
                    let mut p_bv = act_ptr + v;
                    let mut p_kc = kv_ptr + kv.k_off[layer];
                    let mut p_vc = kv_ptr + kv.v_off[layer];
                    let mut p_nq = nq.map(|t| arena_ptr + t.off).unwrap_or(0u64);
                    let mut p_nk = nk.map(|t| arena_ptr + t.off).unwrap_or(0u64);
                    let mut p_fr = arena_ptr + fr.off;
                    let mut p_heads = heads as u32;
                    let mut p_kvh = kvh as u32;
                    let mut p_hd = hd as u32;
                    let mut p_rope_hf = (rope_dim / 2) as u32;
                    let mut p_rope_neox = if rope_neox { 1u32 } else { 0u32 };
                    let mut p_pos0 = pos0 as u32;
                    let mut p_qs = qstride;
                    let mut p_ks = kstride;
                    let mut p_vs = vstride;
                    let mut p_kvf = kv_fmt_u32;
                    let mut p_eps = eps;
                    let mut p_pos_ptr = pos_ptr;

                    let mut params = [
                        &mut p_bq as *mut _ as *mut c_void,
                        &mut p_bk as *mut _ as *mut c_void,
                        &mut p_bv as *mut _ as *mut c_void,
                        &mut p_kc as *mut _ as *mut c_void,
                        &mut p_vc as *mut _ as *mut c_void,
                        &mut p_nq as *mut _ as *mut c_void,
                        &mut p_nk as *mut _ as *mut c_void,
                        &mut p_fr as *mut _ as *mut c_void,
                        &mut p_heads as *mut _ as *mut c_void,
                        &mut p_kvh as *mut _ as *mut c_void,
                        &mut p_hd as *mut _ as *mut c_void,
                        &mut p_rope_hf as *mut _ as *mut c_void,
                        &mut p_rope_neox as *mut _ as *mut c_void,
                        &mut p_pos0 as *mut _ as *mut c_void,
                        &mut p_qs as *mut _ as *mut c_void,
                        &mut p_ks as *mut _ as *mut c_void,
                        &mut p_vs as *mut _ as *mut c_void,
                        &mut p_kvf as *mut _ as *mut c_void,
                        &mut p_eps as *mut _ as *mut c_void,
                        &mut p_pos_ptr as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.std_prep,
                            ((heads + kvh) as u32, batch as u32, 1),
                            (128, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::Prep { q, k, v, layer, nq, nk, fr, heads, kvh, hd, swa, eps } => {
                    // Gemma-4 Prep:
                    // - For global layers (!swa), V is the raw K projection (pre-norm, pre-RoPE),
                    //   so copy K -> V first before norming/RoPEing K.
                    // - Then apply weightless RMSNorm on V, then Q/K RMSNorm + NeoX RoPE + KV append.
                    let q_dim = (heads * hd) as u32;
                    let kv_dim = (kvh * hd) as u32;
                    let k_rel = k.saturating_sub(q) / 4;
                    let v_rel = v.saturating_sub(q) / 4;
                    let (qstride, kstride, vstride) = if batch == 1 {
                        (q_dim, kv_dim, kv_dim)
                    } else if swa && k_rel == q_dim as u64 && v_rel == (q_dim + kv_dim) as u64 {
                        let s = q_dim + 2 * kv_dim;
                        (s, s, s)
                    } else if !swa && k_rel == q_dim as u64 {
                        let s = q_dim + kv_dim;
                        (s, s, kv_dim)
                    } else if k_rel == q_dim as u64 {
                        let s = q_dim + kv_dim;
                        (s, s, kv_dim)
                    } else {
                        (q_dim, kv_dim, kv_dim)
                    };
                    let (v_base, v_eff_stride) = if !swa {
                        // Copy raw K -> attn_scratch (avoids overlapping fused QK activation slots in batch > 1)
                        let dst_base = self.attn_scratch.ptr;
                        for t in 0..batch {
                            let src_k = act_ptr + k + (t as u64 * kstride as u64 * 4);
                            let dst_v = dst_base + (t as u64 * kv_dim as u64 * 4);
                            unsafe {
                                let _ = (self.api.cuMemcpyDtoDAsync_v2)(
                                    dst_v,
                                    src_k,
                                    (kv_dim as usize) * 4,
                                    self.stream,
                                );
                            }
                        }
                        (dst_base, kv_dim)
                    } else {
                        (act_ptr + v, vstride)
                    };
                    // Weightless RMSNorm on V (per token if fused stride, or contiguous if batch==1)
                    if batch == 1 || v_eff_stride == kv_dim {
                        let mut p_x = v_base;
                        let mut p_y = v_base;
                        let mut p_w = 0u64;
                        let mut p_n = hd as u32;
                        let mut p_eps = eps;
                        let mut params = [
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_n as *mut _ as *mut c_void,
                            &mut p_eps as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.rmsnorm_f32,
                                ((kvh * batch) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                    } else {
                        for t in 0..batch {
                            let mut p_x = v_base + (t as u64 * v_eff_stride as u64 * 4);
                            let mut p_y = p_x;
                            let mut p_w = 0u64;
                            let mut p_n = hd as u32;
                            let mut p_eps = eps;
                            let mut params = [
                                &mut p_x as *mut _ as *mut c_void,
                                &mut p_y as *mut _ as *mut c_void,
                                &mut p_w as *mut _ as *mut c_void,
                                &mut p_n as *mut _ as *mut c_void,
                                &mut p_eps as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    self.kernels.rmsnorm_f32,
                                    (kvh as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    self.stream,
                                    &mut params,
                                )?;
                            }
                        }
                    }
                    let mut p_bq = act_ptr + q;
                    let mut p_bk = act_ptr + k;
                    let mut p_bv = v_base;
                    let mut p_kc = kv_ptr + kv.k_off[layer];
                    let mut p_vc = kv_ptr + kv.v_off[layer];
                    let mut p_nq = arena_ptr + nq.off;
                    let mut p_nk = arena_ptr + nk.off;
                    let mut p_fr = arena_ptr + fr.off;
                    let mut p_heads = heads as u32;
                    let mut p_kvh = kvh as u32;
                    let mut p_hd = hd as u32;
                    let mut p_rope_hf = (hd / 2) as u32;
                    let mut p_rope_neox = 1u32;
                    let mut p_pos0 = pos0 as u32;
                    let mut p_qs = qstride;
                    let mut p_ks = kstride;
                    let mut p_vs = v_eff_stride;
                    let mut p_kvf = kv_fmt_u32;
                    let mut p_eps = eps;
                    let mut p_pos_ptr = pos_ptr;
                    let mut params = [
                        &mut p_bq as *mut _ as *mut c_void,
                        &mut p_bk as *mut _ as *mut c_void,
                        &mut p_bv as *mut _ as *mut c_void,
                        &mut p_kc as *mut _ as *mut c_void,
                        &mut p_vc as *mut _ as *mut c_void,
                        &mut p_nq as *mut _ as *mut c_void,
                        &mut p_nk as *mut _ as *mut c_void,
                        &mut p_fr as *mut _ as *mut c_void,
                        &mut p_heads as *mut _ as *mut c_void,
                        &mut p_kvh as *mut _ as *mut c_void,
                        &mut p_hd as *mut _ as *mut c_void,
                        &mut p_rope_hf as *mut _ as *mut c_void,
                        &mut p_rope_neox as *mut _ as *mut c_void,
                        &mut p_pos0 as *mut _ as *mut c_void,
                        &mut p_qs as *mut _ as *mut c_void,
                        &mut p_ks as *mut _ as *mut c_void,
                        &mut p_vs as *mut _ as *mut c_void,
                        &mut p_kvf as *mut _ as *mut c_void,
                        &mut p_eps as *mut _ as *mut c_void,
                        &mut p_pos_ptr as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.std_prep,
                            ((heads + kvh) as u32, batch as u32, 1),
                            (128, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::Copy { src, dst, n, dst_per_pos } => {
                    let resolve = |a: Addr, extra_elems: usize| -> u64 {
                        match a {
                            Addr::Act(o) => act_ptr + o + (extra_elems * 4) as u64,
                            Addr::KvK(l) => kv_ptr + kv.k_off[l] + (extra_elems * 4) as u64,
                            Addr::KvV(l) => kv_ptr + kv.v_off[l] + (extra_elems * 4) as u64,
                        }
                    };
                    if batch == 1 {
                        let sp = resolve(src, 0);
                        let dp = resolve(dst, pos0 * dst_per_pos);
                        unsafe {
                            let _ = (self.api.cuMemcpyDtoDAsync_v2)(dp, sp, n * 4, self.stream);
                        }
                    } else {
                        for t in 0..batch {
                            let sp = resolve(src, t * n);
                            let dp = resolve(dst, if dst_per_pos > 0 { (pos0 + t) * dst_per_pos } else { t * n });
                            unsafe {
                                let _ = (self.api.cuMemcpyDtoDAsync_v2)(dp, sp, n * 4, self.stream);
                            }
                        }
                    }
                }
                Op::Attn { q, layer, out, heads, hd, kvh, win, scale, sinks, .. } => {
                    let q_dim = (heads * hd) as u32;
                    let kv_dim = (kvh * hd) as u32;
                    let qstride = if batch == 1 {
                        q_dim
                    } else if let Some(Op::StdPrep { q: pq, k: pk, v: pv, .. }) =
                        op_idx.checked_sub(1).and_then(|i| g.ops.get(i))
                    {
                        let k_rel = pk.saturating_sub(*pq) / 4;
                        let v_rel = pv.saturating_sub(*pq) / 4;
                        if k_rel == q_dim as u64 && v_rel == (q_dim + kv_dim) as u64 {
                            q_dim + 2 * kv_dim
                        } else if k_rel == q_dim as u64 {
                            q_dim + kv_dim
                        } else {
                            q_dim
                        }
                    } else if let Some(Op::Prep { q: pq, k: pk, v: pv, swa, .. }) =
                        op_idx.checked_sub(1).and_then(|i| g.ops.get(i))
                    {
                        let k_rel = pk.saturating_sub(*pq) / 4;
                        let v_rel = pv.saturating_sub(*pq) / 4;
                        if *swa && k_rel == q_dim as u64 && v_rel == (q_dim + kv_dim) as u64 {
                            q_dim + 2 * kv_dim
                        } else if k_rel == q_dim as u64 {
                            q_dim + kv_dim
                        } else {
                            q_dim
                        }
                    } else {
                        q_dim
                    };

                    // gpt-oss attention sinks: a dedicated clone of the
                    // plain flash kernel folds the per-head sink logit
                    // into the softmax merge as a zero-value slot.
                    // C2: the kernel is batch-general by construction
                    // (ctaid.y = row, cur_pos = pos0 + row, causal and
                    // window bounds applied per row), so the former
                    // batch==1 guard is lifted; the batched MoE
                    // prefill path (UNDERKEEL_CUDA_MOE_PREFILL) relies
                    // on it. Decode (batch 1) is unchanged.
                    if let Some(sink_ref) = sinks {
                        let mut p_q = act_ptr + q;
                        let mut p_kc = kv_ptr + kv.k_off[layer];
                        let mut p_vc = kv_ptr + kv.v_off[layer];
                        let mut p_out = act_ptr + out;
                        let mut p_sinks = arena_ptr + sink_ref.off;
                        let mut p_heads = heads as u32;
                        let mut p_kvh = kvh as u32;
                        let mut p_hd = hd as u32;
                        let mut p_pos0 = pos0 as u32;
                        let mut p_win = win as u32;
                        let mut p_qs = qstride;
                        let mut p_kvf = kv_fmt_u32;
                        let mut p_scale = scale;
                        let mut p_pos_ptr = pos_ptr;
                        let mut params = [
                            &mut p_q as *mut _ as *mut c_void,
                            &mut p_kc as *mut _ as *mut c_void,
                            &mut p_vc as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_heads as *mut _ as *mut c_void,
                            &mut p_kvh as *mut _ as *mut c_void,
                            &mut p_hd as *mut _ as *mut c_void,
                            &mut p_pos0 as *mut _ as *mut c_void,
                            &mut p_win as *mut _ as *mut c_void,
                            &mut p_qs as *mut _ as *mut c_void,
                            &mut p_kvf as *mut _ as *mut c_void,
                            &mut p_scale as *mut _ as *mut c_void,
                            &mut p_pos_ptr as *mut _ as *mut c_void,
                            &mut p_sinks as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.attn_flash_sinks,
                                (heads as u32, batch as u32, 1),
                                (128, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                        continue;
                    }

                    // Split-K FlashDecoding for n=1 decode when seq_len >= 64 and hd <= 128!
                    // hd 256/512 (Gemma-4 SWA/global layers) ride the wide p1
                    // kernels (attn_splitk_p1_hd256/hd512) behind the toggle.
                    let eff_seq = if win > 0 { (pos0 + 1).min(win) } else { pos0 + 1 };
                    let splitk_ok = hd <= 128 || (splitk_wide_enabled() && (hd == 256 || hd == 512));
                    let want_splits = if let Some(fs) = fixed_nsplits {
                        if batch == 1 && splitk_ok && heads <= 128 && fs > 0 { fs } else { 0 }
                    } else if batch == 1 && splitk_ok && heads <= 128 && eff_seq >= 64 {
                        ((eff_seq + 63) / 64).min(16) as u32
                    } else {
                        0
                    };
                    if want_splits > 0 {
                        let gqa = if kvh > 0 && heads % kvh == 0 { heads / kvh } else { 1 };
                        let use_gqa_splitk = gqa == 2 && (hd == 64 || hd == 128);
                        let nsplits = if use_gqa_splitk { (want_splits * 2).min(16) } else { want_splits };
                        let total_slots = (heads as u64) * (nsplits as u64);
                        let sm_ptr = self.attn_scratch.ptr;
                        let sl_ptr = align256(sm_ptr + total_slots * 4);
                        let so_ptr = align256(sl_ptr + total_slots * 4);

                        let mut p_q = act_ptr + q;
                        let mut p_kc = kv_ptr + kv.k_off[layer];
                        let mut p_vc = kv_ptr + kv.v_off[layer];
                        let mut p_sm = sm_ptr;
                        let mut p_sl = sl_ptr;
                        let mut p_so = so_ptr;
                        let mut p_heads = heads as u32;
                        let mut p_kvh = kvh as u32;
                        let mut p_hd = hd as u32;
                        let mut p_pos = pos0 as u32;
                        let mut p_win = win as u32;
                        let mut p_kvf = kv_fmt_u32;
                        let mut p_ns = nsplits;
                        let mut p_scale = scale;
                        let mut p_pos_ptr = pos_ptr;

                        let mut params1 = [
                            &mut p_q as *mut _ as *mut c_void,
                            &mut p_kc as *mut _ as *mut c_void,
                            &mut p_vc as *mut _ as *mut c_void,
                            &mut p_sm as *mut _ as *mut c_void,
                            &mut p_sl as *mut _ as *mut c_void,
                            &mut p_so as *mut _ as *mut c_void,
                            &mut p_heads as *mut _ as *mut c_void,
                            &mut p_kvh as *mut _ as *mut c_void,
                            &mut p_hd as *mut _ as *mut c_void,
                            &mut p_pos as *mut _ as *mut c_void,
                            &mut p_win as *mut _ as *mut c_void,
                            &mut p_kvf as *mut _ as *mut c_void,
                            &mut p_ns as *mut _ as *mut c_void,
                            &mut p_scale as *mut _ as *mut c_void,
                            &mut p_pos_ptr as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            if use_gqa_splitk {
                                launch_kernel(
                                    self.kernels.attn_splitk_gqa_p1_hd128,
                                    (kvh as u32, nsplits, 1),
                                    (128, 1, 1),
                                    0,
                                    self.stream,
                                    &mut params1,
                                )?;
                            } else {
                                let p1 = match hd {
                                    256 => self.kernels.attn_splitk_p1_hd256,
                                    512 => self.kernels.attn_splitk_p1_hd512,
                                    _ => self.kernels.attn_splitk_p1_hd128,
                                };
                                launch_kernel(
                                    p1,
                                    (heads as u32, nsplits, 1),
                                    (128, 1, 1),
                                    0,
                                    self.stream,
                                    &mut params1,
                                )?;
                            }
                        }
                        let q_dim = heads * hd;
                        let fuse_p2_q8 = batch == 1
                            && hd % 32 == 0
                            && q_dim >= 512
                            && q_dim <= 65536
                            && matches!(
                                g.ops.get(op_idx + 1),
                                Some(Op::Matvec { w, x, inn, .. })
                                if *x == out && *inn == q_dim && match w.fmt {
                                    Fmt::Q4_K | Fmt::Q6_K => q_dim % 256 == 0,
                                    Fmt::Q8_0 | Fmt::Q4_0 => true,
                                    _ => false,
                                }
                            );
                        if fuse_p2_q8 {
                            let mut p_q8 = self.q8_1_buf.ptr;
                            let mut params2 = [
                                &mut p_sm as *mut _ as *mut c_void,
                                &mut p_sl as *mut _ as *mut c_void,
                                &mut p_so as *mut _ as *mut c_void,
                                &mut p_q8 as *mut _ as *mut c_void,
                                &mut p_hd as *mut _ as *mut c_void,
                                &mut p_ns as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    self.kernels.attn_splitk_p2_q8_1,
                                    (heads as u32, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    self.stream,
                                    &mut params2,
                                )?;
                            }
                            last_q8_x = Some((act_ptr + out, q_dim));
                        } else {
                            let mut p_out = act_ptr + out;
                            let mut params2 = [
                                &mut p_sm as *mut _ as *mut c_void,
                                &mut p_sl as *mut _ as *mut c_void,
                                &mut p_so as *mut _ as *mut c_void,
                                &mut p_out as *mut _ as *mut c_void,
                                &mut p_hd as *mut _ as *mut c_void,
                                &mut p_ns as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    self.kernels.attn_splitk_p2,
                                    (heads as u32, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    self.stream,
                                    &mut params2,
                                )?;
                            }
                        }
                    } else if batch == 1
                        && hd <= 128
                        && hd % 32 == 0
                        && (heads * hd) >= 512
                        && (heads * hd) <= 65536
                        && matches!(
                            g.ops.get(op_idx + 1),
                            Some(Op::Matvec { w, x, inn, .. })
                            if *x == out && *inn == (heads * hd) && match w.fmt {
                                Fmt::Q4_K | Fmt::Q6_K => (heads * hd) % 256 == 0,
                                Fmt::Q8_0 | Fmt::Q4_0 => true,
                                _ => false,
                            }
                        )
                    {
                        let mut p_q = act_ptr + q;
                        let mut p_kc = kv_ptr + kv.k_off[layer];
                        let mut p_vc = kv_ptr + kv.v_off[layer];
                        let mut p_q8 = self.q8_1_buf.ptr;
                        let mut p_heads = heads as u32;
                        let mut p_kvh = kvh as u32;
                        let mut p_hd = hd as u32;
                        let mut p_pos = pos0 as u32;
                        let mut p_win = win as u32;
                        let mut p_kvf = kv_fmt_u32;
                        let mut p_scale = scale;
                        let mut p_pos_ptr = pos_ptr;
                        let mut params = [
                            &mut p_q as *mut _ as *mut c_void,
                            &mut p_kc as *mut _ as *mut c_void,
                            &mut p_vc as *mut _ as *mut c_void,
                            &mut p_q8 as *mut _ as *mut c_void,
                            &mut p_heads as *mut _ as *mut c_void,
                            &mut p_kvh as *mut _ as *mut c_void,
                            &mut p_hd as *mut _ as *mut c_void,
                            &mut p_pos as *mut _ as *mut c_void,
                            &mut p_win as *mut _ as *mut c_void,
                            &mut p_kvf as *mut _ as *mut c_void,
                            &mut p_scale as *mut _ as *mut c_void,
                            &mut p_pos_ptr as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.attn_flash_hd128_q8_1,
                                (heads as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                        last_q8_x = Some((act_ptr + out, heads * hd));
                    } else if batch >= 8 && (hd == 64 || hd == 128) {
                        let mut p_q = act_ptr + q;
                        let mut p_kc = kv_ptr + kv.k_off[layer];
                        let mut p_vc = kv_ptr + kv.v_off[layer];
                        let mut p_out = act_ptr + out;
                        let mut p_heads = heads as u32;
                        let mut p_kvh = kvh as u32;
                        let mut p_hd = hd as u32;
                        let mut p_pos0 = pos0 as u32;
                        let mut p_batch = batch as u32;
                        let mut p_win = win as u32;
                        let mut p_kvf = kv_fmt_u32;
                        let mut p_scale = scale;
                        let mut p_qs = qstride;
                        let mut params = [
                            &mut p_q as *mut _ as *mut c_void,
                            &mut p_kc as *mut _ as *mut c_void,
                            &mut p_vc as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_heads as *mut _ as *mut c_void,
                            &mut p_kvh as *mut _ as *mut c_void,
                            &mut p_hd as *mut _ as *mut c_void,
                            &mut p_pos0 as *mut _ as *mut c_void,
                            &mut p_batch as *mut _ as *mut c_void,
                            &mut p_win as *mut _ as *mut c_void,
                            &mut p_kvf as *mut _ as *mut c_void,
                            &mut p_scale as *mut _ as *mut c_void,
                            &mut p_qs as *mut _ as *mut c_void,
                        ];
                        if batch >= 32 {
                            let fa_mma_opt = if hd == 64 { self.kernels.attn_prefill_mma_hd64.or(self.kernels.attn_prefill_mma_hd128) } else { self.kernels.attn_prefill_mma_hd128 };
                            if let Some(fa_mma) = fa_mma_opt {
                                let q_dim_usize = heads * hd;
                                let fuse_fa_f16 = op_idx + 2 < n_ops
                                    && self.kernels.gemm_f16_128x128_mma.is_some()
                                    && matches!(
                                        g.ops.get(op_idx + 1),
                                        Some(Op::Matvec { w, x, inn, .. })
                                        if *x == out && *inn == q_dim_usize && match w.fmt {
                                            Fmt::Q4_K | Fmt::Q6_K => q_dim_usize % 256 == 0,
                                            Fmt::Q8_0 => q_dim_usize % 32 == 0,
                                            _ => false,
                                        }
                                    );
                                let gy_fa = ((batch + 63) / 64) as u32;
                                if fuse_fa_f16 {
                                    let x_elems = batch * q_dim_usize;
                                    let x_bytes = (x_elems * 2) as u64;
                                    let p_x16 = {
                                        let mut xb = self.f16_x_buf.borrow_mut();
                                        if xb.as_ref().map_or(true, |b| b.len < x_bytes) {
                                            *xb = Some(CudaBuffer::alloc(x_bytes)?);
                                        }
                                        xb.as_ref().unwrap().ptr
                                    };
                                    let mut p_out16 = p_x16;
                                    let mut p_kvf16 = kv_fmt_u32 | 256;
                                    let mut params16 = [
                                        &mut p_q as *mut _ as *mut c_void,
                                        &mut p_kc as *mut _ as *mut c_void,
                                        &mut p_vc as *mut _ as *mut c_void,
                                        &mut p_out16 as *mut _ as *mut c_void,
                                        &mut p_heads as *mut _ as *mut c_void,
                                        &mut p_kvh as *mut _ as *mut c_void,
                                        &mut p_hd as *mut _ as *mut c_void,
                                        &mut p_pos0 as *mut _ as *mut c_void,
                                        &mut p_batch as *mut _ as *mut c_void,
                                        &mut p_win as *mut _ as *mut c_void,
                                        &mut p_kvf16 as *mut _ as *mut c_void,
                                        &mut p_scale as *mut _ as *mut c_void,
                                        &mut p_qs as *mut _ as *mut c_void,
                                    ];
                                    unsafe {
                                        launch_kernel(
                                            fa_mma,
                                            (heads as u32, gy_fa, 1),
                                            (128, 1, 1),
                                            0,
                                            self.stream,
                                            &mut params16,
                                        )?;
                                    }
                                    last_f16_x = Some((act_ptr + out, x_elems));
                                } else {
                                    unsafe {
                                        launch_kernel(
                                            fa_mma,
                                            (heads as u32, gy_fa, 1),
                                            (128, 1, 1),
                                            0,
                                            self.stream,
                                            &mut params,
                                        )?;
                                    }
                                }
                            } else {
                                let gy_fa = ((batch + 7) / 8) as u32;
                                unsafe {
                                    launch_kernel(
                                        self.kernels.attn_prefill_tiled_hd128,
                                        (heads as u32, gy_fa, 1),
                                        (256, 1, 1),
                                        0,
                                        self.stream,
                                        &mut params,
                                    )?;
                                }
                            }
                        } else {
                            let gy_fa = ((batch + 7) / 8) as u32;
                            unsafe {
                                launch_kernel(
                                    self.kernels.attn_prefill_tiled_hd128,
                                    (heads as u32, gy_fa, 1),
                                    (256, 1, 1),
                                    0,
                                    self.stream,
                                    &mut params,
                                )?;
                            }
                        }
                    } else {
                        let func = if hd > 256 {
                            self.kernels.attn_flash_hd512
                        } else {
                            self.kernels.attn_flash
                        };
                        let mut p_q = act_ptr + q;
                        let mut p_kc = kv_ptr + kv.k_off[layer];
                        let mut p_vc = kv_ptr + kv.v_off[layer];
                        let mut p_out = act_ptr + out;
                        let mut p_heads = heads as u32;
                        let mut p_kvh = kvh as u32;
                        let mut p_hd = hd as u32;
                        let mut p_pos0 = pos0 as u32;
                        let mut p_win = win as u32;
                        let mut p_qs = qstride;
                        let mut p_kvf = kv_fmt_u32;
                        let mut p_scale = scale;
                        let mut p_pos_ptr = pos_ptr;

                        let mut params = [
                            &mut p_q as *mut _ as *mut c_void,
                            &mut p_kc as *mut _ as *mut c_void,
                            &mut p_vc as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_heads as *mut _ as *mut c_void,
                            &mut p_kvh as *mut _ as *mut c_void,
                            &mut p_hd as *mut _ as *mut c_void,
                            &mut p_pos0 as *mut _ as *mut c_void,
                            &mut p_win as *mut _ as *mut c_void,
                            &mut p_qs as *mut _ as *mut c_void,
                            &mut p_kvf as *mut _ as *mut c_void,
                            &mut p_scale as *mut _ as *mut c_void,
                            &mut p_pos_ptr as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                func,
                                (heads as u32, batch as u32, 1),
                                (128, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                    }
                }
                Op::ResNorm { bf, bx, bh, wnext, n, eps } => {
                    let mut p_bf = act_ptr + bf;
                    let mut p_bx = act_ptr + bx;
                    let mut p_bh = act_ptr + bh;
                    let mut p_w = arena_ptr + wnext.off;
                    let mut p_n = n as u32;
                    let mut p_eps = eps;
                    let next_uses_dp4a = batch == 1
                        && n >= 512
                        && n <= 65536
                        && n % 32 == 0
                        && matches!(
                            g.ops.get(op_idx + 1),
                            Some(Op::Matvec { w, x, inn, .. })
                            if *x == bh && *inn == n && match w.fmt {
                                Fmt::Q4_K | Fmt::Q6_K => n % 256 == 0,
                                Fmt::Q8_0 | Fmt::Q4_0 => true,
                                _ => false,
                            }
                        );
                    if next_uses_dp4a {
                        let mut bh_needed = false;
                        for next_op in &g.ops[op_idx + 1..] {
                            match *next_op {
                                Op::Matvec { w, x, inn, .. } if x == bh => {
                                    let is_dp4a = inn == n && match w.fmt {
                                        Fmt::Q4_K | Fmt::Q6_K => n % 256 == 0,
                                        Fmt::Q8_0 | Fmt::Q4_0 => true,
                                        _ => false,
                                    };
                                    if !is_dp4a { bh_needed = true; break; }
                                }
                                Op::Matvec { .. } => {}
                                _ => break,
                            }
                        }
                        let mut p_bh_opt = if bh_needed { p_bh } else { 0u64 };
                        let mut p_q8 = self.q8_1_buf.ptr;
                        let mut params = [
                            &mut p_bf as *mut _ as *mut c_void,
                            &mut p_bx as *mut _ as *mut c_void,
                            &mut p_bh_opt as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_q8 as *mut _ as *mut c_void,
                            &mut p_n as *mut _ as *mut c_void,
                            &mut p_eps as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.res_norm_q8_1_f32,
                                (1, 1, 1),
                                (1024, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                        last_q8_x = Some((p_bh, n));
                    } else if batch >= 32
                        && n % 4 == 0
                        && op_idx + 2 < n_ops
                        && self.kernels.gemm_f16_128x128_mma.is_some()
                        && matches!(
                            g.ops.get(op_idx + 1),
                            Some(Op::Matvec { w, x, inn, .. })
                            if *x == bh && *inn == n && match w.fmt {
                                Fmt::Q4_K | Fmt::Q6_K => n % 256 == 0,
                                Fmt::Q8_0 => n % 32 == 0,
                                _ => false,
                            }
                        )
                        && g.ops[op_idx + 1..].iter().take_while(|op| matches!(op, Op::Matvec { .. })).enumerate().all(|(k, next_op)| {
                            match *next_op {
                                Op::Matvec { w, x, inn, .. } if x == bh => {
                                    (op_idx + 1 + k + 1 < n_ops) && inn == n && match w.fmt {
                                        Fmt::Q4_K | Fmt::Q6_K => n % 256 == 0,
                                        Fmt::Q8_0 => n % 32 == 0,
                                        _ => false,
                                    }
                                }
                                _ => true,
                            }
                        })
                    {
                        let x_elems = batch * n;
                        let x_bytes = (x_elems * 2) as u64;
                        let mut p_x16 = {
                            let mut xb = self.f16_x_buf.borrow_mut();
                            if xb.as_ref().map_or(true, |b| b.len < x_bytes) {
                                *xb = Some(CudaBuffer::alloc(x_bytes)?);
                            }
                            xb.as_ref().unwrap().ptr
                        };
                        let mut params = [
                            &mut p_bf as *mut _ as *mut c_void,
                            &mut p_bx as *mut _ as *mut c_void,
                            &mut p_x16 as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_n as *mut _ as *mut c_void,
                            &mut p_eps as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.res_norm_to_f16,
                                (batch as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                        last_f16_x = Some((p_bh, x_elems));
                    } else {
                        let mut params = [
                            &mut p_bf as *mut _ as *mut c_void,
                            &mut p_bx as *mut _ as *mut c_void,
                            &mut p_bh as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_n as *mut _ as *mut c_void,
                            &mut p_eps as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.res_norm_f32,
                                (batch as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                    }
                }
                Op::Chain { ba, bx, bh, wpa, wff, n, eps } => {
                    let mut p_bf = act_ptr + ba;
                    let mut p_bx = act_ptr + bx;
                    let mut p_bh = act_ptr + bh;
                    let mut p_w1 = arena_ptr + wpa.off;
                    let mut p_w2 = arena_ptr + wff.off;
                    let mut p_n = n as u32;
                    let mut p_eps = eps;
                    let mut p_scale = 1.0f32;
                    let mut params = [
                        &mut p_bf as *mut _ as *mut c_void,
                        &mut p_bx as *mut _ as *mut c_void,
                        &mut p_bh as *mut _ as *mut c_void,
                        &mut p_w1 as *mut _ as *mut c_void,
                        &mut p_w2 as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_eps as *mut _ as *mut c_void,
                        &mut p_scale as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.post_res_norm_f32,
                            (batch as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::Tail { bf, bx, wpf, n, eps, los } => {
                    let mut p_bf = act_ptr + bf;
                    let mut p_bx = act_ptr + bx;
                    let mut p_bh = 0u64;
                    let mut p_w1 = arena_ptr + wpf.off;
                    let mut p_w2 = 0u64;
                    let mut p_n = n as u32;
                    let mut p_eps = eps;
                    let mut p_scale = los;
                    let mut params = [
                        &mut p_bf as *mut _ as *mut c_void,
                        &mut p_bx as *mut _ as *mut c_void,
                        &mut p_bh as *mut _ as *mut c_void,
                        &mut p_w1 as *mut _ as *mut c_void,
                        &mut p_w2 as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_eps as *mut _ as *mut c_void,
                        &mut p_scale as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.post_res_norm_f32,
                            (batch as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::TailNorm { bf, bx, bh, wpf, wnext, n, eps, los } => {
                    let mut p_bf = act_ptr + bf;
                    let mut p_bx = act_ptr + bx;
                    let mut p_bh = act_ptr + bh;
                    let mut p_w1 = arena_ptr + wpf.off;
                    let mut p_w2 = arena_ptr + wnext.off;
                    let mut p_n = n as u32;
                    let mut p_eps = eps;
                    let mut p_scale = los;
                    let mut params = [
                        &mut p_bf as *mut _ as *mut c_void,
                        &mut p_bx as *mut _ as *mut c_void,
                        &mut p_bh as *mut _ as *mut c_void,
                        &mut p_w1 as *mut _ as *mut c_void,
                        &mut p_w2 as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_eps as *mut _ as *mut c_void,
                        &mut p_scale as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.post_res_norm_f32,
                            (batch as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::SiluMul { g: og, u, o, n } | Op::Act { g: og, u, o, n } => {
                    let is_geglu = matches!(op, Op::Act { .. });
                    let fuse_q8 = !is_geglu
                        && batch == 1
                        && n >= 512
                        && n <= 65536
                        && n % 32 == 0
                        && matches!(
                            g.ops.get(op_idx + 1),
                            Some(Op::Matvec { w, x, inn, .. })
                            if *x == o && *inn == n && match w.fmt {
                                Fmt::Q4_K | Fmt::Q6_K => n % 256 == 0,
                                Fmt::Q8_0 | Fmt::Q4_0 => true,
                                _ => false,
                            }
                        );
                    if fuse_q8 {
                        let mut p_g = act_ptr + og;
                        let mut p_u = act_ptr + u;
                        let mut p_q8 = self.q8_1_buf.ptr;
                        let mut p_nb = (n / 32) as u32;
                        let mut params = [
                            &mut p_g as *mut _ as *mut c_void,
                            &mut p_u as *mut _ as *mut c_void,
                            &mut p_q8 as *mut _ as *mut c_void,
                            &mut p_nb as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.silu_mul_q8_1_f32,
                                ((p_nb + 3) / 4, 1, 1),
                                (128, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                        last_q8_x = Some((act_ptr + o, n));
                    } else if !is_geglu
                        && batch >= 32
                        && n % 4 == 0
                        && op_idx + 2 < n_ops
                        && self.kernels.gemm_f16_128x128_mma.is_some()
                        && matches!(
                            g.ops.get(op_idx + 1),
                            Some(Op::Matvec { w, x, inn, .. })
                            if *x == o && *inn == n && match w.fmt {
                                Fmt::Q4_K | Fmt::Q6_K => n % 256 == 0,
                                Fmt::Q8_0 => n % 32 == 0,
                                _ => false,
                            }
                        )
                    {
                        let fused = u.saturating_sub(og) == (n * 4) as u64;
                        let stride = if fused { (2 * n) as u32 } else { n as u32 };
                        let x_elems = batch * n;
                        let x_bytes = (x_elems * 2) as u64;
                        let mut p_x16 = {
                            let mut xb = self.f16_x_buf.borrow_mut();
                            if xb.as_ref().map_or(true, |b| b.len < x_bytes) {
                                *xb = Some(CudaBuffer::alloc(x_bytes)?);
                            }
                            xb.as_ref().unwrap().ptr
                        };
                        let mut p_g = act_ptr + og;
                        let mut p_u = act_ptr + u;
                        let mut p_n = n as u32;
                        let mut p_gs = stride;
                        let mut p_us = stride;
                        let gx = ((n + 1023) / 1024) as u32;
                        let mut params = [
                            &mut p_g as *mut _ as *mut c_void,
                            &mut p_u as *mut _ as *mut c_void,
                            &mut p_x16 as *mut _ as *mut c_void,
                            &mut p_n as *mut _ as *mut c_void,
                            &mut p_gs as *mut _ as *mut c_void,
                            &mut p_us as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(
                                self.kernels.silu_mul_to_f16,
                                (gx, batch as u32, 1),
                                (256, 1, 1),
                                0,
                                self.stream,
                                &mut params,
                            )?;
                        }
                        last_f16_x = Some((act_ptr + o, x_elems));
                    } else {
                    let fused = u.saturating_sub(og) == (n * 4) as u64;
                    let stride = if batch == 1 {
                        n as u32
                    } else if fused {
                        (2 * n) as u32
                    } else {
                        n as u32
                    };
                    let _ = last_gu_stride;
                    let mut p_g = act_ptr + og;
                    let mut p_u = act_ptr + u;
                    let mut p_o = act_ptr + o;
                    let mut p_n = n as u32;
                    let mut p_gs = stride;
                    let mut p_us = stride;
                    let gx = if is_geglu { ((n + 255) / 256) as u32 } else { ((n + 1023) / 1024) as u32 };
                    let mut params = [
                        &mut p_g as *mut _ as *mut c_void,
                        &mut p_u as *mut _ as *mut c_void,
                        &mut p_o as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_gs as *mut _ as *mut c_void,
                        &mut p_us as *mut _ as *mut c_void,
                    ];
                    let func = if is_geglu {
                        self.kernels.geglu_f32
                    } else {
                        self.kernels.silu_mul_f32
                    };
                    unsafe {
                        launch_kernel(func, (gx, batch as u32, 1), (256, 1, 1), 0, self.stream, &mut params)?;
                    }
                    }
                }
                Op::SiluMulOai { g: og, u, o, n } => {
                    let mut p_g = act_ptr + og;
                    let mut p_u = act_ptr + u;
                    let mut p_o = act_ptr + o;
                    let mut p_n = n as u32;
                    let mut params = [
                        &mut p_g as *mut _ as *mut c_void,
                        &mut p_u as *mut _ as *mut c_void,
                        &mut p_o as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            self.kernels.silu_mul_oai_f32,
                            (((n + 255) / 256) as u32, batch as u32, 1),
                            (256, 1, 1),
                            0,
                            self.stream,
                            &mut params,
                        )?;
                    }
                }
                Op::Add { x, a, n } => {
                    let mut p_x = act_ptr + x;
                    let mut p_f = act_ptr + a;
                    let mut p_n = (n * batch) as u32;
                    let mut p_s = 1.0f32;
                    let gx = ((n * batch + 255) / 256) as u32;
                    let mut params = [
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_f as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_s as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(self.kernels.adds_f32, (gx, 1, 1), (256, 1, 1), 0, self.stream, &mut params)?;
                    }
                }
                Op::Adds { x, f, n, s } | Op::Fma { x, f, n, s } => {
                    let mut p_x = act_ptr + x;
                    let mut p_f = act_ptr + f;
                    let mut p_n = (n * batch) as u32;
                    let mut p_s = s;
                    let gx = ((n * batch + 255) / 256) as u32;
                    let mut params = [
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_f as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_s as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(self.kernels.adds_f32, (gx, 1, 1), (256, 1, 1), 0, self.stream, &mut params)?;
                    }
                }
                Op::Softcap { v, n, cap } => {
                    let sc_batch = if only_last_lm_head && v == g.logits { 1 } else { batch };
                    let mut p_v = act_ptr + v;
                    let mut p_n = (n * sc_batch) as u32;
                    let mut p_cap = cap;
                    let gx = ((n * sc_batch + 255) / 256) as u32;
                    let mut params = [
                        &mut p_v as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_cap as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(self.kernels.softcap_f32, (gx, 1, 1), (256, 1, 1), 0, self.stream, &mut params)?;
                    }
                }
                Op::Zero { x, n } => unsafe {
                    let _ = (self.api.cuMemsetD8Async)(act_ptr + x, 0, n * batch * 4, self.stream);
                },
                ref other => return Err(format!("Unsupported CUDA op: {other:?}")),
            };
            if let (Some(ea), Some(pv)) = (prof_start, prof.as_deref_mut()) {
                let mut eb: CUevent = std::ptr::null_mut();
                unsafe { let _ = (self.api.cuEventCreate)(&mut eb, 0); let _ = (self.api.cuEventRecord)(eb, self.stream); }
                let (label, bytes): (String, u64) = match *op {
                    Op::Matvec { w, inn, out, .. } => {
                        let b: u64 = match w.fmt {
                            Fmt::Q4_K => (out as u64) * ((inn as u64) / 256) * 144,
                            Fmt::Q6_K => (out as u64) * ((inn as u64) / 256) * 210,
                            Fmt::Q8_0 => (out as u64) * ((inn as u64) / 32) * 34,
                            Fmt::Q4_0 => (out as u64) * ((inn as u64) / 32) * 18,
                            Fmt::F16 | Fmt::BF16 => (out as u64) * (inn as u64) * 2,
                            _ => (out as u64) * (inn as u64) * 4,
                        };
                        (format!("Matvec {:?} {}x{}", w.fmt, out, inn), b)
                    }
                    Op::ResNorm { n, .. } => (format!("ResNorm {}", n), 0),
                    Op::RmsNorm { n, .. } => (format!("RmsNorm {}", n), 0),
                    Op::StdPrep { heads, hd, .. } => (format!("StdPrep {}x{}", heads, hd), 0),
                    Op::Attn { heads, hd, .. } => (format!("Attn {}x{}", heads, hd), 0),
                    Op::SiluMul { n, .. } => (format!("SiluMul {}", n), 0),
                    Op::Act { n, .. } => (format!("Act {}", n), 0),
                    Op::Add { n, .. } => (format!("Add {}", n), 0),
                    Op::AddBias { n, .. } => (format!("AddBias {}", n), 0),
                    _ => ("Other".to_string(), 0),
                };
                pv.push((label, bytes, ea, eb));
            }
        }
        Ok(())
    }

    fn launch_embed(&self, tok_dev_ptr: u64, out_act: Act, batch: usize) -> Result<(), String> {
        let (wemb, hidden, scale) = self.embed_cfg.ok_or("embed not configured")?;
        let fmt_u32 = fmt_to_u32(wemb.fmt).ok_or("unsupported embed fmt")?;
        let arena_ptr = self.arena.as_ref().ok_or("no arena")?.ptr;
        let act_ptr = self.act.as_ref().ok_or("no act")?.ptr;

        let mut p_w = arena_ptr + wemb.off;
        let mut p_toks = tok_dev_ptr;
        let mut p_out = act_ptr + out_act;
        let mut p_hidden = hidden as u32;
        let mut p_fmt = fmt_u32;
        let mut p_scale = scale;
        let gx = ((hidden + 127) / 128) as u32;
        let mut params = [
            &mut p_w as *mut _ as *mut c_void,
            &mut p_toks as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_hidden as *mut _ as *mut c_void,
            &mut p_fmt as *mut _ as *mut c_void,
            &mut p_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.kernels.embed_lookup,
                (gx, batch as u32, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn launch_argmax(&self, logits_act: Act, out_tok_dev_ptr: u64, vocab: usize, batch: usize) -> Result<(), String> {
        let act_ptr = self.act.as_ref().ok_or("no act")?.ptr;
        let mut p_logits = act_ptr + logits_act;
        let mut p_out = out_tok_dev_ptr;
        let mut p_vocab = vocab as u32;
        let mut params = [
            &mut p_logits as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_vocab as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.kernels.argmax_f32,
                (1, batch as u32, 1),
                (1024, 1, 1),
                0,
                self.stream,
                &mut params,
            )
        }
    }

    /// OPT5: launch the tie-exact argmax (see cuda_ptx.rs
    /// argmax_tie_f32). Output layout per token t: (u32 idx,
    /// f32 val) at out_dev_ptr + 8t.
    fn launch_argmax_tie(&self, logits_act: Act, out_dev_ptr: u64, vocab: usize, batch: usize) -> Result<(), String> {
        let act_ptr = self.act.as_ref().ok_or("no act")?.ptr;
        let mut p_logits = act_ptr + logits_act;
        let mut p_out = out_dev_ptr;
        let mut p_vocab = vocab as u32;
        let mut params = [
            &mut p_logits as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_vocab as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                self.kernels.argmax_tie_f32,
                (1, batch as u32, 1),
                (1024, 1, 1),
                0,
                self.stream,
                &mut params,
            )
        }
    }

    /// OPT5: greedy winner over a logits row, computed on the GPU
    /// with the CPU scan's exact tie-breaking (argmax_tie_f32).
    /// Only 8 bytes come back (winning index + its logit) instead
    /// of the full vocab row. The readback is the blocking D2H of
    /// read_act's contract: it orders after the kernel on the
    /// engine stream. None on any failure; the caller falls back
    /// to the CPU scan.
    pub fn moe_gpu_argmax(&self, logits: Act, vocab: usize) -> Option<(u32, f32)> {
        if vocab == 0 {
            return None;
        }
        self.bind_ctx();
        let out_ptr = {
            let mut slot = self.argmax_out.borrow_mut();
            if slot.as_ref().map(|b| b.len) < Some(8) {
                *slot = Some(CudaBuffer::alloc(8).ok()?);
            }
            slot.as_ref().unwrap().ptr
        };
        self.launch_argmax_tie(logits, out_ptr, vocab, 1).ok()?;
        let mut host = [0u8; 8];
        unsafe {
            let rc = (self.api.cuMemcpyDtoH_v2)(
                host.as_mut_ptr() as *mut c_void,
                out_ptr,
                8,
            );
            if rc != CUDA_SUCCESS {
                return None;
            }
        }
        Some((
            u32::from_le_bytes(host[0..4].try_into().unwrap()),
            f32::from_le_bytes(host[4..8].try_into().unwrap()),
        ))
    }

    pub fn encode_token(&mut self, g: &Graph, kv: &KvState, pos: usize) -> Option<Vec<f32>> {
        self.bind_ctx();
        let t0 = Instant::now();
        self.encode_ops_batch(g, kv, pos, 1, false).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let mut out = vec![0.0f32; g.vocab];
        self.read_act(g.logits, &mut out);
        Some(out)
    }

    pub fn encode_token_argmax(&mut self, g: &Graph, kv: &KvState, pos: usize) -> Option<u32> {
        self.bind_ctx();
        let t0 = Instant::now();
        self.encode_ops_batch(g, kv, pos, 1, false).ok()?;
        self.launch_argmax(g.logits, self.tok_buf.ptr, g.vocab, 1).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let mut pred = 0u32;
        unsafe {
            let _ = (self.api.cuMemcpyDtoH_v2)(
                &mut pred as *mut u32 as *mut c_void,
                self.tok_buf.ptr,
                4,
            );
        }
        Some(pred)
    }

    /// Capture (once per `(kv_ptr, kv_fmt, splitk_bucket)`) and launch a single-token
    /// decode CUDA Graph (`embed(tok_buf[0]) -> ops(d_pos) -> [argmax(tok_buf[1])]`).
    /// Falls back cleanly to direct stream launch if graph capture is rejected.
    fn run_gpu_profile(&self, g: &Graph, kv: &KvState, pos: usize) {
        self.sync_stream();
        let mk = || -> CUevent {
            let mut e: CUevent = std::ptr::null_mut();
            unsafe { let _ = (self.api.cuEventCreate)(&mut e, 0); }
            e
        };
        let rec = |e: CUevent| unsafe { let _ = (self.api.cuEventRecord)(e, self.stream); };
        let e0 = mk(); rec(e0);
        let _ = self.launch_embed(self.tok_buf.ptr, g.x, 1);
        let e1 = mk(); rec(e1);
        let mut op_evs: Vec<(String, u64, CUevent, CUevent)> = Vec::with_capacity(g.ops.len());
        let bucket: u32 = if pos < 512 { 8 } else { 16 };
        let _ = self.encode_ops_batch_ex(g, kv, pos, 1, false, 0, Some(bucket), Some(&mut op_evs));
        let e2 = mk(); rec(e2);
        let _ = self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1);
        let e3 = mk(); rec(e3);
        self.sync_stream();

        let elapsed = |a: CUevent, b: CUevent| -> f64 {
            let mut ms = 0.0f32;
            unsafe { let _ = (self.api.cuEventElapsedTime)(&mut ms, a, b); }
            (ms as f64) * 1000.0
        };
        let mut map: std::collections::BTreeMap<String, (usize, f64, u64)> = std::collections::BTreeMap::new();
        map.insert("00_Embed".into(), (1, elapsed(e0, e1), 0));
        map.insert("99_Argmax".into(), (1, elapsed(e2, e3), 0));
        let mut sum_ops = elapsed(e0, e1) + elapsed(e2, e3);
        let mut total_bytes = 0u64;
        for (name, bytes, ea, eb) in &op_evs {
            let us = elapsed(*ea, *eb);
            sum_ops += us;
            total_bytes += *bytes;
            let ent = map.entry(name.clone()).or_insert((0, 0.0, 0));
            ent.0 += 1;
            ent.1 += us;
            ent.2 += *bytes;
        }
        let total_us = elapsed(e0, e3);
        let mut rows: Vec<(String, usize, f64, u64)> = map.into_iter().map(|(k,(c,u,b))| (k,c,u,b)).collect();
        rows.sort_by(|a,b| b.2.partial_cmp(&a.2).unwrap());
        eprintln!("\n=== UNDERKEEL GPU PROFILE (pos={pos}, ops={}, total={:.1} us = {:.2} tok/s, sum_ops={:.1} us, weights={:.3} GB, eff={:.1} GB/s) ===",
            op_evs.len(), total_us, 1e6/total_us, sum_ops, (total_bytes as f64)/1e9, (total_bytes as f64)/(total_us*1e3));
        for (k, c, u, b) in rows {
            let gbs = if b > 0 && u > 0.0 { format!("{:6.1} GB/s", (b as f64) / (u * 1e3)) } else { "           ".to_string() };
            eprintln!("  {:32} x{:3} | {:7.1} us ({:5.1}%) | {:6.2} us/op | {}", k, c, u, 100.0*u/total_us, u/(c as f64), gbs);
        }
        for e in [e0, e1, e2, e3] { unsafe { let _ = (self.api.cuEventDestroy_v2)(e); } }
        for (_, _, a, b) in op_evs { unsafe { let _ = (self.api.cuEventDestroy_v2)(a); let _ = (self.api.cuEventDestroy_v2)(b); } }
    }

    fn launch_captured_decode(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        with_argmax: bool,
        commit_step: bool,
    ) -> Result<(), String> {
        static PROFILE_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if pos >= 128 && std::env::var_os("UNDERKEEL_PROFILE").is_some() && !PROFILE_ONCE.swap(true, std::sync::atomic::Ordering::SeqCst) {
            self.run_gpu_profile(g, kv, pos);
        }
        static NO_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_GRAPH.get_or_init(|| std::env::var_os("UNDERKEEL_NO_GRAPH").is_some()) {
            self.launch_embed(self.tok_buf.ptr, g.x, 1)?;
            self.encode_ops_batch(g, kv, pos, 1, false)?;
            if with_argmax {
                self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1)?;
                if commit_step {
                    let mut p_tb = self.tok_buf.ptr;
                    let mut p_pb = self.pos_buf.ptr;
                    let mut cp = [&mut p_tb as *mut _ as *mut c_void, &mut p_pb as *mut _ as *mut c_void];
                    unsafe { launch_kernel(self.kernels.graph_step_commit, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut cp)?; }
                }
            }
            return Ok(());
        }
        let kv_ptr = kv.buf.as_ref().ok_or("no kv")?.ptr;
        let kv_fmt_u32 = kv_fmt_to_u32(kv.kv_fmt);
        let bucket: u32 = if pos < 512 { 8 } else { 16 };
        let key = (kv_ptr, kv_fmt_u32, bucket | if commit_step { 0x100 } else { 0 });

        let slot = if with_argmax { &mut self.decode_graph } else { &mut self.logits_graph };
        let need_capture = match slot {
            Some((kp, kf, b, _)) => (*kp, *kf, *b) != key,
            None => true,
        };
        if need_capture {
            if let Some((_, _, _, old_exec)) = slot.take() {
                unsafe {
                    let _ = (self.api.cuGraphExecDestroy)(old_exec);
                }
            }
            self.sync_stream();
            let rc_beg = unsafe { (self.api.cuStreamBeginCapture_v2)(self.stream, 0) };
            if rc_beg == CUDA_SUCCESS {
                let cap_res = (|| -> Result<(), String> {
                    self.launch_embed(self.tok_buf.ptr, g.x, 1)?;
                    self.encode_ops_batch_ex(g, kv, pos, 1, false, self.pos_buf.ptr, Some(bucket), None)?;
                    if with_argmax {
                        self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1)?;
                        if commit_step {
                            let mut p_tb = self.tok_buf.ptr;
                            let mut p_pb = self.pos_buf.ptr;
                            let mut cp = [&mut p_tb as *mut _ as *mut c_void, &mut p_pb as *mut _ as *mut c_void];
                            unsafe { launch_kernel(self.kernels.graph_step_commit, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut cp)?; }
                        }
                    }
                    Ok(())
                })();
                let mut cu_graph: CUgraph = std::ptr::null_mut();
                let rc_end = unsafe { (self.api.cuStreamEndCapture)(self.stream, &mut cu_graph) };
                if cap_res.is_ok() && rc_end == CUDA_SUCCESS && !cu_graph.is_null() {
                    let mut exec: CUgraphExec = std::ptr::null_mut();
                    let rc_inst = unsafe { (self.api.cuGraphInstantiateWithFlags)(&mut exec, cu_graph, 0) };
                    unsafe {
                        let _ = (self.api.cuGraphDestroy)(cu_graph);
                    }
                    if rc_inst == CUDA_SUCCESS && !exec.is_null() {
                        let slot2 = if with_argmax { &mut self.decode_graph } else { &mut self.logits_graph };
                        *slot2 = Some((key.0, key.1, key.2, exec));
                    }
                } else if !cu_graph.is_null() {
                    unsafe {
                        let _ = (self.api.cuGraphDestroy)(cu_graph);
                    }
                }
            }
        }

        let exec_opt = if with_argmax {
            self.decode_graph.map(|(_, _, _, e)| e)
        } else {
            self.logits_graph.map(|(_, _, _, e)| e)
        };
        if let Some(exec) = exec_opt {
            if !commit_step {
                let mut p_dst = self.pos_buf.ptr;
                let mut p_val = pos as u32;
                let mut params = [
                    &mut p_dst as *mut _ as *mut c_void,
                    &mut p_val as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_kernel(self.kernels.set_u32, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut params)?;
                }
            }
            unsafe {
                let rc = (self.api.cuGraphLaunch)(exec, self.stream);
                if rc != CUDA_SUCCESS {
                    #[cfg(windows)]
                    crate::cuda_guard::record(rc);
                    return Err(format!("cuGraphLaunch failed: rc={rc}"));
                }
            }
            Ok(())
        } else {
            self.launch_embed(self.tok_buf.ptr, g.x, 1)?;
            self.encode_ops_batch(g, kv, pos, 1, false)?;
            if with_argmax {
                self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1)?;
                if commit_step {
                    let mut p_tb = self.tok_buf.ptr;
                    let mut p_pb = self.pos_buf.ptr;
                    let mut cp = [&mut p_tb as *mut _ as *mut c_void, &mut p_pb as *mut _ as *mut c_void];
                    unsafe { launch_kernel(self.kernels.graph_step_commit, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut cp)?; }
                }
            }
            Ok(())
        }
    }

    pub fn encode_token_gpu_embed_argmax(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        tok_id: u32,
    ) -> Option<u32> {
        self.bind_ctx();
        let t0 = Instant::now();
        let mut p_dst = self.tok_buf.ptr;
        let mut p_val = tok_id;
        let mut params = [
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_val as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(self.kernels.set_u32, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut params).ok()?;
        }
        self.launch_captured_decode(g, kv, pos, true, false).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        if !self.stream_ready() { return None; }
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let mut pred = 0u32;
        unsafe {
            if (self.api.cuMemcpyDtoH_v2)(
                &mut pred as *mut u32 as *mut c_void,
                self.tok_buf.ptr + 4,
                4,
            ) != CUDA_SUCCESS { return None; }
        }
        Some(pred)
    }

    pub fn encode_token_gpu_embed_logits(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        tok_id: u32,
    ) -> Option<&[f32]> {
        self.bind_ctx();
        let t0 = Instant::now();
        let mut p_dst = self.tok_buf.ptr;
        let mut p_val = tok_id;
        let mut params = [
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_val as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(self.kernels.set_u32, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut params).ok()?;
        }
        self.launch_captured_decode(g, kv, pos, false, false).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        if !self.stream_ready() { return None; }
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        if self.logits_host.len() < g.vocab {
            self.logits_host.resize(g.vocab, 0.0);
        }
        let act = self.act.as_ref().expect("act arena");
        unsafe {
            let rc = (self.api.cuMemcpyDtoH_v2)(
                self.logits_host.as_mut_ptr() as *mut c_void,
                act.ptr + g.logits,
                g.vocab * 4,
            );
            if rc != CUDA_SUCCESS {
                return None;
            }
        }
        Some(&self.logits_host[..g.vocab])
    }

    /// Zero-bubble async GPU greedy decode using CUDA Graphs:
    /// 1 cuGraphLaunch per token with ZERO CPU-GPU sync between tokens!
    pub fn encode_tokens_greedy_async(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos0: usize,
        first_tok: u32,
        count: usize,
    ) -> Option<Vec<u32>> {
        if !decode_fits(pos0, count, kv.cap, self.tok_buf.len as usize) {
            return None;
        }
        self.bind_ctx();
        let t0 = Instant::now();
        // tok_buf layout: [0]=cur_in, [1]=cur_out, [2..2+count+1]=recorded sequence
        // pos_buf layout: [0]=pos, [1]=step (both incremented inside CUDA Graph by graph_step_commit!)
        let init_toks: [u32; 3] = [first_tok, 0, first_tok];
        let init_pos: [u32; 2] = [pos0 as u32, 0];
        unsafe {
            if (self.api.cuMemcpyHtoDAsync_v2)(
                self.tok_buf.ptr,
                init_toks.as_ptr() as *const c_void,
                12,
                self.stream,
            ) != CUDA_SUCCESS { return None; }
            if (self.api.cuMemcpyHtoDAsync_v2)(
                self.pos_buf.ptr,
                init_pos.as_ptr() as *const c_void,
                8,
                self.stream,
            ) != CUDA_SUCCESS { return None; }
        }
        for step in 0..count {
            if let Err(e) = self.launch_captured_decode(g, kv, pos0 + step, true, true) {
                eprintln!("[underkeel-cuda] launch_captured_decode failed at step={step} pos={}: {e}", pos0 + step);
                return None;
            }
            if cfg!(windows) && (step + 1) % 64 == 0 && step + 1 < count {
                if !self.stream_ready() { return None; }
            }
        }
        self.stat_enc += t0.elapsed().as_secs_f64();
        if !self.stream_ready() { return None; }
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += count as u64;

        let mut all = vec![0u32; count + 1];
        unsafe {
            if (self.api.cuMemcpyDtoH_v2)(
                all.as_mut_ptr() as *mut c_void,
                self.tok_buf.ptr + 8,
                (count + 1) * 4,
            ) != CUDA_SUCCESS { return None; }
        }
        self.last_async_tokens = all.clone();
        all.truncate(count);
        Some(all)
    }

    pub fn last_async_pred(&self, count: usize) -> u32 {
        self.last_async_tokens.get(count).copied().unwrap_or(0)
    }

    pub fn encode_draft_k(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos0: usize,
        catchup_tok: Option<u32>,
        first_tok: u32,
        draft_n: usize,
    ) -> Option<Vec<u32>> {
        let mut cur_pos = pos0;
        if let Some(ct) = catchup_tok {
            self.encode_token_gpu_embed_argmax(g, kv, cur_pos, ct)?;
            cur_pos += 1;
        }
        let fed = self.encode_tokens_greedy_async(g, kv, cur_pos, first_tok, draft_n)?;
        let mut out = Vec::with_capacity(draft_n);
        if draft_n > 1 {
            out.extend_from_slice(&fed[1..]);
        }
        out.push(self.last_async_pred(draft_n));
        Some(out)
    }

    pub fn last_draft_top2(&self, draft_n: usize) -> Vec<u32> {
        vec![0u32; draft_n]
    }

    pub fn encode_batch_greedy(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        tokens: &[u32],
        all_logits: bool,
    ) -> Option<Vec<u32>> {
        self.encode_batch_greedy_ex(g, kv, start_pos, tokens, all_logits, 0, 0)
    }

    /// Batched prefill without predictions (shared with the Metal
    /// runtime): the CUDA path has no batched no-pred encode yet, so
    /// fall back to the existing per-token encode over the slice and
    /// discard the predictions. The KV result is identical to the
    /// non-batched prefill path (the caller in gguf_llm uses the
    /// same per-token encode when batching is off); a native CUDA
    /// batched prefill is a separate project. Returns false if any
    /// token's encode fails.
    pub fn encode_batch_prefill_nopred(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        tokens: &[u32],
    ) -> bool {
        for (j, &tok) in tokens.iter().enumerate() {
            if self.encode_token_gpu_embed_argmax(g, kv, start_pos + j, tok).is_none() {
                return false;
            }
        }
        true
    }

    pub fn encode_batch_greedy_ex(
        &mut self,
        g: &Graph,
        kv: &KvState,
        start_pos: usize,
        tokens: &[u32],
        all_logits: bool,
        _pos_offs: u32,
        _tree_mask: u64,
    ) -> Option<Vec<u32>> {
        let k = tokens.len();
        if k < 2 || k > 512 || (all_logits && k > 8) || kv.buf.is_none() || start_pos + k > kv.cap {
            return None;
        }
        self.bind_ctx();
        let t0 = Instant::now();
        unsafe {
            if (self.api.cuMemcpyHtoDAsync_v2)(
                self.tok_buf.ptr,
                tokens.as_ptr() as *const c_void,
                k * 4,
                self.stream,
            ) != CUDA_SUCCESS { return None; }
        }
        self.launch_embed(self.tok_buf.ptr, g.x, k).ok()?;
        if k >= 64 && std::env::var_os("UNDERKEEL_PROFILE_PREFILL").is_some() {
            let mut op_evs: Vec<(String, u64, CUevent, CUevent)> = Vec::with_capacity(g.ops.len());
            self.encode_ops_batch_ex(g, kv, start_pos, k, !all_logits, 0, None, Some(&mut op_evs)).ok()?;
            if !self.stream_ready() { return None; }
            let mut map: std::collections::BTreeMap<String, (usize, f64, u64)> = std::collections::BTreeMap::new();
            let mut sum_ms = 0.0f64;
            for (name, bytes, ea, eb) in &op_evs {
                let mut ms = 0.0f32;
                unsafe { let _ = (self.api.cuEventElapsedTime)(&mut ms, *ea, *eb); }
                let m = ms as f64;
                sum_ms += m;
                let ent = map.entry(name.clone()).or_insert((0, 0.0, 0));
                ent.0 += 1; ent.1 += m; ent.2 += *bytes;
            }
            let mut rows: Vec<_> = map.into_iter().collect();
            rows.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
            eprintln!("\n=== PREFILL GPU PROFILE (batch={k}, pos0={start_pos}, sum={sum_ms:.1} ms = {:.0} tok/s) ===", (k as f64) * 1000.0 / sum_ms);
            for (name, (cnt, ms, _)) in &rows {
                eprintln!("  {name:<32} x {cnt:>2} | {ms:>7.2} ms ({:>5.1}%) | {:>6.3} ms/op", 100.0 * ms / sum_ms, ms / (*cnt as f64));
            }
            for (_, _, a, b) in op_evs { unsafe { let _ = (self.api.cuEventDestroy_v2)(a); let _ = (self.api.cuEventDestroy_v2)(b); } }
        } else {
            self.encode_ops_batch(g, kv, start_pos, k, !all_logits).ok()?;
        }
        let out_n = if all_logits { k } else { 1 };
        let out_ptr = self.tok_buf.ptr + (k * 4) as u64;
        self.launch_argmax(g.logits, out_ptr, g.vocab, out_n).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        if !self.stream_ready() { return None; }
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += k as u64;

        let mut preds = vec![0u32; out_n];
        unsafe {
            if (self.api.cuMemcpyDtoH_v2)(
                preds.as_mut_ptr() as *mut c_void,
                out_ptr,
                out_n * 4,
            ) != CUDA_SUCCESS { return None; }
        }
        Some(preds)
    }

    pub fn copy_kv_slots(&self, kv: &KvState, kv_dim: usize, moves: &[(usize, usize)]) {
        if moves.is_empty() {
            return;
        }
        let kvbuf = match kv.buf.as_ref() {
            Some(b) => b,
            None => return,
        };
        self.bind_ctx();
        let slot_bytes = kv.kv_fmt.slot_bytes(kv_dim) as u64;
        for &(src, dst) in moves {
            if src == dst {
                continue;
            }
            let src_b = src as u64 * slot_bytes;
            let dst_b = dst as u64 * slot_bytes;
            for l in 0..kv.layers {
                unsafe {
                    let _ = (self.api.cuMemcpyDtoDAsync_v2)(
                        kvbuf.ptr + kv.k_off[l] + dst_b,
                        kvbuf.ptr + kv.k_off[l] + src_b,
                        slot_bytes as usize,
                        self.stream,
                    );
                    let _ = (self.api.cuMemcpyDtoDAsync_v2)(
                        kvbuf.ptr + kv.v_off[l] + dst_b,
                        kvbuf.ptr + kv.v_off[l] + src_b,
                        slot_bytes as usize,
                        self.stream,
                    );
                }
            }
        }
        self.sync_stream();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shift_kv_rope(
        &self,
        kv: &KvState,
        fr: TensorRef,
        kvh: usize,
        hd: usize,
        rope_dim: usize,
        rope_neox: bool,
        n_keep: usize,
        n_discard: usize,
        cur_pos: usize,
    ) -> bool {
        if n_discard == 0 || n_keep + n_discard > cur_pos {
            return false;
        }
        let n_move = cur_pos - (n_keep + n_discard);
        if n_move == 0 {
            return true;
        }
        let kvbuf = match kv.buf.as_ref() {
            Some(b) => b,
            None => return false,
        };
        let arena = match self.arena.as_ref() {
            Some(a) => a,
            None => return false,
        };
        self.bind_ctx();
        let kv_fmt_u32 = kv_fmt_to_u32(kv.kv_fmt);
        let mut done = 0usize;
        while done < n_move {
            // Chunk size <= n_discard guarantees zero read/write overlap
            let chunk = (n_move - done).min(n_discard);
            let src_pos = (n_keep + n_discard + done) as u32;
            let dst_pos = (n_keep + done) as u32;
            for l in 0..kv.layers {
                let mut p_kc = kvbuf.ptr + kv.k_off[l];
                let mut p_vc = kvbuf.ptr + kv.v_off[l];
                let mut p_fr = arena.ptr + fr.off;
                let mut p_kvh = kvh as u32;
                let mut p_hd = hd as u32;
                let mut p_rhf = (rope_dim / 2) as u32;
                let mut p_neox = if rope_neox { 1u32 } else { 0u32 };
                let mut p_src = src_pos;
                let mut p_dst = dst_pos;
                let mut p_delta = n_discard as u32;
                let mut p_kvf = kv_fmt_u32;
                let mut params = [
                    &mut p_kc as *mut _ as *mut c_void,
                    &mut p_vc as *mut _ as *mut c_void,
                    &mut p_fr as *mut _ as *mut c_void,
                    &mut p_kvh as *mut _ as *mut c_void,
                    &mut p_hd as *mut _ as *mut c_void,
                    &mut p_rhf as *mut _ as *mut c_void,
                    &mut p_neox as *mut _ as *mut c_void,
                    &mut p_src as *mut _ as *mut c_void,
                    &mut p_dst as *mut _ as *mut c_void,
                    &mut p_delta as *mut _ as *mut c_void,
                    &mut p_kvf as *mut _ as *mut c_void,
                ];
                let ok = unsafe {
                    launch_kernel(
                        self.kernels.kv_shift_rope,
                        (kvh as u32, chunk as u32, 1),
                        (128, 1, 1),
                        0,
                        self.stream,
                        &mut params,
                    )
                };
                if ok.is_err() {
                    return false;
                }
            }
            done += chunk;
        }
        self.sync_stream();
        true
    }
}

pub fn read_buffer_f32(buf: &CudaBuffer, byte_off: u64, dst: &mut [f32]) {
    if let Some(api) = cuda_api() {
        unsafe {
            let _ = (api.cuMemcpyDtoH_v2)(
                dst.as_mut_ptr() as *mut c_void,
                buf.ptr + byte_off,
                std::mem::size_of_val(dst),
            );
        }
    }
}

pub fn read_buffer_f16_as_f32(buf: &CudaBuffer, byte_off: u64, dst: &mut [f32]) {
    let mut raw = vec![0u16; dst.len()];
    if let Some(api) = cuda_api() {
        unsafe {
            let _ = (api.cuMemcpyDtoH_v2)(
                raw.as_mut_ptr() as *mut c_void,
                buf.ptr + byte_off,
                raw.len() * 2,
            );
        }
    }
    for (o, &h) in dst.iter_mut().zip(raw.iter()) {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x03ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 { sign } else {
                let mut m = mant;
                let mut e = -14;
                while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
                m &= 0x03ff;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
        };
        *o = f32::from_bits(bits);
    }
}

pub fn runtime() -> &'static Mutex<Option<Runtime>> {
    static RT: OnceLock<Mutex<Option<Runtime>>> = OnceLock::new();
    RT.get_or_init(|| Mutex::new(Runtime::new()))
}

#[cfg(all(test, not(feature = "disable-cuda")))]
mod tests {
    use super::*;
    use crate::core::{KvFmt, Op, Prologue};

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007fffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    #[test]
    #[ignore]
    fn cuda_kernel_bandwidth_profile() {
        let mut rt = Runtime::new().expect("CUDA runtime");
        println!(
            "GPU: {} ({:.2} GB, sm_{}{}, {} SMs)",
            rt.device_info.name,
            rt.device_info.total_mem_bytes as f64 / 1e9,
            rt.device_info.sm_major,
            rt.device_info.sm_minor,
            rt.device_info.sm_count
        );

        let copy_bytes = 128 * 1024 * 1024usize;
        let src = CudaBuffer::alloc(copy_bytes as u64).unwrap();
        let dst = CudaBuffer::alloc(copy_bytes as u64).unwrap();
        src.zero_sync();
        dst.zero_sync();
        unsafe {
            for _ in 0..5 {
                let _ = (rt.api.cuMemcpyDtoDAsync_v2)(dst.ptr, src.ptr, copy_bytes, rt.stream);
            }
            rt.sync_stream();
            let t0 = Instant::now();
            let iters = 30;
            for _ in 0..iters {
                let _ = (rt.api.cuMemcpyDtoDAsync_v2)(dst.ptr, src.ptr, copy_bytes, rt.stream);
            }
            rt.sync_stream();
            let dt = t0.elapsed().as_secs_f64();
            let gbps = (2.0 * copy_bytes as f64 * iters as f64) / dt / 1e9;
            println!("DtoD 128MB memcpy bandwidth: {:.1} GB/s", gbps);
        }
        drop(src);
        drop(dst);

        for mpath in [
            "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "models/Qwen3-0.6B-Q8_0.gguf",
        ] {
            if let Ok(mut f) = std::fs::File::open(mpath) {
                if let Ok(hdr) = crate::gguf::parse_typed(&mut f) {
                    let mut by_dt = std::collections::BTreeMap::<u32, (usize, usize)>::new();
                    for t in &hdr.tensors {
                        let ne: usize = t.dims.iter().map(|&d| d as usize).product();
                        let sz = match t.dtype {
                            0 => ne * 4,
                            1 | 30 => ne * 2,
                            2 => (ne / 32) * 18,
                            8 => (ne / 32) * 34,
                            12 => (ne / 256) * 144,
                            13 => (ne / 256) * 176,
                            14 => (ne / 256) * 210,
                            _ => ne,
                        };
                        let e = by_dt.entry(t.dtype).or_default();
                        e.0 += 1;
                        e.1 += sz;
                    }
                    println!("Model {mpath}:");
                    for (dt, (cnt, sz)) in by_dt {
                        let name = match dt {
                            0 => "F32", 1 => "F16", 2 => "Q4_0", 8 => "Q8_0",
                            12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K", 30 => "BF16", _ => "OTHER",
                        };
                        println!("  {name:5}: {cnt:3} tensors, {:6.1} MB", sz as f64 / 1e6);
                    }
                }
            }
        }

        rt.begin_model(400 * 1024 * 1024, 16 * 1024 * 1024);
        let x_off = rt.act_alloc(8192 * 4);
        let y_off = rt.act_alloc(151936 * 4);
        let x_ptr = rt.act.as_ref().unwrap().ptr + x_off;
        let y_ptr = rt.act.as_ref().unwrap().ptr + y_off;
        let w_ptr = rt.arena.as_ref().unwrap().ptr;

        let bench_k = |label: &str, func: CUfunction, use_dp4a: bool, rows_per_cta: usize, out: usize, inn: usize, wbytes: usize| {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_q8 = rt.q8_1_buf.ptr;
            let mut p_y = y_ptr;
            let mut p_inn = inn as u32;
            let mut p_out = out as u32;
            let mut p_cap = 0.0f32;
            let gx = ((out + rows_per_cta - 1) / rows_per_cta) as u32;
            let iters = 40;
            unsafe {
                if use_dp4a {
                    let mut p_nb = (inn / 32) as u32;
                    let mut qp = [
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_q8 as *mut _ as *mut c_void,
                        &mut p_nb as *mut _ as *mut c_void,
                    ];
                    let _ = launch_kernel(rt.kernels.quantize_q8_1, ((p_nb + 3) / 4, 1, 1), (128, 1, 1), 0, rt.stream, &mut qp);
                }
                let x_arg = if use_dp4a { &mut p_q8 } else { &mut p_x };
                let mut params = [
                    &mut p_w as *mut _ as *mut c_void,
                    x_arg as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut p_inn as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_cap as *mut _ as *mut c_void,
                ];
                for _ in 0..5 {
                    let _ = launch_kernel(func, (gx, 1, 1), (128, 1, 1), 0, rt.stream, &mut params);
                }
                rt.sync_stream();
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = launch_kernel(func, (gx, 1, 1), (128, 1, 1), 0, rt.stream, &mut params);
                }
                rt.sync_stream();
                let dt = t0.elapsed().as_secs_f64();
                let ms = dt * 1e3 / iters as f64;
                let gbps = (wbytes as f64 * iters as f64) / dt / 1e9;
                println!("  {label:28} [{out:6}x{inn:4}] {:6.1} MB -> {:6.3} ms | {:5.1} GB/s", wbytes as f64 / 1e6, ms, gbps);
            }
        };

        println!("Kernel decode bandwidth:");
        bench_k("q4_k_vec  (8192x3072)", rt.kernels.matvec_q4_k_vec, false, 4, 8192, 3072, 8192 * (3072 / 256) * 144);
        bench_k("q4_k_dp4a (8192x3072)", rt.kernels.matvec_q4_k_dp4a, true, 1, 8192, 3072, 8192 * (3072 / 256) * 144);
        bench_k("q4_k_vec  (3072x8192)", rt.kernels.matvec_q4_k_vec, false, 4, 3072, 8192, 3072 * (8192 / 256) * 144);
        bench_k("q4_k_dp4a (3072x8192)", rt.kernels.matvec_q4_k_dp4a, true, 1, 3072, 8192, 3072 * (8192 / 256) * 144);
        bench_k("q6_k      (3072x8192)", rt.kernels.matvec_q6_k, false, 4, 3072, 8192, 3072 * (8192 / 256) * 210);
        bench_k("q6_k_dp4a (3072x8192)", rt.kernels.matvec_q6_k_dp4a, true, 1, 3072, 8192, 3072 * (8192 / 256) * 210);
        bench_k("q6_k      (128256x3072)", rt.kernels.matvec_q6_k, false, 4, 128256, 3072, 128256 * (3072 / 256) * 210);
        bench_k("q6_k_dp4a (128256x3072)", rt.kernels.matvec_q6_k_dp4a, true, 1, 128256, 3072, 128256 * (3072 / 256) * 210);
        bench_k("q8_0_vec  (151936x1024)", rt.kernels.matvec_q8_0_vec, false, 4, 151936, 1024, 151936 * (1024 / 32) * 34);
        bench_k("q8_0_dp4a (151936x1024)", rt.kernels.matvec_q8_0_dp4a, true, 1, 151936, 1024, 151936 * (1024 / 32) * 34);
        bench_k("q8_0_vec  (3072x1024)", rt.kernels.matvec_q8_0_vec, false, 4, 3072, 1024, 3072 * (1024 / 32) * 34);
        bench_k("q8_0_dp4a (3072x1024)", rt.kernels.matvec_q8_0_dp4a, true, 1, 3072, 1024, 3072 * (1024 / 32) * 34);
        bench_k("q8_0_dp4as(3072x1024)", rt.kernels.matvec_q8_0_dp4a_s, true, 8, 3072, 1024, 3072 * (1024 / 32) * 34);
        bench_k("q4_k_dp4a (4096x3072)", rt.kernels.matvec_q4_k_dp4a, true, 1, 4096, 3072, 4096 * (3072 / 256) * 144);
        bench_k("q6_k_dp4a (1024x3072)", rt.kernels.matvec_q6_k_dp4a, true, 1, 1024, 3072, 1024 * (3072 / 256) * 210);
        bench_k("q4_k_dp4a (3072x3072)", rt.kernels.matvec_q4_k_dp4a, true, 1, 3072, 3072, 3072 * (3072 / 256) * 144);
        bench_k("q4_k_dp4a (16384x3072)", rt.kernels.matvec_q4_k_dp4a, true, 1, 16384, 3072, 16384 * (3072 / 256) * 144);

        // Profile non-matvec kernels in Llama-3.2-3B (28 layers, pos=160)
        println!("Non-matvec Llama-3.2-3B kernels (per-call & x28/x56 per-token):");
        let mut p_a = rt.act.as_ref().unwrap().ptr;
        let mut p_b = p_a + 16384 * 4;
        let mut p_c = p_b + 16384 * 4;
        let mut p_w = rt.arena.as_ref().unwrap().ptr;
        let mut p_q8 = rt.q8_1_buf.ptr;
        let mut p_n3072 = 3072u32;
        let mut p_nb96 = 96u32;
        let mut p_nb256 = 256u32;
        let mut p_eps = 1e-5f32;
        let mut p_voc = 128256u32;
        let mut p_tok = rt.tok_buf.ptr;
        let iters = 500;
        unsafe {
            // res_norm_q8_1_f32 (x56/tok)
            let mut pr = [&mut p_a as *mut _ as *mut c_void, &mut p_b as *mut _ as *mut c_void, &mut p_c as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void, &mut p_q8 as *mut _ as *mut c_void, &mut p_n3072 as *mut _ as *mut c_void, &mut p_eps as *mut _ as *mut c_void];
            for _ in 0..10 { let _ = launch_kernel(rt.kernels.res_norm_q8_1_f32, (1,1,1), (1024,1,1), 0, rt.stream, &mut pr); }
            rt.sync_stream();
            let t0 = Instant::now();
            for _ in 0..iters { let _ = launch_kernel(rt.kernels.res_norm_q8_1_f32, (1,1,1), (1024,1,1), 0, rt.stream, &mut pr); }
            rt.sync_stream();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  res_norm_q8_1 (n=3072)       -> {:6.4} ms | x56 = {:5.3} ms/tok", ms, ms * 56.0);

            // silu_mul_q8_1_f32 (x28/tok)
            let mut ps = [&mut p_a as *mut _ as *mut c_void, &mut p_b as *mut _ as *mut c_void, &mut p_q8 as *mut _ as *mut c_void, &mut p_nb256 as *mut _ as *mut c_void];
            for _ in 0..10 { let _ = launch_kernel(rt.kernels.silu_mul_q8_1_f32, (64,1,1), (128,1,1), 0, rt.stream, &mut ps); }
            rt.sync_stream();
            let t0 = Instant::now();
            for _ in 0..iters { let _ = launch_kernel(rt.kernels.silu_mul_q8_1_f32, (64,1,1), (128,1,1), 0, rt.stream, &mut ps); }
            rt.sync_stream();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  silu_mul_q8_1 (n=8192)       -> {:6.4} ms | x28 = {:5.3} ms/tok", ms, ms * 28.0);

            // quantize_q8_1 (n=3072, x28/tok after attn)
            let mut pq = [&mut p_a as *mut _ as *mut c_void, &mut p_q8 as *mut _ as *mut c_void, &mut p_nb96 as *mut _ as *mut c_void];
            for _ in 0..10 { let _ = launch_kernel(rt.kernels.quantize_q8_1, (24,1,1), (128,1,1), 0, rt.stream, &mut pq); }
            rt.sync_stream();
            let t0 = Instant::now();
            for _ in 0..iters { let _ = launch_kernel(rt.kernels.quantize_q8_1, (24,1,1), (128,1,1), 0, rt.stream, &mut pq); }
            rt.sync_stream();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  quantize_q8_1 (n=3072)       -> {:6.4} ms | x28 = {:5.3} ms/tok", ms, ms * 28.0);

            // argmax_f32 (vocab=128256, x1/tok)
            let mut pa = [&mut p_a as *mut _ as *mut c_void, &mut p_tok as *mut _ as *mut c_void, &mut p_voc as *mut _ as *mut c_void];
            for _ in 0..10 { let _ = launch_kernel(rt.kernels.argmax_f32, (1,1,1), (1024,1,1), 0, rt.stream, &mut pa); }
            rt.sync_stream();
            let t0 = Instant::now();
            for _ in 0..iters { let _ = launch_kernel(rt.kernels.argmax_f32, (1,1,1), (1024,1,1), 0, rt.stream, &mut pa); }
            rt.sync_stream();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  argmax_f32    (v=128256)     -> {:6.4} ms | x 1 = {:5.3} ms/tok", ms, ms);
        }
    }

    #[test]
    fn cuda_q6_k_dp4a_matches_cpu_reference() {
        let mut rt = Runtime::new().expect("CUDA runtime");
        rt.begin_model(1024 * 1024, 1024 * 1024);
        let inn = 1024usize;
        let out = 16usize;
        let nsb = inn / 256;
        let mut q6k_bytes = vec![0u8; out * nsb * 210];
        let mut ref_w = vec![0.0f32; out * inn];
        for r in 0..out {
            for sb in 0..nsb {
                let off = (r * nsb + sb) * 210;
                let d = 0.015f32 * (((r + sb) % 4) + 1) as f32;
                let dbits = f32_to_f16_bits(d);
                q6k_bytes[off + 208..off + 210].copy_from_slice(&dbits.to_le_bytes());
                let mut sc = [0i8; 16];
                for j in 0..16 {
                    sc[j] = (((r * 5 + sb * 3 + j * 7) % 31) as i32 - 15) as i8;
                    q6k_bytes[off + 192 + j] = sc[j] as u8;
                }
                for half in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((r * 3 + sb + half * 5 + l * 7) % 63) as i32;
                        let q2 = ((r * 5 + sb * 2 + half * 3 + l * 11) % 63) as i32;
                        let q3 = ((r * 7 + sb * 3 + half * 7 + l * 13) % 63) as i32;
                        let q4 = ((r * 11 + sb + half * 11 + l * 5) % 63) as i32;
                        q6k_bytes[off + half * 64 + l] = ((q1 & 0xF) | ((q3 & 0xF) << 4)) as u8;
                        q6k_bytes[off + half * 64 + 32 + l] = ((q2 & 0xF) | ((q4 & 0xF) << 4)) as u8;
                        q6k_bytes[off + 128 + half * 32 + l] =
                            (((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)) as u8;
                        let base = r * inn + sb * 256 + half * 128 + l;
                        ref_w[base] = d * sc[half * 8 + is] as f32 * (q1 - 32) as f32;
                        ref_w[base + 32] = d * sc[half * 8 + is + 2] as f32 * (q2 - 32) as f32;
                        ref_w[base + 64] = d * sc[half * 8 + is + 4] as f32 * (q3 - 32) as f32;
                        ref_w[base + 96] = d * sc[half * 8 + is + 6] as f32 * (q4 - 32) as f32;
                    }
                }
            }
        }
        let x: Vec<f32> = (0..inn).map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.05).collect();
        let w_ref = rt.stage(&q6k_bytes, Fmt::Q6_K, out as u64, inn as u64);
        let bx = rt.act_alloc((inn * 4) as u64);
        let by = rt.act_alloc((out * 4) as u64);
        let kv = KvState {
            buf: rt.alloc_kv(4096),
            k_off: vec![0],
            v_off: vec![2048],
            cap: 16,
            layers: 1,
            dead: false,
            kv_fmt: KvFmt::F32,
        };
        rt.write_act(bx, &x);
        let g = Graph {
            ops: vec![Op::Matvec {
                w: w_ref, x: bx, y: by, inn, out, pro: Prologue::None, cap: 0.0,
            }],
            x: bx,
            logits: by,
            vocab: out,
        };
        let got = rt.encode_token(&g, &kv, 0).expect("encode_token Q6_K dp4a");
        let mut max_err = 0.0f32;
        let mut max_l1_rel = 0.0f32;
        for r in 0..out {
            let expected: f32 = (0..inn).map(|c| ref_w[r * inn + c] * x[c]).sum();
            let l1: f32 = (0..inn).map(|c| (ref_w[r * inn + c] * x[c]).abs()).sum();
            let err = (got[r] - expected).abs();
            let l1_rel = err / l1.max(1.0);
            if err > max_err { max_err = err; }
            if l1_rel > max_l1_rel { max_l1_rel = l1_rel; }
        }
        println!("CUDA Q6_K dp4a (inn={inn}): max_err = {max_err:.6}, max_l1_rel = {max_l1_rel:.6}");
        assert!(max_l1_rel < 2e-3, "Q6_K dp4a max_l1_rel too high: {max_l1_rel}");
    }

    #[test]
    fn cuda_q4_k_dp4a_matches_cpu_reference() {
        let mut rt = Runtime::new().expect("CUDA runtime");
        rt.begin_model(1024 * 1024, 1024 * 1024);
        let inn = 1024usize;
        let out = 17usize; // odd out exercises has_row1=false tail guard!
        let nsb = inn / 256;
        let mut q4k_bytes = vec![0u8; out * nsb * 144];
        let mut ref_w = vec![0.0f32; out * inn];
        for r in 0..out {
            for sb in 0..nsb {
                let off = (r * nsb + sb) * 144;
                let d = 0.02f32 * (((r + sb) % 4) + 1) as f32;
                let dmin = 0.01f32 * (((r * 3 + sb) % 3) + 1) as f32;
                q4k_bytes[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                q4k_bytes[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for j in 0..8 {
                    sc[j] = ((r * 7 + sb * 5 + j * 11 + 3) % 63) as u8;
                    mn[j] = ((r * 3 + sb * 7 + j * 13 + 1) % 63) as u8;
                }
                for j in 0..4 {
                    q4k_bytes[off + 4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
                    q4k_bytes[off + 8 + j] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
                    q4k_bytes[off + 12 + j] = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4);
                }
                for g in 0..4 {
                    let s0 = d * sc[2 * g] as f32;
                    let m0 = dmin * mn[2 * g] as f32;
                    let s1 = d * sc[2 * g + 1] as f32;
                    let m1 = dmin * mn[2 * g + 1] as f32;
                    for l in 0..32 {
                        let lo = ((r * 5 + sb * 3 + g * 7 + l * 11) % 16) as u8;
                        let hi = ((r * 7 + sb * 2 + g * 5 + l * 13) % 16) as u8;
                        q4k_bytes[off + 16 + g * 32 + l] = lo | (hi << 4);
                        let base = r * inn + sb * 256 + g * 64 + l;
                        ref_w[base] = s0 * lo as f32 - m0;
                        ref_w[base + 32] = s1 * hi as f32 - m1;
                    }
                }
            }
        }
        let x: Vec<f32> = (0..inn).map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.04).collect();
        let w_ref = rt.stage(&q4k_bytes, Fmt::Q4_K, out as u64, inn as u64);
        let bx = rt.act_alloc((inn * 4) as u64);
        let by = rt.act_alloc((out * 4) as u64);
        let kv = KvState {
            buf: rt.alloc_kv(4096),
            k_off: vec![0],
            v_off: vec![2048],
            cap: 16,
            layers: 1,
            dead: false,
            kv_fmt: KvFmt::F32,
        };
        rt.write_act(bx, &x);
        let g = Graph {
            ops: vec![Op::Matvec {
                w: w_ref, x: bx, y: by, inn, out, pro: Prologue::None, cap: 0.0,
            }],
            x: bx,
            logits: by,
            vocab: out,
        };
        let got = rt.encode_token(&g, &kv, 0).expect("encode_token Q4_K dp4a");
        let mut max_err = 0.0f32;
        let mut max_l1_rel = 0.0f32;
        for r in 0..out {
            let expected: f32 = (0..inn).map(|c| ref_w[r * inn + c] * x[c]).sum();
            let l1: f32 = (0..inn).map(|c| (ref_w[r * inn + c] * x[c]).abs()).sum();
            let err = (got[r] - expected).abs();
            let l1_rel = err / l1.max(1.0);
            if err > max_err { max_err = err; }
            if l1_rel > max_l1_rel { max_l1_rel = l1_rel; }
        }
        println!("CUDA Q4_K dp4a (out={out}, inn={inn}): max_err = {max_err:.6}, max_l1_rel = {max_l1_rel:.6}");
        assert!(max_l1_rel < 2e-3, "Q4_K dp4a max_l1_rel too high: {max_l1_rel}");
    }

    #[test]
    fn cuda_argmax_handles_large_batched_vocabularies() {
        let mut rt = Runtime::new().expect("CUDA runtime");
        rt.begin_model(4096, 4 * 1024 * 1024);
        let batch = 3usize;
        let logits = rt.act_alloc((batch * 151936 * 4) as u64);
        let output = rt.act_alloc((batch * 4) as u64);
        for vocab in [4usize, 255, 256, 1023, 1024, 1025, 128256, 151936] {
            let winners = [vocab - 1, vocab / 2, 0];
            let mut values = vec![-100.0f32; batch * vocab];
            for (token, &winner) in winners.iter().enumerate() {
                values[token * vocab + winner] = -1.0;
            }
            rt.write_act(logits, &values);
            rt.launch_argmax(logits, rt.act.as_ref().unwrap().ptr + output, vocab, batch)
                .expect("argmax");
            rt.sync_stream();
            let mut result = vec![0.0f32; batch];
            rt.read_act(output, &mut result);
            let actual: Vec<usize> = result.iter().map(|value| value.to_bits() as usize).collect();
            assert_eq!(actual, winners, "vocab={vocab}");
        }
    }

    #[test]
    fn cuda_argmax_tie_matches_cpu_scan_on_adversarial_rows() {
        // OPT5: argmax_tie_f32 must reproduce the CPU greedy scan
        // (strict >, first index wins) exactly -- index and value
        // bits -- on ties, 1-ulp near-ties, NaN / -inf plateaus
        // and signed zeros, where a plain max reduction diverges.
        fn cpu_scan(row: &[f32]) -> (u32, f32) {
            let mut best_i = 0u32;
            let mut best = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best {
                    best = v;
                    best_i = i as u32;
                }
            }
            (best_i, best)
        }
        let mut rt = Runtime::new().expect("CUDA runtime");
        rt.begin_model(4096, 4 * 1024 * 1024);
        let logits = rt.act_alloc((201_088 * 4) as u64);
        let out = rt.act_alloc(8);
        let check = |rt: &mut Runtime, row: &[f32], label: &str| {
            rt.write_act(logits, row);
            let out_ptr = rt.act.as_ref().unwrap().ptr + out;
            rt.launch_argmax_tie(logits, out_ptr, row.len(), 1).expect("argmax_tie");
            rt.sync_stream();
            let mut host = vec![0.0f32; 2];
            rt.read_act(out, &mut host);
            let want = cpu_scan(row);
            assert_eq!(host[0].to_bits(), want.0, "{label}: index");
            assert_eq!(host[1].to_bits(), want.1.to_bits(), "{label}: value bits");
        };
        let neg = f32::NEG_INFINITY;
        let nan = f32::NAN;
        let mut cases: Vec<(String, Vec<f32>)> = Vec::new();
        for (v, at) in [(4usize, 0usize), (4, 3), (255, 254), (1024, 1023), (1025, 1024), (201_088, 201_087), (201_088, 100_000)] {
            let mut row = vec![-100.0f32; v];
            row[at] = -1.0;
            cases.push((format!("unique v={v} at={at}"), row));
        }
        for (v, a, b) in [(1000usize, 5usize, 900usize), (2048, 1023, 1024), (2048, 0, 2047), (201_088, 40_000, 160_000), (3000, 7, 1031)] {
            let mut row = vec![-100.0f32; v];
            row[a] = 3.25;
            row[b] = 3.25;
            cases.push((format!("tie v={v} {a}/{b}"), row));
        }
        {
            let mut row = vec![-100.0f32; 5000];
            row[4999] = 1.0;
            row[2500] = 1.0;
            row[3] = 1.0;
            cases.push(("tie3".into(), row));
        }
        {
            let x = 2.5f32;
            let dn = f32::from_bits(x.to_bits() - 1);
            let mut r1 = vec![-100.0f32; 4096];
            r1[2000] = x;
            r1[100] = dn;
            cases.push(("ulp hi-late".into(), r1));
            let mut r2 = vec![-100.0f32; 4096];
            r2[100] = x;
            r2[2000] = dn;
            cases.push(("ulp hi-early".into(), r2));
        }
        cases.push(("all -inf".into(), vec![neg; 4096]));
        cases.push(("all nan".into(), vec![nan; 4096]));
        cases.push(("all -fltmax".into(), vec![-f32::MAX; 4096]));
        cases.push(("all equal".into(), vec![7.0f32; 4096]));
        {
            let mut row = vec![-100.0f32; 4096];
            row[0] = nan;
            row[2048] = 1.0;
            row[4095] = nan;
            cases.push(("nan edges".into(), row));
        }
        {
            let mut row = vec![nan; 4096];
            row[1234] = -50.0;
            cases.push(("nan sea one finite".into(), row));
        }
        {
            let mut row = vec![neg; 100];
            row[7] = -0.0;
            row[3] = 0.0;
            cases.push(("zeros +-".into(), row));
        }
        {
            let mut row = vec![neg; 100];
            row[3] = -0.0;
            row[7] = 0.0;
            cases.push(("zeros -+".into(), row));
        }
        {
            let mut row = vec![-100.0f32; 3000];
            row[20] = f32::INFINITY;
            row[10] = f32::INFINITY;
            cases.push(("inf tie".into(), row));
        }
        cases.push(("one nan".into(), vec![nan]));
        cases.push(("one -inf".into(), vec![neg]));
        cases.push(("one val".into(), vec![42.0f32]));
        {
            let mut row = vec![0.0f32; 201_088];
            let mut s = 0x1234_5678u32;
            for v in row.iter_mut() {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = ((s >> 8) as f32) * (1.0 / 16_777_216.0) - 20.0;
            }
            row[999] = 50.0;
            row[200_000] = 50.0;
            cases.push(("random + planted tie".into(), row));
        }
        for (label, row) in &cases {
            check(&mut rt, row, label);
        }
    }

    #[test]
    fn cuda_async_token_feedback_matches_synchronous_decode() {
        let mut rt = Runtime::new().expect("CUDA runtime");
        rt.begin_model(4096, 4096);
        let hidden = 32usize;
        let vocab = 4usize;
        let mut embedding = vec![0.0f32; vocab * hidden];
        let mut weights = vec![0.0f32; vocab * hidden];
        for token in 0..vocab {
            embedding[token * hidden + token] = 1.0;
            weights[((token + 1) % vocab) * hidden + token] = 1.0;
        }
        let embedding_bytes = unsafe {
            std::slice::from_raw_parts(embedding.as_ptr() as *const u8, embedding.len() * 4)
        };
        let weight_bytes = unsafe {
            std::slice::from_raw_parts(weights.as_ptr() as *const u8, weights.len() * 4)
        };
        let wemb = rt.stage(embedding_bytes, Fmt::F32, vocab as u64, hidden as u64);
        let w = rt.stage(weight_bytes, Fmt::F32, vocab as u64, hidden as u64);
        rt.set_embed(wemb, hidden, 1.0);
        let x = rt.act_alloc((hidden * 4) as u64);
        let y = rt.act_alloc((vocab * 4) as u64);
        let graph = Graph {
            ops: vec![Op::Matvec {
                w, x, y, inn: hidden, out: vocab, pro: Prologue::None, cap: 0.0,
            }],
            x,
            logits: y,
            vocab,
        };
        let kv = KvState {
            buf: rt.alloc_kv(4096),
            k_off: vec![0],
            v_off: vec![2048],
            cap: 2048,
            layers: 1,
            dead: false,
            kv_fmt: KvFmt::F32,
        };
        for (pos, first, count) in [(0, 0u32, 1), (63, 2, 70), (511, 3, 520)] {
            let mut token = first;
            let mut expected = Vec::with_capacity(count);
            for step in 0..count {
                expected.push(token);
                token = rt.encode_token_gpu_embed_argmax(&graph, &kv, pos + step, token)
                    .expect("synchronous decode");
                assert_eq!(token, (first + step as u32 + 1) % vocab as u32);
            }
            let actual = rt.encode_tokens_greedy_async(&graph, &kv, pos, first, count)
                .expect("async decode");
            assert_eq!(actual, expected);
            assert_eq!(rt.last_async_pred(count), token);
        }
    }

    #[test]
    fn cuda_ptx_jit_and_kernels_smoke() {
        let mut rt = Runtime::new().expect("CUDA Runtime::new() should succeed on NVIDIA GPU");
        println!(
            "CUDA GPU: {} ({:.2} GB VRAM, sm_{}{}, {} SMs)",
            rt.device_info.name,
            rt.device_info.total_mem_bytes as f64 / 1e9,
            rt.device_info.sm_major,
            rt.device_info.sm_minor,
            rt.device_info.sm_count
        );

        rt.begin_model(1024 * 1024, 1024 * 1024);

        // 1. Test F32 matvec + RmsNorm + Argmax via Graph
        let inn = 256usize;
        let out = 16usize;
        let mut w_f32 = vec![0.0f32; out * inn];
        for r in 0..out {
            for c in 0..inn {
                w_f32[r * inn + c] = ((r as f32 + 1.0) * 0.01) * (((c % 7) as f32) - 3.0);
            }
        }
        let x: Vec<f32> = (0..inn).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let w_bytes = unsafe {
            std::slice::from_raw_parts(w_f32.as_ptr() as *const u8, w_f32.len() * 4)
        };
        let w_ref = rt.stage(w_bytes, Fmt::F32, out as u64, inn as u64);

        // Build Q4_0 weights (out x inn, 18 bytes per 32 elems)
        let nb = inn / 32;
        let mut q40_bytes = vec![0u8; out * nb * 18];
        let mut q40_ref_w = vec![0.0f32; out * inn];
        for r in 0..out {
            for b in 0..nb {
                let d = 0.05f32 * ((r + b) % 5 + 1) as f32;
                let dbits = f32_to_f16_bits(d);
                let off = (r * nb + b) * 18;
                q40_bytes[off..off + 2].copy_from_slice(&dbits.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r + b + j) % 15) as u8;
                    let hi = ((r * 3 + b + j) % 15) as u8;
                    q40_bytes[off + 2 + j] = lo | (hi << 4);
                    q40_ref_w[r * inn + b * 32 + j] = (lo as i32 - 8) as f32 * d;
                    q40_ref_w[r * inn + b * 32 + j + 16] = (hi as i32 - 8) as f32 * d;
                }
            }
        }
        let w_q40 = rt.stage(&q40_bytes, Fmt::Q4_0, out as u64, inn as u64);

        // Build Q8_0 weights (out x inn, 34 bytes per 32 elems)
        let mut q80_bytes = vec![0u8; out * nb * 34];
        let mut q80_ref_w = vec![0.0f32; out * inn];
        for r in 0..out {
            for b in 0..nb {
                let d = 0.02f32 * ((r + b) % 4 + 1) as f32;
                let dbits = f32_to_f16_bits(d);
                let off = (r * nb + b) * 34;
                q80_bytes[off..off + 2].copy_from_slice(&dbits.to_le_bytes());
                for j in 0..32 {
                    let q = (((r * 7 + b * 5 + j * 3) % 120) as i32 - 60) as i8;
                    q80_bytes[off + 2 + j] = q as u8;
                    q80_ref_w[r * inn + b * 32 + j] = q as f32 * d;
                }
            }
        }
        let w_q80 = rt.stage(&q80_bytes, Fmt::Q8_0, out as u64, inn as u64);

        let bx = rt.act_alloc((inn * 4) as u64);
        let by = rt.act_alloc((out * 4) as u64);
        let kv_buf = rt.alloc_kv(4096).unwrap();
        let kv = KvState {
            buf: Some(kv_buf),
            k_off: vec![0],
            v_off: vec![2048],
            cap: 16,
            layers: 1,
            dead: false,
            kv_fmt: KvFmt::F32,
        };

        rt.write_act(bx, &x);
        for (name, wref, ref_mat) in [
            ("F32", w_ref, &w_f32),
            ("Q4_0", w_q40, &q40_ref_w),
            ("Q8_0", w_q80, &q80_ref_w),
        ] {
            let g = Graph {
                ops: vec![Op::Matvec {
                    w: wref,
                    x: bx,
                    y: by,
                    inn,
                    out,
                    pro: Prologue::None,
                    cap: 0.0,
                }],
                x: bx,
                logits: by,
                vocab: out,
            };
            let got = rt.encode_token(&g, &kv, 0).expect("encode_token");
            let mut max_err = 0.0f32;
            for r in 0..out {
                let expected: f32 = (0..inn).map(|c| ref_mat[r * inn + c] * x[c]).sum();
                let err = (got[r] - expected).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            println!("CUDA matvec {name}: max_err = {max_err:.6}");
            assert!(max_err < 5e-2, "{name} max_err too high: {max_err}");
        }

        // 2. Test Tensor Core MMA prefill GEMM (batch=16, Q4_0, Q8_0, Q4_K)
        if rt.prefill_fp16_mma {
            // Build Q4_K weights (out x inn=256, 1 super-block = 144 bytes/row)
            let mut q4k_bytes = vec![0u8; out * 144];
            let mut q4k_ref_w = vec![0.0f32; out * inn];
            for r in 0..out {
                let off = r * 144;
                let d = 0.03f32 * ((r % 4) + 1) as f32;
                let dmin = 0.01f32 * ((r % 3) + 1) as f32;
                q4k_bytes[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                q4k_bytes[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
                let mut sc_arr = [0u8; 8];
                let mut m_arr = [0u8; 8];
                for j in 0..8 {
                    sc_arr[j] = ((r * 3 + j * 7 + 5) % 63) as u8;
                    m_arr[j] = ((r * 5 + j * 11 + 3) % 63) as u8;
                }
                let mut scales = [0u8; 12];
                for j in 0..4 {
                    scales[j] = (sc_arr[j] & 63) | ((sc_arr[j + 4] & 48) << 2);
                    scales[j + 4] = (m_arr[j] & 63) | ((m_arr[j + 4] & 48) << 2);
                    scales[j + 8] = (sc_arr[j + 4] & 15) | ((m_arr[j + 4] & 15) << 4);
                }
                q4k_bytes[off + 4..off + 16].copy_from_slice(&scales);
                for g in 0..4 {
                    for l in 0..32 {
                        let lo = ((r + g * 5 + l * 3) % 16) as u8;
                        let hi = ((r * 2 + g * 7 + l * 5) % 16) as u8;
                        q4k_bytes[off + 16 + g * 32 + l] = lo | (hi << 4);
                        q4k_ref_w[r * inn + (2 * g) * 32 + l] =
                            d * (sc_arr[2 * g] as f32) * (lo as f32) - dmin * (m_arr[2 * g] as f32);
                        q4k_ref_w[r * inn + (2 * g + 1) * 32 + l] =
                            d * (sc_arr[2 * g + 1] as f32) * (hi as f32) - dmin * (m_arr[2 * g + 1] as f32);
                    }
                }
            }
            let w_q4k = rt.stage(&q4k_bytes, Fmt::Q4_K, out as u64, inn as u64);

            let batch = 16usize;
            let mut xb = vec![0.0f32; batch * inn];
            for t in 0..batch {
                for c in 0..inn {
                    xb[t * inn + c] = (((t * 13 + c * 7) % 19) as f32 - 9.0) * 0.05;
                }
            }
            let bxb = rt.act_alloc((batch * inn * 4) as u64);
            let byb = rt.act_alloc((batch * out * 4) as u64);
            rt.write_act(bxb, &xb);
            for (name, wref, ref_mat) in [
                ("MMA_Q4_0", w_q40, &q40_ref_w),
                ("MMA_Q8_0", w_q80, &q80_ref_w),
                ("MMA_Q4_K", w_q4k, &q4k_ref_w),
            ] {
                let g = Graph {
                    ops: vec![Op::Matvec {
                        w: wref,
                        x: bxb,
                        y: byb,
                        inn,
                        out,
                        pro: Prologue::None,
                        cap: 0.0,
                    }],
                    x: bxb,
                    logits: byb,
                    vocab: out,
                };
                rt.encode_ops_batch(&g, &kv, 0, batch, false).expect("mma batch");
                rt.sync_stream();
                let mut got = vec![0.0f32; batch * out];
                rt.read_act(byb, &mut got);
                let mut max_err = 0.0f32;
                let mut first_bad = None;
                for t in 0..batch {
                    for r in 0..out {
                        let exp: f32 = (0..inn).map(|c| ref_mat[r * inn + c] * xb[t * inn + c]).sum();
                        let err = (got[t * out + r] - exp).abs();
                        if err > max_err {
                            max_err = err;
                            if err > 0.05 && first_bad.is_none() {
                                first_bad = Some((t, r, got[t * out + r], exp));
                            }
                        }
                    }
                }
                println!("CUDA {name} (b={batch}): max_err = {max_err:.6} first_bad={first_bad:?}");
                assert!(max_err < 0.25, "{name} max_err too high: {max_err}");
            }
        }
    }
}
