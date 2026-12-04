//! Keel CUDA GPU Runtime (`#[cfg(not(target_os = "macos"))]`) — mirrors `core.rs`'s
//! Metal `Runtime` & `KvState` API 1:1 on top of the zero-dependency CUDA Driver API
//! (`nvcuda.dll` / `libcuda.so.1`) and JIT-compiled PTX 7.0 kernels.

#![cfg(not(target_os = "macos"))]

use crate::core::{align256, Act, Addr, Fmt, Graph, KvFmt, Op, TensorRef};
use crate::cuda_driver::{
    cuda_api, get_kernel, launch_kernel, load_ptx_module, query_device_info, CudaApi, CudaBuffer,
    CudaDeviceInfo, CUcontext, CUdevice, CUfunction, CUgraph, CUgraphExec, CUmodule, CUstream,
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
    post_res_norm_f32: CUfunction,
    add_bias_f32: CUfunction,
    silu_mul_f32: CUfunction,
    geglu_f32: CUfunction,
    adds_f32: CUfunction,
    softcap_f32: CUfunction,
    matvec_f32: CUfunction,
    matvec_f16: CUfunction,
    matvec_bf16: CUfunction,
    matvec_q4_0: CUfunction,
    matvec_q4_0_vec: CUfunction,
    matvec_q4_0_dp4a: CUfunction,
    matvec_q4_0_b4: CUfunction,
    matvec_q8_0: CUfunction,
    matvec_q8_0_vec: CUfunction,
    matvec_q8_0_dp4a: CUfunction,
    matvec_q8_0_b4: CUfunction,
    matvec_q4_k: CUfunction,
    matvec_q4_k_vec: CUfunction,
    matvec_q4_k_dp4a: CUfunction,
    matvec_q4_k_b4: CUfunction,
    quantize_q8_1: CUfunction,
    matvec_q5_k: CUfunction,
    matvec_q6_k: CUfunction,
    std_prep: CUfunction,
    attn_flash: CUfunction,
    attn_flash_hd512: CUfunction,
    attn_splitk_p1_hd128: CUfunction,
    attn_splitk_p2: CUfunction,
    embed_lookup: CUfunction,
    argmax_f32: CUfunction,
    kv_shift_rope: CUfunction,
    set_u32: CUfunction,
    gemm_mma_q4_k: Option<CUfunction>,
    gemm_mma_q8_0: Option<CUfunction>,
    gemm_mma_q4_0: Option<CUfunction>,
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

fn kv_fmt_to_u32(kv_fmt: KvFmt) -> u32 {
    match kv_fmt {
        KvFmt::F32 => 0,
        KvFmt::F16 => 1,
        KvFmt::Q8_0 => 2,
    }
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
            let (mma_module, gemm_mma_q4_k, gemm_mma_q8_0, gemm_mma_q4_0) = if device_info.sm_major >= 8 {
                let mma_ptx = build_mma_ptx();
                match load_ptx_module(&mma_ptx) {
                    Ok(mm) => {
                        let q4k = get_kernel(mm, "gemm_mma_q4_k").ok();
                        let q80 = get_kernel(mm, "gemm_mma_q8_0").ok();
                        let q40 = get_kernel(mm, "gemm_mma_q4_0").ok();
                        (Some(mm), q4k, q80, q40)
                    }
                    Err(e) => {
                        eprintln!("[underkeel-cuda] Tensor Core MMA PTX compile warning: {e}");
                        (None, None, None, None)
                    }
                }
            } else {
                (None, None, None, None)
            };
            let kernels = match (|| -> Result<CudaKernels, String> {
                Ok(CudaKernels {
                    rmsnorm_f32: get_kernel(module, "rmsnorm_f32")?,
                    res_norm_f32: get_kernel(module, "res_norm_f32")?,
                    post_res_norm_f32: get_kernel(module, "post_res_norm_f32")?,
                    add_bias_f32: get_kernel(module, "add_bias_f32")?,
                    silu_mul_f32: get_kernel(module, "silu_mul_f32")?,
                    geglu_f32: get_kernel(module, "geglu_f32")?,
                    adds_f32: get_kernel(module, "adds_f32")?,
                    softcap_f32: get_kernel(module, "softcap_f32")?,
                    matvec_f32: get_kernel(module, "matvec_f32")?,
                    matvec_f16: get_kernel(module, "matvec_f16")?,
                    matvec_bf16: get_kernel(module, "matvec_bf16")?,
                    matvec_q4_0: get_kernel(module, "matvec_q4_0")?,
                    matvec_q4_0_vec: get_kernel(module, "matvec_q4_0_vec")?,
                    matvec_q4_0_dp4a: get_kernel(module, "matvec_q4_0_dp4a")?,
                    matvec_q4_0_b4: get_kernel(module, "matvec_q4_0_b4")?,
                    matvec_q8_0: get_kernel(module, "matvec_q8_0")?,
                    matvec_q8_0_vec: get_kernel(module, "matvec_q8_0_vec")?,
                    matvec_q8_0_dp4a: get_kernel(module, "matvec_q8_0_dp4a")?,
                    matvec_q8_0_b4: get_kernel(module, "matvec_q8_0_b4")?,
                    matvec_q4_k: get_kernel(module, "matvec_q4_k")?,
                    matvec_q4_k_vec: get_kernel(module, "matvec_q4_k_vec")?,
                    matvec_q4_k_dp4a: get_kernel(module, "matvec_q4_k_dp4a")?,
                    matvec_q4_k_b4: get_kernel(module, "matvec_q4_k_b4")?,
                    quantize_q8_1: get_kernel(module, "quantize_q8_1")?,
                    matvec_q5_k: get_kernel(module, "matvec_q5_k")?,
                    matvec_q6_k: get_kernel(module, "matvec_q6_k")?,
                    std_prep: get_kernel(module, "std_prep")?,
                    attn_flash: get_kernel(module, "attn_flash")?,
                    attn_flash_hd512: get_kernel(module, "attn_flash_hd512")?,
                    attn_splitk_p1_hd128: get_kernel(module, "attn_splitk_p1_hd128")?,
                    attn_splitk_p2: get_kernel(module, "attn_splitk_p2")?,
                    embed_lookup: get_kernel(module, "embed_lookup")?,
                    argmax_f32: get_kernel(module, "argmax_f32")?,
                    kv_shift_rope: get_kernel(module, "kv_shift_rope")?,
                    set_u32: get_kernel(module, "set_u32")?,
                    gemm_mma_q4_k,
                    gemm_mma_q8_0,
                    gemm_mma_q4_0,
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
            let q8_1_buf = CudaBuffer::alloc(2048 * 40).ok()?;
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
        unsafe {
            let rc = (self.api.cuStreamSynchronize)(self.stream);
            if rc != CUDA_SUCCESS {
                eprintln!("[underkeel-cuda] cuStreamSynchronize error {rc}");
            }
        }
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

    pub fn begin_model(&mut self, weight_bytes: u64, act_bytes: u64) {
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

    pub fn ops_supported(&self, ops: &[Op]) -> bool {
        for op in ops {
            let ok = match op {
                Op::Matvec { w, .. } => fmt_to_u32(w.fmt).is_some(),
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

    fn encode_ops_batch(
        &self,
        g: &Graph,
        kv: &KvState,
        pos0: usize,
        batch: usize,
        only_last_lm_head: bool,
    ) -> Result<(), String> {
        self.encode_ops_batch_ex(g, kv, pos0, batch, only_last_lm_head, 0, None)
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
        let n_ops = g.ops.len();

        for (op_idx, op) in g.ops.iter().enumerate() {
            let is_last_op = op_idx + 1 == n_ops;
            if !matches!(op, Op::Matvec { .. }) {
                last_q8_x = None;
            }
            match *op {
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

                    // Tensor Core FP16-MMA prefill GEMM (BM=32, BN=16, BK=32) for batch >= 8!
                    let mma_func = if self.prefill_fp16_mma && eff_batch >= 8 && cap == 0.0 && inn % 32 == 0 {
                        match w.fmt {
                            Fmt::Q4_K => self.kernels.gemm_mma_q4_k,
                            Fmt::Q8_0 => self.kernels.gemm_mma_q8_0,
                            Fmt::Q4_0 => self.kernels.gemm_mma_q4_0,
                            _ => None,
                        }
                    } else {
                        None
                    };

                    // 4-token register-tiled prefill for Q4_K / Q8_0 / Q4_0 (batch 4..7 or non-MMA)
                    let b4_func = if mma_func.is_none() && eff_batch >= 4 && cap == 0.0 {
                        match w.fmt {
                            Fmt::Q4_K => Some(self.kernels.matvec_q4_k_b4),
                            Fmt::Q8_0 => Some(self.kernels.matvec_q8_0_b4),
                            Fmt::Q4_0 => Some(self.kernels.matvec_q4_0_b4),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let dp4a_func = if eff_batch == 1 && inn >= 2048 && inn <= 65536 && inn % 32 == 0 {
                        match w.fmt {
                            Fmt::Q4_K => Some(self.kernels.matvec_q4_k_dp4a),
                            Fmt::Q8_0 => Some(self.kernels.matvec_q8_0_dp4a),
                            Fmt::Q4_0 => Some(self.kernels.matvec_q4_0_dp4a),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    if let Some(func) = mma_func {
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
                            let mut qparams = [
                                &mut p_x as *mut _ as *mut c_void,
                                &mut p_q8 as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                launch_kernel(
                                    self.kernels.quantize_q8_1,
                                    ((inn / 32) as u32, 1, 1),
                                    (32, 1, 1),
                                    0,
                                    self.stream,
                                    &mut qparams,
                                )?;
                            }
                            last_q8_x = Some((p_x, inn));
                        }
                        if p_y == p_x {
                            last_q8_x = None;
                        }
                        let mut params = [
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_q8 as *mut _ as *mut c_void,
                            &mut p_y as *mut _ as *mut c_void,
                            &mut p_inn as *mut _ as *mut c_void,
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_cap as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_kernel(func, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)?;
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
                Op::Attn { q, layer, out, heads, hd, kvh, win, scale, .. } => {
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

                    // Split-K FlashDecoding for n=1 decode when seq_len >= 64 and hd <= 128!
                    let eff_seq = if win > 0 { (pos0 + 1).min(win) } else { pos0 + 1 };
                    let want_splits = if let Some(fs) = fixed_nsplits {
                        if batch == 1 && hd <= 128 && heads <= 128 && fs > 0 { fs } else { 0 }
                    } else if batch == 1 && hd <= 128 && heads <= 128 && eff_seq >= 64 {
                        ((eff_seq + 63) / 64).min(16) as u32
                    } else {
                        0
                    };
                    if want_splits > 0 {
                        let nsplits = want_splits;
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
                            launch_kernel(
                                self.kernels.attn_splitk_p1_hd128,
                                (heads as u32, nsplits, 1),
                                (128, 1, 1),
                                0,
                                self.stream,
                                &mut params1,
                            )?;
                        }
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
                    let gx = ((n + 255) / 256) as u32;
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
                (256, 1, 1),
                0,
                self.stream,
                &mut params,
            )
        }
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
    fn launch_captured_decode(
        &mut self,
        g: &Graph,
        kv: &KvState,
        pos: usize,
        with_argmax: bool,
    ) -> Result<(), String> {
        static NO_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_GRAPH.get_or_init(|| std::env::var_os("UNDERKEEL_NO_GRAPH").is_some()) {
            self.launch_embed(self.tok_buf.ptr, g.x, 1)?;
            self.encode_ops_batch(g, kv, pos, 1, false)?;
            if with_argmax {
                self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1)?;
            }
            return Ok(());
        }
        let kv_ptr = kv.buf.as_ref().ok_or("no kv")?.ptr;
        let kv_fmt_u32 = kv_fmt_to_u32(kv.kv_fmt);
        let bucket: u32 = if pos < 64 { 0 } else if pos < 512 { 8 } else { 16 };
        let key = (kv_ptr, kv_fmt_u32, bucket);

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
            // Capture the entire forward pass on self.stream
            let rc_beg = unsafe { (self.api.cuStreamBeginCapture_v2)(self.stream, 0) };
            if rc_beg == CUDA_SUCCESS {
                let cap_res = (|| -> Result<(), String> {
                    self.launch_embed(self.tok_buf.ptr, g.x, 1)?;
                    self.encode_ops_batch_ex(g, kv, pos, 1, false, self.pos_buf.ptr, Some(bucket))?;
                    if with_argmax {
                        self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1)?;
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
            let mut p_dst = self.pos_buf.ptr;
            let mut p_val = pos as u32;
            let mut params = [
                &mut p_dst as *mut _ as *mut c_void,
                &mut p_val as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(self.kernels.set_u32, (1, 1, 1), (1, 1, 1), 0, self.stream, &mut params)?;
                let rc = (self.api.cuGraphLaunch)(exec, self.stream);
                if rc != CUDA_SUCCESS {
                    return Err(format!("cuGraphLaunch failed: rc={rc}"));
                }
            }
            Ok(())
        } else {
            self.launch_embed(self.tok_buf.ptr, g.x, 1)?;
            self.encode_ops_batch(g, kv, pos, 1, false)?;
            if with_argmax {
                self.launch_argmax(g.logits, self.tok_buf.ptr + 4, g.vocab, 1)?;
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
        self.launch_captured_decode(g, kv, pos, true).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += 1;
        let mut pred = 0u32;
        unsafe {
            let _ = (self.api.cuMemcpyDtoH_v2)(
                &mut pred as *mut u32 as *mut c_void,
                self.tok_buf.ptr + 4,
                4,
            );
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
        self.launch_captured_decode(g, kv, pos, false).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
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
        if count == 0 || pos0 + count > kv.cap {
            return None;
        }
        self.bind_ctx();
        let t0 = Instant::now();
        // tok_buf layout: [0]=cur_in, [1]=cur_out, [2..2+count+1]=recorded sequence
        unsafe {
            let _ = (self.api.cuMemcpyHtoDAsync_v2)(
                self.tok_buf.ptr,
                &first_tok as *const u32 as *const c_void,
                4,
                self.stream,
            );
            let _ = (self.api.cuMemcpyHtoDAsync_v2)(
                self.tok_buf.ptr + 8,
                &first_tok as *const u32 as *const c_void,
                4,
                self.stream,
            );
        }
        for step in 0..count {
            self.launch_captured_decode(g, kv, pos0 + step, true).ok()?;
            let rec_dst = self.tok_buf.ptr + ((3 + step) * 4) as u64;
            unsafe {
                let _ = (self.api.cuMemcpyDtoDAsync_v2)(rec_dst, self.tok_buf.ptr + 4, 4, self.stream);
                let _ = (self.api.cuMemcpyDtoDAsync_v2)(self.tok_buf.ptr, self.tok_buf.ptr + 4, 4, self.stream);
            }
        }
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += count as u64;

        let mut all = vec![0u32; count + 1];
        unsafe {
            let _ = (self.api.cuMemcpyDtoH_v2)(
                all.as_mut_ptr() as *mut c_void,
                self.tok_buf.ptr + 8,
                (count + 1) * 4,
            );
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
            let _ = (self.api.cuMemcpyHtoDAsync_v2)(
                self.tok_buf.ptr,
                tokens.as_ptr() as *const c_void,
                k * 4,
                self.stream,
            );
        }
        self.launch_embed(self.tok_buf.ptr, g.x, k).ok()?;
        self.encode_ops_batch(g, kv, start_pos, k, !all_logits).ok()?;
        let out_n = if all_logits { k } else { 1 };
        let out_ptr = self.tok_buf.ptr + (k * 4) as u64;
        self.launch_argmax(g.logits, out_ptr, g.vocab, out_n).ok()?;
        self.stat_enc += t0.elapsed().as_secs_f64();
        self.sync_stream();
        self.stat_wall += t0.elapsed().as_secs_f64();
        self.stat_n += k as u64;

        let mut preds = vec![0u32; out_n];
        unsafe {
            let _ = (self.api.cuMemcpyDtoH_v2)(
                preds.as_mut_ptr() as *mut c_void,
                out_ptr,
                out_n * 4,
            );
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

#[cfg(test)]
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
