//! Keel CUDA PTX Kernel Library — zero-dependency PTX 7.0 (`sm_70+`) kernels
//! JIT-compiled directly by the NVIDIA driver (`nvcuda.dll` / `libcuda.so.1`).
//!
//! Covers all 8 GGUF weight formats (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`,
//! `F16`, `BF16`, `F32`), fused RMSNorm/Residual/Prep ops, single-pass
//! FlashDecoding GQA attention (`F32`, `F16`, `Q8_0` KV), GPU embedding lookup,
//! 2-stage GPU argmax, and GPU Delta-RoPE KV shifting.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

/// Full PTX module containing all Underkeel CUDA kernels.
pub fn build_core_ptx() -> String {
    let mut s = String::with_capacity(64 * 1024);
    s.push_str(
        r#".version 7.0
.target sm_70
.address_size 64

"#,
    );
    s.push_str(PTX_ELEMENTWISE);
    s.push_str(PTX_MATVEC_DENSE);
    s.push_str(PTX_MATVEC_Q4_0_Q8_0);
    s.push_str(PTX_MATVEC_Q4_K);
    s.push_str(PTX_MATVEC_Q5_K);
    s.push_str(PTX_MATVEC_Q6_K);
    s.push_str(PTX_STD_PREP);
    s.push_str(PTX_ATTN_FLASH);
    s.push_str(PTX_MATVEC_MXFP4);
    s.push_str(PTX_SILU_MUL_OAI);
    s.push_str(PTX_ATTN_FLASH_SINKS);
    s.push_str(PTX_MXFP4_GROUPED);
    s.push_str(PTX_MXFP4_GROUPED_LUT);
    s.push_str(PTX_MOE_ROUTE);
    s.push_str(PTX_C2_PREFILL);
    s.push_str(PTX_EMBED_ARGMAX);
    s.push_str(PTX_KV_OPS);
    s.push_str(crate::cuda_ptx_opt::PTX_OPT_KERNELS);
    s.push_str(crate::cuda_ptx_fa::PTX_ATTN_PREFILL_TILED);
    s.push_str(crate::cuda_ptx_opt::PTX_DP4A_KERNELS);
    s
}

const PTX_ELEMENTWISE: &str = r#"
// =========================================================================
// RMSNorm: y[row, i] = x[row, i] * rsqrt(mean(x^2) + eps) * (w ? w[i] : 1)
// Grid: (rows, 1, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm[8];
    .reg .u64 %rd<10>;
    .reg .u32 %r<10>;
    .reg .f32 %f<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_y];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r1, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd0, %rd0, %rd3;
    add.u64 %rd1, %rd1, %rd3;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r2;
L_rms_sum:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rms_sum_done;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r3, %r3, 256;
    bra L_rms_sum;
L_rms_sum_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;

    and.b32 %r4, %r2, 31;
    shr.u32 %r5, %r2, 5;
    setp.eq.u32 %p1, %r4, 0;
    @%p1 mul.wide.u32 %rd4, %r5, 4;
    @%p1 mov.u64 %rd6, sm;
    @%p1 add.u64 %rd6, %rd6, %rd4;
    @%p1 st.shared.f32 [%rd6], %f1;
    bar.sync 0;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra L_rms_wait;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r6, 0;
    mov.u64 %rd6, sm;
L_rms_red:
    ld.shared.f32 %f4, [%rd6];
    add.f32 %f3, %f3, %f4;
    add.u64 %rd6, %rd6, 4;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 8;
    @%p3 bra L_rms_red;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f3, %f3, %f5;
    add.f32 %f3, %f3, %f0;
    sqrt.rn.f32 %f3, %f3;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f3, %f6, %f3;
    st.shared.f32 [sm], %f3;
L_rms_wait:
    bar.sync 0;
    ld.shared.f32 %f3, [sm];

    setp.ne.u64 %p4, %rd2, 0;
    mov.u32 %r3, %r2;
L_rms_wr:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rms_exit;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f2, [%rd5];
    mul.f32 %f2, %f2, %f3;
    @%p4 add.u64 %rd7, %rd2, %rd4;
    @%p4 ld.global.f32 %f4, [%rd7];
    @%p4 mul.f32 %f2, %f2, %f4;
    add.u64 %rd8, %rd1, %rd4;
    st.global.f32 [%rd8], %f2;
    add.u32 %r3, %r3, 256;
    bra L_rms_wr;
L_rms_exit:
    ret;
}

// =========================================================================
// ResNorm: bx[t, i] += bf[t, i]; bh[t, i] = rms_norm(bx[t], wnext, eps)[i]
// Grid: (batch, 1, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry res_norm_f32(
    .param .u64 p_bf,
    .param .u64 p_bx,
    .param .u64 p_bh,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm[8];
    .reg .u64 %rd<12>;
    .reg .u32 %r<10>;
    .reg .f32 %f<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_bf];
    ld.param.u64 %rd1, [p_bx];
    ld.param.u64 %rd2, [p_bh];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd4, %r1, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd0, %rd0, %rd4;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd2, %rd2, %rd4;

    mov.f32 %f1, 0f00000000;
    and.b32 %r7, %r0, 3;
    setp.eq.u32 %p4, %r7, 0;
    @!%p4 bra L_rn_add_sc_init;
    shl.b32 %r3, %r2, 2;
L_rn_add_v4:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rn_add_done;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd6];
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd7];
    add.f32 %f6, %f6, %f2; add.f32 %f7, %f7, %f3; add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5;
    st.global.v4.f32 [%rd7], {%f6, %f7, %f8, %f9};
    fma.rn.f32 %f1, %f6, %f6, %f1; fma.rn.f32 %f1, %f7, %f7, %f1;
    fma.rn.f32 %f1, %f8, %f8, %f1; fma.rn.f32 %f1, %f9, %f9, %f1;
    add.u32 %r3, %r3, 1024;
    bra L_rn_add_v4;
L_rn_add_sc_init:
    mov.u32 %r3, %r2;
L_rn_add:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rn_add_done;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    ld.global.f32 %f3, [%rd7];
    add.f32 %f3, %f3, %f2;
    st.global.f32 [%rd7], %f3;
    fma.rn.f32 %f1, %f3, %f3, %f1;
    add.u32 %r3, %r3, 256;
    bra L_rn_add;
L_rn_add_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;

    and.b32 %r4, %r2, 31;
    shr.u32 %r5, %r2, 5;
    setp.eq.u32 %p1, %r4, 0;
    @%p1 mul.wide.u32 %rd5, %r5, 4;
    @%p1 mov.u64 %rd8, sm;
    @%p1 add.u64 %rd8, %rd8, %rd5;
    @%p1 st.shared.f32 [%rd8], %f1;
    bar.sync 0;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra L_rn_wait;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r6, 0;
    mov.u64 %rd8, sm;
L_rn_red:
    ld.shared.f32 %f5, [%rd8];
    add.f32 %f4, %f4, %f5;
    add.u64 %rd8, %rd8, 4;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 8;
    @%p3 bra L_rn_red;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    mov.f32 %f7, 0f3F800000;
    div.rn.f32 %f4, %f7, %f4;
    st.shared.f32 [sm], %f4;
L_rn_wait:
    bar.sync 0;
    ld.shared.f32 %f4, [sm];

    @!%p4 bra L_rn_wr_sc_init;
    shl.b32 %r3, %r2, 2;
L_rn_wr_v4:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rn_exit;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd7, %rd1, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd2, %rd5;
    ld.global.v4.f32 {%f2, %f3, %f5, %f6}, [%rd7];
    ld.global.v4.f32 {%f7, %f8, %f9, %f1}, [%rd8];
    mul.f32 %f2, %f2, %f4; mul.f32 %f2, %f2, %f7;
    mul.f32 %f3, %f3, %f4; mul.f32 %f3, %f3, %f8;
    mul.f32 %f5, %f5, %f4; mul.f32 %f5, %f5, %f9;
    mul.f32 %f6, %f6, %f4; mul.f32 %f6, %f6, %f1;
    st.global.v4.f32 [%rd9], {%f2, %f3, %f5, %f6};
    add.u32 %r3, %r3, 1024;
    bra L_rn_wr_v4;
L_rn_wr_sc_init:
    mov.u32 %r3, %r2;
L_rn_wr:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rn_exit;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd7, %rd1, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd2, %rd5;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f2, %f2, %f4;
    mul.f32 %f2, %f2, %f3;
    st.global.f32 [%rd9], %f2;
    add.u32 %r3, %r3, 256;
    bra L_rn_wr;
L_rn_exit:
    ret;
}

// =========================================================================
// Fused ResNorm -> FP16 (prefill batch >= 32, n % 4 == 0):
//   bx[t] += bf[t]; x16[t] = f16(rms_norm(bx[t], w, eps))
// Eliminates FP32 bh write + FP32 bh read + cast_f32_to_f16 launch!
// Grid: (batch, 1, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry res_norm_to_f16(
    .param .u64 p_bf,
    .param .u64 p_bx,
    .param .u64 p_x16,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm[8];
    .reg .u64 %rd<12>;
    .reg .u32 %r<10>;
    .reg .f32 %f<10>;
    .reg .b16 %h<4>;
    .reg .b32 %b<2>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_bf];
    ld.param.u64 %rd1, [p_bx];
    ld.param.u64 %rd2, [p_x16];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd4, %r1, %r0;
    shl.b64 %rd10, %rd4, 1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd0, %rd0, %rd4;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd2, %rd2, %rd10;

    mov.f32 %f1, 0f00000000;
    shl.b32 %r3, %r2, 2;
L_rnh_add_v4:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rnh_add_done;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd6];
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd7];
    add.f32 %f6, %f6, %f2; add.f32 %f7, %f7, %f3; add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5;
    st.global.v4.f32 [%rd7], {%f6, %f7, %f8, %f9};
    fma.rn.f32 %f1, %f6, %f6, %f1; fma.rn.f32 %f1, %f7, %f7, %f1;
    fma.rn.f32 %f1, %f8, %f8, %f1; fma.rn.f32 %f1, %f9, %f9, %f1;
    add.u32 %r3, %r3, 1024;
    bra L_rnh_add_v4;
L_rnh_add_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;

    and.b32 %r4, %r2, 31;
    shr.u32 %r5, %r2, 5;
    setp.eq.u32 %p1, %r4, 0;
    @%p1 mul.wide.u32 %rd5, %r5, 4;
    @%p1 mov.u64 %rd8, sm;
    @%p1 add.u64 %rd8, %rd8, %rd5;
    @%p1 st.shared.f32 [%rd8], %f1;
    bar.sync 0;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra L_rnh_wait;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r6, 0;
    mov.u64 %rd8, sm;
L_rnh_red:
    ld.shared.f32 %f5, [%rd8];
    add.f32 %f4, %f4, %f5;
    add.u64 %rd8, %rd8, 4;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 8;
    @%p3 bra L_rnh_red;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    mov.f32 %f7, 0f3F800000;
    div.rn.f32 %f4, %f7, %f4;
    st.shared.f32 [sm], %f4;
L_rnh_wait:
    bar.sync 0;
    ld.shared.f32 %f4, [sm];

    shl.b32 %r3, %r2, 2;
L_rnh_wr_v4:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_rnh_exit;
    mul.wide.u32 %rd5, %r3, 4;
    mul.wide.u32 %rd11, %r3, 2;
    add.u64 %rd7, %rd1, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd2, %rd11;
    ld.global.v4.f32 {%f2, %f3, %f5, %f6}, [%rd7];
    ld.global.nc.v4.f32 {%f7, %f8, %f9, %f1}, [%rd8];
    mul.f32 %f2, %f2, %f4; mul.f32 %f2, %f2, %f7; cvt.rn.f16.f32 %h0, %f2;
    mul.f32 %f3, %f3, %f4; mul.f32 %f3, %f3, %f8; cvt.rn.f16.f32 %h1, %f3;
    mul.f32 %f5, %f5, %f4; mul.f32 %f5, %f5, %f9; cvt.rn.f16.f32 %h2, %f5;
    mul.f32 %f6, %f6, %f4; mul.f32 %f6, %f6, %f1; cvt.rn.f16.f32 %h3, %f6;
    mov.b32 %b0, {%h0, %h1};
    mov.b32 %b1, {%h2, %h3};
    st.global.v2.b32 [%rd9], {%b0, %b1};
    add.u32 %r3, %r3, 1024;
    bra L_rnh_wr_v4;
L_rnh_exit:
    ret;
}

// =========================================================================
// TailNorm / Chain:
//   bf[t] = rms_norm(bf[t], w1, eps)
//   bx[t] += scale * bf[t]
//   if (bh != 0) bh[t] = rms_norm(bx[t], w2, eps)
// Grid: (batch, 1, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry post_res_norm_f32(
    .param .u64 p_bf,
    .param .u64 p_bx,
    .param .u64 p_bh,
    .param .u64 p_w1,
    .param .u64 p_w2,
    .param .u32 p_n,
    .param .f32 p_eps,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 sm[8];
    .reg .u64 %rd<14>;
    .reg .u32 %r<10>;
    .reg .f32 %f<12>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_bf];
    ld.param.u64 %rd1, [p_bx];
    ld.param.u64 %rd2, [p_bh];
    ld.param.u64 %rd3, [p_w1];
    ld.param.u64 %rd4, [p_w2];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_eps];
    ld.param.f32 %f8, [p_scale];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, %r0;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd0, %rd0, %rd5;
    add.u64 %rd1, %rd1, %rd5;
    setp.ne.u64 %p5, %rd2, 0;
    @%p5 add.u64 %rd2, %rd2, %rd5;

    // Pass 1: RMS of bf
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r2;
L_prn_s1:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_prn_s1_done;
    mul.wide.u32 %rd6, %r3, 4;
    add.u64 %rd7, %rd0, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r3, %r3, 256;
    bra L_prn_s1;
L_prn_s1_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    and.b32 %r4, %r2, 31;
    shr.u32 %r5, %r2, 5;
    setp.eq.u32 %p1, %r4, 0;
    @%p1 mul.wide.u32 %rd6, %r5, 4;
    @%p1 mov.u64 %rd8, sm;
    @%p1 add.u64 %rd8, %rd8, %rd6;
    @%p1 st.shared.f32 [%rd8], %f1;
    bar.sync 0;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra L_prn_w1;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r6, 0;
    mov.u64 %rd8, sm;
L_prn_r1:
    ld.shared.f32 %f4, [%rd8];
    add.f32 %f3, %f3, %f4;
    add.u64 %rd8, %rd8, 4;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 8;
    @%p3 bra L_prn_r1;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f3, %f3, %f5;
    add.f32 %f3, %f3, %f0;
    sqrt.rn.f32 %f3, %f3;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f3, %f6, %f3;
    st.shared.f32 [sm], %f3;
L_prn_w1:
    bar.sync 0;
    ld.shared.f32 %f3, [sm];

    // Pass 2: bx += scale * (bf * inv1 * w1), accumulate RMS of bx
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r2;
L_prn_s2:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_prn_s2_done;
    mul.wide.u32 %rd6, %r3, 4;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd3, %rd6;
    add.u64 %rd9, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f4, [%rd8];
    ld.global.f32 %f5, [%rd9];
    mul.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, %f4;
    st.global.f32 [%rd7], %f2;
    add.f32 %f5, %f5, %f2;
    mul.f32 %f5, %f5, %f8;
    st.global.f32 [%rd9], %f5;
    fma.rn.f32 %f1, %f5, %f5, %f1;
    add.u32 %r3, %r3, 256;
    bra L_prn_s2;
L_prn_s2_done:
    @!%p5 bra L_prn_exit;

    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    @%p1 mul.wide.u32 %rd6, %r5, 4;
    @%p1 mov.u64 %rd8, sm;
    @%p1 add.u64 %rd8, %rd8, %rd6;
    @%p1 st.shared.f32 [%rd8], %f1;
    bar.sync 0;
    @!%p2 bra L_prn_w2;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r6, 0;
    mov.u64 %rd8, sm;
L_prn_r2:
    ld.shared.f32 %f4, [%rd8];
    add.f32 %f3, %f3, %f4;
    add.u64 %rd8, %rd8, 4;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 8;
    @%p3 bra L_prn_r2;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f3, %f3, %f5;
    add.f32 %f3, %f3, %f0;
    sqrt.rn.f32 %f3, %f3;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f3, %f6, %f3;
    st.shared.f32 [sm], %f3;
L_prn_w2:
    bar.sync 0;
    ld.shared.f32 %f3, [sm];

    mov.u32 %r3, %r2;
L_prn_wr:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_prn_exit;
    mul.wide.u32 %rd6, %r3, 4;
    add.u64 %rd9, %rd1, %rd6;
    add.u64 %rd10, %rd4, %rd6;
    add.u64 %rd11, %rd2, %rd6;
    ld.global.f32 %f2, [%rd9];
    ld.global.f32 %f4, [%rd10];
    mul.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, %f4;
    st.global.f32 [%rd11], %f2;
    add.u32 %r3, %r3, 256;
    bra L_prn_wr;
L_prn_exit:
    ret;
}

// =========================================================================
// AddBias: v[t, i] += b[i]
// Grid: (ceil(n/256), batch, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry add_bias_f32(
    .param .u64 p_v,
    .param .u64 p_b,
    .param .u32 p_n,
    .param .u32 p_stride
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<6>;
    .reg .f32 %f<4>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_v];
    ld.param.u64 %rd1, [p_b];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_stride];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_ab_exit;

    mov.u32 %r4, %ctaid.y;
    mul.wide.u32 %rd2, %r4, %r1;
    cvt.u64.u32 %rd3, %r2;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd2;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.f32 %f0, %f0, %f1;
    st.global.f32 [%rd4], %f0;
L_ab_exit:
    ret;
}

// =========================================================================
// SiluMul: o[t, i] = silu(g[t, i]) * u[t, i]
// Grid: (ceil(n/256), batch, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry silu_mul_f32(
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u64 p_o,
    .param .u32 p_n,
    .param .u32 p_gstride,
    .param .u32 p_ustride
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<8>;
    .reg .f32 %f<16>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [p_g];
    ld.param.u64 %rd1, [p_u];
    ld.param.u64 %rd2, [p_o];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_gstride];
    ld.param.u32 %r5, [p_ustride];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    shl.b32 %r2, %r2, 2;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_sm_exit;

    mov.u32 %r4, %ctaid.y;
    cvt.u64.u32 %rd3, %r2;

    mul.wide.u32 %rd4, %r4, %r1; add.u64 %rd4, %rd4, %rd3; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r4, %r5; add.u64 %rd5, %rd5, %rd3; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd6, %r4, %r0; add.u64 %rd6, %rd6, %rd3; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;

    add.u32 %r6, %r2, 3;
    setp.lt.u32 %p1, %r6, %r0;
    @!%p1 bra L_sm_tail;

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd5];
    neg.f32 %f8, %f0; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 0f3F800000; rcp.approx.f32 %f8, %f8; mul.f32 %f0, %f0, %f8; mul.f32 %f0, %f0, %f4;
    neg.f32 %f9, %f1; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9; add.f32 %f9, %f9, 0f3F800000; rcp.approx.f32 %f9, %f9; mul.f32 %f1, %f1, %f9; mul.f32 %f1, %f1, %f5;
    neg.f32 %f10, %f2; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.f32 %f10, %f10, 0f3F800000; rcp.approx.f32 %f10, %f10; mul.f32 %f2, %f2, %f10; mul.f32 %f2, %f2, %f6;
    neg.f32 %f11, %f3; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11; add.f32 %f11, %f11, 0f3F800000; rcp.approx.f32 %f11, %f11; mul.f32 %f3, %f3, %f11; mul.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};
    ret;
L_sm_tail:
    mov.u32 %r7, 0;
L_sm_tl:
    add.u32 %r6, %r2, %r7;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_sm_exit;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    neg.f32 %f8, %f0; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 0f3F800000; rcp.approx.f32 %f8, %f8; mul.f32 %f0, %f0, %f8; mul.f32 %f0, %f0, %f1;
    st.global.f32 [%rd6], %f0;
    add.u64 %rd4, %rd4, 4; add.u64 %rd5, %rd5, 4; add.u64 %rd6, %rd6, 4;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p0, %r7, 4;
    @%p0 bra L_sm_tl;
L_sm_exit:
    ret;
}

// =========================================================================
// Fused SiluMul -> FP16 (prefill batch >= 32, n % 4 == 0):
//   x16[t, i] = f16(silu(g[t, i]) * u[t, i])
// Eliminates FP32 o write + FP32 o read + cast_f32_to_f16 launch!
// Grid: (ceil(n/1024), batch, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry silu_mul_to_f16(
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u64 p_x16,
    .param .u32 p_n,
    .param .u32 p_gstride,
    .param .u32 p_ustride
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<8>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    .reg .b32 %b<2>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [p_g];
    ld.param.u64 %rd1, [p_u];
    ld.param.u64 %rd2, [p_x16];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_gstride];
    ld.param.u32 %r5, [p_ustride];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    shl.b32 %r2, %r2, 2;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_smh_exit;

    mov.u32 %r4, %ctaid.y;
    cvt.u64.u32 %rd3, %r2;

    mul.wide.u32 %rd4, %r4, %r1; add.u64 %rd4, %rd4, %rd3; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r4, %r5; add.u64 %rd5, %rd5, %rd3; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd6, %r4, %r0; add.u64 %rd6, %rd6, %rd3; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd5];
    neg.f32 %f8, %f0; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 0f3F800000; rcp.approx.f32 %f8, %f8; mul.f32 %f0, %f0, %f8; mul.f32 %f0, %f0, %f4; cvt.rn.f16.f32 %h0, %f0;
    neg.f32 %f9, %f1; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9; add.f32 %f9, %f9, 0f3F800000; rcp.approx.f32 %f9, %f9; mul.f32 %f1, %f1, %f9; mul.f32 %f1, %f1, %f5; cvt.rn.f16.f32 %h1, %f1;
    neg.f32 %f10, %f2; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.f32 %f10, %f10, 0f3F800000; rcp.approx.f32 %f10, %f10; mul.f32 %f2, %f2, %f10; mul.f32 %f2, %f2, %f6; cvt.rn.f16.f32 %h2, %f2;
    neg.f32 %f11, %f3; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11; add.f32 %f11, %f11, 0f3F800000; rcp.approx.f32 %f11, %f11; mul.f32 %f3, %f3, %f11; mul.f32 %f3, %f3, %f7; cvt.rn.f16.f32 %h3, %f3;
    mov.b32 %b0, {%h0, %h1};
    mov.b32 %b1, {%h2, %h3};
    st.global.v2.b32 [%rd6], {%b0, %b1};
L_smh_exit:
    ret;
}

// =========================================================================
// GeGLU (Act): o[t, i] = gelu_tanh(g[t, i]) * u[t, i]
// Grid: (ceil(n/256), batch, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry geglu_f32(
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u64 p_o,
    .param .u32 p_n,
    .param .u32 p_gstride,
    .param .u32 p_ustride
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<8>;
    .reg .f32 %f<12>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_g];
    ld.param.u64 %rd1, [p_u];
    ld.param.u64 %rd2, [p_o];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_gstride];
    ld.param.u32 %r5, [p_ustride];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_gg_exit;

    mov.u32 %r4, %ctaid.y;
    cvt.u64.u32 %rd3, %r2;

    mul.wide.u32 %rd4, %r4, %r1;
    add.u64 %rd4, %rd4, %rd3;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mul.wide.u32 %rd5, %r4, %r5;
    add.u64 %rd5, %rd5, %rd3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;

    mul.wide.u32 %rd6, %r4, %r0;
    add.u64 %rd6, %rd6, %rd3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;

    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    // z = 0.7978845608 * (g + 0.044715 * g^3)
    mul.f32 %f2, %f0, %f0;
    mul.f32 %f2, %f2, %f0;
    fma.rn.f32 %f3, %f2, 0f3D372713, %f0; // 0.044715
    mul.f32 %f3, %f3, 0f3F4C422A;         // sqrt(2/pi) = 0.79788456
    // clamp z to [-10, 10]
    min.f32 %f3, %f3, 0f41200000;
    max.f32 %f3, %f3, 0fC1200000;
    // tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z)) = 1 - 2/(exp(2z)+1)
    mul.f32 %f4, %f3, 0fC0000000; // -2z
    mul.f32 %f4, %f4, 0f3FB8AA3B; // * log2(e)
    ex2.approx.f32 %f5, %f4;      // exp(-2z)
    sub.f32 %f6, 0f3F800000, %f5;
    add.f32 %f7, 0f3F800000, %f5;
    div.rn.f32 %f8, %f6, %f7;     // tanh(z)
    add.f32 %f8, %f8, 0f3F800000;
    mul.f32 %f8, %f8, 0f3F000000; // 0.5 * (1 + tanh(z))
    mul.f32 %f8, %f8, %f0;
    mul.f32 %f8, %f8, %f1;
    st.global.f32 [%rd6], %f8;
L_gg_exit:
    ret;
}

// =========================================================================
// Simple elementwise ops: add_f32, adds_f32, softcap_f32, zero_f32
// =========================================================================
.visible .entry adds_f32(
    .param .u64 p_x,
    .param .u64 p_f,
    .param .u32 p_n,
    .param .f32 p_s
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_f];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_s];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r1, %r1, 256, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_adds_exit;

    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f0, %f1;
    st.global.f32 [%rd3], %f1;
L_adds_exit:
    ret;
}

.visible .entry softcap_f32(
    .param .u64 p_v,
    .param .u32 p_n,
    .param .f32 p_cap
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<8>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_v];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_cap];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r1, %r1, 256, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_sc_exit;

    mul.wide.u32 %rd1, %r1, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f1, [%rd2];
    div.rn.f32 %f2, %f1, %f0;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f5, %f5, %f0;
    st.global.f32 [%rd2], %f5;
L_sc_exit:
    ret;
}
"#;

const PTX_MATVEC_DENSE: &str = r#"
// =========================================================================
// Dense Matvec (F32, F16, BF16): 4 warps/CTA = 4 output rows/CTA, grid.y = batch
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<10>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;      // warp 0..3
    and.b32 %r4, %r2, 31;     // lane 0..31
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3; // row
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_mvf32_exit;

    mov.u32 %r6, %ctaid.y;    // token t
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3; // x + t*inn

    mul.wide.u32 %rd4, %r5, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd0, %rd0, %rd4; // w + row*inn

    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, %r4;
L_mvf32_loop:
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra L_mvf32_red;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 32;
    bra L_mvf32_loop;
L_mvf32_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_mvf32_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_mvf32_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f9;
L_mvf32_st:
    mul.wide.u32 %rd8, %r6, %r1;
    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_mvf32_exit:
    ret;
}

.visible .entry matvec_f16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<10>;
    .reg .b16 %h<2>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_mvf16_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    mul.wide.u32 %rd4, %r5, %r0;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd0, %rd0, %rd4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, %r4;
L_mvf16_loop:
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra L_mvf16_red;
    mul.wide.u32 %rd5, %r7, 2;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 32;
    bra L_mvf16_loop;
L_mvf16_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_mvf16_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_mvf16_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f9;
L_mvf16_st:
    mul.wide.u32 %rd8, %r6, %r1;
    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_mvf16_exit:
    ret;
}

.visible .entry matvec_bf16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<12>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_mvbf16_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    mul.wide.u32 %rd4, %r5, %r0;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd0, %rd0, %rd4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, %r4;
L_mvbf16_loop:
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra L_mvbf16_red;
    mul.wide.u32 %rd5, %r7, 2;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.u16 %r8, [%rd6];
    shl.b32 %r8, %r8, 16;
    mov.b32 %f1, %r8;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 32;
    bra L_mvbf16_loop;
L_mvbf16_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_mvbf16_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_mvbf16_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f9;
L_mvbf16_st:
    mul.wide.u32 %rd8, %r6, %r1;
    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_mvbf16_exit:
    ret;
}
"#;

const PTX_MATVEC_Q4_0_Q8_0: &str = r#"
// =========================================================================
// Q4_0 Matvec: 18 bytes per 32 elements (f16 d, 16 nibble bytes)
// 1 warp = 1 output row; 2 blocks per warp step (lanes 0..15 -> blk b, lanes 16..31 -> blk b+1)
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<16>;
    .reg .s32 %rs<4>;
    .reg .b16 %h0;
    .reg .f32 %f<12>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;       // warp 0..3
    and.b32 %r4, %r2, 31;      // lane 0..31
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3; // row
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q40_exit;

    mov.u32 %r6, %ctaid.y;     // token t
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;  // x + t*inn

    shr.u32 %r7, %r0, 5;       // nb = inn / 32
    mul.lo.u32 %r8, %r7, 18;   // row_bytes = nb * 18
    mul.wide.u32 %rd4, %r5, %r8;
    add.u64 %rd0, %rd0, %rd4;  // w_row

    shr.u32 %r9, %r4, 4;       // sub = 0 (lanes 0..15) or 1 (lanes 16..31)
    and.b32 %r10, %r4, 15;     // j = 0..15
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, %r9;         // blk = sub
L_q40_loop:
    setp.ge.u32 %p1, %r11, %r7;
    @%p1 bra L_q40_red;
    mul.wide.u32 %rd5, %r11, 18;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;      // d
    add.u64 %rd7, %rd6, 2;
    cvt.u64.u32 %rd8, %r10;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.u8 %r12, [%rd7]; // byte
    and.b32 %r13, %r12, 15;
    sub.s32 %rs0, %r13, 8;
    cvt.rn.f32.s32 %f2, %rs0;  // lo
    shr.u32 %r14, %r12, 4;
    sub.s32 %rs1, %r14, 8;
    cvt.rn.f32.s32 %f3, %rs1;  // hi

    shl.b32 %r15, %r11, 5;     // blk * 32
    add.u32 %r15, %r15, %r10;  // blk * 32 + j
    mul.wide.u32 %rd9, %r15, 4;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.f32 %f4, [%rd10];
    ld.global.f32 %f5, [%rd10 + 64]; // +16 floats
    mul.f32 %f6, %f2, %f4;
    fma.rn.f32 %f6, %f3, %f5, %f6;
    fma.rn.f32 %f0, %f6, %f1, %f0;

    add.u32 %r11, %r11, 2;
    bra L_q40_loop;
L_q40_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q40_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_q40_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f9;
L_q40_st:
    mul.wide.u32 %rd8, %r6, %r1;
    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_q40_exit:
    ret;
}

// =========================================================================
// Q8_0 Matvec: 34 bytes per 32 elements (f16 d, 32 int8 quants)
// 1 warp = 1 output row; 32 lanes read 32 int8 elements of each block coalesced
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q8_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<14>;
    .reg .s32 %rs0;
    .reg .b16 %h0;
    .reg .f32 %f<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q80_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    shr.u32 %r7, %r0, 5;       // nb = inn / 32
    mul.lo.u32 %r8, %r7, 34;   // row_bytes = nb * 34
    mul.wide.u32 %rd4, %r5, %r8;
    add.u64 %rd0, %rd0, %rd4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
L_q80_loop:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_q80_red;
    mul.wide.u32 %rd5, %r9, 34;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    add.u64 %rd7, %rd6, 2;
    cvt.u64.u32 %rd8, %r4;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.s8 %rs0, [%rd7];
    cvt.rn.f32.s32 %f2, %rs0;
    shl.b32 %r10, %r9, 5;
    add.u32 %r10, %r10, %r4;
    mul.wide.u32 %rd9, %r10, 4;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.f32 %f3, [%rd10];
    mul.f32 %f2, %f2, %f3;
    fma.rn.f32 %f0, %f2, %f1, %f0;
    add.u32 %r9, %r9, 1;
    bra L_q80_loop;
L_q80_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q80_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_q80_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f9;
L_q80_st:
    mul.wide.u32 %rd8, %r6, %r1;
    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_q80_exit:
    ret;
}
"#;

const PTX_MATVEC_Q4_K: &str = r#"
// =========================================================================
// Q4_K Matvec: 144 bytes per 256 elements
//   [0..2)   f16 d
//   [2..4)   f16 dmin
//   [4..16)  12 bytes packed 6-bit scales/mins for 8 sub-blocks of 32
//   [16..144) 128 bytes qs: 4 groups of 32 bytes; low nibble = sub-block 2g, high = 2g+1
// 1 warp (32 lanes) = 1 output row; each lane handles 1 element per sub-block (8 elems/sb)
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<14>;
    .reg .u32 %r<32>;
    .reg .b16 %h<2>;
    .reg .f32 %f<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f15, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;       // warp 0..3
    and.b32 %r4, %r2, 31;      // lane 0..31
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q4k_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    shr.u32 %r7, %r0, 8;       // nsb = inn / 256
    mul.lo.u32 %r8, %r7, 144;
    mul.wide.u32 %rd4, %r5, %r8;
    add.u64 %rd0, %rd0, %rd4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;            // sb = 0..nsb
L_q4k_sb:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_q4k_red;

    mul.wide.u32 %rd5, %r9, 144;
    add.u64 %rd6, %rd0, %rd5;  // blk ptr
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f1, %h0;      // d
    cvt.f32.f16 %f2, %h1;      // dmin

    // Load 12 scale bytes as 3 u32s (offset 4, 8, 12 — always 4B aligned since 144 % 4 == 0!)
    ld.global.u32 %r10, [%rd6 + 4];   // sc[0..3]
    ld.global.u32 %r11, [%rd6 + 8];   // sc[4..7]
    ld.global.u32 %r12, [%rd6 + 12];  // sc[8..11]

    shl.b32 %r13, %r9, 8;      // sb * 256
    add.u32 %r13, %r13, %r4;   // sb * 256 + lane
    mul.wide.u32 %rd7, %r13, 4;
    add.u64 %rd7, %rd1, %rd7;  // x_ptr for g=0

    add.u64 %rd8, %rd6, 16;
    cvt.u64.u32 %rd9, %r4;
    add.u64 %rd8, %rd8, %rd9;  // qs + lane

    // Loop g = 0..3 (each g handles sub-block j0 = 2*g and j1 = 2*g + 1)
    mov.u32 %r14, 0;
L_q4k_g:
    // Decode (sc0, m0) for j0 = 2*g and (sc1, m1) for j1 = 2*g + 1
    // g=0: j0=0, j1=1 -> sc0=sc[0]&63, m0=sc[4]&63; sc1=sc[1]&63, m1=sc[5]&63
    // g=1: j0=2, j1=3 -> sc0=sc[2]&63, m0=sc[6]&63; sc1=sc[3]&63, m1=sc[7]&63
    // g=2: j0=4, j1=5 -> sc0=(sc[8]&15)|((sc[0]>>6)<<4), m0=(sc[8]>>4)|((sc[4]>>6)<<4) ...
    // g=3: j0=6, j1=7 -> sc0=(sc[10]&15)|((sc[2]>>6)<<4), m0=(sc[10]>>4)|((sc[6]>>6)<<4) ...
    setp.lt.u32 %p2, %r14, 2;
    @!%p2 bra L_q4k_ghi;
    // g in {0, 1}: shift = g * 16
    shl.b32 %r15, %r14, 4;
    shr.u32 %r16, %r10, %r15;
    and.b32 %r17, %r16, 63;        // sc0
    shr.u32 %r18, %r16, 8;
    and.b32 %r18, %r18, 63;        // sc1
    shr.u32 %r19, %r11, %r15;
    and.b32 %r20, %r19, 63;        // m0
    shr.u32 %r21, %r19, 8;
    and.b32 %r21, %r21, 63;        // m1
    bra L_q4k_gdo;
L_q4k_ghi:
    // g in {2, 3}: k = g - 2 in {0, 1}, shift = k * 16
    sub.u32 %r15, %r14, 2;
    shl.b32 %r15, %r15, 4;
    shr.u32 %r16, %r12, %r15;      // sc[8+2k] | (sc[9+2k]<<8)
    shr.u32 %r22, %r10, %r15;      // sc[2k]   | (sc[2k+1]<<8)
    shr.u32 %r23, %r11, %r15;      // sc[4+2k] | (sc[5+2k]<<8)

    and.b32 %r17, %r16, 15;
    and.b32 %r24, %r22, 192;       // (sc[2k] & 0xC0) >> 2 = (>>6)<<4
    shr.u32 %r24, %r24, 2;
    or.b32  %r17, %r17, %r24;      // sc0

    shr.u32 %r20, %r16, 4;
    and.b32 %r20, %r20, 15;
    and.b32 %r25, %r23, 192;
    shr.u32 %r25, %r25, 2;
    or.b32  %r20, %r20, %r25;      // m0

    shr.u32 %r16, %r16, 8;
    shr.u32 %r22, %r22, 8;
    shr.u32 %r23, %r23, 8;

    and.b32 %r18, %r16, 15;
    and.b32 %r24, %r22, 192;
    shr.u32 %r24, %r24, 2;
    or.b32  %r18, %r18, %r24;      // sc1

    shr.u32 %r21, %r16, 4;
    and.b32 %r21, %r21, 15;
    and.b32 %r25, %r23, 192;
    shr.u32 %r25, %r25, 2;
    or.b32  %r21, %r21, %r25;      // m1

L_q4k_gdo:
    ld.global.u8 %r26, [%rd8];
    and.b32 %r27, %r26, 15;        // q0
    shr.u32 %r28, %r26, 4;         // q1
    cvt.rn.f32.u32 %f3, %r17;      // sc0
    cvt.rn.f32.u32 %f4, %r20;      // m0
    cvt.rn.f32.u32 %f5, %r27;      // q0
    mul.f32 %f3, %f3, %f1;         // d * sc0
    mul.f32 %f4, %f4, %f2;         // dmin * m0
    fma.rn.f32 %f5, %f3, %f5, 0f00000000;
    sub.f32 %f5, %f5, %f4;         // w0 = d*sc0*q0 - dmin*m0

    cvt.rn.f32.u32 %f6, %r18;      // sc1
    cvt.rn.f32.u32 %f7, %r21;      // m1
    cvt.rn.f32.u32 %f8, %r28;      // q1
    mul.f32 %f6, %f6, %f1;         // d * sc1
    mul.f32 %f7, %f7, %f2;         // dmin * m1
    mul.f32 %f8, %f6, %f8;
    sub.f32 %f8, %f8, %f7;         // w1 = d*sc1*q1 - dmin*m1

    ld.global.f32 %f9, [%rd7];
    ld.global.f32 %f10, [%rd7 + 128]; // +32 floats
    fma.rn.f32 %f0, %f5, %f9, %f0;
    fma.rn.f32 %f0, %f8, %f10, %f0;

    add.u64 %rd8, %rd8, 32;
    add.u64 %rd7, %rd7, 256;       // +64 floats
    add.u32 %r14, %r14, 1;
    setp.lt.u32 %p3, %r14, 4;
    @%p3 bra L_q4k_g;

    add.u32 %r9, %r9, 1;
    bra L_q4k_sb;

L_q4k_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra L_q4k_exit;
    setp.gt.f32 %p5, %f15, 0f00000000;
    @!%p5 bra L_q4k_st;
    div.rn.f32 %f2, %f0, %f15;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f15;
L_q4k_st:
    mul.wide.u32 %rd10, %r6, %r1;
    cvt.u64.u32 %rd11, %r5;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
L_q4k_exit:
    ret;
}
"#;

const PTX_MATVEC_Q5_K: &str = r#"
// =========================================================================
// Q5_K Matvec: 176 bytes per 256 elements
//   [0..2)   f16 d
//   [2..4)   f16 dmin
//   [4..16)  12 bytes packed 6-bit scales/mins
//   [16..48) 32 bytes qh (high bit per element: bit 2g for lo, bit 2g+1 for hi)
//   [48..176) 128 bytes qs
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q5_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<14>;
    .reg .u32 %r<34>;
    .reg .b16 %h<2>;
    .reg .f32 %f<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f15, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q5k_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    shr.u32 %r7, %r0, 8;       // nsb = inn / 256
    mul.lo.u32 %r8, %r7, 176;
    mul.wide.u32 %rd4, %r5, %r8;
    add.u64 %rd0, %rd0, %rd4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
L_q5k_sb:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_q5k_red;

    mul.wide.u32 %rd5, %r9, 176;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;

    ld.global.u32 %r10, [%rd6 + 4];
    ld.global.u32 %r11, [%rd6 + 8];
    ld.global.u32 %r12, [%rd6 + 12];

    cvt.u64.u32 %rd9, %r4;
    add.u64 %rd12, %rd6, 16;
    add.u64 %rd12, %rd12, %rd9;
    ld.global.u8 %r29, [%rd12]; // qh[lane]

    shl.b32 %r13, %r9, 8;
    add.u32 %r13, %r13, %r4;
    mul.wide.u32 %rd7, %r13, 4;
    add.u64 %rd7, %rd1, %rd7;

    add.u64 %rd8, %rd6, 48;
    add.u64 %rd8, %rd8, %rd9;   // qs + lane

    mov.u32 %r14, 0;
L_q5k_g:
    setp.lt.u32 %p2, %r14, 2;
    @!%p2 bra L_q5k_ghi;
    shl.b32 %r15, %r14, 4;
    shr.u32 %r16, %r10, %r15;
    and.b32 %r17, %r16, 63;
    shr.u32 %r18, %r16, 8;
    and.b32 %r18, %r18, 63;
    shr.u32 %r19, %r11, %r15;
    and.b32 %r20, %r19, 63;
    shr.u32 %r21, %r19, 8;
    and.b32 %r21, %r21, 63;
    bra L_q5k_gdo;
L_q5k_ghi:
    sub.u32 %r15, %r14, 2;
    shl.b32 %r15, %r15, 4;
    shr.u32 %r16, %r12, %r15;
    shr.u32 %r22, %r10, %r15;
    shr.u32 %r23, %r11, %r15;

    and.b32 %r17, %r16, 15;
    and.b32 %r24, %r22, 192;
    shr.u32 %r24, %r24, 2;
    or.b32  %r17, %r17, %r24;

    shr.u32 %r20, %r16, 4;
    and.b32 %r20, %r20, 15;
    and.b32 %r25, %r23, 192;
    shr.u32 %r25, %r25, 2;
    or.b32  %r20, %r20, %r25;

    shr.u32 %r16, %r16, 8;
    shr.u32 %r22, %r22, 8;
    shr.u32 %r23, %r23, 8;

    and.b32 %r18, %r16, 15;
    and.b32 %r24, %r22, 192;
    shr.u32 %r24, %r24, 2;
    or.b32  %r18, %r18, %r24;

    shr.u32 %r21, %r16, 4;
    and.b32 %r21, %r21, 15;
    and.b32 %r25, %r23, 192;
    shr.u32 %r25, %r25, 2;
    or.b32  %r21, %r21, %r25;

L_q5k_gdo:
    ld.global.u8 %r26, [%rd8];
    and.b32 %r27, %r26, 15;        // lo4
    shr.u32 %r28, %r26, 4;         // hi4
    // add 5th bit from qh[lane]: bit (2*g) for q0, bit (2*g+1) for q1
    shl.b32 %r30, %r14, 1;
    shr.u32 %r31, %r29, %r30;
    and.b32 %r32, %r31, 1;
    shl.b32 %r32, %r32, 4;
    or.b32  %r27, %r27, %r32;      // q0 (0..31)
    shr.u32 %r31, %r31, 1;
    and.b32 %r32, %r31, 1;
    shl.b32 %r32, %r32, 4;
    or.b32  %r28, %r28, %r32;      // q1 (0..31)

    cvt.rn.f32.u32 %f3, %r17;
    cvt.rn.f32.u32 %f4, %r20;
    cvt.rn.f32.u32 %f5, %r27;
    mul.f32 %f3, %f3, %f1;
    mul.f32 %f4, %f4, %f2;
    mul.f32 %f5, %f3, %f5;
    sub.f32 %f5, %f5, %f4;

    cvt.rn.f32.u32 %f6, %r18;
    cvt.rn.f32.u32 %f7, %r21;
    cvt.rn.f32.u32 %f8, %r28;
    mul.f32 %f6, %f6, %f1;
    mul.f32 %f7, %f7, %f2;
    mul.f32 %f8, %f6, %f8;
    sub.f32 %f8, %f8, %f7;

    ld.global.f32 %f9, [%rd7];
    ld.global.f32 %f10, [%rd7 + 128];
    fma.rn.f32 %f0, %f5, %f9, %f0;
    fma.rn.f32 %f0, %f8, %f10, %f0;

    add.u64 %rd8, %rd8, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r14, %r14, 1;
    setp.lt.u32 %p3, %r14, 4;
    @%p3 bra L_q5k_g;

    add.u32 %r9, %r9, 1;
    bra L_q5k_sb;

L_q5k_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra L_q5k_exit;
    setp.gt.f32 %p5, %f15, 0f00000000;
    @!%p5 bra L_q5k_st;
    div.rn.f32 %f2, %f0, %f15;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f15;
L_q5k_st:
    mul.wide.u32 %rd10, %r6, %r1;
    cvt.u64.u32 %rd11, %r5;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
L_q5k_exit:
    ret;
}
"#;

const PTX_MATVEC_Q6_K: &str = r#"
// =========================================================================
// Q6_K Matvec: 210 bytes per 256 elements
//   [0..128)   ql (128 bytes)
//   [128..192) qh (64 bytes)
//   [192..208) scales (16 int8)
//   [208..210) f16 d
// 1 warp (32 lanes) = 1 output row; 2 halves of 128 elems -> 4 elems per half per lane
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q6_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<24>;
    .reg .s32 %rs<10>;
    .reg .b16 %h0;
    .reg .f32 %f<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f15, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;      // lane = l in 0..31
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q6k_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    shr.u32 %r7, %r0, 8;       // nsb = inn / 256
    mul.lo.u32 %r8, %r7, 210;
    mul.wide.u32 %rd4, %r5, %r8;
    add.u64 %rd0, %rd0, %rd4;

    shr.u32 %r10, %r4, 4;      // is = lane / 16 (0 or 1)
    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
L_q6k_sb:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_q6k_red;

    mul.wide.u32 %rd5, %r9, 210;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6 + 208];
    cvt.f32.f16 %f1, %h0;      // d

    cvt.u64.u32 %rd7, %r4;
    add.u64 %rd8, %rd6, %rd7;         // ql + l
    add.u64 %rd9, %rd6, 128;
    add.u64 %rd9, %rd9, %rd7;         // qh + l
    add.u64 %rd10, %rd6, 192;
    cvt.u64.u32 %rd11, %r10;
    add.u64 %rd10, %rd10, %rd11;      // sc + is

    shl.b32 %r11, %r9, 8;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd12, %r11, 4;
    add.u64 %rd12, %rd1, %rd12;       // x + sb*256 + l

    mov.f32 %f2, 0f00000000;          // sb_acc
    mov.u32 %r12, 0;                  // half = 0, 1
L_q6k_half:
    ld.global.u8 %r13, [%rd8];        // ql[l]
    ld.global.u8 %r14, [%rd8 + 32];   // ql[l + 32]
    ld.global.u8 %r15, [%rd9];        // qh[l]

    // q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32
    and.b32 %r16, %r13, 15;
    and.b32 %r17, %r15, 3;
    shl.b32 %r17, %r17, 4;
    or.b32  %r16, %r16, %r17;
    sub.s32 %rs0, %r16, 32;
    cvt.rn.f32.s32 %f3, %rs0;

    // q2 = ((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32
    and.b32 %r16, %r14, 15;
    shr.u32 %r17, %r15, 2;
    and.b32 %r17, %r17, 3;
    shl.b32 %r17, %r17, 4;
    or.b32  %r16, %r16, %r17;
    sub.s32 %rs1, %r16, 32;
    cvt.rn.f32.s32 %f4, %rs1;

    // q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
    shr.u32 %r16, %r13, 4;
    shr.u32 %r17, %r15, 4;
    and.b32 %r17, %r17, 3;
    shl.b32 %r17, %r17, 4;
    or.b32  %r16, %r16, %r17;
    sub.s32 %rs2, %r16, 32;
    cvt.rn.f32.s32 %f5, %rs2;

    // q4 = ((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
    shr.u32 %r16, %r14, 4;
    shr.u32 %r17, %r15, 6;
    and.b32 %r17, %r17, 3;
    shl.b32 %r17, %r17, 4;
    or.b32  %r16, %r16, %r17;
    sub.s32 %rs3, %r16, 32;
    cvt.rn.f32.s32 %f6, %rs3;

    ld.global.s8 %rs4, [%rd10];       // sc[is + 0]
    ld.global.s8 %rs5, [%rd10 + 2];   // sc[is + 2]
    ld.global.s8 %rs6, [%rd10 + 4];   // sc[is + 4]
    ld.global.s8 %rs7, [%rd10 + 6];   // sc[is + 6]
    cvt.rn.f32.s32 %f7, %rs4;
    cvt.rn.f32.s32 %f8, %rs5;
    cvt.rn.f32.s32 %f9, %rs6;
    cvt.rn.f32.s32 %f10, %rs7;

    ld.global.f32 %f11, [%rd12];
    ld.global.f32 %f12, [%rd12 + 128];
    ld.global.f32 %f13, [%rd12 + 256];
    ld.global.f32 %f14, [%rd12 + 384];

    mul.f32 %f3, %f3, %f7;
    fma.rn.f32 %f2, %f3, %f11, %f2;
    mul.f32 %f4, %f4, %f8;
    fma.rn.f32 %f2, %f4, %f12, %f2;
    mul.f32 %f5, %f5, %f9;
    fma.rn.f32 %f2, %f5, %f13, %f2;
    mul.f32 %f6, %f6, %f10;
    fma.rn.f32 %f2, %f6, %f14, %f2;

    add.u64 %rd8, %rd8, 64;
    add.u64 %rd9, %rd9, 32;
    add.u64 %rd10, %rd10, 8;
    add.u64 %rd12, %rd12, 512;
    add.u32 %r12, %r12, 1;
    setp.lt.u32 %p2, %r12, 2;
    @%p2 bra L_q6k_half;

    fma.rn.f32 %f0, %f2, %f1, %f0;
    add.u32 %r9, %r9, 1;
    bra L_q6k_sb;

L_q6k_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra L_q6k_exit;
    setp.gt.f32 %p5, %f15, 0f00000000;
    @!%p5 bra L_q6k_st;
    div.rn.f32 %f2, %f0, %f15;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f15;
L_q6k_st:
    mul.wide.u32 %rd13, %r6, %r1;
    cvt.u64.u32 %rd14, %r5;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd2, %rd13;
    st.global.f32 [%rd13], %f0;
L_q6k_exit:
    ret;
}
"#;

const PTX_STD_PREP: &str = r#"
// =========================================================================
// StdPrep: optional per-head Q/K RMSNorm + NeoX or interleaved partial RoPE
//          + KV append (kv_fmt: 0=F32, 1=F16, 2=Q8_0)
// Grid: (heads + kvh, batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry std_prep(
    .param .u64 p_bq,
    .param .u64 p_bk,
    .param .u64 p_bv,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_nq,
    .param .u64 p_nk,
    .param .u64 p_fr,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_rope_hf,
    .param .u32 p_rope_neox,
    .param .u32 p_pos0,
    .param .u32 p_qstride,
    .param .u32 p_kstride,
    .param .u32 p_vstride,
    .param .u32 p_kv_fmt,
    .param .f32 p_eps,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 sm[8];
    .reg .u64 %rd<19>;
    .reg .u32 %r<24>;
    .reg .s32 %rs0;
    .reg .b16 %h<2>;
    .reg .f32 %f<14>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_bq];
    ld.param.u64 %rd1, [p_bk];
    ld.param.u64 %rd2, [p_bv];
    ld.param.u64 %rd3, [p_kc];
    ld.param.u64 %rd4, [p_vc];
    ld.param.u64 %rd5, [p_nq];
    ld.param.u64 %rd6, [p_nk];
    ld.param.u64 %rd7, [p_fr];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_rope_hf];
    ld.param.u32 %r4, [p_rope_neox];
    ld.param.u32 %r5, [p_pos0];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r5, [%rd18];
    ld.param.u32 %r6, [p_qstride];
    ld.param.u32 %r7, [p_kstride];
    ld.param.u32 %r8, [p_vstride];
    ld.param.u32 %r9, [p_kv_fmt];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r10, %ctaid.x;   // grp
    mov.u32 %r11, %ctaid.y;   // t
    mov.u32 %r12, %tid.x;     // tid 0..127
    add.u32 %r13, %r5, %r11;  // pos = pos0 + t
    cvt.rn.f32.u32 %f1, %r13; // float(pos)

    setp.lt.u32 %p0, %r10, %r0; // is_q
    @!%p0 bra L_sp_is_kv;

    // Q head row pointer
    mul.wide.u32 %rd8, %r11, %r6;
    mul.wide.u32 %rd9, %r10, %r2;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8; // row = bq + t*qstride + grp*hd
    mov.u64 %rd10, %rd5;      // norm_w = nq
    bra L_sp_norm;

L_sp_is_kv:
    sub.u32 %r14, %r10, %r0;  // r = grp - heads
    mul.wide.u32 %rd8, %r11, %r7;
    mul.wide.u32 %rd9, %r14, %r2;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd1, %rd8; // krow = bk + t*kstride + r*hd
    mov.u64 %rd10, %rd6;      // norm_w = nk

L_sp_norm:
    setp.eq.u64 %p1, %rd10, 0;
    @%p1 bra L_sp_rope;

    mov.f32 %f2, 0f00000000;
    mov.u32 %r15, %r12;
L_sp_nsum:
    setp.ge.u32 %p2, %r15, %r2;
    @%p2 bra L_sp_nred;
    mul.wide.u32 %rd11, %r15, 4;
    add.u64 %rd12, %rd8, %rd11;
    ld.global.f32 %f3, [%rd12];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r15, %r15, 128;
    bra L_sp_nsum;
L_sp_nred:
    shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f3;
    and.b32 %r16, %r12, 31;
    shr.u32 %r17, %r12, 5;
    setp.eq.u32 %p2, %r16, 0;
    @%p2 mul.wide.u32 %rd11, %r17, 4;
    @%p2 mov.u64 %rd12, sm;
    @%p2 add.u64 %rd12, %rd12, %rd11;
    @%p2 st.shared.f32 [%rd12], %f2;
    bar.sync 0;
    setp.eq.u32 %p3, %r12, 0;
    @!%p3 bra L_sp_nwait;
    ld.shared.f32 %f4, [sm];
    ld.shared.f32 %f5, [sm + 4];  add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [sm + 8];  add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [sm + 12]; add.f32 %f4, %f4, %f5;
    cvt.rn.f32.u32 %f6, %r2;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    mov.f32 %f7, 0f3F800000;
    div.rn.f32 %f4, %f7, %f4;
    st.shared.f32 [sm], %f4;
L_sp_nwait:
    bar.sync 0;
    ld.shared.f32 %f4, [sm];
    mov.u32 %r15, %r12;
L_sp_nwr:
    setp.ge.u32 %p2, %r15, %r2;
    @%p2 bra L_sp_nwr_done;
    mul.wide.u32 %rd11, %r15, 4;
    add.u64 %rd12, %rd8, %rd11;
    add.u64 %rd13, %rd10, %rd11;
    ld.global.f32 %f3, [%rd12];
    ld.global.f32 %f5, [%rd13];
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f5;
    st.global.f32 [%rd12], %f3;
    add.u32 %r15, %r15, 128;
    bra L_sp_nwr;
L_sp_nwr_done:
    bar.sync 0;

L_sp_rope:
    setp.ne.u32 %p4, %r4, 0;  // rope_neox
    mov.u32 %r15, %r12;
L_sp_rloop:
    setp.ge.u32 %p2, %r15, %r3;
    @%p2 bra L_sp_rdone;
    mul.wide.u32 %rd11, %r15, 4;
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f32 %f3, [%rd12]; // fr[i]
    mul.f32 %f3, %f3, %f1;      // ang = pos * fr[i]
    sin.approx.f32 %f4, %f3;    // sn
    cos.approx.f32 %f5, %f3;    // cs

    @!%p4 bra L_sp_rinter;
    // NeoX: (i, i + hf)
    add.u32 %r16, %r15, %r3;
    mul.wide.u32 %rd13, %r15, 4;
    mul.wide.u32 %rd14, %r16, 4;
    add.u64 %rd13, %rd8, %rd13;
    add.u64 %rd14, %rd8, %rd14;
    bra L_sp_rrot;
L_sp_rinter:
    // Interleaved: (2*i, 2*i + 1)
    shl.b32 %r16, %r15, 1;
    mul.wide.u32 %rd13, %r16, 4;
    add.u64 %rd13, %rd8, %rd13;
    add.u64 %rd14, %rd13, 4;
L_sp_rrot:
    ld.global.f32 %f6, [%rd13]; // a
    ld.global.f32 %f7, [%rd14]; // b
    mul.f32 %f8, %f6, %f5;
    mul.f32 %f9, %f7, %f4;
    sub.f32 %f8, %f8, %f9;      // a*cs - b*sn
    mul.f32 %f10, %f6, %f4;
    fma.rn.f32 %f10, %f7, %f5, %f10; // a*sn + b*cs
    st.global.f32 [%rd13], %f8;
    st.global.f32 [%rd14], %f10;
    add.u32 %r15, %r15, 128;
    bra L_sp_rloop;
L_sp_rdone:
    @%p0 bra L_sp_exit; // Q done!

    bar.sync 0;
    // Append K (rd8) and V (vrow) into KV cache at position `pos` (%r13), head `r` (%r14)
    mul.wide.u32 %rd11, %r11, %r8;
    mul.wide.u32 %rd12, %r14, %r2;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd2, %rd11; // vrow

    mul.lo.u32 %r18, %r1, %r2;  // kv_dim = kvh * hd

    // Branch on kv_fmt: 0=F32, 1=F16, 2=Q8_0
    setp.eq.u32 %p5, %r9, 0;
    @%p5 bra L_sp_kv_f32;
    setp.eq.u32 %p6, %r9, 1;
    @%p6 bra L_sp_kv_f16;

    // kv_fmt == 2 (Q8_0: 36 bytes per 32 elements: float scale + 32 int8)
    // 1 warp per 32-element block; 4 warps = up to 128 elements (loop if hd > 128)
    and.b32 %r19, %r12, 31;     // lane 0..31
    shr.u32 %r20, %r12, 5;      // warp 0..3
    shr.u32 %r21, %r18, 5;      // kv_blocks = kv_dim / 32
    mul.lo.u32 %r22, %r21, 36;  // slot_bytes = kv_blocks * 36
    mul.wide.u32 %rd13, %r13, %r22; // pos * slot_bytes
    shr.u32 %r23, %r2, 5;       // hd_blocks = hd / 32
    mul.lo.u32 %r16, %r14, %r23;
    mul.wide.u32 %rd14, %r16, 36;
    add.u64 %rd13, %rd13, %rd14;
    add.u64 %rd15, %rd3, %rd13; // k_dst_base
    add.u64 %rd16, %rd4, %rd13; // v_dst_base

    mov.u32 %r15, %r20;         // blk = warp
L_sp_q8_loop:
    setp.ge.u32 %p7, %r15, %r23;
    @%p7 bra L_sp_exit;
    shl.b32 %r17, %r15, 5;
    add.u32 %r17, %r17, %r19;   // elem = blk*32 + lane
    mul.wide.u32 %rd12, %r17, 4;
    add.u64 %rd14, %rd8, %rd12;
    ld.global.f32 %f3, [%rd14]; // kval
    add.u64 %rd14, %rd11, %rd12;
    ld.global.f32 %f4, [%rd14]; // vval

    // Warp max abs for K
    abs.f32 %f5, %f3;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    div.rn.f32 %f7, %f5, 0f42FE0000; // kscale = max / 127.0
    setp.gt.f32 %p8, %f7, 0f00000000;
    selp.f32 %f8, %f7, 0f3F800000, %p8;
    div.rn.f32 %f9, %f3, %f8;
    @!%p8 mov.f32 %f9, 0f00000000;
    cvt.rni.s32.f32 %rs0, %f9;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    mul.wide.u32 %rd12, %r15, 36;
    add.u64 %rd17, %rd15, %rd12;
    setp.eq.u32 %p9, %r19, 0;
    @%p9 st.global.f32 [%rd17], %f7;
    add.u64 %rd17, %rd17, 4;
    cvt.u64.u32 %rd14, %r19;
    add.u64 %rd17, %rd17, %rd14;
    st.global.s8 [%rd17], %rs0;

    // Warp max abs for V
    abs.f32 %f5, %f4;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    div.rn.f32 %f7, %f5, 0f42FE0000;
    setp.gt.f32 %p8, %f7, 0f00000000;
    selp.f32 %f8, %f7, 0f3F800000, %p8;
    div.rn.f32 %f9, %f4, %f8;
    @!%p8 mov.f32 %f9, 0f00000000;
    cvt.rni.s32.f32 %rs0, %f9;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    add.u64 %rd17, %rd16, %rd12;
    @%p9 st.global.f32 [%rd17], %f7;
    add.u64 %rd17, %rd17, 4;
    add.u64 %rd17, %rd17, %rd14;
    st.global.s8 [%rd17], %rs0;

    add.u32 %r15, %r15, 4;
    bra L_sp_q8_loop;

L_sp_kv_f16:
    mul.wide.u32 %rd13, %r13, %r18;
    mul.wide.u32 %rd14, %r14, %r2;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 1;
    add.u64 %rd15, %rd3, %rd13;
    add.u64 %rd16, %rd4, %rd13;
    mov.u32 %r15, %r12;
L_sp_f16_loop:
    setp.ge.u32 %p7, %r15, %r2;
    @%p7 bra L_sp_exit;
    mul.wide.u32 %rd12, %r15, 4;
    add.u64 %rd14, %rd8, %rd12;  ld.global.f32 %f3, [%rd14];
    add.u64 %rd14, %rd11, %rd12; ld.global.f32 %f4, [%rd14];
    cvt.rn.f16.f32 %h0, %f3;
    cvt.rn.f16.f32 %h1, %f4;
    mul.wide.u32 %rd12, %r15, 2;
    add.u64 %rd14, %rd15, %rd12; st.global.b16 [%rd14], %h0;
    add.u64 %rd14, %rd16, %rd12; st.global.b16 [%rd14], %h1;
    add.u32 %r15, %r15, 128;
    bra L_sp_f16_loop;

L_sp_kv_f32:
    mul.wide.u32 %rd13, %r13, %r18;
    mul.wide.u32 %rd14, %r14, %r2;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd15, %rd3, %rd13;
    add.u64 %rd16, %rd4, %rd13;
    mov.u32 %r15, %r12;
L_sp_f32_loop:
    setp.ge.u32 %p7, %r15, %r2;
    @%p7 bra L_sp_exit;
    mul.wide.u32 %rd12, %r15, 4;
    add.u64 %rd14, %rd8, %rd12;  ld.global.f32 %f3, [%rd14];
    add.u64 %rd14, %rd11, %rd12; ld.global.f32 %f4, [%rd14];
    add.u64 %rd14, %rd15, %rd12; st.global.f32 [%rd14], %f3;
    add.u64 %rd14, %rd16, %rd12; st.global.f32 [%rd14], %f4;
    add.u32 %r15, %r15, 128;
    bra L_sp_f32_loop;

L_sp_exit:
    ret;
}
"#;

const PTX_ATTN_FLASH: &str = r#"
// =========================================================================
// Single-Pass Online-Softmax FlashDecoding GQA Attention (unlimited ctx!)
// Supports F32 (kv_fmt=0), F16 (kv_fmt=1), Q8_0 (kv_fmt=2), sliding window,
// and batched causal prefill (grid.y = batch).
// Supports head_dim <= 256 (8 register accumulators per lane).
// Grid: (heads, batch, 1), Block: (128, 1, 1)  [4 warps/head]
// =========================================================================
.visible .entry attn_flash(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos0,
    .param .u32 p_win,
    .param .u32 p_qstride,
    .param .u32 p_kv_fmt,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 sq[256];
    .shared .align 4 .f32 sm_m[4];
    .shared .align 4 .f32 sm_l[4];
    .shared .align 4 .f32 sm_o[1024]; // 4 * 256

    .reg .u64 %rd<19>;
    .reg .u32 %r<26>;
    .reg .s32 %rs<2>;
    .reg .b16 %h<2>;
    .reg .f32 %f<28>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos0];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_qstride];
    ld.param.u32 %r6, [p_kv_fmt];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;    // head h
    mov.u32 %r8, %ctaid.y;    // token t
    mov.u32 %r9, %tid.x;      // tid 0..127
    shr.u32 %r10, %r9, 5;     // warp 0..3
    and.b32 %r11, %r9, 31;    // lane 0..31

    // kv_head = h * kvh / heads
    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;  // kvh_idx

    add.u32 %r13, %r3, %r8;   // cur_pos = pos0 + t
    // start_p = (win > 0 && cur_pos + 1 > win) ? (cur_pos + 1 - win) : 0
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_af_sp_ok;
    add.u32 %r15, %r13, 1;
    setp.le.u32 %p1, %r15, %r4;
    @%p1 bra L_af_sp_ok;
    sub.u32 %r14, %r15, %r4;
L_af_sp_ok:

    // Load q[t, h, 0..hd] into shared sq[]
    mul.wide.u32 %rd4, %r8, %r5;
    mul.wide.u32 %rd5, %r7, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mov.u32 %r15, %r9;
L_af_ldq:
    setp.ge.u32 %p2, %r15, %r2;
    @%p2 bra L_af_ldq_done;
    mul.wide.u32 %rd6, %r15, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f1, [%rd7];
    mov.u64 %rd8, sq;
    add.u64 %rd8, %rd8, %rd6;
    st.shared.f32 [%rd8], %f1;
    add.u32 %r15, %r15, 128;
    bra L_af_ldq;
L_af_ldq_done:
    bar.sync 0;

    // Online softmax state per warp: m_w (%f20), l_w (%f21), acc0..acc7 (%f12..%f19)
    mov.f32 %f20, 0fFF7FFFFF; // -FLT_MAX
    mov.f32 %f21, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;

    mul.lo.u32 %r16, %r1, %r2; // kv_dim = kvh * hd
    shr.u32 %r17, %r2, 5;      // nchunks = hd / 32 (1..8)

    // Precompute per-pos byte stride and head byte offset into kc/vc
    // F32: slot_bytes = kv_dim*4, head_off = kvh_idx*hd*4
    // F16: slot_bytes = kv_dim*2, head_off = kvh_idx*hd*2
    // Q8:  slot_bytes = (kv_dim/32)*36, head_off = (kvh_idx*hd/32)*36
    setp.eq.u32 %p3, %r6, 0;
    @%p3 bra L_af_str_f32;
    setp.eq.u32 %p4, %r6, 1;
    @%p4 bra L_af_str_f16;
    // Q8_0
    shr.u32 %r18, %r16, 5;
    mul.lo.u32 %r18, %r18, 36; // slot_bytes
    mul.lo.u32 %r19, %r12, %r17;
    mul.wide.u32 %rd9, %r19, 36; // head_byte_off
    bra L_af_loop_init;
L_af_str_f16:
    shl.b32 %r18, %r16, 1;
    mul.lo.u32 %r19, %r12, %r2;
    mul.wide.u32 %rd9, %r19, 2;
    bra L_af_loop_init;
L_af_str_f32:
    shl.b32 %r18, %r16, 2;
    mul.lo.u32 %r19, %r12, %r2;
    mul.wide.u32 %rd9, %r19, 4;

L_af_loop_init:
    add.u32 %r20, %r14, %r10; // p = start_p + warp
L_af_ploop:
    setp.gt.u32 %p5, %r20, %r13; // p > cur_pos
    @%p5 bra L_af_merge;

    mul.wide.u32 %rd10, %r20, %r18;
    add.u64 %rd10, %rd10, %rd9;
    add.u64 %rd11, %rd1, %rd10; // k_ptr(p)
    add.u64 %rd12, %rd2, %rd10; // v_ptr(p)

    // Dot(q, K[p]) across chunks c = 0..nchunks-1
    mov.f32 %f1, 0f00000000;
    mov.u32 %r21, 0;
L_af_kdot:
    setp.ge.u32 %p6, %r21, %r17;
    @%p6 bra L_af_kdot_done;
    shl.b32 %r22, %r21, 5;
    add.u32 %r22, %r22, %r11; // d = c*32 + lane
    mul.wide.u32 %rd13, %r22, 4;
    mov.u64 %rd14, sq;
    add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f2, [%rd14]; // q[d]

    @%p3 bra L_af_k_f32;
    @%p4 bra L_af_k_f16;
    // Q8_0 K load: blk c is at k_ptr + c*36
    mul.wide.u32 %rd15, %r21, 36;
    add.u64 %rd16, %rd11, %rd15;
    ld.global.f32 %f3, [%rd16]; // scale
    add.u64 %rd16, %rd16, 4;
    cvt.u64.u32 %rd17, %r11;
    add.u64 %rd16, %rd16, %rd17;
    ld.global.s8 %rs0, [%rd16];
    cvt.rn.f32.s32 %f4, %rs0;
    mul.f32 %f3, %f3, %f4;
    bra L_af_k_fma;
L_af_k_f16:
    mul.wide.u32 %rd15, %r22, 2;
    add.u64 %rd16, %rd11, %rd15;
    ld.global.b16 %h0, [%rd16];
    cvt.f32.f16 %f3, %h0;
    bra L_af_k_fma;
L_af_k_f32:
    add.u64 %rd16, %rd11, %rd13;
    ld.global.f32 %f3, [%rd16];
L_af_k_fma:
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r21, %r21, 1;
    bra L_af_kdot;

L_af_kdot_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0; // score = dot * scale

    // Online softmax update: m_new = max(m_w, score)
    max.f32 %f22, %f20, %f1;
    // alpha = exp(m_w - m_new)
    sub.f32 %f23, %f20, %f22;
    mul.f32 %f23, %f23, 0f3FB8AA3B;
    ex2.approx.f32 %f23, %f23;
    // beta = exp(score - m_new)
    sub.f32 %f24, %f1, %f22;
    mul.f32 %f24, %f24, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;

    mov.f32 %f20, %f22;
    fma.rn.f32 %f21, %f21, %f23, %f24; // l_w = l_w * alpha + beta

    // Update acc[c] = acc[c] * alpha + beta * V[p, c*32 + lane] for c = 0..nchunks-1
    mov.u32 %r21, 0;
L_af_vacc:
    setp.ge.u32 %p6, %r21, %r17;
    @%p6 bra L_af_pnext;
    shl.b32 %r22, %r21, 5;
    add.u32 %r22, %r22, %r11;

    @%p3 bra L_af_v_f32;
    @%p4 bra L_af_v_f16;
    mul.wide.u32 %rd15, %r21, 36;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.f32 %f3, [%rd16];
    add.u64 %rd16, %rd16, 4;
    cvt.u64.u32 %rd17, %r11;
    add.u64 %rd16, %rd16, %rd17;
    ld.global.s8 %rs0, [%rd16];
    cvt.rn.f32.s32 %f4, %rs0;
    mul.f32 %f3, %f3, %f4;
    bra L_af_v_store;
L_af_v_f16:
    mul.wide.u32 %rd15, %r22, 2;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.b16 %h0, [%rd16];
    cvt.f32.f16 %f3, %h0;
    bra L_af_v_store;
L_af_v_f32:
    mul.wide.u32 %rd15, %r22, 4;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.f32 %f3, [%rd16];

L_af_v_store:
    setp.eq.u32 %p7, %r21, 0; @%p7 mul.f32 %f12, %f12, %f23; @%p7 fma.rn.f32 %f12, %f3, %f24, %f12;
    setp.eq.u32 %p7, %r21, 1; @%p7 mul.f32 %f13, %f13, %f23; @%p7 fma.rn.f32 %f13, %f3, %f24, %f13;
    setp.eq.u32 %p7, %r21, 2; @%p7 mul.f32 %f14, %f14, %f23; @%p7 fma.rn.f32 %f14, %f3, %f24, %f14;
    setp.eq.u32 %p7, %r21, 3; @%p7 mul.f32 %f15, %f15, %f23; @%p7 fma.rn.f32 %f15, %f3, %f24, %f15;
    setp.eq.u32 %p7, %r21, 4; @%p7 mul.f32 %f16, %f16, %f23; @%p7 fma.rn.f32 %f16, %f3, %f24, %f16;
    setp.eq.u32 %p7, %r21, 5; @%p7 mul.f32 %f17, %f17, %f23; @%p7 fma.rn.f32 %f17, %f3, %f24, %f17;
    setp.eq.u32 %p7, %r21, 6; @%p7 mul.f32 %f18, %f18, %f23; @%p7 fma.rn.f32 %f18, %f3, %f24, %f18;
    setp.eq.u32 %p7, %r21, 7; @%p7 mul.f32 %f19, %f19, %f23; @%p7 fma.rn.f32 %f19, %f3, %f24, %f19;

    add.u32 %r21, %r21, 1;
    bra L_af_vacc;

L_af_pnext:
    add.u32 %r20, %r20, 4;
    bra L_af_ploop;

L_af_merge:
    // Store per-warp (m_w, l_w, acc[0..hd]) to shared memory
    setp.eq.u32 %p7, %r11, 0;
    @%p7 mul.wide.u32 %rd13, %r10, 4;
    @%p7 mov.u64 %rd14, sm_m; @%p7 add.u64 %rd14, %rd14, %rd13; @%p7 st.shared.f32 [%rd14], %f20;
    @%p7 mov.u64 %rd14, sm_l; @%p7 add.u64 %rd14, %rd14, %rd13; @%p7 st.shared.f32 [%rd14], %f21;

    mul.lo.u32 %r23, %r10, 256; // warp * 256
    mov.u64 %rd14, sm_o;
    mul.wide.u32 %rd15, %r23, 4;
    add.u64 %rd14, %rd14, %rd15;
    mul.wide.u32 %rd15, %r11, 4;
    add.u64 %rd14, %rd14, %rd15;

    setp.lt.u32 %p7, 0, %r17; @%p7 st.shared.f32 [%rd14], %f12;
    setp.lt.u32 %p7, 1, %r17; @%p7 st.shared.f32 [%rd14 + 128], %f13;
    setp.lt.u32 %p7, 2, %r17; @%p7 st.shared.f32 [%rd14 + 256], %f14;
    setp.lt.u32 %p7, 3, %r17; @%p7 st.shared.f32 [%rd14 + 384], %f15;
    setp.lt.u32 %p7, 4, %r17; @%p7 st.shared.f32 [%rd14 + 512], %f16;
    setp.lt.u32 %p7, 5, %r17; @%p7 st.shared.f32 [%rd14 + 640], %f17;
    setp.lt.u32 %p7, 6, %r17; @%p7 st.shared.f32 [%rd14 + 768], %f18;
    setp.lt.u32 %p7, 7, %r17; @%p7 st.shared.f32 [%rd14 + 896], %f19;
    bar.sync 0;

    // All 128 threads merge across the 4 warps and write out[t, h, d]
    ld.shared.f32 %f1, [sm_m];
    ld.shared.f32 %f2, [sm_m + 4];
    ld.shared.f32 %f3, [sm_m + 8];
    ld.shared.f32 %f4, [sm_m + 12];
    max.f32 %f5, %f1, %f2;
    max.f32 %f6, %f3, %f4;
    max.f32 %f5, %f5, %f6; // m_all

    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1; // e0
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2; // e1
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3; // e2
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; // e3

    ld.shared.f32 %f6, [sm_l];
    ld.shared.f32 %f7, [sm_l + 4];
    ld.shared.f32 %f8, [sm_l + 8];
    ld.shared.f32 %f9, [sm_l + 12];
    mul.f32 %f10, %f6, %f1;
    fma.rn.f32 %f10, %f7, %f2, %f10;
    fma.rn.f32 %f10, %f8, %f3, %f10;
    fma.rn.f32 %f10, %f9, %f4, %f10; // l_all
    mov.f32 %f11, 0f3F800000;
    div.rn.f32 %f11, %f11, %f10;     // inv_l

    mul.lo.u32 %r24, %r0, %r2; // heads * hd
    mul.wide.u32 %rd4, %r8, %r24;
    mul.wide.u32 %rd5, %r7, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;  // out[t, h, 0]

    mov.u32 %r15, %r9;
L_af_wr:
    setp.ge.u32 %p8, %r15, %r2;
    @%p8 bra L_af_exit;
    mul.wide.u32 %rd13, %r15, 4;
    mov.u64 %rd14, sm_o;
    add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f25, [%rd14];
    ld.shared.f32 %f26, [%rd14 + 1024];
    mul.f32 %f27, %f25, %f1;
    fma.rn.f32 %f27, %f26, %f2, %f27;
    ld.shared.f32 %f25, [%rd14 + 2048];
    ld.shared.f32 %f26, [%rd14 + 3072];
    fma.rn.f32 %f27, %f25, %f3, %f27;
    fma.rn.f32 %f27, %f26, %f4, %f27;
    mul.f32 %f27, %f27, %f11;
    add.u64 %rd15, %rd4, %rd13;
    st.global.f32 [%rd15], %f27;
    add.u32 %r15, %r15, 128;
    bra L_af_wr;

L_af_exit:
    ret;
}
"#;

const PTX_ATTN_FLASH_SINKS: &str = r#"
// =========================================================================
// Single-Pass Online-Softmax FlashDecoding GQA Attention (unlimited ctx!)
// Supports F32 (kv_fmt=0), F16 (kv_fmt=1), Q8_0 (kv_fmt=2), sliding window,
// and batched causal prefill (grid.y = batch).
// Supports head_dim <= 256 (8 register accumulators per lane).
// Grid: (heads, batch, 1), Block: (128, 1, 1)  [4 warps/head]
// =========================================================================
.visible .entry attn_flash_sinks(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos0,
    .param .u32 p_win,
    .param .u32 p_qstride,
    .param .u32 p_kv_fmt,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr,
    .param .u64 p_sinks
) {
    .shared .align 4 .f32 sq[256];
    .shared .align 4 .f32 sm_m[4];
    .shared .align 4 .f32 sm_l[4];
    .shared .align 4 .f32 sm_o[1024]; // 4 * 256

    .reg .u64 %rd<21>;
    .reg .u32 %r<26>;
    .reg .s32 %rs<2>;
    .reg .b16 %h<2>;
    .reg .f32 %f<30>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos0];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_qstride];
    ld.param.u32 %r6, [p_kv_fmt];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;    // head h
    mov.u32 %r8, %ctaid.y;    // token t
    mov.u32 %r9, %tid.x;      // tid 0..127
    shr.u32 %r10, %r9, 5;     // warp 0..3
    and.b32 %r11, %r9, 31;    // lane 0..31

    // gpt-oss attention sink: this head's sink logit -> %f28 (merge only)
    ld.param.u64 %rd19, [p_sinks];
    mul.wide.u32 %rd20, %r7, 4;
    add.u64 %rd20, %rd19, %rd20;
    ld.global.f32 %f28, [%rd20];

    // kv_head = h * kvh / heads
    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;  // kvh_idx

    add.u32 %r13, %r3, %r8;   // cur_pos = pos0 + t
    // start_p = (win > 0 && cur_pos + 1 > win) ? (cur_pos + 1 - win) : 0
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_afs_sp_ok;
    add.u32 %r15, %r13, 1;
    setp.le.u32 %p1, %r15, %r4;
    @%p1 bra L_afs_sp_ok;
    sub.u32 %r14, %r15, %r4;
L_afs_sp_ok:

    // Load q[t, h, 0..hd] into shared sq[]
    mul.wide.u32 %rd4, %r8, %r5;
    mul.wide.u32 %rd5, %r7, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mov.u32 %r15, %r9;
L_afs_ldq:
    setp.ge.u32 %p2, %r15, %r2;
    @%p2 bra L_afs_ldq_done;
    mul.wide.u32 %rd6, %r15, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f1, [%rd7];
    mov.u64 %rd8, sq;
    add.u64 %rd8, %rd8, %rd6;
    st.shared.f32 [%rd8], %f1;
    add.u32 %r15, %r15, 128;
    bra L_afs_ldq;
L_afs_ldq_done:
    bar.sync 0;

    // Online softmax state per warp: m_w (%f20), l_w (%f21), acc0..acc7 (%f12..%f19)
    mov.f32 %f20, 0fFF7FFFFF; // -FLT_MAX
    mov.f32 %f21, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;

    mul.lo.u32 %r16, %r1, %r2; // kv_dim = kvh * hd
    shr.u32 %r17, %r2, 5;      // nchunks = hd / 32 (1..8)

    // Precompute per-pos byte stride and head byte offset into kc/vc
    // F32: slot_bytes = kv_dim*4, head_off = kvh_idx*hd*4
    // F16: slot_bytes = kv_dim*2, head_off = kvh_idx*hd*2
    // Q8:  slot_bytes = (kv_dim/32)*36, head_off = (kvh_idx*hd/32)*36
    setp.eq.u32 %p3, %r6, 0;
    @%p3 bra L_afs_str_f32;
    setp.eq.u32 %p4, %r6, 1;
    @%p4 bra L_afs_str_f16;
    // Q8_0
    shr.u32 %r18, %r16, 5;
    mul.lo.u32 %r18, %r18, 36; // slot_bytes
    mul.lo.u32 %r19, %r12, %r17;
    mul.wide.u32 %rd9, %r19, 36; // head_byte_off
    bra L_afs_loop_init;
L_afs_str_f16:
    shl.b32 %r18, %r16, 1;
    mul.lo.u32 %r19, %r12, %r2;
    mul.wide.u32 %rd9, %r19, 2;
    bra L_afs_loop_init;
L_afs_str_f32:
    shl.b32 %r18, %r16, 2;
    mul.lo.u32 %r19, %r12, %r2;
    mul.wide.u32 %rd9, %r19, 4;

L_afs_loop_init:
    add.u32 %r20, %r14, %r10; // p = start_p + warp
L_afs_ploop:
    setp.gt.u32 %p5, %r20, %r13; // p > cur_pos
    @%p5 bra L_afs_merge;

    mul.wide.u32 %rd10, %r20, %r18;
    add.u64 %rd10, %rd10, %rd9;
    add.u64 %rd11, %rd1, %rd10; // k_ptr(p)
    add.u64 %rd12, %rd2, %rd10; // v_ptr(p)

    // Dot(q, K[p]) across chunks c = 0..nchunks-1
    mov.f32 %f1, 0f00000000;
    mov.u32 %r21, 0;
L_afs_kdot:
    setp.ge.u32 %p6, %r21, %r17;
    @%p6 bra L_afs_kdot_done;
    shl.b32 %r22, %r21, 5;
    add.u32 %r22, %r22, %r11; // d = c*32 + lane
    mul.wide.u32 %rd13, %r22, 4;
    mov.u64 %rd14, sq;
    add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f2, [%rd14]; // q[d]

    @%p3 bra L_afs_k_f32;
    @%p4 bra L_afs_k_f16;
    // Q8_0 K load: blk c is at k_ptr + c*36
    mul.wide.u32 %rd15, %r21, 36;
    add.u64 %rd16, %rd11, %rd15;
    ld.global.f32 %f3, [%rd16]; // scale
    add.u64 %rd16, %rd16, 4;
    cvt.u64.u32 %rd17, %r11;
    add.u64 %rd16, %rd16, %rd17;
    ld.global.s8 %rs0, [%rd16];
    cvt.rn.f32.s32 %f4, %rs0;
    mul.f32 %f3, %f3, %f4;
    bra L_afs_k_fma;
L_afs_k_f16:
    mul.wide.u32 %rd15, %r22, 2;
    add.u64 %rd16, %rd11, %rd15;
    ld.global.b16 %h0, [%rd16];
    cvt.f32.f16 %f3, %h0;
    bra L_afs_k_fma;
L_afs_k_f32:
    add.u64 %rd16, %rd11, %rd13;
    ld.global.f32 %f3, [%rd16];
L_afs_k_fma:
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r21, %r21, 1;
    bra L_afs_kdot;

L_afs_kdot_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0; // score = dot * scale

    // Online softmax update: m_new = max(m_w, score)
    max.f32 %f22, %f20, %f1;
    // alpha = exp(m_w - m_new)
    sub.f32 %f23, %f20, %f22;
    mul.f32 %f23, %f23, 0f3FB8AA3B;
    ex2.approx.f32 %f23, %f23;
    // beta = exp(score - m_new)
    sub.f32 %f24, %f1, %f22;
    mul.f32 %f24, %f24, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;

    mov.f32 %f20, %f22;
    fma.rn.f32 %f21, %f21, %f23, %f24; // l_w = l_w * alpha + beta

    // Update acc[c] = acc[c] * alpha + beta * V[p, c*32 + lane] for c = 0..nchunks-1
    mov.u32 %r21, 0;
L_afs_vacc:
    setp.ge.u32 %p6, %r21, %r17;
    @%p6 bra L_afs_pnext;
    shl.b32 %r22, %r21, 5;
    add.u32 %r22, %r22, %r11;

    @%p3 bra L_afs_v_f32;
    @%p4 bra L_afs_v_f16;
    mul.wide.u32 %rd15, %r21, 36;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.f32 %f3, [%rd16];
    add.u64 %rd16, %rd16, 4;
    cvt.u64.u32 %rd17, %r11;
    add.u64 %rd16, %rd16, %rd17;
    ld.global.s8 %rs0, [%rd16];
    cvt.rn.f32.s32 %f4, %rs0;
    mul.f32 %f3, %f3, %f4;
    bra L_afs_v_store;
L_afs_v_f16:
    mul.wide.u32 %rd15, %r22, 2;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.b16 %h0, [%rd16];
    cvt.f32.f16 %f3, %h0;
    bra L_afs_v_store;
L_afs_v_f32:
    mul.wide.u32 %rd15, %r22, 4;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.f32 %f3, [%rd16];

L_afs_v_store:
    setp.eq.u32 %p7, %r21, 0; @%p7 mul.f32 %f12, %f12, %f23; @%p7 fma.rn.f32 %f12, %f3, %f24, %f12;
    setp.eq.u32 %p7, %r21, 1; @%p7 mul.f32 %f13, %f13, %f23; @%p7 fma.rn.f32 %f13, %f3, %f24, %f13;
    setp.eq.u32 %p7, %r21, 2; @%p7 mul.f32 %f14, %f14, %f23; @%p7 fma.rn.f32 %f14, %f3, %f24, %f14;
    setp.eq.u32 %p7, %r21, 3; @%p7 mul.f32 %f15, %f15, %f23; @%p7 fma.rn.f32 %f15, %f3, %f24, %f15;
    setp.eq.u32 %p7, %r21, 4; @%p7 mul.f32 %f16, %f16, %f23; @%p7 fma.rn.f32 %f16, %f3, %f24, %f16;
    setp.eq.u32 %p7, %r21, 5; @%p7 mul.f32 %f17, %f17, %f23; @%p7 fma.rn.f32 %f17, %f3, %f24, %f17;
    setp.eq.u32 %p7, %r21, 6; @%p7 mul.f32 %f18, %f18, %f23; @%p7 fma.rn.f32 %f18, %f3, %f24, %f18;
    setp.eq.u32 %p7, %r21, 7; @%p7 mul.f32 %f19, %f19, %f23; @%p7 fma.rn.f32 %f19, %f3, %f24, %f19;

    add.u32 %r21, %r21, 1;
    bra L_afs_vacc;

L_afs_pnext:
    add.u32 %r20, %r20, 4;
    bra L_afs_ploop;

L_afs_merge:
    // Store per-warp (m_w, l_w, acc[0..hd]) to shared memory
    setp.eq.u32 %p7, %r11, 0;
    @%p7 mul.wide.u32 %rd13, %r10, 4;
    @%p7 mov.u64 %rd14, sm_m; @%p7 add.u64 %rd14, %rd14, %rd13; @%p7 st.shared.f32 [%rd14], %f20;
    @%p7 mov.u64 %rd14, sm_l; @%p7 add.u64 %rd14, %rd14, %rd13; @%p7 st.shared.f32 [%rd14], %f21;

    mul.lo.u32 %r23, %r10, 256; // warp * 256
    mov.u64 %rd14, sm_o;
    mul.wide.u32 %rd15, %r23, 4;
    add.u64 %rd14, %rd14, %rd15;
    mul.wide.u32 %rd15, %r11, 4;
    add.u64 %rd14, %rd14, %rd15;

    setp.lt.u32 %p7, 0, %r17; @%p7 st.shared.f32 [%rd14], %f12;
    setp.lt.u32 %p7, 1, %r17; @%p7 st.shared.f32 [%rd14 + 128], %f13;
    setp.lt.u32 %p7, 2, %r17; @%p7 st.shared.f32 [%rd14 + 256], %f14;
    setp.lt.u32 %p7, 3, %r17; @%p7 st.shared.f32 [%rd14 + 384], %f15;
    setp.lt.u32 %p7, 4, %r17; @%p7 st.shared.f32 [%rd14 + 512], %f16;
    setp.lt.u32 %p7, 5, %r17; @%p7 st.shared.f32 [%rd14 + 640], %f17;
    setp.lt.u32 %p7, 6, %r17; @%p7 st.shared.f32 [%rd14 + 768], %f18;
    setp.lt.u32 %p7, 7, %r17; @%p7 st.shared.f32 [%rd14 + 896], %f19;
    bar.sync 0;

    // All 128 threads merge across the 4 warps and write out[t, h, d]
    ld.shared.f32 %f1, [sm_m];
    ld.shared.f32 %f2, [sm_m + 4];
    ld.shared.f32 %f3, [sm_m + 8];
    ld.shared.f32 %f4, [sm_m + 12];
    max.f32 %f5, %f1, %f2;
    max.f32 %f6, %f3, %f4;
    max.f32 %f5, %f5, %f6; // m_all
    max.f32 %f5, %f5, %f28; // m_all = max(m_all, sink)

    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1; // e0
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2; // e1
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3; // e2
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; // e3

    ld.shared.f32 %f6, [sm_l];
    ld.shared.f32 %f7, [sm_l + 4];
    ld.shared.f32 %f8, [sm_l + 8];
    ld.shared.f32 %f9, [sm_l + 12];
    mul.f32 %f10, %f6, %f1;
    fma.rn.f32 %f10, %f7, %f2, %f10;
    fma.rn.f32 %f10, %f8, %f3, %f10;
    fma.rn.f32 %f10, %f9, %f4, %f10; // l_all
    sub.f32 %f29, %f28, %f5; mul.f32 %f29, %f29, 0f3FB8AA3B; ex2.approx.f32 %f29, %f29;
    add.f32 %f10, %f10, %f29;     // l_all += exp(sink - m_all): zero-value slot
    mov.f32 %f11, 0f3F800000;
    div.rn.f32 %f11, %f11, %f10;     // inv_l

    mul.lo.u32 %r24, %r0, %r2; // heads * hd
    mul.wide.u32 %rd4, %r8, %r24;
    mul.wide.u32 %rd5, %r7, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;  // out[t, h, 0]

    mov.u32 %r15, %r9;
L_afs_wr:
    setp.ge.u32 %p8, %r15, %r2;
    @%p8 bra L_afs_exit;
    mul.wide.u32 %rd13, %r15, 4;
    mov.u64 %rd14, sm_o;
    add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f25, [%rd14];
    ld.shared.f32 %f26, [%rd14 + 1024];
    mul.f32 %f27, %f25, %f1;
    fma.rn.f32 %f27, %f26, %f2, %f27;
    ld.shared.f32 %f25, [%rd14 + 2048];
    ld.shared.f32 %f26, [%rd14 + 3072];
    fma.rn.f32 %f27, %f25, %f3, %f27;
    fma.rn.f32 %f27, %f26, %f4, %f27;
    mul.f32 %f27, %f27, %f11;
    add.u64 %rd15, %rd4, %rd13;
    st.global.f32 [%rd15], %f27;
    add.u32 %r15, %r15, 128;
    bra L_afs_wr;

L_afs_exit:
    ret;
}
"#;

const PTX_EMBED_ARGMAX: &str = r#"
// =========================================================================
// GPU Embedding Lookup (reads tok_id from device u32 array `toks[t]`)
// fmt: 0=Q4_0, 1=Q4_K, 2=Q5_K, 3=Q6_K, 4=Q8_0, 5=F16, 6=BF16, 7=F32
// Grid: (ceil(hidden/128), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry embed_lookup(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_fmt,
    .param .f32 p_scale
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<26>;
    .reg .s32 %rs<4>;
    .reg .b16 %h<2>;
    .reg .f32 %f<10>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_toks];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_fmt];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 128, %r3; // col i
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_em_exit;

    mov.u32 %r4, %ctaid.y; // t
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.cv.u32 %r5, [%rd3]; // tok_id

    // Destination out[t*hidden + i]
    mul.wide.u32 %rd4, %r4, %r0;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd2, %rd4;

    setp.eq.u32 %p1, %r1, 7; @%p1 bra L_em_f32;
    setp.eq.u32 %p1, %r1, 5; @%p1 bra L_em_f16;
    setp.eq.u32 %p1, %r1, 6; @%p1 bra L_em_bf16;
    setp.eq.u32 %p1, %r1, 4; @%p1 bra L_em_q8_0;
    setp.eq.u32 %p1, %r1, 0; @%p1 bra L_em_q4_0;
    setp.eq.u32 %p1, %r1, 1; @%p1 bra L_em_q4_k;
    setp.eq.u32 %p1, %r1, 2; @%p1 bra L_em_q5_k;
    bra L_em_q6_k;

L_em_f32:
    mul.wide.u32 %rd6, %r5, %r0;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.f32 %f1, [%rd6];
    bra L_em_st;

L_em_f16:
    mul.wide.u32 %rd6, %r5, %r0;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    bra L_em_st;

L_em_bf16:
    mul.wide.u32 %rd6, %r5, %r0;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.u16 %r6, [%rd6];
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    bra L_em_st;

L_em_q8_0:
    shr.u32 %r6, %r0, 5;
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd6, %r5, %r7;
    shr.u32 %r8, %r2, 5;
    and.b32 %r9, %r2, 31;
    mul.wide.u32 %rd7, %r8, 34;
    add.u64 %rd6, %rd0, %rd6;
    add.u64 %rd6, %rd6, %rd7;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f2, %h0;
    add.u64 %rd6, %rd6, 2;
    cvt.u64.u32 %rd8, %r9;
    add.u64 %rd6, %rd6, %rd8;
    ld.global.s8 %rs0, [%rd6];
    cvt.rn.f32.s32 %f3, %rs0;
    mul.f32 %f1, %f2, %f3;
    bra L_em_st;

L_em_q4_0:
    shr.u32 %r6, %r0, 5;
    mul.lo.u32 %r7, %r6, 18;
    mul.wide.u32 %rd6, %r5, %r7;
    shr.u32 %r8, %r2, 5;
    and.b32 %r9, %r2, 31;
    mul.wide.u32 %rd7, %r8, 18;
    add.u64 %rd6, %rd0, %rd6;
    add.u64 %rd6, %rd6, %rd7;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f2, %h0;
    and.b32 %r10, %r9, 15;
    shr.u32 %r11, %r9, 4; // 0=lo, 1=hi
    add.u64 %rd6, %rd6, 2;
    cvt.u64.u32 %rd8, %r10;
    add.u64 %rd6, %rd6, %rd8;
    ld.global.u8 %r12, [%rd6];
    shl.b32 %r11, %r11, 2;
    shr.u32 %r12, %r12, %r11;
    and.b32 %r12, %r12, 15;
    sub.s32 %rs0, %r12, 8;
    cvt.rn.f32.s32 %f3, %rs0;
    mul.f32 %f1, %f2, %f3;
    bra L_em_st;

L_em_q4_k:
    shr.u32 %r6, %r0, 8;
    mul.lo.u32 %r7, %r6, 144;
    mul.wide.u32 %rd6, %r5, %r7;
    shr.u32 %r8, %r2, 8;
    and.b32 %r9, %r2, 255;
    mul.wide.u32 %rd7, %r8, 144;
    add.u64 %rd6, %rd0, %rd6;
    add.u64 %rd6, %rd6, %rd7;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f2, %h0;
    cvt.f32.f16 %f3, %h1;
    shr.u32 %r10, %r9, 5; // j = 0..7
    and.b32 %r11, %r9, 31; // lane = 0..31
    // Decode sc, m for sub-block j
    setp.lt.u32 %p2, %r10, 4;
    @!%p2 bra L_em_q4k_hi;
    add.u32 %r12, %r10, 4;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r13, [%rd8];
    and.b32 %r13, %r13, 63;
    add.u32 %r12, %r10, 8;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r14, [%rd8];
    and.b32 %r14, %r14, 63;
    bra L_em_q4k_q;
L_em_q4k_hi:
    add.u32 %r12, %r10, 8; // 12 + (j-4) = j + 8
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r15, [%rd8];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r16, [%rd8]; // 4 + (j-4) = j
    add.u32 %r12, %r10, 4;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r17, [%rd8]; // 8 + (j-4) = j+4
    and.b32 %r13, %r15, 15;
    and.b32 %r16, %r16, 192; shr.u32 %r16, %r16, 2; or.b32 %r13, %r13, %r16;
    shr.u32 %r14, %r15, 4;
    and.b32 %r17, %r17, 192; shr.u32 %r17, %r17, 2; or.b32 %r14, %r14, %r17;
L_em_q4k_q:
    shr.u32 %r18, %r10, 1; // g = j / 2
    and.b32 %r19, %r10, 1; // hi = j & 1
    shl.b32 %r18, %r18, 5;
    add.u32 %r18, %r18, %r11;
    add.u32 %r18, %r18, 16;
    cvt.u64.u32 %rd8, %r18; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r20, [%rd8];
    shl.b32 %r19, %r19, 2;
    shr.u32 %r20, %r20, %r19;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f4, %r13; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r14; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r20;
    mul.f32 %f1, %f4, %f6;
    sub.f32 %f1, %f1, %f5;
    bra L_em_st;

L_em_q5_k:
    shr.u32 %r6, %r0, 8;
    mul.lo.u32 %r7, %r6, 176;
    mul.wide.u32 %rd6, %r5, %r7;
    shr.u32 %r8, %r2, 8;
    and.b32 %r9, %r2, 255;
    mul.wide.u32 %rd7, %r8, 176;
    add.u64 %rd6, %rd0, %rd6;
    add.u64 %rd6, %rd6, %rd7;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f2, %h0;
    cvt.f32.f16 %f3, %h1;
    shr.u32 %r10, %r9, 5;
    and.b32 %r11, %r9, 31;
    setp.lt.u32 %p2, %r10, 4;
    @!%p2 bra L_em_q5k_hi;
    add.u32 %r12, %r10, 4;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r13, [%rd8];
    and.b32 %r13, %r13, 63;
    add.u32 %r12, %r10, 8;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r14, [%rd8];
    and.b32 %r14, %r14, 63;
    bra L_em_q5k_q;
L_em_q5k_hi:
    add.u32 %r12, %r10, 8;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r15, [%rd8];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r16, [%rd8];
    add.u32 %r12, %r10, 4;
    cvt.u64.u32 %rd8, %r12; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r17, [%rd8];
    and.b32 %r13, %r15, 15;
    and.b32 %r16, %r16, 192; shr.u32 %r16, %r16, 2; or.b32 %r13, %r13, %r16;
    shr.u32 %r14, %r15, 4;
    and.b32 %r17, %r17, 192; shr.u32 %r17, %r17, 2; or.b32 %r14, %r14, %r17;
L_em_q5k_q:
    shr.u32 %r18, %r10, 1;
    and.b32 %r19, %r10, 1;
    shl.b32 %r18, %r18, 5;
    add.u32 %r18, %r18, %r11;
    add.u32 %r18, %r18, 48;
    cvt.u64.u32 %rd8, %r18; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r20, [%rd8];
    shl.b32 %r19, %r19, 2;
    shr.u32 %r20, %r20, %r19;
    and.b32 %r20, %r20, 15;
    add.u32 %r21, %r11, 16;
    cvt.u64.u32 %rd8, %r21; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r22, [%rd8];
    shr.u32 %r22, %r22, %r10;
    and.b32 %r22, %r22, 1;
    shl.b32 %r22, %r22, 4;
    or.b32 %r20, %r20, %r22;
    cvt.rn.f32.u32 %f4, %r13; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r14; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r20;
    mul.f32 %f1, %f4, %f6;
    sub.f32 %f1, %f1, %f5;
    bra L_em_st;

L_em_q6_k:
    shr.u32 %r6, %r0, 8;
    mul.lo.u32 %r7, %r6, 210;
    mul.wide.u32 %rd6, %r5, %r7;
    shr.u32 %r8, %r2, 8;
    and.b32 %r9, %r2, 255;
    mul.wide.u32 %rd7, %r8, 210;
    add.u64 %rd6, %rd0, %rd6;
    add.u64 %rd6, %rd6, %rd7;
    ld.global.b16 %h0, [%rd6 + 208];
    cvt.f32.f16 %f2, %h0;
    shr.u32 %r10, %r9, 7; // half = 0..1
    and.b32 %r11, %r9, 127; // off_in_half = 0..127
    shr.u32 %r12, %r11, 5; // q_idx = 0..3
    and.b32 %r13, %r11, 31; // l = 0..31
    // ql index: half*64 + (q_idx & 1)*32 + l
    shl.b32 %r14, %r10, 6;
    and.b32 %r15, %r12, 1;
    shl.b32 %r15, %r15, 5;
    add.u32 %r14, %r14, %r15;
    add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd8, %r14; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r16, [%rd8];
    shr.u32 %r17, %r12, 1; // 0=lo4, 1=hi4
    shl.b32 %r17, %r17, 2;
    shr.u32 %r16, %r16, %r17;
    and.b32 %r16, %r16, 15;
    // qh index: 128 + half*32 + l, shift = q_idx * 2
    shl.b32 %r18, %r10, 5;
    add.u32 %r18, %r18, %r13;
    add.u32 %r18, %r18, 128;
    cvt.u64.u32 %rd8, %r18; add.u64 %rd8, %rd6, %rd8; ld.global.u8 %r19, [%rd8];
    shl.b32 %r20, %r12, 1;
    shr.u32 %r19, %r19, %r20;
    and.b32 %r19, %r19, 3;
    shl.b32 %r19, %r19, 4;
    or.b32 %r16, %r16, %r19;
    sub.s32 %rs0, %r16, 32;
    cvt.rn.f32.s32 %f3, %rs0;
    // scale index: 192 + half*8 + q_idx*2 + (l / 16)
    shl.b32 %r21, %r10, 3;
    shl.b32 %r22, %r12, 1;
    shr.u32 %r23, %r13, 4;
    add.u32 %r21, %r21, %r22;
    add.u32 %r21, %r21, %r23;
    add.u32 %r21, %r21, 192;
    cvt.u64.u32 %rd8, %r21; add.u64 %rd8, %rd6, %rd8; ld.global.s8 %rs1, [%rd8];
    cvt.rn.f32.s32 %f4, %rs1;
    mul.f32 %f1, %f2, %f4;
    mul.f32 %f1, %f1, %f3;

L_em_st:
    mul.f32 %f1, %f1, %f0;
    st.global.f32 [%rd4], %f1;
L_em_exit:
    ret;
}

// =========================================================================
// GPU Argmax (single-block 1024-thread reduction over vocab for each token t)
// Grid: (1, batch, 1), Block: (1024, 1, 1)
// Writes winning u32 token ID to out_ids[t]
// =========================================================================
.visible .entry argmax_f32(
    .param .u64 p_logits,
    .param .u64 p_out_ids,
    .param .u32 p_vocab
) {
    .shared .align 4 .f32 sm_v[32];
    .shared .align 4 .u32 sm_i[32];
    .reg .u64 %rd<8>;
    .reg .u32 %r<12>;
    .reg .f32 %f<8>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_out_ids];
    ld.param.u32 %r0, [p_vocab];

    mov.u32 %r1, %ctaid.y; // token t
    mov.u32 %r2, %tid.x;   // 0..1023
    mul.wide.u32 %rd2, %r1, %r0;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd0, %rd0, %rd2;

    mov.f32 %f0, 0fFF7FFFFF;
    mov.u32 %r3, 0;
    mov.u32 %r4, %r2;
L_am_loop:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_am_wred;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r3, %r4, %r3, %p1;
    add.u32 %r4, %r4, 1024;
    bra L_am_loop;

L_am_wred:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 8, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 4, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 2, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 1, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r3, %r5, %r3, %p1;

    and.b32 %r6, %r2, 31;
    shr.u32 %r7, %r2, 5;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 mul.wide.u32 %rd3, %r7, 4;
    @%p2 mov.u64 %rd5, sm_v; @%p2 add.u64 %rd5, %rd5, %rd3; @%p2 st.shared.f32 [%rd5], %f0;
    @%p2 mov.u64 %rd5, sm_i; @%p2 add.u64 %rd5, %rd5, %rd3; @%p2 st.shared.u32 [%rd5], %r3;
    bar.sync 0;

    setp.ne.u32 %p3, %r2, 0;
    @%p3 bra L_am_exit;
    ld.shared.f32 %f0, [sm_v];
    ld.shared.u32 %r3, [sm_i];
    mov.u32 %r8, 1;
L_am_fin:
    mul.wide.u32 %rd3, %r8, 4;
    mov.u64 %rd5, sm_v; add.u64 %rd5, %rd5, %rd3; ld.shared.f32 %f2, [%rd5];
    mov.u64 %rd6, sm_i; add.u64 %rd6, %rd6, %rd3; ld.shared.u32 %r5, [%rd6];
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;
    add.u32 %r8, %r8, 1;
    setp.lt.u32 %p4, %r8, 32;
    @%p4 bra L_am_fin;

    mul.wide.u32 %rd7, %r1, 4;
    add.u64 %rd7, %rd1, %rd7;
    st.global.u32 [%rd7], %r3;
L_am_exit:
    ret;
}

// =========================================================================
// GPU Argmax with CPU-exact tie-breaking (OPT5). Single-block 1024-thread
// reduction over vocab for each token t; writes (u32 idx, f32 val) pairs
// to out + 8t. The combine is the total order (value desc, index asc)
// over non-NaN candidates, which is exactly the CPU greedy scan's
// semantics (strict >, first index wins):
//   - per-thread state starts at the scan's phantom (-inf, 0): strict >
//     never fires for a -inf or NaN element, so an all--inf / all-NaN
//     row resolves to index 0 with value -inf, like the scan;
//   - a NaN partner never wins (both setp.gt and setp.eq are false);
//   - setp.eq.f32 treats -0.0 == +0.0 as equal, matching the CPU's IEEE
//     compare, so signed-zero ties also fall to the smaller index;
//   - values are only loaded and selected, never operated on, so the
//     winning value is bit-exact.
// Grid: (1, batch, 1), Block: (1024, 1, 1)
// =========================================================================
.visible .entry argmax_tie_f32(
    .param .u64 p_logits,
    .param .u64 p_out,
    .param .u32 p_vocab
) {
    .shared .align 4 .f32 sm_v[32];
    .shared .align 4 .u32 sm_i[32];
    .reg .u64 %rd<8>;
    .reg .u32 %r<12>;
    .reg .f32 %f<8>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_vocab];

    mov.u32 %r1, %ctaid.y; // token t
    mov.u32 %r2, %tid.x;   // 0..1023
    mul.wide.u32 %rd2, %r1, %r0;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd0, %rd0, %rd2;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r3, 0;
    mov.u32 %r4, %r2;
L_at_loop:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_at_wred;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r3, %r4, %r3, %p1;
    add.u32 %r4, %r4, 1024;
    bra L_at_loop;

L_at_wred:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    setp.eq.f32 %p2, %f2, %f0;
    setp.lt.u32 %p3, %r5, %r3;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 8, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    setp.eq.f32 %p2, %f2, %f0;
    setp.lt.u32 %p3, %r5, %r3;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 4, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    setp.eq.f32 %p2, %f2, %f0;
    setp.lt.u32 %p3, %r5, %r3;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 2, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    setp.eq.f32 %p2, %f2, %f0;
    setp.lt.u32 %p3, %r5, %r3;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;

    shfl.sync.bfly.b32 %f2, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r3, 1, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    setp.eq.f32 %p2, %f2, %f0;
    setp.lt.u32 %p3, %r5, %r3;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;

    and.b32 %r6, %r2, 31;
    shr.u32 %r7, %r2, 5;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 mul.wide.u32 %rd3, %r7, 4;
    @%p2 mov.u64 %rd5, sm_v; @%p2 add.u64 %rd5, %rd5, %rd3; @%p2 st.shared.f32 [%rd5], %f0;
    @%p2 mov.u64 %rd5, sm_i; @%p2 add.u64 %rd5, %rd5, %rd3; @%p2 st.shared.u32 [%rd5], %r3;
    bar.sync 0;

    setp.ne.u32 %p3, %r2, 0;
    @%p3 bra L_at_exit;
    ld.shared.f32 %f0, [sm_v];
    ld.shared.u32 %r3, [sm_i];
    mov.u32 %r8, 1;
L_at_fin:
    mul.wide.u32 %rd3, %r8, 4;
    mov.u64 %rd5, sm_v; add.u64 %rd5, %rd5, %rd3; ld.shared.f32 %f2, [%rd5];
    mov.u64 %rd6, sm_i; add.u64 %rd6, %rd6, %rd3; ld.shared.u32 %r5, [%rd6];
    setp.gt.f32 %p1, %f2, %f0;
    setp.eq.f32 %p2, %f2, %f0;
    setp.lt.u32 %p3, %r5, %r3;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r3, %r5, %r3, %p1;
    add.u32 %r8, %r8, 1;
    setp.lt.u32 %p4, %r8, 32;
    @%p4 bra L_at_fin;

    mul.wide.u32 %rd7, %r1, 8;
    add.u64 %rd7, %rd1, %rd7;
    st.global.u32 [%rd7], %r3;
    add.u64 %rd7, %rd7, 4;
    st.global.f32 [%rd7], %f0;
L_at_exit:
    ret;
}
"#;

const PTX_KV_OPS: &str = r#"
// =========================================================================
// Delta-RoPE KV Shift (in-place shift [src_start..src_start+count] -> [dst_start..])
// Applies inverse RoPE by `-delta` to K while copying V.
// Grid: (kvh, count, 1), Block: (128, 1, 1)
// Note: must be dispatched sequentially per shift or on non-overlapping copy;
// we shift from low dst_pos upwards so dst < src is safe within a slot, and
// run `grid.y = 1` per position OR copy to temp. For safety we launch with
// count positions when `dst_start + count <= src_start` or step by `delta`.
// =========================================================================
.visible .entry kv_shift_rope(
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_fr,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_rope_hf,
    .param .u32 p_rope_neox,
    .param .u32 p_src_pos,
    .param .u32 p_dst_pos,
    .param .u32 p_delta,
    .param .u32 p_kv_fmt
) {
    .shared .align 4 .f32 sk[256];
    .shared .align 4 .f32 sv[256];
    .reg .u64 %rd<16>;
    .reg .u32 %r<22>;
    .reg .s32 %rs0;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_kc];
    ld.param.u64 %rd1, [p_vc];
    ld.param.u64 %rd2, [p_fr];
    ld.param.u32 %r0, [p_kvh];
    ld.param.u32 %r1, [p_hd];
    ld.param.u32 %r2, [p_rope_hf];
    ld.param.u32 %r3, [p_rope_neox];
    ld.param.u32 %r4, [p_src_pos];
    ld.param.u32 %r5, [p_dst_pos];
    ld.param.u32 %r6, [p_delta];
    ld.param.u32 %r7, [p_kv_fmt];

    mov.u32 %r8, %ctaid.x;   // head h
    mov.u32 %r9, %ctaid.y;   // offset i
    mov.u32 %r10, %tid.x;    // 0..127
    add.u32 %r11, %r4, %r9;  // sp = src_pos + i
    add.u32 %r12, %r5, %r9;  // dp = dst_pos + i
    mul.lo.u32 %r13, %r0, %r1; // kv_dim

    // Compute src/dst base pointers
    setp.eq.u32 %p0, %r7, 0;
    setp.eq.u32 %p1, %r7, 1;
    @%p0 bra L_ks_p_f32;
    @%p1 bra L_ks_p_f16;
    // Q8_0
    shr.u32 %r14, %r13, 5; mul.lo.u32 %r14, %r14, 36; // slot_bytes
    shr.u32 %r15, %r1, 5;  mul.lo.u32 %r16, %r8, %r15; mul.wide.u32 %rd3, %r16, 36;
    bra L_ks_p_ok;
L_ks_p_f16:
    shl.b32 %r14, %r13, 1;
    mul.lo.u32 %r16, %r8, %r1; mul.wide.u32 %rd3, %r16, 2;
    bra L_ks_p_ok;
L_ks_p_f32:
    shl.b32 %r14, %r13, 2;
    mul.lo.u32 %r16, %r8, %r1; mul.wide.u32 %rd3, %r16, 4;
L_ks_p_ok:
    mul.wide.u32 %rd4, %r11, %r14; add.u64 %rd4, %rd4, %rd3; // src_off
    mul.wide.u32 %rd5, %r12, %r14; add.u64 %rd5, %rd5, %rd3; // dst_off
    add.u64 %rd6, %rd0, %rd4; // k_src
    add.u64 %rd7, %rd1, %rd4; // v_src
    add.u64 %rd8, %rd0, %rd5; // k_dst
    add.u64 %rd9, %rd1, %rd5; // v_dst

    // Load K and V into shared memory sk[], sv[]
    mov.u32 %r17, %r10;
L_ks_ld:
    setp.ge.u32 %p2, %r17, %r1;
    @%p2 bra L_ks_ld_done;
    @%p0 bra L_ks_ld_f32;
    @%p1 bra L_ks_ld_f16;
    shr.u32 %r18, %r17, 5;
    and.b32 %r19, %r17, 31;
    mul.wide.u32 %rd10, %r18, 36;
    add.u64 %rd11, %rd6, %rd10; ld.global.f32 %f0, [%rd11];
    add.u64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r19; add.u64 %rd11, %rd11, %rd12;
    ld.global.s8 %rs0, [%rd11]; cvt.rn.f32.s32 %f1, %rs0; mul.f32 %f0, %f0, %f1;
    add.u64 %rd11, %rd7, %rd10; ld.global.f32 %f2, [%rd11];
    add.u64 %rd11, %rd11, 4; add.u64 %rd11, %rd11, %rd12;
    ld.global.s8 %rs0, [%rd11]; cvt.rn.f32.s32 %f1, %rs0; mul.f32 %f2, %f2, %f1;
    bra L_ks_ld_sm;
L_ks_ld_f16:
    mul.wide.u32 %rd10, %r17, 2;
    add.u64 %rd11, %rd6, %rd10; ld.global.b16 %h0, [%rd11]; cvt.f32.f16 %f0, %h0;
    add.u64 %rd11, %rd7, %rd10; ld.global.b16 %h1, [%rd11]; cvt.f32.f16 %f2, %h1;
    bra L_ks_ld_sm;
L_ks_ld_f32:
    mul.wide.u32 %rd10, %r17, 4;
    add.u64 %rd11, %rd6, %rd10; ld.global.f32 %f0, [%rd11];
    add.u64 %rd11, %rd7, %rd10; ld.global.f32 %f2, [%rd11];
L_ks_ld_sm:
    mul.wide.u32 %rd10, %r17, 4;
    mov.u64 %rd11, sk; add.u64 %rd11, %rd11, %rd10; st.shared.f32 [%rd11], %f0;
    mov.u64 %rd11, sv; add.u64 %rd11, %rd11, %rd10; st.shared.f32 [%rd11], %f2;
    add.u32 %r17, %r17, 128;
    bra L_ks_ld;
L_ks_ld_done:
    bar.sync 0;

    // Apply inverse RoPE (-delta) to sk[]
    cvt.rn.f32.u32 %f3, %r6;
    neg.f32 %f3, %f3; // -float(delta)
    setp.ne.u32 %p3, %r3, 0;
    mov.u32 %r17, %r10;
L_ks_rope:
    setp.ge.u32 %p2, %r17, %r2;
    @%p2 bra L_ks_rdone;
    mul.wide.u32 %rd10, %r17, 4;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.f32 %f4, [%rd11];
    mul.f32 %f4, %f4, %f3;
    sin.approx.f32 %f5, %f4;
    cos.approx.f32 %f6, %f4;
    @!%p3 bra L_ks_ri;
    add.u32 %r18, %r17, %r2;
    mul.wide.u32 %rd12, %r17, 4;
    mul.wide.u32 %rd13, %r18, 4;
    mov.u64 %rd14, sk; add.u64 %rd12, %rd14, %rd12; add.u64 %rd13, %rd14, %rd13;
    bra L_ks_rrot;
L_ks_ri:
    shl.b32 %r18, %r17, 1;
    mul.wide.u32 %rd12, %r18, 4;
    mov.u64 %rd14, sk; add.u64 %rd12, %rd14, %rd12; add.u64 %rd13, %rd12, 4;
L_ks_rrot:
    ld.shared.f32 %f7, [%rd12];
    ld.shared.f32 %f8, [%rd13];
    mul.f32 %f9, %f7, %f6;
    mul.f32 %f10, %f8, %f5;
    sub.f32 %f9, %f9, %f10;
    mul.f32 %f11, %f7, %f5;
    fma.rn.f32 %f11, %f8, %f6, %f11;
    st.shared.f32 [%rd12], %f9;
    st.shared.f32 [%rd13], %f11;
    add.u32 %r17, %r17, 128;
    bra L_ks_rope;
L_ks_rdone:
    bar.sync 0;

    // Store sk[] and sv[] to k_dst, v_dst
    @%p0 bra L_ks_st_f32;
    @%p1 bra L_ks_st_f16;

    // Q8_0 store
    and.b32 %r19, %r10, 31;
    shr.u32 %r20, %r10, 5;
    shr.u32 %r21, %r1, 5;
    mov.u32 %r17, %r20;
L_ks_st_q8:
    setp.ge.u32 %p4, %r17, %r21;
    @%p4 bra L_ks_exit;
    shl.b32 %r18, %r17, 5; add.u32 %r18, %r18, %r19;
    mul.wide.u32 %rd10, %r18, 4;
    mov.u64 %rd11, sk; add.u64 %rd11, %rd11, %rd10; ld.shared.f32 %f0, [%rd11];
    mov.u64 %rd11, sv; add.u64 %rd11, %rd11, %rd10; ld.shared.f32 %f2, [%rd11];

    abs.f32 %f5, %f0;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    div.rn.f32 %f7, %f5, 0f42FE0000;
    setp.gt.f32 %p5, %f7, 0f00000000;
    selp.f32 %f8, %f7, 0f3F800000, %p5;
    div.rn.f32 %f9, %f0, %f8;
    @!%p5 mov.f32 %f9, 0f00000000;
    cvt.rni.s32.f32 %rs0, %f9; min.s32 %rs0, %rs0, 127; max.s32 %rs0, %rs0, -127;
    mul.wide.u32 %rd12, %r17, 36;
    add.u64 %rd13, %rd8, %rd12;
    setp.eq.u32 %p6, %r19, 0;
    @%p6 st.global.f32 [%rd13], %f7;
    add.u64 %rd13, %rd13, 4; cvt.u64.u32 %rd14, %r19; add.u64 %rd13, %rd13, %rd14;
    st.global.s8 [%rd13], %rs0;

    abs.f32 %f5, %f2;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    div.rn.f32 %f7, %f5, 0f42FE0000;
    setp.gt.f32 %p5, %f7, 0f00000000;
    selp.f32 %f8, %f7, 0f3F800000, %p5;
    div.rn.f32 %f9, %f2, %f8;
    @!%p5 mov.f32 %f9, 0f00000000;
    cvt.rni.s32.f32 %rs0, %f9; min.s32 %rs0, %rs0, 127; max.s32 %rs0, %rs0, -127;
    add.u64 %rd13, %rd9, %rd12;
    @%p6 st.global.f32 [%rd13], %f7;
    add.u64 %rd13, %rd13, 4; add.u64 %rd13, %rd13, %rd14;
    st.global.s8 [%rd13], %rs0;

    add.u32 %r17, %r17, 4;
    bra L_ks_st_q8;

L_ks_st_f16:
    mov.u32 %r17, %r10;
L_ks_f16_l:
    setp.ge.u32 %p4, %r17, %r1; @%p4 bra L_ks_exit;
    mul.wide.u32 %rd10, %r17, 4;
    mov.u64 %rd11, sk; add.u64 %rd11, %rd11, %rd10; ld.shared.f32 %f0, [%rd11];
    mov.u64 %rd11, sv; add.u64 %rd11, %rd11, %rd10; ld.shared.f32 %f2, [%rd11];
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f2;
    mul.wide.u32 %rd10, %r17, 2;
    add.u64 %rd11, %rd8, %rd10; st.global.b16 [%rd11], %h0;
    add.u64 %rd11, %rd9, %rd10; st.global.b16 [%rd11], %h1;
    add.u32 %r17, %r17, 128;
    bra L_ks_f16_l;

L_ks_st_f32:
    mov.u32 %r17, %r10;
L_ks_f32_l:
    setp.ge.u32 %p4, %r17, %r1; @%p4 bra L_ks_exit;
    mul.wide.u32 %rd10, %r17, 4;
    mov.u64 %rd11, sk; add.u64 %rd11, %rd11, %rd10; ld.shared.f32 %f0, [%rd11];
    mov.u64 %rd11, sv; add.u64 %rd11, %rd11, %rd10; ld.shared.f32 %f2, [%rd11];
    add.u64 %rd11, %rd8, %rd10; st.global.f32 [%rd11], %f0;
    add.u64 %rd11, %rd9, %rd10; st.global.f32 [%rd11], %f2;
    add.u32 %r17, %r17, 128;
    bra L_ks_f32_l;

L_ks_exit:
    ret;
}

// =========================================================================
// set_u32: writes a single u32 value to a device pointer on the Compute Engine
// (avoids WDDM Copy-Engine <-> Compute-Engine handoff before cuGraphLaunch)
// Grid: (1, 1, 1), Block: (1, 1, 1)
// =========================================================================
.visible .entry set_u32(
    .param .u64 p_dst,
    .param .u32 p_val
) {
    .reg .u64 %rd0;
    .reg .u32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u32 [%rd0], %r0;
    ret;
}
"#;

const PTX_MATVEC_MXFP4: &str = r#"
// =========================================================================
// MXFP4 Matvec (gpt-oss experts): 17 bytes per 32 elements
//   byte 0: E8M0 scale (ggml e8m0_to_fp32_half convention:
//           d = e < 2 ? bits(0x00200000 << e) : bits((e - 1) << 23))
//   bytes 1..17: packed E2M1 nibbles; elements 0..15 are the LOW
//           nibbles of bytes 0..15, elements 16..31 the HIGH nibbles.
// Same geometry/params as matvec_q8_0 (incl. the softcap tail):
// 1 warp = 1 output row, lane = 1 element per block.
// Grid: (ceil(out/4), batch, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_mxfp4(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<18>;
    .reg .f32 %f<10>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_mx_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd3, %r6, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd1, %rd1, %rd3;

    shr.u32 %r7, %r0, 5;       // nb = inn / 32
    mul.lo.u32 %r8, %r7, 17;   // row_bytes = nb * 17
    mul.wide.u32 %rd4, %r5, %r8;
    add.u64 %rd0, %rd0, %rd4;

    // This lane's byte index inside the block's qs area: lane for
    // lanes 0..15 (low nibble), lane - 16 for lanes 16..31 (high).
    setp.lt.u32 %p4, %r4, 16;
    sub.u32 %r11, %r4, 16;
    selp.u32 %r10, %r4, %r11, %p4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
L_mx_loop:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_mx_red;
    mul.wide.u32 %rd5, %r9, 17;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.u8 %r12, [%rd6];
    setp.lt.u32 %p2, %r12, 2;
    shl.b32 %r13, 2097152, %r12;
    sub.u32 %r14, %r12, 1;
    shl.b32 %r14, %r14, 23;
    selp.u32 %r13, %r13, %r14, %p2;
    mov.b32 %f1, %r13;
    add.u64 %rd7, %rd6, 1;
    cvt.u64.u32 %rd8, %r10;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.u8 %r15, [%rd7];
    @%p4 and.b32 %r15, %r15, 15;
    @!%p4 shr.u32 %r15, %r15, 4;
    // E2M1 table by arithmetic, in the tree's dequant_mxfp4_row
    // pairing: the table is PRE-DOUBLED {0,1,2,3,4,6,8,12} because
    // %f1 above is ggml's HALF scale. m = c & 1, e = (c >> 1) & 3,
    // sign = c & 8.
    and.b32 %r12, %r15, 1;
    shr.u32 %r13, %r15, 1;
    and.b32 %r13, %r13, 3;
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p3, %r12, 1;
    @%p3 mov.f32 %f2, 0f3F800000;
    mov.f32 %f3, 0f00000000;
    setp.eq.u32 %p3, %r13, 0;
    @%p3 mul.f32 %f3, %f2, 0f3F800000;
    setp.eq.u32 %p3, %r13, 1;
    @%p3 fma.rn.f32 %f3, %f2, 0f3F800000, 0f40000000;
    setp.eq.u32 %p3, %r13, 2;
    @%p3 fma.rn.f32 %f3, %f2, 0f40000000, 0f40800000;
    setp.eq.u32 %p3, %r13, 3;
    @%p3 fma.rn.f32 %f3, %f2, 0f40800000, 0f41000000;
    and.b32 %r14, %r15, 8;
    setp.ne.u32 %p3, %r14, 0;
    @%p3 neg.f32 %f3, %f3;
    mul.f32 %f3, %f3, %f1;
    shl.b32 %r16, %r9, 5;
    add.u32 %r16, %r16, %r4;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.f32 %f4, [%rd10];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u32 %r9, %r9, 1;
    bra L_mx_loop;
L_mx_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_mx_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_mx_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000;
    max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4;
    add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    mul.f32 %f0, %f5, %f9;
L_mx_st:
    mul.wide.u32 %rd8, %r6, %r1;
    cvt.u64.u32 %rd9, %r5;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_mx_exit:
    ret;
}
"#;

const PTX_SILU_MUL_OAI: &str = r#"
// =========================================================================
// Clamped SwigluOAI (gpt-oss expert activation):
//   x = min(g, 7); y = clamp(u, -7, 7); o = (x / (1 + exp(-1.702 x))) * (y + 1)
// Mirrors MSL_SMALL2's silu_mul_oai_g exactly (exp via ex2.approx, the
// codebase's softmax convention).
// Grid: (ceil(n/256), batch, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry silu_mul_oai_f32(
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u64 p_o,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<6>;
    .reg .f32 %f<6>;
    .reg .pred %p<3>;

    ld.param.u64 %rd0, [p_g];
    ld.param.u64 %rd1, [p_u];
    ld.param.u64 %rd2, [p_o];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.y;
    mul.lo.u32 %r1, %r1, %r0;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_oai_exit;
    add.u32 %r1, %r1, %r2;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f1, [%rd5];
    min.f32 %f0, %f0, 0f40E00000;
    max.f32 %f1, %f1, 0fC0E00000;
    min.f32 %f1, %f1, 0f40E00000;
    mul.f32 %f2, %f0, 0fBFD9DB23;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f2, %f0, %f2;
    add.f32 %f1, %f1, 0f3F800000;
    mul.f32 %f2, %f2, %f1;
    add.u64 %rd6, %rd2, %rd3;
    st.global.f32 [%rd6], %f2;
L_oai_exit:
    ret;
}
"#;

const PTX_MXFP4_GROUPED: &str = r#"
// =========================================================================
// OPT1 grouped/fused MXFP4 experts (CUDA analog of Metal B1):
// K1 gate+up: one warp = one output row of one slot. Gate and up
// accumulate in the same block walk, each in matvec_mxfp4's exact
// per-row order (blocks ascending, one element per lane, butterfly
// reduce), so both results are bit-identical to the plain matvecs;
// x is loaded once per element and shared by both accumulators.
// The bias adds replicate add_bias_f32 (a single add.f32) and the
// tail replicates silu_mul_oai_f32 instruction-for-instruction.
// Grid: (ceil(ff/4), k, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry mxfp4_grouped_gateup(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_x,
    .param .u64 p_ym,
    .param .u64 p_ids,
    .param .u64 p_bg,
    .param .u64 p_bu,
    .param .u32 p_inn,
    .param .u32 p_out
) {
    .reg .u64 %rd<20>;
    .reg .u32 %r<28>;
    .reg .f32 %f<12>;
    .reg .pred %p<9>;

    ld.param.u64 %rd0, [p_wg];
    ld.param.u64 %rd1, [p_wu];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_ym];
    ld.param.u64 %rd4, [p_ids];
    ld.param.u64 %rd5, [p_bg];
    ld.param.u64 %rd6, [p_bu];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_gu_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r17, [%rd7];

    shr.u32 %r7, %r0, 5;
    mul.lo.u32 %r8, %r7, 17;
    mul.wide.u32 %rd8, %r1, %r8;
    cvt.u64.u32 %rd9, %r17;
    mul.lo.u64 %rd9, %rd9, %rd8;
    mul.wide.u32 %rd10, %r5, %r8;
    add.u64 %rd0, %rd0, %rd9;
    add.u64 %rd0, %rd0, %rd10;
    add.u64 %rd1, %rd1, %rd9;
    add.u64 %rd1, %rd1, %rd10;

    setp.lt.u32 %p4, %r4, 16;
    sub.u32 %r11, %r4, 16;
    selp.u32 %r10, %r4, %r11, %p4;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r9, 0;
L_gu_loop:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_gu_red;
    mul.wide.u32 %rd11, %r9, 17;
    add.u64 %rd12, %rd0, %rd11;
    ld.global.u8 %r12, [%rd12];
    setp.lt.u32 %p2, %r12, 2;
    shl.b32 %r13, 2097152, %r12;
    sub.u32 %r14, %r12, 1;
    shl.b32 %r14, %r14, 23;
    selp.u32 %r13, %r13, %r14, %p2;
    mov.b32 %f1, %r13;
    add.u64 %rd13, %rd12, 1;
    cvt.u64.u32 %rd14, %r10;
    add.u64 %rd13, %rd13, %rd14;
    ld.global.u8 %r15, [%rd13];
    @%p4 and.b32 %r15, %r15, 15;
    @!%p4 shr.u32 %r15, %r15, 4;
    and.b32 %r12, %r15, 1;
    shr.u32 %r13, %r15, 1;
    and.b32 %r13, %r13, 3;
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p3, %r12, 1;
    @%p3 mov.f32 %f2, 0f3F800000;
    mov.f32 %f3, 0f00000000;
    setp.eq.u32 %p3, %r13, 0;
    @%p3 mul.f32 %f3, %f2, 0f3F800000;
    setp.eq.u32 %p3, %r13, 1;
    @%p3 fma.rn.f32 %f3, %f2, 0f3F800000, 0f40000000;
    setp.eq.u32 %p3, %r13, 2;
    @%p3 fma.rn.f32 %f3, %f2, 0f40000000, 0f40800000;
    setp.eq.u32 %p3, %r13, 3;
    @%p3 fma.rn.f32 %f3, %f2, 0f40800000, 0f41000000;
    and.b32 %r14, %r15, 8;
    setp.ne.u32 %p3, %r14, 0;
    @%p3 neg.f32 %f3, %f3;
    mul.f32 %f3, %f3, %f1;
    add.u64 %rd12, %rd1, %rd11;
    ld.global.u8 %r18, [%rd12];
    setp.lt.u32 %p2, %r18, 2;
    shl.b32 %r19, 2097152, %r18;
    sub.u32 %r20, %r18, 1;
    shl.b32 %r20, %r20, 23;
    selp.u32 %r19, %r19, %r20, %p2;
    mov.b32 %f6, %r19;
    add.u64 %rd13, %rd12, 1;
    cvt.u64.u32 %rd14, %r10;
    add.u64 %rd13, %rd13, %rd14;
    ld.global.u8 %r21, [%rd13];
    @%p4 and.b32 %r21, %r21, 15;
    @!%p4 shr.u32 %r21, %r21, 4;
    and.b32 %r18, %r21, 1;
    shr.u32 %r19, %r21, 1;
    and.b32 %r19, %r19, 3;
    mov.f32 %f7, 0f00000000;
    setp.eq.u32 %p3, %r18, 1;
    @%p3 mov.f32 %f7, 0f3F800000;
    mov.f32 %f8, 0f00000000;
    setp.eq.u32 %p3, %r19, 0;
    @%p3 mul.f32 %f8, %f7, 0f3F800000;
    setp.eq.u32 %p3, %r19, 1;
    @%p3 fma.rn.f32 %f8, %f7, 0f3F800000, 0f40000000;
    setp.eq.u32 %p3, %r19, 2;
    @%p3 fma.rn.f32 %f8, %f7, 0f40000000, 0f40800000;
    setp.eq.u32 %p3, %r19, 3;
    @%p3 fma.rn.f32 %f8, %f7, 0f40800000, 0f41000000;
    and.b32 %r20, %r21, 8;
    setp.ne.u32 %p3, %r20, 0;
    @%p3 neg.f32 %f8, %f8;
    mul.f32 %f8, %f8, %f6;
    shl.b32 %r16, %r9, 5;
    add.u32 %r16, %r16, %r4;
    mul.wide.u32 %rd15, %r16, 4;
    add.u64 %rd15, %rd2, %rd15;
    ld.global.f32 %f4, [%rd15];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    fma.rn.f32 %f5, %f8, %f4, %f5;
    add.u32 %r9, %r9, 1;
    bra L_gu_loop;
L_gu_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra L_gu_exit;
    setp.eq.u64 %p6, %rd5, 0;
    @%p6 bra L_gu_nb1;
    mul.wide.u32 %rd11, %r17, %r1;
    cvt.u64.u32 %rd12, %r5;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd5, %rd11;
    ld.global.f32 %f2, [%rd11];
    add.f32 %f0, %f0, %f2;
L_gu_nb1:
    setp.eq.u64 %p6, %rd6, 0;
    @%p6 bra L_gu_nb2;
    mul.wide.u32 %rd11, %r17, %r1;
    cvt.u64.u32 %rd12, %r5;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd6, %rd11;
    ld.global.f32 %f2, [%rd11];
    add.f32 %f5, %f5, %f2;
L_gu_nb2:
    min.f32 %f0, %f0, 0f40E00000;
    max.f32 %f5, %f5, 0fC0E00000;
    min.f32 %f5, %f5, 0f40E00000;
    mul.f32 %f2, %f0, 0fBFD9DB23;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f2, %f0, %f2;
    add.f32 %f5, %f5, 0f3F800000;
    mul.f32 %f2, %f2, %f5;
    mul.wide.u32 %rd11, %r6, %r1;
    cvt.u64.u32 %rd12, %r5;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f2;
L_gu_exit:
    ret;
}

// =========================================================================
// K2 grouped down: one warp = one output row of one slot, reading
// that slot's row of slot_m. Accumulation mirrors matvec_mxfp4
// exactly (bit-identical per row); the down bias add replicates
// add_bias_f32. Grid: (ceil(hidden/4), k, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry mxfp4_grouped_down(
    .param .u64 p_wd,
    .param .u64 p_xm,
    .param .u64 p_yo,
    .param .u64 p_ids,
    .param .u64 p_bd,
    .param .u32 p_inn,
    .param .u32 p_out
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<20>;
    .reg .f32 %f<10>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_wd];
    ld.param.u64 %rd1, [p_xm];
    ld.param.u64 %rd2, [p_yo];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_bd];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_gd_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.u32 %r17, [%rd5];

    mul.wide.u32 %rd6, %r6, %r0;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd1, %rd1, %rd6;

    shr.u32 %r7, %r0, 5;
    mul.lo.u32 %r8, %r7, 17;
    mul.wide.u32 %rd7, %r1, %r8;
    cvt.u64.u32 %rd8, %r17;
    mul.lo.u64 %rd8, %rd8, %rd7;
    mul.wide.u32 %rd9, %r5, %r8;
    add.u64 %rd0, %rd0, %rd8;
    add.u64 %rd0, %rd0, %rd9;

    setp.lt.u32 %p4, %r4, 16;
    sub.u32 %r11, %r4, 16;
    selp.u32 %r10, %r4, %r11, %p4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
L_gd_loop:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra L_gd_red;
    mul.wide.u32 %rd10, %r9, 17;
    add.u64 %rd11, %rd0, %rd10;
    ld.global.u8 %r12, [%rd11];
    setp.lt.u32 %p2, %r12, 2;
    shl.b32 %r13, 2097152, %r12;
    sub.u32 %r14, %r12, 1;
    shl.b32 %r14, %r14, 23;
    selp.u32 %r13, %r13, %r14, %p2;
    mov.b32 %f1, %r13;
    add.u64 %rd12, %rd11, 1;
    cvt.u64.u32 %rd13, %r10;
    add.u64 %rd12, %rd12, %rd13;
    ld.global.u8 %r15, [%rd12];
    @%p4 and.b32 %r15, %r15, 15;
    @!%p4 shr.u32 %r15, %r15, 4;
    and.b32 %r12, %r15, 1;
    shr.u32 %r13, %r15, 1;
    and.b32 %r13, %r13, 3;
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p3, %r12, 1;
    @%p3 mov.f32 %f2, 0f3F800000;
    mov.f32 %f3, 0f00000000;
    setp.eq.u32 %p3, %r13, 0;
    @%p3 mul.f32 %f3, %f2, 0f3F800000;
    setp.eq.u32 %p3, %r13, 1;
    @%p3 fma.rn.f32 %f3, %f2, 0f3F800000, 0f40000000;
    setp.eq.u32 %p3, %r13, 2;
    @%p3 fma.rn.f32 %f3, %f2, 0f40000000, 0f40800000;
    setp.eq.u32 %p3, %r13, 3;
    @%p3 fma.rn.f32 %f3, %f2, 0f40800000, 0f41000000;
    and.b32 %r14, %r15, 8;
    setp.ne.u32 %p3, %r14, 0;
    @%p3 neg.f32 %f3, %f3;
    mul.f32 %f3, %f3, %f1;
    shl.b32 %r16, %r9, 5;
    add.u32 %r16, %r16, %r4;
    mul.wide.u32 %rd14, %r16, 4;
    add.u64 %rd14, %rd1, %rd14;
    ld.global.f32 %f4, [%rd14];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u32 %r9, %r9, 1;
    bra L_gd_loop;
L_gd_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra L_gd_exit;
    setp.eq.u64 %p6, %rd4, 0;
    @%p6 bra L_gd_nb;
    mul.wide.u32 %rd10, %r17, %r1;
    cvt.u64.u32 %rd11, %r5;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd4, %rd10;
    ld.global.f32 %f2, [%rd10];
    add.f32 %f0, %f0, %f2;
L_gd_nb:
    mul.wide.u32 %rd10, %r6, %r1;
    cvt.u64.u32 %rd11, %r5;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
L_gd_exit:
    ret;
}

// =========================================================================
// K3 combine: acc[i] = sum_s w_s * slot_o[s][i] in ascending slot
// order, starting from 0 - the exact Zero + Fma(adds_f32) sequence
// of the generic path (fma.rn per slot), so the result is
// bit-identical. Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry moe_combine_f32(
    .param .u64 p_o,
    .param .u64 p_w,
    .param .u64 p_acc,
    .param .u32 p_n,
    .param .u32 p_k
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<10>;
    .reg .f32 %f<4>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_o];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_acc];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_cb_exit;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r4, 0;
L_cb_loop:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_cb_st;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r4, %r0;
    cvt.u64.u32 %rd6, %r2;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f0, %f2, %f1, %f0;
    add.u32 %r4, %r4, 1;
    bra L_cb_loop;
L_cb_st:
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd3, %rd2, %rd3;
    st.global.f32 [%rd3], %f0;
L_cb_exit:
    ret;
}
"#;

const PTX_MOE_ROUTE: &str = r#"
// =========================================================================
// MoE router logits (OPT3), split in two kernels so ptxas
// cannot contract the multiply into the add: the CPU router
// rounds every product before adding (separate mul/add), and a
// fused fma on the GPU side shifts most logits by ~1 ulp --
// enough to flip this model's knife-edge greedy generations
// (measured: 80% of logits off by 1 ulp class, max rel 8e-3 on
// near-zero logits). Kernel 1 computes pure products (nothing
// to contract), kernel 2 sums them in the CPU's exact ascending
// order (nothing to contract), so the logits are bitwise the
// CPU's. The softmax/top-k stays on the CPU (the literal
// route_topk over these logits), which keeps the selection
// weights bitwise -- PTX's ex2.approx cannot reproduce the CPU
// expf's rounding, and the full-GPU variant of this router
// diverged on the byte-identical gate for exactly that reason
// (see RAZER-GPTOSS-OPT3.md).
// Products grid: (n_expert, ceil(hidden/256)), block 256.
// Sum grid: (1, 1, 1), block (n_expert, 1, 1).
// =========================================================================
.visible .entry moe_route_products(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_prod,
    .param .u32 p_hidden,
    .param .u32 p_nexp
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<6>;
    .reg .f32 %f<3>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_prod];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_nexp];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    mul.lo.u32 %r5, %r3, 256;
    add.u32 %r4, %r4, %r5;
    setp.ge.u32 %p0, %r2, %r1;
    setp.ge.u32 %p1, %r4, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_rp_done;
    mul.wide.u32 %rd3, %r2, %r0;
    cvt.u64.u32 %rd4, %r4;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    mul.f32 %f0, %f0, %f1;
    add.u64 %rd7, %rd2, %rd3;
    st.global.f32 [%rd7], %f0;
L_rp_done:
    ret;
}

.visible .entry moe_route_sum(
    .param .u64 p_prod,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_nexp
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<6>;
    .reg .f32 %f<13>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_prod];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_nexp];

    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_rs_done;
    mul.wide.u32 %rd4, %r2, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, 0;
    // Chunked main loop: prefetch 8 products, then add them in
    // strictly ascending order -- the adds are the CPU's exact
    // sequence; only the loads run ahead.
    setp.lt.u32 %p3, %r0, 8;
    @%p3 bra L_rs_rem;
    add.u32 %r4, %r0, -8;
L_rs_chunk:
    setp.gt.u32 %p1, %r3, %r4;
    @%p1 bra L_rs_rem;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f4, [%rd6];
    ld.global.f32 %f5, [%rd6+4];
    ld.global.f32 %f6, [%rd6+8];
    ld.global.f32 %f7, [%rd6+12];
    ld.global.f32 %f8, [%rd6+16];
    ld.global.f32 %f9, [%rd6+20];
    ld.global.f32 %f10, [%rd6+24];
    ld.global.f32 %f11, [%rd6+28];
    add.f32 %f1, %f1, %f4;
    add.f32 %f1, %f1, %f5;
    add.f32 %f1, %f1, %f6;
    add.f32 %f1, %f1, %f7;
    add.f32 %f1, %f1, %f8;
    add.f32 %f1, %f1, %f9;
    add.f32 %f1, %f1, %f10;
    add.f32 %f1, %f1, %f11;
    add.u32 %r3, %r3, 8;
    bra L_rs_chunk;
L_rs_rem:
    setp.ge.u32 %p1, %r3, %r0;
    @%p1 bra L_rs_sum_done;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    add.u32 %r3, %r3, 1;
    bra L_rs_rem;
L_rs_sum_done:
    setp.eq.u64 %p2, %rd1, 0;
    @%p2 bra L_rs_nobias;
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
L_rs_nobias:
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
L_rs_done:
    ret;
}
"#;

const PTX_MXFP4_GROUPED_LUT: &str = r#"
// =========================================================================
// OPT2 LUT-decode grouped MXFP4 experts: identical geometry and
// accumulation order to PTX_MXFP4_GROUPED (bit-identical by
// construction); the arithmetic E2M1 decode chain is replaced by a
// shared-memory LUT staged once per CTA (16 entries, bank =
// index, same-index lanes broadcast). The *pf variants unroll the
// block walk x2 and issue both blocks' loads before either
// decode; per-accumulator FMA order stays strictly ascending.
// =========================================================================

.visible .entry mxfp4_grouped_gateup_lut(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_x,
    .param .u64 p_ym,
    .param .u64 p_ids,
    .param .u64 p_bg,
    .param .u64 p_bu,
    .param .u32 p_inn,
    .param .u32 p_out
) {
    .shared .align 4 .f32 lutgl[16];
    .reg .u64 %rd<24>;
    .reg .u32 %r<64>;
    .reg .f32 %f<20>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_wg];
    ld.param.u64 %rd1, [p_wu];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_ym];
    ld.param.u64 %rd4, [p_ids];
    ld.param.u64 %rd5, [p_bg];
    ld.param.u64 %rd6, [p_bu];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];

    // E2M1 LUT init + barrier BEFORE any early exit, so every
    // thread of the CTA reaches bar.sync.

    mov.u64 %rd18, lutgl;
    mov.u32 %r20, %tid.x;
    setp.lt.u32 %p8, %r20, 16;
    and.b32 %r21, %r20, 1;
    shr.u32 %r22, %r20, 1;
    and.b32 %r22, %r22, 3;
    add.u32 %r23, %r22, 127;
    shl.b32 %r23, %r23, 23;
    shl.b32 %r24, %r21, 22;
    or.b32 %r23, %r23, %r24;
    setp.eq.u32 %p9, %r21, 1;
    selp.u32 %r25, 1065353216, 0, %p9;
    setp.eq.u32 %p9, %r22, 0;
    selp.u32 %r23, %r25, %r23, %p9;
    and.b32 %r26, %r20, 8;
    shl.b32 %r26, %r26, 28;
    or.b32 %r23, %r23, %r26;
    mov.b32 %f10, %r23;
    shl.b32 %r27, %r20, 2;
    cvt.u64.u32 %rd19, %r27;
    add.u64 %rd19, %rd18, %rd19;
    @%p8 st.shared.f32 [%rd19], %f10;
    bar.sync 0;

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra Lgl_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r17, [%rd7];

    shr.u32 %r7, %r0, 5;
    mul.lo.u32 %r8, %r7, 17;
    mul.wide.u32 %rd8, %r1, %r8;
    cvt.u64.u32 %rd9, %r17;
    mul.lo.u64 %rd9, %rd9, %rd8;
    mul.wide.u32 %rd10, %r5, %r8;
    add.u64 %rd0, %rd0, %rd9;
    add.u64 %rd0, %rd0, %rd10;
    add.u64 %rd1, %rd1, %rd9;
    add.u64 %rd1, %rd1, %rd10;

    setp.lt.u32 %p4, %r4, 16;
    sub.u32 %r11, %r4, 16;
    selp.u32 %r10, %r4, %r11, %p4;

    // Running pointers: gate scale %rd12, gate qs %rd13,
    // up scale %rd14, up qs %rd15, x %rd16.
    mov.u64 %rd12, %rd0;
    cvt.u64.u32 %rd17, %r10;
    add.u64 %rd13, %rd0, %rd17;
    add.u64 %rd13, %rd13, 1;
    mov.u64 %rd14, %rd1;
    add.u64 %rd15, %rd1, %rd17;
    add.u64 %rd15, %rd15, 1;
    mul.wide.u32 %rd16, %r4, 4;
    add.u64 %rd16, %rd2, %rd16;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r9, 0;

Lgl_loop:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra Lgl_red;
    ld.global.u8 %r36, [%rd12];

    setp.lt.u32 %p2, %r36, 2;
    shl.b32 %r34, 2097152, %r36;
    sub.u32 %r35, %r36, 1;
    shl.b32 %r35, %r35, 23;
    selp.u32 %r34, %r34, %r35, %p2;
    mov.b32 %f1, %r34;
    ld.global.u8 %r37, [%rd13];

    @%p4 and.b32 %r31, %r37, 15;
    @!%p4 shr.u32 %r31, %r37, 4;
    shl.b32 %r32, %r31, 2;
    cvt.u64.u32 %rd19, %r32;
    add.u64 %rd19, %rd18, %rd19;
    ld.shared.f32 %f3, [%rd19];
    mul.f32 %f3, %f3, %f1;
    ld.global.u8 %r38, [%rd14];

    setp.lt.u32 %p2, %r38, 2;
    shl.b32 %r34, 2097152, %r38;
    sub.u32 %r35, %r38, 1;
    shl.b32 %r35, %r35, 23;
    selp.u32 %r34, %r34, %r35, %p2;
    mov.b32 %f6, %r34;
    ld.global.u8 %r39, [%rd15];

    @%p4 and.b32 %r31, %r39, 15;
    @!%p4 shr.u32 %r31, %r39, 4;
    shl.b32 %r32, %r31, 2;
    cvt.u64.u32 %rd19, %r32;
    add.u64 %rd19, %rd18, %rd19;
    ld.shared.f32 %f8, [%rd19];
    mul.f32 %f8, %f8, %f6;
    ld.global.f32 %f4, [%rd16];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    fma.rn.f32 %f5, %f8, %f4, %f5;
    add.u64 %rd12, %rd12, 17;
    add.u64 %rd13, %rd13, 17;
    add.u64 %rd14, %rd14, 17;
    add.u64 %rd15, %rd15, 17;
    add.u64 %rd16, %rd16, 128;
    add.u32 %r9, %r9, 1;
    bra Lgl_loop;

Lgl_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  add.f32 %f5, %f5, %f6;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra Lgl_exit;
    setp.eq.u64 %p6, %rd5, 0;
    @%p6 bra Lgl_nb1;
    mul.wide.u32 %rd11, %r17, %r1;
    cvt.u64.u32 %rd12, %r5;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd5, %rd11;
    ld.global.f32 %f2, [%rd11];
    add.f32 %f0, %f0, %f2;
Lgl_nb1:
    setp.eq.u64 %p6, %rd6, 0;
    @%p6 bra Lgl_nb2;
    mul.wide.u32 %rd11, %r17, %r1;
    cvt.u64.u32 %rd12, %r5;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd6, %rd11;
    ld.global.f32 %f2, [%rd11];
    add.f32 %f5, %f5, %f2;
Lgl_nb2:
    min.f32 %f0, %f0, 0f40E00000;
    max.f32 %f5, %f5, 0fC0E00000;
    min.f32 %f5, %f5, 0f40E00000;
    mul.f32 %f2, %f0, 0fBFD9DB23;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f2, %f0, %f2;
    add.f32 %f5, %f5, 0f3F800000;
    mul.f32 %f2, %f2, %f5;
    mul.wide.u32 %rd11, %r6, %r1;
    cvt.u64.u32 %rd12, %r5;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f2;
Lgl_exit:
    ret;
}

.visible .entry mxfp4_grouped_down_lut(
    .param .u64 p_wd,
    .param .u64 p_xm,
    .param .u64 p_yo,
    .param .u64 p_ids,
    .param .u64 p_bd,
    .param .u32 p_inn,
    .param .u32 p_out
) {
    .shared .align 4 .f32 lutdl[16];
    .reg .u64 %rd<20>;
    .reg .u32 %r<64>;
    .reg .f32 %f<20>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_wd];
    ld.param.u64 %rd1, [p_xm];
    ld.param.u64 %rd2, [p_yo];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_bd];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];


    mov.u64 %rd18, lutdl;
    mov.u32 %r20, %tid.x;
    setp.lt.u32 %p8, %r20, 16;
    and.b32 %r21, %r20, 1;
    shr.u32 %r22, %r20, 1;
    and.b32 %r22, %r22, 3;
    add.u32 %r23, %r22, 127;
    shl.b32 %r23, %r23, 23;
    shl.b32 %r24, %r21, 22;
    or.b32 %r23, %r23, %r24;
    setp.eq.u32 %p9, %r21, 1;
    selp.u32 %r25, 1065353216, 0, %p9;
    setp.eq.u32 %p9, %r22, 0;
    selp.u32 %r23, %r25, %r23, %p9;
    and.b32 %r26, %r20, 8;
    shl.b32 %r26, %r26, 28;
    or.b32 %r23, %r23, %r26;
    mov.b32 %f10, %r23;
    shl.b32 %r27, %r20, 2;
    cvt.u64.u32 %rd19, %r27;
    add.u64 %rd19, %rd18, %rd19;
    @%p8 st.shared.f32 [%rd19], %f10;
    bar.sync 0;

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra Ldl_exit;

    mov.u32 %r6, %ctaid.y;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.u32 %r17, [%rd5];

    mul.wide.u32 %rd6, %r6, %r0;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd1, %rd1, %rd6;

    shr.u32 %r7, %r0, 5;
    mul.lo.u32 %r8, %r7, 17;
    mul.wide.u32 %rd7, %r1, %r8;
    cvt.u64.u32 %rd8, %r17;
    mul.lo.u64 %rd8, %rd8, %rd7;
    mul.wide.u32 %rd9, %r5, %r8;
    add.u64 %rd0, %rd0, %rd8;
    add.u64 %rd0, %rd0, %rd9;

    setp.lt.u32 %p4, %r4, 16;
    sub.u32 %r11, %r4, 16;
    selp.u32 %r10, %r4, %r11, %p4;

    // Running pointers: down scale %rd12, down qs %rd13, xm %rd14.
    mov.u64 %rd12, %rd0;
    cvt.u64.u32 %rd15, %r10;
    add.u64 %rd13, %rd0, %rd15;
    add.u64 %rd13, %rd13, 1;
    mul.wide.u32 %rd14, %r4, 4;
    add.u64 %rd14, %rd1, %rd14;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;

Ldl_loop:
    setp.ge.u32 %p1, %r9, %r7;
    @%p1 bra Ldl_red;
    ld.global.u8 %r36, [%rd12];

    setp.lt.u32 %p2, %r36, 2;
    shl.b32 %r34, 2097152, %r36;
    sub.u32 %r35, %r36, 1;
    shl.b32 %r35, %r35, 23;
    selp.u32 %r34, %r34, %r35, %p2;
    mov.b32 %f1, %r34;
    ld.global.u8 %r37, [%rd13];

    @%p4 and.b32 %r31, %r37, 15;
    @!%p4 shr.u32 %r31, %r37, 4;
    shl.b32 %r32, %r31, 2;
    cvt.u64.u32 %rd19, %r32;
    add.u64 %rd19, %rd18, %rd19;
    ld.shared.f32 %f3, [%rd19];
    mul.f32 %f3, %f3, %f1;
    ld.global.f32 %f4, [%rd14];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u64 %rd12, %rd12, 17;
    add.u64 %rd13, %rd13, 17;
    add.u64 %rd14, %rd14, 128;
    add.u32 %r9, %r9, 1;
    bra Ldl_loop;

Ldl_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra Ldl_exit;
    setp.eq.u64 %p6, %rd4, 0;
    @%p6 bra Ldl_nb;
    mul.wide.u32 %rd10, %r17, %r1;
    cvt.u64.u32 %rd11, %r5;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd4, %rd10;
    ld.global.f32 %f2, [%rd10];
    add.f32 %f0, %f0, %f2;
Ldl_nb:
    mul.wide.u32 %rd10, %r6, %r1;
    cvt.u64.u32 %rd11, %r5;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
Ldl_exit:
    ret;
}

"#;

const PTX_C2_PREFILL: &str = r#"
// =========================================================================
// C2 (2026-12-05): batched MoE prefill for gpt-oss on CUDA.
//  - moe_route_products_b / moe_route_sum_b: OPT3 route kernels
//    generalized to a batch of rows (grid.z / grid.x = row). The
//    arithmetic is unchanged: pure products, then a strictly
//    ascending sequential sum, so logits stay bitwise-equal to
//    the CPU router (same proof as OPT3).
//  - gather_rows_b: grouped-row gather pgx[r] = bh[pidx[r]].
//  - mxfp4_grouped_gemm: tiled SIMT grouped GEMM over MXFP4
//    expert stacks. Tile 16 rows x 128 cols x 32 K; weights are
//    dequantized into shared memory once per tile (the grouped
//    rows of one expert share the tile), X tile likewise. MXFP4
//    decode arithmetic (E2M1 LUT x e8m0 half-scale) is copied
//    from the grouped decode kernels verbatim.
//  - moe_combine_b: bacc[t] += sum_s scale[t,s] * pgo[slot[t,s]].
// =========================================================================

.visible .entry moe_route_products_b(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_prod,
    .param .u32 p_hidden,
    .param .u32 p_nexp
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<9>;
    .reg .f32 %f<3>;
    .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_prod];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_nexp];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.z;
    mov.u32 %r4, %ctaid.y;
    mul.lo.u32 %r4, %r4, 256;
    mov.u32 %r8, %tid.x;
    add.u32 %r4, %r4, %r8;
    setp.ge.u32 %p0, %r2, %r1;
    setp.ge.u32 %p1, %r4, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_rpb_done;
    mul.lo.u32 %r5, %r2, %r0;
    add.u32 %r5, %r5, %r4;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.lo.u32 %r6, %r3, %r0;
    add.u32 %r6, %r6, %r4;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    mul.f32 %f0, %f0, %f1;
    mul.lo.u32 %r7, %r3, %r1;
    add.u32 %r7, %r7, %r2;
    mul.lo.u32 %r7, %r7, %r0;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.f32 [%rd8], %f0;
L_rpb_done:
    ret;
}

.visible .entry moe_route_sum_b(
    .param .u64 p_prod,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_nexp
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<7>;
    .reg .f32 %f<13>;
    .reg .pred %p<5>;
    ld.param.u64 %rd0, [p_prod];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_nexp];
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_rsb_done;
    mul.lo.u32 %r5, %r6, %r1;
    add.u32 %r5, %r5, %r2;
    mul.wide.u32 %rd4, %r5, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, 0;
    setp.lt.u32 %p3, %r0, 8;
    @%p3 bra L_rsb_rem;
    add.u32 %r4, %r0, -8;
L_rsb_chunk:
    setp.gt.u32 %p1, %r3, %r4;
    @%p1 bra L_rsb_rem;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f4, [%rd6];
    ld.global.f32 %f5, [%rd6+4];
    ld.global.f32 %f6, [%rd6+8];
    ld.global.f32 %f7, [%rd6+12];
    ld.global.f32 %f8, [%rd6+16];
    ld.global.f32 %f9, [%rd6+20];
    ld.global.f32 %f10, [%rd6+24];
    ld.global.f32 %f11, [%rd6+28];
    add.f32 %f1, %f1, %f4;
    add.f32 %f1, %f1, %f5;
    add.f32 %f1, %f1, %f6;
    add.f32 %f1, %f1, %f7;
    add.f32 %f1, %f1, %f8;
    add.f32 %f1, %f1, %f9;
    add.f32 %f1, %f1, %f10;
    add.f32 %f1, %f1, %f11;
    add.u32 %r3, %r3, 8;
    bra L_rsb_chunk;
L_rsb_rem:
    setp.ge.u32 %p1, %r3, %r0;
    @%p1 bra L_rsb_sum_done;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    add.u32 %r3, %r3, 1;
    bra L_rsb_rem;
L_rsb_sum_done:
    setp.eq.u64 %p2, %rd1, 0;
    @%p2 bra L_rsb_nobias;
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
L_rsb_nobias:
    mul.lo.u32 %r5, %r6, %r1;
    add.u32 %r5, %r5, %r2;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
L_rsb_done:
    ret;
}

.visible .entry gather_rows_b(
    .param .u64 p_src,
    .param .u64 p_idx,
    .param .u64 p_dst,
    .param .u32 p_hidden
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<7>;
    .reg .f32 %f<2>;
    .reg .pred %p<1>;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_idx];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r0, [p_hidden];
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    mul.lo.u32 %r2, %r2, 256;
    mov.u32 %r6, %tid.x;
    add.u32 %r2, %r2, %r6;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_grb_done;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r3, [%rd3];
    mul.lo.u32 %r4, %r3, %r0;
    add.u32 %r4, %r4, %r2;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];
    mul.lo.u32 %r5, %r1, %r0;
    add.u32 %r5, %r5, %r2;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd2, %rd6;
    st.global.f32 [%rd7], %f0;
L_grb_done:
    ret;
}

.visible .entry add_bias_rows(
    .param .u64 p_y,
    .param .u64 p_bias,
    .param .u64 p_eid,
    .param .u32 p_out
) {
    .reg .u64 %rd<10>;
    .reg .u32 %r<8>;
    .reg .f32 %f<3>;
    .reg .pred %p<1>;
    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_eid];
    ld.param.u32 %r0, [p_out];
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    mul.lo.u32 %r2, %r2, 256;
    mov.u32 %r6, %tid.x;
    add.u32 %r2, %r2, %r6;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_abr_done;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd3, %rd2, %rd3;
    ld.global.u32 %r3, [%rd3];
    mul.lo.u32 %r4, %r1, %r0;
    add.u32 %r4, %r4, %r2;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];
    mul.lo.u32 %r5, %r3, %r0;
    add.u32 %r5, %r5, %r2;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];
    add.f32 %f0, %f0, %f1;
    st.global.f32 [%rd5], %f0;
L_abr_done:
    ret;
}

.visible .entry moe_combine_b(
    .param .u64 p_go,
    .param .u64 p_slotrow,
    .param .u64 p_scales,
    .param .u64 p_acc,
    .param .u32 p_hidden,
    .param .u32 p_k
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<9>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_go];
    ld.param.u64 %rd1, [p_slotrow];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_acc];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_k];
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %ctaid.x;
    mul.lo.u32 %r3, %r3, 256;
    mov.u32 %r8, %tid.x;
    add.u32 %r3, %r3, %r8;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_mcb_done;
    mul.lo.u32 %r4, %r2, %r1;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r5, 0;
L_mcb_loop:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_mcb_store;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.u32 %r7, [%rd5];
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f1, [%rd6];
    mul.lo.u32 %r7, %r7, %r0;
    add.u32 %r7, %r7, %r3;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd0, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r5, %r5, 1;
    bra L_mcb_loop;
L_mcb_store:
    mul.lo.u32 %r4, %r2, %r0;
    add.u32 %r4, %r4, %r3;
    mul.wide.u32 %rd9, %r4, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f3, [%rd10];
    add.f32 %f0, %f3, %f0;
    st.global.f32 [%rd10], %f0;
L_mcb_done:
    ret;
}

.visible .entry mxfp4_grouped_gemm(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_groups,
    .param .u64 p_bias,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_ngroups
) {
    .shared .align 4 .f32 c2lut[16];
    .shared .align 4 .f32 c2sx[528];
    .shared .align 4 .f32 c2sw[4224];
    .reg .u64 %rd<32>;
    .reg .u32 %r<48>;
    .reg .f32 %f<40>;
    .reg .pred %p<12>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_groups];
    ld.param.u64 %rd4, [p_bias];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_ngroups];
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u64 %rd10, c2lut;
    setp.lt.u32 %p8, %r3, 16;
    and.b32 %r20, %r3, 1;
    shr.u32 %r21, %r3, 1;
    and.b32 %r21, %r21, 3;
    add.u32 %r22, %r21, 127;
    shl.b32 %r22, %r22, 23;
    shl.b32 %r23, %r20, 22;
    or.b32 %r22, %r22, %r23;
    setp.eq.u32 %p9, %r20, 1;
    selp.u32 %r24, 1065353216, 0, %p9;
    setp.eq.u32 %p9, %r21, 0;
    selp.u32 %r22, %r24, %r22, %p9;
    and.b32 %r25, %r3, 8;
    shl.b32 %r25, %r25, 28;
    or.b32 %r22, %r22, %r25;
    mov.b32 %f0, %r22;
    shl.b32 %r26, %r3, 2;
    cvt.u64.u32 %rd11, %r26;
    add.u64 %rd11, %rd10, %rd11;
    @%p8 st.shared.f32 [%rd11], %f0;
    bar.sync 0;
    mov.u32 %r6, 0;
    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
    mov.u32 %r9, 0;
    mov.u32 %r10, 0;
L_c2_scan:
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra L_c2_exit;
    mul.wide.u32 %rd12, %r7, 12;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.u32 %r11, [%rd12];
    ld.global.u32 %r12, [%rd12+4];
    ld.global.u32 %r13, [%rd12+8];
    add.u32 %r14, %r13, 15;
    shr.u32 %r14, %r14, 4;
    add.u32 %r15, %r6, %r14;
    setp.lt.u32 %p1, %r5, %r15;
    @!%p1 bra L_c2_scan_next;
    mov.u32 %r8, %r11;
    sub.u32 %r16, %r5, %r6;
    shl.b32 %r17, %r16, 4;
    add.u32 %r9, %r12, %r17;
    sub.u32 %r10, %r13, %r17;
    min.u32 %r10, %r10, 16;
    bra L_c2_found;
L_c2_scan_next:
    mov.u32 %r6, %r15;
    add.u32 %r7, %r7, 1;
    bra L_c2_scan;
L_c2_found:
    shr.u32 %r17, %r0, 5;
    mul.lo.u32 %r18, %r17, 17;
    mul.lo.u32 %r19, %r1, %r18;
    mul.wide.u32 %rd13, %r8, %r19;
    add.u64 %rd14, %rd0, %rd13;
    shl.b32 %r20, %r4, 7;
    shr.u32 %r21, %r3, 5;
    and.b32 %r22, %r3, 31;
    shl.b32 %r23, %r21, 2;
    shl.b32 %r24, %r22, 2;
    mul.lo.u32 %r43, %r23, 132;
    cvt.u64.u32 %rd22, %r43;
    mov.u64 %rd24, c2sx;
    add.u64 %rd22, %rd24, %rd22;
    mul.lo.u32 %r43, %r24, 132;
    cvt.u64.u32 %rd23, %r43;
    mov.u64 %rd24, c2sw;
    add.u64 %rd23, %rd24, %rd23;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.f32 %f25, 0f00000000;
    mov.f32 %f26, 0f00000000;
    mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000;
    mov.f32 %f29, 0f00000000;
    mov.f32 %f30, 0f00000000;
    mov.f32 %f31, 0f00000000;
    mov.f32 %f32, 0f00000000;
    mov.f32 %f33, 0f00000000;
    mov.f32 %f34, 0f00000000;
    mov.f32 %f35, 0f00000000;
    mov.u32 %r25, 0;
L_c2_kloop:
    setp.ge.u32 %p2, %r25, %r17;
    @%p2 bra L_c2_epi;
    mov.u32 %r26, %r3;
    mov.u32 %r27, 0;
L_c2_wload:
    setp.ge.u32 %p3, %r27, 32;
    @%p3 bra L_c2_wload_done;
    shr.u32 %r28, %r26, 5;
    and.b32 %r29, %r26, 31;
    add.u32 %r30, %r20, %r28;
    mov.f32 %f1, 0f00000000;
    setp.ge.u32 %p4, %r30, %r1;
    @%p4 bra L_c2_wstore;
    mul.wide.u32 %rd15, %r30, %r18;
    add.u64 %rd15, %rd14, %rd15;
    mul.lo.u32 %r31, %r25, 17;
    cvt.u64.u32 %rd16, %r31;
    add.u64 %rd15, %rd15, %rd16;
    ld.global.u8 %r32, [%rd15];
    and.b32 %r33, %r29, 15;
    cvt.u64.u32 %rd17, %r33;
    add.u64 %rd17, %rd15, %rd17;
    ld.global.u8 %r34, [%rd17+1];
    shr.u32 %r35, %r29, 4;
    setp.eq.u32 %p5, %r35, 0;
    and.b32 %r36, %r34, 15;
    shr.u32 %r37, %r34, 4;
    selp.u32 %r36, %r36, %r37, %p5;
    setp.lt.u32 %p6, %r32, 2;
    shl.b32 %r38, 2097152, %r32;
    sub.u32 %r39, %r32, 1;
    shl.b32 %r39, %r39, 23;
    selp.u32 %r38, %r38, %r39, %p6;
    mov.b32 %f1, %r38;
    shl.b32 %r40, %r36, 2;
    cvt.u64.u32 %rd18, %r40;
    add.u64 %rd18, %rd10, %rd18;
    ld.shared.f32 %f2, [%rd18];
    mul.f32 %f1, %f2, %f1;
L_c2_wstore:
    mul.lo.u32 %r41, %r28, 33;
    add.u32 %r41, %r41, %r29;
    shl.b32 %r41, %r41, 2;
    cvt.u64.u32 %rd19, %r41;
    mov.u64 %rd20, c2sw;
    add.u64 %rd19, %rd20, %rd19;
    st.shared.f32 [%rd19], %f1;
    add.u32 %r26, %r26, 128;
    add.u32 %r27, %r27, 1;
    bra L_c2_wload;
L_c2_wload_done:
    mov.u32 %r26, %r3;
    mov.u32 %r27, 0;
L_c2_xload:
    setp.ge.u32 %p3, %r27, 4;
    @%p3 bra L_c2_xload_done;
    shr.u32 %r28, %r26, 5;
    and.b32 %r29, %r26, 31;
    mov.f32 %f1, 0f00000000;
    setp.ge.u32 %p4, %r28, %r10;
    @%p4 bra L_c2_xstore;
    add.u32 %r30, %r9, %r28;
    mul.lo.u32 %r30, %r30, %r0;
    shl.b32 %r31, %r25, 5;
    add.u32 %r30, %r30, %r31;
    add.u32 %r30, %r30, %r29;
    mul.wide.u32 %rd15, %r30, 4;
    add.u64 %rd15, %rd1, %rd15;
    ld.global.f32 %f1, [%rd15];
L_c2_xstore:
    mul.lo.u32 %r41, %r28, 33;
    add.u32 %r41, %r41, %r29;
    shl.b32 %r41, %r41, 2;
    cvt.u64.u32 %rd19, %r41;
    mov.u64 %rd21, c2sx;
    add.u64 %rd19, %rd21, %rd19;
    st.shared.f32 [%rd19], %f1;
    add.u32 %r26, %r26, 128;
    add.u32 %r27, %r27, 1;
    bra L_c2_xload;
L_c2_xload_done:
    bar.sync 0;
    mov.u32 %r26, 0;
L_c2_eloop:
    setp.ge.u32 %p3, %r26, 32;
    @%p3 bra L_c2_edone;
    shl.b32 %r42, %r26, 2;
    cvt.u64.u32 %rd28, %r42;
    add.u64 %rd24, %rd22, %rd28;
    ld.shared.f32 %f10, [%rd24];
    ld.shared.f32 %f11, [%rd24+132];
    ld.shared.f32 %f12, [%rd24+264];
    ld.shared.f32 %f13, [%rd24+396];
    add.u64 %rd25, %rd23, %rd28;
    ld.shared.f32 %f14, [%rd25];
    ld.shared.f32 %f15, [%rd25+132];
    ld.shared.f32 %f16, [%rd25+264];
    ld.shared.f32 %f17, [%rd25+396];
    fma.rn.f32 %f20, %f10, %f14, %f20;
    fma.rn.f32 %f21, %f10, %f15, %f21;
    fma.rn.f32 %f22, %f10, %f16, %f22;
    fma.rn.f32 %f23, %f10, %f17, %f23;
    fma.rn.f32 %f24, %f11, %f14, %f24;
    fma.rn.f32 %f25, %f11, %f15, %f25;
    fma.rn.f32 %f26, %f11, %f16, %f26;
    fma.rn.f32 %f27, %f11, %f17, %f27;
    fma.rn.f32 %f28, %f12, %f14, %f28;
    fma.rn.f32 %f29, %f12, %f15, %f29;
    fma.rn.f32 %f30, %f12, %f16, %f30;
    fma.rn.f32 %f31, %f12, %f17, %f31;
    fma.rn.f32 %f32, %f13, %f14, %f32;
    fma.rn.f32 %f33, %f13, %f15, %f33;
    fma.rn.f32 %f34, %f13, %f16, %f34;
    fma.rn.f32 %f35, %f13, %f17, %f35;
    add.u32 %r26, %r26, 1;
    bra L_c2_eloop;
L_c2_edone:
    bar.sync 0;
    add.u32 %r25, %r25, 1;
    bra L_c2_kloop;
L_c2_epi:
    add.u32 %r43, %r23, 0;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_00;
    add.u32 %r44, %r20, %r24;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_00;
    mov.f32 %f37, %f20;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_00;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_00:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_00:
    add.u32 %r43, %r23, 0;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_01;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 1;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_01;
    mov.f32 %f37, %f21;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_01;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_01:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_01:
    add.u32 %r43, %r23, 0;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_02;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 2;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_02;
    mov.f32 %f37, %f22;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_02;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_02:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_02:
    add.u32 %r43, %r23, 0;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_03;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 3;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_03;
    mov.f32 %f37, %f23;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_03;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_03:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_03:
    add.u32 %r43, %r23, 1;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_10;
    add.u32 %r44, %r20, %r24;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_10;
    mov.f32 %f37, %f24;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_10;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_10:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_10:
    add.u32 %r43, %r23, 1;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_11;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 1;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_11;
    mov.f32 %f37, %f25;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_11;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_11:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_11:
    add.u32 %r43, %r23, 1;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_12;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 2;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_12;
    mov.f32 %f37, %f26;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_12;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_12:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_12:
    add.u32 %r43, %r23, 1;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_13;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 3;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_13;
    mov.f32 %f37, %f27;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_13;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_13:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_13:
    add.u32 %r43, %r23, 2;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_20;
    add.u32 %r44, %r20, %r24;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_20;
    mov.f32 %f37, %f28;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_20;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_20:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_20:
    add.u32 %r43, %r23, 2;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_21;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 1;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_21;
    mov.f32 %f37, %f29;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_21;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_21:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_21:
    add.u32 %r43, %r23, 2;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_22;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 2;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_22;
    mov.f32 %f37, %f30;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_22;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_22:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_22:
    add.u32 %r43, %r23, 2;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_23;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 3;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_23;
    mov.f32 %f37, %f31;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_23;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_23:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_23:
    add.u32 %r43, %r23, 3;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_30;
    add.u32 %r44, %r20, %r24;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_30;
    mov.f32 %f37, %f32;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_30;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_30:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_30:
    add.u32 %r43, %r23, 3;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_31;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 1;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_31;
    mov.f32 %f37, %f33;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_31;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_31:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_31:
    add.u32 %r43, %r23, 3;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_32;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 2;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_32;
    mov.f32 %f37, %f34;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_32;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_32:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_32:
    add.u32 %r43, %r23, 3;
    setp.ge.u32 %p3, %r43, %r10;
    @%p3 bra L_c2_es_33;
    add.u32 %r44, %r20, %r24;
    add.u32 %r44, %r44, 3;
    setp.ge.u32 %p4, %r44, %r1;
    @%p4 bra L_c2_es_33;
    mov.f32 %f37, %f35;
    setp.eq.u64 %p5, %rd4, 0;
    @%p5 bra L_c2_enb_33;
    mul.lo.u32 %r45, %r8, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd4, %rd26;
    ld.global.f32 %f36, [%rd27];
    add.f32 %f37, %f37, %f36;
L_c2_enb_33:
    add.u32 %r45, %r9, %r43;
    mul.lo.u32 %r45, %r45, %r1;
    add.u32 %r45, %r45, %r44;
    mul.wide.u32 %rd26, %r45, 4;
    add.u64 %rd27, %rd2, %rd26;
    st.global.f32 [%rd27], %f37;
L_c2_es_33:
L_c2_exit:
    ret;
}
"#;

