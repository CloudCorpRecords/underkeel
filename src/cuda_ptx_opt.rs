//! High-performance Keel CUDA PTX 7.0 kernels:
//! 1. Split-K FlashDecoding (`attn_splitk_p1_hd128`, `attn_splitk_p1_any`, `attn_splitk_p2`)
//!    — saturates all 58 SMs on RTX 3080 Ti across long contexts (`d=512..32K`) and supports
//!    `hd <= 512` (including Gemma-4 global `hd=512`).
//! 2. Vectorized 128-bit `Q4_K` (`ld.global.u32` + `ld.global.v4.f32`, zero inner branches),
//!    `Q8_0` (4 blocks/warp/iter, `ld.global.u32` + `v4.f32`), and `Q4_0` (8 blocks/warp/iter)
//!    decode kernels.
//! 3. 4-token register-tiled prefill kernels (`matvec_q4_k_b4`, `matvec_q8_0_b4`,
//!    `matvec_q4_0_b4`, `matvec_q6_k_b4`) — 4x less VRAM weight traffic during prompt prefill.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub const PTX_OPT_KERNELS: &str = r#"
// =========================================================================
// Split-K FlashDecoding Pass 1 (Fast register-only path for hd <= 128)
// Grid: (heads, num_splits, 1), Block: (128, 1, 1)  [4 warps/split]
// Scratch layout per (head, split):
//   idx = h * num_splits + s
//   scratch_m[idx], scratch_l[idx], scratch_o[idx * hd + 0..hd]
// =========================================================================
.visible .entry attn_splitk_p1_hd128(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_sm,
    .param .u64 p_sl,
    .param .u64 p_so,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .u32 p_nsplits,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 sq[128];
    .shared .align 4 .f32 sm_m[4];
    .shared .align 4 .f32 sm_l[4];
    .shared .align 4 .f32 sm_o[512]; // 4 * 128

    .reg .u64 %rd<19>;
    .reg .u32 %r<26>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<8>;
    .reg .f32 %f<36>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_sm];
    ld.param.u64 %rd4, [p_sl];
    ld.param.u64 %rd5, [p_so];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_kv_fmt];
    ld.param.u32 %r6, [p_nsplits];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;    // head h
    mov.u32 %r8, %ctaid.y;    // split s
    mov.u32 %r9, %tid.x;      // 0..127
    shr.u32 %r10, %r9, 5;     // warp 0..3
    and.b32 %r11, %r9, 31;    // lane 0..31

    // kv_head = h * kvh / heads
    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;

    // start_p = (win > 0 && pos + 1 > win) ? (pos + 1 - win) : 0
    add.u32 %r13, %r3, 1;     // end_all = pos + 1
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_sk1_sp;
    setp.le.u32 %p0, %r13, %r4;
    @%p0 bra L_sk1_sp;
    sub.u32 %r14, %r13, %r4;
L_sk1_sp:
    sub.u32 %r15, %r13, %r14; // total_len
    // chunk = (total_len + nsplits - 1) / nsplits
    add.u32 %r16, %r15, %r6;
    sub.u32 %r16, %r16, 1;
    div.u32 %r16, %r16, %r6;
    mul.lo.u32 %r17, %r8, %r16;
    add.u32 %r17, %r14, %r17; // split_start
    add.u32 %r18, %r17, %r16;
    min.u32 %r18, %r18, %r13; // split_end

    // Load q[h, 0..hd] into shared sq[]
    mul.wide.u32 %rd6, %r7, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    setp.lt.u32 %p0, %r9, %r2;
    @%p0 mul.wide.u32 %rd7, %r9, 4;
    @%p0 add.u64 %rd8, %rd6, %rd7;
    @%p0 ld.global.f32 %f1, [%rd8];
    @%p0 mov.u64 %rd9, sq;
    @%p0 add.u64 %rd9, %rd9, %rd7;
    @%p0 st.shared.f32 [%rd9], %f1;
    bar.sync 0;

    // Load q for this lane into registers: q0 (%f16), q1 (%f17), q2 (%f18), q3 (%f19)
    shr.u32 %r19, %r2, 5;     // nchunks = hd / 32 (2 for hd=64, 4 for hd=128)
    mul.wide.u32 %rd7, %r11, 4;
    mov.u64 %rd9, sq;
    add.u64 %rd9, %rd9, %rd7;
    ld.shared.f32 %f16, [%rd9];
    setp.gt.u32 %p7, %r19, 1;
    @%p7 ld.shared.f32 %f17, [%rd9 + 128];
    setp.gt.u32 %p8, %r19, 2;
    @%p8 ld.shared.f32 %f18, [%rd9 + 256];
    setp.gt.u32 %p9, %r19, 3;
    @%p9 ld.shared.f32 %f19, [%rd9 + 384];

    // Online softmax accumulators: m (%f20), l (%f21), acc0..3 (%f12..%f15)
    mov.f32 %f20, 0fFF7FFFFF;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;

    mul.lo.u32 %r20, %r1, %r2; // kv_dim
    setp.eq.u32 %p3, %r5, 0;   // F32
    setp.eq.u32 %p4, %r5, 1;   // F16
    @%p3 bra L_sk1_sf32;
    @%p4 bra L_sk1_sf16;
    shr.u32 %r21, %r20, 5; mul.lo.u32 %r21, %r21, 36;
    mul.lo.u32 %r22, %r12, %r19; mul.wide.u32 %rd10, %r22, 36;
    bra L_sk1_linit;
L_sk1_sf16:
    shl.b32 %r21, %r20, 1;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 2;
    bra L_sk1_linit;
L_sk1_sf32:
    shl.b32 %r21, %r20, 2;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 4;

L_sk1_linit:
    add.u32 %r23, %r17, %r10; // p = split_start + warp
L_sk1_ploop:
    setp.ge.u32 %p5, %r23, %r18;
    @%p5 bra L_sk1_merge;

    mul.wide.u32 %rd11, %r23, %r21;
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; // k_ptr
    add.u64 %rd13, %rd2, %rd11; // v_ptr

    // Unrolled K dot product + overlapped V prefetch (hd = 64 or 128, zero inner loop!)
    @%p3 bra L_sk1_k_f32;
    @%p4 bra L_sk1_k_f16;
    // Q8_0 K + V overlapped non-blocking loads into distinct registers!
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd16, %rd13, 4; add.u64 %rd16, %rd16, %rd14;
    ld.global.nc.f32 %f28, [%rd12];        ld.global.nc.s8 %rs0, [%rd15];
    @%p7 ld.global.nc.f32 %f29, [%rd12 + 36];  @%p7 ld.global.nc.s8 %rs1, [%rd15 + 36];
    @%p8 ld.global.nc.f32 %f30, [%rd12 + 72];  @%p8 ld.global.nc.s8 %rs2, [%rd15 + 72];
    @%p9 ld.global.nc.f32 %f31, [%rd12 + 108]; @%p9 ld.global.nc.s8 %rs3, [%rd15 + 108];
    ld.global.nc.f32 %f32, [%rd13];        ld.global.nc.s8 %rs4, [%rd16];
    @%p7 ld.global.nc.f32 %f33, [%rd13 + 36];  @%p7 ld.global.nc.s8 %rs5, [%rd16 + 36];
    @%p8 ld.global.nc.f32 %f34, [%rd13 + 72];  @%p8 ld.global.nc.s8 %rs6, [%rd16 + 72];
    @%p9 ld.global.nc.f32 %f35, [%rd13 + 108]; @%p9 ld.global.nc.s8 %rs7, [%rd16 + 108];
    cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f28, %f3; mul.f32 %f1, %f16, %f2;
    @%p7 cvt.rn.f32.s32 %f3, %rs1; @%p7 mul.f32 %f2, %f29, %f3; @%p7 fma.rn.f32 %f1, %f17, %f2, %f1;
    @%p8 cvt.rn.f32.s32 %f3, %rs2; @%p8 mul.f32 %f2, %f30, %f3; @%p8 fma.rn.f32 %f1, %f18, %f2, %f1;
    @%p9 cvt.rn.f32.s32 %f3, %rs3; @%p9 mul.f32 %f2, %f31, %f3; @%p9 fma.rn.f32 %f1, %f19, %f2, %f1;
    bra L_sk1_kred;
L_sk1_k_f16:
    mul.wide.u32 %rd14, %r11, 2; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.b16 %h0, [%rd15];
    @%p7 ld.global.nc.b16 %h1, [%rd15 + 64];
    @%p8 ld.global.nc.b16 %h2, [%rd15 + 128];
    @%p9 ld.global.nc.b16 %h3, [%rd15 + 192];
    ld.global.nc.b16 %h4, [%rd16];
    @%p7 ld.global.nc.b16 %h5, [%rd16 + 64];
    @%p8 ld.global.nc.b16 %h6, [%rd16 + 128];
    @%p9 ld.global.nc.b16 %h7, [%rd16 + 192];
    cvt.f32.f16 %f2, %h0; mul.f32 %f1, %f16, %f2;
    @%p7 cvt.f32.f16 %f2, %h1; @%p7 fma.rn.f32 %f1, %f17, %f2, %f1;
    @%p8 cvt.f32.f16 %f2, %h2; @%p8 fma.rn.f32 %f1, %f18, %f2, %f1;
    @%p9 cvt.f32.f16 %f2, %h3; @%p9 fma.rn.f32 %f1, %f19, %f2, %f1;
    bra L_sk1_kred;
L_sk1_k_f32:
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.f32 %f28, [%rd15];
    @%p7 ld.global.nc.f32 %f29, [%rd15 + 128];
    @%p8 ld.global.nc.f32 %f30, [%rd15 + 256];
    @%p9 ld.global.nc.f32 %f31, [%rd15 + 384];
    ld.global.nc.f32 %f32, [%rd16];
    @%p7 ld.global.nc.f32 %f33, [%rd16 + 128];
    @%p8 ld.global.nc.f32 %f34, [%rd16 + 256];
    @%p9 ld.global.nc.f32 %f35, [%rd16 + 384];
    mul.f32 %f1, %f16, %f28;
    @%p7 fma.rn.f32 %f1, %f17, %f29, %f1;
    @%p8 fma.rn.f32 %f1, %f18, %f30, %f1;
    @%p9 fma.rn.f32 %f1, %f19, %f31, %f1;

L_sk1_kred:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;

    max.f32 %f22, %f20, %f1;
    sub.f32 %f23, %f20, %f22; mul.f32 %f23, %f23, 0f3FB8AA3B; ex2.approx.f32 %f23, %f23;
    sub.f32 %f24, %f1, %f22;  mul.f32 %f24, %f24, 0f3FB8AA3B; ex2.approx.f32 %f24, %f24;
    mov.f32 %f20, %f22;
    fma.rn.f32 %f21, %f21, %f23, %f24;

    // Unrolled V accumulate (already prefetched into registers!)
    mul.f32 %f12, %f12, %f23;
    @%p7 mul.f32 %f13, %f13, %f23;
    @%p8 mul.f32 %f14, %f14, %f23;
    @%p9 mul.f32 %f15, %f15, %f23;

    @%p3 bra L_sk1_v_f32;
    @%p4 bra L_sk1_v_f16;
    cvt.rn.f32.s32 %f3, %rs4; mul.f32 %f2, %f32, %f3; fma.rn.f32 %f12, %f2, %f24, %f12;
    @%p7 cvt.rn.f32.s32 %f3, %rs5; @%p7 mul.f32 %f2, %f33, %f3; @%p7 fma.rn.f32 %f13, %f2, %f24, %f13;
    @%p8 cvt.rn.f32.s32 %f3, %rs6; @%p8 mul.f32 %f2, %f34, %f3; @%p8 fma.rn.f32 %f14, %f2, %f24, %f14;
    @%p9 cvt.rn.f32.s32 %f3, %rs7; @%p9 mul.f32 %f2, %f35, %f3; @%p9 fma.rn.f32 %f15, %f2, %f24, %f15;
    bra L_sk1_next;
L_sk1_v_f16:
    cvt.f32.f16 %f2, %h4; fma.rn.f32 %f12, %f2, %f24, %f12;
    @%p7 cvt.f32.f16 %f2, %h5; @%p7 fma.rn.f32 %f13, %f2, %f24, %f13;
    @%p8 cvt.f32.f16 %f2, %h6; @%p8 fma.rn.f32 %f14, %f2, %f24, %f14;
    @%p9 cvt.f32.f16 %f2, %h7; @%p9 fma.rn.f32 %f15, %f2, %f24, %f15;
    bra L_sk1_next;
L_sk1_v_f32:
    fma.rn.f32 %f12, %f32, %f24, %f12;
    @%p7 fma.rn.f32 %f13, %f33, %f24, %f13;
    @%p8 fma.rn.f32 %f14, %f34, %f24, %f14;
    @%p9 fma.rn.f32 %f15, %f35, %f24, %f15;

L_sk1_next:
    add.u32 %r23, %r23, 4;
    bra L_sk1_ploop;

L_sk1_merge:
    setp.eq.u32 %p6, %r11, 0;
    @%p6 mul.wide.u32 %rd14, %r10, 4;
    @%p6 mov.u64 %rd15, sm_m; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f20;
    @%p6 mov.u64 %rd15, sm_l; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f21;

    mul.lo.u32 %r24, %r10, 128;
    mov.u64 %rd15, sm_o;
    mul.wide.u32 %rd14, %r24, 4; add.u64 %rd15, %rd15, %rd14;
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f12;
    @%p7 st.shared.f32 [%rd15 + 128], %f13;
    @%p8 st.shared.f32 [%rd15 + 256], %f14;
    @%p9 st.shared.f32 [%rd15 + 384], %f15;
    bar.sync 0;

    // Merge 4 warps into split result (m_s, l_s, o_s[0..hd])
    ld.shared.f32 %f1, [sm_m];
    ld.shared.f32 %f2, [sm_m + 4];
    ld.shared.f32 %f3, [sm_m + 8];
    ld.shared.f32 %f4, [sm_m + 12];
    max.f32 %f5, %f1, %f2;
    max.f32 %f6, %f3, %f4;
    max.f32 %f5, %f5, %f6; // m_s

    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1;
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;

    ld.shared.f32 %f6, [sm_l];
    ld.shared.f32 %f7, [sm_l + 4];
    ld.shared.f32 %f8, [sm_l + 8];
    ld.shared.f32 %f9, [sm_l + 12];
    mul.f32 %f10, %f6, %f1;
    fma.rn.f32 %f10, %f7, %f2, %f10;
    fma.rn.f32 %f10, %f8, %f3, %f10;
    fma.rn.f32 %f10, %f9, %f4, %f10; // l_s

    // idx = h * nsplits + s
    mad.lo.u32 %r25, %r7, %r6, %r8;
    setp.eq.u32 %p6, %r9, 0;
    @%p6 mul.wide.u32 %rd14, %r25, 4;
    @%p6 add.u64 %rd15, %rd3, %rd14; @%p6 st.global.f32 [%rd15], %f5;
    @%p6 add.u64 %rd15, %rd4, %rd14; @%p6 st.global.f32 [%rd15], %f10;

    setp.ge.u32 %p6, %r9, %r2;
    @%p6 bra L_sk1_exit;
    mul.wide.u32 %rd14, %r9, 4;
    mov.u64 %rd15, sm_o; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f25, [%rd15];
    ld.shared.f32 %f26, [%rd15 + 512];
    mul.f32 %f27, %f25, %f1;
    fma.rn.f32 %f27, %f26, %f2, %f27;
    ld.shared.f32 %f25, [%rd15 + 1024];
    ld.shared.f32 %f26, [%rd15 + 1536];
    fma.rn.f32 %f27, %f25, %f3, %f27;
    fma.rn.f32 %f27, %f26, %f4, %f27;

    mul.wide.u32 %rd16, %r25, %r2;
    cvt.u64.u32 %rd17, %r9;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd5, %rd16;
    st.global.f32 [%rd16], %f27;
L_sk1_exit:
    ret;
}

// =========================================================================
// Split-K FlashDecoding Pass 2 (Merge num_splits -> out[h, 0..hd], hd <= 512)
// Grid: (heads, 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry attn_splitk_p2(
    .param .u64 p_sm,
    .param .u64 p_sl,
    .param .u64 p_so,
    .param .u64 p_out,
    .param .u32 p_hd,
    .param .u32 p_nsplits
) {
    .shared .align 4 .f32 w_exp[16];
    .shared .align 4 .f32 inv_l_sm[1];
    .reg .u64 %rd<12>;
    .reg .u32 %r<10>;
    .reg .f32 %f<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_sm];
    ld.param.u64 %rd1, [p_sl];
    ld.param.u64 %rd2, [p_so];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_hd];
    ld.param.u32 %r1, [p_nsplits];

    mov.u32 %r2, %ctaid.x;   // head h
    mov.u32 %r3, %tid.x;     // 0..127
    mul.lo.u32 %r4, %r2, %r1; // base_idx = h * nsplits

    // Thread 0 computes m_all, w_exp[s] = exp(m_s - m_all), and inv_l
    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra L_sk2_wait;
    mov.f32 %f0, 0fFF7FFFFF; // m_all
    mov.u32 %r5, 0;
L_sk2_max:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_sk2_sum;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f1, [%rd5];
    max.f32 %f0, %f0, %f1;
    add.u32 %r5, %r5, 1;
    bra L_sk2_max;
L_sk2_sum:
    mov.f32 %f2, 0f00000000; // l_all
    mov.u32 %r5, 0;
L_sk2_l:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_sk2_inv;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f3, [%rd6];
    sub.f32 %f1, %f1, %f0;
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f1, %f1;
    mul.wide.u32 %rd7, %r5, 4;
    mov.u64 %rd8, w_exp; add.u64 %rd8, %rd8, %rd7;
    st.shared.f32 [%rd8], %f1;
    fma.rn.f32 %f2, %f3, %f1, %f2;
    add.u32 %r5, %r5, 1;
    bra L_sk2_l;
L_sk2_inv:
    mov.f32 %f4, 0f3F800000;
    div.rn.f32 %f4, %f4, %f2;
    st.shared.f32 [inv_l_sm], %f4;
L_sk2_wait:
    bar.sync 0;
    ld.shared.f32 %f4, [inv_l_sm];

    mul.wide.u32 %rd9, %r2, %r0;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd3, %rd9; // out[h, 0]

    mov.u32 %r5, %r3;
L_sk2_d:
    setp.ge.u32 %p2, %r5, %r0;
    @%p2 bra L_sk2_exit;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r6, 0;
L_sk2_s:
    setp.ge.u32 %p3, %r6, %r1;
    @%p3 bra L_sk2_wr;
    mul.wide.u32 %rd4, %r6, 4;
    mov.u64 %rd5, w_exp; add.u64 %rd5, %rd5, %rd4;
    ld.shared.f32 %f6, [%rd5];
    add.u32 %r7, %r4, %r6;
    mul.wide.u32 %rd6, %r7, %r0;
    cvt.u64.u32 %rd7, %r5;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %f7, [%rd6];
    fma.rn.f32 %f5, %f7, %f6, %f5;
    add.u32 %r6, %r6, 1;
    bra L_sk2_s;
L_sk2_wr:
    mul.f32 %f5, %f5, %f4;
    mul.wide.u32 %rd10, %r5, 4;
    add.u64 %rd10, %rd9, %rd10;
    st.global.f32 [%rd10], %f5;
    add.u32 %r5, %r5, 128;
    bra L_sk2_d;
L_sk2_exit:
    ret;
}

// =========================================================================
// General Attention for hd <= 512 (Gemma-4 global layers hd=512, plus prefill)
// Grid: (heads, batch, 1), Block: (128, 1, 1)  [4 warps/head, shared acc]
// =========================================================================
.visible .entry attn_flash_hd512(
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
    .shared .align 4 .f32 sq[512];
    .shared .align 4 .f32 sm_m[4];
    .shared .align 4 .f32 sm_l[4];
    .shared .align 4 .f32 sm_o[2048]; // 4 * 512 = 8 KB

    .reg .u64 %rd<19>;
    .reg .u32 %r<26>;
    .reg .s32 %rs0;
    .reg .b16 %h0;
    .reg .f32 %f<18>;
    .reg .pred %p<9>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos0];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p8, %rd18, 0;
    @%p8 ld.global.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_qstride];
    ld.param.u32 %r6, [p_kv_fmt];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ctaid.y;
    mov.u32 %r9, %tid.x;
    shr.u32 %r10, %r9, 5;
    and.b32 %r11, %r9, 31;

    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;

    add.u32 %r13, %r3, %r8;
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_a5_sp;
    add.u32 %r15, %r13, 1;
    setp.le.u32 %p0, %r15, %r4;
    @%p0 bra L_a5_sp;
    sub.u32 %r14, %r15, %r4;
L_a5_sp:
    // Load q into sq[] and zero sm_o[warp * 512 + 0..hd]
    mul.wide.u32 %rd4, %r8, %r5;
    mul.wide.u32 %rd5, %r7, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mov.u32 %r15, %r9;
L_a5_ldq:
    setp.ge.u32 %p0, %r15, %r2;
    @%p0 bra L_a5_zero;
    mul.wide.u32 %rd6, %r15, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f1, [%rd7];
    mov.u64 %rd8, sq; add.u64 %rd8, %rd8, %rd6;
    st.shared.f32 [%rd8], %f1;
    add.u32 %r15, %r15, 128;
    bra L_a5_ldq;
L_a5_zero:
    mul.lo.u32 %r23, %r10, 512;
    mov.u64 %rd8, sm_o;
    mul.wide.u32 %rd6, %r23, 4;
    add.u64 %rd8, %rd8, %rd6; // my_o = sm_o + warp*512
    mov.u32 %r15, %r11;
L_a5_zl:
    setp.ge.u32 %p0, %r15, %r2;
    @%p0 bra L_a5_zdone;
    mul.wide.u32 %rd6, %r15, 4;
    add.u64 %rd7, %rd8, %rd6;
    st.shared.f32 [%rd7], 0f00000000;
    add.u32 %r15, %r15, 32;
    bra L_a5_zl;
L_a5_zdone:
    bar.sync 0;

    mov.f32 %f10, 0fFF7FFFFF; // m_w
    mov.f32 %f11, 0f00000000; // l_w

    mul.lo.u32 %r16, %r1, %r2;
    shr.u32 %r17, %r2, 5;
    setp.eq.u32 %p3, %r6, 0;
    setp.eq.u32 %p4, %r6, 1;
    @%p3 bra L_a5_sf32;
    @%p4 bra L_a5_sf16;
    shr.u32 %r18, %r16, 5; mul.lo.u32 %r18, %r18, 36;
    mul.lo.u32 %r19, %r12, %r17; mul.wide.u32 %rd9, %r19, 36;
    bra L_a5_li;
L_a5_sf16:
    shl.b32 %r18, %r16, 1;
    mul.lo.u32 %r19, %r12, %r2; mul.wide.u32 %rd9, %r19, 2;
    bra L_a5_li;
L_a5_sf32:
    shl.b32 %r18, %r16, 2;
    mul.lo.u32 %r19, %r12, %r2; mul.wide.u32 %rd9, %r19, 4;

L_a5_li:
    add.u32 %r20, %r14, %r10;
L_a5_ploop:
    setp.gt.u32 %p5, %r20, %r13;
    @%p5 bra L_a5_merge;

    mul.wide.u32 %rd10, %r20, %r18;
    add.u64 %rd10, %rd10, %rd9;
    add.u64 %rd11, %rd1, %rd10;
    add.u64 %rd12, %rd2, %rd10;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r21, 0;
L_a5_kd:
    setp.ge.u32 %p6, %r21, %r17;
    @%p6 bra L_a5_kdone;
    shl.b32 %r22, %r21, 5; add.u32 %r22, %r22, %r11;
    mul.wide.u32 %rd13, %r22, 4;
    mov.u64 %rd14, sq; add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f2, [%rd14];
    @%p3 bra L_a5_kf32;
    @%p4 bra L_a5_kf16;
    mul.wide.u32 %rd15, %r21, 36; add.u64 %rd16, %rd11, %rd15;
    ld.global.f32 %f3, [%rd16];
    add.u64 %rd16, %rd16, 4; cvt.u64.u32 %rd17, %r11; add.u64 %rd16, %rd16, %rd17;
    ld.global.s8 %rs0, [%rd16]; cvt.rn.f32.s32 %f4, %rs0; mul.f32 %f3, %f3, %f4;
    bra L_a5_kfma;
L_a5_kf16:
    mul.wide.u32 %rd15, %r22, 2; add.u64 %rd16, %rd11, %rd15;
    ld.global.b16 %h0, [%rd16]; cvt.f32.f16 %f3, %h0;
    bra L_a5_kfma;
L_a5_kf32:
    add.u64 %rd16, %rd11, %rd13; ld.global.f32 %f3, [%rd16];
L_a5_kfma:
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r21, %r21, 1;
    bra L_a5_kd;
L_a5_kdone:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;

    max.f32 %f12, %f10, %f1;
    sub.f32 %f13, %f10, %f12; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.f32 %f14, %f1, %f12;  mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;
    mov.f32 %f10, %f12;
    fma.rn.f32 %f11, %f11, %f13, %f14;

    mov.u32 %r21, 0;
L_a5_va:
    setp.ge.u32 %p6, %r21, %r17;
    @%p6 bra L_a5_pn;
    shl.b32 %r22, %r21, 5; add.u32 %r22, %r22, %r11;
    mul.wide.u32 %rd13, %r22, 4;
    @%p3 bra L_a5_vf32;
    @%p4 bra L_a5_vf16;
    mul.wide.u32 %rd15, %r21, 36; add.u64 %rd16, %rd12, %rd15;
    ld.global.f32 %f3, [%rd16];
    add.u64 %rd16, %rd16, 4; cvt.u64.u32 %rd17, %r11; add.u64 %rd16, %rd16, %rd17;
    ld.global.s8 %rs0, [%rd16]; cvt.rn.f32.s32 %f4, %rs0; mul.f32 %f3, %f3, %f4;
    bra L_a5_vst;
L_a5_vf16:
    mul.wide.u32 %rd15, %r22, 2; add.u64 %rd16, %rd12, %rd15;
    ld.global.b16 %h0, [%rd16]; cvt.f32.f16 %f3, %h0;
    bra L_a5_vst;
L_a5_vf32:
    add.u64 %rd16, %rd12, %rd13; ld.global.f32 %f3, [%rd16];
L_a5_vst:
    add.u64 %rd14, %rd8, %rd13;
    ld.shared.f32 %f5, [%rd14];
    mul.f32 %f5, %f5, %f13;
    fma.rn.f32 %f5, %f3, %f14, %f5;
    st.shared.f32 [%rd14], %f5;
    add.u32 %r21, %r21, 1;
    bra L_a5_va;

L_a5_pn:
    add.u32 %r20, %r20, 4;
    bra L_a5_ploop;

L_a5_merge:
    setp.eq.u32 %p6, %r11, 0;
    @%p6 mul.wide.u32 %rd13, %r10, 4;
    @%p6 mov.u64 %rd14, sm_m; @%p6 add.u64 %rd14, %rd14, %rd13; @%p6 st.shared.f32 [%rd14], %f10;
    @%p6 mov.u64 %rd14, sm_l; @%p6 add.u64 %rd14, %rd14, %rd13; @%p6 st.shared.f32 [%rd14], %f11;
    bar.sync 0;

    ld.shared.f32 %f1, [sm_m]; ld.shared.f32 %f2, [sm_m + 4];
    ld.shared.f32 %f3, [sm_m + 8]; ld.shared.f32 %f4, [sm_m + 12];
    max.f32 %f5, %f1, %f2; max.f32 %f6, %f3, %f4; max.f32 %f5, %f5, %f6;
    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1;
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;

    ld.shared.f32 %f6, [sm_l]; ld.shared.f32 %f7, [sm_l + 4];
    ld.shared.f32 %f8, [sm_l + 8]; ld.shared.f32 %f9, [sm_l + 12];
    mul.f32 %f10, %f6, %f1; fma.rn.f32 %f10, %f7, %f2, %f10;
    fma.rn.f32 %f10, %f8, %f3, %f10; fma.rn.f32 %f10, %f9, %f4, %f10;
    mov.f32 %f11, 0f3F800000; div.rn.f32 %f11, %f11, %f10;

    mul.lo.u32 %r24, %r0, %r2;
    mul.wide.u32 %rd4, %r8, %r24;
    mul.wide.u32 %rd5, %r7, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;

    mov.u32 %r15, %r9;
L_a5_wr:
    setp.ge.u32 %p7, %r15, %r2;
    @%p7 bra L_a5_exit;
    mul.wide.u32 %rd13, %r15, 4;
    mov.u64 %rd14, sm_o; add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f15, [%rd14];
    ld.shared.f32 %f16, [%rd14 + 2048];
    mul.f32 %f17, %f15, %f1;
    fma.rn.f32 %f17, %f16, %f2, %f17;
    ld.shared.f32 %f15, [%rd14 + 4096];
    ld.shared.f32 %f16, [%rd14 + 6144];
    fma.rn.f32 %f17, %f15, %f3, %f17;
    fma.rn.f32 %f17, %f16, %f4, %f17;
    mul.f32 %f17, %f17, %f11;
    add.u64 %rd15, %rd4, %rd13;
    st.global.f32 [%rd15], %f17;
    add.u32 %r15, %r15, 128;
    bra L_a5_wr;
L_a5_exit:
    ret;
}

// =========================================================================
// Vectorized 128-bit Q4_K Decode (n=1): 1 warp = 1 row, 32 lanes x u32 = 128B
// coalesced load + 2x ld.global.v4.f32 per superblock, ZERO inner branches!
// Grid: (ceil(out/4), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_k_vec(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<30>;
    .reg .b16 %h<2>;
    .reg .f32 %f<20>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f19, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;          // warp 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;  // row
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q4kv_exit;

    shr.u32 %r6, %r0, 8;          // nsb = inn / 256
    mul.lo.u32 %r7, %r6, 144;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;     // w_row

    // Partition 32 lanes across the 4 groups of 32 bytes:
    // g = lane >> 3 (0..3), j = (lane & 7) << 2 (0, 4, 8, ..., 28)
    shr.u32 %r8, %r4, 3;          // g in 0..3
    and.b32 %r9, %r4, 7;
    shl.b32 %r9, %r9, 2;          // j in 0..28 step 4
    shl.b32 %r10, %r8, 5;
    add.u32 %r10, %r10, %r9;      // qs_off = g*32 + j (always 4B aligned!)
    add.u32 %r10, %r10, 16;       // +16 header
    cvt.u64.u32 %rd4, %r10;

    shl.b32 %r11, %r8, 6;
    add.u32 %r11, %r11, %r9;      // x_in_sb = g*64 + j (always 16B aligned!)
    setp.lt.u32 %p1, %r8, 2;      // g < 2
    // Precompute bit shift for scale extraction
    and.b32 %r12, %r8, 1;
    shl.b32 %r12, %r12, 4;        // (g & 1) * 16

    mov.f32 %f0, 0f00000000;
    mov.u32 %r13, 0;              // sb = 0..nsb
L_q4kv_sb:
    setp.ge.u32 %p2, %r13, %r6;
    @%p2 bra L_q4kv_red;

    mul.wide.u32 %rd5, %r13, 144;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f1, %h0;         // d
    cvt.f32.f16 %f2, %h1;         // dmin

    ld.global.u32 %r14, [%rd6 + 4];
    ld.global.u32 %r15, [%rd6 + 8];
    ld.global.u32 %r16, [%rd6 + 12];

    @!%p1 bra L_q4kv_shi;
    shr.u32 %r17, %r14, %r12;
    and.b32 %r18, %r17, 63;       // sc0
    shr.u32 %r19, %r17, 8; and.b32 %r19, %r19, 63; // sc1
    shr.u32 %r20, %r15, %r12;
    and.b32 %r21, %r20, 63;       // m0
    shr.u32 %r22, %r20, 8; and.b32 %r22, %r22, 63; // m1
    bra L_q4kv_dot;
L_q4kv_shi:
    shr.u32 %r17, %r16, %r12;
    shr.u32 %r23, %r14, %r12;
    shr.u32 %r24, %r15, %r12;
    and.b32 %r18, %r17, 15; and.b32 %r25, %r23, 192; shr.u32 %r25, %r25, 2; or.b32 %r18, %r18, %r25;
    shr.u32 %r21, %r17, 4;  and.b32 %r21, %r21, 15;  and.b32 %r25, %r24, 192; shr.u32 %r25, %r25, 2; or.b32 %r21, %r21, %r25;
    shr.u32 %r17, %r17, 8; shr.u32 %r23, %r23, 8; shr.u32 %r24, %r24, 8;
    and.b32 %r19, %r17, 15; and.b32 %r25, %r23, 192; shr.u32 %r25, %r25, 2; or.b32 %r19, %r19, %r25;
    shr.u32 %r22, %r17, 4;  and.b32 %r22, %r22, 15;  and.b32 %r25, %r24, 192; shr.u32 %r25, %r25, 2; or.b32 %r22, %r22, %r25;

L_q4kv_dot:
    cvt.rn.f32.u32 %f3, %r18; mul.f32 %f3, %f3, %f1; // d_sc0
    cvt.rn.f32.u32 %f4, %r21; mul.f32 %f4, %f4, %f2; // dm0
    cvt.rn.f32.u32 %f5, %r19; mul.f32 %f5, %f5, %f1; // d_sc1
    cvt.rn.f32.u32 %f6, %r22; mul.f32 %f6, %f6, %f2; // dm1

    // 1 coalesced u32 load = 4 bytes = 8 nibbles!
    add.u64 %rd7, %rd6, %rd4;
    ld.global.u32 %r26, [%rd7];

    // 2 vectorized 128-bit float4 loads for x!
    shl.b32 %r27, %r13, 8;
    add.u32 %r27, %r27, %r11;
    mul.wide.u32 %rd8, %r27, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.v4.f32 {%f7, %f8, %f9, %f10}, [%rd8];
    ld.global.v4.f32 {%f11, %f12, %f13, %f14}, [%rd8 + 128];

    // Sum of x_lo and x_hi for -dmin*m * sum(x)
    add.f32 %f15, %f7, %f8; add.f32 %f16, %f9, %f10; add.f32 %f15, %f15, %f16;
    add.f32 %f16, %f11, %f12; add.f32 %f17, %f13, %f14; add.f32 %f16, %f16, %f17;
    neg.f32 %f4, %f4; neg.f32 %f6, %f6;
    fma.rn.f32 %f0, %f4, %f15, %f0;
    fma.rn.f32 %f0, %f6, %f16, %f0;

    // Accumulate q_lo * x_lo and q_hi * x_hi
    and.b32 %r28, %r26, 15; cvt.rn.f32.u32 %f17, %r28; mul.f32 %f15, %f17, %f7;
    shr.u32 %r28, %r26, 4;  and.b32 %r28, %r28, 15; cvt.rn.f32.u32 %f17, %r28; mul.f32 %f16, %f17, %f11;

    shr.u32 %r28, %r26, 8;  and.b32 %r28, %r28, 15; cvt.rn.f32.u32 %f17, %r28; fma.rn.f32 %f15, %f17, %f8, %f15;
    shr.u32 %r28, %r26, 12; and.b32 %r28, %r28, 15; cvt.rn.f32.u32 %f17, %r28; fma.rn.f32 %f16, %f17, %f12, %f16;

    shr.u32 %r28, %r26, 16; and.b32 %r28, %r28, 15; cvt.rn.f32.u32 %f17, %r28; fma.rn.f32 %f15, %f17, %f9, %f15;
    shr.u32 %r28, %r26, 20; and.b32 %r28, %r28, 15; cvt.rn.f32.u32 %f17, %r28; fma.rn.f32 %f16, %f17, %f13, %f16;

    shr.u32 %r28, %r26, 24; and.b32 %r28, %r28, 15; cvt.rn.f32.u32 %f17, %r28; fma.rn.f32 %f15, %f17, %f10, %f15;
    shr.u32 %r28, %r26, 28;                         cvt.rn.f32.u32 %f17, %r28; fma.rn.f32 %f16, %f17, %f14, %f16;

    fma.rn.f32 %f0, %f3, %f15, %f0;
    fma.rn.f32 %f0, %f5, %f16, %f0;

    add.u32 %r13, %r13, 1;
    bra L_q4kv_sb;

L_q4kv_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_q4kv_exit;
    setp.gt.f32 %p4, %f19, 0f00000000;
    @!%p4 bra L_q4kv_st;
    div.rn.f32 %f2, %f0, %f19;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f19;
L_q4kv_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q4kv_exit:
    ret;
}

// =========================================================================
// Vectorized Q8_0 Decode (n=1): 4 blocks/warp/iter, 8 lanes per block,
// each lane loads 4 int8s + ld.global.v4.f32 (4 floats)!
// Grid: (ceil(out/4), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q8_0_vec(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<18>;
    .reg .s32 %rs<4>;
    .reg .b16 %h0;
    .reg .f32 %f<14>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f13, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q8v_exit;

    shr.u32 %r6, %r0, 5;          // nb = inn / 32
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    shr.u32 %r8, %r4, 3;          // sub_blk = lane / 8 (0..3)
    and.b32 %r9, %r4, 7;
    shl.b32 %r9, %r9, 2;          // j = (lane % 8) * 4 (0..28)
    add.u32 %r10, %r9, 2;         // byte off inside 34B block
    cvt.u64.u32 %rd4, %r10;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, %r8;            // blk = sub_blk
L_q8v_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q8v_red;

    mul.wide.u32 %rd5, %r11, 34;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    add.u64 %rd7, %rd6, %rd4;
    // Note: 34B blocks are 2B aligned, so load 4 signed bytes cleanly
    ld.global.s8 %rs0, [%rd7];
    ld.global.s8 %rs1, [%rd7 + 1];
    ld.global.s8 %rs2, [%rd7 + 2];
    ld.global.s8 %rs3, [%rd7 + 3];

    shl.b32 %r12, %r11, 5;
    add.u32 %r12, %r12, %r9;
    mul.wide.u32 %rd8, %r12, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd8];

    cvt.rn.f32.s32 %f6, %rs0; mul.f32 %f7, %f6, %f2;
    cvt.rn.f32.s32 %f6, %rs1; fma.rn.f32 %f7, %f6, %f3, %f7;
    cvt.rn.f32.s32 %f6, %rs2; fma.rn.f32 %f7, %f6, %f4, %f7;
    cvt.rn.f32.s32 %f6, %rs3; fma.rn.f32 %f7, %f6, %f5, %f7;
    fma.rn.f32 %f0, %f7, %f1, %f0;

    add.u32 %r11, %r11, 4;
    bra L_q8v_loop;
L_q8v_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q8v_exit;
    setp.gt.f32 %p3, %f13, 0f00000000;
    @!%p3 bra L_q8v_st;
    div.rn.f32 %f2, %f0, %f13;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f13;
L_q8v_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q8v_exit:
    ret;
}

// =========================================================================
// 4-Token Register-Tiled Prefill: Q4_K (4x less weight traffic & dequant!)
// Grid: (ceil(out/4), ceil(batch/4), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_k_b4(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch,
    .param .f32 p_cap
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<32>;
    .reg .b16 %h<2>;
    .reg .f32 %f<36>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r29, [p_batch];
    ld.param.f32 %f35, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q4k4_exit;

    mov.u32 %r30, %ctaid.y;
    shl.b32 %r30, %r30, 2;        // t0 = ctaid.y * 4
    setp.ge.u32 %p0, %r30, %r29;
    @%p0 bra L_q4k4_exit;

    // Clamped token indices t0..t3 so tail tokens never read out-of-bounds
    sub.u32 %r31, %r29, 1;
    add.u32 %r17, %r30, 1; min.u32 %r17, %r17, %r31; // t1
    add.u32 %r18, %r30, 2; min.u32 %r18, %r18, %r31; // t2
    add.u32 %r19, %r30, 3; min.u32 %r19, %r19, %r31; // t3

    mul.wide.u32 %rd10, %r30, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10; // x0
    mul.wide.u32 %rd11, %r17, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd1, %rd11; // x1
    mul.wide.u32 %rd12, %r18, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12; // x2
    mul.wide.u32 %rd13, %r19, %r0; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd1, %rd13; // x3

    shr.u32 %r6, %r0, 8;
    mul.lo.u32 %r7, %r6, 144;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    shr.u32 %r8, %r4, 3;
    and.b32 %r9, %r4, 7; shl.b32 %r9, %r9, 2;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r9; add.u32 %r10, %r10, 16;
    cvt.u64.u32 %rd4, %r10;
    shl.b32 %r11, %r8, 6; add.u32 %r11, %r11, %r9;
    setp.lt.u32 %p1, %r8, 2;
    and.b32 %r12, %r8, 1; shl.b32 %r12, %r12, 4;

    mov.f32 %f0, 0f00000000; // acc0
    mov.f32 %f1, 0f00000000; // acc1
    mov.f32 %f2, 0f00000000; // acc2
    mov.f32 %f3, 0f00000000; // acc3

    mov.u32 %r13, 0;
L_q4k4_sb:
    setp.ge.u32 %p2, %r13, %r6;
    @%p2 bra L_q4k4_red;

    mul.wide.u32 %rd5, %r13, 144;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f4, %h0;
    cvt.f32.f16 %f5, %h1;

    ld.global.u32 %r14, [%rd6 + 4];
    ld.global.u32 %r15, [%rd6 + 8];
    ld.global.u32 %r16, [%rd6 + 12];

    @!%p1 bra L_q4k4_shi;
    shr.u32 %r20, %r14, %r12;
    and.b32 %r21, %r20, 63;
    shr.u32 %r22, %r20, 8; and.b32 %r22, %r22, 63;
    shr.u32 %r23, %r15, %r12;
    and.b32 %r24, %r23, 63;
    shr.u32 %r25, %r23, 8; and.b32 %r25, %r25, 63;
    bra L_q4k4_deq;
L_q4k4_shi:
    shr.u32 %r20, %r16, %r12;
    shr.u32 %r26, %r14, %r12;
    shr.u32 %r27, %r15, %r12;
    and.b32 %r21, %r20, 15; and.b32 %r28, %r26, 192; shr.u32 %r28, %r28, 2; or.b32 %r21, %r21, %r28;
    shr.u32 %r24, %r20, 4;  and.b32 %r24, %r24, 15;  and.b32 %r28, %r27, 192; shr.u32 %r28, %r28, 2; or.b32 %r24, %r24, %r28;
    shr.u32 %r20, %r20, 8; shr.u32 %r26, %r26, 8; shr.u32 %r27, %r27, 8;
    and.b32 %r22, %r20, 15; and.b32 %r28, %r26, 192; shr.u32 %r28, %r28, 2; or.b32 %r22, %r22, %r28;
    shr.u32 %r25, %r20, 4;  and.b32 %r25, %r25, 15;  and.b32 %r28, %r27, 192; shr.u32 %r28, %r28, 2; or.b32 %r25, %r25, %r28;

L_q4k4_deq:
    cvt.rn.f32.u32 %f6, %r21; mul.f32 %f6, %f6, %f4; // d_sc0
    cvt.rn.f32.u32 %f7, %r24; mul.f32 %f7, %f7, %f5; // dm0
    cvt.rn.f32.u32 %f8, %r22; mul.f32 %f8, %f8, %f4; // d_sc1
    cvt.rn.f32.u32 %f9, %r25; mul.f32 %f9, %f9, %f5; // dm1

    // Dequantize all 8 weights ONCE into registers f10..f17!
    add.u64 %rd7, %rd6, %rd4;
    ld.global.u32 %r26, [%rd7];
    and.b32 %r27, %r26, 15; cvt.rn.f32.u32 %f10, %r27; mul.f32 %f10, %f10, %f6; sub.f32 %f10, %f10, %f7;
    shr.u32 %r27, %r26, 8;  and.b32 %r27, %r27, 15; cvt.rn.f32.u32 %f11, %r27; mul.f32 %f11, %f11, %f6; sub.f32 %f11, %f11, %f7;
    shr.u32 %r27, %r26, 16; and.b32 %r27, %r27, 15; cvt.rn.f32.u32 %f12, %r27; mul.f32 %f12, %f12, %f6; sub.f32 %f12, %f12, %f7;
    shr.u32 %r27, %r26, 24; and.b32 %r27, %r27, 15; cvt.rn.f32.u32 %f13, %r27; mul.f32 %f13, %f13, %f6; sub.f32 %f13, %f13, %f7;

    shr.u32 %r27, %r26, 4;  and.b32 %r27, %r27, 15; cvt.rn.f32.u32 %f14, %r27; mul.f32 %f14, %f14, %f8; sub.f32 %f14, %f14, %f9;
    shr.u32 %r27, %r26, 12; and.b32 %r27, %r27, 15; cvt.rn.f32.u32 %f15, %r27; mul.f32 %f15, %f15, %f8; sub.f32 %f15, %f15, %f9;
    shr.u32 %r27, %r26, 20; and.b32 %r27, %r27, 15; cvt.rn.f32.u32 %f16, %r27; mul.f32 %f16, %f16, %f8; sub.f32 %f16, %f16, %f9;
    shr.u32 %r27, %r26, 28;                         cvt.rn.f32.u32 %f17, %r27; mul.f32 %f17, %f17, %f8; sub.f32 %f17, %f17, %f9;

    shl.b32 %r28, %r13, 8; add.u32 %r28, %r28, %r11;
    mul.wide.u32 %rd8, %r28, 4;

    // Token 0
    add.u64 %rd9, %rd10, %rd8;
    ld.global.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    ld.global.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    fma.rn.f32 %f0, %f10, %f18, %f0; fma.rn.f32 %f0, %f11, %f19, %f0; fma.rn.f32 %f0, %f12, %f20, %f0; fma.rn.f32 %f0, %f13, %f21, %f0;
    fma.rn.f32 %f0, %f14, %f22, %f0; fma.rn.f32 %f0, %f15, %f23, %f0; fma.rn.f32 %f0, %f16, %f24, %f0; fma.rn.f32 %f0, %f17, %f25, %f0;

    // Token 1
    add.u64 %rd9, %rd11, %rd8;
    ld.global.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    ld.global.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    fma.rn.f32 %f1, %f10, %f18, %f1; fma.rn.f32 %f1, %f11, %f19, %f1; fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1; fma.rn.f32 %f1, %f16, %f24, %f1; fma.rn.f32 %f1, %f17, %f25, %f1;

    // Token 2
    add.u64 %rd9, %rd12, %rd8;
    ld.global.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    ld.global.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    fma.rn.f32 %f2, %f10, %f18, %f2; fma.rn.f32 %f2, %f11, %f19, %f2; fma.rn.f32 %f2, %f12, %f20, %f2; fma.rn.f32 %f2, %f13, %f21, %f2;
    fma.rn.f32 %f2, %f14, %f22, %f2; fma.rn.f32 %f2, %f15, %f23, %f2; fma.rn.f32 %f2, %f16, %f24, %f2; fma.rn.f32 %f2, %f17, %f25, %f2;

    // Token 3
    add.u64 %rd9, %rd13, %rd8;
    ld.global.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    ld.global.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    fma.rn.f32 %f3, %f10, %f18, %f3; fma.rn.f32 %f3, %f11, %f19, %f3; fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3; fma.rn.f32 %f3, %f16, %f24, %f3; fma.rn.f32 %f3, %f17, %f25, %f3;

    add.u32 %r13, %r13, 1;
    bra L_q4k4_sb;

L_q4k4_red:
    shfl.sync.bfly.b32 %f18, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f18;

    shfl.sync.bfly.b32 %f18, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f18;

    shfl.sync.bfly.b32 %f18, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f18;

    shfl.sync.bfly.b32 %f18, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3, 8, 31, 0xffffffff;  add.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3, 4, 31, 0xffffffff;  add.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3, 2, 31, 0xffffffff;  add.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3, 1, 31, 0xffffffff;  add.f32 %f3, %f3, %f18;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_q4k4_exit;

    mul.wide.u32 %rd14, %r30, %r1; cvt.u64.u32 %rd15, %r5; add.u64 %rd14, %rd14, %rd15; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
    add.u32 %r20, %r30, 1; setp.lt.u32 %p4, %r20, %r29;
    @%p4 mul.wide.u32 %rd14, %r20, %r1; @%p4 add.u64 %rd14, %rd14, %rd15; @%p4 shl.b64 %rd14, %rd14, 2; @%p4 add.u64 %rd14, %rd2, %rd14; @%p4 st.global.f32 [%rd14], %f1;
    add.u32 %r20, %r30, 2; setp.lt.u32 %p4, %r20, %r29;
    @%p4 mul.wide.u32 %rd14, %r20, %r1; @%p4 add.u64 %rd14, %rd14, %rd15; @%p4 shl.b64 %rd14, %rd14, 2; @%p4 add.u64 %rd14, %rd2, %rd14; @%p4 st.global.f32 [%rd14], %f2;
    add.u32 %r20, %r30, 3; setp.lt.u32 %p4, %r20, %r29;
    @%p4 mul.wide.u32 %rd14, %r20, %r1; @%p4 add.u64 %rd14, %rd14, %rd15; @%p4 shl.b64 %rd14, %rd14, 2; @%p4 add.u64 %rd14, %rd2, %rd14; @%p4 st.global.f32 [%rd14], %f3;
L_q4k4_exit:
    ret;
}

// =========================================================================
// 4-Token Register-Tiled Prefill: Q8_0 (4x less weight traffic!)
// Grid: (ceil(out/4), ceil(batch/4), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q8_0_b4(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch,
    .param .f32 p_cap
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<20>;
    .reg .s32 %rs<4>;
    .reg .b16 %h0;
    .reg .f32 %f<24>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r14, [p_batch];
    ld.param.f32 %f23, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q84_exit;

    mov.u32 %r15, %ctaid.y; shl.b32 %r15, %r15, 2;
    setp.ge.u32 %p0, %r15, %r14;
    @%p0 bra L_q84_exit;

    sub.u32 %r16, %r14, 1;
    add.u32 %r17, %r15, 1; min.u32 %r17, %r17, %r16;
    add.u32 %r18, %r15, 2; min.u32 %r18, %r18, %r16;
    add.u32 %r19, %r15, 3; min.u32 %r19, %r19, %r16;

    mul.wide.u32 %rd10, %r15, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r17, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd1, %rd11;
    mul.wide.u32 %rd12, %r18, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    mul.wide.u32 %rd13, %r19, %r0; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd1, %rd13;

    shr.u32 %r6, %r0, 5;
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    shr.u32 %r8, %r4, 3;
    and.b32 %r9, %r4, 7; shl.b32 %r9, %r9, 2;
    add.u32 %r10, %r9, 2; cvt.u64.u32 %rd4, %r10;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r11, %r8;
L_q84_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q84_red;

    mul.wide.u32 %rd5, %r11, 34;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6]; cvt.f32.f16 %f4, %h0;
    add.u64 %rd7, %rd6, %rd4;
    ld.global.s8 %rs0, [%rd7];     cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4;
    ld.global.s8 %rs1, [%rd7 + 1]; cvt.rn.f32.s32 %f6, %rs1; mul.f32 %f6, %f6, %f4;
    ld.global.s8 %rs2, [%rd7 + 2]; cvt.rn.f32.s32 %f7, %rs2; mul.f32 %f7, %f7, %f4;
    ld.global.s8 %rs3, [%rd7 + 3]; cvt.rn.f32.s32 %f8, %rs3; mul.f32 %f8, %f8, %f4;

    shl.b32 %r12, %r11, 5; add.u32 %r12, %r12, %r9;
    mul.wide.u32 %rd8, %r12, 4;

    add.u64 %rd9, %rd10, %rd8; ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd9];
    fma.rn.f32 %f0, %f5, %f9, %f0; fma.rn.f32 %f0, %f6, %f10, %f0; fma.rn.f32 %f0, %f7, %f11, %f0; fma.rn.f32 %f0, %f8, %f12, %f0;

    add.u64 %rd9, %rd11, %rd8; ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd9];
    fma.rn.f32 %f1, %f5, %f9, %f1; fma.rn.f32 %f1, %f6, %f10, %f1; fma.rn.f32 %f1, %f7, %f11, %f1; fma.rn.f32 %f1, %f8, %f12, %f1;

    add.u64 %rd9, %rd12, %rd8; ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd9];
    fma.rn.f32 %f2, %f5, %f9, %f2; fma.rn.f32 %f2, %f6, %f10, %f2; fma.rn.f32 %f2, %f7, %f11, %f2; fma.rn.f32 %f2, %f8, %f12, %f2;

    add.u64 %rd9, %rd13, %rd8; ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd9];
    fma.rn.f32 %f3, %f5, %f9, %f3; fma.rn.f32 %f3, %f6, %f10, %f3; fma.rn.f32 %f3, %f7, %f11, %f3; fma.rn.f32 %f3, %f8, %f12, %f3;

    add.u32 %r11, %r11, 4;
    bra L_q84_loop;

L_q84_red:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;

    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;

    shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;

    shfl.sync.bfly.b32 %f9, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 8, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 4, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 2, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 1, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q84_exit;

    mul.wide.u32 %rd14, %r15, %r1; cvt.u64.u32 %rd15, %r5; add.u64 %rd14, %rd14, %rd15; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
    add.u32 %r13, %r15, 1; setp.lt.u32 %p3, %r13, %r14;
    @%p3 mul.wide.u32 %rd14, %r13, %r1; @%p3 add.u64 %rd14, %rd14, %rd15; @%p3 shl.b64 %rd14, %rd14, 2; @%p3 add.u64 %rd14, %rd2, %rd14; @%p3 st.global.f32 [%rd14], %f1;
    add.u32 %r13, %r15, 2; setp.lt.u32 %p3, %r13, %r14;
    @%p3 mul.wide.u32 %rd14, %r13, %r1; @%p3 add.u64 %rd14, %rd14, %rd15; @%p3 shl.b64 %rd14, %rd14, 2; @%p3 add.u64 %rd14, %rd2, %rd14; @%p3 st.global.f32 [%rd14], %f2;
    add.u32 %r13, %r15, 3; setp.lt.u32 %p3, %r13, %r14;
    @%p3 mul.wide.u32 %rd14, %r13, %r1; @%p3 add.u64 %rd14, %rd14, %rd15; @%p3 shl.b64 %rd14, %rd14, 2; @%p3 add.u64 %rd14, %rd2, %rd14; @%p3 st.global.f32 [%rd14], %f3;
L_q84_exit:
    ret;
}

// =========================================================================
// Vectorized Q4_0 Decode (n=1): 8 blocks/warp/iter, 4 lanes per block,
// each lane loads 4 nibble bytes + 2x ld.global.v4.f32 (8 floats)!
// Grid: (ceil(out/4), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_0_vec(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<20>;
    .reg .s32 %rs<4>;
    .reg .b16 %h0;
    .reg .f32 %f<18>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f17, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q40v_exit;

    shr.u32 %r6, %r0, 5;          // nb = inn / 32
    mul.lo.u32 %r7, %r6, 18;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    shr.u32 %r8, %r4, 2;          // sub_blk = lane / 4 (0..7)
    and.b32 %r9, %r4, 3;
    shl.b32 %r9, %r9, 2;          // j = (lane % 4) * 4 (0, 4, 8, 12)
    add.u32 %r10, %r9, 2;
    cvt.u64.u32 %rd4, %r10;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, %r8;
L_q40v_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q40v_red;

    mul.wide.u32 %rd5, %r11, 18;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6]; cvt.f32.f16 %f1, %h0;
    add.u64 %rd7, %rd6, %rd4;
    ld.global.u8 %r12, [%rd7];
    ld.global.u8 %r13, [%rd7 + 1];
    ld.global.u8 %r14, [%rd7 + 2];
    ld.global.u8 %r15, [%rd7 + 3];

    shl.b32 %r16, %r11, 5; add.u32 %r16, %r16, %r9;
    mul.wide.u32 %rd8, %r16, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd8];
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd8 + 64];

    and.b32 %r17, %r12, 15; sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; mul.f32 %f11, %f10, %f2;
    shr.u32 %r17, %r12, 4;  sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f6, %f11;

    and.b32 %r17, %r13, 15; sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f3, %f11;
    shr.u32 %r17, %r13, 4;  sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f7, %f11;

    and.b32 %r17, %r14, 15; sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f4, %f11;
    shr.u32 %r17, %r14, 4;  sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f8, %f11;

    and.b32 %r17, %r15, 15; sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f5, %f11;
    shr.u32 %r17, %r15, 4;  sub.s32 %rs0, %r17, 8; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f11, %f10, %f9, %f11;

    fma.rn.f32 %f0, %f11, %f1, %f0;
    add.u32 %r11, %r11, 8;
    bra L_q40v_loop;

L_q40v_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q40v_exit;
    setp.gt.f32 %p3, %f17, 0f00000000;
    @!%p3 bra L_q40v_st;
    div.rn.f32 %f2, %f0, %f17;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f17;
L_q40v_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q40v_exit:
    ret;
}

// =========================================================================
// 4-Token Register-Tiled Prefill: Q4_0 (4x less weight traffic for Gemma-4!)
// Grid: (ceil(out/4), ceil(batch/4), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_0_b4(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch,
    .param .f32 p_cap
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<22>;
    .reg .s32 %rs0;
    .reg .b16 %h0;
    .reg .f32 %f<26>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r14, [p_batch];
    ld.param.f32 %f25, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r3;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q404_exit;

    mov.u32 %r15, %ctaid.y; shl.b32 %r15, %r15, 2;
    setp.ge.u32 %p0, %r15, %r14;
    @%p0 bra L_q404_exit;

    sub.u32 %r16, %r14, 1;
    add.u32 %r17, %r15, 1; min.u32 %r17, %r17, %r16;
    add.u32 %r18, %r15, 2; min.u32 %r18, %r18, %r16;
    add.u32 %r19, %r15, 3; min.u32 %r19, %r19, %r16;

    mul.wide.u32 %rd10, %r15, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r17, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd1, %rd11;
    mul.wide.u32 %rd12, %r18, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    mul.wide.u32 %rd13, %r19, %r0; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd1, %rd13;

    shr.u32 %r6, %r0, 5;
    mul.lo.u32 %r7, %r6, 18;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    shr.u32 %r8, %r4, 4;          // 0 or 1
    and.b32 %r9, %r4, 15;         // j = 0..15
    add.u32 %r10, %r9, 2; cvt.u64.u32 %rd4, %r10;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r11, %r8;
L_q404_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q404_red;

    mul.wide.u32 %rd5, %r11, 18;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b16 %h0, [%rd6]; cvt.f32.f16 %f4, %h0;
    add.u64 %rd7, %rd6, %rd4;
    ld.global.u8 %r12, [%rd7];
    and.b32 %r20, %r12, 15; sub.s32 %rs0, %r20, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4;
    shr.u32 %r20, %r12, 4;  sub.s32 %rs0, %r20, 8; cvt.rn.f32.s32 %f6, %rs0; mul.f32 %f6, %f6, %f4;

    shl.b32 %r21, %r11, 5; add.u32 %r21, %r21, %r9;
    mul.wide.u32 %rd8, %r21, 4;

    add.u64 %rd9, %rd10, %rd8; ld.global.f32 %f7, [%rd9]; ld.global.f32 %f8, [%rd9 + 64]; fma.rn.f32 %f0, %f5, %f7, %f0; fma.rn.f32 %f0, %f6, %f8, %f0;
    add.u64 %rd9, %rd11, %rd8; ld.global.f32 %f7, [%rd9]; ld.global.f32 %f8, [%rd9 + 64]; fma.rn.f32 %f1, %f5, %f7, %f1; fma.rn.f32 %f1, %f6, %f8, %f1;
    add.u64 %rd9, %rd12, %rd8; ld.global.f32 %f7, [%rd9]; ld.global.f32 %f8, [%rd9 + 64]; fma.rn.f32 %f2, %f5, %f7, %f2; fma.rn.f32 %f2, %f6, %f8, %f2;
    add.u64 %rd9, %rd13, %rd8; ld.global.f32 %f7, [%rd9]; ld.global.f32 %f8, [%rd9 + 64]; fma.rn.f32 %f3, %f5, %f7, %f3; fma.rn.f32 %f3, %f6, %f8, %f3;

    add.u32 %r11, %r11, 2;
    bra L_q404_loop;

L_q404_red:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;

    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f9;

    shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f9;

    shfl.sync.bfly.b32 %f9, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 8, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 4, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 2, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3, 1, 31, 0xffffffff;  add.f32 %f3, %f3, %f9;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q404_exit;

    mul.wide.u32 %rd14, %r15, %r1; cvt.u64.u32 %rd15, %r5; add.u64 %rd14, %rd14, %rd15; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
    add.u32 %r13, %r15, 1; setp.lt.u32 %p3, %r13, %r14;
    @%p3 mul.wide.u32 %rd14, %r13, %r1; @%p3 add.u64 %rd14, %rd14, %rd15; @%p3 shl.b64 %rd14, %rd14, 2; @%p3 add.u64 %rd14, %rd2, %rd14; @%p3 st.global.f32 [%rd14], %f1;
    add.u32 %r13, %r15, 2; setp.lt.u32 %p3, %r13, %r14;
    @%p3 mul.wide.u32 %rd14, %r13, %r1; @%p3 add.u64 %rd14, %rd14, %rd15; @%p3 shl.b64 %rd14, %rd14, 2; @%p3 add.u64 %rd14, %rd2, %rd14; @%p3 st.global.f32 [%rd14], %f2;
    add.u32 %r13, %r15, 3; setp.lt.u32 %p3, %r13, %r14;
    @%p3 mul.wide.u32 %rd14, %r13, %r1; @%p3 add.u64 %rd14, %rd14, %rd15; @%p3 shl.b64 %rd14, %rd14, 2; @%p3 add.u64 %rd14, %rd2, %rd14; @%p3 st.global.f32 [%rd14], %f3;
L_q404_exit:
    ret;
}

// =========================================================================
// Split-K FlashDecoding Pass 1 for hd = 256 (Gemma-4 SWA layers).
// Generalized from attn_splitk_p1_hd128: 8 unrolled 32-wide chunks,
// register accumulators, identical online-softmax math and scratch layout.
// Grid: (heads, num_splits, 1), Block: (128, 1, 1)  [4 warps/split]
// =========================================================================
.visible .entry attn_splitk_p1_hd256(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_sm,
    .param .u64 p_sl,
    .param .u64 p_so,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .u32 p_nsplits,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 sq[256];
    .shared .align 4 .f32 sm_m[4];
    .shared .align 4 .f32 sm_l[4];
    .shared .align 4 .f32 sm_o[1024]; // 4 * 256

    .reg .u64 %rd<28>;
    .reg .u32 %r<48>;
    .reg .s32 %rs<16>;
    .reg .b16 %h<16>;
    .reg .f32 %f<128>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_sm];
    ld.param.u64 %rd4, [p_sl];
    ld.param.u64 %rd5, [p_so];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_kv_fmt];
    ld.param.u32 %r6, [p_nsplits];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;    // head h
    mov.u32 %r8, %ctaid.y;    // split s
    mov.u32 %r9, %tid.x;      // 0..127
    shr.u32 %r10, %r9, 5;     // warp 0..3
    and.b32 %r11, %r9, 31;    // lane 0..31

    // kv_head = h * kvh / heads
    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;

    // start_p = (win > 0 && pos + 1 > win) ? (pos + 1 - win) : 0
    add.u32 %r13, %r3, 1;     // end_all = pos + 1
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_w256_sp;
    setp.le.u32 %p0, %r13, %r4;
    @%p0 bra L_w256_sp;
    sub.u32 %r14, %r13, %r4;
L_w256_sp:
    sub.u32 %r15, %r13, %r14; // total_len
    // chunk = (total_len + nsplits - 1) / nsplits
    add.u32 %r16, %r15, %r6;
    sub.u32 %r16, %r16, 1;
    div.u32 %r16, %r16, %r6;
    mul.lo.u32 %r17, %r8, %r16;
    add.u32 %r17, %r14, %r17; // split_start
    add.u32 %r18, %r17, %r16;
    min.u32 %r18, %r18, %r13; // split_end

    // Load q[h, 0..hd] into shared sq[] (stride-128 loop, hd > 128 threads)
    mul.wide.u32 %rd6, %r7, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    mov.u32 %r19, %r9;
L_w256_ldq:
    setp.ge.u32 %p0, %r19, %r2;
    @%p0 bra L_w256_ldq_done;
    mul.wide.u32 %rd7, %r19, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f1, [%rd8];
    mov.u64 %rd9, sq;
    add.u64 %rd9, %rd9, %rd7;
    st.shared.f32 [%rd9], %f1;
    add.u32 %r19, %r19, 128;
    bra L_w256_ldq;
L_w256_ldq_done:
    bar.sync 0;

    // Load q for this lane into registers: q_c = sq[lane + 32c]
    mul.wide.u32 %rd7, %r11, 4;
    mov.u64 %rd9, sq;
    add.u64 %rd9, %rd9, %rd7;
    ld.shared.f32 %f32, [%rd9];
    ld.shared.f32 %f33, [%rd9 + 128];
    ld.shared.f32 %f34, [%rd9 + 256];
    ld.shared.f32 %f35, [%rd9 + 384];
    ld.shared.f32 %f36, [%rd9 + 512];
    ld.shared.f32 %f37, [%rd9 + 640];
    ld.shared.f32 %f38, [%rd9 + 768];
    ld.shared.f32 %f39, [%rd9 + 896];

    // Online softmax accumulators: m (%f20), l (%f21), acc_c
    mov.f32 %f20, 0fFF7FFFFF;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f64, 0f00000000;
    mov.f32 %f65, 0f00000000;
    mov.f32 %f66, 0f00000000;
    mov.f32 %f67, 0f00000000;
    mov.f32 %f68, 0f00000000;
    mov.f32 %f69, 0f00000000;
    mov.f32 %f70, 0f00000000;
    mov.f32 %f71, 0f00000000;

    mul.lo.u32 %r20, %r1, %r2; // kv_dim
    setp.eq.u32 %p3, %r5, 0;   // F32
    setp.eq.u32 %p4, %r5, 1;   // F16
    @%p3 bra L_w256_sf32;
    @%p4 bra L_w256_sf16;
    shr.u32 %r21, %r20, 5; mul.lo.u32 %r21, %r21, 36;
    shr.u32 %r19, %r2, 5; mul.lo.u32 %r22, %r12, %r19; mul.wide.u32 %rd10, %r22, 36;
    bra L_w256_linit;
L_w256_sf16:
    shl.b32 %r21, %r20, 1;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 2;
    bra L_w256_linit;
L_w256_sf32:
    shl.b32 %r21, %r20, 2;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 4;

L_w256_linit:
    add.u32 %r23, %r17, %r10; // p = split_start + warp
L_w256_ploop:
    setp.ge.u32 %p5, %r23, %r18;
    @%p5 bra L_w256_merge;

    mul.wide.u32 %rd11, %r23, %r21;
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; // k_ptr
    add.u64 %rd13, %rd2, %rd11; // v_ptr

    // Unrolled K loads + overlapped V prefetch (all chunks, zero inner loop)
    @%p3 bra L_w256_k_f32;
    @%p4 bra L_w256_k_f16;
    // Q8_0 K + V overlapped non-blocking loads into distinct registers
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd16, %rd13, 4; add.u64 %rd16, %rd16, %rd14;
    ld.global.nc.f32 %f96, [%rd12];
    ld.global.nc.s8 %rs0, [%rd15];
    ld.global.nc.f32 %f97, [%rd12 + 36];
    ld.global.nc.s8 %rs1, [%rd15 + 36];
    ld.global.nc.f32 %f98, [%rd12 + 72];
    ld.global.nc.s8 %rs2, [%rd15 + 72];
    ld.global.nc.f32 %f99, [%rd12 + 108];
    ld.global.nc.s8 %rs3, [%rd15 + 108];
    ld.global.nc.f32 %f100, [%rd12 + 144];
    ld.global.nc.s8 %rs4, [%rd15 + 144];
    ld.global.nc.f32 %f101, [%rd12 + 180];
    ld.global.nc.s8 %rs5, [%rd15 + 180];
    ld.global.nc.f32 %f102, [%rd12 + 216];
    ld.global.nc.s8 %rs6, [%rd15 + 216];
    ld.global.nc.f32 %f103, [%rd12 + 252];
    ld.global.nc.s8 %rs7, [%rd15 + 252];
    ld.global.nc.f32 %f112, [%rd13];
    ld.global.nc.s8 %rs8, [%rd16];
    ld.global.nc.f32 %f113, [%rd13 + 36];
    ld.global.nc.s8 %rs9, [%rd16 + 36];
    ld.global.nc.f32 %f114, [%rd13 + 72];
    ld.global.nc.s8 %rs10, [%rd16 + 72];
    ld.global.nc.f32 %f115, [%rd13 + 108];
    ld.global.nc.s8 %rs11, [%rd16 + 108];
    ld.global.nc.f32 %f116, [%rd13 + 144];
    ld.global.nc.s8 %rs12, [%rd16 + 144];
    ld.global.nc.f32 %f117, [%rd13 + 180];
    ld.global.nc.s8 %rs13, [%rd16 + 180];
    ld.global.nc.f32 %f118, [%rd13 + 216];
    ld.global.nc.s8 %rs14, [%rd16 + 216];
    ld.global.nc.f32 %f119, [%rd13 + 252];
    ld.global.nc.s8 %rs15, [%rd16 + 252];
    cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f96, %f3; mul.f32 %f1, %f32, %f2;
    cvt.rn.f32.s32 %f3, %rs1; mul.f32 %f2, %f97, %f3; fma.rn.f32 %f1, %f33, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs2; mul.f32 %f2, %f98, %f3; fma.rn.f32 %f1, %f34, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs3; mul.f32 %f2, %f99, %f3; fma.rn.f32 %f1, %f35, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs4; mul.f32 %f2, %f100, %f3; fma.rn.f32 %f1, %f36, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs5; mul.f32 %f2, %f101, %f3; fma.rn.f32 %f1, %f37, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs6; mul.f32 %f2, %f102, %f3; fma.rn.f32 %f1, %f38, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs7; mul.f32 %f2, %f103, %f3; fma.rn.f32 %f1, %f39, %f2, %f1;
    bra L_w256_kred;
L_w256_k_f16:
    mul.wide.u32 %rd14, %r11, 2; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.b16 %h0, [%rd15];
    ld.global.nc.b16 %h1, [%rd15 + 64];
    ld.global.nc.b16 %h2, [%rd15 + 128];
    ld.global.nc.b16 %h3, [%rd15 + 192];
    ld.global.nc.b16 %h4, [%rd15 + 256];
    ld.global.nc.b16 %h5, [%rd15 + 320];
    ld.global.nc.b16 %h6, [%rd15 + 384];
    ld.global.nc.b16 %h7, [%rd15 + 448];
    ld.global.nc.b16 %h8, [%rd16];
    ld.global.nc.b16 %h9, [%rd16 + 64];
    ld.global.nc.b16 %h10, [%rd16 + 128];
    ld.global.nc.b16 %h11, [%rd16 + 192];
    ld.global.nc.b16 %h12, [%rd16 + 256];
    ld.global.nc.b16 %h13, [%rd16 + 320];
    ld.global.nc.b16 %h14, [%rd16 + 384];
    ld.global.nc.b16 %h15, [%rd16 + 448];
    cvt.f32.f16 %f2, %h0; mul.f32 %f1, %f32, %f2;
    cvt.f32.f16 %f2, %h1; fma.rn.f32 %f1, %f33, %f2, %f1;
    cvt.f32.f16 %f2, %h2; fma.rn.f32 %f1, %f34, %f2, %f1;
    cvt.f32.f16 %f2, %h3; fma.rn.f32 %f1, %f35, %f2, %f1;
    cvt.f32.f16 %f2, %h4; fma.rn.f32 %f1, %f36, %f2, %f1;
    cvt.f32.f16 %f2, %h5; fma.rn.f32 %f1, %f37, %f2, %f1;
    cvt.f32.f16 %f2, %h6; fma.rn.f32 %f1, %f38, %f2, %f1;
    cvt.f32.f16 %f2, %h7; fma.rn.f32 %f1, %f39, %f2, %f1;
    bra L_w256_kred;
L_w256_k_f32:
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.f32 %f96, [%rd15];
    ld.global.nc.f32 %f97, [%rd15 + 128];
    ld.global.nc.f32 %f98, [%rd15 + 256];
    ld.global.nc.f32 %f99, [%rd15 + 384];
    ld.global.nc.f32 %f100, [%rd15 + 512];
    ld.global.nc.f32 %f101, [%rd15 + 640];
    ld.global.nc.f32 %f102, [%rd15 + 768];
    ld.global.nc.f32 %f103, [%rd15 + 896];
    ld.global.nc.f32 %f112, [%rd16];
    ld.global.nc.f32 %f113, [%rd16 + 128];
    ld.global.nc.f32 %f114, [%rd16 + 256];
    ld.global.nc.f32 %f115, [%rd16 + 384];
    ld.global.nc.f32 %f116, [%rd16 + 512];
    ld.global.nc.f32 %f117, [%rd16 + 640];
    ld.global.nc.f32 %f118, [%rd16 + 768];
    ld.global.nc.f32 %f119, [%rd16 + 896];
    mul.f32 %f1, %f32, %f96;
    fma.rn.f32 %f1, %f33, %f97, %f1;
    fma.rn.f32 %f1, %f34, %f98, %f1;
    fma.rn.f32 %f1, %f35, %f99, %f1;
    fma.rn.f32 %f1, %f36, %f100, %f1;
    fma.rn.f32 %f1, %f37, %f101, %f1;
    fma.rn.f32 %f1, %f38, %f102, %f1;
    fma.rn.f32 %f1, %f39, %f103, %f1;

L_w256_kred:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;

    max.f32 %f22, %f20, %f1;
    sub.f32 %f23, %f20, %f22; mul.f32 %f23, %f23, 0f3FB8AA3B; ex2.approx.f32 %f23, %f23;
    sub.f32 %f24, %f1, %f22;  mul.f32 %f24, %f24, 0f3FB8AA3B; ex2.approx.f32 %f24, %f24;
    mov.f32 %f20, %f22;
    fma.rn.f32 %f21, %f21, %f23, %f24;

    // Unrolled V accumulate (already prefetched into registers)
    mul.f32 %f64, %f64, %f23;
    mul.f32 %f65, %f65, %f23;
    mul.f32 %f66, %f66, %f23;
    mul.f32 %f67, %f67, %f23;
    mul.f32 %f68, %f68, %f23;
    mul.f32 %f69, %f69, %f23;
    mul.f32 %f70, %f70, %f23;
    mul.f32 %f71, %f71, %f23;

    @%p3 bra L_w256_v_f32;
    @%p4 bra L_w256_v_f16;
    cvt.rn.f32.s32 %f3, %rs8; mul.f32 %f2, %f112, %f3; fma.rn.f32 %f64, %f2, %f24, %f64;
    cvt.rn.f32.s32 %f3, %rs9; mul.f32 %f2, %f113, %f3; fma.rn.f32 %f65, %f2, %f24, %f65;
    cvt.rn.f32.s32 %f3, %rs10; mul.f32 %f2, %f114, %f3; fma.rn.f32 %f66, %f2, %f24, %f66;
    cvt.rn.f32.s32 %f3, %rs11; mul.f32 %f2, %f115, %f3; fma.rn.f32 %f67, %f2, %f24, %f67;
    cvt.rn.f32.s32 %f3, %rs12; mul.f32 %f2, %f116, %f3; fma.rn.f32 %f68, %f2, %f24, %f68;
    cvt.rn.f32.s32 %f3, %rs13; mul.f32 %f2, %f117, %f3; fma.rn.f32 %f69, %f2, %f24, %f69;
    cvt.rn.f32.s32 %f3, %rs14; mul.f32 %f2, %f118, %f3; fma.rn.f32 %f70, %f2, %f24, %f70;
    cvt.rn.f32.s32 %f3, %rs15; mul.f32 %f2, %f119, %f3; fma.rn.f32 %f71, %f2, %f24, %f71;
    bra L_w256_next;
L_w256_v_f16:
    cvt.f32.f16 %f2, %h8; fma.rn.f32 %f64, %f2, %f24, %f64;
    cvt.f32.f16 %f2, %h9; fma.rn.f32 %f65, %f2, %f24, %f65;
    cvt.f32.f16 %f2, %h10; fma.rn.f32 %f66, %f2, %f24, %f66;
    cvt.f32.f16 %f2, %h11; fma.rn.f32 %f67, %f2, %f24, %f67;
    cvt.f32.f16 %f2, %h12; fma.rn.f32 %f68, %f2, %f24, %f68;
    cvt.f32.f16 %f2, %h13; fma.rn.f32 %f69, %f2, %f24, %f69;
    cvt.f32.f16 %f2, %h14; fma.rn.f32 %f70, %f2, %f24, %f70;
    cvt.f32.f16 %f2, %h15; fma.rn.f32 %f71, %f2, %f24, %f71;
    bra L_w256_next;
L_w256_v_f32:
    fma.rn.f32 %f64, %f112, %f24, %f64;
    fma.rn.f32 %f65, %f113, %f24, %f65;
    fma.rn.f32 %f66, %f114, %f24, %f66;
    fma.rn.f32 %f67, %f115, %f24, %f67;
    fma.rn.f32 %f68, %f116, %f24, %f68;
    fma.rn.f32 %f69, %f117, %f24, %f69;
    fma.rn.f32 %f70, %f118, %f24, %f70;
    fma.rn.f32 %f71, %f119, %f24, %f71;

L_w256_next:
    add.u32 %r23, %r23, 4;
    bra L_w256_ploop;

L_w256_merge:
    setp.eq.u32 %p6, %r11, 0;
    @%p6 mul.wide.u32 %rd14, %r10, 4;
    @%p6 mov.u64 %rd15, sm_m; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f20;
    @%p6 mov.u64 %rd15, sm_l; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f21;

    mul.lo.u32 %r24, %r10, 256;
    mov.u64 %rd15, sm_o;
    mul.wide.u32 %rd14, %r24, 4; add.u64 %rd15, %rd15, %rd14;
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f64;
    st.shared.f32 [%rd15 + 128], %f65;
    st.shared.f32 [%rd15 + 256], %f66;
    st.shared.f32 [%rd15 + 384], %f67;
    st.shared.f32 [%rd15 + 512], %f68;
    st.shared.f32 [%rd15 + 640], %f69;
    st.shared.f32 [%rd15 + 768], %f70;
    st.shared.f32 [%rd15 + 896], %f71;
    bar.sync 0;

    // Merge 4 warps into split result (m_s, l_s, o_s[0..hd])
    ld.shared.f32 %f1, [sm_m];
    ld.shared.f32 %f2, [sm_m + 4];
    ld.shared.f32 %f3, [sm_m + 8];
    ld.shared.f32 %f4, [sm_m + 12];
    max.f32 %f5, %f1, %f2;
    max.f32 %f6, %f3, %f4;
    max.f32 %f5, %f5, %f6; // m_s

    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1;
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;

    ld.shared.f32 %f6, [sm_l];
    ld.shared.f32 %f7, [sm_l + 4];
    ld.shared.f32 %f8, [sm_l + 8];
    ld.shared.f32 %f9, [sm_l + 12];
    mul.f32 %f10, %f6, %f1;
    fma.rn.f32 %f10, %f7, %f2, %f10;
    fma.rn.f32 %f10, %f8, %f3, %f10;
    fma.rn.f32 %f10, %f9, %f4, %f10; // l_s

    // idx = h * nsplits + s
    mad.lo.u32 %r25, %r7, %r6, %r8;
    setp.eq.u32 %p6, %r9, 0;
    @%p6 mul.wide.u32 %rd14, %r25, 4;
    @%p6 add.u64 %rd15, %rd3, %rd14; @%p6 st.global.f32 [%rd15], %f5;
    @%p6 add.u64 %rd15, %rd4, %rd14; @%p6 st.global.f32 [%rd15], %f10;

    // Write merged o for elements e = tid, tid+128, ... < hd
    mov.u32 %r15, %r9;
L_w256_wr:
    setp.ge.u32 %p6, %r15, %r2;
    @%p6 bra L_w256_exit;
    mul.wide.u32 %rd14, %r15, 4;
    mov.u64 %rd15, sm_o; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f25, [%rd15];
    ld.shared.f32 %f26, [%rd15 + 1024];
    mul.f32 %f27, %f25, %f1;
    fma.rn.f32 %f27, %f26, %f2, %f27;
    ld.shared.f32 %f25, [%rd15 + 2048];
    ld.shared.f32 %f26, [%rd15 + 3072];
    fma.rn.f32 %f27, %f25, %f3, %f27;
    fma.rn.f32 %f27, %f26, %f4, %f27;

    mul.wide.u32 %rd16, %r25, %r2;
    cvt.u64.u32 %rd17, %r15;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd5, %rd16;
    st.global.f32 [%rd16], %f27;
    add.u32 %r15, %r15, 128;
    bra L_w256_wr;
L_w256_exit:
    ret;
}

// =========================================================================
// Split-K FlashDecoding Pass 1 for hd = 512 (Gemma-4 global layers).
// Generalized from attn_splitk_p1_hd128: 16 unrolled 32-wide chunks,
// register accumulators, identical online-softmax math and scratch layout.
// Grid: (heads, num_splits, 1), Block: (128, 1, 1)  [4 warps/split]
// =========================================================================
.visible .entry attn_splitk_p1_hd512(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_sm,
    .param .u64 p_sl,
    .param .u64 p_so,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .u32 p_nsplits,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 sq[512];
    .shared .align 4 .f32 sm_m[4];
    .shared .align 4 .f32 sm_l[4];
    .shared .align 4 .f32 sm_o[2048]; // 4 * 512

    .reg .u64 %rd<28>;
    .reg .u32 %r<48>;
    .reg .s32 %rs<32>;
    .reg .b16 %h<32>;
    .reg .f32 %f<128>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_sm];
    ld.param.u64 %rd4, [p_sl];
    ld.param.u64 %rd5, [p_so];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_kv_fmt];
    ld.param.u32 %r6, [p_nsplits];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;    // head h
    mov.u32 %r8, %ctaid.y;    // split s
    mov.u32 %r9, %tid.x;      // 0..127
    shr.u32 %r10, %r9, 5;     // warp 0..3
    and.b32 %r11, %r9, 31;    // lane 0..31

    // kv_head = h * kvh / heads
    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;

    // start_p = (win > 0 && pos + 1 > win) ? (pos + 1 - win) : 0
    add.u32 %r13, %r3, 1;     // end_all = pos + 1
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_w512_sp;
    setp.le.u32 %p0, %r13, %r4;
    @%p0 bra L_w512_sp;
    sub.u32 %r14, %r13, %r4;
L_w512_sp:
    sub.u32 %r15, %r13, %r14; // total_len
    // chunk = (total_len + nsplits - 1) / nsplits
    add.u32 %r16, %r15, %r6;
    sub.u32 %r16, %r16, 1;
    div.u32 %r16, %r16, %r6;
    mul.lo.u32 %r17, %r8, %r16;
    add.u32 %r17, %r14, %r17; // split_start
    add.u32 %r18, %r17, %r16;
    min.u32 %r18, %r18, %r13; // split_end

    // Load q[h, 0..hd] into shared sq[] (stride-128 loop, hd > 128 threads)
    mul.wide.u32 %rd6, %r7, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    mov.u32 %r19, %r9;
L_w512_ldq:
    setp.ge.u32 %p0, %r19, %r2;
    @%p0 bra L_w512_ldq_done;
    mul.wide.u32 %rd7, %r19, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f1, [%rd8];
    mov.u64 %rd9, sq;
    add.u64 %rd9, %rd9, %rd7;
    st.shared.f32 [%rd9], %f1;
    add.u32 %r19, %r19, 128;
    bra L_w512_ldq;
L_w512_ldq_done:
    bar.sync 0;

    // Load q for this lane into registers: q_c = sq[lane + 32c]
    mul.wide.u32 %rd7, %r11, 4;
    mov.u64 %rd9, sq;
    add.u64 %rd9, %rd9, %rd7;
    ld.shared.f32 %f32, [%rd9];
    ld.shared.f32 %f33, [%rd9 + 128];
    ld.shared.f32 %f34, [%rd9 + 256];
    ld.shared.f32 %f35, [%rd9 + 384];
    ld.shared.f32 %f36, [%rd9 + 512];
    ld.shared.f32 %f37, [%rd9 + 640];
    ld.shared.f32 %f38, [%rd9 + 768];
    ld.shared.f32 %f39, [%rd9 + 896];
    ld.shared.f32 %f40, [%rd9 + 1024];
    ld.shared.f32 %f41, [%rd9 + 1152];
    ld.shared.f32 %f42, [%rd9 + 1280];
    ld.shared.f32 %f43, [%rd9 + 1408];
    ld.shared.f32 %f44, [%rd9 + 1536];
    ld.shared.f32 %f45, [%rd9 + 1664];
    ld.shared.f32 %f46, [%rd9 + 1792];
    ld.shared.f32 %f47, [%rd9 + 1920];

    // Online softmax accumulators: m (%f20), l (%f21), acc_c
    mov.f32 %f20, 0fFF7FFFFF;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f64, 0f00000000;
    mov.f32 %f65, 0f00000000;
    mov.f32 %f66, 0f00000000;
    mov.f32 %f67, 0f00000000;
    mov.f32 %f68, 0f00000000;
    mov.f32 %f69, 0f00000000;
    mov.f32 %f70, 0f00000000;
    mov.f32 %f71, 0f00000000;
    mov.f32 %f72, 0f00000000;
    mov.f32 %f73, 0f00000000;
    mov.f32 %f74, 0f00000000;
    mov.f32 %f75, 0f00000000;
    mov.f32 %f76, 0f00000000;
    mov.f32 %f77, 0f00000000;
    mov.f32 %f78, 0f00000000;
    mov.f32 %f79, 0f00000000;

    mul.lo.u32 %r20, %r1, %r2; // kv_dim
    setp.eq.u32 %p3, %r5, 0;   // F32
    setp.eq.u32 %p4, %r5, 1;   // F16
    @%p3 bra L_w512_sf32;
    @%p4 bra L_w512_sf16;
    shr.u32 %r21, %r20, 5; mul.lo.u32 %r21, %r21, 36;
    shr.u32 %r19, %r2, 5; mul.lo.u32 %r22, %r12, %r19; mul.wide.u32 %rd10, %r22, 36;
    bra L_w512_linit;
L_w512_sf16:
    shl.b32 %r21, %r20, 1;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 2;
    bra L_w512_linit;
L_w512_sf32:
    shl.b32 %r21, %r20, 2;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 4;

L_w512_linit:
    add.u32 %r23, %r17, %r10; // p = split_start + warp
L_w512_ploop:
    setp.ge.u32 %p5, %r23, %r18;
    @%p5 bra L_w512_merge;

    mul.wide.u32 %rd11, %r23, %r21;
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; // k_ptr
    add.u64 %rd13, %rd2, %rd11; // v_ptr

    // Unrolled K loads + overlapped V prefetch (all chunks, zero inner loop)
    @%p3 bra L_w512_k_f32;
    @%p4 bra L_w512_k_f16;
    // Q8_0 K + V overlapped non-blocking loads into distinct registers
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd16, %rd13, 4; add.u64 %rd16, %rd16, %rd14;
    ld.global.nc.f32 %f96, [%rd12];
    ld.global.nc.s8 %rs0, [%rd15];
    ld.global.nc.f32 %f97, [%rd12 + 36];
    ld.global.nc.s8 %rs1, [%rd15 + 36];
    ld.global.nc.f32 %f98, [%rd12 + 72];
    ld.global.nc.s8 %rs2, [%rd15 + 72];
    ld.global.nc.f32 %f99, [%rd12 + 108];
    ld.global.nc.s8 %rs3, [%rd15 + 108];
    ld.global.nc.f32 %f100, [%rd12 + 144];
    ld.global.nc.s8 %rs4, [%rd15 + 144];
    ld.global.nc.f32 %f101, [%rd12 + 180];
    ld.global.nc.s8 %rs5, [%rd15 + 180];
    ld.global.nc.f32 %f102, [%rd12 + 216];
    ld.global.nc.s8 %rs6, [%rd15 + 216];
    ld.global.nc.f32 %f103, [%rd12 + 252];
    ld.global.nc.s8 %rs7, [%rd15 + 252];
    ld.global.nc.f32 %f104, [%rd12 + 288];
    ld.global.nc.s8 %rs8, [%rd15 + 288];
    ld.global.nc.f32 %f105, [%rd12 + 324];
    ld.global.nc.s8 %rs9, [%rd15 + 324];
    ld.global.nc.f32 %f106, [%rd12 + 360];
    ld.global.nc.s8 %rs10, [%rd15 + 360];
    ld.global.nc.f32 %f107, [%rd12 + 396];
    ld.global.nc.s8 %rs11, [%rd15 + 396];
    ld.global.nc.f32 %f108, [%rd12 + 432];
    ld.global.nc.s8 %rs12, [%rd15 + 432];
    ld.global.nc.f32 %f109, [%rd12 + 468];
    ld.global.nc.s8 %rs13, [%rd15 + 468];
    ld.global.nc.f32 %f110, [%rd12 + 504];
    ld.global.nc.s8 %rs14, [%rd15 + 504];
    ld.global.nc.f32 %f111, [%rd12 + 540];
    ld.global.nc.s8 %rs15, [%rd15 + 540];
    ld.global.nc.f32 %f112, [%rd13];
    ld.global.nc.s8 %rs16, [%rd16];
    ld.global.nc.f32 %f113, [%rd13 + 36];
    ld.global.nc.s8 %rs17, [%rd16 + 36];
    ld.global.nc.f32 %f114, [%rd13 + 72];
    ld.global.nc.s8 %rs18, [%rd16 + 72];
    ld.global.nc.f32 %f115, [%rd13 + 108];
    ld.global.nc.s8 %rs19, [%rd16 + 108];
    ld.global.nc.f32 %f116, [%rd13 + 144];
    ld.global.nc.s8 %rs20, [%rd16 + 144];
    ld.global.nc.f32 %f117, [%rd13 + 180];
    ld.global.nc.s8 %rs21, [%rd16 + 180];
    ld.global.nc.f32 %f118, [%rd13 + 216];
    ld.global.nc.s8 %rs22, [%rd16 + 216];
    ld.global.nc.f32 %f119, [%rd13 + 252];
    ld.global.nc.s8 %rs23, [%rd16 + 252];
    ld.global.nc.f32 %f120, [%rd13 + 288];
    ld.global.nc.s8 %rs24, [%rd16 + 288];
    ld.global.nc.f32 %f121, [%rd13 + 324];
    ld.global.nc.s8 %rs25, [%rd16 + 324];
    ld.global.nc.f32 %f122, [%rd13 + 360];
    ld.global.nc.s8 %rs26, [%rd16 + 360];
    ld.global.nc.f32 %f123, [%rd13 + 396];
    ld.global.nc.s8 %rs27, [%rd16 + 396];
    ld.global.nc.f32 %f124, [%rd13 + 432];
    ld.global.nc.s8 %rs28, [%rd16 + 432];
    ld.global.nc.f32 %f125, [%rd13 + 468];
    ld.global.nc.s8 %rs29, [%rd16 + 468];
    ld.global.nc.f32 %f126, [%rd13 + 504];
    ld.global.nc.s8 %rs30, [%rd16 + 504];
    ld.global.nc.f32 %f127, [%rd13 + 540];
    ld.global.nc.s8 %rs31, [%rd16 + 540];
    cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f96, %f3; mul.f32 %f1, %f32, %f2;
    cvt.rn.f32.s32 %f3, %rs1; mul.f32 %f2, %f97, %f3; fma.rn.f32 %f1, %f33, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs2; mul.f32 %f2, %f98, %f3; fma.rn.f32 %f1, %f34, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs3; mul.f32 %f2, %f99, %f3; fma.rn.f32 %f1, %f35, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs4; mul.f32 %f2, %f100, %f3; fma.rn.f32 %f1, %f36, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs5; mul.f32 %f2, %f101, %f3; fma.rn.f32 %f1, %f37, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs6; mul.f32 %f2, %f102, %f3; fma.rn.f32 %f1, %f38, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs7; mul.f32 %f2, %f103, %f3; fma.rn.f32 %f1, %f39, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs8; mul.f32 %f2, %f104, %f3; fma.rn.f32 %f1, %f40, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs9; mul.f32 %f2, %f105, %f3; fma.rn.f32 %f1, %f41, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs10; mul.f32 %f2, %f106, %f3; fma.rn.f32 %f1, %f42, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs11; mul.f32 %f2, %f107, %f3; fma.rn.f32 %f1, %f43, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs12; mul.f32 %f2, %f108, %f3; fma.rn.f32 %f1, %f44, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs13; mul.f32 %f2, %f109, %f3; fma.rn.f32 %f1, %f45, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs14; mul.f32 %f2, %f110, %f3; fma.rn.f32 %f1, %f46, %f2, %f1;
    cvt.rn.f32.s32 %f3, %rs15; mul.f32 %f2, %f111, %f3; fma.rn.f32 %f1, %f47, %f2, %f1;
    bra L_w512_kred;
L_w512_k_f16:
    mul.wide.u32 %rd14, %r11, 2; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.b16 %h0, [%rd15];
    ld.global.nc.b16 %h1, [%rd15 + 64];
    ld.global.nc.b16 %h2, [%rd15 + 128];
    ld.global.nc.b16 %h3, [%rd15 + 192];
    ld.global.nc.b16 %h4, [%rd15 + 256];
    ld.global.nc.b16 %h5, [%rd15 + 320];
    ld.global.nc.b16 %h6, [%rd15 + 384];
    ld.global.nc.b16 %h7, [%rd15 + 448];
    ld.global.nc.b16 %h8, [%rd15 + 512];
    ld.global.nc.b16 %h9, [%rd15 + 576];
    ld.global.nc.b16 %h10, [%rd15 + 640];
    ld.global.nc.b16 %h11, [%rd15 + 704];
    ld.global.nc.b16 %h12, [%rd15 + 768];
    ld.global.nc.b16 %h13, [%rd15 + 832];
    ld.global.nc.b16 %h14, [%rd15 + 896];
    ld.global.nc.b16 %h15, [%rd15 + 960];
    ld.global.nc.b16 %h16, [%rd16];
    ld.global.nc.b16 %h17, [%rd16 + 64];
    ld.global.nc.b16 %h18, [%rd16 + 128];
    ld.global.nc.b16 %h19, [%rd16 + 192];
    ld.global.nc.b16 %h20, [%rd16 + 256];
    ld.global.nc.b16 %h21, [%rd16 + 320];
    ld.global.nc.b16 %h22, [%rd16 + 384];
    ld.global.nc.b16 %h23, [%rd16 + 448];
    ld.global.nc.b16 %h24, [%rd16 + 512];
    ld.global.nc.b16 %h25, [%rd16 + 576];
    ld.global.nc.b16 %h26, [%rd16 + 640];
    ld.global.nc.b16 %h27, [%rd16 + 704];
    ld.global.nc.b16 %h28, [%rd16 + 768];
    ld.global.nc.b16 %h29, [%rd16 + 832];
    ld.global.nc.b16 %h30, [%rd16 + 896];
    ld.global.nc.b16 %h31, [%rd16 + 960];
    cvt.f32.f16 %f2, %h0; mul.f32 %f1, %f32, %f2;
    cvt.f32.f16 %f2, %h1; fma.rn.f32 %f1, %f33, %f2, %f1;
    cvt.f32.f16 %f2, %h2; fma.rn.f32 %f1, %f34, %f2, %f1;
    cvt.f32.f16 %f2, %h3; fma.rn.f32 %f1, %f35, %f2, %f1;
    cvt.f32.f16 %f2, %h4; fma.rn.f32 %f1, %f36, %f2, %f1;
    cvt.f32.f16 %f2, %h5; fma.rn.f32 %f1, %f37, %f2, %f1;
    cvt.f32.f16 %f2, %h6; fma.rn.f32 %f1, %f38, %f2, %f1;
    cvt.f32.f16 %f2, %h7; fma.rn.f32 %f1, %f39, %f2, %f1;
    cvt.f32.f16 %f2, %h8; fma.rn.f32 %f1, %f40, %f2, %f1;
    cvt.f32.f16 %f2, %h9; fma.rn.f32 %f1, %f41, %f2, %f1;
    cvt.f32.f16 %f2, %h10; fma.rn.f32 %f1, %f42, %f2, %f1;
    cvt.f32.f16 %f2, %h11; fma.rn.f32 %f1, %f43, %f2, %f1;
    cvt.f32.f16 %f2, %h12; fma.rn.f32 %f1, %f44, %f2, %f1;
    cvt.f32.f16 %f2, %h13; fma.rn.f32 %f1, %f45, %f2, %f1;
    cvt.f32.f16 %f2, %h14; fma.rn.f32 %f1, %f46, %f2, %f1;
    cvt.f32.f16 %f2, %h15; fma.rn.f32 %f1, %f47, %f2, %f1;
    bra L_w512_kred;
L_w512_k_f32:
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.f32 %f96, [%rd15];
    ld.global.nc.f32 %f97, [%rd15 + 128];
    ld.global.nc.f32 %f98, [%rd15 + 256];
    ld.global.nc.f32 %f99, [%rd15 + 384];
    ld.global.nc.f32 %f100, [%rd15 + 512];
    ld.global.nc.f32 %f101, [%rd15 + 640];
    ld.global.nc.f32 %f102, [%rd15 + 768];
    ld.global.nc.f32 %f103, [%rd15 + 896];
    ld.global.nc.f32 %f104, [%rd15 + 1024];
    ld.global.nc.f32 %f105, [%rd15 + 1152];
    ld.global.nc.f32 %f106, [%rd15 + 1280];
    ld.global.nc.f32 %f107, [%rd15 + 1408];
    ld.global.nc.f32 %f108, [%rd15 + 1536];
    ld.global.nc.f32 %f109, [%rd15 + 1664];
    ld.global.nc.f32 %f110, [%rd15 + 1792];
    ld.global.nc.f32 %f111, [%rd15 + 1920];
    ld.global.nc.f32 %f112, [%rd16];
    ld.global.nc.f32 %f113, [%rd16 + 128];
    ld.global.nc.f32 %f114, [%rd16 + 256];
    ld.global.nc.f32 %f115, [%rd16 + 384];
    ld.global.nc.f32 %f116, [%rd16 + 512];
    ld.global.nc.f32 %f117, [%rd16 + 640];
    ld.global.nc.f32 %f118, [%rd16 + 768];
    ld.global.nc.f32 %f119, [%rd16 + 896];
    ld.global.nc.f32 %f120, [%rd16 + 1024];
    ld.global.nc.f32 %f121, [%rd16 + 1152];
    ld.global.nc.f32 %f122, [%rd16 + 1280];
    ld.global.nc.f32 %f123, [%rd16 + 1408];
    ld.global.nc.f32 %f124, [%rd16 + 1536];
    ld.global.nc.f32 %f125, [%rd16 + 1664];
    ld.global.nc.f32 %f126, [%rd16 + 1792];
    ld.global.nc.f32 %f127, [%rd16 + 1920];
    mul.f32 %f1, %f32, %f96;
    fma.rn.f32 %f1, %f33, %f97, %f1;
    fma.rn.f32 %f1, %f34, %f98, %f1;
    fma.rn.f32 %f1, %f35, %f99, %f1;
    fma.rn.f32 %f1, %f36, %f100, %f1;
    fma.rn.f32 %f1, %f37, %f101, %f1;
    fma.rn.f32 %f1, %f38, %f102, %f1;
    fma.rn.f32 %f1, %f39, %f103, %f1;
    fma.rn.f32 %f1, %f40, %f104, %f1;
    fma.rn.f32 %f1, %f41, %f105, %f1;
    fma.rn.f32 %f1, %f42, %f106, %f1;
    fma.rn.f32 %f1, %f43, %f107, %f1;
    fma.rn.f32 %f1, %f44, %f108, %f1;
    fma.rn.f32 %f1, %f45, %f109, %f1;
    fma.rn.f32 %f1, %f46, %f110, %f1;
    fma.rn.f32 %f1, %f47, %f111, %f1;

L_w512_kred:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;

    max.f32 %f22, %f20, %f1;
    sub.f32 %f23, %f20, %f22; mul.f32 %f23, %f23, 0f3FB8AA3B; ex2.approx.f32 %f23, %f23;
    sub.f32 %f24, %f1, %f22;  mul.f32 %f24, %f24, 0f3FB8AA3B; ex2.approx.f32 %f24, %f24;
    mov.f32 %f20, %f22;
    fma.rn.f32 %f21, %f21, %f23, %f24;

    // Unrolled V accumulate (already prefetched into registers)
    mul.f32 %f64, %f64, %f23;
    mul.f32 %f65, %f65, %f23;
    mul.f32 %f66, %f66, %f23;
    mul.f32 %f67, %f67, %f23;
    mul.f32 %f68, %f68, %f23;
    mul.f32 %f69, %f69, %f23;
    mul.f32 %f70, %f70, %f23;
    mul.f32 %f71, %f71, %f23;
    mul.f32 %f72, %f72, %f23;
    mul.f32 %f73, %f73, %f23;
    mul.f32 %f74, %f74, %f23;
    mul.f32 %f75, %f75, %f23;
    mul.f32 %f76, %f76, %f23;
    mul.f32 %f77, %f77, %f23;
    mul.f32 %f78, %f78, %f23;
    mul.f32 %f79, %f79, %f23;

    @%p3 bra L_w512_v_f32;
    @%p4 bra L_w512_v_f16;
    cvt.rn.f32.s32 %f3, %rs16; mul.f32 %f2, %f112, %f3; fma.rn.f32 %f64, %f2, %f24, %f64;
    cvt.rn.f32.s32 %f3, %rs17; mul.f32 %f2, %f113, %f3; fma.rn.f32 %f65, %f2, %f24, %f65;
    cvt.rn.f32.s32 %f3, %rs18; mul.f32 %f2, %f114, %f3; fma.rn.f32 %f66, %f2, %f24, %f66;
    cvt.rn.f32.s32 %f3, %rs19; mul.f32 %f2, %f115, %f3; fma.rn.f32 %f67, %f2, %f24, %f67;
    cvt.rn.f32.s32 %f3, %rs20; mul.f32 %f2, %f116, %f3; fma.rn.f32 %f68, %f2, %f24, %f68;
    cvt.rn.f32.s32 %f3, %rs21; mul.f32 %f2, %f117, %f3; fma.rn.f32 %f69, %f2, %f24, %f69;
    cvt.rn.f32.s32 %f3, %rs22; mul.f32 %f2, %f118, %f3; fma.rn.f32 %f70, %f2, %f24, %f70;
    cvt.rn.f32.s32 %f3, %rs23; mul.f32 %f2, %f119, %f3; fma.rn.f32 %f71, %f2, %f24, %f71;
    cvt.rn.f32.s32 %f3, %rs24; mul.f32 %f2, %f120, %f3; fma.rn.f32 %f72, %f2, %f24, %f72;
    cvt.rn.f32.s32 %f3, %rs25; mul.f32 %f2, %f121, %f3; fma.rn.f32 %f73, %f2, %f24, %f73;
    cvt.rn.f32.s32 %f3, %rs26; mul.f32 %f2, %f122, %f3; fma.rn.f32 %f74, %f2, %f24, %f74;
    cvt.rn.f32.s32 %f3, %rs27; mul.f32 %f2, %f123, %f3; fma.rn.f32 %f75, %f2, %f24, %f75;
    cvt.rn.f32.s32 %f3, %rs28; mul.f32 %f2, %f124, %f3; fma.rn.f32 %f76, %f2, %f24, %f76;
    cvt.rn.f32.s32 %f3, %rs29; mul.f32 %f2, %f125, %f3; fma.rn.f32 %f77, %f2, %f24, %f77;
    cvt.rn.f32.s32 %f3, %rs30; mul.f32 %f2, %f126, %f3; fma.rn.f32 %f78, %f2, %f24, %f78;
    cvt.rn.f32.s32 %f3, %rs31; mul.f32 %f2, %f127, %f3; fma.rn.f32 %f79, %f2, %f24, %f79;
    bra L_w512_next;
L_w512_v_f16:
    cvt.f32.f16 %f2, %h16; fma.rn.f32 %f64, %f2, %f24, %f64;
    cvt.f32.f16 %f2, %h17; fma.rn.f32 %f65, %f2, %f24, %f65;
    cvt.f32.f16 %f2, %h18; fma.rn.f32 %f66, %f2, %f24, %f66;
    cvt.f32.f16 %f2, %h19; fma.rn.f32 %f67, %f2, %f24, %f67;
    cvt.f32.f16 %f2, %h20; fma.rn.f32 %f68, %f2, %f24, %f68;
    cvt.f32.f16 %f2, %h21; fma.rn.f32 %f69, %f2, %f24, %f69;
    cvt.f32.f16 %f2, %h22; fma.rn.f32 %f70, %f2, %f24, %f70;
    cvt.f32.f16 %f2, %h23; fma.rn.f32 %f71, %f2, %f24, %f71;
    cvt.f32.f16 %f2, %h24; fma.rn.f32 %f72, %f2, %f24, %f72;
    cvt.f32.f16 %f2, %h25; fma.rn.f32 %f73, %f2, %f24, %f73;
    cvt.f32.f16 %f2, %h26; fma.rn.f32 %f74, %f2, %f24, %f74;
    cvt.f32.f16 %f2, %h27; fma.rn.f32 %f75, %f2, %f24, %f75;
    cvt.f32.f16 %f2, %h28; fma.rn.f32 %f76, %f2, %f24, %f76;
    cvt.f32.f16 %f2, %h29; fma.rn.f32 %f77, %f2, %f24, %f77;
    cvt.f32.f16 %f2, %h30; fma.rn.f32 %f78, %f2, %f24, %f78;
    cvt.f32.f16 %f2, %h31; fma.rn.f32 %f79, %f2, %f24, %f79;
    bra L_w512_next;
L_w512_v_f32:
    fma.rn.f32 %f64, %f112, %f24, %f64;
    fma.rn.f32 %f65, %f113, %f24, %f65;
    fma.rn.f32 %f66, %f114, %f24, %f66;
    fma.rn.f32 %f67, %f115, %f24, %f67;
    fma.rn.f32 %f68, %f116, %f24, %f68;
    fma.rn.f32 %f69, %f117, %f24, %f69;
    fma.rn.f32 %f70, %f118, %f24, %f70;
    fma.rn.f32 %f71, %f119, %f24, %f71;
    fma.rn.f32 %f72, %f120, %f24, %f72;
    fma.rn.f32 %f73, %f121, %f24, %f73;
    fma.rn.f32 %f74, %f122, %f24, %f74;
    fma.rn.f32 %f75, %f123, %f24, %f75;
    fma.rn.f32 %f76, %f124, %f24, %f76;
    fma.rn.f32 %f77, %f125, %f24, %f77;
    fma.rn.f32 %f78, %f126, %f24, %f78;
    fma.rn.f32 %f79, %f127, %f24, %f79;

L_w512_next:
    add.u32 %r23, %r23, 4;
    bra L_w512_ploop;

L_w512_merge:
    setp.eq.u32 %p6, %r11, 0;
    @%p6 mul.wide.u32 %rd14, %r10, 4;
    @%p6 mov.u64 %rd15, sm_m; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f20;
    @%p6 mov.u64 %rd15, sm_l; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f21;

    mul.lo.u32 %r24, %r10, 512;
    mov.u64 %rd15, sm_o;
    mul.wide.u32 %rd14, %r24, 4; add.u64 %rd15, %rd15, %rd14;
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f64;
    st.shared.f32 [%rd15 + 128], %f65;
    st.shared.f32 [%rd15 + 256], %f66;
    st.shared.f32 [%rd15 + 384], %f67;
    st.shared.f32 [%rd15 + 512], %f68;
    st.shared.f32 [%rd15 + 640], %f69;
    st.shared.f32 [%rd15 + 768], %f70;
    st.shared.f32 [%rd15 + 896], %f71;
    st.shared.f32 [%rd15 + 1024], %f72;
    st.shared.f32 [%rd15 + 1152], %f73;
    st.shared.f32 [%rd15 + 1280], %f74;
    st.shared.f32 [%rd15 + 1408], %f75;
    st.shared.f32 [%rd15 + 1536], %f76;
    st.shared.f32 [%rd15 + 1664], %f77;
    st.shared.f32 [%rd15 + 1792], %f78;
    st.shared.f32 [%rd15 + 1920], %f79;
    bar.sync 0;

    // Merge 4 warps into split result (m_s, l_s, o_s[0..hd])
    ld.shared.f32 %f1, [sm_m];
    ld.shared.f32 %f2, [sm_m + 4];
    ld.shared.f32 %f3, [sm_m + 8];
    ld.shared.f32 %f4, [sm_m + 12];
    max.f32 %f5, %f1, %f2;
    max.f32 %f6, %f3, %f4;
    max.f32 %f5, %f5, %f6; // m_s

    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1;
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;

    ld.shared.f32 %f6, [sm_l];
    ld.shared.f32 %f7, [sm_l + 4];
    ld.shared.f32 %f8, [sm_l + 8];
    ld.shared.f32 %f9, [sm_l + 12];
    mul.f32 %f10, %f6, %f1;
    fma.rn.f32 %f10, %f7, %f2, %f10;
    fma.rn.f32 %f10, %f8, %f3, %f10;
    fma.rn.f32 %f10, %f9, %f4, %f10; // l_s

    // idx = h * nsplits + s
    mad.lo.u32 %r25, %r7, %r6, %r8;
    setp.eq.u32 %p6, %r9, 0;
    @%p6 mul.wide.u32 %rd14, %r25, 4;
    @%p6 add.u64 %rd15, %rd3, %rd14; @%p6 st.global.f32 [%rd15], %f5;
    @%p6 add.u64 %rd15, %rd4, %rd14; @%p6 st.global.f32 [%rd15], %f10;

    // Write merged o for elements e = tid, tid+128, ... < hd
    mov.u32 %r15, %r9;
L_w512_wr:
    setp.ge.u32 %p6, %r15, %r2;
    @%p6 bra L_w512_exit;
    mul.wide.u32 %rd14, %r15, 4;
    mov.u64 %rd15, sm_o; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f25, [%rd15];
    ld.shared.f32 %f26, [%rd15 + 2048];
    mul.f32 %f27, %f25, %f1;
    fma.rn.f32 %f27, %f26, %f2, %f27;
    ld.shared.f32 %f25, [%rd15 + 4096];
    ld.shared.f32 %f26, [%rd15 + 6144];
    fma.rn.f32 %f27, %f25, %f3, %f27;
    fma.rn.f32 %f27, %f26, %f4, %f27;

    mul.wide.u32 %rd16, %r25, %r2;
    cvt.u64.u32 %rd17, %r15;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd5, %rd16;
    st.global.f32 [%rd16], %f27;
    add.u32 %r15, %r15, 128;
    bra L_w512_wr;
L_w512_exit:
    ret;
}
"#;

pub const PTX_DP4A_KERNELS: &str = r#"
// =========================================================================
// Quantize f32 activation vector x[0..n] -> Q8_1 blocks (40 bytes / 32 elems)
// Layout per block b:
//   [0..4)  f32 d = max(|x|) / 127.0
//   [4..8)  f32 s = d * sum(q_i)
//   [8..40) 32 x int8 (8 x u32, packed 4 int8s per u32)
// Grid: (ceil(n / 128), 1, 1), Block: (128, 1, 1)  [4 warps/CTA, 1 warp per 32-elem block]
// =========================================================================
.visible .entry quantize_q8_1(
    .param .u64 p_x,
    .param .u64 p_q8,
    .param .u32 p_nb
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<10>;
    .reg .s32 %rs<6>;
    .reg .f32 %f<8>;
    .reg .pred %p<3>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u32 %r3, [p_nb];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;     // warp 0..3
    and.b32 %r1, %r4, 31;    // lane 0..31
    mov.u32 %r0, %ctaid.x;
    mad.lo.u32 %r0, %r0, 4, %r5; // block b = cta*4 + warp
    setp.ge.u32 %p2, %r0, %r3;
    @%p2 bra L_qq8_exit;

    shl.b32 %r2, %r0, 5;
    add.u32 %r2, %r2, %r1;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.f32 %f0, [%rd2];

    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;

    div.rn.f32 %f3, %f1, 0f42FE0000; // d = amax / 127.0
    setp.gt.f32 %p0, %f3, 0f00000000;
    selp.f32 %f4, %f3, 0f3F800000, %p0;
    div.rn.f32 %f5, %f0, %f4;
    @!%p0 mov.f32 %f5, 0f00000000;
    cvt.rni.s32.f32 %rs0, %f5;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    // Warp sum of q_i for s = d * sum(q_i)
    mov.s32 %rs1, %rs0;
    shfl.sync.bfly.b32 %rs2, %rs1, 16, 31, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 8, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 4, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 2, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 1, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;

    mul.wide.u32 %rd3, %r0, 40;
    add.u64 %rd3, %rd1, %rd3;

    setp.eq.u32 %p1, %r1, 0;
    @%p1 cvt.rn.f32.s32 %f6, %rs1;
    @%p1 mul.f32 %f6, %f6, %f3;
    @%p1 st.global.v2.f32 [%rd3], {%f3, %f6};

    add.u64 %rd4, %rd3, 8;
    cvt.u64.u32 %rd5, %r1;
    add.u64 %rd4, %rd4, %rd5;
    st.global.s8 [%rd4], %rs0;
L_qq8_exit:
    ret;
}

// =========================================================================
// dp4a Q4_K Decode (n=1): 1 row/CTA, 4 warps (128 threads), 8 superblocks/iter
// (16 threads/SB, vdr=2 -> 2x u32 qs loads + 4x dp4a per thread, 128-bit v4.u32
// header load, 100% coalesced 1,152 B/iter contiguous reads, shared-mem warp reduction!)
// Grid: (out, 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_k_dp4a(
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .shared .align 4 .f32 smem[4];
    .reg .u64 %rd<16>;
    .reg .u32 %r<40>;
    .reg .s32 %rs<4>;
    .reg .b16 %h<2>;
    .reg .f32 %f<18>;
    .reg .pred %p<7>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f17, [p_cap];

    mov.u32 %r2, %tid.x;          // 0..127
    shr.u32 %r3, %r2, 5;          // warp 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31

    shr.u32 %r39, %r2, 6;         // half = 0..1 (row within CTA: 2 rows/CTA, 2 warps/row!)
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 1;
    add.u32 %r5, %r5, %r39;       // row = cta*2 + half
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q4kd_exit;

    shr.u32 %r6, %r0, 8;          // nsb = inn / 256
    mul.lo.u32 %r7, %r6, 144;     // row_bytes
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;     // w_row

    // 16 threads per superblock -> 4 superblocks/iter per 2-warp group (100% util on inn=2048/3072/8192!)
    and.b32 %r13, %r2, 63;
    shr.u32 %r13, %r13, 4;        // sb = (tid & 63) / 16 (0..3)
    and.b32 %r34, %r4, 15;        // t = lane % 16 (0..15)
    shr.u32 %r8, %r34, 2;         // g = t / 4 (0..3, 64-elem group)
    and.b32 %r9, %r34, 3;         // c = t % 4 (0..3, 4B chunk in 16B half)

    shl.b32 %r10, %r8, 5;         // g * 32
    shl.b32 %r11, %r9, 2;         // c * 4
    add.u32 %r10, %r10, %r11;
    add.u32 %r10, %r10, 16;       // qs_off0 = 16 + g*32 + c*4 (qs_off1 = +16)
    cvt.u64.u32 %rd4, %r10;

    // Q8_1 block offset for sub-block 2g inside superblock: (2*g) * 40 = g * 80
    mul.lo.u32 %r30, %r8, 80;
    add.u32 %r31, %r11, 8;        // 8 + c*4 inside 40B Q8_1 block (+16 for second half)
    cvt.u64.u32 %rd10, %r30;
    cvt.u64.u32 %rd11, %r31;

    setp.lt.u32 %p1, %r8, 2;
    setp.eq.u32 %p5, %r9, 0;      // c == 0 subtracts dmin*m*s once per sub-block
    and.b32 %r12, %r8, 1;
    shl.b32 %r12, %r12, 4;        // sh = (g & 1) * 16

    mov.f32 %f0, 0f00000000;      // acc
L_q4kd_sb:
    setp.ge.u32 %p2, %r13, %r6;
    @%p2 bra L_q4kd_red;

    mul.wide.u32 %rd5, %r13, 144;
    add.u64 %rd6, %rd0, %rd5;     // sb ptr
    add.u64 %rd7, %rd6, %rd4;     // qs ptr

    // Issue all weight + Q8_1 loads upfront with .nc!
    ld.global.nc.v4.u32 {%r32, %r14, %r15, %r16}, [%rd6];
    ld.global.nc.u32 %r26, [%rd7];
    ld.global.nc.u32 %r35, [%rd7 + 16];

    mul.wide.u32 %rd8, %r13, 320;
    add.u64 %rd8, %rd1, %rd8;
    add.u64 %rd8, %rd8, %rd10;    // q8_1[sb*8 + 2g]
    add.u64 %rd9, %rd8, %rd11;    // + 8 + c*4
    ld.global.nc.v2.f32 {%f7, %f11}, [%rd8];      // d_x0, s_x0
    ld.global.nc.u32 %r29, [%rd9];                // qx0_a
    ld.global.nc.u32 %r36, [%rd9 + 16];           // qx0_b
    ld.global.nc.v2.f32 {%f9, %f12}, [%rd8 + 40]; // d_x1, s_x1
    ld.global.nc.u32 %r38, [%rd9 + 40];           // qx1_a
    ld.global.nc.u32 %r37, [%rd9 + 56];           // qx1_b

    mov.b32 {%h0, %h1}, %r32;
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;

    shr.u32 %r14, %r14, %r12;
    shr.u32 %r15, %r15, %r12;
    shr.u32 %r16, %r16, %r12;
    and.b32 %r17, %r14, 63;
    and.b32 %r18, %r16, 15; and.b32 %r25, %r14, 192; shr.u32 %r25, %r25, 2; or.b32 %r18, %r18, %r25;
    selp.u32 %r18, %r17, %r18, %p1; // sc0
    and.b32 %r20, %r15, 63;
    shr.u32 %r21, %r16, 4; and.b32 %r21, %r21, 15; and.b32 %r25, %r15, 192; shr.u32 %r25, %r25, 2; or.b32 %r21, %r21, %r25;
    selp.u32 %r21, %r20, %r21, %p1; // m0
    shr.u32 %r14, %r14, 8; shr.u32 %r15, %r15, 8; shr.u32 %r16, %r16, 8;
    and.b32 %r17, %r14, 63;
    and.b32 %r19, %r16, 15; and.b32 %r25, %r14, 192; shr.u32 %r25, %r25, 2; or.b32 %r19, %r19, %r25;
    selp.u32 %r19, %r17, %r19, %p1; // sc1
    and.b32 %r20, %r15, 63;
    shr.u32 %r22, %r16, 4; and.b32 %r22, %r22, 15; and.b32 %r25, %r15, 192; shr.u32 %r25, %r25, 2; or.b32 %r22, %r22, %r25;
    selp.u32 %r22, %r20, %r22, %p1; // m1

    and.b32 %r27, %r26, 0x0F0F0F0F;
    shr.u32 %r28, %r26, 4; and.b32 %r28, %r28, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r27, %r29, 0;
    dp4a.u32.s32 %rs1, %r28, %r38, 0;

    and.b32 %r27, %r35, 0x0F0F0F0F;
    shr.u32 %r28, %r35, 4; and.b32 %r28, %r28, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r27, %r36, %rs0;
    dp4a.u32.s32 %rs1, %r28, %r37, %rs1;

    cvt.rn.f32.u32 %f3, %r18; mul.f32 %f3, %f3, %f1; mul.f32 %f3, %f3, %f7;
    cvt.rn.f32.s32 %f8, %rs0;
    fma.rn.f32 %f0, %f8, %f3, %f0;
    cvt.rn.f32.u32 %f5, %r19; mul.f32 %f5, %f5, %f1; mul.f32 %f5, %f5, %f9;
    cvt.rn.f32.s32 %f10, %rs1;
    fma.rn.f32 %f0, %f10, %f5, %f0;
    @%p5 cvt.rn.f32.u32 %f4, %r21; @%p5 mul.f32 %f4, %f4, %f2; @%p5 neg.f32 %f4, %f4; @%p5 fma.rn.f32 %f0, %f4, %f11, %f0;
    @%p5 cvt.rn.f32.u32 %f6, %r22; @%p5 mul.f32 %f6, %f6, %f2; @%p5 neg.f32 %f6, %f6; @%p5 fma.rn.f32 %f0, %f6, %f12, %f0;

    add.u32 %r13, %r13, 4;
    bra L_q4kd_sb;

L_q4kd_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.eq.u32 %p3, %r4, 0;
    @%p3 shl.b32 %r39, %r3, 2;
    @%p3 mov.u32 %r38, smem;
    @%p3 add.u32 %r38, %r38, %r39;
    @%p3 st.shared.f32 [%r38], %f0;
    bar.sync 0;

    and.b32 %r39, %r2, 63;
    setp.ne.u32 %p6, %r39, 0;
    @%p6 bra L_q4kd_exit;
    add.u32 %r39, %r3, 1;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r38, smem;
    add.u32 %r38, %r38, %r39;
    ld.shared.f32 %f1, [%r38];
    add.f32 %f0, %f0, %f1;

    setp.gt.f32 %p4, %f17, 0f00000000;
    @!%p4 bra L_q4kd_st;
    div.rn.f32 %f2, %f0, %f17;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f17;
L_q4kd_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q4kd_exit:
    ret;
}

// =========================================================================
// dp4a Q8_0 Decode (n=1): 1 row/CTA, 4 warps (128 threads), 16 blocks/iter
// (8 threads per 32-elem Q8_0 block, 100% coalesced, shared-mem warp reduction!)
// Grid: (out, 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q8_0_dp4a(
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .shared .align 4 .f32 smem_q8[4];
    .reg .u64 %rd<12>;
    .reg .u32 %r<22>;
    .reg .s32 %rs0;
    .reg .b16 %h0;
    .reg .f32 %f<10>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r5, %ctaid.x;        // row = cta
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q8d_exit;

    mov.u32 %r2, %tid.x;          // 0..127
    shr.u32 %r3, %r2, 5;          // warp 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31

    shr.u32 %r6, %r0, 5;          // nb = inn / 32
    mul.lo.u32 %r7, %r6, 34;      // row_bytes
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;     // w_row

    shr.u32 %r11, %r2, 3;         // b = tid / 8 (0..15 -> 16 blocks/iter!)
    and.b32 %r9, %r2, 7;          // k = tid % 8 (0..7)
    shl.b32 %r9, %r9, 2;          // k*4 = 0..28
    add.u32 %r10, %r9, 2;         // w byte off inside 34B block (always 2B aligned!)
    add.u32 %r12, %r9, 8;         // q8_1 byte off inside 40B block (always 4B aligned!)
    cvt.u64.u32 %rd4, %r10;
    cvt.u64.u32 %rd10, %r12;

    mov.f32 %f0, 0f00000000;
L_q8d_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q8d_red;

    mul.wide.u32 %rd5, %r11, 34;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd6, %rd4;

    ld.global.b16 %h0, [%rd6];
    ld.global.u16 %r13, [%rd7];
    ld.global.u16 %r14, [%rd7 + 2];

    mul.wide.u32 %rd8, %r11, 40;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.f32 %f2, [%rd8];    // d_x
    add.u64 %rd9, %rd8, %rd10;
    ld.global.u32 %r15, [%rd9];   // 4 signed int8 activations

    cvt.f32.f16 %f1, %h0;
    shl.b32 %r14, %r14, 16;
    or.b32 %r13, %r13, %r14;
    dp4a.s32.s32 %rs0, %r13, %r15, 0;
    cvt.rn.f32.s32 %f3, %rs0;
    mul.f32 %f1, %f1, %f2;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u32 %r11, %r11, 16;
    bra L_q8d_loop;

L_q8d_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.eq.u32 %p2, %r4, 0;
    @%p2 shl.b32 %r16, %r3, 2;
    @%p2 mov.u32 %r17, smem_q8;
    @%p2 add.u32 %r17, %r17, %r16;
    @%p2 st.shared.f32 [%r17], %f0;
    bar.sync 0;

    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra L_q8d_exit;
    ld.shared.f32 %f1, [smem_q8 + 4];
    ld.shared.f32 %f2, [smem_q8 + 8];
    ld.shared.f32 %f3, [smem_q8 + 12];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;

    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_q8d_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f9;
L_q8d_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q8d_exit:
    ret;
}

// =========================================================================
// dp4a Q4_0 Decode (n=1): 1 row/CTA, 4 warps (128 threads), 32 blocks/iter
// (4 threads per 32-elem Q4_0 block, 2x dp4a.u32.s32, shared-mem reduction!)
// Grid: (out, 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_0_dp4a(
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .shared .align 4 .f32 smem_q40[4];
    .reg .u64 %rd<12>;
    .reg .u32 %r<22>;
    .reg .s32 %rs0;
    .reg .b16 %h0;
    .reg .f32 %f<10>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q40d_exit;

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;

    shr.u32 %r6, %r0, 5;
    mul.lo.u32 %r7, %r6, 18;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    shr.u32 %r11, %r2, 2;
    and.b32 %r9, %r2, 3;
    shl.b32 %r9, %r9, 2;
    add.u32 %r10, %r9, 2;
    add.u32 %r12, %r9, 8;
    cvt.u64.u32 %rd4, %r10;
    cvt.u64.u32 %rd10, %r12;

    mov.f32 %f0, 0f00000000;
L_q40d_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q40d_red;

    mul.wide.u32 %rd5, %r11, 18;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd6, %rd4;

    ld.global.b16 %h0, [%rd6];
    ld.global.u16 %r13, [%rd7];
    ld.global.u16 %r14, [%rd7 + 2];

    mul.wide.u32 %rd8, %r11, 40;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.v2.f32 {%f2, %f4}, [%rd8];
    add.u64 %rd9, %rd8, %rd10;
    ld.global.u32 %r15, [%rd9];
    ld.global.u32 %r16, [%rd9 + 16];

    cvt.f32.f16 %f1, %h0;
    shl.b32 %r14, %r14, 16;
    or.b32 %r13, %r13, %r14;
    and.b32 %r17, %r13, 0x0F0F0F0F;
    shr.u32 %r18, %r13, 4;
    and.b32 %r18, %r18, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r17, %r15, 0;
    dp4a.u32.s32 %rs0, %r18, %r16, %rs0;
    cvt.rn.f32.s32 %f3, %rs0;
    mul.f32 %f3, %f3, %f2;
    setp.eq.u32 %p5, %r9, 0;
    @%p5 fma.rn.f32 %f3, %f4, 0fC1000000, %f3;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u32 %r11, %r11, 32;
    bra L_q40d_loop;

L_q40d_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.eq.u32 %p2, %r4, 0;
    @%p2 shl.b32 %r19, %r3, 2;
    @%p2 mov.u32 %r20, smem_q40;
    @%p2 add.u32 %r20, %r20, %r19;
    @%p2 st.shared.f32 [%r20], %f0;
    bar.sync 0;

    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra L_q40d_exit;
    ld.shared.f32 %f1, [smem_q40 + 4];
    ld.shared.f32 %f2, [smem_q40 + 8];
    ld.shared.f32 %f3, [smem_q40 + 12];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;

    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_q40d_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f9;
L_q40d_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q40d_exit:
    ret;
}


// =========================================================================
// dp4a Q4_0 Decode v2 (n=1): 1 row/CTA, 4 warps (128 threads). Each thread
// owns PAIRS of consecutive 32-elem Q4_0 blocks (36 B): 9x u32 stream loads
// (pair base 36*p is 4B-aligned), block A qs words recovered by funnel
// shifts (qs starts at byte 2 of the pair), block B qs words are direct.
// Q8_1 side per block: 1x v2.f32 header (d,s) + 4x v2.u32 qs loads.
// v1 issued ~24 narrow (b16/u16) loads per block; v2 issues ~10.5 wide
// loads per block and drops the per-iteration address recomputation.
// Requires inn % 64 == 0 (even block count); dispatch falls back to v1.
// Grid: (out, 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q4_0_dp4a_v2(
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .shared .align 4 .f32 smem_q40v2[4];
    .reg .u64 %rd<12>;
    .reg .u32 %r<64>;
    .reg .s32 %rs<4>;
    .reg .b16 %h<4>;
    .reg .f32 %f<14>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q40v2_exit;

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;

    shr.u32 %r6, %r0, 6;
    mul.lo.u32 %r7, %r6, 36;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    mul.lo.u32 %r8, %r2, 36;
    cvt.u64.u32 %rd4, %r8;
    add.u64 %rd4, %rd0, %rd4;
    mul.lo.u32 %r9, %r2, 80;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd5, %rd1, %rd5;
    mov.u32 %r10, %r2;

    mov.u64 %rd6, 4608;
    mov.u64 %rd7, 10240;

    mov.f32 %f0, 0f00000000;
L_q40v2_loop:
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra L_q40v2_red;

    ld.global.u32 %r20, [%rd4];
    ld.global.u32 %r21, [%rd4 + 4];
    ld.global.u32 %r22, [%rd4 + 8];
    ld.global.u32 %r23, [%rd4 + 12];
    ld.global.u32 %r24, [%rd4 + 16];
    ld.global.u32 %r25, [%rd4 + 20];
    ld.global.u32 %r26, [%rd4 + 24];
    ld.global.u32 %r27, [%rd4 + 28];
    ld.global.u32 %r28, [%rd4 + 32];
    ld.global.b16 %h0, [%rd4];
    ld.global.b16 %h1, [%rd4 + 18];

    shf.l.clamp.b32 %r30, %r20, %r21, 16;
    shf.l.clamp.b32 %r31, %r21, %r22, 16;
    shf.l.clamp.b32 %r32, %r22, %r23, 16;
    shf.l.clamp.b32 %r33, %r23, %r24, 16;

    ld.global.v2.f32 {%f2, %f4}, [%rd5];
    ld.global.v2.u32 {%r40, %r41}, [%rd5 + 8];
    ld.global.v2.u32 {%r42, %r43}, [%rd5 + 16];
    ld.global.v2.u32 {%r44, %r45}, [%rd5 + 24];
    ld.global.v2.u32 {%r46, %r47}, [%rd5 + 32];
    ld.global.v2.f32 {%f5, %f6}, [%rd5 + 40];
    ld.global.v2.u32 {%r48, %r49}, [%rd5 + 48];
    ld.global.v2.u32 {%r50, %r51}, [%rd5 + 56];
    ld.global.v2.u32 {%r52, %r53}, [%rd5 + 64];
    ld.global.v2.u32 {%r54, %r55}, [%rd5 + 72];

    mov.s32 %rs0, 0;
    and.b32 %r34, %r30, 0x0F0F0F0F;
    shr.u32 %r35, %r30, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r34, %r40, %rs0;
    dp4a.u32.s32 %rs0, %r35, %r44, %rs0;
    and.b32 %r34, %r31, 0x0F0F0F0F;
    shr.u32 %r35, %r31, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r34, %r41, %rs0;
    dp4a.u32.s32 %rs0, %r35, %r45, %rs0;
    and.b32 %r34, %r32, 0x0F0F0F0F;
    shr.u32 %r35, %r32, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r34, %r42, %rs0;
    dp4a.u32.s32 %rs0, %r35, %r46, %rs0;
    and.b32 %r34, %r33, 0x0F0F0F0F;
    shr.u32 %r35, %r33, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs0, %r34, %r43, %rs0;
    dp4a.u32.s32 %rs0, %r35, %r47, %rs0;
    cvt.rn.f32.s32 %f3, %rs0;
    mul.f32 %f3, %f3, %f2;
    fma.rn.f32 %f3, %f4, 0fC1000000, %f3;
    cvt.f32.f16 %f1, %h0;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    mov.s32 %rs1, 0;
    and.b32 %r34, %r25, 0x0F0F0F0F;
    shr.u32 %r35, %r25, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs1, %r34, %r48, %rs1;
    dp4a.u32.s32 %rs1, %r35, %r52, %rs1;
    and.b32 %r34, %r26, 0x0F0F0F0F;
    shr.u32 %r35, %r26, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs1, %r34, %r49, %rs1;
    dp4a.u32.s32 %rs1, %r35, %r53, %rs1;
    and.b32 %r34, %r27, 0x0F0F0F0F;
    shr.u32 %r35, %r27, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs1, %r34, %r50, %rs1;
    dp4a.u32.s32 %rs1, %r35, %r54, %rs1;
    and.b32 %r34, %r28, 0x0F0F0F0F;
    shr.u32 %r35, %r28, 4; and.b32 %r35, %r35, 0x0F0F0F0F;
    dp4a.u32.s32 %rs1, %r34, %r51, %rs1;
    dp4a.u32.s32 %rs1, %r35, %r55, %rs1;
    cvt.rn.f32.s32 %f3, %rs1;
    mul.f32 %f3, %f3, %f5;
    fma.rn.f32 %f3, %f6, 0fC1000000, %f3;
    cvt.f32.f16 %f1, %h1;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd7;
    add.u32 %r10, %r10, 128;
    bra L_q40v2_loop;

L_q40v2_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;

    setp.eq.u32 %p2, %r4, 0;
    @%p2 shl.b32 %r56, %r3, 2;
    @%p2 mov.u32 %r57, smem_q40v2;
    @%p2 add.u32 %r57, %r57, %r56;
    @%p2 st.shared.f32 [%r57], %f0;
    bar.sync 0;

    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra L_q40v2_exit;
    ld.shared.f32 %f1, [smem_q40v2 + 4];
    ld.shared.f32 %f2, [smem_q40v2 + 8];
    ld.shared.f32 %f3, [smem_q40v2 + 12];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;

    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_q40v2_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f9;
L_q40v2_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
L_q40v2_exit:
    ret;
}

// =========================================================================
// dp4a Q6_K Decode (n=1): 32 lanes x 2 groups of 4 elements = 256 elems/sb
// Zero warp divergence, 2x dp4a.s32.s32 per lane per superblock.
// Grid: (out, 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q6_k_dp4a(
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .shared .align 4 .f32 smem_q6[4];
    .reg .u64 %rd<18>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<6>;
    .reg .b16 %h0;
    .reg .f32 %f<14>;
    .reg .pred %p<7>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f13, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;           // warp 0..3
    and.b32 %r4, %r2, 31;          // lane 0..31
    shr.u32 %r35, %r2, 6;          // half = 0..1 (2 rows/CTA, 2 warps/row!)
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 1;
    add.u32 %r5, %r5, %r35;        // row = cta*2 + half
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q6kd_exit;

    shr.u32 %r6, %r0, 8;           // nsb = inn / 256
    mul.lo.u32 %r7, %r6, 210;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;

    // Lane decomposition:
    //   half = lane >> 4 (0..1)
    //   pair = (lane >> 3) & 1 (0..1)
    //   k    = lane & 7 (0..7), is = k >> 2 (0..1)
    shr.u32 %r8, %r4, 4;           // half
    shr.u32 %r9, %r4, 3;
    and.b32 %r9, %r9, 1;           // pair
    and.b32 %r10, %r4, 7;          // k
    shr.u32 %r11, %r10, 2;         // is = k / 4

    // ql_off = half*64 + pair*32 + k*4
    shl.b32 %r12, %r8, 6;
    shl.b32 %r13, %r9, 5;
    shl.b32 %r14, %r10, 2;         // k * 4
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r14;
    cvt.u64.u32 %rd4, %r12;        // ql_off

    // qh_off = 128 + half*32 + k*4
    shl.b32 %r15, %r8, 5;
    add.u32 %r15, %r15, %r14;
    add.u32 %r15, %r15, 128;
    cvt.u64.u32 %rd5, %r15;        // qh_off

    // sc_lo_off = 192 + half*8 + pair*2 + is (sc_hi_off = sc_lo_off + 4)
    shl.b32 %r16, %r8, 3;
    shl.b32 %r17, %r9, 1;
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r11;
    add.u32 %r16, %r16, 192;
    cvt.u64.u32 %rd6, %r16;        // sc_lo_off

    // sh_lo = pair * 2 (0 or 2), sh_hi = sh_lo + 4 (4 or 6)
    shl.b32 %r18, %r9, 1;
    add.u32 %r19, %r18, 4;

    // Q8_1 block offset for grp_lo = (half*4 + pair) * 40
    // (grp_hi is +2 blocks = +80 bytes)
    shl.b32 %r20, %r8, 2;
    add.u32 %r20, %r20, %r9;
    mul.lo.u32 %r20, %r20, 40;
    cvt.u64.u32 %rd7, %r20;        // q8_grp_lo_off

    add.u32 %r21, %r14, 8;         // 8 + k*4 inside 40B Q8_1 block
    cvt.u64.u32 %rd8, %r21;

    mov.f32 %f0, 0f00000000;
    and.b32 %r22, %r3, 1;          // sb = warp & 1 (0..1, 2 superblocks/iter per row!)
L_q6kd_sb:
    setp.ge.u32 %p1, %r22, %r6;
    @%p1 bra L_q6kd_red;
    mul.wide.u32 %rd9, %r22, 210;
    add.u64 %rd10, %rd0, %rd9;     // sb_ptr
    add.u64 %rd11, %rd10, %rd4;    // ql ptr
    add.u64 %rd15, %rd10, %rd5;    // qh ptr
    add.u64 %rd16, %rd10, %rd6;    // sc ptr
    mul.wide.u32 %rd12, %r22, 320;
    add.u64 %rd12, %rd1, %rd12;
    add.u64 %rd12, %rd12, %rd7;
    add.u64 %rd13, %rd12, %rd8;    // + 8 + k*4
    // Issue ALL 11 weight + Q8_1 loads upfront with .nc!
    ld.global.nc.b16 %h0, [%rd10 + 208];
    ld.global.nc.u16 %r23, [%rd11];
    ld.global.nc.u16 %r24, [%rd11 + 2];
    ld.global.nc.u16 %r25, [%rd15];
    ld.global.nc.u16 %r26, [%rd15 + 2];
    ld.global.nc.s8 %rs0, [%rd16];
    ld.global.nc.s8 %rs1, [%rd16 + 4];
    ld.global.nc.u32 %r31, [%rd13];
    ld.global.nc.f32 %f4, [%rd12];
    ld.global.nc.u32 %r34, [%rd13 + 80];
    ld.global.nc.f32 %f8, [%rd12 + 80];
    cvt.f32.f16 %f1, %h0;
    shl.b32 %r24, %r24, 16;
    or.b32 %r23, %r23, %r24;
    shl.b32 %r26, %r26, 16;
    or.b32 %r25, %r25, %r26;
    cvt.rn.f32.s32 %f2, %rs0;
    cvt.rn.f32.s32 %f3, %rs1;
    and.b32 %r27, %r23, 0x0F0F0F0F;
    shr.u32 %r28, %r25, %r18;
    and.b32 %r28, %r28, 0x03030303;
    shl.b32 %r28, %r28, 4;
    or.b32 %r27, %r27, %r28;
    add.u32 %r27, %r27, 0x60606060;
    xor.b32 %r27, %r27, 0x80808080;
    shr.u32 %r29, %r23, 4;
    and.b32 %r29, %r29, 0x0F0F0F0F;
    shr.u32 %r30, %r25, %r19;
    and.b32 %r30, %r30, 0x03030303;
    shl.b32 %r30, %r30, 4;
    or.b32 %r29, %r29, %r30;
    add.u32 %r29, %r29, 0x60606060;
    xor.b32 %r29, %r29, 0x80808080;
    dp4a.s32.s32 %rs2, %r27, %r31, 0;
    cvt.rn.f32.s32 %f5, %rs2;
    mul.f32 %f6, %f2, %f4;
    mul.f32 %f7, %f5, %f6;
    dp4a.s32.s32 %rs3, %r29, %r34, 0;
    cvt.rn.f32.s32 %f9, %rs3;
    mul.f32 %f10, %f3, %f8;
    fma.rn.f32 %f7, %f9, %f10, %f7;
    fma.rn.f32 %f0, %f7, %f1, %f0;
    add.u32 %r22, %r22, 2;
    bra L_q6kd_sb;
L_q6kd_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0;
    @%p2 shl.b32 %r32, %r3, 2;
    @%p2 mov.u32 %r33, smem_q6;
    @%p2 add.u32 %r33, %r33, %r32;
    @%p2 st.shared.f32 [%r33], %f0;
    bar.sync 0;
    and.b32 %r35, %r2, 63;
    setp.ne.u32 %p4, %r35, 0;
    @%p4 bra L_q6kd_exit;
    add.u32 %r35, %r3, 1;
    shl.b32 %r35, %r35, 2;
    mov.u32 %r33, smem_q6;
    add.u32 %r33, %r33, %r35;
    ld.shared.f32 %f1, [%r33];
    add.f32 %f0, %f0, %f1;
    setp.gt.f32 %p3, %f13, 0f00000000;
    @!%p3 bra L_q6kd_st;
    div.rn.f32 %f2, %f0, %f13;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f13;
L_q6kd_st:
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
L_q6kd_exit:
    ret;
}

// =========================================================================
// Fused ResNorm + Quantize Q8_1 (n=1 decode): 1024 threads (32 warps)!
// Pass 1: 128-bit v4.f32 vectorized bx += bf + sum_sq (1 load/thread for n<=4096!)
// Warp-0 32-lane shuffle reduction + rsqrt.approx.f32
// Pass 2: 32 warps quantize 32 Q8_1 blocks/iter (only 3 iters for n=3072!)
// Grid: (1, 1, 1), Block: (1024, 1, 1)
// =========================================================================
.visible .entry res_norm_q8_1_f32(
    .param .u64 p_bf,
    .param .u64 p_bx,
    .param .u64 p_bh,
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u32 p_n,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_rnq[32];
    .reg .u64 %rd<14>;
    .reg .u32 %r<16>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<22>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_bf];
    ld.param.u64 %rd1, [p_bx];
    ld.param.u64 %rd2, [p_bh];
    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_q8];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r2, %tid.x;          // 0..1023
    and.b32 %r4, %r2, 31;         // lane 0..31
    shr.u32 %r5, %r2, 5;          // warp 0..31

    // Pass 1: v4.f32 vectorized bx += bf + sum_sq (n is always a multiple of 32!)
    shr.u32 %r11, %r0, 2;         // n4 = n / 4
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r2;
L_rnq_add:
    setp.ge.u32 %p0, %r3, %r11;
    @%p0 bra L_rnq_add_done;
    mul.wide.u32 %rd5, %r3, 16;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.v4.f32 {%f16, %f17, %f18, %f19}, [%rd6];
    ld.global.v4.f32 {%f2, %f3, %f20, %f21}, [%rd7];
    add.f32 %f2, %f2, %f16;
    add.f32 %f3, %f3, %f17;
    add.f32 %f20, %f20, %f18;
    add.f32 %f21, %f21, %f19;
    st.global.v4.f32 [%rd7], {%f2, %f3, %f20, %f21};
    fma.rn.f32 %f1, %f2, %f2, %f1;
    fma.rn.f32 %f1, %f3, %f3, %f1;
    fma.rn.f32 %f1, %f20, %f20, %f1;
    fma.rn.f32 %f1, %f21, %f21, %f1;
    add.u32 %r3, %r3, 1024;
    bra L_rnq_add;
L_rnq_add_done:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r4, 0;
    @%p1 shl.b32 %r6, %r5, 2;
    @%p1 mov.u32 %r7, sm_rnq;
    @%p1 add.u32 %r7, %r7, %r6;
    @%p1 st.shared.f32 [%r7], %f1;
    bar.sync 0;

    // Warp 0 reduces all 32 warp sums in 5 shuffles (zero loop!)
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_rnq_wait;
    shl.b32 %r6, %r4, 2;
    mov.u32 %r7, sm_rnq;
    add.u32 %r7, %r7, %r6;
    ld.shared.f32 %f4, [%r7];
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 8, 31, 0xffffffff;  add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 4, 31, 0xffffffff;  add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 2, 31, 0xffffffff;  add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 1, 31, 0xffffffff;  add.f32 %f4, %f4, %f5;
    @%p1 cvt.rn.f32.u32 %f6, %r0;
    @%p1 div.rn.f32 %f4, %f4, %f6;
    @%p1 add.f32 %f4, %f4, %f0;
    @%p1 rsqrt.approx.f32 %f4, %f4;
    @%p1 st.shared.f32 [sm_rnq], %f4;
L_rnq_wait:
    bar.sync 0;
    ld.shared.f32 %f4, [sm_rnq];  // inv_rms

    // Pass 2: 32 warps quantize 32 contiguous Q8_1 blocks/iter (only 3 iters for n=3072!)
    shr.u32 %r8, %r0, 5;          // nb = n / 32
    mov.u32 %r9, %r5;             // b = warp (0..31)
    cvt.u64.u32 %rd12, %r4;       // lane
L_rnq_wr:
    setp.ge.u32 %p0, %r9, %r8;
    @%p0 bra L_rnq_exit;

    shl.b32 %r10, %r9, 5;
    add.u32 %r10, %r10, %r4;      // i = b*32 + lane
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd1, %rd5;     // &bx[i]
    add.u64 %rd7, %rd3, %rd5;     // &w[i]
    add.u64 %rd8, %rd2, %rd5;     // &bh[i]
    ld.global.f32 %f8, [%rd6];
    ld.global.f32 %f9, [%rd7];
    mul.f32 %f8, %f8, %f4;
    mul.f32 %f8, %f8, %f9;        // v = bx[i] * inv_rms * w[i]
    setp.ne.u64 %p5, %rd2, 0;
    @%p5 st.global.f32 [%rd8], %f8;

    abs.f32 %f10, %f8;
    shfl.sync.bfly.b32 %f11, %f10, 16, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 8, 31, 0xffffffff;  max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 4, 31, 0xffffffff;  max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2, 31, 0xffffffff;  max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff;  max.f32 %f10, %f10, %f11;

    mul.f32 %f12, %f10, 0f3C010204; // d = amax / 127.0
    setp.gt.f32 %p3, %f10, 0f00000000;
    mov.f32 %f13, 0f00000000;
    @%p3 rcp.approx.f32 %f13, %f10;
    @%p3 mul.f32 %f13, %f13, 0f42FE0000;

    mul.f32 %f14, %f8, %f13;
    cvt.rni.s32.f32 %rs0, %f14;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    mov.s32 %rs1, %rs0;
    shfl.sync.bfly.b32 %rs2, %rs1, 16, 31, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 8, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 4, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 2, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 1, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    cvt.rn.f32.s32 %f15, %rs1;
    mul.f32 %f15, %f15, %f12;

    mul.wide.u32 %rd9, %r9, 40;
    add.u64 %rd9, %rd4, %rd9;
    @%p1 st.global.v2.f32 [%rd9], {%f12, %f15};
    add.u64 %rd10, %rd9, 8;
    add.u64 %rd10, %rd10, %rd12;
    st.global.s8 [%rd10], %rs0;

    add.u32 %r9, %r9, 32;
    bra L_rnq_wr;
L_rnq_exit:
    ret;
}

// =========================================================================
// Fused SiluMul + Quantize Q8_1 (n=1 decode):
// Computes v = silu(g[i]) * u[i] and writes Q8_1 directly (ZERO fp32 o write!)
// Grid: (ceil((n/32)/4), 1, 1), Block: (128, 1, 1) (4 warps = 4 Q8_1 blocks/CTA)
// =========================================================================
.visible .entry silu_mul_q8_1_f32(
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u64 p_q8,
    .param .u32 p_nb
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_g];
    ld.param.u64 %rd1, [p_u];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u32 %r0, [p_nb];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;          // warp 0..3
    and.b32 %r3, %r1, 31;         // lane 0..31
    mov.u32 %r4, %ctaid.x;
    mad.lo.u32 %r4, %r4, 4, %r2;  // b = cta*4 + warp
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_smq_exit;

    shl.b32 %r5, %r4, 5;
    add.u32 %r5, %r5, %r3;        // i = b*32 + lane
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];    // g
    ld.global.f32 %f1, [%rd5];    // u

    // silu(g) = g / (1 + exp(-g)), matching silu_mul_f32
    neg.f32 %f2, %f0;
    mul.f32 %f2, %f2, 0f3FB8AA3B; // * log2(e)
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f0, %f3;
    mul.f32 %f4, %f4, %f1;        // v = silu(g) * u

    abs.f32 %f5, %f4;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 31, 0xffffffff;  max.f32 %f5, %f5, %f6;

    mul.f32 %f7, %f5, 0f3C010204; // d = amax / 127.0
    setp.gt.f32 %p1, %f5, 0f00000000;
    mov.f32 %f8, 0f00000000;
    @%p1 div.rn.f32 %f8, 0f42FE0000, %f5;

    mul.f32 %f9, %f4, %f8;
    cvt.rni.s32.f32 %rs0, %f9;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    mov.s32 %rs1, %rs0;
    shfl.sync.bfly.b32 %rs2, %rs1, 16, 31, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 8, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 4, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 2, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 1, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    cvt.rn.f32.s32 %f10, %rs1;
    mul.f32 %f10, %f10, %f7;      // s = d * sum_q

    mul.wide.u32 %rd6, %r4, 40;
    add.u64 %rd6, %rd2, %rd6;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 st.global.v2.f32 [%rd6], {%f7, %f10};
    cvt.u64.u32 %rd7, %r3;
    add.u64 %rd7, %rd6, %rd7;
    st.global.s8 [%rd7 + 8], %rs0;
L_smq_exit:
    ret;
}

// =========================================================================
// dp4a Q8_0 Small-K Decode (n=1, inn <= 1024): 2 rows/warp (8 rows/CTA!)
// Faster than 1-row/4-warp when nb <= 32 (avoids bar.sync overhead!)
// Grid: (ceil(out/8), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry matvec_q8_0_dp4a_s(
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .f32 p_cap
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<22>;
    .reg .s32 %rs<3>;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_q8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.f32 %f9, [p_cap];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 3;
    shl.b32 %r16, %r3, 1;
    add.u32 %r5, %r5, %r16;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_q8ds_exit;
    add.u32 %r17, %r5, 1;
    setp.lt.u32 %p4, %r17, %r1;

    shr.u32 %r6, %r0, 5;
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd0, %rd0, %rd3;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd12, %rd0, %rd11;

    shr.u32 %r8, %r4, 3;
    and.b32 %r9, %r4, 7;
    shl.b32 %r9, %r9, 2;
    add.u32 %r10, %r9, 2;
    add.u32 %r12, %r9, 8;
    cvt.u64.u32 %rd4, %r10;
    cvt.u64.u32 %rd10, %r12;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.u32 %r11, %r8;
L_q8ds_loop:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra L_q8ds_red;

    mul.wide.u32 %rd5, %r11, 34;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd6, %rd4;

    mul.wide.u32 %rd8, %r11, 40;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.f32 %f2, [%rd8];
    add.u64 %rd9, %rd8, %rd10;
    ld.global.u32 %r15, [%rd9];

    ld.global.b16 %h0, [%rd6];
    ld.global.u16 %r13, [%rd7];
    ld.global.u16 %r14, [%rd7 + 2];
    cvt.f32.f16 %f1, %h0;
    shl.b32 %r14, %r14, 16;
    or.b32 %r13, %r13, %r14;
    dp4a.s32.s32 %rs0, %r13, %r15, 0;
    cvt.rn.f32.s32 %f3, %rs0;
    mul.f32 %f1, %f1, %f2;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    @!%p4 bra L_q8ds_next;
    add.u64 %rd13, %rd12, %rd5;
    add.u64 %rd14, %rd13, %rd4;
    ld.global.b16 %h1, [%rd13];
    ld.global.u16 %r18, [%rd14];
    ld.global.u16 %r19, [%rd14 + 2];
    cvt.f32.f16 %f11, %h1;
    shl.b32 %r19, %r19, 16;
    or.b32 %r18, %r18, %r19;
    dp4a.s32.s32 %rs1, %r18, %r15, 0;
    cvt.rn.f32.s32 %f3, %rs1;
    mul.f32 %f11, %f11, %f2;
    fma.rn.f32 %f10, %f3, %f11, %f10;

L_q8ds_next:
    add.u32 %r11, %r11, 4;
    bra L_q8ds_loop;

L_q8ds_red:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f10, 16, 31, 0xffffffff; add.f32 %f10, %f10, %f1;
    shfl.sync.bfly.b32 %f1, %f10, 8, 31, 0xffffffff;  add.f32 %f10, %f10, %f1;
    shfl.sync.bfly.b32 %f1, %f10, 4, 31, 0xffffffff;  add.f32 %f10, %f10, %f1;
    shfl.sync.bfly.b32 %f1, %f10, 2, 31, 0xffffffff;  add.f32 %f10, %f10, %f1;
    shfl.sync.bfly.b32 %f1, %f10, 1, 31, 0xffffffff;  add.f32 %f10, %f10, %f1;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra L_q8ds_exit;
    setp.gt.f32 %p3, %f9, 0f00000000;
    @!%p3 bra L_q8ds_st;
    div.rn.f32 %f2, %f0, %f9;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f0, %f5, %f9;
    @!%p4 bra L_q8ds_st;
    div.rn.f32 %f2, %f10, %f9;
    min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fC1200000;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; add.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6; mul.f32 %f10, %f5, %f9;
L_q8ds_st:
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
    @%p4 st.global.f32 [%rd9 + 4], %f10;
L_q8ds_exit:
    ret;
}

// =========================================================================
// Fused Split-K Attention Pass 2 + Quantize Q8_1 (n=1 decode, hd % 32 == 0):
// Merges split outputs and writes Q8_1 directly from registers (ZERO fp32 out!)
// Grid: (heads, 1, 1), Block: (128, 1, 1) (4 warps = 4 Q8_1 blocks/iter!)
// =========================================================================
.visible .entry attn_splitk_p2_q8_1(
    .param .u64 p_sm,
    .param .u64 p_sl,
    .param .u64 p_so,
    .param .u64 p_q8,
    .param .u32 p_hd,
    .param .u32 p_nsplits
) {
    .shared .align 4 .f32 w_exp_q[16];
    .shared .align 4 .f32 inv_l_q[1];
    .reg .u64 %rd<12>;
    .reg .u32 %r<14>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_sm];
    ld.param.u64 %rd1, [p_sl];
    ld.param.u64 %rd2, [p_so];
    ld.param.u64 %rd3, [p_q8];
    ld.param.u32 %r0, [p_hd];
    ld.param.u32 %r1, [p_nsplits];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r8, %r3, 31;
    shr.u32 %r9, %r3, 5;
    mul.lo.u32 %r4, %r2, %r1;

    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra L_skq_wait;
    mov.f32 %f0, 0fFF7FFFFF;
    mov.u32 %r5, 0;
L_skq_max:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_skq_sum;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f1, [%rd5];
    max.f32 %f0, %f0, %f1;
    add.u32 %r5, %r5, 1;
    bra L_skq_max;
L_skq_sum:
    mov.f32 %f2, 0f00000000;
    mov.u32 %r5, 0;
L_skq_l:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_skq_inv;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f3, [%rd6];
    sub.f32 %f1, %f1, %f0;
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f1, %f1;
    shl.b32 %r10, %r5, 2;
    mov.u32 %r11, w_exp_q;
    add.u32 %r11, %r11, %r10;
    st.shared.f32 [%r11], %f1;
    fma.rn.f32 %f2, %f3, %f1, %f2;
    add.u32 %r5, %r5, 1;
    bra L_skq_l;
L_skq_inv:
    rcp.approx.f32 %f4, %f2;
    st.shared.f32 [inv_l_q], %f4;
L_skq_wait:
    bar.sync 0;
    ld.shared.f32 %f4, [inv_l_q];

    shr.u32 %r12, %r0, 5;
    mul.lo.u32 %r12, %r2, %r12;
    setp.eq.u32 %p5, %r8, 0;

    mov.u32 %r5, %r3;
L_skq_d:
    setp.ge.u32 %p2, %r5, %r0;
    @%p2 bra L_skq_exit;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r6, 0;
L_skq_s:
    setp.ge.u32 %p3, %r6, %r1;
    @%p3 bra L_skq_quant;
    shl.b32 %r10, %r6, 2;
    mov.u32 %r11, w_exp_q;
    add.u32 %r11, %r11, %r10;
    ld.shared.f32 %f6, [%r11];
    add.u32 %r7, %r4, %r6;
    mul.wide.u32 %rd6, %r7, %r0;
    cvt.u64.u32 %rd7, %r5;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %f7, [%rd6];
    fma.rn.f32 %f5, %f7, %f6, %f5;
    add.u32 %r6, %r6, 1;
    bra L_skq_s;
L_skq_quant:
    mul.f32 %f5, %f5, %f4;

    abs.f32 %f8, %f5;
    shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;

    mul.f32 %f10, %f8, 0f3C010204;
    setp.gt.f32 %p4, %f8, 0f00000000;
    mov.f32 %f11, 0f00000000;
    @%p4 rcp.approx.f32 %f11, %f8;
    @%p4 mul.f32 %f11, %f11, 0f42FE0000;

    mul.f32 %f12, %f5, %f11;
    cvt.rni.s32.f32 %rs0, %f12;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    mov.s32 %rs1, %rs0;
    shfl.sync.bfly.b32 %rs2, %rs1, 16, 31, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 8, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 4, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 2, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 1, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    cvt.rn.f32.s32 %f13, %rs1;
    mul.f32 %f13, %f13, %f10;

    shr.u32 %r13, %r5, 5;
    add.u32 %r13, %r12, %r13;
    mul.wide.u32 %rd8, %r13, 40;
    add.u64 %rd8, %rd3, %rd8;
    @%p5 st.global.v2.f32 [%rd8], {%f10, %f13};
    cvt.u64.u32 %rd9, %r8;
    add.u64 %rd9, %rd8, %rd9;
    st.global.s8 [%rd9 + 8], %rs0;

    add.u32 %r5, %r5, 128;
    bra L_skq_d;
L_skq_exit:
    ret;
}

// =========================================================================
// Single-Pass 8-Warp FlashDecoding + Fused Q8_1 Quantization (hd <= 128)
// Grid: (heads, 1, 1), Block: (256, 1, 1)  [8 warps/head, ZERO global scratch!]
// Directly outputs Q8_1 blocks (40 bytes / 32 elems) for O_proj dp4a matvec.
// =========================================================================
.visible .entry attn_flash_hd128_q8_1(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_q8,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 sq_f[128];
    .shared .align 4 .f32 sm_mf[8];
    .shared .align 4 .f32 sm_lf[8];
    .shared .align 4 .f32 sm_of[1024]; // 8 * 128 = 4 KB
    .shared .align 4 .f32 sm_wf[8];
    .shared .align 4 .f32 sm_invl[1];

    .reg .u64 %rd<19>;
    .reg .u32 %r<26>;
    .reg .s32 %rs<4>;
    .reg .b16 %h0;
    .reg .f32 %f<34>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_q8];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_kv_fmt];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r7, %ctaid.x;    // head h
    mov.u32 %r9, %tid.x;      // 0..255
    shr.u32 %r10, %r9, 5;     // warp 0..7
    and.b32 %r11, %r9, 31;    // lane 0..31

    // kv_head = h * kvh / heads
    mul.lo.u32 %r12, %r7, %r1;
    div.u32 %r12, %r12, %r0;

    // start_p = (win > 0 && pos + 1 > win) ? (pos + 1 - win) : 0
    add.u32 %r13, %r3, 1;     // end_all = pos + 1
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_afq_sp;
    setp.le.u32 %p0, %r13, %r4;
    @%p0 bra L_afq_sp;
    sub.u32 %r14, %r13, %r4;
L_afq_sp:
    // Load q[h, 0..hd] into shared sq_f[]
    mul.wide.u32 %rd6, %r7, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    setp.lt.u32 %p0, %r9, %r2;
    @%p0 mul.wide.u32 %rd7, %r9, 4;
    @%p0 add.u64 %rd8, %rd6, %rd7;
    @%p0 ld.global.f32 %f1, [%rd8];
    @%p0 shl.b32 %r15, %r9, 2;
    @%p0 mov.u32 %r16, sq_f;
    @%p0 add.u32 %r16, %r16, %r15;
    @%p0 st.shared.f32 [%r16], %f1;
    bar.sync 0;

    // Load q for this lane into registers: q0..q3 (%f16..%f19)
    shr.u32 %r19, %r2, 5;     // nchunks = hd / 32 (2 or 4)
    shl.b32 %r15, %r11, 2;
    mov.u32 %r16, sq_f;
    add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f16, [%r16];
    setp.gt.u32 %p7, %r19, 1;
    @%p7 ld.shared.f32 %f17, [%r16 + 128];
    setp.gt.u32 %p8, %r19, 2;
    @%p8 ld.shared.f32 %f18, [%r16 + 256];
    setp.gt.u32 %p9, %r19, 3;
    @%p9 ld.shared.f32 %f19, [%r16 + 384];

    // Online softmax accumulators: m (%f20), l (%f21), acc0..3 (%f12..%f15)
    mov.f32 %f20, 0fFF7FFFFF;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;

    mul.lo.u32 %r20, %r1, %r2; // kv_dim
    setp.eq.u32 %p3, %r5, 0;   // F32
    setp.eq.u32 %p4, %r5, 1;   // F16
    @%p3 bra L_afq_sf32;
    @%p4 bra L_afq_sf16;
    shr.u32 %r21, %r20, 5; mul.lo.u32 %r21, %r21, 36;
    mul.lo.u32 %r22, %r12, %r19; mul.wide.u32 %rd10, %r22, 36;
    bra L_afq_linit;
L_afq_sf16:
    shl.b32 %r21, %r20, 1;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 2;
    bra L_afq_linit;
L_afq_sf32:
    shl.b32 %r21, %r20, 2;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 4;

L_afq_linit:
    add.u32 %r23, %r14, %r10; // p = start_p + warp (stride 8!)
L_afq_ploop:
    setp.ge.u32 %p5, %r23, %r13;
    @%p5 bra L_afq_merge;

    mul.wide.u32 %rd11, %r23, %r21;
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; // k_ptr
    add.u64 %rd13, %rd2, %rd11; // v_ptr

    @%p3 bra L_afq_k_f32;
    @%p4 bra L_afq_k_f16;
    // Q8_0 K
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd12];      ld.global.s8 %rs0, [%rd15];      cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f2, %f3; mul.f32 %f1, %f16, %f2;
    @%p7 ld.global.f32 %f2, [%rd12 + 36]; @%p7 ld.global.s8 %rs0, [%rd15 + 36]; @%p7 cvt.rn.f32.s32 %f3, %rs0; @%p7 mul.f32 %f2, %f2, %f3; @%p7 fma.rn.f32 %f1, %f17, %f2, %f1;
    @%p8 ld.global.f32 %f2, [%rd12 + 72]; @%p8 ld.global.s8 %rs0, [%rd15 + 72]; @%p8 cvt.rn.f32.s32 %f3, %rs0; @%p8 mul.f32 %f2, %f2, %f3; @%p8 fma.rn.f32 %f1, %f18, %f2, %f1;
    @%p9 ld.global.f32 %f2, [%rd12 + 108]; @%p9 ld.global.s8 %rs0, [%rd15 + 108]; @%p9 cvt.rn.f32.s32 %f3, %rs0; @%p9 mul.f32 %f2, %f2, %f3; @%p9 fma.rn.f32 %f1, %f19, %f2, %f1;
    bra L_afq_kred;
L_afq_k_f16:
    mul.wide.u32 %rd14, %r11, 2; add.u64 %rd15, %rd12, %rd14;
    ld.global.b16 %h0, [%rd15];      cvt.f32.f16 %f2, %h0; mul.f32 %f1, %f16, %f2;
    @%p7 ld.global.b16 %h0, [%rd15 + 64];  @%p7 cvt.f32.f16 %f2, %h0; @%p7 fma.rn.f32 %f1, %f17, %f2, %f1;
    @%p8 ld.global.b16 %h0, [%rd15 + 128]; @%p8 cvt.f32.f16 %f2, %h0; @%p8 fma.rn.f32 %f1, %f18, %f2, %f1;
    @%p9 ld.global.b16 %h0, [%rd15 + 192]; @%p9 cvt.f32.f16 %f2, %h0; @%p9 fma.rn.f32 %f1, %f19, %f2, %f1;
    bra L_afq_kred;
L_afq_k_f32:
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd12, %rd14;
    ld.global.f32 %f2, [%rd15];      mul.f32 %f1, %f16, %f2;
    @%p7 ld.global.f32 %f2, [%rd15 + 128]; @%p7 fma.rn.f32 %f1, %f17, %f2, %f1;
    @%p8 ld.global.f32 %f2, [%rd15 + 256]; @%p8 fma.rn.f32 %f1, %f18, %f2, %f1;
    @%p9 ld.global.f32 %f2, [%rd15 + 384]; @%p9 fma.rn.f32 %f1, %f19, %f2, %f1;

L_afq_kred:
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;

    max.f32 %f22, %f20, %f1;
    sub.f32 %f23, %f20, %f22; mul.f32 %f23, %f23, 0f3FB8AA3B; ex2.approx.f32 %f23, %f23;
    sub.f32 %f24, %f1, %f22;  mul.f32 %f24, %f24, 0f3FB8AA3B; ex2.approx.f32 %f24, %f24;
    mov.f32 %f20, %f22;
    fma.rn.f32 %f21, %f21, %f23, %f24;

    mul.f32 %f12, %f12, %f23;
    @%p7 mul.f32 %f13, %f13, %f23;
    @%p8 mul.f32 %f14, %f14, %f23;
    @%p9 mul.f32 %f15, %f15, %f23;

    @%p3 bra L_afq_v_f32;
    @%p4 bra L_afq_v_f16;
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd15, %rd13, 4; add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd13];      ld.global.s8 %rs0, [%rd15];      cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f2, %f3; fma.rn.f32 %f12, %f2, %f24, %f12;
    @%p7 ld.global.f32 %f2, [%rd13 + 36]; @%p7 ld.global.s8 %rs0, [%rd15 + 36]; @%p7 cvt.rn.f32.s32 %f3, %rs0; @%p7 mul.f32 %f2, %f2, %f3; @%p7 fma.rn.f32 %f13, %f2, %f24, %f13;
    @%p8 ld.global.f32 %f2, [%rd13 + 72]; @%p8 ld.global.s8 %rs0, [%rd15 + 72]; @%p8 cvt.rn.f32.s32 %f3, %rs0; @%p8 mul.f32 %f2, %f2, %f3; @%p8 fma.rn.f32 %f14, %f2, %f24, %f14;
    @%p9 ld.global.f32 %f2, [%rd13 + 108]; @%p9 ld.global.s8 %rs0, [%rd15 + 108]; @%p9 cvt.rn.f32.s32 %f3, %rs0; @%p9 mul.f32 %f2, %f2, %f3; @%p9 fma.rn.f32 %f15, %f2, %f24, %f15;
    bra L_afq_next;
L_afq_v_f16:
    mul.wide.u32 %rd14, %r11, 2; add.u64 %rd15, %rd13, %rd14;
    ld.global.b16 %h0, [%rd15];      cvt.f32.f16 %f2, %h0; fma.rn.f32 %f12, %f2, %f24, %f12;
    @%p7 ld.global.b16 %h0, [%rd15 + 64];  @%p7 cvt.f32.f16 %f2, %h0; @%p7 fma.rn.f32 %f13, %f2, %f24, %f13;
    @%p8 ld.global.b16 %h0, [%rd15 + 128]; @%p8 cvt.f32.f16 %f2, %h0; @%p8 fma.rn.f32 %f14, %f2, %f24, %f14;
    @%p9 ld.global.b16 %h0, [%rd15 + 192]; @%p9 cvt.f32.f16 %f2, %h0; @%p9 fma.rn.f32 %f15, %f2, %f24, %f15;
    bra L_afq_next;
L_afq_v_f32:
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd13, %rd14;
    ld.global.f32 %f2, [%rd15];      fma.rn.f32 %f12, %f2, %f24, %f12;
    @%p7 ld.global.f32 %f2, [%rd15 + 128]; @%p7 fma.rn.f32 %f13, %f2, %f24, %f13;
    @%p8 ld.global.f32 %f2, [%rd15 + 256]; @%p8 fma.rn.f32 %f14, %f2, %f24, %f14;
    @%p9 ld.global.f32 %f2, [%rd15 + 384]; @%p9 fma.rn.f32 %f15, %f2, %f24, %f15;

L_afq_next:
    add.u32 %r23, %r23, 8;
    bra L_afq_ploop;

L_afq_merge:
    setp.eq.u32 %p6, %r11, 0;
    @%p6 shl.b32 %r15, %r10, 2;
    @%p6 mov.u32 %r16, sm_mf; @%p6 add.u32 %r16, %r16, %r15; @%p6 st.shared.f32 [%r16], %f20;
    @%p6 mov.u32 %r16, sm_lf; @%p6 add.u32 %r16, %r16, %r15; @%p6 st.shared.f32 [%r16], %f21;

    shl.b32 %r24, %r10, 7;    // warp * 128
    add.u32 %r24, %r24, %r11; // warp * 128 + lane
    shl.b32 %r24, %r24, 2;    // byte offset
    mov.u32 %r16, sm_of;
    add.u32 %r16, %r16, %r24;
    st.shared.f32 [%r16], %f12;
    @%p7 st.shared.f32 [%r16 + 128], %f13;
    @%p8 st.shared.f32 [%r16 + 256], %f14;
    @%p9 st.shared.f32 [%r16 + 384], %f15;
    bar.sync 0;

    // Warp 0 lanes 0..7 reduce 8 warps' (m, l) into sm_wf[0..7] and sm_invl[0]
    setp.lt.u32 %p6, %r9, 8;
    @!%p6 bra L_afq_wait_w;
    shl.b32 %r15, %r9, 2;
    mov.u32 %r16, sm_mf; add.u32 %r16, %r16, %r15; ld.shared.f32 %f1, [%r16];
    mov.u32 %r16, sm_lf; add.u32 %r16, %r16, %r15; ld.shared.f32 %f2, [%r16];
    // Max over 8 lanes (only valid within lanes 0..7; lanes 8..31 aren't here, so use tid 0!)
L_afq_wait_w:
    setp.eq.u32 %p6, %r9, 0;
    @!%p6 bra L_afq_wait2;
    ld.shared.f32 %f1, [sm_mf];
    ld.shared.f32 %f2, [sm_mf + 4];  max.f32 %f5, %f1, %f2;
    ld.shared.f32 %f3, [sm_mf + 8];  max.f32 %f5, %f5, %f3;
    ld.shared.f32 %f4, [sm_mf + 12]; max.f32 %f5, %f5, %f4;
    ld.shared.f32 %f6, [sm_mf + 16]; max.f32 %f5, %f5, %f6;
    ld.shared.f32 %f7, [sm_mf + 20]; max.f32 %f5, %f5, %f7;
    ld.shared.f32 %f8, [sm_mf + 24]; max.f32 %f5, %f5, %f8;
    ld.shared.f32 %f9, [sm_mf + 28]; max.f32 %f5, %f5, %f9; // m_all

    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1; st.shared.f32 [sm_wf], %f1;
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2; st.shared.f32 [sm_wf + 4], %f2;
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3; st.shared.f32 [sm_wf + 8], %f3;
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; st.shared.f32 [sm_wf + 12], %f4;
    sub.f32 %f6, %f6, %f5; mul.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6; st.shared.f32 [sm_wf + 16], %f6;
    sub.f32 %f7, %f7, %f5; mul.f32 %f7, %f7, 0f3FB8AA3B; ex2.approx.f32 %f7, %f7; st.shared.f32 [sm_wf + 20], %f7;
    sub.f32 %f8, %f8, %f5; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8; st.shared.f32 [sm_wf + 24], %f8;
    sub.f32 %f9, %f9, %f5; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9; st.shared.f32 [sm_wf + 28], %f9;

    ld.shared.f32 %f10, [sm_lf];      mul.f32 %f11, %f10, %f1;
    ld.shared.f32 %f10, [sm_lf + 4];  fma.rn.f32 %f11, %f10, %f2, %f11;
    ld.shared.f32 %f10, [sm_lf + 8];  fma.rn.f32 %f11, %f10, %f3, %f11;
    ld.shared.f32 %f10, [sm_lf + 12]; fma.rn.f32 %f11, %f10, %f4, %f11;
    ld.shared.f32 %f10, [sm_lf + 16]; fma.rn.f32 %f11, %f10, %f6, %f11;
    ld.shared.f32 %f10, [sm_lf + 20]; fma.rn.f32 %f11, %f10, %f7, %f11;
    ld.shared.f32 %f10, [sm_lf + 24]; fma.rn.f32 %f11, %f10, %f8, %f11;
    ld.shared.f32 %f10, [sm_lf + 28]; fma.rn.f32 %f11, %f10, %f9, %f11;
    rcp.approx.f32 %f11, %f11;
    st.shared.f32 [sm_invl], %f11;
L_afq_wait2:
    bar.sync 0;

    // First hd threads (warps 0..nchunks-1) merge 8 warps + quantize to Q8_1!
    setp.ge.u32 %p6, %r9, %r2;
    @%p6 bra L_afq_exit;

    ld.shared.f32 %f1, [sm_wf];
    ld.shared.f32 %f2, [sm_wf + 4];
    ld.shared.f32 %f3, [sm_wf + 8];
    ld.shared.f32 %f4, [sm_wf + 12];
    ld.shared.f32 %f6, [sm_wf + 16];
    ld.shared.f32 %f7, [sm_wf + 20];
    ld.shared.f32 %f8, [sm_wf + 24];
    ld.shared.f32 %f9, [sm_wf + 28];
    ld.shared.f32 %f11, [sm_invl];

    shl.b32 %r15, %r9, 2;
    mov.u32 %r16, sm_of; add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f25, [%r16];        mul.f32 %f27, %f25, %f1;
    ld.shared.f32 %f25, [%r16 + 512];  fma.rn.f32 %f27, %f25, %f2, %f27;
    ld.shared.f32 %f25, [%r16 + 1024]; fma.rn.f32 %f27, %f25, %f3, %f27;
    ld.shared.f32 %f25, [%r16 + 1536]; fma.rn.f32 %f27, %f25, %f4, %f27;
    ld.shared.f32 %f25, [%r16 + 2048]; fma.rn.f32 %f27, %f25, %f6, %f27;
    ld.shared.f32 %f25, [%r16 + 2560]; fma.rn.f32 %f27, %f25, %f7, %f27;
    ld.shared.f32 %f25, [%r16 + 3072]; fma.rn.f32 %f27, %f25, %f8, %f27;
    ld.shared.f32 %f25, [%r16 + 3584]; fma.rn.f32 %f27, %f25, %f9, %f27;
    mul.f32 %f27, %f27, %f11; // normalized output[h, tid]

    // Fused warp Q8_1 quantization (each warp = 1 block of 32 elems!)
    abs.f32 %f28, %f27;
    shfl.sync.bfly.b32 %f29, %f28, 16, 31, 0xffffffff; max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 8, 31, 0xffffffff;  max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 4, 31, 0xffffffff;  max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 2, 31, 0xffffffff;  max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 1, 31, 0xffffffff;  max.f32 %f28, %f28, %f29;

    mul.f32 %f30, %f28, 0f3C010204; // d = amax / 127.0
    setp.gt.f32 %p11, %f28, 0f00000000;
    mov.f32 %f31, 0f00000000;
    @%p11 rcp.approx.f32 %f31, %f28;
    @%p11 mul.f32 %f31, %f31, 0f42FE0000;

    mul.f32 %f32, %f27, %f31;
    cvt.rni.s32.f32 %rs0, %f32;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;

    mov.s32 %rs1, %rs0;
    shfl.sync.bfly.b32 %rs2, %rs1, 16, 31, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 8, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 4, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 2, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1, 1, 31, 0xffffffff;  add.s32 %rs1, %rs1, %rs2;
    cvt.rn.f32.s32 %f33, %rs1;
    mul.f32 %f33, %f33, %f30; // s = sum(q) * d

    // blk_idx = h * nchunks + warp
    mad.lo.u32 %r25, %r7, %r19, %r10;
    mul.wide.u32 %rd16, %r25, 40;
    add.u64 %rd16, %rd3, %rd16;
    setp.eq.u32 %p6, %r11, 0;
    @%p6 st.global.v2.f32 [%rd16], {%f30, %f33};
    cvt.u64.u32 %rd17, %r11;
    add.u64 %rd17, %rd16, %rd17;
    st.global.s8 [%rd17 + 8], %rs0;
L_afq_exit:
    ret;
}

// =========================================================================
// In-graph step commit: feeds tok_buf[1] -> tok_buf[0] & tok_buf[3+step],
// and increments pos_buf[0] (pos) and pos_buf[1] (step) inside the CUDA Graph!
// Grid: (1, 1, 1), Block: (1, 1, 1)
// =========================================================================
.visible .entry graph_step_commit(
    .param .u64 p_tok_buf,
    .param .u64 p_pos_buf
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;

    ld.param.u64 %rd0, [p_tok_buf];
    ld.param.u64 %rd1, [p_pos_buf];

    ld.global.cv.u32 %r0, [%rd0 + 4];   // pred = tok_buf[1]
    ld.global.cv.u32 %r1, [%rd1];       // pos  = pos_buf[0]
    ld.global.cv.u32 %r2, [%rd1 + 4];   // step = pos_buf[1]

    st.global.u32 [%rd0], %r0;          // tok_buf[0] = pred
    add.u32 %r3, %r2, 3;
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd2, %rd0, %rd2;
    st.global.u32 [%rd2], %r0;          // tok_buf[3 + step] = pred

    add.u32 %r1, %r1, 1;
    add.u32 %r2, %r2, 1;
    st.global.u32 [%rd1], %r1;          // pos_buf[0] = pos + 1
    st.global.u32 [%rd1 + 4], %r2;      // pos_buf[1] = step + 1
    ret;
}

// =========================================================================
// GQA-Batched Split-K FlashDecoding Phase 1 (hd = 64 or 128, gqa = 2..4)
// Reads K and V ONCE per KV head and serves all gqa Q heads simultaneously!
// Grid: (kvh, nsplits, 1), Block: (128, 1, 1) (4 warps)
// Output layout (sm/sl/so) is identical to attn_splitk_p1_hd128.
// =========================================================================
.visible .entry attn_splitk_gqa_p1_hd128(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_sm,
    .param .u64 p_sl,
    .param .u64 p_so,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .u32 p_nsplits,
    .param .f32 p_scale,
    .param .u64 p_pos_ptr
) {
    .shared .align 4 .f32 gsq[512];   // up to 4 Q heads * 128 floats
    .shared .align 4 .f32 gsm_m[4];
    .shared .align 4 .f32 gsm_l[4];
    .shared .align 4 .f32 gsm_o[512]; // 4 warps * 128 floats

    .reg .u64 %rd<20>;
    .reg .u32 %r<28>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<8>;
    .reg .f32 %f<24>;
    .reg .f32 %fk<4>;
    .reg .f32 %fv<4>;
    .reg .f32 %fm<4>;
    .reg .f32 %fl<4>;
    .reg .f32 %fw<4>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;
    .reg .f32 %fd<4>;
    .reg .pred %p<13>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_sm];
    ld.param.u64 %rd4, [p_sl];
    ld.param.u64 %rd5, [p_so];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos];
    ld.param.u64 %rd18, [p_pos_ptr];
    setp.ne.u64 %p10, %rd18, 0;
    @%p10 ld.global.cv.u32 %r3, [%rd18];
    ld.param.u32 %r4, [p_win];
    ld.param.u32 %r5, [p_kv_fmt];
    ld.param.u32 %r6, [p_nsplits];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r12, %ctaid.x;   // kv_head
    mov.u32 %r8, %ctaid.y;    // split s
    mov.u32 %r9, %tid.x;      // 0..127
    shr.u32 %r10, %r9, 5;     // warp 0..3
    and.b32 %r11, %r9, 31;    // lane 0..31

    div.u32 %r24, %r0, %r1;   // gqa = heads / kvh (2..4)
    mul.lo.u32 %r7, %r12, %r24; // h0 = kv_head * gqa
    setp.gt.u32 %p11, %r24, 2;  // has g=2
    setp.gt.u32 %p12, %r24, 3;  // has g=3

    // start_p / split_start / split_end
    add.u32 %r13, %r3, 1;
    mov.u32 %r14, 0;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_gsk_sp;
    setp.le.u32 %p0, %r13, %r4;
    @%p0 bra L_gsk_sp;
    sub.u32 %r14, %r13, %r4;
L_gsk_sp:
    sub.u32 %r15, %r13, %r14;
    add.u32 %r16, %r15, %r6;
    sub.u32 %r16, %r16, 1;
    div.u32 %r16, %r16, %r6;
    mul.lo.u32 %r17, %r8, %r16;
    add.u32 %r17, %r14, %r17; // split_start
    add.u32 %r18, %r17, %r16;
    min.u32 %r18, %r18, %r13; // split_end

    // Load gqa Q heads into gsq[g * 128 + tid]
    mov.u32 %r25, 0;
L_gsk_ldq:
    setp.ge.u32 %p0, %r25, %r24;
    @%p0 bra L_gsk_ldq_done;
    setp.lt.u32 %p1, %r9, %r2;
    @!%p1 bra L_gsk_ldq_next;
    add.u32 %r26, %r7, %r25;
    mul.lo.u32 %r26, %r26, %r2;
    add.u32 %r26, %r26, %r9;
    mul.wide.u32 %rd6, %r26, 4;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.f32 %f1, [%rd6];
    shl.b32 %r27, %r25, 7;
    add.u32 %r27, %r27, %r9;
    mul.wide.u32 %rd7, %r27, 4;
    mov.u64 %rd8, gsq; add.u64 %rd8, %rd8, %rd7;
    st.shared.f32 [%rd8], %f1;
L_gsk_ldq_next:
    add.u32 %r25, %r25, 1;
    bra L_gsk_ldq;
L_gsk_ldq_done:
    bar.sync 0;

    // Lane base pointer in gsq: gsq + lane * 4
    shr.u32 %r19, %r2, 5;     // nchunks = hd / 32 (2 or 4)
    setp.gt.u32 %p7, %r19, 1;
    setp.gt.u32 %p8, %r19, 2;
    setp.gt.u32 %p9, %r19, 3;
    mul.wide.u32 %rd7, %r11, 4;
    mov.u64 %rd19, gsq; add.u64 %rd19, %rd19, %rd7; // gsq_lane_ptr

    // Init online softmax accumulators for g=0..3
    mov.f32 %fm0, 0fFF7FFFFF; mov.f32 %fl0, 0f00000000;
    mov.f32 %fm1, 0fFF7FFFFF; mov.f32 %fl1, 0f00000000;
    mov.f32 %fm2, 0fFF7FFFFF; mov.f32 %fl2, 0f00000000;
    mov.f32 %fm3, 0fFF7FFFFF; mov.f32 %fl3, 0f00000000;
    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000; mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;
    mov.f32 %fb0, 0f00000000; mov.f32 %fb1, 0f00000000; mov.f32 %fb2, 0f00000000; mov.f32 %fb3, 0f00000000;
    mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
    mov.f32 %fd0, 0f00000000; mov.f32 %fd1, 0f00000000; mov.f32 %fd2, 0f00000000; mov.f32 %fd3, 0f00000000;

    // KV stride & head byte offset
    mul.lo.u32 %r20, %r1, %r2;
    setp.eq.u32 %p3, %r5, 0;
    setp.eq.u32 %p4, %r5, 1;
    @%p3 bra L_gsk_sf32;
    @%p4 bra L_gsk_sf16;
    shr.u32 %r21, %r20, 5; mul.lo.u32 %r21, %r21, 36;
    mul.lo.u32 %r22, %r12, %r19; mul.wide.u32 %rd10, %r22, 36;
    bra L_gsk_linit;
L_gsk_sf16:
    shl.b32 %r21, %r20, 1;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 2;
    bra L_gsk_linit;
L_gsk_sf32:
    shl.b32 %r21, %r20, 2;
    mul.lo.u32 %r22, %r12, %r2; mul.wide.u32 %rd10, %r22, 4;

L_gsk_linit:
    add.u32 %r23, %r17, %r10; // p = split_start + warp
L_gsk_ploop:
    setp.ge.u32 %p5, %r23, %r18;
    @%p5 bra L_gsk_merge;

    mul.wide.u32 %rd11, %r23, %r21;
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; // k_ptr
    add.u64 %rd13, %rd2, %rd11; // v_ptr

    // 1+2. Non-blocking overlapped K+V ld.global.nc into distinct registers!
    @%p3 bra L_gsk_k_f32;
    @%p4 bra L_gsk_k_f16;
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd16, %rd13, 4; add.u64 %rd16, %rd16, %rd14;
    ld.global.nc.f32 %f16, [%rd12];        ld.global.nc.s8 %rs0, [%rd15];
    @%p7 ld.global.nc.f32 %f17, [%rd12 + 36];  @%p7 ld.global.nc.s8 %rs1, [%rd15 + 36];
    @%p8 ld.global.nc.f32 %f18, [%rd12 + 72];  @%p8 ld.global.nc.s8 %rs2, [%rd15 + 72];
    @%p9 ld.global.nc.f32 %f19, [%rd12 + 108]; @%p9 ld.global.nc.s8 %rs3, [%rd15 + 108];
    ld.global.nc.f32 %f20, [%rd13];        ld.global.nc.s8 %rs4, [%rd16];
    @%p7 ld.global.nc.f32 %f21, [%rd13 + 36];  @%p7 ld.global.nc.s8 %rs5, [%rd16 + 36];
    @%p8 ld.global.nc.f32 %f22, [%rd13 + 72];  @%p8 ld.global.nc.s8 %rs6, [%rd16 + 72];
    @%p9 ld.global.nc.f32 %f23, [%rd13 + 108]; @%p9 ld.global.nc.s8 %rs7, [%rd16 + 108];
    cvt.rn.f32.s32 %f3, %rs0; mul.f32 %fk0, %f16, %f3;
    @%p7 cvt.rn.f32.s32 %f3, %rs1; @%p7 mul.f32 %fk1, %f17, %f3;
    @%p8 cvt.rn.f32.s32 %f3, %rs2; @%p8 mul.f32 %fk2, %f18, %f3;
    @%p9 cvt.rn.f32.s32 %f3, %rs3; @%p9 mul.f32 %fk3, %f19, %f3;
    cvt.rn.f32.s32 %f3, %rs4; mul.f32 %fv0, %f20, %f3;
    @%p7 cvt.rn.f32.s32 %f3, %rs5; @%p7 mul.f32 %fv1, %f21, %f3;
    @%p8 cvt.rn.f32.s32 %f3, %rs6; @%p8 mul.f32 %fv2, %f22, %f3;
    @%p9 cvt.rn.f32.s32 %f3, %rs7; @%p9 mul.f32 %fv3, %f23, %f3;
    bra L_gsk_g0;
L_gsk_k_f16:
    mul.wide.u32 %rd14, %r11, 2; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.b16 %h0, [%rd15];
    @%p7 ld.global.nc.b16 %h1, [%rd15 + 64];
    @%p8 ld.global.nc.b16 %h2, [%rd15 + 128];
    @%p9 ld.global.nc.b16 %h3, [%rd15 + 192];
    ld.global.nc.b16 %h4, [%rd16];
    @%p7 ld.global.nc.b16 %h5, [%rd16 + 64];
    @%p8 ld.global.nc.b16 %h6, [%rd16 + 128];
    @%p9 ld.global.nc.b16 %h7, [%rd16 + 192];
    cvt.f32.f16 %fk0, %h0;
    @%p7 cvt.f32.f16 %fk1, %h1;
    @%p8 cvt.f32.f16 %fk2, %h2;
    @%p9 cvt.f32.f16 %fk3, %h3;
    cvt.f32.f16 %fv0, %h4;
    @%p7 cvt.f32.f16 %fv1, %h5;
    @%p8 cvt.f32.f16 %fv2, %h6;
    @%p9 cvt.f32.f16 %fv3, %h7;
    bra L_gsk_g0;
L_gsk_k_f32:
    mul.wide.u32 %rd14, %r11, 4; add.u64 %rd15, %rd12, %rd14; add.u64 %rd16, %rd13, %rd14;
    ld.global.nc.f32 %fk0, [%rd15];
    @%p7 ld.global.nc.f32 %fk1, [%rd15 + 128];
    @%p8 ld.global.nc.f32 %fk2, [%rd15 + 256];
    @%p9 ld.global.nc.f32 %fk3, [%rd15 + 384];
    ld.global.nc.f32 %fv0, [%rd16];
    @%p7 ld.global.nc.f32 %fv1, [%rd16 + 128];
    @%p8 ld.global.nc.f32 %fv2, [%rd16 + 256];
    @%p9 ld.global.nc.f32 %fv3, [%rd16 + 384];

L_gsk_g0:
    // --- Q head g=0 ---
    ld.shared.f32 %f4, [%rd19];            mul.f32 %f1, %f4, %fk0;
    @%p7 ld.shared.f32 %f4, [%rd19 + 128]; @%p7 fma.rn.f32 %f1, %f4, %fk1, %f1;
    @%p8 ld.shared.f32 %f4, [%rd19 + 256]; @%p8 fma.rn.f32 %f1, %f4, %fk2, %f1;
    @%p9 ld.shared.f32 %f4, [%rd19 + 384]; @%p9 fma.rn.f32 %f1, %f4, %fk3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;
    max.f32 %f5, %fm0, %f1;
    sub.f32 %f6, %fm0, %f5; mul.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6;
    sub.f32 %fw0, %f1, %f5; mul.f32 %fw0, %fw0, 0f3FB8AA3B; ex2.approx.f32 %fw0, %fw0;
    mov.f32 %fm0, %f5;
    fma.rn.f32 %fl0, %fl0, %f6, %fw0;
    mul.f32 %fa0, %fa0, %f6; fma.rn.f32 %fa0, %fv0, %fw0, %fa0;
    @%p7 mul.f32 %fa1, %fa1, %f6; @%p7 fma.rn.f32 %fa1, %fv1, %fw0, %fa1;
    @%p8 mul.f32 %fa2, %fa2, %f6; @%p8 fma.rn.f32 %fa2, %fv2, %fw0, %fa2;
    @%p9 mul.f32 %fa3, %fa3, %f6; @%p9 fma.rn.f32 %fa3, %fv3, %fw0, %fa3;

    // --- Q head g=1 ---
    ld.shared.f32 %f4, [%rd19 + 512];      mul.f32 %f1, %f4, %fk0;
    @%p7 ld.shared.f32 %f4, [%rd19 + 640]; @%p7 fma.rn.f32 %f1, %f4, %fk1, %f1;
    @%p8 ld.shared.f32 %f4, [%rd19 + 768]; @%p8 fma.rn.f32 %f1, %f4, %fk2, %f1;
    @%p9 ld.shared.f32 %f4, [%rd19 + 896]; @%p9 fma.rn.f32 %f1, %f4, %fk3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;
    max.f32 %f5, %fm1, %f1;
    sub.f32 %f6, %fm1, %f5; mul.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6;
    sub.f32 %fw1, %f1, %f5; mul.f32 %fw1, %fw1, 0f3FB8AA3B; ex2.approx.f32 %fw1, %fw1;
    mov.f32 %fm1, %f5;
    fma.rn.f32 %fl1, %fl1, %f6, %fw1;
    mul.f32 %fb0, %fb0, %f6; fma.rn.f32 %fb0, %fv0, %fw1, %fb0;
    @%p7 mul.f32 %fb1, %fb1, %f6; @%p7 fma.rn.f32 %fb1, %fv1, %fw1, %fb1;
    @%p8 mul.f32 %fb2, %fb2, %f6; @%p8 fma.rn.f32 %fb2, %fv2, %fw1, %fb2;
    @%p9 mul.f32 %fb3, %fb3, %f6; @%p9 fma.rn.f32 %fb3, %fv3, %fw1, %fb3;

    // --- Q head g=2 (if gqa > 2) ---
    @!%p11 bra L_gsk_next;
    ld.shared.f32 %f4, [%rd19 + 1024];      mul.f32 %f1, %f4, %fk0;
    @%p7 ld.shared.f32 %f4, [%rd19 + 1152]; @%p7 fma.rn.f32 %f1, %f4, %fk1, %f1;
    @%p8 ld.shared.f32 %f4, [%rd19 + 1280]; @%p8 fma.rn.f32 %f1, %f4, %fk2, %f1;
    @%p9 ld.shared.f32 %f4, [%rd19 + 1408]; @%p9 fma.rn.f32 %f1, %f4, %fk3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;
    max.f32 %f5, %fm2, %f1;
    sub.f32 %f6, %fm2, %f5; mul.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6;
    sub.f32 %fw2, %f1, %f5; mul.f32 %fw2, %fw2, 0f3FB8AA3B; ex2.approx.f32 %fw2, %fw2;
    mov.f32 %fm2, %f5;
    fma.rn.f32 %fl2, %fl2, %f6, %fw2;
    mul.f32 %fc0, %fc0, %f6; fma.rn.f32 %fc0, %fv0, %fw2, %fc0;
    @%p7 mul.f32 %fc1, %fc1, %f6; @%p7 fma.rn.f32 %fc1, %fv1, %fw2, %fc1;
    @%p8 mul.f32 %fc2, %fc2, %f6; @%p8 fma.rn.f32 %fc2, %fv2, %fw2, %fc2;
    @%p9 mul.f32 %fc3, %fc3, %f6; @%p9 fma.rn.f32 %fc3, %fv3, %fw2, %fc3;

    // --- Q head g=3 (if gqa > 3) ---
    @!%p12 bra L_gsk_next;
    ld.shared.f32 %f4, [%rd19 + 1536];      mul.f32 %f1, %f4, %fk0;
    @%p7 ld.shared.f32 %f4, [%rd19 + 1664]; @%p7 fma.rn.f32 %f1, %f4, %fk1, %f1;
    @%p8 ld.shared.f32 %f4, [%rd19 + 1792]; @%p8 fma.rn.f32 %f1, %f4, %fk2, %f1;
    @%p9 ld.shared.f32 %f4, [%rd19 + 1920]; @%p9 fma.rn.f32 %f1, %f4, %fk3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;
    max.f32 %f5, %fm3, %f1;
    sub.f32 %f6, %fm3, %f5; mul.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6;
    sub.f32 %fw3, %f1, %f5; mul.f32 %fw3, %fw3, 0f3FB8AA3B; ex2.approx.f32 %fw3, %fw3;
    mov.f32 %fm3, %f5;
    fma.rn.f32 %fl3, %fl3, %f6, %fw3;
    mul.f32 %fd0, %fd0, %f6; fma.rn.f32 %fd0, %fv0, %fw3, %fd0;
    @%p7 mul.f32 %fd1, %fd1, %f6; @%p7 fma.rn.f32 %fd1, %fv1, %fw3, %fd1;
    @%p8 mul.f32 %fd2, %fd2, %f6; @%p8 fma.rn.f32 %fd2, %fv2, %fw3, %fd2;
    @%p9 mul.f32 %fd3, %fd3, %f6; @%p9 fma.rn.f32 %fd3, %fv3, %fw3, %fd3;

L_gsk_next:
    add.u32 %r23, %r23, 4;
    bra L_gsk_ploop;

L_gsk_merge:
    // Merge 4 warps for each g = 0..gqa-1 and store into sm/sl/so[(h0+g)*nsplits + split]
    mov.u32 %r25, 0;
L_gsk_mloop:
    setp.ge.u32 %p0, %r25, %r24;
    @%p0 bra L_gsk_exit;

    // Select (m, l, a0..a3) for current g (%r25)
    setp.eq.u32 %p1, %r25, 0;
    @%p1 mov.f32 %f1, %fm0; @%p1 mov.f32 %f2, %fl0;
    @%p1 mov.f32 %f4, %fa0; @%p1 mov.f32 %f5, %fa1; @%p1 mov.f32 %f6, %fa2; @%p1 mov.f32 %f7, %fa3;
    setp.eq.u32 %p1, %r25, 1;
    @%p1 mov.f32 %f1, %fm1; @%p1 mov.f32 %f2, %fl1;
    @%p1 mov.f32 %f4, %fb0; @%p1 mov.f32 %f5, %fb1; @%p1 mov.f32 %f6, %fb2; @%p1 mov.f32 %f7, %fb3;
    setp.eq.u32 %p1, %r25, 2;
    @%p1 mov.f32 %f1, %fm2; @%p1 mov.f32 %f2, %fl2;
    @%p1 mov.f32 %f4, %fc0; @%p1 mov.f32 %f5, %fc1; @%p1 mov.f32 %f6, %fc2; @%p1 mov.f32 %f7, %fc3;
    setp.eq.u32 %p1, %r25, 3;
    @%p1 mov.f32 %f1, %fm3; @%p1 mov.f32 %f2, %fl3;
    @%p1 mov.f32 %f4, %fd0; @%p1 mov.f32 %f5, %fd1; @%p1 mov.f32 %f6, %fd2; @%p1 mov.f32 %f7, %fd3;

    setp.eq.u32 %p6, %r11, 0;
    @%p6 mul.wide.u32 %rd14, %r10, 4;
    @%p6 mov.u64 %rd15, gsm_m; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f1;
    @%p6 mov.u64 %rd15, gsm_l; @%p6 add.u64 %rd15, %rd15, %rd14; @%p6 st.shared.f32 [%rd15], %f2;

    shl.b32 %r26, %r10, 7; add.u32 %r26, %r26, %r11;
    mul.wide.u32 %rd14, %r26, 4;
    mov.u64 %rd15, gsm_o; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f4;
    @%p7 st.shared.f32 [%rd15 + 128], %f5;
    @%p8 st.shared.f32 [%rd15 + 256], %f6;
    @%p9 st.shared.f32 [%rd15 + 384], %f7;
    bar.sync 0;

    setp.lt.u32 %p0, %r9, %r2;
    @!%p0 bra L_gsk_mnext;

    mov.u64 %rd14, gsm_m;
    ld.shared.f32 %f8, [%rd14];
    ld.shared.f32 %f9, [%rd14 + 4];
    ld.shared.f32 %f10, [%rd14 + 8];
    ld.shared.f32 %f11, [%rd14 + 12];
    max.f32 %f12, %f8, %f9;
    max.f32 %f13, %f10, %f11;
    max.f32 %f12, %f12, %f13; // gm

    sub.f32 %f8, %f8, %f12;   mul.f32 %f8, %f8, 0f3FB8AA3B;   ex2.approx.f32 %f8, %f8;
    sub.f32 %f9, %f9, %f12;   mul.f32 %f9, %f9, 0f3FB8AA3B;   ex2.approx.f32 %f9, %f9;
    sub.f32 %f10, %f10, %f12; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;
    sub.f32 %f11, %f11, %f12; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;

    mov.u64 %rd14, gsm_l;
    ld.shared.f32 %f13, [%rd14];      mul.f32 %f14, %f13, %f8;
    ld.shared.f32 %f13, [%rd14 + 4];  fma.rn.f32 %f14, %f13, %f9, %f14;
    ld.shared.f32 %f13, [%rd14 + 8];  fma.rn.f32 %f14, %f13, %f10, %f14;
    ld.shared.f32 %f13, [%rd14 + 12]; fma.rn.f32 %f14, %f13, %f11, %f14; // gl

    mul.wide.u32 %rd14, %r9, 4;
    mov.u64 %rd15, gsm_o; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f13, [%rd15];        mul.f32 %f15, %f13, %f8;
    ld.shared.f32 %f13, [%rd15 + 512];  fma.rn.f32 %f15, %f13, %f9, %f15;
    ld.shared.f32 %f13, [%rd15 + 1024]; fma.rn.f32 %f15, %f13, %f10, %f15;
    ld.shared.f32 %f13, [%rd15 + 1536]; fma.rn.f32 %f15, %f13, %f11, %f15;

    // slot = (h0 + g) * nsplits + split
    add.u32 %r26, %r7, %r25;
    mul.lo.u32 %r26, %r26, %r6;
    add.u32 %r26, %r26, %r8;
    setp.eq.u32 %p6, %r9, 0;
    @%p6 mul.wide.u32 %rd14, %r26, 4;
    @%p6 add.u64 %rd15, %rd3, %rd14; @%p6 st.global.f32 [%rd15], %f12;
    @%p6 add.u64 %rd15, %rd4, %rd14; @%p6 st.global.f32 [%rd15], %f14;

    mul.wide.u32 %rd14, %r26, %r2;
    cvt.u64.u32 %rd15, %r9;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd5, %rd14;
    st.global.f32 [%rd14], %f15;

L_gsk_mnext:
    bar.sync 0;
    add.u32 %r25, %r25, 1;
    bra L_gsk_mloop;

L_gsk_exit:
    ret;
}
"#;
