//! Keel CUDA Tensor Core (`sm_80+`) FP16-MMA Prefill GEMM Kernels.
//!
//! Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (Ampere/Ada/Blackwell
//! hardware Tensor Cores with FP32 accumulation) on `BM=32, BN=32, BK=32` shared
//! memory tiles (4 KB SMEM/CTA for high SM occupancy), dequantizing `Q4_K`, `Q8_0`,
//! and `Q4_0` weights on the fly with 2x register reuse along N.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub fn build_mma_ptx() -> String {
    let mut s = String::with_capacity(28 * 1024);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

"#,
    );
    s.push_str(PTX_MMA_Q4_K);
    s.push_str(PTX_MMA_Q8_0);
    s.push_str(PTX_MMA_MXFP4_GROUPED);
    s.push_str(PTX_MMA_MXFP4_GROUPED64);
    s.push_str(PTX_MMA_Q4_0);
    s.push_str(PTX_MMA_Q6_K);
    s.push_str(crate::cuda_ptx_mma64::PTX_MMA_Q4_K_64);
    s.push_str(crate::cuda_ptx_mma64::PTX_MMA_Q6_K_64);
    s.push_str(crate::cuda_ptx_mma64_q8::PTX_MMA_Q8_0_64);
    s.push_str(crate::cuda_ptx_mma_fa::PTX_ATTN_PREFILL_MMA);
    s.push_str(crate::cuda_ptx_gemm_f16::PTX_GEMM_F16_KERNELS);
    s.push_str(&crate::cuda_ptx_gemm_f16_256::ptx_gemm_f16_128x256());
    s
}

const PTX_MMA_Q4_K: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q4_K (BM=32, BN=32, BK=32)
// Grid: (ceil(out/32), ceil(batch/32), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q4_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW[1024]; // 32 x 32 f16
    .shared .align 16 .b16 sX[1024]; // 32 x 32 f16

    .reg .u64 %rd<16>;
    .reg .u32 %r<36>;
    .reg .b32 %b<6>;
    .reg .b16 %h<10>;
    .reg .f32 %f<16>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;       // 0..127
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5; // row0 = ctaid.x * 32
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5; // t0   = ctaid.y * 32

    // Accumulators for 2x mma.sync.m16n8k16 per warp (16x16 output tile/warp)
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    // Precompute W load indices: rw = tid >> 2 (0..31), kw = (tid & 3) << 3 (0,8,16,24)
    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6;
    sub.u32 %r9, %r1, 1;
    min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 8;      // nsb = inn / 256
    mul.lo.u32 %r11, %r10, 144;
    mul.wide.u32 %rd3, %r8, %r11;
    add.u64 %rd3, %rd0, %rd3;  // w_row_base

    // Precompute X load indices: tx = tid >> 3 (0..15), kx = (tid & 7) << 2 (0..28)
    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; // x_tok_base_a
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 16; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15; // x_tok_base_b

    // Precompute sW/sX store addresses
    shl.b32 %r16, %r6, 5; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW; add.u64 %rd5, %rd6, %rd5; // sW_st_ptr

    shl.b32 %r16, %r12, 5; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX; add.u64 %rd6, %rd7, %rd6; // sX_st_ptr

    // Precompute MMA fragment load pointers for this lane
    shr.u32 %r17, %r3, 5;      // warp 0..3
    and.b32 %r18, %r3, 31;     // lane 0..31
    shr.u32 %r19, %r17, 1;     // warp_m 0..1
    and.b32 %r20, %r17, 1;     // warp_n 0..1
    shr.u32 %r21, %r18, 2;     // gid 0..7
    and.b32 %r22, %r18, 3;     // tid_g 0..3

    // sW_ld_ptr = sW + ((warp_m*16 + gid)*32 + tid_g*2) * 2
    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21;
    shl.b32 %r23, %r23, 5;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW; add.u64 %rd7, %rd8, %rd7; // sW_mma_ptr

    // sX_ld_ptr = sX + ((warp_n*16 + gid)*32 + tid_g*2) * 2
    shl.b32 %r23, %r20, 4; add.u32 %r23, %r23, %r21;
    shl.b32 %r23, %r23, 5; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX; add.u64 %rd8, %rd9, %rd8; // sX_mma_ptr

    // Main K loop: k0 = 0, 32, 64, ..., inn - 32
    mov.u32 %r25, 0;
L_mk_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_mk_store;

    // 1. Load 2x4 f32 from X (tokens tx and tx+16) -> convert to f16 -> store to sX
    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 2], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 4], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 6], %h3;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6 + 1024], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 1026], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 1028], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 1030], %h3;

    // 2. Dequantize 8 Q4_K weights for (sb = k0>>8, sub = (k0>>5)&7, kw) -> store 8 f16 to sW
    shr.u32 %r26, %r25, 8;
    shr.u32 %r27, %r25, 5; and.b32 %r27, %r27, 7;
    mul.wide.u32 %rd9, %r26, 144;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.b16 %h0, [%rd10];
    ld.global.b16 %h1, [%rd10 + 2];
    cvt.f32.f16 %f4, %h0;
    cvt.f32.f16 %f5, %h1;

    setp.lt.u32 %p1, %r27, 4;
    @!%p1 bra L_mk_shi;
    add.u32 %r28, %r27, 4; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r29, [%rd11]; and.b32 %r29, %r29, 63;
    add.u32 %r28, %r27, 8; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r30, [%rd11]; and.b32 %r30, %r30, 63;
    bra L_mk_deq;
L_mk_shi:
    add.u32 %r28, %r27, 8; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r31, [%rd11];
    cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r32, [%rd11];
    add.u32 %r28, %r27, 4; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r33, [%rd11];
    and.b32 %r29, %r31, 15; and.b32 %r32, %r32, 192; shr.u32 %r32, %r32, 2; or.b32 %r29, %r29, %r32;
    shr.u32 %r30, %r31, 4;  and.b32 %r33, %r33, 192; shr.u32 %r33, %r33, 2; or.b32 %r30, %r30, %r33;
L_mk_deq:
    cvt.rn.f32.u32 %f6, %r29; mul.f32 %f6, %f6, %f4;
    cvt.rn.f32.u32 %f7, %r30; mul.f32 %f7, %f7, %f5;
    neg.f32 %f7, %f7;

    shr.u32 %r28, %r27, 1; shl.b32 %r28, %r28, 5; add.u32 %r28, %r28, %r7; add.u32 %r28, %r28, 16;
    cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11;
    ld.global.u32 %r31, [%rd11];
    ld.global.u32 %r32, [%rd11 + 4];
    and.b32 %r33, %r27, 1; shl.b32 %r33, %r33, 2;
    shr.u32 %r31, %r31, %r33;
    shr.u32 %r32, %r32, %r33;

    and.b32 %r34, %r31, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5], %h0;
    shr.u32 %r34, %r31, 8;  and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 2], %h0;
    shr.u32 %r34, %r31, 16; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 4], %h0;
    shr.u32 %r34, %r31, 24; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 6], %h0;

    and.b32 %r34, %r32, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 8], %h0;
    shr.u32 %r34, %r32, 8;  and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 10], %h0;
    shr.u32 %r34, %r32, 16; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 12], %h0;
    shr.u32 %r34, %r32, 24; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 14], %h0;

    bar.sync 0;

    // 3. Tensor Core MMA step 0 (kk = 0..15): reuse A across B0 and B1!
    ld.shared.b32 %b0, [%rd7];        ld.shared.b32 %b1, [%rd7 + 512];
    ld.shared.b32 %b2, [%rd7 + 16];   ld.shared.b32 %b3, [%rd7 + 528];
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 512];  ld.shared.b32 %b5, [%rd8 + 528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    // 4. Tensor Core MMA step 1 (kk = 16..31)
    ld.shared.b32 %b0, [%rd7 + 32];   ld.shared.b32 %b1, [%rd7 + 544];
    ld.shared.b32 %b2, [%rd7 + 48];   ld.shared.b32 %b3, [%rd7 + 560];
    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 544];  ld.shared.b32 %b5, [%rd8 + 560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    bar.sync 0;
    add.u32 %r25, %r25, 32;
    bra L_mk_loop;

L_mk_store:
    shl.b32 %r26, %r19, 4; add.u32 %r26, %r26, %r21; add.u32 %r26, %r26, %r4; // r0
    add.u32 %r27, %r26, 8;                                                     // r1
    shl.b32 %r28, %r20, 4; shl.b32 %r29, %r22, 1; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r5; // c0
    add.u32 %r29, %r28, 1;                                                     // c1

    setp.lt.u32 %p2, %r26, %r1; setp.lt.u32 %p3, %r27, %r1;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f0;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f1;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f2;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f3;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f12;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f13;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f14;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f15;
    ret;
}
"#;

const PTX_MMA_Q8_0: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q8_0 (BM=32, BN=32, BK=32)
// Grid: (ceil(out/32), ceil(batch/32), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q8_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW[1024];
    .shared .align 16 .b16 sX[1024];

    .reg .u64 %rd<16>;
    .reg .u32 %r<36>;
    .reg .b32 %b<6>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<6>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6; sub.u32 %r9, %r1, 1; min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 5; mul.lo.u32 %r11, %r10, 34;
    mul.wide.u32 %rd3, %r8, %r11; add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 16; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;

    shl.b32 %r16, %r6, 5; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW; add.u64 %rd5, %rd6, %rd5;
    shl.b32 %r16, %r12, 5; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX; add.u64 %rd6, %rd7, %rd6;

    shr.u32 %r17, %r3, 5; and.b32 %r18, %r3, 31;
    shr.u32 %r19, %r17, 1; and.b32 %r20, %r17, 1;
    shr.u32 %r21, %r18, 2; and.b32 %r22, %r18, 3;

    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21; shl.b32 %r23, %r23, 5;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW; add.u64 %rd7, %rd8, %rd7;

    shl.b32 %r23, %r20, 4; add.u32 %r23, %r23, %r21; shl.b32 %r23, %r23, 5;
    add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX; add.u64 %rd8, %rd9, %rd8;

    add.u32 %r34, %r7, 2; cvt.u64.u32 %rd14, %r34;

    mov.u32 %r25, 0;
L_m8_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_m8_store;

    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 2], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 4], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 6], %h3;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6 + 1024], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 1026], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 1028], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 1030], %h3;

    shr.u32 %r26, %r25, 5;
    mul.wide.u32 %rd9, %r26, 34; add.u64 %rd10, %rd3, %rd9;
    ld.global.b16 %h0, [%rd10]; cvt.f32.f16 %f4, %h0;
    add.u64 %rd11, %rd10, %rd14;
    ld.global.s8 %rs0, [%rd11];     cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5], %h0;
    ld.global.s8 %rs1, [%rd11 + 1]; cvt.rn.f32.s32 %f5, %rs1; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 2], %h0;
    ld.global.s8 %rs2, [%rd11 + 2]; cvt.rn.f32.s32 %f5, %rs2; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 4], %h0;
    ld.global.s8 %rs3, [%rd11 + 3]; cvt.rn.f32.s32 %f5, %rs3; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 6], %h0;
    ld.global.s8 %rs4, [%rd11 + 4]; cvt.rn.f32.s32 %f5, %rs4; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 8], %h0;
    ld.global.s8 %rs5, [%rd11 + 5]; cvt.rn.f32.s32 %f5, %rs5; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 10], %h0;
    ld.global.s8 %rs6, [%rd11 + 6]; cvt.rn.f32.s32 %f5, %rs6; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 12], %h0;
    ld.global.s8 %rs7, [%rd11 + 7]; cvt.rn.f32.s32 %f5, %rs7; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 14], %h0;

    bar.sync 0;

    ld.shared.b32 %b0, [%rd7];        ld.shared.b32 %b1, [%rd7 + 512];
    ld.shared.b32 %b2, [%rd7 + 16];   ld.shared.b32 %b3, [%rd7 + 528];
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 512];  ld.shared.b32 %b5, [%rd8 + 528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    ld.shared.b32 %b0, [%rd7 + 32];   ld.shared.b32 %b1, [%rd7 + 544];
    ld.shared.b32 %b2, [%rd7 + 48];   ld.shared.b32 %b3, [%rd7 + 560];
    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 544];  ld.shared.b32 %b5, [%rd8 + 560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    bar.sync 0;
    add.u32 %r25, %r25, 32;
    bra L_m8_loop;

L_m8_store:
    shl.b32 %r26, %r19, 4; add.u32 %r26, %r26, %r21; add.u32 %r26, %r26, %r4;
    add.u32 %r27, %r26, 8;
    shl.b32 %r28, %r20, 4; shl.b32 %r29, %r22, 1; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r5;
    add.u32 %r29, %r28, 1;

    setp.lt.u32 %p2, %r26, %r1; setp.lt.u32 %p3, %r27, %r1;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f0;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f1;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f2;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f3;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f12;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f13;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f14;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f15;
    ret;
}
"#;

const PTX_MMA_Q4_0: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q4_0 (BM=32, BN=32, BK=32)
// Grid: (ceil(out/32), ceil(batch/32), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q4_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW[1024];
    .shared .align 16 .b16 sX[1024];

    .reg .u64 %rd<16>;
    .reg .u32 %r<38>;
    .reg .b32 %b<6>;
    .reg .s32 %rs0;
    .reg .b16 %h<6>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 2;
    add.u32 %r8, %r4, %r6; sub.u32 %r9, %r1, 1; min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 5; mul.lo.u32 %r11, %r10, 18;
    mul.wide.u32 %rd3, %r8, %r11; add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 16; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;

    shl.b32 %r16, %r6, 5; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW; add.u64 %rd5, %rd6, %rd5;
    shl.b32 %r16, %r12, 5; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX; add.u64 %rd6, %rd7, %rd6;

    shr.u32 %r17, %r3, 5; and.b32 %r18, %r3, 31;
    shr.u32 %r19, %r17, 1; and.b32 %r20, %r17, 1;
    shr.u32 %r21, %r18, 2; and.b32 %r22, %r18, 3;

    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21; shl.b32 %r23, %r23, 5;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW; add.u64 %rd7, %rd8, %rd7;

    shl.b32 %r23, %r20, 4; add.u32 %r23, %r23, %r21; shl.b32 %r23, %r23, 5;
    add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX; add.u64 %rd8, %rd9, %rd8;

    add.u32 %r34, %r7, 2; cvt.u64.u32 %rd14, %r34;

    mov.u32 %r25, 0;
L_m4_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_m4_store;

    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 2], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 4], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 6], %h3;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6 + 1024], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 1026], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 1028], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 1030], %h3;

    shr.u32 %r26, %r25, 5;
    mul.wide.u32 %rd9, %r26, 18; add.u64 %rd10, %rd3, %rd9;
    ld.global.b16 %h0, [%rd10]; cvt.f32.f16 %f4, %h0;
    add.u64 %rd11, %rd10, %rd14;

    ld.global.u8 %r35, [%rd11];
    and.b32 %r36, %r35, 15; sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5], %h0;
    shr.u32 %r36, %r35, 4;  sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 32], %h0;

    ld.global.u8 %r35, [%rd11 + 1];
    and.b32 %r36, %r35, 15; sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 2], %h0;
    shr.u32 %r36, %r35, 4;  sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 34], %h0;

    ld.global.u8 %r35, [%rd11 + 2];
    and.b32 %r36, %r35, 15; sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 4], %h0;
    shr.u32 %r36, %r35, 4;  sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 36], %h0;

    ld.global.u8 %r35, [%rd11 + 3];
    and.b32 %r36, %r35, 15; sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 6], %h0;
    shr.u32 %r36, %r35, 4;  sub.s32 %rs0, %r36, 8; cvt.rn.f32.s32 %f5, %rs0; mul.f32 %f5, %f5, %f4; cvt.rn.f16.f32 %h0, %f5; st.shared.b16 [%rd5 + 38], %h0;

    bar.sync 0;

    ld.shared.b32 %b0, [%rd7];        ld.shared.b32 %b1, [%rd7 + 512];
    ld.shared.b32 %b2, [%rd7 + 16];   ld.shared.b32 %b3, [%rd7 + 528];
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 512];  ld.shared.b32 %b5, [%rd8 + 528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    ld.shared.b32 %b0, [%rd7 + 32];   ld.shared.b32 %b1, [%rd7 + 544];
    ld.shared.b32 %b2, [%rd7 + 48];   ld.shared.b32 %b3, [%rd7 + 560];
    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 544];  ld.shared.b32 %b5, [%rd8 + 560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    bar.sync 0;
    add.u32 %r25, %r25, 32;
    bra L_m4_loop;

L_m4_store:
    shl.b32 %r26, %r19, 4; add.u32 %r26, %r26, %r21; add.u32 %r26, %r26, %r4;
    add.u32 %r27, %r26, 8;
    shl.b32 %r28, %r20, 4; shl.b32 %r29, %r22, 1; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r5;
    add.u32 %r29, %r28, 1;

    setp.lt.u32 %p2, %r26, %r1; setp.lt.u32 %p3, %r27, %r1;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f0;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f1;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f2;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f3;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f12;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f13;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f14;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f15;
    ret;
}
"#;

const PTX_MMA_Q6_K: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q6_K (BM=32, BN=32, BK=32)
// Grid: (ceil(out/32), ceil(batch/32), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q6_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW6[1024]; // 32 x 32 f16
    .shared .align 16 .b16 sX6[1024]; // 32 x 32 f16

    .reg .u64 %rd<16>;
    .reg .u32 %r<40>;
    .reg .s32 %rs<4>;
    .reg .b32 %b<6>;
    .reg .b16 %h<10>;
    .reg .f32 %f<16>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;       // 0..127
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5; // row0 = ctaid.x * 32
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5; // t0   = ctaid.y * 32

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    // W load indices: rw = tid >> 2 (0..31), kw = (tid & 3) << 3 (0,8,16,24)
    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6;
    sub.u32 %r9, %r1, 1;
    min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 8;      // nsb = inn / 256
    mul.lo.u32 %r11, %r10, 210;
    mul.wide.u32 %rd3, %r8, %r11;
    add.u64 %rd3, %rd0, %rd3;  // w_row_base

    // X load indices: tx = tid >> 3 (0..15), kx = (tid & 7) << 2 (0..28)
    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 16; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;

    // sW6/sX6 store addresses
    shl.b32 %r16, %r6, 5; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW6; add.u64 %rd5, %rd6, %rd5;

    shl.b32 %r16, %r12, 5; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX6; add.u64 %rd6, %rd7, %rd6;

    // MMA fragment load pointers
    shr.u32 %r17, %r3, 5;
    and.b32 %r18, %r3, 31;
    shr.u32 %r19, %r17, 1;
    and.b32 %r20, %r17, 1;
    shr.u32 %r21, %r18, 2;
    and.b32 %r22, %r18, 3;

    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21;
    shl.b32 %r23, %r23, 5;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW6; add.u64 %rd7, %rd8, %rd7;

    shl.b32 %r23, %r20, 4; add.u32 %r23, %r23, %r21;
    shl.b32 %r23, %r23, 5; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX6; add.u64 %rd8, %rd9, %rd8;

    mov.u32 %r25, 0;
L_m6_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_m6_store;

    // 1. Load 2x4 f32 from X -> f16 -> sX6
    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 2], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 4], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 6], %h3;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6 + 1024], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 1026], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 1028], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 1030], %h3;

    // 2. Branchless Q6_K dequant for 8 elements: sb = k0>>8, sub = (k0>>5)&7, kw = %r7
    shr.u32 %r26, %r25, 8;
    shr.u32 %r27, %r25, 5; and.b32 %r27, %r27, 7; // sub 0..7
    mul.wide.u32 %rd9, %r26, 210;
    add.u64 %rd10, %rd3, %rd9;                    // sb_ptr

    ld.global.b16 %h0, [%rd10 + 208];
    cvt.f32.f16 %f4, %h0;                         // d
    shl.b32 %r28, %r27, 1;
    shr.u32 %r29, %r7, 4;                         // kw >= 16 ? 1 : 0
    add.u32 %r28, %r28, %r29;
    add.u32 %r28, %r28, 192;
    cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11;
    ld.global.s8 %rs0, [%rd11];
    cvt.rn.f32.s32 %f5, %rs0;
    mul.f32 %f6, %f4, %f5;                        // d_sc = d * scale

    // h = sub >> 2, q = sub & 3
    shr.u32 %r28, %r27, 2;                        // h (0 or 1)
    and.b32 %r29, %r27, 3;                        // q (0..3)
    shl.b32 %r30, %r28, 6;                        // h * 64
    and.b32 %r31, %r29, 1; shl.b32 %r31, %r31, 5; // (q & 1) * 32
    add.u32 %r30, %r30, %r31;
    add.u32 %r30, %r30, %r7;                      // ql_off
    cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd10, %rd11;
    ld.global.u16 %r32, [%rd11]; ld.global.u16 %r36, [%rd11 + 2]; shl.b32 %r36, %r36, 16; or.b32 %r32, %r32, %r36;
    ld.global.u16 %r33, [%rd11 + 4]; ld.global.u16 %r36, [%rd11 + 6]; shl.b32 %r36, %r36, 16; or.b32 %r33, %r33, %r36;

    shl.b32 %r30, %r28, 5;                        // h * 32
    add.u32 %r30, %r30, %r7;
    add.u32 %r30, %r30, 128;                      // qh_off
    cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd10, %rd11;
    ld.global.u16 %r34, [%rd11]; ld.global.u16 %r36, [%rd11 + 2]; shl.b32 %r36, %r36, 16; or.b32 %r34, %r34, %r36;
    ld.global.u16 %r35, [%rd11 + 4]; ld.global.u16 %r36, [%rd11 + 6]; shl.b32 %r36, %r36, 16; or.b32 %r35, %r35, %r36;

    shr.u32 %r30, %r29, 1; shl.b32 %r30, %r30, 2; // ql_shift (0 or 4)
    shl.b32 %r31, %r29, 1;                        // qh_shift (0,2,4,6)
    shr.u32 %r32, %r32, %r30;
    shr.u32 %r33, %r33, %r30;
    shr.u32 %r34, %r34, %r31;
    shr.u32 %r35, %r35, %r31;

    // Unpack 8 6-bit signed values (-32..31) -> f16 -> sW6
    and.b32 %r36, %r32, 15; and.b32 %r37, %r34, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5], %h0;
    shr.u32 %r38, %r32, 8;  and.b32 %r36, %r38, 15; shr.u32 %r39, %r34, 8;  and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 2], %h0;
    shr.u32 %r38, %r32, 16; and.b32 %r36, %r38, 15; shr.u32 %r39, %r34, 16; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 4], %h0;
    shr.u32 %r38, %r32, 24; and.b32 %r36, %r38, 15; shr.u32 %r39, %r34, 24; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 6], %h0;

    and.b32 %r36, %r33, 15; and.b32 %r37, %r35, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 8], %h0;
    shr.u32 %r38, %r33, 8;  and.b32 %r36, %r38, 15; shr.u32 %r39, %r35, 8;  and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 10], %h0;
    shr.u32 %r38, %r33, 16; and.b32 %r36, %r38, 15; shr.u32 %r39, %r35, 16; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 12], %h0;
    shr.u32 %r38, %r33, 24; and.b32 %r36, %r38, 15; shr.u32 %r39, %r35, 24; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8; st.shared.b16 [%rd5 + 14], %h0;

    bar.sync 0;

    // 3. Tensor Core MMA step 0 (kk = 0..15)
    ld.shared.b32 %b0, [%rd7];        ld.shared.b32 %b1, [%rd7 + 512];
    ld.shared.b32 %b2, [%rd7 + 16];   ld.shared.b32 %b3, [%rd7 + 528];
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 512];  ld.shared.b32 %b5, [%rd8 + 528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    // 4. Tensor Core MMA step 1 (kk = 16..31)
    ld.shared.b32 %b0, [%rd7 + 32];   ld.shared.b32 %b1, [%rd7 + 544];
    ld.shared.b32 %b2, [%rd7 + 48];   ld.shared.b32 %b3, [%rd7 + 560];
    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 544];  ld.shared.b32 %b5, [%rd8 + 560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    bar.sync 0;
    add.u32 %r25, %r25, 32;
    bra L_m6_loop;

L_m6_store:
    shl.b32 %r26, %r19, 4; add.u32 %r26, %r26, %r21; add.u32 %r26, %r26, %r4;
    add.u32 %r27, %r26, 8;
    shl.b32 %r28, %r20, 4; shl.b32 %r29, %r22, 1; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r5;
    add.u32 %r29, %r28, 1;

    setp.lt.u32 %p2, %r26, %r1; setp.lt.u32 %p3, %r27, %r1;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f0;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f1;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f2;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f3;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f12;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f13;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f14;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f15;
    ret;
}
"#;
const PTX_MMA_MXFP4_GROUPED: &str = r#"
// C2: Tensor Core FP16-MMA GROUPED MXFP4 expert GEMM (BM=32 rows
// of one expert group, BN=32, BK=32). Adapted from gemm_mma_q8_0:
// the weight tile is dequantized from MXFP4 (17B blocks, E2M1 LUT
// arithmetic x e8m0 half-scale, tree nibble order) instead of
// Q8_0, and a prologue scan of the groups table (eid, r0, cnt)
// resolves this CTA's expert slice + row window. X rows are the
// gathered group rows (contiguous), Y rows likewise.
// Grid: (ceil(out/32), total_mtiles32, 1), Block: (128, 1, 1)
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q8_0 (BM=32, BN=32, BK=32)
// Grid: (ceil(out/32), ceil(batch/32), 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry gemm_mma_mxfp4_grouped(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_groups,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_ngroups
) {
    .shared .align 16 .b16 sW[1024];
    .shared .align 16 .b16 sX[1024];

    .reg .u64 %rd<16>;
    .reg .u32 %r<52>;
    .reg .b32 %b<6>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<6>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd13, [p_groups];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r28, [p_ngroups];

    // Grouped scan: mtile ctaid.y -> (eid %r33, group r0 %r34,
    // local row base %r35, tile rows %r36).
    mov.u32 %r30, %ctaid.y;
    mov.u32 %r31, 0;
    mov.u32 %r32, 0;
    mov.u32 %r33, 0;
    mov.u32 %r34, 0;
    mov.u32 %r35, 0;
    mov.u32 %r36, 0;
L_mxg_scan:
    setp.ge.u32 %p7, %r31, %r28;
    @%p7 bra L_mxg_scanfail;
    mul.wide.u32 %rd12, %r31, 12;
    add.u64 %rd12, %rd13, %rd12;
    ld.global.u32 %r37, [%rd12];
    ld.global.u32 %r38, [%rd12 + 4];
    ld.global.u32 %r39, [%rd12 + 8];
    add.u32 %r40, %r39, 31;
    shr.u32 %r40, %r40, 5;
    add.u32 %r41, %r32, %r40;
    setp.lt.u32 %p7, %r30, %r41;
    @%p7 bra L_mxg_found;
    mov.u32 %r32, %r41;
    add.u32 %r31, %r31, 1;
    bra L_mxg_scan;
L_mxg_found:
    mov.u32 %r33, %r37;
    mov.u32 %r34, %r38;
    sub.u32 %r41, %r30, %r32;
    shl.b32 %r35, %r41, 5;
    sub.u32 %r36, %r39, %r35;
    min.u32 %r36, %r36, 32;
    shr.u32 %r37, %r0, 5;
    mul.lo.u32 %r37, %r37, 17;
    mul.lo.u32 %r38, %r33, %r1;
    mul.lo.u32 %r38, %r38, %r37;
    cvt.u64.u32 %rd12, %r38;
    add.u64 %rd0, %rd0, %rd12;
    mul.wide.u32 %rd12, %r34, %r0;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd1, %rd1, %rd12;
    mul.wide.u32 %rd12, %r34, %r1;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd2, %rd2, %rd12;
    mov.u32 %r2, %r36;

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5;
    mov.u32 %r5, %r35;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6; sub.u32 %r9, %r1, 1; min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 5; mul.lo.u32 %r11, %r10, 17;
    mul.wide.u32 %rd3, %r8, %r11; add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 16; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;

    shl.b32 %r16, %r6, 5; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW; add.u64 %rd5, %rd6, %rd5;
    shl.b32 %r16, %r12, 5; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX; add.u64 %rd6, %rd7, %rd6;

    shr.u32 %r17, %r3, 5; and.b32 %r18, %r3, 31;
    shr.u32 %r19, %r17, 1; and.b32 %r20, %r17, 1;
    shr.u32 %r21, %r18, 2; and.b32 %r22, %r18, 3;

    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21; shl.b32 %r23, %r23, 5;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW; add.u64 %rd7, %rd8, %rd7;

    shl.b32 %r23, %r20, 4; add.u32 %r23, %r23, %r21; shl.b32 %r23, %r23, 5;
    add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX; add.u64 %rd8, %rd9, %rd8;

    add.u32 %r34, %r7, 2; cvt.u64.u32 %rd14, %r34;

    mov.u32 %r25, 0;
L_m8_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_m8_store;

    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 2], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 4], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 6], %h3;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; st.shared.b16 [%rd6 + 1024], %h0;
    cvt.rn.f16.f32 %h1, %f5; st.shared.b16 [%rd6 + 1026], %h1;
    cvt.rn.f16.f32 %h2, %f6; st.shared.b16 [%rd6 + 1028], %h2;
    cvt.rn.f16.f32 %h3, %f7; st.shared.b16 [%rd6 + 1030], %h3;

    shr.u32 %r26, %r25, 5;
    mul.wide.u32 %rd9, %r26, 17; add.u64 %rd10, %rd3, %rd9;
    ld.global.u8 %r43, [%rd10];
    setp.lt.u32 %p7, %r43, 2;
    shl.b32 %r44, 2097152, %r43;
    sub.u32 %r45, %r43, 1;
    shl.b32 %r45, %r45, 23;
    selp.u32 %r44, %r44, %r45, %p7;
    mov.b32 %f4, %r44;
    and.b32 %r46, %r7, 8;
    cvt.u64.u32 %rd11, %r46;
    add.u64 %rd11, %rd10, %rd11;
    add.u64 %rd11, %rd11, 1;
    shr.u32 %r47, %r7, 4;
    setp.eq.u32 %p6, %r47, 1;
    ld.global.u8 %r48, [%rd11 + 0];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 0], %h0;
    ld.global.u8 %r48, [%rd11 + 1];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 2], %h0;
    ld.global.u8 %r48, [%rd11 + 2];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 4], %h0;
    ld.global.u8 %r48, [%rd11 + 3];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 6], %h0;
    ld.global.u8 %r48, [%rd11 + 4];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 8], %h0;
    ld.global.u8 %r48, [%rd11 + 5];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 10], %h0;
    ld.global.u8 %r48, [%rd11 + 6];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 12], %h0;
    ld.global.u8 %r48, [%rd11 + 7];
    shr.u32 %r49, %r48, 4;
    and.b32 %r48, %r48, 15;
    selp.u32 %r48, %r49, %r48, %p6;
    and.b32 %r49, %r48, 1;
    shr.u32 %r50, %r48, 1;
    and.b32 %r50, %r50, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r50, 0;
    @%p7 mul.f32 %f6, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r50, 1;
    @%p7 fma.rn.f32 %f6, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r50, 2;
    @%p7 fma.rn.f32 %f6, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r50, 3;
    @%p7 fma.rn.f32 %f6, %f5, 0f40800000, 0f41000000;
    and.b32 %r49, %r48, 8;
    setp.ne.u32 %p7, %r49, 0;
    @%p7 neg.f32 %f6, %f6;
    mul.f32 %f6, %f6, %f4;
    cvt.rn.f16.f32 %h0, %f6;
    st.shared.b16 [%rd5 + 14], %h0;

    bar.sync 0;

    ld.shared.b32 %b0, [%rd7];        ld.shared.b32 %b1, [%rd7 + 512];
    ld.shared.b32 %b2, [%rd7 + 16];   ld.shared.b32 %b3, [%rd7 + 528];
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 512];  ld.shared.b32 %b5, [%rd8 + 528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    ld.shared.b32 %b0, [%rd7 + 32];   ld.shared.b32 %b1, [%rd7 + 544];
    ld.shared.b32 %b2, [%rd7 + 48];   ld.shared.b32 %b3, [%rd7 + 560];
    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f0,%f1,%f2,%f3};
    ld.shared.b32 %b4, [%rd8 + 544];  ld.shared.b32 %b5, [%rd8 + 560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12,%f13,%f14,%f15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%f12,%f13,%f14,%f15};

    bar.sync 0;
    add.u32 %r25, %r25, 32;
    bra L_m8_loop;

L_m8_store:
    shl.b32 %r26, %r19, 4; add.u32 %r26, %r26, %r21; add.u32 %r26, %r26, %r4;
    add.u32 %r27, %r26, 8;
    shl.b32 %r28, %r20, 4; shl.b32 %r29, %r22, 1; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r5;
    add.u32 %r29, %r28, 1;

    setp.lt.u32 %p2, %r26, %r1; setp.lt.u32 %p3, %r27, %r1;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f0;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f1;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f2;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f3;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f12;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f13;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f14;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %f15;
    ret;

L_mxg_scanfail:
    ret;
}
"#;

const PTX_MMA_MXFP4_GROUPED64: &str = r#"
// =========================================================================
// C2: Tensor Core FP16-MMA GROUPED MXFP4 expert GEMM, wide tile
// (BM=64 group rows, BN=64, BK=32). Adapted from gemm_mma_q8_0_64:
// MXFP4 on-the-fly dequant (17B blocks, E2M1 arithmetic x e8m0
// half-scale, tree nibble order) + groups-table scan resolving
// this CTA's expert slice and row window.
// Grid: (ceil(out/64), total_mtiles64, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry gemm_mma_mxfp4_grouped64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_groups,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_ngroups
) {
    .shared .align 16 .b16 sW64[2560]; // 64 x 40 f16 (stride=80B, zero bank conflicts)
    .shared .align 16 .b16 sX64[2560]; // 64 x 40 f16

    .reg .u64 %rd<16>;
    .reg .u32 %r<64>;
    .reg .s32 %rs<8>;
    .reg .b32 %b<8>;
    .reg .b16 %h<10>;
    .reg .f32 %f<10>;
    .reg .f32 %fc<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd13, [p_groups];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r28, [p_ngroups];

    // Grouped scan: mtile64 ctaid.y -> (eid %r33, group r0 %r34,
    // local row base %r35, tile rows %r36).
    mov.u32 %r30, %ctaid.y;
    mov.u32 %r31, 0;
    mov.u32 %r32, 0;
    mov.u32 %r33, 0;
    mov.u32 %r34, 0;
    mov.u32 %r35, 0;
    mov.u32 %r36, 0;
L_mxg64_scan:
    setp.ge.u32 %p7, %r31, %r28;
    @%p7 bra L_mxg64_scanfail;
    mul.wide.u32 %rd12, %r31, 12;
    add.u64 %rd12, %rd13, %rd12;
    ld.global.u32 %r37, [%rd12];
    ld.global.u32 %r38, [%rd12 + 4];
    ld.global.u32 %r39, [%rd12 + 8];
    add.u32 %r40, %r39, 63;
    shr.u32 %r40, %r40, 6;
    add.u32 %r41, %r32, %r40;
    setp.lt.u32 %p7, %r30, %r41;
    @%p7 bra L_mxg64_found;
    mov.u32 %r32, %r41;
    add.u32 %r31, %r31, 1;
    bra L_mxg64_scan;
L_mxg64_found:
    mov.u32 %r33, %r37;
    mov.u32 %r34, %r38;
    sub.u32 %r41, %r30, %r32;
    shl.b32 %r35, %r41, 6;
    sub.u32 %r36, %r39, %r35;
    min.u32 %r36, %r36, 64;
    shr.u32 %r37, %r0, 5;
    mul.lo.u32 %r37, %r37, 17;
    mul.lo.u32 %r38, %r33, %r1;
    mul.lo.u32 %r38, %r38, %r37;
    cvt.u64.u32 %rd12, %r38;
    add.u64 %rd0, %rd0, %rd12;
    mul.wide.u32 %rd12, %r34, %r0;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd1, %rd1, %rd12;
    mul.wide.u32 %rd12, %r34, %r1;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd2, %rd2, %rd12;
    mov.u32 %r2, %r36;

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6; // m0 = ctaid.x * 64
    mov.u32 %r5, %r35; // n0 = local tile row base

    mov.f32 %fc0, 0f00000000;  mov.f32 %fc1, 0f00000000;  mov.f32 %fc2, 0f00000000;  mov.f32 %fc3, 0f00000000;
    mov.f32 %fc4, 0f00000000;  mov.f32 %fc5, 0f00000000;  mov.f32 %fc6, 0f00000000;  mov.f32 %fc7, 0f00000000;
    mov.f32 %fc8, 0f00000000;  mov.f32 %fc9, 0f00000000;  mov.f32 %fc10, 0f00000000; mov.f32 %fc11, 0f00000000;
    mov.f32 %fc12, 0f00000000; mov.f32 %fc13, 0f00000000; mov.f32 %fc14, 0f00000000; mov.f32 %fc15, 0f00000000;

    // W loader: w_row = tid >> 2 (0..63), w_k = (tid & 3) * 8 (0, 8, 16, 24)
    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6;
    sub.u32 %r9, %r1, 1;
    min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 5;          // nblks = inn / 32
    mul.lo.u32 %r11, %r10, 17;     // row_bytes = nblks * 17
    mul.wide.u32 %rd3, %r8, %r11;
    add.u64 %rd3, %rd0, %rd3;      // w_row_ptr

    // X loader: 256 threads load 64x32 = 2048 floats (8 floats/thread)
    // x_row0 = tid >> 3 (0..31), x_k = (tid & 7) * 4 (0..28); also loads x_row1 = x_row0 + 32
    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    add.u32 %r14, %r5, %r12; setp.lt.u32 %p0, %r14, %r2;
    add.u32 %r15, %r14, 32;  setp.lt.u32 %p1, %r15, %r2;
    mul.wide.u32 %rd4, %r14, %r0; cvt.u64.u32 %rd5, %r13; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    mul.wide.u32 %rd5, %r15, %r0; cvt.u64.u32 %rd6, %r13; add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;

    // SMEM store pointers: sW64[w_row * 40 + w_k], sX64[x_row0 * 40 + x_k]
    mul.lo.u32 %r16, %r6, 40; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd9, sW64; add.u64 %rd6, %rd9, %rd6;

    mul.lo.u32 %r16, %r12, 40; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd9, %r16; mov.u64 %rd10, sX64; add.u64 %rd9, %rd10, %rd9;

    // 8 warps: 4x2 grid (wm = warp >> 1 in 0..3, wn = warp & 1 in 0..1)
    shr.u32 %r17, %r3, 5;          // warp 0..7
    and.b32 %r18, %r3, 31;         // lane 0..31
    shr.u32 %r19, %r17, 1;         // wm 0..3
    and.b32 %r20, %r17, 1;         // wn 0..1
    shr.u32 %r21, %r18, 2;         // g = lane >> 2 (0..7)
    and.b32 %r22, %r18, 3;         // t = lane & 3 (0..3)

    // sW_mma (%rd7) = sW64 + ((wm*16 + g)*40 + 2*t)*2
    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21; mul.lo.u32 %r23, %r23, 40;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd10, sW64; add.u64 %rd7, %rd10, %rd7;

    // sX_mma (%rd8) = sX64 + ((wn*32 + g)*40 + 2*t)*2
    shl.b32 %r23, %r20, 5; add.u32 %r23, %r23, %r21; mul.lo.u32 %r23, %r23, 40;
    add.u32 %r23, %r23, %r24; shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd10, sX64; add.u64 %rd8, %rd10, %rd8;

    // Main K loop (step 32)
    mov.u32 %r25, 0;
L_m864_loop:
    setp.ge.u32 %p2, %r25, %r0;
    @%p2 bra L_m864_store;

    // Dequantize 8 MXFP4 elements for (w_row, k0 + w_k .. +7)
    shr.u32 %r26, %r25, 5;
    mul.wide.u32 %rd10, %r26, 17;
    add.u64 %rd10, %rd3, %rd10;       // blk_ptr
    ld.global.u8 %r43, [%rd10];
    setp.lt.u32 %p7, %r43, 2;
    shl.b32 %r44, 2097152, %r43;
    sub.u32 %r45, %r43, 1;
    shl.b32 %r45, %r45, 23;
    selp.u32 %r44, %r44, %r45, %p7;
    mov.b32 %f8, %r44;                // half-scale d
    and.b32 %r46, %r7, 8;
    cvt.u64.u32 %rd11, %r46;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd10, %rd10, 1;          // qs + (w_k & 8)
    shr.u32 %r47, %r7, 4;
    setp.eq.u32 %p6, %r47, 1;
    ld.global.u8 %r50, [%rd10 + 0];
    shr.u32 %r48, %r50, 4;
    and.b32 %r50, %r50, 15;
    selp.u32 %r50, %r48, %r50, %p6;
    ld.global.u8 %r51, [%rd10 + 1];
    shr.u32 %r48, %r51, 4;
    and.b32 %r51, %r51, 15;
    selp.u32 %r51, %r48, %r51, %p6;
    ld.global.u8 %r52, [%rd10 + 2];
    shr.u32 %r48, %r52, 4;
    and.b32 %r52, %r52, 15;
    selp.u32 %r52, %r48, %r52, %p6;
    ld.global.u8 %r53, [%rd10 + 3];
    shr.u32 %r48, %r53, 4;
    and.b32 %r53, %r53, 15;
    selp.u32 %r53, %r48, %r53, %p6;
    ld.global.u8 %r54, [%rd10 + 4];
    shr.u32 %r48, %r54, 4;
    and.b32 %r54, %r54, 15;
    selp.u32 %r54, %r48, %r54, %p6;
    ld.global.u8 %r55, [%rd10 + 5];
    shr.u32 %r48, %r55, 4;
    and.b32 %r55, %r55, 15;
    selp.u32 %r55, %r48, %r55, %p6;
    ld.global.u8 %r56, [%rd10 + 6];
    shr.u32 %r48, %r56, 4;
    and.b32 %r56, %r56, 15;
    selp.u32 %r56, %r48, %r56, %p6;
    ld.global.u8 %r57, [%rd10 + 7];
    shr.u32 %r48, %r57, 4;
    and.b32 %r57, %r57, 15;
    selp.u32 %r57, %r48, %r57, %p6;

    and.b32 %r48, %r50, 1;
    shr.u32 %r49, %r50, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f0, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f0, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f0, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f0, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f0, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f0, 0f40800000, 0f41000000;
    and.b32 %r48, %r50, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h0, %f9;
    and.b32 %r48, %r51, 1;
    shr.u32 %r49, %r51, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f1, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f1, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f1, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f1, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f1, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f1, 0f40800000, 0f41000000;
    and.b32 %r48, %r51, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h1, %f9;
    mov.b32 %b0, {%h0, %h1}; st.shared.b32 [%rd6], %b0;
    and.b32 %r48, %r52, 1;
    shr.u32 %r49, %r52, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f2, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f2, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f2, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f2, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f2, 0f40800000, 0f41000000;
    and.b32 %r48, %r52, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h2, %f9;
    and.b32 %r48, %r53, 1;
    shr.u32 %r49, %r53, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f3, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f3, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f3, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f3, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f3, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f3, 0f40800000, 0f41000000;
    and.b32 %r48, %r53, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h3, %f9;
    mov.b32 %b1, {%h2, %h3}; st.shared.b32 [%rd6 + 4], %b1;
    and.b32 %r48, %r54, 1;
    shr.u32 %r49, %r54, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f4, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f4, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f4, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f4, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f4, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f4, 0f40800000, 0f41000000;
    and.b32 %r48, %r54, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h4, %f9;
    and.b32 %r48, %r55, 1;
    shr.u32 %r49, %r55, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f5, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f5, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f5, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f5, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f5, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f5, 0f40800000, 0f41000000;
    and.b32 %r48, %r55, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h5, %f9;
    mov.b32 %b2, {%h4, %h5}; st.shared.b32 [%rd6 + 8], %b2;
    and.b32 %r48, %r56, 1;
    shr.u32 %r49, %r56, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f6, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f6, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f6, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f6, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f6, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f6, 0f40800000, 0f41000000;
    and.b32 %r48, %r56, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h6, %f9;
    and.b32 %r48, %r57, 1;
    shr.u32 %r49, %r57, 1;
    and.b32 %r49, %r49, 3;
    mov.f32 %f7, 0f00000000;
    setp.eq.u32 %p7, %r48, 1;
    @%p7 mov.f32 %f7, 0f3F800000;
    mov.f32 %f9, 0f00000000;
    setp.eq.u32 %p7, %r49, 0;
    @%p7 mul.f32 %f9, %f7, 0f3F800000;
    setp.eq.u32 %p7, %r49, 1;
    @%p7 fma.rn.f32 %f9, %f7, 0f3F800000, 0f40000000;
    setp.eq.u32 %p7, %r49, 2;
    @%p7 fma.rn.f32 %f9, %f7, 0f40000000, 0f40800000;
    setp.eq.u32 %p7, %r49, 3;
    @%p7 fma.rn.f32 %f9, %f7, 0f40800000, 0f41000000;
    and.b32 %r48, %r57, 8;
    setp.ne.u32 %p7, %r48, 0;
    @%p7 neg.f32 %f9, %f9;
    mul.f32 %f9, %f9, %f8;
    cvt.rn.f16.f32 %h7, %f9;
    mov.b32 %b3, {%h6, %h7}; st.shared.b32 [%rd6 + 12], %b3;

    // Load X (two rows per thread) into sX64
    cvt.u64.u32 %rd11, %r25; shl.b64 %rd11, %rd11, 2;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    @%p0 add.u64 %rd12, %rd4, %rd11;
    @%p0 ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd12];
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %b0, {%h0, %h1}; st.shared.b32 [%rd9], %b0;
    cvt.rn.f16.f32 %h2, %f2; cvt.rn.f16.f32 %h3, %f3; mov.b32 %b1, {%h2, %h3}; st.shared.b32 [%rd9 + 4], %b1;

    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    @%p1 add.u64 %rd12, %rd5, %rd11;
    @%p1 ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd12];
    cvt.rn.f16.f32 %h4, %f4; cvt.rn.f16.f32 %h5, %f5; mov.b32 %b2, {%h4, %h5}; st.shared.b32 [%rd9 + 2560], %b2;
    cvt.rn.f16.f32 %h6, %f6; cvt.rn.f16.f32 %h7, %f7; mov.b32 %b3, {%h6, %h7}; st.shared.b32 [%rd9 + 2564], %b3;

    bar.sync 0;

    // 8 Tensor Core MMAs (k=0..15, k=16..31) with 4x A-fragment reuse
    ld.shared.b32 %b0, [%rd7];        ld.shared.b32 %b1, [%rd7 + 640];
    ld.shared.b32 %b2, [%rd7 + 16];   ld.shared.b32 %b3, [%rd7 + 656];
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc0,%fc1,%fc2,%fc3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc0,%fc1,%fc2,%fc3};
    ld.shared.b32 %b4, [%rd8 + 640];  ld.shared.b32 %b5, [%rd8 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc4,%fc5,%fc6,%fc7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc4,%fc5,%fc6,%fc7};
    ld.shared.b32 %b4, [%rd8 + 1280]; ld.shared.b32 %b5, [%rd8 + 1296];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc8,%fc9,%fc10,%fc11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc8,%fc9,%fc10,%fc11};
    ld.shared.b32 %b4, [%rd8 + 1920]; ld.shared.b32 %b5, [%rd8 + 1936];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc12,%fc13,%fc14,%fc15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc12,%fc13,%fc14,%fc15};

    ld.shared.b32 %b0, [%rd7 + 32];   ld.shared.b32 %b1, [%rd7 + 672];
    ld.shared.b32 %b2, [%rd7 + 48];   ld.shared.b32 %b3, [%rd7 + 688];
    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc0,%fc1,%fc2,%fc3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc0,%fc1,%fc2,%fc3};
    ld.shared.b32 %b4, [%rd8 + 672];  ld.shared.b32 %b5, [%rd8 + 688];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc4,%fc5,%fc6,%fc7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc4,%fc5,%fc6,%fc7};
    ld.shared.b32 %b4, [%rd8 + 1312]; ld.shared.b32 %b5, [%rd8 + 1328];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc8,%fc9,%fc10,%fc11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc8,%fc9,%fc10,%fc11};
    ld.shared.b32 %b4, [%rd8 + 1952]; ld.shared.b32 %b5, [%rd8 + 1968];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fc12,%fc13,%fc14,%fc15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fc12,%fc13,%fc14,%fc15};

    bar.sync 0;
    add.u32 %r25, %r25, 32;
    bra L_m864_loop;

L_m864_store:
    shl.b32 %r26, %r19, 4; add.u32 %r26, %r26, %r21; add.u32 %r26, %r26, %r4;
    add.u32 %r27, %r26, 8;
    shl.b32 %r28, %r20, 5; shl.b32 %r29, %r22, 1; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r5;
    add.u32 %r29, %r28, 1;

    setp.lt.u32 %p2, %r26, %r1; setp.lt.u32 %p3, %r27, %r1;

    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc0;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc1;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc2;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc3;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc4;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc5;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc6;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc7;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc8;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc9;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc10;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc11;

    add.u32 %r28, %r28, 8; add.u32 %r29, %r29, 8;
    setp.lt.u32 %p4, %r28, %r2; setp.lt.u32 %p5, %r29, %r2;
    and.pred %p6, %p2, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc12;
    and.pred %p6, %p2, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r26; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc13;
    and.pred %p6, %p3, %p4; @%p6 mul.wide.u32 %rd12, %r28, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc14;
    and.pred %p6, %p3, %p5; @%p6 mul.wide.u32 %rd12, %r29, %r1; @%p6 cvt.u64.u32 %rd13, %r27; @%p6 add.u64 %rd12, %rd12, %rd13; @%p6 shl.b64 %rd12, %rd12, 2; @%p6 add.u64 %rd12, %rd2, %rd12; @%p6 st.global.f32 [%rd12], %fc15;

    ret;

L_mxg64_scanfail:
    ret;
}
"#;
