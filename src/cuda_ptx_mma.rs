//! Keel CUDA Tensor Core (`sm_80+`) FP16-MMA Prefill GEMM Kernels.
//!
//! Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (Ampere/Ada/Blackwell
//! hardware Tensor Cores with FP32 accumulation) on `BM=32, BN=32, BK=32` shared
//! memory tiles (4 KB SMEM/CTA for high SM occupancy), dequantizing `Q4_K`, `Q8_0`,
//! and `Q4_0` weights on the fly with 2x register reuse along N.

#![cfg(not(target_os = "macos"))]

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