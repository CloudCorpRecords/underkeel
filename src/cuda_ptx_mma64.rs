//! 64x64x32 Zero-Bank-Conflict Tensor Core FP16-MMA Prefill GEMM Kernels (sm_80+).
//!
//! Block: (256, 1, 1) = 8 warps (4x2 warp grid, 16x32 output tile per warp).
//! SMEM: 64x40 f16 (stride=80B -> zero bank conflicts), packed st.shared.b32 stores,
//! 4x A-fragment register reuse across B0..B3.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub const PTX_MMA_Q4_K_64: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q4_K (BM=64, BN=64, BK=32)
// Grid: (ceil(out/64), ceil(batch/64), 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q4_k_64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW64[2560];
    .shared .align 16 .b16 sX64[2560];

    .reg .u64 %rd<16>;
    .reg .u32 %r<38>;
    .reg .b32 %b<8>;
    .reg .b16 %h<10>;
    .reg .f32 %f<10>;
    .reg .f32 %fc<16>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;

    mov.f32 %fc0, 0f00000000;  mov.f32 %fc1, 0f00000000;  mov.f32 %fc2, 0f00000000;  mov.f32 %fc3, 0f00000000;
    mov.f32 %fc4, 0f00000000;  mov.f32 %fc5, 0f00000000;  mov.f32 %fc6, 0f00000000;  mov.f32 %fc7, 0f00000000;
    mov.f32 %fc8, 0f00000000;  mov.f32 %fc9, 0f00000000;  mov.f32 %fc10, 0f00000000; mov.f32 %fc11, 0f00000000;
    mov.f32 %fc12, 0f00000000; mov.f32 %fc13, 0f00000000; mov.f32 %fc14, 0f00000000; mov.f32 %fc15, 0f00000000;

    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6;
    sub.u32 %r9, %r1, 1;
    min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 8;
    mul.lo.u32 %r11, %r10, 144;
    mul.wide.u32 %rd3, %r8, %r11;
    add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 32; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;

    mul.lo.u32 %r16, %r6, 40; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW64; add.u64 %rd5, %rd6, %rd5;

    mul.lo.u32 %r16, %r12, 40; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX64; add.u64 %rd6, %rd7, %rd6;

    shr.u32 %r17, %r3, 5;
    and.b32 %r18, %r3, 31;
    shr.u32 %r19, %r17, 1;
    and.b32 %r20, %r17, 1;
    shr.u32 %r21, %r18, 2;
    and.b32 %r22, %r18, 3;

    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21;
    mul.lo.u32 %r23, %r23, 40;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW64; add.u64 %rd7, %rd8, %rd7;

    shl.b32 %r23, %r20, 5; add.u32 %r23, %r23, %r21;
    mul.lo.u32 %r23, %r23, 40; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX64; add.u64 %rd8, %rd9, %rd8;

    mov.u32 %r25, 0;
L_m464_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_m464_store;

    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd6], %b6;
    cvt.rn.f16.f32 %h2, %f6; cvt.rn.f16.f32 %h3, %f7; mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd6 + 4], %b7;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd6 + 2560], %b6;
    cvt.rn.f16.f32 %h2, %f6; cvt.rn.f16.f32 %h3, %f7; mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd6 + 2564], %b7;

    shr.u32 %r26, %r25, 8;
    shr.u32 %r27, %r25, 5; and.b32 %r27, %r27, 7;
    mul.wide.u32 %rd9, %r26, 144;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.b16 %h0, [%rd10];
    ld.global.b16 %h1, [%rd10 + 2];
    cvt.f32.f16 %f4, %h0;
    cvt.f32.f16 %f5, %h1;

    setp.lt.u32 %p1, %r27, 4;
    @!%p1 bra L_m464_shi;
    add.u32 %r28, %r27, 4; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r29, [%rd11]; and.b32 %r29, %r29, 63;
    add.u32 %r28, %r27, 8; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r30, [%rd11]; and.b32 %r30, %r30, 63;
    bra L_m464_deq;
L_m464_shi:
    add.u32 %r28, %r27, 8; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r31, [%rd11];
    cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r32, [%rd11];
    add.u32 %r28, %r27, 4; cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11; ld.global.u8 %r33, [%rd11];
    and.b32 %r29, %r31, 15; and.b32 %r32, %r32, 192; shr.u32 %r32, %r32, 2; or.b32 %r29, %r29, %r32;
    shr.u32 %r30, %r31, 4;  and.b32 %r33, %r33, 192; shr.u32 %r33, %r33, 2; or.b32 %r30, %r30, %r33;
L_m464_deq:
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

    and.b32 %r34, %r31, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8;
    shr.u32 %r34, %r31, 8;  and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h1, %f8;
    mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd5], %b6;
    shr.u32 %r34, %r31, 16; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h2, %f8;
    shr.u32 %r34, %r31, 24; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h3, %f8;
    mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd5 + 4], %b7;

    and.b32 %r34, %r32, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h0, %f8;
    shr.u32 %r34, %r32, 8;  and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h1, %f8;
    mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd5 + 8], %b6;
    shr.u32 %r34, %r32, 16; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h2, %f8;
    shr.u32 %r34, %r32, 24; and.b32 %r34, %r34, 15; cvt.rn.f32.u32 %f8, %r34; fma.rn.f32 %f8, %f8, %f6, %f7; cvt.rn.f16.f32 %h3, %f8;
    mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd5 + 12], %b7;

    bar.sync 0;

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
    bra L_m464_loop;

L_m464_store:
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
}
"#;

pub const PTX_MMA_Q6_K_64: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q6_K (BM=64, BN=64, BK=32)
// Grid: (ceil(out/64), ceil(batch/64), 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q6_k_64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW664[2560];
    .shared .align 16 .b16 sX664[2560];

    .reg .u64 %rd<16>;
    .reg .u32 %r<40>;
    .reg .s32 %rs<4>;
    .reg .b32 %b<8>;
    .reg .b16 %h<10>;
    .reg .f32 %f<10>;
    .reg .f32 %fc<16>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;

    mov.f32 %fc0, 0f00000000;  mov.f32 %fc1, 0f00000000;  mov.f32 %fc2, 0f00000000;  mov.f32 %fc3, 0f00000000;
    mov.f32 %fc4, 0f00000000;  mov.f32 %fc5, 0f00000000;  mov.f32 %fc6, 0f00000000;  mov.f32 %fc7, 0f00000000;
    mov.f32 %fc8, 0f00000000;  mov.f32 %fc9, 0f00000000;  mov.f32 %fc10, 0f00000000; mov.f32 %fc11, 0f00000000;
    mov.f32 %fc12, 0f00000000; mov.f32 %fc13, 0f00000000; mov.f32 %fc14, 0f00000000; mov.f32 %fc15, 0f00000000;

    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3; shl.b32 %r7, %r7, 3;
    add.u32 %r8, %r4, %r6;
    sub.u32 %r9, %r1, 1;
    min.u32 %r8, %r8, %r9;
    shr.u32 %r10, %r0, 8;
    mul.lo.u32 %r11, %r10, 210;
    mul.wide.u32 %rd3, %r8, %r11;
    add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r12, %r3, 3;
    and.b32 %r13, %r3, 7; shl.b32 %r13, %r13, 2;
    sub.u32 %r15, %r2, 1;
    add.u32 %r14, %r5, %r12; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd4, %r14, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u32 %r14, %r5, %r12; add.u32 %r14, %r14, 32; min.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd15, %r14, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;

    mul.lo.u32 %r16, %r6, 40; add.u32 %r16, %r16, %r7; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd5, %r16; mov.u64 %rd6, sW664; add.u64 %rd5, %rd6, %rd5;

    mul.lo.u32 %r16, %r12, 40; add.u32 %r16, %r16, %r13; shl.b32 %r16, %r16, 1;
    cvt.u64.u32 %rd6, %r16; mov.u64 %rd7, sX664; add.u64 %rd6, %rd7, %rd6;

    shr.u32 %r17, %r3, 5;
    and.b32 %r18, %r3, 31;
    shr.u32 %r19, %r17, 1;
    and.b32 %r20, %r17, 1;
    shr.u32 %r21, %r18, 2;
    and.b32 %r22, %r18, 3;

    shl.b32 %r23, %r19, 4; add.u32 %r23, %r23, %r21;
    mul.lo.u32 %r23, %r23, 40;
    shl.b32 %r24, %r22, 1; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd7, %r23; mov.u64 %rd8, sW664; add.u64 %rd7, %rd8, %rd7;

    shl.b32 %r23, %r20, 5; add.u32 %r23, %r23, %r21;
    mul.lo.u32 %r23, %r23, 40; add.u32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 1;
    cvt.u64.u32 %rd8, %r23; mov.u64 %rd9, sX664; add.u64 %rd8, %rd9, %rd8;

    mov.u32 %r25, 0;
L_m664_loop:
    setp.ge.u32 %p0, %r25, %r0;
    @%p0 bra L_m664_store;

    add.u32 %r26, %r25, %r13;
    mul.wide.u32 %rd11, %r26, 4;
    add.u64 %rd9, %rd4, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd6], %b6;
    cvt.rn.f16.f32 %h2, %f6; cvt.rn.f16.f32 %h3, %f7; mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd6 + 4], %b7;

    add.u64 %rd9, %rd15, %rd11;
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd6 + 2560], %b6;
    cvt.rn.f16.f32 %h2, %f6; cvt.rn.f16.f32 %h3, %f7; mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd6 + 2564], %b7;

    shr.u32 %r26, %r25, 8;
    shr.u32 %r27, %r25, 5; and.b32 %r27, %r27, 7;
    mul.wide.u32 %rd9, %r26, 210;
    add.u64 %rd10, %rd3, %rd9;

    ld.global.b16 %h0, [%rd10 + 208];
    cvt.f32.f16 %f4, %h0;
    shl.b32 %r28, %r27, 1;
    shr.u32 %r29, %r7, 4;
    add.u32 %r28, %r28, %r29;
    add.u32 %r28, %r28, 192;
    cvt.u64.u32 %rd11, %r28; add.u64 %rd11, %rd10, %rd11;
    ld.global.s8 %rs0, [%rd11];
    cvt.rn.f32.s32 %f5, %rs0;
    mul.f32 %f6, %f4, %f5;

    shr.u32 %r28, %r27, 2;
    and.b32 %r29, %r27, 3;
    shl.b32 %r30, %r28, 6;
    and.b32 %r31, %r29, 1; shl.b32 %r31, %r31, 5;
    add.u32 %r30, %r30, %r31;
    add.u32 %r30, %r30, %r7;
    cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd10, %rd11;
    ld.global.u16 %r32, [%rd11];     ld.global.u16 %r36, [%rd11 + 2]; shl.b32 %r36, %r36, 16; or.b32 %r32, %r32, %r36;
    ld.global.u16 %r33, [%rd11 + 4]; ld.global.u16 %r36, [%rd11 + 6]; shl.b32 %r36, %r36, 16; or.b32 %r33, %r33, %r36;

    shl.b32 %r30, %r28, 5;
    add.u32 %r30, %r30, %r7;
    add.u32 %r30, %r30, 128;
    cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd10, %rd11;
    ld.global.u16 %r34, [%rd11];     ld.global.u16 %r36, [%rd11 + 2]; shl.b32 %r36, %r36, 16; or.b32 %r34, %r34, %r36;
    ld.global.u16 %r35, [%rd11 + 4]; ld.global.u16 %r36, [%rd11 + 6]; shl.b32 %r36, %r36, 16; or.b32 %r35, %r35, %r36;

    shr.u32 %r30, %r29, 1; shl.b32 %r30, %r30, 2;
    shl.b32 %r31, %r29, 1;
    shr.u32 %r32, %r32, %r30;
    shr.u32 %r33, %r33, %r30;
    shr.u32 %r34, %r34, %r31;
    shr.u32 %r35, %r35, %r31;

    and.b32 %r36, %r32, 15; and.b32 %r37, %r34, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8;
    shr.u32 %r38, %r32, 8;  and.b32 %r36, %r38, 15; shr.u32 %r39, %r34, 8;  and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h1, %f8;
    mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd5], %b6;
    shr.u32 %r38, %r32, 16; and.b32 %r36, %r38, 15; shr.u32 %r39, %r34, 16; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h2, %f8;
    shr.u32 %r38, %r32, 24; and.b32 %r36, %r38, 15; shr.u32 %r39, %r34, 24; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h3, %f8;
    mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd5 + 4], %b7;

    and.b32 %r36, %r33, 15; and.b32 %r37, %r35, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h0, %f8;
    shr.u32 %r38, %r33, 8;  and.b32 %r36, %r38, 15; shr.u32 %r39, %r35, 8;  and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h1, %f8;
    mov.b32 %b6, {%h0, %h1}; st.shared.b32 [%rd5 + 8], %b6;
    shr.u32 %r38, %r33, 16; and.b32 %r36, %r38, 15; shr.u32 %r39, %r35, 16; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h2, %f8;
    shr.u32 %r38, %r33, 24; and.b32 %r36, %r38, 15; shr.u32 %r39, %r35, 24; and.b32 %r37, %r39, 3; shl.b32 %r37, %r37, 4; or.b32 %r36, %r36, %r37; sub.s32 %rs1, %r36, 32; cvt.rn.f32.s32 %f8, %rs1; mul.f32 %f8, %f8, %f6; cvt.rn.f16.f32 %h3, %f8;
    mov.b32 %b7, {%h2, %h3}; st.shared.b32 [%rd5 + 12], %b7;

    bar.sync 0;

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
    bra L_m664_loop;

L_m664_store:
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
}
"#;
