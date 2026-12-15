//! 64x64x32 Zero-Bank-Conflict Tensor Core FP16-MMA Prefill GEMM for Q8_0 (sm_80+).
//!
//! Block: (256, 1, 1) = 8 warps (4x2 warp grid, 16x32 output tile per warp).
//! Q8_0 block = 34 bytes (f16 scale + 32x i8). 4 threads per row x 64 rows = 256 threads.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub const PTX_MMA_Q8_0_64: &str = r#"
// =========================================================================
// Tensor Core FP16-MMA Prefill GEMM: Q8_0 (BM=64, BN=64, BK=32)
// Grid: (ceil(out/64), ceil(batch/64), 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry gemm_mma_q8_0_64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW64[2560]; // 64 x 40 f16 (stride=80B, zero bank conflicts)
    .shared .align 16 .b16 sX64[2560]; // 64 x 40 f16

    .reg .u64 %rd<16>;
    .reg .u32 %r<34>;
    .reg .s32 %rs<8>;
    .reg .b32 %b<8>;
    .reg .b16 %h<10>;
    .reg .f32 %f<10>;
    .reg .f32 %fc<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6; // m0 = ctaid.x * 64
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6; // n0 = ctaid.y * 64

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
    mul.lo.u32 %r11, %r10, 34;     // row_bytes = nblks * 34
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

    // Dequantize 8 Q8_0 elements for (w_row, k0 + w_k .. +7)
    shr.u32 %r26, %r25, 5;
    mul.wide.u32 %rd10, %r26, 34;
    add.u64 %rd10, %rd3, %rd10;       // blk_ptr
    ld.global.b16 %h8, [%rd10];
    cvt.f32.f16 %f8, %h8;             // scale d
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd10, %rd11;      // qs + w_k
    ld.global.s8 %rs0, [%rd10];     ld.global.s8 %rs1, [%rd10 + 1];
    ld.global.s8 %rs2, [%rd10 + 2]; ld.global.s8 %rs3, [%rd10 + 3];
    ld.global.s8 %rs4, [%rd10 + 4]; ld.global.s8 %rs5, [%rd10 + 5];
    ld.global.s8 %rs6, [%rd10 + 6]; ld.global.s8 %rs7, [%rd10 + 7];

    cvt.rn.f32.s32 %f0, %rs0; mul.f32 %f0, %f0, %f8; cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f32.s32 %f1, %rs1; mul.f32 %f1, %f1, %f8; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %b0, {%h0, %h1}; st.shared.b32 [%rd6], %b0;
    cvt.rn.f32.s32 %f2, %rs2; mul.f32 %f2, %f2, %f8; cvt.rn.f16.f32 %h2, %f2;
    cvt.rn.f32.s32 %f3, %rs3; mul.f32 %f3, %f3, %f8; cvt.rn.f16.f32 %h3, %f3;
    mov.b32 %b1, {%h2, %h3}; st.shared.b32 [%rd6 + 4], %b1;
    cvt.rn.f32.s32 %f4, %rs4; mul.f32 %f4, %f4, %f8; cvt.rn.f16.f32 %h4, %f4;
    cvt.rn.f32.s32 %f5, %rs5; mul.f32 %f5, %f5, %f8; cvt.rn.f16.f32 %h5, %f5;
    mov.b32 %b2, {%h4, %h5}; st.shared.b32 [%rd6 + 8], %b2;
    cvt.rn.f32.s32 %f6, %rs6; mul.f32 %f6, %f6, %f8; cvt.rn.f16.f32 %h6, %f6;
    cvt.rn.f32.s32 %f7, %rs7; mul.f32 %f7, %f7, %f8; cvt.rn.f16.f32 %h7, %f7;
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
}
"#;
