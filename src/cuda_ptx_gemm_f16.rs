//! Standalone Pure-PTX FP16 Dequant + 2-Stage `cp.async` Double-Buffered `ldmatrix.x4`
//! Tensor Core GEMMs (`128x128x32` and `64x64x32`, sm_80+). Zero cuBLAS dependencies.
//!
//! Dynamic dispatch chooses:
//! - `gemm_f16_128x128_mma` when `ceil(out/128)*ceil(batch/128) >= 2 * sm_count` (max reuse)
//! - `gemm_f16_64x64_mma` otherwise (20 KB SMEM, high occupancy, saturates all SMs on smaller layers)

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub const PTX_GEMM_F16_KERNELS: &str = r#"
// =========================================================================
// Vectorized F32 -> F16 cast: 4 elements/thread
// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1)
// =========================================================================
.visible .entry cast_f32_to_f16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_n
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    .reg .b16 %h<4>;
    .reg .b32 %b<2>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    shl.b32 %r1, %r1, 2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_c16_end;

    mul.wide.u32 %rd2, %r1, 4; add.u64 %rd2, %rd0, %rd2;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1;
    cvt.rn.f16.f32 %h2, %f2; cvt.rn.f16.f32 %h3, %f3;
    mov.b32 %b0, {%h0, %h1}; mov.b32 %b1, {%h2, %h3};
    mul.wide.u32 %rd3, %r1, 2; add.u64 %rd3, %rd1, %rd3;
    st.global.v2.b32 [%rd3], {%b0, %b1};
L_c16_end:
    ret;
}

// =========================================================================
// Vectorized Dequantize Q4_K -> F16 (1 warp = 32 threads = 4 chunks x 8 threads/chunk)
// Each thread: 1x ld.global.u32 (4 bytes = 8 nibbles), 1 scale pair, 2x st.global.v2.b32 (8B)!
// Grid: (ceil(nsb / 4), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry dequant_q4_k_f16(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_nsb
) {
    .reg .u64 %rd<7>;
    .reg .u32 %r<22>;
    .reg .b16 %h<6>;
    .reg .b32 %b<4>;
    .reg .f32 %f<10>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_nsb];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;           // warp 0..3
    and.b32 %r3, %r1, 31;          // lane 0..31
    mov.u32 %r4, %ctaid.x;
    mad.lo.u32 %r4, %r4, 4, %r2;   // sb_idx
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_dq4k_end;

    shr.u32 %r5, %r3, 3;           // chunk 0..3 (pair index)
    and.b32 %r6, %r3, 7;           // i 0..7 (4-byte group within 32B chunk)

    mul.wide.u32 %rd2, %r4, 144; add.u64 %rd2, %rd0, %rd2;
    ld.global.b16 %h0, [%rd2];     cvt.f32.f16 %f0, %h0; // d
    ld.global.b16 %h1, [%rd2 + 2]; cvt.f32.f16 %f1, %h1; // dmin
    ld.global.u32 %r7, [%rd2 + 4]; // sc0..3
    ld.global.u32 %r8, [%rd2 + 8]; // mn0..3
    ld.global.u32 %r9, [%rd2 + 12]; // hi bits for 4..7

    // Load 4 bytes (8 nibbles) at qs[chunk*32 + i*4]
    shl.b32 %r10, %r5, 5; shl.b32 %r11, %r6, 2; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd3, %r10; add.u64 %rd3, %rd2, %rd3;
    ld.global.u32 %r12, [%rd3 + 16];

    // Decode (sc_lo, mn_lo, sc_hi, mn_hi) for this thread's chunk (0..3)
    setp.eq.u32 %p1, %r5, 0;
    setp.eq.u32 %p2, %r5, 1;
    setp.eq.u32 %p3, %r5, 2;

    @%p1 bra L_dq4k_c0;
    @%p2 bra L_dq4k_c1;
    @%p3 bra L_dq4k_c2;

    // chunk 3: sub-blocks 6 & 7
    shr.u32 %r13, %r9, 16; and.b32 %r13, %r13, 15; shr.u32 %r17, %r7, 22; and.b32 %r17, %r17, 3; shl.b32 %r17, %r17, 4; or.b32 %r13, %r13, %r17;
    shr.u32 %r14, %r9, 20; and.b32 %r14, %r14, 15; shr.u32 %r17, %r8, 22; and.b32 %r17, %r17, 3; shl.b32 %r17, %r17, 4; or.b32 %r14, %r14, %r17;
    shr.u32 %r15, %r9, 24; and.b32 %r15, %r15, 15; shr.u32 %r17, %r7, 30; shl.b32 %r17, %r17, 4; or.b32 %r15, %r15, %r17;
    shr.u32 %r16, %r9, 28;                         shr.u32 %r17, %r8, 30; shl.b32 %r17, %r17, 4; or.b32 %r16, %r16, %r17;
    bra L_dq4k_emit;

L_dq4k_c0:
    and.b32 %r13, %r7, 63;
    and.b32 %r14, %r8, 63;
    shr.u32 %r15, %r7, 8;  and.b32 %r15, %r15, 63;
    shr.u32 %r16, %r8, 8;  and.b32 %r16, %r16, 63;
    bra L_dq4k_emit;

L_dq4k_c1:
    shr.u32 %r13, %r7, 16; and.b32 %r13, %r13, 63;
    shr.u32 %r14, %r8, 16; and.b32 %r14, %r14, 63;
    shr.u32 %r15, %r7, 24; and.b32 %r15, %r15, 63;
    shr.u32 %r16, %r8, 24; and.b32 %r16, %r16, 63;
    bra L_dq4k_emit;

L_dq4k_c2:
    and.b32 %r13, %r9, 15;                         shr.u32 %r17, %r7, 6;  and.b32 %r17, %r17, 3; shl.b32 %r17, %r17, 4; or.b32 %r13, %r13, %r17;
    shr.u32 %r14, %r9, 4;  and.b32 %r14, %r14, 15; shr.u32 %r17, %r8, 6;  and.b32 %r17, %r17, 3; shl.b32 %r17, %r17, 4; or.b32 %r14, %r14, %r17;
    shr.u32 %r15, %r9, 8;  and.b32 %r15, %r15, 15; shr.u32 %r17, %r7, 14; and.b32 %r17, %r17, 3; shl.b32 %r17, %r17, 4; or.b32 %r15, %r15, %r17;
    shr.u32 %r16, %r9, 12; and.b32 %r16, %r16, 15; shr.u32 %r17, %r8, 14; and.b32 %r17, %r17, 3; shl.b32 %r17, %r17, 4; or.b32 %r16, %r16, %r17;

L_dq4k_emit:
    cvt.rn.f32.u32 %f2, %r13; mul.f32 %f2, %f0, %f2; // sc_lo
    cvt.rn.f32.u32 %f3, %r14; mul.f32 %f3, %f1, %f3; neg.f32 %f3, %f3; // -mn_lo
    cvt.rn.f32.u32 %f4, %r15; mul.f32 %f4, %f0, %f4; // sc_hi
    cvt.rn.f32.u32 %f5, %r16; mul.f32 %f5, %f1, %f5; neg.f32 %f5, %f5; // -mn_hi

    // Output base: sb*512 + chunk*128 + i*8
    mul.wide.u32 %rd4, %r4, 512; add.u64 %rd4, %rd1, %rd4;
    shl.b32 %r18, %r5, 7; shl.b32 %r19, %r6, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd5, %r18; add.u64 %rd4, %rd4, %rd5;

    // 4 low nibbles -> st.global.v2.b32 [%rd4]
    and.b32 %r18, %r12, 15;            cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f2, %f3; cvt.rn.f16.f32 %h2, %f6;
    shr.u32 %r18, %r12, 8;  and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f2, %f3; cvt.rn.f16.f32 %h3, %f6;
    shr.u32 %r18, %r12, 16; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f2, %f3; cvt.rn.f16.f32 %h4, %f6;
    shr.u32 %r18, %r12, 24; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f2, %f3; cvt.rn.f16.f32 %h5, %f6;
    mov.b32 %b0, {%h2, %h3}; mov.b32 %b1, {%h4, %h5};
    st.global.v2.b32 [%rd4], {%b0, %b1};

    // 4 high nibbles -> st.global.v2.b32 [%rd4 + 64]
    shr.u32 %r18, %r12, 4;  and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f4, %f5; cvt.rn.f16.f32 %h2, %f6;
    shr.u32 %r18, %r12, 12; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f4, %f5; cvt.rn.f16.f32 %h3, %f6;
    shr.u32 %r18, %r12, 20; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f4, %f5; cvt.rn.f16.f32 %h4, %f6;
    shr.u32 %r18, %r12, 28;                         cvt.rn.f32.u32 %f6, %r18; fma.rn.f32 %f6, %f6, %f4, %f5; cvt.rn.f16.f32 %h5, %f6;
    mov.b32 %b2, {%h2, %h3}; mov.b32 %b3, {%h4, %h5};
    st.global.v2.b32 [%rd4 + 64], {%b2, %b3};

L_dq4k_end:
    ret;
}
// =========================================================================
// Dequantize Q6_K -> F16 (1 warp = 32 threads per 256-elem superblock)
// Vectorized: each lane writes 4 consecutive f16 via st.global.v2.b32 (256B coalesced!)
// Grid: (ceil(nsb / 4), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry dequant_q6_k_f16(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_nsb
) {
    .reg .u64 %rd<9>;
    .reg .u32 %r<22>;
    .reg .s32 %rs<6>;
    .reg .b16 %h<6>;
    .reg .b32 %b<4>;
    .reg .f32 %f<4>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_nsb];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;          // warp 0..3
    and.b32 %r3, %r1, 31;         // lane 0..31
    mov.u32 %r4, %ctaid.x;
    mad.lo.u32 %r4, %r4, 4, %r2;  // sb
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_dq6k_end;

    mul.wide.u32 %rd2, %r4, 210; add.u64 %rd2, %rd0, %rd2;
    mul.wide.u32 %rd3, %r4, 512; add.u64 %rd3, %rd1, %rd3;

    // q = lane >> 3 (quarter 0..3), j = lane & 7 (0..7 -> 4 consecutive elems)
    shr.u32 %r5, %r3, 3;
    and.b32 %r6, %r3, 7;
    shl.b32 %r7, %r3, 3; cvt.u64.u32 %rd4, %r7; add.u64 %rd3, %rd3, %rd4; // out + lane*8 (4 f16)

    // ql byte offset in 64B half = (q & 1)*32 + j*4; qh offset = j*4
    and.b32 %r8, %r5, 1; shl.b32 %r8, %r8, 5;
    shl.b32 %r9, %r6, 2;
    add.u32 %r10, %r8, %r9; cvt.u64.u32 %rd5, %r10; add.u64 %rd5, %rd2, %rd5;
    cvt.u64.u32 %rd6, %r9;  add.u64 %rd6, %rd2, %rd6;

    // scale offset in 8B half = q*2 + (j >> 2)
    shl.b32 %r11, %r5, 1; shr.u32 %r12, %r6, 2; add.u32 %r11, %r11, %r12;
    cvt.u64.u32 %rd7, %r11; add.u64 %rd7, %rd2, %rd7;

    // nibble shift = (q >> 1) * 4 (0 or 4); qh shift = q * 2 (0, 2, 4, 6)
    shr.u32 %r13, %r5, 1; shl.b32 %r13, %r13, 2;
    shl.b32 %r14, %r5, 1;

    ld.global.b16 %h0, [%rd2 + 208]; cvt.f32.f16 %f0, %h0;

    // ---- Half 0 (elems 0..127 -> [%rd3]) ----
    ld.global.s8 %rs0, [%rd7 + 192]; cvt.rn.f32.s32 %f1, %rs0; mul.f32 %f1, %f0, %f1;
    ld.global.u16 %r15, [%rd5];      ld.global.u16 %r16, [%rd5 + 2];
    ld.global.u16 %r17, [%rd6 + 128]; ld.global.u16 %r18, [%rd6 + 130];
    shr.u32 %r15, %r15, %r13; shr.u32 %r16, %r16, %r13;
    shr.u32 %r17, %r17, %r14; shr.u32 %r18, %r18, %r14;

    and.b32 %r19, %r15, 15; and.b32 %r20, %r17, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h1, %f2;
    shr.u32 %r19, %r15, 8; and.b32 %r19, %r19, 15; shr.u32 %r20, %r17, 8; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h2, %f2;
    mov.b32 %b0, {%h1, %h2};

    and.b32 %r19, %r16, 15; and.b32 %r20, %r18, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h3, %f2;
    shr.u32 %r19, %r16, 8; and.b32 %r19, %r19, 15; shr.u32 %r20, %r18, 8; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h4, %f2;
    mov.b32 %b1, {%h3, %h4};
    st.global.v2.b32 [%rd3], {%b0, %b1};

    // ---- Half 1 (elems 128..255 -> [%rd3 + 256]) ----
    ld.global.s8 %rs0, [%rd7 + 200]; cvt.rn.f32.s32 %f1, %rs0; mul.f32 %f1, %f0, %f1;
    ld.global.u16 %r15, [%rd5 + 64];  ld.global.u16 %r16, [%rd5 + 66];
    ld.global.u16 %r17, [%rd6 + 160]; ld.global.u16 %r18, [%rd6 + 162];
    shr.u32 %r15, %r15, %r13; shr.u32 %r16, %r16, %r13;
    shr.u32 %r17, %r17, %r14; shr.u32 %r18, %r18, %r14;

    and.b32 %r19, %r15, 15; and.b32 %r20, %r17, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h1, %f2;
    shr.u32 %r19, %r15, 8; and.b32 %r19, %r19, 15; shr.u32 %r20, %r17, 8; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h2, %f2;
    mov.b32 %b0, {%h1, %h2};

    and.b32 %r19, %r16, 15; and.b32 %r20, %r18, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h3, %f2;
    shr.u32 %r19, %r16, 8; and.b32 %r19, %r19, 15; shr.u32 %r20, %r18, 8; and.b32 %r20, %r20, 3; shl.b32 %r20, %r20, 4; or.b32 %r19, %r19, %r20; sub.s32 %rs1, %r19, 32;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f1; cvt.rn.f16.f32 %h4, %f2;
    mov.b32 %b1, {%h3, %h4};
    st.global.v2.b32 [%rd3 + 256], {%b0, %b1};

L_dq6k_end:
    ret;
}

// =========================================================================
// Vectorized Dequantize Q8_0 -> F16 (8 threads per 32-elem block = 16 blocks per 128-thread CTA!)
// Each thread: 4x s8 -> 4x f16 packed into 1x st.global.v2.b32 (8-byte coalesced store!)
// Grid: (ceil(nblks / 16), 1, 1), Block: (128, 1, 1)
// =========================================================================
.visible .entry dequant_q8_0_f16(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_nblks
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<4>;
    .reg .b16 %h<5>;
    .reg .b32 %b<2>;
    .reg .f32 %f<5>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_nblks];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 3;           // block_in_cta 0..15
    and.b32 %r3, %r1, 7;           // group 0..7 (4 elems/thread)
    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 4; add.u32 %r4, %r4, %r2; // blk_idx
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_dq8_end;

    mul.wide.u32 %rd2, %r4, 34; add.u64 %rd2, %rd0, %rd2;
    ld.global.b16 %h0, [%rd2]; cvt.f32.f16 %f0, %h0;
    shl.b32 %r5, %r3, 2; cvt.u64.u32 %rd3, %r5; add.u64 %rd3, %rd2, %rd3;
    ld.global.s8 %rs0, [%rd3 + 2];
    ld.global.s8 %rs1, [%rd3 + 3];
    ld.global.s8 %rs2, [%rd3 + 4];
    ld.global.s8 %rs3, [%rd3 + 5];
    cvt.rn.f32.s32 %f1, %rs0; mul.f32 %f1, %f1, %f0; cvt.rn.f16.f32 %h1, %f1;
    cvt.rn.f32.s32 %f2, %rs1; mul.f32 %f2, %f2, %f0; cvt.rn.f16.f32 %h2, %f2;
    cvt.rn.f32.s32 %f3, %rs2; mul.f32 %f3, %f3, %f0; cvt.rn.f16.f32 %h3, %f3;
    cvt.rn.f32.s32 %f4, %rs3; mul.f32 %f4, %f4, %f0; cvt.rn.f16.f32 %h4, %f4;
    mov.b32 %b0, {%h1, %h2}; mov.b32 %b1, {%h3, %h4};

    mul.wide.u32 %rd4, %r4, 64; add.u64 %rd4, %rd1, %rd4;
    shl.b32 %r6, %r3, 3; cvt.u64.u32 %rd5, %r6; add.u64 %rd4, %rd4, %rd5;
    st.global.v2.b32 [%rd4], {%b0, %b1};
L_dq8_end:
    ret;
}
// =========================================================================
// Pure-PTX 2-Stage cp.async + XOR-Swizzled Zero-Bank-Conflict ldmatrix.x4
// FP16 Tensor Core GEMM (128x128x32) — 32 KB SMEM (zero bank conflicts, no reg spill!)
// Block: (256, 1, 1) = 8 warps (4x2 -> 32x64 tile/warp = 32 MMAs per BK=32)
// Grid: (ceil(out/128), ceil(batch/128), 1), SMEM: 32,768 bytes
// =========================================================================
.visible .entry gemm_f16_128x128_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW[8192]; // 2 x 128 x 32 f16 (stage stride = 8192 B, XOR-swizzled)
    .shared .align 16 .b16 sX[8192]; // 2 x 128 x 32 f16 (stage stride = 8192 B, XOR-swizzled)

    .reg .u64 %rd<24>;
    .reg .u32 %r<32>;
    .reg .b32 %ba<8>;
    .reg .b32 %bb<8>;
    .reg .b32 %hc<32>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;
    mov.b32 %hc0, 0;
    mov.b32 %hc1, 0;
    mov.b32 %hc2, 0;
    mov.b32 %hc3, 0;
    mov.b32 %hc4, 0;
    mov.b32 %hc5, 0;
    mov.b32 %hc6, 0;
    mov.b32 %hc7, 0;
    mov.b32 %hc8, 0;
    mov.b32 %hc9, 0;
    mov.b32 %hc10, 0;
    mov.b32 %hc11, 0;
    mov.b32 %hc12, 0;
    mov.b32 %hc13, 0;
    mov.b32 %hc14, 0;
    mov.b32 %hc15, 0;
    mov.b32 %hc16, 0;
    mov.b32 %hc17, 0;
    mov.b32 %hc18, 0;
    mov.b32 %hc19, 0;
    mov.b32 %hc20, 0;
    mov.b32 %hc21, 0;
    mov.b32 %hc22, 0;
    mov.b32 %hc23, 0;
    mov.b32 %hc24, 0;
    mov.b32 %hc25, 0;
    mov.b32 %hc26, 0;
    mov.b32 %hc27, 0;
    mov.b32 %hc28, 0;
    mov.b32 %hc29, 0;
    mov.b32 %hc30, 0;
    mov.b32 %hc31, 0;

















    shr.u32 %r6, %r3, 2;          // row 0..63
    and.b32 %r7, %r3, 3;          // chunk 0..3
    shl.b32 %r8, %r7, 4;          // col_bytes = chunk * 16

    sub.u32 %r9, %r1, 1;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r0; shl.b64 %rd3, %rd3, 1; cvt.u64.u32 %rd12, %r8; add.u64 %rd3, %rd3, %rd12; add.u64 %rd3, %rd0, %rd3;
    add.u32 %r10, %r4, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd4, %r10, %r0; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd4, %rd12; add.u64 %rd4, %rd0, %rd4;

    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd6, %r10, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd1, %rd6;

    // Swizzled 64B SMEM dst offsets: row*64 + ((chunk ^ ((row>>1)&3)) * 16); +64 rows = +4096 B
    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r7, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd7, %r11; mov.u64 %rd12, sW; add.u64 %rd7, %rd12, %rd7;
    cvt.u64.u32 %rd8, %r11; mov.u64 %rd12, sX; add.u64 %rd8, %rd12, %rd8;

    shr.u32 %r12, %r3, 5;          // warp 0..7
    and.b32 %r13, %r3, 31;         // lane 0..31
    shr.u32 %r14, %r12, 1;         // wm 0..3
    and.b32 %r15, %r12, 1;         // wn 0..1
    shr.u32 %r16, %r13, 2;         // g 0..7
    and.b32 %r17, %r13, 3;         // t 0..3

    // ldmatrix.x4 A pointers (K-half 0 in %rd9, K-half 1 in %rd11; +16 rows = +1024 B)
    and.b32 %r18, %r13, 15;
    shl.b32 %r19, %r14, 5; add.u32 %r18, %r19, %r18;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 4;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sW; add.u64 %rd9, %rd12, %rd9;

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, sW; add.u64 %rd11, %rd12, %rd11;

    // ldmatrix.x4 2x B pointers (K-half 0 in %rd10, K-half 1 in %rd22; +16/+32/+48 rows = +1024/+2048/+3072 B)
    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 6; add.u32 %r18, %r18, %r19;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sX; add.u64 %rd10, %rd12, %rd10;

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd22, %r22; mov.u64 %rd12, sX; add.u64 %rd22, %rd12, %rd22;

    // Prologue: prefetch K=0 into stage 0
    cp.async.cg.shared.global [%rd7],        [%rd3], 16;
    cp.async.cg.shared.global [%rd7 + 4096], [%rd4], 16;
    cp.async.cg.shared.global [%rd8],        [%rd5], 16;
    cp.async.cg.shared.global [%rd8 + 4096], [%rd6], 16;
    cp.async.commit_group;

    mov.u32 %r23, 0;       // cur_stage
    shr.u32 %r24, %r0, 5;  // n_k_tiles
    mov.u32 %r25, 0;       // tile_idx

L_f16_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_f16_wait_last;
    add.u64 %rd3, %rd3, 64;
    add.u64 %rd4, %rd4, 64;
    add.u64 %rd5, %rd5, 64;
    add.u64 %rd6, %rd6, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 8192;
    add.u64 %rd14, %rd7, %rd13;
    add.u64 %rd15, %rd8, %rd13;
    cp.async.cg.shared.global [%rd14],        [%rd3], 16;
    cp.async.cg.shared.global [%rd14 + 4096], [%rd4], 16;
    cp.async.cg.shared.global [%rd15],        [%rd5], 16;
    cp.async.cg.shared.global [%rd15 + 4096], [%rd6], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_f16_compute;

L_f16_wait_last:
    cp.async.wait_group 0;

L_f16_compute:
    bar.sync 0;

    mul.wide.u32 %rd13, %r23, 8192;
    add.u64 %rd16, %rd9,  %rd13;
    add.u64 %rd17, %rd10, %rd13;

    // === K-half 0 (k = 0..15): 0 bank conflicts + double-buffered %bb<8> ldmatrix pipelining! ===
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd16 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc16,%hc17}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc16,%hc17};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc18,%hc19}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc18,%hc19};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc20,%hc21}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc20,%hc21};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc22,%hc23}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc22,%hc23};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc24,%hc25}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc24,%hc25};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc10,%hc11};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc26,%hc27}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc26,%hc27};

    // Prefetch K-half 1 B0 while finishing K-half 0 last 4 MMAs!
    add.u64 %rd16, %rd11, %rd13;
    add.u64 %rd17, %rd22, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc28,%hc29}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc28,%hc29};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc14,%hc15};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc30,%hc31}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc30,%hc31};

    // === K-half 1 (k = 16..31): 0 bank conflicts + double-buffered %bb<8> ldmatrix pipelining! ===
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd16 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc16,%hc17}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc16,%hc17};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc18,%hc19}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc18,%hc19};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc20,%hc21}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc20,%hc21};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc22,%hc23}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc22,%hc23};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc24,%hc25}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc24,%hc25};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc10,%hc11};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc26,%hc27}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc26,%hc27};

    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc28,%hc29}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc28,%hc29};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc14,%hc15};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc30,%hc31}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc30,%hc31};

    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    @%p0 bra L_f16_loop;
    shl.b32 %r28, %r14, 5; add.u32 %r28, %r28, %r16; add.u32 %r28, %r28, %r4;
    add.u32 %r29, %r28, 8;
    add.u32 %r30, %r28, 16;
    add.u32 %r31, %r28, 24;

    setp.lt.u32 %p0, %r28, %r1;
    setp.lt.u32 %p1, %r29, %r1;
    setp.lt.u32 %p2, %r30, %r1;
    setp.lt.u32 %p3, %r31, %r1;

    shl.b32 %r22, %r15, 6; shl.b32 %r23, %r17, 1; add.u32 %r22, %r22, %r23; add.u32 %r22, %r22, %r5;
    add.u32 %r23, %r22, 1;

    cvt.u64.u32 %rd18, %r28; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    cvt.u64.u32 %rd19, %r29; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd2, %rd19;
    cvt.u64.u32 %rd20, %r30; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;
    cvt.u64.u32 %rd21, %r31; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd2, %rd21;

    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc0; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc1; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc16; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc17; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc2; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc3; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc18; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc19; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc4; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc5; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc20; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc21; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc6; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc7; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc22; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc23; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc8; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc9; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc24; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc25; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc10; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc11; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc26; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc27; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc12; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc13; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc28; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc29; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc14; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc15; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc30; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd20, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd20, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc31; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd21, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd21, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    ret;
}

// =========================================================================
// Pure-PTX 2-Stage cp.async + XOR-Swizzled Zero-Bank-Conflict ldmatrix.x4
// FULL-RATE FP16 Tensor Core GEMM (64x64x32) — 16 KB SMEM (0 bank conflicts!)
// Block: (256, 1, 1) = 8 warps (4x2 -> 16x32 tile/warp = 8 MMAs per BK=32)
// Grid: (ceil(out/64), ceil(batch/64), 1), SMEM: 16,384 bytes (max occupancy!)
// =========================================================================
.visible .entry gemm_f16_64x64_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW6[4096]; // 2 x 64 x 32 f16 (stage stride = 4096 B, XOR-swizzled)
    .shared .align 16 .b16 sX6[4096]; // 2 x 64 x 32 f16 (stage stride = 4096 B, XOR-swizzled)

    .reg .u64 %rd<22>;
    .reg .u32 %r<32>;
    .reg .b32 %ba<4>;
    .reg .b32 %bb<4>;
    .reg .b32 %hc<8>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;
    mov.b32 %hc0, 0; mov.b32 %hc1, 0; mov.b32 %hc2, 0; mov.b32 %hc3, 0;
    mov.b32 %hc4, 0; mov.b32 %hc5, 0; mov.b32 %hc6, 0; mov.b32 %hc7, 0;

    // 256 threads load 64 rows x 32 f16 (1x 16B cp.async per thread for W, 1x for X!)
    shr.u32 %r6, %r3, 2;          // local_r 0..63
    and.b32 %r7, %r3, 3;          // chunk 0..3
    shl.b32 %r8, %r7, 4;          // col_bytes 0, 16, 32, 48

    sub.u32 %r9, %r1, 1;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r0; shl.b64 %rd3, %rd3, 1; cvt.u64.u32 %rd12, %r8; add.u64 %rd3, %rd3, %rd12; add.u64 %rd3, %rd0, %rd3;

    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;

    // Swizzled 64B SMEM dst offsets: row*64 + ((chunk ^ ((row>>1)&3)) * 16)
    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r7, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd7, %r11; mov.u64 %rd12, sW6; add.u64 %rd7, %rd12, %rd7;
    cvt.u64.u32 %rd8, %r11; mov.u64 %rd12, sX6; add.u64 %rd8, %rd12, %rd8;

    shr.u32 %r12, %r3, 5;          // warp 0..7
    and.b32 %r13, %r3, 31;         // lane 0..31
    shr.u32 %r14, %r12, 1;         // wm 0..3 (16 rows/warp)
    and.b32 %r15, %r12, 1;         // wn 0..1 (32 cols/warp)
    shr.u32 %r16, %r13, 2;         // g 0..7
    and.b32 %r17, %r13, 3;         // t 0..3

    // ldmatrix.x4 A pointers (K-half 0 in %rd9, K-half 1 in %rd11)
    and.b32 %r18, %r13, 15;
    shl.b32 %r19, %r14, 4; add.u32 %r18, %r19, %r18;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 4;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sW6; add.u64 %rd9, %rd12, %rd9;

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, sW6; add.u64 %rd11, %rd12, %rd11;

    // ldmatrix.x4 2x B pointers (K-half 0 in %rd10, K-half 1 in %rd20; +16 rows = +1024 B)
    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 5; add.u32 %r18, %r18, %r19;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sX6; add.u64 %rd10, %rd12, %rd10;

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd20, %r22; mov.u64 %rd12, sX6; add.u64 %rd20, %rd12, %rd20;

    cp.async.cg.shared.global [%rd7], [%rd3], 16;
    cp.async.cg.shared.global [%rd8], [%rd5], 16;
    cp.async.commit_group;

    mov.u32 %r23, 0;
    shr.u32 %r24, %r0, 5;
    mov.u32 %r25, 0;

L_f16_64_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_f16_64_wait_last;
    add.u64 %rd3, %rd3, 64;
    add.u64 %rd5, %rd5, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 4096;
    add.u64 %rd14, %rd7, %rd13;
    add.u64 %rd15, %rd8, %rd13;
    cp.async.cg.shared.global [%rd14], [%rd3], 16;
    cp.async.cg.shared.global [%rd15], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_f16_64_compute;

L_f16_64_wait_last:
    cp.async.wait_group 0;

L_f16_64_compute:
    bar.sync 0;

    mul.wide.u32 %rd13, %r23, 4096;

    // K-half 0 (k = 0..15)
    add.u64 %rd16, %rd9,  %rd13;
    add.u64 %rd17, %rd10, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc6,%hc7};

    // K-half 1 (k = 16..31)
    add.u64 %rd16, %rd11, %rd13;
    add.u64 %rd17, %rd20, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc6,%hc7};

    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    @%p0 bra L_f16_64_loop;

    shl.b32 %r28, %r14, 4; add.u32 %r28, %r28, %r16; add.u32 %r28, %r28, %r4;
    add.u32 %r29, %r28, 8;
    shl.b32 %r30, %r15, 5; shl.b32 %r31, %r17, 1; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, %r5;
    add.u32 %r31, %r30, 1;

    setp.lt.u32 %p0, %r28, %r1; setp.lt.u32 %p1, %r29, %r1;
    cvt.u64.u32 %rd18, %r28; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    cvt.u64.u32 %rd19, %r29; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd2, %rd19;

    setp.lt.u32 %p4, %r30, %r2; setp.lt.u32 %p5, %r31, %r2;
    mul.wide.u32 %rd12, %r30, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r31, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc0; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc1; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r30, %r30, 8; add.u32 %r31, %r31, 8;
    setp.lt.u32 %p4, %r30, %r2; setp.lt.u32 %p5, %r31, %r2;
    mul.wide.u32 %rd12, %r30, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r31, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc2; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc3; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r30, %r30, 8; add.u32 %r31, %r31, 8;
    setp.lt.u32 %p4, %r30, %r2; setp.lt.u32 %p5, %r31, %r2;
    mul.wide.u32 %rd12, %r30, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r31, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc4; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc5; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r30, %r30, 8; add.u32 %r31, %r31, 8;
    setp.lt.u32 %p4, %r30, %r2; setp.lt.u32 %p5, %r31, %r2;
    mul.wide.u32 %rd12, %r30, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r31, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc6; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc7; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    ret;
}

// =========================================================================
// Pure-PTX 2-Stage cp.async + XOR-Swizzled Zero-Bank-Conflict ldmatrix.x4
// FP16 Tensor Core GEMM (BM=128, BN=64, BK=32)
// Block: (256, 1, 1) = 8 warps (4x2 -> 32x32 tile/warp = 16 MMAs/BK=32, 32 accum regs -> 3 CTAs/SM!)
// Grid: (ceil(out/128), ceil(batch/64), 1), SMEM: 24,576 bytes (2 stages x (128+64)x32 f16)
// =========================================================================
.visible .entry gemm_f16_128x64_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW128[8192]; // 2 x 128 x 32 f16 (stage stride = 8192 B, row stride = 64 B)
    .shared .align 16 .b16 sX64s[4096]; // 2 x  64 x 32 f16 (stage stride = 4096 B, row stride = 64 B)

    .reg .u64 %rd<20>;
    .reg .u32 %r<32>;
    .reg .b32 %ba<8>;
    .reg .b32 %bb<4>;
    .reg .b32 %hc<16>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; // m0 = ctaid.x * 128
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6; // n0 = ctaid.y * 64
    mov.b32 %hc0, 0;
    mov.b32 %hc1, 0;
    mov.b32 %hc2, 0;
    mov.b32 %hc3, 0;
    mov.b32 %hc4, 0;
    mov.b32 %hc5, 0;
    mov.b32 %hc6, 0;
    mov.b32 %hc7, 0;
    mov.b32 %hc8, 0;
    mov.b32 %hc9, 0;
    mov.b32 %hc10, 0;
    mov.b32 %hc11, 0;
    mov.b32 %hc12, 0;
    mov.b32 %hc13, 0;
    mov.b32 %hc14, 0;
    mov.b32 %hc15, 0;









    // Loader: 256 threads -> row = tid >> 2 (0..63), chunk = tid & 3 (0..3 -> 16B each)
    // XOR swizzle: swz_chunk = chunk ^ ((row >> 1) & 3) -> ZERO bank conflicts on 64B row stride!
    shr.u32 %r6, %r3, 2;          // local_r0 0..63
    and.b32 %r7, %r3, 3;          // chunk 0..3
    shl.b32 %r8, %r7, 4;          // col_bytes = chunk * 16

    sub.u32 %r9, %r1, 1;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r0; shl.b64 %rd3, %rd3, 1; cvt.u64.u32 %rd12, %r8; add.u64 %rd3, %rd3, %rd12; add.u64 %rd3, %rd0, %rd3;
    add.u32 %r10, %r4, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd4, %r10, %r0; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd4, %rd12; add.u64 %rd4, %rd0, %rd4;

    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;

    // Swizzled SMEM dst offset: row*64 + ((chunk ^ ((row >> 1) & 3)) * 16)
    // Note: (row + 64) has identical ((row+64)>>1)&3 == (row>>1)&3, so +64 rows is simply +4096 B!
    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r7, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd6, %r11; mov.u64 %rd12, sW128; add.u64 %rd6, %rd12, %rd6; // sW dst stage 0
    cvt.u64.u32 %rd7, %r11; mov.u64 %rd12, sX64s; add.u64 %rd7, %rd12, %rd7; // sX dst stage 0

    // 8 warps = 4x2 (wm 0..3 -> 32 M-rows/warp, wn 0..1 -> 32 N-cols/warp)
    shr.u32 %r12, %r3, 5;          // warp 0..7
    and.b32 %r13, %r3, 31;         // lane 0..31
    shr.u32 %r14, %r12, 1;         // wm 0..3
    and.b32 %r15, %r12, 1;         // wn 0..1
    shr.u32 %r16, %r13, 2;         // g 0..7
    and.b32 %r17, %r13, 3;         // t 0..3

    // ldmatrix.x4 A pointers (K-half 0: chunk = lane>>4 in {0,1}; K-half 1: chunk = (lane>>4)+2 in {2,3})
    // a_row = wm*32 + (lane & 15) -> note: +16 rows has identical ((row+16)>>1)&3 == (row>>1)&3, so +16 rows = +1024 B!
    and.b32 %r18, %r13, 15;
    shl.b32 %r19, %r14, 5; add.u32 %r18, %r19, %r18;     // a_row
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;        // swz = (a_row >> 1) & 3
    shr.u32 %r21, %r13, 4;                               // chunk0 = lane >> 4 (0 or 1)
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;     // swz_col0_bytes
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd8, %r22; mov.u64 %rd12, sW128; add.u64 %rd8, %rd12, %rd8;   // sW_mma_k0

    add.u32 %r21, %r21, 2;                               // chunk1 = (lane >> 4) + 2 (2 or 3)
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sW128; add.u64 %rd9, %rd12, %rd9;   // sW_mma_k1

    // ldmatrix.x4 2x B pointers: b_row = wn*32 + ((lane>>4)<<3) + (lane&7)
    // +16 rows has identical swizzle -> +1024 B!
    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 5; add.u32 %r18, %r18, %r19;     // b_row
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;        // swz
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;        // chunk0 = (lane>>3)&1 (0 or 1)
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sX64s; add.u64 %rd10, %rd12, %rd10; // sX_mma_k0

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, sX64s; add.u64 %rd11, %rd12, %rd11; // sX_mma_k1

    // Prologue: prefetch K=0 into stage 0
    cp.async.cg.shared.global [%rd6],        [%rd3], 16;
    cp.async.cg.shared.global [%rd6 + 4096], [%rd4], 16;
    cp.async.cg.shared.global [%rd7],        [%rd5], 16;
    cp.async.commit_group;

    mov.u32 %r23, 0;       // cur_stage
    shr.u32 %r24, %r0, 5;  // n_k_tiles
    mov.u32 %r25, 0;       // tile_idx

L_f16_128x64_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_f16_128x64_wait_last;
    add.u64 %rd3, %rd3, 64;
    add.u64 %rd4, %rd4, 64;
    add.u64 %rd5, %rd5, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 8192; add.u64 %rd14, %rd6, %rd13;
    mul.wide.u32 %rd13, %r27, 4096; add.u64 %rd15, %rd7, %rd13;
    cp.async.cg.shared.global [%rd14],        [%rd3], 16;
    cp.async.cg.shared.global [%rd14 + 4096], [%rd4], 16;
    cp.async.cg.shared.global [%rd15],        [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_f16_128x64_compute;

L_f16_128x64_wait_last:
    cp.async.wait_group 0;

L_f16_128x64_compute:
    bar.sync 0;

    mul.wide.u32 %rd12, %r23, 8192;
    mul.wide.u32 %rd13, %r23, 4096;

    // === K-half 0 (k = 0..15): 8 MMAs, ZERO bank conflicts! ===
    add.u64 %rd14, %rd8,  %rd12;
    add.u64 %rd15, %rd10, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd14];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd14 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd15];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc10,%hc11};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd15 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc14,%hc15};

    // === K-half 1 (k = 16..31): 8 more MMAs, ZERO bank conflicts! ===
    add.u64 %rd14, %rd9,  %rd12;
    add.u64 %rd15, %rd11, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd14];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd14 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd15];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc10,%hc11};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd15 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5}, {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc14,%hc15};

    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    @%p0 bra L_f16_128x64_loop;

    // Epilogue: 2 M-subtiles x 4 N-subtiles x 4 = 32 stores
    shl.b32 %r28, %r14, 5; add.u32 %r28, %r28, %r16; add.u32 %r28, %r28, %r4;
    add.u32 %r29, %r28, 8;
    add.u32 %r30, %r28, 16;
    add.u32 %r31, %r28, 24;

    setp.lt.u32 %p0, %r28, %r1; setp.lt.u32 %p1, %r29, %r1;
    setp.lt.u32 %p2, %r30, %r1; setp.lt.u32 %p3, %r31, %r1;

    shl.b32 %r22, %r15, 5; shl.b32 %r23, %r17, 1; add.u32 %r22, %r22, %r23; add.u32 %r22, %r22, %r5;
    add.u32 %r23, %r22, 1;

    cvt.u64.u32 %rd16, %r28; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd2, %rd16;
    cvt.u64.u32 %rd17, %r29; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd2, %rd17;
    cvt.u64.u32 %rd18, %r30; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    cvt.u64.u32 %rd19, %r31; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd2, %rd19;

    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc0; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd16, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd16, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc1; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd17, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd17, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc8; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc9; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc2; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd16, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd16, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc3; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd17, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd17, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc10; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc11; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc4; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd16, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd16, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc5; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd17, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd17, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc12; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc13; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;
    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;
    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2;
    mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;
    mov.b32 {%eh0, %eh1}, %hc6; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p0, %p4; @%p6 add.u64 %rd14, %rd16, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p0, %p5; @%p6 add.u64 %rd14, %rd16, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc7; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p1, %p4; @%p6 add.u64 %rd14, %rd17, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p1, %p5; @%p6 add.u64 %rd14, %rd17, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc14; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p2, %p4; @%p6 add.u64 %rd14, %rd18, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p2, %p5; @%p6 add.u64 %rd14, %rd18, %rd13; @%p6 st.global.f32 [%rd14], %ef1;
    mov.b32 {%eh0, %eh1}, %hc15; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;
    and.pred %p6, %p3, %p4; @%p6 add.u64 %rd14, %rd19, %rd12; @%p6 st.global.f32 [%rd14], %ef0;
    and.pred %p6, %p3, %p5; @%p6 add.u64 %rd14, %rd19, %rd13; @%p6 st.global.f32 [%rd14], %ef1;

    ret;
}

// =========================================================================
"#;
