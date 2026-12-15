//! Tensor-Core FlashAttention-2 Prefill Kernel (sm_80+, hd = 64 or 128).
//!
//! Geometry: Br = 64 Q tokens, Bc = 16 KV tokens, Block = (128, 1, 1) (4 warps, 16 Q rows/warp).
//! Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for BOTH Q*K^T and P*V,
//! with ZERO shared memory for P (exact C->A register layout handoff!).

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub const PTX_ATTN_PREFILL_MMA: &str = r#"
// =========================================================================
// Tensor-Core FlashAttention-2 Prefill (Br=64, Bc=16, hd=64 or 128)
// Grid: (heads, ceil(batch/64), 1), Block: (128, 1, 1) (4 warps)
// =========================================================================
.visible .entry attn_prefill_mma_hd128(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos0,
    .param .u32 p_batch,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .f32 p_scale,
    .param .u32 p_q_stride
) {
    .shared .align 16 .b16 sQ[8704];  // 64 x 136 f16 (17.4 KB, 8-half pad)
    .shared .align 16 .b16 sK[4352];  // 32 x 136 f16 ( 8.7 KB, 8-half pad, Bc=32!)
    .shared .align 16 .b16 sVT[5120]; // 128 x 40 f16 (10.2 KB, 8-half pad, V transposed)

    .reg .u64 %rd<22>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<8>;
    .reg .b32 %b<8>;
    .reg .b16 %h<10>;
    .reg .f32 %f<20>;
    .reg .f32 %fs<16>;
    .reg .f32 %fo<64>;
    .reg .pred %p<24>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos0];
    ld.param.u32 %r4, [p_batch];
    ld.param.u32 %r5, [p_win];
    ld.param.u32 %r6, [p_kv_fmt];
    and.b32 %r35, %r6, 256;
    setp.ne.u32 %p15, %r35, 0;
    and.b32 %r6, %r6, 255;
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r7, [p_q_stride];

    mov.u32 %r8, %ctaid.x;    // head h
    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 6;      // t0 = ctaid.y * 64
    mov.u32 %r10, %tid.x;     // 0..127
    shr.u32 %r11, %r10, 5;    // warp w = 0..3
    and.b32 %r12, %r10, 31;   // lane = 0..31
    shr.u32 %r13, %r12, 2;    // g = lane >> 2 (0..7)
    and.b32 %r14, %r12, 3;    // t = lane & 3 (0..3)

    // kv_head = h * kvh / heads
    mul.lo.u32 %r15, %r8, %r1;
    div.u32 %r15, %r15, %r0;

    setp.eq.u32 %p11, %r2, 128; // is_hd128

    // --- Step A: Cooperative load Q[t0..t0+63, h, 0..hd-1] into sQ[64 x 136 f16] ---
    mov.u32 %r16, %r11; // q_r = w, w+4, ..., w+60
L_fma_ldq:
    setp.ge.u32 %p0, %r16, 64;
    @%p0 bra L_fma_ldq_done;
    add.u32 %r17, %r9, %r16; // tok = t0 + q_r
    mul.lo.u32 %r18, %r16, 136; add.u32 %r18, %r18, %r12; shl.b32 %r18, %r18, 1;
    cvt.u64.u32 %rd4, %r18; mov.u64 %rd5, sQ; add.u64 %rd4, %rd5, %rd4;
    setp.lt.u32 %p0, %r17, %r4;
    @!%p0 bra L_fma_ldq_zero;
    mul.wide.u32 %rd5, %r17, %r7;
    mul.wide.u32 %rd6, %r8, %r2;
    add.u64 %rd5, %rd5, %rd6;
    cvt.u64.u32 %rd6, %r12;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.f32 %f1, [%rd5];            cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd4], %h0;
    ld.global.f32 %f1, [%rd5 + 128];      cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd4 + 64], %h0;
    @%p11 ld.global.f32 %f1, [%rd5 + 256]; @%p11 cvt.rn.f16.f32 %h0, %f1; @%p11 st.shared.b16 [%rd4 + 128], %h0;
    @%p11 ld.global.f32 %f1, [%rd5 + 384]; @%p11 cvt.rn.f16.f32 %h0, %f1; @%p11 st.shared.b16 [%rd4 + 192], %h0;
    bra L_fma_ldq_next;
L_fma_ldq_zero:
    mov.b16 %h0, 0;
    st.shared.b16 [%rd4], %h0;
    st.shared.b16 [%rd4 + 64], %h0;
    @%p11 st.shared.b16 [%rd4 + 128], %h0;
    @%p11 st.shared.b16 [%rd4 + 192], %h0;
L_fma_ldq_next:
    add.u32 %r16, %r16, 4;
    bra L_fma_ldq;
L_fma_ldq_done:
    bar.sync 0;

    // --- Step B: Init O accumulators & online softmax state for row_a (w*16+g) and row_b (w*16+g+8) ---
    mov.f32 %fo0, 0f00000000;
    mov.f32 %fo1, 0f00000000;
    mov.f32 %fo2, 0f00000000;
    mov.f32 %fo3, 0f00000000;
    mov.f32 %fo4, 0f00000000;
    mov.f32 %fo5, 0f00000000;
    mov.f32 %fo6, 0f00000000;
    mov.f32 %fo7, 0f00000000;
    mov.f32 %fo8, 0f00000000;
    mov.f32 %fo9, 0f00000000;
    mov.f32 %fo10, 0f00000000;
    mov.f32 %fo11, 0f00000000;
    mov.f32 %fo12, 0f00000000;
    mov.f32 %fo13, 0f00000000;
    mov.f32 %fo14, 0f00000000;
    mov.f32 %fo15, 0f00000000;
    mov.f32 %fo16, 0f00000000;
    mov.f32 %fo17, 0f00000000;
    mov.f32 %fo18, 0f00000000;
    mov.f32 %fo19, 0f00000000;
    mov.f32 %fo20, 0f00000000;
    mov.f32 %fo21, 0f00000000;
    mov.f32 %fo22, 0f00000000;
    mov.f32 %fo23, 0f00000000;
    mov.f32 %fo24, 0f00000000;
    mov.f32 %fo25, 0f00000000;
    mov.f32 %fo26, 0f00000000;
    mov.f32 %fo27, 0f00000000;
    mov.f32 %fo28, 0f00000000;
    mov.f32 %fo29, 0f00000000;
    mov.f32 %fo30, 0f00000000;
    mov.f32 %fo31, 0f00000000;
    mov.f32 %fo32, 0f00000000;
    mov.f32 %fo33, 0f00000000;
    mov.f32 %fo34, 0f00000000;
    mov.f32 %fo35, 0f00000000;
    mov.f32 %fo36, 0f00000000;
    mov.f32 %fo37, 0f00000000;
    mov.f32 %fo38, 0f00000000;
    mov.f32 %fo39, 0f00000000;
    mov.f32 %fo40, 0f00000000;
    mov.f32 %fo41, 0f00000000;
    mov.f32 %fo42, 0f00000000;
    mov.f32 %fo43, 0f00000000;
    mov.f32 %fo44, 0f00000000;
    mov.f32 %fo45, 0f00000000;
    mov.f32 %fo46, 0f00000000;
    mov.f32 %fo47, 0f00000000;
    mov.f32 %fo48, 0f00000000;
    mov.f32 %fo49, 0f00000000;
    mov.f32 %fo50, 0f00000000;
    mov.f32 %fo51, 0f00000000;
    mov.f32 %fo52, 0f00000000;
    mov.f32 %fo53, 0f00000000;
    mov.f32 %fo54, 0f00000000;
    mov.f32 %fo55, 0f00000000;
    mov.f32 %fo56, 0f00000000;
    mov.f32 %fo57, 0f00000000;
    mov.f32 %fo58, 0f00000000;
    mov.f32 %fo59, 0f00000000;
    mov.f32 %fo60, 0f00000000;
    mov.f32 %fo61, 0f00000000;
    mov.f32 %fo62, 0f00000000;
    mov.f32 %fo63, 0f00000000;
    mov.f32 %f16, 0fCE6E6B28; // m_a = -1e9
    mov.f32 %f17, 0f00000000; // l_a = 0
    mov.f32 %f18, 0fCE6E6B28; // m_b = -1e9
    mov.f32 %f19, 0f00000000; // l_b = 0

    // Per-lane row indices and causal positions
    shl.b32 %r16, %r11, 4; add.u32 %r16, %r16, %r13; add.u32 %r16, %r16, %r9; // tok_a = t0 + w*16 + g
    add.u32 %r17, %r16, 8;                                                     // tok_b = tok_a + 8
    add.u32 %r18, %r3, %r16; // pos_a = pos0 + tok_a
    add.u32 %r19, %r3, %r17; // pos_b = pos0 + tok_b
    // Max causal pos for this entire warp: pos0 + t0 + w*16 + 15
    shl.b32 %r20, %r11, 4; add.u32 %r20, %r20, %r9; add.u32 %r20, %r20, 15; add.u32 %r20, %r20, %r3; // warp_max_pos

    // Sliding window start_p for row_a (%r21) and row_b (%r22)
    mov.u32 %r21, 0; mov.u32 %r22, 0;
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_fma_w_done;
    add.u32 %r23, %r18, 1; setp.gt.u32 %p0, %r23, %r5; @%p0 sub.u32 %r21, %r23, %r5;
    add.u32 %r23, %r19, 1; setp.gt.u32 %p0, %r23, %r5; @%p0 sub.u32 %r22, %r23, %r5;
L_fma_w_done:

    // CTA KV range [kb_start (%r23), kb_end (%r24))
    add.u32 %r24, %r9, 63; sub.u32 %r25, %r4, 1; min.u32 %r24, %r24, %r25;
    add.u32 %r24, %r24, %r3; add.u32 %r24, %r24, 1; // kb_end = pos0 + min(t0+63, batch-1) + 1
    mov.u32 %r23, 0;
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_fma_kbs_done;
    add.u32 %r25, %r3, %r9; add.u32 %r25, %r25, 1;
    setp.gt.u32 %p0, %r25, %r5; @%p0 sub.u32 %r23, %r25, %r5;
L_fma_kbs_done:

    // KV byte stride (%r25) and kv_head byte offset (%rd10)
    mul.lo.u32 %r26, %r1, %r2; // kv_dim
    shr.u32 %r27, %r2, 5;      // nchunks = hd / 32
    setp.eq.u32 %p3, %r6, 0;   // F32
    setp.eq.u32 %p4, %r6, 1;   // F16
    @%p3 bra L_fma_sf32;
    @%p4 bra L_fma_sf16;
    shr.u32 %r25, %r26, 5; mul.lo.u32 %r25, %r25, 36;
    mul.lo.u32 %r28, %r15, %r27; mul.wide.u32 %rd10, %r28, 36;
    bra L_fma_sinit;
L_fma_sf16:
    shl.b32 %r25, %r26, 1;
    mul.lo.u32 %r28, %r15, %r2; mul.wide.u32 %rd10, %r28, 2;
    bra L_fma_sinit;
L_fma_sf32:
    shl.b32 %r25, %r26, 2;
    mul.lo.u32 %r28, %r15, %r2; mul.wide.u32 %rd10, %r28, 4;

L_fma_sinit:
    // Precompute warp MMA base pointers:
    // sQ_mma_base (%rd6) = sQ + ((w*16 + g) * 136 + 2*t) * 2
    shl.b32 %r28, %r11, 4; add.u32 %r28, %r28, %r13; mul.lo.u32 %r28, %r28, 136;
    shl.b32 %r29, %r14, 1; add.u32 %r28, %r28, %r29; shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd6, %r28; mov.u64 %rd4, sQ; add.u64 %rd6, %rd4, %rd6;

    // sK_mma_base (%rd7) = sK + (g * 136 + 2*t) * 2
    mul.lo.u32 %r28, %r13, 136; add.u32 %r28, %r28, %r29; shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd7, %r28; mov.u64 %rd4, sK; add.u64 %rd7, %rd4, %rd7;

    // sVT_mma_base (%rd8) = sVT + (g * 40 + 2*t) * 2
    mul.lo.u32 %r28, %r13, 40; add.u32 %r28, %r28, %r29; shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd8, %r28; mov.u64 %rd4, sVT; add.u64 %rd8, %rd4, %rd8;

    // sVT store base for lane: sVT + lane * 40 * 2 (%rd9)
    mul.lo.u32 %r28, %r12, 80;
    cvt.u64.u32 %rd9, %r28; mov.u64 %rd4, sVT; add.u64 %rd9, %rd4, %rd9;

    // --- Step C: Main KV tile loop: kb = kb_start, kb_start + 32, ... ---
    mov.u32 %r29, %r23; // kb
L_fma_tile:
    setp.ge.u32 %p0, %r29, %r24;
    @%p0 bra L_fma_store;

    // Cooperative load of 32 KV tokens (8 per warp: j = w, w+4, ..., w+28)
    mov.u32 %r30, %r11; // j
L_fma_ldkv:
    setp.ge.u32 %p0, %r30, 32;
    @%p0 bra L_fma_ldkv_done;
    add.u32 %r31, %r29, %r30; // kv_pos = kb + j
    // sK dst: sK + (j*136 + lane)*2 (%rd11)
    mul.lo.u32 %r32, %r30, 136; add.u32 %r32, %r32, %r12; shl.b32 %r32, %r32, 1;
    cvt.u64.u32 %rd11, %r32; mov.u64 %rd4, sK; add.u64 %rd11, %rd4, %rd11;
    // sVT dst: sVT + (lane*40 + j)*2 (%rd12)
    shl.b32 %r32, %r30, 1; cvt.u64.u32 %rd12, %r32; add.u64 %rd12, %rd9, %rd12;

    setp.lt.u32 %p0, %r31, %r24;
    @!%p0 bra L_fma_ldkv_zero;
    mul.wide.u32 %rd13, %r31, %r25; add.u64 %rd13, %rd13, %rd10;
    add.u64 %rd14, %rd1, %rd13; // k_ptr
    add.u64 %rd15, %rd2, %rd13; // v_ptr
    @%p3 bra L_fma_kv_f32;
    @%p4 bra L_fma_kv_f16;
    // Q8_0: non-blocking overlapped ld.global.nc for ALL 8 K+V chunks!
    cvt.u64.u32 %rd16, %r12;
    add.u64 %rd17, %rd14, 4; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd18, %rd15, 4; add.u64 %rd18, %rd18, %rd16;
    ld.global.nc.f32 %f1, [%rd14];            ld.global.nc.s8 %rs0, [%rd17];
    ld.global.nc.f32 %f2, [%rd14 + 36];       ld.global.nc.s8 %rs1, [%rd17 + 36];
    @%p11 ld.global.nc.f32 %f3, [%rd14 + 72];  @%p11 ld.global.nc.s8 %rs2, [%rd17 + 72];
    @%p11 ld.global.nc.f32 %f4, [%rd14 + 108]; @%p11 ld.global.nc.s8 %rs3, [%rd17 + 108];
    ld.global.nc.f32 %f5, [%rd15];            ld.global.nc.s8 %rs4, [%rd18];
    ld.global.nc.f32 %f6, [%rd15 + 36];       ld.global.nc.s8 %rs5, [%rd18 + 36];
    @%p11 ld.global.nc.f32 %f7, [%rd15 + 72];  @%p11 ld.global.nc.s8 %rs6, [%rd18 + 72];
    @%p11 ld.global.nc.f32 %f8, [%rd15 + 108]; @%p11 ld.global.nc.s8 %rs7, [%rd18 + 108];
    cvt.rn.f32.s32 %f9, %rs0; mul.f32 %f1, %f1, %f9; cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd11], %h0;
    cvt.rn.f32.s32 %f9, %rs1; mul.f32 %f2, %f2, %f9; cvt.rn.f16.f32 %h1, %f2; st.shared.b16 [%rd11 + 64], %h1;
    @%p11 cvt.rn.f32.s32 %f9, %rs2; @%p11 mul.f32 %f3, %f3, %f9; @%p11 cvt.rn.f16.f32 %h2, %f3; @%p11 st.shared.b16 [%rd11 + 128], %h2;
    @%p11 cvt.rn.f32.s32 %f9, %rs3; @%p11 mul.f32 %f4, %f4, %f9; @%p11 cvt.rn.f16.f32 %h3, %f4; @%p11 st.shared.b16 [%rd11 + 192], %h3;
    cvt.rn.f32.s32 %f9, %rs4; mul.f32 %f5, %f5, %f9; cvt.rn.f16.f32 %h4, %f5; st.shared.b16 [%rd12], %h4;
    cvt.rn.f32.s32 %f9, %rs5; mul.f32 %f6, %f6, %f9; cvt.rn.f16.f32 %h5, %f6; st.shared.b16 [%rd12 + 2560], %h5;
    @%p11 cvt.rn.f32.s32 %f9, %rs6; @%p11 mul.f32 %f7, %f7, %f9; @%p11 cvt.rn.f16.f32 %h6, %f7; @%p11 st.shared.b16 [%rd12 + 5120], %h6;
    @%p11 cvt.rn.f32.s32 %f9, %rs7; @%p11 mul.f32 %f8, %f8, %f9; @%p11 cvt.rn.f16.f32 %h7, %f8; @%p11 st.shared.b16 [%rd12 + 7680], %h7;
    bra L_fma_ldkv_next;
L_fma_kv_f16:
    mul.wide.u32 %rd16, %r12, 2;
    add.u64 %rd17, %rd14, %rd16;
    add.u64 %rd18, %rd15, %rd16;
    ld.global.nc.b16 %h0, [%rd17];
    ld.global.nc.b16 %h1, [%rd17 + 64];
    @%p11 ld.global.nc.b16 %h2, [%rd17 + 128];
    @%p11 ld.global.nc.b16 %h3, [%rd17 + 192];
    ld.global.nc.b16 %h4, [%rd18];
    ld.global.nc.b16 %h5, [%rd18 + 64];
    @%p11 ld.global.nc.b16 %h6, [%rd18 + 128];
    @%p11 ld.global.nc.b16 %h7, [%rd18 + 192];
    st.shared.b16 [%rd11], %h0;
    st.shared.b16 [%rd11 + 64], %h1;
    @%p11 st.shared.b16 [%rd11 + 128], %h2;
    @%p11 st.shared.b16 [%rd11 + 192], %h3;
    st.shared.b16 [%rd12], %h4;
    st.shared.b16 [%rd12 + 2560], %h5;
    @%p11 st.shared.b16 [%rd12 + 5120], %h6;
    @%p11 st.shared.b16 [%rd12 + 7680], %h7;
    bra L_fma_ldkv_next;
L_fma_kv_f32:
    mul.wide.u32 %rd16, %r12, 4;
    add.u64 %rd17, %rd14, %rd16;
    add.u64 %rd18, %rd15, %rd16;
    ld.global.nc.f32 %f1, [%rd17];
    ld.global.nc.f32 %f2, [%rd17 + 128];
    @%p11 ld.global.nc.f32 %f3, [%rd17 + 256];
    @%p11 ld.global.nc.f32 %f4, [%rd17 + 384];
    ld.global.nc.f32 %f5, [%rd18];
    ld.global.nc.f32 %f6, [%rd18 + 128];
    @%p11 ld.global.nc.f32 %f7, [%rd18 + 256];
    @%p11 ld.global.nc.f32 %f8, [%rd18 + 384];
    cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd11], %h0;
    cvt.rn.f16.f32 %h1, %f2; st.shared.b16 [%rd11 + 64], %h1;
    @%p11 cvt.rn.f16.f32 %h2, %f3; @%p11 st.shared.b16 [%rd11 + 128], %h2;
    @%p11 cvt.rn.f16.f32 %h3, %f4; @%p11 st.shared.b16 [%rd11 + 192], %h3;
    cvt.rn.f16.f32 %h4, %f5; st.shared.b16 [%rd12], %h4;
    cvt.rn.f16.f32 %h5, %f6; st.shared.b16 [%rd12 + 2560], %h5;
    @%p11 cvt.rn.f16.f32 %h6, %f7; @%p11 st.shared.b16 [%rd12 + 5120], %h6;
    @%p11 cvt.rn.f16.f32 %h7, %f8; @%p11 st.shared.b16 [%rd12 + 7680], %h7;
    bra L_fma_ldkv_next;
L_fma_ldkv_zero:
    mov.b16 %h0, 0;
    st.shared.b16 [%rd11], %h0; st.shared.b16 [%rd11 + 64], %h0;
    @%p11 st.shared.b16 [%rd11 + 128], %h0; @%p11 st.shared.b16 [%rd11 + 192], %h0;
    st.shared.b16 [%rd12], %h0; st.shared.b16 [%rd12 + 2560], %h0;
    @%p11 st.shared.b16 [%rd12 + 5120], %h0; @%p11 st.shared.b16 [%rd12 + 7680], %h0;
L_fma_ldkv_next:
    add.u32 %r30, %r30, 4;
    bra L_fma_ldkv;
L_fma_ldkv_done:
    bar.sync 0;

    // Early causal skip for warps whose 16 Q rows are all strictly before kb
    setp.gt.u32 %p0, %r29, %r20;
    @%p0 bra L_fma_tnext;

    // --- Phase 1: S[16x32] = Q[16xhd] * K[32xhd]^T using FULL-RATE FP16 Tensor Cores (reuses Q!) ---
    mov.f32 %fs0, 0f00000000; mov.f32 %fs1, 0f00000000; mov.f32 %fs2, 0f00000000; mov.f32 %fs3, 0f00000000;
    mov.f32 %fs4, 0f00000000; mov.f32 %fs5, 0f00000000; mov.f32 %fs6, 0f00000000; mov.f32 %fs7, 0f00000000;
    mov.f32 %fs8, 0f00000000; mov.f32 %fs9, 0f00000000; mov.f32 %fs10, 0f00000000; mov.f32 %fs11, 0f00000000;
    mov.f32 %fs12, 0f00000000; mov.f32 %fs13, 0f00000000; mov.f32 %fs14, 0f00000000; mov.f32 %fs15, 0f00000000;

    mov.u64 %rd18, %rd6; // sQ_mma
    mov.u64 %rd19, %rd7; // sK_mma
    mov.u32 %r30, 0;
L_fma_qk:
    setp.ge.u32 %p0, %r30, %r2;
    @%p0 bra L_fma_qk_done;
    ld.shared.b32 %b0, [%rd18];         ld.shared.b32 %b1, [%rd18 + 2176];
    ld.shared.b32 %b2, [%rd18 + 16];    ld.shared.b32 %b3, [%rd18 + 2192];
    ld.shared.b32 %b4, [%rd19];         ld.shared.b32 %b5, [%rd19 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs0,%fs1,%fs2,%fs3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %b4, [%rd19 + 2176];  ld.shared.b32 %b5, [%rd19 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs4,%fs5,%fs6,%fs7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs4,%fs5,%fs6,%fs7};
    ld.shared.b32 %b4, [%rd19 + 4352];  ld.shared.b32 %b5, [%rd19 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs8,%fs9,%fs10,%fs11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs8,%fs9,%fs10,%fs11};
    ld.shared.b32 %b4, [%rd19 + 6528];  ld.shared.b32 %b5, [%rd19 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs12,%fs13,%fs14,%fs15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs12,%fs13,%fs14,%fs15};
    add.u64 %rd18, %rd18, 32;
    add.u64 %rd19, %rd19, 32;
    add.u32 %r30, %r30, 16;
    bra L_fma_qk;
L_fma_qk_done:

    // --- Phase 2: Scale + Causal/Window Mask + Online Softmax across ALL 32 cols IN REGISTERS ---
    mul.f32 %fs0, %fs0, %f0; mul.f32 %fs1, %fs1, %f0; mul.f32 %fs2, %fs2, %f0; mul.f32 %fs3, %fs3, %f0;
    mul.f32 %fs4, %fs4, %f0; mul.f32 %fs5, %fs5, %f0; mul.f32 %fs6, %fs6, %f0; mul.f32 %fs7, %fs7, %f0;
    mul.f32 %fs8, %fs8, %f0; mul.f32 %fs9, %fs9, %f0; mul.f32 %fs10, %fs10, %f0; mul.f32 %fs11, %fs11, %f0;
    mul.f32 %fs12, %fs12, %f0; mul.f32 %fs13, %fs13, %f0; mul.f32 %fs14, %fs14, %f0; mul.f32 %fs15, %fs15, %f0;

    // KV column positions for cols 0..15: c0 = kb + 2t, c1 = c0+1, c4 = c0+8, c5 = c0+9
    shl.b32 %r30, %r14, 1; add.u32 %r30, %r29, %r30;
    add.u32 %r31, %r30, 1;
    add.u32 %r32, %r30, 8;
    add.u32 %r33, %r30, 9;

    setp.le.u32 %p0, %r30, %r18; setp.ge.u32 %p12, %r30, %r21; and.pred %p0, %p0, %p12;
    setp.le.u32 %p1, %r31, %r18; setp.ge.u32 %p12, %r31, %r21; and.pred %p1, %p1, %p12;
    setp.le.u32 %p2, %r32, %r18; setp.ge.u32 %p12, %r32, %r21; and.pred %p2, %p2, %p12;
    setp.le.u32 %p13, %r33, %r18; setp.ge.u32 %p12, %r33, %r21; and.pred %p13, %p13, %p12;

    setp.le.u32 %p5, %r30, %r19; setp.ge.u32 %p12, %r30, %r22; and.pred %p5, %p5, %p12;
    setp.le.u32 %p6, %r31, %r19; setp.ge.u32 %p12, %r31, %r22; and.pred %p6, %p6, %p12;
    setp.le.u32 %p7, %r32, %r19; setp.ge.u32 %p12, %r32, %r22; and.pred %p7, %p7, %p12;
    setp.le.u32 %p14, %r33, %r19; setp.ge.u32 %p12, %r33, %r22; and.pred %p14, %p14, %p12;

    // KV column positions for cols 16..31
    add.u32 %r30, %r30, 16; add.u32 %r31, %r31, 16; add.u32 %r32, %r32, 16; add.u32 %r33, %r33, 16;

    setp.le.u32 %p16, %r30, %r18; setp.ge.u32 %p12, %r30, %r21; and.pred %p16, %p16, %p12;
    setp.le.u32 %p17, %r31, %r18; setp.ge.u32 %p12, %r31, %r21; and.pred %p17, %p17, %p12;
    setp.le.u32 %p18, %r32, %r18; setp.ge.u32 %p12, %r32, %r21; and.pred %p18, %p18, %p12;
    setp.le.u32 %p19, %r33, %r18; setp.ge.u32 %p12, %r33, %r21; and.pred %p19, %p19, %p12;

    setp.le.u32 %p20, %r30, %r19; setp.ge.u32 %p12, %r30, %r22; and.pred %p20, %p20, %p12;
    setp.le.u32 %p21, %r31, %r19; setp.ge.u32 %p12, %r31, %r22; and.pred %p21, %p21, %p12;
    setp.le.u32 %p22, %r32, %r19; setp.ge.u32 %p12, %r32, %r22; and.pred %p22, %p22, %p12;
    setp.le.u32 %p23, %r33, %r19; setp.ge.u32 %p12, %r33, %r22; and.pred %p23, %p23, %p12;

    selp.f32 %fs0, %fs0, 0fCE6E6B28, %p0;
    selp.f32 %fs1, %fs1, 0fCE6E6B28, %p1;
    selp.f32 %fs4, %fs4, 0fCE6E6B28, %p2;
    selp.f32 %fs5, %fs5, 0fCE6E6B28, %p13;
    selp.f32 %fs8, %fs8, 0fCE6E6B28, %p16;
    selp.f32 %fs9, %fs9, 0fCE6E6B28, %p17;
    selp.f32 %fs12, %fs12, 0fCE6E6B28, %p18;
    selp.f32 %fs13, %fs13, 0fCE6E6B28, %p19;

    selp.f32 %fs2, %fs2, 0fCE6E6B28, %p5;
    selp.f32 %fs3, %fs3, 0fCE6E6B28, %p6;
    selp.f32 %fs6, %fs6, 0fCE6E6B28, %p7;
    selp.f32 %fs7, %fs7, 0fCE6E6B28, %p14;
    selp.f32 %fs10, %fs10, 0fCE6E6B28, %p20;
    selp.f32 %fs11, %fs11, 0fCE6E6B28, %p21;
    selp.f32 %fs14, %fs14, 0fCE6E6B28, %p22;
    selp.f32 %fs15, %fs15, 0fCE6E6B28, %p23;

    // Row max across 4-thread quad (row_a -> %f1, row_b -> %f2)
    max.f32 %f1, %fs0, %fs1; max.f32 %f3, %fs4, %fs5; max.f32 %f1, %f1, %f3;
    max.f32 %f8, %fs8, %fs9; max.f32 %f9, %fs12, %fs13; max.f32 %f8, %f8, %f9;
    max.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff; max.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff; max.f32 %f1, %f1, %f3;

    max.f32 %f2, %fs2, %fs3; max.f32 %f3, %fs6, %fs7; max.f32 %f2, %f2, %f3;
    max.f32 %f8, %fs10, %fs11; max.f32 %f9, %fs14, %fs15; max.f32 %f8, %f8, %f9;
    max.f32 %f2, %f2, %f8;
    shfl.sync.bfly.b32 %f3, %f2, 2, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 1, 31, 0xffffffff; max.f32 %f2, %f2, %f3;

    // New max & rescale factors alpha_a (%f4), alpha_b (%f5)
    max.f32 %f6, %f16, %f1;
    sub.f32 %f4, %f16, %f6; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;
    mov.f32 %f16, %f6;

    max.f32 %f7, %f18, %f2;
    sub.f32 %f5, %f18, %f7; mul.f32 %f5, %f5, 0f3FB8AA3B; ex2.approx.f32 %f5, %f5;
    mov.f32 %f18, %f7;

    // Exponentiate P = valid ? exp2((S - m_new) * log2e) : 0.0
    sub.f32 %fs0, %fs0, %f16; mul.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, %fs0, 0f00000000, %p0;
    sub.f32 %fs1, %fs1, %f16; mul.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, %fs1, 0f00000000, %p1;
    sub.f32 %fs4, %fs4, %f16; mul.f32 %fs4, %fs4, 0f3FB8AA3B; ex2.approx.f32 %fs4, %fs4; selp.f32 %fs4, %fs4, 0f00000000, %p2;
    sub.f32 %fs5, %fs5, %f16; mul.f32 %fs5, %fs5, 0f3FB8AA3B; ex2.approx.f32 %fs5, %fs5; selp.f32 %fs5, %fs5, 0f00000000, %p13;
    sub.f32 %fs8, %fs8, %f16; mul.f32 %fs8, %fs8, 0f3FB8AA3B; ex2.approx.f32 %fs8, %fs8; selp.f32 %fs8, %fs8, 0f00000000, %p16;
    sub.f32 %fs9, %fs9, %f16; mul.f32 %fs9, %fs9, 0f3FB8AA3B; ex2.approx.f32 %fs9, %fs9; selp.f32 %fs9, %fs9, 0f00000000, %p17;
    sub.f32 %fs12, %fs12, %f16; mul.f32 %fs12, %fs12, 0f3FB8AA3B; ex2.approx.f32 %fs12, %fs12; selp.f32 %fs12, %fs12, 0f00000000, %p18;
    sub.f32 %fs13, %fs13, %f16; mul.f32 %fs13, %fs13, 0f3FB8AA3B; ex2.approx.f32 %fs13, %fs13; selp.f32 %fs13, %fs13, 0f00000000, %p19;

    sub.f32 %fs2, %fs2, %f18; mul.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, %fs2, 0f00000000, %p5;
    sub.f32 %fs3, %fs3, %f18; mul.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, %fs3, 0f00000000, %p6;
    sub.f32 %fs6, %fs6, %f18; mul.f32 %fs6, %fs6, 0f3FB8AA3B; ex2.approx.f32 %fs6, %fs6; selp.f32 %fs6, %fs6, 0f00000000, %p7;
    sub.f32 %fs7, %fs7, %f18; mul.f32 %fs7, %fs7, 0f3FB8AA3B; ex2.approx.f32 %fs7, %fs7; selp.f32 %fs7, %fs7, 0f00000000, %p14;
    sub.f32 %fs10, %fs10, %f18; mul.f32 %fs10, %fs10, 0f3FB8AA3B; ex2.approx.f32 %fs10, %fs10; selp.f32 %fs10, %fs10, 0f00000000, %p20;
    sub.f32 %fs11, %fs11, %f18; mul.f32 %fs11, %fs11, 0f3FB8AA3B; ex2.approx.f32 %fs11, %fs11; selp.f32 %fs11, %fs11, 0f00000000, %p21;
    sub.f32 %fs14, %fs14, %f18; mul.f32 %fs14, %fs14, 0f3FB8AA3B; ex2.approx.f32 %fs14, %fs14; selp.f32 %fs14, %fs14, 0f00000000, %p22;
    sub.f32 %fs15, %fs15, %f18; mul.f32 %fs15, %fs15, 0f3FB8AA3B; ex2.approx.f32 %fs15, %fs15; selp.f32 %fs15, %fs15, 0f00000000, %p23;

    // Update row sums l_a (%f17), l_b (%f19) across 4-thread quad
    add.f32 %f8, %fs0, %fs1; add.f32 %f9, %fs4, %fs5; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs8, %fs9; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs12, %fs13; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    fma.rn.f32 %f17, %f17, %f4, %f8;

    add.f32 %f8, %fs2, %fs3; add.f32 %f9, %fs6, %fs7; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs10, %fs11; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs14, %fs15; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    fma.rn.f32 %f19, %f19, %f5, %f8;

    // Rescale existing O accumulators (ONCE per 32 KV tokens!)
    mul.f32 %fo0, %fo0, %f4; mul.f32 %fo1, %fo1, %f4; mul.f32 %fo2, %fo2, %f5; mul.f32 %fo3, %fo3, %f5;
    mul.f32 %fo4, %fo4, %f4; mul.f32 %fo5, %fo5, %f4; mul.f32 %fo6, %fo6, %f5; mul.f32 %fo7, %fo7, %f5;
    mul.f32 %fo8, %fo8, %f4; mul.f32 %fo9, %fo9, %f4; mul.f32 %fo10, %fo10, %f5; mul.f32 %fo11, %fo11, %f5;
    mul.f32 %fo12, %fo12, %f4; mul.f32 %fo13, %fo13, %f4; mul.f32 %fo14, %fo14, %f5; mul.f32 %fo15, %fo15, %f5;
    mul.f32 %fo16, %fo16, %f4; mul.f32 %fo17, %fo17, %f4; mul.f32 %fo18, %fo18, %f5; mul.f32 %fo19, %fo19, %f5;
    mul.f32 %fo20, %fo20, %f4; mul.f32 %fo21, %fo21, %f4; mul.f32 %fo22, %fo22, %f5; mul.f32 %fo23, %fo23, %f5;
    mul.f32 %fo24, %fo24, %f4; mul.f32 %fo25, %fo25, %f4; mul.f32 %fo26, %fo26, %f5; mul.f32 %fo27, %fo27, %f5;
    mul.f32 %fo28, %fo28, %f4; mul.f32 %fo29, %fo29, %f4; mul.f32 %fo30, %fo30, %f5; mul.f32 %fo31, %fo31, %f5;
    @%p11 mul.f32 %fo32, %fo32, %f4; @%p11 mul.f32 %fo33, %fo33, %f4; @%p11 mul.f32 %fo34, %fo34, %f5; @%p11 mul.f32 %fo35, %fo35, %f5;
    @%p11 mul.f32 %fo36, %fo36, %f4; @%p11 mul.f32 %fo37, %fo37, %f4; @%p11 mul.f32 %fo38, %fo38, %f5; @%p11 mul.f32 %fo39, %fo39, %f5;
    @%p11 mul.f32 %fo40, %fo40, %f4; @%p11 mul.f32 %fo41, %fo41, %f4; @%p11 mul.f32 %fo42, %fo42, %f5; @%p11 mul.f32 %fo43, %fo43, %f5;
    @%p11 mul.f32 %fo44, %fo44, %f4; @%p11 mul.f32 %fo45, %fo45, %f4; @%p11 mul.f32 %fo46, %fo46, %f5; @%p11 mul.f32 %fo47, %fo47, %f5;
    @%p11 mul.f32 %fo48, %fo48, %f4; @%p11 mul.f32 %fo49, %fo49, %f4; @%p11 mul.f32 %fo50, %fo50, %f5; @%p11 mul.f32 %fo51, %fo51, %f5;
    @%p11 mul.f32 %fo52, %fo52, %f4; @%p11 mul.f32 %fo53, %fo53, %f4; @%p11 mul.f32 %fo54, %fo54, %f5; @%p11 mul.f32 %fo55, %fo55, %f5;
    @%p11 mul.f32 %fo56, %fo56, %f4; @%p11 mul.f32 %fo57, %fo57, %f4; @%p11 mul.f32 %fo58, %fo58, %f5; @%p11 mul.f32 %fo59, %fo59, %f5;
    @%p11 mul.f32 %fo60, %fo60, %f4; @%p11 mul.f32 %fo61, %fo61, %f4; @%p11 mul.f32 %fo62, %fo62, %f5; @%p11 mul.f32 %fo63, %fo63, %f5;

    // Pack P0 (cols 0..15) into MMA A-fragment {b0, b1, b2, b3} and P1 (cols 16..31) after
    cvt.rn.f16.f32 %h0, %fs0; cvt.rn.f16.f32 %h1, %fs1; mov.b32 %b0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs2; cvt.rn.f16.f32 %h1, %fs3; mov.b32 %b1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs4; cvt.rn.f16.f32 %h1, %fs5; mov.b32 %b2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs6; cvt.rn.f16.f32 %h1, %fs7; mov.b32 %b3, {%h0, %h1};

    // --- Phase 3a: O[16 x hd] += P0[16 x 16] * V[0..15, hd] (8-row slice stride = 8*40*2 = 640 B) ---
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0,%fo1,%fo2,%fo3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo0,%fo1,%fo2,%fo3};
    ld.shared.b32 %b4, [%rd8 + 640];  ld.shared.b32 %b5, [%rd8 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4,%fo5,%fo6,%fo7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo4,%fo5,%fo6,%fo7};
    ld.shared.b32 %b4, [%rd8 + 1280]; ld.shared.b32 %b5, [%rd8 + 1296];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8,%fo9,%fo10,%fo11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo8,%fo9,%fo10,%fo11};
    ld.shared.b32 %b4, [%rd8 + 1920]; ld.shared.b32 %b5, [%rd8 + 1936];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12,%fo13,%fo14,%fo15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo12,%fo13,%fo14,%fo15};
    ld.shared.b32 %b4, [%rd8 + 2560]; ld.shared.b32 %b5, [%rd8 + 2576];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo16,%fo17,%fo18,%fo19}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo16,%fo17,%fo18,%fo19};
    ld.shared.b32 %b4, [%rd8 + 3200]; ld.shared.b32 %b5, [%rd8 + 3216];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo20,%fo21,%fo22,%fo23}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo20,%fo21,%fo22,%fo23};
    ld.shared.b32 %b4, [%rd8 + 3840]; ld.shared.b32 %b5, [%rd8 + 3856];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo24,%fo25,%fo26,%fo27}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo24,%fo25,%fo26,%fo27};
    ld.shared.b32 %b4, [%rd8 + 4480]; ld.shared.b32 %b5, [%rd8 + 4496];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo28,%fo29,%fo30,%fo31}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo28,%fo29,%fo30,%fo31};

    @!%p11 bra L_fma_pv1;
    ld.shared.b32 %b4, [%rd8 + 5120]; ld.shared.b32 %b5, [%rd8 + 5136];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo32,%fo33,%fo34,%fo35}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo32,%fo33,%fo34,%fo35};
    ld.shared.b32 %b4, [%rd8 + 5760]; ld.shared.b32 %b5, [%rd8 + 5776];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo36,%fo37,%fo38,%fo39}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo36,%fo37,%fo38,%fo39};
    ld.shared.b32 %b4, [%rd8 + 6400]; ld.shared.b32 %b5, [%rd8 + 6416];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo40,%fo41,%fo42,%fo43}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo40,%fo41,%fo42,%fo43};
    ld.shared.b32 %b4, [%rd8 + 7040]; ld.shared.b32 %b5, [%rd8 + 7056];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo44,%fo45,%fo46,%fo47}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo44,%fo45,%fo46,%fo47};
    ld.shared.b32 %b4, [%rd8 + 7680]; ld.shared.b32 %b5, [%rd8 + 7696];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo48,%fo49,%fo50,%fo51}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo48,%fo49,%fo50,%fo51};
    ld.shared.b32 %b4, [%rd8 + 8320]; ld.shared.b32 %b5, [%rd8 + 8336];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo52,%fo53,%fo54,%fo55}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo52,%fo53,%fo54,%fo55};
    ld.shared.b32 %b4, [%rd8 + 8960]; ld.shared.b32 %b5, [%rd8 + 8976];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo56,%fo57,%fo58,%fo59}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo56,%fo57,%fo58,%fo59};
    ld.shared.b32 %b4, [%rd8 + 9600]; ld.shared.b32 %b5, [%rd8 + 9616];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo60,%fo61,%fo62,%fo63}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo60,%fo61,%fo62,%fo63};

L_fma_pv1:
    // --- Phase 3b: O[16 x hd] += P1[16 x 16] * V[16..31, hd] (+32 B / +48 B in sVT) ---
    cvt.rn.f16.f32 %h0, %fs8;  cvt.rn.f16.f32 %h1, %fs9;  mov.b32 %b0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs10; cvt.rn.f16.f32 %h1, %fs11; mov.b32 %b1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs12; cvt.rn.f16.f32 %h1, %fs13; mov.b32 %b2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs14; cvt.rn.f16.f32 %h1, %fs15; mov.b32 %b3, {%h0, %h1};

    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0,%fo1,%fo2,%fo3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo0,%fo1,%fo2,%fo3};
    ld.shared.b32 %b4, [%rd8 + 672];  ld.shared.b32 %b5, [%rd8 + 688];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4,%fo5,%fo6,%fo7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo4,%fo5,%fo6,%fo7};
    ld.shared.b32 %b4, [%rd8 + 1312]; ld.shared.b32 %b5, [%rd8 + 1328];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8,%fo9,%fo10,%fo11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo8,%fo9,%fo10,%fo11};
    ld.shared.b32 %b4, [%rd8 + 1952]; ld.shared.b32 %b5, [%rd8 + 1968];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12,%fo13,%fo14,%fo15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo12,%fo13,%fo14,%fo15};
    ld.shared.b32 %b4, [%rd8 + 2592]; ld.shared.b32 %b5, [%rd8 + 2608];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo16,%fo17,%fo18,%fo19}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo16,%fo17,%fo18,%fo19};
    ld.shared.b32 %b4, [%rd8 + 3232]; ld.shared.b32 %b5, [%rd8 + 3248];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo20,%fo21,%fo22,%fo23}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo20,%fo21,%fo22,%fo23};
    ld.shared.b32 %b4, [%rd8 + 3872]; ld.shared.b32 %b5, [%rd8 + 3888];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo24,%fo25,%fo26,%fo27}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo24,%fo25,%fo26,%fo27};
    ld.shared.b32 %b4, [%rd8 + 4512]; ld.shared.b32 %b5, [%rd8 + 4528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo28,%fo29,%fo30,%fo31}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo28,%fo29,%fo30,%fo31};

    @!%p11 bra L_fma_tnext;
    ld.shared.b32 %b4, [%rd8 + 5152]; ld.shared.b32 %b5, [%rd8 + 5168];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo32,%fo33,%fo34,%fo35}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo32,%fo33,%fo34,%fo35};
    ld.shared.b32 %b4, [%rd8 + 5792]; ld.shared.b32 %b5, [%rd8 + 5808];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo36,%fo37,%fo38,%fo39}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo36,%fo37,%fo38,%fo39};
    ld.shared.b32 %b4, [%rd8 + 6432]; ld.shared.b32 %b5, [%rd8 + 6448];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo40,%fo41,%fo42,%fo43}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo40,%fo41,%fo42,%fo43};
    ld.shared.b32 %b4, [%rd8 + 7072]; ld.shared.b32 %b5, [%rd8 + 7088];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo44,%fo45,%fo46,%fo47}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo44,%fo45,%fo46,%fo47};
    ld.shared.b32 %b4, [%rd8 + 7712]; ld.shared.b32 %b5, [%rd8 + 7728];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo48,%fo49,%fo50,%fo51}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo48,%fo49,%fo50,%fo51};
    ld.shared.b32 %b4, [%rd8 + 8352]; ld.shared.b32 %b5, [%rd8 + 8368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo52,%fo53,%fo54,%fo55}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo52,%fo53,%fo54,%fo55};
    ld.shared.b32 %b4, [%rd8 + 8992]; ld.shared.b32 %b5, [%rd8 + 9008];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo56,%fo57,%fo58,%fo59}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo56,%fo57,%fo58,%fo59};
    ld.shared.b32 %b4, [%rd8 + 9632]; ld.shared.b32 %b5, [%rd8 + 9648];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo60,%fo61,%fo62,%fo63}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo60,%fo61,%fo62,%fo63};

L_fma_tnext:
    bar.sync 0;
    add.u32 %r29, %r29, 32;
    bra L_fma_tile;

L_fma_store:
    // Normalize & store row_a (tok_a) and row_b (tok_b)
    rcp.approx.f32 %f4, %f17; // 1 / l_a
    rcp.approx.f32 %f5, %f19; // 1 / l_b
    mul.lo.u32 %r30, %r0, %r2; // q_dim = heads * hd
    shl.b32 %r31, %r14, 1;     // 2*t
    @%p15 bra L_fma_store_f16;

    setp.lt.u32 %p0, %r16, %r4;
    @!%p0 bra L_fma_store_b;
    mul.wide.u32 %rd4, %r16, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo0, %fo0, %f4; mul.f32 %fo1, %fo1, %f4; st.global.v2.f32 [%rd4], {%fo0, %fo1};
    mul.f32 %fo4, %fo4, %f4; mul.f32 %fo5, %fo5, %f4; st.global.v2.f32 [%rd4 + 32], {%fo4, %fo5};
    mul.f32 %fo8, %fo8, %f4; mul.f32 %fo9, %fo9, %f4; st.global.v2.f32 [%rd4 + 64], {%fo8, %fo9};
    mul.f32 %fo12, %fo12, %f4; mul.f32 %fo13, %fo13, %f4; st.global.v2.f32 [%rd4 + 96], {%fo12, %fo13};
    mul.f32 %fo16, %fo16, %f4; mul.f32 %fo17, %fo17, %f4; st.global.v2.f32 [%rd4 + 128], {%fo16, %fo17};
    mul.f32 %fo20, %fo20, %f4; mul.f32 %fo21, %fo21, %f4; st.global.v2.f32 [%rd4 + 160], {%fo20, %fo21};
    mul.f32 %fo24, %fo24, %f4; mul.f32 %fo25, %fo25, %f4; st.global.v2.f32 [%rd4 + 192], {%fo24, %fo25};
    mul.f32 %fo28, %fo28, %f4; mul.f32 %fo29, %fo29, %f4; st.global.v2.f32 [%rd4 + 224], {%fo28, %fo29};
    @!%p11 bra L_fma_store_b;
    mul.f32 %fo32, %fo32, %f4; mul.f32 %fo33, %fo33, %f4; st.global.v2.f32 [%rd4 + 256], {%fo32, %fo33};
    mul.f32 %fo36, %fo36, %f4; mul.f32 %fo37, %fo37, %f4; st.global.v2.f32 [%rd4 + 288], {%fo36, %fo37};
    mul.f32 %fo40, %fo40, %f4; mul.f32 %fo41, %fo41, %f4; st.global.v2.f32 [%rd4 + 320], {%fo40, %fo41};
    mul.f32 %fo44, %fo44, %f4; mul.f32 %fo45, %fo45, %f4; st.global.v2.f32 [%rd4 + 352], {%fo44, %fo45};
    mul.f32 %fo48, %fo48, %f4; mul.f32 %fo49, %fo49, %f4; st.global.v2.f32 [%rd4 + 384], {%fo48, %fo49};
    mul.f32 %fo52, %fo52, %f4; mul.f32 %fo53, %fo53, %f4; st.global.v2.f32 [%rd4 + 416], {%fo52, %fo53};
    mul.f32 %fo56, %fo56, %f4; mul.f32 %fo57, %fo57, %f4; st.global.v2.f32 [%rd4 + 448], {%fo56, %fo57};
    mul.f32 %fo60, %fo60, %f4; mul.f32 %fo61, %fo61, %f4; st.global.v2.f32 [%rd4 + 480], {%fo60, %fo61};

L_fma_store_b:
    setp.lt.u32 %p0, %r17, %r4;
    @!%p0 bra L_fma_ret;
    mul.wide.u32 %rd4, %r17, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo2, %fo2, %f5; mul.f32 %fo3, %fo3, %f5; st.global.v2.f32 [%rd4], {%fo2, %fo3};
    mul.f32 %fo6, %fo6, %f5; mul.f32 %fo7, %fo7, %f5; st.global.v2.f32 [%rd4 + 32], {%fo6, %fo7};
    mul.f32 %fo10, %fo10, %f5; mul.f32 %fo11, %fo11, %f5; st.global.v2.f32 [%rd4 + 64], {%fo10, %fo11};
    mul.f32 %fo14, %fo14, %f5; mul.f32 %fo15, %fo15, %f5; st.global.v2.f32 [%rd4 + 96], {%fo14, %fo15};
    mul.f32 %fo18, %fo18, %f5; mul.f32 %fo19, %fo19, %f5; st.global.v2.f32 [%rd4 + 128], {%fo18, %fo19};
    mul.f32 %fo22, %fo22, %f5; mul.f32 %fo23, %fo23, %f5; st.global.v2.f32 [%rd4 + 160], {%fo22, %fo23};
    mul.f32 %fo26, %fo26, %f5; mul.f32 %fo27, %fo27, %f5; st.global.v2.f32 [%rd4 + 192], {%fo26, %fo27};
    mul.f32 %fo30, %fo30, %f5; mul.f32 %fo31, %fo31, %f5; st.global.v2.f32 [%rd4 + 224], {%fo30, %fo31};
    @!%p11 bra L_fma_ret;
    mul.f32 %fo34, %fo34, %f5; mul.f32 %fo35, %fo35, %f5; st.global.v2.f32 [%rd4 + 256], {%fo34, %fo35};
    mul.f32 %fo38, %fo38, %f5; mul.f32 %fo39, %fo39, %f5; st.global.v2.f32 [%rd4 + 288], {%fo38, %fo39};
    mul.f32 %fo42, %fo42, %f5; mul.f32 %fo43, %fo43, %f5; st.global.v2.f32 [%rd4 + 320], {%fo42, %fo43};
    mul.f32 %fo46, %fo46, %f5; mul.f32 %fo47, %fo47, %f5; st.global.v2.f32 [%rd4 + 352], {%fo46, %fo47};
    mul.f32 %fo50, %fo50, %f5; mul.f32 %fo51, %fo51, %f5; st.global.v2.f32 [%rd4 + 384], {%fo50, %fo51};
    mul.f32 %fo54, %fo54, %f5; mul.f32 %fo55, %fo55, %f5; st.global.v2.f32 [%rd4 + 416], {%fo54, %fo55};
    mul.f32 %fo58, %fo58, %f5; mul.f32 %fo59, %fo59, %f5; st.global.v2.f32 [%rd4 + 448], {%fo58, %fo59};
    mul.f32 %fo62, %fo62, %f5; mul.f32 %fo63, %fo63, %f5; st.global.v2.f32 [%rd4 + 480], {%fo62, %fo63};

L_fma_ret:
    ret;

L_fma_store_f16:
    setp.lt.u32 %p0, %r16, %r4;
    @!%p0 bra L_fma_store_f16_b;
    mul.wide.u32 %rd4, %r16, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo0, %fo0, %f4; cvt.rn.f16.f32 %h0, %fo0; mul.f32 %fo1, %fo1, %f4; cvt.rn.f16.f32 %h1, %fo1; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4], %b0;
    mul.f32 %fo4, %fo4, %f4; cvt.rn.f16.f32 %h0, %fo4; mul.f32 %fo5, %fo5, %f4; cvt.rn.f16.f32 %h1, %fo5; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 16], %b0;
    mul.f32 %fo8, %fo8, %f4; cvt.rn.f16.f32 %h0, %fo8; mul.f32 %fo9, %fo9, %f4; cvt.rn.f16.f32 %h1, %fo9; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 32], %b0;
    mul.f32 %fo12, %fo12, %f4; cvt.rn.f16.f32 %h0, %fo12; mul.f32 %fo13, %fo13, %f4; cvt.rn.f16.f32 %h1, %fo13; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 48], %b0;
    mul.f32 %fo16, %fo16, %f4; cvt.rn.f16.f32 %h0, %fo16; mul.f32 %fo17, %fo17, %f4; cvt.rn.f16.f32 %h1, %fo17; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 64], %b0;
    mul.f32 %fo20, %fo20, %f4; cvt.rn.f16.f32 %h0, %fo20; mul.f32 %fo21, %fo21, %f4; cvt.rn.f16.f32 %h1, %fo21; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 80], %b0;
    mul.f32 %fo24, %fo24, %f4; cvt.rn.f16.f32 %h0, %fo24; mul.f32 %fo25, %fo25, %f4; cvt.rn.f16.f32 %h1, %fo25; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 96], %b0;
    mul.f32 %fo28, %fo28, %f4; cvt.rn.f16.f32 %h0, %fo28; mul.f32 %fo29, %fo29, %f4; cvt.rn.f16.f32 %h1, %fo29; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 112], %b0;
    @!%p11 bra L_fma_store_f16_b;
    mul.f32 %fo32, %fo32, %f4; cvt.rn.f16.f32 %h0, %fo32; mul.f32 %fo33, %fo33, %f4; cvt.rn.f16.f32 %h1, %fo33; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 128], %b0;
    mul.f32 %fo36, %fo36, %f4; cvt.rn.f16.f32 %h0, %fo36; mul.f32 %fo37, %fo37, %f4; cvt.rn.f16.f32 %h1, %fo37; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 144], %b0;
    mul.f32 %fo40, %fo40, %f4; cvt.rn.f16.f32 %h0, %fo40; mul.f32 %fo41, %fo41, %f4; cvt.rn.f16.f32 %h1, %fo41; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 160], %b0;
    mul.f32 %fo44, %fo44, %f4; cvt.rn.f16.f32 %h0, %fo44; mul.f32 %fo45, %fo45, %f4; cvt.rn.f16.f32 %h1, %fo45; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 176], %b0;
    mul.f32 %fo48, %fo48, %f4; cvt.rn.f16.f32 %h0, %fo48; mul.f32 %fo49, %fo49, %f4; cvt.rn.f16.f32 %h1, %fo49; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 192], %b0;
    mul.f32 %fo52, %fo52, %f4; cvt.rn.f16.f32 %h0, %fo52; mul.f32 %fo53, %fo53, %f4; cvt.rn.f16.f32 %h1, %fo53; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 208], %b0;
    mul.f32 %fo56, %fo56, %f4; cvt.rn.f16.f32 %h0, %fo56; mul.f32 %fo57, %fo57, %f4; cvt.rn.f16.f32 %h1, %fo57; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 224], %b0;
    mul.f32 %fo60, %fo60, %f4; cvt.rn.f16.f32 %h0, %fo60; mul.f32 %fo61, %fo61, %f4; cvt.rn.f16.f32 %h1, %fo61; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 240], %b0;

L_fma_store_f16_b:
    setp.lt.u32 %p0, %r17, %r4;
    @!%p0 bra L_fma_ret;
    mul.wide.u32 %rd4, %r17, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo2, %fo2, %f5; cvt.rn.f16.f32 %h0, %fo2; mul.f32 %fo3, %fo3, %f5; cvt.rn.f16.f32 %h1, %fo3; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4], %b0;
    mul.f32 %fo6, %fo6, %f5; cvt.rn.f16.f32 %h0, %fo6; mul.f32 %fo7, %fo7, %f5; cvt.rn.f16.f32 %h1, %fo7; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 16], %b0;
    mul.f32 %fo10, %fo10, %f5; cvt.rn.f16.f32 %h0, %fo10; mul.f32 %fo11, %fo11, %f5; cvt.rn.f16.f32 %h1, %fo11; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 32], %b0;
    mul.f32 %fo14, %fo14, %f5; cvt.rn.f16.f32 %h0, %fo14; mul.f32 %fo15, %fo15, %f5; cvt.rn.f16.f32 %h1, %fo15; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 48], %b0;
    mul.f32 %fo18, %fo18, %f5; cvt.rn.f16.f32 %h0, %fo18; mul.f32 %fo19, %fo19, %f5; cvt.rn.f16.f32 %h1, %fo19; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 64], %b0;
    mul.f32 %fo22, %fo22, %f5; cvt.rn.f16.f32 %h0, %fo22; mul.f32 %fo23, %fo23, %f5; cvt.rn.f16.f32 %h1, %fo23; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 80], %b0;
    mul.f32 %fo26, %fo26, %f5; cvt.rn.f16.f32 %h0, %fo26; mul.f32 %fo27, %fo27, %f5; cvt.rn.f16.f32 %h1, %fo27; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 96], %b0;
    mul.f32 %fo30, %fo30, %f5; cvt.rn.f16.f32 %h0, %fo30; mul.f32 %fo31, %fo31, %f5; cvt.rn.f16.f32 %h1, %fo31; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 112], %b0;
    @!%p11 bra L_fma_ret;
    mul.f32 %fo34, %fo34, %f5; cvt.rn.f16.f32 %h0, %fo34; mul.f32 %fo35, %fo35, %f5; cvt.rn.f16.f32 %h1, %fo35; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 128], %b0;
    mul.f32 %fo38, %fo38, %f5; cvt.rn.f16.f32 %h0, %fo38; mul.f32 %fo39, %fo39, %f5; cvt.rn.f16.f32 %h1, %fo39; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 144], %b0;
    mul.f32 %fo42, %fo42, %f5; cvt.rn.f16.f32 %h0, %fo42; mul.f32 %fo43, %fo43, %f5; cvt.rn.f16.f32 %h1, %fo43; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 160], %b0;
    mul.f32 %fo46, %fo46, %f5; cvt.rn.f16.f32 %h0, %fo46; mul.f32 %fo47, %fo47, %f5; cvt.rn.f16.f32 %h1, %fo47; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 176], %b0;
    mul.f32 %fo50, %fo50, %f5; cvt.rn.f16.f32 %h0, %fo50; mul.f32 %fo51, %fo51, %f5; cvt.rn.f16.f32 %h1, %fo51; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 192], %b0;
    mul.f32 %fo54, %fo54, %f5; cvt.rn.f16.f32 %h0, %fo54; mul.f32 %fo55, %fo55, %f5; cvt.rn.f16.f32 %h1, %fo55; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 208], %b0;
    mul.f32 %fo58, %fo58, %f5; cvt.rn.f16.f32 %h0, %fo58; mul.f32 %fo59, %fo59, %f5; cvt.rn.f16.f32 %h1, %fo59; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 224], %b0;
    mul.f32 %fo62, %fo62, %f5; cvt.rn.f16.f32 %h0, %fo62; mul.f32 %fo63, %fo63, %f5; cvt.rn.f16.f32 %h1, %fo63; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 240], %b0;
    ret;
}

.visible .entry attn_prefill_mma_hd64(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_heads,
    .param .u32 p_kvh,
    .param .u32 p_hd,
    .param .u32 p_pos0,
    .param .u32 p_batch,
    .param .u32 p_win,
    .param .u32 p_kv_fmt,
    .param .f32 p_scale,
    .param .u32 p_q_stride
) {
    .shared .align 16 .b16 sQ[4608];  // 64 x 136 f16 (17.4 KB, 8-half pad)
    .shared .align 16 .b16 sK[2304];  // 32 x 136 f16 ( 8.7 KB, 8-half pad, Bc=32!)
    .shared .align 16 .b16 sVT[2560]; // 128 x 40 f16 (10.2 KB, 8-half pad, V transposed)

    .reg .u64 %rd<22>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<8>;
    .reg .b32 %b<8>;
    .reg .b16 %h<10>;
    .reg .f32 %f<20>;
    .reg .f32 %fs<16>;
    .reg .f32 %fo<32>;
    .reg .pred %p<24>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_heads];
    ld.param.u32 %r1, [p_kvh];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_pos0];
    ld.param.u32 %r4, [p_batch];
    ld.param.u32 %r5, [p_win];
    ld.param.u32 %r6, [p_kv_fmt];
    and.b32 %r35, %r6, 256;
    setp.ne.u32 %p15, %r35, 0;
    and.b32 %r6, %r6, 255;
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r7, [p_q_stride];

    mov.u32 %r8, %ctaid.x;    // head h
    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 6;      // t0 = ctaid.y * 64
    mov.u32 %r10, %tid.x;     // 0..127
    shr.u32 %r11, %r10, 5;    // warp w = 0..3
    and.b32 %r12, %r10, 31;   // lane = 0..31
    shr.u32 %r13, %r12, 2;    // g = lane >> 2 (0..7)
    and.b32 %r14, %r12, 3;    // t = lane & 3 (0..3)

    // kv_head = h * kvh / heads
    mul.lo.u32 %r15, %r8, %r1;
    div.u32 %r15, %r15, %r0;


    // --- Step A: Cooperative load Q[t0..t0+63, h, 0..hd-1] into sQ[64 x 136 f16] ---
    mov.u32 %r16, %r11; // q_r = w, w+4, ..., w+60
L_f64_ldq:
    setp.ge.u32 %p0, %r16, 64;
    @%p0 bra L_f64_ldq_done;
    add.u32 %r17, %r9, %r16; // tok = t0 + q_r
    mul.lo.u32 %r18, %r16, 72; add.u32 %r18, %r18, %r12; shl.b32 %r18, %r18, 1;
    cvt.u64.u32 %rd4, %r18; mov.u64 %rd5, sQ; add.u64 %rd4, %rd5, %rd4;
    setp.lt.u32 %p0, %r17, %r4;
    @!%p0 bra L_f64_ldq_zero;
    mul.wide.u32 %rd5, %r17, %r7;
    mul.wide.u32 %rd6, %r8, %r2;
    add.u64 %rd5, %rd5, %rd6;
    cvt.u64.u32 %rd6, %r12;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.f32 %f1, [%rd5];            cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd4], %h0;
    ld.global.f32 %f1, [%rd5 + 128];      cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd4 + 64], %h0;
    bra L_f64_ldq_next;
L_f64_ldq_zero:
    mov.b16 %h0, 0;
    st.shared.b16 [%rd4], %h0;
    st.shared.b16 [%rd4 + 64], %h0;
L_f64_ldq_next:
    add.u32 %r16, %r16, 4;
    bra L_f64_ldq;
L_f64_ldq_done:
    bar.sync 0;

    // --- Step B: Init O accumulators & online softmax state for row_a (w*16+g) and row_b (w*16+g+8) ---
    mov.f32 %fo0, 0f00000000;
    mov.f32 %fo1, 0f00000000;
    mov.f32 %fo2, 0f00000000;
    mov.f32 %fo3, 0f00000000;
    mov.f32 %fo4, 0f00000000;
    mov.f32 %fo5, 0f00000000;
    mov.f32 %fo6, 0f00000000;
    mov.f32 %fo7, 0f00000000;
    mov.f32 %fo8, 0f00000000;
    mov.f32 %fo9, 0f00000000;
    mov.f32 %fo10, 0f00000000;
    mov.f32 %fo11, 0f00000000;
    mov.f32 %fo12, 0f00000000;
    mov.f32 %fo13, 0f00000000;
    mov.f32 %fo14, 0f00000000;
    mov.f32 %fo15, 0f00000000;
    mov.f32 %fo16, 0f00000000;
    mov.f32 %fo17, 0f00000000;
    mov.f32 %fo18, 0f00000000;
    mov.f32 %fo19, 0f00000000;
    mov.f32 %fo20, 0f00000000;
    mov.f32 %fo21, 0f00000000;
    mov.f32 %fo22, 0f00000000;
    mov.f32 %fo23, 0f00000000;
    mov.f32 %fo24, 0f00000000;
    mov.f32 %fo25, 0f00000000;
    mov.f32 %fo26, 0f00000000;
    mov.f32 %fo27, 0f00000000;
    mov.f32 %fo28, 0f00000000;
    mov.f32 %fo29, 0f00000000;
    mov.f32 %fo30, 0f00000000;
    mov.f32 %fo31, 0f00000000;
    mov.f32 %f16, 0fCE6E6B28; // m_a = -1e9
    mov.f32 %f17, 0f00000000; // l_a = 0
    mov.f32 %f18, 0fCE6E6B28; // m_b = -1e9
    mov.f32 %f19, 0f00000000; // l_b = 0

    // Per-lane row indices and causal positions
    shl.b32 %r16, %r11, 4; add.u32 %r16, %r16, %r13; add.u32 %r16, %r16, %r9; // tok_a = t0 + w*16 + g
    add.u32 %r17, %r16, 8;                                                     // tok_b = tok_a + 8
    add.u32 %r18, %r3, %r16; // pos_a = pos0 + tok_a
    add.u32 %r19, %r3, %r17; // pos_b = pos0 + tok_b
    // Max causal pos for this entire warp: pos0 + t0 + w*16 + 15
    shl.b32 %r20, %r11, 4; add.u32 %r20, %r20, %r9; add.u32 %r20, %r20, 15; add.u32 %r20, %r20, %r3; // warp_max_pos

    // Sliding window start_p for row_a (%r21) and row_b (%r22)
    mov.u32 %r21, 0; mov.u32 %r22, 0;
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_f64_w_done;
    add.u32 %r23, %r18, 1; setp.gt.u32 %p0, %r23, %r5; @%p0 sub.u32 %r21, %r23, %r5;
    add.u32 %r23, %r19, 1; setp.gt.u32 %p0, %r23, %r5; @%p0 sub.u32 %r22, %r23, %r5;
L_f64_w_done:

    // CTA KV range [kb_start (%r23), kb_end (%r24))
    add.u32 %r24, %r9, 63; sub.u32 %r25, %r4, 1; min.u32 %r24, %r24, %r25;
    add.u32 %r24, %r24, %r3; add.u32 %r24, %r24, 1; // kb_end = pos0 + min(t0+63, batch-1) + 1
    mov.u32 %r23, 0;
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_f64_kbs_done;
    add.u32 %r25, %r3, %r9; add.u32 %r25, %r25, 1;
    setp.gt.u32 %p0, %r25, %r5; @%p0 sub.u32 %r23, %r25, %r5;
L_f64_kbs_done:

    // KV byte stride (%r25) and kv_head byte offset (%rd10)
    mul.lo.u32 %r26, %r1, %r2; // kv_dim
    shr.u32 %r27, %r2, 5;      // nchunks = hd / 32
    setp.eq.u32 %p3, %r6, 0;   // F32
    setp.eq.u32 %p4, %r6, 1;   // F16
    @%p3 bra L_f64_sf32;
    @%p4 bra L_f64_sf16;
    shr.u32 %r25, %r26, 5; mul.lo.u32 %r25, %r25, 36;
    mul.lo.u32 %r28, %r15, %r27; mul.wide.u32 %rd10, %r28, 36;
    bra L_f64_sinit;
L_f64_sf16:
    shl.b32 %r25, %r26, 1;
    mul.lo.u32 %r28, %r15, %r2; mul.wide.u32 %rd10, %r28, 2;
    bra L_f64_sinit;
L_f64_sf32:
    shl.b32 %r25, %r26, 2;
    mul.lo.u32 %r28, %r15, %r2; mul.wide.u32 %rd10, %r28, 4;

L_f64_sinit:
    // Precompute warp MMA base pointers:
    // sQ_mma_base (%rd6) = sQ + ((w*16 + g) * 136 + 2*t) * 2
    shl.b32 %r28, %r11, 4; add.u32 %r28, %r28, %r13; mul.lo.u32 %r28, %r28, 72;
    shl.b32 %r29, %r14, 1; add.u32 %r28, %r28, %r29; shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd6, %r28; mov.u64 %rd4, sQ; add.u64 %rd6, %rd4, %rd6;

    // sK_mma_base (%rd7) = sK + (g * 136 + 2*t) * 2
    mul.lo.u32 %r28, %r13, 72; add.u32 %r28, %r28, %r29; shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd7, %r28; mov.u64 %rd4, sK; add.u64 %rd7, %rd4, %rd7;

    // sVT_mma_base (%rd8) = sVT + (g * 40 + 2*t) * 2
    mul.lo.u32 %r28, %r13, 40; add.u32 %r28, %r28, %r29; shl.b32 %r28, %r28, 1;
    cvt.u64.u32 %rd8, %r28; mov.u64 %rd4, sVT; add.u64 %rd8, %rd4, %rd8;

    // sVT store base for lane: sVT + lane * 40 * 2 (%rd9)
    mul.lo.u32 %r28, %r12, 80;
    cvt.u64.u32 %rd9, %r28; mov.u64 %rd4, sVT; add.u64 %rd9, %rd4, %rd9;

    // --- Step C: Main KV tile loop: kb = kb_start, kb_start + 32, ... ---
    mov.u32 %r29, %r23; // kb
L_f64_tile:
    setp.ge.u32 %p0, %r29, %r24;
    @%p0 bra L_f64_store;

    // Cooperative load of 32 KV tokens (8 per warp: j = w, w+4, ..., w+28)
    mov.u32 %r30, %r11; // j
L_f64_ldkv:
    setp.ge.u32 %p0, %r30, 32;
    @%p0 bra L_f64_ldkv_done;
    add.u32 %r31, %r29, %r30; // kv_pos = kb + j
    // sK dst: sK + (j*136 + lane)*2 (%rd11)
    mul.lo.u32 %r32, %r30, 72; add.u32 %r32, %r32, %r12; shl.b32 %r32, %r32, 1;
    cvt.u64.u32 %rd11, %r32; mov.u64 %rd4, sK; add.u64 %rd11, %rd4, %rd11;
    // sVT dst: sVT + (lane*40 + j)*2 (%rd12)
    shl.b32 %r32, %r30, 1; cvt.u64.u32 %rd12, %r32; add.u64 %rd12, %rd9, %rd12;

    setp.lt.u32 %p0, %r31, %r24;
    @!%p0 bra L_f64_ldkv_zero;
    mul.wide.u32 %rd13, %r31, %r25; add.u64 %rd13, %rd13, %rd10;
    add.u64 %rd14, %rd1, %rd13; // k_ptr
    add.u64 %rd15, %rd2, %rd13; // v_ptr
    @%p3 bra L_f64_kv_f32;
    @%p4 bra L_f64_kv_f16;
    // Q8_0: non-blocking overlapped ld.global.nc for ALL 8 K+V chunks!
    cvt.u64.u32 %rd16, %r12;
    add.u64 %rd17, %rd14, 4; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd18, %rd15, 4; add.u64 %rd18, %rd18, %rd16;
    ld.global.nc.f32 %f1, [%rd14];            ld.global.nc.s8 %rs0, [%rd17];
    ld.global.nc.f32 %f2, [%rd14 + 36];       ld.global.nc.s8 %rs1, [%rd17 + 36];
    ld.global.nc.f32 %f5, [%rd15];            ld.global.nc.s8 %rs4, [%rd18];
    ld.global.nc.f32 %f6, [%rd15 + 36];       ld.global.nc.s8 %rs5, [%rd18 + 36];
    cvt.rn.f32.s32 %f9, %rs0; mul.f32 %f1, %f1, %f9; cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd11], %h0;
    cvt.rn.f32.s32 %f9, %rs1; mul.f32 %f2, %f2, %f9; cvt.rn.f16.f32 %h1, %f2; st.shared.b16 [%rd11 + 64], %h1;
    cvt.rn.f32.s32 %f9, %rs4; mul.f32 %f5, %f5, %f9; cvt.rn.f16.f32 %h4, %f5; st.shared.b16 [%rd12], %h4;
    cvt.rn.f32.s32 %f9, %rs5; mul.f32 %f6, %f6, %f9; cvt.rn.f16.f32 %h5, %f6; st.shared.b16 [%rd12 + 2560], %h5;
    bra L_f64_ldkv_next;
L_f64_kv_f16:
    mul.wide.u32 %rd16, %r12, 2;
    add.u64 %rd17, %rd14, %rd16;
    add.u64 %rd18, %rd15, %rd16;
    ld.global.nc.b16 %h0, [%rd17];
    ld.global.nc.b16 %h1, [%rd17 + 64];
    ld.global.nc.b16 %h4, [%rd18];
    ld.global.nc.b16 %h5, [%rd18 + 64];
    st.shared.b16 [%rd11], %h0;
    st.shared.b16 [%rd11 + 64], %h1;
    st.shared.b16 [%rd12], %h4;
    st.shared.b16 [%rd12 + 2560], %h5;
    bra L_f64_ldkv_next;
L_f64_kv_f32:
    mul.wide.u32 %rd16, %r12, 4;
    add.u64 %rd17, %rd14, %rd16;
    add.u64 %rd18, %rd15, %rd16;
    ld.global.nc.f32 %f1, [%rd17];
    ld.global.nc.f32 %f2, [%rd17 + 128];
    ld.global.nc.f32 %f5, [%rd18];
    ld.global.nc.f32 %f6, [%rd18 + 128];
    cvt.rn.f16.f32 %h0, %f1; st.shared.b16 [%rd11], %h0;
    cvt.rn.f16.f32 %h1, %f2; st.shared.b16 [%rd11 + 64], %h1;
    cvt.rn.f16.f32 %h4, %f5; st.shared.b16 [%rd12], %h4;
    cvt.rn.f16.f32 %h5, %f6; st.shared.b16 [%rd12 + 2560], %h5;
    bra L_f64_ldkv_next;
L_f64_ldkv_zero:
    mov.b16 %h0, 0;
    st.shared.b16 [%rd11], %h0; st.shared.b16 [%rd11 + 64], %h0;
    st.shared.b16 [%rd12], %h0; st.shared.b16 [%rd12 + 2560], %h0;
L_f64_ldkv_next:
    add.u32 %r30, %r30, 4;
    bra L_f64_ldkv;
L_f64_ldkv_done:
    bar.sync 0;

    // Early causal skip for warps whose 16 Q rows are all strictly before kb
    setp.gt.u32 %p0, %r29, %r20;
    @%p0 bra L_f64_tnext;

    // --- Phase 1: S[16x32] = Q[16xhd] * K[32xhd]^T using FULL-RATE FP16 Tensor Cores (reuses Q!) ---
    mov.f32 %fs0, 0f00000000; mov.f32 %fs1, 0f00000000; mov.f32 %fs2, 0f00000000; mov.f32 %fs3, 0f00000000;
    mov.f32 %fs4, 0f00000000; mov.f32 %fs5, 0f00000000; mov.f32 %fs6, 0f00000000; mov.f32 %fs7, 0f00000000;
    mov.f32 %fs8, 0f00000000; mov.f32 %fs9, 0f00000000; mov.f32 %fs10, 0f00000000; mov.f32 %fs11, 0f00000000;
    mov.f32 %fs12, 0f00000000; mov.f32 %fs13, 0f00000000; mov.f32 %fs14, 0f00000000; mov.f32 %fs15, 0f00000000;

    mov.u64 %rd18, %rd6; // sQ_mma
    mov.u64 %rd19, %rd7; // sK_mma
    mov.u32 %r30, 0;
L_f64_qk:
    setp.ge.u32 %p0, %r30, %r2;
    @%p0 bra L_f64_qk_done;
    ld.shared.b32 %b0, [%rd18];         ld.shared.b32 %b1, [%rd18 + 1152];
    ld.shared.b32 %b2, [%rd18 + 16];    ld.shared.b32 %b3, [%rd18 + 1168];
    ld.shared.b32 %b4, [%rd19];         ld.shared.b32 %b5, [%rd19 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs0,%fs1,%fs2,%fs3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %b4, [%rd19 + 1152];  ld.shared.b32 %b5, [%rd19 + 1168];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs4,%fs5,%fs6,%fs7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs4,%fs5,%fs6,%fs7};
    ld.shared.b32 %b4, [%rd19 + 2304];  ld.shared.b32 %b5, [%rd19 + 2320];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs8,%fs9,%fs10,%fs11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs8,%fs9,%fs10,%fs11};
    ld.shared.b32 %b4, [%rd19 + 3456];  ld.shared.b32 %b5, [%rd19 + 3472];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs12,%fs13,%fs14,%fs15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fs12,%fs13,%fs14,%fs15};
    add.u64 %rd18, %rd18, 32;
    add.u64 %rd19, %rd19, 32;
    add.u32 %r30, %r30, 16;
    bra L_f64_qk;
L_f64_qk_done:

    // --- Phase 2: Scale + Causal/Window Mask + Online Softmax across ALL 32 cols IN REGISTERS ---
    mul.f32 %fs0, %fs0, %f0; mul.f32 %fs1, %fs1, %f0; mul.f32 %fs2, %fs2, %f0; mul.f32 %fs3, %fs3, %f0;
    mul.f32 %fs4, %fs4, %f0; mul.f32 %fs5, %fs5, %f0; mul.f32 %fs6, %fs6, %f0; mul.f32 %fs7, %fs7, %f0;
    mul.f32 %fs8, %fs8, %f0; mul.f32 %fs9, %fs9, %f0; mul.f32 %fs10, %fs10, %f0; mul.f32 %fs11, %fs11, %f0;
    mul.f32 %fs12, %fs12, %f0; mul.f32 %fs13, %fs13, %f0; mul.f32 %fs14, %fs14, %f0; mul.f32 %fs15, %fs15, %f0;

    // KV column positions for cols 0..15: c0 = kb + 2t, c1 = c0+1, c4 = c0+8, c5 = c0+9
    shl.b32 %r30, %r14, 1; add.u32 %r30, %r29, %r30;
    add.u32 %r31, %r30, 1;
    add.u32 %r32, %r30, 8;
    add.u32 %r33, %r30, 9;

    setp.le.u32 %p0, %r30, %r18; setp.ge.u32 %p12, %r30, %r21; and.pred %p0, %p0, %p12;
    setp.le.u32 %p1, %r31, %r18; setp.ge.u32 %p12, %r31, %r21; and.pred %p1, %p1, %p12;
    setp.le.u32 %p2, %r32, %r18; setp.ge.u32 %p12, %r32, %r21; and.pred %p2, %p2, %p12;
    setp.le.u32 %p13, %r33, %r18; setp.ge.u32 %p12, %r33, %r21; and.pred %p13, %p13, %p12;

    setp.le.u32 %p5, %r30, %r19; setp.ge.u32 %p12, %r30, %r22; and.pred %p5, %p5, %p12;
    setp.le.u32 %p6, %r31, %r19; setp.ge.u32 %p12, %r31, %r22; and.pred %p6, %p6, %p12;
    setp.le.u32 %p7, %r32, %r19; setp.ge.u32 %p12, %r32, %r22; and.pred %p7, %p7, %p12;
    setp.le.u32 %p14, %r33, %r19; setp.ge.u32 %p12, %r33, %r22; and.pred %p14, %p14, %p12;

    // KV column positions for cols 16..31
    add.u32 %r30, %r30, 16; add.u32 %r31, %r31, 16; add.u32 %r32, %r32, 16; add.u32 %r33, %r33, 16;

    setp.le.u32 %p16, %r30, %r18; setp.ge.u32 %p12, %r30, %r21; and.pred %p16, %p16, %p12;
    setp.le.u32 %p17, %r31, %r18; setp.ge.u32 %p12, %r31, %r21; and.pred %p17, %p17, %p12;
    setp.le.u32 %p18, %r32, %r18; setp.ge.u32 %p12, %r32, %r21; and.pred %p18, %p18, %p12;
    setp.le.u32 %p19, %r33, %r18; setp.ge.u32 %p12, %r33, %r21; and.pred %p19, %p19, %p12;

    setp.le.u32 %p20, %r30, %r19; setp.ge.u32 %p12, %r30, %r22; and.pred %p20, %p20, %p12;
    setp.le.u32 %p21, %r31, %r19; setp.ge.u32 %p12, %r31, %r22; and.pred %p21, %p21, %p12;
    setp.le.u32 %p22, %r32, %r19; setp.ge.u32 %p12, %r32, %r22; and.pred %p22, %p22, %p12;
    setp.le.u32 %p23, %r33, %r19; setp.ge.u32 %p12, %r33, %r22; and.pred %p23, %p23, %p12;

    selp.f32 %fs0, %fs0, 0fCE6E6B28, %p0;
    selp.f32 %fs1, %fs1, 0fCE6E6B28, %p1;
    selp.f32 %fs4, %fs4, 0fCE6E6B28, %p2;
    selp.f32 %fs5, %fs5, 0fCE6E6B28, %p13;
    selp.f32 %fs8, %fs8, 0fCE6E6B28, %p16;
    selp.f32 %fs9, %fs9, 0fCE6E6B28, %p17;
    selp.f32 %fs12, %fs12, 0fCE6E6B28, %p18;
    selp.f32 %fs13, %fs13, 0fCE6E6B28, %p19;

    selp.f32 %fs2, %fs2, 0fCE6E6B28, %p5;
    selp.f32 %fs3, %fs3, 0fCE6E6B28, %p6;
    selp.f32 %fs6, %fs6, 0fCE6E6B28, %p7;
    selp.f32 %fs7, %fs7, 0fCE6E6B28, %p14;
    selp.f32 %fs10, %fs10, 0fCE6E6B28, %p20;
    selp.f32 %fs11, %fs11, 0fCE6E6B28, %p21;
    selp.f32 %fs14, %fs14, 0fCE6E6B28, %p22;
    selp.f32 %fs15, %fs15, 0fCE6E6B28, %p23;

    // Row max across 4-thread quad (row_a -> %f1, row_b -> %f2)
    max.f32 %f1, %fs0, %fs1; max.f32 %f3, %fs4, %fs5; max.f32 %f1, %f1, %f3;
    max.f32 %f8, %fs8, %fs9; max.f32 %f9, %fs12, %fs13; max.f32 %f8, %f8, %f9;
    max.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff; max.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff; max.f32 %f1, %f1, %f3;

    max.f32 %f2, %fs2, %fs3; max.f32 %f3, %fs6, %fs7; max.f32 %f2, %f2, %f3;
    max.f32 %f8, %fs10, %fs11; max.f32 %f9, %fs14, %fs15; max.f32 %f8, %f8, %f9;
    max.f32 %f2, %f2, %f8;
    shfl.sync.bfly.b32 %f3, %f2, 2, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 1, 31, 0xffffffff; max.f32 %f2, %f2, %f3;

    // New max & rescale factors alpha_a (%f4), alpha_b (%f5)
    max.f32 %f6, %f16, %f1;
    sub.f32 %f4, %f16, %f6; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;
    mov.f32 %f16, %f6;

    max.f32 %f7, %f18, %f2;
    sub.f32 %f5, %f18, %f7; mul.f32 %f5, %f5, 0f3FB8AA3B; ex2.approx.f32 %f5, %f5;
    mov.f32 %f18, %f7;

    // Exponentiate P = valid ? exp2((S - m_new) * log2e) : 0.0
    sub.f32 %fs0, %fs0, %f16; mul.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, %fs0, 0f00000000, %p0;
    sub.f32 %fs1, %fs1, %f16; mul.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, %fs1, 0f00000000, %p1;
    sub.f32 %fs4, %fs4, %f16; mul.f32 %fs4, %fs4, 0f3FB8AA3B; ex2.approx.f32 %fs4, %fs4; selp.f32 %fs4, %fs4, 0f00000000, %p2;
    sub.f32 %fs5, %fs5, %f16; mul.f32 %fs5, %fs5, 0f3FB8AA3B; ex2.approx.f32 %fs5, %fs5; selp.f32 %fs5, %fs5, 0f00000000, %p13;
    sub.f32 %fs8, %fs8, %f16; mul.f32 %fs8, %fs8, 0f3FB8AA3B; ex2.approx.f32 %fs8, %fs8; selp.f32 %fs8, %fs8, 0f00000000, %p16;
    sub.f32 %fs9, %fs9, %f16; mul.f32 %fs9, %fs9, 0f3FB8AA3B; ex2.approx.f32 %fs9, %fs9; selp.f32 %fs9, %fs9, 0f00000000, %p17;
    sub.f32 %fs12, %fs12, %f16; mul.f32 %fs12, %fs12, 0f3FB8AA3B; ex2.approx.f32 %fs12, %fs12; selp.f32 %fs12, %fs12, 0f00000000, %p18;
    sub.f32 %fs13, %fs13, %f16; mul.f32 %fs13, %fs13, 0f3FB8AA3B; ex2.approx.f32 %fs13, %fs13; selp.f32 %fs13, %fs13, 0f00000000, %p19;

    sub.f32 %fs2, %fs2, %f18; mul.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, %fs2, 0f00000000, %p5;
    sub.f32 %fs3, %fs3, %f18; mul.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, %fs3, 0f00000000, %p6;
    sub.f32 %fs6, %fs6, %f18; mul.f32 %fs6, %fs6, 0f3FB8AA3B; ex2.approx.f32 %fs6, %fs6; selp.f32 %fs6, %fs6, 0f00000000, %p7;
    sub.f32 %fs7, %fs7, %f18; mul.f32 %fs7, %fs7, 0f3FB8AA3B; ex2.approx.f32 %fs7, %fs7; selp.f32 %fs7, %fs7, 0f00000000, %p14;
    sub.f32 %fs10, %fs10, %f18; mul.f32 %fs10, %fs10, 0f3FB8AA3B; ex2.approx.f32 %fs10, %fs10; selp.f32 %fs10, %fs10, 0f00000000, %p20;
    sub.f32 %fs11, %fs11, %f18; mul.f32 %fs11, %fs11, 0f3FB8AA3B; ex2.approx.f32 %fs11, %fs11; selp.f32 %fs11, %fs11, 0f00000000, %p21;
    sub.f32 %fs14, %fs14, %f18; mul.f32 %fs14, %fs14, 0f3FB8AA3B; ex2.approx.f32 %fs14, %fs14; selp.f32 %fs14, %fs14, 0f00000000, %p22;
    sub.f32 %fs15, %fs15, %f18; mul.f32 %fs15, %fs15, 0f3FB8AA3B; ex2.approx.f32 %fs15, %fs15; selp.f32 %fs15, %fs15, 0f00000000, %p23;

    // Update row sums l_a (%f17), l_b (%f19) across 4-thread quad
    add.f32 %f8, %fs0, %fs1; add.f32 %f9, %fs4, %fs5; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs8, %fs9; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs12, %fs13; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    fma.rn.f32 %f17, %f17, %f4, %f8;

    add.f32 %f8, %fs2, %fs3; add.f32 %f9, %fs6, %fs7; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs10, %fs11; add.f32 %f8, %f8, %f9;
    add.f32 %f9, %fs14, %fs15; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    fma.rn.f32 %f19, %f19, %f5, %f8;

    // Rescale existing O accumulators (ONCE per 32 KV tokens!)
    mul.f32 %fo0, %fo0, %f4; mul.f32 %fo1, %fo1, %f4; mul.f32 %fo2, %fo2, %f5; mul.f32 %fo3, %fo3, %f5;
    mul.f32 %fo4, %fo4, %f4; mul.f32 %fo5, %fo5, %f4; mul.f32 %fo6, %fo6, %f5; mul.f32 %fo7, %fo7, %f5;
    mul.f32 %fo8, %fo8, %f4; mul.f32 %fo9, %fo9, %f4; mul.f32 %fo10, %fo10, %f5; mul.f32 %fo11, %fo11, %f5;
    mul.f32 %fo12, %fo12, %f4; mul.f32 %fo13, %fo13, %f4; mul.f32 %fo14, %fo14, %f5; mul.f32 %fo15, %fo15, %f5;
    mul.f32 %fo16, %fo16, %f4; mul.f32 %fo17, %fo17, %f4; mul.f32 %fo18, %fo18, %f5; mul.f32 %fo19, %fo19, %f5;
    mul.f32 %fo20, %fo20, %f4; mul.f32 %fo21, %fo21, %f4; mul.f32 %fo22, %fo22, %f5; mul.f32 %fo23, %fo23, %f5;
    mul.f32 %fo24, %fo24, %f4; mul.f32 %fo25, %fo25, %f4; mul.f32 %fo26, %fo26, %f5; mul.f32 %fo27, %fo27, %f5;
    mul.f32 %fo28, %fo28, %f4; mul.f32 %fo29, %fo29, %f4; mul.f32 %fo30, %fo30, %f5; mul.f32 %fo31, %fo31, %f5;

    // Pack P0 (cols 0..15) into MMA A-fragment {b0, b1, b2, b3} and P1 (cols 16..31) after
    cvt.rn.f16.f32 %h0, %fs0; cvt.rn.f16.f32 %h1, %fs1; mov.b32 %b0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs2; cvt.rn.f16.f32 %h1, %fs3; mov.b32 %b1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs4; cvt.rn.f16.f32 %h1, %fs5; mov.b32 %b2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs6; cvt.rn.f16.f32 %h1, %fs7; mov.b32 %b3, {%h0, %h1};

    // --- Phase 3a: O[16 x hd] += P0[16 x 16] * V[0..15, hd] (8-row slice stride = 8*40*2 = 640 B) ---
    ld.shared.b32 %b4, [%rd8];        ld.shared.b32 %b5, [%rd8 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0,%fo1,%fo2,%fo3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo0,%fo1,%fo2,%fo3};
    ld.shared.b32 %b4, [%rd8 + 640];  ld.shared.b32 %b5, [%rd8 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4,%fo5,%fo6,%fo7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo4,%fo5,%fo6,%fo7};
    ld.shared.b32 %b4, [%rd8 + 1280]; ld.shared.b32 %b5, [%rd8 + 1296];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8,%fo9,%fo10,%fo11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo8,%fo9,%fo10,%fo11};
    ld.shared.b32 %b4, [%rd8 + 1920]; ld.shared.b32 %b5, [%rd8 + 1936];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12,%fo13,%fo14,%fo15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo12,%fo13,%fo14,%fo15};
    ld.shared.b32 %b4, [%rd8 + 2560]; ld.shared.b32 %b5, [%rd8 + 2576];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo16,%fo17,%fo18,%fo19}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo16,%fo17,%fo18,%fo19};
    ld.shared.b32 %b4, [%rd8 + 3200]; ld.shared.b32 %b5, [%rd8 + 3216];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo20,%fo21,%fo22,%fo23}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo20,%fo21,%fo22,%fo23};
    ld.shared.b32 %b4, [%rd8 + 3840]; ld.shared.b32 %b5, [%rd8 + 3856];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo24,%fo25,%fo26,%fo27}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo24,%fo25,%fo26,%fo27};
    ld.shared.b32 %b4, [%rd8 + 4480]; ld.shared.b32 %b5, [%rd8 + 4496];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo28,%fo29,%fo30,%fo31}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo28,%fo29,%fo30,%fo31};

    ld.shared.b32 %b4, [%rd8 + 5120]; ld.shared.b32 %b5, [%rd8 + 5136];
    ld.shared.b32 %b4, [%rd8 + 5760]; ld.shared.b32 %b5, [%rd8 + 5776];
    ld.shared.b32 %b4, [%rd8 + 6400]; ld.shared.b32 %b5, [%rd8 + 6416];
    ld.shared.b32 %b4, [%rd8 + 7040]; ld.shared.b32 %b5, [%rd8 + 7056];
    ld.shared.b32 %b4, [%rd8 + 7680]; ld.shared.b32 %b5, [%rd8 + 7696];
    ld.shared.b32 %b4, [%rd8 + 8320]; ld.shared.b32 %b5, [%rd8 + 8336];
    ld.shared.b32 %b4, [%rd8 + 8960]; ld.shared.b32 %b5, [%rd8 + 8976];
    ld.shared.b32 %b4, [%rd8 + 9600]; ld.shared.b32 %b5, [%rd8 + 9616];

L_f64_pv1:
    // --- Phase 3b: O[16 x hd] += P1[16 x 16] * V[16..31, hd] (+32 B / +48 B in sVT) ---
    cvt.rn.f16.f32 %h0, %fs8;  cvt.rn.f16.f32 %h1, %fs9;  mov.b32 %b0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs10; cvt.rn.f16.f32 %h1, %fs11; mov.b32 %b1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs12; cvt.rn.f16.f32 %h1, %fs13; mov.b32 %b2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %fs14; cvt.rn.f16.f32 %h1, %fs15; mov.b32 %b3, {%h0, %h1};

    ld.shared.b32 %b4, [%rd8 + 32];   ld.shared.b32 %b5, [%rd8 + 48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0,%fo1,%fo2,%fo3}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo0,%fo1,%fo2,%fo3};
    ld.shared.b32 %b4, [%rd8 + 672];  ld.shared.b32 %b5, [%rd8 + 688];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4,%fo5,%fo6,%fo7}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo4,%fo5,%fo6,%fo7};
    ld.shared.b32 %b4, [%rd8 + 1312]; ld.shared.b32 %b5, [%rd8 + 1328];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8,%fo9,%fo10,%fo11}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo8,%fo9,%fo10,%fo11};
    ld.shared.b32 %b4, [%rd8 + 1952]; ld.shared.b32 %b5, [%rd8 + 1968];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12,%fo13,%fo14,%fo15}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo12,%fo13,%fo14,%fo15};
    ld.shared.b32 %b4, [%rd8 + 2592]; ld.shared.b32 %b5, [%rd8 + 2608];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo16,%fo17,%fo18,%fo19}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo16,%fo17,%fo18,%fo19};
    ld.shared.b32 %b4, [%rd8 + 3232]; ld.shared.b32 %b5, [%rd8 + 3248];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo20,%fo21,%fo22,%fo23}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo20,%fo21,%fo22,%fo23};
    ld.shared.b32 %b4, [%rd8 + 3872]; ld.shared.b32 %b5, [%rd8 + 3888];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo24,%fo25,%fo26,%fo27}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo24,%fo25,%fo26,%fo27};
    ld.shared.b32 %b4, [%rd8 + 4512]; ld.shared.b32 %b5, [%rd8 + 4528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo28,%fo29,%fo30,%fo31}, {%b0,%b1,%b2,%b3}, {%b4,%b5}, {%fo28,%fo29,%fo30,%fo31};

    ld.shared.b32 %b4, [%rd8 + 5152]; ld.shared.b32 %b5, [%rd8 + 5168];
    ld.shared.b32 %b4, [%rd8 + 5792]; ld.shared.b32 %b5, [%rd8 + 5808];
    ld.shared.b32 %b4, [%rd8 + 6432]; ld.shared.b32 %b5, [%rd8 + 6448];
    ld.shared.b32 %b4, [%rd8 + 7072]; ld.shared.b32 %b5, [%rd8 + 7088];
    ld.shared.b32 %b4, [%rd8 + 7712]; ld.shared.b32 %b5, [%rd8 + 7728];
    ld.shared.b32 %b4, [%rd8 + 8352]; ld.shared.b32 %b5, [%rd8 + 8368];
    ld.shared.b32 %b4, [%rd8 + 8992]; ld.shared.b32 %b5, [%rd8 + 9008];
    ld.shared.b32 %b4, [%rd8 + 9632]; ld.shared.b32 %b5, [%rd8 + 9648];

L_f64_tnext:
    bar.sync 0;
    add.u32 %r29, %r29, 32;
    bra L_f64_tile;

L_f64_store:
    // Normalize & store row_a (tok_a) and row_b (tok_b)
    rcp.approx.f32 %f4, %f17; // 1 / l_a
    rcp.approx.f32 %f5, %f19; // 1 / l_b
    mul.lo.u32 %r30, %r0, %r2; // q_dim = heads * hd
    shl.b32 %r31, %r14, 1;     // 2*t
    @%p15 bra L_f64_store_f16;

    setp.lt.u32 %p0, %r16, %r4;
    @!%p0 bra L_f64_store_b;
    mul.wide.u32 %rd4, %r16, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo0, %fo0, %f4; mul.f32 %fo1, %fo1, %f4; st.global.v2.f32 [%rd4], {%fo0, %fo1};
    mul.f32 %fo4, %fo4, %f4; mul.f32 %fo5, %fo5, %f4; st.global.v2.f32 [%rd4 + 32], {%fo4, %fo5};
    mul.f32 %fo8, %fo8, %f4; mul.f32 %fo9, %fo9, %f4; st.global.v2.f32 [%rd4 + 64], {%fo8, %fo9};
    mul.f32 %fo12, %fo12, %f4; mul.f32 %fo13, %fo13, %f4; st.global.v2.f32 [%rd4 + 96], {%fo12, %fo13};
    mul.f32 %fo16, %fo16, %f4; mul.f32 %fo17, %fo17, %f4; st.global.v2.f32 [%rd4 + 128], {%fo16, %fo17};
    mul.f32 %fo20, %fo20, %f4; mul.f32 %fo21, %fo21, %f4; st.global.v2.f32 [%rd4 + 160], {%fo20, %fo21};
    mul.f32 %fo24, %fo24, %f4; mul.f32 %fo25, %fo25, %f4; st.global.v2.f32 [%rd4 + 192], {%fo24, %fo25};
    mul.f32 %fo28, %fo28, %f4; mul.f32 %fo29, %fo29, %f4; st.global.v2.f32 [%rd4 + 224], {%fo28, %fo29};

L_f64_store_b:
    setp.lt.u32 %p0, %r17, %r4;
    @!%p0 bra L_f64_ret;
    mul.wide.u32 %rd4, %r17, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo2, %fo2, %f5; mul.f32 %fo3, %fo3, %f5; st.global.v2.f32 [%rd4], {%fo2, %fo3};
    mul.f32 %fo6, %fo6, %f5; mul.f32 %fo7, %fo7, %f5; st.global.v2.f32 [%rd4 + 32], {%fo6, %fo7};
    mul.f32 %fo10, %fo10, %f5; mul.f32 %fo11, %fo11, %f5; st.global.v2.f32 [%rd4 + 64], {%fo10, %fo11};
    mul.f32 %fo14, %fo14, %f5; mul.f32 %fo15, %fo15, %f5; st.global.v2.f32 [%rd4 + 96], {%fo14, %fo15};
    mul.f32 %fo18, %fo18, %f5; mul.f32 %fo19, %fo19, %f5; st.global.v2.f32 [%rd4 + 128], {%fo18, %fo19};
    mul.f32 %fo22, %fo22, %f5; mul.f32 %fo23, %fo23, %f5; st.global.v2.f32 [%rd4 + 160], {%fo22, %fo23};
    mul.f32 %fo26, %fo26, %f5; mul.f32 %fo27, %fo27, %f5; st.global.v2.f32 [%rd4 + 192], {%fo26, %fo27};
    mul.f32 %fo30, %fo30, %f5; mul.f32 %fo31, %fo31, %f5; st.global.v2.f32 [%rd4 + 224], {%fo30, %fo31};

L_f64_ret:
    ret;

L_f64_store_f16:
    setp.lt.u32 %p0, %r16, %r4;
    @!%p0 bra L_f64_store_f16_b;
    mul.wide.u32 %rd4, %r16, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo0, %fo0, %f4; cvt.rn.f16.f32 %h0, %fo0; mul.f32 %fo1, %fo1, %f4; cvt.rn.f16.f32 %h1, %fo1; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4], %b0;
    mul.f32 %fo4, %fo4, %f4; cvt.rn.f16.f32 %h0, %fo4; mul.f32 %fo5, %fo5, %f4; cvt.rn.f16.f32 %h1, %fo5; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 16], %b0;
    mul.f32 %fo8, %fo8, %f4; cvt.rn.f16.f32 %h0, %fo8; mul.f32 %fo9, %fo9, %f4; cvt.rn.f16.f32 %h1, %fo9; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 32], %b0;
    mul.f32 %fo12, %fo12, %f4; cvt.rn.f16.f32 %h0, %fo12; mul.f32 %fo13, %fo13, %f4; cvt.rn.f16.f32 %h1, %fo13; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 48], %b0;
    mul.f32 %fo16, %fo16, %f4; cvt.rn.f16.f32 %h0, %fo16; mul.f32 %fo17, %fo17, %f4; cvt.rn.f16.f32 %h1, %fo17; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 64], %b0;
    mul.f32 %fo20, %fo20, %f4; cvt.rn.f16.f32 %h0, %fo20; mul.f32 %fo21, %fo21, %f4; cvt.rn.f16.f32 %h1, %fo21; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 80], %b0;
    mul.f32 %fo24, %fo24, %f4; cvt.rn.f16.f32 %h0, %fo24; mul.f32 %fo25, %fo25, %f4; cvt.rn.f16.f32 %h1, %fo25; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 96], %b0;
    mul.f32 %fo28, %fo28, %f4; cvt.rn.f16.f32 %h0, %fo28; mul.f32 %fo29, %fo29, %f4; cvt.rn.f16.f32 %h1, %fo29; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 112], %b0;

L_f64_store_f16_b:
    setp.lt.u32 %p0, %r17, %r4;
    @!%p0 bra L_f64_ret;
    mul.wide.u32 %rd4, %r17, %r30;
    mul.wide.u32 %rd5, %r8, %r2; add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r31; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd3, %rd4;
    mul.f32 %fo2, %fo2, %f5; cvt.rn.f16.f32 %h0, %fo2; mul.f32 %fo3, %fo3, %f5; cvt.rn.f16.f32 %h1, %fo3; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4], %b0;
    mul.f32 %fo6, %fo6, %f5; cvt.rn.f16.f32 %h0, %fo6; mul.f32 %fo7, %fo7, %f5; cvt.rn.f16.f32 %h1, %fo7; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 16], %b0;
    mul.f32 %fo10, %fo10, %f5; cvt.rn.f16.f32 %h0, %fo10; mul.f32 %fo11, %fo11, %f5; cvt.rn.f16.f32 %h1, %fo11; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 32], %b0;
    mul.f32 %fo14, %fo14, %f5; cvt.rn.f16.f32 %h0, %fo14; mul.f32 %fo15, %fo15, %f5; cvt.rn.f16.f32 %h1, %fo15; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 48], %b0;
    mul.f32 %fo18, %fo18, %f5; cvt.rn.f16.f32 %h0, %fo18; mul.f32 %fo19, %fo19, %f5; cvt.rn.f16.f32 %h1, %fo19; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 64], %b0;
    mul.f32 %fo22, %fo22, %f5; cvt.rn.f16.f32 %h0, %fo22; mul.f32 %fo23, %fo23, %f5; cvt.rn.f16.f32 %h1, %fo23; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 80], %b0;
    mul.f32 %fo26, %fo26, %f5; cvt.rn.f16.f32 %h0, %fo26; mul.f32 %fo27, %fo27, %f5; cvt.rn.f16.f32 %h1, %fo27; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 96], %b0;
    mul.f32 %fo30, %fo30, %f5; cvt.rn.f16.f32 %h0, %fo30; mul.f32 %fo31, %fo31, %f5; cvt.rn.f16.f32 %h1, %fo31; mov.b32 %b0, {%h0, %h1}; st.global.b32 [%rd4 + 112], %b0;
    ret;
}
"#;
