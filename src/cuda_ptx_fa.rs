//! FlashAttention-2 Style Tiled Prefill Attention Kernel (hd = 64 or 128).
//!
//! Block: (256, 1, 1) = 8 warps = 8 Q tokens (Br = 8), tiling Bc = 16 KV tokens
//! into 8 KB of FP16 shared memory (sK[16x128] + sV[16x128]).
//! Cuts global KV cache bandwidth & Q8_0 dequantization by 8x vs scalar attn_flash!

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

pub const PTX_ATTN_PREFILL_TILED: &str = r#"
// =========================================================================
// Tiled Prefill FlashAttention (Br=8 Q tokens, Bc=16 KV tokens, hd=64 or 128)
// Grid: (heads, ceil(batch/8), 1), Block: (256, 1, 1) (8 warps)
// =========================================================================
.visible .entry attn_prefill_tiled_hd128(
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
    .shared .align 16 .b16 sK[2048]; // 16 x 128 f16 (4 KB)
    .shared .align 16 .b16 sV[2048]; // 16 x 128 f16 (4 KB)

    .reg .u64 %rd<20>;
    .reg .u32 %r<32>;
    .reg .s32 %rs0;
    .reg .b16 %h<8>;
    .reg .f32 %f<28>;
    .reg .pred %p<12>;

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
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r7, [p_q_stride];

    mov.u32 %r8, %ctaid.x;    // head h
    mov.u32 %r9, %ctaid.y;    // tile_q
    shl.b32 %r9, %r9, 3;      // t0 = tile_q * 8
    mov.u32 %r10, %tid.x;     // 0..255
    shr.u32 %r11, %r10, 5;    // warp 0..7
    and.b32 %r12, %r10, 31;   // lane 0..31

    add.u32 %r13, %r9, %r11;  // tok = t0 + warp
    setp.lt.u32 %p10, %r13, %r4; // valid_q = (tok < batch)
    add.u32 %r14, %r3, %r13;  // pos_q = pos0 + tok

    // kv_head = h * kvh / heads
    mul.lo.u32 %r15, %r8, %r1;
    div.u32 %r15, %r15, %r0;

    // nchunks = hd / 32 (2 for hd=64, 4 for hd=128)
    shr.u32 %r16, %r2, 5;
    setp.gt.u32 %p7, %r16, 1;
    setp.gt.u32 %p8, %r16, 2;
    setp.gt.u32 %p9, %r16, 3;

    // Load Q[tok, h, lane + 0/32/64/96] into %f16..%f19
    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000;
    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    @!%p10 bra L_fa_qdone;
    mul.wide.u32 %rd4, %r13, %r7;
    mul.wide.u32 %rd5, %r8, %r2;
    add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r12;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %f16, [%rd4];
    @%p7 ld.global.f32 %f17, [%rd4 + 128];
    @%p8 ld.global.f32 %f18, [%rd4 + 256];
    @%p9 ld.global.f32 %f19, [%rd4 + 384];
L_fa_qdone:

    // Online softmax accumulators: m (%f20), l (%f21), acc0..3 (%f12..%f15)
    mov.f32 %f20, 0fFF7FFFFF;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;

    // Tile KV range: [kb_start, kb_end)
    // max_pos_in_tile = pos0 + min(t0 + 7, batch - 1)
    add.u32 %r17, %r9, 7;
    sub.u32 %r18, %r4, 1;
    min.u32 %r17, %r17, %r18;
    add.u32 %r17, %r3, %r17;
    add.u32 %r17, %r17, 1;    // kb_end = max_pos_in_tile + 1

    // min_start_p = (win > 0 && pos0 + t0 + 1 > win) ? (pos0 + t0 + 1 - win) : 0
    add.u32 %r18, %r3, %r9;
    add.u32 %r18, %r18, 1;
    mov.u32 %r19, 0;          // kb_start
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_fa_w0;
    setp.le.u32 %p0, %r18, %r5;
    @%p0 bra L_fa_w0;
    sub.u32 %r19, %r18, %r5;
L_fa_w0:
    // Per-token start_p (%r20) for sliding window check
    add.u32 %r21, %r14, 1;
    mov.u32 %r20, 0;
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_fa_w1;
    setp.le.u32 %p0, %r21, %r5;
    @%p0 bra L_fa_w1;
    sub.u32 %r20, %r21, %r5;
L_fa_w1:

    // KV byte stride & kv_head byte offset
    mul.lo.u32 %r22, %r1, %r2; // kv_dim
    setp.eq.u32 %p3, %r6, 0;   // F32
    setp.eq.u32 %p4, %r6, 1;   // F16
    @%p3 bra L_fa_sf32;
    @%p4 bra L_fa_sf16;
    shr.u32 %r23, %r22, 5; mul.lo.u32 %r23, %r23, 36;
    mul.lo.u32 %r24, %r15, %r16; mul.wide.u32 %rd10, %r24, 36;
    bra L_fa_sinit;
L_fa_sf16:
    shl.b32 %r23, %r22, 1;
    mul.lo.u32 %r24, %r15, %r2; mul.wide.u32 %rd10, %r24, 2;
    bra L_fa_sinit;
L_fa_sf32:
    shl.b32 %r23, %r22, 2;
    mul.lo.u32 %r24, %r15, %r2; mul.wide.u32 %rd10, %r24, 4;

L_fa_sinit:
    // Shared store pointers for this warp's 2 KV rows: rowA = warp, rowB = warp + 8
    // sK_st = sK + (warp * 128 + lane) * 2
    shl.b32 %r24, %r11, 7; add.u32 %r24, %r24, %r12; shl.b32 %r24, %r24, 1;
    cvt.u64.u32 %rd6, %r24; mov.u64 %rd7, sK; add.u64 %rd6, %rd7, %rd6; // sK_st_A
    cvt.u64.u32 %rd7, %r24; mov.u64 %rd8, sV; add.u64 %rd7, %rd8, %rd7; // sV_st_A

    // Shared load base pointers for lane: sK + lane * 2, sV + lane * 2
    shl.b32 %r24, %r12, 1;
    cvt.u64.u32 %rd8, %r24; mov.u64 %rd9, sK; add.u64 %rd8, %rd9, %rd8; // sK_ld_base
    cvt.u64.u32 %rd9, %r24; mov.u64 %rd11, sV; add.u64 %rd9, %rd11, %rd9; // sV_ld_base

    // Main KV tile loop: kb = kb_start, kb_start + 16, ...
    mov.u32 %r25, %r19;
L_fa_tile:
    setp.ge.u32 %p0, %r25, %r17;
    @%p0 bra L_fa_store;

    // --- Cooperative load of 16 KV tokens (2 per warp: kvA = kb + warp, kvB = kb + warp + 8) ---
    add.u32 %r26, %r25, %r11; // kvA
    setp.lt.u32 %p5, %r26, %r17;
    @!%p5 bra L_fa_ldB;
    mul.wide.u32 %rd11, %r26, %r23; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; // k_ptr
    add.u64 %rd13, %rd2, %rd11; // v_ptr
    @%p3 bra L_fa_ldA_f32;
    @%p4 bra L_fa_ldA_f16;
    // Q8_0
    cvt.u64.u32 %rd14, %r12;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd12];            ld.global.s8 %rs0, [%rd15];            cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f2, %f3; cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd6], %h0;
    @%p7 ld.global.f32 %f2, [%rd12 + 36];  @%p7 ld.global.s8 %rs0, [%rd15 + 36];  @%p7 cvt.rn.f32.s32 %f3, %rs0; @%p7 mul.f32 %f2, %f2, %f3; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd6 + 64], %h0;
    @%p8 ld.global.f32 %f2, [%rd12 + 72];  @%p8 ld.global.s8 %rs0, [%rd15 + 72];  @%p8 cvt.rn.f32.s32 %f3, %rs0; @%p8 mul.f32 %f2, %f2, %f3; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd6 + 128], %h0;
    @%p9 ld.global.f32 %f2, [%rd12 + 108]; @%p9 ld.global.s8 %rs0, [%rd15 + 108]; @%p9 cvt.rn.f32.s32 %f3, %rs0; @%p9 mul.f32 %f2, %f2, %f3; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd6 + 192], %h0;
    add.u64 %rd15, %rd13, 4; add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd13];            ld.global.s8 %rs0, [%rd15];            cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f2, %f3; cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd7], %h0;
    @%p7 ld.global.f32 %f2, [%rd13 + 36];  @%p7 ld.global.s8 %rs0, [%rd15 + 36];  @%p7 cvt.rn.f32.s32 %f3, %rs0; @%p7 mul.f32 %f2, %f2, %f3; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd7 + 64], %h0;
    @%p8 ld.global.f32 %f2, [%rd13 + 72];  @%p8 ld.global.s8 %rs0, [%rd15 + 72];  @%p8 cvt.rn.f32.s32 %f3, %rs0; @%p8 mul.f32 %f2, %f2, %f3; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd7 + 128], %h0;
    @%p9 ld.global.f32 %f2, [%rd13 + 108]; @%p9 ld.global.s8 %rs0, [%rd15 + 108]; @%p9 cvt.rn.f32.s32 %f3, %rs0; @%p9 mul.f32 %f2, %f2, %f3; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd7 + 192], %h0;
    bra L_fa_ldB;
L_fa_ldA_f16:
    mul.wide.u32 %rd14, %r12, 2;
    add.u64 %rd15, %rd12, %rd14;
    ld.global.b16 %h0, [%rd15];            st.shared.b16 [%rd6], %h0;
    @%p7 ld.global.b16 %h0, [%rd15 + 64];  @%p7 st.shared.b16 [%rd6 + 64], %h0;
    @%p8 ld.global.b16 %h0, [%rd15 + 128]; @%p8 st.shared.b16 [%rd6 + 128], %h0;
    @%p9 ld.global.b16 %h0, [%rd15 + 192]; @%p9 st.shared.b16 [%rd6 + 192], %h0;
    add.u64 %rd15, %rd13, %rd14;
    ld.global.b16 %h0, [%rd15];            st.shared.b16 [%rd7], %h0;
    @%p7 ld.global.b16 %h0, [%rd15 + 64];  @%p7 st.shared.b16 [%rd7 + 64], %h0;
    @%p8 ld.global.b16 %h0, [%rd15 + 128]; @%p8 st.shared.b16 [%rd7 + 128], %h0;
    @%p9 ld.global.b16 %h0, [%rd15 + 192]; @%p9 st.shared.b16 [%rd7 + 192], %h0;
    bra L_fa_ldB;
L_fa_ldA_f32:
    mul.wide.u32 %rd14, %r12, 4;
    add.u64 %rd15, %rd12, %rd14;
    ld.global.f32 %f2, [%rd15];            cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd6], %h0;
    @%p7 ld.global.f32 %f2, [%rd15 + 128]; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd6 + 64], %h0;
    @%p8 ld.global.f32 %f2, [%rd15 + 256]; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd6 + 128], %h0;
    @%p9 ld.global.f32 %f2, [%rd15 + 384]; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd6 + 192], %h0;
    add.u64 %rd15, %rd13, %rd14;
    ld.global.f32 %f2, [%rd15];            cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd7], %h0;
    @%p7 ld.global.f32 %f2, [%rd15 + 128]; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd7 + 64], %h0;
    @%p8 ld.global.f32 %f2, [%rd15 + 256]; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd7 + 128], %h0;
    @%p9 ld.global.f32 %f2, [%rd15 + 384]; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd7 + 192], %h0;

L_fa_ldB:
    add.u32 %r26, %r26, 8;    // kvB = kb + warp + 8
    setp.lt.u32 %p5, %r26, %r17;
    @!%p5 bra L_fa_sync;
    mul.wide.u32 %rd11, %r26, %r23; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11;
    add.u64 %rd13, %rd2, %rd11;
    @%p3 bra L_fa_ldB_f32;
    @%p4 bra L_fa_ldB_f16;
    cvt.u64.u32 %rd14, %r12;
    add.u64 %rd15, %rd12, 4; add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd12];            ld.global.s8 %rs0, [%rd15];            cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f2, %f3; cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd6 + 2048], %h0;
    @%p7 ld.global.f32 %f2, [%rd12 + 36];  @%p7 ld.global.s8 %rs0, [%rd15 + 36];  @%p7 cvt.rn.f32.s32 %f3, %rs0; @%p7 mul.f32 %f2, %f2, %f3; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd6 + 2112], %h0;
    @%p8 ld.global.f32 %f2, [%rd12 + 72];  @%p8 ld.global.s8 %rs0, [%rd15 + 72];  @%p8 cvt.rn.f32.s32 %f3, %rs0; @%p8 mul.f32 %f2, %f2, %f3; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd6 + 2176], %h0;
    @%p9 ld.global.f32 %f2, [%rd12 + 108]; @%p9 ld.global.s8 %rs0, [%rd15 + 108]; @%p9 cvt.rn.f32.s32 %f3, %rs0; @%p9 mul.f32 %f2, %f2, %f3; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd6 + 2240], %h0;
    add.u64 %rd15, %rd13, 4; add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd13];            ld.global.s8 %rs0, [%rd15];            cvt.rn.f32.s32 %f3, %rs0; mul.f32 %f2, %f2, %f3; cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd7 + 2048], %h0;
    @%p7 ld.global.f32 %f2, [%rd13 + 36];  @%p7 ld.global.s8 %rs0, [%rd15 + 36];  @%p7 cvt.rn.f32.s32 %f3, %rs0; @%p7 mul.f32 %f2, %f2, %f3; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd7 + 2112], %h0;
    @%p8 ld.global.f32 %f2, [%rd13 + 72];  @%p8 ld.global.s8 %rs0, [%rd15 + 72];  @%p8 cvt.rn.f32.s32 %f3, %rs0; @%p8 mul.f32 %f2, %f2, %f3; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd7 + 2176], %h0;
    @%p9 ld.global.f32 %f2, [%rd13 + 108]; @%p9 ld.global.s8 %rs0, [%rd15 + 108]; @%p9 cvt.rn.f32.s32 %f3, %rs0; @%p9 mul.f32 %f2, %f2, %f3; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd7 + 2240], %h0;
    bra L_fa_sync;
L_fa_ldB_f16:
    mul.wide.u32 %rd14, %r12, 2;
    add.u64 %rd15, %rd12, %rd14;
    ld.global.b16 %h0, [%rd15];            st.shared.b16 [%rd6 + 2048], %h0;
    @%p7 ld.global.b16 %h0, [%rd15 + 64];  @%p7 st.shared.b16 [%rd6 + 2112], %h0;
    @%p8 ld.global.b16 %h0, [%rd15 + 128]; @%p8 st.shared.b16 [%rd6 + 2176], %h0;
    @%p9 ld.global.b16 %h0, [%rd15 + 192]; @%p9 st.shared.b16 [%rd6 + 2240], %h0;
    add.u64 %rd15, %rd13, %rd14;
    ld.global.b16 %h0, [%rd15];            st.shared.b16 [%rd7 + 2048], %h0;
    @%p7 ld.global.b16 %h0, [%rd15 + 64];  @%p7 st.shared.b16 [%rd7 + 2112], %h0;
    @%p8 ld.global.b16 %h0, [%rd15 + 128]; @%p8 st.shared.b16 [%rd7 + 2176], %h0;
    @%p9 ld.global.b16 %h0, [%rd15 + 192]; @%p9 st.shared.b16 [%rd7 + 2240], %h0;
    bra L_fa_sync;
L_fa_ldB_f32:
    mul.wide.u32 %rd14, %r12, 4;
    add.u64 %rd15, %rd12, %rd14;
    ld.global.f32 %f2, [%rd15];            cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd6 + 2048], %h0;
    @%p7 ld.global.f32 %f2, [%rd15 + 128]; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd6 + 2112], %h0;
    @%p8 ld.global.f32 %f2, [%rd15 + 256]; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd6 + 2176], %h0;
    @%p9 ld.global.f32 %f2, [%rd15 + 384]; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd6 + 2240], %h0;
    add.u64 %rd15, %rd13, %rd14;
    ld.global.f32 %f2, [%rd15];            cvt.rn.f16.f32 %h0, %f2; st.shared.b16 [%rd7 + 2048], %h0;
    @%p7 ld.global.f32 %f2, [%rd15 + 128]; @%p7 cvt.rn.f16.f32 %h0, %f2; @%p7 st.shared.b16 [%rd7 + 2112], %h0;
    @%p8 ld.global.f32 %f2, [%rd15 + 256]; @%p8 cvt.rn.f16.f32 %h0, %f2; @%p8 st.shared.b16 [%rd7 + 2176], %h0;
    @%p9 ld.global.f32 %f2, [%rd15 + 384]; @%p9 cvt.rn.f16.f32 %h0, %f2; @%p9 st.shared.b16 [%rd7 + 2240], %h0;

L_fa_sync:
    bar.sync 0;

    // --- All 8 warps compute attention over the 16 cached KV tokens in sK/sV ---
    @!%p10 bra L_fa_tnext;
    mov.u32 %r27, 0; // j = 0..15
    mov.u64 %rd16, %rd8;
    mov.u64 %rd17, %rd9;
L_fa_jloop:
    setp.ge.u32 %p0, %r27, 16;
    @%p0 bra L_fa_tnext;
    add.u32 %r28, %r25, %r27; // kv_pos = kb + j
    setp.gt.u32 %p0, %r28, %r14; // causal: kv_pos > pos_q -> done with this tile!
    @%p0 bra L_fa_tnext;
    setp.lt.u32 %p0, %r28, %r20; // sliding window: kv_pos < start_p -> skip
    @%p0 bra L_fa_jnext;

    ld.shared.b16 %h0, [%rd16];            cvt.f32.f16 %f2, %h0; mul.f32 %f1, %f16, %f2;
    @%p7 ld.shared.b16 %h1, [%rd16 + 64];  @%p7 cvt.f32.f16 %f2, %h1; @%p7 fma.rn.f32 %f1, %f17, %f2, %f1;
    @%p8 ld.shared.b16 %h2, [%rd16 + 128]; @%p8 cvt.f32.f16 %f2, %h2; @%p8 fma.rn.f32 %f1, %f18, %f2, %f1;
    @%p9 ld.shared.b16 %h3, [%rd16 + 192]; @%p9 cvt.f32.f16 %f2, %h3; @%p9 fma.rn.f32 %f1, %f19, %f2, %f1;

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

    ld.shared.b16 %h0, [%rd17];            cvt.f32.f16 %f2, %h0; mul.f32 %f12, %f12, %f23; fma.rn.f32 %f12, %f2, %f24, %f12;
    @%p7 ld.shared.b16 %h1, [%rd17 + 64];  @%p7 cvt.f32.f16 %f2, %h1; @%p7 mul.f32 %f13, %f13, %f23; @%p7 fma.rn.f32 %f13, %f2, %f24, %f13;
    @%p8 ld.shared.b16 %h2, [%rd17 + 128]; @%p8 cvt.f32.f16 %f2, %h2; @%p8 mul.f32 %f14, %f14, %f23; @%p8 fma.rn.f32 %f14, %f2, %f24, %f14;
    @%p9 ld.shared.b16 %h3, [%rd17 + 192]; @%p9 cvt.f32.f16 %f2, %h3; @%p9 mul.f32 %f15, %f15, %f23; @%p9 fma.rn.f32 %f15, %f2, %f24, %f15;

L_fa_jnext:
    add.u32 %r27, %r27, 1;
    add.u64 %rd16, %rd16, 256;
    add.u64 %rd17, %rd17, 256;
    bra L_fa_jloop;

L_fa_tnext:
    bar.sync 0;
    add.u32 %r25, %r25, 16;
    bra L_fa_tile;

L_fa_store:
    @!%p10 bra L_fa_ret;
    rcp.approx.f32 %f25, %f21;
    mul.f32 %f12, %f12, %f25;
    @%p7 mul.f32 %f13, %f13, %f25;
    @%p8 mul.f32 %f14, %f14, %f25;
    @%p9 mul.f32 %f15, %f15, %f25;

    mul.lo.u32 %r29, %r0, %r2; // q_dim = heads * hd
    mul.wide.u32 %rd4, %r13, %r29;
    mul.wide.u32 %rd5, %r8, %r2;
    add.u64 %rd4, %rd4, %rd5;
    cvt.u64.u32 %rd5, %r12;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;
    st.global.f32 [%rd4], %f12;
    @%p7 st.global.f32 [%rd4 + 128], %f13;
    @%p8 st.global.f32 [%rd4 + 256], %f14;
    @%p9 st.global.f32 [%rd4 + 384], %f15;
L_fa_ret:
    ret;
}
"#;
