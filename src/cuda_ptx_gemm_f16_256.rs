//! Pure-PTX 2-Stage `cp.async` + XOR-Swizzled Zero-Bank-Conflict `ldmatrix.x4`
//! FULL-RATE FP16 Tensor Core GEMM (`BM=128, BN=256, BK=32`).
//!
//! Block: `(256, 1, 1)` = 8 warps (`2x4` -> `64x64` output tile/warp = 64 MMAs/BK=32).
//! Uses `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (64 `.b32` accum regs/thread,
//! zero register spill) and 48 KB static XOR-swizzled SMEM (0 bank conflicts).
//! Halves `W` VRAM reads vs `128x128` on large projection matrices (`16384x3072`, `3072x8192`).

#![cfg(not(any(target_os = "macos", target_os = "ios")))]

use std::fmt::Write;

pub fn ptx_gemm_f16_128x256() -> String {
    let mut s = String::with_capacity(16 * 1024);
    s.push_str(
        r#"
// =========================================================================
// Pure-PTX 2-Stage cp.async + XOR-Swizzled Zero-Bank-Conflict ldmatrix.x4
// FULL-RATE FP16 Tensor Core GEMM (BM=128, BN=256, BK=32) for huge W matrices!
// Block: (256, 1, 1) = 8 warps (2x4 -> 64x64 tile/warp, 64 .b32 accum regs)
// Grid: (ceil(out/128), ceil(batch/256), 1), SMEM: 49,152 bytes (48 KB static)
// =========================================================================
.visible .entry gemm_f16_128x256_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW256[8192];   // 2 x 128 x 32 f16 (stage stride = 8192 B)
    .shared .align 16 .b16 sX256[16384];  // 2 x 256 x 32 f16 (stage stride = 16384 B)

    .reg .u64 %rd<26>;
    .reg .u32 %r<32>;
    .reg .b32 %ba<16>;
    .reg .b32 %bb<8>;
    .reg .b32 %hc<64>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; // m0 = ctaid.x * 128
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 8; // n0 = ctaid.y * 256
"#,
    );

    for i in 0..64 {
        let _ = writeln!(s, "    mov.b32 %hc{i}, 0;");
    }

    s.push_str(
        r#"
    // Loader: 256 threads -> row = tid >> 2 (0..63), chunk = tid & 3 (0..3)
    // W: 2x cp.async (row, row+64); X: 4x cp.async (row, row+64, row+128, row+192)
    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3;
    shl.b32 %r8, %r7, 4;
    cvt.u64.u32 %rd12, %r8;

    sub.u32 %r9, %r1, 1;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r0; shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd3, %rd12; add.u64 %rd3, %rd0, %rd3;
    add.u32 %r10, %r4, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd4, %r10, %r0; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd4, %rd12; add.u64 %rd4, %rd0, %rd4;

    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd6, %r10, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd1, %rd6;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 128; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd18, %r10, %r0; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd18, %rd12; add.u64 %rd18, %rd1, %rd18;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 192; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd19, %r10, %r0; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd19, %rd12; add.u64 %rd19, %rd1, %rd19;

    // Swizzled 64B SMEM dst offsets: +64 rows = +4096 B, +128 = +8192 B, +192 = +12288 B
    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r7, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd7, %r11; mov.u64 %rd12, sW256; add.u64 %rd7, %rd12, %rd7;
    cvt.u64.u32 %rd8, %r11; mov.u64 %rd12, sX256; add.u64 %rd8, %rd12, %rd8;

    // 8 warps = 2x4 (wm = warp >> 2 in 0..1 -> 64 M-rows/warp; wn = warp & 3 in 0..3 -> 64 N-cols/warp)
    shr.u32 %r12, %r3, 5;          // warp 0..7
    and.b32 %r13, %r3, 31;         // lane 0..31
    shr.u32 %r14, %r12, 2;         // wm 0..1
    and.b32 %r15, %r12, 3;         // wn 0..3
    shr.u32 %r16, %r13, 2;         // g 0..7
    and.b32 %r17, %r13, 3;         // t 0..3

    // ldmatrix.x4 A pointers: a_row = wm*64 + (lane & 15); +16/+32/+48 rows = +1024/+2048/+3072 B
    and.b32 %r18, %r13, 15;
    shl.b32 %r19, %r14, 6; add.u32 %r18, %r19, %r18;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 4;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sW256; add.u64 %rd9, %rd12, %rd9;

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, sW256; add.u64 %rd11, %rd12, %rd11;

    // ldmatrix.x4 2x B pointers: b_row = wn*64 + ((lane>>4)<<3) + (lane&7); +16/+32/+48 = +1024/+2048/+3072 B
    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 6; add.u32 %r18, %r18, %r19;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sX256; add.u64 %rd10, %rd12, %rd10;

    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd22, %r22; mov.u64 %rd12, sX256; add.u64 %rd22, %rd12, %rd22;

    // Prologue: prefetch K=0 into stage 0
    cp.async.cg.shared.global [%rd7],         [%rd3],  16;
    cp.async.cg.shared.global [%rd7 + 4096],  [%rd4],  16;
    cp.async.cg.shared.global [%rd8],         [%rd5],  16;
    cp.async.cg.shared.global [%rd8 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd8 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd8 + 12288], [%rd19], 16;
    cp.async.commit_group;

    mov.u32 %r23, 0;
    shr.u32 %r24, %r0, 5;
    mov.u32 %r25, 0;

L_f16_128x256_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_f16_128x256_wait_last;
    add.u64 %rd3,  %rd3,  64;
    add.u64 %rd4,  %rd4,  64;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd18, %rd18, 64;
    add.u64 %rd19, %rd19, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 8192;  add.u64 %rd14, %rd7, %rd13;
    mul.wide.u32 %rd13, %r27, 16384; add.u64 %rd15, %rd8, %rd13;
    cp.async.cg.shared.global [%rd14],         [%rd3],  16;
    cp.async.cg.shared.global [%rd14 + 4096],  [%rd4],  16;
    cp.async.cg.shared.global [%rd15],         [%rd5],  16;
    cp.async.cg.shared.global [%rd15 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd15 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd15 + 12288], [%rd19], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_f16_128x256_compute;

L_f16_128x256_wait_last:
    cp.async.wait_group 0;

L_f16_128x256_compute:
    bar.sync 0;

    mul.wide.u32 %rd12, %r23, 8192;
    mul.wide.u32 %rd13, %r23, 16384;
"#,
    );

    for kh in 0..2 {
        let (a_base, b_base) = if kh == 0 {
            ("%rd9", "%rd10")
        } else {
            ("%rd11", "%rd22")
        };
        let _ = writeln!(s, "    add.u64 %rd16, {a_base}, %rd12;");
        let _ = writeln!(s, "    add.u64 %rd17, {b_base}, %rd13;");
        s.push_str(
            r#"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0,  %ba1,  %ba2,  %ba3},  [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4,  %ba5,  %ba6,  %ba7},  [%rd16 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba8,  %ba9,  %ba10, %ba11}, [%rd16 + 2048];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba12, %ba13, %ba14, %ba15}, [%rd16 + 3072];
"#,
        );
        for np in 0..4 {
            let cur = if np % 2 == 0 {
                ("%bb0", "%bb1", "%bb2", "%bb3")
            } else {
                ("%bb4", "%bb5", "%bb6", "%bb7")
            };
            // Prefetch next B pair into the alternate %bb bank while executing 8 MMAs on current B!
            if np + 1 < 4 {
                let nxt = if (np + 1) % 2 == 0 {
                    "%bb0, %bb1, %bb2, %bb3"
                } else {
                    "%bb4, %bb5, %bb6, %bb7"
                };
                let off = (np + 1) * 1024;
                let _ = writeln!(
                    s,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{nxt}}}, [%rd17 + {off}];"
                );
            }
            for sub in 0..2 {
                let ni = np * 2 + sub;
                let (b0, b1) = if sub == 0 { (cur.0, cur.1) } else { (cur.2, cur.3) };
                for m in 0..4 {
                    let hc0 = m * 16 + ni * 2;
                    let hc1 = hc0 + 1;
                    let a0 = m * 4;
                    let _ = writeln!(
                        s,
                        "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%hc{hc0},%hc{hc1}}}, {{%ba{a0},%ba{},%ba{},%ba{}}}, {{{b0},{b1}}}, {{%hc{hc0},%hc{hc1}}};",
                        a0 + 1, a0 + 2, a0 + 3
                    );
                }
            }
        }
    }

    s.push_str(
        r#"
    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    @%p0 bra L_f16_128x256_loop;

    // Epilogue: 8 rows (row0 + 0,8,16,24,32,40,48,56) x 8 N-subtiles
    shl.b32 %r28, %r14, 6; add.u32 %r28, %r28, %r16; add.u32 %r28, %r28, %r4;
    shl.b32 %r22, %r15, 6; shl.b32 %r23, %r17, 1; add.u32 %r22, %r22, %r23; add.u32 %r22, %r22, %r5;
    add.u32 %r23, %r22, 1;

    cvt.u64.u32 %rd16, %r28; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd2, %rd16;
    add.u64 %rd17, %rd16, 32;
    add.u64 %rd18, %rd16, 64;
    add.u64 %rd19, %rd16, 96;
    add.u64 %rd20, %rd16, 128;
    add.u64 %rd21, %rd16, 160;
    add.u64 %rd23, %rd16, 192;
    add.u64 %rd24, %rd16, 224;

    setp.lt.u32 %p0, %r28, %r1;
    add.u32 %r29, %r28, 8;  setp.lt.u32 %p1, %r29, %r1;
    add.u32 %r29, %r28, 16; setp.lt.u32 %p2, %r29, %r1;
    add.u32 %r29, %r28, 24; setp.lt.u32 %p3, %r29, %r1;
    add.u32 %r29, %r28, 32; setp.lt.u32 %p7, %r29, %r1;
    add.u32 %r29, %r28, 40; setp.lt.u32 %p8, %r29, %r1;
    add.u32 %r29, %r28, 48; setp.lt.u32 %p9, %r29, %r1;
    add.u32 %r30, %r28, 56;
"#,
    );

    let row_meta = [
        ("%p0", "%rd16", 0usize),
        ("%p1", "%rd17", 1),
        ("%p2", "%rd18", 16),
        ("%p3", "%rd19", 17),
        ("%p7", "%rd20", 32),
        ("%p8", "%rd21", 33),
        ("%p9", "%rd23", 48),
    ];
    for ni in 0..8 {
        if ni > 0 {
            s.push_str("    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;\n");
        }
        s.push_str("    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;\n");
        s.push_str("    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2; mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;\n");
        let h_base = ni * 2;
        for &(pr, rd, h_off) in &row_meta {
            let hc = h_base + h_off;
            let _ = writeln!(s, "    mov.b32 {{%eh0, %eh1}}, %hc{hc}; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p4; @%p6 add.u64 %rd14, {rd}, %rd12; @%p6 st.global.f32 [%rd14], %ef0;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p5; @%p6 add.u64 %rd14, {rd}, %rd13; @%p6 st.global.f32 [%rd14], %ef1;");
        }
        let hc_last = h_base + 49;
        let _ = writeln!(s, "    mov.b32 {{%eh0, %eh1}}, %hc{hc_last}; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;");
        s.push_str("    setp.lt.u32 %p6, %r30, %r1; and.pred %p6, %p6, %p4; @%p6 add.u64 %rd14, %rd24, %rd12; @%p6 st.global.f32 [%rd14], %ef0;\n");
        s.push_str("    setp.lt.u32 %p6, %r30, %r1; and.pred %p6, %p6, %p5; @%p6 add.u64 %rd14, %rd24, %rd13; @%p6 st.global.f32 [%rd14], %ef1;\n");
    }

    s.push_str("    ret;\n}\n");
    emit_gemm_q4_k_128x256(&mut s);
    emit_gemm_q4_k_64x256(&mut s);
    emit_gemm_q6_k_64x256(&mut s);
    s
}

fn emit_q4k_prefetch_one_row(s: &mut String, row_ptr: &str, pfx: &str) {
    let _ = writeln!(
        s,
        r#"    mul.wide.u32 %rd14, %qr0, 144; add.u64 %rd14, {row_ptr}, %rd14;
    ld.global.nc.v4.u32 {{%{pfx}0, %{pfx}1, %{pfx}2, %{pfx}3}}, [%rd14];
    shr.u32 %qr4, %qr1, 1; shl.b32 %qr4, %qr4, 5; add.u32 %qr4, %qr4, 16;
    shl.b32 %qr9, %r31, 3; add.u32 %qr4, %qr4, %qr9;
    cvt.u64.u32 %rd15, %qr4; add.u64 %rd15, %rd14, %rd15;
    ld.global.nc.v2.u32 {{%{pfx}4, %{pfx}5}}, [%rd15];"#
    );
}

fn emit_q4k_unpack_one_row(s: &mut String, pfx: &str, smem_off: u32) {
    let _ = writeln!(
        s,
        r#"    mov.b32 {{%qh0, %qh1}}, %{pfx}0;
    cvt.f32.f16 %qf0, %qh0;
    cvt.f32.f16 %qf1, %qh1;
    setp.lt.u32 %p10, %qr1, 4;
    and.b32 %qr4, %qr1, 3; shl.b32 %qr4, %qr4, 3;
    shr.u32 %qr5, %{pfx}1, %qr4;
    shr.u32 %qr6, %{pfx}2, %qr4;
    shr.u32 %qr7, %{pfx}3, %qr4;
    and.b32 %qr2, %qr5, 63;
    and.b32 %qr8, %qr7, 15; and.b32 %qr9, %qr5, 192; shr.u32 %qr9, %qr9, 2; or.b32 %qr8, %qr8, %qr9;
    selp.u32 %qr2, %qr2, %qr8, %p10;
    and.b32 %qr3, %qr6, 63;
    shr.u32 %qr8, %qr7, 4; and.b32 %qr8, %qr8, 15; and.b32 %qr9, %qr6, 192; shr.u32 %qr9, %qr9, 2; or.b32 %qr8, %qr8, %qr9;
    selp.u32 %qr3, %qr3, %qr8, %p10;
    cvt.rn.f32.u32 %qf2, %qr2; mul.f32 %qf2, %qf2, %qf0; cvt.rn.f16.f32 %qh0, %qf2;
    cvt.rn.f32.u32 %qf3, %qr3; mul.f32 %qf3, %qf3, %qf1; neg.f32 %qf3, %qf3; cvt.rn.f16.f32 %qh1, %qf3;
    mov.b32 %qw4, {{%qh0, %qh0}};
    mov.b32 %qw5, {{%qh1, %qh1}};
    and.b32 %qr9, %qr1, 1; shl.b32 %qr9, %qr9, 2;
    shr.u32 %qr5, %{pfx}4, %qr9; shr.u32 %qr6, %{pfx}5, %qr9;
    and.b32 %qr10, %qr5, 15; cvt.rn.f16.u32 %qh2, %qr10;
    shr.u32 %qr10, %qr5, 8;  and.b32 %qr10, %qr10, 15; cvt.rn.f16.u32 %qh3, %qr10;
    mov.b32 %qw0, {{%qh2, %qh3}}; fma.rn.f16x2 %qw0, %qw0, %qw4, %qw5;
    shr.u32 %qr10, %qr5, 16; and.b32 %qr10, %qr10, 15; cvt.rn.f16.u32 %qh2, %qr10;
    shr.u32 %qr10, %qr5, 24; and.b32 %qr10, %qr10, 15; cvt.rn.f16.u32 %qh3, %qr10;
    mov.b32 %qw1, {{%qh2, %qh3}}; fma.rn.f16x2 %qw1, %qw1, %qw4, %qw5;
    and.b32 %qr10, %qr6, 15; cvt.rn.f16.u32 %qh2, %qr10;
    shr.u32 %qr10, %qr6, 8;  and.b32 %qr10, %qr10, 15; cvt.rn.f16.u32 %qh3, %qr10;
    mov.b32 %qw2, {{%qh2, %qh3}}; fma.rn.f16x2 %qw2, %qw2, %qw4, %qw5;
    shr.u32 %qr10, %qr6, 16; and.b32 %qr10, %qr10, 15; cvt.rn.f16.u32 %qh2, %qr10;
    shr.u32 %qr10, %qr6, 24; and.b32 %qr10, %qr10, 15; cvt.rn.f16.u32 %qh3, %qr10;
    mov.b32 %qw3, {{%qh2, %qh3}}; fma.rn.f16x2 %qw3, %qw3, %qw4, %qw5;
    st.shared.v4.b32 [%rd25 + {smem_off}], {{%qw0, %qw1, %qw2, %qw3}};"#
    );
}

fn emit_q4k_deq_step(s: &mut String, k_expr: Option<&str>, stage_expr: Option<&str>, _lbl: &str) {
    if let Some(k_reg) = k_expr {
        let _ = writeln!(s, "    shr.u32 %qr0, {k_reg}, 3; and.b32 %qr1, {k_reg}, 7;");
    } else {
        s.push_str("    mov.u32 %qr0, 0; mov.u32 %qr1, 0;\n");
    }
    if let Some(st_reg) = stage_expr {
        let _ = writeln!(s, "    mul.wide.u32 %rd25, {st_reg}, 8192; add.u64 %rd25, %rd7, %rd25;");
    } else {
        s.push_str("    mov.u64 %rd25, %rd7;\n");
    }
    emit_q4k_prefetch_one_row(s, "%rd3", "pa");
    emit_q4k_prefetch_one_row(s, "%rd4", "pb");
    emit_q4k_unpack_one_row(s, "pa", 0);
    emit_q4k_unpack_one_row(s, "pb", 4096);
}

fn emit_gemm_q4_k_128x256(s: &mut String) {
    s.push_str(
        r#"
// =========================================================================
// FUSED Q4_K -> XOR-Swizzled SMEM + FULL-RATE FP16 Tensor Core GEMM (128x256x32)
// Eliminates dequant_q4_k_f16 kernel launch + 100 MB FP16 VRAM write + 5.9x W VRAM traffic!
// Block: (256, 1, 1) = 8 warps (2x4 -> 64x64 tile/warp, 64 .b32 accum regs, 48 KB SMEM)
// =========================================================================
.visible .entry gemm_q4_k_128x256_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sWq256[8192];   // 2 x 128 x 32 f16 (stage stride = 8192 B)
    .shared .align 16 .b16 sXq256[16384];  // 2 x 256 x 32 f16 (stage stride = 16384 B)

    .reg .u64 %rd<26>;
    .reg .u32 %r<32>;
    .reg .u32 %qr<12>;
    .reg .u32 %pa<6>;
    .reg .u32 %pb<6>;
    .reg .b32 %qw<6>;
    .reg .b16 %qh<4>;
    .reg .f32 %qf<5>;
    .reg .b32 %ba<16>;
    .reg .b32 %bb<8>;
    .reg .b32 %hc<64>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; // m0 = ctaid.x * 128
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 8; // n0 = ctaid.y * 256
"#,
    );

    for i in 0..64 {
        let _ = writeln!(s, "    mov.b32 %hc{i}, 0;");
    }

    s.push_str(
        r#"
    // Coalesced Q4_K loader: row_local = tid >> 2 (0..63), col4 = tid & 3 (0..3) -> 2 rows (+0, +64), 32B L2 sector coalesced!
    shr.u32 %r6, %r3, 2;
    and.b32 %r31, %r3, 3;
    sub.u32 %r9, %r1, 1;
    shr.u32 %r11, %r0, 8; mul.lo.u32 %r11, %r11, 144;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r11; add.u64 %rd3, %rd0, %rd3; // w_row0_ptr
    add.u32 %r10, %r4, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd4, %r10, %r11; add.u64 %rd4, %rd0, %rd4; // w_row64_ptr

    // Swizzled sWq256 dst (%rd7) for (row_local, chunk=col4); +64 rows = +4096 B!
    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3;
    xor.b32 %r8, %r31, %r11; shl.b32 %r8, %r8, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r8, %r12, %r8;
    cvt.u64.u32 %rd7, %r8; mov.u64 %rd12, sWq256; add.u64 %rd7, %rd12, %rd7;

    // X cp.async loader: row = tid >> 2 (0..63), chunk = tid & 3 (0..3), 4x cp.async
    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3;
    shl.b32 %r8, %r7, 4; cvt.u64.u32 %rd12, %r8;
    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd6, %r10, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd1, %rd6;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 128; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd18, %r10, %r0; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd18, %rd12; add.u64 %rd18, %rd1, %rd18;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 192; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd19, %r10, %r0; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd19, %rd12; add.u64 %rd19, %rd1, %rd19;

    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r7, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd8, %r11; mov.u64 %rd12, sXq256; add.u64 %rd8, %rd12, %rd8;

    // Warp / lane MMA pointers
    shr.u32 %r12, %r3, 5; and.b32 %r13, %r3, 31;
    shr.u32 %r14, %r12, 2; and.b32 %r15, %r12, 3;
    shr.u32 %r16, %r13, 2; and.b32 %r17, %r13, 3;

    and.b32 %r18, %r13, 15; shl.b32 %r19, %r14, 6; add.u32 %r18, %r19, %r18;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 4;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sWq256; add.u64 %rd9, %rd12, %rd9;
    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd12, %rd11;

    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 6; add.u32 %r18, %r18, %r19;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sXq256; add.u64 %rd10, %rd12, %rd10;
    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd22, %r22; add.u64 %rd22, %rd12, %rd22;

    // Prologue: prefetch X[K=0] asynchronously + dequant W[K=0] into stage 0!
    cp.async.cg.shared.global [%rd8],         [%rd5],  16;
    cp.async.cg.shared.global [%rd8 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd8 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd8 + 12288], [%rd19], 16;
    cp.async.commit_group;
"#,
    );
    emit_q4k_deq_step(s, None, None, "pro");

    s.push_str(
        r#"
    mov.u32 %r23, 0;
    shr.u32 %r24, %r0, 5;
    mov.u32 %r25, 0;

L_q4k_128x256_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_q4k_128x256_wait_last;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd18, %rd18, 64;
    add.u64 %rd19, %rd19, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 16384; add.u64 %rd15, %rd8, %rd13;
    cp.async.cg.shared.global [%rd15],         [%rd5],  16;
    cp.async.cg.shared.global [%rd15 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd15 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd15 + 12288], [%rd19], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    shr.u32 %qr0, %r26, 3; and.b32 %qr1, %r26, 7;
    mul.wide.u32 %rd14, %qr0, 144; add.u64 %rd14, %rd3, %rd14;
    ld.global.nc.v4.u32 {%pa0, %pa1, %pa2, %pa3}, [%rd14];
    shr.u32 %qr4, %qr1, 1; shl.b32 %qr4, %qr4, 5; add.u32 %qr4, %qr4, 16;
    shl.b32 %qr9, %r31, 3; add.u32 %qr4, %qr4, %qr9;
    cvt.u64.u32 %rd15, %qr4; add.u64 %rd15, %rd14, %rd15;
    ld.global.nc.v2.u32 {%pa4, %pa5}, [%rd15];
    mul.wide.u32 %rd14, %qr0, 144; add.u64 %rd14, %rd4, %rd14;
    ld.global.nc.v4.u32 {%pb0, %pb1, %pb2, %pb3}, [%rd14];
    cvt.u64.u32 %rd15, %qr4; add.u64 %rd15, %rd14, %rd15;
    ld.global.nc.v2.u32 {%pb4, %pb5}, [%rd15];
    bra L_q4k_128x256_compute;

L_q4k_128x256_wait_last:
    cp.async.wait_group 0;

L_q4k_128x256_compute:
    bar.sync 0;

    mul.wide.u32 %rd12, %r23, 8192;
    mul.wide.u32 %rd13, %r23, 16384;
"#,
    );

    for kh in 0..2 {
        let (a_base, b_base) = if kh == 0 {
            ("%rd9", "%rd10")
        } else {
            ("%rd11", "%rd22")
        };
        let _ = writeln!(s, "    add.u64 %rd16, {a_base}, %rd12;");
        let _ = writeln!(s, "    add.u64 %rd17, {b_base}, %rd13;");
        s.push_str(
            r#"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0,  %ba1,  %ba2,  %ba3},  [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4,  %ba5,  %ba6,  %ba7},  [%rd16 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba8,  %ba9,  %ba10, %ba11}, [%rd16 + 2048];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba12, %ba13, %ba14, %ba15}, [%rd16 + 3072];
"#,
        );
        for np in 0..4 {
            let cur = if np % 2 == 0 {
                ("%bb0", "%bb1", "%bb2", "%bb3")
            } else {
                ("%bb4", "%bb5", "%bb6", "%bb7")
            };
            if np + 1 < 4 {
                let nxt = if (np + 1) % 2 == 0 {
                    "%bb0, %bb1, %bb2, %bb3"
                } else {
                    "%bb4, %bb5, %bb6, %bb7"
                };
                let off = (np + 1) * 1024;
                let _ = writeln!(
                    s,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{nxt}}}, [%rd17 + {off}];"
                );
            }
            for sub in 0..2 {
                let ni = np * 2 + sub;
                let (b0, b1) = if sub == 0 { (cur.0, cur.1) } else { (cur.2, cur.3) };
                for m in 0..4 {
                    let hc0 = m * 16 + ni * 2;
                    let hc1 = hc0 + 1;
                    let a0 = m * 4;
                    let _ = writeln!(
                        s,
                        "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%hc{hc0},%hc{hc1}}}, {{%ba{a0},%ba{},%ba{},%ba{}}}, {{{b0},{b1}}}, {{%hc{hc0},%hc{hc1}}};",
                        a0 + 1, a0 + 2, a0 + 3
                    );
                }
            }
        }
    }

    s.push_str("    @!%p0 bra L_q4k_128x256_epi;\n");
    s.push_str("    mul.wide.u32 %rd25, %r27, 8192; add.u64 %rd25, %rd7, %rd25;\n");
    emit_q4k_unpack_one_row(s, "pa", 0);
    emit_q4k_unpack_one_row(s, "pb", 4096);
    s.push_str(
        r#"    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    bra L_q4k_128x256_loop;

L_q4k_128x256_epi:
    shl.b32 %r28, %r14, 6; add.u32 %r28, %r28, %r16; add.u32 %r28, %r28, %r4;
    shl.b32 %r22, %r15, 6; shl.b32 %r23, %r17, 1; add.u32 %r22, %r22, %r23; add.u32 %r22, %r22, %r5;
    add.u32 %r23, %r22, 1;

    cvt.u64.u32 %rd16, %r28; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd2, %rd16;
    add.u64 %rd17, %rd16, 32;
    add.u64 %rd18, %rd16, 64;
    add.u64 %rd19, %rd16, 96;
    add.u64 %rd20, %rd16, 128;
    add.u64 %rd21, %rd16, 160;
    add.u64 %rd23, %rd16, 192;
    add.u64 %rd24, %rd16, 224;

    setp.lt.u32 %p0, %r28, %r1;
    add.u32 %r29, %r28, 8;  setp.lt.u32 %p1, %r29, %r1;
    add.u32 %r29, %r28, 16; setp.lt.u32 %p2, %r29, %r1;
    add.u32 %r29, %r28, 24; setp.lt.u32 %p3, %r29, %r1;
    add.u32 %r29, %r28, 32; setp.lt.u32 %p7, %r29, %r1;
    add.u32 %r29, %r28, 40; setp.lt.u32 %p8, %r29, %r1;
    add.u32 %r29, %r28, 48; setp.lt.u32 %p9, %r29, %r1;
    add.u32 %r30, %r28, 56;
"#,
    );

    let row_meta = [
        ("%p0", "%rd16", 0usize),
        ("%p1", "%rd17", 1),
        ("%p2", "%rd18", 16),
        ("%p3", "%rd19", 17),
        ("%p7", "%rd20", 32),
        ("%p8", "%rd21", 33),
        ("%p9", "%rd23", 48),
    ];
    for ni in 0..8 {
        if ni > 0 {
            s.push_str("    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;\n");
        }
        s.push_str("    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;\n");
        s.push_str("    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2; mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;\n");
        let h_base = ni * 2;
        for &(pr, rd, h_off) in &row_meta {
            let hc = h_base + h_off;
            let _ = writeln!(s, "    mov.b32 {{%eh0, %eh1}}, %hc{hc}; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p4; @%p6 add.u64 %rd14, {rd}, %rd12; @%p6 st.global.f32 [%rd14], %ef0;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p5; @%p6 add.u64 %rd14, {rd}, %rd13; @%p6 st.global.f32 [%rd14], %ef1;");
        }
        let hc_last = h_base + 49;
        let _ = writeln!(s, "    mov.b32 {{%eh0, %eh1}}, %hc{hc_last}; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;");
        s.push_str("    setp.lt.u32 %p6, %r30, %r1; and.pred %p6, %p6, %p4; @%p6 add.u64 %rd14, %rd24, %rd12; @%p6 st.global.f32 [%rd14], %ef0;\n");
        s.push_str("    setp.lt.u32 %p6, %r30, %r1; and.pred %p6, %p6, %p5; @%p6 add.u64 %rd14, %rd24, %rd13; @%p6 st.global.f32 [%rd14], %ef1;\n");
    }

    s.push_str("    ret;\n}\n");
}

fn emit_q4k_deq_step_64(s: &mut String, k_expr: Option<&str>, stage_expr: Option<&str>, _lbl: &str) {
    if let Some(k_reg) = k_expr {
        let _ = writeln!(s, "    shr.u32 %qr0, {k_reg}, 3; and.b32 %qr1, {k_reg}, 7;");
    } else {
        s.push_str("    mov.u32 %qr0, 0; mov.u32 %qr1, 0;\n");
    }
    if let Some(st_reg) = stage_expr {
        let _ = writeln!(s, "    mul.wide.u32 %rd25, {st_reg}, 4096; add.u64 %rd25, %rd7, %rd25;");
    } else {
        s.push_str("    mov.u64 %rd25, %rd7;\n");
    }
    emit_q4k_prefetch_one_row(s, "%rd3", "pa");
    emit_q4k_unpack_one_row(s, "pa", 0);
}

fn emit_gemm_q4_k_64x256(s: &mut String) {
    s.push_str(
        r#"
// =========================================================================
// FUSED Q4_K -> XOR-Swizzled SMEM + FULL-RATE FP16 Tensor Core GEMM (64x256x32)
// 1 row/thread Q4_K coalesced loader (2x faster dequant!), 256-token W reuse,
// 40 KB SMEM (2 CTAs/SM!), 32 .b32 accum regs (zero spills!), double-buffered %bb<8>!
// =========================================================================
.visible .entry gemm_q4_k_64x256_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sWq64[4096];   // 2 x 64 x 32 f16 (stage stride = 4096 B, 8 KB)
    .shared .align 16 .b16 sXq64[16384];  // 2 x 256 x 32 f16 (stage stride = 16384 B, 32 KB)

    .reg .u64 %rd<26>;
    .reg .u32 %r<32>;
    .reg .u32 %qr<12>;
    .reg .u32 %pa<6>;
    .reg .b32 %qw<6>;
    .reg .b16 %qh<4>;
    .reg .f32 %qf<5>;
    .reg .b32 %ba<8>;
    .reg .b32 %bb<8>;
    .reg .b32 %hc<32>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6; // m0 = ctaid.x * 64
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 8; // n0 = ctaid.y * 256
"#,
    );

    for i in 0..32 {
        let _ = writeln!(s, "    mov.b32 %hc{i}, 0;");
    }

    s.push_str(
        r#"
    // Coalesced Q4_K loader: row_local = tid >> 2 (0..63), col4 = tid & 3 (0..3) -> ONLY 1 row/thread!
    shr.u32 %r6, %r3, 2;
    and.b32 %r31, %r3, 3;
    sub.u32 %r9, %r1, 1;
    shr.u32 %r11, %r0, 8; mul.lo.u32 %r11, %r11, 144;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r11; add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3;
    xor.b32 %r8, %r31, %r11; shl.b32 %r8, %r8, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r8, %r12, %r8;
    cvt.u64.u32 %rd7, %r8; mov.u64 %rd12, sWq64; add.u64 %rd7, %rd12, %rd7;

    // X cp.async loader: row = tid >> 2 (0..63), chunk = tid & 3 (0..3), 4x cp.async (+0, +64, +128, +192)
    shl.b32 %r8, %r31, 4; cvt.u64.u32 %rd12, %r8;
    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd6, %r10, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd1, %rd6;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 128; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd18, %r10, %r0; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd18, %rd12; add.u64 %rd18, %rd1, %rd18;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 192; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd19, %r10, %r0; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd19, %rd12; add.u64 %rd19, %rd1, %rd19;

    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r31, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd8, %r11; mov.u64 %rd12, sXq64; add.u64 %rd8, %rd12, %rd8;

    // 8 warps = 2x4 (wm = warp >> 2 in 0..1 -> 32 M-rows/warp; wn = warp & 3 in 0..3 -> 64 N-cols/warp)
    shr.u32 %r12, %r3, 5; and.b32 %r13, %r3, 31;
    shr.u32 %r14, %r12, 2; and.b32 %r15, %r12, 3;
    shr.u32 %r16, %r13, 2; and.b32 %r17, %r13, 3;

    // A ldmatrix.x4 pointers (wm*32 + (lane&15); +16 rows = +1024 B)
    and.b32 %r18, %r13, 15; shl.b32 %r19, %r14, 5; add.u32 %r18, %r19, %r18;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 4;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sWq64; add.u64 %rd9, %rd12, %rd9;
    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd12, %rd11;

    // B ldmatrix.x4 pointers (wn*64 + ((lane>>4)<<3) + (lane&7); +16/+32/+48 = +1024/+2048/+3072 B)
    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 6; add.u32 %r18, %r18, %r19;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sXq64; add.u64 %rd10, %rd12, %rd10;
    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd22, %r22; add.u64 %rd22, %rd12, %rd22;

    // Prologue: prefetch X[K=0] + dequant W[K=0] into stage 0
    cp.async.cg.shared.global [%rd8],         [%rd5],  16;
    cp.async.cg.shared.global [%rd8 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd8 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd8 + 12288], [%rd19], 16;
    cp.async.commit_group;
"#,
    );
    emit_q4k_deq_step_64(s, None, None, "p64");

    s.push_str(
        r#"
    mov.u32 %r23, 0;
    shr.u32 %r24, %r0, 5;
    mov.u32 %r25, 0;

L_q4k_64x256_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_q4k_64x256_wait_last;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd18, %rd18, 64;
    add.u64 %rd19, %rd19, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 16384; add.u64 %rd15, %rd8, %rd13;
    cp.async.cg.shared.global [%rd15],         [%rd5],  16;
    cp.async.cg.shared.global [%rd15 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd15 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd15 + 12288], [%rd19], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    shr.u32 %qr0, %r26, 3; and.b32 %qr1, %r26, 7;
    mul.wide.u32 %rd14, %qr0, 144; add.u64 %rd14, %rd3, %rd14;
    ld.global.nc.v4.u32 {%pa0, %pa1, %pa2, %pa3}, [%rd14];
    shr.u32 %qr4, %qr1, 1; shl.b32 %qr4, %qr4, 5; add.u32 %qr4, %qr4, 16;
    shl.b32 %qr9, %r31, 3; add.u32 %qr4, %qr4, %qr9;
    cvt.u64.u32 %rd15, %qr4; add.u64 %rd15, %rd14, %rd15;
    ld.global.nc.v2.u32 {%pa4, %pa5}, [%rd15];
    bra L_q4k_64x256_compute;

L_q4k_64x256_wait_last:
    cp.async.wait_group 0;

L_q4k_64x256_compute:
    bar.sync 0;

    mul.wide.u32 %rd12, %r23, 4096;
    mul.wide.u32 %rd13, %r23, 16384;
    add.u64 %rd16, %rd9,  %rd12;
    add.u64 %rd17, %rd10, %rd13;

    // === K-half 0 (k = 0..15): double-buffered %bb<8> ldmatrix pipelining ===
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd16 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc16,%hc17}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc16,%hc17};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3},   {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc18,%hc19}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc18,%hc19};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5},   {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc20,%hc21}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc20,%hc21};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7},   {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc22,%hc23}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc22,%hc23};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc24,%hc25}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc24,%hc25};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc10,%hc11};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc26,%hc27}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc26,%hc27};

    add.u64 %rd16, %rd11, %rd12;
    add.u64 %rd17, %rd22, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc28,%hc29}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc28,%hc29};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc14,%hc15};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc30,%hc31}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc30,%hc31};

    // === K-half 1 (k = 16..31) ===
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd16 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc16,%hc17}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc16,%hc17};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3},   {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc18,%hc19}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc18,%hc19};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5},   {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc20,%hc21}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc20,%hc21};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7},   {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc22,%hc23}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc22,%hc23};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc24,%hc25}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc24,%hc25};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc10,%hc11};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc26,%hc27}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc26,%hc27};

    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc28,%hc29}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc28,%hc29};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc14,%hc15};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc30,%hc31}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc30,%hc31};

    @!%p0 bra L_q4k_64x256_epi;
"#,
    );
    s.push_str("    mul.wide.u32 %rd25, %r27, 4096; add.u64 %rd25, %rd7, %rd25;\n");
    emit_q4k_unpack_one_row(s, "pa", 0);
    s.push_str(
        r#"    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    bra L_q4k_64x256_loop;

L_q4k_64x256_epi:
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
"#,
    );

    let row_meta = [
        ("%p0", "%rd18", 0usize),
        ("%p1", "%rd19", 1),
        ("%p2", "%rd20", 16),
        ("%p3", "%rd21", 17),
    ];
    for ni in 0..8 {
        if ni > 0 {
            s.push_str("    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;\n");
        }
        s.push_str("    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;\n");
        s.push_str("    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2; mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;\n");
        let h_base = ni * 2;
        for &(pr, rd, h_off) in &row_meta {
            let hc = h_base + h_off;
            let _ = writeln!(s, "    mov.b32 {{%eh0, %eh1}}, %hc{hc}; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p4; @%p6 add.u64 %rd14, {rd}, %rd12; @%p6 st.global.f32 [%rd14], %ef0;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p5; @%p6 add.u64 %rd14, {rd}, %rd13; @%p6 st.global.f32 [%rd14], %ef1;");
        }
    }

    s.push_str("    ret;\n}\n");
}

fn emit_q6k_prefetch_64(s: &mut String, k_expr: Option<&str>) {
    if let Some(k_reg) = k_expr {
        let _ = writeln!(s, "    shr.u32 %qr0, {k_reg}, 3; and.b32 %qr1, {k_reg}, 7;");
    } else {
        s.push_str("    mov.u32 %qr0, 0; mov.u32 %qr1, 0;\n");
    }
    s.push_str(
        r#"    mul.wide.u32 %rd14, %qr0, 210; add.u64 %rd14, %rd3, %rd14;
    ld.global.nc.b16 %pqd0, [%rd14 + 208];
    shr.u32 %qr2, %qr1, 2;
    and.b32 %qr3, %qr1, 3;
    shl.b32 %qr4, %qr2, 3; shl.b32 %qr5, %qr3, 1; add.u32 %qr4, %qr4, %qr5;
    shr.u32 %qr5, %r31, 1; add.u32 %qr4, %qr4, %qr5; add.u32 %qr4, %qr4, 192;
    cvt.u64.u32 %rd15, %qr4; add.u64 %rd15, %rd14, %rd15;
    ld.global.nc.s8 %qs0, [%rd15];
    shl.b32 %qr4, %qr2, 6; and.b32 %qr5, %qr3, 1; shl.b32 %qr5, %qr5, 5; add.u32 %qr4, %qr4, %qr5;
    shl.b32 %qr5, %r31, 3; add.u32 %qr4, %qr4, %qr5;
    cvt.u64.u32 %rd15, %qr4; add.u64 %rd15, %rd14, %rd15;
    shl.b32 %qr4, %qr2, 5; add.u32 %qr4, %qr4, %qr5; add.u32 %qr4, %qr4, 128;
    cvt.u64.u32 %rd24, %qr4; add.u64 %rd24, %rd14, %rd24;
    ld.global.nc.u16 %pql0, [%rd15];     ld.global.nc.u16 %pqh0, [%rd24];
    ld.global.nc.u16 %pql1, [%rd15 + 2]; ld.global.nc.u16 %pqh1, [%rd24 + 2];
    ld.global.nc.u16 %pql2, [%rd15 + 4]; ld.global.nc.u16 %pqh2, [%rd24 + 4];
    ld.global.nc.u16 %pql3, [%rd15 + 6]; ld.global.nc.u16 %pqh3, [%rd24 + 6];
"#,
    );
}

fn emit_q6k_unpack_64(s: &mut String, stage_expr: Option<&str>) {
    if let Some(st_reg) = stage_expr {
        let _ = writeln!(s, "    mul.wide.u32 %rd25, {st_reg}, 4096; add.u64 %rd25, %rd7, %rd25;");
    } else {
        s.push_str("    mov.u64 %rd25, %rd7;\n");
    }
    s.push_str(
        r#"    cvt.f32.f16 %qf0, %pqd0;
    cvt.rn.f32.s32 %qf1, %qs0; mul.f32 %qf1, %qf0, %qf1;
    cvt.rn.f16.f32 %qh0, %qf1; mov.b32 %qw4, {%qh0, %qh0};
    shr.u32 %qr8, %qr3, 1; shl.b32 %qr8, %qr8, 2;
    shl.b32 %qr9, %qr3, 1;
"#,
    );
    for pair in 0..4u32 {
        let _ = writeln!(
            s,
            r#"    shr.u32 %qr7, %pql{pair}, %qr8; and.b32 %qr7, %qr7, 15; shr.u32 %qr10, %pqh{pair}, %qr9; and.b32 %qr10, %qr10, 3; shl.b32 %qr10, %qr10, 4; or.b32 %qr7, %qr7, %qr10; sub.s32 %qs1, %qr7, 32; cvt.rn.f16.s32 %qh2, %qs1;
    shr.u32 %qr5, %pql{pair}, 8; shr.u32 %qr6, %pqh{pair}, 8;
    shr.u32 %qr7, %qr5, %qr8; and.b32 %qr7, %qr7, 15; shr.u32 %qr10, %qr6, %qr9; and.b32 %qr10, %qr10, 3; shl.b32 %qr10, %qr10, 4; or.b32 %qr7, %qr7, %qr10; sub.s32 %qs1, %qr7, 32; cvt.rn.f16.s32 %qh3, %qs1;
    mov.b32 %qw{pair}, {{%qh2, %qh3}}; mul.rn.f16x2 %qw{pair}, %qw{pair}, %qw4;"#
        );
    }
    s.push_str("    st.shared.v4.b32 [%rd25], {%qw0, %qw1, %qw2, %qw3};\n");
}

fn emit_q6k_deq_step_64(s: &mut String, k_expr: Option<&str>, stage_expr: Option<&str>) {
    emit_q6k_prefetch_64(s, k_expr);
    emit_q6k_unpack_64(s, stage_expr);
}

fn emit_gemm_q6_k_64x256(s: &mut String) {
    s.push_str(
        r#"
// =========================================================================
// FUSED Q6_K -> XOR-Swizzled SMEM + FULL-RATE FP16 Tensor Core GEMM (64x256x32)
// Eliminates dequant_q6_k_f16 + 1.41 GB FP16 VRAM traffic on Q6_K down projections!
// =========================================================================
.visible .entry gemm_q6_k_64x256_mma(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_inn,
    .param .u32 p_out,
    .param .u32 p_batch
) {
    .shared .align 16 .b16 sW6k64[4096];   // 2 x 64 x 32 f16 (stage stride = 4096 B, 8 KB)
    .shared .align 16 .b16 sX6k64[16384];  // 2 x 256 x 32 f16 (stage stride = 16384 B, 32 KB)

    .reg .u64 %rd<26>;
    .reg .u32 %r<32>;
    .reg .u32 %qr<12>;
    .reg .u32 %pql<4>;
    .reg .u32 %pqh<4>;
    .reg .b16 %pqd<1>;
    .reg .s32 %qs<2>;
    .reg .b32 %qw<6>;
    .reg .b16 %qh<4>;
    .reg .f32 %qf<3>;
    .reg .b32 %ba<8>;
    .reg .b32 %bb<8>;
    .reg .b32 %hc<32>;
    .reg .b16 %eh<2>;
    .reg .f32 %ef<2>;
    .reg .pred %p<11>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_inn];
    ld.param.u32 %r1, [p_out];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 8;
"#,
    );

    for i in 0..32 {
        let _ = writeln!(s, "    mov.b32 %hc{i}, 0;");
    }

    s.push_str(
        r#"
    shr.u32 %r6, %r3, 2;
    and.b32 %r31, %r3, 3;
    sub.u32 %r9, %r1, 1;
    shr.u32 %r11, %r0, 8; mul.lo.u32 %r11, %r11, 210;
    add.u32 %r10, %r4, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd3, %r10, %r11; add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3;
    xor.b32 %r8, %r31, %r11; shl.b32 %r8, %r8, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r8, %r12, %r8;
    cvt.u64.u32 %rd7, %r8; mov.u64 %rd12, sW6k64; add.u64 %rd7, %rd12, %rd7;

    shl.b32 %r8, %r31, 4; cvt.u64.u32 %rd12, %r8;
    sub.u32 %r9, %r2, 1;
    add.u32 %r10, %r5, %r6; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 64; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd6, %r10, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd1, %rd6;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 128; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd18, %r10, %r0; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd18, %rd12; add.u64 %rd18, %rd1, %rd18;
    add.u32 %r10, %r5, %r6; add.u32 %r10, %r10, 192; min.u32 %r10, %r10, %r9;
    mul.wide.u32 %rd19, %r10, %r0; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd19, %rd12; add.u64 %rd19, %rd1, %rd19;

    shr.u32 %r11, %r6, 1; and.b32 %r11, %r11, 3; xor.b32 %r11, %r31, %r11; shl.b32 %r11, %r11, 4;
    shl.b32 %r12, %r6, 6; add.u32 %r11, %r12, %r11;
    cvt.u64.u32 %rd8, %r11; mov.u64 %rd12, sX6k64; add.u64 %rd8, %rd12, %rd8;

    shr.u32 %r12, %r3, 5; and.b32 %r13, %r3, 31;
    shr.u32 %r14, %r12, 2; and.b32 %r15, %r12, 3;
    shr.u32 %r16, %r13, 2; and.b32 %r17, %r13, 3;

    and.b32 %r18, %r13, 15; shl.b32 %r19, %r14, 5; add.u32 %r18, %r19, %r18;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 4;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd9, %r22; mov.u64 %rd12, sW6k64; add.u64 %rd9, %rd12, %rd9;
    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd12, %rd11;

    shr.u32 %r18, %r13, 4; shl.b32 %r18, %r18, 3;
    and.b32 %r19, %r13, 7; add.u32 %r18, %r18, %r19;
    shl.b32 %r19, %r15, 6; add.u32 %r18, %r18, %r19;
    shr.u32 %r20, %r18, 1; and.b32 %r20, %r20, 3;
    shr.u32 %r21, %r13, 3; and.b32 %r21, %r21, 1;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4;
    shl.b32 %r19, %r18, 6; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd10, %r22; mov.u64 %rd12, sX6k64; add.u64 %rd10, %rd12, %rd10;
    add.u32 %r21, %r21, 2;
    xor.b32 %r22, %r21, %r20; shl.b32 %r22, %r22, 4; add.u32 %r22, %r19, %r22;
    cvt.u64.u32 %rd22, %r22; add.u64 %rd22, %rd12, %rd22;

    cp.async.cg.shared.global [%rd8],         [%rd5],  16;
    cp.async.cg.shared.global [%rd8 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd8 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd8 + 12288], [%rd19], 16;
    cp.async.commit_group;
"#,
    );
    emit_q6k_deq_step_64(s, None, None);

    s.push_str(
        r#"
    mov.u32 %r23, 0;
    shr.u32 %r24, %r0, 5;
    mov.u32 %r25, 0;

L_q6k_64x256_loop:
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p0, %r26, %r24;

    @!%p0 bra L_q6k_64x256_wait_last;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd18, %rd18, 64;
    add.u64 %rd19, %rd19, 64;
    xor.b32 %r27, %r23, 1;
    mul.wide.u32 %rd13, %r27, 16384; add.u64 %rd15, %rd8, %rd13;
    cp.async.cg.shared.global [%rd15],         [%rd5],  16;
    cp.async.cg.shared.global [%rd15 + 4096],  [%rd6],  16;
    cp.async.cg.shared.global [%rd15 + 8192],  [%rd18], 16;
    cp.async.cg.shared.global [%rd15 + 12288], [%rd19], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
"#,
    );
    emit_q6k_prefetch_64(s, Some("%r26"));
    s.push_str(
        r#"    bra L_q6k_64x256_compute;

L_q6k_64x256_wait_last:
    cp.async.wait_group 0;

L_q6k_64x256_compute:
    bar.sync 0;

    mul.wide.u32 %rd12, %r23, 4096;
    mul.wide.u32 %rd13, %r23, 16384;
    add.u64 %rd16, %rd9,  %rd12;
    add.u64 %rd17, %rd10, %rd13;

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd16 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc16,%hc17}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc16,%hc17};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3},   {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc18,%hc19}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc18,%hc19};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5},   {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc20,%hc21}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc20,%hc21};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7},   {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc22,%hc23}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc22,%hc23};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc24,%hc25}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc24,%hc25};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc10,%hc11};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc26,%hc27}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc26,%hc27};

    add.u64 %rd16, %rd11, %rd12;
    add.u64 %rd17, %rd22, %rd13;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc28,%hc29}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc28,%hc29};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc14,%hc15};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc30,%hc31}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc30,%hc31};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba0, %ba1, %ba2, %ba3}, [%rd16];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ba4, %ba5, %ba6, %ba7}, [%rd16 + 1024];

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc0,%hc1},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc0,%hc1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc16,%hc17}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc16,%hc17};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc2,%hc3},   {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc2,%hc3};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc18,%hc19}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc18,%hc19};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb0, %bb1, %bb2, %bb3}, [%rd17 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc4,%hc5},   {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc4,%hc5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc20,%hc21}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc20,%hc21};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc6,%hc7},   {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc6,%hc7};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc22,%hc23}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc22,%hc23};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bb4, %bb5, %bb6, %bb7}, [%rd17 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc8,%hc9},   {%ba0,%ba1,%ba2,%ba3}, {%bb0,%bb1}, {%hc8,%hc9};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc24,%hc25}, {%ba4,%ba5,%ba6,%ba7}, {%bb0,%bb1}, {%hc24,%hc25};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc10,%hc11}, {%ba0,%ba1,%ba2,%ba3}, {%bb2,%bb3}, {%hc10,%hc11};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc26,%hc27}, {%ba4,%ba5,%ba6,%ba7}, {%bb2,%bb3}, {%hc26,%hc27};

    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc12,%hc13}, {%ba0,%ba1,%ba2,%ba3}, {%bb4,%bb5}, {%hc12,%hc13};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc28,%hc29}, {%ba4,%ba5,%ba6,%ba7}, {%bb4,%bb5}, {%hc28,%hc29};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc14,%hc15}, {%ba0,%ba1,%ba2,%ba3}, {%bb6,%bb7}, {%hc14,%hc15};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%hc30,%hc31}, {%ba4,%ba5,%ba6,%ba7}, {%bb6,%bb7}, {%hc30,%hc31};

    @!%p0 bra L_q6k_64x256_epi;
"#,
    );
    emit_q6k_unpack_64(s, Some("%r27"));
    s.push_str(
        r#"    xor.b32 %r23, %r23, 1;
    mov.u32 %r25, %r26;
    bra L_q6k_64x256_loop;

L_q6k_64x256_epi:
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
"#,
    );

    let row_meta = [
        ("%p0", "%rd18", 0usize),
        ("%p1", "%rd19", 1),
        ("%p2", "%rd20", 16),
        ("%p3", "%rd21", 17),
    ];
    for ni in 0..8 {
        if ni > 0 {
            s.push_str("    add.u32 %r22, %r22, 8; add.u32 %r23, %r23, 8;\n");
        }
        s.push_str("    setp.lt.u32 %p4, %r22, %r2; setp.lt.u32 %p5, %r23, %r2;\n");
        s.push_str("    mul.wide.u32 %rd12, %r22, %r1; shl.b64 %rd12, %rd12, 2; mul.wide.u32 %rd13, %r23, %r1; shl.b64 %rd13, %rd13, 2;\n");
        let h_base = ni * 2;
        for &(pr, rd, h_off) in &row_meta {
            let hc = h_base + h_off;
            let _ = writeln!(s, "    mov.b32 {{%eh0, %eh1}}, %hc{hc}; cvt.f32.f16 %ef0, %eh0; cvt.f32.f16 %ef1, %eh1;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p4; @%p6 add.u64 %rd14, {rd}, %rd12; @%p6 st.global.f32 [%rd14], %ef0;");
            let _ = writeln!(s, "    and.pred %p6, {pr}, %p5; @%p6 add.u64 %rd14, {rd}, %rd13; @%p6 st.global.f32 [%rd14], %ef1;");
        }
    }

    s.push_str("    ret;\n}\n");
}
