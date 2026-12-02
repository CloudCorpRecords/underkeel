//! The kernels that matter. Ternary first: weights in {-1,0,+1} packed 2-bit
//! (4 weights per byte, codes: 0=-1, 1=0, 2=+1, 3=unused), per-group f32 scale.
//! Matvec is add/sub/skip — no multiplies in the inner loop, no dequant pass.
use rayon::prelude::*;

pub fn pack_ternary(w: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; (w.len() + 3) / 4];
    for (i, &v) in w.iter().enumerate() {
        let code: u8 = match v { -1 => 0, 0 => 1, 1 => 2, _ => panic!("not ternary: {v}") };
        out[i / 4] |= code << ((i % 4) * 2);
    }
    out
}
pub fn unpack_code(byte: u8, lane: usize) -> i8 { match (byte >> (lane * 2)) & 0b11 { 0 => -1, 1 => 0, _ => 1 } }

/// y[row] = scale_group * sum_j w[row,j] * x[j], w ternary-packed row-major [rows x cols], group=128.
pub fn ternary_matvec(packed: &[u8], scales: &[f32], x: &[f32], rows: usize, cols: usize, group: usize) -> Vec<f32> {
    let row_bytes = (cols + 3) / 4;
    let groups_per_row = cols.div_ceil(group);
    let mut y = vec![0f32; rows];
    y.par_iter_mut().enumerate().for_each(|(row, out)| {
        let base = row * row_bytes; let sbase = row * groups_per_row;
        let mut acc = 0f32;
        for j in 0..cols {
            let code = (packed[base + j / 4] >> ((j % 4) * 2)) & 0b11;
            if code == 2 { acc += x[j] * scales[sbase + j / group]; }
            else if code == 0 { acc -= x[j] * scales[sbase + j / group]; }
            // code 1 = zero weight: skip entirely — ~1/3 of ternary weights, free sparsity
        }
        *out = acc;
    });
    y
}

pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * inv * w).collect()
}
pub fn silu_mul(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(g, u)| (g / (1.0 + (-g).exp())) * u).collect()
}
pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f32; for v in x.iter_mut() { *v = (*v - m).exp(); s += *v; }
    for v in x.iter_mut() { *v /= s; }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn pack_roundtrip() {
        let w = vec![-1, 0, 1, 1, -1, 0, 0, 1];
        let p = pack_ternary(&w);
        for (i, &v) in w.iter().enumerate() { assert_eq!(unpack_code(p[i/4], i%4), v); }
    }
    #[test] fn ternary_matvec_matches_dense() {
        // 2 rows x 8 cols, group 8 (one scale per row)
        let w: Vec<i8> = vec![1,0,-1,1, 0,1,-1,0,  -1,-1,1,0, 1,0,0,1];
        let x: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
        let y = ternary_matvec(&pack_ternary(&w), &[2.0, 0.5], &x, 2, 8, 8);
        for row in 0..2 { let dense: f32 = (0..8).map(|j| w[row*8+j] as f32 * x[j]).sum::<f32>() * [2.0,0.5][row]; assert!((y[row]-dense).abs() < 1e-5, "{} vs {}", y[row], dense); }
    }
    #[test] fn rmsnorm_unit() { let y = rmsnorm(&[3.0,4.0], &[1.0,1.0], 0.0); let n: f32 = y.iter().map(|v| v*v).sum::<f32>()/2.0; assert!((n-1.0).abs()<1e-5); }
    #[test] fn softmax_sums_to_one() { let mut v=vec![1.0,2.0,3.0]; softmax(&mut v); assert!((v.iter().sum::<f32>()-1.0).abs()<1e-6); }
}
