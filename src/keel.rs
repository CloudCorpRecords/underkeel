//! Keel — the Underkeel kernel language, v0 (see KEEL.md).
//!
//! A Keel program is a validated chain of stages with static shapes and
//! quantization as part of the program, not runtime flags. A program
//! lowers to ONE specialized Metal kernel (shapes and group size baked
//! in as literals) and has a CPU reference interpreter built on
//! `kernels.rs`, so every fused kernel can be gated against the
//! unfused composition before it ever touches the GPU.
//!
//! Packing convention is the existing one from `kernels.rs`: ternary
//! weights in {-1, 0, +1} as 2-bit codes (0=-1, 1=0, 2=+1), 4 per
//! byte, row-major [rows x cols], per-group f32 scale, group=128
//! unless a program says otherwise.
use crate::kernels;
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub enum KeelError {
    EmptyProgram,
    BadStageOrder(String),
    BadGroup(usize),
    BadEps(f32),
    MissingInput(&'static str),
    ShapeMismatch(String),
}

impl std::fmt::Display for KeelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KeelError::EmptyProgram => write!(f, "keel: program has no stages"),
            KeelError::BadStageOrder(m) => write!(f, "keel: bad stage order: {m}"),
            KeelError::BadGroup(g) => write!(f, "keel: group size must be >= 1, got {g}"),
            KeelError::BadEps(e) => write!(f, "keel: rmsnorm eps must be > 0, got {e}"),
            KeelError::MissingInput(n) => write!(f, "keel: missing input {n}"),
            KeelError::ShapeMismatch(m) => write!(f, "keel: shape mismatch: {m}"),
        }
    }
}
impl std::error::Error for KeelError {}

/// One stage of a Keel program. The chain is the language: order is
/// meaning, and the builder rejects chains that cannot lower.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stage {
    /// Fused RMSNorm over the input vector. If present it must be first.
    RmsNorm { eps: f32 },
    /// Single ternary matvec: y = W x, W packed 2-bit, per-group scale.
    TernaryMatVec { group: usize },
    /// Gate and up ternary matvecs in one pass over the input:
    /// the Bonsai MLP pair that feeds SiluMul.
    DualTernaryMatVec { group: usize },
    /// GGUF Q4_0 matvec: y = W x, W in raw GGUF block layout
    /// (18 bytes per 32 elements: f16 scale, then 16 nibble bytes;
    /// element i is the low nibble of byte i, element i+16 the
    /// high nibble, value = nibble - 8). The format fixes the
    /// block size at 32, so there is no group parameter. This is
    /// the Gemma weight format — the stage that lets a Keel
    /// program express Gemma's dominant kernel at all.
    Q4MatVec,
    /// GGUF Q6_K matvec: y = W x (+ optional softcap), W in raw GGUF
    /// block_q6_K layout (210 bytes per 256 elements).
    Q6KMatVec,
    /// GGUF Q4_K matvec: y = W x, W in raw GGUF block_q4_K layout
    /// (144 bytes per 256 elements: f16 d, f16 dmin, 12B packed 6-bit
    /// scales/mins, 128B 4-bit nibbles).
    Q4KMatVec,
    /// GGUF Q5_K matvec: y = W x, W in raw GGUF block_q5_K layout
    /// (176 bytes per 256 elements: f16 d, f16 dmin, 12B scales, 32B qh, 128B qs).
    Q5KMatVec,
    /// GGUF Q8_0 matvec: y = W x, W in raw GGUF block_q8_0 layout
    /// (34 bytes per 32 elements: f16 d, 32 int8 quants).
    Q8_0MatVec,
    /// GGUF Q2_K matvec: y = W x, W in raw GGUF block_q2_K layout
    /// (84 bytes per 256 elements: 16 packed scale/min bytes, 64
    /// 2-bit quant bytes, f16 d, f16 dmin). The low-bit K-quant
    /// format (expert stacks in Q2_K-class files).
    Q2KMatVec,
    /// GGUF MXFP4 matvec: y = W x, W in raw GGUF block_mxfp4 layout
    /// (17 bytes per 32 elements: 1 E8M0 scale byte, then 16 packed
    /// FP4 nibble bytes; elements 0..15 are the low nibbles, elements
    /// 16..31 the high nibbles; value = kvalues_fp4[nib] * 2^(e-128)).
    /// The gpt-oss expert format.
    Mxfp4MatVec,
    /// GGUF F16 matvec: y = W x, W in raw IEEE-754 half row-major layout (2 bytes/elem).
    F16MatVec,
    /// GGUF BF16 matvec: y = W x, W in raw bfloat16 row-major layout (2 bytes/elem).
    BF16MatVec,
    /// Dense f32 matvec: y = W x, W in plain row-major f32 layout.
    /// The weight class for the small dense matrices that recur
    /// across archs (low-rank projections, gates, mixers) where the
    /// model stores f32 directly. No block structure, so there is
    /// no group parameter.
    F32MatVec,
    /// Grouped RMSNorm over the input vector: the vector is read
    /// as `streams` independent segments of equal width, and each
    /// segment is RMS-normed with its own slice of the gamma
    /// vector. This is the multi-stream residual layout (hyper-
    /// connection style wide streams, grouped heads, per-stream
    /// PLE norms): the stream count is a program parameter, the
    /// segment width comes from the shape. If present it must be
    /// first, like RmsNorm. Today it lowers only through the f32
    /// runner (the dense-weight chains it exists for); the builder
    /// rejects pairing it with a quantized matvec stage.
    GroupedRmsNorm { eps: f32, streams: usize },
    /// y = silu(gate) * up. Only legal directly after DualTernaryMatVec.
    SiluMul,
}

#[derive(Debug, Default)]
pub struct KernelBuilder {
    name: String,
    stages: Vec<Stage>,
}

impl KernelBuilder {
    pub fn new(name: &str) -> Self {
        KernelBuilder { name: name.to_string(), stages: Vec::new() }
    }
    pub fn stage(mut self, s: Stage) -> Self {
        self.stages.push(s);
        self
    }
    pub fn build(self) -> Result<KernelProgram, KeelError> {
        if self.stages.is_empty() {
            return Err(KeelError::EmptyProgram);
        }
        for (i, s) in self.stages.iter().enumerate() {
            match *s {
                Stage::RmsNorm { eps } => {
                    if eps <= 0.0 {
                        return Err(KeelError::BadEps(eps));
                    }
                    if i != 0 {
                        return Err(KeelError::BadStageOrder(
                            "RmsNorm must be the first stage".into(),
                        ));
                    }
                }
                Stage::TernaryMatVec { group } | Stage::DualTernaryMatVec { group } => {
                    if group == 0 {
                        return Err(KeelError::BadGroup(group));
                    }
                }
                Stage::GroupedRmsNorm { eps, streams } => {
                    if eps <= 0.0 {
                        return Err(KeelError::BadEps(eps));
                    }
                    if streams == 0 {
                        return Err(KeelError::BadGroup(streams));
                    }
                    if i != 0 {
                        return Err(KeelError::BadStageOrder(
                            "GroupedRmsNorm must be the first stage".into(),
                        ));
                    }
                }
                Stage::Q4MatVec
                | Stage::Q6KMatVec
                | Stage::Q4KMatVec
                | Stage::Q5KMatVec
                | Stage::Q8_0MatVec

                | Stage::Q2KMatVec

                | Stage::Mxfp4MatVec
                | Stage::F16MatVec
                | Stage::BF16MatVec
                | Stage::F32MatVec => {}
                Stage::SiluMul => {
                    let prev_ok = i > 0
                        && matches!(self.stages[i - 1], Stage::DualTernaryMatVec { .. });
                    if !prev_ok {
                        return Err(KeelError::BadStageOrder(
                            "SiluMul must directly follow DualTernaryMatVec".into(),
                        ));
                    }
                }
            }
        }
        let has_matvec = self.stages.iter().any(|s| {
            matches!(
                s,
                Stage::TernaryMatVec { .. }
                | Stage::DualTernaryMatVec { .. }
                | Stage::Q4MatVec
                | Stage::Q6KMatVec
                | Stage::Q4KMatVec
                | Stage::Q5KMatVec
                | Stage::Q8_0MatVec

                | Stage::Q2KMatVec

                | Stage::Mxfp4MatVec
                | Stage::F16MatVec
                | Stage::BF16MatVec
                | Stage::F32MatVec
            )
        });
        if !has_matvec {
            return Err(KeelError::BadStageOrder(
                "program needs at least one matvec stage".into(),
            ));
        }
        // GroupedRmsNorm lowers only through the f32 runner today;
        // reject pairing it with a quantized matvec stage here so
        // no other runner can silently skip the norm.
        if self
            .stages
            .iter()
            .any(|s| matches!(s, Stage::GroupedRmsNorm { .. }))
            && self.stages.iter().any(|s| {
                matches!(
                    s,
                    Stage::TernaryMatVec { .. }
                        | Stage::DualTernaryMatVec { .. }
                        | Stage::Q4MatVec
                        | Stage::Q6KMatVec
                        | Stage::Q4KMatVec
                        | Stage::Q5KMatVec
                        | Stage::Q8_0MatVec

                        | Stage::Q2KMatVec

                        | Stage::Mxfp4MatVec
                        | Stage::F16MatVec
                        | Stage::BF16MatVec
                )
            })
        {
            return Err(KeelError::BadStageOrder(
                "GroupedRmsNorm pairs only with F32MatVec stages".into(),
            ));
        }
        Ok(KernelProgram { name: self.name, stages: self.stages })
    }
}

/// Inputs for the CPU reference interpreter. `b` is the second (up)
/// matrix, required by DualTernaryMatVec and ignored otherwise.
pub struct CpuInputs<'a> {
    pub x: &'a [f32],
    pub norm_w: Option<&'a [f32]>,
    pub packed_a: &'a [u8],
    pub scales_a: &'a [f32],
    pub packed_b: Option<&'a [u8]>,
    pub scales_b: Option<&'a [f32]>,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone)]
pub struct KernelProgram {
    pub name: String,
    pub stages: Vec<Stage>,
}

impl KernelProgram {
    fn group(&self) -> usize {
        self.stages
            .iter()
            .find_map(|s| match s {
                Stage::TernaryMatVec { group } | Stage::DualTernaryMatVec { group } => {
                    Some(*group)
                }
                _ => None,
            })
            .unwrap_or(128)
    }
    fn eps(&self) -> Option<f32> {
        self.stages.iter().find_map(|s| match s {
            Stage::RmsNorm { eps } => Some(*eps),
            _ => None,
        })
    }
    fn grouped_norm(&self) -> Option<(f32, usize)> {
        self.stages.iter().find_map(|s| match s {
            Stage::GroupedRmsNorm { eps, streams } => Some((*eps, *streams)),
            _ => None,
        })
    }

    /// Materialize the program's head norm (RmsNorm or
    /// GroupedRmsNorm) on a CPU input vector. The generated Metal
    /// kernels recompute the norm internally; composite ops that
    /// need the normed vector itself (gate mixes that read both
    /// the normed input and a projection of it) use this instead
    /// of re-deriving it outside the program. A program with no
    /// norm head returns the input unchanged.
    pub fn run_cpu_norm(&self, x: &[f32], norm_w: Option<&[f32]>) -> Result<Vec<f32>, KeelError> {
        if let Some(eps) = self.eps() {
            let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
            if w.len() != x.len() {
                return Err(KeelError::ShapeMismatch("norm_w len != x len".into()));
            }
            return Ok(kernels::rmsnorm(x, w, eps));
        }
        if let Some((eps, streams)) = self.grouped_norm() {
            let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
            if w.len() != x.len() || streams == 0 || x.len() % streams != 0 {
                return Err(KeelError::ShapeMismatch(format!(
                    "grouped norm: x len {} over {streams} streams",
                    x.len()
                )));
            }
            let seg = x.len() / streams;
            let mut out = vec![0f32; x.len()];
            for s in 0..streams {
                let n = kernels::rmsnorm(&x[s * seg..(s + 1) * seg], &w[s * seg..(s + 1) * seg], eps);
                out[s * seg..(s + 1) * seg].copy_from_slice(&n);
            }
            return Ok(out);
        }
        Ok(x.to_vec())
    }
    fn is_dual(&self) -> bool {
        self.stages
            .iter()
            .any(|s| matches!(s, Stage::DualTernaryMatVec { .. }))
    }

    /// Human-readable summary of the program, for logs and run records.
    pub fn describe(&self) -> String {
        let parts: Vec<String> = self
            .stages
            .iter()
            .map(|s| match s {
                Stage::RmsNorm { eps } => format!("rmsnorm(eps={eps})"),
                Stage::TernaryMatVec { group } => format!("ternary_matvec(g={group})"),
                Stage::DualTernaryMatVec { group } => {
                    format!("dual_ternary_matvec(g={group})")
                }
                Stage::Q4MatVec => "q4_matvec(gguf-block32)".to_string(),
                Stage::Q6KMatVec => "q6k_matvec(gguf-block256)".to_string(),
                Stage::Q4KMatVec => "q4k_matvec(gguf-block256)".to_string(),
                Stage::Q5KMatVec => "q5k_matvec(gguf-block256)".to_string(),
                Stage::Q8_0MatVec => "q8_0_matvec(gguf-block32)".to_string(),
                Stage::Q2KMatVec => "q2k_matvec(gguf-block256)".to_string(),
                Stage::Mxfp4MatVec => "mxfp4_matvec(gguf-block32)".to_string(),
                Stage::F16MatVec => "f16_matvec".to_string(),
                Stage::BF16MatVec => "bf16_matvec".to_string(),
                Stage::F32MatVec => "f32_matvec".to_string(),
                Stage::GroupedRmsNorm { eps, streams } => {
                    format!("grouped_rmsnorm(eps={eps}, streams={streams})")
                }
                Stage::SiluMul => "silu_mul".to_string(),
            })
            .collect();
        format!("keel[{}]: {}", self.name, parts.join(" -> "))
    }

    /// CPU reference: run the stage chain fused, in one pass per row.
    /// Must agree with the unfused `kernels.rs` composition; the tests
    /// and `keel_bench check` enforce that.
    pub fn run_cpu(&self, inp: &CpuInputs) -> Result<Vec<f32>, KeelError> {
        let group = self.group();
        if inp.cols == 0 || inp.rows == 0 {
            return Err(KeelError::ShapeMismatch("rows/cols must be > 0".into()));
        }
        if inp.x.len() != inp.cols {
            return Err(KeelError::ShapeMismatch(format!(
                "x len {} != cols {}",
                inp.x.len(),
                inp.cols
            )));
        }
        // Stage 1 (optional): norm. Computed once here; the generated
        // Metal kernel recomputes the rms inverse per thread instead
        // (x is hidden-size and L2-resident — see KEEL.md tradeoff).
        let normed: Vec<f32>;
        let x: &[f32] = match self.eps() {
            Some(eps) => {
                let w = inp.norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
                if w.len() != inp.cols {
                    return Err(KeelError::ShapeMismatch("norm_w len != cols".into()));
                }
                normed = kernels::rmsnorm(inp.x, w, eps);
                &normed
            }
            None => inp.x,
        };
        let dual = self.is_dual();
        let (pb, sb) = if dual {
            (
                Some(inp.packed_b.ok_or(KeelError::MissingInput("packed_b"))?),
                Some(inp.scales_b.ok_or(KeelError::MissingInput("scales_b"))?),
            )
        } else {
            (None, None)
        };
        let row_bytes = (inp.cols + 3) / 4;
        let gpr = inp.cols.div_ceil(group);
        let mut y = vec![0f32; inp.rows];
        y.par_iter_mut().enumerate().for_each(|(row, out)| {
            let base = row * row_bytes;
            let sbase = row * gpr;
            let (mut acc_a, mut acc_b) = (0f32, 0f32);
            for j in 0..inp.cols {
                let g = j / group;
                let byte_a = inp.packed_a[base + j / 4];
                let code_a = (byte_a >> ((j % 4) * 2)) & 0b11;
                if code_a == 2 {
                    acc_a += x[j] * inp.scales_a[sbase + g];
                } else if code_a == 0 {
                    acc_a -= x[j] * inp.scales_a[sbase + g];
                }
                if dual {
                    let byte_b = pb.unwrap()[base + j / 4];
                    let code_b = (byte_b >> ((j % 4) * 2)) & 0b11;
                    if code_b == 2 {
                        acc_b += x[j] * sb.unwrap()[sbase + g];
                    } else if code_b == 0 {
                        acc_b -= x[j] * sb.unwrap()[sbase + g];
                    }
                }
            }
            *out = if dual {
                // Stage: SiluMul — silu(gate) * up, fused, no buffers.
                (acc_a / (1.0 + (-acc_a).exp())) * acc_b
            } else {
                acc_a
            };
        });
        Ok(y)
    }

    /// CPU reference for a program whose matvec stage is Q4MatVec:
    /// plain GGUF Q4_0 dequantize-and-dot, one row at a time, with
    /// the optional RmsNorm stage applied first (same contract as
    /// `run_cpu`). `packed` is the raw GGUF block stream
    /// (rows * (cols/32) * 18 bytes). This is the gate reference
    /// for `msl_q4`; it shares no code with the generated kernel.
    pub fn run_cpu_q4(
        &self,
        x_in: &[f32],
        norm_w: Option<&[f32]>,
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if !self.stages.iter().any(|s| matches!(s, Stage::Q4MatVec)) {
            return Err(KeelError::BadStageOrder(
                "run_cpu_q4 needs a Q4MatVec stage".into(),
            ));
        }
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "q4 needs rows > 0 and cols % 32 == 0, got rows={rows} cols={cols}"
            )));
        }
        if x_in.len() != cols {
            return Err(KeelError::ShapeMismatch(format!(
                "x len {} != cols {}",
                x_in.len(),
                cols
            )));
        }
        let nb = cols / 32;
        let row_bytes = nb * 18;
        if packed.len() != rows * row_bytes {
            return Err(KeelError::ShapeMismatch(format!(
                "packed len {} != rows*row_bytes {}",
                packed.len(),
                rows * row_bytes
            )));
        }
        let normed: Vec<f32>;
        let x: &[f32] = match self.eps() {
            Some(eps) => {
                let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
                if w.len() != cols {
                    return Err(KeelError::ShapeMismatch("norm_w len != cols".into()));
                }
                normed = kernels::rmsnorm(x_in, w, eps);
                &normed
            }
            None => x_in,
        };
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(row, out)| {
            let rp = &packed[row * row_bytes..(row + 1) * row_bytes];
            let mut acc = 0f32;
            for b in 0..nb {
                let blk = &rp[b * 18..b * 18 + 18];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let xb = &x[b * 32..b * 32 + 32];
                for i in 0..16 {
                    let byte = blk[2 + i];
                    acc += d * ((byte & 0x0F) as f32 - 8.0) * xb[i];
                    acc += d * ((byte >> 4) as f32 - 8.0) * xb[i + 16];
                }
            }
            *out = acc;
        });
        Ok(y)
    }

    /// CPU reference for GGUF Q4_K (144 bytes per 256 elements).
    pub fn run_cpu_q4k(
        &self,
        x: &[f32],
        norm_w: Option<&[f32]>,
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if rows == 0 || cols == 0 || cols % 256 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "q4k requires rows>0 and cols%256==0, got {rows}x{cols}"
            )));
        }
        if x.len() != cols {
            return Err(KeelError::ShapeMismatch(format!("x len {} != cols {cols}", x.len())));
        }
        let nb = cols / 256;
        let row_bytes = nb * 144;
        if packed.len() < rows * row_bytes {
            return Err(KeelError::ShapeMismatch(format!(
                "packed len {} < {}",
                packed.len(),
                rows * row_bytes
            )));
        }
        let normed: Vec<f32>;
        let x: &[f32] = match self.eps() {
            Some(eps) => {
                let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
                if w.len() != cols {
                    return Err(KeelError::ShapeMismatch("norm_w len != cols".into()));
                }
                normed = kernels::rmsnorm(x, w, eps);
                &normed
            }
            None => x,
        };
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let row = &packed[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = 0f32;
            for b in 0..nb {
                let blk = &row[b * 144..(b + 1) * 144];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc_b = &blk[4..16];
                let qs = &blk[16..144];
                let xb = &x[b * 256..(b + 1) * 256];
                for c in 0..4 {
                    let is0 = 2 * c;
                    let is1 = 2 * c + 1;
                    let (sc0, m0) = get_scale_min_k4(is0, sc_b);
                    let (sc1, m1) = get_scale_min_k4(is1, sc_b);
                    let d1 = d * sc0 as f32;
                    let min1 = dmin * m0 as f32;
                    let d2 = d * sc1 as f32;
                    let min2 = dmin * m1 as f32;
                    let q = &qs[c * 32..(c + 1) * 32];
                    let x0 = &xb[c * 64..c * 64 + 32];
                    let x1 = &xb[c * 64 + 32..c * 64 + 64];
                    let mut s0 = 0f32;
                    let mut s1 = 0f32;
                    for l in 0..32 {
                        s0 += (d1 * (q[l] & 0x0F) as f32 - min1) * x0[l];
                        s1 += (d2 * (q[l] >> 4) as f32 - min2) * x1[l];
                    }
                    acc += s0 + s1;
                }
            }
            *out = acc;
        });
        Ok(y)
    }

    /// CPU reference for GGUF Q8_0 (34 bytes per 32 elements).
    pub fn run_cpu_q8_0(
        &self,
        x: &[f32],
        norm_w: Option<&[f32]>,
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "q8_0 requires rows>0 and cols%32==0, got {rows}x{cols}"
            )));
        }
        if x.len() != cols {
            return Err(KeelError::ShapeMismatch(format!("x len {} != cols {cols}", x.len())));
        }
        let nb = cols / 32;
        let row_bytes = nb * 34;
        if packed.len() < rows * row_bytes {
            return Err(KeelError::ShapeMismatch(format!(
                "packed len {} < {}",
                packed.len(),
                rows * row_bytes
            )));
        }
        let normed: Vec<f32>;
        let x: &[f32] = match self.eps() {
            Some(eps) => {
                let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
                if w.len() != cols {
                    return Err(KeelError::ShapeMismatch("norm_w len != cols".into()));
                }
                normed = kernels::rmsnorm(x, w, eps);
                &normed
            }
            None => x,
        };
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let row = &packed[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = 0f32;
            for b in 0..nb {
                let blk = &row[b * 34..(b + 1) * 34];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let xb = &x[b * 32..(b + 1) * 32];
                let mut sum = 0f32;
                for i in 0..32 {
                    sum += (blk[2 + i] as i8) as f32 * xb[i];
                }
                acc += d * sum;
            }
            *out = acc;
        });
        Ok(y)
    }

    /// CPU reference for GGUF MXFP4 (17 bytes per 32 elements).
    /// CPU reference for a program whose matvec stage is Q2KMatVec:
    /// GGUF Q2_K dequantize-and-dot, one row at a time, with the
    /// optional RmsNorm stage applied first (same contract as
    /// `run_cpu_q8_0`). `packed` is the raw GGUF block stream
    /// (rows * (cols/256) * 84 bytes). The row dequantizer is the
    /// ggml-verified `dequant_q2k_row`; the generated MSL kernel is
    /// written independently from the same block spec.
    pub fn run_cpu_q2k(
        &self,
        x_in: &[f32],
        norm_w: Option<&[f32]>,
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if !self.stages.iter().any(|s| matches!(s, Stage::Q2KMatVec)) {
            return Err(KeelError::BadStageOrder(
                "run_cpu_q2k needs a Q2KMatVec stage".into(),
            ));
        }
        if rows == 0 || cols == 0 || cols % 256 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "q2k needs rows > 0 and cols % 256 == 0, got rows={rows} cols={cols}"
            )));
        }
        if x_in.len() != cols {
            return Err(KeelError::ShapeMismatch(format!(
                "x len {} != cols {}",
                x_in.len(),
                cols
            )));
        }
        let row_bytes = (cols / 256) * 84;
        if packed.len() != rows * row_bytes {
            return Err(KeelError::ShapeMismatch(format!(
                "packed len {} != rows*row_bytes {}",
                packed.len(),
                rows * row_bytes
            )));
        }
        let normed: Vec<f32>;
        let x: &[f32] = match self.eps() {
            Some(eps) => {
                let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
                if w.len() != cols {
                    return Err(KeelError::ShapeMismatch("norm_w len != cols".into()));
                }
                normed = kernels::rmsnorm(x_in, w, eps);
                &normed
            }
            None => x_in,
        };
        let mut y = vec![0f32; rows];
        let mut rowbuf = vec![0f32; cols];
        for row in 0..rows {
            dequant_q2k_row(&packed[row * row_bytes..(row + 1) * row_bytes], &mut rowbuf);
            let mut acc = 0f32;
            for j in 0..cols {
                acc += rowbuf[j] * x[j];
            }
            y[row] = acc;
        }
        Ok(y)
    }

    pub fn run_cpu_mxfp4(
        &self,
        x: &[f32],
        norm_w: Option<&[f32]>,
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "mxfp4 requires rows>0 and cols%32==0, got {rows}x{cols}"
            )));
        }
        if x.len() != cols {
            return Err(KeelError::ShapeMismatch(format!("x len {} != cols {cols}", x.len())));
        }
        let nb = cols / 32;
        let row_bytes = nb * 17;
        if packed.len() < rows * row_bytes {
            return Err(KeelError::ShapeMismatch(format!(
                "packed len {} < {}",
                packed.len(),
                rows * row_bytes
            )));
        }
        let normed: Vec<f32>;
        let x: &[f32] = match self.eps() {
            Some(eps) => {
                let w = norm_w.ok_or(KeelError::MissingInput("norm_w"))?;
                if w.len() != cols {
                    return Err(KeelError::ShapeMismatch("norm_w len != cols".into()));
                }
                normed = kernels::rmsnorm(x, w, eps);
                &normed
            }
            None => x,
        };
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let mut row_f = vec![0f32; cols];
            dequant_mxfp4_row(&packed[r * row_bytes..(r + 1) * row_bytes], &mut row_f);
            *out = row_f.iter().zip(x).map(|(a, b)| a * b).sum();
        });
        Ok(y)
    }

    /// CPU reference for GGUF Q5_K (176 bytes per 256 elements).
    pub fn run_cpu_q5k(
        &self,
        x: &[f32],
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if rows == 0 || cols == 0 || cols % 256 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "q5k requires rows>0 and cols%256==0, got {rows}x{cols}"
            )));
        }
        if x.len() != cols {
            return Err(KeelError::ShapeMismatch(format!("x len {} != cols {cols}", x.len())));
        }
        let nb = cols / 256;
        let row_bytes = nb * 176;
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let mut row_f = vec![0f32; cols];
            dequant_q5k_row(&packed[r * row_bytes..(r + 1) * row_bytes], &mut row_f);
            *out = row_f.iter().zip(x).map(|(a, b)| a * b).sum();
        });
        Ok(y)
    }

    /// CPU reference for GGUF F16 (2 bytes/elem).
    pub fn run_cpu_f16(
        &self,
        x: &[f32],
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if rows == 0 || cols == 0 || x.len() != cols {
            return Err(KeelError::ShapeMismatch(format!("f16 bad shape {rows}x{cols}")));
        }
        let row_bytes = cols * 2;
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let row = &packed[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = 0f32;
            for c in 0..cols {
                let w = f16_bits_to_f32(u16::from_le_bytes([row[2 * c], row[2 * c + 1]]));
                acc += w * x[c];
            }
            *out = acc;
        });
        Ok(y)
    }

    /// CPU reference for GGUF BF16 (2 bytes/elem).
    pub fn run_cpu_bf16(
        &self,
        x: &[f32],
        packed: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if rows == 0 || cols == 0 || x.len() != cols {
            return Err(KeelError::ShapeMismatch(format!("bf16 bad shape {rows}x{cols}")));
        }
        let row_bytes = cols * 2;
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let row = &packed[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = 0f32;
            for c in 0..cols {
                let bits = u16::from_le_bytes([row[2 * c], row[2 * c + 1]]);
                let w = f32::from_bits((bits as u32) << 16);
                acc += w * x[c];
            }
            *out = acc;
        });
        Ok(y)
    }

    /// CPU reference for a program whose matvec stage is F32MatVec:
    /// plain dense f32 dot products, one row at a time, with the
    /// program's head norm (RmsNorm or GroupedRmsNorm) applied
    /// first when present (same contract as the other `run_cpu_*`
    /// runners). `w` is the row-major [rows x cols] f32 matrix.
    /// This is the gate reference for the dense-weight chains
    /// (low-rank projections, mixers, gates) whose weights models
    /// store as f32.
    pub fn run_cpu_f32(
        &self,
        x_in: &[f32],
        norm_w: Option<&[f32]>,
        w: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, KeelError> {
        if !self.stages.iter().any(|s| matches!(s, Stage::F32MatVec)) {
            return Err(KeelError::BadStageOrder(
                "run_cpu_f32 needs an F32MatVec stage".into(),
            ));
        }
        if rows == 0 || cols == 0 || x_in.len() != cols {
            return Err(KeelError::ShapeMismatch(format!(
                "f32 bad shape {rows}x{cols} for x len {}",
                x_in.len()
            )));
        }
        if w.len() != rows * cols {
            return Err(KeelError::ShapeMismatch(format!(
                "f32 weights len {} != rows*cols {}",
                w.len(),
                rows * cols
            )));
        }
        let normed;
        let x: &[f32] = if self.eps().is_some() || self.grouped_norm().is_some() {
            normed = self.run_cpu_norm(x_in, norm_w)?;
            &normed
        } else {
            x_in
        };
        let mut y = vec![0f32; rows];
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0f32;
            for c in 0..cols {
                acc += row[c] * x[c];
            }
            *out = acc;
        });
        Ok(y)
    }

    /// Lower a Q4MatVec program to a specialized Metal kernel.
    /// Keel's differentiators vs the hand-written core kernels:
    /// cols, block count, row stride and row count are baked in
    /// as literals (no Params buffer, no runtime shape reads).
    /// Buffers are (w: packed GGUF bytes, x: f32 input, y: f32 out).
    ///
    /// v1 (rows % 8 == 0): the Q2-family v1->v3 optimization path
    /// ported to Q4_0 — the same structure as the incumbent
    /// matvec_q4_0_v3, statically specialized. Threadgroup = 2
    /// simdgroups; each simdgroup owns 4 rows; each lane owns
    /// half a block (il = (lane%2)*8) and strides blocks by 16
    /// (ix = lane/2). The activation slice is loaded once per
    /// block and reused for all 4 rows, with the nibble place
    /// values folded into the activations as exact power-of-two
    /// prescales (1, 1/256, 1/16, 1/4096), so the weight side
    /// needs only AND masks on ushort loads; the -8 offset is
    /// corrected once per block from the slice sum
    /// (sum(q-8)*y = sum(q*y) - 8*sum(y)). The dot keeps FOUR
    /// independent accumulators (the v3 split). Dispatch:
    /// `rows / 8` threadgroups of 64 threads (see `q4_grid`).
    ///
    /// v0 fallback (rows % 8 != 0): one simdgroup per row,
    /// lane = element-within-block, simd_sum reduction.
    /// Dispatch: `rows` threadgroups of 32 threads.
    pub fn msl_q4(&self, rows: usize, cols: usize) -> String {
        assert!(cols % 32 == 0, "q4 cols must be a multiple of 32");
        assert!(self.eps().is_none(), "msl_q4 does not yet lower RmsNorm");
        if rows % 8 != 0 {
            return self.msl_q4_v0(rows, cols);
        }
        let nb = cols / 32;
        let row_bytes = nb * 18;
        let r2 = 2 * row_bytes;
        let r3 = 3 * row_bytes;
        let fn_name = format!("keel_{}_q4", self.name);

        // Keel Q4 v3 (lane4, stride 8): 4 lanes per block -> yl[8] halves activation
        // register pressure (max_tg=1024 vs 768) and eliminates the nb%16 remainder
        // divergence on Gemma's cols=3840 (nb=120 = 15*8 exact!).
        // Shape-adaptive schedule (verified via cold-DRAM gemma_sweep2):
        //   cols <= 4096 (nb <= 128): direct 4-row dot loop (180.5 GB/s on 30720x3840)
        //   cols >  4096 (nb >  128): interleaved 4-row weight loads (165.8 GB/s on 3840x15360)
        if nb % 8 == 0 {
            let nsg: usize = if rows % 16 == 0 { 4 } else { 2 };
            if cols > 4096 {
                return format!(
                    r#"#include <metal_stdlib>
using namespace metal;
// Keel Q4 v3 (lane4 interleaved, wide-K schedule): 4 lanes/block, stride 8,
// {nsg} simdgroups x 4 rows (max_tg=1024), shapes baked in.
inline float keel_q4_dot4v(float d, packed_ushort2 q, float sumy, thread const float* yl) {{
    float acc0 = yl[0] * float(q[0] & 0x000Fu) + yl[2] * float(q[1] & 0x000Fu);
    float acc1 = yl[1] * float(q[0] & 0x0F00u) + yl[3] * float(q[1] & 0x0F00u);
    float acc2 = yl[4] * float(q[0] & 0x00F0u) + yl[6] * float(q[1] & 0x00F0u);
    float acc3 = yl[5] * float(q[0] & 0xF000u) + yl[7] * float(q[1] & 0xF000u);
    return d * (sumy * -8.0f + acc0 + acc1 + acc2 + acc3);
}}
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 4u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 2u;
    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < {nb}u; ib += 8u) {{
        device const uchar* blk0 = rows_p + ulong(ib) * 18ul;
        device const uchar* blk1 = blk0 + {row_bytes}ul;
        device const uchar* blk2 = blk0 + {r2}ul;
        device const uchar* blk3 = blk0 + {r3}ul;
        float d0 = float(*(device const half*)blk0);
        float d1 = float(*(device const half*)blk1);
        float d2 = float(*(device const half*)blk2);
        float d3 = float(*(device const half*)blk3);
        packed_ushort2 q0 = *(device const packed_ushort2*)((device const ushort*)(blk0 + 2) + il / 2);
        packed_ushort2 q1 = *(device const packed_ushort2*)((device const ushort*)(blk1 + 2) + il / 2);
        packed_ushort2 q2 = *(device const packed_ushort2*)((device const ushort*)(blk2 + 2) + il / 2);
        packed_ushort2 q3 = *(device const packed_ushort2*)((device const ushort*)(blk3 + 2) + il / 2);
        device const float* yb = x + ib * 32u + il;
        float4 a = *(device const float4*)(yb);
        float4 b = *(device const float4*)(yb + 16);
        const float sumy = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
        float yl[8];
        yl[0] = a.x; yl[1] = a.y * 0.00390625f; yl[2] = a.z; yl[3] = a.w * 0.00390625f;
        yl[4] = b.x * 0.0625f; yl[5] = b.y * 0.000244140625f; yl[6] = b.z * 0.0625f; yl[7] = b.w * 0.000244140625f;
        s0 += keel_q4_dot4v(d0, q0, sumy, yl);
        s1 += keel_q4_dot4v(d1, q1, sumy, yl);
        s2 += keel_q4_dot4v(d2, q2, sumy, yl);
        s3 += keel_q4_dot4v(d3, q3, sumy, yl);
    }}
    const float t0 = simd_sum(s0);
    const float t1 = simd_sum(s1);
    const float t2 = simd_sum(s2);
    const float t3 = simd_sum(s3);
    if (lane == 0u) {{
        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
        if (first_row + 2u < {rows}u) y[first_row + 2u] = t2;
        if (first_row + 3u < {rows}u) y[first_row + 3u] = t3;
    }}
}}
"#
                );
            }
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
// Keel Q4 v3 (lane4 direct): 4 lanes/block, stride 8,
// {nsg} simdgroups x 4 rows (max_tg=1024), zero divergence on nb%8==0.
inline float keel_q4_dot4(device const uchar* blk, float sumy, thread const float* yl, uint il) {{
    float d = float(*(device const half*)blk);
    packed_ushort2 q = *(device const packed_ushort2*)((device const ushort*)(blk + 2) + il / 2);
    float acc0 = yl[0] * float(q[0] & 0x000Fu) + yl[2] * float(q[1] & 0x000Fu);
    float acc1 = yl[1] * float(q[0] & 0x0F00u) + yl[3] * float(q[1] & 0x0F00u);
    float acc2 = yl[4] * float(q[0] & 0x00F0u) + yl[6] * float(q[1] & 0x00F0u);
    float acc3 = yl[5] * float(q[0] & 0xF000u) + yl[7] * float(q[1] & 0xF000u);
    return d * (sumy * -8.0f + acc0 + acc1 + acc2 + acc3);
}}
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 4u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 2u;
    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < {nb}u; ib += 8u) {{
        device const float* yb = x + ib * 32u + il;
        float4 a = *(device const float4*)(yb);
        float4 b = *(device const float4*)(yb + 16);
        const float sumy = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
        float yl[8];
        yl[0] = a.x; yl[1] = a.y * 0.00390625f; yl[2] = a.z; yl[3] = a.w * 0.00390625f;
        yl[4] = b.x * 0.0625f; yl[5] = b.y * 0.000244140625f; yl[6] = b.z * 0.0625f; yl[7] = b.w * 0.000244140625f;
        device const uchar* blk = rows_p + ulong(ib) * 18ul;
        s0 += keel_q4_dot4(blk, sumy, yl, il);
        s1 += keel_q4_dot4(blk + {row_bytes}ul, sumy, yl, il);
        s2 += keel_q4_dot4(blk + {r2}ul, sumy, yl, il);
        s3 += keel_q4_dot4(blk + {r3}ul, sumy, yl, il);
    }}
    const float t0 = simd_sum(s0);
    const float t1 = simd_sum(s1);
    const float t2 = simd_sum(s2);
    const float t3 = simd_sum(s3);
    if (lane == 0u) {{
        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
        if (first_row + 2u < {rows}u) y[first_row + 2u] = t2;
        if (first_row + 3u < {rows}u) y[first_row + 3u] = t3;
    }}
}}
"#
            );
        }

        let nsg: usize = if rows % 16 == 0 { 4 } else { 2 };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q4 v2 fallback (nb % 8 != 0): float4 + packed_ushort4, {nsg}x4.
inline float keel_q4_dot(device const uchar* blk, float sumy, thread const float* yl, uint il) {{
    float d = float(*(device const half*)blk);
    packed_ushort4 q = *(device const packed_ushort4*)((device const ushort*)(blk + 2) + il / 2);
    float acc0 = yl[0] * float(q[0] & 0x000Fu) + yl[2] * float(q[1] & 0x000Fu) + yl[4] * float(q[2] & 0x000Fu) + yl[6] * float(q[3] & 0x000Fu);
    float acc1 = yl[1] * float(q[0] & 0x0F00u) + yl[3] * float(q[1] & 0x0F00u) + yl[5] * float(q[2] & 0x0F00u) + yl[7] * float(q[3] & 0x0F00u);
    float acc2 = yl[8] * float(q[0] & 0x00F0u) + yl[10] * float(q[1] & 0x00F0u) + yl[12] * float(q[2] & 0x00F0u) + yl[14] * float(q[3] & 0x00F0u);
    float acc3 = yl[9] * float(q[0] & 0xF000u) + yl[11] * float(q[1] & 0xF000u) + yl[13] * float(q[2] & 0xF000u) + yl[15] * float(q[3] & 0xF000u);
    return d * (sumy * -8.0f + acc0 + acc1 + acc2 + acc3);
}}
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 4u;
    const uint ix = lane / 2u;
    const uint il = (lane % 2u) * 8u;
    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < {nb}u; ib += 16u) {{
        device const float* yb = x + ib * 32u + il;
        float4 a0 = *(device const float4*)(yb);
        float4 a1 = *(device const float4*)(yb + 4);
        float4 b0 = *(device const float4*)(yb + 16);
        float4 b1 = *(device const float4*)(yb + 20);
        const float sumy = (a0.x + a0.y + a0.z + a0.w + a1.x + a1.y + a1.z + a1.w)
                         + (b0.x + b0.y + b0.z + b0.w + b1.x + b1.y + b1.z + b1.w);
        float yl[16];
        yl[0] = a0.x; yl[1] = a0.y * 0.00390625f; yl[2] = a0.z; yl[3] = a0.w * 0.00390625f;
        yl[4] = a1.x; yl[5] = a1.y * 0.00390625f; yl[6] = a1.z; yl[7] = a1.w * 0.00390625f;
        yl[8] = b0.x * 0.0625f; yl[9] = b0.y * 0.000244140625f; yl[10] = b0.z * 0.0625f; yl[11] = b0.w * 0.000244140625f;
        yl[12] = b1.x * 0.0625f; yl[13] = b1.y * 0.000244140625f; yl[14] = b1.z * 0.0625f; yl[15] = b1.w * 0.000244140625f;
        device const uchar* blk = rows_p + ulong(ib) * 18ul;
        s0 += keel_q4_dot(blk, sumy, yl, il);
        s1 += keel_q4_dot(blk + {row_bytes}ul, sumy, yl, il);
        s2 += keel_q4_dot(blk + {r2}ul, sumy, yl, il);
        s3 += keel_q4_dot(blk + {r3}ul, sumy, yl, il);
    }}
    const float t0 = simd_sum(s0);
    const float t1 = simd_sum(s1);
    const float t2 = simd_sum(s2);
    const float t3 = simd_sum(s3);
    if (lane == 0u) {{
        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
        if (first_row + 2u < {rows}u) y[first_row + 2u] = t2;
        if (first_row + 3u < {rows}u) y[first_row + 3u] = t3;
    }}
}}
"#
        )
    }

    /// Lower a Q6KMatVec program to a statically specialized Metal kernel
    /// (v5 dot core, literal blocks/row_bytes/rows, no Params buffer,
    /// softcap evaluated only on lane 0, 4 simdgroups x 2 rows = 128 threads/TG
    /// when rows % 8 == 0, else 2 simdgroups x 2 rows = 64 threads/TG).
    pub fn msl_q6k(&self, rows: usize, cols: usize, cap: f32) -> String {
        assert!(cols % 256 == 0, "q6k cols must be a multiple of 256");
        assert!(rows % 4 == 0, "q6k rows must be a multiple of 4");
        assert!(self.eps().is_none(), "msl_q6k does not yet lower RmsNorm");
        let nsg: usize = {
            let ov = crate::keel::q6k_nsg_override();
            if ov > 0 && rows % (2 * ov) == 0 { ov } else if rows % 8 == 0 { 4 } else { 2 }
        };
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k", self.name);
        let cap_code = if cap > 0.0 {
            format!(
                "        t0 = {cap:?}f * tanh(clamp(t0 / {cap:?}f, -15.0f, 15.0f));\n        t1 = {cap:?}f * tanh(clamp(t1 / {cap:?}f, -15.0f, 15.0f));\n"
            )
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q6_K v2: v5 dot core statically specialized on (rows, cols, cap),
// no Params buffer, {nsg} simdgroups x 2 rows per threadgroup (168 GB/s cold).
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 2u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint tid = lane / 2u;
    const uint ix  = lane % 2u;
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (uint i = ix; i < {nb}u; i += 2u) {{
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
        device const uchar* blk = rows + ulong(i) * 210ul;
        #pragma unroll
        for (uint row = 0; row < 2; row++) {{
            device const uchar* rb = blk + ulong(row) * {row_bytes}ul;
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = rb + 128 + q_off_h;
            device const char* sc = (device const char*)(rb + 192 + is);
            float d = float(*(device const half*)(rb + 208));
            uchar4 a4 = as_type<uchar4>(ushort2(*(device const packed_ushort2*)q1));
            uchar4 b4 = as_type<uchar4>(ushort2(*(device const packed_ushort2*)q2));
            uchar4 h4 = as_type<uchar4>(ushort2(*(device const packed_ushort2*)qh));
            float4 sums;
            sums.x = dot(ya, float4(int4((a4 & uchar(0x0Fu)) | ((h4 & uchar(0x03u)) << uchar(4u))) - 32));
            sums.y = dot(yb, float4(int4((b4 & uchar(0x0Fu)) | ((h4 & uchar(0x0Cu)) << uchar(2u))) - 32));
            sums.z = dot(yc, float4(int4((a4 >> uchar(4u))   | (h4 & uchar(0x30u))) - 32));
            sums.w = dot(yd, float4(int4((b4 >> uchar(4u))   | ((h4 & uchar(0xC0u)) >> uchar(2u))) - 32));
            float tot = d * (sums.x * float(sc[0]) + sums.y * float(sc[2])
                           + sums.z * float(sc[4]) + sums.w * float(sc[6]));
            if (row == 0) {{ sumf0 += tot; }} else {{ sumf1 += tot; }}
        }}
    }}
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    if (lane == 0u) {{
{cap_code}        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
    }}
}}
"#
        )
    }

    /// Parameterized Q6_K matvec with explicit `(nsg, nr)` geometry (`nr` in `1..=4`)
    /// and branchless `packed_ushort2` loads (unconditionally 2B-aligned for 210B blocks,
    /// zero warp divergence). Shares `x` loads across `nr` rows per simdgroup.
    /// Keeps stock `(tid, ix)` lane mapping by default (0-ULP bit-identical); optional
    /// `UNDERKEEL_Q6K_CONTIG=1` tests contiguous 16-lane superblock mapping (`ix = lane / 16`).
    pub fn msl_q6k_geo(&self, rows: usize, cols: usize, cap: f32, nsg: usize, nr: usize) -> String {
        assert!(cols % 256 == 0, "q6k cols must be a multiple of 256");
        assert!(rows > 0 && (1..=4).contains(&nr) && (1..=8).contains(&nsg));
        assert!(self.eps().is_none(), "msl_q6k_geo does not yet lower RmsNorm");
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k", self.name);
        let exact_rows = rows % (nsg * nr) == 0;
        let contig = std::env::var("UNDERKEEL_Q6K_CONTIG").map(|v| v == "1").unwrap_or(false);
        let lane_map = if contig {
            "    const uint ix  = lane / 16u;\n    const uint tid = lane % 16u;"
        } else {
            "    const uint tid = lane / 2u;\n    const uint ix  = lane % 2u;"
        };
        let mut decl_sums = String::new();
        let mut row_body = String::new();
        let mut red_sums = String::new();
        let mut write_sums = String::new();
        for r in 0..nr {
            decl_sums.push_str(&format!("    float sumf{r} = 0.0f;\n"));
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(i) * 210ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = rb + 128 + q_off_h;
            device const char* sc = (device const char*)(rb + 192 + is);
            float d = float(*(device const half*)(rb + 208));
            uchar4 a4 = as_type<uchar4>(ushort2(*(device const packed_ushort2*)q1));
            uchar4 b4 = as_type<uchar4>(ushort2(*(device const packed_ushort2*)q2));
            uchar4 h4 = as_type<uchar4>(ushort2(*(device const packed_ushort2*)qh));
            float4 sums;
            sums.x = dot(ya, float4(int4((a4 & uchar(0x0Fu)) | ((h4 & uchar(0x03u)) << uchar(4u))) - 32));
            sums.y = dot(yb, float4(int4((b4 & uchar(0x0Fu)) | ((h4 & uchar(0x0Cu)) << uchar(2u))) - 32));
            sums.z = dot(yc, float4(int4((a4 >> uchar(4u))   | (h4 & uchar(0x30u))) - 32));
            sums.w = dot(yd, float4(int4((b4 >> uchar(4u))   | ((h4 & uchar(0xC0u)) >> uchar(2u))) - 32));
            sumf{r} += d * (sums.x * float(sc[0]) + sums.y * float(sc[2])
                          + sums.z * float(sc[4]) + sums.w * float(sc[6]));
        }}
"#
            ));
            red_sums.push_str(&format!("    float t{r} = simd_sum(sumf{r});\n"));
            if cap > 0.0 {
                write_sums.push_str(&format!("        t{r} = {cap:?}f * tanh(clamp(t{r} / {cap:?}f, -15.0f, 15.0f));\n"));
            }
            if exact_rows {
                write_sums.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                write_sums.push_str(&format!("        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"));
            }
        }
        let rows_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        let blk_decl = if exact_rows {
            "        device const uchar* blk = rows_p + ulong(i) * 210ul;\n"
        } else {
            ""
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q6_K geo ({nsg}x{nr}): branchless packed_ushort2 loads, {nr} rows/SG sharing x.
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
{rows_decl}{lane_map}
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
{decl_sums}    for (uint i = ix; i < {nb}u; i += 2u) {{
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
{blk_decl}{row_body}    }}
{red_sums}    if (lane == 0u) {{
{write_sums}    }}
}}
"#
        )
    }

    /// ROUND13 (copy-only): load-ahead variant of `msl_q6k`. Identical
    /// signature, first_row line, dot math and epilogue as stock, so
    /// the indexed-expert transform applies unchanged. The superblock
    /// loop preloads the NEXT superblock's weight bytes (both rows)
    /// into registers before computing the current one, so the gather
    /// stream runs one iteration ahead of the dot. Accumulation order
    /// per row is exactly stock -> bit-identical results.
    /// Gate: UNDERKEEL_Q6K_GPF (default off).
    pub fn msl_q6k_gpf(&self, rows: usize, cols: usize, cap: f32) -> String {
        assert!(cols % 256 == 0, "q6k cols must be a multiple of 256");
        assert!(rows % 4 == 0, "q6k rows must be a multiple of 4");
        assert!(self.eps().is_none(), "msl_q6k_gpf does not yet lower RmsNorm");
        let nsg: usize = {
            let ov = crate::keel::q6k_nsg_override();
            if ov > 0 && rows % (2 * ov) == 0 { ov } else if rows % 8 == 0 { 4 } else { 2 }
        };
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k", self.name);
        let cap_code = if cap > 0.0 {
            format!(
                "        t0 = {cap:?}f * tanh(clamp(t0 / {cap:?}f, -15.0f, 15.0f));\n        t1 = {cap:?}f * tanh(clamp(t1 / {cap:?}f, -15.0f, 15.0f));\n"
            )
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q6_K GPF: stock v2 dot core with one-iteration load-ahead on
// the superblock weight stream (gather runs ahead of the dot).
inline void q6k_gpf_load(device const uchar* rb, uint q_off_l, uint q_off_h, uint is,
                         thread uchar* o1, thread uchar* o2, thread uchar* oh,
                         thread char* osc, thread float* od)
{{
    device const uchar* q1 = rb + q_off_l;
    device const uchar* q2 = q1 + 32;
    device const uchar* qh = rb + 128u + q_off_h;
    device const char* sc = (device const char*)(rb + 192u + is);
    #pragma unroll
    for (uint l = 0; l < 4; l++) {{ o1[l] = q1[l]; o2[l] = q2[l]; oh[l] = qh[l]; }}
    osc[0] = sc[0]; osc[1] = sc[2]; osc[2] = sc[4]; osc[3] = sc[6];
    *od = float(*(device const half*)(rb + 208u));
}}
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 2u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint tid = lane / 2u;
    const uint ix  = lane % 2u;
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    uchar cq1[2][4]; uchar cq2[2][4]; uchar cqh[2][4]; char csc[2][4]; float cdv[2];
    uint i = ix;
    if (i < {nb}u) {{
        device const uchar* blk = rows + ulong(i) * 210ul;
        q6k_gpf_load(blk, q_off_l, q_off_h, is, &cq1[0][0], &cq2[0][0], &cqh[0][0], &csc[0][0], &cdv[0]);
        q6k_gpf_load(blk + {row_bytes}ul, q_off_l, q_off_h, is, &cq1[1][0], &cq2[1][0], &cqh[1][0], &csc[1][0], &cdv[1]);
    }}
    for (; i < {nb}u; i += 2u) {{
        uint in = i + 2u;
        uchar nq1[2][4]; uchar nq2[2][4]; uchar nqh[2][4]; char nsc[2][4]; float ndv[2];
        if (in < {nb}u) {{
            device const uchar* blk = rows + ulong(in) * 210ul;
            q6k_gpf_load(blk, q_off_l, q_off_h, is, &nq1[0][0], &nq2[0][0], &nqh[0][0], &nsc[0][0], &ndv[0]);
            q6k_gpf_load(blk + {row_bytes}ul, q_off_l, q_off_h, is, &nq1[1][0], &nq2[1][0], &nqh[1][0], &nsc[1][0], &ndv[1]);
        }}
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
        #pragma unroll
        for (uint row = 0; row < 2; row++) {{
            float4 sums = float4(0.0f);
            #pragma unroll
            for (uint l = 0; l < 4; l++) {{
                uint q1b = cq1[row][l];
                uint q2b = cq2[row][l];
                uint qhb = cqh[row][l];
                sums.x += ya[l] * (float(int((q1b & 0x0Fu) | ((qhb & 0x03u) << 4))) - 32.0f);
                sums.y += yb[l] * (float(int((q2b & 0x0Fu) | ((qhb & 0x0Cu) << 2))) - 32.0f);
                sums.z += yc[l] * (float(int((q1b >> 4) | (qhb & 0x30u))) - 32.0f);
                sums.w += yd[l] * (float(int((q2b >> 4) | ((qhb & 0xC0u) >> 2))) - 32.0f);
            }}
            float tot = cdv[row] * (sums.x * float(csc[row][0]) + sums.y * float(csc[row][1])
                           + sums.z * float(csc[row][2]) + sums.w * float(csc[row][3]));
            if (row == 0) {{ sumf0 += tot; }} else {{ sumf1 += tot; }}
        }}
        if (in < {nb}u) {{
            #pragma unroll
            for (uint r2 = 0; r2 < 2; r2++) {{
                #pragma unroll
                for (uint l = 0; l < 4; l++) {{ cq1[r2][l] = nq1[r2][l]; cq2[r2][l] = nq2[r2][l]; cqh[r2][l] = nqh[r2][l]; csc[r2][l] = nsc[r2][l]; }}
                cdv[r2] = ndv[r2];
            }}
        }}
    }}
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    if (lane == 0u) {{
{cap_code}        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
    }}
}}
"#
        )
    }

    /// ROUND11 (copy-only): raw-mask dual-FMA variant of `msl_q6k`.
    /// Identical signature, `first_row` line and epilogue as `msl_q6k`,
    /// so the indexed-expert source transform in core.rs applies
    /// unchanged. Each 6-bit value v = lo + 16*hi is never materialized:
    /// the dot accumulates two masked raw terms against pre-scaled
    /// activations (the keel_q4_dot trick generalized, scoped in
    /// Phase 4): x: (q1&0x0F)*ya + (qh&0x03)*ya16; y: (q2&0x0F)*yb +
    /// (qh&0x0C)*yb4; z: (q1&0xF0)*yc/16 + (qh&0x30)*yc; w:
    /// (q2&0xF0)*yd/16 + (qh&0xC0)*yd/4. All scale factors are powers
    /// of two, so every product term is bit-identical to the matching
    /// piece of the stock (v-32)*y product; only the accumulation
    /// grouping changes, and the -32 offset folds once per superblock
    /// as -32*sum(y_group) in the scale combination. Per weight:
    /// 2x(AND + cvt + FMA) on two independent 2-deep chains, vs the
    /// stock AND/AND/SHL/OR/cvt/cvt/SUB/FMA 5-deep chain.
    /// Gate: UNDERKEEL_Q6K_FMA (default off).
    /// ROUND14 (copy-only): transposed-layout twin of `msl_q6k` for the
    /// load-time Q6_K repack (UNDERKEEL_Q6K_REPACK). The loader stores
    /// each expert's blocks block-major (block index outer, row inner):
    /// dst[(b*rows + r)*210] = src[(r*nb + b)*210]. This generator is the
    /// stock source with ONLY the three addressing expressions rewritten
    /// (row offset inside a block-plane = first_row*210; block stride =
    /// plane size rows*210; second row of a simdgroup = +210). In-block
    /// offsets, lane math and the per-row accumulation order are
    /// byte-for-byte stock, so results are bit-identical.
    pub fn msl_q6k_tpk(&self, rows: usize, cols: usize, cap: f32) -> String {
        let src = self.msl_q6k(rows, cols, cap);
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let plane_bytes = rows * 210;
        let n1 = format!("ulong(first_row) * {row_bytes}ul");
        let n2 = format!("ulong(row) * {row_bytes}ul");
        let n3 = "ulong(i) * 210ul";
        assert!(
            src.contains(&n1) && src.contains(&n2) && src.contains(n3),
            "msl_q6k_tpk: stock addressing needles missing"
        );
        let src = src.replacen(&n1, "ulong(first_row) * 210ul", 1);
        let src = src.replacen(&n2, "ulong(row) * 210ul", 1);
        let src = src.replacen(n3, &format!("ulong(i) * {plane_bytes}ul"), 1);
        src.replacen(
            "// Keel Q6_K v2:",
            "// Keel Q6_K v2 TPACK (transposed load-time layout):",
            1,
        )
    }

    pub fn msl_q6k_fma(&self, rows: usize, cols: usize, cap: f32) -> String {
        assert!(cols % 256 == 0, "q6k cols must be a multiple of 256");
        assert!(rows % 4 == 0, "q6k rows must be a multiple of 4");
        assert!(self.eps().is_none(), "msl_q6k does not yet lower RmsNorm");
        let nsg: usize = {
            let ov = crate::keel::q6k_nsg_override();
            if ov > 0 && rows % (2 * ov) == 0 { ov } else if rows % 8 == 0 { 4 } else { 2 }
        };
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k", self.name);
        let cap_code = if cap > 0.0 {
            format!(
                "        t0 = {cap:?}f * tanh(clamp(t0 / {cap:?}f, -15.0f, 15.0f));\n        t1 = {cap:?}f * tanh(clamp(t1 / {cap:?}f, -15.0f, 15.0f));\n"
            )
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q6_K v2 FMA: raw-mask dual-FMA dot core statically specialized on (rows, cols, cap),
// no Params buffer, {nsg} simdgroups x 2 rows per threadgroup (168 GB/s cold).
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 2u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint tid = lane / 2u;
    const uint ix  = lane % 2u;
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (uint i = ix; i < {nb}u; i += 2u) {{
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
        float4 ya16 = ya * 16.0f;
        float4 yb4 = yb * 4.0f;
        float4 yc016 = yc * 0.0625f;
        float4 yd016 = yd * 0.0625f;
        float4 yd025 = yd * 0.25f;
        float sya = (ya.x + ya.y) + (ya.z + ya.w);
        float syb = (yb.x + yb.y) + (yb.z + yb.w);
        float syc = (yc.x + yc.y) + (yc.z + yc.w);
        float syd = (yd.x + yd.y) + (yd.z + yd.w);
        device const uchar* blk = rows + ulong(i) * 210ul;
        #pragma unroll
        for (uint row = 0; row < 2; row++) {{
            device const uchar* rb = blk + ulong(row) * {row_bytes}ul;
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = rb + 128 + q_off_h;
            device const char* sc = (device const char*)(rb + 192 + is);
            float d = float(*(device const half*)(rb + 208));
            float4 sums = float4(0.0f);
            #pragma unroll
            for (uint l = 0; l < 4; l++) {{
                uint q1b = q1[l];
                uint q2b = q2[l];
                uint qhb = qh[l];
                sums.x = fma(float(q1b & 0x0Fu), ya[l], sums.x);
                sums.x = fma(float(qhb & 0x03u), ya16[l], sums.x);
                sums.y = fma(float(q2b & 0x0Fu), yb[l], sums.y);
                sums.y = fma(float(qhb & 0x0Cu), yb4[l], sums.y);
                sums.z = fma(float(q1b & 0xF0u), yc016[l], sums.z);
                sums.z = fma(float(qhb & 0x30u), yc[l], sums.z);
                sums.w = fma(float(q2b & 0xF0u), yd016[l], sums.w);
                sums.w = fma(float(qhb & 0xC0u), yd025[l], sums.w);
            }}
            float tot = d * ((sums.x - 32.0f * sya) * float(sc[0]) + (sums.y - 32.0f * syb) * float(sc[2])
                           + (sums.z - 32.0f * syc) * float(sc[4]) + (sums.w - 32.0f * syd) * float(sc[6]));
            if (row == 0) {{ sumf0 += tot; }} else {{ sumf1 += tot; }}
        }}
    }}
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    if (lane == 0u) {{
{cap_code}        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
    }}
}}
"#
        )
    }

    /// ROUND12 (copy-only): fused mixed-format QKV matvec -- ONE
    /// dispatch computing a Q4_K projection (`qk_rows`) and a Q6_K
    /// projection (`v_rows`) from the same input x. The two bodies are
    /// the verbatim `msl_q4k_rpt` / `msl_q6k` kernels demoted to device
    /// functions (see `demote_kernel`), so per-row accumulation order --
    /// hence numerics -- is bit-identical to the two separate
    /// dispatches; only the dispatch boundary changes. Requires
    /// v_rows % 8 == 0 so the Q6_K part keeps its 4 simdgroups x 2 rows
    /// geometry at the Q4_K part's 128 threads/TG.
    pub fn msl_qkv_fused(&self, qk_rows: usize, v_rows: usize, cols: usize) -> String {
        assert!(v_rows % 8 == 0, "qkv fused requires v_rows % 8 == 0");
        let q4_src = self.msl_q4k_rpt(qk_rows, cols, 4, 4);
        let q6_src = self.msl_q6k(v_rows, cols, 0.0);
        let q4_fn = format!("keel_{}_q4k", self.name);
        let q6_fn = format!("keel_{}_q6k", self.name);
        let q4_part = demote_kernel(&q4_src, &q4_fn);
        let q6_part = demote_kernel(&q6_src, &q6_fn);
        let qk_tgs = qk_rows.div_ceil(16);
        let fn_name = format!("keel_{}_qkvf", self.name);
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
{q4_part}
{q6_part}
// Keel QKV fused (ROUND12): one dispatch -- Q4_K rows first, then Q6_K.
kernel void {fn_name}(
    device const uchar* wqk [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* yqk [[buffer(2)]],
    device const uchar* wv [[buffer(3)]],
    device float* yv [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    if (tg < {qk_tgs}u) {{
        {q4_fn}_part(wqk, x, yqk, tg, sg, lane);
    }} else {{
        {q6_fn}_part(wv, x, yv, tg - {qk_tgs}u, sg, lane);
    }}
}}
"#
        )
    }

    /// ROUND8 (copy-only): vectorized-load variant of `msl_q6k`.
    /// Identical signature, `first_row` line and epilogue as `msl_q6k`, so
    /// the indexed-expert / combine source transforms in core.rs apply
    /// unchanged. The dequant loop packs each 4-byte ql/qh chunk into a
    /// uint with ONE aligned uint load when the block base is 4-aligned,
    /// or two overlapping aligned uint loads when it is 2-mod-4 (a Q6_K
    /// block is 210 bytes so block bases alternate; tensor bases are
    /// 256B-aligned via Runtime::stage, expert strides are 4-divisible
    /// because rows % 4 == 0, and first_row is always even, so parity is
    /// exactly ((row*nb + i) & 1)). Replaces 12 scalar uchar loads per
    /// block-row with 3 (aligned) or 6 (odd) uint loads.
    pub fn msl_q6k_vec(&self, rows: usize, cols: usize, cap: f32) -> String {
        assert!(cols % 256 == 0, "q6k cols must be a multiple of 256");
        assert!(rows % 4 == 0, "q6k rows must be a multiple of 4");
        assert!(self.eps().is_none(), "msl_q6k_vec does not yet lower RmsNorm");
        let nsg: usize = {
            let ov = crate::keel::q6k_nsg_override();
            if ov > 0 && rows % (2 * ov) == 0 { ov } else if rows % 8 == 0 { 4 } else { 2 }
        };
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k", self.name);
        let cap_code = if cap > 0.0 {
            format!(
                "        t0 = {cap:?}f * tanh(clamp(t0 / {cap:?}f, -15.0f, 15.0f));\n        t1 = {cap:?}f * tanh(clamp(t1 / {cap:?}f, -15.0f, 15.0f));\n"
            )
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q6_K vec (ROUND8): uint-packed plane loads, statically specialized
// on (rows, cols, cap), no Params buffer, {nsg} simdgroups x 2 rows per TG.
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 2u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint tid = lane / 2u;
    const uint ix  = lane % 2u;
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (uint i = ix; i < {nb}u; i += 2u) {{
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
        device const uchar* blk = rows + ulong(i) * 210ul;
        #pragma unroll
        for (uint row = 0; row < 2; row++) {{
            device const uchar* rb = blk + ulong(row) * {row_bytes}ul;
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = rb + 128 + q_off_h;
            device const char* sc = (device const char*)(rb + 192 + is);
            float d = float(*(device const half*)(rb + 208));
            uchar4 a4, b4, h4;
            if ((((row * {nb}u) + i) & 1u) == 0u) {{
                a4 = *(device const uchar4*)(q1);
                b4 = *(device const uchar4*)(q2);
                h4 = *(device const uchar4*)(qh);
            }} else {{
                a4 = as_type<uchar4>((*(device const uint*)(q1 - 2) >> 16) | (*(device const uint*)(q1 + 2) << 16));
                b4 = as_type<uchar4>((*(device const uint*)(q2 - 2) >> 16) | (*(device const uint*)(q2 + 2) << 16));
                h4 = as_type<uchar4>((*(device const uint*)(qh - 2) >> 16) | (*(device const uint*)(qh + 2) << 16));
            }}
            float4 sums = float4(0.0f);
            #pragma unroll
            for (uint l = 0; l < 4; l++) {{
                uint q1b = a4[l];
                uint q2b = b4[l];
                uint qhb = h4[l];
                sums.x += ya[l] * (float(int((q1b & 0x0Fu) | ((qhb & 0x03u) << 4))) - 32.0f);
                sums.y += yb[l] * (float(int((q2b & 0x0Fu) | ((qhb & 0x0Cu) << 2))) - 32.0f);
                sums.z += yc[l] * (float(int((q1b >> 4) | (qhb & 0x30u))) - 32.0f);
                sums.w += yd[l] * (float(int((q2b >> 4) | ((qhb & 0xC0u) >> 2))) - 32.0f);
            }}
            float tot = d * (sums.x * float(sc[0]) + sums.y * float(sc[2])
                           + sums.z * float(sc[4]) + sums.w * float(sc[6]));
            if (row == 0) {{ sumf0 += tot; }} else {{ sumf1 += tot; }}
        }}
    }}
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    if (lane == 0u) {{
{cap_code}        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
    }}
}}
"#
        )
    }

    /// ROUND8 (copy-only): 4-rows-per-simdgroup variant of `msl_q6k`
    /// (stock scalar-load dequant body), for the indexed-expert path.
    /// Mirrors the fast indexed Q4_K geometry (4 rows/SG) to double the
    /// independent accumulation chains per thread. Signature matches
    /// `msl_q6k` so `indexed_expert_msl` applies unchanged; the
    /// `first_row` line differs (* 4u), so the dormant combine transform
    /// (no live callers) must not be paired with this generator.
    pub fn msl_q6k_rpt(&self, rows: usize, cols: usize) -> String {
        assert!(cols % 256 == 0, "q6k cols must be a multiple of 256");
        assert!(rows % 8 == 0, "q6k rpt rows must be a multiple of 8");
        assert!(self.eps().is_none(), "msl_q6k_rpt does not yet lower RmsNorm");
        let nsg: usize = if rows % 16 == 0 { 4 } else { 2 };
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k", self.name);
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q6_K rpt4 (ROUND8): stock dot core, {nsg} simdgroups x 4 rows per TG.
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 4u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint tid = lane / 2u;
    const uint ix  = lane % 2u;
    const uint ip  = tid / 8u;
    const uint il  = tid % 8u;
    const uint l0  = 4u * il;
    const uint is  = 8u * ip + l0 / 16u;
    const uint y_off   = 128u * ip + l0;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;
    for (uint i = ix; i < {nb}u; i += 2u) {{
        device const float* y1 = x + i * 256u + y_off;
        float4 ya = *(device const float4*)(y1);
        float4 yb = *(device const float4*)(y1 + 32u);
        float4 yc = *(device const float4*)(y1 + 64u);
        float4 yd = *(device const float4*)(y1 + 96u);
        device const uchar* blk = rows + ulong(i) * 210ul;
        #pragma unroll
        for (uint row = 0; row < 4; row++) {{
            device const uchar* rb = blk + ulong(row) * {row_bytes}ul;
            device const uchar* q1 = rb + q_off_l;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = rb + 128 + q_off_h;
            device const char* sc = (device const char*)(rb + 192 + is);
            float d = float(*(device const half*)(rb + 208));
            float4 sums = float4(0.0f);
            #pragma unroll
            for (uint l = 0; l < 4; l++) {{
                uint q1b = q1[l];
                uint q2b = q2[l];
                uint qhb = qh[l];
                sums.x += ya[l] * (float(int((q1b & 0x0Fu) | ((qhb & 0x03u) << 4))) - 32.0f);
                sums.y += yb[l] * (float(int((q2b & 0x0Fu) | ((qhb & 0x0Cu) << 2))) - 32.0f);
                sums.z += yc[l] * (float(int((q1b >> 4) | (qhb & 0x30u))) - 32.0f);
                sums.w += yd[l] * (float(int((q2b >> 4) | ((qhb & 0xC0u) >> 2))) - 32.0f);
            }}
            float tot = d * (sums.x * float(sc[0]) + sums.y * float(sc[2])
                           + sums.z * float(sc[4]) + sums.w * float(sc[6]));
            if (row == 0) {{ sumf0 += tot; }} else if (row == 1) {{ sumf1 += tot; }} else if (row == 2) {{ sumf2 += tot; }} else {{ sumf3 += tot; }}
        }}
    }}
    float t0 = simd_sum(sumf0);
    float t1 = simd_sum(sumf1);
    float t2 = simd_sum(sumf2);
    float t3 = simd_sum(sumf3);
    if (lane == 0u) {{
        if (first_row < {rows}u) y[first_row] = t0;
        if (first_row + 1u < {rows}u) y[first_row + 1u] = t1;
        if (first_row + 2u < {rows}u) y[first_row + 2u] = t2;
        if (first_row + 3u < {rows}u) y[first_row + 3u] = t3;
    }}
}}
"#
        )
    }

    /// Emit the barrier + `simdgroup_half8x8 -> simdgroup_float8x8` MMA step for one 32-column
    /// tile (`sa` half stride `32` already populated at `sa + sa_off`).
    /// Uses `DIRECT_B` (reads `x_ht[cols][k_pad]` half directly via non-transposed `simdgroup_load`
    /// with `streamB` — zero `sb` threadgroup buffer, zero `LoadB`, zero `float->half` casts,
    /// and swapped grid `tg.x = M-tile, tg.y = N-tile` so all 16 cores share `x_ht` hot in L2/SLC).
    fn emit_f16_mma_direct_chunk(sa_ptr: &str, x_base_expr: &str) -> String {
        format!(
            r#"            {{
                uint xb_tile = {x_base_expr};
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
                    simdgroup_load(ma0, {sa_ptr} + (sg_m * 32u + 0u)  * 32u + ks, 32u);
                    simdgroup_load(ma1, {sa_ptr} + (sg_m * 32u + 8u)  * 32u + ks, 32u);
                    simdgroup_load(ma2, {sa_ptr} + (sg_m * 32u + 16u) * 32u + ks, 32u);
                    simdgroup_load(ma3, {sa_ptr} + (sg_m * 32u + 24u) * 32u + ks, 32u);
                    simdgroup_load(mb, x_ht + ulong(xb_tile + ks) * k_pad + n_base + sg_n * 32u + 0u,  k_pad);
                    simdgroup_multiply_accumulate(c00, ma0, mb, c00);
                    simdgroup_multiply_accumulate(c10, ma1, mb, c10);
                    simdgroup_multiply_accumulate(c20, ma2, mb, c20);
                    simdgroup_multiply_accumulate(c30, ma3, mb, c30);
                    simdgroup_load(mb, x_ht + ulong(xb_tile + ks) * k_pad + n_base + sg_n * 32u + 8u,  k_pad);
                    simdgroup_multiply_accumulate(c01, ma0, mb, c01);
                    simdgroup_multiply_accumulate(c11, ma1, mb, c11);
                    simdgroup_multiply_accumulate(c21, ma2, mb, c21);
                    simdgroup_multiply_accumulate(c31, ma3, mb, c31);
                    simdgroup_load(mb, x_ht + ulong(xb_tile + ks) * k_pad + n_base + sg_n * 32u + 16u, k_pad);
                    simdgroup_multiply_accumulate(c02, ma0, mb, c02);
                    simdgroup_multiply_accumulate(c12, ma1, mb, c12);
                    simdgroup_multiply_accumulate(c22, ma2, mb, c22);
                    simdgroup_multiply_accumulate(c32, ma3, mb, c32);
                    simdgroup_load(mb, x_ht + ulong(xb_tile + ks) * k_pad + n_base + sg_n * 32u + 24u, k_pad);
                    simdgroup_multiply_accumulate(c03, ma0, mb, c03);
                    simdgroup_multiply_accumulate(c13, ma1, mb, c13);
                    simdgroup_multiply_accumulate(c23, ma2, mb, c23);
                    simdgroup_multiply_accumulate(c33, ma3, mb, c33);
                }}
            }}
"#
        )
    }

    fn emit_f16_mma_tile(x_base_expr: &str) -> String {
        let chunk = Self::emit_f16_mma_direct_chunk("sa", x_base_expr);
        format!(
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n{chunk}            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    }

    /// Emit a single-barrier `BK=64` split-32 (`sa[0..2047]` + `sa[2048..4095]` = `8 KB` total!)
    /// DIRECT_B MMA step: half the threadgroup barriers of `BK=32` with the exact same `8 KB`
    /// threadgroup memory footprint as the 2-pass FP32 epilogue!
    fn emit_f16_mma_tile_bk64(x_base_lo: &str, x_base_hi: &str) -> String {
        let c0 = Self::emit_f16_mma_direct_chunk("sa", x_base_lo);
        let c1 = Self::emit_f16_mma_direct_chunk("(sa + 2048u)", x_base_hi);
        format!(
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n{c0}{c1}            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    }

    /// Q4-D stage 9: weight-residual MMA step for a 32-column
    /// tile — the same DIRECT_B chunk run over BOTH weight
    /// planes: the fp16 hi tile at `sa` and the residual (lo)
    /// tile at `sa + 2048`, against the same activation tile.
    /// The pair reconstructs each dequantized weight to ~2^-22
    /// relative (the stock fp16 tile alone is ~2^-11), at 2x the
    /// MMA count of `emit_f16_mma_tile`.
    fn emit_f16_mma_tile_wres(x_base_expr: &str) -> String {
        let c0 = Self::emit_f16_mma_direct_chunk("sa", x_base_expr);
        let c1 = Self::emit_f16_mma_direct_chunk("(sa + 2048u)", x_base_expr);
        format!(
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n{c0}{c1}            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    }

    /// Q4-D stage 9: BK=64 split-32 weight-residual step — four
    /// chunks over the plane layout [hiA | hiB | loA | loB]
    /// (2048 halves each, 16 KB total): hi half-tiles at `sa`
    /// and `sa + 2048`, their residual planes at `sa + 4096`
    /// and `sa + 6144`.
    fn emit_f16_mma_tile_bk64_wres(x_base_lo: &str, x_base_hi: &str) -> String {
        let c0 = Self::emit_f16_mma_direct_chunk("sa", x_base_lo);
        let c1 = Self::emit_f16_mma_direct_chunk("(sa + 4096u)", x_base_lo);
        let c2 = Self::emit_f16_mma_direct_chunk("(sa + 2048u)", x_base_hi);
        let c3 = Self::emit_f16_mma_direct_chunk("(sa + 6144u)", x_base_hi);
        format!(
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n{c0}{c1}{c2}{c3}            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    }

    /// Q4-D stage 10: fused 3-product weight-residual MMA step
    /// for a 32-column tile — ONE step accumulating
    /// hi_w.x_hi + lo_w.x_hi + hi_w.x_lo into the same
    /// accumulators, dropping only the lo_w.x_lo term (~2^-33
    /// relative, the product of the two residuals the stage-9
    /// decomposition priced as second-order). Against stage 9's
    /// combo B (two `bw` dispatches = 4 chunks + 2 dequant
    /// passes + a caller-side add), this is 3 chunks, 1 dequant
    /// pass, no second output. Buffer(1) holds both split
    /// activation planes back to back ([hi | lo], each
    /// inn x k_pad halves); `plane` is the lo plane's K-axis
    /// offset in elements (= inn).
    fn emit_f16_mma_tile_wres3(x_base_expr: &str, plane: usize) -> String {
        let c0 = Self::emit_f16_mma_direct_chunk("sa", x_base_expr);
        let c1 = Self::emit_f16_mma_direct_chunk("(sa + 2048u)", x_base_expr);
        let c2 = Self::emit_f16_mma_direct_chunk("sa", &format!("({x_base_expr}) + {plane}u"));
        format!(
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n{c0}{c1}{c2}            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    }

    /// Q4-D stage 10: BK=64 fused 3-product step — six chunks
    /// over the [hiA | hiB | loA | loB] plane layout (2048
    /// halves each): both weight planes against x_hi (4
    /// chunks), the hi weight plane against x_lo (2 chunks);
    /// the two lo_w.x_lo chunks are dropped.
    fn emit_f16_mma_tile_bk64_wres3(x_base_lo: &str, x_base_hi: &str, plane: usize) -> String {
        let c0 = Self::emit_f16_mma_direct_chunk("sa", x_base_lo);
        let c1 = Self::emit_f16_mma_direct_chunk("(sa + 4096u)", x_base_lo);
        let c2 = Self::emit_f16_mma_direct_chunk("(sa + 2048u)", x_base_hi);
        let c3 = Self::emit_f16_mma_direct_chunk("(sa + 6144u)", x_base_hi);
        let c4 = Self::emit_f16_mma_direct_chunk("sa", &format!("({x_base_lo}) + {plane}u"));
        let c5 = Self::emit_f16_mma_direct_chunk("(sa + 2048u)", &format!("({x_base_hi}) + {plane}u"));
        format!(
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n{c0}{c1}{c2}{c3}{c4}{c5}            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        )
    }

    /// Emit a complete 2D-grid `BM=64, BN=64` DIRECT_B (`4–8 KB` TG mem, swapped grid, 2-pass FP32
    /// epilogue) `simdgroup_half8x8 -> simdgroup_float8x8` prefill kernel wrapping `k_loop_body`.
    /// Buffer(1) is pre-transposed `x_ht[cols][k_pad]` (`half`, produced by `keel_f32_to_f16_t`);
    /// Buffer(3) is `constant uint2& kp` (`kp.x = k_len`, `kp.y = k_pad`).
    fn emit_f16_mma_kernel(
        fn_name: &str,
        rows: usize,
        row_bytes: usize,
        cap: f32,
        sa_halfs: usize,
        k_loop_body: &str,
    ) -> String {
        let shm_f4 = (sa_halfs * 2).max(32 * 64 * 4).div_ceil(16);
        let cap_expr = if cap > 0.0 {
            format!("{cap:?}f * tanh(clamp(v / {cap:?}f, -15.0f, 15.0f))")
        } else {
            "v".to_string()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const half* x_ht [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint2& kp [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{{
    const uint k_len = kp.x;
    const uint k_pad = kp.y;
    const uint tid = tid2.x;
    const uint tg_row = tg.x * 64u;
    const uint n_base = tg.y * 64u;
    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint r_loc = tid >> 1u;
    const uint t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;

    threadgroup float4 shm4[{shm_f4}]; // aliases sa (4–8 KB) and 2-pass FP32 epilogue sc[32*64] (8 KB)
    threadgroup float* sc = (threadgroup float*)shm4;
    threadgroup half* sa = (threadgroup half*)shm4;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
{k_loop_body}
    uint n_lim = (k_len > n_base) ? min(64u, k_len - n_base) : 0u;
    if (sg_m == 0u) {{
        simdgroup_store(c00, sc + 0u  * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c01, sc + 0u  * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c02, sc + 0u  * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c03, sc + 0u  * 64u + (sg_n * 32u + 24u), 64u);
        simdgroup_store(c10, sc + 8u  * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c11, sc + 8u  * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c12, sc + 8u  * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c13, sc + 8u  * 64u + (sg_n * 32u + 24u), 64u);
        simdgroup_store(c20, sc + 16u * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c21, sc + 16u * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c22, sc + 16u * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c23, sc + 16u * 64u + (sg_n * 32u + 24u), 64u);
        simdgroup_store(c30, sc + 24u * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c31, sc + 24u * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c32, sc + 24u * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c33, sc + 24u * 64u + (sg_n * 32u + 24u), 64u);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32u * n_lim; idx += 128u) {{
        uint pl = idx >> 5u;
        uint r = idx & 31u;
        if (tg_row + r < {rows}u) {{
            float v = sc[r * 64u + pl];
            y[ulong(n_base + pl) * {rows}ul + tg_row + r] = {cap_expr};
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_m == 1u) {{
        simdgroup_store(c00, sc + 0u  * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c01, sc + 0u  * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c02, sc + 0u  * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c03, sc + 0u  * 64u + (sg_n * 32u + 24u), 64u);
        simdgroup_store(c10, sc + 8u  * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c11, sc + 8u  * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c12, sc + 8u  * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c13, sc + 8u  * 64u + (sg_n * 32u + 24u), 64u);
        simdgroup_store(c20, sc + 16u * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c21, sc + 16u * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c22, sc + 16u * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c23, sc + 16u * 64u + (sg_n * 32u + 24u), 64u);
        simdgroup_store(c30, sc + 24u * 64u + (sg_n * 32u + 0u),  64u);
        simdgroup_store(c31, sc + 24u * 64u + (sg_n * 32u + 8u),  64u);
        simdgroup_store(c32, sc + 24u * 64u + (sg_n * 32u + 16u), 64u);
        simdgroup_store(c33, sc + 24u * 64u + (sg_n * 32u + 24u), 64u);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32u * n_lim; idx += 128u) {{
        uint pl = idx >> 5u;
        uint r = idx & 31u;
        if (tg_row + 32u + r < {rows}u) {{
            float v = sc[r * 64u + pl];
            y[ulong(n_base + pl) * {rows}ul + tg_row + 32u + r] = {cap_expr};
        }}
    }}
}}
"#,
            rows_m1 = rows - 1
        )
    }

    /// Lower a batched Q4MatVec kernel for `k` positions (`k` in `2..=512`):
    /// - `k >= 9`: 2D-grid `BM=64, BN=64, BK=32` DIRECT_B `simdgroup_half8x8 -> float8x8`.
    /// - `k in 2..=8`: coalesced lane4 (stride 8 blocks) + threadgroup-staged activations.
    /// Dispatch: `mma_f16_grid_2d(rows, k)` for `k >= 9`, `q4_batch_grid(rows, k)` for `k <= 8`.
    pub fn msl_q4_batch(&self, rows: usize, cols: usize, k: usize, fp16_act: bool) -> String {
        assert!(cols % 32 == 0, "q4_batch requires cols % 32 == 0");
        assert!(rows > 0 && k >= 2 && k <= 512, "q4_batch requires rows>0, k in 2..=512");
        let nb = cols / 32;
        let row_bytes = nb * 18;
        let fn_name = format!("keel_{}_q4_b", self.name);

        if k >= 9 {
            let mma_tile = Self::emit_f16_mma_tile("b * 32u");
            let k_loop = format!(
                r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 18ul;
        half hd = *(device const half*)blk;
        half m8 = -8.0h * hd;
        threadgroup half4* da = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {{
            uchar4 q = uchar4(*(device const packed_uchar4*)(blk + 2u + j * 4u));
            uchar4 nib = (t_half == 0u) ? (q & uchar(0x0Fu)) : (q >> uchar(4u));
            da[j] = fma(half4(nib), hd, m8);
        }}
{mma_tile}    }}"#
            );
            return Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 32, &k_loop);
        }

        assert!(cols % 256 == 0, "q4_batch k<=8 requires cols % 256 == 0");
        assert!(rows % 16 == 0, "q4_batch k<=8 requires rows % 16 == 0");
        let nr = 4usize;
        let nsg = 4usize;
        let nt = nsg * 32;

        let mut s_decl = String::new();
        let mut row_body = String::new();
        let mut s_red = String::new();
        let mut s_write = String::new();

        if fp16_act && k >= 3 {
            for r in 0..nr {
                for p in 0..k {
                    s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                }
                let off = r * row_bytes;
                row_body.push_str(&format!(
                    r#"        {{
            device const uchar* br = blk + {off}ul;
            float d = float(*(device const half*)br);
            packed_ushort2 q = *(device const packed_ushort2*)((device const ushort*)(br + 2) + il_half);
            uint q0 = q[0], q1 = q[1];
            half4 wlo = half4(
                half(int(q0 & 0x000Fu) - 8),
                half(int((q0 >> 8u) & 0x000Fu) - 8),
                half(int(q1 & 0x000Fu) - 8),
                half(int((q1 >> 8u) & 0x000Fu) - 8));
            half4 whi = half4(
                half(int((q0 >> 4u) & 0x000Fu) - 8),
                half(int(q0 >> 12u) - 8),
                half(int((q1 >> 4u) & 0x000Fu) - 8),
                half(int(q1 >> 12u) - 8));
"#
                ));
                for p in 0..k {
                    row_body.push_str(&format!(
                        r#"            {{
                threadgroup const half4* yp = (threadgroup const half4*)(y_sh + ({p}u * 32u + lane) * 8u);
                s_{r}_{p} += d * (float(dot(wlo, yp[0])) + float(dot(whi, yp[1])));
            }}
"#
                    ));
                }
                row_body.push_str("        }\n");
                for p in 0..k {
                    let yoff = p * rows;
                    s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                    s_write.push_str(&format!("        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"));
                }
            }
            format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 2u;
    const uint il_half = il >> 1u;
    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;
    threadgroup half y_sh[{k} * 32 * 8];
{s_decl}    for (uint b0 = 0u; b0 < {nb}u; b0 += 8u) {{
        for (uint idx = tid; idx < {k}u * 32u; idx += {nt}u) {{
            uint p = idx >> 5u;
            uint ln = idx & 31u;
            uint l_ix = ln >> 2u;
            uint l_il = (ln & 3u) << 2u;
            device const float* yb = x + ulong(p) * {cols}ul + (b0 + l_ix) * 32u + l_il;
            threadgroup half4* yd = (threadgroup half4*)(y_sh + idx * 8u);
            yd[0] = half4(*(device const float4*)(yb));
            yd[1] = half4(*(device const float4*)(yb + 16u));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar* blk = rows_p + ulong(b0 + ix) * 18ul;
{row_body}        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
            )
        } else {
            for r in 0..nr {
                for p in 0..k {
                    s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                }
                let off = r * row_bytes;
                row_body.push_str(&format!(
                    r#"        {{
            device const uchar* br = blk + {off}ul;
            float d = float(*(device const half*)br);
            packed_ushort2 q = *(device const packed_ushort2*)((device const ushort*)(br + 2) + il_half);
            uint q0 = q[0], q1 = q[1];
            float m0 = float(q0 & 0x000Fu);
            float m1 = float(q0 & 0x0F00u);
            float m2 = float(q0 & 0x00F0u);
            float m3 = float(q0 & 0xF000u);
            float m4 = float(q1 & 0x000Fu);
            float m5 = float(q1 & 0x0F00u);
            float m6 = float(q1 & 0x00F0u);
            float m7 = float(q1 & 0xF000u);
"#
                ));
                for p in 0..k {
                    row_body.push_str(&format!(
                        r#"            {{
                threadgroup const float* yp = y_sh + ({p}u * 32u + lane) * 8u;
                float a0 = yp[0] * m0 + yp[2] * m4;
                float a1 = yp[1] * m1 + yp[3] * m5;
                float a2 = yp[4] * m2 + yp[6] * m6;
                float a3 = yp[5] * m3 + yp[7] * m7;
                s_{r}_{p} += d * (sy_sh[{p}u * 32u + lane] * -8.0f + a0 + a1 + a2 + a3);
            }}
"#
                    ));
                }
                row_body.push_str("        }\n");
                for p in 0..k {
                    let yoff = p * rows;
                    s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                    s_write.push_str(&format!("        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"));
                }
            }
            format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 2u;
    const uint il_half = il >> 1u;
    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;
    threadgroup float y_sh[{k} * 32 * 8];
    threadgroup float sy_sh[{k} * 32];
{s_decl}    for (uint b0 = 0u; b0 < {nb}u; b0 += 8u) {{
        for (uint idx = tid; idx < {k}u * 32u; idx += {nt}u) {{
            uint p = idx >> 5u;
            uint ln = idx & 31u;
            uint l_ix = ln >> 2u;
            uint l_il = (ln & 3u) << 2u;
            device const float* yb = x + ulong(p) * {cols}ul + (b0 + l_ix) * 32u + l_il;
            float4 a = *(device const float4*)(yb);
            float4 b = *(device const float4*)(yb + 16u);
            sy_sh[idx] = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
            threadgroup float* yd = y_sh + idx * 8u;
            yd[0] = a.x; yd[1] = a.y * 0.00390625f; yd[2] = a.z; yd[3] = a.w * 0.00390625f;
            yd[4] = b.x * 0.0625f; yd[5] = b.y * 0.000244140625f; yd[6] = b.z * 0.0625f; yd[7] = b.w * 0.000244140625f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar* blk = rows_p + ulong(b0 + ix) * 18ul;
{row_body}        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
            )
        }
    }

    /// Lower a batched Q6KMatVec kernel for `k` positions (`k` in `2..=64`) with optional softcap.
    /// - `k in 9..=64` with `fp16_mma = true`: `64 x 32/64` `simdgroup_half8x8 -> float8x8`.
    /// - `k in 9..=32` with `fp16_mma = false`: pure-FP32 `simdgroup_float8x8` (`64x32`).
    /// - `!fp16_act && k in 5..=8`: pure-FP32 `simdgroup_float8x8` (`64x8`, 64 rows/TG).
    /// - `k <= 4` or `fp16_act`: TG-staged 8 rows/TG (`q6k_grid`).
    /// Dispatch: `q6k_batch_grid(rows, k, fp16_act)`.
    pub fn msl_q6k_batch(&self, rows: usize, cols: usize, cap: f32, k: usize, fp16_act: bool) -> String {
        self.msl_q6k_batch_ex(rows, cols, cap, k, fp16_act, true)
    }

    pub fn msl_q6k_batch_ex(
        &self,
        rows: usize,
        cols: usize,
        cap: f32,
        k: usize,
        fp16_act: bool,
        fp16_mma: bool,
    ) -> String {
        assert!(cols % 256 == 0 && rows % 4 == 0 && k >= 2 && k <= 512);
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k_b", self.name);

        if k >= 9 && fp16_mma {
            let mma_q02 = Self::emit_f16_mma_tile_bk64("b * 256u + n * 128u", "b * 256u + n * 128u + 64u");
            let mma_q13 = Self::emit_f16_mma_tile_bk64("b * 256u + n * 128u + 32u", "b * 256u + n * 128u + 96u");
            // Vectorized 2B-aligned ushort loads + BK=64 paired (q0,q2) and (q1,q3) (half barriers, same 8 KB TG mem!)
            let k_loop = format!(
                r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 210ul;
        half d = *(device const half*)(blk + 208u);
        #pragma unroll
        for (uint n = 0u; n < 2u; n++) {{
            device const ushort* ql0p = (device const ushort*)(blk + n * 64u + t_half * 16u);
            device const ushort* ql1p = ql0p + 16u;
            device const ushort* qhp  = (device const ushort*)(blk + 128u + n * 32u + t_half * 16u);
            device const char* sc = (device const char*)(blk + 192u + n * 8u + t_half);
            half ds0 = d * half(sc[0]), ds1 = d * half(sc[2]), ds2 = d * half(sc[4]), ds3 = d * half(sc[6]);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* d1 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            uchar4 h0 = as_type<uchar4>(ushort2(qhp[0], qhp[1])), h1 = as_type<uchar4>(ushort2(qhp[2], qhp[3]));
            uchar4 h2 = as_type<uchar4>(ushort2(qhp[4], qhp[5])), h3 = as_type<uchar4>(ushort2(qhp[6], qhp[7]));
            {{
                uchar4 l0 = as_type<uchar4>(ushort2(ql0p[0], ql0p[1])), l1 = as_type<uchar4>(ushort2(ql0p[2], ql0p[3]));
                uchar4 l2 = as_type<uchar4>(ushort2(ql0p[4], ql0p[5])), l3 = as_type<uchar4>(ushort2(ql0p[6], ql0p[7]));
                half m0 = -32.0h * ds0, m2 = -32.0h * ds2;
                d0[0] = fma(half4((l0 & uchar(0x0Fu)) | ((h0 & uchar(0x03u)) << uchar(4u))), ds0, m0);
                d0[1] = fma(half4((l1 & uchar(0x0Fu)) | ((h1 & uchar(0x03u)) << uchar(4u))), ds0, m0);
                d0[2] = fma(half4((l2 & uchar(0x0Fu)) | ((h2 & uchar(0x03u)) << uchar(4u))), ds0, m0);
                d0[3] = fma(half4((l3 & uchar(0x0Fu)) | ((h3 & uchar(0x03u)) << uchar(4u))), ds0, m0);
                d1[0] = fma(half4((l0 >> uchar(4u)) | (h0 & uchar(0x30u))), ds2, m2);
                d1[1] = fma(half4((l1 >> uchar(4u)) | (h1 & uchar(0x30u))), ds2, m2);
                d1[2] = fma(half4((l2 >> uchar(4u)) | (h2 & uchar(0x30u))), ds2, m2);
                d1[3] = fma(half4((l3 >> uchar(4u)) | (h3 & uchar(0x30u))), ds2, m2);
{mma_q02}            }}
            {{
                uchar4 l0 = as_type<uchar4>(ushort2(ql1p[0], ql1p[1])), l1 = as_type<uchar4>(ushort2(ql1p[2], ql1p[3]));
                uchar4 l2 = as_type<uchar4>(ushort2(ql1p[4], ql1p[5])), l3 = as_type<uchar4>(ushort2(ql1p[6], ql1p[7]));
                half m1 = -32.0h * ds1, m3 = -32.0h * ds3;
                d0[0] = fma(half4((l0 & uchar(0x0Fu)) | ((h0 & uchar(0x0Cu)) << uchar(2u))), ds1, m1);
                d0[1] = fma(half4((l1 & uchar(0x0Fu)) | ((h1 & uchar(0x0Cu)) << uchar(2u))), ds1, m1);
                d0[2] = fma(half4((l2 & uchar(0x0Fu)) | ((h2 & uchar(0x0Cu)) << uchar(2u))), ds1, m1);
                d0[3] = fma(half4((l3 & uchar(0x0Fu)) | ((h3 & uchar(0x0Cu)) << uchar(2u))), ds1, m1);
                d1[0] = fma(half4((l0 >> uchar(4u)) | ((h0 & uchar(0xC0u)) >> uchar(2u))), ds3, m3);
                d1[1] = fma(half4((l1 >> uchar(4u)) | ((h1 & uchar(0xC0u)) >> uchar(2u))), ds3, m3);
                d1[2] = fma(half4((l2 >> uchar(4u)) | ((h2 & uchar(0xC0u)) >> uchar(2u))), ds3, m3);
                d1[3] = fma(half4((l3 >> uchar(4u)) | ((h3 & uchar(0xC0u)) >> uchar(2u))), ds3, m3);
{mma_q13}            }}
        }}
    }}"#
            );
            return Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, cap, 64 * 64, &k_loop);
        }

        if !fp16_act && k >= 5 {
            assert!(k <= 32, "pure-FP32 q6k batch requires k <= 32");
            let cap_expr = if cap > 0.0 {
                format!("{cap:?}f * tanh(clamp(v / {cap:?}f, -15.0f, 15.0f))")
            } else {
                "v".to_string()
            };
            if k >= 9 {
                return format!(
                    r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u, t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;

    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 210ul;
        float d = float(*(device const half*)(blk + 208u));
        #pragma unroll
        for (uint n = 0u; n < 2u; n++) {{
            device const uchar* ql = blk + n * 64u + t_half * 16u;
            device const uchar* qh = blk + 128u + n * 32u + t_half * 16u;
            device const char* sc = (device const char*)(blk + 192u + n * 8u + t_half);
            float ds[4] = {{ d * float(sc[0]), d * float(sc[2]), d * float(sc[4]), d * float(sc[6]) }};
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {{
                threadgroup float* da = sa + r_loc * 32u + t_half * 16u;
                float dsc = ds[q];
                #pragma unroll
                for (uint l = 0u; l < 16u; l++) {{
                    uint qhl = qh[l];
                    int val;
                    if (q == 0u) val = int((ql[l] & 0x0Fu) | ((qhl & 0x03u) << 4u)) - 32;
                    else if (q == 1u) val = int((ql[l + 32u] & 0x0Fu) | (((qhl >> 2u) & 0x03u) << 4u)) - 32;
                    else if (q == 2u) val = int((ql[l] >> 4u) | (((qhl >> 4u) & 0x03u) << 4u)) - 32;
                    else val = int((ql[l + 32u] >> 4u) | (((qhl >> 6u) & 0x03u) << 4u)) - 32;
                    da[l] = dsc * float(val);
                }}
                uint x_base = b * 256u + n * 128u + q * 32u;
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
                    uint col = idx >> 5u, p = idx & 31u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
                    simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
                    simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
                    simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
                    simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
                    simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
                    simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
                    simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
                    simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
                    simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
                    simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}
    simdgroup_store(c00, sa + (sg * 16u) * 32u + 0u, 32u);
    simdgroup_store(c01, sa + (sg * 16u) * 32u + 8u, 32u);
    simdgroup_store(c02, sa + (sg * 16u) * 32u + 16u, 32u);
    simdgroup_store(c03, sa + (sg * 16u) * 32u + 24u, 32u);
    simdgroup_store(c10, sa + (sg * 16u + 8u) * 32u + 0u, 32u);
    simdgroup_store(c11, sa + (sg * 16u + 8u) * 32u + 8u, 32u);
    simdgroup_store(c12, sa + (sg * 16u + 8u) * 32u + 16u, 32u);
    simdgroup_store(c13, sa + (sg * 16u + 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {{
        uint r = idx >> 5u, p = idx & 31u;
        if (tg_row + r < {rows}u && p < {k}u) {{
            float v = sa[idx];
            y[ulong(p) * {rows}ul + tg_row + r] = {cap_expr};
        }}
    }}
}}
"#,
                    rows_m1 = rows - 1
                );
            } else {
                return format!(
                    r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u, t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;

    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 8];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 210ul;
        float d = float(*(device const half*)(blk + 208u));
        #pragma unroll
        for (uint n = 0u; n < 2u; n++) {{
            device const uchar* ql = blk + n * 64u + t_half * 16u;
            device const uchar* qh = blk + 128u + n * 32u + t_half * 16u;
            device const char* sc = (device const char*)(blk + 192u + n * 8u + t_half);
            float ds[4] = {{ d * float(sc[0]), d * float(sc[2]), d * float(sc[4]), d * float(sc[6]) }};
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {{
                threadgroup float* da = sa + r_loc * 32u + t_half * 16u;
                float dsc = ds[q];
                #pragma unroll
                for (uint l = 0u; l < 16u; l++) {{
                    uint qhl = qh[l];
                    int val;
                    if (q == 0u) val = int((ql[l] & 0x0Fu) | ((qhl & 0x03u) << 4u)) - 32;
                    else if (q == 1u) val = int((ql[l + 32u] & 0x0Fu) | (((qhl >> 2u) & 0x03u) << 4u)) - 32;
                    else if (q == 2u) val = int((ql[l] >> 4u) | (((qhl >> 4u) & 0x03u) << 4u)) - 32;
                    else val = int((ql[l + 32u] >> 4u) | (((qhl >> 6u) & 0x03u) << 4u)) - 32;
                    da[l] = dsc * float(val);
                }}
                uint x_base = b * 256u + n * 128u + q * 32u;
                for (uint idx = tid; idx < 32u * 8u; idx += 128u) {{
                    uint col = idx >> 3u, p = idx & 7u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb;
                    simdgroup_load(mb, sb + ks * 8u, 8u);
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
                    simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}
    simdgroup_store(acc0, sa + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, sa + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * {k}u; idx += 128u) {{
        uint r = idx / {k}u, p = idx % {k}u;
        if (tg_row + r < {rows}u) {{
            float v = sa[r * 8u + p];
            y[ulong(p) * {rows}ul + tg_row + r] = {cap_expr};
        }}
    }}
}}
"#,
                    rows_m1 = rows - 1
                );
            }
        }

        assert!(rows % 8 == 0 && k <= 8, "q6k TG batch requires rows % 8 == 0 and k <= 8");
        let nsg = 4usize;
        let nt = nsg * 32;

        let mut s_decl = String::new();
        let mut p_dots = String::new();
        let mut s_red = String::new();
        let mut s_write = String::new();

        for r in 0..2 {
            for p in 0..k {
                s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                let yoff = p * rows;
                s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                if cap > 0.0 {
                    s_write.push_str(&format!(
                        "        t_{r}_{p} = {cap:?}f * tanh(clamp(t_{r}_{p} / {cap:?}f, -15.0f, 15.0f));\n"
                    ));
                }
                s_write.push_str(&format!("        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"));
            }
        }
        if fp16_act {
            for p in 0..k {
                p_dots.push_str(&format!(
                    r#"                {{
                    threadgroup const half4* yp = (threadgroup const half4*)(y_sh + ({p}u * 32u + lane) * 16u);
                    float tot = d * (float(dot(wa, yp[0])) * sc0 + float(dot(wb, yp[1])) * sc2
                                   + float(dot(wc, yp[2])) * sc4 + float(dot(wd, yp[3])) * sc6);
                    if (row == 0u) s_0_{p} += tot; else s_1_{p} += tot;
                }}
"#
                ));
            }
            format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 2u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint ltid = lane / 2u;
    const uint ix   = lane % 2u;
    const uint ip   = ltid / 8u;
    const uint il   = ltid % 8u;
    const uint l0   = 4u * il;
    const uint is   = 8u * ip + l0 / 16u;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    threadgroup half y_sh[{k} * 32 * 16];
{s_decl}    for (uint i0 = 0u; i0 < {nb}u; i0 += 2u) {{
        for (uint idx = tid; idx < {k}u * 32u; idx += {nt}u) {{
            uint p = idx >> 5u;
            uint ln = idx & 31u;
            uint blk_i = i0 + (ln & 1u);
            threadgroup half4* yd = (threadgroup half4*)(y_sh + idx * 16u);
            if (blk_i < {nb}u) {{
                uint lt = ln >> 1u;
                uint yoff = 128u * (lt >> 3u) + 4u * (lt & 7u);
                device const float* y1 = x + ulong(p) * {cols}ul + blk_i * 256u + yoff;
                yd[0] = half4(*(device const float4*)(y1));
                yd[1] = half4(*(device const float4*)(y1 + 32u));
                yd[2] = half4(*(device const float4*)(y1 + 64u));
                yd[3] = half4(*(device const float4*)(y1 + 96u));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint i = i0 + ix;
        if (i < {nb}u) {{
            device const uchar* blk = rows + ulong(i) * 210ul;
            #pragma unroll
            for (uint row = 0u; row < 2u; row++) {{
                device const uchar* rb = blk + ulong(row) * {row_bytes}ul;
                device const uchar* q1 = rb + q_off_l;
                device const uchar* q2 = q1 + 32u;
                device const uchar* qh = rb + 128u + q_off_h;
                device const char* sc = (device const char*)(rb + 192u + is);
                float d = float(*(device const half*)(rb + 208u));
                float sc0 = float(sc[0]), sc2 = float(sc[2]), sc4 = float(sc[4]), sc6 = float(sc[6]);
                half4 wa, wb, wc, wd;
                #pragma unroll
                for (uint l = 0u; l < 4u; l++) {{
                    uint q1b = q1[l];
                    uint q2b = q2[l];
                    uint qhb = qh[l];
                    wa[l] = half(int((q1b & 0x0Fu) | ((qhb & 0x03u) << 4)) - 32);
                    wb[l] = half(int((q2b & 0x0Fu) | ((qhb & 0x0Cu) << 2)) - 32);
                    wc[l] = half(int((q1b >> 4) | (qhb & 0x30u)) - 32);
                    wd[l] = half(int((q2b >> 4) | ((qhb & 0xC0u) >> 2)) - 32);
                }}
{p_dots}            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
            )
        } else {
            // Register-lean FP32 Q6_K batch: process one quarter (float4 w = 4 regs)
            // at a time instead of holding wa..wd (16 regs) simultaneously, restoring
            // high GPU occupancy while staying 100% FP32 exact!
            let mut q_dots = [String::new(), String::new(), String::new(), String::new()];
            let sc_names = ["sc0", "sc2", "sc4", "sc6"];
            for q_idx in 0..4 {
                for p in 0..k {
                    q_dots[q_idx].push_str(&format!(
                        "                {{ threadgroup const float4* yp = (threadgroup const float4*)(y_sh + ({p}u * 32u + lane) * 16u); float t = dot(w, yp[{q_idx}]) * dsc; if (row == 0u) s_0_{p} += t; else s_1_{p} += t; }}\n"
                    ));
                }
            }
            let (qd0, qd1, qd2, qd3) = (&q_dots[0], &q_dots[1], &q_dots[2], &q_dots[3]);
            let _ = sc_names;
            format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * 2u;
    device const uchar* rows = w + ulong(first_row) * {row_bytes}ul;
    const uint ltid = lane / 2u;
    const uint ix   = lane % 2u;
    const uint ip   = ltid / 8u;
    const uint il   = ltid % 8u;
    const uint l0   = 4u * il;
    const uint is   = 8u * ip + l0 / 16u;
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;
    threadgroup float y_sh[{k} * 32 * 16];
{s_decl}    for (uint i0 = 0u; i0 < {nb}u; i0 += 2u) {{
        for (uint idx = tid; idx < {k}u * 32u; idx += {nt}u) {{
            uint p = idx >> 5u;
            uint ln = idx & 31u;
            uint blk_i = i0 + (ln & 1u);
            threadgroup float4* yd = (threadgroup float4*)(y_sh + idx * 16u);
            if (blk_i < {nb}u) {{
                uint lt = ln >> 1u;
                uint yoff = 128u * (lt >> 3u) + 4u * (lt & 7u);
                device const float* y1 = x + ulong(p) * {cols}ul + blk_i * 256u + yoff;
                yd[0] = *(device const float4*)(y1);
                yd[1] = *(device const float4*)(y1 + 32u);
                yd[2] = *(device const float4*)(y1 + 64u);
                yd[3] = *(device const float4*)(y1 + 96u);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint i = i0 + ix;
        if (i < {nb}u) {{
            device const uchar* blk = rows + ulong(i) * 210ul;
            #pragma unroll
            for (uint row = 0u; row < 2u; row++) {{
                device const uchar* rb = blk + ulong(row) * {row_bytes}ul;
                device const uchar* q1 = rb + q_off_l;
                device const uchar* q2 = q1 + 32u;
                device const uchar* qh = rb + 128u + q_off_h;
                device const char* sc = (device const char*)(rb + 192u + is);
                float d = float(*(device const half*)(rb + 208u));
                {{
                    float dsc = d * float(sc[0]);
                    float4 w = float4(
                        float(int((q1[0] & 0x0Fu) | ((qh[0] & 0x03u) << 4)) - 32),
                        float(int((q1[1] & 0x0Fu) | ((qh[1] & 0x03u) << 4)) - 32),
                        float(int((q1[2] & 0x0Fu) | ((qh[2] & 0x03u) << 4)) - 32),
                        float(int((q1[3] & 0x0Fu) | ((qh[3] & 0x03u) << 4)) - 32));
{qd0}                }}
                {{
                    float dsc = d * float(sc[2]);
                    float4 w = float4(
                        float(int((q2[0] & 0x0Fu) | ((qh[0] & 0x0Cu) << 2)) - 32),
                        float(int((q2[1] & 0x0Fu) | ((qh[1] & 0x0Cu) << 2)) - 32),
                        float(int((q2[2] & 0x0Fu) | ((qh[2] & 0x0Cu) << 2)) - 32),
                        float(int((q2[3] & 0x0Fu) | ((qh[3] & 0x0Cu) << 2)) - 32));
{qd1}                }}
                {{
                    float dsc = d * float(sc[4]);
                    float4 w = float4(
                        float(int((q1[0] >> 4) | (qh[0] & 0x30u)) - 32),
                        float(int((q1[1] >> 4) | (qh[1] & 0x30u)) - 32),
                        float(int((q1[2] >> 4) | (qh[2] & 0x30u)) - 32),
                        float(int((q1[3] >> 4) | (qh[3] & 0x30u)) - 32));
{qd2}                }}
                {{
                    float dsc = d * float(sc[6]);
                    float4 w = float4(
                        float(int((q2[0] >> 4) | ((qh[0] & 0xC0u) >> 2)) - 32),
                        float(int((q2[1] >> 4) | ((qh[1] & 0xC0u) >> 2)) - 32),
                        float(int((q2[2] >> 4) | ((qh[2] & 0xC0u) >> 2)) - 32),
                        float(int((q2[3] >> 4) | ((qh[3] & 0xC0u) >> 2)) - 32));
{qd3}                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
            )
        }
    }

    /// Lower a Q4KMatVec program (GGUF block_q4_K, 144 bytes per 256 elements)
    /// to a statically specialized Metal kernel (Keel Q4_K v2):
    /// - 4 simdgroups x 4 rows = 16 rows/TG (128 threads/TG).
    /// - 8 lanes per superblock (4 superblocks per simdgroup/iter): 128-byte coalesced
    ///   `qs[0..127]` reads (2 x ushort4 per lane), 4x fewer scale unpacks vs 32L.
    /// - Branchless `uint` scale unpack + prescaled-activation mask dot (157.1 GB/s cold
    ///   on 12288x4096, 153.2 GB/s cold on 8192x3072 — +69% over v1).
    /// Dispatch: `q4k_grid(rows)` -> `((rows + 15) / 16, 128)`.
    pub fn msl_q4k(&self, rows: usize, cols: usize) -> String {
        self.msl_q4k_rpt(rows, cols, 4, 4)
    }

    /// Fused dense Q4_K Gate+Up+SiLU matvec for stacked `[gate | up]` weights (`[2*ff][cols]`):
    /// shares `x` loads across paired gate row `first_row + r` and up row `ff + first_row + r`,
    /// fuses `silu(g) * u` on lane 0, eliminates intermediate `bgu` DRAM traffic and SiluMul dispatch.
    /// Exact 8L_reg Q4_K dot math per row (100% bit-identical to unfused Matvec + SiluMul).
    pub fn msl_q4k_dual_silu(&self, ff: usize, cols: usize, nsg: usize, nr: usize) -> String {
        assert!(cols % 256 == 0, "q4k_dual_silu cols must be a multiple of 256");
        assert!(ff > 0 && (1..=4).contains(&nr) && (1..=8).contains(&nsg));
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let up_base = ff * row_bytes;
        let fn_name = format!("keel_{}_q4k_dual_silu", self.name);
        let exact_rows = ff % (nsg * nr) == 0;

        let mut decls = String::new();
        let mut body = String::new();
        let mut reds = String::new();
        let mut writes = String::new();
        for r in 0..nr {
            decls.push_str(&format!("    float sg{r} = 0.0f, su{r} = 0.0f;\n"));
            let (rg_expr, ru_expr) = if exact_rows {
                (
                    format!("device const uchar* rb = blk + {}ul;", r * row_bytes),
                    format!("device const uchar* rb = blk + {}ul;", up_base + r * row_bytes),
                )
            } else {
                (
                    format!(
                        "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 144ul;",
                        ff - 1
                    ),
                    format!(
                        "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong({ff}u + rr_{r}) * {row_bytes}ul + ulong(b) * 144ul;",
                        ff - 1
                    ),
                )
            };
            for (acc_name, rb_expr) in [(format!("sg{r}"), rg_expr), (format!("su{r}"), ru_expr)] {
                body.push_str(&format!(
                    r#"        {{
            {rb_expr}
            half2 dm = *(device const half2*)rb;
            uint s0 = *(device const uint*)(rb + 4u);
            uint s1 = *(device const uint*)(rb + 8u);
            uint s2 = *(device const uint*)(rb + 12u);
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            device const ushort4* qp = (device const ushort4*)(rb + q_off);
            ushort4 qa = qp[0];
            ushort4 qb = qp[1];
            float dlo = (ya0 * float(qa.x & 0x000Fu) + ya1 * float(qa.x & 0x0F00u))
                      + (ya2 * float(qa.y & 0x000Fu) + ya3 * float(qa.y & 0x0F00u))
                      + (ya4 * float(qa.z & 0x000Fu) + ya5 * float(qa.z & 0x0F00u))
                      + (ya6 * float(qa.w & 0x000Fu) + ya7 * float(qa.w & 0x0F00u))
                      + (ya8 * float(qb.x & 0x000Fu) + ya9 * float(qb.x & 0x0F00u))
                      + (ya10 * float(qb.y & 0x000Fu) + ya11 * float(qb.y & 0x0F00u))
                      + (ya12 * float(qb.z & 0x000Fu) + ya13 * float(qb.z & 0x0F00u))
                      + (ya14 * float(qb.w & 0x000Fu) + ya15 * float(qb.w & 0x0F00u));
            float dhi = (yb0 * float(qa.x & 0x00F0u) + yb1 * float(qa.x & 0xF000u))
                      + (yb2 * float(qa.y & 0x00F0u) + yb3 * float(qa.y & 0xF000u))
                      + (yb4 * float(qa.z & 0x00F0u) + yb5 * float(qa.z & 0xF000u))
                      + (yb6 * float(qa.w & 0x00F0u) + yb7 * float(qa.w & 0xF000u))
                      + (yb8 * float(qb.x & 0x00F0u) + yb9 * float(qb.x & 0xF000u))
                      + (yb10 * float(qb.y & 0x00F0u) + yb11 * float(qb.y & 0xF000u))
                      + (yb12 * float(qb.z & 0x00F0u) + yb13 * float(qb.z & 0xF000u))
                      + (yb14 * float(qb.w & 0x00F0u) + yb15 * float(qb.w & 0xF000u));
            {acc_name} += float(dm.x) * (dlo * float(sc_lo) + dhi * float(sc_hi))
                        - float(dm.y) * (sa * float(m_lo) + sb * float(m_hi));
        }}
"#
                ));
            }
            reds.push_str(&format!(
                "    float tg{r} = simd_sum(sg{r});\n    float tu{r} = simd_sum(su{r});\n"
            ));
            if exact_rows {
                writes.push_str(&format!(
                    "        y[first_row + {r}u] = (tg{r} / (1.0f + exp(-tg{r}))) * tu{r};\n"
                ));
            } else {
                writes.push_str(&format!(
                    "        if (first_row + {r}u < {ff}u) y[first_row + {r}u] = (tg{r} / (1.0f + exp(-tg{r}))) * tu{r};\n"
                ));
            }
        }
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        let blk_decl = if exact_rows {
            "        device const uchar* blk = rows_p + ulong(b) * 144ul;\n"
        } else {
            ""
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Fused dense Q4_K Gate+Up+SiLU ({nsg}x{nr} output rows/TG = {nr_w} weight rows/SG).
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 3u;
    const uint lt = lane & 7u;
    const uint ic = lt >> 1u;
    const uint il = lt & 1u;
    const uint q_off = 16u + (ic << 5u) + (il << 4u);
    const uint x_off = (ic << 6u) + (il << 4u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
{rows_p_decl}{decls}    for (uint b = ix; b < {nb}u; b += 4u) {{
        device const float* xb = x + b * 256u + x_off;
        float4 xa0 = *(device const float4*)(xb);
        float4 xa1 = *(device const float4*)(xb + 4u);
        float4 xa2 = *(device const float4*)(xb + 8u);
        float4 xa3 = *(device const float4*)(xb + 12u);
        float4 xb0 = *(device const float4*)(xb + 32u);
        float4 xb1 = *(device const float4*)(xb + 36u);
        float4 xb2 = *(device const float4*)(xb + 40u);
        float4 xb3 = *(device const float4*)(xb + 44u);
        float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w)+(xa2.x+xa2.y+xa2.z+xa2.w)+(xa3.x+xa3.y+xa3.z+xa3.w);
        float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w)+(xb2.x+xb2.y+xb2.z+xb2.w)+(xb3.x+xb3.y+xb3.z+xb3.w);
        float ya0=xa0.x, ya1=xa0.y*0.00390625f, ya2=xa0.z, ya3=xa0.w*0.00390625f;
        float ya4=xa1.x, ya5=xa1.y*0.00390625f, ya6=xa1.z, ya7=xa1.w*0.00390625f;
        float ya8=xa2.x, ya9=xa2.y*0.00390625f, ya10=xa2.z, ya11=xa2.w*0.00390625f;
        float ya12=xa3.x, ya13=xa3.y*0.00390625f, ya14=xa3.z, ya15=xa3.w*0.00390625f;
        float yb0=xb0.x*0.0625f, yb1=xb0.y*0.000244140625f, yb2=xb0.z*0.0625f, yb3=xb0.w*0.000244140625f;
        float yb4=xb1.x*0.0625f, yb5=xb1.y*0.000244140625f, yb6=xb1.z*0.0625f, yb7=xb1.w*0.000244140625f;
        float yb8=xb2.x*0.0625f, yb9=xb2.y*0.000244140625f, yb10=xb2.z*0.0625f, yb11=xb2.w*0.000244140625f;
        float yb12=xb3.x*0.0625f, yb13=xb3.y*0.000244140625f, yb14=xb3.z*0.0625f, yb15=xb3.w*0.000244140625f;
{blk_decl}{body}    }}
{reds}    if (lane == 0u) {{
{writes}    }}
}}
"#,
            nr_w = nr * 2
        )
    }

    /// Q4_K matvec with explicit rows-per-threadgroup geometry
    /// (`nsg` simdgroups x `nr` rows). Used by the indexed-expert
    /// variant at 8x4 = 32 rows/TG (Phase 1 quick-win experiment).
    pub fn msl_q4k_rpt(&self, rows: usize, cols: usize, nsg: usize, nr: usize) -> String {
        assert!(cols % 256 == 0, "q4k cols must be a multiple of 256");
        assert!(rows > 0, "q4k rows must be > 0");
        assert!(self.eps().is_none(), "msl_q4k does not yet lower RmsNorm");
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let fn_name = format!("keel_{}_q4k", self.name);
        let exact_rows = rows % 16 == 0;

        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 144ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            half2 dm = *(device const half2*)rb;
            uint s0 = *(device const uint*)(rb + 4u);
            uint s1 = *(device const uint*)(rb + 8u);
            uint s2 = *(device const uint*)(rb + 12u);
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            device const ushort4* qp = (device const ushort4*)(rb + q_off);
            ushort4 qa = qp[0];
            ushort4 qb = qp[1];
            float dlo = (ya0 * float(qa.x & 0x000Fu) + ya1 * float(qa.x & 0x0F00u))
                      + (ya2 * float(qa.y & 0x000Fu) + ya3 * float(qa.y & 0x0F00u))
                      + (ya4 * float(qa.z & 0x000Fu) + ya5 * float(qa.z & 0x0F00u))
                      + (ya6 * float(qa.w & 0x000Fu) + ya7 * float(qa.w & 0x0F00u))
                      + (ya8 * float(qb.x & 0x000Fu) + ya9 * float(qb.x & 0x0F00u))
                      + (ya10 * float(qb.y & 0x000Fu) + ya11 * float(qb.y & 0x0F00u))
                      + (ya12 * float(qb.z & 0x000Fu) + ya13 * float(qb.z & 0x0F00u))
                      + (ya14 * float(qb.w & 0x000Fu) + ya15 * float(qb.w & 0x0F00u));
            float dhi = (yb0 * float(qa.x & 0x00F0u) + yb1 * float(qa.x & 0xF000u))
                      + (yb2 * float(qa.y & 0x00F0u) + yb3 * float(qa.y & 0xF000u))
                      + (yb4 * float(qa.z & 0x00F0u) + yb5 * float(qa.z & 0xF000u))
                      + (yb6 * float(qa.w & 0x00F0u) + yb7 * float(qa.w & 0xF000u))
                      + (yb8 * float(qb.x & 0x00F0u) + yb9 * float(qb.x & 0xF000u))
                      + (yb10 * float(qb.y & 0x00F0u) + yb11 * float(qb.y & 0xF000u))
                      + (yb12 * float(qb.z & 0x00F0u) + yb13 * float(qb.z & 0xF000u))
                      + (yb14 * float(qb.w & 0x00F0u) + yb15 * float(qb.w & 0xF000u));
            sum{r} += float(dm.x) * (dlo * float(sc_lo) + dhi * float(sc_hi))
                   - float(dm.y) * (sa * float(m_lo) + sb * float(m_hi));
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let blk_decl = if exact_rows {
            format!("        device const uchar* blk = rows_p + ulong(b) * 144ul;\n")
        } else {
            String::new()
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q4_K v2 (8L_reg): 4 simdgroups x 4 rows (16 rows/TG), 8 lanes/superblock
// (4 blocks/iter), 128B coalesced qs reads, branchless uint scale unpack (157 GB/s cold).
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 3u;
    const uint lt = lane & 7u;
    const uint ic = lt >> 1u;
    const uint il = lt & 1u;
    const uint q_off = 16u + (ic << 5u) + (il << 4u);
    const uint x_off = (ic << 6u) + (il << 4u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
{rows_p_decl}    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint b = ix; b < {nb}u; b += 4u) {{
        device const float* xb = x + b * 256u + x_off;
        float4 xa0 = *(device const float4*)(xb);
        float4 xa1 = *(device const float4*)(xb + 4u);
        float4 xa2 = *(device const float4*)(xb + 8u);
        float4 xa3 = *(device const float4*)(xb + 12u);
        float4 xb0 = *(device const float4*)(xb + 32u);
        float4 xb1 = *(device const float4*)(xb + 36u);
        float4 xb2 = *(device const float4*)(xb + 40u);
        float4 xb3 = *(device const float4*)(xb + 44u);
        float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w)+(xa2.x+xa2.y+xa2.z+xa2.w)+(xa3.x+xa3.y+xa3.z+xa3.w);
        float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w)+(xb2.x+xb2.y+xb2.z+xb2.w)+(xb3.x+xb3.y+xb3.z+xb3.w);
        float ya0=xa0.x, ya1=xa0.y*0.00390625f, ya2=xa0.z, ya3=xa0.w*0.00390625f;
        float ya4=xa1.x, ya5=xa1.y*0.00390625f, ya6=xa1.z, ya7=xa1.w*0.00390625f;
        float ya8=xa2.x, ya9=xa2.y*0.00390625f, ya10=xa2.z, ya11=xa2.w*0.00390625f;
        float ya12=xa3.x, ya13=xa3.y*0.00390625f, ya14=xa3.z, ya15=xa3.w*0.00390625f;
        float yb0=xb0.x*0.0625f, yb1=xb0.y*0.000244140625f, yb2=xb0.z*0.0625f, yb3=xb0.w*0.000244140625f;
        float yb4=xb1.x*0.0625f, yb5=xb1.y*0.000244140625f, yb6=xb1.z*0.0625f, yb7=xb1.w*0.000244140625f;
        float yb8=xb2.x*0.0625f, yb9=xb2.y*0.000244140625f, yb10=xb2.z*0.0625f, yb11=xb2.w*0.000244140625f;
        float yb12=xb3.x*0.0625f, yb13=xb3.y*0.000244140625f, yb14=xb3.z*0.0625f, yb15=xb3.w*0.000244140625f;
{blk_decl}{row_body}    }}
    float t0 = simd_sum(sum0);
    float t1 = simd_sum(sum1);
    float t2 = simd_sum(sum2);
    float t3 = simd_sum(sum3);
    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower a batched Q4KMatVec kernel for `k` positions (`k` in `2..=64`):
    /// - `k == 2`: barrier-free L1-cached `16L NR=4` (16 rows/TG, 100% FP32 exact).
    /// - `k in 3..=4`: barrier-free L1-cached `32L NR=4` (16 rows/TG, 100% FP32 exact).
    /// - `k in 5..=8`: pure-FP32 hardware `simdgroup_float8x8` (`64x8`, 64 rows/TG).
    /// - `k in 9..=64` with `fp16_mma = true`: `64 x 32/64` `simdgroup_half8x8 -> float8x8`.
    /// - `k in 9..=32` with `fp16_mma = false`: pure-FP32 `simdgroup_float8x8` (`64x32`).
    /// Dispatch: `q4k_batch_grid(rows, k)`.
    pub fn msl_q4k_batch(&self, rows: usize, cols: usize, k: usize) -> String {
        self.msl_q4k_batch_ex(rows, cols, k, true)
    }

    pub fn msl_q4k_batch_ex(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> String {
        assert!(cols % 256 == 0, "q4k_batch cols must be a multiple of 256");
        assert!(rows > 0 && k >= 2 && k <= 512, "q4k_batch requires rows>0, k in 2..=512");
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let fn_name = format!("keel_{}_q4k_b", self.name);

        if k >= 9 && fp16_mma {
            let mma_64 = Self::emit_f16_mma_tile_bk64("b * 256u + c * 64u", "b * 256u + c * 64u + 32u");
            let k_loop = format!(
                r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);

        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            half hd1 = dm.x * half(sc_lo), hmn1 = dm.y * half(m_lo);
            half hd2 = dm.x * half(sc_hi), hmn2 = dm.y * half(m_hi);
            uint4 qv = *(device const uint4*)(blk + 16u + c * 32u + t_half * 16u);
            uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
            uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* d1 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            d0[0] = fma(half4(b0 & uchar(0x0Fu)), hd1, -hmn1);
            d0[1] = fma(half4(b1 & uchar(0x0Fu)), hd1, -hmn1);
            d0[2] = fma(half4(b2 & uchar(0x0Fu)), hd1, -hmn1);
            d0[3] = fma(half4(b3 & uchar(0x0Fu)), hd1, -hmn1);
            d1[0] = fma(half4(b0 >> uchar(4u)), hd2, -hmn2);
            d1[1] = fma(half4(b1 >> uchar(4u)), hd2, -hmn2);
            d1[2] = fma(half4(b2 >> uchar(4u)), hd2, -hmn2);
            d1[3] = fma(half4(b3 >> uchar(4u)), hd2, -hmn2);
{mma_64}        }}
    }}"#
            );
            return Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 64, &k_loop);
        }

        if k >= 9 {
            assert!(k <= 32, "pure-FP32 q4k batch requires k <= 32");
            // Pure-FP32 hardware `simdgroup_float8x8` (64 rows x 32 batch positions per TG).
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u;
    const uint t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;

    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);

        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            float d1 = d * float(sc_lo), mn1 = dmin * float(m_lo);
            float d2 = d * float(sc_hi), mn2 = dmin * float(m_hi);
            uint4 qv = *(device const uint4*)(blk + 16u + c * 32u + t_half * 16u);
            uint w0 = qv.x, w1 = qv.y, w2 = qv.z, w3 = qv.w;
            uint x_base = b * 256u + c * 64u;
            {{
                threadgroup float4* da4 = (threadgroup float4*)(sa + r_loc * 32u + t_half * 16u);
                da4[0] = float4(w0 & 0xFu, (w0 >> 8u) & 0xFu, (w0 >> 16u) & 0xFu, (w0 >> 24u) & 0xFu) * d1 - mn1;
                da4[1] = float4(w1 & 0xFu, (w1 >> 8u) & 0xFu, (w1 >> 16u) & 0xFu, (w1 >> 24u) & 0xFu) * d1 - mn1;
                da4[2] = float4(w2 & 0xFu, (w2 >> 8u) & 0xFu, (w2 >> 16u) & 0xFu, (w2 >> 24u) & 0xFu) * d1 - mn1;
                da4[3] = float4(w3 & 0xFu, (w3 >> 8u) & 0xFu, (w3 >> 16u) & 0xFu, (w3 >> 24u) & 0xFu) * d1 - mn1;
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
                    uint col = idx >> 5u, p = idx & 31u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
                    simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
                    simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
                    simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
                    simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
                    simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
                    simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
                    simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
                    simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
                    simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
                    simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            {{
                threadgroup float4* da4 = (threadgroup float4*)(sa + r_loc * 32u + t_half * 16u);
                da4[0] = float4((w0 >> 4u) & 0xFu, (w0 >> 12u) & 0xFu, (w0 >> 20u) & 0xFu, w0 >> 28u) * d2 - mn2;
                da4[1] = float4((w1 >> 4u) & 0xFu, (w1 >> 12u) & 0xFu, (w1 >> 20u) & 0xFu, w1 >> 28u) * d2 - mn2;
                da4[2] = float4((w2 >> 4u) & 0xFu, (w2 >> 12u) & 0xFu, (w2 >> 20u) & 0xFu, w2 >> 28u) * d2 - mn2;
                da4[3] = float4((w3 >> 4u) & 0xFu, (w3 >> 12u) & 0xFu, (w3 >> 20u) & 0xFu, w3 >> 28u) * d2 - mn2;
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
                    uint col = idx >> 5u, p = idx & 31u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + 32u + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
                    simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
                    simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
                    simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
                    simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
                    simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
                    simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
                    simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
                    simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
                    simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
                    simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}

    simdgroup_store(c00, sa + (sg * 16u) * 32u + 0u, 32u);
    simdgroup_store(c01, sa + (sg * 16u) * 32u + 8u, 32u);
    simdgroup_store(c02, sa + (sg * 16u) * 32u + 16u, 32u);
    simdgroup_store(c03, sa + (sg * 16u) * 32u + 24u, 32u);
    simdgroup_store(c10, sa + (sg * 16u + 8u) * 32u + 0u, 32u);
    simdgroup_store(c11, sa + (sg * 16u + 8u) * 32u + 8u, 32u);
    simdgroup_store(c12, sa + (sg * 16u + 8u) * 32u + 16u, 32u);
    simdgroup_store(c13, sa + (sg * 16u + 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {{
        uint r = idx >> 5u, p = idx & 31u;
        if (tg_row + r < {rows}u && p < {k}u) {{
            y[ulong(p) * {rows}ul + tg_row + r] = sa[idx];
        }}
    }}
}}
"#,
                rows_m1 = rows - 1
            );
        }

        if k >= 5 {
            // Pure-FP32 hardware `simdgroup_float8x8` (64 rows x 8 batch positions per TG).
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u;
    const uint t_half = tid & 1u;
    const uint r_abs = tg_row + r_loc;
    device const uchar* row_p = w + ulong(min(r_abs, {rows_m1}u)) * {row_bytes}ul;

    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 8];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);

        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            float d1 = d * float(sc_lo), mn1 = dmin * float(m_lo);
            float d2 = d * float(sc_hi), mn2 = dmin * float(m_hi);

            uint4 qv = *(device const uint4*)(blk + 16u + c * 32u + t_half * 16u);
            {{
                threadgroup float* da = sa + r_loc * 32u + t_half * 16u;
                uint w0 = qv.x, w1 = qv.y, w2 = qv.z, w3 = qv.w;
                da[0]  = d1 * float(w0 & 0xFu) - mn1;         da[1]  = d1 * float((w0 >> 8u) & 0xFu) - mn1;
                da[2]  = d1 * float((w0 >> 16u) & 0xFu) - mn1; da[3]  = d1 * float((w0 >> 24u) & 0xFu) - mn1;
                da[4]  = d1 * float(w1 & 0xFu) - mn1;         da[5]  = d1 * float((w1 >> 8u) & 0xFu) - mn1;
                da[6]  = d1 * float((w1 >> 16u) & 0xFu) - mn1; da[7]  = d1 * float((w1 >> 24u) & 0xFu) - mn1;
                da[8]  = d1 * float(w2 & 0xFu) - mn1;         da[9]  = d1 * float((w2 >> 8u) & 0xFu) - mn1;
                da[10] = d1 * float((w2 >> 16u) & 0xFu) - mn1; da[11] = d1 * float((w2 >> 24u) & 0xFu) - mn1;
                da[12] = d1 * float(w3 & 0xFu) - mn1;         da[13] = d1 * float((w3 >> 8u) & 0xFu) - mn1;
                da[14] = d1 * float((w3 >> 16u) & 0xFu) - mn1; da[15] = d1 * float((w3 >> 24u) & 0xFu) - mn1;
                uint x_base = b * 256u + c * 64u;
                for (uint idx = tid; idx < 32u * 8u; idx += 128u) {{
                    uint col = idx >> 3u, p = idx & 7u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb;
                    simdgroup_load(mb, sb + ks * 8u, 8u);
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
                    simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            {{
                threadgroup float* da = sa + r_loc * 32u + t_half * 16u;
                uint w0 = qv.x, w1 = qv.y, w2 = qv.z, w3 = qv.w;
                da[0]  = d2 * float((w0 >> 4u) & 0xFu) - mn2;  da[1]  = d2 * float((w0 >> 12u) & 0xFu) - mn2;
                da[2]  = d2 * float((w0 >> 20u) & 0xFu) - mn2; da[3]  = d2 * float(w0 >> 28u) - mn2;
                da[4]  = d2 * float((w1 >> 4u) & 0xFu) - mn2;  da[5]  = d2 * float((w1 >> 12u) & 0xFu) - mn2;
                da[6]  = d2 * float((w1 >> 20u) & 0xFu) - mn2; da[7]  = d2 * float(w1 >> 28u) - mn2;
                da[8]  = d2 * float((w2 >> 4u) & 0xFu) - mn2;  da[9]  = d2 * float((w2 >> 12u) & 0xFu) - mn2;
                da[10] = d2 * float((w2 >> 20u) & 0xFu) - mn2; da[11] = d2 * float(w2 >> 28u) - mn2;
                da[12] = d2 * float((w3 >> 4u) & 0xFu) - mn2;  da[13] = d2 * float((w3 >> 12u) & 0xFu) - mn2;
                da[14] = d2 * float((w3 >> 20u) & 0xFu) - mn2; da[15] = d2 * float(w3 >> 28u) - mn2;
                uint x_base = b * 256u + c * 64u + 32u;
                for (uint idx = tid; idx < 32u * 8u; idx += 128u) {{
                    uint col = idx >> 3u, p = idx & 7u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb;
                    simdgroup_load(mb, sb + ks * 8u, 8u);
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
                    simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}

    simdgroup_store(acc0, sa + (sg * 16u) * 8u, 8u);
    simdgroup_store(acc1, sa + (sg * 16u + 8u) * 8u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * {k}u; idx += 128u) {{
        uint r = idx / {k}u;
        uint p = idx % {k}u;
        if (tg_row + r < {rows}u) {{
            y[ulong(p) * {rows}ul + tg_row + r] = sa[r * 8u + p];
        }}
    }}
}}
"#,
                rows_m1 = rows - 1
            );
        }

        // k == 2: barrier-free L1-cached 16L NR=4 (ZERO barriers, ZERO TG mem, 1.61x faster than TG-staged!).
        // k in 3..=4: barrier-free L1-cached 32L NR=4 (ZERO barriers, ZERO TG mem, +14-20% faster than TG-staged!).
        let lpb = if k == 2 { 16usize } else { 32usize };
        let nsg = 4usize;
        let nr = 4usize;
        let exact_rows = rows % 16 == 0;
        let mut s_decl = String::new();
        let mut rbody = String::new();
        let mut s_red = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            for p in 0..k {
                s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                let yoff = p * rows;
                s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                if exact_rows {
                    s_write.push_str(&format!(
                        "        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"
                    ));
                } else {
                    s_write.push_str(&format!(
                        "        if (first_row + {r}u < {rows}u) y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"
                    ));
                }
            }
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 144ul;",
                    rows - 1
                )
            };
            let mut p_body = String::new();
            for p in 0..k {
                let xoff = p * cols;
                if lpb == 16 {
                    p_body.push_str(&format!(
                        r#"            {{
                device const float* xb = x + {xoff}ul + b * 256u + x_off;
                float4 xa0 = *(device const float4*)(xb);
                float4 xa1 = *(device const float4*)(xb + 4u);
                float4 xb0 = *(device const float4*)(xb + 32u);
                float4 xb1 = *(device const float4*)(xb + 36u);
                float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w);
                float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w);
                xa0.y *= 0.00390625f; xa0.w *= 0.00390625f;
                xa1.y *= 0.00390625f; xa1.w *= 0.00390625f;
                xb0 *= float4(0.0625f, 0.000244140625f, 0.0625f, 0.000244140625f);
                xb1 *= float4(0.0625f, 0.000244140625f, 0.0625f, 0.000244140625f);
                float dlo = (xa0.x*float(qa.x&0x000Fu)+xa0.y*float(qa.x&0x0F00u))+(xa0.z*float(qa.y&0x000Fu)+xa0.w*float(qa.y&0x0F00u))
                          + (xa1.x*float(qa.z&0x000Fu)+xa1.y*float(qa.z&0x0F00u))+(xa1.z*float(qa.w&0x000Fu)+xa1.w*float(qa.w&0x0F00u));
                float dhi = (xb0.x*float(qa.x&0x00F0u)+xb0.y*float(qa.x&0xF000u))+(xb0.z*float(qa.y&0x00F0u)+xb0.w*float(qa.y&0xF000u))
                          + (xb1.x*float(qa.z&0x00F0u)+xb1.y*float(qa.z&0xF000u))+(xb1.z*float(qa.w&0x00F0u)+xb1.w*float(qa.w&0xF000u));
                s_{r}_{p} += dlo * d1 + dhi * d2 - (sa * m1 + sb * m2);
            }}
"#
                    ));
                } else {
                    p_body.push_str(&format!(
                        r#"            {{
                device const float* xb = x + {xoff}ul + b * 256u + x_off;
                float4 xa = *(device const float4*)(xb);
                float4 xb4 = *(device const float4*)(xb + 32u);
                float sa = xa.x + xa.y + xa.z + xa.w;
                float sb = xb4.x + xb4.y + xb4.z + xb4.w;
                s_{r}_{p} += dot(xa, wlo) + dot(xb4, whi) - (sa * m1 + sb * m2);
            }}
"#
                    ));
                }
            }
            let q_load = if lpb == 16 {
                "ushort4 qa = *(device const ushort4*)(rb + q_off);"
            } else {
                "uint q = *(device const uint*)(rb + q_off);\n            float4 wlo = float4(q & 0xFu, (q >> 8u) & 0xFu, (q >> 16u) & 0xFu, (q >> 24u) & 0xFu) * d1;\n            float4 whi = float4((q >> 4u) & 0xFu, (q >> 12u) & 0xFu, (q >> 20u) & 0xFu, q >> 28u) * d2;"
            };
            rbody.push_str(&format!(
                r#"        {{
            {rb_expr}
            half2 dm = *(device const half2*)rb;
            uint s0 = *(device const uint*)(rb + 4u);
            uint s1 = *(device const uint*)(rb + 8u);
            uint s2 = *(device const uint*)(rb + 12u);
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            float d1 = float(dm.x) * float(is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u)));
            float d2 = float(dm.x) * float(is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u)));
            float m1 = float(dm.y) * float(is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u)));
            float m2 = float(dm.y) * float(is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u)));
            {q_load}
{p_body}        }}
"#
            ));
        }
        let blk_decl = if exact_rows {
            format!("        device const uchar* blk = rows_p + ulong(b) * 144ul;\n")
        } else {
            String::new()
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        let (idx_setup, b_step) = if lpb == 16 {
            (
                "const uint ix = lane >> 4u, lt = lane & 15u, ic = lt >> 2u, il = lt & 3u;\n    const uint q_off = 16u + (ic << 5u) + (il << 3u);\n    const uint x_off = (ic << 6u) + (il << 3u);",
                2u32,
            )
        } else {
            (
                "const uint ix = 0u, ic = lane >> 3u, il = lane & 7u;\n    const uint q_off = 16u + (ic << 5u) + (il << 2u);\n    const uint x_off = (ic << 6u) + (il << 2u);",
                1u32,
            )
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    {idx_setup}
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
{rows_p_decl}{s_decl}    for (uint b = ix; b < {nb}u; b += {b_step}u) {{
{blk_decl}{rbody}    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower a Q5KMatVec program (GGUF block_q5_K, 176 bytes per 256 elements)
    /// to a statically specialized Metal kernel:
    /// 4 simdgroups x 4 rows = 16 rows/TG (128 threads/TG), 8 lanes/superblock (4 blocks/iter),
    /// branchless scale + high-bit extraction, 4x activation reuse.
    /// Dispatch: `q5k_grid(rows)` -> `(rows.div_ceil(16), 128)`.
    pub fn msl_q5k(&self, rows: usize, cols: usize) -> String {
        assert!(cols % 256 == 0, "q5k cols must be a multiple of 256");
        assert!(rows > 0, "q5k rows must be > 0");
        let nb = cols / 256;
        let row_bytes = nb * 176;
        let fn_name = format!("keel_{}_q5k", self.name);
        let exact_rows = rows % 16 == 0;

        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..4 {
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 176ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            half2 dm = *(device const half2*)rb;
            uint s0 = *(device const uint*)(rb + 4u);
            uint s1 = *(device const uint*)(rb + 8u);
            uint s2 = *(device const uint*)(rb + 12u);
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            uint4 qhv = *(device const uint4*)(rb + h_off);
            uint4 qsv = *(device const uint4*)(rb + q_off);
            float dlo = 0.0f, dhi = 0.0f;
            {{
                uchar4 qs = as_type<uchar4>(qsv.x), qh = as_type<uchar4>(qhv.x);
                dlo += dot(xa0, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb0, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            {{
                uchar4 qs = as_type<uchar4>(qsv.y), qh = as_type<uchar4>(qhv.y);
                dlo += dot(xa1, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb1, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            {{
                uchar4 qs = as_type<uchar4>(qsv.z), qh = as_type<uchar4>(qhv.z);
                dlo += dot(xa2, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb2, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            {{
                uchar4 qs = as_type<uchar4>(qsv.w), qh = as_type<uchar4>(qhv.w);
                dlo += dot(xa3, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb3, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            sum{r} += float(dm.x) * (dlo * float(sc_lo) + dhi * float(sc_hi))
                   - float(dm.y) * (sa * float(m_lo) + sb * float(m_hi));
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let blk_decl = if exact_rows {
            "        device const uchar* blk = rows_p + ulong(b) * 176ul;\n"
        } else {
            ""
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * 4u + sg) * 4u;
    const uint ix = lane >> 3u;
    const uint lt = lane & 7u;
    const uint ic = lt >> 1u;
    const uint il = lt & 1u;
    const uint h_off = 16u + (il << 4u);
    const uint q_off = 48u + (ic << 5u) + (il << 4u);
    const uint x_off = (ic << 6u) + (il << 4u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
    const uchar sh_lo = uchar(2u * ic);
    const uchar sh_hi = uchar(2u * ic + 1u);
{rows_p_decl}    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint b = ix; b < {nb}u; b += 4u) {{
        device const float* xb = x + b * 256u + x_off;
        float4 xa0 = *(device const float4*)(xb);
        float4 xa1 = *(device const float4*)(xb + 4u);
        float4 xa2 = *(device const float4*)(xb + 8u);
        float4 xa3 = *(device const float4*)(xb + 12u);
        float4 xb0 = *(device const float4*)(xb + 32u);
        float4 xb1 = *(device const float4*)(xb + 36u);
        float4 xb2 = *(device const float4*)(xb + 40u);
        float4 xb3 = *(device const float4*)(xb + 44u);
        float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w)+(xa2.x+xa2.y+xa2.z+xa2.w)+(xa3.x+xa3.y+xa3.z+xa3.w);
        float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w)+(xb2.x+xb2.y+xb2.z+xb2.w)+(xb3.x+xb3.y+xb3.z+xb3.w);
{blk_decl}{row_body}    }}
    float t0 = simd_sum(sum0);
    float t1 = simd_sum(sum1);
    float t2 = simd_sum(sum2);
    float t3 = simd_sum(sum3);
    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// ROUND12 (copy-only): `msl_q5k` with explicit rows-per-
    /// threadgroup geometry (`nsg` simdgroups x `nr` rows). Body,
    /// lane mapping and per-row accumulation order are verbatim
    /// `msl_q5k`; only `first_row` and the sum/reduce/write sets are
    /// generated for the requested geometry, so a row's numerics are
    /// bit-identical to stock for any (nsg, nr).
    pub fn msl_q5k_rpt(&self, rows: usize, cols: usize, nsg: usize, nr: usize) -> String {
        assert!(cols % 256 == 0, "q5k cols must be a multiple of 256");
        assert!(rows > 0, "q5k rows must be > 0");
        assert!(nsg >= 1 && nsg <= 8 && nr >= 1 && nr <= 8, "q5k rpt geometry out of range");
        let nb = cols / 256;
        let row_bytes = nb * 176;
        let fn_name = format!("keel_{}_q5k", self.name);
        let exact_rows = rows % (nsg * nr) == 0;

        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 176ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            half2 dm = *(device const half2*)rb;
            uint s0 = *(device const uint*)(rb + 4u);
            uint s1 = *(device const uint*)(rb + 8u);
            uint s2 = *(device const uint*)(rb + 12u);
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            uint4 qhv = *(device const uint4*)(rb + h_off);
            uint4 qsv = *(device const uint4*)(rb + q_off);
            float dlo = 0.0f, dhi = 0.0f;
            {{
                uchar4 qs = as_type<uchar4>(qsv.x), qh = as_type<uchar4>(qhv.x);
                dlo += dot(xa0, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb0, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            {{
                uchar4 qs = as_type<uchar4>(qsv.y), qh = as_type<uchar4>(qhv.y);
                dlo += dot(xa1, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb1, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            {{
                uchar4 qs = as_type<uchar4>(qsv.z), qh = as_type<uchar4>(qhv.z);
                dlo += dot(xa2, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb2, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            {{
                uchar4 qs = as_type<uchar4>(qsv.w), qh = as_type<uchar4>(qhv.w);
                dlo += dot(xa3, float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))));
                dhi += dot(xb3, float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))));
            }}
            sum{r} += float(dm.x) * (dlo * float(sc_lo) + dhi * float(sc_hi))
                   - float(dm.y) * (sa * float(m_lo) + sb * float(m_hi));
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let blk_decl = if exact_rows {
            "        device const uchar* blk = rows_p + ulong(b) * 176ul;\n"
        } else {
            ""
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        let s_decl = (0..nr)
            .map(|r| format!("sum{r} = 0.0f"))
            .collect::<Vec<_>>()
            .join(", ");
        let s_decl = format!("    float {s_decl};\n");
        let s_red = (0..nr)
            .map(|r| format!("    float t{r} = simd_sum(sum{r});\n"))
            .collect::<Vec<_>>()
            .join("");
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q5_K rpt (ROUND12): {nsg} simdgroups x {nr} rows geometry variant of msl_q5k.
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 3u;
    const uint lt = lane & 7u;
    const uint ic = lt >> 1u;
    const uint il = lt & 1u;
    const uint h_off = 16u + (il << 4u);
    const uint q_off = 48u + (ic << 5u) + (il << 4u);
    const uint x_off = (ic << 6u) + (il << 4u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
    const uchar sh_lo = uchar(2u * ic);
    const uchar sh_hi = uchar(2u * ic + 1u);
{rows_p_decl}{s_decl}    for (uint b = ix; b < {nb}u; b += 4u) {{
        device const float* xb = x + b * 256u + x_off;
        float4 xa0 = *(device const float4*)(xb);
        float4 xa1 = *(device const float4*)(xb + 4u);
        float4 xa2 = *(device const float4*)(xb + 8u);
        float4 xa3 = *(device const float4*)(xb + 12u);
        float4 xb0 = *(device const float4*)(xb + 32u);
        float4 xb1 = *(device const float4*)(xb + 36u);
        float4 xb2 = *(device const float4*)(xb + 40u);
        float4 xb3 = *(device const float4*)(xb + 44u);
        float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w)+(xa2.x+xa2.y+xa2.z+xa2.w)+(xa3.x+xa3.y+xa3.z+xa3.w);
        float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w)+(xb2.x+xb2.y+xb2.z+xb2.w)+(xb3.x+xb3.y+xb3.z+xb3.w);
{blk_decl}{row_body}    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower a batched Q5KMatVec kernel (`k` in `2..=256`).
    pub fn msl_q5k_batch(&self, rows: usize, cols: usize, k: usize) -> String {
        self.msl_q5k_batch_ex(rows, cols, k, true)
    }

    /// Q4-D stage 9: weight-residual DIRECT_B variant of the
    /// Q4_K batch kernel (`k >= 9` form only). The dequant runs
    /// in f32 (exact for Q4_K: fp16 scale/min times 6-bit
    /// sub-scales and 4-bit quants) and each value is stored as
    /// an fp16 hi/lo pair — hi at the stock tile offsets, lo in
    /// the second tile pair — so the MMA step reconstructs the
    /// weights to ~2^-22 relative instead of the stock tile's
    /// ~2^-11. 2x the MMA count of the stock kernel; the
    /// activation side is unchanged (x_ht fp16). Separate
    /// generator (stock pipes stay byte-identical); selected by
    /// the stage-9 tier in the runtime, never by default.
    pub fn msl_q4k_batch_w(&self, rows: usize, cols: usize, k: usize) -> String {
        assert!(cols % 256 == 0, "q4k_batch_w cols must be a multiple of 256");
        assert!(rows > 0 && k >= 9 && k <= 512, "q4k_batch_w requires rows>0, k in 9..=512");
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let fn_name = format!("keel_{}_q4k_bw", self.name);
        let mma_64 = Self::emit_f16_mma_tile_bk64_wres("b * 256u + c * 64u", "b * 256u + c * 64u + 32u");
        let k_loop = format!(
            r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);

        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            float fd1 = float(dm.x) * float(sc_lo), fmn1 = float(dm.y) * float(m_lo);
            float fd2 = float(dm.x) * float(sc_hi), fmn2 = float(dm.y) * float(m_hi);
            uint4 qv = *(device const uint4*)(blk + 16u + c * 32u + t_half * 16u);
            uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
            uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* d1 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            threadgroup half4* e0 = (threadgroup half4*)(sa + 4096u + r_loc * 32u + t_half * 16u);
            threadgroup half4* e1 = (threadgroup half4*)(sa + 6144u + r_loc * 32u + t_half * 16u);
            float4 v0 = fma(float4(b0 & uchar(0x0Fu)), fd1, -fmn1);
            float4 v1 = fma(float4(b1 & uchar(0x0Fu)), fd1, -fmn1);
            float4 v2 = fma(float4(b2 & uchar(0x0Fu)), fd1, -fmn1);
            float4 v3 = fma(float4(b3 & uchar(0x0Fu)), fd1, -fmn1);
            half4 g0 = half4(v0); d0[0] = g0; e0[0] = half4(v0 - float4(g0));
            half4 g1 = half4(v1); d0[1] = g1; e0[1] = half4(v1 - float4(g1));
            half4 g2 = half4(v2); d0[2] = g2; e0[2] = half4(v2 - float4(g2));
            half4 g3 = half4(v3); d0[3] = g3; e0[3] = half4(v3 - float4(g3));
            float4 w0 = fma(float4(b0 >> uchar(4u)), fd2, -fmn2);
            float4 w1 = fma(float4(b1 >> uchar(4u)), fd2, -fmn2);
            float4 w2 = fma(float4(b2 >> uchar(4u)), fd2, -fmn2);
            float4 w3 = fma(float4(b3 >> uchar(4u)), fd2, -fmn2);
            half4 j0 = half4(w0); d1[0] = j0; e1[0] = half4(w0 - float4(j0));
            half4 j1 = half4(w1); d1[1] = j1; e1[1] = half4(w1 - float4(j1));
            half4 j2 = half4(w2); d1[2] = j2; e1[2] = half4(w2 - float4(j2));
            half4 j3 = half4(w3); d1[3] = j3; e1[3] = half4(w3 - float4(j3));
{mma_64}        }}
    }}"#
        );
        Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 128, &k_loop)
    }

    pub fn msl_q4k_batch_w3(&self, rows: usize, cols: usize, k: usize) -> String {
        assert!(cols % 256 == 0, "q4k_batch_w cols must be a multiple of 256");
        assert!(rows > 0 && k >= 9 && k <= 512, "q4k_batch_w requires rows>0, k in 9..=512");
        let nb = cols / 256;
        let row_bytes = nb * 144;
        let fn_name = format!("keel_{}_q4k_bw3", self.name);
        let mma_64 = Self::emit_f16_mma_tile_bk64_wres3("b * 256u + c * 64u", "b * 256u + c * 64u + 32u", cols);
        let k_loop = format!(
            r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 144ul;
        half2 dm = *(device const half2*)blk;
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);

        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            float fd1 = float(dm.x) * float(sc_lo), fmn1 = float(dm.y) * float(m_lo);
            float fd2 = float(dm.x) * float(sc_hi), fmn2 = float(dm.y) * float(m_hi);
            uint4 qv = *(device const uint4*)(blk + 16u + c * 32u + t_half * 16u);
            uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
            uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* d1 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            threadgroup half4* e0 = (threadgroup half4*)(sa + 4096u + r_loc * 32u + t_half * 16u);
            threadgroup half4* e1 = (threadgroup half4*)(sa + 6144u + r_loc * 32u + t_half * 16u);
            float4 v0 = fma(float4(b0 & uchar(0x0Fu)), fd1, -fmn1);
            float4 v1 = fma(float4(b1 & uchar(0x0Fu)), fd1, -fmn1);
            float4 v2 = fma(float4(b2 & uchar(0x0Fu)), fd1, -fmn1);
            float4 v3 = fma(float4(b3 & uchar(0x0Fu)), fd1, -fmn1);
            half4 g0 = half4(v0); d0[0] = g0; e0[0] = half4(v0 - float4(g0));
            half4 g1 = half4(v1); d0[1] = g1; e0[1] = half4(v1 - float4(g1));
            half4 g2 = half4(v2); d0[2] = g2; e0[2] = half4(v2 - float4(g2));
            half4 g3 = half4(v3); d0[3] = g3; e0[3] = half4(v3 - float4(g3));
            float4 w0 = fma(float4(b0 >> uchar(4u)), fd2, -fmn2);
            float4 w1 = fma(float4(b1 >> uchar(4u)), fd2, -fmn2);
            float4 w2 = fma(float4(b2 >> uchar(4u)), fd2, -fmn2);
            float4 w3 = fma(float4(b3 >> uchar(4u)), fd2, -fmn2);
            half4 j0 = half4(w0); d1[0] = j0; e1[0] = half4(w0 - float4(j0));
            half4 j1 = half4(w1); d1[1] = j1; e1[1] = half4(w1 - float4(j1));
            half4 j2 = half4(w2); d1[2] = j2; e1[2] = half4(w2 - float4(j2));
            half4 j3 = half4(w3); d1[3] = j3; e1[3] = half4(w3 - float4(j3));
{mma_64}        }}
    }}"#
        );
        Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 128, &k_loop)
    }

    /// Q4-D stage 9: weight-residual DIRECT_B variant of the
    /// Q6_K batch kernel (`k >= 9` form only). Same quadrant
    /// interleave and scale indexing as the stock kernel, but
    /// the dequant runs in f32 (exact for Q6_K: fp16 scale
    /// times int8 sub-scales and 6-bit quants) and each value is
    /// stored as an fp16 hi/lo pair — hi at the stock tile
    /// offsets, lo one tile later — so the MMA step
    /// reconstructs the weights to ~2^-22 relative instead of
    /// the stock tile's ~2^-11. 2x the MMA count.
    pub fn msl_q6k_batch_w(&self, rows: usize, cols: usize, cap: f32, k: usize) -> String {
        assert!(cols % 256 == 0, "q6k_batch_w cols must be a multiple of 256");
        assert!(rows > 0 && k >= 9 && k <= 512, "q6k_batch_w requires rows>0, k in 9..=512");
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k_bw", self.name);
        let stores = |tag: &str, exprs: [&str; 4], fds: &str| -> String {
            let mut s = String::new();
            for (j, e) in exprs.iter().enumerate() {
                s.push_str(&format!(
                    "                float4 v{tag}{j} = fma(float4({e}), {fds}, -32.0f * {fds});\n                half4 g{tag}{j} = half4(v{tag}{j});\n                d0[{j}] = g{tag}{j};\n                e0[{j}] = half4(v{tag}{j} - float4(g{tag}{j}));\n"
                ));
            }
            s
        };
        let q0 = stores("a", [
            "(l0 & uchar(0x0Fu)) | ((h0 & uchar(0x03u)) << uchar(4u))",
            "(l1 & uchar(0x0Fu)) | ((h1 & uchar(0x03u)) << uchar(4u))",
            "(l2 & uchar(0x0Fu)) | ((h2 & uchar(0x03u)) << uchar(4u))",
            "(l3 & uchar(0x0Fu)) | ((h3 & uchar(0x03u)) << uchar(4u))",
        ], "fds0");
        let q2 = stores("b", [
            "(l0 >> uchar(4u)) | (h0 & uchar(0x30u))",
            "(l1 >> uchar(4u)) | (h1 & uchar(0x30u))",
            "(l2 >> uchar(4u)) | (h2 & uchar(0x30u))",
            "(l3 >> uchar(4u)) | (h3 & uchar(0x30u))",
        ], "fds2");
        let q1 = stores("c", [
            "(l0 & uchar(0x0Fu)) | ((h0 & uchar(0x0Cu)) << uchar(2u))",
            "(l1 & uchar(0x0Fu)) | ((h1 & uchar(0x0Cu)) << uchar(2u))",
            "(l2 & uchar(0x0Fu)) | ((h2 & uchar(0x0Cu)) << uchar(2u))",
            "(l3 & uchar(0x0Fu)) | ((h3 & uchar(0x0Cu)) << uchar(2u))",
        ], "fds1");
        let q3 = stores("d", [
            "(l0 >> uchar(4u)) | ((h0 & uchar(0xC0u)) >> uchar(2u))",
            "(l1 >> uchar(4u)) | ((h1 & uchar(0xC0u)) >> uchar(2u))",
            "(l2 >> uchar(4u)) | ((h2 & uchar(0xC0u)) >> uchar(2u))",
            "(l3 >> uchar(4u)) | ((h3 & uchar(0xC0u)) >> uchar(2u))",
        ], "fds3");
        let mma_q0 = Self::emit_f16_mma_tile_wres("b * 256u + n * 128u");
        let mma_q2 = Self::emit_f16_mma_tile_wres("b * 256u + n * 128u + 64u");
        let mma_q1 = Self::emit_f16_mma_tile_wres("b * 256u + n * 128u + 32u");
        let mma_q3 = Self::emit_f16_mma_tile_wres("b * 256u + n * 128u + 96u");
        let k_loop = format!(
            r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 210ul;
        half d = *(device const half*)(blk + 208u);
        float fd = float(d);
        #pragma unroll
        for (uint n = 0u; n < 2u; n++) {{
            device const ushort* ql0p = (device const ushort*)(blk + n * 64u + t_half * 16u);
            device const ushort* ql1p = ql0p + 16u;
            device const ushort* qhp  = (device const ushort*)(blk + 128u + n * 32u + t_half * 16u);
            device const char* sc = (device const char*)(blk + 192u + n * 8u + t_half);
            float fds0 = fd * float(sc[0]), fds1 = fd * float(sc[2]), fds2 = fd * float(sc[4]), fds3 = fd * float(sc[6]);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* e0 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            uchar4 h0 = as_type<uchar4>(ushort2(qhp[0], qhp[1])), h1 = as_type<uchar4>(ushort2(qhp[2], qhp[3]));
            uchar4 h2 = as_type<uchar4>(ushort2(qhp[4], qhp[5])), h3 = as_type<uchar4>(ushort2(qhp[6], qhp[7]));
            {{
                uchar4 l0 = as_type<uchar4>(ushort2(ql0p[0], ql0p[1])), l1 = as_type<uchar4>(ushort2(ql0p[2], ql0p[3]));
                uchar4 l2 = as_type<uchar4>(ushort2(ql0p[4], ql0p[5])), l3 = as_type<uchar4>(ushort2(ql0p[6], ql0p[7]));
{q0}{mma_q0}{q2}{mma_q2}            }}
            {{
                uchar4 l0 = as_type<uchar4>(ushort2(ql1p[0], ql1p[1])), l1 = as_type<uchar4>(ushort2(ql1p[2], ql1p[3]));
                uchar4 l2 = as_type<uchar4>(ushort2(ql1p[4], ql1p[5])), l3 = as_type<uchar4>(ushort2(ql1p[6], ql1p[7]));
{q1}{mma_q1}{q3}{mma_q3}            }}
        }}
    }}"#
        );
        Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, cap, 64 * 64, &k_loop)
    }

    pub fn msl_q6k_batch_w3(&self, rows: usize, cols: usize, cap: f32, k: usize) -> String {
        assert!(cols % 256 == 0, "q6k_batch_w cols must be a multiple of 256");
        assert!(rows > 0 && k >= 9 && k <= 512, "q6k_batch_w requires rows>0, k in 9..=512");
        let nb = cols / 256;
        let row_bytes = nb * 210;
        let fn_name = format!("keel_{}_q6k_bw3", self.name);
        let stores = |tag: &str, exprs: [&str; 4], fds: &str| -> String {
            let mut s = String::new();
            for (j, e) in exprs.iter().enumerate() {
                s.push_str(&format!(
                    "                float4 v{tag}{j} = fma(float4({e}), {fds}, -32.0f * {fds});\n                half4 g{tag}{j} = half4(v{tag}{j});\n                d0[{j}] = g{tag}{j};\n                e0[{j}] = half4(v{tag}{j} - float4(g{tag}{j}));\n"
                ));
            }
            s
        };
        let q0 = stores("a", [
            "(l0 & uchar(0x0Fu)) | ((h0 & uchar(0x03u)) << uchar(4u))",
            "(l1 & uchar(0x0Fu)) | ((h1 & uchar(0x03u)) << uchar(4u))",
            "(l2 & uchar(0x0Fu)) | ((h2 & uchar(0x03u)) << uchar(4u))",
            "(l3 & uchar(0x0Fu)) | ((h3 & uchar(0x03u)) << uchar(4u))",
        ], "fds0");
        let q2 = stores("b", [
            "(l0 >> uchar(4u)) | (h0 & uchar(0x30u))",
            "(l1 >> uchar(4u)) | (h1 & uchar(0x30u))",
            "(l2 >> uchar(4u)) | (h2 & uchar(0x30u))",
            "(l3 >> uchar(4u)) | (h3 & uchar(0x30u))",
        ], "fds2");
        let q1 = stores("c", [
            "(l0 & uchar(0x0Fu)) | ((h0 & uchar(0x0Cu)) << uchar(2u))",
            "(l1 & uchar(0x0Fu)) | ((h1 & uchar(0x0Cu)) << uchar(2u))",
            "(l2 & uchar(0x0Fu)) | ((h2 & uchar(0x0Cu)) << uchar(2u))",
            "(l3 & uchar(0x0Fu)) | ((h3 & uchar(0x0Cu)) << uchar(2u))",
        ], "fds1");
        let q3 = stores("d", [
            "(l0 >> uchar(4u)) | ((h0 & uchar(0xC0u)) >> uchar(2u))",
            "(l1 >> uchar(4u)) | ((h1 & uchar(0xC0u)) >> uchar(2u))",
            "(l2 >> uchar(4u)) | ((h2 & uchar(0xC0u)) >> uchar(2u))",
            "(l3 >> uchar(4u)) | ((h3 & uchar(0xC0u)) >> uchar(2u))",
        ], "fds3");
        let mma_q0 = Self::emit_f16_mma_tile_wres3("b * 256u + n * 128u", cols);
        let mma_q2 = Self::emit_f16_mma_tile_wres3("b * 256u + n * 128u + 64u", cols);
        let mma_q1 = Self::emit_f16_mma_tile_wres3("b * 256u + n * 128u + 32u", cols);
        let mma_q3 = Self::emit_f16_mma_tile_wres3("b * 256u + n * 128u + 96u", cols);
        let k_loop = format!(
            r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 210ul;
        half d = *(device const half*)(blk + 208u);
        float fd = float(d);
        #pragma unroll
        for (uint n = 0u; n < 2u; n++) {{
            device const ushort* ql0p = (device const ushort*)(blk + n * 64u + t_half * 16u);
            device const ushort* ql1p = ql0p + 16u;
            device const ushort* qhp  = (device const ushort*)(blk + 128u + n * 32u + t_half * 16u);
            device const char* sc = (device const char*)(blk + 192u + n * 8u + t_half);
            float fds0 = fd * float(sc[0]), fds1 = fd * float(sc[2]), fds2 = fd * float(sc[4]), fds3 = fd * float(sc[6]);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* e0 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            uchar4 h0 = as_type<uchar4>(ushort2(qhp[0], qhp[1])), h1 = as_type<uchar4>(ushort2(qhp[2], qhp[3]));
            uchar4 h2 = as_type<uchar4>(ushort2(qhp[4], qhp[5])), h3 = as_type<uchar4>(ushort2(qhp[6], qhp[7]));
            {{
                uchar4 l0 = as_type<uchar4>(ushort2(ql0p[0], ql0p[1])), l1 = as_type<uchar4>(ushort2(ql0p[2], ql0p[3]));
                uchar4 l2 = as_type<uchar4>(ushort2(ql0p[4], ql0p[5])), l3 = as_type<uchar4>(ushort2(ql0p[6], ql0p[7]));
{q0}{mma_q0}{q2}{mma_q2}            }}
            {{
                uchar4 l0 = as_type<uchar4>(ushort2(ql1p[0], ql1p[1])), l1 = as_type<uchar4>(ushort2(ql1p[2], ql1p[3]));
                uchar4 l2 = as_type<uchar4>(ushort2(ql1p[4], ql1p[5])), l3 = as_type<uchar4>(ushort2(ql1p[6], ql1p[7]));
{q1}{mma_q1}{q3}{mma_q3}            }}
        }}
    }}"#
        );
        Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, cap, 64 * 64, &k_loop)
    }

    /// Q4-D stage 9: weight-residual DIRECT_B variant of the
    /// Q8_0 batch kernel (`k >= 9` form only). The dequant runs
    /// in f32 (exact for Q8_0: fp16 scale times int8 quants)
    /// and each value is stored as an fp16 hi/lo pair — hi at
    /// the stock tile offsets, lo one tile later — so the MMA
    /// step reconstructs the weights to ~2^-22 relative
    /// instead of the stock tile's ~2^-11. 2x the MMA count.
    pub fn msl_q8_0_batch_w(&self, rows: usize, cols: usize, k: usize) -> String {
        assert!(cols % 32 == 0, "q8_0_batch_w cols must be a multiple of 32");
        assert!(rows > 0 && k >= 9 && k <= 512, "q8_0_batch_w requires rows>0, k in 9..=512");
        let nb = cols / 32;
        let row_bytes = nb * 34;
        let fn_name = format!("keel_{}_q8_0_bw", self.name);
        let mma_tile = Self::emit_f16_mma_tile_wres("b * 32u");
        let k_loop = format!(
            r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 34ul;
        half hd = *(device const half*)blk;
        float fd = float(hd);
        device const ushort* q0 = (device const ushort*)(blk + 2u + t_half * 16u);
        threadgroup half4* da4 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
        threadgroup half4* db4 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
        float4 v0 = float4(as_type<char4>(ushort2(q0[0], q0[1]))) * fd;
        float4 v1 = float4(as_type<char4>(ushort2(q0[2], q0[3]))) * fd;
        float4 v2 = float4(as_type<char4>(ushort2(q0[4], q0[5]))) * fd;
        float4 v3 = float4(as_type<char4>(ushort2(q0[6], q0[7]))) * fd;
        half4 g0 = half4(v0); da4[0] = g0; db4[0] = half4(v0 - float4(g0));
        half4 g1 = half4(v1); da4[1] = g1; db4[1] = half4(v1 - float4(g1));
        half4 g2 = half4(v2); da4[2] = g2; db4[2] = half4(v2 - float4(g2));
        half4 g3 = half4(v3); da4[3] = g3; db4[3] = half4(v3 - float4(g3));
{mma_tile}    }}"#
        );
        Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 64, &k_loop)
    }

    pub fn msl_q8_0_batch_w3(&self, rows: usize, cols: usize, k: usize) -> String {
        assert!(cols % 32 == 0, "q8_0_batch_w cols must be a multiple of 32");
        assert!(rows > 0 && k >= 9 && k <= 512, "q8_0_batch_w requires rows>0, k in 9..=512");
        let nb = cols / 32;
        let row_bytes = nb * 34;
        let fn_name = format!("keel_{}_q8_0_bw3", self.name);
        let mma_tile = Self::emit_f16_mma_tile_wres3("b * 32u", cols);
        let k_loop = format!(
            r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 34ul;
        half hd = *(device const half*)blk;
        float fd = float(hd);
        device const ushort* q0 = (device const ushort*)(blk + 2u + t_half * 16u);
        threadgroup half4* da4 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
        threadgroup half4* db4 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
        float4 v0 = float4(as_type<char4>(ushort2(q0[0], q0[1]))) * fd;
        float4 v1 = float4(as_type<char4>(ushort2(q0[2], q0[3]))) * fd;
        float4 v2 = float4(as_type<char4>(ushort2(q0[4], q0[5]))) * fd;
        float4 v3 = float4(as_type<char4>(ushort2(q0[6], q0[7]))) * fd;
        half4 g0 = half4(v0); da4[0] = g0; db4[0] = half4(v0 - float4(g0));
        half4 g1 = half4(v1); da4[1] = g1; db4[1] = half4(v1 - float4(g1));
        half4 g2 = half4(v2); da4[2] = g2; db4[2] = half4(v2 - float4(g2));
        half4 g3 = half4(v3); da4[3] = g3; db4[3] = half4(v3 - float4(g3));
{mma_tile}    }}"#
        );
        Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 64, &k_loop)
    }

    pub fn msl_q5k_batch_ex(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> String {
        assert!(cols % 256 == 0, "q5k_batch cols must be a multiple of 256");
        assert!(rows > 0 && k >= 2 && k <= 512, "q5k_batch requires rows>0, k in 2..=512");
        let nb = cols / 256;
        let row_bytes = nb * 176;
        let fn_name = format!("keel_{}_q5k_b", self.name);

        if k >= 9 && fp16_mma {
            let mma_64 = Self::emit_f16_mma_tile_bk64("b * 256u + c * 64u", "b * 256u + c * 64u + 32u");
            let k_loop = format!(
                r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 176ul;
        half2 dm = *(device const half2*)blk;
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);
        uint4 hv = *(device const uint4*)(blk + 16u + t_half * 16u);
        uchar4 h0 = as_type<uchar4>(hv.x), h1 = as_type<uchar4>(hv.y);
        uchar4 h2 = as_type<uchar4>(hv.z), h3 = as_type<uchar4>(hv.w);

        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            half hd1 = dm.x * half(sc_lo), hmn1 = dm.y * half(m_lo);
            half hd2 = dm.x * half(sc_hi), hmn2 = dm.y * half(m_hi);
            uchar sh_lo = uchar(2u * c);
            uchar sh_hi = uchar(2u * c + 1u);
            uint4 qv = *(device const uint4*)(blk + 48u + c * 32u + t_half * 16u);
            uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
            uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
            threadgroup half4* d0 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
            threadgroup half4* d1 = (threadgroup half4*)(sa + 2048u + r_loc * 32u + t_half * 16u);
            d0[0] = fma(half4((b0 & uchar(0x0Fu)) | (((h0 >> sh_lo) & uchar(1u)) << uchar(4u))), hd1, -hmn1);
            d0[1] = fma(half4((b1 & uchar(0x0Fu)) | (((h1 >> sh_lo) & uchar(1u)) << uchar(4u))), hd1, -hmn1);
            d0[2] = fma(half4((b2 & uchar(0x0Fu)) | (((h2 >> sh_lo) & uchar(1u)) << uchar(4u))), hd1, -hmn1);
            d0[3] = fma(half4((b3 & uchar(0x0Fu)) | (((h3 >> sh_lo) & uchar(1u)) << uchar(4u))), hd1, -hmn1);
            d1[0] = fma(half4((b0 >> uchar(4u)) | (((h0 >> sh_hi) & uchar(1u)) << uchar(4u))), hd2, -hmn2);
            d1[1] = fma(half4((b1 >> uchar(4u)) | (((h1 >> sh_hi) & uchar(1u)) << uchar(4u))), hd2, -hmn2);
            d1[2] = fma(half4((b2 >> uchar(4u)) | (((h2 >> sh_hi) & uchar(1u)) << uchar(4u))), hd2, -hmn2);
            d1[3] = fma(half4((b3 >> uchar(4u)) | (((h3 >> sh_hi) & uchar(1u)) << uchar(4u))), hd2, -hmn2);
{mma_64}        }}
    }}"#
            );
            return Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 64, &k_loop);
        }

        if k >= 9 {
            assert!(k <= 32, "pure-FP32 q5k batch requires k <= 32");
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u, t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;
    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 176ul;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uint s0 = *(device const uint*)(blk + 4u);
        uint s1 = *(device const uint*)(blk + 8u);
        uint s2 = *(device const uint*)(blk + 12u);
        uint4 hv = *(device const uint4*)(blk + 16u + t_half * 16u);
        uchar4 h0 = as_type<uchar4>(hv.x), h1 = as_type<uchar4>(hv.y);
        uchar4 h2 = as_type<uchar4>(hv.z), h3 = as_type<uchar4>(hv.w);
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {{
            uint sh = (c & 1u) << 4u;
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            uint sc_lo = (c < 2u) ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
            uint sc_hi = (c < 2u) ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
            uint m_lo  = (c < 2u) ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
            uint m_hi  = (c < 2u) ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
            float d1 = d * float(sc_lo), mn1 = dmin * float(m_lo);
            float d2 = d * float(sc_hi), mn2 = dmin * float(m_hi);
            uchar sh_lo = uchar(2u * c), sh_hi = uchar(2u * c + 1u);
            uint4 qv = *(device const uint4*)(blk + 48u + c * 32u + t_half * 16u);
            uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
            uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
            uint x_base = b * 256u + c * 64u;
            threadgroup float4* da4 = (threadgroup float4*)(sa + r_loc * 32u + t_half * 16u);
            {{
                da4[0] = float4((b0 & uchar(0x0Fu)) | (((h0 >> sh_lo) & uchar(1u)) << uchar(4u))) * d1 - mn1;
                da4[1] = float4((b1 & uchar(0x0Fu)) | (((h1 >> sh_lo) & uchar(1u)) << uchar(4u))) * d1 - mn1;
                da4[2] = float4((b2 & uchar(0x0Fu)) | (((h2 >> sh_lo) & uchar(1u)) << uchar(4u))) * d1 - mn1;
                da4[3] = float4((b3 & uchar(0x0Fu)) | (((h3 >> sh_lo) & uchar(1u)) << uchar(4u))) * d1 - mn1;
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
                    uint col = idx >> 5u, p = idx & 31u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
                    simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
                    simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
                    simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
                    simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
                    simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
                    simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
                    simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
                    simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
                    simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
                    simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            {{
                da4[0] = float4((b0 >> uchar(4u)) | (((h0 >> sh_hi) & uchar(1u)) << uchar(4u))) * d2 - mn2;
                da4[1] = float4((b1 >> uchar(4u)) | (((h1 >> sh_hi) & uchar(1u)) << uchar(4u))) * d2 - mn2;
                da4[2] = float4((b2 >> uchar(4u)) | (((h2 >> sh_hi) & uchar(1u)) << uchar(4u))) * d2 - mn2;
                da4[3] = float4((b3 >> uchar(4u)) | (((h3 >> sh_hi) & uchar(1u)) << uchar(4u))) * d2 - mn2;
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
                    uint col = idx >> 5u, p = idx & 31u;
                    sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + 32u + col] : 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {{
                    simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
                    simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
                    simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
                    simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
                    simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
                    simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
                    simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
                    simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
                    simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
                    simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
                    simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
                    simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
                    simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
                    simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
                    simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}
    simdgroup_store(c00, sa + (sg * 16u) * 32u + 0u, 32u);
    simdgroup_store(c01, sa + (sg * 16u) * 32u + 8u, 32u);
    simdgroup_store(c02, sa + (sg * 16u) * 32u + 16u, 32u);
    simdgroup_store(c03, sa + (sg * 16u) * 32u + 24u, 32u);
    simdgroup_store(c10, sa + (sg * 16u + 8u) * 32u + 0u, 32u);
    simdgroup_store(c11, sa + (sg * 16u + 8u) * 32u + 8u, 32u);
    simdgroup_store(c12, sa + (sg * 16u + 8u) * 32u + 16u, 32u);
    simdgroup_store(c13, sa + (sg * 16u + 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {{
        uint r = idx >> 5u, p = idx & 31u;
        if (tg_row + r < {rows}u && p < {k}u) {{
            y[ulong(p) * {rows}ul + tg_row + r] = sa[idx];
        }}
    }}
}}
"#,
                rows_m1 = rows - 1
            );
        }

        // k in 2..=8: barrier-free L1-cached 32L NR=4 (16 rows/TG, 100% FP32 exact).
        let exact_rows = rows % 16 == 0;
        let mut s_decl = String::new();
        let mut rbody = String::new();
        let mut s_red = String::new();
        let mut s_write = String::new();
        for r in 0..4 {
            for p in 0..k {
                s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                let yoff = p * rows;
                s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                if exact_rows {
                    s_write.push_str(&format!("        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"));
                } else {
                    s_write.push_str(&format!(
                        "        if (first_row + {r}u < {rows}u) y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"
                    ));
                }
            }
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 176ul;",
                    rows - 1
                )
            };
            let mut p_body = String::new();
            for p in 0..k {
                let xoff = p * cols;
                p_body.push_str(&format!(
                    r#"            {{
                device const float* xb = x + {xoff}ul + b * 256u + x_off;
                float4 xa = *(device const float4*)(xb);
                float4 xb4 = *(device const float4*)(xb + 32u);
                float sa = xa.x + xa.y + xa.z + xa.w;
                float sb = xb4.x + xb4.y + xb4.z + xb4.w;
                s_{r}_{p} += dot(xa, wlo) + dot(xb4, whi) - (sa * m1 + sb * m2);
            }}
"#
                ));
            }
            rbody.push_str(&format!(
                r#"        {{
            {rb_expr}
            half2 dm = *(device const half2*)rb;
            uint s0 = *(device const uint*)(rb + 4u);
            uint s1 = *(device const uint*)(rb + 8u);
            uint s2 = *(device const uint*)(rb + 12u);
            uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
            float d1 = float(dm.x) * float(is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u)));
            float d2 = float(dm.x) * float(is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u)));
            float m1 = float(dm.y) * float(is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u)));
            float m2 = float(dm.y) * float(is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u)));
            uchar4 qs = *(device const uchar4*)(rb + q_off);
            uchar4 qh = *(device const uchar4*)(rb + h_off);
            float4 wlo = float4((qs & uchar(0x0Fu)) | (((qh >> sh_lo) & uchar(1u)) << uchar(4u))) * d1;
            float4 whi = float4((qs >> uchar(4u))   | (((qh >> sh_hi) & uchar(1u)) << uchar(4u))) * d2;
{p_body}        }}
"#
            ));
        }
        let blk_decl = if exact_rows {
            "        device const uchar* blk = rows_p + ulong(b) * 176ul;\n"
        } else {
            ""
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * 4u + sg) * 4u;
    const uint ic = lane >> 3u, il = lane & 7u;
    const uint h_off = 16u + (il << 2u);
    const uint q_off = 48u + (ic << 5u) + (il << 2u);
    const uint x_off = (ic << 6u) + (il << 2u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
    const uchar sh_lo = uchar(2u * ic);
    const uchar sh_hi = uchar(2u * ic + 1u);
{rows_p_decl}{s_decl}    for (uint b = 0u; b < {nb}u; b++) {{
{blk_decl}{rbody}    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower an F16 (`is_bf16=false`) or BF16 (`is_bf16=true`) matvec kernel (`n=1`):
    /// 4 simdgroups x 4 rows = 16 rows/TG (128 threads/TG), 8 elements/lane per step, 4x activation reuse.
    /// Dispatch: `f16_grid(rows)` -> `(rows.div_ceil(16), 128)`.
    pub fn msl_f16_or_bf16(&self, rows: usize, cols: usize, is_bf16: bool) -> String {
        assert!(cols % 32 == 0 && rows > 0, "f16/bf16 requires cols % 32 == 0 and rows > 0");
        let row_bytes = cols * 2;
        let suffix = if is_bf16 { "bf16" } else { "f16" };
        let fn_name = format!("keel_{}_{suffix}", self.name);
        let exact_rows = rows % 16 == 0;
        let load_expr = |r_var: &str| {
            if is_bf16 {
                format!(
                    "device const ushort4* wp = (device const ushort4*)({r_var} + ulong(c) * 2ul);\n            float4 w0 = as_type<float4>(uint4(wp[0]) << 16u);\n            float4 w1 = as_type<float4>(uint4(wp[1]) << 16u);"
                )
            } else {
                format!(
                    "device const half4* wp = (device const half4*)({r_var} + ulong(c) * 2ul);\n            float4 w0 = float4(wp[0]);\n            float4 w1 = float4(wp[1]);"
                )
            }
        };
        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..4 {
            let rp_expr = if exact_rows {
                format!("device const uchar* rp = rows_p + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rp = w + ulong(rr_{r}) * {row_bytes}ul;",
                    rows - 1
                )
            };
            let ld = load_expr("rp");
            row_body.push_str(&format!(
                r#"        {{
            {rp_expr}
            {ld}
            sum{r} += dot(x0, w0) + dot(x1, w1);
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * 4u + sg) * 4u;
{rows_p_decl}    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint c = lane * 8u; c < {cols}u; c += 256u) {{
        float4 x0 = *(device const float4*)(x + c);
        float4 x1 = *(device const float4*)(x + c + 4u);
{row_body}    }}
    float t0 = simd_sum(sum0);
    float t1 = simd_sum(sum1);
    float t2 = simd_sum(sum2);
    float t3 = simd_sum(sum3);
    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    pub fn msl_f16(&self, rows: usize, cols: usize) -> String {
        self.msl_f16_or_bf16(rows, cols, false)
    }

    pub fn msl_bf16(&self, rows: usize, cols: usize) -> String {
        self.msl_f16_or_bf16(rows, cols, true)
    }

    /// Lower a batched F16 (`is_bf16=false`) or BF16 (`is_bf16=true`) matvec (`k` in `2..=512`).
    pub fn msl_f16_or_bf16_batch_ex(&self, rows: usize, cols: usize, k: usize, is_bf16: bool, fp16_mma: bool) -> String {
        assert!(cols % 32 == 0 && rows > 0 && k >= 2 && k <= 512);
        let nb = cols / 32;
        let row_bytes = cols * 2;
        let suffix = if is_bf16 { "bf16" } else { "f16" };
        let fn_name = format!("keel_{}_{suffix}_b", self.name);

        if k >= 9 && fp16_mma {
            let mma_tile = Self::emit_f16_mma_tile("b * 32u");
            let load_body = if is_bf16 {
                r#"        device const ushort4* wp = (device const ushort4*)(row_p + ulong(b * 32u + t_half * 16u) * 2ul);
        threadgroup half4* da4 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
        da4[0] = half4(as_type<float4>(uint4(wp[0]) << 16u));
        da4[1] = half4(as_type<float4>(uint4(wp[1]) << 16u));
        da4[2] = half4(as_type<float4>(uint4(wp[2]) << 16u));
        da4[3] = half4(as_type<float4>(uint4(wp[3]) << 16u));"#
            } else {
                r#"        device const half4* wp = (device const half4*)(row_p + ulong(b * 32u + t_half * 16u) * 2ul);
        threadgroup half4* da4 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
        da4[0] = wp[0];
        da4[1] = wp[1];
        da4[2] = wp[2];
        da4[3] = wp[3];"#
            };
            let k_loop = format!(
                r#"    for (uint b = 0u; b < {nb}u; b++) {{
{load_body}
{mma_tile}    }}"#
            );
            return Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 32, &k_loop);
        }

        if k >= 9 {
            assert!(k <= 32, "pure-FP32 f16/bf16 batch requires k <= 32");
            let load_f32 = if is_bf16 {
                r#"        device const ushort4* wp = (device const ushort4*)(row_p + ulong(b * 32u + t_half * 16u) * 2ul);
        threadgroup float4* da4 = (threadgroup float4*)(sa + r_loc * 32u + t_half * 16u);
        da4[0] = as_type<float4>(uint4(wp[0]) << 16u);
        da4[1] = as_type<float4>(uint4(wp[1]) << 16u);
        da4[2] = as_type<float4>(uint4(wp[2]) << 16u);
        da4[3] = as_type<float4>(uint4(wp[3]) << 16u);"#
            } else {
                r#"        device const half4* wp = (device const half4*)(row_p + ulong(b * 32u + t_half * 16u) * 2ul);
        threadgroup float4* da4 = (threadgroup float4*)(sa + r_loc * 32u + t_half * 16u);
        da4[0] = float4(wp[0]);
        da4[1] = float4(wp[1]);
        da4[2] = float4(wp[2]);
        da4[3] = float4(wp[3]);"#
            };
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u, t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;
    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = 0u; b < {nb}u; b++) {{
{load_f32}
        uint x_base = b * 32u;
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
            uint col = idx >> 5u, p = idx & 31u;
            sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {{
            simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
            simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
            simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
            simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
            simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
            simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
            simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
            simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    simdgroup_store(c00, sa + (sg * 16u) * 32u + 0u, 32u);
    simdgroup_store(c01, sa + (sg * 16u) * 32u + 8u, 32u);
    simdgroup_store(c02, sa + (sg * 16u) * 32u + 16u, 32u);
    simdgroup_store(c03, sa + (sg * 16u) * 32u + 24u, 32u);
    simdgroup_store(c10, sa + (sg * 16u + 8u) * 32u + 0u, 32u);
    simdgroup_store(c11, sa + (sg * 16u + 8u) * 32u + 8u, 32u);
    simdgroup_store(c12, sa + (sg * 16u + 8u) * 32u + 16u, 32u);
    simdgroup_store(c13, sa + (sg * 16u + 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {{
        uint r = idx >> 5u, p = idx & 31u;
        if (tg_row + r < {rows}u && p < {k}u) {{
            y[ulong(p) * {rows}ul + tg_row + r] = sa[idx];
        }}
    }}
}}
"#,
                rows_m1 = rows - 1
            );
        }

        // k in 2..=8: barrier-free L1-cached 4 rows/sg (16 rows/TG, 100% FP32 exact).
        let exact_rows = rows % 16 == 0;
        let mut s_decl = String::new();
        let mut rbody = String::new();
        let mut s_red = String::new();
        let mut s_write = String::new();
        for r in 0..4 {
            for p in 0..k {
                s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                let yoff = p * rows;
                s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                if exact_rows {
                    s_write.push_str(&format!("        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"));
                } else {
                    s_write.push_str(&format!(
                        "        if (first_row + {r}u < {rows}u) y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"
                    ));
                }
            }
            let rp_expr = if exact_rows {
                format!("device const uchar* rp = rows_p + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rp = w + ulong(rr_{r}) * {row_bytes}ul;",
                    rows - 1
                )
            };
            let ld = if is_bf16 {
                "device const ushort4* wp = (device const ushort4*)(rp + ulong(c) * 2ul);\n            float4 w0 = as_type<float4>(uint4(wp[0]) << 16u);\n            float4 w1 = as_type<float4>(uint4(wp[1]) << 16u);"
            } else {
                "device const half4* wp = (device const half4*)(rp + ulong(c) * 2ul);\n            float4 w0 = float4(wp[0]);\n            float4 w1 = float4(wp[1]);"
            };
            let mut p_body = String::new();
            for p in 0..k {
                let xoff = p * cols;
                p_body.push_str(&format!(
                    "            {{ float4 x0 = *(device const float4*)(x + {xoff}ul + c); float4 x1 = *(device const float4*)(x + {xoff}ul + c + 4u); s_{r}_{p} += dot(x0, w0) + dot(x1, w1); }}\n"
                ));
            }
            rbody.push_str(&format!("        {{\n            {rp_expr}\n            {ld}\n{p_body}        }}\n"));
        }
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * 4u + sg) * 4u;
{rows_p_decl}{s_decl}    for (uint c = lane * 8u; c < {cols}u; c += 256u) {{
{rbody}    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    pub fn msl_f16_batch_ex(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> String {
        self.msl_f16_or_bf16_batch_ex(rows, cols, k, false, fp16_mma)
    }

    pub fn msl_bf16_batch_ex(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> String {
        self.msl_f16_or_bf16_batch_ex(rows, cols, k, true, fp16_mma)
    }

    /// Lower a Q8_0MatVec program (GGUF block_q8_0, 34 bytes per 32 elements)
    /// to a statically specialized Metal kernel:
    /// - 4 simdgroups x 4 rows = 16 rows/TG (128 threads/TG, max_tg=1024).
    /// - 4 lanes per block (8 blocks per simdgroup/iter), 8 int8 weights per lane
    ///   via alignment-safe `packed_char4` loads, 4x activation reuse across 4 rows.
    /// Dispatch: `q8_0_grid(rows)` -> `((rows + 15) / 16, 128)`.
    pub fn msl_q8_0(&self, rows: usize, cols: usize) -> String {
        assert!(cols % 32 == 0, "q8_0 cols must be a multiple of 32");
        assert!(rows > 0, "q8_0 rows must be > 0");
        assert!(self.eps().is_none(), "msl_q8_0 does not yet lower RmsNorm");
        let nb = cols / 32;
        let row_bytes = nb * 34;
        let nsg = 4usize;
        let nr = 4usize;
        let fn_name = format!("keel_{}_q8_0", self.name);
        let exact_rows = rows % 16 == 0;

        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 34ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            float d = float(*(device const half*)rb);
            packed_char4 q0 = *(device const packed_char4*)(rb + 2u + il);
            packed_char4 q1 = *(device const packed_char4*)(rb + 6u + il);
            sum{r} += d * (dot(x0, float4(q0)) + dot(x1, float4(q1)));
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let blk_decl = if exact_rows {
            format!("        device const uchar* blk = rows_p + ulong(b) * 34ul;\n")
        } else {
            String::new()
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q8_0 v1: 4 simdgroups x 4 rows (16 rows/TG), 4 lanes/block (8 blocks/iter),
// coalesced packed_char4 loads, 4x activation reuse.
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 3u;
{rows_p_decl}    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint b = ix; b < {nb}u; b += 8u) {{
        device const float* xb = x + b * 32u + il;
        float4 x0 = *(device const float4*)(xb);
        float4 x1 = *(device const float4*)(xb + 4u);
{blk_decl}{row_body}    }}
    float t0 = simd_sum(sum0);
    float t1 = simd_sum(sum1);
    float t2 = simd_sum(sum2);
    float t3 = simd_sum(sum3);
    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower a Q2KMatVec program (GGUF block_q2_K, 84 bytes per 256
    /// elements: 16 packed scale/min bytes, 64 2-bit quant bytes,
    /// f16 d, f16 dmin) to a statically specialized Metal kernel.
    /// Geometry: 4 simdgroups x 1 row = 4 rows/TG; each lane owns 8
    /// consecutive elements of every 256-block, which is exactly one
    /// (scale, min, shift) group in ggml's dequantize_row_q2_K walk,
    /// so a lane's partial is dl * sum(q_i * x_i) - ml * sum(x_i).
    /// Correctness-grade. Dispatch: `q2k_grid(rows)`.
    pub fn msl_q2k(&self, rows: usize, cols: usize) -> String {
        assert!(cols % 256 == 0, "q2k cols must be a multiple of 256");
        assert!(rows > 0, "q2k rows must be > 0");
        assert!(self.eps().is_none(), "msl_q2k does not yet lower RmsNorm");
        let nb = cols / 256;
        let row_bytes = nb * 84;
        let fn_name = format!("keel_{}_q2k", self.name);
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel Q2_K v1: 4 simdgroups x 1 row (4 rows/TG); each lane owns 8
// consecutive elements per 256-block (a single scale group).
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint row = tg * 4u + sg;
    const uint rr = min(row, {rows}u - 1u);
    device const uchar* rp = w + ulong(rr) * {row_bytes}ul;
    const uint e0 = lane * 8u;
    const uint hf = e0 >> 7u;
    const uint rem = e0 & 127u;
    const uint jj = rem >> 5u;
    const uint grp = (rem >> 4u) & 1u;
    const uint ll = rem & 15u;
    const uint sc_idx = hf * 8u + jj * 2u + grp;
    const uint shift = jj * 2u;
    const uint qoff = 16u + hf * 32u + grp * 16u + ll;
    float sum = 0.0f;
    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = rp + ulong(b) * 84ul;
        float d = float(*(device const half*)(blk + 80u));
        float dmin = float(*(device const half*)(blk + 82u));
        const uint sc = blk[sc_idx];
        const float dl = d * float(sc & 0xFu);
        const float ml = dmin * float(sc >> 4u);
        device const uchar* qb = blk + qoff;
        device const float* xb = x + b * 256u + e0;
        float4 x0 = *(device const float4*)(xb);
        float4 x1 = *(device const float4*)(xb + 4u);
        float qd = float((qb[0] >> shift) & 3u) * x0.x + float((qb[1] >> shift) & 3u) * x0.y
                 + float((qb[2] >> shift) & 3u) * x0.z + float((qb[3] >> shift) & 3u) * x0.w
                 + float((qb[4] >> shift) & 3u) * x1.x + float((qb[5] >> shift) & 3u) * x1.y
                 + float((qb[6] >> shift) & 3u) * x1.z + float((qb[7] >> shift) & 3u) * x1.w;
        float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        sum += dl * qd - ml * xs;
    }}
    const float t = simd_sum(sum);
    if (lane == 0u && row < {rows}u) y[row] = t;
}}
"#
        )
    }

    /// Lower an F32MatVec program (dense f32 row-major weights) to a
    /// statically specialized Metal kernel. Same geometry as Q8_0:
    /// 4 simdgroups x 4 rows = 16 rows/TG, 4 lanes per 32-element
    /// block (8 blocks per simdgroup/iter), float4 weight loads.
    /// Dispatch: `f32_grid(rows)`.
    pub fn msl_f32(&self, rows: usize, cols: usize) -> String {
        assert!(rows > 0, "f32 rows must be > 0");
        assert!(self.eps().is_none(), "msl_f32 does not yet lower RmsNorm");
        if cols % 32 != 0 {
            // Narrow tensors (small ranks, gates) take the scalar
            // variant: one thread per row, sequential dot. The
            // wide path below stays the fast path; the choice is
            // a shape rule of the lowering, not a model rule.
            let fn_name = format!("keel_{}_f32s", self.name);
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(device const float* w [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       uint row [[thread_position_in_grid]]) {{
    if (row >= {rows}u) return;
    device const float* wr = w + (ulong)row * {cols}u;
    float acc = 0.0f;
    for (uint j = 0; j < {cols}u; j++) acc += wr[j] * x[j];
    y[row] = acc;
}}
"#
            );
        }
        let nb = cols / 32;
        let nsg = 4usize;
        let nr = 4usize;
        let fn_name = format!("keel_{}_f32", self.name);
        let exact_rows = rows % 16 == 0;

        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            let rb_expr = if exact_rows {
                format!("device const float* rb = blk + {}ul;", r * cols)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const float* rb = w + ulong(rr_{r}) * {cols}ul + ulong(b) * 32ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            float4 w0 = *(device const float4*)(rb + il);
            float4 w1 = *(device const float4*)(rb + il + 4u);
            sum{r} += dot(x0, w0) + dot(x1, w1);
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let blk_decl = if exact_rows {
            "        device const float* blk = rows_p + ulong(b) * 32ul;\n".to_string()
        } else {
            String::new()
        };
        let rows_p_decl = if exact_rows {
            format!("    device const float* rows_p = w + ulong(first_row) * {cols}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel F32 v1: 4 simdgroups x 4 rows (16 rows/TG), 4 lanes/block
// (8 blocks/iter), float4 loads, 4x activation reuse.
kernel void {fn_name}(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 3u;
{rows_p_decl}    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint b = ix; b < {nb}u; b += 8u) {{
        device const float* xb = x + b * 32u + il;
        float4 x0 = *(device const float4*)(xb);
        float4 x1 = *(device const float4*)(xb + 4u);
{blk_decl}{row_body}    }}
    float t0 = simd_sum(sum0);
    float t1 = simd_sum(sum1);
    float t2 = simd_sum(sum2);
    float t3 = simd_sum(sum3);
    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower a Mxfp4MatVec program (GGUF block_mxfp4, 17 bytes per 32
    /// elements) to a statically specialized Metal kernel. Same geometry
    /// as Q8_0: 4 simdgroups x 4 rows = 16 rows/TG, 4 lanes per block
    /// (8 blocks per simdgroup/iter); each lane owns 8 consecutive
    /// elements of the block (low nibbles for lanes 0-1, high nibbles
    /// for lanes 2-3). Correctness-grade: the FP4 value table is an
    /// arithmetic select, the E8M0 scale is materialized as raw f32
    /// bits exactly as llama.cpp's e8m0 half-scale conversion does.
    /// Dispatch: `mxfp4_grid(rows)` -> `((rows + 15) / 16, 128)`.
    pub fn msl_mxfp4(&self, rows: usize, cols: usize) -> String {
        assert!(cols % 32 == 0, "mxfp4 cols must be a multiple of 32");
        assert!(rows > 0, "mxfp4 rows must be > 0");
        assert!(self.eps().is_none(), "msl_mxfp4 does not yet lower RmsNorm");
        let nb = cols / 32;
        let row_bytes = nb * 17;
        let nsg = 4usize;
        let nr = 4usize;
        let fn_name = format!("keel_{}_mxfp4", self.name);
        let exact_rows = rows % 16 == 0;

        let mut row_body = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n            device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 17ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"        {{
            {rb_expr}
            uint e = rb[0];
            float d = e < 2u ? as_type<float>(0x00200000u << e) : as_type<float>((e - 1u) << 23u);
            packed_uchar4 q0 = *(device const packed_uchar4*)(rb + 1u + qoff);
            packed_uchar4 q1 = *(device const packed_uchar4*)(rb + 5u + qoff);
            float4 t0 = float4(keel_mxfp4_tab((uint(q0.x) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q0.y) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q0.z) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q0.w) >> qsh) & 0xFu));
            float4 t1 = float4(keel_mxfp4_tab((uint(q1.x) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q1.y) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q1.z) >> qsh) & 0xFu),
                               keel_mxfp4_tab((uint(q1.w) >> qsh) & 0xFu));
            sum{r} += d * (dot(t0, x0) + dot(t1, x1));
        }}
"#
            ));
            if exact_rows {
                s_write.push_str(&format!("        y[first_row + {r}u] = t{r};\n"));
            } else {
                s_write.push_str(&format!(
                    "        if (first_row + {r}u < {rows}u) y[first_row + {r}u] = t{r};\n"
                ));
            }
        }
        let blk_decl = if exact_rows {
            format!("        device const uchar* blk = rows_p + ulong(b) * 17ul;\n")
        } else {
            String::new()
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
// Keel MXFP4 v1: 4 simdgroups x 4 rows (16 rows/TG), 4 lanes/block (8 blocks/iter),
// packed_uchar4 nibble loads, 4x activation reuse. GPT-OSS milestone A:
// correctness-grade native MXFP4 matvec (block = E8M0 byte + 16 qs bytes / 32 elems).
inline float keel_mxfp4_tab(uint nib) {{
    uint m = nib & 7u;
    float v = m <= 4u ? float(m) : (m == 5u ? 6.0f : (m == 6u ? 8.0f : 12.0f));
    return (nib & 8u) != 0u ? -v : v;
}}
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 3u;
    const uint qoff = il & 15u;
    const uint qsh = il >= 16u ? 4u : 0u;
{rows_p_decl}    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint b = ix; b < {nb}u; b += 8u) {{
        device const float* xb = x + b * 32u + il;
        float4 x0 = *(device const float4*)(xb);
        float4 x1 = *(device const float4*)(xb + 4u);
{blk_decl}{row_body}    }}
    float t0 = simd_sum(sum0);
    float t1 = simd_sum(sum1);
    float t2 = simd_sum(sum2);
    float t3 = simd_sum(sum3);
    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// Lower a batched Q8_0MatVec kernel for `k` positions (`k` in `2..=64`):
    /// - `k in 2..=8`: TG-staged NR=4 (`k<=4`) or NR=2 (`k<=8`), 100% FP32 exact.
    /// - `k in 9..=64` with `fp16_mma = true`: `64 x 32/64` `simdgroup_half8x8 -> float8x8`.
    /// - `k in 9..=32` with `fp16_mma = false`: pure-FP32 `simdgroup_float8x8` (`64x32`).
    /// Dispatch: `q8_0_batch_grid(rows, k)`.
    pub fn msl_q8_0_batch(&self, rows: usize, cols: usize, k: usize) -> String {
        self.msl_q8_0_batch_ex(rows, cols, k, true)
    }

    pub fn msl_q8_0_batch_ex(&self, rows: usize, cols: usize, k: usize, fp16_mma: bool) -> String {
        assert!(cols % 32 == 0, "q8_0_batch cols must be a multiple of 32");
        assert!(rows > 0 && k >= 2 && k <= 512, "q8_0_batch requires rows>0, k in 2..=512");
        let nb = cols / 32;
        let row_bytes = nb * 34;
        let fn_name = format!("keel_{}_q8_0_b", self.name);

        if k >= 9 && fp16_mma {
            let mma_tile = Self::emit_f16_mma_tile("b * 32u");
            // Alignment-safe 2B ushort loads (Q8_0 block stride = 34 bytes) -> 3.09 TFLOP/s!
            let k_loop = format!(
                r#"    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 34ul;
        half hd = *(device const half*)blk;
        device const ushort* q0 = (device const ushort*)(blk + 2u + t_half * 16u);
        threadgroup half4* da4 = (threadgroup half4*)(sa + r_loc * 32u + t_half * 16u);
        da4[0] = half4(as_type<char4>(ushort2(q0[0], q0[1]))) * hd;
        da4[1] = half4(as_type<char4>(ushort2(q0[2], q0[3]))) * hd;
        da4[2] = half4(as_type<char4>(ushort2(q0[4], q0[5]))) * hd;
        da4[3] = half4(as_type<char4>(ushort2(q0[6], q0[7]))) * hd;
{mma_tile}    }}"#
            );
            return Self::emit_f16_mma_kernel(&fn_name, rows, row_bytes, 0.0, 64 * 32, &k_loop);
        }

        if k >= 9 {
            assert!(k <= 32, "pure-FP32 q8_0 batch requires k <= 32");
            return format!(
                r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint tg_row = tg * 64u;
    const uint r_loc = tid >> 1u, t_half = tid & 1u;
    device const uchar* row_p = w + ulong(min(tg_row + r_loc, {rows_m1}u)) * {row_bytes}ul;

    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < {nb}u; b++) {{
        device const uchar* blk = row_p + ulong(b) * 34ul;
        float d = float(*(device const half*)blk);
        device const uchar* qp = blk + 2u + t_half * 16u;
        threadgroup float4* da4 = (threadgroup float4*)(sa + r_loc * 32u + t_half * 16u);
        da4[0] = float4(*(device const packed_char4*)(qp + 0u)) * d;
        da4[1] = float4(*(device const packed_char4*)(qp + 4u)) * d;
        da4[2] = float4(*(device const packed_char4*)(qp + 8u)) * d;
        da4[3] = float4(*(device const packed_char4*)(qp + 12u)) * d;
        uint x_base = b * 32u;
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {{
            uint col = idx >> 5u, p = idx & 31u;
            sb[idx] = (p < {k}u) ? x[ulong(p) * {cols}ul + x_base + col] : 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {{
            simdgroup_float8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sa + (sg * 16u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg * 16u + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sb + ks * 32u + 0u, 32u);
            simdgroup_load(mb1, sb + ks * 32u + 8u, 32u);
            simdgroup_load(mb2, sb + ks * 32u + 16u, 32u);
            simdgroup_load(mb3, sb + ks * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
            simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
            simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
            simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
            simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    simdgroup_store(c00, sa + (sg * 16u) * 32u + 0u, 32u);
    simdgroup_store(c01, sa + (sg * 16u) * 32u + 8u, 32u);
    simdgroup_store(c02, sa + (sg * 16u) * 32u + 16u, 32u);
    simdgroup_store(c03, sa + (sg * 16u) * 32u + 24u, 32u);
    simdgroup_store(c10, sa + (sg * 16u + 8u) * 32u + 0u, 32u);
    simdgroup_store(c11, sa + (sg * 16u + 8u) * 32u + 8u, 32u);
    simdgroup_store(c12, sa + (sg * 16u + 8u) * 32u + 16u, 32u);
    simdgroup_store(c13, sa + (sg * 16u + 8u) * 32u + 24u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {{
        uint r = idx >> 5u, p = idx & 31u;
        if (tg_row + r < {rows}u && p < {k}u) {{
            y[ulong(p) * {rows}ul + tg_row + r] = sa[idx];
        }}
    }}
}}
"#,
                rows_m1 = rows - 1
            );
        }

        let nsg = 4usize;
        let nr = if k <= 4 { 4usize } else { 2usize };
        let rpt = nsg * nr;
        let nt = nsg * 32;
        let exact_rows = rows % rpt == 0;

        let mut s_decl = String::new();
        let mut row_body = String::new();
        let mut s_red = String::new();
        let mut s_write = String::new();
        for r in 0..nr {
            for p in 0..k {
                s_decl.push_str(&format!("    float s_{r}_{p} = 0.0f;\n"));
                let yoff = p * rows;
                s_red.push_str(&format!("    float t_{r}_{p} = simd_sum(s_{r}_{p});\n"));
                if exact_rows {
                    s_write.push_str(&format!(
                        "        y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"
                    ));
                } else {
                    s_write.push_str(&format!(
                        "        if (first_row + {r}u < {rows}u) y[{yoff}ul + first_row + {r}u] = t_{r}_{p};\n"
                    ));
                }
            }
            let rb_expr = if exact_rows {
                format!("device const uchar* rb = blk + {}ul;", r * row_bytes)
            } else {
                format!(
                    "uint rr_{r} = min(first_row + {r}u, {}u);\n                device const uchar* rb = w + ulong(rr_{r}) * {row_bytes}ul + ulong(b) * 34ul;",
                    rows - 1
                )
            };
            row_body.push_str(&format!(
                r#"            {{
                {rb_expr}
                float d = float(*(device const half*)rb);
                float4 q0 = float4(*(device const packed_char4*)(rb + 2u + il));
                float4 q1 = float4(*(device const packed_char4*)(rb + 6u + il));
"#
            ));
            for p in 0..k {
                row_body.push_str(&format!(
                    r#"                {{
                    threadgroup const float4* yp = (threadgroup const float4*)(y_sh + ({p}u * 32u + lane) * 8u);
                    s_{r}_{p} += d * (dot(q0, yp[0]) + dot(q1, yp[1]));
                }}
"#
                ));
            }
            row_body.push_str("            }\n");
        }
        let blk_decl = if exact_rows {
            format!("            device const uchar* blk = rows_p + ulong(b) * 34ul;\n")
        } else {
            String::new()
        };
        let rows_p_decl = if exact_rows {
            format!("    device const uchar* rows_p = w + ulong(first_row) * {row_bytes}ul;\n")
        } else {
            String::new()
        };
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]])
{{
    const uint first_row = (tg * {nsg}u + sg) * {nr}u;
    const uint ix = lane >> 2u;
    const uint il = (lane & 3u) << 3u;
{rows_p_decl}    threadgroup float y_sh[{k} * 32 * 8];
{s_decl}    for (uint b0 = 0u; b0 < {nb}u; b0 += 8u) {{
        for (uint idx = tid; idx < {k}u * 32u; idx += {nt}u) {{
            uint p = idx >> 5u;
            uint ln = idx & 31u;
            uint blk_i = b0 + (ln >> 2u);
            if (blk_i < {nb}u) {{
                uint l_il = (ln & 3u) << 3u;
                device const float* xb = x + ulong(p) * {cols}ul + blk_i * 32u + l_il;
                threadgroup float4* yd = (threadgroup float4*)(y_sh + idx * 8u);
                yd[0] = *(device const float4*)(xb);
                yd[1] = *(device const float4*)(xb + 4u);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint b = b0 + ix;
        if (b < {nb}u) {{
{blk_decl}{row_body}        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{s_red}    if (lane == 0u) {{
{s_write}    }}
}}
"#
        )
    }

    /// v0 Q4 lowering (correctness baseline): one simdgroup per
    /// row, lane = element-within-block. Kept as the fallback
    /// for row counts the v1 tiling cannot cover (rows % 8 != 0)
    /// and as the A/B reference for the v1 port.
    fn msl_q4_v0(&self, rows: usize, cols: usize) -> String {
        let nb = cols / 32;
        let row_bytes = nb * 18;
        let _ = rows;
        let fn_name = format!("keel_{}_q4", self.name);
        format!(
            r#"#include <metal_stdlib>
using namespace metal;
kernel void {fn_name}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{{
    device const uchar* rp = w + ulong(row) * {row_bytes}ul;
    float acc = 0.0f;
    for (uint b = 0; b < {nb}u; b++) {{
        device const uchar* blk = rp + b * 18;
        float d = float(*(device const half*)blk);
        uint bi = (lane < 16u) ? lane : lane - 16u;
        uint byte = blk[2 + bi];
        float q = (lane < 16u) ? float(byte & 0x0Fu) - 8.0f : float(byte >> 4u) - 8.0f;
        acc += d * q * x[b * 32 + lane];
    }}
    float tot = simd_sum(acc);
    if (lane == 0u) {{ y[row] = tot; }}
}}
"#
        )
    }

    /// Lower to a specialized Metal kernel: shapes, group size, and
    /// the fusion chain are baked in as literals so the GPU compiler
    /// can unroll and constant-fold. Buffers follow the existing
    /// bonsai-forge convention (see metal_codegen.rs).
    pub fn msl(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        let dual = self.is_dual();
        let norm = self.eps();
        let fn_name = format!("keel_{}", self.name);
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v0 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={}\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str("    uint row [[thread_position_in_grid]]) {\n");
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            // v0 tradeoff (KEEL.md): rms inverse recomputed per thread;
            // x is hidden-size and stays resident in L2.
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = 0; j < COLS; j++) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str(&format!(
                "    const float inv_rms = rsqrt(ss / float(COLS) + {eps:.8e}f);\n"
            ));
        }
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str("    for (uint j = 0; j < COLS; j++) {\n");
        if norm.is_some() {
            src.push_str("        const float xj = x[j] * inv_rms * norm_w[j];\n");
        } else {
            src.push_str("        const float xj = x[j];\n");
        }
        src.push_str(
            "        const uint code_a = (packed_a[row * row_bytes + j / 4u] >> ((j % 4u) * 2u)) & 3u;\n",
        );
        src.push_str(
            "        const float sa = scales_a[row * gpr + j / GROUP];\n",
        );
        src.push_str(
            "        if (code_a == 2u) acc_a += xj * sa; else if (code_a == 0u) acc_a -= xj * sa;\n",
        );
        if dual {
            src.push_str(
                "        const uint code_b = (packed_b[row * row_bytes + j / 4u] >> ((j % 4u) * 2u)) & 3u;\n",
            );
            src.push_str(
                "        const float sb = scales_b[row * gpr + j / GROUP];\n",
            );
            src.push_str(
                "        if (code_b == 2u) acc_b += xj * sb; else if (code_b == 0u) acc_b -= xj * sb;\n",
            );
        }
        src.push_str("    }\n");
        if dual {
            src.push_str(
                "    y[row] = (acc_a / (1.0f + exp(-acc_a))) * acc_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    y[row] = acc_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v1 Metal kernel: one simdgroup (32 lanes) per row.
    ///
    /// Differences from v0 (`msl`): lanes stride the row cooperatively
    /// and reduce with `simd_sum`; packed weights load as `uchar4`
    /// (16 weights per load) when cols % 16 == 0, scalar lane-strided
    /// loads otherwise. The fused norm, when present, is a simdgroup
    /// reduction instead of a per-thread recompute, so v1 removes the
    /// v0 tradeoff as well as the idle lanes. Same buffer layout as
    /// v0; dispatch is one threadgroup of 32 threads per row.
    pub fn msl_v1(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        let dual = self.is_dual();
        let norm = self.eps();
        // uchar4 chunking is exact only when a 16-weight chunk can
        // never cross a scale-group boundary: group % 16 == 0.
        let vec4 = cols % 16 == 0 && group % 16 == 0;
        let fn_name = format!("keel_{}_v1", self.name);
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v1 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} vec4={}\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some(),
            vec4
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint row [[threadgroup_position_in_grid]],\n    uint lane [[thread_index_in_simdgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = lane; j < COLS; j += 32u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str(&format!(
                "    const float inv_rms = rsqrt(simd_sum(ss) / float(COLS) + {eps:.8e}f);\n"
            ));
        }
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        if vec4 {
            // uchar4 path: each lane loads 4 packed bytes (16 weights)
            // per step, striding 32 lanes over the row's byte range.
            src.push_str(
                "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
            );
            src.push_str(
                "    device const uchar4* pa4 = (device const uchar4*)packed_a;\n",
            );
            if dual {
                src.push_str(
                    "    device const uchar4* pb4 = (device const uchar4*)packed_b;\n",
                );
            }
            src.push_str("    for (uint b4 = lane; b4 < n4; b4 += 32u) {\n");
            src.push_str("        const uchar4 ca = pa4[row4 + b4];\n");
            if dual {
                src.push_str("        const uchar4 cb = pb4[row4 + b4];\n");
            }
            src.push_str("        const uint j0 = b4 * 16u;\n");
            src.push_str("        const float sa = scales_a[row * gpr + j0 / GROUP];\n");
            if dual {
                src.push_str("        const float sb = scales_b[row * gpr + j0 / GROUP];\n");
            }
            // GROUP=128 in the flagship: a 16-weight chunk never crosses
            // a group boundary (16 divides 128), so one scale per chunk
            // is exact for the programs Keel v1 targets. The scalar
            // path below stays exact for any group.
            src.push_str("        #pragma unroll\n");
            src.push_str("        for (uint k = 0; k < 16u; k++) {\n");
            src.push_str("            const uint j = j0 + k;\n");
            if norm.is_some() {
                src.push_str(
                    "            const float xj = x[j] * inv_rms * norm_w[j];\n",
                );
            } else {
                src.push_str("            const float xj = x[j];\n");
            }
            src.push_str(
                "            const uint byte_a = (k < 4u) ? ca.x : (k < 8u) ? ca.y : (k < 12u) ? ca.z : ca.w;\n",
            );
            src.push_str(
                "            const uint code_a = (byte_a >> ((k % 4u) * 2u)) & 3u;\n",
            );
            src.push_str(
                "            if (code_a == 2u) acc_a += xj * sa; else if (code_a == 0u) acc_a -= xj * sa;\n",
            );
            if dual {
                src.push_str(
                    "            const uint byte_b = (k < 4u) ? cb.x : (k < 8u) ? cb.y : (k < 12u) ? cb.z : cb.w;\n",
                );
                src.push_str(
                    "            const uint code_b = (byte_b >> ((k % 4u) * 2u)) & 3u;\n",
                );
                src.push_str(
                    "            if (code_b == 2u) acc_b += xj * sb; else if (code_b == 0u) acc_b -= xj * sb;\n",
                );
            }
            src.push_str("        }\n    }\n");
        } else {
            src.push_str("    for (uint j = lane; j < COLS; j += 32u) {\n");
            if norm.is_some() {
                src.push_str(
                    "        const float xj = x[j] * inv_rms * norm_w[j];\n",
                );
            } else {
                src.push_str("        const float xj = x[j];\n");
            }
            src.push_str(
                "        const uint code_a = (packed_a[row * row_bytes + j / 4u] >> ((j % 4u) * 2u)) & 3u;\n",
            );
            src.push_str(
                "        const float sa = scales_a[row * gpr + j / GROUP];\n",
            );
            src.push_str(
                "        if (code_a == 2u) acc_a += xj * sa; else if (code_a == 0u) acc_a -= xj * sa;\n",
            );
            if dual {
                src.push_str(
                    "        const uint code_b = (packed_b[row * row_bytes + j / 4u] >> ((j % 4u) * 2u)) & 3u;\n",
                );
                src.push_str(
                    "        const float sb = scales_b[row * gpr + j / GROUP];\n",
                );
                src.push_str(
                    "        if (code_b == 2u) acc_b += xj * sb; else if (code_b == 0u) acc_b -= xj * sb;\n",
                );
            }
            src.push_str("    }\n");
        }
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v2 Metal kernel: threadgroup tiling.
    ///
    /// The v1 bench diagnosis (KEEL.md): at rows=1024, cols=5120 the
    /// weights are 2.6 MB but every row re-read the full 20 KB input
    /// from device memory, ~20 MB of re-reads per dispatch, and that
    /// is what the ~1 ms was paying for. v2 fixes the traffic, not
    /// the lanes: one threadgroup (8 simdgroups, 256 threads) loads
    /// the (optionally normalized) input into threadgroup memory
    /// ONCE, then each simdgroup computes one row against the shared
    /// copy. Input device traffic per dispatch drops from
    /// rows x cols x 4 B to cols x 4 B.
    ///
    /// Limits, stated in the generated source: cols x 4 B must fit
    /// the 32 KB threadgroup memory budget alongside the reduction
    /// scratch, so cols <= 7936 in this form (Bonsai hidden 5120
    /// fits with room). Dispatch: threadgroups = ceil(rows / 8),
    /// 256 threads per threadgroup.
    pub fn msl_v2(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        let dual = self.is_dual();
        let norm = self.eps();
        let vec4 = cols % 16 == 0 && group % 16 == 0;
        let fn_name = format!("keel_{}_v2", self.name);
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v2 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} vec4={} rows_per_tg=8\n// Requires cols*4 + 64 <= 32768 threadgroup bytes (cols <= 7936).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some(),
            vec4
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float red[8];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 256u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 8u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 256u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str("    for (uint j = tid; j < COLS; j += 256u) xs[j] = x[j];\n");
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row = tg * 8u + sg;\n");
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        if vec4 {
            src.push_str(
                "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
            );
            src.push_str(
                "    device const uchar4* pa4 = (device const uchar4*)packed_a;\n",
            );
            if dual {
                src.push_str(
                    "    device const uchar4* pb4 = (device const uchar4*)packed_b;\n",
                );
            }
            src.push_str("    for (uint b4 = lane; b4 < n4; b4 += 32u) {\n");
            src.push_str("        const uchar4 ca = pa4[row4 + b4];\n");
            if dual {
                src.push_str("        const uchar4 cb = pb4[row4 + b4];\n");
            }
            src.push_str("        const uint j0 = b4 * 16u;\n");
            src.push_str("        const float sa = scales_a[row * gpr + j0 / GROUP];\n");
            if dual {
                src.push_str("        const float sb = scales_b[row * gpr + j0 / GROUP];\n");
            }
            src.push_str("        #pragma unroll\n");
            src.push_str("        for (uint k = 0; k < 16u; k++) {\n");
            src.push_str("            const float xj = xs[j0 + k];\n");
            src.push_str(
                "            const uint byte_a = (k < 4u) ? ca.x : (k < 8u) ? ca.y : (k < 12u) ? ca.z : ca.w;\n",
            );
            src.push_str(
                "            const uint code_a = (byte_a >> ((k % 4u) * 2u)) & 3u;\n",
            );
            src.push_str(
                "            if (code_a == 2u) acc_a += xj * sa; else if (code_a == 0u) acc_a -= xj * sa;\n",
            );
            if dual {
                src.push_str(
                    "            const uint byte_b = (k < 4u) ? cb.x : (k < 8u) ? cb.y : (k < 12u) ? cb.z : cb.w;\n",
                );
                src.push_str(
                    "            const uint code_b = (byte_b >> ((k % 4u) * 2u)) & 3u;\n",
                );
                src.push_str(
                    "            if (code_b == 2u) acc_b += xj * sb; else if (code_b == 0u) acc_b -= xj * sb;\n",
                );
            }
            src.push_str("        }\n    }\n");
        } else {
            src.push_str("    for (uint j = lane; j < COLS; j += 32u) {\n");
            src.push_str("        const float xj = xs[j];\n");
            src.push_str(
                "        const uint code_a = (packed_a[row * row_bytes + j / 4u] >> ((j % 4u) * 2u)) & 3u;\n",
            );
            src.push_str(
                "        const float sa = scales_a[row * gpr + j / GROUP];\n",
            );
            src.push_str(
                "        if (code_a == 2u) acc_a += xj * sa; else if (code_a == 0u) acc_a -= xj * sa;\n",
            );
            if dual {
                src.push_str(
                    "        const uint code_b = (packed_b[row * row_bytes + j / 4u] >> ((j % 4u) * 2u)) & 3u;\n",
                );
                src.push_str(
                    "        const float sb = scales_b[row * gpr + j / GROUP];\n",
                );
                src.push_str(
                    "        if (code_b == 2u) acc_b += xj * sb; else if (code_b == 0u) acc_b -= xj * sb;\n",
                );
            }
            src.push_str("    }\n");
        }
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v3 Metal kernel: v2 tiling, branchless inner loop.
    ///
    /// Changes from v2, each aimed at the bound the v2 bench exposed
    /// (per-weight unpack + branch work, now that input traffic is
    /// fixed):
    /// - Branchless sign: a ternary code IS its sign plus one
    ///   (0 -> -1, 1 -> 0, 2 -> +1), so `float(int(code)) - 1.0`
    ///   replaces both branches with arithmetic. Code 3 never
    ///   occurs in Keel packing.
    /// - The shared input is read as float4: a 16-weight chunk is
    ///   4 float4 loads, not 16 scalar threadgroup reads.
    /// - Two uchar4 chunks in flight per lane step (b4 and b4+32)
    ///   for instruction-level parallelism.
    /// - 16 rows per threadgroup (512 threads), halving the shared
    ///   input staging cost per row vs v2's 8.
    /// Falls back to the v2 form (scalar, branched) when the vec4
    /// conditions do not hold, so v3 is never less exact than v2.
    pub fn msl_v3(&self, rows: usize, cols: usize) -> String {
        self.msl_v3_rpt(rows, cols, 16)
    }

    /// v3 with a chosen rows-per-threadgroup (occupancy sweep:
    /// threadgroup memory is dominated by the shared input, so rpt
    /// trades staging cost per row against resident threadgroups).
    pub fn msl_v3_rpt(&self, rows: usize, cols: usize, rpt: usize) -> String {
        let group = self.group();
        let vec4_ok = cols % 16 == 0 && group % 16 == 0;
        if !vec4_ok {
            return self.msl_v2(rows, cols);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let rpt32 = rpt * 32;
        let _ = rpt32;
        let fn_name = format!("keel_{}_v3", self.name);
        // MSL for one 16-weight chunk starting at byte-chunk index
        // `b4e` (an expression, so the unrolled pair can reuse it).
        let chunk = |b4e: &str| -> String {
            let mut c = String::new();
            // NOTE (v3 first-run bug, KEEL.md): the inner index must
            // NOT be named b4 — `const uint b4 = b4;` initializes the
            // new variable from itself in MSL/C++, producing garbage
            // indices and inf outputs. It is cb4 here on purpose.
            c.push_str(&format!("        {{ const uint cb4 = {b4e};\n"));
            c.push_str("        const uchar4 ca = pa4[row4 + cb4];\n");
            if dual {
                c.push_str("        const uchar4 cb = pb4[row4 + cb4];\n");
            }
            c.push_str("        const uint j0 = cb4 * 16u;\n");
            c.push_str("        const float sa = scales_a[row * gpr + j0 / GROUP];\n");
            if dual {
                c.push_str("        const float sb = scales_b[row * gpr + j0 / GROUP];\n");
            }
            c.push_str("        #pragma unroll\n");
            c.push_str("        for (uint q = 0; q < 4u; q++) {\n");
            c.push_str("            const float4 xv = xs4[j0 / 4u + q];\n");
            c.push_str(
                "            const uint ba = (q == 0u) ? ca.x : (q == 1u) ? ca.y : (q == 2u) ? ca.z : ca.w;\n",
            );
            if dual {
                c.push_str(
                    "            const uint bb = (q == 0u) ? cb.x : (q == 1u) ? cb.y : (q == 2u) ? cb.z : cb.w;\n",
                );
            }
            c.push_str("            #pragma unroll\n");
            c.push_str("            for (uint r = 0; r < 4u; r++) {\n");
            c.push_str(
                "                const float xj = (r == 0u) ? xv.x : (r == 1u) ? xv.y : (r == 2u) ? xv.z : xv.w;\n",
            );
            c.push_str(
                "                const float sgn_a = float(int((ba >> (r * 2u)) & 3u)) - 1.0f;\n",
            );
            c.push_str("                acc_a += sgn_a * xj * sa;\n");
            if dual {
                c.push_str(
                    "                    const float sgn_b = float(int((bb >> (r * 2u)) & 3u)) - 1.0f;\n",
                );
                c.push_str("                    acc_b += sgn_b * xj * sb;\n");
            }
            c.push_str("            }\n        }\n        }\n");
            c
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v3 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg={rpt} branchless=true float4_x=true\n// Requires cols*4 + 128 <= 32768 threadgroup bytes (cols <= 7936).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float red[{rpt}];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += {rpt32}u) { float v = x[j]; ss += v * v; }\n",
            );
            // simd_sum must be called by every lane in the simdgroup,
            // unconditionally — v3's first run inlined it under the
            // lane==0 store guard and got a garbage norm (max diff
            // 618 vs the reference). Compute first, guard the store.
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < {rpt}u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += {rpt32}u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str("    for (uint j = tid; j < COLS; j += {rpt32}u) xs[j] = x[j];\n");
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row = tg * {rpt}u + sg;\n");
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str(
            "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
        );
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        src.push_str("    for (uint b4 = lane; b4 < n4; b4 += 64u) {\n");
        src.push_str(&chunk("b4"));
        src.push_str("        if (b4 + 32u < n4) {\n");
        src.push_str(&chunk("b4 + 32u"));
        src.push_str("        }\n    }\n");
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        // Plain push_str fragments above carry literal {rpt} /
        // {rpt32} placeholders; format! fragments captured the
        // locals directly. Resolve any literals left.
        src.replace("{rpt32}", &rpt32.to_string())
            .replace("{rpt}", &rpt.to_string())
    }


    /// Lower to the v10 Metal kernel: the barrier-free dual
    /// matvec. Geometry follows the engine incumbent
    /// matvec_mlx_q2, the in-graph winner of In-LLM test 1 (see
    /// KEEL.md): 64-thread threadgroups, 8 rows each, every lane
    /// holding a 64-float slice of the input in registers, no
    /// threadgroup memory, no barriers. Keel's addition is the
    /// fusion: the register-held slice and its group sum are
    /// loaded once and shared by gate AND up, and silu_mul is
    /// the epilogue - one dispatch where the unfused sequence
    /// needs three. Full MLX form (sc*a + bi*sumy per group);
    /// no norm stage (the graph keeps its RmsNorm op). Weight
    /// offsets and dims arrive in a params struct, the engine
    /// idiom, so one compiled pipeline serves every layer.
    /// Requires the dual program at group 128 without a norm
    /// stage (see dual_silu_program()).
    pub fn msl_v10(&self) -> String {
        assert!(self.is_dual(), "v10 needs the dual matvec program");
        assert!(self.eps().is_none(), "v10 fuses no norm stage");
        assert_eq!(self.group(), 128, "v10 is specialized to group 128");
        let fn_name = format!("keel_{}_v10", self.name);
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v10 - do not hand-edit.\n// Program: {}\n",
            self.describe()
        ));
        src.push_str("struct KeelP10 { ulong gw; ulong gs; ulong gb; ulong uw; ulong us; ulong ub; uint groups; uint out_rows; };\n");
        src.push_str("inline float keel_f16(device const uchar* p, ulong i) { ushort bits = *(device const ushort*)(p + 2 * i); return float(as_type<half>(bits)); }\n");
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* w [[buffer(0)]],\n");
        src.push_str("    device const float* x [[buffer(1)]],\n");
        src.push_str("    device float* y [[buffer(2)]],\n");
        src.push_str("    constant KeelP10& prm [[buffer(3)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]]) {\n",
        );
        src.push_str("    const uint first_row = (tg * 2u + sg) * 4u;\n");
        src.push_str("    const uint ix = lane / 2u;\n");
        src.push_str("    const uint il = (lane % 2u) * 64u;\n");
        src.push_str("    const ulong row_words = ulong(prm.groups) * 8ul;\n");
        src.push_str("    float qg0 = 0.0f, qg1 = 0.0f, qg2 = 0.0f, qg3 = 0.0f;\n");
        src.push_str("    float qu0 = 0.0f, qu1 = 0.0f, qu2 = 0.0f, qu3 = 0.0f;\n");
        src.push_str("    for (uint ib = ix; ib < prm.groups; ib += 16u) {\n");
        src.push_str("        const uint base = ib * 128u + il;\n");
        src.push_str("        float yl[64];\n        float sumy = 0.0f;\n");
        src.push_str("        for (uint e = 0; e < 64u; e++) { yl[e] = x[base + e]; sumy += yl[e]; }\n");
        src.push_str("        device const uint* wpg = (device const uint*)(w + prm.gw) + ulong(ib) * 8ul + il / 16u;\n");
        src.push_str("        device const uint* wpu = (device const uint*)(w + prm.uw) + ulong(ib) * 8ul + il / 16u;\n");
        for r in 0..4 {
            src.push_str(&format!("        if (first_row + {r}u < prm.out_rows) {{\n"));
            src.push_str(&format!("            device const uint* wrg = wpg + ulong(first_row + {r}u) * row_words;\n"));
            src.push_str(&format!("            device const uint* wru = wpu + ulong(first_row + {r}u) * row_words;\n"));
            src.push_str("            float ag = 0.0f; float au = 0.0f;\n");
            for wd in 0..4 {
                for (acc, wr) in [("ag", "wrg"), ("au", "wru")] {
                    let mut terms = String::new();
                    for e in 0..16 {
                        if e > 0 {
                            terms.push_str(" + ");
                        }
                        terms.push_str(&format!(
                            "float((word >> {}u) & 3u) * yl[{}]",
                            e * 2,
                            wd * 16 + e
                        ));
                    }
                    src.push_str(&format!(
                        "            {{ uint word = {wr}[{wd}]; {acc} += {terms}; }}\n"
                    ));
                }
            }
            src.push_str(&format!("            qg{r} += keel_f16(w + prm.gs, ulong(first_row + {r}u) * prm.groups + ib) * ag + keel_f16(w + prm.gb, ulong(first_row + {r}u) * prm.groups + ib) * sumy;\n"));
            src.push_str(&format!("            qu{r} += keel_f16(w + prm.us, ulong(first_row + {r}u) * prm.groups + ib) * au + keel_f16(w + prm.ub, ulong(first_row + {r}u) * prm.groups + ib) * sumy;\n"));
            src.push_str("        }\n");
        }
        src.push_str("    }\n");
        for r in 0..4 {
            src.push_str(&format!("    {{ float tg_ = simd_sum(qg{r}); float tu_ = simd_sum(qu{r}); if (lane == 0u && first_row + {r}u < prm.out_rows) {{ y[first_row + {r}u] = (tg_ / (1.0f + exp(-tg_))) * tu_; }} }}\n"));
        }
        src.push_str("}\n");
        src
    }

    /// Engine variant of the v3 kernel (see msl_v3_rpt): the same
    /// schedule, retargeted at the core runtime arena layout -
    /// MLX f16 scale tensors instead of f32 scale buffers, so scale
    /// reads convert half -> float, and the entry point is renamed
    /// keel_<name>_v3e. Packing, group size, the ternary sign map,
    /// the fused norm and the fused silu_mul are byte-identical to
    /// the standalone harness kernel, which is what makes the
    /// harness rankings carry over. Only valid on the v3 path
    /// (cols % 16 == 0, group % 16 == 0); the engine calls it with
    /// the Bonsai dims only.
    pub fn msl_v3_engine(&self, rows: usize, cols: usize, rpt: usize) -> String {
        let mut s = self.msl_v3_rpt(rows, cols, rpt);
        s = s.replace(
            "device const float* scales_a",
            "device const half* scales_a",
        );
        s = s.replace(
            "device const float* scales_b",
            "device const half* scales_b",
        );
        s = s.replace(
            "const float sa = scales_a[",
            "const float sa = float(scales_a[",
        );
        s = s.replace(
            "const float sb = scales_b[",
            "const float sb = float(scales_b[",
        );
        s = s.replace("j0 / GROUP];", "j0 / GROUP]);");
        s = s.replace("_v3(", "_v3e(");
        s
    }

    /// Lower to the v4 Metal kernel: v3 at 32 simdgroups per
    /// threadgroup, with each simdgroup computing TWO rows.
    ///
    /// Why: the v3 occupancy sweep (rpt 8 / 16 / 32 -> 31.6 / 43.6 /
    /// 48.4 GB/s) showed rows-per-shared-input is the lever, and
    /// 1024 threads is Apple's threadgroup cap, so the only way to
    /// get more rows per staging is more rows per simdgroup. Bonus:
    /// each shared-input element is loaded once and used for both
    /// rows (weights differ, input does not), doubling the work per
    /// threadgroup-memory read. Falls back to v3 when the vec4
    /// conditions do not hold.
    pub fn msl_v4(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        if cols % 16 != 0 || group % 16 != 0 {
            return self.msl_v3(rows, cols);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let fn_name = format!("keel_{}_v4", self.name);
        // One 16-weight chunk for one row `re` (row expression),
        // accumulator suffix `sfx`. The shared-input float4 is loaded
        // by the caller into xv0..xv3 names per row pair — here each
        // row reloads it; threadgroup loads are cheap and the
        // compiler CSEs the pair (verified pattern from v3).
        let chunk = |re: &str, sfx: &str| -> String {
            let mut c = String::new();
            c.push_str(&format!(
                "        {{ const uint r4 = ({re}) * (row_bytes / 4u);\n"
            ));
            c.push_str(&format!(
                "        const uchar4 ca{sfx} = pa4[r4 + cb4];\n"
            ));
            if dual {
                c.push_str(&format!(
                    "        const uchar4 cb{sfx} = pb4[r4 + cb4];\n"
                ));
            }
            c.push_str(&format!(
                "        const float sa{sfx} = scales_a[({re}) * gpr + j0 / GROUP];\n"
            ));
            if dual {
                c.push_str(&format!(
                    "        const float sb{sfx} = scales_b[({re}) * gpr + j0 / GROUP];\n"
                ));
            }
            c.push_str("        #pragma unroll\n");
            c.push_str("        for (uint q = 0; q < 4u; q++) {\n");
            c.push_str("            const float4 xv = xs4[j0 / 4u + q];\n");
            c.push_str(&format!(
                "            const uint ba{sfx} = (q == 0u) ? ca{sfx}.x : (q == 1u) ? ca{sfx}.y : (q == 2u) ? ca{sfx}.z : ca{sfx}.w;\n"
            ));
            if dual {
                c.push_str(&format!(
                    "            const uint bb{sfx} = (q == 0u) ? cb{sfx}.x : (q == 1u) ? cb{sfx}.y : (q == 2u) ? cb{sfx}.z : cb{sfx}.w;\n"
                ));
            }
            c.push_str("            #pragma unroll\n");
            c.push_str("            for (uint r = 0; r < 4u; r++) {\n");
            c.push_str(
                "                const float xj = (r == 0u) ? xv.x : (r == 1u) ? xv.y : (r == 2u) ? xv.z : xv.w;\n",
            );
            c.push_str(&format!(
                "                const float sgn_a = float(int((ba{sfx} >> (r * 2u)) & 3u)) - 1.0f;\n"
            ));
            c.push_str(&format!("                acc_a{sfx} += sgn_a * xj * sa{sfx};\n"));
            if dual {
                c.push_str(&format!(
                    "                const float sgn_b = float(int((bb{sfx} >> (r * 2u)) & 3u)) - 1.0f;\n"
                ));
                c.push_str(&format!(
                    "                acc_b{sfx} += sgn_b * xj * sb{sfx};\n"
                ));
            }
            c.push_str("            }\n        }\n        }\n");
            c
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v4 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg=64 rows_per_sg=2 branchless=true\n// Requires cols*4 + 128 <= 32768 threadgroup bytes (cols <= 7936).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float red[32];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 32u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j];\n",
            );
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row0 = tg * 64u + sg * 2u;\n");
        src.push_str("    const uint row1 = row0 + 1u;\n");
        src.push_str("    float acc_a0 = 0.0f; float acc_a1 = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b0 = 0.0f; float acc_b1 = 0.0f;\n");
        }
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        src.push_str("    const uint n4 = row_bytes / 4u;\n");
        src.push_str("    for (uint b4 = lane; b4 < n4; b4 += 32u) {\n");
        src.push_str("        const uint cb4 = b4;\n");
        src.push_str("        const uint j0 = cb4 * 16u;\n");
        src.push_str(&chunk("row0", "0"));
        src.push_str(&chunk("row1", "1"));
        src.push_str("    }\n");
        src.push_str("    const float ta0 = simd_sum(acc_a0);\n");
        src.push_str("    const float ta1 = simd_sum(acc_a1);\n");
        if dual {
            src.push_str("    const float tb0 = simd_sum(acc_b0);\n");
            src.push_str("    const float tb1 = simd_sum(acc_b1);\n");
            src.push_str(
                "    if (lane == 0u) { if (row0 < ROWS) y[row0] = (ta0 / (1.0f + exp(-ta0))) * tb0; if (row1 < ROWS) y[row1] = (ta1 / (1.0f + exp(-ta1))) * tb1; } // fused silu_mul\n",
            );
        } else {
            src.push_str(
                "    if (lane == 0u) { if (row0 < ROWS) y[row0] = ta0; if (row1 < ROWS) y[row1] = ta1; }\n",
            );
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v5 Metal kernel: vectorized unpack + dot().
    ///
    /// The loop-1 plateau diagnosis: the bound is the per-element
    /// unpack rate, and v3/v4 unpack scalar-ly — shift, mask, and a
    /// ternary component-select per weight, which the compiler
    /// cannot widen. v5 reformulates the same math in vector ops
    /// the hardware actually has: per packed byte, one uint4 shift /
    /// mask extracts all 4 codes at once, one float4 conversion
    /// makes the sign vector, and one `dot()` folds 4 weights into
    /// the accumulator. Per 16-weight chunk: 4 vector unpacks and
    /// 4 dots per matrix, instead of 16 scalar select chains.
    /// Shape is v3's rpt32 (1024 threads, one row per simdgroup).
    /// Falls back to v3 when the vec4 conditions do not hold.
    pub fn msl_v5(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        if cols % 16 != 0 || group % 16 != 0 {
            return self.msl_v3(rows, cols);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let fn_name = format!("keel_{}_v5", self.name);
        // MSL for one matrix's contribution over one byte of a chunk.
        // `m` is a or b (buffer suffix), `q` the byte index expr.
        let byte_dot = |m: &str, q: &str| -> String {
            let mut c = String::new();
            c.push_str(&format!(
                "            {{ const uint4 cd = (uint4(c{m}.{}) >> uint4(0u, 2u, 4u, 6u)) & 3u;\n",
                match q { "0" => "x", "1" => "y", "2" => "z", _ => "w" }
            ));
            c.push_str(&format!(
                "            acc_{m} += dot(xs4[j0 / 4u + {q}u], (float4(cd) - 1.0f) * s{m}); }}\n"
            ));
            c
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v5 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg=32 vec_unpack_dot=true\n// Requires cols*4 + 128 <= 32768 threadgroup bytes (cols <= 7936).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float red[32];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 32u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j];\n",
            );
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row = tg * 32u + sg;\n");
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str(
            "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
        );
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        src.push_str("    for (uint b4 = lane; b4 < n4; b4 += 32u) {\n");
        src.push_str("        const uchar4 ca = pa4[row4 + b4];\n");
        if dual {
            src.push_str("        const uchar4 cb = pb4[row4 + b4];\n");
        }
        src.push_str("        const uint j0 = b4 * 16u;\n");
        src.push_str("        const float sa = scales_a[row * gpr + j0 / GROUP];\n");
        if dual {
            src.push_str("        const float sb = scales_b[row * gpr + j0 / GROUP];\n");
        }
        for q in 0..4 {
            src.push_str(&byte_dot("a", &q.to_string()));
            if dual {
                src.push_str(&byte_dot("b", &q.to_string()));
            }
        }
        src.push_str("    }\n");
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v6 Metal kernel: v3's branchless chunk loop and
    /// rpt32 shape, but the shared input is staged in TWO HALVES.
    ///
    /// Why: threadgroup memory is the occupancy budget. Full input
    /// staging costs 20 KB per threadgroup at Bonsai dims; staging
    /// half at a time costs 10 KB, so more threadgroups can be
    /// resident per GPU core and hide DRAM latency better. The
    /// accumulators live in registers across both halves, so the
    /// math is identical; only the staging schedule changes.
    /// Falls back to v3 rpt32 when cols is not an even vec4 shape.
    pub fn msl_v6(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        if cols % 32 != 0 || group % 16 != 0 {
            return self.msl_v3_rpt(rows, cols, 32);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let half = cols / 2;
        let fn_name = format!("keel_{}_v6", self.name);
        // One 16-weight chunk, local to a staged half. `b4l` is the
        // chunk index within the half; `hb` is the half's global
        // chunk base. Mirrors the v3 chunk (cb4 naming included).
        let chunk = |m: &str| -> String {
            let mut c = String::new();
            c.push_str(&format!(
                "        {{ const uint gb4 = hb + b4l; const uint j0 = gb4 * 16u;\n"
            ));
            c.push_str(&format!(
                "        const uchar4 c{m} = p{m}4[row4 + gb4];\n"
            ));
            c.push_str(&format!(
                "        const float s{m} = scales_{m}[row * gpr + j0 / GROUP];\n"
            ));
            c.push_str("        #pragma unroll\n");
            c.push_str("        for (uint q = 0; q < 4u; q++) {\n");
            c.push_str("            const float4 xv = xs4[b4l * 4u + q];\n");
            c.push_str(&format!(
                "            const uint b{m} = (q == 0u) ? c{m}.x : (q == 1u) ? c{m}.y : (q == 2u) ? c{m}.z : c{m}.w;\n"
            ));
            c.push_str("            #pragma unroll\n");
            c.push_str("            for (uint r = 0; r < 4u; r++) {\n");
            c.push_str(
                "                const float xj = (r == 0u) ? xv.x : (r == 1u) ? xv.y : (r == 2u) ? xv.z : xv.w;\n",
            );
            c.push_str(&format!(
                "                const float sgn = float(int((b{m} >> (r * 2u)) & 3u)) - 1.0f;\n"
            ));
            c.push_str(&format!("                acc_{m} += sgn * xj * s{m};\n"));
            c.push_str("            }\n        }\n        }\n");
            c
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v6 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg=32 split_cols=2 branchless=true\n// Threadgroup staging: {} floats ({} KB) per half.\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some(),
            half,
            half * 4 / 1024
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u; const uint HALF = {half}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{half}];\n    threadgroup float red[32];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 32u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        }
        src.push_str("    const uint row = tg * 32u + sg;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str(
            "    const uint row4 = row * (row_bytes / 4u); const uint n4h = (HALF / 4u) / 4u;\n",
        );
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        src.push_str("    for (uint h = 0u; h < 2u; h++) {\n");
        src.push_str("        const uint base = h * HALF;\n");
        if norm.is_some() {
            src.push_str(
                "        for (uint j = tid; j < HALF; j += 1024u) xs[j] = x[base + j] * inv_sh * norm_w[base + j];\n",
            );
        } else {
            src.push_str(
                "        for (uint j = tid; j < HALF; j += 1024u) xs[j] = x[base + j];\n",
            );
        }
        src.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("        if (row < ROWS) {\n");
        src.push_str("        const uint hb = h * n4h;\n");
        src.push_str("        for (uint b4l = lane; b4l < n4h; b4l += 32u) {\n");
        src.push_str(&chunk("a"));
        if dual {
            src.push_str(&chunk("b"));
        }
        src.push_str("        }\n        }\n");
        src.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    }\n");
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v7 Metal kernel: v3's winning shape and chunk
    /// math (rpt32, branchless scalar unpack) plus explicit
    /// software pipelining — the next chunk's packed weights are
    /// loaded into registers BEFORE the current chunk computes,
    /// so DRAM latency overlaps arithmetic instead of serializing
    /// with it. v5 (vector dot) and v6 (split staging) both lost
    /// to plain v3r32; v7 changes only the load schedule, nothing
    /// about the math or the shape, to isolate that variable.
    /// Falls back to v3 rpt32 when the vec4 conditions fail.
    pub fn msl_v7(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        if cols % 16 != 0 || group % 16 != 0 {
            return self.msl_v3_rpt(rows, cols, 32);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let fn_name = format!("keel_{}_v7", self.name);
        // Compute one chunk whose packed values are already in
        // registers named ca / cb, at chunk index expression `b4e`.
        let compute = |b4e: &str| -> String {
            let mut c = String::new();
            c.push_str(&format!("        {{ const uint j0 = ({b4e}) * 16u;\n"));
            c.push_str("        const float sa = scales_a[row * gpr + j0 / GROUP];\n");
            if dual {
                c.push_str("        const float sb = scales_b[row * gpr + j0 / GROUP];\n");
            }
            c.push_str("        #pragma unroll\n");
            c.push_str("        for (uint q = 0; q < 4u; q++) {\n");
            c.push_str("            const float4 xv = xs4[j0 / 4u + q];\n");
            c.push_str(
                "            const uint ba = (q == 0u) ? ca.x : (q == 1u) ? ca.y : (q == 2u) ? ca.z : ca.w;\n",
            );
            if dual {
                c.push_str(
                    "            const uint bb = (q == 0u) ? cb.x : (q == 1u) ? cb.y : (q == 2u) ? cb.z : cb.w;\n",
                );
            }
            c.push_str("            #pragma unroll\n");
            c.push_str("            for (uint r = 0; r < 4u; r++) {\n");
            c.push_str(
                "                const float xj = (r == 0u) ? xv.x : (r == 1u) ? xv.y : (r == 2u) ? xv.z : xv.w;\n",
            );
            c.push_str(
                "                const float sgn_a = float(int((ba >> (r * 2u)) & 3u)) - 1.0f;\n",
            );
            c.push_str("                acc_a += sgn_a * xj * sa;\n");
            if dual {
                c.push_str(
                    "                const float sgn_b = float(int((bb >> (r * 2u)) & 3u)) - 1.0f;\n",
                );
                c.push_str("                acc_b += sgn_b * xj * sb;\n");
            }
            c.push_str("            }\n        }\n        }\n");
            c
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v7 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg=32 branchless=true prefetch=1\n// Requires cols*4 + 128 <= 32768 threadgroup bytes (cols <= 7936).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float red[32];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 32u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j];\n",
            );
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row = tg * 32u + sg;\n");
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str(
            "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
        );
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        // Pipelined loop: preload chunk 0, then each iteration
        // issues the next load before computing the current chunk.
        src.push_str("    uint b4 = lane;\n");
        src.push_str("    uchar4 ca = pa4[row4 + min(b4, n4 - 1u)];\n");
        if dual {
            src.push_str("    uchar4 cb = pb4[row4 + min(b4, n4 - 1u)];\n");
        }
        src.push_str("    for (; b4 < n4; b4 += 32u) {\n");
        src.push_str("        const bool has_next = b4 + 32u < n4;\n");
        src.push_str(
            "        const uchar4 ca_n = has_next ? pa4[row4 + b4 + 32u] : ca;\n",
        );
        if dual {
            src.push_str(
                "        const uchar4 cb_n = has_next ? pb4[row4 + b4 + 32u] : cb;\n",
            );
        }
        src.push_str(&compute("b4"));
        src.push_str("        ca = ca_n;\n");
        if dual {
            src.push_str("        cb = cb_n;\n");
        }
        src.push_str("    }\n");
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v8 Metal kernel: table-lookup unpack.
    ///
    /// Loop 2's pattern so far: v5 (vector dot), v6 (split
    /// staging), v7 (explicit prefetch) all LOST to plain v3r32 —
    /// the compiler's own scheduling of the simple loop beats
    /// hand restructuring. The one classic trick not yet tried:
    /// replace the per-element shift/mask/convert unpack chain
    /// with a threadgroup-resident lookup table. 256 entries, one
    /// float4 of signs per packed byte, built cooperatively once
    /// per threadgroup. Per byte the inner loop becomes one table
    /// load and one dot — the ALU unpack chain disappears.
    /// Shape is v3's rpt32. Falls back to v3 when the vec4
    /// conditions do not hold.
    pub fn msl_v8(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        if cols % 16 != 0 || group % 16 != 0 {
            return self.msl_v3_rpt(rows, cols, 32);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let fn_name = format!("keel_{}_v8", self.name);
        let byte_dot = |m: &str, comp: &str, q: usize| -> String {
            format!(
                "            acc_{m} += dot(xs4[j0 / 4u + {q}u], lut[c{m}.{comp}] * s{m});\n"
            )
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v8 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg=32 lut_unpack=true\n// Requires cols*4 + 4096 + 128 <= 32768 threadgroup bytes (cols <= 6912).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float4 lut[256];\n    threadgroup float red[32];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        // Build the LUT: entry i holds the 4 signs packed in byte i.
        src.push_str("    if (tid < 256u) {\n");
        src.push_str(
            "        const uint i = tid;\n        lut[i] = float4(float(int(i & 3u)), float(int((i >> 2u) & 3u)), float(int((i >> 4u) & 3u)), float(int((i >> 6u) & 3u))) - 1.0f;\n    }\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 32u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 1024u) xs[j] = x[j];\n",
            );
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row = tg * 32u + sg;\n");
        src.push_str("    if (row >= ROWS) return;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str(
            "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
        );
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        src.push_str("    for (uint b4 = lane; b4 < n4; b4 += 32u) {\n");
        src.push_str("        const uchar4 ca = pa4[row4 + b4];\n");
        if dual {
            src.push_str("        const uchar4 cb = pb4[row4 + b4];\n");
        }
        src.push_str("        const uint j0 = b4 * 16u;\n");
        src.push_str("        const float sa = scales_a[row * gpr + j0 / GROUP];\n");
        if dual {
            src.push_str("        const float sb = scales_b[row * gpr + j0 / GROUP];\n");
        }
        for (q, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            src.push_str(&byte_dot("a", comp, q));
            if dual {
                src.push_str(&byte_dot("b", comp, q));
            }
        }
        src.push_str("    }\n");
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
            src.push_str(
                "    if (lane == 0u) y[row] = (tot_a / (1.0f + exp(-tot_a))) * tot_b; // fused silu_mul\n",
            );
        } else {
            src.push_str("    if (lane == 0u) y[row] = tot_a;\n");
        }
        src.push_str("}\n");
        src
    }

    /// Lower to the v9 Metal kernel: two simdgroups cooperate on
    /// ONE row, splitting the columns in half.
    ///
    /// The last structurally distinct shape loop 2 had not tried:
    /// v4 put 2 rows in one simdgroup; v9 puts 2 simdgroups in
    /// one row. Each lane's sequential chain halves (10 chunks to
    /// 5), and the pair's partial sums combine through
    /// threadgroup memory before the fused silu. v5 through v8
    /// all lost to plain v3r32 by changing the inner loop or the
    /// staging; v9 keeps v3's exact chunk math and changes only
    /// the parallel decomposition. Falls back to v3 rpt32 when
    /// the chunk count is not evenly splittable.
    pub fn msl_v9(&self, rows: usize, cols: usize) -> String {
        let group = self.group();
        let n4 = cols / 16;
        if cols % 32 != 0 || group % 16 != 0 || n4 % 2 != 0 {
            return self.msl_v3_rpt(rows, cols, 32);
        }
        let dual = self.is_dual();
        let norm = self.eps();
        let fn_name = format!("keel_{}_v9", self.name);
        let chunk = |m: &str| -> String {
            let mut c = String::new();
            c.push_str(&format!(
                "        {{ const uchar4 c{m} = p{m}4[row4 + b4]; const uint j0 = b4 * 16u;\n"
            ));
            c.push_str(&format!(
                "        const float s{m} = scales_{m}[row * gpr + j0 / GROUP];\n"
            ));
            c.push_str("        #pragma unroll\n");
            c.push_str("        for (uint q = 0; q < 4u; q++) {\n");
            c.push_str("            const float4 xv = xs4[j0 / 4u + q];\n");
            c.push_str(&format!(
                "            const uint b{m} = (q == 0u) ? c{m}.x : (q == 1u) ? c{m}.y : (q == 2u) ? c{m}.z : c{m}.w;\n"
            ));
            c.push_str("            #pragma unroll\n");
            c.push_str("            for (uint r = 0; r < 4u; r++) {\n");
            c.push_str(
                "                const float xj = (r == 0u) ? xv.x : (r == 1u) ? xv.y : (r == 2u) ? xv.z : xv.w;\n",
            );
            c.push_str(&format!(
                "                const float sgn = float(int((b{m} >> (r * 2u)) & 3u)) - 1.0f;\n"
            ));
            c.push_str(&format!("                acc_{m} += sgn * xj * s{m};\n"));
            c.push_str("            }\n        }\n        }\n");
            c
        };
        let mut src = String::new();
        src.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        src.push_str(&format!(
            "// Generated by Keel v9 — do not hand-edit.\n// Program: {}\n// Specialized: rows={} cols={} group={} dual={} fused_norm={} rows_per_tg=8 sg_per_row=2 branchless=true\n// Requires cols*4 + 256 <= 32768 threadgroup bytes (cols <= 7936).\n",
            self.describe(),
            rows,
            cols,
            group,
            dual,
            norm.is_some()
        ));
        src.push_str(&format!("kernel void {fn_name}(\n"));
        src.push_str("    device const uchar* packed_a [[buffer(0)]],\n");
        src.push_str("    device const float* scales_a [[buffer(1)]],\n");
        if dual {
            src.push_str("    device const uchar* packed_b [[buffer(2)]],\n");
            src.push_str("    device const float* scales_b [[buffer(3)]],\n");
        }
        src.push_str("    device const float* x [[buffer(4)]],\n");
        if norm.is_some() {
            src.push_str("    device const float* norm_w [[buffer(5)]],\n");
        }
        src.push_str("    device float* y [[buffer(6)]],\n");
        src.push_str(
            "    uint tg [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]]) {\n",
        );
        src.push_str(&format!(
            "    const uint ROWS = {rows}u; const uint COLS = {cols}u; const uint GROUP = {group}u;\n"
        ));
        src.push_str(&format!(
            "    threadgroup float xs[{cols}];\n    threadgroup float red[16];\n    threadgroup float part_a[16];\n    threadgroup float part_b[16];\n    threadgroup float inv_sh;\n"
        ));
        src.push_str(
            "    const uint row_bytes = (COLS + 3u) / 4u; const uint gpr = (COLS + GROUP - 1u) / GROUP;\n",
        );
        if let Some(eps) = norm {
            src.push_str("    float ss = 0.0f;\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 512u) { float v = x[j]; ss += v * v; }\n",
            );
            src.push_str("    const float sg_sum = simd_sum(ss);\n");
            src.push_str("    if (lane == 0u) red[sg] = sg_sum;\n");
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(&format!(
                "    if (tid == 0u) {{ float t = 0.0f; for (uint i = 0; i < 16u; i++) t += red[i]; inv_sh = rsqrt(t / float(COLS) + {eps:.8e}f); }}\n"
            ));
            src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 512u) xs[j] = x[j] * inv_sh * norm_w[j];\n",
            );
        } else {
            src.push_str(
                "    for (uint j = tid; j < COLS; j += 512u) xs[j] = x[j];\n",
            );
        }
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    const uint row = tg * 8u + sg / 2u;\n");
        src.push_str("    float acc_a = 0.0f;\n");
        if dual {
            src.push_str("    float acc_b = 0.0f;\n");
        }
        src.push_str(
            "    const uint row4 = row * (row_bytes / 4u); const uint n4 = row_bytes / 4u;\n",
        );
        src.push_str("    device const uchar4* pa4 = (device const uchar4*)packed_a;\n");
        if dual {
            src.push_str("    device const uchar4* pb4 = (device const uchar4*)packed_b;\n");
        }
        src.push_str(
            "    threadgroup const float4* xs4 = (threadgroup const float4*)xs;\n",
        );
        src.push_str(
            "    const uint hn4 = n4 / 2u; const uint base = (sg % 2u) * hn4;\n",
        );
        src.push_str("    if (row < ROWS) {\n");
        src.push_str(
            "    for (uint b4 = base + lane; b4 < base + hn4; b4 += 32u) {\n",
        );
        src.push_str(&chunk("a"));
        if dual {
            src.push_str(&chunk("b"));
        }
        src.push_str("    }\n    }\n");
        src.push_str("    const float tot_a = simd_sum(acc_a);\n");
        if dual {
            src.push_str("    const float tot_b = simd_sum(acc_b);\n");
        }
        src.push_str("    if (lane == 0u) { part_a[sg] = tot_a; ");
        if dual {
            src.push_str("part_b[sg] = tot_b; ");
        }
        src.push_str("}\n");
        src.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        src.push_str("    if (sg % 2u == 0u && lane == 0u && row < ROWS) {\n");
        src.push_str("        const float ta = part_a[sg] + part_a[sg + 1u];\n");
        if dual {
            src.push_str("        const float tb = part_b[sg] + part_b[sg + 1u];\n");
            src.push_str(
                "        y[row] = (ta / (1.0f + exp(-ta))) * tb; // fused silu_mul\n",
            );
        } else {
            src.push_str("        y[row] = ta;\n");
        }
        src.push_str("    }\n");
        src.push_str("}\n");
        src
    }
}

/// The v0 flagship program: the Bonsai MLP middle as one kernel.
/// Decode an IEEE 754 half-precision bit pattern. Local to
/// keel.rs so the DSL has no dependency on a specific model's
/// staging module.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal half: normalize into a normal f32.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// The Gemma-format Keel program: a single GGUF Q4_0 matvec.
/// Building block for Gemma-shaped programs (norm + q4 chains
/// come as the graph wiring is proven out).
pub fn q4_matvec_program() -> KernelProgram {
    KernelBuilder::new("q4_matvec")
        .stage(Stage::Q4MatVec)
        .build()
        .expect("q4 program is valid")
}

/// Dispatch geometry for the kernel emitted by
/// `KernelProgram::msl_q4`: (threadgroups, threads per
/// threadgroup). rows % 8 == 0 selects the v1 tiling
/// (rows/8 threadgroups of 64); anything else falls back to
/// the v0 mapping (rows threadgroups of 32).
pub fn q4_grid(rows: usize) -> (usize, usize) {
    if rows % 16 == 0 {
        (rows / 16, 128)
    } else if rows % 8 == 0 {
        (rows / 8, 64)
    } else {
        (rows, 32)
    }
}

/// Shared transpose + FP32->FP16 kernel feeding DIRECT_B FP16-MMA prefill GEMMs:
/// converts `x[k_len][cols]` (`float`) -> `x_ht[cols][k_pad]` (`half`, `k_pad = ceil64(k_len)`),
/// zero-padding `p >= k_len` once so every GEMM reads `x_ht` via non-transposed `simdgroup_load`
/// with zero bounds checks, zero `sb` SRAM, and L2/SLC sharing across Q/K/V and Gate/Up!
/// Dispatch: `grid = (cols.div_ceil(32), k_pad / 32, 1)`, `threads = (32, 8, 1)`.
pub const MSL_F32_TO_F16_T: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void keel_f32_to_f16_t(
    device const float* x [[buffer(0)]],
    device half* x_ht [[buffer(1)]],
    constant uint3& dims [[buffer(2)]], // k_len, cols, k_pad
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint p_base = tg.y * 32u;
    const uint c_base = tg.x * 32u;
    const uint k_len = dims.x;
    const uint cols = dims.y;
    const uint k_pad = dims.z;
    threadgroup half tile[32][33];
    #pragma unroll
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint py = tid.y + dy;
        uint p = p_base + py;
        uint c = c_base + tid.x;
        tile[py][tid.x] = (p < k_len && c < cols) ? half(x[ulong(p) * cols + c]) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint cy = tid.y + dy;
        uint co = c_base + cy;
        uint po = p_base + tid.x;
        if (co < cols && po < k_pad) {
            x_ht[ulong(co) * k_pad + po] = tile[tid.x][cy];
        }
    }
}
"#;


/// Q4-D stage 8: error-compensated variant of
/// [`MSL_F32_TO_F16_T`]: the same [k][cols] -> [cols][k_pad]
/// transpose, but each activation is written as an fp16 pair —
/// the hi plane at [c][p] holds `half(x)` and the lo plane at
/// [cols + c][p] holds `half(x - float(half(x)))`, so the two
/// fp16 MMA passes over the planes reconstruct `x` to ~2^-22
/// relative instead of the stock tier's ~2^-11. The subtraction
/// is exact in f32 (Sterbenz), so the only residual is the lo
/// plane's own fp16 rounding.
pub const MSL_F32_TO_F16_T2: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void keel_f32_to_f16_t2(
    device const float* x [[buffer(0)]],
    device half* x_ht [[buffer(1)]],
    constant uint3& dims [[buffer(2)]], // k_len, cols, k_pad
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint p_base = tg.y * 32u;
    const uint c_base = tg.x * 32u;
    const uint k_len = dims.x;
    const uint cols = dims.y;
    const uint k_pad = dims.z;
    threadgroup half tile_hi[32][33];
    threadgroup half tile_lo[32][33];
    #pragma unroll
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint py = tid.y + dy;
        uint p = p_base + py;
        uint c = c_base + tid.x;
        float xv = (p < k_len && c < cols) ? x[ulong(p) * cols + c] : 0.0f;
        half hv = half(xv);
        tile_hi[py][tid.x] = hv;
        tile_lo[py][tid.x] = half(xv - float(hv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint cy = tid.y + dy;
        uint co = c_base + cy;
        uint po = p_base + tid.x;
        if (co < cols && po < k_pad) {
            x_ht[ulong(co) * k_pad + po] = tile_hi[tid.x][cy];
            x_ht[ulong(cols + co) * k_pad + po] = tile_lo[tid.x][cy];
        }
    }
}
"#;

/// 2D dispatch geometry `(tg_x, tg_y, threads)` for DIRECT_B FP16-MMA `k >= 9` prefill kernels:
/// Swapped grid `tg.x = ceil(rows/64)` (M-tiles), `tg.y = ceil(k/64)` (N-tiles) so all GPU cores
/// concurrently share the same 64-token slice of `x_ht` hot in L2/SLC!
pub fn mma_f16_grid_2d(rows: usize, k: usize) -> (usize, usize, usize) {
    (rows.div_ceil(64), k.div_ceil(64), 128)
}

/// Dispatch geometry for `KernelProgram::msl_q4_batch`:
/// - `k >= 9`: 2D-grid (`mma_f16_grid_2d`).
/// - `k <= 8`: 4 simdgroups x 4 rows = 16 rows/TG.
pub fn q4_batch_grid(rows: usize, k: usize) -> (usize, usize) {
    if k >= 9 {
        (rows.div_ceil(64), 128)
    } else {
        assert!(rows % 16 == 0, "q4_batch_grid k<=8 requires rows % 16 == 0");
        (rows / 16, 128)
    }
}

/// Decode one (scale, min) 6-bit pair from GGUF block_q4_K `scales[12]`.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one GGUF Q4_K row (`cols % 256 == 0`) into `dst[..cols]`.
pub fn dequant_q4k_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &row[b * 144..(b + 1) * 144];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let sc_b = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * c, sc_b);
            let (sc1, m1) = get_scale_min_k4(2 * c + 1, sc_b);
            let d1 = d * sc0 as f32;
            let min1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let min2 = dmin * m1 as f32;
            let q = &qs[c * 32..(c + 1) * 32];
            for l in 0..32 {
                out[c * 64 + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                out[c * 64 + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
            }
        }
    }
}

/// Dequantize one GGUF Q5_K row (`cols % 256 == 0`) into `dst[..cols]`.
pub fn dequant_q5k_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &row[b * 176..(b + 1) * 176];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let sc_b = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * c, sc_b);
            let (sc1, m1) = get_scale_min_k4(2 * c + 1, sc_b);
            let d1 = d * sc0 as f32;
            let min1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let min2 = dmin * m1 as f32;
            let u1 = 1u8 << (2 * c);
            let u2 = 1u8 << (2 * c + 1);
            let q = &qs[c * 32..(c + 1) * 32];
            for l in 0..32 {
                let h = qh[l];
                let v0 = (q[l] & 0x0F) + if (h & u1) != 0 { 16 } else { 0 };
                let v1 = (q[l] >> 4) + if (h & u2) != 0 { 16 } else { 0 };
                out[c * 64 + l] = d1 * v0 as f32 - min1;
                out[c * 64 + 32 + l] = d2 * v1 as f32 - min2;
            }
        }
    }
}

/// Dequantize one GGUF Q8_0 row (`cols % 32 == 0`) into `dst[..cols]`.
pub fn dequant_q8_0_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &row[b * 34..(b + 1) * 34];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = d * (blk[2 + i] as i8) as f32;
        }
    }
}

/// Dequantize one GGUF MXFP4 row (`cols % 32 == 0`) into `dst[..cols]`.
/// Block = 17 bytes per 32 elements: [E8M0 byte][16 qs bytes]; elements
/// 0..15 are the LOW nibbles of qs[0..15], elements 16..31 the HIGH
/// nibbles. value = kvalues_fp4[nib] * 2^(e-128) (llama.cpp semantics:
/// the E8M0 half-scale bit pattern, e==0 -> 2^-128 subnormal).
pub fn dequant_mxfp4_row(row: &[u8], dst: &mut [f32]) {
    const TAB: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &row[b * 17..(b + 1) * 17];
        let e = blk[0];
        // ggml_e8m0_to_fp32_half: e<2 uses subnormal patterns
        // (0x00200000 << e); e>=2 -> (e-1)<<23.
        let d = if e < 2 {
            f32::from_bits(0x0020_0000u32 << e)
        } else {
            f32::from_bits(((e as u32 - 1) << 23))
        };
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let q = blk[1 + j];
            out[j] = TAB[(q & 0x0F) as usize] * d;
            out[j + 16] = TAB[(q >> 4) as usize] * d;
        }
    }
}

/// Dequantize one GGUF Q6_K row (`cols % 256 == 0`) into `dst[..cols]`.
pub fn dequant_q6k_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &row[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let out = &mut dst[b * 256..(b + 1) * 256];
        for n in 0..2 {
            let qlp = &ql[n * 64..(n + 1) * 64];
            let qhp = &qh[n * 32..(n + 1) * 32];
            let scp = &sc[n * 8..(n + 1) * 8];
            let y = &mut out[n * 128..(n + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((qlp[l] & 0x0F) | ((qhp[l] & 0x03) << 4)) as i32 - 32;
                let q2 = ((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 0x03) << 4)) as i32 - 32;
                let q3 = ((qlp[l] >> 4) | (((qhp[l] >> 4) & 0x03) << 4)) as i32 - 32;
                let q4 = ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 0x03) << 4)) as i32 - 32;
                y[l] = d * (scp[is] as i8) as f32 * q1 as f32;
                y[l + 32] = d * (scp[is + 2] as i8) as f32 * q2 as f32;
                y[l + 64] = d * (scp[is + 4] as i8) as f32 * q3 as f32;
                y[l + 96] = d * (scp[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// Dequantize one GGUF Q4_0 row (`cols % 32 == 0`) into `dst[..cols]`.
pub fn dequant_q4_0_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &row[b * 18..(b + 1) * 18];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let byte = blk[2 + i];
            out[i] = d * ((byte & 0x0F) as i32 - 8) as f32;
            out[i + 16] = d * ((byte >> 4) as i32 - 8) as f32;
        }
    }
}

/// Dequantize one GGUF Q2_K row (`cols % 256 == 0`) into `dst[..cols]`.
/// Block = 84 bytes per 256 elements: scales[16], qs[64], then the f16
/// super-block scale `d` and min scale `dmin`. Faithful port of ggml's
/// `dequantize_row_q2_K` (ggml-quants.c): each scales byte packs a
/// 4-bit scale (low nibble) and a 4-bit min (high nibble) for one
/// 16-element group; the 2-bit quants of each 128-element half are read
/// from its 32 qs bytes at shifts 0, 2, 4, 6 (low 16 bytes, then high
/// 16 bytes, per shift step).
pub fn dequant_q2k_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &row[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let out = &mut dst[b * 256..(b + 1) * 256];
        let mut is = 0usize;
        let mut y = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    out[y] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                    y += 1;
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    out[y] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                    y += 1;
                }
                shift += 2;
            }
        }
    }
}

/// Dequantize one GGUF Q3_K row (`cols % 256 == 0`) into `dst[..cols]`.
/// Block = 110 bytes per 256 elements: hmask[32], qs[64], scales[12],
/// then the f16 super-block scale `d`. Faithful port of ggml's
/// `dequantize_row_q3_K` (ggml-quants.c): the 12 scale bytes unpack
/// into 16 6-bit scales through the u32 aux shuffle below (the last 4
/// bytes carry the high 2 bits of every scale); each element is
/// `d * (scale - 32) * (q2 - (hmask_bit ? 0 : 4))`, where the hmask
/// bit for element e is bit (e / 32) of hmask[e % 32] — the mask
/// counter `m` therefore runs 1, 2, 4, ..., 128 across BOTH halves
/// against the same 32 hmask bytes.
pub fn dequant_q3k_row(row: &[u8], dst: &mut [f32]) {
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &row[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let d_all = f16_bits_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let mut aux = [0u32; 4];
        for t in 0..3 {
            aux[t] = u32::from_le_bytes([
                blk[96 + 4 * t],
                blk[97 + 4 * t],
                blk[98 + 4 * t],
                blk[99 + 4 * t],
            ]);
        }
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales = [0u8; 16];
        for t in 0..4 {
            scales[4 * t..4 * t + 4].copy_from_slice(&aux[t].to_le_bytes());
        }
        let out = &mut dst[b * 256..(b + 1) * 256];
        let mut is = 0usize;
        let mut m: u8 = 1;
        let mut y = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i8 as f32 - 32.0);
                is += 1;
                for l in 0..16 {
                    let sub = if hmask[l] & m != 0 { 0 } else { 4 };
                    out[y] = dl * (((q[l] >> shift) & 3) as i32 - sub) as f32;
                    y += 1;
                }
                let dl = d_all * (scales[is] as i8 as f32 - 32.0);
                is += 1;
                for l in 0..16 {
                    let sub = if hmask[l + 16] & m != 0 { 0 } else { 4 };
                    out[y] = dl * (((q[l + 16] >> shift) & 3) as i32 - sub) as f32;
                    y += 1;
                }
                shift += 2;
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Dequantize one GGUF Q8_1 row (`cols % 32 == 0`) into `dst[..cols]`.
/// Block = 36 bytes per 32 elements: f16 scale `d`, f16 sum `s`, then
/// 32 int8 quants. ggml master has no `dequantize_row_q8_1` (the
/// declaration in ggml-quants.h is commented out — Q8_1 is an
/// activation-side quant); the dequant semantics are the block
/// semantics, identical to the historical ggml body: `y = d * qs`.
/// The `s` field (d * sum(qs)) is a dot-product accelerator and is
/// deliberately not read here.
pub fn dequant_q8_1_row(row: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &row[b * 36..(b + 1) * 36];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = d * (blk[4 + i] as i8) as f32;
        }
    }
}

/// The GGUF Q4_K Keel program: a single block_q4_K matvec.
pub fn q4k_matvec_program() -> KernelProgram {
    KernelBuilder::new("q4k_matvec")
        .stage(Stage::Q4KMatVec)
        .build()
        .expect("q4k program is valid")
}

/// Dispatch geometry for `KernelProgram::msl_q4k`: 4 simdgroups x 4 rows = 16 rows/TG.
/// ROUND12 (copy-only): demote a generated `kernel void` matvec
/// source to a device function taking (w, x, y, tg, sg, lane)
/// explicitly, so several generated bodies can share one wrapper
/// dispatch (`msl_qkv_fused`). The body text is untouched.
fn demote_kernel(src: &str, fn_name: &str) -> String {
    let stripped = src.replacen("#include <metal_stdlib>\nusing namespace metal;\n", "", 1);
    let sig_start = stripped
        .find(&format!("kernel void {fn_name}("))
        .expect("demote_kernel: kernel signature not found");
    let end_marker = "[[thread_index_in_simdgroup]])";
    let sig_end = stripped[sig_start..]
        .find(end_marker)
        .map(|i| sig_start + i + end_marker.len())
        .expect("demote_kernel: signature end not found");
    let mut out = String::with_capacity(stripped.len());
    out.push_str(&stripped[..sig_start]);
    out.push_str(&format!(
        "void {fn_name}_part(device const uchar* w, device const float* x, device float* y, uint tg, uint sg, uint lane)"
    ));
    out.push_str(&stripped[sig_end..]);
    out
}

/// ROUND12 (copy-only): env gate for the fused mixed-format QKV
/// dispatch in the fused MoE decode forward (`UNDERKEEL_QKV_FUSED`).
/// Default off; =0 also off.
pub fn qkv_fused_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_QKV_FUSED").is_ok_and(|v| v != "0"))
}

/// Dispatch geometry for `KernelProgram::msl_qkv_fused`: the Q4_K
/// section at 16 rows/TG followed by the Q6_K section at 8 rows/TG,
/// all at 128 threads/TG.
pub fn qkv_fused_grid(qk_rows: usize, v_rows: usize) -> (usize, usize) {
    (qk_rows.div_ceil(16) + v_rows / 8, 128)
}

pub fn q4k_grid(rows: usize) -> (usize, usize) {
    (rows.div_ceil(16), 128)
}

/// ROUND15: Q4_K geometry selection for the PLAIN (non-indexed) matvec
/// (`UNDERKEEL_Q4K_GEO` = "NSGxNR", e.g. "4x2"), mirroring the Q5_K
/// ROUND12 pattern. Unset (the default): the rows-scoped 2x4 geometry
/// in `q4k_geo_for`. Applies only to 2048..=4096-row
/// shapes that tile exactly (the Q-proj / down-projection band named
/// in ROUND14); every other shape keeps stock 4x4. `off`/`0`/`stock`
/// force stock. The rpt row body is per-row independent, so geometry
/// variants are bit-identical by construction (verified by md5/KL
/// before any default flip, as with Q5_K).
pub fn q4k_geo() -> Option<(usize, usize)> {
    static GEO: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *GEO.get_or_init(|| {
        let Ok(v) = std::env::var("UNDERKEEL_Q4K_GEO") else {
            return None;
        };
        if v == "off" || v == "0" || v == "stock" {
            return None;
        }
        let (a, b) = v.split_once('x')?;
        let nsg: usize = a.parse().ok()?;
        let nr: usize = b.parse().ok()?;
        if (1..=8).contains(&nsg) && (1..=8).contains(&nr) {
            Some((nsg, nr))
        } else {
            None
        }
    })
}

/// Whether UNDERKEEL_Q4K_GEO was explicitly set (to anything).
fn q4k_geo_explicit() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var("UNDERKEEL_Q4K_GEO").is_ok())
}

/// PHASE17 (screening gate): env gate for plain Q4_K geometry in the
/// (4096, 8192] rows band — the dense QKV-projection shapes (5120, 6144)
/// that sit outside the Phase 11 scoped band and have never been
/// screened. `UNDERKEEL_Q4K_GEO_WIDE` = "NSGxNR" mirroring
/// `UNDERKEEL_Q4K_GEO`; unset (or off/0/stock) = no change anywhere.
pub fn q4k_geo_wide() -> Option<(usize, usize)> {
    static GEO: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *GEO.get_or_init(|| {
        let Ok(v) = std::env::var("UNDERKEEL_Q4K_GEO_WIDE") else {
            return None;
        };
        if v == "off" || v == "0" || v == "stock" {
            return None;
        }
        let (a, b) = v.split_once('x')?;
        let nsg: usize = a.parse().ok()?;
        let nr: usize = b.parse().ok()?;
        if (1..=8).contains(&nsg) && (1..=8).contains(&nr) {
            Some((nsg, nr))
        } else {
            None
        }
    })
}

/// The Q4_K geo geometry applicable to `rows`, if any: the env
/// geometry when it tiles an in-band shape, else the rows-scoped
/// ROUND15 default. Single source of the pipe/grid decision.
pub fn q4k_geo_for(rows: usize) -> Option<(usize, usize)> {
    // PHASE17: the wide-band screening gate owns (4096, 8192] while set.
    if (4097..=8192).contains(&rows) {
        if let Some(g) = q4k_geo_wide() {
            return Some(g).filter(|&(nsg, nr)| rows % (nsg * nr) == 0);
        }
    }
    if let Some(g) = q4k_geo() {
        return Some(g).filter(|&(nsg, nr)| {
            (2048..=4096).contains(&rows) && rows % (nsg * nr) == 0
        });
    }
    if q4k_geo_explicit() {
        return None; // explicitly off / stock / unparseable
    }
    // Unset: the rows-scoped Phase 11 default. 2x4 (8 rows/TG,
    // 64 threads) won the model-level screen + interleaved A/B on
    // Qwen3-MoE Q-proj (4096 rows): run median 559.6 vs stock
    // 567.5 ms/64tok, 4/4 pair wins on invocation bests, generation
    // md5 and KL bit-identical to stock. 1x4 was statistically tied
    // (same run median); 2x4 took the pair-win tiebreak. All nr=2
    // variants and 4x2/8x2 lost; nr=8 does not generate (the rpt
    // generator declares accumulators for nr <= 4 only).
    if rows >= 2048 && rows % 8 == 0 {
        Some((2, 4))
    } else {
        None
    }
}

/// Dispatch geometry matching `q4k_geo_for`: geo grid when a geo
/// geometry applies to `rows`, else the stock `q4k_grid`.
pub fn q4k_geo_grid(rows: usize) -> (usize, usize) {
    match q4k_geo_for(rows) {
        Some((nsg, nr)) => (rows / (nsg * nr), nsg * 32),
        None => q4k_grid(rows),
    }
}

/// Grid for the indexed-expert Q4_K variant at 32 rows/TG (8 simdgroups).
pub fn q4k_indexed_grid(rows: usize) -> (usize, usize) {
    let nsg = idx_nsg();
    (rows.div_ceil(nsg * 4), nsg * 32)
}

/// ROUND7 (copy-only): env-selectable simdgroup count for the indexed
/// expert Q4_K geometry (default 8 = stock 32 rows/TG).
/// ROUND16 (copy-only): dual-kernel-scoped simdgroup count for the
/// gate+up dual family (decode pipes only; prefill dual_b and the plain
/// indexed pipes keep idx_nsg()). Env UNDERKEEL_DUAL_NSG, fallback
/// idx_nsg() (stock 8 = 32 rows/TG at nr=4).
pub fn dual_nsg() -> usize {
    dual_nsg_for(usize::MAX)
}

/// ROUND16: scoped default for the dual family. Phase 12 screen + 5/5
/// interleaved A/B pair wins put nsg=2 (8 rows/TG, 64 threads) ahead of
/// stock nsg=8 at ff=768 (median of invocation bests 544.4 vs 558.0
/// ms/64tok, md5/KL bit-exact). Scoped to the TG-starved band
/// rows <= 1024 (stock launches <=32 TGs/slot there); larger shapes
/// keep stock until screened. Explicit UNDERKEEL_DUAL_NSG wins;
/// =off restores stock (idx_nsg()).
pub fn dual_nsg_for(rows: usize) -> usize {
    // Env read once: outer None = unset; Some(None) = off/invalid
    // (stock); Some(Some(n)) = explicit n.
    static NSG: std::sync::OnceLock<Option<Option<usize>>> = std::sync::OnceLock::new();
    let env = NSG.get_or_init(|| {
        std::env::var("UNDERKEEL_DUAL_NSG").ok().map(|v| {
            if v == "off" {
                None
            } else {
                v.parse().ok().filter(|&n| n >= 1 && n <= 16)
            }
        })
    });
    match env {
        Some(Some(n)) => *n,
        Some(None) => idx_nsg(),
        None => {
            if rows <= 1024 {
                2
            } else {
                idx_nsg()
            }
        }
    }
}

/// ROUND17: env-selectable rows-per-simdgroup for the dual family
/// (UNDERKEEL_DUAL_NR in 1..=4; default 4 = stock). The rpt
/// generator's accumulator tail is hardwired to 4 sums, so nr>4 does
/// not compile; nr<4 leaves sum{nr}..sum3 declared but unused.
pub fn dual_nr() -> usize {
    dual_nr_for(usize::MAX)
}

/// ROUND17: scoped default for the dual nr. Phase 13 screen + 5-cycle
/// interleaved A/B put nr=2 (at the Phase 12 scoped nsg=2) ahead of
/// stock nr=4: A/B pair wins 4/5 (the one loss is a shared stock
/// outlier), medians 536.5 vs 540.7 ms/64tok, md5/KL bit-exact.
/// Scoped to the same TG-starved band as dual_nsg_for (rows <= 1024);
/// larger shapes keep nr=4 until screened. Explicit
/// UNDERKEEL_DUAL_NR wins; =off restores stock nr=4.
pub fn dual_nr_for(rows: usize) -> usize {
    // Env read once: outer None = unset; Some(None) = off/invalid
    // (stock); Some(Some(n)) = explicit n.
    static NR: std::sync::OnceLock<Option<Option<usize>>> = std::sync::OnceLock::new();
    let env = NR.get_or_init(|| {
        std::env::var("UNDERKEEL_DUAL_NR").ok().map(|v| {
            if v == "off" {
                None
            } else {
                v.parse().ok().filter(|&n| n >= 1 && n <= 4)
            }
        })
    });
    match env {
        Some(Some(n)) => *n,
        Some(None) => 4,
        None => {
            if rows <= 1024 {
                2
            } else {
                4
            }
        }
    }
}

/// Grid for the dual gate+up kernels at dual_nsg x dual_nr rows/TG.
pub fn q4k_dual_grid(rows: usize) -> (usize, usize) {
    let nsg = dual_nsg_for(rows);
    (rows.div_ceil(nsg * dual_nr_for(rows)), nsg * 32)
}

/// PHASE33: env gate for the 2-slot-wide dual-sel variant
/// (UNDERKEEL_DUAL_WIDE=2). One threadgroup owns two expert
/// slots: the redundant per-TG selection prologue and the
/// per-slot x reload are paid once per two slots; every row
/// keeps its exact stock arithmetic. Default off.
pub fn dual_wide() -> usize {
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("UNDERKEEL_DUAL_WIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n == 2)
            .unwrap_or(0)
    })
}

/// PHASE33: env gate for the repartitioned indexed Q4_K body
/// (UNDERKEEL_Q4K_IDX3=1), live only at nb==3 (cols==768).
///
/// PHASE34 PROMOTION: default ON as of the Phase 34 gate
/// (Rene's terms: full 2,688-position KL gate + bar-class
/// formal above llama.cpp's 124.54 — both cleared; see
/// ROUND38-PHASE34-IDX3-GATE-REPORT.md). The bit-exact stock
/// body remains reachable by opt-out: UNDERKEEL_Q4K_IDX3=0.
///
/// PHASE34: in-process override for the fagate harness, which
/// must record under the true stock config and replay under
/// the candidate inside one process (the env read is
/// process-global). -1 = unset (env decides), 0 = forced off,
/// 1 = forced on. Only the gate harness sets it.
static Q4K_IDX3_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_q4k_idx3_override(v: i32) {
    Q4K_IDX3_OVERRIDE.store(v, std::sync::atomic::Ordering::SeqCst);
}

pub fn q4k_idx3_enabled() -> bool {
    match Q4K_IDX3_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UNDERKEEL_Q4K_IDX3")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Grid for the wide dual: same per-slot groups/threads as
/// q4k_dual_grid, half the slot count.

/// PHASE33: standalone source for the repartitioned indexed
/// Q4_K kernel (nb==3 shapes only). Lane layout: 8 lanes per
/// row (the msl_q4k_rpt per-lane chunk math verbatim), 4 rows
/// per simdgroup, blocks walked sequentially per lane; the
/// activation vector is staged once per threadgroup. The
/// per-row reduction (per-lane block-order accumulation +
/// 8-lane butterfly) differs from the stock simd_sum order,
/// so this body is NOT bit-exact by construction; it ships
/// only behind UNDERKEEL_Q4K_IDX3 with the gate as judge.
pub fn msl_q4k_idx3(
    rows: usize,
    cols: usize,
    nsg: usize,
    groups: usize,
    x_stride: u64,
) -> String {
    let nb = cols / 256;
    assert!(nb == 3, "idx3 is specialized to nb==3");
    assert!(rows % (nsg * 4) == 0, "idx3 requires exact tiling");
    let row_bytes = nb * 144;
    let stride = rows * row_bytes;
    IDX3_TEMPLATE
        .replace("__ROWS__", &rows.to_string())
        .replace("__COLS__", &cols.to_string())
        .replace("__NB__", &nb.to_string())
        .replace("__NSG__", &nsg.to_string())
        .replace("__GROUPS__", &groups.to_string())
        .replace("__STRIDE__", &stride.to_string())
        .replace("__ROW_BYTES__", &row_bytes.to_string())
        .replace("__XSTRIDE__", &x_stride.to_string())
}

const IDX3_TEMPLATE: &str = r##"#include <metal_stdlib>
using namespace metal;
// PHASE33 IDX3: repartitioned indexed Q4_K (nb==3), TG-staged x.
kernel void keel_q4k_matvec_q4k(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_base [[buffer(1)]],
    device float* y_base [[buffer(2)]],
    device const uint* eid [[buffer(3)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    uint slot = tg_lin / __GROUPS__u;
    uint tg = tg_lin - slot * __GROUPS__u;
    device const uchar* w = w_base + ulong(eid[slot]) * __STRIDE__ul;
    device const float* x = x_base + ulong(slot) * __XSTRIDE__ul;
    device float* y = y_base + ulong(slot) * __ROWS__ul;
    threadgroup float xs[__COLS__];
    for (uint i = tid; i < __COLS__u; i += tcount) xs[i] = x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rg = lane >> 3u;
    const uint lt = lane & 7u;
    const uint row = (tg * __NSG__u + sg) * 4u + rg;
    const uint ic = lt >> 1u;
    const uint il = lt & 1u;
    const uint q_off = 16u + (ic << 5u) + (il << 4u);
    const uint x_off = (ic << 6u) + (il << 4u);
    const uint sh = (ic & 1u) << 4u;
    const bool is_lo = ic < 2u;
    device const uchar* rows_p = w + ulong(row) * __ROW_BYTES__ul;
    float acc = 0.0f;
    for (uint b = 0u; b < __NB__u; b++) {
        threadgroup const float* xb = xs + b * 256u + x_off;
        float4 xa0 = *(threadgroup const float4*)(xb);
        float4 xa1 = *(threadgroup const float4*)(xb + 4u);
        float4 xa2 = *(threadgroup const float4*)(xb + 8u);
        float4 xa3 = *(threadgroup const float4*)(xb + 12u);
        float4 xb0 = *(threadgroup const float4*)(xb + 32u);
        float4 xb1 = *(threadgroup const float4*)(xb + 36u);
        float4 xb2 = *(threadgroup const float4*)(xb + 40u);
        float4 xb3 = *(threadgroup const float4*)(xb + 44u);
        float sa = (xa0.x+xa0.y+xa0.z+xa0.w)+(xa1.x+xa1.y+xa1.z+xa1.w)+(xa2.x+xa2.y+xa2.z+xa2.w)+(xa3.x+xa3.y+xa3.z+xa3.w);
        float sb = (xb0.x+xb0.y+xb0.z+xb0.w)+(xb1.x+xb1.y+xb1.z+xb1.w)+(xb2.x+xb2.y+xb2.z+xb2.w)+(xb3.x+xb3.y+xb3.z+xb3.w);
        float ya0=xa0.x, ya1=xa0.y*0.00390625f, ya2=xa0.z, ya3=xa0.w*0.00390625f;
        float ya4=xa1.x, ya5=xa1.y*0.00390625f, ya6=xa1.z, ya7=xa1.w*0.00390625f;
        float ya8=xa2.x, ya9=xa2.y*0.00390625f, ya10=xa2.z, ya11=xa2.w*0.00390625f;
        float ya12=xa3.x, ya13=xa3.y*0.00390625f, ya14=xa3.z, ya15=xa3.w*0.00390625f;
        float yb0=xb0.x*0.0625f, yb1=xb0.y*0.000244140625f, yb2=xb0.z*0.0625f, yb3=xb0.w*0.000244140625f;
        float yb4=xb1.x*0.0625f, yb5=xb1.y*0.000244140625f, yb6=xb1.z*0.0625f, yb7=xb1.w*0.000244140625f;
        float yb8=xb2.x*0.0625f, yb9=xb2.y*0.000244140625f, yb10=xb2.z*0.0625f, yb11=xb2.w*0.000244140625f;
        float yb12=xb3.x*0.0625f, yb13=xb3.y*0.000244140625f, yb14=xb3.z*0.0625f, yb15=xb3.w*0.000244140625f;
        device const uchar* rb = rows_p + ulong(b) * 144ul;
        half2 dm = *(device const half2*)rb;
        uint s0 = *(device const uint*)(rb + 4u);
        uint s1 = *(device const uint*)(rb + 8u);
        uint s2 = *(device const uint*)(rb + 12u);
        uint p0 = s0 >> sh, p1 = s1 >> sh, p2 = s2 >> sh;
        uint sc_lo = is_lo ? (p0 & 0x3Fu) : ((p2 & 0x0Fu) | ((p0 >> 2u) & 0x30u));
        uint sc_hi = is_lo ? ((p0 >> 8u) & 0x3Fu) : (((p2 >> 8u) & 0x0Fu) | ((p0 >> 10u) & 0x30u));
        uint m_lo  = is_lo ? (p1 & 0x3Fu) : (((p2 >> 4u) & 0x0Fu) | ((p1 >> 2u) & 0x30u));
        uint m_hi  = is_lo ? ((p1 >> 8u) & 0x3Fu) : (((p2 >> 12u) & 0x0Fu) | ((p1 >> 10u) & 0x30u));
        device const ushort4* qp = (device const ushort4*)(rb + q_off);
        ushort4 qa = qp[0];
        ushort4 qb = qp[1];
        float dlo = (ya0 * float(qa.x & 0x000Fu) + ya1 * float(qa.x & 0x0F00u))
                  + (ya2 * float(qa.y & 0x000Fu) + ya3 * float(qa.y & 0x0F00u))
                  + (ya4 * float(qa.z & 0x000Fu) + ya5 * float(qa.z & 0x0F00u))
                  + (ya6 * float(qa.w & 0x000Fu) + ya7 * float(qa.w & 0x0F00u))
                  + (ya8 * float(qb.x & 0x000Fu) + ya9 * float(qb.x & 0x0F00u))
                  + (ya10 * float(qb.y & 0x000Fu) + ya11 * float(qb.y & 0x0F00u))
                  + (ya12 * float(qb.z & 0x000Fu) + ya13 * float(qb.z & 0x0F00u))
                  + (ya14 * float(qb.w & 0x000Fu) + ya15 * float(qb.w & 0x0F00u));
        float dhi = (yb0 * float(qa.x & 0x00F0u) + yb1 * float(qa.x & 0xF000u))
                  + (yb2 * float(qa.y & 0x00F0u) + yb3 * float(qa.y & 0xF000u))
                  + (yb4 * float(qa.z & 0x00F0u) + yb5 * float(qa.z & 0xF000u))
                  + (yb6 * float(qa.w & 0x00F0u) + yb7 * float(qa.w & 0xF000u))
                  + (yb8 * float(qb.x & 0x00F0u) + yb9 * float(qb.x & 0xF000u))
                  + (yb10 * float(qb.y & 0x00F0u) + yb11 * float(qb.y & 0xF000u))
                  + (yb12 * float(qb.z & 0x00F0u) + yb13 * float(qb.z & 0xF000u))
                  + (yb14 * float(qb.w & 0x00F0u) + yb15 * float(qb.w & 0xF000u));
        acc += float(dm.x) * (dlo * float(sc_lo) + dhi * float(sc_hi))
             - float(dm.y) * (sa * float(m_lo) + sb * float(m_hi));
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    if (lt == 0u) y[row] = acc;
}
"##;

pub fn q4k_dual_wide_grid(rows: usize, k: usize) -> (usize, usize) {
    let (groups, threads) = q4k_dual_grid(rows);
    (groups * (k / 2), threads)
}

pub fn idx_nsg() -> usize {
    static NSG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NSG.get_or_init(|| {
        std::env::var("UNDERKEEL_IDX_NSG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n >= 1 && n <= 16)
            .unwrap_or(8)
    })
}

/// ROUND7 (copy-only): env override for the Q6_K simdgroup count
/// (0 = stock behaviour: 4 SG when rows%8==0 else 2).
pub fn q6k_nsg_override() -> usize {
    static NSG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NSG.get_or_init(|| {
        std::env::var("UNDERKEEL_Q6K_NSG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n >= 1 && n <= 16)
            .unwrap_or(0)
    })
}

/// Dispatch geometry for `KernelProgram::msl_q4k_batch`:
/// - k <= 4: 32L TG-staged (16 rows/TG, 128 threads)
/// - k >= 5: pure-FP32 simdgroup_float8x8 (64 rows/TG, 128 threads)
pub fn q4k_batch_grid(rows: usize, k: usize) -> (usize, usize) {
    let rpt = if k >= 5 { 64 } else { 16 };
    (rows.div_ceil(rpt), 128)
}

/// The GGUF Q5_K Keel program: a single block_q5_K matvec.
pub fn q5k_matvec_program() -> KernelProgram {
    KernelBuilder::new("q5k_matvec")
        .stage(Stage::Q5KMatVec)
        .build()
        .expect("q5k program is valid")
}

/// ROUND12 (copy-only): Q5_K geometry selection
/// (`UNDERKEEL_Q5K_GEO` = "NSGxNR", e.g. "2x4").
///
/// - Explicit env value: that geometry, any row count.
/// - `UNDERKEEL_Q5K_GEO=off` (or "0" / "stock"): stock 4x4.
/// - Unset (the default): 1x1 at rows == 2048 (Phase 31, see
///   q5k_geo_for), else 4x2 for rows < 4096, stock above. The
///   4x2 win is a TG-starvation fix (Phase 8: MoE O-proj at 2048
///   rows, stock 128 TGs -> +3.6% decode, all A/B pairs won); at
///   4096 rows stock already launches 256 TGs and the measured
///   effect was a wash (Qwen3 8B neutral, Llama 3.1 8B -0.6%), so
///   the default does not apply there. See ROUND12 report.
pub fn q5k_geo() -> Option<(usize, usize)> {
    static GEO: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *GEO.get_or_init(|| {
        let Ok(v) = std::env::var("UNDERKEEL_Q5K_GEO") else {
            return None; // unset: the rows-scoped default lives in q5k_geo_for
        };
        if v == "off" || v == "0" || v == "stock" {
            return None;
        }
        let (a, b) = v.split_once('x')?;
        let nsg: usize = a.parse().ok()?;
        let nr: usize = b.parse().ok()?;
        if (1..=8).contains(&nsg) && (1..=8).contains(&nr) {
            Some((nsg, nr))
        } else {
            None
        }
    })
}

/// Whether UNDERKEEL_Q5K_GEO was explicitly set (to anything).
fn q5k_geo_explicit() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var("UNDERKEEL_Q5K_GEO").is_ok())
}

/// ROUND12 (copy-only): the geo geometry applicable to `rows`, if
/// any: the env geometry when it tiles `rows` exactly, else None
/// (stock). Single source of the pipe/grid decision.
pub fn q5k_geo_for(rows: usize) -> Option<(usize, usize)> {
    if let Some(g) = q5k_geo() {
        return Some(g).filter(|&(nsg, nr)| rows % (nsg * nr) == 0);
    }
    if q5k_geo_explicit() {
        return None; // explicitly off / stock / unparseable
    }
    // Unset: 1x1 won Phase 31 on rows==2048 (Qwen3-MoE) and won +4.0% on
    // rows==5120 (Phi-4-mini QKVF) by eliminating nr=4 register pressure.
    if rows >= 2048 {
        Some((1, 1))
    } else if rows % 8 == 0 {
        Some((4, 2))
    } else {
        None
    }
}

/// Dispatch geometry matching `q5k_geo_for`: geo grid when a geo
/// geometry applies to `rows`, else the stock `q5k_grid`.
pub fn q5k_geo_grid(rows: usize) -> (usize, usize) {
    match q5k_geo_for(rows) {
        Some((nsg, nr)) => (rows / (nsg * nr), nsg * 32),
        None => q5k_grid(rows),
    }
}

/// Dispatch geometry for `KernelProgram::msl_q5k`: 4 simdgroups x 4 rows = 16 rows/TG.
pub fn q5k_grid(rows: usize) -> (usize, usize) {
    (rows.div_ceil(16), 128)
}

/// Dispatch geometry for `KernelProgram::msl_q5k_batch`.
pub fn q5k_batch_grid(rows: usize, k: usize) -> (usize, usize) {
    let rpt = if k >= 9 { 64 } else { 16 };
    (rows.div_ceil(rpt), 128)
}

/// The GGUF F16 Keel program.
pub fn f16_matvec_program() -> KernelProgram {
    KernelBuilder::new("f16_matvec")
        .stage(Stage::F16MatVec)
        .build()
        .expect("f16 program is valid")
}

/// The GGUF BF16 Keel program.
pub fn bf16_matvec_program() -> KernelProgram {
    KernelBuilder::new("bf16_matvec")
        .stage(Stage::BF16MatVec)
        .build()
        .expect("bf16 program is valid")
}

/// Dispatch geometry for `msl_f16` / `msl_bf16`.
pub fn f16_grid(rows: usize) -> (usize, usize) {
    (rows.div_ceil(16), 128)
}

/// Dispatch geometry for `msl_f16_batch_ex` / `msl_bf16_batch_ex`.
pub fn f16_batch_grid(rows: usize, k: usize) -> (usize, usize) {
    let rpt = if k >= 9 { 64 } else { 16 };
    (rows.div_ceil(rpt), 128)
}

/// The GGUF Q8_0 Keel program: a single block_q8_0 matvec.
pub fn q8_0_matvec_program() -> KernelProgram {
    KernelBuilder::new("q8_0_matvec")
        .stage(Stage::Q8_0MatVec)
        .build()
        .expect("q8_0 program is valid")
}

/// Dispatch geometry for `KernelProgram::msl_q8_0`: 4 simdgroups x 4 rows = 16 rows/TG.
pub fn q8_0_grid(rows: usize) -> (usize, usize) {
    (rows.div_ceil(16), 128)
}

/// The GGUF Q2_K Keel program: a single block_q2_K matvec.
pub fn q2k_matvec_program() -> KernelProgram {
    KernelBuilder::new("q2k_matvec")
        .stage(Stage::Q2KMatVec)
        .build()
        .expect("q2k program is valid")
}

/// Dispatch geometry for `KernelProgram::msl_q2k`: 4 simdgroups x 1 row = 4 rows/TG.
pub fn q2k_grid(rows: usize) -> (usize, usize) {
    (rows.div_ceil(4), 128)
}

/// Dispatch geometry for `KernelProgram::msl_f32`: 4 simdgroups x 4 rows = 16 rows/TG.
pub fn f32_grid(rows: usize, cols: usize) -> (usize, usize) {
    if cols % 32 != 0 {
        (rows.div_ceil(256), 256)
    } else {
        (rows.div_ceil(16), 128)
    }
}

/// The GGUF MXFP4 Keel program: a single block_mxfp4 matvec.
pub fn mxfp4_matvec_program() -> KernelProgram {
    KernelBuilder::new("mxfp4_matvec")
        .stage(Stage::Mxfp4MatVec)
        .build()
        .expect("mxfp4 program is valid")
}

/// Dispatch geometry for `KernelProgram::msl_mxfp4`: 4 simdgroups x 4 rows = 16 rows/TG.
pub fn mxfp4_grid(rows: usize) -> (usize, usize) {
    (rows.div_ceil(16), 128)
}

/// Dispatch geometry for `KernelProgram::msl_q8_0_batch`.
pub fn q8_0_batch_grid(rows: usize, k: usize) -> (usize, usize) {
    let rpt = if k >= 9 {
        64
    } else if k <= 4 {
        16
    } else {
        8
    };
    (rows.div_ceil(rpt), 128)
}

/// The Gemma lm_head Keel program: a single GGUF Q6_K matvec.

/// ROUND8 (copy-only): env gate for the vectorized-load Q6_K kernel
/// (`KernelProgram::msl_q6k_vec`). Default off; =0 also off.
pub fn q6k_vec_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q6K_VEC").is_ok_and(|v| v != "0"))
}


/// ROUND8 (copy-only): env gate for the 4-rows-per-simdgroup indexed
/// Q6_K geometry (`KernelProgram::msl_q6k_rpt`). Default off.
pub fn q6k_rpt4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q6K_RPT4").is_ok_and(|v| v != "0"))
}

/// ROUND11 (copy-only): env gate for the raw-mask dual-FMA Q6_K
/// kernel (`KernelProgram::msl_q6k_fma`). Default off; =0 also off.
pub fn q6k_fma_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q6K_FMA").is_ok_and(|v| v != "0"))
}

/// ROUND13 (copy-only): UNDERKEEL_Q6K_GSW routes the indexed Q6_K
/// expert path through the slot-interleaved TG mapping (gather-order
/// experiment; dequant math untouched). Default off.
pub fn q6k_gsw_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q6K_GSW").is_ok_and(|v| v != "0"))
}

/// ROUND13 (copy-only): UNDERKEEL_Q6K_GPF routes the indexed Q6_K
/// expert path through the load-ahead (prefetch) superblock loop.
/// Default off.
pub fn q6k_gpf_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q6K_GPF").is_ok_and(|v| v != "0"))
}

/// ROUND14 (copy-only): UNDERKEEL_Q6K_REPACK routes the indexed Q6_K
/// expert path through the transposed-layout kernel (`msl_q6k_tpk`) and
/// makes the GGUF loader repack Q6_K expert-down blocks at load into
/// the matching block-major layout. The two sides MUST agree — both
/// read this one gate. Default off; =0 also off.
pub fn q6k_repack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UNDERKEEL_Q6K_REPACK").is_ok_and(|v| v != "0"))
}

pub fn q6k_matvec_program() -> KernelProgram {
    KernelBuilder::new("q6k_matvec")
        .stage(Stage::Q6KMatVec)
        .build()
        .expect("q6k program is valid")
}

/// Dispatch geometry for `KernelProgram::msl_q6k`:
/// 4 simdgroups x 2 rows = 8 rows/TG (128 threads) when rows % 8 == 0,
/// else 2 simdgroups x 2 rows = 4 rows/TG (64 threads).
pub fn q6k_grid(rows: usize) -> (usize, usize) {
    assert!(rows % 4 == 0, "q6k_grid requires rows % 4 == 0");
    let ov = q6k_nsg_override();
    if ov > 0 && rows % (2 * ov) == 0 {
        return (rows / (2 * ov), ov * 32);
    }
    if rows % 8 == 0 {
        (rows / 8, 128)
    } else {
        (rows / 4, 64)
    }
}

/// Front 1: Q6_K geometry selection (`UNDERKEEL_Q6K_GEO=NSGxNR|stock|off`).
/// Default: `2x4` (2 simdgroups x 4 rows = 8 rows/TG, 64 threads) for `rows >= 2048`
/// divisible by 8 (halves `x` L1/L2 traffic vs stock `4x2`), else stock `msl_q6k`.
pub fn q6k_geo_for(rows: usize) -> Option<(usize, usize)> {
    static GEO: std::sync::OnceLock<(bool, Option<(usize, usize)>)> = std::sync::OnceLock::new();
    let &(explicit, env_g) = GEO.get_or_init(|| {
        let Ok(v) = std::env::var("UNDERKEEL_Q6K_GEO") else {
            return (false, None);
        };
        if v == "off" || v == "0" || v == "stock" {
            return (true, None);
        }
        let parsed = v.split_once('x').and_then(|(a, b)| {
            let nsg: usize = a.parse().ok()?;
            let nr: usize = b.parse().ok()?;
            ((1..=8).contains(&nsg) && (1..=4).contains(&nr)).then_some((nsg, nr))
        });
        (true, parsed)
    });
    if let Some(g) = env_g {
        return Some(g).filter(|&(nsg, nr)| rows % (nsg * nr) == 0);
    }
    if explicit || q6k_nsg_override() > 0 {
        return None;
    }
    if rows >= 2048 && rows % 8 == 0 {
        Some((4, 2))
    } else {
        None
    }
}

/// Dispatch geometry matching `q6k_geo_for`.
pub fn q6k_geo_grid(rows: usize) -> (usize, usize) {
    match q6k_geo_for(rows) {
        Some((nsg, nr)) => (rows / (nsg * nr), nsg * 32),
        None => q6k_grid(rows),
    }
}

/// Fused dense Q4_K Gate+Up+SiLU geometry (`UNDERKEEL_DENSE_DUAL_GEO=NSGxNR`, default `2x2`).
pub fn q4k_dual_silu_geo(ff: usize) -> (usize, usize) {
    static GEO: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    let env_g = *GEO.get_or_init(|| {
        let v = std::env::var("UNDERKEEL_DENSE_DUAL_GEO").ok()?;
        let (a, b) = v.split_once('x')?;
        let nsg: usize = a.parse().ok()?;
        let nr: usize = b.parse().ok()?;
        ((1..=8).contains(&nsg) && (1..=4).contains(&nr)).then_some((nsg, nr))
    });
    if let Some((nsg, nr)) = env_g {
        if ff % (nsg * nr) == 0 {
            return (nsg, nr);
        }
    }
    if ff % 4 == 0 { (2, 2) } else { (1, 1) }
}

pub fn q4k_dual_silu_grid(ff: usize) -> (usize, usize) {
    let (nsg, nr) = q4k_dual_silu_geo(ff);
    (ff.div_ceil(nsg * nr), nsg * 32)
}

/// Dispatch geometry for `KernelProgram::msl_q6k_batch`.
pub fn q6k_batch_grid(rows: usize, k: usize, fp16_act: bool) -> (usize, usize) {
    if k >= 9 || (!fp16_act && k >= 5) {
        (rows.div_ceil(64), 128)
    } else {
        q6k_grid(rows)
    }
}

pub fn mlp_block_program() -> KernelProgram {
    KernelBuilder::new("mlp_block")
        .stage(Stage::RmsNorm { eps: 1e-6 })
        .stage(Stage::DualTernaryMatVec { group: 128 })
        .stage(Stage::SiluMul)
        .build()
        .expect("flagship program is valid")
}


/// The v10 program: dual ternary matvec + silu_mul, no norm
/// stage (the graph keeps its RmsNorm op; In-LLM test 1 showed
/// the fused-norm staging is what the incumbent beats). See
/// KEEL.md, "In-LLM test 1".
pub fn dual_silu_program() -> KernelProgram {
    KernelBuilder::new("dual_silu")
        .stage(Stage::DualTernaryMatVec { group: 128 })
        .stage(Stage::SiluMul)
        .build()
        .expect("dual silu program is valid")
}

/// A single dense f32 matvec program (no norm head).
pub fn f32_matvec_program(name: &str) -> KernelProgram {
    KernelBuilder::new(name)
        .stage(Stage::F32MatVec)
        .build()
        .expect("f32 matvec program is valid")
}

/// A grouped-norm + dense f32 matvec program: the chain head for
/// multi-stream residual layouts (each stream RMS-normed with its
/// own gamma slice, then one dense projection over the wide
/// vector).
pub fn grouped_norm_f32_program(name: &str, eps: f32, streams: usize) -> KernelProgram {
    KernelBuilder::new(name)
        .stage(Stage::GroupedRmsNorm { eps, streams })
        .stage(Stage::F32MatVec)
        .build()
        .expect("grouped norm f32 program is valid")
}

// ---------------------------------------------------------------------------
// General graph ops: composites over KernelPrograms.
//
// A matvec chain is a linear pipeline; graph blocks like the
// multi-stream (hyper-connection) mixer are not — they fork (a
// low-rank branch reads the normed input twice) and join (a gated
// mean over streams). Those blocks land here as named, validated,
// parameterized ops whose CPU runners are compositions of the
// KernelPrograms above plus small general epilogues. The op's
// parameters are the arch's config (stream count, low-rank width,
// eps); nothing about a specific model is baked in, so the next
// arch with the same block shape reuses the op by writing its
// descriptor, not by patching the engine.
// ---------------------------------------------------------------------------

fn keel_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn keel_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Gated stream mean, the terminal epilogue of a stream mixer:
/// `y[i] = (1/streams) * sum_s xn[s*seg + i] * sigmoid(gate[s*seg + i])`
/// where `seg = xn.len() / streams`. General to any block that
/// collapses a wide multi-stream vector back to one stream
/// through per-element sigmoid gates.
pub fn stream_gate_mean(xn: &[f32], gate: &[f32], streams: usize) -> Result<Vec<f32>, KeelError> {
    if streams == 0 || xn.len() != gate.len() || xn.is_empty() || xn.len() % streams != 0 {
        return Err(KeelError::ShapeMismatch(format!(
            "stream_gate_mean: xn len {} gate len {} over {streams} streams",
            xn.len(),
            gate.len()
        )));
    }
    let seg = xn.len() / streams;
    let mut y = vec![0f32; seg];
    for s in 0..streams {
        for i in 0..seg {
            y[i] += xn[s * seg + i] * keel_sigmoid(gate[s * seg + i]);
        }
    }
    let scale = 1.0 / streams as f32;
    for v in y.iter_mut() {
        *v *= scale;
    }
    Ok(y)
}

/// Weights for [`HcMixProgram`], all row-major f32 slices over the
/// wide `streams * seg` layout. Two storage forms, one semantics:
/// a merged `down_inject` matrix ([low_rank + streams] rows: the
/// low-rank branch and the per-stream inject logits in one
/// projection) or separate `down` ([low_rank] rows) and optional
/// `inject` ([streams] rows) matrices.
pub struct HcMixWeights<'a> {
    pub norm_w: &'a [f32],
    pub down_inject: Option<&'a [f32]>,
    pub down: Option<&'a [f32]>,
    pub inject: Option<&'a [f32]>,
    pub up: &'a [f32],
}

/// The multi-stream mixer block (hyper-connection mix): grouped
/// RMS norm, a low-rank down projection with a SiLU epilogue, an
/// up projection back to the wide layout, and a sigmoid-gated
/// stream mean. The down projection also emits one inject logit
/// per stream (consumed by [`HcCombineProgram`]) when the block
/// scatters. Parameterized by stream count, low-rank width and
/// eps — the arch supplies them from its config.
#[derive(Debug, Clone, Copy)]
pub struct HcMixProgram {
    pub streams: usize,
    pub low_rank: usize,
    pub eps: f32,
}

impl HcMixProgram {
    pub fn new(streams: usize, low_rank: usize, eps: f32) -> Result<Self, KeelError> {
        if streams == 0 {
            return Err(KeelError::BadGroup(streams));
        }
        if low_rank == 0 {
            return Err(KeelError::ShapeMismatch("hc mix: low_rank must be >= 1".into()));
        }
        if eps <= 0.0 {
            return Err(KeelError::BadEps(eps));
        }
        Ok(Self { streams, low_rank, eps })
    }

    pub fn describe(&self) -> String {
        format!(
            "keel[hc_mix]: grouped_rmsnorm(eps={}, streams={}) -> f32_matvec -> silu/scale split -> f32_matvec -> stream_gate_mean",
            self.eps, self.streams
        )
    }

    /// CPU reference: run the mix over one wide input vector.
    /// Returns (mixed [seg], inject [streams] when the block
    /// scatters). Composed from the substrate's own programs —
    /// the grouped-norm matvec chain for the down projection, a
    /// plain f32 matvec chain for the up projection — so the
    /// differential gate for this op is the same machinery as
    /// every other Keel program.
    pub fn run_cpu(
        &self,
        x: &[f32],
        w: &HcMixWeights,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), KeelError> {
        let (streams, lr) = (self.streams, self.low_rank);
        let wide = w.norm_w.len();
        if wide == 0 || wide % streams != 0 || x.len() != wide {
            return Err(KeelError::ShapeMismatch(format!(
                "hc mix: x len {} vs norm width {wide} over {streams} streams",
                x.len()
            )));
        }
        if w.up.len() != wide * lr {
            return Err(KeelError::ShapeMismatch(format!(
                "hc mix: up len {} != wide*low_rank {}",
                w.up.len(),
                wide * lr
            )));
        }
        let down_prog = grouped_norm_f32_program("hc_mix_down", self.eps, streams);
        let scale = 1.0 / streams as f32;
        let (lo, inject) = if let Some(di) = w.down_inject {
            if di.len() != (lr + streams) * wide {
                return Err(KeelError::ShapeMismatch(format!(
                    "hc mix: down_inject len {} != (low_rank+streams)*wide {}",
                    di.len(),
                    (lr + streams) * wide
                )));
            }
            let li = down_prog.run_cpu_f32(x, Some(w.norm_w), di, lr + streams, wide)?;
            let lo: Vec<f32> = li[..lr].iter().map(|v| keel_silu(v * scale)).collect();
            let inj: Vec<f32> = li[lr..].iter().map(|v| v * scale).collect();
            (lo, Some(inj))
        } else {
            let d = w.down.ok_or(KeelError::MissingInput("down"))?;
            if d.len() != lr * wide {
                return Err(KeelError::ShapeMismatch(format!(
                    "hc mix: down len {} != low_rank*wide {}",
                    d.len(),
                    lr * wide
                )));
            }
            let lo: Vec<f32> = down_prog
                .run_cpu_f32(x, Some(w.norm_w), d, lr, wide)?
                .iter()
                .map(|v| keel_silu(v * scale))
                .collect();
            let inj = match w.inject {
                Some(iw) => {
                    if iw.len() != streams * wide {
                        return Err(KeelError::ShapeMismatch(format!(
                            "hc mix: inject len {} != streams*wide {}",
                            iw.len(),
                            streams * wide
                        )));
                    }
                    Some(
                        down_prog
                            .run_cpu_f32(x, Some(w.norm_w), iw, streams, wide)?
                            .iter()
                            .map(|v| v * scale)
                            .collect::<Vec<f32>>(),
                    )
                }
                None => None,
            };
            (lo, inj)
        };
        let xn = down_prog.run_cpu_norm(x, Some(w.norm_w))?;
        let up_prog = f32_matvec_program("hc_mix_up");
        let gate = up_prog.run_cpu_f32(&lo, None, w.up, wide, lr)?;
        let mixed = stream_gate_mean(&xn, &gate, streams)?;
        Ok((mixed, inject))
    }
}

/// The multi-stream scatter-combine: `res'[s*seg + i] = res[s*seg
/// + i] + out[i] * 2 * sigmoid(inject[s])`. The terminal form of
/// the same op (folding a final block output into the wide
/// residual) is how stream-mixed heads terminate. Parameterized
/// by stream count only.
#[derive(Debug, Clone, Copy)]
pub struct HcCombineProgram {
    pub streams: usize,
}

impl HcCombineProgram {
    pub fn new(streams: usize) -> Result<Self, KeelError> {
        if streams == 0 {
            return Err(KeelError::BadGroup(streams));
        }
        Ok(Self { streams })
    }

    pub fn describe(&self) -> String {
        format!(
            "keel[hc_combine]: scatter_add(out * 2*sigmoid(inject)) over {} streams",
            self.streams
        )
    }

    /// CPU reference: returns the updated wide residual.
    pub fn run_cpu(&self, res: &[f32], out: &[f32], inject: &[f32]) -> Result<Vec<f32>, KeelError> {
        let streams = self.streams;
        if res.is_empty() || res.len() % streams != 0 || inject.len() != streams {
            return Err(KeelError::ShapeMismatch(format!(
                "hc combine: res len {} inject len {} over {streams} streams",
                res.len(),
                inject.len()
            )));
        }
        let seg = res.len() / streams;
        if out.len() != seg {
            return Err(KeelError::ShapeMismatch(format!(
                "hc combine: out len {} != segment width {seg}",
                out.len()
            )));
        }
        let mut y = res.to_vec();
        for s in 0..streams {
            let wgt = 2.0 * keel_sigmoid(inject[s]);
            for i in 0..seg {
                y[s * seg + i] += out[i] * wgt;
            }
        }
        Ok(y)
    }
}

/// Stream-seeded embedding: gather one table row and replicate it
/// across every stream of a wide residual — how multi-stream
/// archs seed their residual at a token. Parameterized by stream
/// count only; the table and row width are call-time shapes.
#[derive(Debug, Clone, Copy)]
pub struct StreamEmbedProgram {
    pub streams: usize,
}

impl StreamEmbedProgram {
    pub fn new(streams: usize) -> Result<Self, KeelError> {
        if streams == 0 {
            return Err(KeelError::BadGroup(streams));
        }
        Ok(Self { streams })
    }

    pub fn describe(&self) -> String {
        format!("keel[stream_embed]: gather row, replicate over {} streams", self.streams)
    }

    /// CPU reference: `table` is row-major [vocab x row_width].
    pub fn run_cpu(&self, table: &[f32], row_width: usize, tok: u32) -> Result<Vec<f32>, KeelError> {
        if row_width == 0 || table.len() % row_width != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "stream embed: table len {} vs row width {row_width}",
                table.len()
            )));
        }
        let start = tok as usize * row_width;
        if start + row_width > table.len() {
            return Err(KeelError::ShapeMismatch(format!(
                "stream embed: token {tok} outside table of {} rows",
                table.len() / row_width
            )));
        }
        let row = &table[start..start + row_width];
        let mut y = Vec::with_capacity(row_width * self.streams);
        for _ in 0..self.streams {
            y.extend_from_slice(row);
        }
        Ok(y)
    }
}

// ---------------------------------------------------------------------------
// MoE block ops: composites over KernelPrograms.
//
// A mixture-of-experts block is not a linear pipeline either: it
// routes (one matvec + a softmax over ALL experts + a top-k
// selection), fans out to per-expert gate/up/down chains, joins
// with renormalized weights, and — in the archs that carry one —
// adds a shared expert under a scalar sigmoid gate of its own.
// Those pieces land here as general epilogues plus one
// parameterized block op. The block's parameters are the arch's
// config (expert count, top-k, expert widths, the renorm weight
// floor); the weight layout (stacked per-expert slabs) is the
// GGUF convention every MoE arch in the tree already uses.
// ---------------------------------------------------------------------------

/// Softmax over the full vector: max-subtracted, sequential-sum
/// normalization — the router epilogue every softmax-gated MoE
/// arch shares (score all experts first, select after).
pub fn softmax_all(x: &[f32]) -> Result<Vec<f32>, KeelError> {
    if x.is_empty() {
        return Err(KeelError::ShapeMismatch("softmax_all: empty input".into()));
    }
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = x.iter().map(|v| (v - mx).exp()).collect();
    let s: f32 = out.iter().sum();
    for v in out.iter_mut() {
        *v /= s;
    }
    Ok(out)
}

/// Top-k selection + renormalization over router probabilities:
/// experts are ordered by descending probability with ties broken
/// by the lower expert index (a total order, so the selection is
/// deterministic on any platform), the selected mass is summed
/// and clamped below at `weight_floor`, and each selected weight
/// is `p / clamped_sum`. Returns (selected indices in selection
/// order, renormalized weights in the same order).
pub fn topk_renorm(
    probs: &[f32],
    k: usize,
    weight_floor: f32,
) -> Result<(Vec<usize>, Vec<f32>), KeelError> {
    if k == 0 || k > probs.len() {
        return Err(KeelError::ShapeMismatch(format!(
            "topk_renorm: k {k} over {} experts",
            probs.len()
        )));
    }
    if !(weight_floor > 0.0) || weight_floor > 1.0 {
        return Err(KeelError::ShapeMismatch(format!(
            "topk_renorm: weight floor {weight_floor} outside (0, 1]"
        )));
    }
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
    let sel = &order[..k];
    let wsum: f32 = sel.iter().map(|&e| probs[e]).sum::<f32>().max(weight_floor);
    let weights: Vec<f32> = sel.iter().map(|&e| probs[e] / wsum).collect();
    Ok((sel.to_vec(), weights))
}

/// The shared-expert gate epilogue: a scalar `sigmoid(w . x)` —
/// one learned gate vector read against the block input, scaling
/// the whole shared expert's contribution.
pub fn shared_gate_epilogue(gate_inp: &[f32], x: &[f32]) -> Result<f32, KeelError> {
    if gate_inp.len() != x.len() || x.is_empty() {
        return Err(KeelError::ShapeMismatch(format!(
            "shared_gate: gate len {} vs x len {}",
            gate_inp.len(),
            x.len()
        )));
    }
    let dot: f32 = gate_inp.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    Ok(keel_sigmoid(dot))
}

/// Weights for [`MoeBlockProgram`], row-major f32. The routed
/// experts are stacked slabs: `gate_exps` / `up_exps` are
/// [expert][expert_ff][hidden], `down_exps` is
/// [expert][hidden][expert_ff]. The shared expert is a single
/// gate/up/down triple plus its gate vector; the four shared
/// slices are all-or-none and must agree with the program's
/// configuration.
pub struct MoeWeights<'a> {
    pub router: &'a [f32],
    pub gate_exps: &'a [f32],
    pub up_exps: &'a [f32],
    pub down_exps: &'a [f32],
    pub gate_shexp: Option<&'a [f32]>,
    pub up_shexp: Option<&'a [f32]>,
    pub down_shexp: Option<&'a [f32]>,
    pub gate_inp_shexp: Option<&'a [f32]>,
}

/// A mixture-of-experts block: router matvec -> softmax over all
/// experts -> top-k renorm (floor-clamped) -> per-expert
/// gate/up/down chains (silu(gate)*up activation) joined under
/// the renormalized weights -> optional shared expert under its
/// scalar sigmoid gate. Parameterized by expert count, top-k,
/// expert feed-forward width, the optional shared width, and the
/// renorm weight floor — the arch supplies them from its config.
#[derive(Debug, Clone, Copy)]
pub struct MoeBlockProgram {
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    pub shared_ff: Option<usize>,
    pub renorm_floor: f32,
}

impl MoeBlockProgram {
    pub fn new(
        experts: usize,
        top_k: usize,
        expert_ff: usize,
        shared_ff: Option<usize>,
        renorm_floor: f32,
    ) -> Result<Self, KeelError> {
        if experts == 0 {
            return Err(KeelError::BadGroup(experts));
        }
        if top_k == 0 || top_k > experts {
            return Err(KeelError::ShapeMismatch(format!(
                "moe block: top_k {top_k} over {experts} experts"
            )));
        }
        if expert_ff == 0 {
            return Err(KeelError::ShapeMismatch(
                "moe block: expert_ff must be >= 1".into(),
            ));
        }
        if let Some(sff) = shared_ff {
            if sff == 0 {
                return Err(KeelError::ShapeMismatch(
                    "moe block: shared_ff must be >= 1 when present".into(),
                ));
            }
        }
        if !(renorm_floor > 0.0) || renorm_floor > 1.0 {
            return Err(KeelError::ShapeMismatch(format!(
                "moe block: renorm floor {renorm_floor} outside (0, 1]"
            )));
        }
        Ok(Self { experts, top_k, expert_ff, shared_ff, renorm_floor })
    }

    pub fn describe(&self) -> String {
        match self.shared_ff {
            Some(sff) => format!(
                "keel[moe_block]: f32_matvec -> softmax_all -> topk_renorm(k={}, floor={}) -> grouped expert chains (ff={}) + shared expert (ff={sff}) under shared_gate_epilogue",
                self.top_k, self.renorm_floor, self.expert_ff
            ),
            None => format!(
                "keel[moe_block]: f32_matvec -> softmax_all -> topk_renorm(k={}, floor={}) -> grouped expert chains (ff={})",
                self.top_k, self.renorm_floor, self.expert_ff
            ),
        }
    }

    /// The routing half of the block, exposed separately because
    /// selection agreement is a gate of its own (and the device
    /// wiring reuses it ahead of the grouped expert GEMM):
    /// returns (selected expert ids in selection order,
    /// renormalized weights, full router probabilities).
    pub fn route(
        &self,
        x: &[f32],
        router_w: &[f32],
    ) -> Result<(Vec<usize>, Vec<f32>, Vec<f32>), KeelError> {
        let hidden = x.len();
        if hidden == 0 || router_w.len() != self.experts * hidden {
            return Err(KeelError::ShapeMismatch(format!(
                "moe route: router len {} vs {} experts x hidden {hidden}",
                router_w.len(),
                self.experts
            )));
        }
        let logits =
            f32_matvec_program("moe_router").run_cpu_f32(x, None, router_w, self.experts, hidden)?;
        let probs = softmax_all(&logits)?;
        let (sel, weights) = topk_renorm(&probs, self.top_k, self.renorm_floor)?;
        Ok((sel, weights, probs))
    }

    /// CPU reference: run the whole block over one input vector.
    /// The per-expert chains run through the substrate's dense
    /// f32 matvec program — the same program class the device
    /// grouped path lowers — so the differential gate for this
    /// op is the same machinery as every other Keel program.
    pub fn run_cpu(&self, x: &[f32], w: &MoeWeights) -> Result<Vec<f32>, KeelError> {
        let hidden = x.len();
        let (ne, eff) = (self.experts, self.expert_ff);
        if hidden == 0 {
            return Err(KeelError::ShapeMismatch("moe block: empty input".into()));
        }
        if w.gate_exps.len() != ne * eff * hidden
            || w.up_exps.len() != ne * eff * hidden
            || w.down_exps.len() != ne * hidden * eff
        {
            return Err(KeelError::ShapeMismatch(format!(
                "moe block: expert slabs gate {} up {} down {} vs {ne} experts x ff {eff} x hidden {hidden}",
                w.gate_exps.len(),
                w.up_exps.len(),
                w.down_exps.len()
            )));
        }
        let shared = match (
            self.shared_ff,
            w.gate_shexp,
            w.up_shexp,
            w.down_shexp,
            w.gate_inp_shexp,
        ) {
            (Some(sff), Some(g), Some(u), Some(d), Some(gi)) => {
                if g.len() != sff * hidden
                    || u.len() != sff * hidden
                    || d.len() != hidden * sff
                    || gi.len() != hidden
                {
                    return Err(KeelError::ShapeMismatch(format!(
                        "moe block: shared slabs gate {} up {} down {} gate_inp {} vs shared ff {sff} x hidden {hidden}",
                        g.len(),
                        u.len(),
                        d.len(),
                        gi.len()
                    )));
                }
                Some((sff, g, u, d, gi))
            }
            (Some(_), ..) => {
                return Err(KeelError::MissingInput(
                    "shared expert weights (program configures a shared expert)",
                ))
            }
            (None, None, None, None, None) => None,
            (None, ..) => {
                return Err(KeelError::ShapeMismatch(
                    "moe block: shared weights supplied but no shared expert configured".into(),
                ))
            }
        };
        let (sel, weights, _probs) = self.route(x, w.router)?;
        let prog = f32_matvec_program("moe_expert");
        let mut out = vec![0f32; hidden];
        for (idx, &e) in sel.iter().enumerate() {
            let g = prog.run_cpu_f32(
                x,
                None,
                &w.gate_exps[e * eff * hidden..(e + 1) * eff * hidden],
                eff,
                hidden,
            )?;
            let u = prog.run_cpu_f32(
                x,
                None,
                &w.up_exps[e * eff * hidden..(e + 1) * eff * hidden],
                eff,
                hidden,
            )?;
            let act: Vec<f32> =
                g.iter().zip(u.iter()).map(|(gv, uv)| keel_silu(*gv) * uv).collect();
            let d = prog.run_cpu_f32(
                &act,
                None,
                &w.down_exps[e * hidden * eff..(e + 1) * hidden * eff],
                hidden,
                eff,
            )?;
            for i in 0..hidden {
                out[i] += weights[idx] * d[i];
            }
        }
        if let Some((sff, gw, uw, dw, gi)) = shared {
            let sp = f32_matvec_program("moe_shared");
            let g = sp.run_cpu_f32(x, None, gw, sff, hidden)?;
            let u = sp.run_cpu_f32(x, None, uw, sff, hidden)?;
            let act: Vec<f32> =
                g.iter().zip(u.iter()).map(|(gv, uv)| keel_silu(*gv) * uv).collect();
            let d = sp.run_cpu_f32(&act, None, dw, hidden, sff)?;
            let sg = shared_gate_epilogue(gi, x)?;
            for i in 0..hidden {
                out[i] += sg * d[i];
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// DeltaNet (gated delta-rule recurrent) block ops.
//
// The recurrent mixer family — causal conv over the merged
// qkv+gate stream, per-head L2 norms, the delta-rule state
// step, and a gated RMS norm over the step output — is lowered
// on device by the MSL family already compiled in core.rs
// (delta_conv_g / delta_norm_qk_g / delta_step_g /
// delta_gnorm_g, written for Qwen3.5). Those kernels carry
// that arch's conventions as constants: GROUPED K-head pairing
// (kh = hv / ratio) in the step, a SiLU output gate in the
// norm, eps = 1e-6 in both norms, conv width 4 in the conv.
// This program is the Keel registration of that family: the
// same four stages as parameterized substrate, so an arch
// whose conventions differ (qwen4exp: TILED pairing
// kh = hv % k_heads, a sigmoid output gate, the config eps)
// selects them as program parameters instead of forking
// kernels. The CPU runner mirrors the f32 oracle's
// accumulation order exactly and is the differential gate;
// the device wiring consumes the same parameter set when it
// lowers to the MSL family, adding the parameterized
// variants the constants above rule out (a pairing select in
// the step, a gate select in the norm, eps as a parameter).
// ---------------------------------------------------------------------------

/// Output-gate nonlinearity of the gated RMS norm that closes
/// a DeltaNet block: SiLU (the Qwen3.5 convention baked into
/// `delta_gnorm_g`) or sigmoid (qwen4exp). The gate is applied
/// per element after the norm, scaled by the norm weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaGate {
    Silu,
    Sigmoid,
}

/// How a v-head selects its K head in the delta-rule step.
/// Tiled: `kh = hv % k_heads` — ggml's gated_delta_net
/// indexing (iq1 = iv1 % neq1), the layout qwen4exp's weights
/// are stored for. Grouped: `kh = hv / (v_heads / k_heads)`
/// — repeat-interleave, the Qwen3.5 MSL step's convention.
/// The two agree only when k_heads == 1 or k_heads ==
/// v_heads; any config with 1 < k_heads < v_heads
/// discriminates them, and picking the wrong one is a silent
/// coherence bug (the 2026-12-05 qwen4exp fix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaPairing {
    Tiled,
    Grouped,
}

/// Softplus in the oracle's numerically stable form
/// (ln(1 + exp(-|x|)) + max(x, 0), linear above 20) — the
/// decay's inner nonlinearity.
fn keel_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + (-x.abs()).exp()).ln() + x.max(0.0)
    }
}

/// Weights for [`DeltaNetProgram`], row-major f32, in the
/// merged-stream layout the GGUF archs store: one projection
/// emits [q | k | v | z] (the gate stream rides the same
/// matrix), the conv is channel-major with tap-contiguous
/// rows (tap 0 = oldest), and beta/alpha are one projection
/// with rows [beta | alpha]. `ssm_a` is stored as
/// -exp(A_log), the file convention.
pub struct DeltaNetWeights<'a> {
    pub qkv_gate: &'a [f32],
    pub conv1d: &'a [f32],
    pub beta_alpha: &'a [f32],
    pub ssm_a: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm: &'a [f32],
    pub out: &'a [f32],
}

/// The intermediates of one [`DeltaNetProgram`] step,
/// exposed because the block's differential gate compares at
/// the coherence bisection points (conv out, normed q/k,
/// post-step state, gated-norm out), not just at the output.
pub struct DeltaIntermediates {
    /// Post-SiLU conv stream [conv_dim].
    pub conv: Vec<f32>,
    /// L2-normalized q stream [key_dim] (per K head).
    pub qn: Vec<f32>,
    /// L2-normalized k stream [key_dim] (per K head).
    pub kn: Vec<f32>,
    /// Per-v-head decay g = exp(softplus(alpha + dt_bias) * ssm_a).
    pub g: Vec<f32>,
    /// Per-v-head delta weight beta = sigmoid(beta logit).
    pub beta: Vec<f32>,
    /// Step output before the gated norm [value_dim].
    pub y: Vec<f32>,
    /// Gated-norm output [value_dim].
    pub yg: Vec<f32>,
    /// Block output [hidden].
    pub out: Vec<f32>,
}

/// One recurrent layer's state in the Keel arena: the conv
/// history (conv_kernel - 1 past qkv vectors, oldest first)
/// and the delta-rule state [v_heads][head_dim][head_dim],
/// both f32 — the CPU driver's exact shapes.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaState {
    pub conv_hist: Vec<Vec<f32>>,
    pub s: Vec<f32>,
}

impl DeltaState {
    pub fn new(conv_kernel: usize, conv_dim: usize, state_len: usize) -> Self {
        Self {
            conv_hist: vec![vec![0f32; conv_dim]; conv_kernel.saturating_sub(1)],
            s: vec![0f32; state_len],
        }
    }

    /// Back to the zero state a fresh sequence starts from.
    pub fn reset(&mut self) {
        for h in &mut self.conv_hist {
            h.iter_mut().for_each(|v| *v = 0.0);
        }
        self.s.iter_mut().for_each(|v| *v = 0.0);
    }

    /// f32 byte footprint (history + state).
    pub fn bytes(&self) -> u64 {
        let hist: usize = self.conv_hist.iter().map(|r| r.len()).sum();
        (hist + self.s.len()) as u64 * std::mem::size_of::<f32>() as u64
    }
}

/// The Keel-managed recurrent-state arena: one [`DeltaState`]
/// slot per recurrent layer of an arch, allocated from the
/// block program's shape parameters. Reset returns every
/// slot to the zero state. Snapshot/restore is the prefix
/// contract: recurrent state cannot be rewound by position,
/// so prefix reuse restores the snapshot taken at the
/// prefix's end — the state the engine's reset+replay path
/// materializes, without the replay.
#[derive(Debug, Clone)]
pub struct DeltaStateArena {
    pub layers: Vec<DeltaState>,
    conv_dim: usize,
    state_len: usize,
}

impl DeltaStateArena {
    pub fn new(program: &DeltaNetProgram, layers: usize) -> Self {
        Self {
            layers: (0..layers)
                .map(|_| {
                    DeltaState::new(
                        program.conv_kernel,
                        program.conv_dim(),
                        program.state_len(),
                    )
                })
                .collect(),
            conv_dim: program.conv_dim(),
            state_len: program.state_len(),
        }
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
    }

    /// Deep copy of every slot, for prefix reuse.
    pub fn snapshot(&self) -> Vec<DeltaState> {
        self.layers.clone()
    }

    /// Restore a snapshot taken from an arena of the same
    /// shape; a shape disagreement is a loud error, never a
    /// silent partial restore.
    pub fn restore(&mut self, snap: &[DeltaState]) -> Result<(), KeelError> {
        if snap.len() != self.layers.len() {
            return Err(KeelError::ShapeMismatch(format!(
                "delta arena restore: {} slots vs {} layers",
                snap.len(),
                self.layers.len()
            )));
        }
        for (dst, src) in self.layers.iter_mut().zip(snap.iter()) {
            if src.s.len() != self.state_len
                || src.conv_hist.len() != dst.conv_hist.len()
                || src.conv_hist.iter().any(|r| r.len() != self.conv_dim)
            {
                return Err(KeelError::ShapeMismatch(
                    "delta arena restore: slot shape mismatch".into(),
                ));
            }
            dst.conv_hist.clone_from(&src.conv_hist);
            dst.s.clone_from(&src.s);
        }
        Ok(())
    }

    /// Total f32 byte footprint of every slot.
    pub fn total_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.bytes()).sum()
    }
}

/// A gated DeltaNet block: merged qkv+gate projection ->
/// causal conv + SiLU -> per-head L2 norms -> the delta-rule
/// step (state decay, rank-1 delta update, state read) ->
/// gated RMS norm -> output projection. Parameterized by
/// head geometry (head_dim, K heads, v heads), conv width,
/// eps, the output-gate nonlinearity, and the K-head
/// pairing — the arch supplies them from its config and its
/// family's conventions.
#[derive(Debug, Clone, Copy)]
pub struct DeltaNetProgram {
    pub head_dim: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub conv_kernel: usize,
    pub eps: f32,
    pub gate: DeltaGate,
    pub pairing: DeltaPairing,
}

impl DeltaNetProgram {
    pub fn new(
        head_dim: usize,
        k_heads: usize,
        v_heads: usize,
        conv_kernel: usize,
        eps: f32,
        gate: DeltaGate,
        pairing: DeltaPairing,
    ) -> Result<Self, KeelError> {
        if head_dim == 0 {
            return Err(KeelError::ShapeMismatch(
                "delta net: head_dim must be >= 1".into(),
            ));
        }
        if k_heads == 0 {
            return Err(KeelError::BadGroup(k_heads));
        }
        if v_heads == 0 {
            return Err(KeelError::BadGroup(v_heads));
        }
        if conv_kernel == 0 {
            return Err(KeelError::ShapeMismatch(
                "delta net: conv_kernel must be >= 1".into(),
            ));
        }
        if eps <= 0.0 {
            return Err(KeelError::BadEps(eps));
        }
        if pairing == DeltaPairing::Grouped && v_heads % k_heads != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "delta net: grouped pairing needs v_heads {v_heads} divisible by k_heads {k_heads}"
            )));
        }
        Ok(Self { head_dim, k_heads, v_heads, conv_kernel, eps, gate, pairing })
    }

    pub fn key_dim(&self) -> usize {
        self.head_dim * self.k_heads
    }

    pub fn value_dim(&self) -> usize {
        self.head_dim * self.v_heads
    }

    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Delta-rule state length per layer (v_heads x head_dim^2).
    pub fn state_len(&self) -> usize {
        self.v_heads * self.head_dim * self.head_dim
    }

    /// The K head a v-head reads, under the program's pairing.
    pub fn k_head(&self, hv: usize) -> usize {
        match self.pairing {
            DeltaPairing::Tiled => hv % self.k_heads,
            DeltaPairing::Grouped => hv / (self.v_heads / self.k_heads),
        }
    }

    pub fn describe(&self) -> String {
        let (pairing, gate) = match (self.pairing, self.gate) {
            (DeltaPairing::Tiled, DeltaGate::Sigmoid) => ("tiled", "sigmoid"),
            (DeltaPairing::Tiled, DeltaGate::Silu) => ("tiled", "silu"),
            (DeltaPairing::Grouped, DeltaGate::Sigmoid) => ("grouped", "sigmoid"),
            (DeltaPairing::Grouped, DeltaGate::Silu) => ("grouped", "silu"),
        };
        format!(
            "keel[delta_net]: f32_matvec(qkv_gate) -> delta_conv_g(k={}) -> delta_norm_qk_g(eps={}) -> delta_step_g(pairing={pairing}) -> delta_gnorm_g(gate={gate}) -> f32_matvec(out)",
            self.conv_kernel, self.eps
        )
    }

    /// CPU reference: run one token through the block. `state`
    /// is the layer's arena slot, read and updated in place
    /// (conv history shifted, delta state stepped). Mirrors
    /// the f32 oracle's loop order exactly, so the
    /// differential gate can demand bitwise agreement.
    pub fn run_cpu(
        &self,
        x: &[f32],
        w: &DeltaNetWeights,
        state: &mut DeltaState,
    ) -> Result<DeltaIntermediates, KeelError> {
        let (d, nk, nv, kern) = (self.head_dim, self.k_heads, self.v_heads, self.conv_kernel);
        let (kd, vd) = (self.key_dim(), self.value_dim());
        let conv_dim = self.conv_dim();
        let hidden = x.len();
        if hidden == 0 {
            return Err(KeelError::ShapeMismatch("delta net: empty input".into()));
        }
        if w.qkv_gate.len() != (conv_dim + vd) * hidden
            || w.conv1d.len() != conv_dim * kern
            || w.beta_alpha.len() != 2 * nv * hidden
            || w.ssm_a.len() != nv
            || w.dt_bias.len() != nv
            || w.norm.len() != d
            || w.out.len() != hidden * vd
        {
            return Err(KeelError::ShapeMismatch(format!(
                "delta net: weights qkv_gate {} conv1d {} beta_alpha {} ssm_a {} dt_bias {} norm {} out {} vs conv_dim {conv_dim} value_dim {vd} hidden {hidden}",
                w.qkv_gate.len(),
                w.conv1d.len(),
                w.beta_alpha.len(),
                w.ssm_a.len(),
                w.dt_bias.len(),
                w.norm.len(),
                w.out.len()
            )));
        }
        if state.s.len() != self.state_len()
            || state.conv_hist.len() != kern - 1
            || state.conv_hist.iter().any(|r| r.len() != conv_dim)
        {
            return Err(KeelError::ShapeMismatch(format!(
                "delta net: state s {} hist {} rows vs state_len {} hist {} rows of {conv_dim}",
                state.s.len(),
                state.conv_hist.len(),
                self.state_len(),
                kern - 1
            )));
        }

        let qkvz = f32_matvec_program("delta_qkv_gate")
            .run_cpu_f32(x, None, w.qkv_gate, conv_dim + vd, hidden)?;
        let (qkv, z) = qkvz.split_at(conv_dim);
        let ba = f32_matvec_program("delta_beta_alpha")
            .run_cpu_f32(x, None, w.beta_alpha, 2 * nv, hidden)?;

        // Causal conv over the [q|k|v] stream (history taps
        // oldest-first, current tap last), then SiLU; the raw
        // stream shifts into the history.
        let mut conv = vec![0f32; conv_dim];
        for c in 0..conv_dim {
            let mut acc = w.conv1d[c * kern + (kern - 1)] * qkv[c];
            for (j, hist) in state.conv_hist.iter().enumerate() {
                acc += w.conv1d[c * kern + j] * hist[c];
            }
            conv[c] = keel_silu(acc);
        }
        if kern > 1 {
            state.conv_hist.push(qkv.to_vec());
            state.conv_hist.remove(0);
        }

        let mut qn = vec![0f32; kd];
        let mut kn = vec![0f32; kd];
        let mut g = vec![0f32; nv];
        let mut beta = vec![0f32; nv];
        let mut y = vec![0f32; vd];
        let st = &mut state.s;
        for hv in 0..nv {
            let kh = self.k_head(hv);
            let q = &conv[kh * d..(kh + 1) * d];
            let k = &conv[kd + kh * d..kd + (kh + 1) * d];
            let v = &conv[2 * kd + hv * d..2 * kd + (hv + 1) * d];
            // L2 norms, eps inside the sqrt of the sum of squares.
            let qinv = 1.0 / (q.iter().map(|x| x * x).sum::<f32>() + self.eps).sqrt();
            for i in 0..d {
                qn[kh * d + i] = q[i] * qinv;
            }
            let kinv = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + self.eps).sqrt();
            for i in 0..d {
                kn[kh * d + i] = k[i] * kinv;
            }
            let gh = (keel_softplus(ba[nv + hv] + w.dt_bias[hv]) * w.ssm_a[hv]).exp();
            let bh = keel_sigmoid(ba[hv]);
            g[hv] = gh;
            beta[hv] = bh;
            let qh = &qn[kh * d..(kh + 1) * d];
            let khv = &kn[kh * d..(kh + 1) * d];
            let base = hv * d * d;
            // S *= g; delta = (v - S k) * beta; S += delta (x) k; y = S q / sqrt(d)
            for dv in 0..d {
                let mut dot = 0f32;
                for dk in 0..d {
                    let idx = base + dv * d + dk;
                    st[idx] *= gh;
                    dot += st[idx] * khv[dk];
                }
                let delta = (v[dv] - dot) * bh;
                for dk in 0..d {
                    st[base + dv * d + dk] += khv[dk] * delta;
                }
            }
            let scale = 1.0 / (d as f32).sqrt();
            for dv in 0..d {
                let mut acc = 0f32;
                for dk in 0..d {
                    acc += st[base + dv * d + dk] * qh[dk];
                }
                y[hv * d + dv] = acc * scale;
            }
        }

        // Gated RMS norm over each v-head segment; the gate
        // nonlinearity is the program's parameter.
        let mut yg = vec![0f32; vd];
        for hv in 0..nv {
            let seg = &y[hv * d..(hv + 1) * d];
            let ms = seg.iter().map(|x| x * x).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + self.eps).sqrt();
            for i in 0..d {
                let gv = z[hv * d + i];
                let gate = match self.gate {
                    DeltaGate::Sigmoid => keel_sigmoid(gv),
                    DeltaGate::Silu => keel_silu(gv),
                };
                yg[hv * d + i] = seg[i] * inv * w.norm[i] * gate;
            }
        }

        let out = f32_matvec_program("delta_out")
            .run_cpu_f32(&yg, None, w.out, hidden, vd)?;
        Ok(DeltaIntermediates { conv, qn, kn, g, beta, y, yg, out })
    }
}

// ---------------------------------------------------------------------------
// Attention + lightning-indexer + PLE ops: composites over
// KernelPrograms.
//
// A full-attention block is a stateful sequence op, not a
// pipeline: projections fork into a KV cache, a sparse arch's
// indexer pools/scores/selects over that cache, and the core
// attends over the selected positions before a per-element
// output gate closes the block. The PLE injection is a fork
// too: a host-gathered per-layer embedding is projected three
// ways, gated against the residual, and convolved with a
// per-channel history before it joins the wide stream. Those
// blocks land here as parameterized ops with cache/state
// structs, in the same style as the DeltaNet arena: the op's
// parameters are the arch's config (head geometry, rope width,
// block size, top-k, conv width, dilation); nothing about a
// specific model is baked in.
// ---------------------------------------------------------------------------

/// RMS norm with a gamma vector, in the oracle's exact form:
/// mean square over the vector, `x * (1/sqrt(ms + eps)) * gamma`,
/// sequential accumulation. The per-head norm epilogue of the
/// attention projections and the indexer.
fn keel_rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(gamma.iter()).map(|(v, g)| v * inv * g).collect()
}

/// NEOX rotate-half rotary embedding over the first `dim`
/// components, in place — the partial-rotary form: components
/// at and beyond `dim` are untouched. `inv_freq` carries the
/// per-pair inverse frequencies (dim/2 of them).
fn keel_rope_neox(x: &mut [f32], pos: usize, dim: usize, inv_freq: &[f32]) {
    let half = dim / 2;
    for i in 0..half {
        let ang = pos as f32 * inv_freq[i];
        let (c, s) = (ang.cos(), ang.sin());
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Which positions a full-attention step attends over. Dense
/// is the correctness-first fallback (every cached position);
/// Sparse is the lightning-indexer selection (top blocks +
/// the incomplete tail). The mode is a program parameter —
/// the fallback is selected by config, never hardwired, and
/// the two modes share everything except the keep set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnSelection {
    Dense,
    Sparse,
}

/// Weights for [`LightningIndexerProgram`], row-major f32:
/// the query/key projections and their per-head norm gammas.
pub struct IndexerWeights<'a> {
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
}

/// The lightning indexer: the sparse-selection half of a
/// sparse-attention block. Raw per-position keys are mean-
/// pooled over fixed blocks of `block` positions; each pooled
/// key is RMS-normed and roped at its block's first position.
/// A step's query (projected, normed, roped at the current
/// position) scores every completed block by the per-head
/// ReLU dot sum, scaled by 1/sqrt(dim); selection keeps the
/// top `top_k / block` blocks (ties broken by the lower block
/// index — a total order) plus the incomplete tail, always.
/// Stateless: the raw keys and pooled blocks live in the
/// attention cache; the program is the math. Parameterized by
/// head count, key dim, rope width, block size, top-k and
/// eps — the arch supplies them from its config.
#[derive(Debug, Clone, Copy)]
pub struct LightningIndexerProgram {
    pub heads: usize,
    pub dim: usize,
    pub rope_dim: usize,
    pub block: usize,
    pub top_k: usize,
    pub eps: f32,
}

impl LightningIndexerProgram {
    pub fn new(
        heads: usize,
        dim: usize,
        rope_dim: usize,
        block: usize,
        top_k: usize,
        eps: f32,
    ) -> Result<Self, KeelError> {
        if heads == 0 {
            return Err(KeelError::BadGroup(heads));
        }
        if dim == 0 {
            return Err(KeelError::ShapeMismatch("indexer: dim must be >= 1".into()));
        }
        if rope_dim == 0 || rope_dim > dim || rope_dim % 2 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "indexer: rope_dim {rope_dim} must be even, >= 2 and <= dim {dim}"
            )));
        }
        if block == 0 {
            return Err(KeelError::ShapeMismatch("indexer: block must be >= 1".into()));
        }
        if top_k == 0 {
            return Err(KeelError::ShapeMismatch("indexer: top_k must be >= 1".into()));
        }
        if eps <= 0.0 {
            return Err(KeelError::BadEps(eps));
        }
        Ok(Self { heads, dim, rope_dim, block, top_k, eps })
    }

    /// Blocks a step may select: the position budget divided
    /// by the block size (the arch's top-k is in positions).
    pub fn block_budget(&self) -> usize {
        self.top_k / self.block
    }

    pub fn describe(&self) -> String {
        format!(
            "keel[lightning_indexer]: mean_pool(block={}) -> rms_norm(eps={}) -> rope_neox({}) ; score = sum_h relu(q.k)/sqrt({}) ; select top {} blocks + tail",
            self.block, self.eps, self.rope_dim, self.dim, self.block_budget()
        )
    }

    /// Pool one completed block: `rows` are the block's raw
    /// keys in position order (exactly `block` of them). The
    /// mean divides each addend by the block size as it
    /// accumulates; the pooled key is then RMS-normed and
    /// roped at `block_start` (the block's first position).
    pub fn pool(
        &self,
        rows: &[Vec<f32>],
        block_start: usize,
        gamma: &[f32],
        inv_freq: &[f32],
    ) -> Result<Vec<f32>, KeelError> {
        if rows.len() != self.block {
            return Err(KeelError::ShapeMismatch(format!(
                "indexer pool: {} rows vs block {}",
                rows.len(),
                self.block
            )));
        }
        if gamma.len() != self.dim || inv_freq.len() < self.rope_dim / 2 {
            return Err(KeelError::ShapeMismatch(format!(
                "indexer pool: gamma {} inv_freq {} vs dim {} rope_dim {}",
                gamma.len(),
                inv_freq.len(),
                self.dim,
                self.rope_dim
            )));
        }
        let mut pooled = vec![0f32; self.dim];
        for row in rows {
            if row.len() != self.dim {
                return Err(KeelError::ShapeMismatch(format!(
                    "indexer pool: row len {} vs dim {}",
                    row.len(),
                    self.dim
                )));
            }
            for i in 0..self.dim {
                pooled[i] += row[i] / self.block as f32;
            }
        }
        let mut pooled = keel_rms_norm(&pooled, gamma, self.eps);
        keel_rope_neox(&mut pooled, block_start, self.rope_dim, inv_freq);
        Ok(pooled)
    }

    /// This step's indexer query: project, per-head RMS norm,
    /// rope at the current position.
    pub fn query(
        &self,
        x: &[f32],
        w: &IndexerWeights,
        pos: usize,
        inv_freq: &[f32],
    ) -> Result<Vec<f32>, KeelError> {
        let hidden = x.len();
        if hidden == 0
            || w.q_proj.len() != self.heads * self.dim * hidden
            || w.q_norm.len() != self.dim
            || inv_freq.len() < self.rope_dim / 2
        {
            return Err(KeelError::ShapeMismatch(format!(
                "indexer query: q_proj {} q_norm {} inv_freq {} vs heads {} dim {} hidden {hidden}",
                w.q_proj.len(),
                w.q_norm.len(),
                inv_freq.len(),
                self.heads,
                self.dim
            )));
        }
        let mut qi = f32_matvec_program("indexer_q")
            .run_cpu_f32(x, None, w.q_proj, self.heads * self.dim, hidden)?;
        for h in 0..self.heads {
            let seg = keel_rms_norm(&qi[h * self.dim..(h + 1) * self.dim], w.q_norm, self.eps);
            qi[h * self.dim..(h + 1) * self.dim].copy_from_slice(&seg);
            keel_rope_neox(&mut qi[h * self.dim..(h + 1) * self.dim], pos, self.rope_dim, inv_freq);
        }
        Ok(qi)
    }

    /// Block scores, in block order: per block, the sum over
    /// heads of the ReLU'd query·pool dot, scaled by
    /// 1/sqrt(dim).
    pub fn scores(&self, qi: &[f32], pools: &[Vec<f32>]) -> Result<Vec<f32>, KeelError> {
        if qi.len() != self.heads * self.dim {
            return Err(KeelError::ShapeMismatch(format!(
                "indexer scores: query len {} vs heads*dim {}",
                qi.len(),
                self.heads * self.dim
            )));
        }
        let mut out = Vec::with_capacity(pools.len());
        for pool in pools {
            if pool.len() != self.dim {
                return Err(KeelError::ShapeMismatch(format!(
                    "indexer scores: pool len {} vs dim {}",
                    pool.len(),
                    self.dim
                )));
            }
            let mut sc = 0f32;
            for h in 0..self.heads {
                let mut dot = 0f32;
                for i in 0..self.dim {
                    dot += qi[h * self.dim + i] * pool[i];
                }
                sc += dot.max(0.0);
            }
            // A division, not a reciprocal multiply — the
            // oracle divides, and the two differ by an ulp.
            out.push(sc / (self.dim as f32).sqrt());
        }
        Ok(out)
    }

    /// The keep set for a step at `pos`: the top-scoring
    /// completed blocks' positions (descending score, ties by
    /// lower block index), plus every position of the
    /// incomplete tail, sorted ascending. `scores` are the
    /// completed blocks' scores in block order.
    pub fn select(&self, scores: &[f32], pos: usize) -> Vec<usize> {
        let nb = scores.len();
        let mut ranked: Vec<(f32, usize)> =
            scores.iter().enumerate().map(|(b, &s)| (s, b)).collect();
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let n_top = nb.min(self.block_budget());
        let mut keep: Vec<usize> = Vec::new();
        for &(_, b) in ranked.iter().take(n_top) {
            keep.extend(b * self.block..(b + 1) * self.block);
        }
        keep.extend(nb * self.block..=pos);
        keep.sort_unstable();
        keep
    }
}

/// One attention layer's cache in the Keel arena: the roped
/// keys and the values per position, plus — for sparse archs —
/// the indexer's raw keys per position and pooled keys per
/// completed block. The CPU driver's exact shapes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AttnCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub idx_raw: Vec<Vec<f32>>,
    pub idx_pool: Vec<Vec<f32>>,
}

impl AttnCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Back to the empty cache a fresh sequence starts from.
    pub fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.idx_raw.clear();
        self.idx_pool.clear();
    }

    /// Positions cached so far.
    pub fn positions(&self) -> usize {
        self.k.len()
    }
}

/// The Keel-managed attention-cache arena: one [`AttnCache`]
/// slot per attention layer of an arch. Snapshot/restore is
/// the prefix contract, as with the recurrent arena: KV
/// state is append-only, so a prefix restore truncates the
/// slots back to the snapshot's lengths — the state the
/// engine's reset+replay path materializes, without the
/// replay.
#[derive(Debug, Clone)]
pub struct AttnCacheArena {
    pub layers: Vec<AttnCache>,
}

impl AttnCacheArena {
    pub fn new(layers: usize) -> Self {
        Self { layers: (0..layers).map(|_| AttnCache::new()).collect() }
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
    }

    /// Deep copy of every slot, for prefix reuse.
    pub fn snapshot(&self) -> Vec<AttnCache> {
        self.layers.clone()
    }

    /// Restore a snapshot taken from an arena with the same
    /// slot count; a count disagreement is a loud error.
    pub fn restore(&mut self, snap: &[AttnCache]) -> Result<(), KeelError> {
        if snap.len() != self.layers.len() {
            return Err(KeelError::ShapeMismatch(format!(
                "attn arena restore: {} slots vs {} layers",
                snap.len(),
                self.layers.len()
            )));
        }
        for (dst, src) in self.layers.iter_mut().zip(snap.iter()) {
            dst.clone_from(src);
        }
        Ok(())
    }
}

/// Weights for [`FullAttnProgram`], row-major f32: the fused
/// q+gate projection ([q | gate] interleaved per head), the
/// k/v projections, the per-head norm gammas, the output
/// projection, and — for sparse archs — the indexer's
/// weights.
pub struct AttnWeights<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub out: &'a [f32],
    pub indexer: Option<IndexerWeights<'a>>,
}

/// The intermediates of one [`FullAttnProgram`] step,
/// exposed because the block's differential gate compares at
/// the surfaces where selection and gating happen (normed +
/// roped q/k, the indexer scores, the keep set, the gated
/// pre-projection vector), not just at the output.
pub struct AttnIntermediates {
    /// Normed + roped queries [heads * head_dim].
    pub q: Vec<f32>,
    /// Normed + roped keys of the current position [kv_heads * head_dim].
    pub k: Vec<f32>,
    /// Values of the current position [kv_heads * head_dim].
    pub v: Vec<f32>,
    /// The per-element output gate [heads * head_dim].
    pub gate: Vec<f32>,
    /// Indexer block scores in block order (sparse mode only).
    pub scores: Option<Vec<f32>>,
    /// Positions attended over, ascending.
    pub keep: Vec<usize>,
    /// Attention output after the sigmoid gate, before the
    /// output projection [heads * head_dim].
    pub mixed: Vec<f32>,
    /// Block output [hidden].
    pub out: Vec<f32>,
}

/// A full-attention block (one decode step): fused q+gate
/// projection -> per-head RMS norm + partial NEOX rope on
/// q/k -> KV cache append -> position selection (dense, or
/// the lightning indexer's sparse keep set) -> grouped-query
/// attention with a max-subtracted softmax -> per-element
/// sigmoid output gate -> output projection. Parameterized
/// by head geometry (heads, kv_heads, head_dim), rope width,
/// eps, and the selection mode — the arch supplies them from
/// its config; the KV/indexer state lives in the caller's
/// [`AttnCache`] slot.
#[derive(Debug, Clone, Copy)]
pub struct FullAttnProgram {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub eps: f32,
    pub selection: AttnSelection,
}

impl FullAttnProgram {
    pub fn new(
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        eps: f32,
        selection: AttnSelection,
    ) -> Result<Self, KeelError> {
        if heads == 0 {
            return Err(KeelError::BadGroup(heads));
        }
        if kv_heads == 0 {
            return Err(KeelError::BadGroup(kv_heads));
        }
        if heads % kv_heads != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "full attn: heads {heads} not divisible by kv_heads {kv_heads}"
            )));
        }
        if head_dim == 0 {
            return Err(KeelError::ShapeMismatch("full attn: head_dim must be >= 1".into()));
        }
        if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(KeelError::ShapeMismatch(format!(
                "full attn: rope_dim {rope_dim} must be even, >= 2 and <= head_dim {head_dim}"
            )));
        }
        if eps <= 0.0 {
            return Err(KeelError::BadEps(eps));
        }
        Ok(Self { heads, kv_heads, head_dim, rope_dim, eps, selection })
    }

    pub fn describe(&self) -> String {
        let sel = match self.selection {
            AttnSelection::Dense => "dense(all positions)",
            AttnSelection::Sparse => "sparse(lightning indexer)",
        };
        format!(
            "keel[full_attn]: f32_matvec(q|gate) -> rms_norm(eps={}) + rope_neox({}) -> kv append -> select[{sel}] -> gqa softmax -> sigmoid gate -> f32_matvec(out)",
            self.eps, self.rope_dim
        )
    }

    /// CPU reference: run one decode step at position `pos`.
    /// `cache` is the layer's arena slot and must hold exactly
    /// `pos` past positions on entry (the lockstep contract
    /// the differential gate steps under); it is appended to
    /// in place. Mirrors the f32 oracle's loop order exactly,
    /// so the gate can demand bitwise agreement.
    pub fn run_cpu(
        &self,
        x: &[f32],
        w: &AttnWeights,
        indexer: Option<&LightningIndexerProgram>,
        inv_freq: &[f32],
        cache: &mut AttnCache,
        pos: usize,
    ) -> Result<AttnIntermediates, KeelError> {
        let (nh, nkv, hd) = (self.heads, self.kv_heads, self.head_dim);
        let hidden = x.len();
        if hidden == 0
            || w.q.len() != nh * 2 * hd * hidden
            || w.k.len() != nkv * hd * hidden
            || w.v.len() != nkv * hd * hidden
            || w.q_norm.len() != hd
            || w.k_norm.len() != hd
            || w.out.len() != hidden * nh * hd
            || inv_freq.len() < self.rope_dim / 2
        {
            return Err(KeelError::ShapeMismatch(format!(
                "full attn: weights q {} k {} v {} q_norm {} k_norm {} out {} inv_freq {} vs heads {nh} kv_heads {nkv} head_dim {hd} hidden {hidden}",
                w.q.len(),
                w.k.len(),
                w.v.len(),
                w.q_norm.len(),
                w.k_norm.len(),
                w.out.len(),
                inv_freq.len()
            )));
        }
        if cache.positions() != pos {
            return Err(KeelError::ShapeMismatch(format!(
                "full attn: cache holds {} positions at step pos {pos} (lockstep contract)",
                cache.positions()
            )));
        }

        let qf = f32_matvec_program("attn_q_gate")
            .run_cpu_f32(x, None, w.q, nh * 2 * hd, hidden)?;
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for h in 0..nh {
            let src = &qf[h * 2 * hd..(h + 1) * 2 * hd];
            q[h * hd..(h + 1) * hd].copy_from_slice(&src[..hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        }
        for h in 0..nh {
            let n = keel_rms_norm(&q[h * hd..(h + 1) * hd], w.q_norm, self.eps);
            q[h * hd..(h + 1) * hd].copy_from_slice(&n);
            keel_rope_neox(&mut q[h * hd..(h + 1) * hd], pos, self.rope_dim, inv_freq);
        }
        let mut k = f32_matvec_program("attn_k").run_cpu_f32(x, None, w.k, nkv * hd, hidden)?;
        for h in 0..nkv {
            let n = keel_rms_norm(&k[h * hd..(h + 1) * hd], w.k_norm, self.eps);
            k[h * hd..(h + 1) * hd].copy_from_slice(&n);
            keel_rope_neox(&mut k[h * hd..(h + 1) * hd], pos, self.rope_dim, inv_freq);
        }
        let v = f32_matvec_program("attn_v").run_cpu_f32(x, None, w.v, nkv * hd, hidden)?;
        cache.k.push(k.clone());
        cache.v.push(v.clone());

        let (scores, keep) = match self.selection {
            AttnSelection::Dense => (None, (0..=pos).collect::<Vec<usize>>()),
            AttnSelection::Sparse => {
                let idx = indexer.ok_or(KeelError::MissingInput("indexer program"))?;
                let iw = w.indexer.as_ref().ok_or(KeelError::MissingInput("indexer weights"))?;
                if iw.k_proj.len() != idx.dim * hidden {
                    return Err(KeelError::ShapeMismatch(format!(
                        "full attn: indexer k_proj {} vs dim {} hidden {hidden}",
                        iw.k_proj.len(),
                        idx.dim
                    )));
                }
                let raw = f32_matvec_program("indexer_k")
                    .run_cpu_f32(x, None, iw.k_proj, idx.dim, hidden)?;
                cache.idx_raw.push(raw);
                if (pos + 1) % idx.block == 0 {
                    let b = pos / idx.block;
                    let rows: Vec<Vec<f32>> =
                        cache.idx_raw[b * idx.block..(b + 1) * idx.block].to_vec();
                    let pooled = idx.pool(&rows, b * idx.block, iw.k_norm, inv_freq)?;
                    cache.idx_pool.push(pooled);
                }
                let qi = idx.query(x, iw, pos, inv_freq)?;
                let scores = idx.scores(&qi, &cache.idx_pool)?;
                let keep = idx.select(&scores, pos);
                (Some(scores), keep)
            }
        };

        let grp = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut mixed = vec![0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / grp;
            let mut sc = Vec::with_capacity(keep.len());
            let mut mx = f32::NEG_INFINITY;
            for &t in &keep {
                let kt = &cache.k[t][kvh * hd..(kvh + 1) * hd];
                let mut dot = 0f32;
                for i in 0..hd {
                    dot += q[h * hd + i] * kt[i];
                }
                let s = dot * scale;
                mx = mx.max(s);
                sc.push(s);
            }
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for (j, &t) in keep.iter().enumerate() {
                let wgt = sc[j] / sum;
                let vt = &cache.v[t][kvh * hd..(kvh + 1) * hd];
                for i in 0..hd {
                    mixed[h * hd + i] += wgt * vt[i];
                }
            }
            for i in 0..hd {
                mixed[h * hd + i] *= keel_sigmoid(gate[h * hd + i]);
            }
        }
        let out = f32_matvec_program("attn_out")
            .run_cpu_f32(&mixed, None, w.out, hidden, nh * hd)?;
        Ok(AttnIntermediates { q, k, v, gate, scores, keep, mixed, out })
    }
}

/// Weights for [`PleInjectProgram`], row-major f32: the key /
/// value projections over the gathered per-layer embedding,
/// the three grouped-norm gammas (key, query, conv), and the
/// channel-major depthwise conv ([wide][kernel], tap-
/// contiguous).
pub struct PleWeights<'a> {
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv1d: &'a [f32],
}

/// The intermediates of one [`PleInjectProgram`] step: the
/// gated vector and its conv correction are what the block
/// adds to the wide residual, and both are gate surfaces.
pub struct PleIntermediates {
    /// Grouped-normed key projection [wide].
    pub key: Vec<f32>,
    /// Grouped-normed residual (the query) [wide].
    pub query: Vec<f32>,
    /// Value projection [hidden].
    pub value: Vec<f32>,
    /// The per-stream gated value, broadcast over streams [wide].
    pub gated: Vec<f32>,
    /// Grouped-normed gated vector (the conv's input) [wide].
    pub normed: Vec<f32>,
    /// The conv correction [wide].
    pub conv: Vec<f32>,
    /// The wide residual after the injection [wide].
    pub res_out: Vec<f32>,
}

/// One PLE layer's conv history in the Keel arena: the past
/// normed rows (oldest first) the dilated depthwise conv
/// reads. The row count is managed by the program exactly as
/// the oracle manages it (zero-padded to the history length
/// on first use, then a rolling window).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PleConvState {
    pub hist: Vec<Vec<f32>>,
}

impl PleConvState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Back to the empty history a fresh sequence starts from.
    pub fn reset(&mut self) {
        self.hist.clear();
    }
}

/// A per-layer-embedding (PLE) injection block: the gathered
/// embedding (host-side trigram-hash rows, dequantized — the
/// gather is the host's, shared with the oracle) is projected
/// to a key and a value; the key scores against the grouped-
/// normed wide residual per stream through a signed-sqrt
/// sigmoid gate; the gated value is grouped-normed and run
/// through a depthwise causal conv (kernel `conv_kernel`,
/// dilation `dilation`) over its own history; the residual
/// gains gated + conv. Parameterized by hidden size, stream
/// count, gathered-embedding width, conv kernel, dilation
/// and eps — the arch supplies them from its config.
#[derive(Debug, Clone, Copy)]
pub struct PleInjectProgram {
    pub hidden: usize,
    pub streams: usize,
    pub emb_width: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub eps: f32,
}

impl PleInjectProgram {
    pub fn new(
        hidden: usize,
        streams: usize,
        emb_width: usize,
        conv_kernel: usize,
        dilation: usize,
        eps: f32,
    ) -> Result<Self, KeelError> {
        if hidden == 0 {
            return Err(KeelError::ShapeMismatch("ple inject: hidden must be >= 1".into()));
        }
        if streams == 0 {
            return Err(KeelError::BadGroup(streams));
        }
        if emb_width == 0 {
            return Err(KeelError::ShapeMismatch("ple inject: emb_width must be >= 1".into()));
        }
        if conv_kernel == 0 {
            return Err(KeelError::ShapeMismatch("ple inject: conv_kernel must be >= 1".into()));
        }
        if dilation == 0 {
            return Err(KeelError::ShapeMismatch("ple inject: dilation must be >= 1".into()));
        }
        if eps <= 0.0 {
            return Err(KeelError::BadEps(eps));
        }
        Ok(Self { hidden, streams, emb_width, conv_kernel, dilation, eps })
    }

    /// Wide (all-streams) vector width.
    pub fn wide(&self) -> usize {
        self.hidden * self.streams
    }

    /// Conv history length in rows: (kernel - 1) * dilation.
    pub fn hist_len(&self) -> usize {
        (self.conv_kernel - 1) * self.dilation
    }

    pub fn describe(&self) -> String {
        format!(
            "keel[ple_inject]: grouped_norm(f32_matvec(key)) . grouped_norm(res) -> signed-sqrt sigmoid gate -> grouped_norm -> depthwise_conv(k={}, dil={}) + silu -> residual add",
            self.conv_kernel, self.dilation
        )
    }

    /// CPU reference: inject one position's gathered
    /// embedding into the wide residual. `state` is the
    /// layer's conv-history slot, updated in place. Mirrors
    /// the f32 oracle's loop order exactly, so the gate can
    /// demand bitwise agreement.
    pub fn run_cpu(
        &self,
        emb: &[f32],
        res: &[f32],
        w: &PleWeights,
        state: &mut PleConvState,
    ) -> Result<PleIntermediates, KeelError> {
        let (h, hc) = (self.hidden, self.streams);
        let wide = self.wide();
        if emb.len() != self.emb_width
            || res.len() != wide
            || w.key.len() != wide * self.emb_width
            || w.value.len() != h * self.emb_width
            || w.norm_key.len() != wide
            || w.norm_query.len() != wide
            || w.norm_conv.len() != wide
            || w.conv1d.len() != wide * self.conv_kernel
        {
            return Err(KeelError::ShapeMismatch(format!(
                "ple inject: emb {} res {} key {} value {} norms {}/{}/{} conv {} vs hidden {h} streams {hc} emb_width {} kernel {}",
                emb.len(),
                res.len(),
                w.key.len(),
                w.value.len(),
                w.norm_key.len(),
                w.norm_query.len(),
                w.norm_conv.len(),
                w.conv1d.len(),
                self.emb_width,
                self.conv_kernel
            )));
        }
        let norm_prog = grouped_norm_f32_program("ple_grouped_norm", self.eps, hc);
        let key = norm_prog.run_cpu_norm(
            &f32_matvec_program("ple_key")
                .run_cpu_f32(emb, None, w.key, wide, self.emb_width)?,
            Some(w.norm_key),
        )?;
        let query = norm_prog.run_cpu_norm(res, Some(w.norm_query))?;
        let value =
            f32_matvec_program("ple_value").run_cpu_f32(emb, None, w.value, h, self.emb_width)?;
        // Per-stream gate from the key.query score: signed
        // sqrt of the scaled dot, through a sigmoid.
        let mut gated = vec![0f32; wide];
        for s in 0..hc {
            let mut dot = 0f32;
            for i in 0..h {
                dot += key[s * h + i] * query[s * h + i];
            }
            let sc = dot / (h as f32).sqrt();
            let gate = keel_sigmoid(sc.signum() * sc.abs().max(1e-6).sqrt());
            for i in 0..h {
                gated[s * h + i] = value[i] * gate;
            }
        }
        let normed = norm_prog.run_cpu_norm(&gated, Some(w.norm_conv))?;
        // Depthwise causal conv over the normed history,
        // kernel taps dilated by `dilation`.
        let kern = self.conv_kernel;
        let hist_len = self.hist_len();
        if state.hist.len() < hist_len {
            state.hist = vec![vec![0f32; wide]; hist_len];
        }
        let mut conv = vec![0f32; wide];
        for c in 0..wide {
            let mut acc = 0f32;
            for k in 0..kern {
                let lag = (kern - 1 - k) * self.dilation;
                let src = if lag == 0 { normed[c] } else { state.hist[hist_len - lag][c] };
                acc += w.conv1d[c * kern + k] * src;
            }
            conv[c] = keel_silu(acc);
        }
        state.hist.push(normed.clone());
        state.hist.remove(0);
        let mut res_out = res.to_vec();
        for i in 0..wide {
            res_out[i] += gated[i] + conv[i];
        }
        Ok(PleIntermediates { key, query, value, gated, normed, conv, res_out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(rows: usize, cols: usize) -> (Vec<i8>, Vec<i8>, Vec<f32>) {
        // Deterministic pseudo-random ternary weights and input.
        let mut s: u64 = 0x9e3779b97f4a7c15;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let w: Vec<i8> = (0..rows * cols).map(|_| (next() % 3) as i8 - 1).collect();
        let w2: Vec<i8> = (0..rows * cols).map(|_| (next() % 3) as i8 - 1).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
        (w, w2, x)
    }

    // Q4-D prep: Q2_K / Q3_K / Q8_1 CPU row dequantizers, verified
    // against an independent Python port of ggml's dequantize
    // (~/workspace/qwen4-trial/dequant_ref.py; vectors generated by
    // that script, expected outputs as f32 bit patterns). Cases cover
    // zero scales, sub-block min/scale packing extremes, hmask sign
    // bits, subnormal/zero/negative f16 scales, and one encoder-made
    // block per format (ggml ref quantizer port).
    include!("keel_dequant_test_vectors.rs");

    fn check_dequant_cases(
        cases: &[(&str, &[u8], &[u32])],
        block_bytes: usize,
        elems: usize,
        dequant: fn(&[u8], &mut [f32]),
    ) {
        for (name, block, expected) in cases {
            assert_eq!(block.len(), block_bytes, "case {name}: block size");
            assert_eq!(expected.len(), elems, "case {name}: output size");
            let mut out = vec![0f32; elems];
            dequant(block, &mut out);
            for (i, (&got, &want)) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want,
                    "case {name} elem {i}: got {got} (bits {:#010x}), want bits {want:#010x}",
                    got.to_bits()
                );
            }
        }
    }

    #[test]
    fn q2k_program_cpu_matches_independent_dequant_dot() {
        // Build a deterministic packed Q2_K tensor (3 rows x 512
        // cols) from an LCG byte stream, then check the program's
        // CPU runner against an independent dequant+dot computed
        // straight from dequant_q2k_row.
        let (rows, cols) = (3usize, 512usize);
        let row_bytes = (cols / 256) * 84;
        let mut packed = vec![0u8; rows * row_bytes];
        let mut state = 0x1234_5678u32;
        for b in packed.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (state >> 24) as u8;
        }
        // d / dmin slots (bytes 80..84 of each 84-byte block) get
        // sane f16 values: 0.5 (0x3800) and 0.25 (0x3400).
        for blk in packed.chunks_mut(84) {
            blk[80..82].copy_from_slice(&0x3800u16.to_le_bytes());
            blk[82..84].copy_from_slice(&0x3400u16.to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect();
        let prog = q2k_matvec_program();
        let got = prog.run_cpu_q2k(&x, None, &packed, rows, cols).unwrap();
        let mut rowbuf = vec![0f32; cols];
        for r in 0..rows {
            dequant_q2k_row(&packed[r * row_bytes..(r + 1) * row_bytes], &mut rowbuf);
            let mut acc = 0f32;
            for j in 0..cols {
                acc += rowbuf[j] * x[j];
            }
            assert_eq!(got[r], acc, "row {r}: program runner vs independent dequant+dot");
        }
        // Shape discipline: bad cols / bad packed length refuse.
        assert!(prog.run_cpu_q2k(&x, None, &packed, rows, 384).is_err());
        assert!(prog.run_cpu_q2k(&x, None, &packed[..packed.len() - 84], rows, cols).is_err());
    }

    #[test]
    fn q2k_and_f32_msl_generate() {
        let q = q2k_matvec_program().msl_q2k(256, 2048);
        assert!(q.contains("kernel void keel_q2k_matvec_q2k"), "q2k kernel name");
        assert!(q.contains("84ul"), "q2k block stride baked");
        let f = f32_matvec_program("f32_matvec").msl_f32(256, 2048);
        assert!(f.contains("kernel void keel_f32_matvec_f32"), "f32 kernel name");
        // Dispatch geometries line up with the generators.
        assert_eq!(q2k_grid(256), (64, 128));
        assert_eq!(f32_grid(256, 512), (16, 128));
        assert_eq!(f32_grid(256, 24), (1, 256));
        assert_eq!(q2k_grid(5), (2, 128));
    }

    #[test]
    fn q2k_and_f32_cpu_and_metal_match() {
        // Q2_K: rows=5 (non-multiple of the 4-row TG), cols=512.
        // F32: rows=20 (non-multiple of 16), cols=256.
        let mut s: u64 = 0x9e3779b97f4a7c15;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (rows2, cols2) = (5usize, 512usize);
        let rb2 = (cols2 / 256) * 84;
        let mut w2 = vec![0u8; rows2 * rb2];
        for b in w2.iter_mut() {
            *b = (next() & 0xFF) as u8;
        }
        for blk in w2.chunks_mut(84) {
            blk[80..82].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
            blk[82..84].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
        }
        let x2: Vec<f32> = (0..cols2).map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.04).collect();
        let p2 = q2k_matvec_program();
        let want2 = p2.run_cpu_q2k(&x2, None, &w2, rows2, cols2).unwrap();

        let (rowsf, colsf) = (20usize, 256usize);
        let wf: Vec<f32> = (0..rowsf * colsf).map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.03).collect();
        let xf: Vec<f32> = (0..colsf).map(|i| ((i * 17 % 23) as f32 - 11.0) * 0.05).collect();
        let wantf: Vec<f32> = (0..rowsf)
            .map(|r| wf[r * colsf..(r + 1) * colsf].iter().zip(&xf).map(|(a, b)| a * b).sum())
            .collect();
        let wfb: Vec<u8> = wf.iter().flat_map(|v| v.to_le_bytes()).collect();

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            use metal::*;
            if let Some(dev) = Device::system_default() {
                let q = dev.new_command_queue();
                let run_msl = |src: &str, fn_name: &str, wb: &[u8], xb: &[f32], out_len: usize, grid: (usize, usize)| -> Vec<f32> {
                    let lib = dev.new_library_with_source(src, &CompileOptions::new()).expect(fn_name);
                    let f = lib.get_function(fn_name, None).expect(fn_name);
                    let pipe = dev.new_compute_pipeline_state_with_function(&f).expect(fn_name);
                    let bw = dev.new_buffer_with_data(wb.as_ptr() as *const _, wb.len() as u64, MTLResourceOptions::StorageModeShared);
                    let bx = dev.new_buffer_with_data(xb.as_ptr() as *const _, (xb.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let by = dev.new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let cmd = q.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&bw), 0);
                    enc.set_buffer(1, Some(&bx), 0);
                    enc.set_buffer(2, Some(&by), 0);
                    enc.dispatch_thread_groups(MTLSize::new(grid.0 as u64, 1, 1), MTLSize::new(grid.1 as u64, 1, 1));
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    let mut out = vec![0f32; out_len];
                    unsafe { std::ptr::copy_nonoverlapping(by.contents() as *const f32, out.as_mut_ptr(), out_len); }
                    out
                };
                let got2 = run_msl(&p2.msl_q2k(rows2, cols2), "keel_q2k_matvec_q2k", &w2, &x2, rows2, q2k_grid(rows2));
                for r in 0..rows2 {
                    let tol = 1e-2 + 1e-3 * want2[r].abs();
                    assert!((got2[r] - want2[r]).abs() < tol, "q2k row {r}: metal {} vs cpu {}", got2[r], want2[r]);
                }
                let pf = f32_matvec_program("f32_matvec");
                let gotf = run_msl(&pf.msl_f32(rowsf, colsf), "keel_f32_matvec_f32", &wfb, &xf, rowsf, f32_grid(rowsf, colsf));
                for r in 0..rowsf {
                    let tol = 1e-2 + 1e-3 * wantf[r].abs();
                    assert!((gotf[r] - wantf[r]).abs() < tol, "f32 row {r}: metal {} vs cpu {}", gotf[r], wantf[r]);
                }
            }
        }
    }

    #[test]
    fn dequant_q2k_matches_ggml_reference() {
        check_dequant_cases(Q2K_CASES, 84, 256, dequant_q2k_row);
        // two-block row: block independence (offsets must not leak)
        let mut row = Vec::new();
        row.extend_from_slice(Q2K_CASES[0].1);
        row.extend_from_slice(Q2K_CASES[3].1);
        let mut out = vec![0f32; 512];
        dequant_q2k_row(&row, &mut out);
        for i in 0..256 {
            assert_eq!(out[i].to_bits(), Q2K_CASES[0].2[i], "block0[{i}]");
            assert_eq!(out[256 + i].to_bits(), Q2K_CASES[3].2[i], "block1[{i}]");
        }
    }

    #[test]
    fn dequant_q3k_matches_ggml_reference() {
        check_dequant_cases(Q3K_CASES, 110, 256, dequant_q3k_row);
        let mut row = Vec::new();
        row.extend_from_slice(Q3K_CASES[0].1);
        row.extend_from_slice(Q3K_CASES[2].1);
        let mut out = vec![0f32; 512];
        dequant_q3k_row(&row, &mut out);
        for i in 0..256 {
            assert_eq!(out[i].to_bits(), Q3K_CASES[0].2[i], "block0[{i}]");
            assert_eq!(out[256 + i].to_bits(), Q3K_CASES[2].2[i], "block1[{i}]");
        }
    }

    /// Faithful port of ggml's quantize_row_q8_1_ref for one 32-block
    /// (the TQ1_0 test in gguf_llm.rs uses the same in-test-port pattern).
    fn quantize_q8_1_ref_block(x: &[f32; 32]) -> [u8; 36] {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut out = [0u8; 36];
        out[0..2].copy_from_slice(&f32_to_f16_bits(d));
        let mut sum: i32 = 0;
        let mut qs = [0i8; 32];
        for j in 0..16 {
            qs[j] = (x[j] * id).round() as i8;
            qs[16 + j] = (x[16 + j] * id).round() as i8;
            sum += qs[j] as i32 + qs[16 + j] as i32;
        }
        out[2..4].copy_from_slice(&f32_to_f16_bits(sum as f32 * d));
        for j in 0..32 {
            out[4 + j] = qs[j] as u8;
        }
        out
    }

    fn f32_to_f16_bits(v: f32) -> [u8; 2] {
        // Round-to-nearest-even f32 -> f16, via the f32 bit layout.
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 112;
        let frac = bits & 0x7FFFFF;
        let h: u16 = if exp >= 31 {
            sign | 0x7C00
        } else if exp <= 0 {
            if exp < -10 {
                sign
            } else {
                let m = frac | 0x800000;
                let shift = 14 - exp;
                let mut h = (m >> shift) as u16;
                let rem = m & ((1u32 << shift) - 1);
                let half = 1u32 << (shift - 1);
                if rem > half || (rem == half && h & 1 == 1) {
                    h += 1;
                }
                sign | h
            }
        } else {
            let mut h = ((exp as u32) << 10) | (frac >> 13);
            let rem = frac & 0x1FFF;
            if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
                h += 1;
            }
            sign | (h as u16)
        };
        h.to_le_bytes()
    }

    #[test]
    fn dequant_q8_1_matches_ggml_reference() {
        check_dequant_cases(Q8_1_CASES, 36, 32, dequant_q8_1_row);
    }

    #[test]
    fn dequant_q8_1_quantize_roundtrip() {
        // Exact case: values that are exact multiples of the block
        // scale (amax = 127 * 0.25, so d = 0.25 exactly in f16) must
        // round-trip bit-exactly.
        let mut x = [0f32; 32];
        x[0] = 31.75; // amax -> qs 127
        x[1] = -31.75;
        for (i, v) in x.iter_mut().enumerate().skip(2) {
            *v = ((i * 37 % 61) as f32 - 30.0) * 0.25;
        }
        let block = quantize_q8_1_ref_block(&x);
        let mut out = [0f32; 32];
        dequant_q8_1_row(&block, &mut out);
        for i in 0..32 {
            assert_eq!(out[i], x[i], "exact roundtrip[{i}]");
        }
        // Bounded case: arbitrary values reconstruct within one stored
        // scale step (half-step rounding + f16 scale error), checked
        // against the d the block actually stores.
        let mut state = 0x1B2C3D4Eu32;
        let mut rnd = move || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            ((state >> 8) & 0xFFFF) as f32 / 65535.0
        };
        for _ in 0..16 {
            let mut v = [0f32; 32];
            for e in v.iter_mut() {
                *e = rnd() * 8.0 - 4.0;
            }
            v[0] = 4.0; // pin amax away from 0
            let block = quantize_q8_1_ref_block(&v);
            let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let mut out = [0f32; 32];
            dequant_q8_1_row(&block, &mut out);
            for i in 0..32 {
                assert!(
                    (out[i] - v[i]).abs() <= d,
                    "bounded roundtrip[{i}]: src {} got {} (d {d})",
                    v[i],
                    out[i]
                );
            }
        }
    }

    // ROUND8 (copy-only): isolated streaming-rate bench for the plain
    // matvec kernels at the MoE model's shapes. Rotates through many
    // weight copies so every dispatch streams from DRAM, never cache.
    // Run: cargo test --release --lib r8_kernel_stream_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn r8_kernel_stream_bench() {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            use metal::*;
            let dev = Device::system_default().expect("metal device");
            let q = dev.new_command_queue();
            let fill = |n: usize| -> Vec<u8> {
                let mut s: u64 = 0x1234_5678_9abc_def1;
                let mut v = vec![0u8; n];
                for chunk in v.chunks_mut(8) {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let b = s.to_le_bytes();
                    chunk.copy_from_slice(&b[..chunk.len()]);
                }
                v
            };
            let bench = |name: &str, src: &str, fname: &str, wbytes: &[u8], x: &[f32], rows: usize, grid: (usize, usize), copies: usize, iters: usize| {
                let lib = dev.new_library_with_source(src, &CompileOptions::new()).expect(name);
                let f = lib.get_function(fname, None).expect(name);
                let pipe = dev.new_compute_pipeline_state_with_function(&f).expect(name);
                let unit = wbytes.len();
                let mut big = Vec::with_capacity(unit * copies);
                for _ in 0..copies {
                    big.extend_from_slice(wbytes);
                }
                let bw = dev.new_buffer_with_data(big.as_ptr() as *const _, big.len() as u64, MTLResourceOptions::StorageModeShared);
                let bx = dev.new_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
                let by = dev.new_buffer((rows * 4) as u64, MTLResourceOptions::StorageModeShared);
                for wu in 0..3usize {
                    let cmd = q.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&bw), (wu % copies) as u64 * unit as u64);
                    enc.set_buffer(1, Some(&bx), 0);
                    enc.set_buffer(2, Some(&by), 0);
                    enc.dispatch_thread_groups(MTLSize::new(grid.0 as u64, 1, 1), MTLSize::new(grid.1 as u64, 1, 1));
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                }
                let cmd = q.new_command_buffer();
                for it in 0..iters {
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&bw), (it % copies) as u64 * unit as u64);
                    enc.set_buffer(1, Some(&bx), 0);
                    enc.set_buffer(2, Some(&by), 0);
                    enc.dispatch_thread_groups(MTLSize::new(grid.0 as u64, 1, 1), MTLSize::new(grid.1 as u64, 1, 1));
                    enc.end_encoding();
                }
                let t0 = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                let el = t0.elapsed().as_secs_f64();
                let gbs = (unit as f64 * iters as f64) / el / 1e9;
                println!(
                    "R8BENCH {name}: {gbs:.1} GB/s ({:.1} us/dispatch, unit {:.2} MB, copies {copies})",
                    el / iters as f64 * 1e6,
                    unit as f64 / 1e6
                );
            };
            let x4096: Vec<f32> = (0..4096).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
            let x2048: Vec<f32> = x4096[..2048].to_vec();
            let x768: Vec<f32> = x4096[..768].to_vec();
            let w5 = fill(2048 * 16 * 176);
            bench("q5k_2048x4096", &q5k_matvec_program().msl_q5k(2048, 4096), "keel_q5k_matvec_q5k", &w5, &x4096, 2048, q5k_grid(2048), 48, 200);
            let w6 = fill(2048 * 3 * 210);
            bench("q6k_2048x768", &q6k_matvec_program().msl_q6k(2048, 768, 0.0), "keel_q6k_matvec_q6k", &w6, &x768, 2048, q6k_grid(2048), 192, 400);
            bench("q6kvec_2048x768", &q6k_matvec_program().msl_q6k_vec(2048, 768, 0.0), "keel_q6k_matvec_q6k", &w6, &x768, 2048, q6k_grid(2048), 192, 400);
            let w4a = fill(4096 * 8 * 144);
            bench("q4k_4096x2048", &q4k_matvec_program().msl_q4k(4096, 2048), "keel_q4k_matvec_q4k", &w4a, &x2048, 4096, q4k_grid(4096), 64, 200);
            let w4b = fill(2048 * 3 * 144);
            bench("q4k_2048x768", &q4k_matvec_program().msl_q4k(2048, 768), "keel_q4k_matvec_q4k", &w4b, &x768, 2048, q4k_grid(2048), 256, 400);
        }
    }

    #[test]
    fn builder_rejects_silu_mul_without_dual() {
        let r = KernelBuilder::new("bad")
            .stage(Stage::TernaryMatVec { group: 128 })
            .stage(Stage::SiluMul)
            .build();
        assert!(matches!(r, Err(KeelError::BadStageOrder(_))));
    }

    #[test]
    fn builder_rejects_late_norm_and_zero_group() {
        let r = KernelBuilder::new("bad")
            .stage(Stage::TernaryMatVec { group: 128 })
            .stage(Stage::RmsNorm { eps: 1e-6 })
            .build();
        assert!(matches!(r, Err(KeelError::BadStageOrder(_))));
        let r2 = KernelBuilder::new("bad2")
            .stage(Stage::TernaryMatVec { group: 0 })
            .build();
        assert!(matches!(r2, Err(KeelError::BadGroup(0))));
    }

    #[test]
    fn msl_is_specialized() {
        let p = mlp_block_program();
        let src = p.msl(12288, 5120);
        assert!(src.contains("kernel void keel_mlp_block"));
        assert!(src.contains("const uint COLS = 5120u"));
        assert!(src.contains("const uint GROUP = 128u"));
        assert!(src.contains("fused silu_mul"));
    }

    #[test]
    fn q4_cpu_matches_hand_dequant() {
        // Synthetic GGUF Q4_0 tensor, packed by hand in the test:
        // rows=3, cols=64 (2 blocks/row), scales 0.0625 / 0.125
        // (f16 bits 0x2C00 / 0x3000, both exact).
        let (rows, cols) = (3usize, 64usize);
        let nb = cols / 32;
        let mut packed = vec![0u8; rows * nb * 18];
        let mut ints = vec![0i32; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let base = (r * nb + b) * 18;
                let d_bits: u16 = if (r + b) % 2 == 0 { 0x2C00 } else { 0x3000 };
                packed[base..base + 2].copy_from_slice(&d_bits.to_le_bytes());
                for i in 0..16 {
                    let lo = ((r * 7 + b * 3 + i) % 16) as u8;
                    let hi = ((r * 5 + b * 11 + i * 3) % 16) as u8;
                    packed[base + 2 + i] = lo | (hi << 4);
                    ints[r * cols + b * 32 + i] = lo as i32;
                    ints[r * cols + b * 32 + i + 16] = hi as i32;
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05).collect();
        let p = q4_matvec_program();
        assert!(p.describe().contains("q4_matvec"));
        let y = p.run_cpu_q4(&x, None, &packed, rows, cols).unwrap();
        for r in 0..rows {
            let mut expect = 0f32;
            for b in 0..nb {
                let d = if (r + b) % 2 == 0 { 0.0625f32 } else { 0.125f32 };
                for i in 0..32 {
                    expect += d * (ints[r * cols + b * 32 + i] - 8) as f32 * x[b * 32 + i];
                }
            }
            assert!(
                (y[r] - expect).abs() < 1e-4,
                "row {r}: got {} expect {expect}",
                y[r]
            );
        }
        // Shape discipline: cols not a multiple of 32 is rejected.
        assert!(p.run_cpu_q4(&x, None, &packed, rows, 48).is_err());
    }

    #[test]
    fn q4_msl_is_specialized() {
        let p = q4_matvec_program();
        let src = p.msl_q4(14336, 3840);
        assert!(src.contains("kernel void keel_q4_matvec_q4"));
        assert!(src.contains("120u")); // 3840/32 blocks, baked in
        assert!(src.contains("2160ul")); // row stride bytes, baked in
        assert!(src.contains("simd_sum"));
    }

    /// Cross-check the CPU MXFP4 matvec against ggml's own mul_mat on a
    /// REAL expert slab (harness: ref/mxfp4_mm.c writes slab.bin +
    /// mm.bin = [input | ggml output]). Runs only when GPTOSS_MM_DIR
    /// points at the directory holding those files.
    #[test]
    fn mxfp4_ggml_crosscheck() {
        let Ok(dir) = std::env::var("GPTOSS_MM_DIR") else { return };
        let slab = std::fs::read(format!("{dir}/slab.bin")).unwrap();
        let mm = std::fs::read(format!("{dir}/mm.bin")).unwrap();
        let f32s: Vec<f32> = mm
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (input, want) = f32s.split_at(2880);
        let p = mxfp4_matvec_program();
        let out = p.run_cpu_mxfp4(input, None, &slab, 2880, 2880).unwrap();
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        for i in 0..2880 {
            let d = (out[i] - want[i]).abs();
            max_abs = max_abs.max(d);
            if want[i].abs() > 0.05 {
                max_rel = max_rel.max(d / want[i].abs());
            }
        }
        println!("mxfp4 ggml crosscheck: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
        assert!(max_rel < 1e-4, "mxfp4 matvec disagrees with ggml: {max_rel}");
    }

    #[test]
    fn mxfp4_cpu_and_metal_match() {
        // Synthetic MXFP4: rows=20 (non-multiple of 16, exercises the
        // clamped-row path) and rows=32 (exact path), cols=256 (8 blocks).
        let mut s: u64 = 0x123456789abcdef;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let cols = 256usize;
        let nb = cols / 32;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 23 % 37) as f32 - 18.0) * 0.05).collect();
        let p = mxfp4_matvec_program();
        for &rows in &[20usize, 32usize] {
            let mut w = vec![0u8; rows * nb * 17];
            for r in 0..rows {
                for b in 0..nb {
                    let base = (r * nb + b) * 17;
                    // E8M0 bytes: include 0 (subnormal scale) and a
                    // working range around 2^-7..2^0.
                    w[base] = match (r + b) % 5 {
                        0 => 0,
                        1 => 118,
                        2 => 122,
                        3 => 124,
                        _ => 127,
                    };
                    for i in 0..16 {
                        w[base + 1 + i] = (next() & 0xFF) as u8;
                    }
                }
            }
            let y_cpu = p.run_cpu_mxfp4(&x, None, &w, rows, cols).unwrap();
            // CPU dequant cross-check on row 0.
            let mut row_f = vec![0f32; cols];
            dequant_mxfp4_row(&w[0..nb * 17], &mut row_f);
            let dot0: f32 = row_f.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!((dot0 - y_cpu[0]).abs() < 1e-4, "mxfp4 dequant mismatch: {dot0} vs {}", y_cpu[0]);

            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                use metal::*;
                if let Some(dev) = Device::system_default() {
                    let q = dev.new_command_queue();
                    let src = p.msl_mxfp4(rows, cols);
                    let lib = dev.new_library_with_source(&src, &CompileOptions::new()).expect("mxfp4 lib");
                    let f = lib.get_function("keel_mxfp4_matvec_mxfp4", None).expect("mxfp4 fn");
                    let pipe = dev.new_compute_pipeline_state_with_function(&f).expect("mxfp4 pipe");
                    let bw = dev.new_buffer_with_data(w.as_ptr() as *const _, w.len() as u64, MTLResourceOptions::StorageModeShared);
                    let bx = dev.new_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let by = dev.new_buffer((rows * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let cmd = q.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&bw), 0);
                    enc.set_buffer(1, Some(&bx), 0);
                    enc.set_buffer(2, Some(&by), 0);
                    let (groups, threads) = mxfp4_grid(rows);
                    enc.dispatch_thread_groups(MTLSize::new(groups as u64, 1, 1), MTLSize::new(threads as u64, 1, 1));
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    let mut out = vec![0f32; rows];
                    unsafe { std::ptr::copy_nonoverlapping(by.contents() as *const f32, out.as_mut_ptr(), rows); }
                    let max_d = out.iter().zip(&y_cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(max_d < 2e-3, "mxfp4 gpu max_diff={max_d} (rows={rows})");
                }
            }
        }
    }

    #[test]
    fn q4k_and_q8_0_cpu_and_metal_match() {
        // Synthetic Q4_K (rows=20 [non-mul-16!], cols=512 [2 blocks]) and Q8_0 (rows=20, cols=256 [8 blocks]).
        let mut s: u64 = 0xdeadbeefcafebabe;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (rows, cols_k, cols_8) = (20usize, 512usize, 256usize);
        let nb_k = cols_k / 256;
        let mut w_q4k = vec![0u8; rows * nb_k * 144];
        for r in 0..rows {
            for b in 0..nb_k {
                let base = (r * nb_k + b) * 144;
                // f16 0.0625 (0x2C00), dmin 0.03125 (0x2800)
                w_q4k[base..base + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                w_q4k[base + 2..base + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                for i in 0..12 {
                    w_q4k[base + 4 + i] = (next() & 0xFF) as u8;
                }
                for i in 0..128 {
                    w_q4k[base + 16 + i] = (next() & 0xFF) as u8;
                }
            }
        }
        let nb_8 = cols_8 / 32;
        let mut w_q8 = vec![0u8; rows * nb_8 * 34];
        for r in 0..rows {
            for b in 0..nb_8 {
                let base = (r * nb_8 + b) * 34;
                w_q8[base..base + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                for i in 0..32 {
                    w_q8[base + 2 + i] = ((next() % 200) as i32 - 100) as i8 as u8;
                }
            }
        }
        let k = 4usize;
        let x_k: Vec<f32> = (0..k * cols_k).map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.05).collect();
        let x_8: Vec<f32> = (0..k * cols_8).map(|i| ((i * 23 % 37) as f32 - 18.0) * 0.05).collect();

        let p4k = q4k_matvec_program();
        let p8 = q8_0_matvec_program();
        let mut ref_4k = Vec::new();
        let mut ref_8 = Vec::new();
        for p in 0..k {
            let yk = p4k.run_cpu_q4k(&x_k[p * cols_k..(p + 1) * cols_k], None, &w_q4k, rows, cols_k).unwrap();
            let y8 = p8.run_cpu_q8_0(&x_8[p * cols_8..(p + 1) * cols_8], None, &w_q8, rows, cols_8).unwrap();
            // Verify CPU dequant agrees with run_cpu.
            let mut row_f = vec![0f32; cols_k];
            dequant_q4k_row(&w_q4k[0..nb_k * 144], &mut row_f);
            let dot0: f32 = row_f.iter().zip(&x_k[p * cols_k..(p + 1) * cols_k]).map(|(a, b)| a * b).sum();
            assert!((dot0 - yk[0]).abs() < 1e-3, "q4k dequant mismatch: {dot0} vs {}", yk[0]);
            ref_4k.extend_from_slice(&yk);
            ref_8.extend_from_slice(&y8);
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            use metal::*;
            if let Some(dev) = Device::system_default() {
                let q = dev.new_command_queue();
                let run_msl = |src: &str, fn_name: &str, wb: &[u8], xb: &[f32], out_len: usize, grid: (usize, usize)| -> Vec<f32> {
                    let lib = dev.new_library_with_source(src, &CompileOptions::new()).expect(fn_name);
                    let f = lib.get_function(fn_name, None).expect(fn_name);
                    let pipe = dev.new_compute_pipeline_state_with_function(&f).expect(fn_name);
                    let bw = dev.new_buffer_with_data(wb.as_ptr() as *const _, wb.len() as u64, MTLResourceOptions::StorageModeShared);
                    let bx = dev.new_buffer_with_data(xb.as_ptr() as *const _, (xb.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let by = dev.new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let cmd = q.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&bw), 0);
                    enc.set_buffer(1, Some(&bx), 0);
                    enc.set_buffer(2, Some(&by), 0);
                    enc.dispatch_thread_groups(MTLSize::new(grid.0 as u64, 1, 1), MTLSize::new(grid.1 as u64, 1, 1));
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    let mut out = vec![0f32; out_len];
                    unsafe { std::ptr::copy_nonoverlapping(by.contents() as *const f32, out.as_mut_ptr(), out_len); }
                    out
                };
                let tr_lib = dev.new_library_with_source(MSL_F32_TO_F16_T, &CompileOptions::new()).expect("keel_f32_to_f16_t");
                let tr_pipe = dev.new_compute_pipeline_state_with_function(&tr_lib.get_function("keel_f32_to_f16_t", None).unwrap()).expect("tr_pipe");
                let run_msl_2d = |src: &str, fn_name: &str, wb: &[u8], xb: &[f32], out_len: usize, k_len: usize, grid: (usize, usize, usize)| -> Vec<f32> {
                    let cols_in = xb.len() / k_len;
                    let k_pad = (k_len + 63) & !63;
                    let lib = dev.new_library_with_source(src, &CompileOptions::new()).expect(fn_name);
                    let f = lib.get_function(fn_name, None).expect(fn_name);
                    let pipe = dev.new_compute_pipeline_state_with_function(&f).expect(fn_name);
                    let bw = dev.new_buffer_with_data(wb.as_ptr() as *const _, wb.len() as u64, MTLResourceOptions::StorageModeShared);
                    let bx = dev.new_buffer_with_data(xb.as_ptr() as *const _, (xb.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let bx_ht = dev.new_buffer((cols_in * k_pad * 2) as u64, MTLResourceOptions::StorageModePrivate);
                    let by = dev.new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);
                    let tr_dims = [k_len as u32, cols_in as u32, k_pad as u32];
                    let kp = [k_len as u32, k_pad as u32];
                    let cmd = q.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&tr_pipe);
                    enc.set_buffer(0, Some(&bx), 0);
                    enc.set_buffer(1, Some(&bx_ht), 0);
                    enc.set_bytes(2, 12, tr_dims.as_ptr() as *const _);
                    enc.dispatch_thread_groups(MTLSize::new(cols_in.div_ceil(32) as u64, (k_pad / 32) as u64, 1), MTLSize::new(32, 8, 1));
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&bw), 0);
                    enc.set_buffer(1, Some(&bx_ht), 0);
                    enc.set_buffer(2, Some(&by), 0);
                    enc.set_bytes(3, 8, kp.as_ptr() as *const _);
                    enc.dispatch_thread_groups(MTLSize::new(grid.0 as u64, grid.1 as u64, 1), MTLSize::new(grid.2 as u64, 1, 1));
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    let mut out = vec![0f32; out_len];
                    unsafe { std::ptr::copy_nonoverlapping(by.contents() as *const f32, out.as_mut_ptr(), out_len); }
                    out
                };

                // Exact IEEE-754 f32 -> f16 -> f32 round-to-nearest-even helper to verify FP16-MMA kernels to <1e-3!
                let round_f16 = |v: f32| -> f32 {
                    let bits = v.to_bits();
                    let sign = ((bits >> 16) & 0x8000) as u16;
                    let exp = ((bits >> 23) & 0xFF) as i32;
                    let mant = bits & 0x7F_FFFF;
                    let h: u16 = if exp == 255 {
                        sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }
                    } else if exp > 142 {
                        sign | 0x7C00
                    } else if exp < 113 {
                        if exp < 102 {
                            sign
                        } else {
                            let shift = (126 - exp) as u32;
                            let m = (0x80_0000u32 | mant) >> shift;
                            sign | (m as u16)
                        }
                    } else {
                        let half_exp = ((exp - 112) as u16) << 10;
                        let round = (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13;
                        sign | (half_exp + round as u16)
                    };
                    f16_bits_to_f32(h)
                };

                // Test Q4_K n=1 and batched k=2, 3, 4, 6, 32, 64 (non-multiple-of-16/64 rows!).
                let y4k_1 = run_msl(&p4k.msl_q4k(rows, cols_k), "keel_q4k_matvec_q4k", &w_q4k, &x_k[..cols_k], rows, q4k_grid(rows));
                let max_d1 = y4k_1.iter().zip(&ref_4k[..rows]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_d1 < 1e-3, "q4k n=1 gpu max_diff={max_d1}");
                for &kk in &[2usize, 3, 4] {
                    let y4k_b = run_msl(&p4k.msl_q4k_batch(rows, cols_k, kk), "keel_q4k_matvec_q4k_b", &w_q4k, &x_k[..kk * cols_k], kk * rows, q4k_batch_grid(rows, kk));
                    let max_db = y4k_b.iter().zip(&ref_4k[..kk * rows]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(max_db < 1e-3, "q4k batch k={kk} gpu max_diff={max_db}");
                }
                let mut row_4k = vec![0f32; cols_k];
                for &kk in &[6usize, 32, 64, 75] {
                    let x_kk: Vec<f32> = (0..kk * cols_k).map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.05).collect();
                    let mut ref_kk = Vec::new();
                    let mut ref_kk_f16 = Vec::new();
                    let rb4k = nb_k * 144;
                    for p in 0..kk {
                        let xp = &x_kk[p * cols_k..(p + 1) * cols_k];
                        ref_kk.extend_from_slice(&p4k.run_cpu_q4k(xp, None, &w_q4k, rows, cols_k).unwrap());
                        for r in 0..rows {
                            dequant_q4k_row(&w_q4k[r * rb4k..(r + 1) * rb4k], &mut row_4k);
                            ref_kk_f16.push(row_4k.iter().zip(xp).map(|(&a, &b)| round_f16(a) * round_f16(b)).sum::<f32>());
                        }
                    }
                    if kk >= 9 {
                        let y4k_bk = run_msl_2d(&p4k.msl_q4k_batch(rows, cols_k, kk), "keel_q4k_matvec_q4k_b", &w_q4k, &x_kk, kk * rows, kk, mma_f16_grid_2d(rows, kk));
                        let max_f16 = y4k_bk.iter().zip(&ref_kk_f16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(max_f16 < 5e-2, "q4k batch k={kk} fp16-mma vs exact f16-ref max_diff={max_f16}");
                    } else {
                        let y4k_bk = run_msl(&p4k.msl_q4k_batch(rows, cols_k, kk), "keel_q4k_matvec_q4k_b", &w_q4k, &x_kk, kk * rows, q4k_batch_grid(rows, kk));
                        let max_dbk = y4k_bk.iter().zip(&ref_kk).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(max_dbk < 1e-3, "q4k batch k={kk} sgmm gpu max_diff={max_dbk}");
                    }
                    if kk == 32 {
                        let y4k_fp32 = run_msl(&p4k.msl_q4k_batch_ex(rows, cols_k, kk, false), "keel_q4k_matvec_q4k_b", &w_q4k, &x_kk, kk * rows, q4k_batch_grid(rows, kk));
                        let max_fp32 = y4k_fp32.iter().zip(&ref_kk).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(max_fp32 < 1e-3, "q4k batch k=32 fp32 gpu max_diff={max_fp32}");
                    }
                }

                // Test Q6_K batched k=6, k=32, k=64, k=75 (FP16-MMA 2D-grid and pure-FP32 paths on non-multiple-of-64 rows!).
                let mut w_q6 = vec![0u8; rows * (cols_k / 256) * 210];
                for i in 0..w_q6.len() { w_q6[i] = (next() & 0xFF) as u8; }
                for r in 0..rows {
                    for b in 0..(cols_k / 256) {
                        let base = (r * (cols_k / 256) + b) * 210 + 208;
                        w_q6[base..base + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                    }
                }
                let p6k = q6k_matvec_program();
                let mut row_tmp = vec![0f32; cols_k];
                for &kk in &[6usize, 32, 64, 75] {
                    let x_kk: Vec<f32> = (0..kk * cols_k).map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.05).collect();
                    let mut ref_6 = Vec::new();
                    let mut ref_6_f16 = Vec::new();
                    let rb6 = (cols_k / 256) * 210;
                    for p in 0..kk {
                        let xp = &x_kk[p * cols_k..(p + 1) * cols_k];
                        for r in 0..rows {
                            dequant_q6k_row(&w_q6[r * rb6..(r + 1) * rb6], &mut row_tmp);
                            ref_6.push(row_tmp.iter().zip(xp).map(|(a, b)| a * b).sum::<f32>());
                            ref_6_f16.push(row_tmp.iter().zip(xp).map(|(&a, &b)| round_f16(a) * round_f16(b)).sum::<f32>());
                        }
                    }
                    if kk >= 9 {
                        let y6_b = run_msl_2d(&p6k.msl_q6k_batch(rows, cols_k, 0.0, kk, false), "keel_q6k_matvec_q6k_b", &w_q6, &x_kk, kk * rows, kk, mma_f16_grid_2d(rows, kk));
                        let max_f16 = y6_b.iter().zip(&ref_6_f16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(max_f16 < 5e-2, "q6k batch k={kk} fp16-mma vs exact f16-ref max_diff={max_f16}");
                    } else {
                        let y6_b = run_msl(&p6k.msl_q6k_batch(rows, cols_k, 0.0, kk, false), "keel_q6k_matvec_q6k_b", &w_q6, &x_kk, kk * rows, q6k_batch_grid(rows, kk, false));
                        let max_d6 = y6_b.iter().zip(&ref_6).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(max_d6 < 2e-3, "q6k batch k={kk} sgmm gpu max_diff={max_d6}");
                    }
                }

                // Test Q8_0 n=1 and batched k=4, k=32, k=75!
                let y8_1 = run_msl(&p8.msl_q8_0(rows, cols_8), "keel_q8_0_matvec_q8_0", &w_q8, &x_8[..cols_8], rows, q8_0_grid(rows));
                let max_d81 = y8_1.iter().zip(&ref_8[..rows]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_d81 < 1e-3, "q8_0 n=1 gpu max_diff={max_d81}");
                let y8_b = run_msl(&p8.msl_q8_0_batch(rows, cols_8, k), "keel_q8_0_matvec_q8_0_b", &w_q8, &x_8, k * rows, q8_0_batch_grid(rows, k));
                let max_d8b = y8_b.iter().zip(&ref_8).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_d8b < 1e-3, "q8_0 batch k=4 gpu max_diff={max_d8b}");
                let mut row_8 = vec![0f32; cols_8];
                for &kk in &[32usize, 75] {
                    let x_8_k: Vec<f32> = (0..kk * cols_8).map(|i| ((i * 23 % 47) as f32 - 23.0) * 0.04).collect();
                    let mut ref_8_f16 = Vec::new();
                    let rb8 = nb_8 * 34;
                    for p in 0..kk {
                        let xp = &x_8_k[p * cols_8..(p + 1) * cols_8];
                        for r in 0..rows {
                            dequant_q8_0_row(&w_q8[r * rb8..(r + 1) * rb8], &mut row_8);
                            ref_8_f16.push(row_8.iter().zip(xp).map(|(&a, &b)| round_f16(a) * round_f16(b)).sum::<f32>());
                        }
                    }
                    let y8_bk = run_msl_2d(&p8.msl_q8_0_batch(rows, cols_8, kk), "keel_q8_0_matvec_q8_0_b", &w_q8, &x_8_k, kk * rows, kk, mma_f16_grid_2d(rows, kk));
                    let max_d8k = y8_bk.iter().zip(&ref_8_f16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(max_d8k < 5e-2, "q8_0 batch k={kk} fp16-mma vs exact f16-ref max_diff={max_d8k}");
                }

                // Test Q4_0 batched k=32 and k=75 FP16-MMA (including non-multiple-of-64 cols=288!).
                let cols_q4 = 288usize;
                let nb_q4 = cols_q4 / 32;
                let mut w_q4 = vec![0u8; rows * nb_q4 * 18];
                for r in 0..rows {
                    for b in 0..nb_q4 {
                        let base = (r * nb_q4 + b) * 18;
                        w_q4[base..base + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                        for i in 0..16 { w_q4[base + 2 + i] = (next() & 0xFF) as u8; }
                    }
                }
                let p4 = q4_matvec_program();
                let mut row_q4 = vec![0f32; cols_q4];
                for &kk in &[32usize, 75] {
                    let x_4_k: Vec<f32> = (0..kk * cols_q4).map(|i| ((i * 17 % 43) as f32 - 21.0) * 0.04).collect();
                    let mut ref_4_f16 = Vec::new();
                    let rb4 = nb_q4 * 18;
                    for p in 0..kk {
                        let xp = &x_4_k[p * cols_q4..(p + 1) * cols_q4];
                        for r in 0..rows {
                            dequant_q4_0_row(&w_q4[r * rb4..(r + 1) * rb4], &mut row_q4);
                            ref_4_f16.push(row_q4.iter().zip(xp).map(|(&a, &b)| round_f16(a) * round_f16(b)).sum::<f32>());
                        }
                    }
                    let y4_bk = run_msl_2d(&p4.msl_q4_batch(rows, cols_q4, kk, false), "keel_q4_matvec_q4_b", &w_q4, &x_4_k, kk * rows, kk, mma_f16_grid_2d(rows, kk));
                    let max_d4k = y4_bk.iter().zip(&ref_4_f16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(max_d4k < 5e-2, "q4_0 batch k={kk} fp16-mma vs exact f16-ref max_diff={max_d4k}");
                }

                // Exact-multiple rows (rows=32) path too!
                let (rows32, cols32) = (32usize, 512usize);
                let mut w32 = vec![0u8; rows32 * (cols32 / 256) * 144];
                for i in 0..w32.len() { w32[i] = (next() & 0xFF) as u8; }
                for r in 0..rows32 {
                    for b in 0..(cols32 / 256) {
                        let base = (r * (cols32 / 256) + b) * 144;
                        w32[base..base + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                        w32[base + 2..base + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                    }
                }
                let r32 = p4k.run_cpu_q4k(&x_k[..cols32], None, &w32, rows32, cols32).unwrap();
                let g32 = run_msl(&p4k.msl_q4k(rows32, cols32), "keel_q4k_matvec_q4k", &w32, &x_k[..cols32], rows32, q4k_grid(rows32));
                let max_32 = g32.iter().zip(&r32).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_32 < 1e-3, "q4k rows=32 gpu max_diff={max_32}");

                // Test Q5_K n=1, k=4, k=32 (FP32), k=75 (2D-grid FP16-MMA)!
                let mut w_q5k = vec![0u8; rows * nb_k * 176];
                for r in 0..rows {
                    for b in 0..nb_k {
                        let base = (r * nb_k + b) * 176;
                        w_q5k[base..base + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                        w_q5k[base + 2..base + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                        for i in 4..176 { w_q5k[base + i] = (next() & 0xFF) as u8; }
                    }
                }
                let p5k = q5k_matvec_program();
                let r5_1 = p5k.run_cpu_q5k(&x_k[..cols_k], &w_q5k, rows, cols_k).unwrap();
                let g5_1 = run_msl(&p5k.msl_q5k(rows, cols_k), "keel_q5k_matvec_q5k", &w_q5k, &x_k[..cols_k], rows, q5k_grid(rows));
                let max_51 = g5_1.iter().zip(&r5_1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_51 < 2e-3, "q5k n=1 gpu max_diff={max_51}");
                let mut r5_4 = Vec::new();
                for p in 0..4 {
                    r5_4.extend_from_slice(&p5k.run_cpu_q5k(&x_k[p * cols_k..(p + 1) * cols_k], &w_q5k, rows, cols_k).unwrap());
                }
                let g5_4 = run_msl(&p5k.msl_q5k_batch(rows, cols_k, 4), "keel_q5k_matvec_q5k_b", &w_q5k, &x_k[..4 * cols_k], 4 * rows, q5k_batch_grid(rows, 4));
                let max_54 = g5_4.iter().zip(&r5_4).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_54 < 2e-3, "q5k batch k=4 gpu max_diff={max_54}");
                let mut row_5k = vec![0f32; cols_k];
                let rb5k = nb_k * 176;
                for &kk in &[32usize, 75] {
                    let x_kk: Vec<f32> = (0..kk * cols_k).map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.04).collect();
                    let mut ref_f32 = Vec::new();
                    let mut ref_f16 = Vec::new();
                    for p in 0..kk {
                        let xp = &x_kk[p * cols_k..(p + 1) * cols_k];
                        for r in 0..rows {
                            dequant_q5k_row(&w_q5k[r * rb5k..(r + 1) * rb5k], &mut row_5k);
                            ref_f32.push(row_5k.iter().zip(xp).map(|(a, b)| a * b).sum::<f32>());
                            ref_f16.push(row_5k.iter().zip(xp).map(|(&a, &b)| round_f16(a) * round_f16(b)).sum::<f32>());
                        }
                    }
                    let g5_mma = run_msl_2d(&p5k.msl_q5k_batch(rows, cols_k, kk), "keel_q5k_matvec_q5k_b", &w_q5k, &x_kk, kk * rows, kk, mma_f16_grid_2d(rows, kk));
                    let max_5m = g5_mma.iter().zip(&ref_f16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(max_5m < 5e-2, "q5k batch k={kk} fp16-mma max_diff={max_5m}");
                    if kk == 32 {
                        let g5_fp32 = run_msl(&p5k.msl_q5k_batch_ex(rows, cols_k, kk, false), "keel_q5k_matvec_q5k_b", &w_q5k, &x_kk, kk * rows, q5k_batch_grid(rows, kk));
                        let max_5f = g5_fp32.iter().zip(&ref_f32).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(max_5f < 2e-3, "q5k batch k=32 fp32 max_diff={max_5f}");
                    }
                }

                // Test F16 & BF16 n=1, k=4, k=32 (FP32), and k=75 (2D-grid FP16-MMA)!
                let cols_f = 256usize;
                let mut w_f16 = vec![0u8; rows * cols_f * 2];
                let mut w_bf16 = vec![0u8; rows * cols_f * 2];
                for i in 0..rows * cols_f {
                    let v = (((next() % 200) as i32) - 100) as f32 * 0.015;
                    // Encode F16 via round_f16 helper logic (use simple exact half values from table)
                    let f32_bits = v.to_bits();
                    let bf_bits = (f32_bits >> 16) as u16;
                    w_bf16[2 * i..2 * i + 2].copy_from_slice(&bf_bits.to_le_bytes());
                    let sign = ((f32_bits >> 16) & 0x8000) as u16;
                    let exp = ((f32_bits >> 23) & 0xFF) as i32;
                    let mant = f32_bits & 0x7F_FFFF;
                    let h_bits = if exp < 113 { sign } else { sign | (((exp - 112) as u16) << 10) | ((mant >> 13) as u16) };
                    w_f16[2 * i..2 * i + 2].copy_from_slice(&h_bits.to_le_bytes());
                }
                let pf16 = f16_matvec_program();
                let pbf16 = bf16_matvec_program();
                let x_f: Vec<f32> = (0..75 * cols_f).map(|i| ((i * 29 % 43) as f32 - 21.0) * 0.04).collect();
                let rf16_1 = pf16.run_cpu_f16(&x_f[..cols_f], &w_f16, rows, cols_f).unwrap();
                let gf16_1 = run_msl(&pf16.msl_f16(rows, cols_f), "keel_f16_matvec_f16", &w_f16, &x_f[..cols_f], rows, f16_grid(rows));
                let max_f16_1 = gf16_1.iter().zip(&rf16_1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_f16_1 < 1e-3, "f16 n=1 max_diff={max_f16_1}");
                let rbf16_1 = pbf16.run_cpu_bf16(&x_f[..cols_f], &w_bf16, rows, cols_f).unwrap();
                let gbf16_1 = run_msl(&pbf16.msl_bf16(rows, cols_f), "keel_bf16_matvec_bf16", &w_bf16, &x_f[..cols_f], rows, f16_grid(rows));
                let max_bf16_1 = gbf16_1.iter().zip(&rbf16_1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_bf16_1 < 1e-3, "bf16 n=1 max_diff={max_bf16_1}");

                let mut rf16_4 = Vec::new();
                let mut rbf16_4 = Vec::new();
                for p in 0..4 {
                    rf16_4.extend_from_slice(&pf16.run_cpu_f16(&x_f[p * cols_f..(p + 1) * cols_f], &w_f16, rows, cols_f).unwrap());
                    rbf16_4.extend_from_slice(&pbf16.run_cpu_bf16(&x_f[p * cols_f..(p + 1) * cols_f], &w_bf16, rows, cols_f).unwrap());
                }
                let gf16_4 = run_msl(&pf16.msl_f16_batch_ex(rows, cols_f, 4, true), "keel_f16_matvec_f16_b", &w_f16, &x_f[..4 * cols_f], 4 * rows, f16_batch_grid(rows, 4));
                assert!(gf16_4.iter().zip(&rf16_4).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 1e-3, "f16 k=4 mismatch");
                let gbf16_4 = run_msl(&pbf16.msl_bf16_batch_ex(rows, cols_f, 4, true), "keel_bf16_matvec_bf16_b", &w_bf16, &x_f[..4 * cols_f], 4 * rows, f16_batch_grid(rows, 4));
                assert!(gbf16_4.iter().zip(&rbf16_4).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 1e-3, "bf16 k=4 mismatch");

                let mut rf16_75 = Vec::new();
                let mut rbf16_75 = Vec::new();
                for p in 0..75 {
                    rf16_75.extend_from_slice(&pf16.run_cpu_f16(&x_f[p * cols_f..(p + 1) * cols_f], &w_f16, rows, cols_f).unwrap());
                    rbf16_75.extend_from_slice(&pbf16.run_cpu_bf16(&x_f[p * cols_f..(p + 1) * cols_f], &w_bf16, rows, cols_f).unwrap());
                }
                let gf16_75 = run_msl_2d(&pf16.msl_f16_batch_ex(rows, cols_f, 75, true), "keel_f16_matvec_f16_b", &w_f16, &x_f, 75 * rows, 75, mma_f16_grid_2d(rows, 75));
                assert!(gf16_75.iter().zip(&rf16_75).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 3e-2, "f16 k=75 mma mismatch");
                let gbf16_75 = run_msl_2d(&pbf16.msl_bf16_batch_ex(rows, cols_f, 75, true), "keel_bf16_matvec_bf16_b", &w_bf16, &x_f, 75 * rows, 75, mma_f16_grid_2d(rows, 75));
                assert!(gbf16_75.iter().zip(&rbf16_75).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 3e-2, "bf16 k=75 mma mismatch");
            }
        }
    }

    #[test]
    fn msl_v1_is_simdgroup_specialized() {
        let p = mlp_block_program();
        let src = p.msl_v1(12288, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v1"));
        assert!(src.contains("simd_sum(acc_a)"));
        assert!(src.contains("uchar4"));
        assert!(src.contains("thread_index_in_simdgroup"));
        // A group size a 16-weight chunk could straddle must fall
        // back to the exact scalar path.
        let odd = KernelBuilder::new("odd")
            .stage(Stage::TernaryMatVec { group: 24 })
            .build()
            .unwrap();
        assert!(!odd.msl_v1(64, 5120).contains("uchar4"));
    }

    #[test]
    fn msl_v2_is_threadgroup_tiled() {
        let p = mlp_block_program();
        let src = p.msl_v2(12288, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v2"));
        assert!(src.contains("threadgroup float xs[5120]"));
        assert!(src.contains("mem_threadgroup"));
        assert!(src.contains("simdgroup_index_in_threadgroup"));
        assert!(src.contains("uchar4"));
    }

    #[test]
    fn msl_v3_is_branchless_tiled() {
        let p = mlp_block_program();
        let src = p.msl_v3(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v3"));
        assert!(src.contains("threadgroup float xs[5120]"));
        assert!(src.contains("float(int((ba >> (r * 2u)) & 3u)) - 1.0f"));
        assert!(src.contains("xs4"));
        assert!(src.contains("red[16]"));
        assert!(src.contains("j += 512u"));
        assert!(!src.contains("{rpt"), "unresolved rpt placeholder");
        let r8 = p.msl_v3_rpt(17408, 5120, 8);
        assert!(r8.contains("red[8]") && r8.contains("j += 256u"));
        // Non-vec4 programs fall back to the v2 lowering, never a
        // broken v3.
        let odd = KernelBuilder::new("odd")
            .stage(Stage::TernaryMatVec { group: 24 })
            .build()
            .unwrap();
        assert!(odd.msl_v3(64, 5120).contains("kernel void keel_odd_v2"));
    }

    #[test]
    fn msl_v10_is_barrier_free_dual() {
        let p = dual_silu_program();
        let src = p.msl_v10();
        assert!(src.contains("kernel void keel_dual_silu_v10"));
        assert!(!src.contains("threadgroup_barrier"));
        assert!(!src.contains("threadgroup float"));
        assert!(!src.contains("threadgroup const"));
        assert!(src.contains("simd_sum(qg0)"));
        assert!(src.contains("simd_sum(qu0)"));
        assert!(src.contains("keel_f16(w + prm.gs"));
        assert!(src.contains("keel_f16(w + prm.ub"));
        assert!(src.contains("(tg_ / (1.0f + exp(-tg_))) * tu_"));
    }

    #[test]
    fn msl_v3_engine_uses_half_scales() {
        let p = mlp_block_program();
        let src = p.msl_v3_engine(17408, 5120, 32);
        assert!(src.contains("kernel void keel_mlp_block_v3e"));
        assert!(src.contains("device const half* scales_a"));
        assert!(src.contains("device const half* scales_b"));
        assert!(src.contains("const float sa = float(scales_a["));
        assert!(src.contains("const float sb = float(scales_b["));
        assert!(!src.contains("device const float* scales_a"));
        assert!(!src.contains("device const float* scales_b"));
    }

    #[test]
    fn msl_v4_is_two_rows_per_simdgroup() {
        let p = mlp_block_program();
        let src = p.msl_v4(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v4"));
        assert!(src.contains("rows_per_sg=2"));
        assert!(src.contains("acc_a0") && src.contains("acc_a1"));
        let odd = KernelBuilder::new("odd")
            .stage(Stage::TernaryMatVec { group: 24 })
            .build()
            .unwrap();
        // Fallback chain: v4 -> v3 -> v2 (v3 itself falls back when
        // the vec4 conditions fail), so the odd program lands on v2.
        assert!(odd.msl_v4(64, 5120).contains("kernel void keel_odd_v2"));
    }

    #[test]
    fn msl_v5_uses_vector_dot() {
        let p = mlp_block_program();
        let src = p.msl_v5(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v5"));
        assert!(src.contains("dot(xs4[j0 / 4u + 0u], (float4(cd) - 1.0f) * sa)"));
        assert!(src.contains("uint4(0u, 2u, 4u, 6u)"));
        let odd = KernelBuilder::new("odd")
            .stage(Stage::TernaryMatVec { group: 24 })
            .build()
            .unwrap();
        // Fallback chain v5 -> v3 -> v2 for non-vec4 programs.
        assert!(odd.msl_v5(64, 5120).contains("kernel void keel_odd_v2"));
    }

    #[test]
    fn msl_v6_splits_cols() {
        let p = mlp_block_program();
        let src = p.msl_v6(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v6"));
        assert!(src.contains("threadgroup float xs[2560]"));
        assert!(src.contains("split_cols=2"));
    }

    #[test]
    fn msl_v7_prefetches() {
        let p = mlp_block_program();
        let src = p.msl_v7(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v7"));
        assert!(src.contains("prefetch=1"));
        assert!(src.contains("ca_n"));
    }

    #[test]
    fn msl_v8_uses_lut() {
        let p = mlp_block_program();
        let src = p.msl_v8(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v8"));
        assert!(src.contains("threadgroup float4 lut[256]"));
        assert!(src.contains("lut_unpack=true"));
        assert!(src.contains("lut[ca.x] * sa"));
    }

    #[test]
    fn msl_v9_splits_row_across_simdgroups() {
        let p = mlp_block_program();
        let src = p.msl_v9(17408, 5120);
        assert!(src.contains("kernel void keel_mlp_block_v9"));
        assert!(src.contains("sg_per_row=2"));
        assert!(src.contains("part_a[sg + 1u]"));
    }

    #[test]
    fn fused_mlp_matches_unfused_composition() {
        let (rows, cols, group) = (64usize, 256usize, 128usize);
        let (wa, wb, x) = synthetic(rows, cols);
        let norm_w: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
        let gpr = cols.div_ceil(group);
        let scales_a: Vec<f32> = (0..rows * gpr).map(|i| 0.05 + (i % 5) as f32 * 0.01).collect();
        let scales_b: Vec<f32> = (0..rows * gpr).map(|i| 0.04 + (i % 3) as f32 * 0.01).collect();
        let prog = mlp_block_program();
        let fused = prog
            .run_cpu(&CpuInputs {
                x: &x,
                norm_w: Some(&norm_w),
                packed_a: &kernels::pack_ternary(&wa),
                scales_a: &scales_a,
                packed_b: Some(&kernels::pack_ternary(&wb)),
                scales_b: Some(&scales_b),
                rows,
                cols,
            })
            .unwrap();
        // Unfused reference: the exact composition the fused kernel replaces.
        let normed = kernels::rmsnorm(&x, &norm_w, 1e-6);
        let gate = kernels::ternary_matvec(
            &kernels::pack_ternary(&wa),
            &scales_a,
            &normed,
            rows,
            cols,
            group,
        );
        let up = kernels::ternary_matvec(
            &kernels::pack_ternary(&wb),
            &scales_b,
            &normed,
            rows,
            cols,
            group,
        );
        let want = kernels::silu_mul(&gate, &up);
        for (a, b) in fused.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-4, "fused {a} vs unfused {b}");
        }
    }

    #[test]
    fn single_matvec_matches_kernels() {
        let (rows, cols, group) = (32usize, 128usize, 128usize);
        let (wa, _, x) = synthetic(rows, cols);
        let scales: Vec<f32> = vec![0.25; rows];
        let prog = KernelBuilder::new("plain")
            .stage(Stage::TernaryMatVec { group })
            .build()
            .unwrap();
        let got = prog
            .run_cpu(&CpuInputs {
                x: &x,
                norm_w: None,
                packed_a: &kernels::pack_ternary(&wa),
                scales_a: &scales,
                packed_b: None,
                scales_b: None,
                rows,
                cols,
            })
            .unwrap();
        let want = kernels::ternary_matvec(
            &kernels::pack_ternary(&wa),
            &scales,
            &x,
            rows,
            cols,
            group,
        );
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    // ---- Q4-D stage 2: dense f32 stage, grouped norm, HC ops ----

    fn naive_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    }

    fn det_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 2001) as f32 - 1000.0) * 0.001
            })
            .collect()
    }

    #[test]
    fn f32_matvec_runner_matches_naive() {
        let (rows, cols) = (7, 24);
        let w = det_vec(rows * cols, 0xA5A5);
        let x = det_vec(cols, 0x1234);
        let got = f32_matvec_program("t_f32")
            .run_cpu_f32(&x, None, &w, rows, cols)
            .unwrap();
        let want = naive_matvec(&w, &x, rows, cols);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "f32 matvec {a} vs {b}");
        }
        // A quantized runner must refuse an f32-only program.
        assert!(f32_matvec_program("t_f32").run_cpu_q4(&x, None, &[], rows, cols).is_err());
    }

    #[test]
    fn grouped_norm_program_matches_per_segment_rmsnorm() {
        let (streams, seg, rows) = (3usize, 16usize, 5usize);
        let wide = streams * seg;
        let x = det_vec(wide, 0x777);
        let gamma = det_vec(wide, 0x999);
        let w = det_vec(rows * wide, 0x555);
        let prog = grouped_norm_f32_program("t_gn", 1e-6, streams);
        let got = prog.run_cpu_f32(&x, Some(&gamma), &w, rows, wide).unwrap();
        // Unfused composition: per-segment kernels::rmsnorm, then matvec.
        let mut xn = vec![0f32; wide];
        for s in 0..streams {
            let n = kernels::rmsnorm(&x[s * seg..(s + 1) * seg], &gamma[s * seg..(s + 1) * seg], 1e-6);
            xn[s * seg..(s + 1) * seg].copy_from_slice(&n);
        }
        let want = naive_matvec(&w, &xn, rows, wide);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "grouped norm chain {a} vs {b}");
        }
        // run_cpu_norm materializes the same normed vector.
        let normed = prog.run_cpu_norm(&x, Some(&gamma)).unwrap();
        for (a, b) in normed.iter().zip(xn.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn grouped_norm_builder_invariants() {
        // Not first -> rejected.
        assert!(KernelBuilder::new("bad")
            .stage(Stage::F32MatVec)
            .stage(Stage::GroupedRmsNorm { eps: 1e-6, streams: 2 })
            .build()
            .is_err());
        // Zero streams -> rejected.
        assert!(KernelBuilder::new("bad")
            .stage(Stage::GroupedRmsNorm { eps: 1e-6, streams: 0 })
            .stage(Stage::F32MatVec)
            .build()
            .is_err());
        // Paired with a quantized matvec -> rejected (f32 runner only).
        assert!(KernelBuilder::new("bad")
            .stage(Stage::GroupedRmsNorm { eps: 1e-6, streams: 2 })
            .stage(Stage::Q4MatVec)
            .build()
            .is_err());
    }

    #[test]
    fn hc_mix_matches_unfused_composition_both_forms() {
        let (streams, seg, lr) = (3usize, 8usize, 4usize);
        let wide = streams * seg;
        let eps = 1e-6f32;
        let x = det_vec(wide, 0x1111);
        let gamma = det_vec(wide, 0x2222);
        let up = det_vec(wide * lr, 0x3333);
        let prog = HcMixProgram::new(streams, lr, eps).unwrap();

        // Independent unfused composition of the same math.
        let mut xn = vec![0f32; wide];
        for s in 0..streams {
            let n = kernels::rmsnorm(&x[s * seg..(s + 1) * seg], &gamma[s * seg..(s + 1) * seg], eps);
            xn[s * seg..(s + 1) * seg].copy_from_slice(&n);
        }
        let scale = 1.0 / streams as f32;
        let finish = |lo_raw: &[f32], inj_raw: Option<&[f32]>| {
            let lo: Vec<f32> = lo_raw.iter().map(|v| keel_silu(v * scale)).collect();
            let gate = naive_matvec(&up, &lo, wide, lr);
            let mut mixed = vec![0f32; seg];
            for s in 0..streams {
                for i in 0..seg {
                    mixed[i] += xn[s * seg + i] * keel_sigmoid(gate[s * seg + i]);
                }
            }
            for v in mixed.iter_mut() {
                *v *= scale;
            }
            let inj = inj_raw.map(|r| r.iter().map(|v| v * scale).collect::<Vec<f32>>());
            (mixed, inj)
        };
        let check = |got: (Vec<f32>, Option<Vec<f32>>), want: (Vec<f32>, Option<Vec<f32>>)| {
            for (a, b) in got.0.iter().zip(want.0.iter()) {
                assert!((a - b).abs() < 1e-5, "hc mix {a} vs {b}");
            }
            match (got.1, want.1) {
                (Some(g), Some(w)) => {
                    for (a, b) in g.iter().zip(w.iter()) {
                        assert!((a - b).abs() < 1e-5, "hc inject {a} vs {b}");
                    }
                }
                (None, None) => {}
                _ => panic!("inject presence mismatch"),
            }
        };

        // Merged down_inject form.
        let di = det_vec((lr + streams) * wide, 0x4444);
        let li = naive_matvec(&di, &xn, lr + streams, wide);
        let want = finish(&li[..lr], Some(&li[lr..]));
        let got = prog
            .run_cpu(&x, &HcMixWeights { norm_w: &gamma, down_inject: Some(&di), down: None, inject: None, up: &up })
            .unwrap();
        check(got, want);

        // Separate down + inject form.
        let down = det_vec(lr * wide, 0x5555);
        let inj_m = det_vec(streams * wide, 0x6666);
        let lo_raw = naive_matvec(&down, &xn, lr, wide);
        let inj_raw = naive_matvec(&inj_m, &xn, streams, wide);
        let want = finish(&lo_raw, Some(&inj_raw));
        let got = prog
            .run_cpu(&x, &HcMixWeights { norm_w: &gamma, down_inject: None, down: Some(&down), inject: Some(&inj_m), up: &up })
            .unwrap();
        check(got, want);

        // Separate down-only form: no inject.
        let want = finish(&lo_raw, None);
        let got = prog
            .run_cpu(&x, &HcMixWeights { norm_w: &gamma, down_inject: None, down: Some(&down), inject: None, up: &up })
            .unwrap();
        check(got, want);
    }

    #[test]
    fn hc_combine_and_stream_embed_match_formulas() {
        let (streams, seg) = (4usize, 6usize);
        let wide = streams * seg;
        let res = det_vec(wide, 0x7777);
        let out = det_vec(seg, 0x8888);
        let inject = det_vec(streams, 0x9999);
        let got = HcCombineProgram::new(streams).unwrap().run_cpu(&res, &out, &inject).unwrap();
        for s in 0..streams {
            let wgt = 2.0 * keel_sigmoid(inject[s]);
            for i in 0..seg {
                let want = res[s * seg + i] + out[i] * wgt;
                assert!((got[s * seg + i] - want).abs() < 1e-6);
            }
        }
        // Zero inject -> weight exactly 1 per stream (plain add).
        let got = HcCombineProgram::new(streams)
            .unwrap()
            .run_cpu(&res, &out, &vec![0f32; streams])
            .unwrap();
        for s in 0..streams {
            for i in 0..seg {
                assert!((got[s * seg + i] - (res[s * seg + i] + out[i])).abs() < 1e-6);
            }
        }
        let table = det_vec(5 * seg, 0xAAAA);
        let emb = StreamEmbedProgram::new(streams).unwrap().run_cpu(&table, seg, 3).unwrap();
        assert_eq!(emb.len(), wide);
        for s in 0..streams {
            assert_eq!(&emb[s * seg..(s + 1) * seg], &table[3 * seg..4 * seg]);
        }
        assert!(StreamEmbedProgram::new(streams).unwrap().run_cpu(&table, seg, 5).is_err());
    }

    #[test]
    fn moe_block_matches_unfused_composition() {
        let (hidden, ne, k, eff, sff) = (6usize, 5usize, 2usize, 4usize, 3usize);
        let floor = 6.103515625e-5f32;
        let x = det_vec(hidden, 0x1111);
        let router = det_vec(ne * hidden, 0x2222);
        let gate_exps = det_vec(ne * eff * hidden, 0x3333);
        let up_exps = det_vec(ne * eff * hidden, 0x4444);
        let down_exps = det_vec(ne * hidden * eff, 0x5555);
        let gate_sh = det_vec(sff * hidden, 0x6666);
        let up_sh = det_vec(sff * hidden, 0x7777);
        let down_sh = det_vec(hidden * sff, 0x8888);
        let gate_inp = det_vec(hidden, 0x9999);
        let prog = MoeBlockProgram::new(ne, k, eff, Some(sff), floor).unwrap();
        assert!(prog.describe().contains("moe_block"));
        let got = prog
            .run_cpu(
                &x,
                &MoeWeights {
                    router: &router,
                    gate_exps: &gate_exps,
                    up_exps: &up_exps,
                    down_exps: &down_exps,
                    gate_shexp: Some(&gate_sh),
                    up_shexp: Some(&up_sh),
                    down_shexp: Some(&down_sh),
                    gate_inp_shexp: Some(&gate_inp),
                },
            )
            .unwrap();
        // Independent unfused composition of the same math.
        let mv = |w: &[f32], v: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|c| w[r * cols + c] * v[c]).sum::<f32>())
                .collect()
        };
        let logits = mv(&router, &x, ne, hidden);
        let probs = softmax_all(&logits).unwrap();
        let (sel, wts) = topk_renorm(&probs, k, floor).unwrap();
        let mut want = vec![0f32; hidden];
        for (idx, &e) in sel.iter().enumerate() {
            let g = mv(&gate_exps[e * eff * hidden..(e + 1) * eff * hidden], &x, eff, hidden);
            let u = mv(&up_exps[e * eff * hidden..(e + 1) * eff * hidden], &x, eff, hidden);
            let act: Vec<f32> = g.iter().zip(u.iter()).map(|(a, b)| keel_silu(*a) * b).collect();
            let d = mv(&down_exps[e * hidden * eff..(e + 1) * hidden * eff], &act, hidden, eff);
            for i in 0..hidden {
                want[i] += wts[idx] * d[i];
            }
        }
        let g = mv(&gate_sh, &x, sff, hidden);
        let u = mv(&up_sh, &x, sff, hidden);
        let act: Vec<f32> = g.iter().zip(u.iter()).map(|(a, b)| keel_silu(*a) * b).collect();
        let d = mv(&down_sh, &act, hidden, sff);
        let sg = shared_gate_epilogue(&gate_inp, &x).unwrap();
        for i in 0..hidden {
            want[i] += sg * d[i];
        }
        let maxd = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(maxd < 1e-6, "moe block vs unfused: {maxd}");
        // route() agrees with the composition's routing.
        let (rsel, rwts, rprobs) = prog.route(&x, &router).unwrap();
        assert_eq!(rsel, sel);
        assert_eq!(rwts, wts);
        assert_eq!(rprobs, probs);
    }

    #[test]
    fn moe_route_ties_break_by_index() {
        // Experts 0 and 1 share a router row, so their
        // probabilities are bitwise equal; the total order must
        // select the lower indices first, and the renorm splits
        // the selected mass evenly.
        let (ne, k) = (4usize, 2usize);
        let x = vec![0.5f32, -0.25, 1.0];
        let row = [0.3f32, 0.9, -0.6];
        let mut router = Vec::new();
        router.extend_from_slice(&row);
        router.extend_from_slice(&row);
        router.extend_from_slice(&[-3.0, 0.0, 0.0]);
        router.extend_from_slice(&[-4.0, 0.0, 0.0]);
        let prog = MoeBlockProgram::new(ne, k, 2, None, 6.103515625e-5).unwrap();
        let (sel, wts, probs) = prog.route(&x, &router).unwrap();
        assert_eq!(probs[0], probs[1]);
        assert_eq!(sel, vec![0, 1]);
        assert!((wts[0] - 0.5).abs() < 1e-6 && (wts[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn moe_renorm_floor_clamps_tiny_selected_mass() {
        // Near-uniform routing over 100k experts: the top-4 mass
        // (4e-5) sits below the 2^-14 floor, so the renorm must
        // divide by the floor, not the true sum.
        let (hidden, ne, k) = (2usize, 100_000usize, 4usize);
        let floor = 6.103515625e-5f32;
        let router = vec![0f32; ne * hidden];
        let x = vec![0.25f32, -0.5];
        let prog = MoeBlockProgram::new(ne, k, 1, None, floor).unwrap();
        let (sel, wts, probs) = prog.route(&x, &router).unwrap();
        assert_eq!(sel, vec![0, 1, 2, 3]);
        assert!((probs[0] - 1e-5).abs() < 1e-9);
        let want = 1e-5f32 / floor;
        for w in &wts {
            assert!((w - want).abs() < 1e-6, "weight {w} vs floor-clamped {want}");
        }
        // Without the clamp the weights would each be 0.25.
        assert!((wts[0] - 0.25).abs() > 0.05);
    }

    #[test]
    fn moe_block_rejects_bad_configs_and_weight_mismatches() {
        let floor = 6.103515625e-5f32;
        assert!(MoeBlockProgram::new(0, 1, 2, None, floor).is_err());
        assert!(MoeBlockProgram::new(4, 0, 2, None, floor).is_err());
        assert!(MoeBlockProgram::new(4, 5, 2, None, floor).is_err());
        assert!(MoeBlockProgram::new(4, 2, 0, None, floor).is_err());
        assert!(MoeBlockProgram::new(4, 2, 2, Some(0), floor).is_err());
        assert!(MoeBlockProgram::new(4, 2, 2, None, 0.0).is_err());
        assert!(MoeBlockProgram::new(4, 2, 2, None, 1.5).is_err());
        let (hidden, ne, eff) = (2usize, 2usize, 2usize);
        let x = vec![0.5f32, 0.25];
        let router = det_vec(ne * hidden, 0x1111);
        let gate = det_vec(ne * eff * hidden, 0x2222);
        let up = det_vec(ne * eff * hidden, 0x3333);
        let down = det_vec(ne * hidden * eff, 0x4444);
        let base = MoeWeights {
            router: &router,
            gate_exps: &gate,
            up_exps: &up,
            down_exps: &down,
            gate_shexp: None,
            up_shexp: None,
            down_shexp: None,
            gate_inp_shexp: None,
        };
        // No shared expert configured or supplied: runs.
        let plain = MoeBlockProgram::new(ne, 1, eff, None, floor).unwrap();
        assert_eq!(plain.run_cpu(&x, &base).unwrap().len(), hidden);
        // Configured but not supplied: named missing input.
        let with_shared = MoeBlockProgram::new(ne, 1, eff, Some(2), floor).unwrap();
        assert!(matches!(with_shared.run_cpu(&x, &base), Err(KeelError::MissingInput(_))));
        // Supplied but not configured: shape disagreement, loud.
        let sh = det_vec(2 * hidden, 0x5555);
        let shd = det_vec(hidden * 2, 0x6666);
        let gi = det_vec(hidden, 0x7777);
        let supplied = MoeWeights {
            router: &router,
            gate_exps: &gate,
            up_exps: &up,
            down_exps: &down,
            gate_shexp: Some(&sh),
            up_shexp: Some(&sh),
            down_shexp: Some(&shd),
            gate_inp_shexp: Some(&gi),
        };
        assert!(plain.run_cpu(&x, &supplied).is_err());
        // And the fully supplied shared configuration runs.
        assert_eq!(with_shared.run_cpu(&x, &supplied).unwrap().len(), hidden);
        // Truncated expert slab: shape error.
        let short = MoeWeights { gate_exps: &gate[..4], ..supplied };
        assert!(with_shared.run_cpu(&x, &short).is_err());
        // Epilogue guards.
        assert!(topk_renorm(&[0.5, 0.5], 3, floor).is_err());
        assert!(topk_renorm(&[0.5, 0.5], 1, 0.0).is_err());
        assert!(shared_gate_epilogue(&[1.0], &[1.0, 2.0]).is_err());
        assert!(softmax_all(&[]).is_err());
    }

    // -----------------------------------------------------------------
    // Q4-D stage 4: DeltaNet program gates.
    //
    // The pairing gate is the one that matters most, so it is
    // built to be incapable of passing vacuously: an
    // independent hand computation (per-head 2D state, naive
    // loops, written from the block's math) is run under BOTH
    // K-head pairings on a configuration where they provably
    // differ (k_heads 2 < v_heads 4, axis-aligned q/k heads
    // whose normalized dot products are 0 for head pair 0 and
    // 1 for head pair 1), and the test asserts (a) the two
    // hand results differ materially in both the step output
    // and the post-step state, (b) the program under Tiled
    // matches the tiled hand result, (c) the program under
    // Grouped matches the grouped hand result — the parameter
    // is real, and the arch's selection is the tiled one.
    // -----------------------------------------------------------------

    /// Independent DeltaNet step, written from the math with
    /// per-head 2D state. Returns (y, yg, out, state_out).
    /// Shares no code with DeltaNetProgram::run_cpu.
    fn delta_hand(
        pairing: DeltaPairing,
        gate: DeltaGate,
        d: usize,
        nk: usize,
        nv: usize,
        kern: usize,
        eps: f32,
        x: &[f32],
        w: &DeltaNetWeights,
        hist_in: &[Vec<f32>],
        s_in: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let hidden = x.len();
        let (kd, vd) = (d * nk, d * nv);
        let conv_dim = 2 * kd + vd;
        let mv = |mat: &[f32], v: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|c| mat[r * cols + c] * v[c]).sum())
                .collect()
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigm = |v: f32| 1.0 / (1.0 + (-v).exp());
        let splus = |v: f32| {
            if v > 20.0 { v } else { (1.0 + (-v.abs()).exp()).ln() + v.max(0.0) }
        };
        let qkvz = mv(w.qkv_gate, x, conv_dim + vd, hidden);
        let ba = mv(w.beta_alpha, x, 2 * nv, hidden);
        let (qkv, z) = qkvz.split_at(conv_dim);
        let mut conv = vec![0f32; conv_dim];
        for c in 0..conv_dim {
            let mut acc = w.conv1d[c * kern + (kern - 1)] * qkv[c];
            for (j, h) in hist_in.iter().enumerate() {
                acc += w.conv1d[c * kern + j] * h[c];
            }
            conv[c] = silu(acc);
        }
        // Per-head state as 2D matrices [dv][dk].
        let mut s: Vec<Vec<Vec<f32>>> = (0..nv)
            .map(|hv| {
                (0..d)
                    .map(|dv| s_in[hv * d * d + dv * d..hv * d * d + (dv + 1) * d].to_vec())
                    .collect()
            })
            .collect();
        let mut y = vec![0f32; vd];
        for hv in 0..nv {
            let kh = match pairing {
                DeltaPairing::Tiled => hv % nk,
                DeltaPairing::Grouped => hv / (nv / nk),
            };
            let norm = |seg: &[f32]| -> Vec<f32> {
                let inv = 1.0 / (seg.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                seg.iter().map(|v| v * inv).collect()
            };
            let qn = norm(&conv[kh * d..(kh + 1) * d]);
            let kn = norm(&conv[kd + kh * d..kd + (kh + 1) * d]);
            let v = &conv[2 * kd + hv * d..2 * kd + (hv + 1) * d];
            let g = (splus(ba[nv + hv] + w.dt_bias[hv]) * w.ssm_a[hv]).exp();
            let beta = sigm(ba[hv]);
            for dv in 0..d {
                for dk in 0..d {
                    s[hv][dv][dk] *= g;
                }
                let dot: f32 = (0..d).map(|dk| s[hv][dv][dk] * kn[dk]).sum();
                let delta = (v[dv] - dot) * beta;
                for dk in 0..d {
                    s[hv][dv][dk] += kn[dk] * delta;
                }
            }
            let scale = 1.0 / (d as f32).sqrt();
            for dv in 0..d {
                let acc: f32 = (0..d).map(|dk| s[hv][dv][dk] * qn[dk]).sum();
                y[hv * d + dv] = acc * scale;
            }
        }
        let mut yg = vec![0f32; vd];
        for hv in 0..nv {
            let seg = &y[hv * d..(hv + 1) * d];
            let ms = seg.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for i in 0..d {
                let gv = match gate {
                    DeltaGate::Sigmoid => sigm(z[hv * d + i]),
                    DeltaGate::Silu => silu(z[hv * d + i]),
                };
                yg[hv * d + i] = seg[i] * inv * w.norm[i] * gv;
            }
        }
        let out = mv(w.out, &yg, hidden, vd);
        let s_out: Vec<f32> = s.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().cloned())).collect();
        (y, yg, out, s_out)
    }

    fn delta_maxd(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    /// The discriminating configuration: d=2, nk=2, nv=4,
    /// K=2, hidden=1. q/k heads are axis-aligned so their
    /// normalized dot products are exactly 0 (pair 0) and 1
    /// (pair 1) — v-heads 1 and 2 swap K heads between the
    /// pairings, so tiled and grouped MUST disagree.
    fn delta_synth() -> (Vec<f32>, DeltaNetWeights<'static>, usize, usize, usize, usize, usize) {
        // Leaked slices keep the test free of lifetime fuss;
        // the values are the fixture of the gate.
        fn leak(v: Vec<f32>) -> &'static [f32] {
            Box::leak(v.into_boxed_slice())
        }
        let (d, nk, nv, kern) = (2usize, 2usize, 4usize, 2usize);
        let q: [f32; 4] = [2.0, 0.0, 1.0, 0.0];
        let k: [f32; 4] = [0.0, 3.0, 1.5, 0.0];
        let v: [f32; 8] = [0.7, -0.4, 1.2, 0.9, -0.6, 2.0, 0.3, 0.3];
        let z: [f32; 8] = [0.5, -1.0, 2.0, 0.0, -0.5, 1.0, 0.25, -2.0];
        let mut qkvz = Vec::new();
        qkvz.extend_from_slice(&q);
        qkvz.extend_from_slice(&k);
        qkvz.extend_from_slice(&v);
        qkvz.extend_from_slice(&z);
        let conv1d: Vec<f32> = (0..16).flat_map(|_| [0.0, 1.0]).collect();
        let w = DeltaNetWeights {
            qkv_gate: leak(qkvz),
            conv1d: leak(conv1d),
            beta_alpha: leak(vec![0.0; 8]),
            ssm_a: leak(vec![-1.0; 4]),
            dt_bias: leak(vec![0.0; 4]),
            norm: leak(vec![1.0; 2]),
            out: leak(vec![1.0; 8]),
        };
        (vec![1.0], w, d, nk, nv, kern, 1)
    }

    #[test]
    fn delta_pairing_gate_discriminates_and_follows_tiled() {
        let (x, w, d, nk, nv, kern, _h) = delta_synth();
        let eps = 1e-6f32;
        let (kd, vd) = (d * nk, d * nv);
        let conv_dim = 2 * kd + vd;
        let hist0 = vec![vec![0f32; conv_dim]; kern - 1];
        let s0 = vec![0f32; nv * d * d];

        let (yt, ygt, outt, st) =
            delta_hand(DeltaPairing::Tiled, DeltaGate::Sigmoid, d, nk, nv, kern, eps, &x, &w, &hist0, &s0);
        let (yg, ygg, _outg, sg) =
            delta_hand(DeltaPairing::Grouped, DeltaGate::Sigmoid, d, nk, nv, kern, eps, &x, &w, &hist0, &s0);
        // The gate is not vacuous: the pairings provably
        // differ, in the step output AND in the post-step
        // per-head state.
        assert!(
            delta_maxd(&yt, &yg) > 1e-3,
            "pairings must differ in y: tiled {yt:?} grouped {yg:?}"
        );
        assert!(
            delta_maxd(&st, &sg) > 1e-3,
            "pairings must differ in state: tiled {st:?} grouped {sg:?}"
        );
        assert!(yt[2 * d] == 0.0 && yg[2 * d] != 0.0, "hv=2 is the tiled-zero head");

        // The program under Tiled follows the tiled hand
        // computation on every compared surface.
        let prog_t = DeltaNetProgram::new(d, nk, nv, kern, eps, DeltaGate::Sigmoid, DeltaPairing::Tiled)
            .unwrap();
        let mut state = DeltaState::new(kern, conv_dim, nv * d * d);
        let r = prog_t.run_cpu(&x, &w, &mut state).unwrap();
        assert!(delta_maxd(&r.y, &yt) < 1e-6, "program y vs tiled hand");
        assert!(delta_maxd(&r.yg, &ygt) < 1e-6, "program yg vs tiled hand");
        assert!(delta_maxd(&r.out, &outt) < 1e-6, "program out vs tiled hand");
        assert!(delta_maxd(&state.s, &st) < 1e-6, "program state vs tiled hand");
        // And it does NOT follow the grouped result.
        assert!(delta_maxd(&r.y, &yg) > 1e-3, "program y must not match grouped");
        assert!(delta_maxd(&state.s, &sg) > 1e-3, "program state must not match grouped");

        // The Grouped parameter is real: selected, the same
        // program matches the grouped hand computation.
        let prog_g = DeltaNetProgram::new(d, nk, nv, kern, eps, DeltaGate::Sigmoid, DeltaPairing::Grouped)
            .unwrap();
        let mut state_g = DeltaState::new(kern, conv_dim, nv * d * d);
        let rg = prog_g.run_cpu(&x, &w, &mut state_g).unwrap();
        assert!(delta_maxd(&rg.y, &yg) < 1e-6);
        assert!(delta_maxd(&state_g.s, &sg) < 1e-6);

        // The gate parameter is real and post-step: switching
        // to SiLU leaves y and the state untouched and moves
        // only the gated-norm output, to the silu hand result.
        let (yt2, ygt2, _o2, st2) =
            delta_hand(DeltaPairing::Tiled, DeltaGate::Silu, d, nk, nv, kern, eps, &x, &w, &hist0, &s0);
        assert_eq!(yt2, yt);
        assert_eq!(st2, st);
        assert!(delta_maxd(&ygt2, &ygt) > 1e-3, "gate modes must differ in yg");
        let prog_s = DeltaNetProgram::new(d, nk, nv, kern, eps, DeltaGate::Silu, DeltaPairing::Tiled)
            .unwrap();
        let mut state_s = DeltaState::new(kern, conv_dim, nv * d * d);
        let rs = prog_s.run_cpu(&x, &w, &mut state_s).unwrap();
        assert!(delta_maxd(&rs.y, &yt) < 1e-6);
        assert!(delta_maxd(&rs.yg, &ygt2) < 1e-6);
        assert!(delta_maxd(&state_s.s, &st) < 1e-6);
    }

    #[test]
    fn delta_arena_reset_snapshot_restore() {
        let prog = DeltaNetProgram::new(16, 2, 4, 4, 1e-6, DeltaGate::Sigmoid, DeltaPairing::Tiled)
            .unwrap();
        let mut arena = DeltaStateArena::new(&prog, 3);
        // Byte accounting: per layer (K-1)*conv_dim + nv*d*d
        // f32 = (3*128 + 4*256) * 4 = 5632; x3 layers.
        assert_eq!(prog.conv_dim(), 128);
        assert_eq!(arena.total_bytes(), 3 * 5632);
        arena.layers[1].s[7] = 3.25;
        arena.layers[1].conv_hist[0][5] = -1.5;
        let snap = arena.snapshot();
        arena.layers[1].s[7] = 9.0;
        arena.layers[2].s[0] = 1.0;
        arena.restore(&snap).unwrap();
        assert_eq!(arena.layers[1].s[7], 3.25);
        assert_eq!(arena.layers[1].conv_hist[0][5], -1.5);
        assert_eq!(arena.layers[2].s[0], 0.0);
        // Wrong slot count is a loud error.
        assert!(arena.restore(&snap[..2]).is_err());
        // A slot of the wrong shape is a loud error.
        let mut bad = snap.clone();
        bad[0].s.truncate(4);
        assert!(arena.restore(&bad).is_err());
        arena.reset();
        assert!(arena.layers.iter().all(|l| l.s.iter().all(|&v| v == 0.0)));
        assert!(arena
            .layers
            .iter()
            .all(|l| l.conv_hist.iter().all(|r| r.iter().all(|&v| v == 0.0))));
    }

    #[test]
    fn delta_program_validation() {
        // Grouped pairing needs an integral head ratio.
        assert!(DeltaNetProgram::new(2, 3, 4, 2, 1e-6, DeltaGate::Sigmoid, DeltaPairing::Grouped)
            .is_err());
        assert!(DeltaNetProgram::new(2, 3, 4, 2, 1e-6, DeltaGate::Sigmoid, DeltaPairing::Tiled)
            .is_ok());
        assert!(DeltaNetProgram::new(2, 2, 4, 2, 0.0, DeltaGate::Sigmoid, DeltaPairing::Tiled)
            .is_err());
        assert!(DeltaNetProgram::new(0, 2, 4, 2, 1e-6, DeltaGate::Sigmoid, DeltaPairing::Tiled)
            .is_err());
        // Truncated weights and a wrong-shaped state are loud.
        let (x, w, d, nk, nv, kern, _h) = delta_synth();
        let prog = DeltaNetProgram::new(d, nk, nv, kern, 1e-6, DeltaGate::Sigmoid, DeltaPairing::Tiled)
            .unwrap();
        let conv_dim = prog.conv_dim();
        let short = DeltaNetWeights { norm: &w.norm[..1], ..w };
        let mut state = DeltaState::new(kern, conv_dim, prog.state_len());
        assert!(prog.run_cpu(&x, &short, &mut state).is_err());
        let mut bad_state = DeltaState::new(kern, conv_dim, prog.state_len() - 1);
        assert!(prog.run_cpu(&x, &w, &mut bad_state).is_err());
        // describe() names the MSL family and the parameters.
        let desc = prog.describe();
        assert!(desc.contains("delta_step_g") && desc.contains("pairing=tiled"));
        assert!(desc.contains("delta_gnorm_g") && desc.contains("gate=sigmoid"));
    }

    // ---- Stage 5: attention / indexer / PLE unit gates ----

    fn attn_maxd(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    /// Deterministic pseudo-random f32 vector in [-1, 1).
    fn attn_synth(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 9) as f32 / (1u32 << 23) as f32) - 1.0
            })
            .collect()
    }

    #[test]
    fn indexer_select_ties_cap_and_tail() {
        // block 2, top_k 4 positions -> budget 2 blocks.
        let idx = LightningIndexerProgram::new(1, 4, 2, 2, 4, 1e-6).unwrap();
        assert_eq!(idx.block_budget(), 2);
        // Scores tie between blocks 0 and 1: the lower index
        // ranks first; both fit the budget here.
        let keep = idx.select(&[0.5, 0.5, 0.25], 6);
        assert_eq!(keep, vec![0, 1, 2, 3, 6]);
        // Budget binds: only the best block survives, plus tail.
        let idx1 = LightningIndexerProgram::new(1, 4, 2, 2, 2, 1e-6).unwrap();
        assert_eq!(idx1.select(&[0.1, 0.9, 0.5], 7), vec![2, 3, 6, 7]);
        // No completed blocks: the tail is everything.
        assert_eq!(idx.select(&[], 3), vec![0, 1, 2, 3]);
        // Negative scores still rank (ReLU happens in scores(),
        // not in select): the least-negative block wins.
        assert_eq!(idx1.select(&[-3.0, -1.0], 4), vec![2, 3, 4]);
    }

    #[test]
    fn indexer_pool_and_score_match_hand_math() {
        // heads 1, dim 4, rope_dim 2, block 2.
        let idx = LightningIndexerProgram::new(1, 4, 2, 2, 8, 1e-6).unwrap();
        let gamma = vec![1.0f32; 4];
        let inv_freq = vec![0.5f32, 0.25];
        let rows = vec![vec![1.0, 2.0, 3.0, 4.0], vec![3.0, 2.0, 1.0, 0.0]];
        let pooled = idx.pool(&rows, 0, &gamma, &inv_freq).unwrap();
        // Mean row is [2,2,2,2]; rms norm of a constant vector
        // with gamma 1 is [1,1,1,1] (up to eps); rope at pos 0
        // is the identity.
        assert!(attn_maxd(&pooled, &[1.0, 1.0, 1.0, 1.0]) < 1e-5, "pooled {pooled:?}");
        // Score of the pooled key against itself: relu(4)/2 = 2.
        let sc = idx.scores(&pooled, &[pooled.clone()]).unwrap();
        assert!((sc[0] - 2.0).abs() < 1e-4, "score {}", sc[0]);
        // A query orthogonal in the ReLU sense contributes 0.
        let neg = vec![-1.0f32; 4];
        let sc2 = idx.scores(&neg, &[pooled]).unwrap();
        assert_eq!(sc2[0], 0.0);
        // Pool rejects a short block loudly.
        assert!(idx.pool(&rows[..1], 0, &gamma, &inv_freq).is_err());
    }

    #[test]
    fn full_attn_dense_matches_naive_and_modes_differ() {
        // hidden 8, heads 2, kv_heads 1, head_dim 4, rope_dim 4.
        let (hidden, nh, nkv, hd) = (8usize, 2usize, 1usize, 4usize);
        let eps = 1e-6f32;
        let inv_freq: Vec<f32> =
            (0..2).map(|i| 10000f32.powf(-2.0 * i as f32 / 4.0)).collect();
        let (qw, kw, vw, qn, kn, ow) = (
            attn_synth(nh * 2 * hd * hidden, 11),
            attn_synth(nkv * hd * hidden, 22),
            attn_synth(nkv * hd * hidden, 33),
            attn_synth(hd, 44),
            attn_synth(hd, 55),
            attn_synth(hidden * nh * hd, 66),
        );
        let w = AttnWeights {
            q: &qw,
            k: &kw,
            v: &vw,
            q_norm: &qn,
            k_norm: &kn,
            out: &ow,
            indexer: None,
        };
        let dense =
            FullAttnProgram::new(nh, nkv, hd, 4, eps, AttnSelection::Dense).unwrap();
        let mut cache = AttnCache::new();
        let mut naive_k: Vec<Vec<f32>> = Vec::new();
        let mut naive_v: Vec<Vec<f32>> = Vec::new();
        for pos in 0..5usize {
            let x = attn_synth(hidden, 100 + pos as u32);
            let r = dense.run_cpu(&x, &w, None, &inv_freq, &mut cache, pos).unwrap();
            assert_eq!(r.keep, (0..=pos).collect::<Vec<usize>>());
            assert!(r.scores.is_none());
            // Naive dense recomputation from the raw weights.
            let mv = |wm: &[f32], rows: usize| -> Vec<f32> {
                (0..rows)
                    .map(|o| {
                        let mut acc = 0f32;
                        for i in 0..hidden {
                            acc += wm[o * hidden + i] * x[i];
                        }
                        acc
                    })
                    .collect()
            };
            let qf = mv(&qw, nh * 2 * hd);
            let mut q = vec![0f32; nh * hd];
            let mut gate = vec![0f32; nh * hd];
            for h in 0..nh {
                q[h * hd..(h + 1) * hd].copy_from_slice(&qf[h * 2 * hd..h * 2 * hd + hd]);
                gate[h * hd..(h + 1) * hd]
                    .copy_from_slice(&qf[h * 2 * hd + hd..(h + 1) * 2 * hd]);
            }
            let nrm = |v: &[f32], g: &[f32]| -> Vec<f32> {
                let ms = v.iter().map(|t| t * t).sum::<f32>() / v.len() as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                v.iter().zip(g.iter()).map(|(t, gg)| t * inv * gg).collect()
            };
            for h in 0..nh {
                let n = nrm(&q[h * hd..(h + 1) * hd], &qn);
                q[h * hd..(h + 1) * hd].copy_from_slice(&n);
                keel_rope_neox(&mut q[h * hd..(h + 1) * hd], pos, 4, &inv_freq);
            }
            let mut k = mv(&kw, nkv * hd);
            for h in 0..nkv {
                let n = nrm(&k[h * hd..(h + 1) * hd], &kn);
                k[h * hd..(h + 1) * hd].copy_from_slice(&n);
                keel_rope_neox(&mut k[h * hd..(h + 1) * hd], pos, 4, &inv_freq);
            }
            naive_k.push(k);
            naive_v.push(mv(&vw, nkv * hd));
            let scale = 1.0 / (hd as f32).sqrt();
            let mut mixed = vec![0f32; nh * hd];
            for h in 0..nh {
                let mut sc: Vec<f32> = (0..=pos)
                    .map(|t| {
                        let mut dot = 0f32;
                        for i in 0..hd {
                            dot += q[h * hd + i] * naive_k[t][i];
                        }
                        dot * scale
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for (j, t) in (0..=pos).enumerate() {
                    let wgt = sc[j] / sum;
                    for i in 0..hd {
                        mixed[h * hd + i] += wgt * naive_v[t][i];
                    }
                }
                for i in 0..hd {
                    mixed[h * hd + i] *= keel_sigmoid(gate[h * hd + i]);
                }
            }
            assert!(attn_maxd(&r.mixed, &mixed) < 1e-6, "mixed diff at pos {pos}");
            // The program's out is the projection of its mixed.
            let proj = f32_matvec_program("attn_out_check")
                .run_cpu_f32(&r.mixed, None, &ow, hidden, nh * hd)
                .unwrap();
            assert!(attn_maxd(&r.out, &proj) < 1e-6);
            assert_eq!(cache.positions(), pos + 1);
        }
        // Validation: bad geometry is loud.
        assert!(FullAttnProgram::new(3, 2, 4, 4, eps, AttnSelection::Dense).is_err());
        assert!(FullAttnProgram::new(2, 1, 4, 6, eps, AttnSelection::Dense).is_err());
        assert!(FullAttnProgram::new(2, 1, 4, 4, 0.0, AttnSelection::Dense).is_err());
        // The lockstep contract is loud too.
        let x = attn_synth(hidden, 7);
        let mut fresh = AttnCache::new();
        assert!(dense.run_cpu(&x, &w, None, &inv_freq, &mut fresh, 3).is_err());
    }

    #[test]
    fn ple_inject_matches_unfused_composition() {
        // hidden 4, streams 2, emb 6, kernel 3, dilation 2.
        let (h, hc, emb_w, kern, dil) = (4usize, 2usize, 6usize, 3usize, 2usize);
        let wide = h * hc;
        let eps = 1e-6f32;
        let prog = PleInjectProgram::new(h, hc, emb_w, kern, dil, eps).unwrap();
        assert_eq!(prog.hist_len(), 4);
        let (kw, vw, nk, nq, nc, cw) = (
            attn_synth(wide * emb_w, 201),
            attn_synth(h * emb_w, 202),
            attn_synth(wide, 203),
            attn_synth(wide, 204),
            attn_synth(wide, 205),
            attn_synth(wide * kern, 206),
        );
        let w = PleWeights {
            key: &kw,
            value: &vw,
            norm_key: &nk,
            norm_query: &nq,
            norm_conv: &nc,
            conv1d: &cw,
        };
        let mut state = PleConvState::new();
        let mut hist: Vec<Vec<f32>> = Vec::new();
        for step in 0..4usize {
            let emb = attn_synth(emb_w, 300 + step as u32);
            let res = attn_synth(wide, 400 + step as u32);
            let r = prog.run_cpu(&emb, &res, &w, &mut state).unwrap();
            // Unfused composition from the same formulas.
            let mv = |wm: &[f32], inp: &[f32], rows: usize, cols: usize| -> Vec<f32> {
                (0..rows)
                    .map(|o| {
                        let mut acc = 0f32;
                        for i in 0..cols {
                            acc += wm[o * cols + i] * inp[i];
                        }
                        acc
                    })
                    .collect()
            };
            let gn = |v: &[f32], g: &[f32]| -> Vec<f32> {
                let mut out = vec![0f32; wide];
                for s in 0..hc {
                    let seg = &v[s * h..(s + 1) * h];
                    let ms = seg.iter().map(|t| t * t).sum::<f32>() / h as f32;
                    let inv = 1.0 / (ms + eps).sqrt();
                    for i in 0..h {
                        out[s * h + i] = seg[i] * inv * g[s * h + i];
                    }
                }
                out
            };
            let key = gn(&mv(&kw, &emb, wide, emb_w), &nk);
            let query = gn(&res, &nq);
            let value = mv(&vw, &emb, h, emb_w);
            let mut gated = vec![0f32; wide];
            for s in 0..hc {
                let mut dot = 0f32;
                for i in 0..h {
                    dot += key[s * h + i] * query[s * h + i];
                }
                let sc = dot / (h as f32).sqrt();
                let gate = keel_sigmoid(sc.signum() * sc.abs().max(1e-6).sqrt());
                for i in 0..h {
                    gated[s * h + i] = value[i] * gate;
                }
            }
            let normed = gn(&gated, &nc);
            let hist_len = (kern - 1) * dil;
            if hist.len() < hist_len {
                hist = vec![vec![0f32; wide]; hist_len];
            }
            let mut conv = vec![0f32; wide];
            for c in 0..wide {
                let mut acc = 0f32;
                for k in 0..kern {
                    let lag = (kern - 1 - k) * dil;
                    let src = if lag == 0 { normed[c] } else { hist[hist_len - lag][c] };
                    acc += cw[c * kern + k] * src;
                }
                conv[c] = keel_silu(acc);
            }
            hist.push(normed.clone());
            hist.remove(0);
            let mut res_out = res.clone();
            for i in 0..wide {
                res_out[i] += gated[i] + conv[i];
            }
            assert!(attn_maxd(&r.key, &key) < 1e-6, "key step {step}");
            assert!(attn_maxd(&r.gated, &gated) < 1e-6, "gated step {step}");
            assert!(attn_maxd(&r.conv, &conv) < 1e-6, "conv step {step}");
            assert!(attn_maxd(&r.res_out, &res_out) < 1e-6, "res step {step}");
            assert_eq!(state.hist.len(), hist_len);
        }
        // Validation + shape loudness.
        assert!(PleInjectProgram::new(0, 2, 6, 3, 2, eps).is_err());
        assert!(PleInjectProgram::new(4, 2, 6, 3, 0, eps).is_err());
        let bad = PleWeights { key: &kw[..4], ..w };
        let mut st = PleConvState::new();
        assert!(prog.run_cpu(&attn_synth(emb_w, 1), &attn_synth(wide, 2), &bad, &mut st).is_err());
    }
}
