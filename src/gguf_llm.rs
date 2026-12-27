//! Generalized GGUF Transformer runtime on top of `core::Runtime` + Keel Metal kernels.
//!
//! Architecture-agnostic driver covering mainstream GGUF model families:
//! - `qwen3` (QK-norm, NeoX RoPE, SwiGLU, GQA, tied/untied lm_head)
//! - `qwen3moe` (same attention, softmax top-k experts resident in the weight arena)
//! - `qwen2` (optional QKV biases, NeoX RoPE, SwiGLU, GQA)
//! - `llama` (Llama-2 / Llama-3 / Llama-3.2 with optional `rope_freqs.weight`, interleaved RoPE, SwiGLU)
//! - `mistral` / `deepseek` / `starcoder2` / standard pre-norm SwiGLU GGUFs
//!
//! Supports mixed-quantization GGUFs (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F32`) directly
//! inside a `StorageModePrivate` Metal weight arena with:
//! - Keel statically specialized `n=1` and batched `verify(k)` kernels
//! - One-dispatch `StdPrep` (optional QK-norm + RoPE + KV append) & `ResNorm` (residual + next RMSNorm)
//! - Zero-bubble async GPU decode (`encode_tokens_greedy_async`)
//! - Batched prefill (`k <= 8`)
//! - Lossless zero-RAM N-gram speculation (`generate_spec_ngram`)
//! - Lossless draft-model speculative decoding (`generate_spec_draft`, target + draft)

use crate::core::{align256, Act, Fmt, Graph, KvFmt, KvState, Op, Prologue, Runtime, TensorRef};
use crate::gguf::{parse_typed, parse_vocab, TensorInfo, TypedHeader};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::Path;

const MAX_BATCH: usize = 512;
const MAX_SPEC_BATCH: usize = 8;
/// ROUND9 (copy-only): grouped/batched MoE prefill chunk width and
/// grouped expert-row arena capacity (worst case T*k assignments +
/// one pad row per expert, far under this bound).
const MOE_PREFILL_T: usize = 512;
const MOE_PREFILL_ROWS: usize = 5120;

/// PHASE36: in-process override for the prefill-GEMM gate
/// harness (-1 = env decides, 0 = forced off, 1 = forced on).
static PREFILL_GEMM_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_prefill_gemm_override(v: i32) {
    PREFILL_GEMM_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn prefill_gemm_override() -> i32 {
    PREFILL_GEMM_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// PHASE37: in-process override for the grouped expert GEMM gate
/// harness (-1 = env decides, 0 = forced off, 1 = forced on).
static EXPERT_GEMM_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_expert_gemm_override(v: i32) {
    EXPERT_GEMM_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn expert_gemm_override() -> i32 {
    EXPERT_GEMM_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// PHASE39: in-process override for the hybrid expert split gate
/// (-1 = unset, 0 = forced off, 1 = forced on).
static P39_HYBRID_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_p39_hybrid_override(v: i32) {
    P39_HYBRID_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn p39_hybrid_override() -> i32 {
    P39_HYBRID_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// PHASE41: in-process override for the flat-tile FP16-MMA expert
/// stage gate (-1 = env decides, 0 = forced off, 1 = forced on).
static P41_TILE32_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_p41_tile32_override(v: i32) {
    P41_TILE32_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn p41_tile32_override() -> i32 {
    P41_TILE32_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// PHASE38: in-process override for the FA2-MMA prefill attention
/// gate harness (-1 = env decides, 0 = forced off, 1 = forced on).
static ATTN_FA2_OVERRIDE: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

pub fn set_attn_fa2_override(v: i32) {
    ATTN_FA2_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn attn_fa2_override() -> i32 {
    ATTN_FA2_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Read-only mmap wrapper (zero extra dependencies; Unix mmap + Windows MapViewOfFile).
struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: *mut std::ffi::c_void,
    _file: File,
}

#[cfg(windows)]
mod win_mmap {
    use std::ffi::c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(
            hFile: *mut c_void,
            lpAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        pub fn CloseHandle(hObject: *mut c_void) -> i32;
    }
}

impl MmapFile {
    fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "empty file"));
        }
        #[cfg(unix)]
        {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self { ptr: ptr as *const u8, len, _file: file })
        }
        #[cfg(windows)]
        unsafe {
            let mapping = win_mmap::CreateFileMappingW(
                file.as_raw_handle() as *mut std::ffi::c_void,
                std::ptr::null(),
                win_mmap::PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let ptr = win_mmap::MapViewOfFile(mapping, win_mmap::FILE_MAP_READ, 0, 0, len);
            if ptr.is_null() {
                win_mmap::CloseHandle(mapping);
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self { ptr: ptr as *const u8, len, mapping, _file: file })
        }
    }
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// A GGUF model file set (Q4-A split support): one mmap per shard —
/// exactly one for a single-file model — behind a merged tensor
/// directory with per-tensor shard routing. Single-file models resolve
/// every tensor into the one mmap at the same offsets the pre-split
/// loader used, so existing architectures read byte-identical data.
pub struct GgufModel {
    pub hdr: TypedHeader,
    mmaps: Vec<MmapFile>,
    data_starts: Vec<u64>,
    tensor_shard: Vec<usize>,
}

impl GgufModel {
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        match crate::gguf::SplitSet::open(path.as_ref())? {
            Some(set) => {
                let (hdr, tensor_shard) = set.merged_header()?;
                let mut mmaps = Vec::with_capacity(set.paths.len());
                let mut data_starts = Vec::with_capacity(set.paths.len());
                for (p, h) in set.paths.iter().zip(set.headers.iter()) {
                    mmaps.push(MmapFile::open(p)?);
                    data_starts.push(h.data_start);
                }
                Ok(Self { hdr, mmaps, data_starts, tensor_shard })
            }
            None => {
                let mut f = std::io::BufReader::new(File::open(path.as_ref())?);
                let hdr = parse_typed(&mut f)?;
                drop(f);
                let data_start = hdr.data_start;
                let n = hdr.tensors.len();
                let mmap = MmapFile::open(path.as_ref())?;
                Ok(Self {
                    hdr,
                    mmaps: vec![mmap],
                    data_starts: vec![data_start],
                    tensor_shard: vec![0; n],
                })
            }
        }
    }

    pub fn shard_count(&self) -> usize {
        self.mmaps.len()
    }

    fn shard_of(&self, t: &TensorInfo) -> usize {
        let idx = self
            .hdr
            .tensors
            .iter()
            .position(|x| x.name == t.name)
            .expect("tensor not in merged header");
        self.tensor_shard[idx]
    }

    /// Checked byte range of a tensor inside its shard: `(shard, start,
    /// end)`. A header can name a range the shard does not contain
    /// (truncated or header-only files); that is a named error here —
    /// never a slice panic, never a silent clamp.
    fn tensor_range(&self, t: &TensorInfo) -> std::io::Result<(usize, usize, usize)> {
        let shard = self.shard_of(t);
        let shard_len = self.mmaps[shard].as_bytes().len() as u64;
        let start = self.data_starts[shard].saturating_add(t.offset);
        let end = start.saturating_add(tensor_byte_len(t) as u64);
        if end <= shard_len {
            Ok((shard, start as usize, end as usize))
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "GGUF tensor {} (shard {} of {}): byte range [{start}, {end}) exceeds shard length {shard_len}",
                    t.name,
                    shard + 1,
                    self.mmaps.len(),
                ),
            ))
        }
    }

    /// The tensor's raw bytes (exactly `tensor_byte_len` long).
    pub fn tensor_bytes(&self, t: &TensorInfo) -> std::io::Result<&[u8]> {
        let (shard, start, end) = self.tensor_range(t)?;
        Ok(&self.mmaps[shard].as_bytes()[start..end])
    }

    /// The tensor dequantized to f32 (F32/F16/BF16/TQ1_0/IQ4_NL tensors).
    pub fn tensor_f32(&self, t: &TensorInfo) -> std::io::Result<Vec<f32>> {
        Ok(read_tensor_f32(self.tensor_bytes(t)?, t))
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
        #[cfg(windows)]
        unsafe {
            win_mmap::UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            win_mmap::CloseHandle(self.mapping);
        }
    }
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub arch: String,
    pub layers: usize,
    pub hidden: usize,
    pub ff: usize,
    pub heads: usize,
    pub kvh: usize,
    pub hd: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f64,
    pub rope_base_local: f64,
    pub rope_scale_global: f64,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub embed_scale: f32,
    pub attn_scale: f32,
    pub final_logit_softcap: f32,
    pub sliding_window: usize,
    pub is_geglu: bool,
    pub tied_embd: bool,
    pub has_qk_norm: bool,
    pub has_qkv_bias: bool,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub weight_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct GenStats {
    pub tokens: Vec<u32>,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub n1_steps: usize,
    pub tree_rescues: usize,
}

/// Find the most recent N-gram match (`ng` in `min(4, hlen-1)..=min_ng`) ending at the tail of `history`,
/// returning up to `want` continuation tokens (cyclically extended if needed).
fn lookup_ngram(history: &[u32], want: usize, min_ng: usize) -> Vec<u32> {
    let hlen = history.len();
    if hlen <= min_ng || want == 0 {
        return Vec::new();
    }
    let max_ng = 4usize.min(hlen - 1);
    for ng in (min_ng..=max_ng).rev() {
        let pat = &history[hlen - ng..hlen];
        for start in (0..=(hlen - ng - 1)).rev() {
            if &history[start..start + ng] == pat {
                let avail = hlen - (start + ng);
                let mut draft = Vec::with_capacity(want);
                for j in 0..want {
                    draft.push(history[start + ng + (j % avail)]);
                }
                return draft;
            }
        }
    }
    Vec::new()
}

pub(crate) fn gguf_fmt(dtype: u32) -> Option<Fmt> {
    match dtype {
        0 => Some(Fmt::F32),
        1 => Some(Fmt::F16),
        2 => Some(Fmt::Q4_0),
        8 => Some(Fmt::Q8_0),
        12 => Some(Fmt::Q4_K),
        13 => Some(Fmt::Q5_K),
        14 => Some(Fmt::Q6_K),
        10 => Some(Fmt::Q2K),
        30 => Some(Fmt::BF16),
        39 => Some(Fmt::Mxfp4),
        _ => None,
    }
}

/// ROUND14 (copy-only): transpose a Q6_K expert stack from stock
/// (expert, row, block) order to block-major (expert, block, row)
/// order. A pure permutation of 210-byte blocks: every output block is
/// byte-identical to exactly one input block, so a kernel consuming
/// the same values in the same accumulation order stays bit-exact.
fn repack_q6k_experts(src: &[u8], rows_per_expert: usize, nb: usize, n_expert: usize) -> Vec<u8> {
    const BLK: usize = 210;
    assert_eq!(
        src.len(),
        n_expert * rows_per_expert * nb * BLK,
        "q6k repack size mismatch"
    );
    let mut dst = vec![0u8; src.len()];
    let expert_bytes = rows_per_expert * nb * BLK;
    for e in 0..n_expert {
        let base = e * expert_bytes;
        for b in 0..nb {
            for r in 0..rows_per_expert {
                let so = base + (r * nb + b) * BLK;
                let dof = base + (b * rows_per_expert + r) * BLK;
                dst[dof..dof + BLK].copy_from_slice(&src[so..so + BLK]);
            }
        }
    }
    // Integrity: the byte sum is permutation-invariant; a mismatch
    // means the copy dropped or duplicated bytes.
    let sum = |v: &[u8]| v.iter().fold(0u64, |a, &x| a.wrapping_add(x as u64));
    assert_eq!(sum(src), sum(&dst), "q6k repack byte-sum mismatch");
    dst
}

fn tensor_byte_len(t: &TensorInfo) -> usize {
    let nelem: u64 = t.dims.iter().product();
    // Delegates to the full ggml block table in gguf.rs. For every dtype
    // the loader previously accepted the value is identical; dtypes that
    // used to panic here (Q2_K, IQ4_NL, TQ1_0, ...) now have exact lengths
    // so the qwen4exp load plan can account for them.
    crate::gguf::dtype_byte_len(t.dtype, nelem)
        .unwrap_or_else(|| panic!("unsupported GGUF dtype {} for tensor {}", t.dtype, t.name))
}

/// TQ1_0 dequantization — a faithful port of ggml's
/// `dequantize_row_tq1_0` (ggml-quants.c). Block layout (256 elements,
/// 54 bytes): qs[48] then qh[4] then the f16 scale `d`. The first 240
/// elements live in qs (a 32-byte group decoded at stride 32, then a
/// 16-byte group at stride 16), the last 16 in qh at stride 4; each trit
/// is extracted as `((byte * 3^n) * 3) >> 8 - 1` in wrapping u8 math,
/// exactly as ggml does.
pub fn dequant_tq1_0_row(blocks: &[u8], out: &mut [f32]) {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    assert_eq!(out.len() % 256, 0, "TQ1_0 rows are 256-element blocks");
    assert_eq!(blocks.len(), (out.len() / 256) * 54, "TQ1_0 block byte size");
    let mut y = 0usize;
    for (bi, block) in blocks.chunks_exact(54).enumerate() {
        let _ = bi;
        let qs = &block[0..48];
        let qh = &block[48..52];
        let d = f16_to_f32(u16::from_le_bytes([block[52], block[53]]));
        let trit = |byte: u8, n: usize| -> f32 {
            let q = byte.wrapping_mul(POW3[n]);
            let xi = ((q as u16 * 3) >> 8) as i16;
            (xi - 1) as f32 * d
        };
        // qs segment A: 32 bytes at stride 32 (160 elements)
        for n in 0..5 {
            for m in 0..32 {
                out[y] = trit(qs[m], n);
                y += 1;
            }
        }
        // qs segment B: 16 bytes at stride 16 (80 elements)
        for n in 0..5 {
            for m in 0..16 {
                out[y] = trit(qs[32 + m], n);
                y += 1;
            }
        }
        // qh: 4 bytes at stride 4 (16 elements)
        for n in 0..4 {
            for j in 0..4 {
                out[y] = trit(qh[j], n);
                y += 1;
            }
        }
    }
}

/// IQ4_NL dequantization — a faithful port of ggml's
/// `dequantize_row_iq4_nl`. Block: 32 elements, 18 bytes (f16 scale,
/// then 16 nibbles; low nibbles are the first half, high nibbles the
/// second). This is the PLE table's quant in the official Qwen4 Q2_K
/// build (bartowski stores the same table as Q4_0).
pub fn dequant_iq4_nl_row(blocks: &[u8], out: &mut [f32]) {
    const KVALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    assert_eq!(out.len() % 32, 0, "IQ4_NL rows are 32-element blocks");
    assert_eq!(blocks.len(), (out.len() / 32) * 18, "IQ4_NL block byte size");
    let mut y = 0usize;
    for block in blocks.chunks_exact(18) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..18];
        for j in 0..16 {
            out[y + j] = d * KVALUES[(qs[j] & 0xF) as usize] as f32;
            out[y + 16 + j] = d * KVALUES[(qs[j] >> 4) as usize] as f32;
        }
        y += 32;
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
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

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Dequantize one tensor from its exact byte slice — the range was
/// already bounds-checked by `GgufModel::tensor_bytes`, so the slices
/// below are the tensor itself, never a fresh range into the shard.
fn read_tensor_f32(bytes: &[u8], t: &TensorInfo) -> Vec<f32> {
    let nelem: usize = t.dims.iter().map(|&d| d as usize).product();
    match t.dtype {
        0 => {
            let mut out = vec![0f32; nelem];
            let src = &bytes[..nelem * 4];
            for (i, ch) in src.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            out
        }
        1 => {
            let mut out = vec![0f32; nelem];
            let src = &bytes[..nelem * 2];
            for (i, ch) in src.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            out
        }
        30 => {
            let mut out = vec![0f32; nelem];
            let src = &bytes[..nelem * 2];
            for (i, ch) in src.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            out
        }
        34 => {
            // TQ1_0 (Q4-A): ternary blocks, e.g. qwen4exp PLE tables in
            // builds that store them ternary.
            let mut out = vec![0f32; nelem];
            dequant_tq1_0_row(bytes, &mut out);
            out
        }
        20 => {
            // IQ4_NL (Q4-A): the official Qwen4 Q2_K PLE table's quant.
            let mut out = vec![0f32; nelem];
            dequant_iq4_nl_row(bytes, &mut out);
            out
        }
        dt => panic!("expected F32/F16/BF16 for {}, got dtype {dt}", t.name),
    }
}

fn f32_as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// One expert matrix inside a 3D GGUF stack `[cols, rows, n_expert]`.
/// Experts are the slowest dimension, so expert `index` is a contiguous
/// row-major matrix at a fixed stride.
/// ROUND9 (copy-only): split a row count into (consume, dispatch rows)
/// chunks of at most 32 for the FP32 keel batch kernels (which require
/// 2..=32 rows). A lone remainder row dispatches as 2 rows; the extra
/// row computes into scratch and is never read.
fn moe_batch_chunk(rem: usize) -> (usize, usize) {
    if rem == 1 {
        return (1, 2);
    }
    let mut cc = rem.min(32);
    if rem - cc == 1 {
        cc -= 1;
    }
    (cc, cc)
}

/// ROUND9 (copy-only): group routed (token, slot) assignments by expert.
/// Fills `groups` with (expert, first grouped row, count), writes the
/// gather index (source token per grouped row) into `pidx` and the
/// grouped row of every (token, slot) into `pslotrow`, both as u32 bit
/// patterns via `write_act`. Returns the number of grouped rows used.
/// Rows are packed per expert in (token, slot) order: only an expert's
/// final sub-chunk can carry a pad row and it trails the block, so
/// assignment j of an expert always lands at block_start + j.
pub(crate) fn moe_group_rows(
    ids_f: &[f32],
    t_n: usize,
    k: usize,
    n_expert: usize,
    pidx: Act,
    pslotrow: Act,
    peid: Act,
    rt: &Runtime,
    groups: &mut Vec<(usize, usize, usize)>,
    split_t: usize,
) -> usize {
    let mut counts = vec![0usize; n_expert];
    for t in 0..t_n {
        for s in 0..k {
            let e = ids_f[t * k + s].to_bits() as usize;
            if e < n_expert {
                counts[e] += 1;
            }
        }
    }
    let mut starts = vec![0usize; n_expert];
    let mut r = 0usize;
    // PHASE39: with split_t > 0 the experts whose bucket count is
    // below split_t are packed FIRST (pass 0), the rest in pass 1;
    // the hybrid stage split keys off that order. split_t == 0
    // makes every expert "big", so pass 0 is empty and the layout
    // is the stock expert order, byte for byte.
    for pass in 0..2usize {
        for e in 0..n_expert {
            let c = counts[e];
            if c == 0 {
                continue;
            }
            let small = c < split_t;
            if (pass == 0) != small {
                continue;
            }
            starts[e] = r;
            let mut rem = c;
            while rem > 0 {
                let (consume, rows) = moe_batch_chunk(rem);
                r += rows;
                rem -= consume;
            }
            groups.push((e, starts[e], c));
        }
    }
    let rows_used = r;
    assert!(rows_used <= MOE_PREFILL_ROWS, "grouped prefill rows overflow: {rows_used}");
    let mut idx = vec![0u32; rows_used];
    let mut eid = vec![0u32; rows_used];
    let mut slotrow = vec![0u32; t_n * k];
    let mut cursor = vec![0usize; n_expert];
    for t in 0..t_n {
        for s in 0..k {
            let e = ids_f[t * k + s].to_bits() as usize;
            if e >= n_expert {
                continue;
            }
            let row = starts[e] + cursor[e];
            cursor[e] += 1;
            idx[row] = t as u32;
            eid[row] = e as u32;
            slotrow[t * k + s] = row as u32;
        }
    }
    let idx_f: Vec<f32> = idx.iter().map(|&v| f32::from_bits(v)).collect();
    let slot_f: Vec<f32> = slotrow.iter().map(|&v| f32::from_bits(v)).collect();
    let eid_f: Vec<f32> = eid.iter().map(|&v| f32::from_bits(v)).collect();
    rt.write_act(pidx, &idx_f);
    rt.write_act(pslotrow, &slot_f);
    rt.write_act(peid, &eid_f);
    rows_used
}

fn expert_slice(base: TensorRef, index: usize, rows: u64, cols: u64) -> TensorRef {
    let row_bytes: u64 = match base.fmt {
        Fmt::Q4_0 => {
            assert!(cols % 32 == 0, "expert cols {cols} must be a multiple of 32");
            (cols / 32) * 18
        }
        Fmt::Q8_0 => {
            assert!(cols % 32 == 0, "expert cols {cols} must be a multiple of 32");
            (cols / 32) * 34
        }
        Fmt::Mxfp4 => {
            assert!(cols % 32 == 0, "expert cols {cols} must be a multiple of 32");
            (cols / 32) * 17
        }
        Fmt::Q4_K => {
            assert!(cols % 256 == 0, "expert cols {cols} must be a multiple of 256");
            (cols / 256) * 144
        }
        Fmt::Q5_K => {
            assert!(cols % 256 == 0, "expert cols {cols} must be a multiple of 256");
            (cols / 256) * 176
        }
        Fmt::Q2K => {
            assert!(cols % 256 == 0, "expert cols {cols} must be a multiple of 256");
            (cols / 256) * 84
        }
        Fmt::Q6_K => {
            assert!(cols % 256 == 0, "expert cols {cols} must be a multiple of 256");
            (cols / 256) * 210
        }
        Fmt::F16 | Fmt::BF16 => cols * 2,
        Fmt::F32 => cols * 4,
        Fmt::MlxQ4 | Fmt::MlxQ2 => panic!("MLX expert tensors are not a GGUF MoE stack"),
    };
    let len = rows * row_bytes;
    let off = base.off + (index as u64) * len;
    assert!(
        off + len <= base.off + base.len,
        "expert {index} slice exceeds the staged tensor"
    );
    TensorRef { off, len, fmt: base.fmt, rows, cols }
}

/// Softmax, then top-k. `norm` renormalizes the selected weights so they
/// sum to 1 (Qwen3-MoE `norm_topk_prob`). `scale == 0` means the GGUF
/// set no extra weight scale.
fn route_topk(logits: &[f32], k: usize, norm: bool, scale: f32) -> Vec<(usize, f32)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let k = k.min(logits.len()).max(1);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &z in logits {
        let e = (z - max).exp();
        probs.push(e);
        sum += e;
    }
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    idx.truncate(k);
    let mut selected: Vec<(usize, f32)> = idx.into_iter().map(|i| (i, probs[i])).collect();
    if norm {
        let selected_sum: f32 = selected.iter().map(|(_, w)| *w).sum();
        if selected_sum > 0.0 {
            for (_, w) in &mut selected {
                *w /= selected_sum;
            }
        }
    }
    if scale != 0.0 {
        for (_, w) in &mut selected {
            *w *= scale;
        }
    }
    selected
}

fn router_logits(w: &[f32], x: &[f32], n_expert: usize, hidden: usize, out: &mut [f32]) {
    assert_eq!(w.len(), n_expert * hidden);
    assert_eq!(x.len(), hidden);
    assert_eq!(out.len(), n_expert);
    for e in 0..n_expert {
        let row = &w[e * hidden..(e + 1) * hidden];
        let mut acc = 0.0f32;
        for i in 0..hidden {
            acc += row[i] * x[i];
        }
        out[e] = acc;
    }
}

struct MoeMeta {
    n_expert: usize,
    n_used: usize,
    norm_topk: bool,
    weight_scale: f32,
}

fn detect_moe(hdr: &TypedHeader, cfg: &mut LlmConfig) -> Option<MoeMeta> {
    if hdr.tensor("blk.0.ffn_gate_exps.weight").is_none() {
        return None;
    }
    if hdr.tensor("blk.0.ffn_gate_shexp.weight").is_some() {
        panic!("shared-expert MoE (ffn_gate_shexp) is not supported");
    }
    let arch = cfg.arch.as_str();
    let meta = |suffix: &str| hdr.get(&format!("{arch}.{suffix}"));
    let gate = hdr.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(gate.dims.len(), 3, "ffn_gate_exps must be [hidden, expert_ff, n_expert]");
    let n_expert = meta("expert_count")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(gate.dims[2] as usize);
    let n_used = meta("expert_used_count")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .expect("MoE model is missing expert_used_count");
    assert!(
        n_used > 0 && n_used <= n_expert,
        "expert_used_count {n_used} is outside expert_count {n_expert}"
    );
    if let Some(eff) = meta("expert_feed_forward_length").and_then(|v| v.as_u64()) {
        cfg.ff = eff as usize;
    } else {
        cfg.ff = hdr.tensor("blk.0.ffn_gate_exps.weight").unwrap().dims[1] as usize;
    }
    let down = hdr.tensor("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(gate.dims[0], cfg.hidden as u64, "ffn_gate_exps input dim");
    assert_eq!(gate.dims[1], cfg.ff as u64, "ffn_gate_exps expert hidden");
    assert_eq!(gate.dims[2], n_expert as u64, "ffn_gate_exps expert count");
    assert_eq!(
        down.dims,
        vec![cfg.ff as u64, cfg.hidden as u64, n_expert as u64],
        "ffn_down_exps shape"
    );
    if let Some(gating) = meta("expert_gating_func").and_then(|v| v.as_str()) {
        assert_eq!(gating, "softmax", "only softmax MoE routing is supported, got {gating}");
    }
    // Qwen3-MoE always renormalizes the selected expert weights. The GGUF
    // key is optional; llama.cpp hardcodes the flag for this architecture.
    let norm_topk = match meta("expert_weights_norm").and_then(|v| v.as_bool()) {
        Some(v) => v,
        // gpt-oss carries no GGUF key either; llama.cpp hardcodes
        // softmax-over-selected (== renormalized) routing for it.
        None => arch == "qwen3moe" || arch == "gpt-oss",
    };
    let weight_scale = meta("expert_weights_scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    Some(MoeMeta { n_expert, n_used, norm_topk, weight_scale })
}

fn is_neox_arch(arch: &str) -> bool {
    matches!(
        arch,
        "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "gemma" | "gemma2" | "gemma3" | "gemma4"
            | "phi3" | "starcoder2" | "stablelm" | "gptneox" | "gpt-oss"
    )
}

pub(crate) fn parse_config(hdr: &TypedHeader) -> LlmConfig {
    let arch = hdr
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .expect("missing general.architecture")
        .to_string();
    let u = |suffix: &str| -> Option<usize> {
        hdr.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_u64()).map(|x| x as usize)
    };
    let f = |suffix: &str| -> Option<f64> {
        hdr.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_f64())
    };
    let layers = u("block_count").expect("missing block_count");
    let hidden = u("embedding_length").expect("missing embedding_length");
    let ff = u("feed_forward_length").expect("missing feed_forward_length");
    let heads = u("attention.head_count").expect("missing attention.head_count");
    let kvh = u("attention.head_count_kv").unwrap_or(heads);
    let hd = u("attention.key_length").unwrap_or(hidden / heads);
    let eps = f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
    let is_gemma = matches!(arch.as_str(), "gemma" | "gemma2" | "gemma3");
    let rope_base = f("rope.freq_base").unwrap_or(if arch == "gemma3" { 1_000_000.0 } else { 10000.0 });
    let rope_base_local = f("rope.freq_base_local").unwrap_or(10000.0);
    let rope_scaling_type = hdr
        .get(&format!("{arch}.rope.scaling.type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let rope_scale_global = if rope_scaling_type == "linear" {
        f("rope.scaling.factor").unwrap_or(1.0).max(1.0)
    } else {
        1.0
    };
    let rope_dim = u("rope.dimension_count").unwrap_or(hd);
    let embed_scale = if is_gemma { (hidden as f32).sqrt() } else { 1.0 };
    let attn_scale = if arch == "gemma2" || arch == "gemma3" {
        if let Some(q_pre) = f("attention.query_pre_attn_scalar") {
            1.0f32 / (q_pre as f32).sqrt()
        } else {
            1.0f32 / (hd as f32).sqrt()
        }
    } else {
        1.0f32 / (hd as f32).sqrt()
    };
    let final_logit_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
    let sliding_window = u("attention.sliding_window").unwrap_or(0);
    let emb = hdr.tensor("token_embd.weight").expect("missing token_embd.weight");
    let vocab = emb.dims[1] as usize;
    let tied_embd = hdr.tensor("output.weight").is_none();
    let has_qk_norm = hdr.tensor("blk.0.attn_q_norm.weight").is_some();
    let has_qkv_bias = hdr.tensor("blk.0.attn_q.bias").is_some()
        || hdr.tensor("blk.0.attn_qkv.bias").is_some();
    let bos_id = hdr.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|x| x as u32);
    let eos_id = hdr.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|x| x as u32);
    LlmConfig {
        rope_neox: is_neox_arch(&arch),
        arch,
        layers,
        hidden,
        ff,
        heads,
        kvh,
        hd,
        vocab,
        eps,
        rope_base,
        rope_base_local,
        rope_scale_global,
        rope_dim,
        embed_scale,
        attn_scale,
        final_logit_softcap,
        sliding_window,
        is_geglu: is_gemma,
        tied_embd,
        has_qk_norm,
        has_qkv_bias,
        bos_id,
        eos_id,
        weight_bytes: 0,
    }
}

struct MoeLayer {
    ops_lo: usize,
    ops_hi: usize,
    gate: TensorRef,
    up: TensorRef,
    down: TensorRef,
    /// Quantized router, scored on the GPU into `MoePlan::brouter`.
    router_w: Option<TensorRef>,
    /// F32/F16/BF16 router, scored on the CPU. Row-major `[n_expert, hidden]`.
    router_cpu: Option<Vec<f32>>,
    /// gpt-oss per-expert bias stacks, staged whole ([ff, n_expert] /
    /// [hidden, n_expert] F32); expert e's vector sits at e * n floats.
    gate_bias: Option<TensorRef>,
    up_bias: Option<TensorRef>,
    down_bias: Option<TensorRef>,
    /// gpt-oss router bias [n_expert], added to the logits BEFORE top-k.
    router_bias: Option<Vec<f32>>,
    /// PHASE28: the same router bias staged in the weight arena, for
    /// the GPU-side routing path (dot2 -> AddBias -> topk3).
    router_bias_w: Option<TensorRef>,
    next_norm: TensorRef,
}

struct MoePlan {
    layers: Vec<MoeLayer>,
    n_expert: usize,
    n_used: usize,
    ff: usize,
    norm_topk: bool,
    weight_scale: f32,
    /// gpt-oss experts activate with clamped SwigluOAI, not plain SwiGLU.
    swiglu_oai: bool,
    bx: Act,
    bh: Act,
    bo: Act,
    bgu: Act,
    bu: Act,
    bm: Act,
    brouter: Act,
    bacc: Act,
    bids: Act,
    bscales: Act,
    /// ROUND12: fused-route completion counter slot (see core.rs).
    bctr: Act,
    /// PHASE26: grouped-MXFP4 slot scratch — slot_m [8, ff] (post-
    /// activation expert intermediates) and slot_o [8, hidden] (down
    /// outputs awaiting the weighted combine). Used only by the
    /// env-gated grouped path in forward_moe.
    bslotm: Act,
    bsloto: Act,
    lm: Op,
    bqkv: Act,
    bk_sep: Act,
    bv_sep: Act,
    ba: Act,
    pq: Act,
    pgx: Act,
    pgg: Act,
    pgu: Act,
    pgm: Act,
    pgo: Act,
    pidx: Act,
    pslotrow: Act,
    pbids: Act,
    pbscales: Act,
    prouter: Act,
    peid: Act,
    pgroups: Act,
    ptiles: Act,
    pz: Act,
    hidden_buf: Vec<f32>,
    score_buf: Vec<f32>,
}

/// PHASE29: the copied-out values the groute experts encoder
/// body needs for one layer. Computed from &GgufLlm so the body
/// can run inside any submit closure (chained single-buffer,
/// merged-layer, whole-token) without borrowing the model.
struct GrouteLocals {
    gate: TensorRef,
    up: TensorRef,
    down: TensorRef,
    gb: Option<TensorRef>,
    ub: Option<TensorRef>,
    db: Option<TensorRef>,
    bids: Act,
    bscales: Act,
    bslotm: Act,
    bsloto: Act,
    bacc: Act,
    bx: Act,
    bh: Act,
    brouter: Act,
    wnext: TensorRef,
    lm: Option<Op>,
    router: TensorRef,
    rbias: Option<TensorRef>,
    n_expert: usize,
    k: usize,
    norm: bool,
    scale: f32,
    hidden: usize,
    ff: usize,
    eps: f32,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
/// ROUND16 (harness-only): BARE-probe sample store, filled by
/// Runtime::submit_encoder under UNDERKEEL_BARE_PROBE.
pub static PROBE_SAMPLES: std::sync::Mutex<Vec<(f64, f64, f64)>> =
    std::sync::Mutex::new(Vec::new());
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn probe_push(enc: f64, wall: f64, span: f64) {
    if let Ok(mut v) = PROBE_SAMPLES.lock() {
        v.push((enc, wall, span));
    }
}
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn probe_dump(label: &str) {
    let v = PROBE_SAMPLES.lock().map(|v| v.clone()).unwrap_or_default();
    if v.is_empty() {
        eprintln!("[bare-probe] {label}: no samples");
        return;
    }
    let q = |mut xs: Vec<f64>| -> (f64, f64, f64, f64) {
        if xs.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        xs.retain(|x| x.is_finite());
        if xs.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = xs.len();
        let mean = xs.iter().sum::<f64>() / n as f64;
        (mean * 1e3, xs[n / 2] * 1e3, xs[((n * 95) / 100).min(n - 1)] * 1e3, xs[n - 1] * 1e3)
    };
    let enc = q(v.iter().map(|s| s.0).collect());
    let wall = q(v.iter().map(|s| s.1).collect());
    let span = q(v.iter().map(|s| s.2).filter(|x| *x >= 0.0).collect());
    let over = q(v.iter().map(|s| s.1 - s.2.max(0.0)).collect());
    eprintln!("[bare-probe] {label} n={} enc ms mean/p50/p95/max {:.3}/{:.3}/{:.3}/{:.3}", v.len(), enc.0, enc.1, enc.2, enc.3);
    eprintln!("[bare-probe] {label} wall ms mean/p50/p95/max {:.3}/{:.3}/{:.3}/{:.3}", wall.0, wall.1, wall.2, wall.3);
    eprintln!("[bare-probe] {label} gpuspan ms mean/p50/p95/max {:.3}/{:.3}/{:.3}/{:.3}", span.0, span.1, span.2, span.3);
    eprintln!("[bare-probe] {label} overhead(wall-span) ms mean/p50/p95/max {:.3}/{:.3}/{:.3}/{:.3}", over.0, over.1, over.2, over.3);
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub fn probe_push(_enc: f64, _wall: f64, _span: f64) {}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub fn probe_dump(_label: &str) {}

pub struct GgufLlm {
    pub cfg: LlmConfig,
    pub vocab_strs: Vec<String>,
    rt: Runtime,
    graph: Graph,
    kv: KvState,
    moe: Option<MoePlan>,
    fr_ref: TensorRef,
    pub pos: usize,
    pub cached_tokens: Vec<u32>,
    pub prefix_cache: bool,
    pub last_prefix_hits: usize,
    pub n_keep: usize,
    pub kv_shifts: usize,
    /// ROUND8 (copy-only): when set by `prefill`, the fused MoE
    /// forward skips the lm_head + argmax for this token (its
    /// prediction is discarded by the caller anyway).
    pub moe_skip_lm: bool,
    /// Non-macOS MoE logits readback buffer for `forward_logits`
    /// (macOS returns a zero-copy slice of the unified-memory arena
    /// instead). Owned so the &[f32] return type holds on CUDA too.
    logits_buf: Vec<f32>,
}

impl GgufLlm {
    /// Load any standard GGUF Transformer (`qwen3`, `qwen2`, `llama`, `mistral`, ...)
    /// directly into a `StorageModePrivate` Metal weight arena and build its fused `core::Graph`.
    pub fn load<P: AsRef<Path>>(path: P, max_ctx: usize) -> std::io::Result<Self> {
        Self::load_with_kv(path, max_ctx, KvFmt::from_env())
    }

    pub fn load_with_kv<P: AsRef<Path>>(path: P, max_ctx: usize, kv_fmt: KvFmt) -> std::io::Result<Self> {
        let mut f = std::io::BufReader::new(File::open(path.as_ref()).expect("open gguf"));
        let vocab_strs = parse_vocab(&mut f).unwrap_or_default();
        drop(f);

        // Q4-A: split-aware source. For single-file models this is the
        // same single mmap at the same offsets as before.
        let model = GgufModel::open(path.as_ref()).expect("open gguf model");
        let hdr = &model.hdr;
        if hdr.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen4exp") {
            // Loader admission only (Q4-A): report the named forward
            // gaps rather than dying in parse_config on the dialect's
            // missing feed_forward_length.
            let plan = crate::qwen4::build_plan(hdr).expect("qwen4exp load plan");
            panic!("load model: {}", crate::qwen4::admission_message(&plan));
        }
        let bytes_model = &model;
        // Tensor reads are range-checked (GgufModel::tensor_range); a
        // truncated file fails the load with that named error, in the
        // same style as the missing-tensor panics below.
        let tb = |t: &TensorInfo| -> &[u8] {
            bytes_model.tensor_bytes(t).unwrap_or_else(|e| panic!("load model: {e}"))
        };
        let tf = |t: &TensorInfo| -> Vec<f32> {
            bytes_model.tensor_f32(t).unwrap_or_else(|e| panic!("load model: {e}"))
        };

        let mut cfg = parse_config(hdr);
        let moe_meta = detect_moe(hdr, &mut cfg);

        // Compute exact arena size (aligned to 256B per tensor).
        let mut weight_bytes: u64 = 0;
        let add_t = |wb: &mut u64, name: &str| {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            let sz = if t.dims.len() == 1 && (t.dtype == 1 || t.dtype == 30) {
                // 1D norms/biases stored as F16/BF16 expand to F32; 2D F16/BF16 weights stay 2B/elem!
                t.dims.iter().map(|&d| d as usize).product::<usize>() * 4
            } else {
                tensor_byte_len(t)
            };
            *wb = align256(*wb) + sz as u64;
        };
        add_t(&mut weight_bytes, "token_embd.weight");
        if !cfg.tied_embd {
            add_t(&mut weight_bytes, "output.weight");
        }
        add_t(&mut weight_bytes, "output_norm.weight");
        // Precomputed RoPE inv-frequency tables [hd/2] f32 (global + optional local for Gemma-3).
        weight_bytes = align256(weight_bytes) + ((cfg.hd / 2) * 4) as u64;
        if cfg.arch == "gemma3" {
            weight_bytes = align256(weight_bytes) + ((cfg.hd / 2) * 4) as u64;
        }
        for l in 0..cfg.layers {
            add_t(&mut weight_bytes, &format!("blk.{l}.attn_norm.weight"));
            if hdr.tensor(&format!("blk.{l}.attn_qkv.weight")).is_some() {
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_qkv.weight"));
                if hdr.tensor(&format!("blk.{l}.attn_qkv.bias")).is_some() {
                    add_t(&mut weight_bytes, &format!("blk.{l}.attn_qkv.bias"));
                }
            } else {
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_q.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_k.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.attn_v.weight"));
                for sfx in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    let nm = format!("blk.{l}.{sfx}");
                    if hdr.tensor(&nm).is_some() {
                        add_t(&mut weight_bytes, &nm);
                    }
                }
            }
            add_t(&mut weight_bytes, &format!("blk.{l}.attn_output.weight"));
            for sfx in [
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
                // gpt-oss: attention output bias + per-head attention sinks.
                "attn_output.bias",
                "attn_sinks.weight",
            ] {
                let nm = format!("blk.{l}.{sfx}");
                if hdr.tensor(&nm).is_some() {
                    add_t(&mut weight_bytes, &nm);
                }
            }
            // gpt-oss has no ffn_norm (post_attention_norm, counted
            // above, plays that role); every other arch requires it.
            if hdr.tensor(&format!("blk.{l}.ffn_norm.weight")).is_some() {
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_norm.weight"));
            }
            if hdr.tensor(&format!("blk.{l}.ffn_gate_exps.weight")).is_some() {
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_gate_exps.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_up_exps.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_down_exps.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_gate_inp.weight"));
                for sfx in [
                    // gpt-oss: router bias + per-expert gate/up/down biases.
                    "ffn_gate_inp.bias",
                    "ffn_gate_exps.bias",
                    "ffn_up_exps.bias",
                    "ffn_down_exps.bias",
                ] {
                    let nm = format!("blk.{l}.{sfx}");
                    if hdr.tensor(&nm).is_some() {
                        add_t(&mut weight_bytes, &nm);
                    }
                }
            } else {
                if hdr.tensor(&format!("blk.{l}.ffn_gate.weight")).is_some() {
                    add_t(&mut weight_bytes, &format!("blk.{l}.ffn_gate.weight"));
                }
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_up.weight"));
                add_t(&mut weight_bytes, &format!("blk.{l}.ffn_down.weight"));
            }
        }
        weight_bytes = align256(weight_bytes) + 4096;
        cfg.weight_bytes = weight_bytes;

        let q_dim = cfg.heads * cfg.hd;
        let kv_dim = cfg.kvh * cfg.hd;
        let slot_sz = |elems: usize| -> u64 { align256((MAX_BATCH * elems * 4) as u64) };
        let logits_sz = align256((MAX_SPEC_BATCH * cfg.vocab * 4) as u64);
        let mut act_bytes = slot_sz(cfg.hidden) * 3
            + slot_sz(q_dim + 2 * kv_dim)
            + slot_sz(kv_dim) * 2
            + slot_sz(q_dim)
            + slot_sz(2 * cfg.ff)
            + slot_sz(cfg.ff)
            + logits_sz
            + 4096;
            if moe_meta.is_some() {
            let n_expert = moe_meta.as_ref().unwrap().n_expert;
            act_bytes += align256((cfg.hidden * 4) as u64);
            act_bytes += align256((n_expert * 4) as u64);
            act_bytes += align256(64);
            act_bytes += align256(64);
            act_bytes += align256(64);
            // PHASE26: grouped-MXFP4 slot scratch (bslotm/bsloto).
            act_bytes += align256((8 * cfg.ff * 4) as u64);
            act_bytes += align256((8 * cfg.hidden * 4) as u64);
            // ROUND9 (copy-only): grouped/batched prefill arenas.
            act_bytes += align256((MOE_PREFILL_T * (q_dim + 2 * kv_dim) * 4) as u64);
            act_bytes += align256((MOE_PREFILL_ROWS * cfg.hidden * 4) as u64) * 2;
            act_bytes += align256((MOE_PREFILL_ROWS * cfg.ff * 4) as u64) * 3;
            act_bytes += align256((MOE_PREFILL_ROWS * 4) as u64) * 2;
            act_bytes += align256((MOE_PREFILL_T * 8 * 4) as u64) * 2;
            act_bytes += align256((MOE_PREFILL_T * n_expert * 4) as u64);
            act_bytes += align256((MOE_PREFILL_ROWS * 4) as u64);
            act_bytes += align256((n_expert.max(128) * 3 * 4) as u64);
            act_bytes += align256(((n_expert.max(128) + MOE_PREFILL_ROWS / 16) * 4 * 4) as u64);
            act_bytes += align256((MOE_PREFILL_T * 4) as u64);
        }

        // The core GPU runtime (Metal on macOS, CUDA elsewhere) is
        // constructed here, NOT unconditionally: on a machine with
        // no usable GPU it cannot exist, and the load must say so
        // instead of panicking under a Metal message on a Linux box.
        // The engine routes GPU-less loads to the CPU backend
        // (crate::gguf_cpu) before ever reaching this constructor.
        let mut rt = Runtime::new().ok_or_else(|| {
            std::io::Error::other(
                "no GPU runtime available (Metal on macOS, CUDA elsewhere); \
                 GPU-less loads belong to the CPU backend (crate::gguf_cpu)",
            )
        })?;
        rt.begin_model(weight_bytes, act_bytes)
            .map_err(std::io::Error::other)?;

        let stacked_on = std::env::var("LLM_STACKED")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(true);

        let stage_mat = |rt: &mut Runtime, name: &str| -> TensorRef {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            let fmt = gguf_fmt(t.dtype)
                .unwrap_or_else(|| panic!("unsupported matrix dtype {} for {name}", t.dtype));
            let cols = t.dims[0];
            let rows = t.dims[1];
            rt.stage(tb(t), fmt, rows, cols)
        };
        let stage_mat_stack = |rt: &mut Runtime, names: &[String]| -> TensorRef {
            let first = hdr.tensor(&names[0]).unwrap_or_else(|| panic!("missing tensor {}", names[0]));
            let fmt = gguf_fmt(first.dtype)
                .unwrap_or_else(|| panic!("unsupported matrix dtype {} for {}", first.dtype, names[0]));
            let cols = first.dims[0];
            let mut total_rows = 0u64;
            let mut total_len = 0usize;
            for nm in names {
                let t = hdr.tensor(nm).unwrap_or_else(|| panic!("missing tensor {nm}"));
                assert_eq!(t.dtype, first.dtype, "stack dtype mismatch on {nm}");
                assert_eq!(t.dims[0], cols, "stack cols mismatch on {nm}");
                total_rows += t.dims[1];
                total_len += tensor_byte_len(t);
            }
            let mut cat = Vec::with_capacity(total_len);
            for nm in names {
                let t = hdr.tensor(nm).unwrap();
                cat.extend_from_slice(tb(t));
            }
            rt.stage(&cat, fmt, total_rows, cols)
        };
        let stage_vec = |rt: &mut Runtime, name: &str| -> TensorRef {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            let v = tf(t);
            rt.stage(f32_as_bytes(&v), Fmt::F32, 1, v.len() as u64)
        };
        let stage_vec_stack = |rt: &mut Runtime, names: &[String]| -> TensorRef {
            let mut cat = Vec::new();
            for nm in names {
                let t = hdr.tensor(nm).unwrap_or_else(|| panic!("missing tensor {nm}"));
                cat.extend_from_slice(&tf(t));
            }
            rt.stage(f32_as_bytes(&cat), Fmt::F32, 1, cat.len() as u64)
        };
        let stage_expert = |rt: &mut Runtime, name: &str| -> TensorRef {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            assert_eq!(t.dims.len(), 3, "{name} should be a 3D expert stack");
            let fmt = gguf_fmt(t.dtype)
                .unwrap_or_else(|| panic!("unsupported matrix dtype {} for {name}", t.dtype));
            let cols = t.dims[0];
            let rows = t.dims[1] * t.dims[2];
            rt.stage(tb(t), fmt, rows, cols)
        };

        // ROUND14 (copy-only): with UNDERKEEL_Q6K_REPACK on, Q6_K
        // expert-down stacks are staged block-major via a CPU
        // transpose at load (see repack_q6k_experts). The TPACK
        // indexed kernel (core.rs q6k_indexed_pipe) is the only
        // reader of the new layout; tensor size, expert stride and
        // arena offsets are unchanged, so the GPU memory delta is
        // zero (one transient CPU-side copy per tensor at load).
        let stage_expert_down = |rt: &mut Runtime, name: &str| -> TensorRef {
            let t = hdr.tensor(name).unwrap_or_else(|| panic!("missing tensor {name}"));
            assert_eq!(t.dims.len(), 3, "{name} should be a 3D expert stack");
            let fmt = gguf_fmt(t.dtype)
                .unwrap_or_else(|| panic!("unsupported matrix dtype {} for {name}", t.dtype));
            let len = tensor_byte_len(t);
            let cols = t.dims[0];
            let rows = t.dims[1] * t.dims[2];
            if crate::keel::q6k_repack_enabled() && t.dtype == 14 {
                let t0 = std::time::Instant::now();
                let packed = repack_q6k_experts(
                    tb(t),
                    t.dims[1] as usize,
                    (cols / 256) as usize,
                    t.dims[2] as usize,
                );
                eprintln!(
                    "[q6k-repack] {name}: {len} bytes transposed in {:.2}s",
                    t0.elapsed().as_secs_f64()
                );
                rt.stage(&packed, fmt, rows, cols)
            } else {
                rt.stage(tb(t), fmt, rows, cols)
            }
        };

        // Precompute RoPE inverse frequency table [hd/2] (incorporating optional rope_freqs / Phi-3 short factors
        // and partial RoPE dimension count: dims >= rope_dim stay unrotated via freq = 0.0!).
        let rope_factors: Option<Vec<f32>> = hdr
            .tensor("rope_freqs.weight")
            .or_else(|| hdr.tensor("rope_factors_short.weight"))
            .map(|t| tf(t));
        let hf = cfg.hd / 2;
        let rope_hf = (cfg.rope_dim / 2).min(hf);
        let build_rope_table = |base_freq: f64, linear_scale: f64, factors: Option<&[f32]>| -> Vec<f32> {
            let mut v = vec![0f32; hf];
            for i in 0..rope_hf {
                let base = base_freq.powf(-2.0 * (i as f64) / (cfg.rope_dim as f64));
                let fac = factors.and_then(|f| f.get(i).copied()).unwrap_or(1.0) as f64 * linear_scale;
                v[i] = (base / fac) as f32;
            }
            v
        };
        // YaRN (gpt-oss): blend the inverse frequencies per ggml's
        // rope_yarn: freq_j * (ramp_j + (1 - ramp_j) / factor), with the
        // ramp from the correction dims of beta_fast/beta_slow. The
        // accompanying mscale (1 + 0.1 * ln(factor)) is folded into
        // attn_scale below (rotation is orthogonal, so the net effect
        // on q.k is mscale^2 * scale; llama.cpp's context compensation
        // cancels back to exactly this mscale).
        // GPT-OSS gate debugging (harness-only, default off):
        // UNDERKEEL_GPTOSS_ABLATE=sinks|window|yarn drops one gpt-oss
        // feature at a time so a KL-gate failure can be attributed.
        let gptoss_ablate = std::env::var("UNDERKEEL_GPTOSS_ABLATE").unwrap_or_default();
        let yarn: Option<(f64, f64, f64, f64)> = if gptoss_ablate.contains("yarn") {
            None
        } else if hdr
            .get(&format!("{}.rope.scaling.type", cfg.arch))
            .and_then(|v| v.as_str())
            == Some("yarn")
        {
            let g = |suffix: &str, dflt: f64| -> f64 {
                hdr.get(&format!("{}.{}", cfg.arch, suffix))
                    .and_then(|v| v.as_f64().or_else(|| v.as_u64().map(|x| x as f64)))
                    .unwrap_or(dflt)
            };
            Some((
                g("rope.scaling.factor", 1.0),
                g("rope.scaling.original_context_length", 0.0),
                g("rope.scaling.yarn_beta_fast", 32.0),
                g("rope.scaling.yarn_beta_slow", 1.0),
            ))
        } else {
            None
        };
        let fr_vec = if let Some((factor, orig_ctx, beta_fast, beta_slow)) = yarn {
            let d = cfg.rope_dim as f64;
            let corr_dim = |n_rot: f64| -> f64 {
                d * (orig_ctx / (n_rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * cfg.rope_base.ln())
            };
            let start = corr_dim(beta_fast).floor();
            let end = corr_dim(beta_slow).ceil();
            let mut v = vec![0f32; hf];
            for i in 0..rope_hf {
                let freq = cfg.rope_base.powf(-2.0 * (i as f64) / d);
                let ramp = 1.0 - ((i as f64 - start) / (end - start)).clamp(0.0, 1.0);
                v[i] = (freq * (ramp + (1.0 - ramp) / factor)) as f32;
            }
            v
        } else {
            build_rope_table(cfg.rope_base, cfg.rope_scale_global, rope_factors.as_deref())
        };
        let fr_ref = rt.stage(f32_as_bytes(&fr_vec), Fmt::F32, 1, hf as u64);
        let fr_local_ref = if cfg.arch == "gemma3" {
            let v_loc = build_rope_table(cfg.rope_base_local, 1.0, None);
            Some(rt.stage(f32_as_bytes(&v_loc), Fmt::F32, 1, hf as u64))
        } else {
            None
        };

        let wemb = stage_mat(&mut rt, "token_embd.weight");
        let wlm = if cfg.tied_embd {
            wemb
        } else {
            stage_mat(&mut rt, "output.weight")
        };
        let w_out_norm = stage_vec(&mut rt, "output_norm.weight");

        // Pre-stage all attn_norm weights so ResNorm at layer l can fuse layer l+1's attn_norm.
        let mut attn_norms = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            attn_norms.push(stage_vec(&mut rt, &format!("blk.{l}.attn_norm.weight")));
        }

        // Allocate activation slots sized for MAX_BATCH = 32 (logits sized for MAX_SPEC_BATCH = 8).
        let bx: Act = rt.act_alloc((MAX_BATCH * cfg.hidden * 4) as u64);
        let bh: Act = rt.act_alloc((MAX_BATCH * cfg.hidden * 4) as u64);
        let bo: Act = rt.act_alloc((MAX_BATCH * cfg.hidden * 4) as u64);
        let bqkv: Act = rt.act_alloc((MAX_BATCH * (q_dim + 2 * kv_dim) * 4) as u64);
        let bk_sep: Act = rt.act_alloc((MAX_BATCH * kv_dim * 4) as u64);
        let bv_sep: Act = rt.act_alloc((MAX_BATCH * kv_dim * 4) as u64);
        let ba: Act = rt.act_alloc((MAX_BATCH * q_dim * 4) as u64);
        let bgu: Act = rt.act_alloc((MAX_BATCH * 2 * cfg.ff * 4) as u64);
        let bm: Act = rt.act_alloc((MAX_BATCH * cfg.ff * 4) as u64);
        let blogits: Act = rt.act_alloc((MAX_SPEC_BATCH * cfg.vocab * 4) as u64);
        let n_expert = moe_meta.as_ref().map(|m| m.n_expert).unwrap_or(0);
        let brouter: Act = if moe_meta.is_some() {
            rt.act_alloc((n_expert * 4) as u64)
        } else {
            0
        };
        let bacc: Act = if moe_meta.is_some() {
            rt.act_alloc((cfg.hidden * 4) as u64)
        } else {
            0
        };
        // Expert ids and routing weights, written by the GPU router and read
        // by the expert matvecs in the same command buffer.
        let bids: Act = if moe_meta.is_some() { rt.act_alloc(64) } else { 0 };
        let bscales: Act = if moe_meta.is_some() { rt.act_alloc(64) } else { 0 };
        let bctr: Act = if moe_meta.is_some() { rt.act_alloc(64) } else { 0 };
        // PHASE26: grouped-MXFP4 slot scratch (8 slots max, see MoePlan).
        let bslotm: Act = if moe_meta.is_some() { rt.act_alloc((8 * cfg.ff * 4) as u64) } else { 0 };
        let bsloto: Act = if moe_meta.is_some() { rt.act_alloc((8 * cfg.hidden * 4) as u64) } else { 0 };
        // ROUND9 (copy-only): grouped/batched prefill arenas.
        let pq: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_T * (q_dim + 2 * kv_dim) * 4) as u64) } else { 0 };
        let pgx: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * cfg.hidden * 4) as u64) } else { 0 };
        let pgg: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * cfg.ff * 4) as u64) } else { 0 };
        let pgu: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * cfg.ff * 4) as u64) } else { 0 };
        let pgm: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * cfg.ff * 4) as u64) } else { 0 };
        let pgo: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * cfg.hidden * 4) as u64) } else { 0 };
        let pidx: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * 4) as u64) } else { 0 };
        let pslotrow: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * 4) as u64) } else { 0 };
        let pbids: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_T * 8 * 4) as u64) } else { 0 };
        let pbscales: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_T * 8 * 4) as u64) } else { 0 };
        let prouter: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_T * n_expert * 4) as u64) } else { 0 };
        let peid: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_ROWS * 4) as u64) } else { 0 };
        let pgroups: Act = if moe_meta.is_some() { rt.act_alloc((n_expert.max(128) * 3 * 4) as u64) } else { 0 };
        let ptiles: Act = if moe_meta.is_some() { rt.act_alloc(((n_expert.max(128) + MOE_PREFILL_ROWS / 16) * 4 * 4) as u64) } else { 0 };
        let pz: Act = if moe_meta.is_some() { rt.act_alloc((MOE_PREFILL_T * 4) as u64) } else { 0 };

        let mut ops = Vec::with_capacity(cfg.layers * 14 + 4);
        let mut moe_layers: Vec<MoeLayer> = Vec::new();
        let mut layer_lo = 0usize;
        ops.push(Op::RmsNorm {
            x: bx,
            y: bh,
            w: Some(attn_norms[0]),
            rows: 1,
            n: cfg.hidden,
            eps: cfg.eps,
        });

        let attn_scale = if let Some((factor, _, _, _)) = yarn {
            // YaRN mscale folded in squared (see the fr table note).
            let m = 1.0 + 0.1 * factor.ln();
            cfg.attn_scale * (m * m) as f32
        } else {
            cfg.attn_scale
        };
        for l in 0..cfg.layers {
            let nm_qkv = format!("blk.{l}.attn_qkv.weight");
            let (bq_l, bk_l, bv_l) = if hdr.tensor(&nm_qkv).is_some() {
                // Fused QKV weight (Phi-3 / Phi-3.5 / Phi-4 / Phi-4-mini)
                let wqkv = stage_mat(&mut rt, &nm_qkv);
                ops.push(Op::Matvec { w: wqkv, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim + 2 * kv_dim, pro: Prologue::None, cap: 0.0 });
                let nm_qkv_b = format!("blk.{l}.attn_qkv.bias");
                if hdr.tensor(&nm_qkv_b).is_some() {
                    let bqkv_b = stage_vec(&mut rt, &nm_qkv_b);
                    ops.push(Op::AddBias { v: bqkv, b: bqkv_b, n: q_dim + 2 * kv_dim });
                }
                (bqkv, bqkv + (q_dim * 4) as u64, bqkv + ((q_dim + kv_dim) * 4) as u64)
            } else {
                let nm_q = format!("blk.{l}.attn_q.weight");
                let nm_k = format!("blk.{l}.attn_k.weight");
                let nm_v = format!("blk.{l}.attn_v.weight");
                let dt_q = hdr.tensor(&nm_q).unwrap().dtype;
                let dt_k = hdr.tensor(&nm_k).unwrap().dtype;
                let dt_v = hdr.tensor(&nm_v).unwrap().dtype;
                let has_q_b = hdr.tensor(&format!("blk.{l}.attn_q.bias")).is_some();
                let has_k_b = hdr.tensor(&format!("blk.{l}.attn_k.bias")).is_some();
                let has_v_b = hdr.tensor(&format!("blk.{l}.attn_v.bias")).is_some();

                if stacked_on && dt_q == dt_k && dt_k == dt_v && (has_q_b == has_k_b && has_k_b == has_v_b) {
                    // Full 3-way Q|K|V stacking into 1 matvec!
                    let wqkv = stage_mat_stack(&mut rt, &[nm_q, nm_k, nm_v]);
                    ops.push(Op::Matvec { w: wqkv, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim + 2 * kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_q_b {
                        let bqkv_b = stage_vec_stack(&mut rt, &[
                            format!("blk.{l}.attn_q.bias"),
                            format!("blk.{l}.attn_k.bias"),
                            format!("blk.{l}.attn_v.bias"),
                        ]);
                        ops.push(Op::AddBias { v: bqkv, b: bqkv_b, n: q_dim + 2 * kv_dim });
                    }
                    (bqkv, bqkv + (q_dim * 4) as u64, bqkv + ((q_dim + kv_dim) * 4) as u64)
                } else if stacked_on && dt_q == dt_k && (has_q_b == has_k_b) {
                    // 2-way Q|K stacking + separate V (covers all Q4_K_M models where Q,K=Q4_K and V=Q6_K!)
                    let wqk = stage_mat_stack(&mut rt, &[nm_q, nm_k]);
                    ops.push(Op::Matvec { w: wqk, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim + kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_q_b {
                        let bqk_b = stage_vec_stack(&mut rt, &[
                            format!("blk.{l}.attn_q.bias"),
                            format!("blk.{l}.attn_k.bias"),
                        ]);
                        ops.push(Op::AddBias { v: bqkv, b: bqk_b, n: q_dim + kv_dim });
                    }
                    let wv = stage_mat(&mut rt, &nm_v);
                    ops.push(Op::Matvec { w: wv, x: bh, y: bv_sep, inn: cfg.hidden, out: kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_v_b {
                        let bv_b = stage_vec(&mut rt, &format!("blk.{l}.attn_v.bias"));
                        ops.push(Op::AddBias { v: bv_sep, b: bv_b, n: kv_dim });
                    }
                    (bqkv, bqkv + (q_dim * 4) as u64, bv_sep)
                } else {
                    let wq = stage_mat(&mut rt, &nm_q);
                    let wk = stage_mat(&mut rt, &nm_k);
                    let wv = stage_mat(&mut rt, &nm_v);
                    ops.push(Op::Matvec { w: wq, x: bh, y: bqkv, inn: cfg.hidden, out: q_dim, pro: Prologue::None, cap: 0.0 });
                    if has_q_b {
                        let b = stage_vec(&mut rt, &format!("blk.{l}.attn_q.bias"));
                        ops.push(Op::AddBias { v: bqkv, b, n: q_dim });
                    }
                    ops.push(Op::Matvec { w: wk, x: bh, y: bk_sep, inn: cfg.hidden, out: kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_k_b {
                        let b = stage_vec(&mut rt, &format!("blk.{l}.attn_k.bias"));
                        ops.push(Op::AddBias { v: bk_sep, b, n: kv_dim });
                    }
                    ops.push(Op::Matvec { w: wv, x: bh, y: bv_sep, inn: cfg.hidden, out: kv_dim, pro: Prologue::None, cap: 0.0 });
                    if has_v_b {
                        let b = stage_vec(&mut rt, &format!("blk.{l}.attn_v.bias"));
                        ops.push(Op::AddBias { v: bv_sep, b, n: kv_dim });
                    }
                    (bqkv, bk_sep, bv_sep)
                }
            };

            let wo = stage_mat(&mut rt, &format!("blk.{l}.attn_output.weight"));
            let nq = hdr
                .tensor(&format!("blk.{l}.attn_q_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.attn_q_norm.weight")));
            let nk = hdr
                .tensor(&format!("blk.{l}.attn_k_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.attn_k_norm.weight")));
            // gpt-oss: post_attention_norm IS the pre-FFN norm (there is
            // no ffn_norm tensor and no Chain-style post-attention norm).
            // Stage it AS w_ffn_norm and never as w_post_attn, so the
            // ResNorm below applies it exactly once.
            let is_gptoss = cfg.arch == "gpt-oss";
            let w_post_attn = if is_gptoss {
                None
            } else {
                hdr.tensor(&format!("blk.{l}.post_attention_norm.weight"))
                    .map(|_| stage_vec(&mut rt, &format!("blk.{l}.post_attention_norm.weight")))
            };
            let w_post_ffn = hdr
                .tensor(&format!("blk.{l}.post_ffw_norm.weight"))
                .map(|_| stage_vec(&mut rt, &format!("blk.{l}.post_ffw_norm.weight")));
            let w_ffn_norm = if is_gptoss {
                stage_vec(&mut rt, &format!("blk.{l}.post_attention_norm.weight"))
            } else {
                stage_vec(&mut rt, &format!("blk.{l}.ffn_norm.weight"))
            };
            let w_sinks = if gptoss_ablate.contains("sinks") {
                None
            } else {
                hdr.tensor(&format!("blk.{l}.attn_sinks.weight"))
                    .map(|_| stage_vec(&mut rt, &format!("blk.{l}.attn_sinks.weight")))
            };

            let is_local_layer = match cfg.arch.as_str() {
                "gemma3" => (l + 1) % 6 != 0,
                "gemma2" => l % 2 == 0,
                // gpt-oss alternates: even layers windowed, odd full.
                "gpt-oss" => l % 2 == 0,
                _ => cfg.sliding_window > 0,
            };
            let layer_win = if is_local_layer && cfg.sliding_window > 0 && cfg.sliding_window < max_ctx && !gptoss_ablate.contains("window") {
                cfg.sliding_window
            } else {
                0
            };
            let layer_fr = if is_local_layer {
                fr_local_ref.unwrap_or(fr_ref)
            } else {
                fr_ref
            };

            ops.push(Op::StdPrep {
                q: bq_l,
                k: bk_l,
                v: bv_l,
                layer: l,
                nq,
                nk,
                fr: layer_fr,
                heads: cfg.heads,
                kvh: cfg.kvh,
                hd: cfg.hd,
                rope_dim: cfg.rope_dim,
                rope_neox: cfg.rope_neox,
                eps: cfg.eps,
            });
            ops.push(Op::Attn {
                q: bq_l,
                k: bk_l,
                v: bv_l,
                layer: l,
                out: ba,
                heads: cfg.heads,
                hd: cfg.hd,
                kvh: cfg.kvh,
                win: layer_win,
                scale: attn_scale,
                prep: None,
                sinks: w_sinks,
            });
            ops.push(Op::Matvec { w: wo, x: ba, y: bo, inn: q_dim, out: cfg.hidden, pro: Prologue::None, cap: 0.0 });
            if hdr.tensor(&format!("blk.{l}.attn_output.bias")).is_some() {
                // gpt-oss attention output bias (no other arch carries one).
                let b_o = stage_vec(&mut rt, &format!("blk.{l}.attn_output.bias"));
                ops.push(Op::AddBias { v: bo, b: b_o, n: cfg.hidden });
            }
            if let Some(wpa) = w_post_attn {
                // Gemma-2 / Gemma-3 post-attention RMSNorm + residual + FFN RMSNorm
                ops.push(Op::Chain { ba: bo, bx, bh, wpa, wff: w_ffn_norm, n: cfg.hidden, eps: cfg.eps });
            } else {
                ops.push(Op::ResNorm { bf: bo, bx, bh, wnext: w_ffn_norm, n: cfg.hidden, eps: cfg.eps });
            }
            let next_norm = if l + 1 < cfg.layers { attn_norms[l + 1] } else { w_out_norm };
            if hdr.tensor(&format!("blk.{l}.ffn_gate_exps.weight")).is_some() {
                // Resident experts. The router picks top-k after this segment,
                // and only those experts are encoded. Copying the stack through
                // the stage buffer every token would read more bytes than the matvecs.
                let gate = stage_expert(&mut rt, &format!("blk.{l}.ffn_gate_exps.weight"));
                let up = stage_expert(&mut rt, &format!("blk.{l}.ffn_up_exps.weight"));
                let down = stage_expert_down(&mut rt, &format!("blk.{l}.ffn_down_exps.weight"));
                let gate_bias = hdr
                    .tensor(&format!("blk.{l}.ffn_gate_exps.bias"))
                    .map(|_| stage_vec(&mut rt, &format!("blk.{l}.ffn_gate_exps.bias")));
                let up_bias = hdr
                    .tensor(&format!("blk.{l}.ffn_up_exps.bias"))
                    .map(|_| stage_vec(&mut rt, &format!("blk.{l}.ffn_up_exps.bias")));
                let down_bias = hdr
                    .tensor(&format!("blk.{l}.ffn_down_exps.bias"))
                    .map(|_| stage_vec(&mut rt, &format!("blk.{l}.ffn_down_exps.bias")));
                let router_bias = hdr
                    .tensor(&format!("blk.{l}.ffn_gate_inp.bias"))
                    .map(|t| tf(t));
                // PHASE28: GPU-staged copy of the router bias for the
                // GPU-side routing path (same stage_vec route as the
                // per-expert bias stacks).
                let router_bias_w = hdr
                    .tensor(&format!("blk.{l}.ffn_gate_inp.bias"))
                    .map(|_| stage_vec(&mut rt, &format!("blk.{l}.ffn_gate_inp.bias")));
                let gin_name = format!("blk.{l}.ffn_gate_inp.weight");
                let gin = hdr.tensor(&gin_name).unwrap_or_else(|| panic!("missing tensor {gin_name}"));
                assert_eq!(gin.dims[0], cfg.hidden as u64, "{gin_name} input dim");
                assert_eq!(gin.dims[1], n_expert as u64, "{gin_name} expert dim");
                let router_w = stage_mat(&mut rt, &gin_name);
                let router_cpu = if matches!(gin.dtype, 0 | 1 | 30) {
                    Some(tf(gin))
                } else {
                    ops.push(Op::Matvec {
                        w: router_w,
                        x: bh,
                        y: brouter,
                        inn: cfg.hidden,
                        out: n_expert,
                        pro: Prologue::None,
                        cap: 0.0,
                    });
                    None
                };
                moe_layers.push(MoeLayer {
                    ops_lo: layer_lo,
                    ops_hi: ops.len(),
                    gate,
                    up,
                    down,
                    router_w: Some(router_w),
                    router_cpu,
                    gate_bias,
                    up_bias,
                    down_bias,
                    router_bias,
                    router_bias_w,
                    next_norm,
                });
                layer_lo = ops.len();
            } else {
                let nm_gate = format!("blk.{l}.ffn_gate.weight");
                let nm_up = format!("blk.{l}.ffn_up.weight");
                let fused_gate_up = hdr.tensor(&nm_gate).is_none();
                let wdown = stage_mat(&mut rt, &format!("blk.{l}.ffn_down.weight"));
                if fused_gate_up {
                    // Fused [gate | up] in `ffn_up.weight` (Phi-3 / Phi-4)
                    let wgu = stage_mat(&mut rt, &nm_up);
                    ops.push(Op::Matvec { w: wgu, x: bh, y: bgu, inn: cfg.hidden, out: 2 * cfg.ff, pro: Prologue::None, cap: 0.0 });
                    let u_off = bgu + (cfg.ff * 4) as u64;
                    if cfg.is_geglu {
                        ops.push(Op::Act { g: bgu, u: u_off, o: bm, n: cfg.ff });
                    } else {
                        ops.push(Op::SiluMul { g: bgu, u: u_off, o: bm, n: cfg.ff });
                    }
                } else {
                    let dt_gate = hdr.tensor(&nm_gate).unwrap().dtype;
                    let dt_up = hdr.tensor(&nm_up).unwrap().dtype;
                    if stacked_on && dt_gate == dt_up {
                        // Stacked Gate|Up into 1 matvec!
                        let wgu = stage_mat_stack(&mut rt, &[nm_gate, nm_up]);
                        ops.push(Op::Matvec { w: wgu, x: bh, y: bgu, inn: cfg.hidden, out: 2 * cfg.ff, pro: Prologue::None, cap: 0.0 });
                        let u_off = bgu + (cfg.ff * 4) as u64;
                        if cfg.is_geglu {
                            ops.push(Op::Act { g: bgu, u: u_off, o: bm, n: cfg.ff });
                        } else {
                            ops.push(Op::SiluMul { g: bgu, u: u_off, o: bm, n: cfg.ff });
                        }
                    } else {
                        let wgate = stage_mat(&mut rt, &nm_gate);
                        let wup = stage_mat(&mut rt, &nm_up);
                        let bu_sep = bgu + (MAX_BATCH * cfg.ff * 4) as u64;
                        ops.push(Op::Matvec { w: wgate, x: bh, y: bgu, inn: cfg.hidden, out: cfg.ff, pro: Prologue::None, cap: 0.0 });
                        ops.push(Op::Matvec { w: wup, x: bh, y: bu_sep, inn: cfg.hidden, out: cfg.ff, pro: Prologue::None, cap: 0.0 });
                        if cfg.is_geglu {
                            ops.push(Op::Act { g: bgu, u: bu_sep, o: bm, n: cfg.ff });
                        } else {
                            ops.push(Op::SiluMul { g: bgu, u: bu_sep, o: bm, n: cfg.ff });
                        }
                    }
                }
                ops.push(Op::Matvec { w: wdown, x: bm, y: bo, inn: cfg.ff, out: cfg.hidden, pro: Prologue::None, cap: 0.0 });
                if let Some(wpf) = w_post_ffn {
                    // Gemma-2 / Gemma-3 post-FFN RMSNorm + residual + next RMSNorm
                    ops.push(Op::TailNorm { bf: bo, bx, bh, wpf, wnext: next_norm, n: cfg.hidden, eps: cfg.eps, los: 1.0 });
                } else {
                    ops.push(Op::ResNorm { bf: bo, bx, bh, wnext: next_norm, n: cfg.hidden, eps: cfg.eps });
                }
                layer_lo = ops.len();
            }
        }
        debug_assert!(layer_lo <= ops.len());
        let lm_op = Op::Matvec {
            w: wlm,
            x: bh,
            y: blogits,
            inn: cfg.hidden,
            out: cfg.vocab,
            pro: Prologue::None,
            cap: cfg.final_logit_softcap,
        };
        let moe = if moe_layers.is_empty() {
            ops.push(lm_op);
            None
        } else {
            assert_eq!(moe_layers.len(), cfg.layers, "every MoE layer must carry expert tensors");
            // These matvecs are never executed. They only make prewarm compile
            // the expert and lm-head shapes, which are absent from the per-layer ranges.
            let layer0 = &moe_layers[0];
            ops.push(Op::Matvec {
                w: layer0.gate,
                x: bh,
                y: bgu,
                inn: cfg.hidden,
                out: cfg.ff,
                pro: Prologue::None,
                cap: 0.0,
            });
            ops.push(Op::Matvec {
                w: layer0.down,
                x: bm,
                y: bo,
                inn: cfg.ff,
                out: cfg.hidden,
                pro: Prologue::None,
                cap: 0.0,
            });
            ops.push(lm_op.clone());
            let meta = moe_meta.unwrap();
            Some(MoePlan {
                layers: moe_layers,
                n_expert: meta.n_expert,
                n_used: meta.n_used,
                ff: cfg.ff,
                norm_topk: meta.norm_topk,
                weight_scale: meta.weight_scale,
                swiglu_oai: cfg.arch == "gpt-oss",
                bx,
                bh,
                bo,
                bgu,
                bu: bgu + (cfg.ff * 4) as u64,
                bm,
                brouter,
                bacc,
                bids,
                bscales,
                bctr,
                bslotm,
                bsloto,
                lm: lm_op,
                bqkv,
                bk_sep,
                bv_sep,
                ba,
                pq,
                pgx,
                pgg,
                pgu,
                pgm,
                pgo,
                pidx,
                pslotrow,
                pbids,
                pbscales,
                prouter,
                peid,
                pgroups,
                ptiles,
                pz,
                hidden_buf: vec![0.0; cfg.hidden],
                score_buf: vec![0.0; meta.n_expert],
            })
        };

        rt.set_embed(wemb, cfg.hidden, cfg.embed_scale);
        rt.finish_staging();
        drop(model);

        let graph = Graph { ops, x: bx, logits: blogits, vocab: cfg.vocab };
        assert!(rt.ops_supported(&graph.ops), "graph contains unsupported ops");

        // Allocate single unified KV buffer (`F32`, `F16`, or `Q8_0`).
        let prefix_cache = std::env::var("LLM_PREFIX_CACHE")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false);
        let cap = max_ctx.max(256);
        let kv = Self::alloc_kv_state(&rt, cfg.layers, kv_dim, cap, kv_fmt);

        rt.prewarm_n1_pipes(&graph);
        if rt.prefill_fp16_mma {
            rt.prewarm_batch_pipes(&graph, &[64]);
        }

        Ok(Self {
            cfg,
            vocab_strs,
            rt,
            graph,
            kv,
            moe,
            fr_ref,
            pos: 0,
            cached_tokens: Vec::new(),
            prefix_cache,
            last_prefix_hits: 0,
            n_keep: 4,
            kv_shifts: 0,
            moe_skip_lm: false,
            logits_buf: Vec::new(),
        })
    }

    fn alloc_kv_state(rt: &Runtime, layers: usize, kv_dim: usize, cap: usize, kv_fmt: KvFmt) -> KvState {
        let slot_b = kv_fmt.slot_bytes(kv_dim);
        let region_bytes = align256((cap * slot_b) as u64);
        let mut k_off = Vec::with_capacity(layers);
        let mut v_off = Vec::with_capacity(layers);
        let mut cur = 0u64;
        for _ in 0..layers {
            k_off.push(cur);
            cur += region_bytes;
            v_off.push(cur);
            cur += region_bytes;
        }
        let kv_buf = rt.alloc_kv(cur).expect("KV alloc failed");
        KvState {
            buf: Some(kv_buf),
            k_off,
            v_off,
            cap,
            layers,
            dead: false,
            kv_fmt,
        }
    }

    pub fn kv_fmt(&self) -> KvFmt {
        self.kv.kv_fmt
    }

    pub fn max_ctx(&self) -> usize {
        self.kv.cap
    }

    /// Reallocate only the KV buffer with a new `KvFmt` (`F32`, `F16`, `Q8_0`) and reset state.
    pub fn set_kv_fmt(&mut self, kv_fmt: KvFmt) {
        if self.kv.kv_fmt != kv_fmt {
            let kv_dim = self.cfg.kvh * self.cfg.hd;
            let cap = self.kv.cap;
            self.kv = Self::alloc_kv_state(&self.rt, self.cfg.layers, kv_dim, cap, kv_fmt);
        }
        self.reset();
    }

    /// PHASE21: toggle the KL-class flash-decode attention config
    /// (UNDERKEEL_FA_DECODE). Default off; the stock path is
    /// untouched when off.
    pub fn set_fa_decode(&mut self, on: bool) {
        self.rt.set_fa_decode(on);
    }

    pub fn fa_version(&self) -> u32 {
        self.rt.fa_version()
    }

    /// Ensure at least `needed` free KV slots remain by performing GPU RoPE-aware
    /// Attention-Sink KV shifting (preserving the first `n_keep` sink tokens).
    /// Returns the number of discarded tokens (`0` if no shift was needed).
    pub fn ensure_capacity(&mut self, needed: usize) -> usize {
        if self.pos + needed <= self.kv.cap {
            return 0;
        }
        let n_keep = self.n_keep.min(self.pos / 4);
        let avail_shift = self.pos.saturating_sub(n_keep);
        if avail_shift == 0 {
            self.reset();
            return 0;
        }
        let min_discard = (self.pos + needed).saturating_sub(self.kv.cap);
        let n_discard = min_discard.max(avail_shift / 2).min(avail_shift);
        if n_discard == 0 {
            return 0;
        }
        let ok = self.rt.shift_kv_rope(
            &self.kv,
            self.fr_ref,
            self.cfg.kvh,
            self.cfg.hd,
            self.cfg.rope_dim,
            self.cfg.rope_neox,
            n_keep,
            n_discard,
            self.pos,
        );
        if !ok {
            return 0;
        }
        self.pos -= n_discard;
        if self.cached_tokens.len() >= n_keep + n_discard {
            self.cached_tokens.drain(n_keep..n_keep + n_discard);
        } else {
            self.cached_tokens.clear();
        }
        self.kv_shifts += 1;
        n_discard
    }

    /// Owned copy of an activation slot's first `n` f32s. macOS views the
    /// unified-memory arena in place (Runtime::act_slice); other platforms
    /// copy out through Runtime::read_act, which carries the same contract.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn act_vec(&self, off: Act, n: usize) -> Vec<f32> {
        self.rt.act_slice(off, n).to_vec()
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn act_vec(&self, off: Act, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        self.rt.read_act(off, &mut v);
        v
    }

    /// Forward one token at `self.pos`, advancing KV and returning a zero-copy logits slice.
    pub fn forward_logits(&mut self, tok: u32) -> &[f32] {
        self.ensure_capacity(1);
        let pos = self.pos;
        if self.moe.is_some() {
            self.forward_moe(tok);
            self.pos += 1;
            self.cached_tokens.push(tok);
            let off = self.graph.logits;
            let n = self.graph.vocab;
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            return self.rt.act_slice(off, n);
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            {
                self.logits_buf = self.act_vec(off, n);
                return &self.logits_buf;
            }
        }
        self.pos += 1;
        self.cached_tokens.push(tok);
        self.rt
            .encode_token_gpu_embed_logits(&self.graph, &self.kv, pos, tok)
            .expect("forward_logits failed")
    }

    /// Q4_K gate/up, Q4_K or Q6_K down, F32 router, at most 8 of 256 experts.
    /// Q4_K_M mixes those down quants across layers. That is the shape the
    /// fused command buffer knows how to run.
    fn moe_fused_ok(&self) -> bool {
        let Some(plan) = self.moe.as_ref() else { return false };
        if plan.n_used == 0 || plan.n_used > 8 || plan.n_expert == 0 || plan.n_expert > 256 {
            return false;
        }
        plan.layers.iter().all(|layer| {
            layer.gate.fmt == Fmt::Q4_K
                && layer.up.fmt == Fmt::Q4_K
                && matches!(layer.down.fmt, Fmt::Q4_K | Fmt::Q6_K)
                && layer.router_w.is_some_and(|w| w.fmt == Fmt::F32)
        })
    }

    /// Non-macOS stub: the MoE execution path drives the Metal encoder API
    /// (submit_encoder / encode_segment / argmax_result) and has no CUDA
    /// counterpart in this build. Fail loud at the boundary rather than
    /// silently mis-forwarding; dense models never reach this path.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn forward_moe_fused(&mut self, _tok: u32) {
        panic!("MoE forward is Metal-only in this build (forward_moe_fused)");
    }

    /// One GPU submission per token: attention, router, and the selected
    /// experts. Expert ids never come back to the CPU.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn forward_moe_fused(&mut self, tok: u32) {
        // PHASE1 ABLATION (copy-only): UNDERKEEL_MOE_ABLATE=noexperts|noattn|nolmhead
        static ABL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let abl = ABL.get_or_init(|| std::env::var("UNDERKEEL_MOE_ABLATE").unwrap_or_default()).as_str();
        // ROUND7 (copy-only): fine segment ablation UNDERKEEL_MOE_ABLATE2=noattncore|nomatvec|noprep|nosegnorm|noglue
        static ABL2: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let abl2 = ABL2.get_or_init(|| std::env::var("UNDERKEEL_MOE_ABLATE2").unwrap_or_default()).as_str();
        let pos = self.pos;
        let hidden = self.cfg.hidden;
        let eps = self.cfg.eps;
        let skip_lm = self.moe_skip_lm;
        let GgufLlm { rt, graph, kv, moe, .. } = self;
        let plan = moe.as_ref().expect("fused MoE");
        let ff = plan.ff;
        let n_expert = plan.n_expert;
        let k = plan.n_used;
        let norm = plan.norm_topk;
        let scale = if plan.weight_scale == 0.0 { 1.0 } else { plan.weight_scale };
        let qkv_fused_on = crate::keel::qkv_fused_enabled();
        rt.submit_encoder(|runtime, enc| {
            runtime.moe_argmax_fresh.set(false);
            assert!(
                runtime.encode_embed(enc, graph.x, tok),
                "MoE embed failed"
            );
            for layer in &plan.layers {
                if abl != "noattn" && !abl.starts_with("bare") {
                    let layer_ops = &graph.ops[layer.ops_lo..layer.ops_hi];
                    let mut oi = 0usize;
                    while oi < layer_ops.len() {
                        // ROUND12 (copy-only): fused QKV -- the Q4_K Q|K
                        // matvec immediately followed by the Q6_K V
                        // matvec on the same x becomes ONE dispatch
                        // (UNDERKEEL_QKV_FUSED, bit-identical bodies).
                        // Any ablation disables the fusion so the
                        // harness keeps measuring the stock ops.
                        if qkv_fused_on && abl.is_empty() && abl2.is_empty() && oi + 1 < layer_ops.len() {
                            if let (
                                Op::Matvec { w: w1, x: x1, y: y1, inn: i1, out: o1, pro: Prologue::None, cap: c1 },
                                Op::Matvec { w: w2, x: x2, y: y2, inn: i2, out: o2, pro: Prologue::None, cap: c2 },
                            ) = (&layer_ops[oi], &layer_ops[oi + 1])
                            {
                                if w1.fmt == Fmt::Q4_K
                                    && w2.fmt == Fmt::Q6_K
                                    && x1 == x2
                                    && i1 == i2
                                    && *c1 == 0.0
                                    && *c2 == 0.0
                                    && runtime.enc_matvec_qkv_fused(enc, w1, w2, *x1, *y1, *y2, *i1, *o1, *o2)
                                {
                                    oi += 2;
                                    continue;
                                }
                            }
                        }
                        let op = &layer_ops[oi];
                        match abl2 {
                            "noattncore" if matches!(op, Op::Attn { .. }) => { oi += 1; continue; }
                            "nomatvec" if matches!(op, Op::Matvec { .. }) => { oi += 1; continue; }
                            "noprep" if matches!(op, Op::StdPrep { .. }) => { oi += 1; continue; }
                            // PHASE15 (copy-only): segment-glue decomposition —
                            // nosegnorm skips the post-attention norm+residual
                            // op (ResNorm; Chain on gemma-style graphs);
                            // noglue skips StdPrep + that op together so the
                            // pair can be reconciled against the singles.
                            "nosegnorm" if matches!(op, Op::ResNorm { .. } | Op::Chain { .. }) => { oi += 1; continue; }
                            "noglue" if matches!(op, Op::StdPrep { .. } | Op::ResNorm { .. } | Op::Chain { .. }) => { oi += 1; continue; }
                            "skipq" if matches!(op, Op::Matvec { out: 4096, .. }) => { oi += 1; continue; }
                            "skipo" if matches!(op, Op::Matvec { out: 2048, .. }) => { oi += 1; continue; }
                            "skipkv" if matches!(op, Op::Matvec { out: 512, .. }) => { oi += 1; continue; }
                            _ => {}
                        }
                        runtime.encode_op(enc, op, kv, pos);
                        oi += 1;
                    }
                }
                let router = layer.router_w.expect("F32 router");
                let mut use_sel = false;
                if abl != "noroute" && abl != "bare3" {
                // ROUND12 (copy-only): UNDERKEEL_ROUTE_FUSED=1 encodes
                // dot + top-k selection as ONE dispatch (last-TG
                // epilogue). Default off until benched.
                static ROUTE_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let route_fused = *ROUTE_FUSED.get_or_init(|| {
                    std::env::var("UNDERKEEL_ROUTE_FUSED").map(|v| v != "0").unwrap_or(false)
                });
                // ROUND13 (copy-only): UNDERKEEL_ROUTE_SEL=1 encodes
                // dot2 ONLY; the dual gate+up kernel derives the topk
                // selection redundantly per TG and writes ids/scales
                // itself, so the standalone topk3 dispatch leaves the
                // critical path. Conditions mirror the topk3 encode
                // gate (k <= 8, n_expert <= 128) plus the dual-kernel
                // shape gate (ff % 16 == 0, hidden % 256 == 0).
                static ROUTE_SEL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let route_sel = *ROUTE_SEL.get_or_init(|| {
                    std::env::var("UNDERKEEL_ROUTE_SEL").map(|v| v != "0").unwrap_or(true)
                });
                use_sel = route_sel
                    && !route_fused
                    && abl.is_empty()
                    && abl2.is_empty()
                    && k <= 8
                    && n_expert <= 128
                    && ff % 16 == 0
                    && hidden % 256 == 0
                    && runtime.encode_moe_route_dot2(
                        enc,
                        router.off,
                        plan.bh,
                        plan.brouter,
                        n_expert,
                        hidden,
                        k,
                        norm,
                        scale,
                    );
                if use_sel {
                    // dot2 encoded; selection happens in the dual kernel.
                } else if route_fused
                    && runtime.encode_moe_route_fused(
                        enc,
                        router.off,
                        plan.bh,
                        plan.brouter,
                        plan.bids,
                        plan.bscales,
                        plan.bctr,
                        n_expert,
                        hidden,
                        k,
                        norm,
                        scale,
                    )
                {
                    // fused route encoded
                } else if !use_sel {
                runtime.encode_moe_route(
                    enc,
                    router.off,
                    plan.bh,
                    plan.brouter,
                    plan.bids,
                    plan.bscales,
                    n_expert,
                    hidden,
                    k,
                    norm,
                    scale,
                );
                }
                } // abl != noroute
                // Selected experts share one grid. Slot s of each activation
                // is a contiguous vector, so gate and up must not overlap.
                let up_base = plan.bgu + (k * ff * 4) as u64;
                if abl != "noexperts" && !abl.starts_with("bare") && abl != "noexp_nolm" {
                // ROUND15 (harness-only): experts sub-split skips --
                // nogateup | nodown | nodownq6k | nodownq4k. Timing-only;
                // skipped stages read stale buffers, output is garbage.
                if abl != "nogateup" {
                if use_sel {
                    // ROUND13: dual gate+up+SiLU with in-kernel topk
                    // selection (ids/scales written by TG0).
                    runtime.encode_q4k_dual_sel_indexed(
                        enc, layer.gate.off, layer.up.off, plan.bids, plan.bscales, plan.brouter,
                        plan.bh, plan.bm, ff, hidden, k, n_expert, norm, scale,
                    );
                } else if ff % 16 == 0 && hidden % 256 == 0 {
                    // ROUND6 (copy-only): fused gate+up+SiLU, one dispatch.
                    runtime.encode_q4k_dual_indexed(
                        enc, layer.gate.off, layer.up.off, plan.bids, plan.bh, plan.bm, ff, hidden, k,
                    );
                } else {
                runtime.encode_q4k_indexed(
                    enc, layer.gate.off, plan.bids, plan.bh, plan.bgu, ff, hidden, k, 0,
                );
                runtime.encode_q4k_indexed(
                    enc, layer.up.off, plan.bids, plan.bh, up_base, ff, hidden, k, 0,
                );
                runtime.encode_moe_silu(enc, plan.bgu, up_base, plan.bm, ff, k);
                }
                } // abl != nogateup
                if abl != "nodown"
                    && !(abl == "nodownq6k" && layer.down.fmt == Fmt::Q6_K)
                    && !(abl == "nodownq4k" && layer.down.fmt == Fmt::Q4_K)
                {
                match layer.down.fmt {
                    Fmt::Q4_K => runtime.encode_q4k_indexed(
                        enc, layer.down.off, plan.bids, plan.bm, plan.bo, hidden, ff, k, ff as u64,
                    ),
                    Fmt::Q6_K => runtime.encode_q6k_indexed(
                        enc, layer.down.off, plan.bids, plan.bm, plan.bo, hidden, ff, k, ff as u64,
                        crate::keel::q6k_repack_enabled(),
                    ),
                    Fmt::Q4_0 | Fmt::Q5_K | Fmt::Q8_0 | Fmt::Q2K | Fmt::Mxfp4 | Fmt::F16 | Fmt::BF16 | Fmt::F32
                    | Fmt::MlxQ4 | Fmt::MlxQ2 => {
                        unreachable!("fused MoE only indexes Q4_K and Q6_K down projections")
                    }
                }
                } // abl != nodown
                } // abl != noexperts
                // ROUND6 v2 (copy-only): FMA overwrites bacc (no Zero op
                // needed), then the stock ResNorm. Combine-norm single-TG
                // fusion was a measured net loss (see Round 6 report).
                if abl != "nofma" && abl != "bare2" && abl != "bare3" {
                runtime.encode_moe_fma0(enc, plan.bacc, plan.bo, plan.bscales, hidden, k);
                }
                if abl != "nofma" && abl != "noresnorm" && abl != "bare2" && abl != "bare3" {
                runtime.encode_op(
                    enc,
                    &Op::ResNorm {
                        bf: plan.bacc,
                        bx: plan.bx,
                        bh: plan.bh,
                        wnext: layer.next_norm,
                        n: hidden,
                        eps,
                    },
                    kv,
                    pos,
                );
                } // abl != nofma && abl != noresnorm
            }
            if !skip_lm && abl != "nolmhead" && abl != "noexp_nolm" {
                runtime.encode_op(enc, &plan.lm, kv, pos);
                // ROUND7 (copy-only): UNDERKEEL_GPU_ARGMAX=1 appends the
                // two-stage GPU argmax; moe_token then reads 4 bytes
                // instead of copying + scanning the full logits.
                static GAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *GAM.get_or_init(|| std::env::var("UNDERKEEL_GPU_ARGMAX").map(|v| v != "0").unwrap_or(true))
                    && runtime.encode_argmax_logits(enc, graph.logits, graph.vocab)
                {
                    runtime.moe_argmax_fresh.set(true);
                }
            }
        });
    }

    /// PHASE26 (Milestone B lever 1): admission for the grouped MXFP4
    /// expert path. Env-gated (default ON since the B-line merge, BLINE-DECISION; UNDERKEEL_GPTOSS_GROUPED=0 restores the generic path);
    /// requires the gpt-oss class end to end — MXFP4 gate/up/down on
    /// every layer, clamped SwigluOAI (the grouped gateup kernel fuses
    /// that exact activation), top-k ≤ 8 (slot scratch capacity), and
    /// shapes the grouped geometry divides. Anything else keeps the
    /// generic per-expert op path.
    fn moe_grouped_ok(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_GROUPED").map(|v| v != "0").unwrap_or(true)) {
            return false;
        }
        let Some(plan) = self.moe.as_ref() else { return false };
        if !plan.swiglu_oai || plan.n_used == 0 || plan.n_used > 8 {
            return false;
        }
        let (nsg, nr) = crate::core::mxfp4_grp_geo();
        if plan.ff % (nsg * nr) != 0 || self.cfg.hidden % (nsg * nr) != 0
            || plan.ff % 32 != 0 || self.cfg.hidden % 32 != 0
        {
            return false;
        }
        plan.layers.iter().all(|layer| {
            layer.gate.fmt == Fmt::Mxfp4 && layer.up.fmt == Fmt::Mxfp4 && layer.down.fmt == Fmt::Mxfp4
        })
    }

    /// PHASE26: encode one layer's expert segment as 4 dispatches in a
    /// single command buffer (grouped gateup -> grouped down -> fma0
    /// combine -> stock ResNorm [+ lm head on the last layer]) instead
    /// of the generic ~34-op list. Routing stays on the CPU (identical
    /// selection); ids/weights are host-written into plan.bids /
    /// plan.bscales before the commit. Per-row math is bit-identical
    /// to the generic path (see core.rs mxfp4_grp_src).
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn encode_experts_grouped(&mut self, li: usize, selected: &[(usize, f32)], last: bool) -> bool {
        let plan = self.moe.as_ref().expect("grouped MoE");
        let layer = &plan.layers[li];
        let k = selected.len();
        if k == 0 || k > 8 {
            return false;
        }
        let hidden = self.cfg.hidden;
        let ff = plan.ff;
        let eps = self.cfg.eps;
        let (gate, up, down) = (layer.gate, layer.up, layer.down);
        let (gb, ub, db) = (layer.gate_bias, layer.up_bias, layer.down_bias);
        let (bids, bscales, bslotm, bsloto, bacc, bx, bh) =
            (plan.bids, plan.bscales, plan.bslotm, plan.bsloto, plan.bacc, plan.bx, plan.bh);
        let wnext = layer.next_norm;
        let lm = if last { Some(plan.lm.clone()) } else { None };
        let mut ids = [0f32; 8];
        let mut ws = [0f32; 8];
        for (i, &(id, w)) in selected.iter().enumerate() {
            ids[i] = f32::from_bits(id as u32);
            ws[i] = w;
        }
        self.rt.write_act(bids, &ids[..k]);
        self.rt.write_act(bscales, &ws[..k]);
        let pos = self.pos;
        let rt = &mut self.rt;
        let kv = &self.kv;
        rt.submit_encoder(|runtime, enc| {
            assert!(
                runtime.encode_mxfp4_gateup(enc, &gate, &up, gb.as_ref(), ub.as_ref(), bids, bh, bslotm, ff, hidden, k),
                "grouped gateup encode failed"
            );
            assert!(
                runtime.encode_mxfp4_down(enc, &down, db.as_ref(), bids, bslotm, bsloto, hidden, ff, k),
                "grouped down encode failed"
            );
            runtime.encode_moe_fma0(enc, bacc, bsloto, bscales, hidden, k);
            runtime.encode_op(
                enc,
                &Op::ResNorm { bf: bacc, bx, bh, wnext, n: hidden, eps },
                kv,
                pos,
            );
            if let Some(lm) = &lm {
                runtime.encode_op(enc, lm, kv, pos);
            }
        })
    }

    /// PHASE27 (Milestone B phase 2, lever 1): admission for the
    /// async submission structure. Env-gated
    /// (default ON since the B-line merge; UNDERKEEL_GPTOSS_ASYNC=0 opts out) and only ever entered
    /// when the grouped MXFP4 admission already holds, so the stock
    /// and generic paths are structurally untouched.
    fn moe_async_enabled(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_ASYNC").map(|v| v != "0").unwrap_or(true))
    }

    /// PHASE27: encode_experts_grouped with the wait removed — same
    /// bids/weights host write, same 4 dispatches, committed via
    /// submit_encoder_chained (shared-event ordered against the
    /// previous chained buffer). This body MUST stay in lockstep
    /// with encode_experts_grouped; the only difference is
    /// commit/wait policy.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn encode_experts_grouped_async(&mut self, li: usize, selected: &[(usize, f32)], last: bool) -> Option<metal::CommandBuffer> {
        let plan = self.moe.as_ref().expect("grouped MoE");
        let layer = &plan.layers[li];
        let k = selected.len();
        if k == 0 || k > 8 {
            return None;
        }
        let hidden = self.cfg.hidden;
        let ff = plan.ff;
        let eps = self.cfg.eps;
        let (gate, up, down) = (layer.gate, layer.up, layer.down);
        let (gb, ub, db) = (layer.gate_bias, layer.up_bias, layer.down_bias);
        let (bids, bscales, bslotm, bsloto, bacc, bx, bh) =
            (plan.bids, plan.bscales, plan.bslotm, plan.bsloto, plan.bacc, plan.bx, plan.bh);
        let wnext = layer.next_norm;
        let lm = if last { Some(plan.lm.clone()) } else { None };
        let mut ids = [0f32; 8];
        let mut ws = [0f32; 8];
        for (i, &(id, w)) in selected.iter().enumerate() {
            ids[i] = f32::from_bits(id as u32);
            ws[i] = w;
        }
        self.rt.write_act(bids, &ids[..k]);
        self.rt.write_act(bscales, &ws[..k]);
        let pos = self.pos;
        let rt = &mut self.rt;
        let kv = &self.kv;
        rt.submit_encoder_chained(|runtime, enc| {
            assert!(
                runtime.encode_mxfp4_gateup(enc, &gate, &up, gb.as_ref(), ub.as_ref(), bids, bh, bslotm, ff, hidden, k),
                "grouped gateup encode failed"
            );
            assert!(
                runtime.encode_mxfp4_down(enc, &down, db.as_ref(), bids, bslotm, bsloto, hidden, ff, k),
                "grouped down encode failed"
            );
            runtime.encode_moe_fma0(enc, bacc, bsloto, bscales, hidden, k);
            runtime.encode_op(
                enc,
                &Op::ResNorm { bf: bacc, bx, bh, wnext, n: hidden, eps },
                kv,
                pos,
            );
            if let Some(lm) = &lm {
                runtime.encode_op(enc, lm, kv, pos);
            }
        })
    }

    /// PHASE28 (Milestone B phase 3, lever 1): admission for
    /// GPU-side routing on the grouped path. Env-gated
    /// (default ON since the B-line merge; UNDERKEEL_GPTOSS_GPUROUTE=0 opts out); entered only from
    /// the grouped+async dispatch, and requires an F32 GPU-staged
    /// router on every layer plus the dot2/topk3 envelope
    /// (n_expert <= 128, k <= 8, ROUTE2 active). Anything else keeps
    /// the CPU route_layer path inside forward_moe_async.
    fn moe_groute_ok(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_GPUROUTE").map(|v| v != "0").unwrap_or(true)) {
            return false;
        }
        if std::env::var("UNDERKEEL_ROUTE2").map(|v| v == "0").unwrap_or(false) {
            return false;
        }
        let Some(plan) = self.moe.as_ref() else { return false };
        if plan.n_expert == 0 || plan.n_expert > 128 || plan.n_used == 0 || plan.n_used > 8 {
            return false;
        }
        plan.layers.iter().all(|layer| layer.router_w.is_some_and(|w| w.fmt == Fmt::F32))
    }

    /// PHASE28: encode_experts_grouped_async with the routing moved
    /// onto the GPU at the head of the same chained buffer:
    /// dot2 (bh -> brouter logits) -> AddBias (the staged router
    /// bias, gpt-oss semantics: bias joins BEFORE top-k) -> topk3
    /// (brouter -> plan.bids / plan.bscales, ids as uint bits ==
    /// the host path's f32::from_bits layout) -> K1 grouped gateup
    /// -> K2 grouped down -> K3 combine -> ResNorm [+ lm]. No host
    /// write of bids/bscales, no bh readback. topk3's tie-break
    /// (lowest index) matches route_topk's stable sort; its
    /// accumulation order differs from the CPU router's sequential
    /// dot, so exactness is judged by the routing-agreement readout
    /// and Gate 2, not assumed.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn encode_experts_groute_async(&mut self, li: usize, last: bool) -> Option<metal::CommandBuffer> {
        let l = self.groute_locals(li, last);
        let pos = self.pos;
        let rt = &mut self.rt;
        let kv = &self.kv;
        rt.submit_encoder_chained(|runtime, enc| {
            Self::encode_groute_body(runtime, enc, kv, pos, &l);
        })
    }

    /// PHASE29: compute the copied-out values the groute experts
    /// body needs for layer `li` (see GrouteLocals).
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn groute_locals(&self, li: usize, last: bool) -> GrouteLocals {
        let plan = self.moe.as_ref().expect("grouped MoE");
        let layer = &plan.layers[li];
        GrouteLocals {
            gate: layer.gate,
            up: layer.up,
            down: layer.down,
            gb: layer.gate_bias,
            ub: layer.up_bias,
            db: layer.down_bias,
            bids: plan.bids,
            bscales: plan.bscales,
            bslotm: plan.bslotm,
            bsloto: plan.bsloto,
            bacc: plan.bacc,
            bx: plan.bx,
            bh: plan.bh,
            brouter: plan.brouter,
            wnext: layer.next_norm,
            lm: if last { Some(plan.lm.clone()) } else { None },
            router: layer.router_w.expect("F32 router"),
            rbias: layer.router_bias_w,
            n_expert: plan.n_expert,
            k: plan.n_used,
            norm: plan.norm_topk,
            // route_topk applies the weight scale only when
            // nonzero; topk3 multiplies unconditionally, so 0.0
            // maps to 1.0 (the verify path's substitution).
            scale: if plan.weight_scale == 0.0 { 1.0 } else { plan.weight_scale },
            hidden: self.cfg.hidden,
            ff: plan.ff,
            eps: self.cfg.eps,
        }
    }

    /// PHASE29: the groute experts encoder body — route dot2 ->
    /// AddBias -> topk3 -> K1 grouped gateup -> K2 grouped down
    /// -> K3 combine -> ResNorm [+ lm] — shared verbatim by every
    /// submit shape (Phase 28 chained single-buffer, Phase 29
    /// merged-layer and whole-token). One body, so the shapes
    /// cannot drift apart in math.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn encode_groute_body(runtime: &Runtime, enc: &metal::ComputeCommandEncoderRef, kv: &KvState, pos: usize, l: &GrouteLocals) {
        assert!(
            runtime.encode_moe_route_dot2(enc, l.router.off, l.bh, l.brouter, l.n_expert, l.hidden, l.k, l.norm, l.scale),
            "groute dot2 encode failed"
        );
        if let Some(b) = l.rbias {
            runtime.encode_op(enc, &Op::AddBias { v: l.brouter, b, n: l.n_expert }, kv, pos);
        }
        assert!(
            runtime.encode_moe_route_topk3_only(enc, l.brouter, l.bids, l.bscales, l.n_expert, l.hidden, l.k, l.norm, l.scale),
            "groute topk3 encode failed"
        );
        assert!(
            runtime.encode_mxfp4_gateup(enc, &l.gate, &l.up, l.gb.as_ref(), l.ub.as_ref(), l.bids, l.bh, l.bslotm, l.ff, l.hidden, l.k),
            "grouped gateup encode failed"
        );
        assert!(
            runtime.encode_mxfp4_down(enc, &l.down, l.db.as_ref(), l.bids, l.bslotm, l.bsloto, l.hidden, l.ff, l.k),
            "grouped down encode failed"
        );
        runtime.encode_moe_fma0(enc, l.bacc, l.bsloto, l.bscales, l.hidden, l.k);
        runtime.encode_op(
            enc,
            &Op::ResNorm { bf: l.bacc, bx: l.bx, bh: l.bh, wnext: l.wnext, n: l.hidden, eps: l.eps },
            kv,
            pos,
        );
        if let Some(lm) = &l.lm {
            runtime.encode_op(enc, lm, kv, pos);
        }
    }

    /// PHASE29 (rung a): ONE chained buffer for a whole layer —
    /// the attention segment in the first serial encoder, the
    /// groute experts body in the second. The caller pre-checks
    /// the segment is supported (forward_moe_groute's merged
    /// admission); the assert is the belt on those suspenders.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn encode_layer_groute_multi(&mut self, li: usize, last: bool, attn_ops: Vec<Op>) -> Option<metal::CommandBuffer> {
        let l = self.groute_locals(li, last);
        let pos = self.pos;
        let rt = &mut self.rt;
        let kv = &self.kv;
        rt.submit_chained_multi(|runtime, cmd| {
            let enc = cmd.new_compute_command_encoder();
            assert!(
                runtime.encode_segment_on(&enc, &attn_ops, kv, pos),
                "merged attention segment unsupported (admission pre-check missed it)"
            );
            Self::encode_groute_body(runtime, &enc, kv, pos, &l);
            enc.end_encoding();
        })
    }

    /// PHASE29 (rung b): the WHOLE token — every layer's
    /// attention segment + experts body — in ONE chained buffer,
    /// behind the standing sync embed+attn0 head (layer 0's entry
    /// carries an empty segment; its attention already ran in the
    /// head). This is NOT a persistent kernel: the same one-shot
    /// kernels, encoded once, in the same order — only the buffer
    /// boundaries move. The caller pre-checks every segment.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn encode_token_groute_multi(&mut self, layers: Vec<(Vec<Op>, GrouteLocals)>) -> Option<metal::CommandBuffer> {
        let pos = self.pos;
        let rt = &mut self.rt;
        let kv = &self.kv;
        rt.submit_chained_multi(|runtime, cmd| {
            let enc = cmd.new_compute_command_encoder();
            for (idx, (ops, l)) in layers.iter().enumerate() {
                if idx > 0 {
                    assert!(
                        runtime.encode_segment_on(&enc, ops, kv, pos),
                        "token-merged attention segment unsupported (admission pre-check missed it)"
                    );
                }
                Self::encode_groute_body(runtime, &enc, kv, pos, l);
            }
            enc.end_encoding();
        })
    }

    /// PHASE28 (lever 1): forward_moe_async with the CPU removed
    /// from the token's critical path. Routing runs on the GPU at
    /// the head of each layer's experts buffer (see
    /// encode_experts_groute_async), so there is no route_layer
    /// call, no bh readback, and no CPU wait inside the token: the
    /// CPU encodes all 2n-1 chained buffers back to back and waits
    /// only on the final one (the logits readback's dependency).
    /// GPU ordering is the Phase 27 shared-event chain end to end.
    /// bids/bscales/brouter reuse across layers is hazard-safe
    /// under the chain: layer li+1's routing write sits in a buffer
    /// chained after attn(li+1), which is chained after experts(li)
    /// — the last reader of layer li's bids.
    /// UNDERKEEL_GPTOSS_GPUROUTE_CHECK=1 (harness-only) waits each
    /// experts buffer and reads bids/bscales back into ROUTE_DUMP
    /// format for the routing-agreement readout; it is not the hot
    /// path. UNDERKEEL_GPTOSS_TIMING=1 prints P28TIMING lines.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn forward_moe_groute(&mut self, tok: u32) {
        let n_layers = self.moe.as_ref().expect("MoE forward").layers.len();
        let pos = self.pos;
        static P28CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let check = *P28CHECK.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_GPUROUTE_CHECK").map(|v| v == "1").unwrap_or(false));
        static P28TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let p28timing = *P28TIMING.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_TIMING").map(|v| v == "1").unwrap_or(false));
        static P28A: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P28E: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P28C: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P28W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P28N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        use std::sync::atomic::Ordering::Relaxed as P28O;
        static P29ONELAYER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let onelayer = *P29ONELAYER.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_ONELAYER").map(|v| v != "0").unwrap_or(true));
        static P29ONETOKEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let onetoken = *P29ONETOKEN.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_ONETOKEN").map(|v| v != "0").unwrap_or(true));
        static P29S: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P29W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P29N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        // PHASE29 merged submit shapes: ONELAYER = one chained
        // buffer per layer (attention segment + experts body in
        // one buffer); ONETOKEN = one chained buffer for the
        // whole token behind the sync embed head. Both are
        // disabled in check mode (its per-layer readbacks assume
        // per-layer buffers) and whenever any layer's attention
        // segment is unsupported by the segment encoder — the
        // unmerged path below keeps its per-segment sync fallback
        // for that case.
        let merged = (onelayer || onetoken) && !check && (0..n_layers).all(|li| {
            let layer = &self.moe.as_ref().unwrap().layers[li];
            self.rt.merged_segment_ok(&self.graph.ops[layer.ops_lo..layer.ops_hi], &self.kv)
        });
        let tcpu = std::time::Instant::now();
        let mut bufs: Vec<metal::CommandBuffer> = Vec::with_capacity(2 * n_layers);
        // Layer 0 attention: embed + segment, synchronous (every
        // MoE path enters this way; it also fills bh for routing).
        {
            let (lo, hi) = {
                let layer = &self.moe.as_ref().unwrap().layers[0];
                (layer.ops_lo, layer.ops_hi)
            };
            let seg = self.graph.ops[lo..hi].to_vec();
            assert!(
                self.rt.encode_embed_ops(&self.graph, &self.kv, pos, tok, &seg),
                "MoE attention segment 0 failed"
            );
        }
        if merged && onetoken {
            let mut layers: Vec<(Vec<Op>, GrouteLocals)> = Vec::with_capacity(n_layers);
            for li in 0..n_layers {
                let last = li + 1 == n_layers;
                let ops = if li == 0 {
                    Vec::new()
                } else {
                    let layer = &self.moe.as_ref().unwrap().layers[li];
                    self.graph.ops[layer.ops_lo..layer.ops_hi].to_vec()
                };
                layers.push((ops, self.groute_locals(li, last)));
            }
            let tb = self
                .encode_token_groute_multi(layers)
                .expect("groute token-merged buffer failed");
            bufs.push(tb);
        } else if merged {
            let eb0 = self
                .encode_experts_groute_async(0, n_layers == 1)
                .expect("groute expert segment failed");
            bufs.push(eb0);
            for li in 1..n_layers {
                let last = li + 1 == n_layers;
                let seg = {
                    let layer = &self.moe.as_ref().unwrap().layers[li];
                    self.graph.ops[layer.ops_lo..layer.ops_hi].to_vec()
                };
                let lb = self
                    .encode_layer_groute_multi(li, last, seg)
                    .expect("groute layer-merged buffer failed");
                bufs.push(lb);
            }
        } else {
            for li in 0..n_layers {
                let last = li + 1 == n_layers;
                let eb = self
                    .encode_experts_groute_async(li, last)
                    .expect("groute expert segment failed");
                if check {
                    self.rt.wait_cmd(&eb);
                    let (bids, bscales, k) = {
                        let p = self.moe.as_ref().unwrap();
                        (p.bids, p.bscales, p.n_used)
                    };
                    let mut idf = vec![0f32; k];
                    let mut wsf = vec![0f32; k];
                    self.rt.read_act(bids, &mut idf);
                    self.rt.read_act(bscales, &mut wsf);
                    if let Ok(path) = std::env::var("UNDERKEEL_ROUTE_DUMP") {
                        use std::io::Write as _;
                        static GF: std::sync::OnceLock<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> =
                            std::sync::OnceLock::new();
                        let f = GF.get_or_init(|| {
                            std::sync::Mutex::new(std::io::BufWriter::new(
                                std::fs::File::create(&path).expect("route dump file"),
                            ))
                        });
                        let ids: Vec<String> = idf.iter().map(|v| v.to_bits().to_string()).collect();
                        let ws: Vec<String> = wsf.iter().map(|w| format!("{w:.9}")).collect();
                        let mut g = f.lock().unwrap();
                        let _ = writeln!(g, "{} {} {} {}", pos, li, ids.join(","), ws.join(" "));
                        let _ = g.flush();
                    }
                }
                bufs.push(eb);
                if !last {
                    let (lo, hi) = {
                        let layer = &self.moe.as_ref().unwrap().layers[li + 1];
                        (layer.ops_lo, layer.ops_hi)
                    };
                    let seg = self.graph.ops[lo..hi].to_vec();
                    match self.rt.encode_segment_chained(&seg, &self.kv, pos) {
                        Some(b) => bufs.push(b),
                        None => {
                            // Sync fallback: its own wait drains the
                            // ordering (and completes the experts buffer
                            // just committed).
                            assert!(
                                self.rt.encode_segment(&seg, &self.kv, pos),
                                "MoE attention segment {} failed",
                                li + 1
                            );
                        }
                    }
                }
            }
        }
        if p28timing {
            P28C.fetch_add(tcpu.elapsed().as_nanos() as u64, P28O);
        }
        let twait = std::time::Instant::now();
        {
            let last = bufs.last().expect("groute buffers");
            self.rt.wait_cmd(last);
        }
        if p28timing {
            if merged {
                P29W.fetch_add(twait.elapsed().as_nanos() as u64, P28O);
                let mut ssum = 0.0f64;
                for b in &bufs {
                    let s = Runtime::cmd_gpu_span(b);
                    if s > 0.0 {
                        ssum += s;
                    }
                }
                P29S.fetch_add((ssum * 1e9) as u64, P28O);
                let n = P29N.fetch_add(1, P28O) + 1;
                if n % 64 == 0 {
                    let (s, c, w) = (P29S.load(P28O), P28C.load(P28O), P29W.load(P28O));
                    eprintln!(
                        "P29TIMING n={n} nbufs={} per-token ms: spans_sum={:.3} enc_cpu={:.3} wait={:.3} accounted_wall={:.3}",
                        bufs.len(),
                        s as f64 / 64e6,
                        c as f64 / 64e6,
                        w as f64 / 64e6,
                        (c + w) as f64 / 64e6
                    );
                    P29S.store(0, P28O);
                    P28C.store(0, P28O);
                    P29W.store(0, P28O);
                }
            } else {
                P28W.fetch_add(twait.elapsed().as_nanos() as u64, P28O);
                for (i, b) in bufs.iter().enumerate() {
                    let s = Runtime::cmd_gpu_span(b);
                    if s > 0.0 {
                        if i % 2 == 0 {
                            P28E.fetch_add((s * 1e9) as u64, P28O);
                        } else {
                            P28A.fetch_add((s * 1e9) as u64, P28O);
                        }
                    }
                }
                let n = P28N.fetch_add(1, P28O) + 1;
                if n % 64 == 0 {
                    let (a, e, c, w) = (P28A.load(P28O), P28E.load(P28O), P28C.load(P28O), P28W.load(P28O));
                    eprintln!(
                        "P28TIMING n={n} per-token ms: attn_gpu={:.3} exp_gpu={:.3} route=0.000 enc_cpu={:.3} wait={:.3} accounted_wall={:.3}",
                        a as f64 / 64e6,
                        e as f64 / 64e6,
                        c as f64 / 64e6,
                        w as f64 / 64e6,
                        (c + w) as f64 / 64e6
                    );
                    P28A.store(0, P28O);
                    P28E.store(0, P28O);
                    P28C.store(0, P28O);
                    P28W.store(0, P28O);
                }
            }
        }
        for b in &bufs {
            assert!(!Runtime::cmd_errored(b), "MoE command buffer failed");
        }
    }

    /// PHASE27 (lever 1): forward_moe with the synchronous submission
    /// structure removed. The only CPU waits left are the ones the
    /// data dependency forces: per layer, experts(li) is committed
    /// WITHOUT a wait and attn(li+1) is encoded + committed right
    /// behind it (its CPU encode overlaps experts(li) executing on
    /// the GPU); the single wait on the attn(li+1) buffer gates
    /// route(li+1), the first consumer of attn(li+1)'s output.
    /// GPU-side ordering between the buffers is NOT free: the core
    /// buffers are hazard-untracked, so an unchained later buffer
    /// starts while the previous one still runs (measured: 23/23
    /// layers overlapped, output corrupt). Every async submit here
    /// therefore rides the Runtime's shared-event chain — each
    /// buffer waits on the previous buffer's signal before its GPU
    /// work starts and signals its own completion at the end.
    /// The final experts buffer (carrying the lm head) is waited
    /// before return so the logits readback sees completed work.
    /// Same ops, same order, same accumulation as the sync grouped
    /// path — buffer boundaries are the only change, so output is
    /// bit-identical by construction. plan.bids reuse is
    /// hazard-safe: the bids write for layer li+1 happens after the
    /// attn(li+1) wait, hence after experts(li) completed.
    /// UNDERKEEL_GPTOSS_TIMING=1 prints P27TIMING lines (GPU spans
    /// per segment + CPU route/encode/wait split) every 64 tokens.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn forward_moe_async(&mut self, tok: u32) {
        let n_layers = self.moe.as_ref().expect("MoE forward").layers.len();
        let pos = self.pos;
        static P27TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let p27timing = *P27TIMING.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_TIMING").map(|v| v == "1").unwrap_or(false));
        static P27A: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P27E: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P27R: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P27C: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P27W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P27N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P27OVL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        use std::sync::atomic::Ordering::Relaxed as P27O;
        let mut pending_attn: Option<metal::CommandBuffer> = None;
        let mut prev_experts: Option<metal::CommandBuffer> = None;
        // Fallback state: attn for the current layer was already run
        // synchronously (async segment build declined).
        let mut attn_ready = false;
        for li in 0..n_layers {
            // --- attention(li): the completion point ---
            if li == 0 {
                let (lo, hi) = {
                    let layer = &self.moe.as_ref().unwrap().layers[li];
                    (layer.ops_lo, layer.ops_hi)
                };
                let seg = self.graph.ops[lo..hi].to_vec();
                assert!(
                    self.rt.encode_embed_ops(&self.graph, &self.kv, pos, tok, &seg),
                    "MoE attention segment {li} failed"
                );
            } else if attn_ready {
                attn_ready = false;
            } else {
                let t0 = std::time::Instant::now();
                let buf = pending_attn.take().expect("async attn buffer");
                self.rt.wait_cmd(&buf);
                if p27timing {
                    P27W.fetch_add(t0.elapsed().as_nanos() as u64, P27O);
                    let s = Runtime::cmd_gpu_span(&buf);
                    if s > 0.0 {
                        P27A.fetch_add((s * 1e9) as u64, P27O);
                    }
                    if let Some(eb) = &prev_experts {
                        let s = Runtime::cmd_gpu_span(eb);
                        if s > 0.0 {
                            P27E.fetch_add((s * 1e9) as u64, P27O);
                        }
                        // PHASE27 BISECT: did attn(li) start before
                        // experts(li-1) ended on the GPU?
                        let (es, ee) = Runtime::cmd_gpu_times(eb);
                        let (as_, _ae) = Runtime::cmd_gpu_times(&buf);
                        if ee > 0.0 && as_ > 0.0 && as_ < ee {
                            P27OVL.fetch_add(1, P27O);
                        }
                    }
                }
                if let Some(eb) = prev_experts.take() {
                    assert!(!Runtime::cmd_errored(&eb), "MoE command buffer failed");
                }
            }
            // --- route(li) on CPU: needs attn(li)'s output ---
            let t1 = std::time::Instant::now();
            let selected = self.route_layer(li);
            if p27timing {
                P27R.fetch_add(t1.elapsed().as_nanos() as u64, P27O);
            }
            // GPT-OSS gate debugging hooks, same position as the
            // sync path (post-attention residual / routing record).
            if pos == 0 {
                if let Ok(path) = std::env::var("UNDERKEEL_RESID_DUMP") {
                    use std::io::Write as _;
                    let hidden = self.cfg.hidden;
                    let mut row = vec![0f32; hidden];
                    self.rt.read_act(self.graph.x, &mut row);
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let mut f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path)
                        .expect("resid dump file");
                    let _ = f.write_all(&bytes);
                }
            }
            if let Ok(path) = std::env::var("UNDERKEEL_ROUTE_DUMP") {
                use std::io::Write as _;
                static RF: std::sync::OnceLock<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> =
                    std::sync::OnceLock::new();
                let f = RF.get_or_init(|| {
                    std::sync::Mutex::new(std::io::BufWriter::new(
                        std::fs::File::create(&path).expect("route dump file"),
                    ))
                });
                let ids: Vec<String> = selected.iter().map(|(i, _)| i.to_string()).collect();
                let ws: Vec<String> = selected.iter().map(|(_, w)| format!("{w:.9}")).collect();
                let mut g = f.lock().unwrap();
                let _ = writeln!(g, "{} {} {} {}", pos, li, ids.join(","), ws.join(" "));
                let _ = g.flush();
            }
            // --- experts(li) async; attn(li+1) async behind it ---
            let t2 = std::time::Instant::now();
            if li + 1 < n_layers {
                let eb = self.encode_experts_grouped_async(li, &selected, false);
                assert!(eb.is_some(), "MoE expert segment {li} failed");
                prev_experts = eb;
                // PHASE27 BISECT KNOBS (harness-only, default off):
                // WEXP waits the experts buffer immediately (kills
                // experts-GPU || attn-encode overlap); WATT waits the
                // attn buffer immediately after its commit.
                static P27WEXP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static P27WATT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let wexp = *P27WEXP.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_ASYNC_WEXP").map(|v| v == "1").unwrap_or(false));
                let watt = *P27WATT.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_ASYNC_WATT").map(|v| v == "1").unwrap_or(false));
                if wexp {
                    let b = prev_experts.as_ref().expect("experts buffer");
                    self.rt.wait_cmd(b);
                }
                let (lo, hi) = {
                    let layer = &self.moe.as_ref().unwrap().layers[li + 1];
                    (layer.ops_lo, layer.ops_hi)
                };
                let seg = self.graph.ops[lo..hi].to_vec();
                match self.rt.encode_segment_chained(&seg, &self.kv, pos) {
                    Some(b) => {
                        if watt {
                            self.rt.wait_cmd(&b);
                        }
                        pending_attn = Some(b);
                    }
                    None => {
                        // Segment unsupported on the async build:
                        // fall back to the sync segment (queued
                        // after the experts buffer, so ordering is
                        // preserved; its wait also completes the
                        // experts buffer, whose error we check here).
                        assert!(
                            self.rt.encode_segment(&seg, &self.kv, pos),
                            "MoE attention segment {} failed",
                            li + 1
                        );
                        if let Some(eb) = prev_experts.take() {
                            assert!(!Runtime::cmd_errored(&eb), "MoE command buffer failed");
                        }
                        attn_ready = true;
                    }
                }
            } else {
                let eb = self.encode_experts_grouped_async(li, &selected, true);
                let b = eb.expect("MoE expert segment (last) failed");
                self.rt.wait_cmd(&b);
                if p27timing {
                    let s = Runtime::cmd_gpu_span(&b);
                    if s > 0.0 {
                        P27E.fetch_add((s * 1e9) as u64, P27O);
                    }
                }
            }
            if p27timing {
                P27C.fetch_add(t2.elapsed().as_nanos() as u64, P27O);
                let n = P27N.fetch_add(1, P27O) + 1;
                if n % (64 * n_layers as u64) == 0 {
                    let (a, e, r, c, w) = (
                        P27A.load(P27O),
                        P27E.load(P27O),
                        P27R.load(P27O),
                        P27C.load(P27O),
                        P27W.load(P27O),
                    );
                    eprintln!(
                        "P27TIMING n={n} per-token ms: attn_gpu={:.3} exp_gpu={:.3} route={:.3} enc_cpu={:.3} wait={:.3} accounted_wall={:.3} buf_overlaps={}",
                        a as f64 / 64e6,
                        e as f64 / 64e6,
                        r as f64 / 64e6,
                        c as f64 / 64e6,
                        w as f64 / 64e6,
                        (r + c + w) as f64 / 64e6,
                        P27OVL.swap(0, P27O)
                    );
                    P27A.store(0, P27O);
                    P27E.store(0, P27O);
                    P27R.store(0, P27O);
                    P27C.store(0, P27O);
                    P27W.store(0, P27O);
                }
            }
        }
    }

    /// Attention, then only the router's top-k experts. Leaves logits in `graph.logits`.
    /// Platform-neutral: it drives the runtime through encode_embed_ops /
    /// encode_segment / read_act only, which both backends implement.
    fn forward_moe(&mut self, tok: u32) {
        if self.moe_fused_ok() {
            self.forward_moe_fused(tok);
            return;
        }
        // ROUND14: the graph expert path (expert_ops) reads expert
        // weights with stock-layout plain pipes; with the load-time
        // Q6_K repack on, only the fused path (indexed TPACK kernel)
        // may read the down stacks. Fail loud instead of corrupting.
        assert!(
            !crate::keel::q6k_repack_enabled(),
            "UNDERKEEL_Q6K_REPACK requires the fused MoE path (graph fallback reads stock layout)"
        );
        // PHASE26: grouped MXFP4 expert path (env-gated; see
        // moe_grouped_ok). Falls back per-layer if an encode declines.
        let grouped = self.moe_grouped_ok();
        // PHASE27: async submission structure (env-gated; grouped
        // admission required) — see forward_moe_async.
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
        if grouped && self.moe_async_enabled() {
            // PHASE28: GPU-side routing (env-gated on top of the
            // async admission) removes the CPU from the token's
            // critical path entirely — see forward_moe_groute.
            if self.moe_groute_ok() {
                self.forward_moe_groute(tok);
                return;
            }
            self.forward_moe_async(tok);
            return;
        }
        }
        let n_layers = self.moe.as_ref().expect("MoE forward").layers.len();
        let pos = self.pos;
        // PHASE26 (harness-only, default off): segment pricing for the
        // generic MoE path. UNDERKEEL_GPTOSS_SKIP=experts|attn|route
        // (comma list) drops a segment for timing bounds (output is
        // garbage under any skip); UNDERKEEL_GPTOSS_TIMING=1 accumulates
        // per-phase wall time (each encode_segment call includes its
        // wait_until_completed) and prints per-token averages every 64
        // tokens to stderr.
        static P26SKIP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        static P26TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let p26skip = P26SKIP.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_SKIP").unwrap_or_default()).as_str();
        let p26timing = *P26TIMING.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_TIMING").map(|v| v == "1").unwrap_or(false));
        static P26A: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P26R: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P26E: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static P26N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        use std::sync::atomic::Ordering::Relaxed as P26O;
        let p26_has = |name: &str| p26skip.split(',').any(|s| s == name);
        for li in 0..n_layers {
            let (lo, hi) = {
                let layer = &self.moe.as_ref().unwrap().layers[li];
                (layer.ops_lo, layer.ops_hi)
            };
            let seg = self.graph.ops[lo..hi].to_vec();
            let p26t0 = std::time::Instant::now();
            let ok = if p26_has("attn") {
                true
            } else if li == 0 {
                self.rt.encode_embed_ops(&self.graph, &self.kv, pos, tok, &seg)
            } else {
                self.rt.encode_segment(&seg, &self.kv, pos)
            };
            assert!(ok, "MoE attention segment {li} failed");
            if p26timing { P26A.fetch_add(p26t0.elapsed().as_nanos() as u64, P26O); }
            let p26t1 = std::time::Instant::now();
            // OPT3: GPU-logits routing. The router input bh is
            // written by the attention segment's closing ResNorm
            // (just encoded above), so the route kernels launch
            // here; only the n_expert logits come back and the
            // softmax/top-k is the literal CPU route_topk over
            // them. Otherwise the CPU route. (On macOS the GPU
            // route never admits; this is the CPU route there.)
            // UNDERKEEL_GPTOSS_SKIP=route keeps the P26 dummy
            // selection for segment pricing.
            let selected = if p26_has("route") {
                vec![(0usize, 0.25f32), (1, 0.25), (2, 0.25), (3, 0.25)]
            } else {
                match if self.gpu_route_launch(li) {
                    self.gpu_route_finish(li)
                } else {
                    None
                } {
                    Some(s) => s,
                    None => self.route_layer(li),
                }
            };
            if p26timing { P26R.fetch_add(p26t1.elapsed().as_nanos() as u64, P26O); }
            // GPT-OSS gate debugging (harness-only): UNDERKEEL_RESID_DUMP
            // writes the post-attention residual (== llama ffn_inp-{li})
            // for position 0, one 2880-f32 row per layer, in layer order.
            if pos == 0 {
                if let Ok(path) = std::env::var("UNDERKEEL_RESID_DUMP") {
                    use std::io::Write as _;
                    let hidden = self.cfg.hidden;
                    let mut row = vec![0f32; hidden];
                    self.rt.read_act(self.graph.x, &mut row);
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let mut f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path)
                        .expect("resid dump file");
                    let _ = f.write_all(&bytes);
                }
            }
            // GPT-OSS gate debugging (harness-only): UNDERKEEL_ROUTE_DUMP
            // appends "pos layer ids weights" lines for comparison
            // against llama.cpp's captured ffn_moe_topk / probs.
            if let Ok(path) = std::env::var("UNDERKEEL_ROUTE_DUMP") {
                use std::io::Write as _;
                static RF: std::sync::OnceLock<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> =
                    std::sync::OnceLock::new();
                let f = RF.get_or_init(|| {
                    std::sync::Mutex::new(std::io::BufWriter::new(
                        std::fs::File::create(&path).expect("route dump file"),
                    ))
                });
                let ids: Vec<String> = selected.iter().map(|(i, _)| i.to_string()).collect();
                let ws: Vec<String> = selected.iter().map(|(_, w)| format!("{w:.9}")).collect();
                let mut g = f.lock().unwrap();
                let _ = writeln!(g, "{} {} {} {}", pos, li, ids.join(","), ws.join(" "));
                let _ = g.flush();
            }
            let p26t2 = std::time::Instant::now();
            if !p26_has("experts") {
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                {
                    let grouped_done = grouped
                        && self.encode_experts_grouped(li, &selected, li + 1 == n_layers);
                    if !grouped_done {
                        let expert_ops = self.expert_ops(li, &selected, li + 1 == n_layers);
                        assert!(
                            self.rt.encode_segment(&expert_ops, &self.kv, pos),
                            "MoE expert segment {li} failed"
                        );
                    }
                }
                #[cfg(not(any(target_os = "macos", target_os = "ios")))]
                {
                    let last = li + 1 == n_layers;
                    if !self.try_grouped_segment(li, &selected, last) {
                        let expert_ops = self.expert_ops(li, &selected, last);
                        let ok = self.rt.encode_segment(&expert_ops, &self.kv, pos);
                        assert!(ok, "MoE expert segment {li} failed");
                    }
                }
            }
            if p26timing {
                P26E.fetch_add(p26t2.elapsed().as_nanos() as u64, P26O);
                let n = P26N.fetch_add(1, P26O) + 1;
                if n % (64 * n_layers as u64) == 0 {
                    let (a, r, e) = (P26A.load(P26O), P26R.load(P26O), P26E.load(P26O));
                    eprintln!(
                        "P26TIMING n={n} per-token ms: attn={:.3} route={:.3} experts={:.3} accounted={:.3}",
                        a as f64 / 64e6, r as f64 / 64e6, e as f64 / 64e6, (a + r + e) as f64 / 64e6
                    );
                    P26A.store(0, P26O); P26R.store(0, P26O); P26E.store(0, P26O);
                }
            }
        }
    }

    fn route_layer(&mut self, li: usize) -> Vec<(usize, f32)> {
        let (n_expert, k, norm, scale, gpu) = {
            let plan = self.moe.as_ref().unwrap();
            (
                plan.n_expert,
                plan.n_used,
                plan.norm_topk,
                plan.weight_scale,
                // The GPU branch reads brouter, which only the graph's
                // router Matvec writes — and that op is only built when
                // there is no CPU router. Prefer the CPU branch whenever
                // a CPU router exists (F32/F16/BF16 gate_inp: Qwen3-MoE
                // quantized routers keep the GPU branch; gpt-oss's F32
                // router takes the CPU branch it always needed).
                plan.layers[li].router_w.is_some() && plan.layers[li].router_cpu.is_none(),
            )
        };
        if gpu {
            let mut scores = std::mem::take(&mut self.moe.as_mut().unwrap().score_buf);
            if scores.len() != n_expert {
                scores.resize(n_expert, 0.0);
            }
            let off = self.moe.as_ref().unwrap().brouter;
            self.rt.read_act(off, &mut scores);
            let selected = route_topk(&scores, k, norm, scale);
            self.moe.as_mut().unwrap().score_buf = scores;
            selected
        } else {
            let hidden = self.cfg.hidden;
            let mut h = std::mem::take(&mut self.moe.as_mut().unwrap().hidden_buf);
            if h.len() != hidden {
                h.resize(hidden, 0.0);
            }
            let bh = self.moe.as_ref().unwrap().bh;
            self.rt.read_act(bh, &mut h);
            let mut scores = std::mem::take(&mut self.moe.as_mut().unwrap().score_buf);
            if scores.len() != n_expert {
                scores.resize(n_expert, 0.0);
            }
            {
                let layer = &self.moe.as_ref().unwrap().layers[li];
                let w = layer.router_cpu.as_ref().unwrap();
                router_logits(w, &h, n_expert, hidden, &mut scores);
                // gpt-oss: the router bias joins the logits BEFORE the
                // top-k selection (llama.cpp gpt-oss graph).
                if let Some(bias) = &layer.router_bias {
                    for (s, &b) in scores.iter_mut().zip(bias.iter()) {
                        *s += b;
                    }
                }
            }
            let selected = route_topk(&scores, k, norm, scale);
            let plan = self.moe.as_mut().unwrap();
            plan.hidden_buf = h;
            plan.score_buf = scores;
            selected
        }
    }

    fn expert_ops(&self, li: usize, selected: &[(usize, f32)], last: bool) -> Vec<Op> {
        let plan = self.moe.as_ref().unwrap();
        let layer = &plan.layers[li];
        let hidden = self.cfg.hidden;
        let ff = plan.ff;
        // Per-expert slice of a staged bias stack ([n, n_expert] F32):
        // expert e's vector begins e * n floats into the stack.
        fn bias_slice(base: TensorRef, e: usize, n: usize) -> TensorRef {
            TensorRef {
                off: base.off + (e * n * 4) as u64,
                len: (n * 4) as u64,
                fmt: Fmt::F32,
                rows: 1,
                cols: n as u64,
            }
        }
        let mut ops = Vec::with_capacity(selected.len() * 8 + 3);
        ops.push(Op::Zero { x: plan.bacc, n: hidden });
        for &(id, weight) in selected {
            let gate = expert_slice(layer.gate, id, ff as u64, hidden as u64);
            let up = expert_slice(layer.up, id, ff as u64, hidden as u64);
            let down = expert_slice(layer.down, id, hidden as u64, ff as u64);
            ops.push(Op::Matvec {
                w: gate, x: plan.bh, y: plan.bgu, inn: hidden, out: ff, pro: Prologue::None, cap: 0.0,
            });
            if let Some(gb) = layer.gate_bias {
                ops.push(Op::AddBias { v: plan.bgu, b: bias_slice(gb, id, ff), n: ff });
            }
            ops.push(Op::Matvec {
                w: up, x: plan.bh, y: plan.bu, inn: hidden, out: ff, pro: Prologue::None, cap: 0.0,
            });
            if let Some(ub) = layer.up_bias {
                ops.push(Op::AddBias { v: plan.bu, b: bias_slice(ub, id, ff), n: ff });
            }
            if plan.swiglu_oai {
                ops.push(Op::SiluMulOai { g: plan.bgu, u: plan.bu, o: plan.bm, n: ff });
            } else {
                ops.push(Op::SiluMul { g: plan.bgu, u: plan.bu, o: plan.bm, n: ff });
            }
            ops.push(Op::Matvec {
                w: down, x: plan.bm, y: plan.bo, inn: ff, out: hidden, pro: Prologue::None, cap: 0.0,
            });
            if let Some(db) = layer.down_bias {
                ops.push(Op::AddBias { v: plan.bo, b: bias_slice(db, id, hidden), n: hidden });
            }
            ops.push(Op::Fma { x: plan.bacc, f: plan.bo, n: hidden, s: weight });
        }
        ops.extend(self.expert_tail_ops(li, last));
        ops
    }

    /// The expert segment's tail (output ResNorm, plus the lm
    /// head on the last layer), shared by expert_ops and the OPT1
    /// grouped path so both encode the identical tail.
    fn expert_tail_ops(&self, li: usize, last: bool) -> Vec<Op> {
        let plan = self.moe.as_ref().unwrap();
        let layer = &plan.layers[li];
        let mut ops = Vec::with_capacity(2);
        ops.push(Op::ResNorm {
            bf: plan.bacc,
            bx: plan.bx,
            bh: plan.bh,
            wnext: layer.next_norm,
            n: self.cfg.hidden,
            eps: self.cfg.eps,
        });
        if last {
            // PHASE26 pricing arm: UNDERKEEL_GPTOSS_SKIP=head drops the
            // lm_head matvec from the last layer's expert segment.
            static P26SKIP2: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            let sk = P26SKIP2.get_or_init(|| std::env::var("UNDERKEEL_GPTOSS_SKIP").unwrap_or_default()).as_str();
            if !sk.split(',').any(|s| s == "head") {
                ops.push(plan.lm.clone());
            }
        }
        ops
    }

    /// OPT1 admission (CUDA grouped/fused MXFP4 experts): the
    /// layer runs grouped when every expert tensor is MXFP4, the
    /// activation is SwigluOAI, and k <= 8.
    /// UNDERKEEL_CUDA_GPTOSS_GROUPED=0 forces the generic path
    /// (the correctness gate's control arm); unset or =1 admits.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn moe_grouped_admitted(&self, li: usize, k: usize) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            std::env::var("UNDERKEEL_CUDA_GPTOSS_GROUPED")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        if !on || k == 0 || k > 8 {
            return false;
        }
        let plan = self.moe.as_ref().unwrap();
        let layer = &plan.layers[li];
        plan.swiglu_oai
            && layer.gate.fmt == Fmt::Mxfp4
            && layer.up.fmt == Fmt::Mxfp4
            && layer.down.fmt == Fmt::Mxfp4
    }

    /// OPT1: attempt the grouped expert segment; true on
    /// success, false to fall back to expert_ops.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn try_grouped_segment(
        &mut self,
        li: usize,
        selected: &[(usize, f32)],
        last: bool,
    ) -> bool {
        if !self.moe_grouped_admitted(li, selected.len()) {
            return false;
        }
        let tail = self.expert_tail_ops(li, last);
        let (gate, up, down, gb, ub, db, x, acc, ff, hidden) = {
            let plan = self.moe.as_ref().unwrap();
            let layer = &plan.layers[li];
            (
                layer.gate,
                layer.up,
                layer.down,
                layer.gate_bias,
                layer.up_bias,
                layer.down_bias,
                plan.bh,
                plan.bacc,
                plan.ff,
                self.cfg.hidden,
            )
        };
        let pos = self.pos;
        self.rt.encode_moe_grouped(
            &self.kv, pos, x, gate, up, down, gb, ub, db, selected, ff, hidden,
            acc, &tail,
        )
    }

    /// macOS keeps its own MoE paths; the grouped CUDA segment
    /// never admits there.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn try_grouped_segment(
        &mut self,
        _li: usize,
        _selected: &[(usize, f32)],
        _last: bool,
    ) -> bool {
        false
    }

    /// OPT3 admission (CUDA GPU-logits routing): the layer has
    /// a CPU router (the branch being accelerated) and its F32
    /// router weight is staged in the arena for the GPU kernel.
    /// UNDERKEEL_CUDA_GPTOSS_GPUROUTE=0 restores the OPT2 path
    /// (CPU route_layer) exactly.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn gpu_route_admitted(&self, li: usize) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            std::env::var("UNDERKEEL_CUDA_GPTOSS_GPUROUTE")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        if !on {
            return false;
        }
        let plan = self.moe.as_ref().unwrap();
        let layer = &plan.layers[li];
        layer.router_cpu.is_some()
            && layer.router_w.is_some_and(|w| w.fmt == Fmt::F32)
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn gpu_route_admitted(&self, _li: usize) -> bool {
        false
    }

    /// OPT3: launch one layer's GPU router logits (products +
    /// sum kernels into brouter), right after the layer's
    /// attention segment is encoded -- that segment's closing
    /// ResNorm writes bh, the router input. True when launched.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn gpu_route_launch(&mut self, li: usize) -> bool {
        if !self.gpu_route_admitted(li) {
            return false;
        }
        let (router_w, bias, bh, brouter, hidden, n_expert) = {
            let plan = self.moe.as_ref().unwrap();
            let layer = &plan.layers[li];
            (
                match layer.router_w {
                    Some(w) => w,
                    None => return false,
                },
                layer.router_bias.clone(),
                plan.bh,
                plan.brouter,
                self.cfg.hidden,
                plan.n_expert,
            )
        };
        self.rt.encode_route_logits(
            bh,
            router_w,
            bias.as_deref(),
            brouter,
            hidden,
            n_expert,
        )
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn gpu_route_launch(&mut self, _li: usize) -> bool {
        false
    }

    /// OPT3: finish a launched GPU-logits route -- read back the
    /// n_expert logits and run the literal CPU route_topk over
    /// them, so the selection (ids and weights) is the CPU
    /// route's, bitwise. None falls back to route_layer.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn gpu_route_finish(&mut self, li: usize) -> Option<Vec<(usize, f32)>> {
        let (n_expert, k, norm, scale, brouter) = {
            let plan = self.moe.as_ref().unwrap();
            (
                plan.n_expert,
                plan.n_used,
                plan.norm_topk,
                plan.weight_scale,
                plan.brouter,
            )
        };
        let mut scores = std::mem::take(&mut self.moe.as_mut().unwrap().score_buf);
        if scores.len() != n_expert {
            scores.resize(n_expert, 0.0);
        }
        self.rt.read_act(brouter, &mut scores);
        let selected = route_topk(&scores, k, norm, scale);
        self.moe.as_mut().unwrap().score_buf = scores;
        Some(selected)
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn gpu_route_finish(&mut self, _li: usize) -> Option<Vec<(usize, f32)>> {
        None
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn moe_token(&self) -> u32 {
        // OPT5: GPU argmax over the logits (argmax_tie_f32, whose
        // combine is the CPU scan's total order, so ties resolve
        // first-index-wins exactly); only the winning index + its
        // logit come back (8 B instead of the full vocab copy +
        // CPU scan). UNDERKEEL_CUDA_GPTOSS_GPUARGMAX=0 restores
        // the stock copy + scan below, exactly.
        static GA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ga = *GA.get_or_init(|| {
            std::env::var("UNDERKEEL_CUDA_GPTOSS_GPUARGMAX").map(|v| v != "0").unwrap_or(true)
        });
        if ga {
            if let Some((idx, _logit)) = self.rt.moe_gpu_argmax(self.graph.logits, self.graph.vocab) {
                return idx;
            }
        }
        // Stock fallback: copy the logits out and scan on CPU -
        // the Metal body's own fallback math.
        let logits = self.act_vec(self.graph.logits, self.graph.vocab);
        let mut best_i = 0u32;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best {
                best = v;
                best_i = i as u32;
            }
        }
        best_i
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn moe_token(&self) -> u32 {
        // ROUND13 (copy-only): direct selection check. With
        // UNDERKEEL_ROUTE_SEL_CHECK=<path>, append the LAST layer's
        // (ids, scale bits) after every decode forward, so a stock run
        // and a sel run of the same greedy generation can be diffed
        // line-by-line (ids and scales compared bitwise).
        static SELCHK: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        if let Some(path) = SELCHK.get_or_init(|| std::env::var("UNDERKEEL_ROUTE_SEL_CHECK").ok()) {
            if let Some(plan) = self.moe.as_ref() {
                use std::io::Write as _;
                let k = plan.n_used;
                let mut idf = vec![0f32; k];
                self.rt.read_act(plan.bids, &mut idf);
                let mut sc = vec![0f32; k];
                self.rt.read_act(plan.bscales, &mut sc);
                let ids: Vec<String> = idf.iter().map(|v| v.to_bits().to_string()).collect();
                let scb: Vec<String> = sc.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                static CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = writeln!(f, "n={n} ids={} sc={}", ids.join(","), scb.join(","));
                }
            }
        }
        // ROUND7 (copy-only): GPU argmax readback when the fused forward
        // encoded it (flag is cleared by every fused forward, set only
        // when the argmax was encoded, and consumed here exactly once).
        static GAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *GAM.get_or_init(|| std::env::var("UNDERKEEL_GPU_ARGMAX").map(|v| v != "0").unwrap_or(true))
            && self.rt.moe_argmax_fresh.get()
        {
            self.rt.moe_argmax_fresh.set(false);
            return self.rt.argmax_result();
        }
        let logits = self.rt.act_slice(self.graph.logits, self.graph.vocab);
        let mut best_i = 0u32;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best {
                best = v;
                best_i = i as u32;
            }
        }
        best_i
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.cached_tokens.clear();
        self.last_prefix_hits = 0;
    }

    pub fn reset_timing_stats(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
        if let Ok(mut v) = PROBE_SAMPLES.lock() {
            v.clear();
        }
        }
        self.rt.stat_enc = 0.0;
        self.rt.stat_wall = 0.0;
        self.rt.stat_n = 0;
    }

    pub fn timing_stats(&self) -> (f64, f64, u64) {
        (self.rt.stat_enc, self.rt.stat_wall, self.rt.stat_n)
    }

    /// Prefill `prefix`, reusing any matching KV prefix already resident in `self.kv`
    /// when `self.prefix_cache` is enabled. Returns the number of cached KV tokens reused.
    pub fn sync_prefix(&mut self, prefix: &[u32], batch_prefill: bool) -> usize {
        if !self.prefix_cache {
            self.reset();
            if !prefix.is_empty() {
                self.prefill_ex(prefix, batch_prefill, false);
                self.cached_tokens.extend_from_slice(prefix);
            }
            return 0;
        }
        let lcp = self
            .cached_tokens
            .iter()
            .zip(prefix.iter())
            .take_while(|(a, b)| a == b)
            .count();
        self.cached_tokens.truncate(lcp);
        self.pos = lcp;
        self.last_prefix_hits = lcp;
        if lcp < prefix.len() {
            self.prefill_ex(&prefix[lcp..], batch_prefill, false);
            self.cached_tokens.extend_from_slice(&prefix[lcp..]);
        }
        lcp
    }

    pub fn prewarm_batch(&self, ks: &[usize]) {
        self.rt.prewarm_batch_pipes(&self.graph, ks);
    }

    pub fn set_prefill_fp16_mma(&mut self, on: bool) {
        self.rt.prefill_fp16_mma = on;
    }

    /// Prefill `tokens` into KV cache starting at `self.pos`.
    /// Uses batched `k <= prefill_batch` (default 64 with FP16-MMA, 32 with FP32; override with `LLM_PREFILL_BATCH`)
    /// when `batch_prefill` is true; returns the final token's greedy prediction.
    /// ROUND9 (copy-only): can the grouped/batched MoE prefill path run
    /// this model? Requires the fused-MoE shape, F32 KV, and layer
    /// segments built only from ops with verified batched forms.
    fn moe_batch_prefill_ok(&self) -> bool {
        if std::env::var("UNDERKEEL_MOE_BATCH_PREFILL")
            .map(|v| v == "0" || v == "off")
            .unwrap_or(false)
        {
            return false;
        }
        if !self.moe_fused_ok() {
            return false;
        }
        let plan = self.moe.as_ref().unwrap();
        let hidden = self.cfg.hidden;
        let q_dim = self.cfg.heads * self.cfg.hd;
        let kv_dim = self.cfg.kvh * self.cfg.hd;
        // (base, row elems) for every act alloc a segment op may touch.
        let bases: [(Act, usize); 7] = [
            (plan.bx, hidden),
            (plan.bh, hidden),
            (plan.bo, hidden),
            (plan.ba, q_dim),
            (plan.bk_sep, kv_dim),
            (plan.bv_sep, kv_dim),
            (plan.bqkv, q_dim + 2 * kv_dim),
        ];
        let row_of = |off: Act| -> Option<usize> {
            bases.iter().find(|(b, _)| *b == off).map(|(_, r)| *r)
        };
        let within = |off: Act| -> bool {
            bases
                .iter()
                .any(|(b, r)| off >= *b && off < *b + (*r * 4) as u64)
        };
        for layer in &plan.layers {
            for op in &self.graph.ops[layer.ops_lo..layer.ops_hi] {
                match op {
                    Op::RmsNorm { x, y, w: _, rows: 1, n, .. } => {
                        if row_of(*x) != Some(*n) || row_of(*y) != Some(*n) {
                            return false;
                        }
                    }
                    Op::Matvec { w, x, y, inn, out: _, pro: Prologue::None, .. } => {
                        if !matches!(w.fmt, Fmt::Q4_K | Fmt::Q6_K | Fmt::Q5_K | Fmt::Q8_0) {
                            return false;
                        }
                        if row_of(*x) != Some(*inn) || row_of(*y).is_none() {
                            return false;
                        }
                    }
                    Op::AddBias { v, n, .. } => {
                        if row_of(*v) != Some(*n) {
                            return false;
                        }
                    }
                    Op::StdPrep { q, k, v, .. } => {
                        if !within(*q) || !within(*k) || !within(*v) {
                            return false;
                        }
                    }
                    Op::Attn { q, k, v, out, prep: None, .. } => {
                        if !within(*q) || !within(*k) || !within(*v) || !within(*out) {
                            return false;
                        }
                    }
                    Op::ResNorm { .. } => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// ROUND9 (copy-only): grouped/batched MoE prefill for one chunk of
    /// `tokens` at `self.pos` (the caller advances `pos`). Per layer:
    /// submit A runs the batched attention segment plus per-token GPU
    /// routing; the CPU groups the routed assignments by expert; submit B
    /// gathers token activations into expert-major rows and runs batched
    /// gate/up/down per expert, then a weighted combine and batched
    /// ResNorm. Returns the greedy prediction for the chunk's last token
    /// when `want_pred` is set.
    /// SPEC-VERIFY M1 (prototype, 2026-12-03): batched-decode verify pass.
    /// Runs the decode-shaped MoE layer stack over `toks.len()` positions in
    /// ONE submit_encoder — GPU-side routing, no CPU grouping/readback —
    /// and leaves every position's logits in `graph.logits` rows
    /// [0..toks.len()). Env-gated: unless UNDERKEEL_SPEC_VERIFY=1 this
    /// returns false with zero state change, and no stock path calls it.
    /// On success advances `self.pos` by toks.len() (KV appended per
    /// position by the StdPrep loop, exactly as sequential decode does).
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    pub fn forward_moe_verify(&mut self, _toks: &[u32]) -> bool {
        // The MoE spec-verify path is Metal-only in this build; false is
        // this function's documented unavailable state (zero state change).
        false
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn forward_moe_verify(&mut self, toks: &[u32]) -> bool {
        if std::env::var("UNDERKEEL_SPEC_VERIFY").map(|v| v != "1").unwrap_or(true) {
            return false;
        }
        if toks.is_empty() || toks.len() > 8 || !self.moe_fused_ok() {
            return false;
        }
        // The batched lm_head (indexed matvec) cannot apply a softcap;
        // decline rather than diverge (Qwen3-MoE carries cap == 0.0).
        match self.moe.as_ref().map(|p| &p.lm) {
            Some(Op::Matvec { cap, .. }) if *cap == 0.0 => {}
            _ => return false,
        }
        let t_n = toks.len();
        self.ensure_capacity(t_n);
        // SPEC-VERIFY M2 gates (each defaults off; M1 behavior when all
        // unset): SV_GROUP = consolidated grouped expert stage;
        // SV_SEL = sel routing (dot2/dot2b + in-dual selection);
        // SV_BATCH = Step 2 batch matvec for shared matrices.
        let sv_group = std::env::var("UNDERKEEL_SV_GROUP").map(|v| v == "1").unwrap_or(false);
        let sv_batch = std::env::var("UNDERKEEL_SV_BATCH").map(|v| v == "1").unwrap_or(false);
        let sv_sel_req = std::env::var("UNDERKEEL_SV_SEL").map(|v| v == "1").unwrap_or(false);
        // Sel conditions mirror decode's ROUTE_SEL gate, plus the
        // per-row form's dot2 availability (UNDERKEEL_ROUTE2).
        let route2_ok = std::env::var("UNDERKEEL_ROUTE2").map(|v| v != "0").unwrap_or(true);
        let sv_sel = sv_sel_req && {
            let plan0 = self.moe.as_ref().expect("fused MoE");
            plan0.n_used <= 8
                && plan0.n_expert <= 128
                && plan0.ff % 16 == 0
                && self.cfg.hidden % 256 == 0
                && (sv_group || route2_ok)
        };
        if sv_group {
            // Identity grouping: slots stay in (row, slot) order, so
            // the gather/combine index maps are static for (t_n, topk)
            // — uploaded once per call, no GPU readback, no sync.
            let plan0 = self.moe.as_ref().expect("fused MoE");
            let topk0 = plan0.n_used;
            let slots0 = t_n * topk0;
            let mut idx_f: Vec<f32> = Vec::with_capacity(slots0);
            let mut slot_f: Vec<f32> = Vec::with_capacity(slots0);
            for s in 0..slots0 {
                idx_f.push(f32::from_bits((s / topk0) as u32));
                slot_f.push(f32::from_bits(s as u32));
            }
            self.rt.write_act(plan0.pidx, &idx_f);
            self.rt.write_act(plan0.pslotrow, &slot_f);
        }
        let start_pos = self.pos;
        let hidden = self.cfg.hidden;
        let eps = self.cfg.eps;
        {
            let GgufLlm { rt, graph, kv, moe, .. } = self;
            let plan = moe.as_ref().expect("fused MoE");
            let ff = plan.ff;
            let n_expert = plan.n_expert;
            let topk = plan.n_used;
            let norm = plan.norm_topk;
            let scale = if plan.weight_scale == 0.0 { 1.0 } else { plan.weight_scale };
            // (graph base, graph row, batch base, batch row), in elems.
            // Copied from prefill_moe_chunk: the plan buffers are allocated
            // at batch capacity, so row t of a single-token Act lives at
            // base + t * brow.
            let mut qk_row = self.cfg.heads * self.cfg.hd + 2 * (self.cfg.kvh * self.cfg.hd);
            if let Some(l0) = plan.layers.first() {
                for op in &graph.ops[l0.ops_lo..l0.ops_hi] {
                    if let Op::Matvec { y, out, .. } = op {
                        if *y == plan.bqkv {
                            qk_row = *out;
                            break;
                        }
                    }
                }
            }
            let q_dim = self.cfg.heads * self.cfg.hd;
            let kv_dim = self.cfg.kvh * self.cfg.hd;
            let table: [(Act, usize, Act, usize); 7] = [
                (plan.bx, hidden, plan.bx, hidden),
                (plan.bh, hidden, plan.bh, hidden),
                (plan.bo, hidden, plan.bo, hidden),
                (plan.ba, q_dim, plan.ba, q_dim),
                (plan.bk_sep, kv_dim, plan.bk_sep, kv_dim),
                (plan.bv_sep, kv_dim, plan.bv_sep, kv_dim),
                (plan.bqkv, q_dim + 2 * kv_dim, plan.pq, qk_row),
            ];
            let map_off = |off: Act, t: usize| -> Act {
                for (base, grow, bbase, brow) in table {
                    if off >= base && off < base + (grow * 4) as u64 {
                        return bbase + (t * brow * 4) as u64 + (off - base);
                    }
                }
                off
            };
            rt.submit_encoder(|runtime, enc| {
                assert!(
                    runtime.encode_embed_b(enc, toks, plan.bx),
                    "spec-verify embed failed"
                );
                for layer in &plan.layers {
                    let seg = &graph.ops[layer.ops_lo..layer.ops_hi];
                    for op in seg {
                        match op {
                            Op::RmsNorm { x, y, w, n, eps, .. } => {
                                assert!(
                                    runtime.encode_rms_b(enc, *x, *y, *w, *n, *eps, t_n),
                                    "spec-verify batch rms failed"
                                );
                            }
                            Op::Matvec { w, x, y, inn, out, cap, .. } => {
                                let yb = if *y == plan.bqkv { plan.pq } else { *y };
                                // SPEC-VERIFY M2 Step 2 (SV_BATCH): true
                                // batch matvec for the shared matrices -
                                // each weight tile is loaded once and
                                // applied to all t_n rows (keel *_batch
                                // kernels via encode_matvec_b). Layout
                                // guard: the batch kernel writes y rows
                                // at stride `out`, while the bqkv output
                                // lands in PQ at row stride qk_row, so
                                // the batch form is valid there only
                                // when qk_row == out. Per-op fallback to
                                // the M1 indexed form whenever the batch
                                // encoder declines (rows < 2, fmt).
                                let batched = sv_batch
                                    && (*y != plan.bqkv || qk_row == *out)
                                    && runtime.encode_matvec_b(enc, *w, *x, yb, *inn, *out, *cap, t_n);
                                if !batched {
                                    match w.fmt {
                                        Fmt::Q4_K => runtime.encode_q4k_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64),
                                        Fmt::Q6_K => runtime.encode_q6k_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64, false),
                                        Fmt::Q5_K => runtime.encode_q5k_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64),
                                        Fmt::Q8_0 => runtime.encode_q8_0_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64),
                                        _ => unreachable!("spec-verify segment matvec fmt escaped the batch classifier"),
                                    }
                                }
                            }
                            Op::AddBias { v, b, n } => {
                                assert!(
                                    runtime.encode_addbias_b(enc, *v, *b, *n, t_n),
                                    "spec-verify batch addbias failed"
                                );
                            }
                            Op::StdPrep { .. } => {
                                // Decode-exact per-token prep (norm/rope/
                                // KV append at start_pos + t), NOT the
                                // batched std_prep_b: the correctness gate
                                // compares against sequential decode.
                                for t in 0..t_n {
                                    let mut o2 = op.clone();
                                    if let Op::StdPrep { q, k: kk, v, .. } = &mut o2 {
                                        *q = map_off(*q, t);
                                        *kk = map_off(*kk, t);
                                        *v = map_off(*v, t);
                                    }
                                    runtime.encode_op(enc, &o2, kv, start_pos + t);
                                }
                            }
                            Op::Attn { .. } => {
                                // Decode-exact per-token attention.
                                for t in 0..t_n {
                                    let mut o2 = op.clone();
                                    if let Op::Attn { q, k: kk, v, out, .. } = &mut o2 {
                                        *q = map_off(*q, t);
                                        *kk = map_off(*kk, t);
                                        *v = map_off(*v, t);
                                        *out = map_off(*out, t);
                                    }
                                    runtime.encode_op(enc, &o2, kv, start_pos + t);
                                }
                            }
                            Op::ResNorm { bf, bx, bh, wnext, n, eps } => {
                                assert!(
                                    runtime.encode_resnorm_b(enc, *bf, *bx, *bh, *wnext, *n, *eps, t_n),
                                    "spec-verify batch resnorm failed"
                                );
                            }
                            _ => unreachable!("spec-verify segment op escaped the batch classifier"),
                        }
                    }
                    let router = layer.router_w.expect("F32 router");
                    let slots = t_n * topk;
                    if sv_group && sv_sel {
                        // Grouped sel: logits only; the grouped dual
                        // derives ids/scales in-kernel per token.
                        assert!(
                            runtime.encode_moe_route_dot2b(
                                enc,
                                router.off,
                                plan.bh,
                                plan.prouter,
                                n_expert,
                                hidden,
                                topk,
                                norm,
                                scale,
                                t_n,
                            ),
                            "spec-verify dot2b failed"
                        );
                    } else if !sv_sel {
                        assert!(
                            runtime.encode_moe_route_b(
                                enc,
                                router.off,
                                plan.bh,
                                plan.prouter,
                                plan.pbids,
                                plan.pbscales,
                                n_expert,
                                hidden,
                                topk,
                                norm,
                                scale,
                                t_n,
                            ),
                            "spec-verify route_b failed"
                        );
                    }
                    if sv_group {
                        // SPEC-VERIFY M2 Step 1a: consolidated expert
                        // stage — gather the rows once, then ONE dual,
                        // ONE down, ONE combine, ONE resnorm for all
                        // t_n * topk slots (identity grouping; the
                        // static pidx/pslotrow were uploaded pre-submit).
                        runtime.encode_gather_rows(enc, plan.bh, plan.pidx, plan.pgx, slots, hidden);
                        if sv_sel {
                            runtime.encode_q4k_dual_sel_v(
                                enc, layer.gate.off, layer.up.off, plan.pbids, plan.pbscales,
                                plan.prouter, plan.pgx, plan.bm, ff, hidden, slots, hidden as u64,
                                n_expert, topk, norm, scale,
                            );
                        } else {
                            runtime.encode_q4k_dual_v(
                                enc, layer.gate.off, layer.up.off, plan.pbids, plan.pgx, plan.bm,
                                ff, hidden, slots, hidden as u64,
                            );
                        }
                        match layer.down.fmt {
                            Fmt::Q4_K => runtime.encode_q4k_indexed(
                                enc, layer.down.off, plan.pbids, plan.bm, plan.pgo, hidden, ff, slots, ff as u64,
                            ),
                            Fmt::Q6_K => runtime.encode_q6k_indexed(
                                enc, layer.down.off, plan.pbids, plan.bm, plan.pgo, hidden, ff, slots, ff as u64,
                                crate::keel::q6k_repack_enabled(),
                            ),
                            _ => unreachable!("spec-verify down fmt escaped moe_fused_ok"),
                        }
                        runtime.encode_bcombine(enc, plan.pgo, plan.pslotrow, plan.pbscales, plan.bo, hidden, topk, t_n);
                        assert!(
                            runtime.encode_resnorm_b(enc, plan.bo, plan.bx, plan.bh, layer.next_norm, hidden, eps, t_n),
                            "spec-verify group resnorm failed"
                        );
                    } else if sv_sel {
                        // SPEC-VERIFY M2 Step 1b (per-row form): dot2
                        // per row first (logits into prouter rows),
                        // then the sel dual per row derives that row's
                        // selection and writes pbids/pbscales itself.
                        for t in 0..t_n {
                            let bh_t = plan.bh + (t * hidden * 4) as u64;
                            let logits_t = plan.prouter + (t * n_expert * 4) as u64;
                            assert!(
                                runtime.encode_moe_route_dot2(
                                    enc, router.off, bh_t, logits_t, n_expert, hidden, topk, norm, scale,
                                ),
                                "spec-verify dot2 failed"
                            );
                        }
                        for t in 0..t_n {
                            let bids_t = plan.pbids + (t * topk * 4) as u64;
                            let scales_t = plan.pbscales + (t * topk * 4) as u64;
                            let bh_t = plan.bh + (t * hidden * 4) as u64;
                            let bm_t = plan.bm + (t * topk * ff * 4) as u64;
                            let bo_t = plan.bo + (t * hidden * 4) as u64;
                            let pgo_t = plan.pgo + (t * topk * hidden * 4) as u64;
                            let logits_t = plan.prouter + (t * n_expert * 4) as u64;
                            runtime.encode_q4k_dual_sel_indexed(
                                enc, layer.gate.off, layer.up.off, bids_t, scales_t, logits_t,
                                bh_t, bm_t, ff, hidden, topk, n_expert, norm, scale,
                            );
                            match layer.down.fmt {
                                Fmt::Q4_K => runtime.encode_q4k_indexed(
                                    enc, layer.down.off, bids_t, bm_t, pgo_t, hidden, ff, topk, ff as u64,
                                ),
                                Fmt::Q6_K => runtime.encode_q6k_indexed(
                                    enc, layer.down.off, bids_t, bm_t, pgo_t, hidden, ff, topk, ff as u64,
                                    crate::keel::q6k_repack_enabled(),
                                ),
                                _ => unreachable!("spec-verify down fmt escaped moe_fused_ok"),
                            }
                            runtime.encode_moe_fma0(enc, bo_t, pgo_t, scales_t, hidden, topk);
                            runtime.encode_op(
                                enc,
                                &Op::ResNorm {
                                    bf: bo_t,
                                    bx: plan.bx + (t * hidden * 4) as u64,
                                    bh: bh_t,
                                    wnext: layer.next_norm,
                                    n: hidden,
                                    eps,
                                },
                                kv,
                                start_pos + t,
                            );
                        }
                    } else {
                    // Experts per row, decode-style indexed kernels, no
                    // gather/grouping: slot reads are (row, topk) pairs.
                    for t in 0..t_n {
                        let bids_t = plan.pbids + (t * topk * 4) as u64;
                        let scales_t = plan.pbscales + (t * topk * 4) as u64;
                        let bh_t = plan.bh + (t * hidden * 4) as u64;
                        let bm_t = plan.bm + (t * topk * ff * 4) as u64;
                        let bo_t = plan.bo + (t * hidden * 4) as u64;
                        let pgo_t = plan.pgo + (t * topk * hidden * 4) as u64;
                        runtime.encode_q4k_dual_indexed(
                            enc, layer.gate.off, layer.up.off, bids_t, bh_t, bm_t, ff, hidden, topk,
                        );
                        match layer.down.fmt {
                            Fmt::Q4_K => runtime.encode_q4k_indexed(
                                enc, layer.down.off, bids_t, bm_t, pgo_t, hidden, ff, topk, ff as u64,
                            ),
                            Fmt::Q6_K => runtime.encode_q6k_indexed(
                                enc, layer.down.off, bids_t, bm_t, pgo_t, hidden, ff, topk, ff as u64,
                                crate::keel::q6k_repack_enabled(),
                            ),
                            _ => unreachable!("spec-verify down fmt escaped moe_fused_ok"),
                        }
                        runtime.encode_moe_fma0(enc, bo_t, pgo_t, scales_t, hidden, topk);
                        runtime.encode_op(
                            enc,
                            &Op::ResNorm {
                                bf: bo_t,
                                bx: plan.bx + (t * hidden * 4) as u64,
                                bh: bh_t,
                                wnext: layer.next_norm,
                                n: hidden,
                                eps,
                            },
                            kv,
                            start_pos + t,
                        );
                    }
                    } // else (M1 per-row expert stage)
                }
                // lm_head for every position (batched indexed matvec into
                // graph.logits rows; pz = all-zero expert ids).
                if let Op::Matvec { w, inn, out, cap, .. } = &plan.lm {
                    // SPEC-VERIFY M2 Step 2 (SV_BATCH): batch lm_head -
                    // the head is the largest single shared matrix
                    // (0.255 GB, streamed t_n times by the indexed
                    // form). cap == 0.0 was asserted at fn entry.
                    // Fallback to the indexed form on decline.
                    let batched_lm = sv_batch
                        && runtime.encode_matvec_b(enc, *w, plan.bh, graph.logits, *inn, *out, *cap, t_n);
                    if !batched_lm {
                    match w.fmt {
                        Fmt::Q4_K => runtime.encode_q4k_indexed(enc, w.off, plan.pz, plan.bh, graph.logits, *out, *inn, t_n, *inn as u64),
                        Fmt::Q6_K => runtime.encode_q6k_indexed(enc, w.off, plan.pz, plan.bh, graph.logits, *out, *inn, t_n, *inn as u64, false),
                        Fmt::Q5_K => runtime.encode_q5k_indexed(enc, w.off, plan.pz, plan.bh, graph.logits, *out, *inn, t_n, *inn as u64),
                        Fmt::Q8_0 => runtime.encode_q8_0_indexed(enc, w.off, plan.pz, plan.bh, graph.logits, *out, *inn, t_n, *inn as u64),
                        _ => unreachable!("spec-verify lm_head fmt escaped the batch classifier"),
                    }
                    }
                }
            });
        }
        self.pos += t_n;
        true
    }

    /// SPEC-VERIFY M1 harness: run a verify pass and read back every
    /// position's logits (graph.logits rows).
    pub fn spec_verify_logits(&mut self, toks: &[u32]) -> Option<Vec<Vec<f32>>> {
        if !self.forward_moe_verify(toks) {
            return None;
        }
        let vocab = self.graph.vocab;
        let base = self.graph.logits;
        let mut rows = Vec::with_capacity(toks.len());
        for t in 0..toks.len() {
            rows.push(self.act_vec(base + (t * vocab * 4) as u64, vocab));
        }
        Some(rows)
    }


    /// C2 admission (CUDA batched MoE prefill): SwigluOAI MXFP4
    /// experts on every layer, an F32 router staged for the GPU
    /// route kernels (with its CPU copy present), topk <= 8, and
    /// GEMM-friendly dims. PROMOTED 2026-12-05: default ON;
    /// UNDERKEEL_CUDA_MOE_PREFILL=0 is the verified opt-out back
    /// to the per-token prefill. See RAZER-GPTOSS-C2.md.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn moe_prefill_cuda_ok(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            std::env::var("UNDERKEEL_CUDA_MOE_PREFILL")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        if !on {
            return false;
        }
        let plan = match self.moe.as_ref() {
            Some(p) => p,
            None => return false,
        };
        if !plan.swiglu_oai || plan.n_used == 0 || plan.n_used > 8 {
            return false;
        }
        let hidden = self.cfg.hidden;
        let ff = plan.ff;
        if hidden == 0 || ff == 0 || hidden % 32 != 0 || ff % 32 != 0 {
            return false;
        }
        // The grouped GEMM's per-expert offset math is u32-wide.
        if (ff as u64) * ((hidden / 32) * 17) as u64 >= (1 << 31)
            || (hidden as u64) * ((ff / 32) * 17) as u64 >= (1 << 31)
        {
            return false;
        }
        plan.layers.iter().all(|l| {
            l.gate.fmt == Fmt::Mxfp4
                && l.up.fmt == Fmt::Mxfp4
                && l.down.fmt == Fmt::Mxfp4
                && l.router_w.is_some()
                && l.router_cpu.is_some()
        })
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn moe_prefill_cuda_ok(&self) -> bool {
        false
    }

    /// C2: one batched MoE prefill chunk on CUDA. Per layer:
    /// submit A encodes the layer's attention segment at batch T
    /// (the segment ops are batch-shaped; the sinks flash kernel
    /// is per-row causal), the batched GPU router scores all rows
    /// (bitwise the CPU router), the literal CPU route_topk picks
    /// per row, and submit B runs the grouped expert stage
    /// (gather, tiled MXFP4 grouped GEMMs, SwigluOAI, weighted
    /// combine into bacc) plus the tail ResNorm. The prediction
    /// (final chunk only) is the lm head over the last row,
    /// argmaxed by the stock moe_token.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn prefill_moe_chunk(&mut self, tokens: &[u32], want_pred: bool) -> Option<u32> {
        let t = tokens.len();
        let start_pos = self.pos;
        let (hidden, ff, topk, n_expert, norm_topk, weight_scale) = {
            let plan = self.moe.as_ref().unwrap();
            (
                self.cfg.hidden,
                plan.ff,
                plan.n_used,
                plan.n_expert,
                plan.norm_topk,
                plan.weight_scale,
            )
        };
        let (bx, bh, prouter, pgx, pgg, pgu, pgm, pgo) = {
            let plan = self.moe.as_ref().unwrap();
            (
                plan.bx, plan.bh, plan.prouter, plan.pgx, plan.pgg, plan.pgu, plan.pgm,
                plan.pgo,
            )
        };
        let (pidx, pslotrow, peid, pbscales, pgroups, bacc) = {
            let plan = self.moe.as_ref().unwrap();
            (
                plan.pidx, plan.pslotrow, plan.peid, plan.pbscales, plan.pgroups,
                plan.bacc,
            )
        };
        let logits_act = self.graph.logits;
        let vocab = self.graph.vocab;
        self.rt
            .embed_tokens_sync(tokens, bx)
            .expect("C2 prefill: embed failed");
        let n_layers = self.moe.as_ref().unwrap().layers.len();
        for li in 0..n_layers {
            let (ops_lo, ops_hi, gate, up, down, gb, ub, db, router_w, router_bias, next_norm, lm) = {
                let plan = self.moe.as_ref().unwrap();
                let layer = &plan.layers[li];
                (
                    layer.ops_lo,
                    layer.ops_hi,
                    layer.gate,
                    layer.up,
                    layer.down,
                    layer.gate_bias,
                    layer.up_bias,
                    layer.down_bias,
                    layer.router_w,
                    layer.router_bias.clone(),
                    layer.next_norm,
                    plan.lm.clone(),
                )
            };
            let last = li + 1 == n_layers;
            // Submit A: the batched attention segment.
            let seg_ops: Vec<Op> = self.graph.ops[ops_lo..ops_hi].to_vec();
            let gseg = Graph {
                ops: seg_ops,
                x: bx,
                logits: logits_act,
                vocab,
            };
            self.rt
                .encode_batch_sync(&gseg, &self.kv, start_pos, t)
                .expect("C2 prefill: segment encode failed");
            // Batched route: GPU logits + literal CPU top-k per row.
            let rw = router_w.expect("C2 admission requires a staged router");
            assert!(
                self.rt.encode_route_logits_b(
                    bh,
                    rw,
                    router_bias.as_deref(),
                    prouter,
                    hidden,
                    n_expert,
                    t,
                ),
                "C2 prefill: batched route failed (layer {li})"
            );
            let mut logits = vec![0f32; t * n_expert];
            self.rt.read_act(prouter, &mut logits);
            let mut ids_f = vec![0f32; t * topk];
            let mut scales_f = vec![0f32; t * topk];
            for r in 0..t {
                let sel = route_topk(
                    &logits[r * n_expert..(r + 1) * n_expert],
                    topk,
                    norm_topk,
                    weight_scale,
                );
                for (s, (eid, w)) in sel.iter().enumerate() {
                    ids_f[r * topk + s] = f32::from_bits(*eid as u32);
                    scales_f[r * topk + s] = *w;
                }
            }
            self.rt.write_act(pbscales, &scales_f);
            let mut groups: Vec<(usize, usize, usize)> = Vec::new();
            let rows_used = moe_group_rows(
                &ids_f, t, topk, n_expert, pidx, pslotrow, peid, &self.rt, &mut groups, 0,
            );
            let mut groups_f: Vec<f32> = Vec::with_capacity(groups.len() * 3);
            let mut total_mtiles = 0usize;
            let mut total_mtiles32 = 0usize;
            let mut total_mtiles64 = 0usize;
            for &(e, r0, c) in &groups {
                groups_f.push(f32::from_bits(e as u32));
                groups_f.push(f32::from_bits(r0 as u32));
                groups_f.push(f32::from_bits(c as u32));
                total_mtiles += (c + 15) / 16;
                total_mtiles32 += (c + 31) / 32;
                total_mtiles64 += (c + 63) / 64;
            }
            self.rt.write_act(pgroups, &groups_f);
            // Submit B: the grouped expert stage into bacc.
            self.rt
                .encode_moe_experts_b(
                    gate, up, down, gb, ub, db, bh, pgx, pgg, pgu, pgm, pgo, pidx,
                    pgroups, pslotrow, pbscales, peid, bacc, hidden, ff, rows_used,
                    groups.len(), total_mtiles, total_mtiles32, total_mtiles64, topk, t,
                )
                .expect("C2 prefill: expert stage failed");
            // Tail: ResNorm over all rows (writes next layer's bh).
            let tail = vec![Op::ResNorm {
                bf: bacc,
                bx,
                bh,
                wnext: next_norm,
                n: hidden,
                eps: self.cfg.eps,
            }];
            let gtail = Graph {
                ops: tail,
                x: bx,
                logits: logits_act,
                vocab,
            };
            self.rt
                .encode_batch_sync(&gtail, &self.kv, start_pos, t)
                .expect("C2 prefill: tail encode failed");
            if last && want_pred {
                // lm head over the LAST row only, stock argmax.
                let lm_last = match lm {
                    Op::Matvec { w, cap, .. } => Op::Matvec {
                        w,
                        x: bh + ((t - 1) * hidden * 4) as u64,
                        y: logits_act,
                        inn: hidden,
                        out: vocab,
                        pro: Prologue::None,
                        cap,
                    },
                    _ => unreachable!("plan.lm is a Matvec"),
                };
                let glm = Graph {
                    ops: vec![lm_last],
                    x: bx,
                    logits: logits_act,
                    vocab,
                };
                self.rt
                    .encode_batch_sync(&glm, &self.kv, start_pos, 1)
                    .expect("C2 prefill: lm encode failed");
                                                return Some(self.moe_token());
            }
        }
                None
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn prefill_moe_chunk(&mut self, tokens: &[u32], want_pred: bool) -> Option<u32> {
        let t_n = tokens.len();
        let hidden = self.cfg.hidden;
        let q_dim = self.cfg.heads * self.cfg.hd;
        let kv_dim = self.cfg.kvh * self.cfg.hd;
        let eps = self.cfg.eps;
        let start_pos = self.pos;
        let mut ids_f: Vec<f32> = Vec::new();
        let mut groups: Vec<(usize, usize, usize)> = Vec::with_capacity(256);
        let dbg_t = std::env::var("UNDERKEEL_MOE_BATCH_DEBUG").is_ok();
        // ROUND10: batched Submit-A prep/attn/route (default on; =0 reverts each to the per-token loop).
        let r10_prep_b = std::env::var("UNDERKEEL_R10_PREP_B").map(|v| v != "0").unwrap_or(true);
        // ROUND10: attn_flash_b is OPT-IN (=1): its online-softmax reduction
        // moves KL Reference PPL 10.6856 -> 10.6712, failing the Phase 5
        // exactness bar, so the per-token attention stays the default.
        // ROUND12: default ON since the flash nondeterminism was
        // root-caused (missing threadgroup barrier before the red[]
        // overwrite in the flash kernels) and fixed; 6/6 KL runs at
        // exactly the stock PPL (10.6856). UNDERKEEL_R10_ATTN_B=0
        // restores the per-token attention path.
        let r10_attn_b = std::env::var("UNDERKEEL_R10_ATTN_B").map(|v| v != "0").unwrap_or(true);
        let r10_route_b = std::env::var("UNDERKEEL_R10_ROUTE_B").map(|v| v != "0").unwrap_or(true);
        // ROUND10: grouped-tile expert kernel (opt-in until measured; =1 enables).
        let r10_grouped = std::env::var("UNDERKEEL_R10_GROUPED").map(|v| v == "1").unwrap_or(false);
        // PHASE36: batched-GEMM segment matvecs (keel DIRECT_B
        // FP16-MMA pipes) in place of the indexed decode kernels;
        // opt-in until gated + formal-proven. KL-class by
        // construction (f16 activation transpose + tiled MMA
        // reduction order) — see ROUND40-PHASE36 report.
        // PHASE36 PROMOTED (ROUND40): the segment GEMM is the
        // default for MoE prefill (KL-class, fagate PASS
        // 2688/2688 mean KL 2.9e-6, formals +31–38%).
        // UNDERKEEL_PREFILL_GEMM=0 restores the bit-exact
        // indexed dispatch; the fagate override still wins.
        let p36_gemm = match prefill_gemm_override() {
            0 => false,
            1 => true,
            _ => std::env::var("UNDERKEEL_PREFILL_GEMM").map(|v| v != "0").unwrap_or(true),
        };
        // PHASE37 PROMOTED (ROUND41): grouped expert GEMM (DIRECT_B
        // MMA over expert buckets) is the scoped default for MoE
        // prefill experts. Gate: fagate EXPERT mode PASS (argmax
        // 2688/2688, mean KL 2.25e-6, fresh chains identical);
        // formals 539.0/507.7/429.7 vs Phase 36 380.8/346.1/299.9.
        // KL-class, NOT bit-exact; UNDERKEEL_EXPERT_GEMM=0 restores
        // the indexed expert stage exactly; the fagate override
        // wins over the env.
        let p37_expert_gemm = match expert_gemm_override() {
            0 => false,
            1 => true,
            _ => std::env::var("UNDERKEEL_EXPERT_GEMM").map(|v| v != "0").unwrap_or(true),
        };
        // PHASE39: hybrid expert split is the scoped MoE prefill
        // default — buckets below the threshold run the indexed
        // stage instead of the grouped GEMM (their 64-wide token
        // tiles are mostly pad: measured fill 0.52-0.57 steady,
        // 0.29 on the cold chunk; the indexed stage's per-row cost
        // crosses the grouped padded-row cost at bucket ~18).
        // Gate: fagate P39 PASS (argmax 2688/2688, mean KL
        // 1.868e-6, fresh chains identical incl. the 1024/2048
        // arms); formals n=5 702.0/710.2/692.6 vs Phase 38's
        // 601.4/649.5/659.2. KL-class (small buckets take the
        // indexed reduction order); UNDERKEEL_P39_HYBRID=0
        // restores the Phase 38 config exactly; the fagate
        // override wins over the env. Threshold:
        // UNDERKEEL_P39_HYBRID_T (default 24).
        let p39_hybrid = match p39_hybrid_override() {
            0 => false,
            1 => true,
            _ => std::env::var("UNDERKEEL_P39_HYBRID").map(|v| v != "0").unwrap_or(true),
        };
        let p39_t: usize = std::env::var("UNDERKEEL_P39_HYBRID_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24);
        let split_t = if p39_hybrid { p39_t } else { 0 };
        // PHASE38 pricing arms (TIMING ONLY - outputs are garbage;
        // for submitA stage bounds in a pricing run, never a config):
        // skip the Attn dispatch / the StdPrep dispatch in submitA.
        let p38_skip_attn = std::env::var("UNDERKEEL_P38_SKIP_ATTN").is_ok();
        let p38_skip_prep = std::env::var("UNDERKEEL_P38_SKIP_PREP").is_ok();
        // PHASE38: batched flash attention (FA2 MMA pipes) for the
        // prefill attention core in place of scalar attn_flash_b is
        // the scoped default for MoE prefill attention. Gate: fagate
        // ATTN mode PASS (argmax 2688/2688, mean KL 9.43e-7, fresh
        // chains identical incl. the 1024/2048 arms); formals n=5
        // 601.4/649.5/659.2 vs Phase 37 539.0/507.7/429.7. KL-class
        // by construction (half-fragment staging), NOT bit-exact;
        // UNDERKEEL_P38_ATTN=0 restores attn_flash_b exactly; the
        // fagate override wins over the env.
        let p38_attn = match attn_fa2_override() {
            0 => false,
            1 => true,
            _ => std::env::var("UNDERKEEL_P38_ATTN").map(|v| v != "0").unwrap_or(true),
        };
        let (mut t_a, mut t_g, mut t_b) = (0.0f64, 0.0f64, 0.0f64);
        // PHASE37 pricing harness (env-gated, read-only): per-layer
        // expert bucket counts for this chunk, printed once below.
        let p37_stats = std::env::var("UNDERKEEL_P37_ROUTE_STATS").is_ok();
        let mut p37_counts: Vec<usize> = Vec::new();
        // PHASE40 pricing harness (env-gated, read-only): per-chunk
        // grouped-stage tile accounting, printed once below.
        // tilemax = every big group pays ceil(max_cnt/64) tiles (the
        // dispatch grid height is set by the largest bucket);
        // tileper = each group pays only its own ceil(cnt/64) tiles.
        let p40_stats = std::env::var("UNDERKEEL_P40_STATS").is_ok();
        let (mut p40_grp, mut p40_real, mut p40_tilemax, mut p40_tileper, mut p40_tileper32) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let time_t = dbg_t || p40_stats;
        let mut pred: Option<u32> = None;
        let mut lm_logits: Vec<f32> = Vec::new();
        {
            let GgufLlm { rt, graph, kv, moe, .. } = self;
            let plan = moe.as_ref().expect("fused MoE");
            let ff = plan.ff;
            let n_expert = plan.n_expert;
            let k = plan.n_used;
            let norm = plan.norm_topk;
            let scale = if plan.weight_scale == 0.0 { 1.0 } else { plan.weight_scale };
            ids_f.resize(t_n * k, 0.0);
            // The QK matvec writes packed [T][qk_row] into PQ because the
            // bqkv slot stride (q_dim + 2*kv_dim) differs from its `out`.
            let mut qk_row = q_dim + 2 * kv_dim;
            if let Some(l0) = plan.layers.first() {
                for op in &graph.ops[l0.ops_lo..l0.ops_hi] {
                    if let Op::Matvec { y, out, .. } = op {
                        if *y == plan.bqkv {
                            qk_row = *out;
                            break;
                        }
                    }
                }
            }
            if p36_gemm {
                // x_ht scratch for the widest segment input
                // (O's q_dim) at this chunk's padded batch.
                let k_pad = (t_n + 63) & !63;
                rt.ensure_x_ht((q_dim * k_pad * 2) as u64);
            }
            if p37_expert_gemm {
                // x_ht scratch for both expert input (hidden) and fused
                // gate+up->x_ht_mid (ff) at the grouped-row padded batch.
                rt.ensure_x_ht(((hidden + ff) * MOE_PREFILL_ROWS * 2) as u64);
            }
            // (graph base, graph row, batch base, batch row), in elems.
            let table: [(Act, usize, Act, usize); 7] = [
                (plan.bx, hidden, plan.bx, hidden),
                (plan.bh, hidden, plan.bh, hidden),
                (plan.bo, hidden, plan.bo, hidden),
                (plan.ba, q_dim, plan.ba, q_dim),
                (plan.bk_sep, kv_dim, plan.bk_sep, kv_dim),
                (plan.bv_sep, kv_dim, plan.bv_sep, kv_dim),
                (plan.bqkv, q_dim + 2 * kv_dim, plan.pq, qk_row),
            ];
            let map_off = |off: Act, t: usize| -> Act {
                for (base, grow, bbase, brow) in table {
                    if off >= base && off < base + (grow * 4) as u64 {
                        return bbase + (t * brow * 4) as u64 + (off - base);
                    }
                }
                off
            };
            let enc_submit_a = |runtime: &Runtime, enc: &metal::ComputeCommandEncoderRef, li: usize| {
                let layer = &plan.layers[li];
                let seg = &graph.ops[layer.ops_lo..layer.ops_hi];
                if li == 0 {
                    // Batched embed (encode_embed would be wrong here:
                    // its shared CPU token slot is read at GPU exec
                    // time, so N tokens in one buffer all embed the
                    // last id).
                    assert!(
                        runtime.encode_embed_b(enc, tokens, plan.bx),
                        "MoE batch embed failed"
                    );
                    runtime.maybe_barrier(enc);
                }
                let mut last_x_ht: Option<(Act, usize)> = None;
                for op in seg {
                    match op {
                        Op::RmsNorm { x, y, w, n, eps, .. } => {
                            if last_x_ht.is_some() { runtime.maybe_barrier(enc); }
                            last_x_ht = None;
                            assert!(
                                runtime.encode_rms_b(enc, *x, *y, *w, *n, *eps, t_n),
                                "batch rms failed"
                            );
                            runtime.maybe_barrier(enc);
                        }
                        Op::Matvec { w, x, y, inn, out, cap, .. } => {
                            let yb = if *y == plan.bqkv { plan.pq } else { *y };
                            let reuse_ht = last_x_ht == Some((*x, *inn));
                            if !reuse_ht && last_x_ht.is_some() {
                                runtime.maybe_barrier(enc);
                            }
                            let p36_done = p36_gemm && {
                                let xs = ((map_off(*x, 1) - map_off(*x, 0)) / 4) as usize;
                                let ys = ((map_off(*y, 1) - map_off(*y, 0)) / 4) as usize;
                                xs == *inn && ys == *out && runtime.encode_matvec_gemm_ex(
                                    enc, *w, *x, yb, *inn, *out, *cap, t_n, reuse_ht,
                                )
                            };
                            if p36_done {
                                last_x_ht = Some((*x, *inn));
                            } else {
                                last_x_ht = None;
                            }
                            if p36_done {
                                // dispatched above
                            } else if std::env::var("UNDERKEEL_R9_A_OLD").is_ok() {
                                let mut s = 0usize;
                                while s < t_n {
                                    let (consume, rows) = moe_batch_chunk(t_n - s);
                                    assert!(
                                        runtime.encode_matvec_b(
                                            enc,
                                            *w,
                                            *x + (s * inn * 4) as u64,
                                            yb + (s * out * 4) as u64,
                                            *inn,
                                            *out,
                                            *cap,
                                            rows,
                                        ),
                                        "batch matvec failed"
                                    );
                                    s += consume;
                                }
                                runtime.maybe_barrier(enc);
                            } else {
                                match w.fmt {
                                    Fmt::Q4_K => runtime.encode_q4k_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64),
                                    Fmt::Q6_K => runtime.encode_q6k_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64, false),
                                    Fmt::Q5_K => runtime.encode_q5k_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64),
                                    Fmt::Q8_0 => runtime.encode_q8_0_indexed(enc, w.off, plan.pz, *x, yb, *out, *inn, t_n, *inn as u64),
                                    _ => unreachable!("segment matvec fmt escaped the batch classifier"),
                                }
                                runtime.maybe_barrier(enc);
                            }
                        }
                        Op::AddBias { v, b, n } => {
                            if last_x_ht.is_some() { runtime.maybe_barrier(enc); }
                            last_x_ht = None;
                            assert!(
                                runtime.encode_addbias_b(enc, *v, *b, *n, t_n),
                                "batch addbias failed"
                            );
                            runtime.maybe_barrier(enc);
                        }
                        Op::StdPrep { q, k: kk, v, layer, nq, nk, fr, heads, kvh, hd, rope_dim, rope_neox, eps } => {
                            if last_x_ht.is_some() { runtime.maybe_barrier(enc); }
                            last_x_ht = None;
                            let batched = !p38_skip_prep && r10_prep_b && runtime.encode_std_prep_b(
                                enc, kv,
                                map_off(*q, 0), map_off(*kk, 0), map_off(*v, 0),
                                *layer, *nq, *nk, *fr, *heads, *kvh, *hd,
                                *rope_dim, *rope_neox, *eps, start_pos, t_n,
                                ((map_off(*q, 1) - map_off(*q, 0)) / 4) as usize,
                                ((map_off(*kk, 1) - map_off(*kk, 0)) / 4) as usize,
                                ((map_off(*v, 1) - map_off(*v, 0)) / 4) as usize,
                            );
                            if p38_skip_prep {
                                // PHASE38 pricing skip (timing bound only).
                            } else if !batched {
                                for t in 0..t_n {
                                    let mut o2 = op.clone();
                                    if let Op::StdPrep { q, k: kk, v, .. } = &mut o2 {
                                        *q = map_off(*q, t);
                                        *kk = map_off(*kk, t);
                                        *v = map_off(*v, t);
                                    }
                                    runtime.encode_op(enc, &o2, kv, start_pos + t);
                                }
                            }
                            runtime.maybe_barrier(enc);
                        }
                        Op::Attn { q, out, layer, heads, hd, kvh, win, scale, prep, .. } => {
                            if last_x_ht.is_some() { runtime.maybe_barrier(enc); }
                            last_x_ht = None;
                            let fa2 = !p38_skip_attn && p38_attn && prep.is_none() && t_n >= 32
                                && (*hd == 64 || *hd == 128) && runtime.encode_attn_fa2_mma(
                                enc, map_off(*q, 0), kv, *layer, map_off(*out, 0),
                                *heads, *hd, *kvh, *win, *scale, start_pos, t_n,
                                ((map_off(*q, 1) - map_off(*q, 0)) / 4) as usize,
                                ((map_off(*out, 1) - map_off(*out, 0)) / 4) as usize,
                            );
                            let batched = fa2 || (!p38_skip_attn && r10_attn_b && prep.is_none() && runtime.encode_attn_flash_b(
                                enc, map_off(*q, 0), kv, *layer, map_off(*out, 0),
                                *heads, *hd, *kvh, *win, *scale, start_pos, t_n,
                                ((map_off(*q, 1) - map_off(*q, 0)) / 4) as usize,
                                ((map_off(*out, 1) - map_off(*out, 0)) / 4) as usize,
                            ));
                            if p38_skip_attn {
                                // PHASE38 pricing skip (timing bound only).
                            } else if !batched {
                                for t in 0..t_n {
                                    let mut o2 = op.clone();
                                    if let Op::Attn { q, k: kk, v, out, .. } = &mut o2 {
                                        *q = map_off(*q, t);
                                        *kk = map_off(*kk, t);
                                        *v = map_off(*v, t);
                                        *out = map_off(*out, t);
                                    }
                                    runtime.encode_op(enc, &o2, kv, start_pos + t);
                                }
                            }
                            runtime.maybe_barrier(enc);
                        }
                        Op::ResNorm { bf, bx, bh, wnext, n, eps } => {
                            if last_x_ht.is_some() { runtime.maybe_barrier(enc); }
                            last_x_ht = None;
                            assert!(
                                runtime.encode_resnorm_b(enc, *bf, *bx, *bh, *wnext, *n, *eps, t_n),
                                "batch resnorm failed"
                            );
                            runtime.maybe_barrier(enc);
                        }
                        _ => unreachable!("segment op escaped the batch classifier"),
                    }
                }
                if last_x_ht.is_some() { runtime.maybe_barrier(enc); }
                let router = layer.router_w.expect("F32 router");
                let batched_route = r10_route_b && runtime.encode_moe_route_b(
                    enc,
                    router.off,
                    plan.bh,
                    plan.prouter,
                    plan.pbids,
                    plan.pbscales,
                    n_expert,
                    hidden,
                    k,
                    norm,
                    scale,
                    t_n,
                );
                if !batched_route {
                    for t in 0..t_n {
                        runtime.encode_moe_route(
                            enc,
                            router.off,
                            plan.bh + (t * hidden * 4) as u64,
                            plan.prouter + (t * n_expert * 4) as u64,
                            plan.pbids + (t * k * 4) as u64,
                            plan.pbscales + (t * k * 4) as u64,
                            n_expert,
                            hidden,
                            k,
                            norm,
                            scale,
                        );
                    }
                }
                runtime.maybe_barrier(enc);
            };

            let skip_exp = std::env::var("UNDERKEEL_R9_SKIP_EXPERTS").is_ok();
            let b_old = std::env::var("UNDERKEEL_R9_B_OLD").is_ok();
            let b_nodual = std::env::var("UNDERKEEL_R9_B_NODUAL").is_ok();
            let q4k_small_mma = std::env::var("UNDERKEEL_P39_SMALL_MMA").map(|v| v != "0").unwrap_or(true);
            let p41_tile32 = p37_expert_gemm
                && rt.prefill_fp16_mma
                && hidden % 256 == 0
                && ff % 256 == 0
                && !b_old
                && !b_nodual
                && match p41_tile32_override() {
                    0 => false,
                    1 => true,
                    _ => std::env::var("UNDERKEEL_P41_TILE32").map(|v| v != "0").unwrap_or(true),
                };
            let p41_split_t: usize = std::env::var("UNDERKEEL_P41_SPLIT_T")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let enc_submit_b = |runtime: &Runtime, enc: &metal::ComputeCommandEncoderRef, li: usize,
                                groups: &[(usize, usize, usize)], rows_used: usize, max_cnt: usize,
                                n_small: usize, small_rows: usize, max_cnt_small: usize, max_cnt_big: usize,
                                ntiles: usize| {
                let layer = &plan.layers[li];
                runtime.encode_gather_rows(enc, plan.bh, plan.pidx, plan.pgx, rows_used, hidden);
                if p41_tile32 && (ntiles > 0 || n_small > 0)
                    && layer.gate.fmt == Fmt::Q4_K && layer.up.fmt == Fmt::Q4_K
                    && matches!(layer.down.fmt, Fmt::Q4_K | Fmt::Q6_K)
                {
                    // Flat-tile DIRECT_B BN=32 FP16-MMA fused Gate+Up+SiLU -> x_ht_mid
                    // + flat-tile DIRECT_B BN=32 Down (BK=64 Q4_K / BK=32 Q6_K, 8 accs/SG,
                    // single-pass 8 KB epilogue, zero pgg/pgu/silu/pgm/2nd-transpose,
                    // zero maxw wasted threadgroups).
                    if ntiles > 0 {
                        let (k_pad, x_ht_mid_off) = runtime.encode_moe_q4k_tile32_dual_f16mma(
                            enc, layer.gate.off, layer.up.off, plan.ptiles,
                            plan.pgx, ff, hidden, rows_used, ntiles,
                        ).expect("tile32 DIRECT_B dual declined");
                        let ok_down = runtime.encode_moe_tile32_f16mma(
                            enc, layer.down, plan.ptiles, x_ht_mid_off, plan.pgo,
                            hidden, ff, k_pad, rows_used, ntiles,
                        );
                        debug_assert!(ok_down, "tile32 DIRECT_B down declined after fmt check");
                    }
                    if n_small > 0 {
                        if q4k_small_mma && hidden % 256 == 0 && max_cnt_small > 0 {
                            runtime.encode_q4k_grouped_dual_f32(
                                enc, layer.gate.off, layer.up.off, plan.pgroups,
                                plan.pgx, plan.pgm, ff, hidden, n_small, max_cnt_small,
                            );
                        } else {
                            runtime.encode_q4k_dual_b(enc, layer.gate.off, layer.up.off, plan.peid, plan.pgx, plan.pgm, ff, hidden, small_rows, hidden as u64);
                        }
                        match layer.down.fmt {
                            Fmt::Q4_K if q4k_small_mma && ff % 256 == 0 && max_cnt_small > 0 => {
                                runtime.encode_q4k_grouped_f32(
                                    enc, layer.down.off, plan.pgroups,
                                    plan.pgm, plan.pgo, hidden, ff, n_small, max_cnt_small,
                                );
                            }
                            Fmt::Q4_K => runtime.encode_q4k_indexed(enc, layer.down.off, plan.peid, plan.pgm, plan.pgo, hidden, ff, small_rows, ff as u64),
                            Fmt::Q6_K => runtime.encode_q6k_indexed(enc, layer.down.off, plan.peid, plan.pgm, plan.pgo, hidden, ff, small_rows, ff as u64, crate::keel::q6k_repack_enabled()),
                            _ => unreachable!("down fmt escaped moe_fused_ok"),
                        }
                    }
                } else if b_old {
                    assert!(
                        !crate::keel::q6k_repack_enabled(),
                        "UNDERKEEL_Q6K_REPACK is incompatible with UNDERKEEL_R9_B_OLD"
                    );
                    for &(e, r0, c) in groups {
                        if skip_exp { continue; }
                        let gate = expert_slice(layer.gate, e, ff as u64, hidden as u64);
                        let up = expert_slice(layer.up, e, ff as u64, hidden as u64);
                        let down = expert_slice(layer.down, e, hidden as u64, ff as u64);
                        let mut done = 0usize;
                        let mut r = r0;
                        while done < c {
                            let (consume, rows) = moe_batch_chunk(c - done);
                            let gx = plan.pgx + (r * hidden * 4) as u64;
                            let gg = plan.pgg + (r * ff * 4) as u64;
                            let gu = plan.pgu + (r * ff * 4) as u64;
                            let gm = plan.pgm + (r * ff * 4) as u64;
                            let go = plan.pgo + (r * hidden * 4) as u64;
                            assert!(runtime.encode_matvec_b(enc, gate, gx, gg, hidden, ff, 0.0, rows), "expert gate failed");
                            assert!(runtime.encode_matvec_b(enc, up, gx, gu, hidden, ff, 0.0, rows), "expert up failed");
                            assert!(runtime.encode_silu_b(enc, gg, gu, gm, ff, rows), "expert silu failed");
                            assert!(runtime.encode_matvec_b(enc, down, gm, go, ff, hidden, 0.0, rows), "expert down failed");
                            r += rows;
                            done += consume;
                        }
                    }
                } else {
                    let hyb = p39_hybrid && p37_expert_gemm && n_small > 0
                        && layer.gate.fmt == Fmt::Q4_K && layer.up.fmt == Fmt::Q4_K;
                    let p37_gu = if hyb {
                        let n_big = groups.len() - n_small;
                        n_big == 0 || runtime.encode_expert_grouped_gemm_pair(
                            enc, layer.gate, layer.up, plan.pgroups + (n_small * 12) as u64,
                            plan.pgx, plan.pgg, plan.pgu, ff, hidden, n_big, rows_used, max_cnt_big,
                        )
                    } else {
                        p37_expert_gemm
                            && runtime.encode_expert_grouped_gemm_pair(
                                enc, layer.gate, layer.up, plan.pgroups,
                                plan.pgx, plan.pgg, plan.pgu, ff, hidden, groups.len(), rows_used, max_cnt,
                            )
                    };
                    if p37_gu {
                        if hyb {
                            if rows_used > small_rows {
                                runtime.encode_moe_silu(
                                    enc,
                                    plan.pgg + (small_rows * ff * 4) as u64,
                                    plan.pgu + (small_rows * ff * 4) as u64,
                                    plan.pgm + (small_rows * ff * 4) as u64,
                                    ff,
                                    rows_used - small_rows,
                                );
                            }
                            if q4k_small_mma && hidden % 256 == 0 && max_cnt_small > 0 {
                                runtime.encode_q4k_grouped_dual_f32(
                                    enc, layer.gate.off, layer.up.off, plan.pgroups,
                                    plan.pgx, plan.pgm, ff, hidden, n_small, max_cnt_small,
                                );
                            } else {
                                runtime.encode_q4k_dual_b(enc, layer.gate.off, layer.up.off, plan.peid, plan.pgx, plan.pgm, ff, hidden, small_rows, hidden as u64);
                            }
                        } else {
                            runtime.encode_moe_silu(enc, plan.pgg, plan.pgu, plan.pgm, ff, rows_used);
                        }
                    } else if r10_grouped && layer.gate.fmt == Fmt::Q4_K && layer.up.fmt == Fmt::Q4_K {
                        if q4k_small_mma && hidden % 256 == 0 && max_cnt > 0 {
                            runtime.encode_q4k_grouped_dual_f32(
                                enc, layer.gate.off, layer.up.off, plan.pgroups,
                                plan.pgx, plan.pgm, ff, hidden, groups.len(), max_cnt,
                            );
                        } else {
                            runtime.encode_q4k_grouped(enc, layer.gate.off, plan.pgroups, plan.pgx, plan.pgg, ff, hidden, groups.len());
                            runtime.encode_q4k_grouped(enc, layer.up.off, plan.pgroups, plan.pgx, plan.pgu, ff, hidden, groups.len());
                            runtime.encode_moe_silu(enc, plan.pgg, plan.pgu, plan.pgm, ff, rows_used);
                        }
                    } else if b_nodual {
                        runtime.encode_q4k_indexed(enc, layer.gate.off, plan.peid, plan.pgx, plan.pgg, ff, hidden, rows_used, hidden as u64);
                        runtime.encode_q4k_indexed(enc, layer.up.off, plan.peid, plan.pgx, plan.pgu, ff, hidden, rows_used, hidden as u64);
                        runtime.encode_moe_silu(enc, plan.pgg, plan.pgu, plan.pgm, ff, rows_used);
                    } else {
                        runtime.encode_q4k_dual_b(enc, layer.gate.off, layer.up.off, plan.peid, plan.pgx, plan.pgm, ff, hidden, rows_used, hidden as u64);
                    }
                    let p37_down = if hyb {
                        let n_big = groups.len() - n_small;
                        p37_gu && (n_big == 0 || runtime.encode_expert_grouped_gemm(
                            enc, layer.down, plan.pgroups + (n_small * 12) as u64,
                            plan.pgm, plan.pgo, hidden, ff, 0.0, n_big, rows_used, max_cnt_big,
                        ))
                    } else {
                        p37_gu && runtime.encode_expert_grouped_gemm(
                            enc, layer.down, plan.pgroups,
                            plan.pgm, plan.pgo, hidden, ff, 0.0, groups.len(), rows_used, max_cnt,
                        )
                    };
                    if p37_gu && hyb {
                        match layer.down.fmt {
                            Fmt::Q4_K if q4k_small_mma && ff % 256 == 0 && max_cnt_small > 0 => {
                                runtime.encode_q4k_grouped_f32(
                                    enc, layer.down.off, plan.pgroups,
                                    plan.pgm, plan.pgo, hidden, ff, n_small, max_cnt_small,
                                );
                            }
                            Fmt::Q4_K => runtime.encode_q4k_indexed(enc, layer.down.off, plan.peid, plan.pgm, plan.pgo, hidden, ff, small_rows, ff as u64),
                            Fmt::Q6_K => runtime.encode_q6k_indexed(enc, layer.down.off, plan.peid, plan.pgm, plan.pgo, hidden, ff, small_rows, ff as u64, crate::keel::q6k_repack_enabled()),
                            _ => unreachable!("down fmt escaped moe_fused_ok"),
                        }
                        if !p37_down && rows_used > small_rows {
                            match layer.down.fmt {
                                Fmt::Q4_K => runtime.encode_q4k_indexed(enc, layer.down.off, plan.peid + (small_rows * 4) as u64, plan.pgm + (small_rows * ff * 4) as u64, plan.pgo + (small_rows * hidden * 4) as u64, hidden, ff, rows_used - small_rows, ff as u64),
                                Fmt::Q6_K => runtime.encode_q6k_indexed(enc, layer.down.off, plan.peid + (small_rows * 4) as u64, plan.pgm + (small_rows * ff * 4) as u64, plan.pgo + (small_rows * hidden * 4) as u64, hidden, ff, rows_used - small_rows, ff as u64, crate::keel::q6k_repack_enabled()),
                                _ => unreachable!("down fmt escaped moe_fused_ok"),
                            }
                        }
                    } else if !p37_down {
                        match layer.down.fmt {
                            Fmt::Q4_K if r10_grouped && q4k_small_mma && ff % 256 == 0 && max_cnt > 0 => {
                                runtime.encode_q4k_grouped_f32(
                                    enc, layer.down.off, plan.pgroups,
                                    plan.pgm, plan.pgo, hidden, ff, groups.len(), max_cnt,
                                );
                            }
                            Fmt::Q4_K => runtime.encode_q4k_indexed(enc, layer.down.off, plan.peid, plan.pgm, plan.pgo, hidden, ff, rows_used, ff as u64),
                            Fmt::Q6_K => runtime.encode_q6k_indexed(enc, layer.down.off, plan.peid, plan.pgm, plan.pgo, hidden, ff, rows_used, ff as u64, crate::keel::q6k_repack_enabled()),
                            _ => unreachable!("down fmt escaped moe_fused_ok"),
                        }
                    }
                }
                runtime.encode_bcombine(enc, plan.pgo, plan.pslotrow, plan.pbscales, plan.bo, hidden, k, t_n);
                assert!(
                    runtime.encode_resnorm_b(enc, plan.bo, plan.bx, plan.bh, layer.next_norm, hidden, eps, t_n),
                    "batch expert resnorm failed"
                );
            };

            let route_and_group = |rt: &Runtime, ids_f: &mut Vec<f32>, groups: &mut Vec<(usize, usize, usize)>|
                -> (usize, usize, usize, usize, usize, usize, usize)
            {
                rt.read_act(plan.pbids, ids_f);
                groups.clear();
                let eff_split = if p41_tile32 { p41_split_t } else { split_t };
                let rows_used = moe_group_rows(ids_f, t_n, k, n_expert, plan.pidx, plan.pslotrow, plan.peid, rt, groups, eff_split);
                let n_small = if eff_split > 0 {
                    groups.iter().take_while(|&&(_, _, c)| c < eff_split).count()
                } else {
                    0
                };
                let mut ntiles = 0usize;
                if p41_tile32 {
                    let mut tf: Vec<f32> = Vec::with_capacity((groups.len() - n_small) * 8);
                    for &(e, r0, c) in groups[n_small..].iter() {
                        let mut m0 = 0usize;
                        while m0 < c {
                            tf.push(f32::from_bits(e as u32));
                            tf.push(f32::from_bits(r0 as u32));
                            tf.push(f32::from_bits(c as u32));
                            tf.push(f32::from_bits(m0 as u32));
                            ntiles += 1;
                            m0 += 32;
                        }
                    }
                    if !tf.is_empty() {
                        rt.write_act(plan.ptiles, &tf);
                    }
                    if n_small > 0 {
                        let mut gf: Vec<f32> = Vec::with_capacity(n_small * 3);
                        for &(e, r0, c) in groups[..n_small].iter() {
                            gf.push(f32::from_bits(e as u32));
                            gf.push(f32::from_bits(r0 as u32));
                            gf.push(f32::from_bits(c as u32));
                        }
                        rt.write_act(plan.pgroups, &gf);
                    }
                } else if r10_grouped || p37_expert_gemm {
                    let mut gf: Vec<f32> = Vec::with_capacity(groups.len() * 3);
                    for &(e, r0, c) in groups.iter() {
                        gf.push(f32::from_bits(e as u32));
                        gf.push(f32::from_bits(r0 as u32));
                        gf.push(f32::from_bits(c as u32));
                    }
                    rt.write_act(plan.pgroups, &gf);
                }
                let max_cnt = groups.iter().map(|&(_, _, c)| c).max().unwrap_or(0);
                let small_rows = if n_small == 0 {
                    0
                } else if n_small < groups.len() {
                    groups[n_small].1
                } else {
                    rows_used
                };
                let max_cnt_small = groups[..n_small].iter().map(|&(_, _, c)| c).max().unwrap_or(0);
                let max_cnt_big = groups[n_small..].iter().map(|&(_, _, c)| c).max().unwrap_or(0);
                (rows_used, max_cnt, n_small, small_rows, max_cnt_small, max_cnt_big, ntiles)
            };

            let n_layers = plan.layers.len();
            let all_tile32_ok = p41_tile32
                && p41_split_t == 0
                && n_expert <= 256
                && !time_t
                && !p37_stats
                && !p40_stats
                && std::env::var("UNDERKEEL_P41_GPU_GROUP").map(|v| v != "0").unwrap_or(true)
                && plan.layers.iter().all(|l| {
                    l.gate.fmt == Fmt::Q4_K
                        && l.up.fmt == Fmt::Q4_K
                        && matches!(l.down.fmt, Fmt::Q4_K | Fmt::Q6_K)
                });
            if n_layers > 0 && all_tile32_ok {
                // Single-submit full-chunk MoE prefill: all N layers + optional lm_head/argmax
                // in ONE Metal command buffer using GPU adaptive BN=64/BN=32 grouping + indirect dispatch!
                let total_rows = t_n * k;
                let split64: usize = std::env::var("UNDERKEEL_P41_SPLIT64")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(32);
                let use_conc = std::env::var("UNDERKEEL_P41_CONCURRENT").map(|v| v != "0").unwrap_or(true);
                let enc_tail = |runtime: &Runtime, enc: &metal::ComputeCommandEncoderRef| {
                    runtime.moe_argmax_fresh.set(false);
                    let mut lm = plan.lm.clone();
                    if let Op::Matvec { x, .. } = &mut lm {
                        *x = plan.bh + ((t_n - 1) * hidden * 4) as u64;
                    }
                    runtime.encode_op(enc, &lm, kv, start_pos + t_n - 1);
                    if runtime.encode_argmax_logits(enc, graph.logits, graph.vocab) {
                        runtime.moe_argmax_fresh.set(true);
                    }
                };
                if use_conc {
                    let k_pad = (total_rows + 63 + 63) & !63;
                    let x_ht_mid_off = (hidden * k_pad * 2) as u64;
                    let tail_opt = if want_pred { Some(enc_tail) } else { None };
                    rt.submit_encoder_concurrent_layers(
                        n_layers,
                        |runtime, enc, li| {
                            // Encoder A (direct grids only): Q/K/V overlap + Attn + O + Router
                            // + moe_group_tiles_gpu + gather->x_ht_in. End of Encoder A guarantees
                            // indirect args in plan.pgroups are visible to Command Processor!
                            enc_submit_a(runtime, enc, li);
                            runtime.encode_moe_group_tiles_gpu(
                                enc, plan.pbids, plan.pidx, plan.pslotrow, plan.ptiles, plan.pgroups,
                                t_n, k, n_expert, ff.div_ceil(64), ff.div_ceil(32), hidden.div_ceil(64), split64,
                            );
                            runtime.maybe_barrier(enc);
                            let res = runtime.encode_moe_gather_to_xht_f16(
                                enc, plan.bh, plan.pidx, ff, hidden, total_rows,
                            );
                            debug_assert!(res == Some((k_pad, x_ht_mid_off)));
                        },
                        |runtime, enc, li| {
                            // Encoder B (indirect grids): tile32_dual || tile64_dual concurrent,
                            // then tile32_down || tile64_down concurrent, then bcombine+resnorm.
                            let layer = &plan.layers[li];
                            let ok_dual = runtime.encode_moe_q4k_tile32_dual_f16mma_ht(
                                enc, layer.gate.off, layer.up.off, plan.ptiles, plan.pgroups,
                                x_ht_mid_off, ff, hidden, k_pad, total_rows,
                            );
                            debug_assert!(ok_dual, "tile32/64 indirect dual declined");
                            runtime.maybe_barrier(enc);
                            let ok_down = runtime.encode_moe_tile32_f16mma_ex(
                                enc, layer.down, plan.ptiles, Some(plan.pgroups + 16), x_ht_mid_off,
                                plan.pgo, hidden, ff, k_pad, total_rows, 0,
                            );
                            debug_assert!(ok_down, "tile32/64 indirect down declined");
                            runtime.maybe_barrier(enc);
                            runtime.encode_moe_bcombine_resnorm_b(
                                enc, plan.pgo, plan.pslotrow, plan.pbscales,
                                plan.bx, plan.bh, layer.next_norm, hidden, k, eps, t_n,
                            );
                        },
                        tail_opt,
                    );
                } else {
                    rt.submit_encoder(|runtime, enc| {
                        for li in 0..n_layers {
                            enc_submit_a(runtime, enc, li);
                            runtime.encode_moe_group_tiles_gpu(
                                enc, plan.pbids, plan.pidx, plan.pslotrow, plan.ptiles, plan.pgroups,
                                t_n, k, n_expert, ff.div_ceil(64), ff.div_ceil(32), hidden.div_ceil(64), split64,
                            );
                            let layer = &plan.layers[li];
                            let (k_pad, x_ht_mid_off) = runtime.encode_moe_q4k_tile32_dual_f16mma_ex(
                                enc, layer.gate.off, layer.up.off, plan.ptiles, Some(plan.pgroups),
                                Some(plan.pidx), plan.bh, ff, hidden, total_rows, 0,
                            ).expect("tile32/64 indirect dual declined");
                            let ok_down = runtime.encode_moe_tile32_f16mma_ex(
                                enc, layer.down, plan.ptiles, Some(plan.pgroups + 16), x_ht_mid_off,
                                plan.pgo, hidden, ff, k_pad, total_rows, 0,
                            );
                            debug_assert!(ok_down, "tile32/64 indirect down declined");
                            runtime.encode_moe_bcombine_resnorm_b(
                                enc, plan.pgo, plan.pslotrow, plan.pbscales,
                                plan.bx, plan.bh, layer.next_norm, hidden, k, eps, t_n,
                            );
                        }
                        if want_pred {
                            enc_tail(runtime, enc);
                        }
                    });
                }
                if want_pred {
                    if rt.moe_argmax_fresh.get() {
                        rt.moe_argmax_fresh.set(false);
                        pred = Some(rt.argmax_result());
                    } else {
                        lm_logits = rt.act_slice(graph.logits, graph.vocab).to_vec();
                    }
                }
            } else if n_layers > 0 {
                let merge_ba = !time_t && std::env::var("UNDERKEEL_R9_UNMERGE").is_err();
                let t0 = std::time::Instant::now();
                rt.submit_encoder(|runtime, enc| enc_submit_a(runtime, enc, 0));
                if time_t { t_a += t0.elapsed().as_secs_f64(); }

                let t0 = std::time::Instant::now();
                let mut cur_grp = route_and_group(rt, &mut ids_f, &mut groups);
                if p37_stats { p37_counts.extend(groups.iter().map(|&(_, _, c)| c)); }
                if time_t { t_g += t0.elapsed().as_secs_f64(); }

                for li in 1..n_layers {
                    let (rows_used, max_cnt, n_small, small_rows, max_cnt_small, max_cnt_big, ntiles) = cur_grp;
                    if p40_stats && p37_expert_gemm {
                        let big = &groups[n_small..];
                        p40_grp += big.len();
                        let (mut per, mut per32) = (0usize, 0usize);
                        for &(_, _, c) in big {
                            p40_real += c;
                            per += 64 * c.div_ceil(64);
                            per32 += 32 * c.div_ceil(32);
                        }
                        p40_tileper += per;
                        p40_tileper32 += per32;
                        p40_tilemax += big.len() * 64 * max_cnt_big.div_ceil(64);
                    }
                    if merge_ba {
                        // Merged Submit B(li-1) + Submit A(li) in ONE command buffer:
                        // cuts blocking GPU drains in half (97 -> 49 per chunk).
                        rt.submit_encoder(|runtime, enc| {
                            enc_submit_b(runtime, enc, li - 1, &groups, rows_used, max_cnt, n_small, small_rows, max_cnt_small, max_cnt_big, ntiles);
                            enc_submit_a(runtime, enc, li);
                        });
                    } else {
                        let t0 = std::time::Instant::now();
                        rt.submit_encoder(|runtime, enc| {
                            enc_submit_b(runtime, enc, li - 1, &groups, rows_used, max_cnt, n_small, small_rows, max_cnt_small, max_cnt_big, ntiles);
                        });
                        if time_t { t_b += t0.elapsed().as_secs_f64(); }
                        let t0 = std::time::Instant::now();
                        rt.submit_encoder(|runtime, enc| enc_submit_a(runtime, enc, li));
                        if time_t { t_a += t0.elapsed().as_secs_f64(); }
                    }
                    let t0 = std::time::Instant::now();
                    cur_grp = route_and_group(rt, &mut ids_f, &mut groups);
                    if p37_stats { p37_counts.extend(groups.iter().map(|&(_, _, c)| c)); }
                    if time_t { t_g += t0.elapsed().as_secs_f64(); }
                }

                let (rows_used, max_cnt, n_small, small_rows, max_cnt_small, max_cnt_big, ntiles) = cur_grp;
                if p40_stats && p37_expert_gemm {
                    let big = &groups[n_small..];
                    p40_grp += big.len();
                    let (mut per, mut per32) = (0usize, 0usize);
                    for &(_, _, c) in big {
                        p40_real += c;
                        per += 64 * c.div_ceil(64);
                        per32 += 32 * c.div_ceil(32);
                    }
                    p40_tileper += per;
                    p40_tileper32 += per32;
                    p40_tilemax += big.len() * 64 * max_cnt_big.div_ceil(64);
                }
                let t0 = std::time::Instant::now();
                rt.submit_encoder(|runtime, enc| {
                    enc_submit_b(runtime, enc, n_layers - 1, &groups, rows_used, max_cnt, n_small, small_rows, max_cnt_small, max_cnt_big, ntiles);
                    if want_pred {
                        runtime.moe_argmax_fresh.set(false);
                        let mut lm = plan.lm.clone();
                        if let Op::Matvec { x, .. } = &mut lm {
                            *x = plan.bh + ((t_n - 1) * hidden * 4) as u64;
                        }
                        runtime.encode_op(enc, &lm, kv, start_pos + t_n - 1);
                        if runtime.encode_argmax_logits(enc, graph.logits, graph.vocab) {
                            runtime.moe_argmax_fresh.set(true);
                        }
                    }
                });
                if time_t { t_b += t0.elapsed().as_secs_f64(); }
                if want_pred {
                    if rt.moe_argmax_fresh.get() {
                        rt.moe_argmax_fresh.set(false);
                        pred = Some(rt.argmax_result());
                    } else {
                        lm_logits = rt.act_slice(graph.logits, graph.vocab).to_vec();
                    }
                }
            }
            if dbg_t {
                eprintln!("[r9] chunk t={t_n} submitA={:.1}ms group={:.1}ms submitB={:.1}ms", t_a * 1e3, t_g * 1e3, t_b * 1e3);
            }
            if p40_stats {
                eprintln!(
                    "[p40] chunk start={} submitB={:.1} grp={} real={} tilemax={} tileper={} tileper32={} tail={} maxw={}",
                    start_pos, t_b * 1e3, p40_grp, p40_real, p40_tilemax, p40_tileper, p40_tileper32,
                    p40_tileper - p40_real, p40_tilemax - p40_tileper
                );
            }
            if p37_stats && !p37_counts.is_empty() {
                let mut sorted = p37_counts.clone();
                sorted.sort_unstable();
                let assignments: usize = sorted.iter().sum();
                let q = |p: usize| sorted[((sorted.len() - 1) * p) / 100];
                let share = |lo: usize, hi: usize| {
                    let a: usize = sorted.iter().filter(|&&c| c >= lo && c <= hi).sum();
                    let n = sorted.iter().filter(|&&c| c >= lo && c <= hi).count();
                    (n, a)
                };
                let b1 = share(1, 1);
                let b2 = share(2, 3);
                let b4 = share(4, 7);
                let b8 = share(8, 15);
                let b16 = share(16, 31);
                let b32 = share(32, usize::MAX);
                eprintln!(
                    "[p37-route] chunk t={} groups={} assignments={} active_per_layer={:.1} mean={:.2} p50={} p90={} p99={} max={} buckets(groups/assign) 1:{}/{} 2-3:{}/{} 4-7:{}/{} 8-15:{}/{} 16-31:{}/{} 32+:{}/{}",
                    t_n, sorted.len(), assignments, sorted.len() as f64 / plan.layers.len() as f64,
                    assignments as f64 / sorted.len() as f64, q(50), q(90), q(99), sorted[sorted.len() - 1],
                    b1.0, b1.1, b2.0, b2.1, b4.0, b4.1, b8.0, b8.1, b16.0, b16.1, b32.0, b32.1,
                );
            }
        }
        if let Some(p) = pred {
            return Some(p);
        }
        if want_pred && !lm_logits.is_empty() {
            let mut best_i = 0u32;
            let mut best = f32::NEG_INFINITY;
            for (i, &v) in lm_logits.iter().enumerate() {
                if v > best {
                    best = v;
                    best_i = i as u32;
                }
            }
            return Some(best_i);
        }
        None
    }

    pub fn prefill(&mut self, tokens: &[u32], batch_prefill: bool) -> Option<u32> {
        self.prefill_ex(tokens, batch_prefill, true)
    }

    /// Prefill `tokens` into KV cache starting at `self.pos`. When `want_pred` is false
    /// (e.g., `sync_prefix` / `generate_n1`), skips `lm_head` + argmax on EVERY chunk
    /// (including the last); when `want_pred` is true, still skips them on intermediate chunks.
    pub fn prefill_ex(&mut self, tokens: &[u32], batch_prefill: bool, want_pred: bool) -> Option<u32> {
        let max_b = if self.rt.prefill_fp16_mma { MAX_BATCH } else { 32 };
        let pbatch: usize = std::env::var("LLM_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(max_b)
            .clamp(2, max_b);
        let mut last = None;
        // ROUND9 (copy-only): grouped/batched MoE prefill fast path.
        if self.moe.is_some() && batch_prefill && tokens.len() >= 4 && self.moe_batch_prefill_ok() {
            let mut last = None;
            let mut i = 0usize;
            let chunk_t = std::env::var("UNDERKEEL_R9_T")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v >= 1 && v <= MOE_PREFILL_T)
                .unwrap_or(MOE_PREFILL_T);
            while i < tokens.len() {
                let t = (tokens.len() - i).min(chunk_t);
                self.ensure_capacity(t);
                last = self.prefill_moe_chunk(&tokens[i..i + t], want_pred && i + t == tokens.len());
                self.pos += t;
                i += t;
            }
            self.moe_skip_lm = false;
            return last;
        }
        // C2 (CUDA): batched MoE prefill — chunk driver + sinks-
        // aware batched attention + tiled grouped MXFP4 GEMM.
        // Env-gated (UNDERKEEL_CUDA_MOE_PREFILL); admission is
        // structural (gpt-oss-class plans only).
        if self.moe.is_some() && batch_prefill && tokens.len() >= 4 && self.moe_prefill_cuda_ok() {
            let mut last = None;
            let mut i = 0usize;
            while i < tokens.len() {
                let t = (tokens.len() - i).min(MOE_PREFILL_T);
                self.ensure_capacity(t);
                last = self.prefill_moe_chunk(&tokens[i..i + t], want_pred && i + t == tokens.len());
                self.pos += t;
                i += t;
            }
            self.moe_skip_lm = false;
            return last;
        }
        let mut i = 0usize;
        while i < tokens.len() {
            let rem = tokens.len() - i;
            if self.moe.is_none() && batch_prefill && rem >= 2 {
                let mut k = rem.min(pbatch);
                let max_free = self.kv.cap.saturating_sub(self.n_keep).max(2);
                k = k.min(max_free);
                self.ensure_capacity(k);
                let need_pred = want_pred && i + k == tokens.len();
                if need_pred {
                    let preds = self
                        .rt
                        .encode_batch_greedy(&self.graph, &self.kv, self.pos, &tokens[i..i + k], false)
                        .expect("batched prefill failed");
                    last = preds.last().copied();
                } else {
                    assert!(
                        self.rt
                            .encode_batch_prefill_nopred(&self.graph, &self.kv, self.pos, &tokens[i..i + k]),
                        "batched prefill (no-pred) failed"
                    );
                }
                self.pos += k;
                i += k;
            } else {
                self.ensure_capacity(1);
                let need_pred = want_pred && i + 1 == tokens.len();
                let pred = if self.moe.is_some() {
                    self.moe_skip_lm = !need_pred;
                    self.forward_moe(tokens[i]);
                    if need_pred {
                        self.moe_token()
                    } else {
                        0
                    }
                } else {
                    self.rt
                        .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, tokens[i])
                        .expect("single-token prefill failed")
                };
                last = Some(pred);
                self.pos += 1;
                i += 1;
            }
        }
        self.moe_skip_lm = false;
        last
    }

    /// Pure `n=1` FP32-exact greedy decode (zero-bubble async GPU chunks).
    /// Prefills `prompt[..P-1]` then runs `gen` decode steps starting at `prompt[P-1]`
    /// so `gen / decode_s` matches `llama-bench -n gen` 1:1.
    pub fn generate_n1(&mut self, prompt: &[u32], gen: usize, batch_prefill: bool) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let t0 = std::time::Instant::now();
        self.sync_prefix(&prompt[..prompt.len() - 1], batch_prefill);
        let prefill_s = t0.elapsed().as_secs_f64();

        if self.moe.is_some() {
            self.reset_timing_stats();
            let t1 = std::time::Instant::now();
            let mut cur = *prompt.last().unwrap();
            let mut out = Vec::with_capacity(gen);
            for _ in 0..gen {
                self.ensure_capacity(1);
                self.forward_moe(cur);
                let pred = self.moe_token();
                self.cached_tokens.push(cur);
                self.pos += 1;
                out.push(pred);
                cur = pred;
            }
            let decode_s = t1.elapsed().as_secs_f64();
            if std::env::var("UNDERKEEL_BARE_PROBE").is_ok() {
                probe_dump("decode");
            }
            if std::env::var("UNDERKEEL_DEBUG").is_ok() {
                let (enc, wall, n) = self.timing_stats();
                eprintln!(
                    "[moe] segments {n} encode {:.1} ms gpu {:.1} ms decode {:.1} ms",
                    enc * 1e3,
                    wall * 1e3,
                    decode_s * 1e3
                );
            }
            return GenStats {
                tokens: out,
                prefill_s,
                decode_s,
                rounds: 0,
                drafted: 0,
                accepted: 0,
                n1_steps: gen,
                tree_rescues: 0,
            };
        }

        let t1 = std::time::Instant::now();
        let cur = *prompt.last().unwrap();
        let mut out = Vec::with_capacity(gen);
        let mut step_cur = cur;
        let mut done = 0usize;
        while done < gen {
            let chunk = (gen - done).min(512);
            let got = self
                .rt
                .encode_tokens_greedy_async(&self.graph, &self.kv, self.pos, step_cur, chunk)
                .expect("async greedy decode failed");
            let last_pred = self.rt.last_async_pred(chunk);
            self.pos += chunk;
            // Record exact tokens whose KV slots were written in this chunk: `got[0..chunk]`.
            self.cached_tokens.extend_from_slice(&got);
            if chunk > 1 {
                out.extend_from_slice(&got[1..]);
            }
            out.push(last_pred);
            step_cur = last_pred;
            done += chunk;
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats { tokens: out, prefill_s, decode_s, rounds: 0, drafted: 0, accepted: 0, n1_steps: gen, tree_rescues: 0 }
    }

    /// Lossless zero-RAM N-gram speculative decode (FP32 exact).
    pub fn generate_spec_ngram(
        &mut self,
        prompt: &[u32],
        gen: usize,
        k: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        if self.moe.is_some() {
            self.reset();
            return self.generate_n1(prompt, gen, false);
        }
        let k = k.clamp(2, MAX_SPEC_BATCH);
        self.prewarm_batch(&[2, k]);
        self.reset();

        let t0 = std::time::Instant::now();
        if prompt.len() > 1 {
            self.prefill(&prompt[..prompt.len() - 1], batch_prefill);
        }
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut history: Vec<u32> = prompt.to_vec();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut cur = *prompt.last().unwrap();
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;

        while out.len() < gen {
            let rem = gen - out.len();
            let want = (k - 1).min(rem.saturating_sub(1));
            let mut draft = Vec::with_capacity(want);
            if want > 0 {
                let hlen = history.len();
                'search: for ng in (2..=4usize).rev() {
                    if hlen <= ng {
                        continue;
                    }
                    let needle = &history[hlen - ng..];
                    for start in (0..hlen - ng).rev() {
                        if &history[start..start + ng] == needle {
                            let match_end = start + ng;
                            let avail = hlen - match_end;
                            if avail > 0 {
                                for j in 0..want {
                                    draft.push(history[match_end + (j % avail)]);
                                }
                                break 'search;
                            }
                        }
                    }
                }
            }
            if draft.is_empty() {
                let pred = self
                    .rt
                    .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, cur)
                    .expect("n1 fallback failed");
                self.pos += 1;
                n1_steps += 1;
                out.push(pred);
                history.push(pred);
                cur = pred;
            } else {
                let mut inp = Vec::with_capacity(1 + draft.len());
                inp.push(cur);
                inp.extend_from_slice(&draft);
                let base_pos = self.pos;
                let preds = self
                    .rt
                    .encode_batch_greedy(&self.graph, &self.kv, base_pos, &inp, true)
                    .expect("batch verify failed");
                rounds += 1;
                drafted_total += draft.len();

                let mut acc = 0usize;
                for j in 0..draft.len() {
                    if preds[j] == draft[j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                accepted_total += acc;
                // Emit preds[0..=acc] (exact greedy outputs for positions base_pos..=base_pos+acc)
                let emit = (acc + 1).min(gen - out.len());
                for j in 0..emit {
                    out.push(preds[j]);
                    history.push(preds[j]);
                }
                cur = preds[acc];
                self.pos = base_pos + 1 + acc;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    /// Lossless Draft-Model Speculative Decoding (`target` verified in batched `verify(d+1)`,
    /// `draft` proposes `d` tokens in ONE GPU command buffer with zero-repair KV sync).
    /// Output is **100% FP32 token-identical** to `target.generate_n1`!
    pub fn generate_spec_draft(
        target: &mut GgufLlm,
        draft: &mut GgufLlm,
        prompt: &[u32],
        gen: usize,
        draft_n: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let d_max = draft_n.clamp(1, MAX_SPEC_BATCH - 1);
        target.prewarm_batch(&[2, d_max + 1]);
        if batch_prefill && prompt.len() > 2 {
            let pchunk = (prompt.len() - 1).min(MAX_BATCH);
            target.prewarm_batch(&[pchunk]);
            draft.prewarm_batch(&[pchunk]);
        }
        target.reset();
        draft.reset();

        let t0 = std::time::Instant::now();
        if prompt.len() > 1 {
            let prefix = &prompt[..prompt.len() - 1];
            target.prefill(prefix, batch_prefill);
            draft.prefill(prefix, batch_prefill);
        }
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut cur = *prompt.last().unwrap();
        let mut catchup_tok: Option<u32> = None;
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;

        while out.len() < gen {
            let rem = gen - out.len();
            if rem == 1 {
                let pred = target
                    .rt
                    .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                    .expect("final target step failed");
                target.pos += 1;
                n1_steps += 1;
                out.push(pred);
                break;
            }
            let d = d_max.min(rem - 1);
            let base_pos = target.pos;
            // 1. Draft proposes `d` tokens in ONE GPU command buffer (+ optional 1-tok KV catch-up).
            let verify_in = draft
                .rt
                .encode_draft_k(&draft.graph, &draft.kv, base_pos, catchup_tok, cur, d)
                .expect("draft encode_draft_k failed");
            // 2. Target verifies all `k = d + 1` tokens in ONE batched forward!
            let preds = target
                .rt
                .encode_batch_greedy(&target.graph, &target.kv, base_pos, &verify_in, true)
                .expect("target verify failed");

            rounds += 1;
            drafted_total += d;
            let mut acc = 0usize;
            for j in 0..d {
                if preds[j] == verify_in[j + 1] {
                    acc += 1;
                } else {
                    break;
                }
            }
            accepted_total += acc;
            let emit = (acc + 1).min(gen - out.len());
            for j in 0..emit {
                out.push(preds[j]);
            }
            cur = preds[acc];
            target.pos = base_pos + 1 + acc;
            // Draft KV sync:
            // - Draft wrote KV at base_pos .. base_pos + d - 1 for verify_in[0..d].
            // - If acc < d: draft ALREADY has exact KV for 0..=acc (up to base_pos + acc)!
            // - If acc == d: draft needs 1 catch-up KV write for verify_in[d] at base_pos + d.
            if acc == d {
                catchup_tok = Some(verify_in[d]);
                draft.pos = base_pos + d;
            } else {
                catchup_tok = None;
                draft.pos = base_pos + 1 + acc;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    /// Lossless Adaptive Hybrid Speculative Decoding (100% FP32 token-exact!):
    /// 1. Checks zero-cost N-gram lookup in `history` first (`0.0 ms` draft overhead!).
    /// 2. Falls back to optional `draft` model ONLY when online EMA acceptance exceeds
    ///    break-even; cools down to pure `n=1` on high-entropy spans so throughput never
    ///    regresses below `n=1`.
    pub fn generate_spec_hybrid(
        target: &mut GgufLlm,
        mut draft: Option<&mut GgufLlm>,
        prompt: &[u32],
        gen: usize,
        draft_n: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        let d_max = draft_n.clamp(1, MAX_SPEC_BATCH - 1);
        let mut warm = vec![2, d_max + 1];
        if d_max >= 2 { warm.push(3); }
        if d_max >= 3 { warm.push(4); }
        target.prewarm_batch(&warm);

        let t0 = std::time::Instant::now();
        let prefix = &prompt[..prompt.len() - 1];
        target.sync_prefix(prefix, batch_prefill);
        if let Some(ref mut dm) = draft {
            dm.sync_prefix(prefix, batch_prefill);
        }
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut history: Vec<u32> = prompt.to_vec();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut cur = *prompt.last().unwrap();
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;

        let mut d_cur = d_max;
        let mut ema_acc: f64 = 0.70;
        let mut streak_zero: usize = 0;
        let mut cooldown: usize = 0;

        while out.len() < gen {
            let rem = gen - out.len();
            if rem == 1 {
                let pred = target
                    .rt
                    .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                    .expect("final target step failed");
                target.pos += 1;
                target.cached_tokens.push(cur);
                n1_steps += 1;
                out.push(pred);
                break;
            }
            let base_pos = target.pos;
            // Stage 1: Zero-cost N-gram check first (require >=3-gram when draft model is active,
            // >=2-gram in zero-RAM mode to eliminate low-confidence 1-gram misses!).
            let min_ng = if draft.is_some() { 3usize } else { 2usize };
            let ng_want = (rem - 1).min(d_max.max(2).min(3));
            let ng_draft = lookup_ngram(&history, ng_want, min_ng);
            if !ng_draft.is_empty() {
                let mut inp = Vec::with_capacity(1 + ng_draft.len());
                inp.push(cur);
                inp.extend_from_slice(&ng_draft);
                let preds = target
                    .rt
                    .encode_batch_greedy(&target.graph, &target.kv, base_pos, &inp, true)
                    .expect("hybrid ngram verify failed");
                rounds += 1;
                drafted_total += ng_draft.len();
                let mut acc = 0usize;
                for j in 0..ng_draft.len() {
                    if preds[j] == ng_draft[j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                accepted_total += acc;
                let emit = (acc + 1).min(rem);
                for j in 0..emit {
                    out.push(preds[j]);
                    history.push(preds[j]);
                }
                for j in 0..=acc {
                    target.cached_tokens.push(inp[j]);
                }
                cur = preds[acc];
                target.pos = base_pos + 1 + acc;
                continue;
            }

            // Stage 2: Online acceptance-gated draft model fallback (if present & not in cooldown)
            if let Some(ref mut dm) = draft {
                if cooldown == 0 {
                    let d = d_cur.min(rem - 1);
                    // Sync draft KV lazily only when actually invoking draft!
                    let catchup = if dm.pos < base_pos {
                        if base_pos - dm.pos == 1 {
                            Some(history[base_pos - 1])
                        } else {
                            dm.prefill(&history[dm.pos..base_pos], true);
                            None
                        }
                    } else {
                        None
                    };
                    let verify_in = dm
                        .rt
                        .encode_draft_k(&dm.graph, &dm.kv, base_pos, catchup, cur, d)
                        .expect("hybrid draft encode_draft_k failed");
                    let preds = target
                        .rt
                        .encode_batch_greedy(&target.graph, &target.kv, base_pos, &verify_in, true)
                        .expect("hybrid draft verify failed");
                    rounds += 1;
                    drafted_total += d;
                    let mut acc = 0usize;
                    for j in 0..d {
                        if preds[j] == verify_in[j + 1] {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    accepted_total += acc;
                    let emit = (acc + 1).min(rem);
                    for j in 0..emit {
                        out.push(preds[j]);
                        history.push(preds[j]);
                    }
                    for j in 0..=acc {
                        target.cached_tokens.push(verify_in[j]);
                    }
                    cur = preds[acc];
                    target.pos = base_pos + 1 + acc;
                    dm.pos = if acc == d { base_pos + d } else { base_pos + 1 + acc };

                    let rate = acc as f64 / d as f64;
                    ema_acc = 0.70 * ema_acc + 0.30 * rate;
                    if acc == 0 {
                        streak_zero += 1;
                        if streak_zero >= 2 || ema_acc < 0.35 {
                            cooldown = 4;
                            streak_zero = 0;
                            d_cur = 1;
                        }
                    } else {
                        streak_zero = 0;
                        if acc == d && d_cur < d_max {
                            d_cur += 1;
                        }
                    }
                    continue;
                } else {
                    cooldown -= 1;
                }
            }

            // Stage 3: Fast pure n=1 fallback step
            let pred = target
                .rt
                .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                .expect("hybrid n1 step failed");
            target.pos += 1;
            target.cached_tokens.push(cur);
            n1_steps += 1;
            out.push(pred);
            history.push(pred);
            cur = pred;
        }

        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    /// Lossless Zero-Extra-Draft 8-Node Top-2 Tree-Attention Speculative Decoding!
    /// Drafts 4 linear tokens `[a1, a2, a3, a4]` in ONE command buffer and harvests
    /// `draft`'s 2nd-best guesses `[b0, b1, b2]` for FREE from `argmax_p2_slot`, verifying
    /// ALL 8 tree nodes in ONE flat-cost `simdgroup_float8x8` (`k=8`) target forward!
    /// Output is **100% FP32 token-identical** to `target.generate_n1`!
    pub fn generate_spec_tree(
        target: &mut GgufLlm,
        draft: &mut GgufLlm,
        prompt: &[u32],
        gen: usize,
        batch_prefill: bool,
    ) -> GenStats {
        assert!(!prompt.is_empty() && gen > 0);
        target.prewarm_batch(&[2, 8]);

        let t0 = std::time::Instant::now();
        let prefix = &prompt[..prompt.len() - 1];
        target.sync_prefix(prefix, batch_prefill);
        draft.sync_prefix(prefix, batch_prefill);
        let prefill_s = t0.elapsed().as_secs_f64();

        // 8-node tree topology:
        //   0 (cur, d=0): {0}
        //   1 (a1,  d=1): {0,1}
        //   2 (a2,  d=2): {0,1,2}
        //   3 (a3,  d=3): {0,1,2,3}
        //   4 (a4,  d=4): {0,1,2,3,4}
        //   5 (b0,  d=1): {0,5}         <- rescues miss at depth 0
        //   6 (b1,  d=2): {0,1,6}       <- rescues miss at depth 1
        //   7 (b2,  d=3): {0,1,2,7}     <- rescues miss at depth 2
        const POS_OFFS: u32 =
            0 | (1 << 4) | (2 << 8) | (3 << 12) | (4 << 16) | (1 << 20) | (2 << 24) | (3 << 28);
        const TREE_MASK: u64 = 0x01u64
            | (0x03u64 << 8)
            | (0x07u64 << 16)
            | (0x0Fu64 << 24)
            | (0x1Fu64 << 32)
            | (0x21u64 << 40)
            | (0x43u64 << 48)
            | (0x87u64 << 56);

        let kv_dim = target.cfg.kvh * target.cfg.hd;
        let t1 = std::time::Instant::now();
        let mut out: Vec<u32> = Vec::with_capacity(gen);
        let mut history: Vec<u32> = prompt.to_vec();
        let mut cur = *prompt.last().unwrap();
        let mut catchup_tok: Option<u32> = None;
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;
        let mut tree_rescues = 0usize;

        while out.len() < gen {
            let rem = gen - out.len();
            if rem <= 4 {
                let pred = target
                    .rt
                    .encode_token_gpu_embed_argmax(&target.graph, &target.kv, target.pos, cur)
                    .expect("tree tail n1 failed");
                target.pos += 1;
                target.cached_tokens.push(cur);
                n1_steps += 1;
                out.push(pred);
                history.push(pred);
                cur = pred;
                continue;
            }
            let base_pos = target.pos;
            let chain = draft
                .rt
                .encode_draft_k(&draft.graph, &draft.kv, base_pos, catchup_tok, cur, 4)
                .expect("tree draft encode_draft_k failed");
            let mut top2 = draft.rt.last_draft_top2(4);
            // If zero-cost N-gram suggests a different token at cur than a1, place it in slot b0 if top2[0]==a1
            if top2[0] == chain[1] {
                let ng = lookup_ngram(&history, 1, 2);
                if !ng.is_empty() && ng[0] != chain[1] {
                    top2[0] = ng[0];
                }
            }
            let nodes = [
                cur, chain[1], chain[2], chain[3], chain[4],
                top2[0], top2[1], top2[2],
            ];
            let preds = target
                .rt
                .encode_batch_greedy_ex(&target.graph, &target.kv, base_pos, &nodes, true, POS_OFFS, TREE_MASK)
                .expect("tree verify failed");

            rounds += 1;
            drafted_total += 4;

            // Walk exact greedy path through the 8-node tree!
            let mut rescued = false;
            let mut acc_primary = 0usize;
            for j in 0..4usize {
                let p = preds[j];
                if p == nodes[j + 1] {
                    acc_primary += 1;
                } else if j < 3 && p == nodes[5 + j] {
                    // TREE RESCUE HIT! Target selected draft's #2 candidate `nodes[5+j]`!
                    // Nodes 0..=j are already contiguous at `base_pos..=base_pos+j`.
                    // Move rescued node `5+j` KV slot into `base_pos + j + 1` in 1 blit!
                    target.rt.copy_kv_slots(&target.kv, kv_dim, &[(base_pos + 5 + j, base_pos + j + 1)]);
                    let bonus = preds[5 + j];
                    // Emit: matched primary tokens `nodes[1..=j]`, rescued `p`, and bonus `preds[5+j]`!
                    for m in 0..j {
                        if out.len() < gen { out.push(preds[m]); history.push(preds[m]); }
                    }
                    if out.len() < gen { out.push(p); history.push(p); }
                    if out.len() < gen { out.push(bonus); history.push(bonus); }
                    for m in 0..=j {
                        target.cached_tokens.push(nodes[m]);
                    }
                    target.cached_tokens.push(p);
                    accepted_total += j + 1;
                    tree_rescues += 1;
                    cur = bonus;
                    target.pos = base_pos + j + 2;
                    // Draft already wrote KV for 0..=j; pass `p` as 1-token catch-up at `base_pos + j + 1`!
                    draft.pos = base_pos + j + 1;
                    catchup_tok = Some(p);
                    rescued = true;
                    break;
                } else {
                    break;
                }
            }
            if !rescued {
                accepted_total += acc_primary;
                let emit = (acc_primary + 1).min(rem);
                for m in 0..emit {
                    out.push(preds[m]);
                    history.push(preds[m]);
                }
                for m in 0..=acc_primary {
                    target.cached_tokens.push(nodes[m]);
                }
                cur = preds[acc_primary];
                target.pos = base_pos + 1 + acc_primary;
                if acc_primary == 4 {
                    catchup_tok = Some(nodes[4]);
                    draft.pos = base_pos + 4;
                } else {
                    catchup_tok = None;
                    draft.pos = base_pos + 1 + acc_primary;
                }
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues,
        }
    }

    /// Streaming token generation with sampling (or fast greedy GPU argmax / N-gram spec),
    /// stop-token detection, automatic KV prefix cache reuse, and per-token callback.
    pub fn generate_stream<F>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling: &crate::sampler::SamplingParams,
        stop_ids: &[u32],
        ngram_k: Option<usize>,
        on_token: F,
    ) -> GenStats
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_stream_ex(prompt, max_tokens, sampling, stop_ids, ngram_k, None, on_token)
    }

    /// Extended streaming generation supporting optional RFC-8259 JSON-object constrained decoding
    /// (`json_vocab = Some(tokenizer.decoded_vocab_bytes())`).
    pub fn generate_stream_ex<F>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling: &crate::sampler::SamplingParams,
        stop_ids: &[u32],
        ngram_k: Option<usize>,
        json_vocab: Option<&[Vec<u8>]>,
        mut on_token: F,
    ) -> GenStats
    where
        F: FnMut(u32) -> bool,
    {
        assert!(!prompt.is_empty());
        if max_tokens == 0 {
            return GenStats {
                tokens: Vec::new(),
                prefill_s: 0.0,
                decode_s: 0.0,
                rounds: 0,
                drafted: 0,
                accepted: 0,
                n1_steps: 0,
                tree_rescues: 0,
            };
        }
        let t0 = std::time::Instant::now();
        self.sync_prefix(&prompt[..prompt.len() - 1], true);
        let prefill_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let mut out = Vec::with_capacity(max_tokens.min(1024));
        let mut history: Vec<u32> = prompt.to_vec();
        let mut cur = *prompt.last().unwrap();
        let mut rounds = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut n1_steps = 0usize;
        let greedy = sampling.is_greedy();
        let mut sampler = crate::sampler::Sampler::new(sampling.clone());
        let mut json_fsm = json_vocab.map(|_| crate::sampler::JsonConstraint::new());

        if self.moe.is_none() && json_vocab.is_none() {
            if let Some(nk) = ngram_k {
                if greedy && nk >= 2 {
                    let k = nk.clamp(2, MAX_SPEC_BATCH);
                    self.prewarm_batch(&[2, k]);
                    while out.len() < max_tokens {
                        self.ensure_capacity(k);
                        let rem = max_tokens - out.len();
                        let ng_draft = if rem >= 2 {
                            lookup_ngram(&history, (k - 1).min(rem - 1), 2)
                        } else {
                            Vec::new()
                        };
                        if ng_draft.is_empty() {
                            let pred = self
                                .rt
                                .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, cur)
                                .expect("stream n1 step failed");
                            self.pos += 1;
                            self.cached_tokens.push(cur);
                            n1_steps += 1;
                            if stop_ids.contains(&pred) {
                                break;
                            }
                            out.push(pred);
                            history.push(pred);
                            cur = pred;
                            if !on_token(pred) {
                                break;
                            }
                        } else {
                            let mut inp = Vec::with_capacity(1 + ng_draft.len());
                            inp.push(cur);
                            inp.extend_from_slice(&ng_draft);
                            let base_pos = self.pos;
                            let preds = self
                                .rt
                                .encode_batch_greedy(&self.graph, &self.kv, base_pos, &inp, true)
                                .expect("stream ngram verify failed");
                            rounds += 1;
                            drafted_total += ng_draft.len();
                            let mut acc = 0usize;
                            for j in 0..ng_draft.len() {
                                if preds[j] == ng_draft[j] {
                                    acc += 1;
                                } else {
                                    break;
                                }
                            }
                            accepted_total += acc;
                            let mut stopped = false;
                            for j in 0..=acc {
                                self.cached_tokens.push(inp[j]);
                                let tok = preds[j];
                                if stop_ids.contains(&tok) || out.len() >= max_tokens {
                                    self.pos = base_pos + 1 + j;
                                    stopped = true;
                                    break;
                                }
                                out.push(tok);
                                history.push(tok);
                                if !on_token(tok) {
                                    self.pos = base_pos + 1 + j;
                                    stopped = true;
                                    break;
                                }
                            }
                            if stopped {
                                break;
                            }
                            cur = preds[acc];
                            self.pos = base_pos + 1 + acc;
                        }
                    }
                    let decode_s = t1.elapsed().as_secs_f64();
                    return GenStats {
                        tokens: out,
                        prefill_s,
                        decode_s,
                        rounds,
                        drafted: drafted_total,
                        accepted: accepted_total,
                        n1_steps,
                        tree_rescues: 0,
                    };
                }
            }
        }

        while out.len() < max_tokens {
            self.ensure_capacity(1);
            let pred = if self.moe.is_some() {
                self.forward_moe(cur);
                if let (Some(vb), Some(ref mut fsm)) = (json_vocab, &mut json_fsm) {
                    let logits = self.act_vec(self.graph.logits, self.graph.vocab);
                    let id = sampler.sample_with_filter(&logits, &history, |cand| {
                        vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                    });
                    if let Some(bytes) = vb.get(id as usize) {
                        fsm.advance(bytes);
                    }
                    id
                } else if greedy {
                    self.moe_token()
                } else {
                    let logits = self.act_vec(self.graph.logits, self.graph.vocab);
                    sampler.sample(&logits, &history)
                }
            } else if let (Some(vb), Some(ref mut fsm)) = (json_vocab, &mut json_fsm) {
                let logits = self
                    .rt
                    .encode_token_gpu_embed_logits(&self.graph, &self.kv, self.pos, cur)
                    .expect("stream json logits step failed");
                let id = sampler.sample_with_filter(logits, &history, |cand| {
                    vb.get(cand as usize).map(|b| fsm.can_accept(b)).unwrap_or(false)
                });
                if let Some(bytes) = vb.get(id as usize) {
                    fsm.advance(bytes);
                }
                id
            } else if greedy {
                self.rt
                    .encode_token_gpu_embed_argmax(&self.graph, &self.kv, self.pos, cur)
                    .expect("stream greedy step failed")
            } else {
                let logits = self
                    .rt
                    .encode_token_gpu_embed_logits(&self.graph, &self.kv, self.pos, cur)
                    .expect("stream logits step failed");
                sampler.sample(logits, &history)
            };
            self.pos += 1;
            self.cached_tokens.push(cur);
            n1_steps += 1;
            if stop_ids.contains(&pred) {
                break;
            }
            out.push(pred);
            history.push(pred);
            cur = pred;
            if !on_token(pred) {
                break;
            }
            if json_fsm.as_ref().map(|f| f.is_done()).unwrap_or(false) {
                break;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        GenStats {
            tokens: out,
            prefill_s,
            decode_s,
            rounds,
            drafted: drafted_total,
            accepted: accepted_total,
            n1_steps,
            tree_rescues: 0,
        }
    }

    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        if self.vocab_strs.is_empty() {
            return String::new();
        }
        let mut s = String::new();
        for &id in ids {
            if let Some(tok) = self.vocab_strs.get(id as usize) {
                let piece = tok
                    .replace('Ġ', " ")
                    .replace('Ċ', "\n")
                    .replace('ĉ', "\t")
                    .replace('▁', " ");
                s.push_str(&piece);
            }
        }
        s
    }
}

#[cfg(test)]
mod moe_route_tests {
    use super::route_topk;

    #[test]
    fn softmax_topk_renormalizes() {
        let logits = [0.0, 0.0, 10.0, 10.0];
        let selected = route_topk(&logits, 2, true, 0.0);
        assert_eq!(selected.len(), 2);
        assert!(selected.iter().all(|(i, _)| *i == 2 || *i == 3));
        let sum: f32 = selected.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-5, "selected weights sum to {sum}");
    }
}

#[cfg(test)]
mod q4a_loader_tests {
    use super::{dequant_iq4_nl_row, dequant_tq1_0_row, GgufModel};
    use std::io::Write;

    /// Reference vector generated by an independent Python port of
    /// ggml's dequantize_row_tq1_0 (ggml-quants.c), block scale d = 0.5:
    /// trit counts {-1: 82, 0: 95, +1: 79} and the sampled outputs below.
    #[test]
    fn tq1_0_matches_ggml_reference() {
        let qs: [u8; 48] = [
            145, 189, 106, 98, 241, 255, 251, 124, 25, 205, 249, 209, 197, 52, 129, 77, 112, 0,
            111, 156, 87, 188, 95, 41, 118, 182, 172, 33, 137, 248, 115, 112, 12, 79, 144, 194,
            58, 70, 159, 130, 16, 42, 251, 222, 74, 7, 193, 192,
        ];
        let qh: [u8; 4] = [99, 169, 205, 212];
        let mut block = Vec::with_capacity(54);
        block.extend_from_slice(&qs);
        block.extend_from_slice(&qh);
        block.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
        let mut out = vec![0f32; 256];
        dequant_tq1_0_row(&block, &mut out);
        let (mut neg, mut zero, mut pos) = (0, 0, 0);
        for &v in &out {
            match v {
                -0.5 => neg += 1,
                0.0 => zero += 1,
                0.5 => pos += 1,
                other => panic!("TQ1_0 output {other} is not a ternary multiple of d"),
            }
        }
        assert_eq!((neg, zero, pos), (82, 95, 79));
        let sampled: [(usize, f32); 18] = [
            (0, 0.0), (1, 0.5), (31, 0.0), (32, 0.5), (33, -0.5), (63, -0.5), (64, -0.5),
            (100, 0.0), (159, 0.0), (160, -0.5), (161, -0.5), (191, -0.5), (192, 0.0),
            (239, 0.5), (240, 0.0), (241, 0.0), (244, -0.5), (255, 0.0),
        ];
        for (i, want) in sampled {
            assert_eq!(out[i], want, "tq1_0[{i}]");
        }
    }

    /// Faithful port of ggml's quantize_row_tq1_0_ref for one 256-block
    /// whose amax is exactly 1.0 (so the f16 scale is exact).
    fn quantize_tq1_0_ref_block(x: &[f32; 256]) -> [u8; 54] {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert_eq!(amax, 1.0, "test data must have amax exactly 1.0");
        let id = 1.0f32 / amax;
        let ceil_scale = |q: u8| -> u8 { (((q as u16) * 256 + 242) / 243) as u8 };
        let mut out = [0u8; 54];
        let xi = |v: f32| -> u8 { ((v * id).round() as i32 + 1) as u8 };
        // qs segment A: 32 bytes, elements x[m + n*32]
        for m in 0..32 {
            let mut q = 0u8;
            for n in 0..5 {
                q = q * 3 + xi(x[m + n * 32]);
            }
            out[m] = ceil_scale(q);
        }
        // qs segment B: 16 bytes, elements x[160 + m + n*16]
        for m in 0..16 {
            let mut q = 0u8;
            for n in 0..5 {
                q = q * 3 + xi(x[160 + m + n * 16]);
            }
            out[32 + m] = ceil_scale(q);
        }
        // qh: 4 bytes, elements x[240 + j + m*4], first value shifted up
        for j in 0..4 {
            let mut q = 0u8;
            for m in 0..4 {
                q = q * 3 + xi(x[240 + j + m * 4]);
            }
            q *= 3;
            out[48 + j] = ceil_scale(q);
        }
        out[52..54].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
        out
    }

    #[test]
    fn tq1_0_quantize_dequantize_roundtrip() {
        let mut state = 0x2545F491u32;
        let mut rnd = move || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            ((state >> 8) & 0xFFFF) as f32 / 65535.0
        };
        let mut x = [0f32; 256];
        x[0] = 1.0;
        x[1] = -1.0;
        for v in x.iter_mut().skip(2) {
            *v = rnd() * 1.98 - 0.99;
        }
        let block = quantize_tq1_0_ref_block(&x);
        let mut out = vec![0f32; 256];
        dequant_tq1_0_row(&block, &mut out);
        for (i, (&src, &got)) in x.iter().zip(out.iter()).enumerate() {
            assert_eq!(got, src.round(), "roundtrip[{i}]: src {src} got {got}");
        }
    }

    #[test]
    fn iq4_nl_matches_ggml_reference() {
        const KVALUES: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut block = Vec::with_capacity(18);
        block.extend_from_slice(&0x4000u16.to_le_bytes()); // f16 2.0
        for j in 0..16u8 {
            block.push(j | ((15 - j) << 4));
        }
        let mut out = vec![0f32; 32];
        dequant_iq4_nl_row(&block, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], 2.0 * KVALUES[j] as f32, "iq4_nl lo[{j}]");
            assert_eq!(out[16 + j], 2.0 * KVALUES[15 - j] as f32, "iq4_nl hi[{j}]");
        }
    }

    fn w_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_gguf(
        path: &std::path::Path,
        kvs: &[(&str, u32, &[u8])],
        tensors: &[(&str, &[u64], u32, &[u8])],
    ) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, val) in kvs {
            w_str(&mut hdr, k);
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(val);
        }
        let mut offsets = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for (_, _, _, bytes) in tensors {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            offsets.push(data.len() as u64);
            data.extend_from_slice(bytes);
        }
        for (i, (name, dims, dtype, _)) in tensors.iter().enumerate() {
            w_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&dtype.to_le_bytes());
            hdr.extend_from_slice(&offsets[i].to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&data).unwrap();
    }

    /// Split loading must return exactly the bytes the single-file loader
    /// returns for the same logical model.
    #[test]
    fn gguf_model_split_bytes_match_single() {
        let dir = std::env::temp_dir().join(format!("uk-model-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let arch: &[u8] = b"\x05\x00\x00\x00\x00\x00\x00\x00qwen3";
        let kv_arch = ("general.architecture", 8u32, arch);
        let t_a: &[u8] = &[7u8; 128];
        let t_b: &[u8] = &[9u8; 36];
        let t_c: &[u8] = &[3u8; 16];
        let all: &[(&str, &[u64], u32, &[u8])] = &[
            ("token_embd.weight", &[32], 0, t_a),
            ("blk.0.attn_q.weight", &[64], 2, t_b),
            ("output_norm.weight", &[8], 1, t_c),
        ];
        let single = dir.join("model.gguf");
        write_gguf(&single, &[kv_arch], all);
        let s0 = dir.join("model-00001-of-00003.gguf");
        write_gguf(
            &s0,
            &[
                kv_arch,
                ("split.no", 2, &0u16.to_le_bytes()),
                ("split.count", 2, &3u16.to_le_bytes()),
                ("split.tensors.count", 4, &3u32.to_le_bytes()),
            ],
            &[],
        );
        let s1 = dir.join("model-00002-of-00003.gguf");
        write_gguf(
            &s1,
            &[("split.no", 2, &1u16.to_le_bytes()), ("split.count", 2, &3u16.to_le_bytes())],
            &all[0..2],
        );
        let s2 = dir.join("model-00003-of-00003.gguf");
        write_gguf(
            &s2,
            &[("split.no", 2, &2u16.to_le_bytes()), ("split.count", 2, &3u16.to_le_bytes())],
            &all[2..3],
        );
        let m_single = GgufModel::open(&single).unwrap();
        let m_split = GgufModel::open(&s0).unwrap();
        assert_eq!(m_single.shard_count(), 1);
        assert_eq!(m_split.shard_count(), 3);
        assert_eq!(m_split.hdr.tensors.len(), 3);
        for name in ["token_embd.weight", "blk.0.attn_q.weight", "output_norm.weight"] {
            let ts = m_single.hdr.tensor(name).unwrap();
            let tp = m_split.hdr.tensor(name).unwrap();
            assert_eq!(m_single.tensor_bytes(ts).unwrap(), m_split.tensor_bytes(tp).unwrap(), "{name} bytes");
        }
        // f32 readback only where the dtype supports it (F32 / F16 here;
        // the Q4_0 tensor is covered by the byte comparison above).
        for name in ["token_embd.weight", "output_norm.weight"] {
            let ts = m_single.hdr.tensor(name).unwrap();
            let tp = m_split.hdr.tensor(name).unwrap();
            assert_eq!(m_single.tensor_f32(ts).unwrap(), m_split.tensor_f32(tp).unwrap(), "{name} f32");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Parse check over a real existing-architecture GGUF present on this
    /// machine (skips silently where the fixture is absent).
    #[test]
    fn real_single_file_fixture_parses() {
        let p = std::path::Path::new(
            "/home/hatch/workspace/social/poco-phone/stage/slm/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        );
        if !p.exists() {
            return;
        }
        let m = GgufModel::open(p).unwrap();
        assert_eq!(m.shard_count(), 1);
        assert!(m.hdr.tensors.len() > 100);
        let emb = m.hdr.tensor("token_embd.weight").unwrap();
        assert_eq!(m.tensor_bytes(emb).unwrap().len(), super::tensor_byte_len(emb));
    }

    /// The staged official Qwen4 header prefixes are header-only shards:
    /// token_embd.weight sits in shard 3 at [1983601568, 2523945888)
    /// while the staged shard is 16777216 bytes. Probing it panicked
    /// inside tensor_bytes before the range check; it must now produce
    /// the named error — tensor, shard, both sizes — on both read paths.
    /// Env-gated like the other official-header tests.
    #[test]
    fn truncated_official_shard_errors_not_panics() {
        let Ok(dir) = std::env::var("UNDERKEEL_QWEN4_SPLITDIR") else { return };
        let first = std::path::Path::new(&dir).join("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf");
        let m = GgufModel::open(&first).unwrap();
        assert_eq!(m.shard_count(), 3);
        let emb = m.hdr.tensor("token_embd.weight").unwrap();
        let err = m.tensor_bytes(emb).unwrap_err().to_string();
        assert!(err.contains("token_embd.weight"), "{err}");
        assert!(err.contains("shard 3 of 3"), "{err}");
        assert!(err.contains("1983601568"), "{err}");
        assert!(err.contains("2523945888"), "{err}");
        assert!(err.contains("16777216"), "{err}");
        let err = m.tensor_f32(emb).unwrap_err().to_string();
        assert!(err.contains("token_embd.weight"), "{err}");
    }

    /// Mid-tensor truncation: the range starts inside the file but ends
    /// past it. The intact tensor in the same file still reads
    /// byte-identically; the cut tensor errors by name on both the
    /// single-file and the split path.
    #[test]
    fn mid_tensor_truncation_errors_not_panics() {
        let dir = std::env::temp_dir().join(format!("uk-model-trunc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let arch: &[u8] = b"\x05\x00\x00\x00\x00\x00\x00\x00qwen3";
        let kv_arch = ("general.architecture", 8u32, arch);
        let t_a: &[u8] = &[7u8; 128];
        let t_b: &[u8] = &[9u8; 128];
        let all: &[(&str, &[u64], u32, &[u8])] = &[
            ("token_embd.weight", &[32], 0, t_a),
            ("blk.0.attn_q.weight", &[32], 0, t_b),
        ];
        // Single file, cut 64 bytes into the second tensor's data.
        let single = dir.join("model.gguf");
        write_gguf(&single, &[kv_arch], all);
        let full = std::fs::read(&single).unwrap();
        let trunc = dir.join("model-trunc.gguf");
        std::fs::write(&trunc, &full[..full.len() - 64]).unwrap();
        let m = GgufModel::open(&trunc).unwrap();
        let ta = m.hdr.tensor("token_embd.weight").unwrap();
        assert_eq!(m.tensor_bytes(ta).unwrap(), t_a);
        let tq = m.hdr.tensor("blk.0.attn_q.weight").unwrap();
        let err = m.tensor_bytes(tq).unwrap_err().to_string();
        assert!(err.contains("blk.0.attn_q.weight"), "{err}");
        assert!(err.contains("shard 1 of 1"), "{err}");
        assert!(m.tensor_f32(tq).is_err());
        // Split set, same cut applied to the shard holding the tensors.
        let s0 = dir.join("split-00001-of-00002.gguf");
        write_gguf(
            &s0,
            &[
                kv_arch,
                ("split.no", 2, &0u16.to_le_bytes()),
                ("split.count", 2, &2u16.to_le_bytes()),
                ("split.tensors.count", 4, &2u32.to_le_bytes()),
            ],
            &[],
        );
        let s1 = dir.join("split-00002-of-00002.gguf");
        write_gguf(
            &s1,
            &[("split.no", 2, &1u16.to_le_bytes()), ("split.count", 2, &2u16.to_le_bytes())],
            all,
        );
        let s1_full = std::fs::read(&s1).unwrap();
        std::fs::write(&s1, &s1_full[..s1_full.len() - 64]).unwrap();
        let m = GgufModel::open(&s0).unwrap();
        assert_eq!(m.shard_count(), 2);
        let ta = m.hdr.tensor("token_embd.weight").unwrap();
        assert_eq!(m.tensor_bytes(ta).unwrap(), t_a);
        let tq = m.hdr.tensor("blk.0.attn_q.weight").unwrap();
        let err = m.tensor_bytes(tq).unwrap_err().to_string();
        assert!(err.contains("blk.0.attn_q.weight"), "{err}");
        assert!(err.contains("shard 2 of 2"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
