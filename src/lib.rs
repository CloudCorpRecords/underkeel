//! Underkeel — High-throughput local LLM runtime & Keel GPU kernel compiler (Apple Silicon Metal + NVIDIA CUDA PTX).

pub mod core;
#[cfg(windows)]
pub mod cuda_guard;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub mod core_cuda;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub mod cuda_driver;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub mod cuda_ptx;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub mod cuda_ptx_mma;
mod cuda_ptx_mma64;
mod cuda_ptx_fa;
mod cuda_ptx_mma64_q8;
mod cuda_ptx_mma_fa;
mod cuda_ptx_gemm_f16;
mod cuda_ptx_gemm_f16_256;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub mod cuda_ptx_opt;
pub mod engine;
pub mod eval;
pub mod gemma;
pub mod gguf;
pub mod gguf_cpu;
pub mod gguf_llm;
pub mod qwen4;
pub mod qwen4_fwd;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod qwen4_metal;
pub mod keel;
pub mod kernels;
pub mod registry;
pub mod sampler;
pub mod server;
pub mod tokenizer;
pub mod tts;
pub mod ios_ffi;
