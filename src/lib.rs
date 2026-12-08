//! Underkeel — High-throughput local LLM runtime & Keel GPU kernel compiler (Apple Silicon Metal + NVIDIA CUDA PTX).

pub mod core;
#[cfg(not(target_os = "macos"))]
pub mod core_cuda;
#[cfg(not(target_os = "macos"))]
pub mod cuda_driver;
#[cfg(not(target_os = "macos"))]
pub mod cuda_ptx;
#[cfg(not(target_os = "macos"))]
pub mod cuda_ptx_mma;
mod cuda_ptx_mma64;
mod cuda_ptx_fa;
mod cuda_ptx_mma64_q8;
mod cuda_ptx_mma_fa;
mod cuda_ptx_gemm_f16;
mod cuda_ptx_gemm_f16_256;
#[cfg(not(target_os = "macos"))]
pub mod cuda_ptx_opt;
pub mod engine;
pub mod eval;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod megakernel;
pub mod gemma;
pub mod gguf;
pub mod gguf_cpu;
pub mod gguf_llm;
pub mod qwen4;
pub mod qwen4_fwd;
#[cfg(target_os = "macos")]
pub mod qwen4_metal;
pub mod keel;
pub mod kernels;
pub mod registry;
pub mod sampler;
pub mod server;
pub mod tokenizer;
pub mod tts;
