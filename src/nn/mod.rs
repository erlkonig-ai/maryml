//! Shared Burn toolkit reused across model ports: the concrete backend alias,
//! the safetensors `WeightLoader`, `.npy`/`.npz` I/O, and normalization
//! primitives.
//! the safetensors `WeightLoader`, `.npy` I/O, normalization primitives, and
//! the 4-bit weight codecs (`q4` for mary-quantized weights, `mxfp4` for the
//! microscaling format checkpoints ship in).
//! the safetensors `WeightLoader`, `.npy`/`.npz` I/O, and normalization primitives.
//! Model-specific layers live with their model under `mary::models`.

#[cfg(all(any(feature = "qwen3tts", feature = "voxtral"), target_os = "macos"))]
pub mod alias;
pub mod backend;
#[cfg(any(feature = "cuda-bf16-alias", feature = "qwen3_5-wgpu"))]
pub(crate) mod bf16_extent;
#[cfg(feature = "cuda-bf16-alias")]
pub mod cuda_bf16_alias;
#[cfg(any(feature = "nano-cuda", feature = "inkling2-session"))]
pub(crate) mod cuda_pool_cleanup;
/// Allocation at each buffer's own size, for model weights.
#[cfg(any(feature = "breeze-cuda", feature = "voxtral-cuda", feature = "nemotron-cuda"))]
pub(crate) mod exact_alloc;
pub mod mxfp4;
pub mod norm;
pub mod npy;
pub mod npz;
/// Two-stage residual NVFP4 arithmetic for exact cosine search.
///
/// This module is deliberately independent of TribleSpace storage. Search
/// collections arrange its rows into blobs; accelerator backends consume its
/// read-only plane views.
pub mod nvfp4_cosine;
/// Resident NVFP4 weights quantized on the device and the W4A16 GEMV that
/// reads them, shared by Breeze (BF16) and Voxtral's hearing model (F16).
#[cfg(any(feature = "breeze-cuda", feature = "voxtral-cuda", feature = "nemotron-cuda", feature = "qwen3_5-cuda"))]
pub(crate) mod nvfp4_gemv;
/// The prompt pass (more than eight activation rows) on the same stored
/// NVFP4 planes: W4A4 block-scaled MMA or W4A16 with in-register decode.
#[cfg(any(feature = "breeze-cuda", feature = "voxtral-cuda", feature = "nemotron-cuda", feature = "qwen3_5-cuda"))]
pub mod nvfp4_gemm;
// Share the existing raw CUDA launcher without enabling the Inkling model.
#[cfg(feature = "nvfp4-encode-cuda")]
#[path = "../models/inkling/rawcuda.rs"]
pub(crate) mod raw_cuda;
#[cfg(feature = "q4")]
pub mod q4;
#[cfg(feature = "qwen3_5-wgpu")]
pub mod wgpu_bf16_upload;
pub mod weight_loader;
