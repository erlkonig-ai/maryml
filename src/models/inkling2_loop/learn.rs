//! Native single-Spark online learning on Inkling 2 Mini's final MXFP8 MoE layer (layer 23).
//!
//! # Architecture
//!
//! Inkling 2 Mini's final four MoE layers (`20..23`) were trained in native MXFP8
//! (`E4M3` weights and activations with one `UE8M0` power-of-two scale per 32 elements).
//! This module implements register-only, in-place GPU online learning for layer 23's
//! routed experts (`gate`, `up`, `down`) directly on the packed MXFP8 codes the serving
//! path already executes — **zero master weights, zero optimizer state, zero materialized
//! weight gradient tensor, zero extra copy of `lm_head`**:
//!
//! 1. **Per-session [`LearnedTail`]:** clones only layer 23's three packed MXFP8 `codes`
//!    handles (`gate`, `up`, `down`, ~972 MiB GPU-to-GPU copy) while sharing all frozen
//!    layers `0..22`, block scales, router, norms, and `lm_head` zero-copy with
//!    `Arc<MiniModel>`. Frozen-vs-learned comparison on the exact same incoming turn runs
//!    over the captured layer-23 input in milliseconds without touching shared residents
//!    or the embedded Tier-1 immune watcher.
//! 2. **Chunked incoming-token NLL scoring & exact backward:** processes `<= 64` scored
//!    rows per chunk through `DeviceHead` (`normed -> unembed -> softcap -> softmax CE`),
//!    computing exact per-token prequential NLL and contracting `g_raw @ unembed` directly
//!    over the stored BF16 unembedding handle (zero extra copy), followed by exact analytical
//!    backpropagation through `final_norm`, `one_query_residual` (`final_input`),
//!    layer 23 `mlp_sconv`, weighted scatter, MXFP8 `down` input-gradient (`mxfp8_expert_gin`),
//!    and `softcapped_swiglu_bwd`.
//! 3. **Register-only in-place E4M3 unbiased stochastic rounding (`mxfp8_expert_update`):**
//!    one 32-lane warp owns one `(o_tile = 8, k_block = 32)` tile per active expert,
//!    accumulates `grad = sum_r g_out[r, o] * x[r, i]` in registers, steps `w - lr * grad`
//!    against the frozen `UE8M0` scale, and stochastically rounds to the exact bracketing
//!    `E4M3` codes (with a `stochastic: false` nearest-rounding control).
//! 4. **Anchor pass:** holds outgoing rows' softmax distribution toward the recorded
//!    distribution under the updated experts via KL divergence, preventing voice drift.
//! 5. **Per-expert pile persistence:** unpacks only the experts whose bytes moved into
//!    standard `Elem::E4m3` [`Leaf`] members (`model.llm.layers.23.mlp.experts.<e>.{w13,w2}_weight`),
//!    reusing `attrs::parent` and `version::attrs::*` with zero new attributes or shadow formats.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::tensor::Tensor;
use burn::tensor::activation::softmax;
use burn::tensor::FloatDType;
use cubecl::prelude::*;
use cubecl::server::Handle;
use half::bf16;
use triblespace::core::collection::CollectionHandle;
use triblespace::core::metadata;
use triblespace::core::repo::pile::Pile;
use triblespace::prelude::*;

use crate::format::attrs;
use crate::leaf::{Elem, Leaf, put_leaf};
use crate::models::inkling::bf16gemm::Bf16W;
use crate::models::inkling::burn::linear_bf16;
use crate::models::inkling::moegroup::gather_grouped_bf16_from_bf16;
use crate::models::inkling::seam::{Bk, client_of, handle_of, handle_of_any, tensor_of};
use crate::models::inkling::version::attrs as ver_attrs;
use crate::models::inkling2_loop::head::RESIDUAL_EPS;
use crate::models::inkling2_loop::moe::{Bank, FaultCell, Plan, Route, fault_cell, read_fault};
use crate::models::inkling2_loop::mxfp8::{self, pack_expert_into, unpack_expert};
use crate::models::inkling2_loop::pile::MiniRoot;
use crate::models::inkling2_loop::session::{DeviceHead, MiniModel};
use crate::models::inkling2_loop::sliding::{conv_step_add, rms_norm_bf16};

type Client = ComputeClient<cubecl::cuda::CudaRuntime>;

/// Maximum scored rows materialized into `[rows, vocab]` logits per head chunk (~33 MiB).
pub(super) const HEAD_CHUNK_ROWS: usize = 64;

// ── Exact OCP FP8 E4M3FN arithmetic & unbiased stochastic rounding ──────────

/// Exact `f32` value of an OCP FP8 E4M3FN magnitude code `mag in 0..=126`.
#[inline]
pub fn e4m3_mag_to_f32(mag: u32) -> f32 {
    if mag < 8 {
        (mag as f32) * (1.0f32 / 512.0f32)
    } else {
        let e = mag >> 3;
        let m = mag & 7;
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

/// Exact `f32` value of a signed OCP FP8 E4M3FN byte (`0x7F`/`0xFF` -> NaN).
#[inline]
pub fn e4m3_byte_to_f32(code: u8) -> f32 {
    let mag = (code & 0x7F) as u32;
    if mag == 0x7F {
        return f32::NAN;
    }
    let v = e4m3_mag_to_f32(mag);
    if (code & 0x80) != 0 { -v } else { v }
}

/// Deterministic 32-bit counter hash -> uniform `f32` in `[0, 1)`.
#[inline]
pub fn mix_u32_unit(seed: u32, elem_id: u32) -> f32 {
    let mut h = seed ^ elem_id.wrapping_mul(0x9E37_79B9u32);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6Bu32);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35u32);
    h ^= h >> 16;
    ((h >> 8) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Exact unbiased stochastic rounding (or nearest when `stochastic == false`)
/// of `q` into a finite OCP FP8 E4M3FN byte (`[-448.0, +448.0]`).
#[inline]
pub fn e4m3_round_cpu(q: f32, u_rand: f32, stochastic: bool) -> u8 {
    if !q.is_finite() || q == 0.0 {
        return 0;
    }
    let neg = q < 0.0;
    let v = q.abs().min(448.0);
    let lo: u32 = if v >= 448.0 {
        126
    } else if v < 0.015625f32 {
        ((v * 512.0f32).floor() as u32).min(7)
    } else {
        let ub = v.to_bits();
        let ef = (ub >> 23) & 0xFF;
        let mf = (ub >> 20) & 7;
        (((ef - 120) << 3) | mf).min(126)
    };
    let mag = if lo >= 126 {
        126
    } else {
        let v_lo = e4m3_mag_to_f32(lo);
        let v_hi = e4m3_mag_to_f32(lo + 1);
        let p_hi = (v - v_lo) / (v_hi - v_lo);
        if stochastic {
            if u_rand < p_hi { lo + 1 } else { lo }
        } else if p_hi > 0.5 || (p_hi == 0.5 && (lo & 1) == 1) {
            lo + 1
        } else {
            lo
        }
    };
    if mag == 0 {
        0
    } else if neg {
        (mag as u8) | 0x80
    } else {
        mag as u8
    }
}

// ── GPU CubeCL device helpers & kernels ─────────────────────────────────────

#[cube]
fn gpu_e4m3_mag_to_f32(mag: u32) -> f32 {
    if mag < 8u32 {
        f32::cast_from(mag) * 0.001953125f32
    } else {
        let e = mag >> 3u32;
        let m = mag & 7u32;
        f32::reinterpret(((e + 120u32) << 23u32) | (m << 20u32))
    }
}

#[cube]
fn gpu_e4m3_byte_to_f32(code: u32) -> f32 {
    let mag = code & 0x7Fu32;
    let v = gpu_e4m3_mag_to_f32(mag);
    if (code & 0x80u32) != 0u32 {
        -v
    } else {
        v
    }
}

#[cube]
fn gpu_e8m0_to_f32(exp: u32) -> f32 {
    let mut bits = exp << 23u32;
    if exp == 0u32 {
        bits = 0x0040_0000u32;
    }
    f32::reinterpret(bits)
}

#[cube]
fn gpu_mix_unit(seed: u32, elem_id: u32) -> f32 {
    let mut h = seed ^ (elem_id * 0x9E37_79B9u32);
    h = h ^ (h >> 16u32);
    h = h * 0x85EB_CA6Bu32;
    h = h ^ (h >> 13u32);
    h = h * 0xC2B2_AE35u32;
    h = h ^ (h >> 16u32);
    f32::cast_from(h >> 8u32) * 5.960464477539063e-8f32
}

#[cube]
fn gpu_e4m3_round(q: f32, seed: u32, elem_id: u32, #[comptime] stochastic: bool) -> u32 {
    let neg = q < 0.0f32;
    let mut v = Abs::abs(q);
    if v > 448.0f32 {
        v = 448.0f32;
    }
    let mut lo = 0u32;
    if v >= 448.0f32 {
        lo = 126u32;
    } else if v < 0.015625f32 {
        lo = u32::cast_from(Floor::floor(v * 512.0f32));
        if lo > 7u32 {
            lo = 7u32;
        }
    } else {
        let ub = u32::reinterpret(v);
        let ef = (ub >> 23u32) & 0xFFu32;
        let mf = (ub >> 20u32) & 7u32;
        lo = ((ef - 120u32) << 3u32) | mf;
        if lo > 126u32 {
            lo = 126u32;
        }
    }
    let mut mag = lo;
    if lo < 126u32 {
        let v_lo = gpu_e4m3_mag_to_f32(lo);
        let v_hi = gpu_e4m3_mag_to_f32(lo + 1u32);
        let p_hi = (v - v_lo) / (v_hi - v_lo);
        if comptime!(stochastic) {
            let u_rand = gpu_mix_unit(seed, elem_id);
            if u_rand < p_hi {
                mag = lo + 1u32;
            }
        } else if p_hi > 0.5f32 || (p_hi == 0.5f32 && (lo & 1u32) == 1u32) {
            mag = lo + 1u32;
        }
    }
    let mut out = 0u32;
    if mag != 0u32 {
        if neg {
            out = mag | 0x80u32;
        } else {
            out = mag;
        }
    }
    out
}

/// Fused softmax + cross-entropy NLL + softcap derivative over `[chunk, vocab]` logits.
///
/// One 256-thread cube owns one row `r = CUBE_POS_X`.
/// Writes per-row NLL to `nll_out[r]` and `g_raw[r, v]` in place into `logits`.
#[cube(launch_unchecked, address_type = "dynamic")]
pub(super) fn softmax_ce_softcap_bwd_kernel(
    logits: &mut Array<f32>,
    targets: &Array<u32>,
    nll_out: &mut Array<f32>,
    inv_n_scored: f32,
    cap: f32,
    vocab: usize,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let base = row * vocab;
    let tgt = targets[row] as usize;

    let mut smem = SharedMemory::<f32>::new(256usize);

    // 1. Row max
    let mut local_max = f32::new(-1.0e30);
    let mut v = tid;
    while v < vocab {
        let val = logits[base + v];
        if val > local_max {
            local_max = val;
        }
        v += 256usize;
    }
    smem[tid] = local_max;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            let other = smem[tid + stride];
            if other > smem[tid] {
                smem[tid] = other;
            }
        }
        sync_cube();
        stride >>= 1usize;
    }
    let row_max = smem[0usize];
    sync_cube();

    // 2. Row sum exp
    let mut local_sum = 0.0f32;
    v = tid;
    while v < vocab {
        local_sum += Exp::exp(logits[base + v] - row_max);
        v += 256usize;
    }
    smem[tid] = local_sum;
    sync_cube();
    stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride >>= 1usize;
    }
    let row_sum = smem[0usize];
    let log_z = row_max + Log::ln(row_sum);

    if tid == 0usize {
        nll_out[row] = log_z - logits[base + tgt];
    }

    // 3. Write g_raw = ((p - onehot) * inv_n_scored) * (1 - (logit/cap)^2)
    let inv_sum = 1.0f32 / row_sum;
    let inv_cap = 1.0f32 / cap;
    v = tid;
    while v < vocab {
        let l = logits[base + v];
        let mut p = Exp::exp(l - row_max) * inv_sum;
        if v == tgt {
            p -= 1.0f32;
        }
        let s = l * inv_cap;
        let dsoft = 1.0f32 - s * s;
        logits[base + v] = p * inv_n_scored * dsoft;
        v += 256usize;
    }
}

/// Fused KL(p_ref || p_now) + softcap derivative for anchor rows.
///
/// `logits_now` is overwritten in place with `g_raw[r, v] = (p_now - p_ref) * scale * (1 - (l_now/cap)^2)`.
/// `kl_out[r]` receives `sum_v p_ref[v] * (log p_ref[v] - log p_now[v])`.
#[cube(launch_unchecked, address_type = "dynamic")]
pub(super) fn softmax_kl_softcap_bwd_kernel(
    logits_now: &mut Array<f32>,
    logits_ref: &Array<f32>,
    kl_out: &mut Array<f32>,
    scale: f32,
    cap: f32,
    vocab: usize,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let base = row * vocab;

    let mut smem = SharedMemory::<f32>::new(256usize);

    // Row maxes (now, ref)
    let mut lmax_now = f32::new(-1.0e30);
    let mut lmax_ref = f32::new(-1.0e30);
    let mut v = tid;
    while v < vocab {
        let a = logits_now[base + v];
        let b = logits_ref[base + v];
        if a > lmax_now {
            lmax_now = a;
        }
        if b > lmax_ref {
            lmax_ref = b;
        }
        v += 256usize;
    }
    smem[tid] = lmax_now;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            let other = smem[tid + stride];
            if other > smem[tid] {
                smem[tid] = other;
            }
        }
        sync_cube();
        stride >>= 1usize;
    }
    let max_now = smem[0usize];
    sync_cube();

    smem[tid] = lmax_ref;
    sync_cube();
    stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            let other = smem[tid + stride];
            if other > smem[tid] {
                smem[tid] = other;
            }
        }
        sync_cube();
        stride >>= 1usize;
    }
    let max_ref = smem[0usize];
    sync_cube();

    // Row sums
    let mut s_now = 0.0f32;
    let mut s_ref = 0.0f32;
    v = tid;
    while v < vocab {
        s_now += Exp::exp(logits_now[base + v] - max_now);
        s_ref += Exp::exp(logits_ref[base + v] - max_ref);
        v += 256usize;
    }
    smem[tid] = s_now;
    sync_cube();
    stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride >>= 1usize;
    }
    let sum_now = smem[0usize];
    let logz_now = max_now + Log::ln(sum_now);
    sync_cube();

    smem[tid] = s_ref;
    sync_cube();
    stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride >>= 1usize;
    }
    let sum_ref = smem[0usize];
    let logz_ref = max_ref + Log::ln(sum_ref);
    sync_cube();

    let inv_now = 1.0f32 / sum_now;
    let inv_ref = 1.0f32 / sum_ref;
    let inv_cap = 1.0f32 / cap;
    let mut local_kl = 0.0f32;
    v = tid;
    while v < vocab {
        let ln_v = logits_now[base + v];
        let lr_v = logits_ref[base + v];
        let p_now = Exp::exp(ln_v - max_now) * inv_now;
        let p_ref = Exp::exp(lr_v - max_ref) * inv_ref;
        local_kl += p_ref * ((lr_v - logz_ref) - (ln_v - logz_now));
        let sc = ln_v * inv_cap;
        let dsoft = 1.0f32 - sc * sc;
        logits_now[base + v] = (p_now - p_ref) * scale * dsoft;
        v += 256usize;
    }
    smem[tid] = local_kl;
    sync_cube();
    stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride >>= 1usize;
    }
    if tid == 0usize {
        kl_out[row] = smem[0usize];
    }
}

/// Coalesced contraction `g_normed[r, h] = sum_{v=0..vocab} g_raw[r, v] * unembed[v, h]`
/// reading `unembed` directly in its stored row-major `[vocab_pad, H]` BF16 layout
/// (zero extra copy of `unembed`).
///
/// One 32-lane warp owns 64 columns (`32` BF16 pairs) across up to 8 rows (`r0..r0+8`).
#[cube(launch_unchecked, address_type = "dynamic")]
fn g_raw_matmul_unembed_bf16_kernel(
    g_raw: &Array<f32>,
    unembed: &Array<Vector<bf16, Const<2>>>,
    out: &mut Array<Vector<f32, Const<2>>>,
    rows: usize,
    vocab: usize,
    #[comptime] h_pairs: usize,
) {
    let h_pair = CUBE_POS_X as usize * 32usize + UNIT_POS_X as usize;
    if h_pair >= h_pairs {
        terminate!();
    }
    let r0 = CUBE_POS_Y as usize * 8usize;
    let cnt = min(8usize, rows - r0);
    let mut acc = Array::<Vector<f32, Const<2>>>::new(8usize);
    #[unroll]
    for dr in 0usize..8usize {
        acc[dr] = Vector::<f32, Const<2>>::cast_from(0.0f32);
    }
    for v in 0usize..vocab {
        let u_pair = Vector::<f32, Const<2>>::cast_from(unembed[v * h_pairs + h_pair]);
        #[unroll]
        for dr in 0usize..8usize {
            if dr < cnt {
                let g = g_raw[(r0 + dr) * vocab + v];
                acc[dr] = acc[dr] + u_pair * Vector::<f32, Const<2>>::cast_from(g);
            }
        }
    }
    #[unroll]
    for dr in 0usize..8usize {
        if dr < cnt {
            out[(r0 + dr) * h_pairs + h_pair] = acc[dr];
        }
    }
}

/// Exact transpose of `conv_step_kernel` (`rows.rs:2438-2459`):
/// `g_x[r, d] = scale * (g_out[r, d] * (1 + w[d, keep]) + sum_{lag=1..=keep, r+lag<rows} g_out[r+lag, d] * w[d, keep - lag])`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn conv_step_bwd_kernel(
    g_out: &Array<f32>,
    w: &Array<f32>,
    g_x: &mut Array<f32>,
    rows: usize,
    scale: f32,
    #[comptime] dim: usize,
    #[comptime] kernel: usize,
) {
    let p = ABSOLUTE_POS as usize;
    let total = rows * dim;
    if p < total {
        let r = p / dim;
        let d = p % dim;
        let keep = comptime!(kernel - 1usize);
        let mut acc = g_out[r * dim + d] * (1.0f32 + w[d * kernel + keep]);
        #[unroll]
        for lag in 1usize..kernel {
            if r + lag < rows {
                acc += g_out[(r + lag) * dim + d] * w[d * kernel + (keep - lag)];
            }
        }
        g_x[p] = acc * scale;
    }
}

/// Exact transpose of `scatter_weighted`:
/// `g_y[sr, d] = row_w[sr] * g_acc[row_src[sr], d]` (0 for padding rows where `row_src == u32::MAX`).
#[cube(launch_unchecked, address_type = "dynamic")]
fn gather_weighted_grad_kernel(
    g_acc: &Array<f32>,
    row_src: &Array<u32>,
    row_w: &Array<f32>,
    g_y: &mut Array<f32>,
    m_max: usize,
    #[comptime] dim: usize,
) {
    let p = ABSOLUTE_POS as usize;
    let total = m_max * dim;
    if p < total {
        let sr = p / dim;
        let d = p % dim;
        let src = row_src[sr];
        if src == 0xFFFF_FFFFu32 {
            g_y[p] = 0.0f32;
        } else {
            g_y[p] = row_w[sr] * g_acc[src as usize * dim + d];
        }
    }
}

/// Exact input gradient through packed MXFP8 `down` projection:
/// `g_s[sr, i] = sum_{o=0..n} g_y[sr, o] * down[e, o, i]`
/// where `e = tile_slot[sr / 16]` and `down` is in `mxfp8::bind` warp-fragment layout.
///
/// One 32-lane warp owns one `(sr, k_block)` (32 contiguous input columns `i`).
#[cube(launch_unchecked, address_type = "dynamic")]
fn mxfp8_expert_gin_kernel(
    g_y: &Array<f32>,
    codes_u32: &Array<u32>,
    scales: &Array<u8>,
    tile_slot: &Array<u32>,
    row_src: &Array<u32>,
    g_s: &mut Array<f32>,
    #[comptime] n: usize,
    #[comptime] k: usize,
) {
    let sr = CUBE_POS_Y as usize;
    let k_block = CUBE_POS_X as usize;
    let c = UNIT_POS_X as usize; // 0..32
    let i = k_block * 32usize + c;
    let src = row_src[sr];
    if src == 0xFFFF_FFFFu32 {
        g_s[sr * k + i] = 0.0f32;
        terminate!();
    }
    let expert = tile_slot[sr / 16usize] as usize;
    if expert == 0xFFFF_FFFFusize {
        g_s[sr * k + i] = 0.0f32;
        terminate!();
    }
    let k_blocks = comptime!(k / 32usize);
    let n_tiles = comptime!(n / 8usize);
    let frag = c / 8usize;
    let bi = c % 8usize;
    let word_in_row = bi / 4usize;
    let shift = ((bi % 4usize) * 8usize) as u32;

    let mut acc = 0.0f32;
    for tile in 0usize..n_tiles {
        let group = (expert * n_tiles + tile) * k_blocks + k_block;
        let code_frag_base_u32 = ((group * 4usize + frag) * 64usize) / 4usize;
        #[unroll]
        for row in 0usize..8usize {
            let gy = g_y[sr * n + tile * 8usize + row];
            let exp = scales[group * 8usize + row] as u32;
            let sc = gpu_e8m0_to_f32(exp);
            let w = codes_u32[code_frag_base_u32 + row * 2usize + word_in_row];
            let byte = (w >> shift) & 0xFFu32;
            let weight = gpu_e4m3_byte_to_f32(byte) * sc;
            acc += gy * weight;
        }
    }
    g_s[sr * k + i] = acc;
}

/// Exact analytical backward of `softcapped_swiglu`:
/// `cg = tanh(g/gate_cap)*gate_cap`, `cu = tanh(u/up_cap)*up_cap`, `s = sigmoid(g)`, `out = cg*s*cu`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn softcapped_swiglu_bwd_kernel(
    g: &Array<f32>,
    u: &Array<f32>,
    g_s: &Array<f32>,
    tile_slot: &Array<u32>,
    g_g: &mut Array<f32>,
    g_u: &mut Array<f32>,
    total: usize,
    gate_cap: f32,
    up_cap: f32,
    #[comptime] inter: usize,
) {
    let p = ABSOLUTE_POS as usize;
    if p < total {
        let tile = p / comptime!(inter * 16usize);
        if tile_slot[tile] != 0xFFFF_FFFFu32 {
            let gv = g[p];
            let uv = u[p];
            let gs = g_s[p];
            let tg = Tanh::tanh(gv / gate_cap);
            let cg = tg * gate_cap;
            let dcg = 1.0f32 - tg * tg;
            let tu = Tanh::tanh(uv / up_cap);
            let cu = tu * up_cap;
            let dcu = 1.0f32 - tu * tu;
            let e = Exp::exp(-Abs::abs(gv));
            let mut s = e / (1.0f32 + e);
            if gv >= 0.0f32 {
                s = 1.0f32 / (1.0f32 + e);
            }
            let ds = s * (1.0f32 - s);
            g_g[p] = gs * cu * (dcg * s + cg * ds);
            g_u[p] = gs * (cg * s) * dcu;
        } else {
            g_g[p] = 0.0f32;
            g_u[p] = 0.0f32;
        }
    }
}

/// Register-only in-place MXFP8 E4M3 weight update:
/// `W[e, o, i] -= lr * sum_{r in expert_rows} g_out[r, o] * x[r, i]`
/// re-encoded against the frozen `UE8M0` scale with unbiased E4M3 stochastic rounding.
///
/// One 32-lane warp owns one `(tile = 8 rows, k_block = 32 cols)` of one active expert:
/// `row = lane / 4` (`0..8`), `frag = lane % 4` (`0..4`), owning 8 contiguous E4M3 codes
/// as two `u32` words -> 100% coalesced, zero atomics, zero races across experts/tiles!
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn mxfp8_expert_update_kernel(
    codes_u32: &mut Array<u32>,
    scales: &Array<u8>,
    g_out: &Array<f32>,
    x_bf16: &Array<bf16>,
    row_src: &Array<u32>,
    active_experts: &Array<u32>,
    active_starts: &Array<u32>,
    active_ends: &Array<u32>,
    lr: f32,
    seed: u32,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] stochastic: bool,
) {
    let ae = CUBE_POS_Y as usize;
    let tile_block = CUBE_POS_X as usize;
    let k_blocks = comptime!(k / 32usize);
    let n_tiles = comptime!(n / 8usize);
    let tile = tile_block / k_blocks;
    let k_block = tile_block % k_blocks;

    let expert = active_experts[ae] as usize;
    let r_start = active_starts[ae] as usize;
    let r_end = active_ends[ae] as usize;

    let lane = UNIT_POS_X as usize; // 0..32
    let row = lane / 4usize; // 0..8
    let frag = lane % 4usize; // 0..4
    let o = tile * 8usize + row;
    let i0 = k_block * 32usize + frag * 8usize;

    let mut grad = Array::<f32>::new(8usize);
    #[unroll]
    for j in 0usize..8usize {
        grad[j] = 0.0f32;
    }

    for sr in r_start..r_end {
        if row_src[sr] != 0xFFFF_FFFFu32 {
            let go = g_out[sr * n + o];
            let x_base = sr * k + i0;
            #[unroll]
            for j in 0usize..8usize {
                grad[j] = grad[j] + go * f32::cast_from(x_bf16[x_base + j]);
            }
        }
    }

    let group = (expert * n_tiles + tile) * k_blocks + k_block;
    let exp = scales[group * 8usize + row] as u32;
    if exp == 255u32 {
        terminate!();
    }
    let sc = gpu_e8m0_to_f32(exp);
    let inv_sc = 1.0f32 / sc;

    let word_base = ((group * 4usize + frag) * 64usize) / 4usize + row * 2usize;
    let w0_old = codes_u32[word_base];
    let w1_old = codes_u32[word_base + 1usize];

    let mut w0_new = 0u32;
    #[unroll]
    for j in 0usize..4usize {
        let shift = (j * 8usize) as u32;
        let old_code = (w0_old >> shift) & 0xFFu32;
        let w_old = gpu_e4m3_byte_to_f32(old_code) * sc;
        let w_new = w_old - lr * grad[j];
        let elem_id = ((expert * n + o) * k + (i0 + j)) as u32;
        let new_code = gpu_e4m3_round(w_new * inv_sc, seed, elem_id, stochastic);
        w0_new = w0_new | (new_code << shift);
    }

    let mut w1_new = 0u32;
    #[unroll]
    for j in 0usize..4usize {
        let shift = (j * 8usize) as u32;
        let old_code = (w1_old >> shift) & 0xFFu32;
        let w_old = gpu_e4m3_byte_to_f32(old_code) * sc;
        let w_new = w_old - lr * grad[4usize + j];
        let elem_id = ((expert * n + o) * k + (i0 + 4usize + j)) as u32;
        let new_code = gpu_e4m3_round(w_new * inv_sc, seed, elem_id, stochastic);
        w1_new = w1_new | (new_code << shift);
    }

    codes_u32[word_base] = w0_new;
    codes_u32[word_base + 1usize] = w1_new;
}

/// Diagnostic helper kernel (used strictly by the finite-difference gradient self-check):
/// computes exact unquantized `dL/dW[e, o, i]` for a single `(expert, o, i)` coordinate
/// using the exact same `g_out` and `x_bf16` inputs as `mxfp8_expert_update_kernel`.
#[cube(launch_unchecked, address_type = "dynamic")]
pub(super) fn slice_weight_grad_kernel(
    g_out: &Array<f32>,
    x_bf16: &Array<bf16>,
    row_src: &Array<u32>,
    r_start: u32,
    r_end: u32,
    o0: u32,
    i0: u32,
    out_grad: &mut Array<f32>,
    #[comptime] n: usize,
    #[comptime] k: usize,
) {
    let dr = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let o = o0 as usize + dr;
    if lane < 32usize && o < n {
        let mut acc = 0.0f32;
        for sr in (r_start as usize)..(r_end as usize) {
            if row_src[sr] != 0xFFFF_FFFFu32 {
                acc += g_out[sr * n + o] * f32::cast_from(x_bf16[sr * k + i0 as usize + lane]);
            }
        }
        out_grad[dr * 32usize + lane] = acc;
    }
}

// ── Public Data Types ───────────────────────────────────────────────────────

/// Lightweight Layer-23 intermediates captured from [`MiniSession::append_with_tail_capture`].
pub struct LastLayerCapture {
    pub(super) mn: Tensor<Bk, 2>,
    pub(super) residual: Tensor<Bk, 2>,
    pub(super) pre_conv_hist: Tensor<Bk, 2>,
    pub(super) route: Route,
    pub(super) blocks: Vec<Tensor<Bk, 2>>,
    pub(super) out: Tensor<Bk, 2>,
}

impl LastLayerCapture {
    /// Number of token rows in this captured call.
    pub fn rows(&self) -> usize {
        self.mn.dims()[0]
    }
}

/// Configuration for one online learning step.
#[derive(Clone, Copy, Debug)]
pub struct LearnConfig {
    /// Step size `lr` applied to mean incoming-token NLL gradient on layer 23 MXFP8 codes.
    pub lr: f32,
    /// Use unbiased E4M3 stochastic rounding (`true`) or nearest rounding control (`false`).
    pub stochastic: bool,
    /// Anchor weight for outgoing-distribution KL anchoring (`0.0` disables anchor).
    pub anchor_weight: f32,
    /// Deterministic rounding seed (mixed with the monotonic step counter).
    pub seed: u32,
}

impl Default for LearnConfig {
    fn default() -> Self {
        Self {
            // Sky GB10 calibrated default for Inkling 2 Mini unscaled MXFP8 layer 23.
            lr: 0.05,
            stochastic: true,
            anchor_weight: 1.0,
            seed: 0,
        }
    }
}

/// Exact prequential score of incoming tokens under both learned and frozen layer 23.
#[derive(Clone, Debug)]
pub struct ScoreReport {
    pub n_scored: usize,
    pub mean_nll_learned: f32,
    pub mean_nll_frozen: f32,
    pub per_token_nll_learned: Vec<f32>,
    pub per_token_nll_frozen: Vec<f32>,
}

/// Outcome of one incoming-token learning step.
#[derive(Clone, Debug)]
pub struct LearnStepReport {
    pub step: u64,
    pub n_scored: usize,
    pub active_experts: usize,
    pub mean_nll_before: f32,
    pub mean_nll_frozen: f32,
    pub step_ms: f64,
}

/// Recorded outgoing rows and softcapped reference logits for KL anchoring.
pub struct AnchorState {
    capture: LastLayerCapture,
    rows: Vec<usize>,
    /// Flat `[rows.len(), vocab]` softcapped reference logits captured when the rows were emitted.
    ref_logits: Vec<f32>,
}

impl AnchorState {
    /// Construct an [`AnchorState`] directly from a captured decode/forward pass
    /// and its already-computed softcapped logits (`0` extra `lm_head` passes).
    pub fn from_capture_and_logits(
        capture: LastLayerCapture,
        rows: Vec<usize>,
        ref_logits: Vec<f32>,
        vocab: usize,
    ) -> Result<Self> {
        ensure!(!rows.is_empty(), "AnchorState needs at least one row");
        ensure!(vocab > 0, "AnchorState vocab must be positive");
        let n_rows = capture.rows();
        for &r in &rows {
            ensure!(r < n_rows, "anchor row {r} out of bounds for capture rows {n_rows}");
        }
        ensure!(
            ref_logits.len() == rows.len() * vocab,
            "anchor ref_logits len {} != {} * {vocab}",
            ref_logits.len(),
            rows.len()
        );
        Ok(Self {
            capture,
            rows,
            ref_logits,
        })
    }
}

/// Outcome of one anchor step holding outgoing rows toward their recorded distribution.
#[derive(Clone, Debug)]
pub struct AnchorStepReport {
    pub n_rows: usize,
    pub mean_kl_before: f32,
    pub step_ms: f64,
}

/// One layer-23 expert whose row-major MXFP8 E4M3 codes differ from the frozen base root.
#[derive(Clone, Debug)]
pub struct LearnedMxfp8Expert {
    pub layer: usize,
    pub expert: usize,
    /// Optional updated `[2 * inter, hidden]` `F8_E4M3` codes for `w13_weight`.
    pub w13_codes: Option<Vec<u8>>,
    /// Optional updated `[hidden, inter]` `F8_E4M3` codes for `w2_weight`.
    pub w2_codes: Option<Vec<u8>>,
}

/// Diagnostic probe result for one layer-23 expert coordinate (finite-difference self-check).
#[derive(Clone, Copy, Debug)]
pub struct WeightGradProbe {
    pub proj: &'static str,
    pub expert: usize,
    pub o: usize,
    pub i: usize,
    pub w_old: f32,
    pub w_perturbed: f32,
    pub dw: f32,
    pub analytic_grad: f32,
    pub fd_grad: f32,
    pub loss_base: f32,
    pub loss_perturbed: f32,
}

// ── Per-Session Mutable Layer-23 Tail ───────────────────────────────────────

/// Per-session mutable layer-23 MXFP8 expert bank sharing frozen layers `0..22`,
/// scales, norms, router, and `lm_head` zero-copy with `Arc<MiniModel>`.
pub struct LearnedTail {
    model: Arc<MiniModel>,
    layer: usize,
    bank: Bank,
    fault: FaultCell,
    steps: std::sync::atomic::AtomicU64,
}

impl LearnedTail {
    /// Clone ONLY layer 23's three packed MXFP8 `codes` GPU handles (~972 MiB)
    /// from `model`, sharing every frozen tensor zero-copy.
    pub fn new(model: &Arc<MiniModel>) -> Result<Self> {
        let last = model.post_last_full()?;
        let client = client_of(last.mlp_sconv_weight());
        let bank = last
            .moe_bank()
            .clone_mxfp8_for_learning(&client)
            .with_context(|| format!("clone layer {} MXFP8 codes for LearnedTail", last.layer))?;
        let fault = fault_cell(&last.mlp_sconv_weight().device());
        Ok(Self {
            model: Arc::clone(model),
            layer: last.layer,
            bank,
            fault,
            steps: std::sync::atomic::AtomicU64::new(0),
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn steps(&self) -> u64 {
        self.steps.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn bank(&self) -> &Bank {
        &self.bank
    }

    /// Re-evaluate layer 23 (`bank` -> `mlp_sconv` -> `residual`) on captured `mn`,
    /// returning `(out, updated_conv_hist)` without mutating session caches.
    fn eval_layer23_out_with_hist(
        &self,
        bank: &Bank,
        cap: &LastLayerCapture,
    ) -> Result<(Tensor<Bk, 2>, Tensor<Bk, 2>)> {
        let last = self.model.post_last_full()?;
        let acc = bank.forward_with_route(&cap.mn, &cap.route, &self.fault);
        if let Some(flag) = read_fault(&self.fault) {
            bail!("layer 23 router fault during eval: logit {}", flag - 1);
        }
        let mut hist = cap.pre_conv_hist.clone();
        let out = conv_step_add(
            &mut hist,
            acc,
            last.mlp_sconv_weight(),
            last.conv_scale(),
            Some(cap.residual.clone()),
        );
        Ok((out, hist))
    }

    /// Re-evaluate layer 23 (`bank` -> `mlp_sconv` -> `residual`) on captured `mn`
    /// without mutating session caches.
    fn eval_layer23_out(&self, bank: &Bank, cap: &LastLayerCapture) -> Result<Tensor<Bk, 2>> {
        Ok(self.eval_layer23_out_with_hist(bank, cap)?.0)
    }

    /// Re-evaluate layer 23 on `cap` with the current (updated) `self.bank`,
    /// returning `(updated_mlp_sconv_hist, updated_last_row_logits)` so a live
    /// [`MiniSession`] stays bit-exact with a cold-reloaded session immediately
    /// after an in-place expert update.
    pub(super) fn reeval_last_row_and_conv_hist(
        &self,
        cap: &LastLayerCapture,
    ) -> Result<(Tensor<Bk, 2>, Vec<f32>)> {
        let head = self.model.head_ref()?;
        let (out, hist) = self.eval_layer23_out_with_hist(&self.bank, cap)?;
        let last_row = cap.rows().checked_sub(1).context("empty capture")?;
        let logits = eval_head_logits_subset(head, &cap.blocks, &out, &[last_row])?;
        Ok((hist, logits))
    }

    /// Prequentially score exact incoming target positions inside a captured chunk
    /// (both learned and frozen control BEFORE update), apply one in-place MXFP8
    /// update step, and optionally apply KL anchoring over `anchors`.
    ///
    /// Each `pos` in `target_positions_in_chunk` must satisfy `1 <= pos < chunk_ids.len()`;
    /// row `pos - 1` predicts `chunk_ids[pos]`.
    pub fn score_and_learn_targets(
        &self,
        cap: &LastLayerCapture,
        chunk_ids: &[u32],
        target_positions_in_chunk: &[usize],
        cfg: &LearnConfig,
        anchors: &[AnchorState],
    ) -> Result<(ScoreReport, LearnStepReport, Option<AnchorStepReport>)> {
        ensure!(
            !target_positions_in_chunk.is_empty(),
            "score_and_learn_targets needs at least one target position"
        );
        ensure!(
            cap.rows() == chunk_ids.len(),
            "capture rows {} != chunk_ids len {}",
            cap.rows(),
            chunk_ids.len()
        );
        let mut targets = Vec::with_capacity(target_positions_in_chunk.len());
        for &pos in target_positions_in_chunk {
            ensure!(
                pos >= 1 && pos < chunk_ids.len(),
                "target position {pos} must lie in 1..{}",
                chunk_ids.len()
            );
            targets.push((pos - 1, chunk_ids[pos]));
        }
        let score = self.score_incoming_frozen_and_learned(cap, &targets)?;
        let step = self.learn_incoming(cap, &targets, cfg)?;
        let anchor_report = if cfg.anchor_weight > 0.0 && !anchors.is_empty() {
            let mut total_rows = 0usize;
            let mut weighted_kl = 0.0f64;
            let mut total_ms = 0.0f64;
            for anchor in anchors {
                let rep = self.anchor_step(anchor, cfg)?;
                total_rows += rep.n_rows;
                weighted_kl += f64::from(rep.mean_kl_before) * rep.n_rows as f64;
                total_ms += rep.step_ms;
            }
            Some(AnchorStepReport {
                n_rows: total_rows,
                mean_kl_before: if total_rows > 0 {
                    (weighted_kl / total_rows as f64) as f32
                } else {
                    0.0
                },
                step_ms: total_ms,
            })
        } else {
            None
        };
        Ok((score, step, anchor_report))
    }

    /// Exact prequential incoming-token NLL under BOTH `self` (learned) and `model` (frozen)
    /// over the exact same captured Layer-23 input (`0` recomputation of layers `0..22`).
    pub fn score_incoming_frozen_and_learned(
        &self,
        cap: &LastLayerCapture,
        targets: &[(usize, u32)],
    ) -> Result<ScoreReport> {
        ensure!(!targets.is_empty(), "score_incoming needs at least one target");
        let last = self.model.post_last_full()?;
        let head = self.model.head_ref()?;
        let learned_out = self.eval_layer23_out(&self.bank, cap)?;
        let frozen_out = self.eval_layer23_out(last.moe_bank(), cap)?;
        let nll_l = score_head_only(head, &cap.blocks, &learned_out, targets)?;
        let nll_f = score_head_only(head, &cap.blocks, &frozen_out, targets)?;
        let mean_l = nll_l.iter().sum::<f32>() / nll_l.len() as f32;
        let mean_f = nll_f.iter().sum::<f32>() / nll_f.len() as f32;
        Ok(ScoreReport {
            n_scored: targets.len(),
            mean_nll_learned: mean_l,
            mean_nll_frozen: mean_f,
            per_token_nll_learned: nll_l,
            per_token_nll_frozen: nll_f,
        })
    }

    /// Prequentially score `targets` (both learned & frozen), then take one exact
    /// in-place MXFP8 stochastic-rounding step on layer 23's routed experts (`down`, `gate`, `up`).
    pub fn learn_incoming(
        &self,
        cap: &LastLayerCapture,
        targets: &[(usize, u32)],
        cfg: &LearnConfig,
    ) -> Result<LearnStepReport> {
        let t0 = Instant::now();
        ensure!(!targets.is_empty(), "learn_incoming needs at least one target");
        let last = self.model.post_last_full()?;
        let head = self.model.head_ref()?;

        // Frozen control score on identical layer-23 input (fast ~2 ms).
        let frozen_out = self.eval_layer23_out(last.moe_bank(), cap)?;
        let nll_f = score_head_only(head, &cap.blocks, &frozen_out, targets)?;
        let mean_nll_frozen = nll_f.iter().sum::<f32>() / nll_f.len() as f32;

        // Forward + exact head backward on current learned output.
        let learned_out = self.eval_layer23_out(&self.bank, cap)?;
        let (nll_l, g_out) = head_loss_and_grad_out(head, &cap.blocks, &learned_out, targets)?;
        let mean_nll_before = nll_l.iter().sum::<f32>() / nll_l.len() as f32;

        // Layer-23 conv + MXFP8 experts backward & in-place update.
        let step_idx = self.steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let step_seed = cfg.seed.wrapping_add((step_idx as u32).wrapping_mul(0x9E37_79B9));
        let active_experts = self.apply_layer23_grad(cap, &g_out, cfg.lr, step_seed, cfg.stochastic)?;

        Ok(LearnStepReport {
            step: step_idx + 1,
            n_scored: targets.len(),
            active_experts,
            mean_nll_before,
            mean_nll_frozen,
            step_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Record softcapped logits on outgoing rows `rows` so a later [`Self::anchor_step`]
    /// can hold the updated experts' output distribution close to what was said.
    pub fn record_anchor(&self, cap: LastLayerCapture, rows: &[usize]) -> Result<AnchorState> {
        ensure!(!rows.is_empty(), "record_anchor needs at least one row");
        let head = self.model.head_ref()?;
        let out = self.eval_layer23_out(&self.bank, &cap)?;
        let ref_logits = eval_head_logits_subset(head, &cap.blocks, &out, rows)?;
        Ok(AnchorState {
            capture: cap,
            rows: rows.to_vec(),
            ref_logits,
        })
    }

    /// Re-evaluate the recorded outgoing rows under the *current* (updated) experts,
    /// compute exact `KL(p_ref || p_now)`, and apply an anchor step on layer 23.
    pub fn anchor_step(
        &self,
        anchor: &AnchorState,
        cfg: &LearnConfig,
    ) -> Result<AnchorStepReport> {
        let t0 = Instant::now();
        ensure!(cfg.anchor_weight > 0.0, "anchor_weight must be positive");
        let head = self.model.head_ref()?;
        let out_now = self.eval_layer23_out(&self.bank, &anchor.capture)?;
        let (kls, g_out) = head_kl_and_grad_out(
            head,
            &anchor.capture.blocks,
            &out_now,
            &anchor.rows,
            &anchor.ref_logits,
            cfg.anchor_weight,
        )?;
        let mean_kl_before = kls.iter().sum::<f32>() / kls.len() as f32;
        let step_idx = self.steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let step_seed = cfg.seed.wrapping_add((step_idx as u32).wrapping_mul(0x9E37_79B9));
        self.apply_layer23_grad(&anchor.capture, &g_out, cfg.lr, step_seed, cfg.stochastic)?;
        Ok(AnchorStepReport {
            n_rows: anchor.rows.len(),
            mean_kl_before,
            step_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Evaluate exact `KL(p_ref || p_now)` on a recorded [`AnchorState`] without updating weights.
    pub fn measure_anchor_kl(&self, anchor: &AnchorState) -> Result<f32> {
        let head = self.model.head_ref()?;
        let out_now = self.eval_layer23_out(&self.bank, &anchor.capture)?;
        let (kls, _) = head_kl_and_grad_out(
            head,
            &anchor.capture.blocks,
            &out_now,
            &anchor.rows,
            &anchor.ref_logits,
            1.0,
        )?;
        Ok(kls.iter().sum::<f32>() / kls.len() as f32)
    }

    /// Backprop `g_out` (`[t, H]`) through `mlp_sconv` and MXFP8 routed experts (`down`, `gate`, `up`),
    /// updating the packed MXFP8 codes in place on the GPU. Returns active expert count.
    fn apply_layer23_grad(
        &self,
        cap: &LastLayerCapture,
        g_out: &Tensor<Bk, 2>,
        lr: f32,
        seed: u32,
        stochastic: bool,
    ) -> Result<usize> {
        let last = self.model.post_last_full()?;
        let client = client_of(g_out);
        let [t, h] = g_out.dims();
        let inter = self.bank.inter();
        let kernel = last.mlp_sconv_weight().dims()[1];

        // 1. mlp_sconv backward: g_out -> g_acc
        let g_acc = launch_conv_step_bwd(&client, g_out, last.mlp_sconv_weight(), last.conv_scale(), t, h, kernel);

        // 2. Build MoE routing plan + active expert contiguous row spans (zero races!)
        let plan = self.bank.plan_for_learn(&client, &cap.route, &self.fault);
        if let Some(flag) = read_fault(&self.fault) {
            bail!("layer 23 router fault during backward: logit {}", flag - 1);
        }
        let (active_experts, active_starts, active_ends) = extract_active_expert_spans(&client, &plan)?;
        if active_experts.is_empty() {
            return Ok(0);
        }

        // 3. Recompute active-turn stacked inputs (a_bf16, g_f32, u_f32, s_bf16)
        let m_max = plan.max_tiles * 16;
        let (mn_h, mn_dt) = handle_of_any(cap.mn.clone());
        ensure!(mn_dt == burn::tensor::DType::BF16, "expected BF16 mn");
        let a_bf16 = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan.row_src, t, m_max, h);
        let g_f32 = self.bank.project_mxfp8_pub(&client, self.bank.gate_proj(), &a_bf16, &plan);
        let u_f32 = self.bank.project_mxfp8_pub(&client, self.bank.up_proj(), &a_bf16, &plan);
        let s_bf16 = launch_softcapped_swiglu_bf16(
            &client,
            &g_f32,
            &u_f32,
            &plan.tile_slot,
            m_max,
            inter,
            self.bank.gate_softcap(),
            self.bank.up_softcap(),
        );

        // 4. Weighted scatter transpose: g_acc [t, H] -> g_y [m_max, H]
        let g_y = launch_gather_weighted_grad(&client, &g_acc, &plan.row_src, &plan.row_w, m_max, h);

        // 5. Input gradient through MXFP8 down: g_y [m_max, H] -> g_s [m_max, I]
        let [(gc, gs), (uc, us), (dc, ds)] = self.bank.mxfp8_handles()?;
        let g_s = launch_mxfp8_expert_gin(&client, &g_y, dc, ds, &plan.tile_slot, &plan.row_src, m_max, h, inter);

        // 6. Softcapped SwiGLU backward: (g, u, g_s) -> (g_g, g_u)
        let (g_g, g_u) = launch_softcapped_swiglu_bwd(
            &client,
            &g_f32,
            &u_f32,
            &g_s,
            &plan.tile_slot,
            m_max,
            inter,
            self.bank.gate_softcap(),
            self.bank.up_softcap(),
        );

        // 7. In-place register-only MXFP8 updates on down, gate, up!
        let ae_h = client.create_from_slice(u32::as_bytes(&active_experts));
        let st_h = client.create_from_slice(u32::as_bytes(&active_starts));
        let en_h = client.create_from_slice(u32::as_bytes(&active_ends));
        let n_active = active_experts.len();

        launch_mxfp8_expert_update(
            &client, dc, ds, &g_y, &s_bf16, &plan.row_src, &ae_h, &st_h, &en_h,
            n_active, lr, seed ^ 0xD00D_0001, h, inter, stochastic,
        );
        launch_mxfp8_expert_update(
            &client, gc, gs, &g_g, &a_bf16, &plan.row_src, &ae_h, &st_h, &en_h,
            n_active, lr, seed ^ 0x6A7E_0002, inter, h, stochastic,
        );
        launch_mxfp8_expert_update(
            &client, uc, us, &g_u, &a_bf16, &plan.row_src, &ae_h, &st_h, &en_h,
            n_active, lr, seed ^ 0x0000_0003, inter, h, stochastic,
        );
        Ok(n_active)
    }

    /// Finite-difference gradient self-check on a single real layer-23 MXFP8 weight
    /// (plumbing check only — verifies the entire backward chain `head -> norm -> residual ->
    /// conv -> scatter -> MXFP8 gin -> softcapped_swiglu -> grad` against perturbed forward!).
    pub fn finite_diff_probe_weight(
        &self,
        cap: &LastLayerCapture,
        targets: &[(usize, u32)],
        proj_idx: usize, // 0=gate, 1=up, 2=down
        o: usize,
        i: usize,
    ) -> Result<WeightGradProbe> {
        ensure!(proj_idx < 3, "proj_idx must be 0(gate), 1(up), or 2(down)");
        let last = self.model.post_last_full()?;
        let head = self.model.head_ref()?;
        let client = client_of(&cap.mn);
        let [t, h] = cap.mn.dims();
        let inter = self.bank.inter();
        let kernel = last.mlp_sconv_weight().dims()[1];

        let plan = self.bank.plan_for_learn(&client, &cap.route, &self.fault);
        let (active_experts, active_starts, active_ends) = extract_active_expert_spans(&client, &plan)?;
        ensure!(!active_experts.is_empty(), "no active experts in capture");
        let expert = active_experts[0] as usize;
        let r_start = active_starts[0];
        let r_end = active_ends[0];

        // 1. Compute base loss & analytical gradient
        let out_base = self.eval_layer23_out(&self.bank, cap)?;
        let (nll_base, g_out) = head_loss_and_grad_out(head, &cap.blocks, &out_base, targets)?;
        let loss_base = nll_base.iter().sum::<f32>() / nll_base.len() as f32;

        let g_acc = launch_conv_step_bwd(&client, &g_out, last.mlp_sconv_weight(), last.conv_scale(), t, h, kernel);
        let m_max = plan.max_tiles * 16;
        let (mn_h, _) = handle_of_any(cap.mn.clone());
        let a_bf16 = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan.row_src, t, m_max, h);
        let g_f32 = self.bank.project_mxfp8_pub(&client, self.bank.gate_proj(), &a_bf16, &plan);
        let u_f32 = self.bank.project_mxfp8_pub(&client, self.bank.up_proj(), &a_bf16, &plan);
        let s_bf16 = launch_softcapped_swiglu_bf16(
            &client, &g_f32, &u_f32, &plan.tile_slot, m_max, inter,
            self.bank.gate_softcap(), self.bank.up_softcap(),
        );
        let g_y = launch_gather_weighted_grad(&client, &g_acc, &plan.row_src, &plan.row_w, m_max, h);
        let [(gc, gs), (uc, us), (dc, ds)] = self.bank.mxfp8_handles()?;
        let g_s = launch_mxfp8_expert_gin(&client, &g_y, dc, ds, &plan.tile_slot, &plan.row_src, m_max, h, inter);
        let (g_g, g_u) = launch_softcapped_swiglu_bwd(
            &client, &g_f32, &u_f32, &g_s, &plan.tile_slot, m_max, inter,
            self.bank.gate_softcap(), self.bank.up_softcap(),
        );

        let (proj_name, codes_h, scales_h, go_h, x_h, n, k) = match proj_idx {
            0 => ("gate", gc, gs, &g_g, &a_bf16, inter, h),
            1 => ("up", uc, us, &g_u, &a_bf16, inter, h),
            _ => ("down", dc, ds, &g_y, &s_bf16, h, inter),
        };
        ensure!(o < n && i < k, "coord ({o}, {i}) out of bounds ({n}, {k})");

        // Directional finite-difference check over 512 output rows x 32 cols = 16,384 weights
        // of active expert `expert` (clears BF16 logit + MXFP8 activation quantization ULP
        // cleanly while staying deep inside the linear regime!).
        let block = i / 32;
        let i0 = block * 32;
        let o0 = (o / 8) * 8;
        let n_rows_probe = 512usize.min(n - o0);
        let out_g = client.empty(n_rows_probe * 32 * 4);
        unsafe {
            slice_weight_grad_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(n_rows_probe as u32, 1, 1),
                CubeDim::new_1d(32),
                AddressType::from_len(m_max * n.max(k)),
                ArrayArg::from_raw_parts(go_h.clone(), m_max * n),
                ArrayArg::from_raw_parts(x_h.clone(), m_max * k),
                ArrayArg::from_raw_parts(plan.row_src.clone(), m_max),
                r_start,
                r_end,
                o0 as u32,
                i0 as u32,
                ArrayArg::from_raw_parts(out_g.clone(), n_rows_probe * 32),
                n,
                k,
            );
        }
        let gb = client.read_one(out_g).map_err(|e| anyhow!("read grad: {e:?}"))?;
        let grads: Vec<f32> = gb
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        let mut codes_bytes = client
            .read_one(codes_h.clone())
            .map_err(|e| anyhow!("read codes: {e:?}"))?;
        let scales_bytes = client
            .read_one(scales_h.clone())
            .map_err(|e| anyhow!("read scales: {e:?}"))?;

        let mut cb_pos = codes_bytes.clone();
        let mut cb_neg = codes_bytes;
        let mut expected_dl = 0.0f64;
        let mut norm_dw2 = 0.0f64;
        for dr in 0..n_rows_probe {
            let oo = o0 + dr;
            let tile = oo / 8;
            let row = oo % 8;
            let group = (expert * (n / 8) + tile) * (k / 32) + block;
            let exp = scales_bytes[group * 8 + row];
            let sc = super::experts::e8m0_to_f32(exp);
            for c in 0..32usize {
                let g_val = grads[dr * 32 + c];
                let frag = c / 8;
                let bi = c % 8;
                let byte_idx = (group * 4 + frag) * 64 + row * 8 + bi;
                let q_old = e4m3_byte_to_f32(cb_pos[byte_idx]);
                let dir = if g_val >= 0.0 { 1.0f32 } else { -1.0f32 };
                // Centered linear-regime E4M3 step (cancels 2nd-order curvature identically!)
                let step_q = (q_old.abs() * 0.20).max(0.05);
                let c_pos = e4m3_round_cpu(q_old + dir * step_q, 0.5, false);
                let c_neg = e4m3_round_cpu(q_old - dir * step_q, 0.5, false);
                cb_pos[byte_idx] = c_pos;
                cb_neg[byte_idx] = c_neg;
                let dw_c = 0.5 * ((e4m3_byte_to_f32(c_pos) - e4m3_byte_to_f32(c_neg)) * sc) as f64;
                expected_dl += (g_val as f64) * dw_c;
                norm_dw2 += dw_c * dw_c;
            }
        }
        let dw_norm = norm_dw2.sqrt() as f32;

        let eval_loss = |cb: &[u8]| -> Result<f32> {
            let pert_codes_h = client.create_from_slice(cb);
            let pert_bank = self.bank_with_replaced_codes(proj_idx, pert_codes_h)?;
            let out_pert = self.eval_layer23_out(&pert_bank, cap)?;
            let nll_pert = score_head_only(head, &cap.blocks, &out_pert, targets)?;
            Ok(nll_pert.iter().sum::<f32>() / nll_pert.len() as f32)
        };
        let loss_pos = eval_loss(&cb_pos)?;
        let loss_neg = eval_loss(&cb_neg)?;
        let loss_perturbed = loss_pos;
        let actual_dl = 0.5 * (loss_pos - loss_neg);

        Ok(WeightGradProbe {
            proj: proj_name,
            expert,
            o,
            i: i0,
            w_old: 0.0,
            w_perturbed: dw_norm,
            dw: dw_norm,
            analytic_grad: expected_dl as f32,
            fd_grad: actual_dl,
            loss_base,
            loss_perturbed,
        })
    }

    fn bank_with_replaced_codes(&self, proj_idx: usize, new_codes: Handle) -> Result<Bank> {
        let client = client_of(self.model.post_last_full()?.mlp_sconv_weight());
        let mut cloned = self.bank.clone_mxfp8_for_learning(&client)?;
        let target = match proj_idx {
            0 => &mut cloned.gate_proj_mut().stack,
            1 => &mut cloned.up_proj_mut().stack,
            _ => &mut cloned.down_proj_mut().stack,
        };
        match target {
            super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_codes,
            _ => bail!("expected Stack::Mxfp8"),
        }
        Ok(cloned)
    }

    /// Download layer 23's packed MXFP8 codes, compare byte-for-byte against
    /// `self.model`'s actual loaded layer-23 `Bank` (which already includes any
    /// `open_with_expert_overrides`), and unpack ONLY the experts whose bytes moved.
    pub fn export_changed_experts(&self) -> Result<Vec<LearnedMxfp8Expert>> {
        let last = self.model.post_last_full()?;
        let client = client_of(last.mlp_sconv_weight());
        let [(gc, _), (uc, _), (dc, _)] = self.bank.mxfp8_handles()?;
        let [(bgc, _), (buc, _), (bdc, _)] = last.moe_bank().mxfp8_handles()?;
        let g_bytes = client.read_one(gc.clone()).map_err(|e| anyhow!("read gate: {e:?}"))?;
        let u_bytes = client.read_one(uc.clone()).map_err(|e| anyhow!("read up: {e:?}"))?;
        let d_bytes = client.read_one(dc.clone()).map_err(|e| anyhow!("read down: {e:?}"))?;
        let bg_bytes = client.read_one(bgc.clone()).map_err(|e| anyhow!("read base gate: {e:?}"))?;
        let bu_bytes = client.read_one(buc.clone()).map_err(|e| anyhow!("read base up: {e:?}"))?;
        let bd_bytes = client.read_one(bdc.clone()).map_err(|e| anyhow!("read base down: {e:?}"))?;

        let experts = self.bank.experts();
        let h = self.bank.hidden();
        let inter = self.bank.inter();
        let per13 = 2 * inter * h;
        let per2 = h * inter;
        let g_per = g_bytes.len() / experts;
        let u_per = u_bytes.len() / experts;
        let d_per = d_bytes.len() / experts;

        let mut changed = Vec::new();
        for e in 0..experts {
            let g_moved = g_bytes[e * g_per..(e + 1) * g_per] != bg_bytes[e * g_per..(e + 1) * g_per];
            let u_moved = u_bytes[e * u_per..(e + 1) * u_per] != bu_bytes[e * u_per..(e + 1) * u_per];
            let d_moved = d_bytes[e * d_per..(e + 1) * d_per] != bd_bytes[e * d_per..(e + 1) * d_per];

            let w13_codes = if g_moved || u_moved {
                let mut w13_rebuilt = vec![0u8; per13];
                unpack_expert(&g_bytes, e, inter, h, 0, 2, &mut w13_rebuilt);
                unpack_expert(&u_bytes, e, inter, h, 1, 2, &mut w13_rebuilt);
                Some(w13_rebuilt)
            } else {
                None
            };

            let w2_codes = if d_moved {
                let mut w2_rebuilt = vec![0u8; per2];
                unpack_expert(&d_bytes, e, h, inter, 0, 1, &mut w2_rebuilt);
                Some(w2_rebuilt)
            } else {
                None
            };

            if w13_codes.is_some() || w2_codes.is_some() {
                changed.push(LearnedMxfp8Expert {
                    layer: self.layer,
                    expert: e,
                    w13_codes,
                    w2_codes,
                });
            }
        }
        Ok(changed)
    }

    /// Upload persisted per-expert row-major E4M3 overrides directly into this
    /// session's mutable Layer-23 [`Bank`] GPU handles (`< 50 ms`, zero re-open
    /// of the shared base [`MiniModel`]). Returns the count of applied leaves.
    pub fn load_expert_overrides(&mut self, overrides: &[LearnedMxfp8Expert]) -> Result<usize> {
        if overrides.is_empty() {
            return Ok(0);
        }
        let last = self.model.post_last_full()?;
        let client = client_of(last.mlp_sconv_weight());
        let experts = self.bank.experts();
        let h = self.bank.hidden();
        let inter = self.bank.inter();
        let per13 = 2 * inter * h;
        let per2 = h * inter;

        let mut need_w13 = false;
        let mut need_w2 = false;
        for exp in overrides {
            ensure!(
                exp.layer == self.layer,
                "learned expert override layer {} != tail layer {}",
                exp.layer,
                self.layer
            );
            ensure!(
                exp.expert < experts,
                "learned expert override index {} out of range 0..{experts}",
                exp.expert
            );
            if let Some(b) = &exp.w13_codes {
                ensure!(
                    b.len() == per13,
                    "expert {} w13_codes len {} != {per13}",
                    exp.expert,
                    b.len()
                );
                need_w13 = true;
            }
            if let Some(b) = &exp.w2_codes {
                ensure!(
                    b.len() == per2,
                    "expert {} w2_codes len {} != {per2}",
                    exp.expert,
                    b.len()
                );
                need_w2 = true;
            }
        }

        let (gc, uc, dc) = {
            let [(gc, _), (uc, _), (dc, _)] = self.bank.mxfp8_handles()?;
            (gc.clone(), uc.clone(), dc.clone())
        };
        let mut applied = 0usize;
        if need_w13 {
            let mut g_bytes = client.read_one(gc.clone()).map_err(|e| anyhow!("read gate: {e:?}"))?;
            let mut u_bytes = client.read_one(uc.clone()).map_err(|e| anyhow!("read up: {e:?}"))?;
            for exp in overrides {
                if let Some(w13) = &exp.w13_codes {
                    pack_expert_into(w13, exp.expert, inter, h, 0, 2, &mut g_bytes);
                    pack_expert_into(w13, exp.expert, inter, h, 1, 2, &mut u_bytes);
                    applied += 1;
                }
            }
            let new_g = client.create_from_slice(&g_bytes);
            let new_u = client.create_from_slice(&u_bytes);
            match &mut self.bank.gate_proj_mut().stack {
                super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_g,
                _ => bail!("expected gate Stack::Mxfp8"),
            }
            match &mut self.bank.up_proj_mut().stack {
                super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_u,
                _ => bail!("expected up Stack::Mxfp8"),
            }
        }
        if need_w2 {
            let mut d_bytes = client.read_one(dc.clone()).map_err(|e| anyhow!("read down: {e:?}"))?;
            for exp in overrides {
                if let Some(w2) = &exp.w2_codes {
                    pack_expert_into(w2, exp.expert, h, inter, 0, 1, &mut d_bytes);
                    applied += 1;
                }
            }
            let new_d = client.create_from_slice(&d_bytes);
            match &mut self.bank.down_proj_mut().stack {
                super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_d,
                _ => bail!("expected down Stack::Mxfp8"),
            }
        }
        Ok(applied)
    }
}

// ── Per-Expert Pile Export & Reload (Standard `Leaf` + `MiniRoot` DAG) ──────

/// Metadata describing one published learned Mini root (reusing `version::attrs::*`).
#[derive(Clone, Debug)]
pub struct MiniVersionMeta {
    pub name: String,
    pub lr: f64,
    pub anchor: Option<f64>,
    pub seed: u64,
    pub steps: u64,
    pub learned_span: String,
    pub explanation: String,
    pub code_revision: String,
}

/// Build a [`Fragment`] containing ONLY the changed per-expert `Leaf` entities and
/// a new `MiniRoot` DAG node (`attrs::parent` -> `base.root()`, inheriting every
/// unchanged member, drafter, manifest, tokenizer, config, chat template, and document).
pub fn build_learned_mini_root_fragment(
    blobs: &mut impl BlobStorePut,
    base: &MiniRoot,
    changed: &[LearnedMxfp8Expert],
    hidden: usize,
    inter: usize,
    meta: &MiniVersionMeta,
) -> Result<(Id, Fragment, usize)> {
    let mut frag = Fragment::default();
    let mut new_leaves: HashMap<String, Id> = HashMap::new();
    let mut replaced = 0usize;

    for exp in changed {
        if let Some(bytes) = &exp.w13_codes {
            let name = format!(
                "model.llm.layers.{}.mlp.experts.{}.w13_weight",
                exp.layer, exp.expert
            );
            let leaf_frag = put_leaf(
                blobs,
                Elem::E4m3,
                &[(2 * inter) as u64, hidden as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w13 leaf root")?;
            frag += leaf_frag;
            let path_h = blobs.put::<blobencodings::UTF8String, _>(name.clone())?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            let member_id = member.root().context("w13 member root")?;
            frag += member;
            new_leaves.insert(name, member_id);
            replaced += 1;
        }
        if let Some(bytes) = &exp.w2_codes {
            let name = format!(
                "model.llm.layers.{}.mlp.experts.{}.w2_weight",
                exp.layer, exp.expert
            );
            let leaf_frag = put_leaf(
                blobs,
                Elem::E4m3,
                &[hidden as u64, inter as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w2 leaf root")?;
            frag += leaf_frag;
            let path_h = blobs.put::<blobencodings::UTF8String, _>(name.clone())?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            let member_id = member.root().context("w2 member root")?;
            frag += member;
            new_leaves.insert(name, member_id);
            replaced += 1;
        }
    }

    // Collect existing member IDs from base root, replacing any previously-overridden member
    // whose path is in `new_leaves`.
    let base_root = base.root();
    let facts = base.facts();
    let mut members: Vec<Id> = Vec::new();
    for (member_id,) in find!(
        (member_id: Id),
        pattern!(facts, [{ base_root @ attrs::member: ?member_id }])
    ) {
        let mut superseded = false;
        for (path_h,) in find!(
            (path_h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>),
            pattern!(facts, [{ member_id @ attrs::safetensor_path: ?path_h }])
        ) {
            if let Ok(name) = base.store().get::<anybytes::View<str>, _>(path_h) {
                if new_leaves.contains_key(&*name) {
                    superseded = true;
                    break;
                }
            }
        }
        if !superseded {
            members.push(member_id);
        }
    }
    members.extend(new_leaves.values().copied());
    members.sort();
    members.dedup();

    let name_h = blobs.put::<blobencodings::UTF8String, _>(meta.name.clone())?;
    let quant_h = blobs.put::<blobencodings::UTF8String, _>(crate::persist::QUANTIZATION_NATIVE.to_owned())?;
    let span_h = blobs.put::<blobencodings::UTF8String, _>(meta.learned_span.clone())?;
    let expl_h = blobs.put::<blobencodings::UTF8String, _>(meta.explanation.clone())?;
    let rev_h = blobs.put::<blobencodings::UTF8String, _>(meta.code_revision.clone())?;
    let chat_h = blobs.put::<blobencodings::UTF8String, _>(base.chat_template()?)?;

    let root_ent = entity! { _ @
        metadata::name: name_h,
        attrs::quantization: quant_h,
        attrs::parent: base_root,
        attrs::member*: members.iter().copied(),
        crate::tokenizer::attrs::tokenizer: base.tokenizer_root(),
        attrs::config: base.config_root(),
        attrs::chat_template: chat_h,
        ver_attrs::learn_lr: meta.lr,
        ver_attrs::learn_anchor?: meta.anchor,
        ver_attrs::learn_seed: meta.seed as u128,
        ver_attrs::learn_steps: meta.steps as u128,
        ver_attrs::learned_span: span_h,
        ver_attrs::explanation: expl_h,
        ver_attrs::code_revision: rev_h,
    };
    let new_root = root_ent.root().context("learned mini root id")?;
    frag += root_ent;

    // Re-attach existing model_root asset labels (drafter, manifest, documents) to new_root.
    for (asset, asset_name) in find!(
        (asset: Id, asset_name: Inline<inlineencodings::Handle<blobencodings::UTF8String>>),
        pattern!(facts, [{ ?asset @ attrs::model_root: base_root, metadata::name: ?asset_name }])
    ) {
        let mut eid = ExclusiveId::force(asset);
        frag += entity! { &eid @ attrs::model_root: new_root, metadata::name: asset_name };
        let _ = &mut eid;
    }

    Ok((new_root, frag, replaced))
}

/// Publish ONLY the changed per-expert [`Leaf`] entities into a standalone scratch pile
/// (used for read-only-live-pile verification without copying 18 GiB of frozen base weights).
pub fn publish_expert_overrides_to_scratch_pile(
    scratch_pile: &Path,
    base_root: Id,
    changed: &[LearnedMxfp8Expert],
    hidden: usize,
    inter: usize,
    meta: &MiniVersionMeta,
) -> Result<(CollectionHandle, Id, usize)> {
    let mut pile = Pile::open(scratch_pile)
        .with_context(|| format!("open scratch pile {scratch_pile:?}"))?;
    pile.refresh()
        .map_err(|e| anyhow!("refresh scratch pile {scratch_pile:?}: {e:?}"))?;
    let signer = ed25519_dalek::SigningKey::from_bytes(&[0x5Au8; 32]);
    let handle = crate::model_collection::model_collection_or_create(&mut pile, &signer)?.handle();
    let mut frag = Fragment::empty();
    let mut members: Vec<Id> = Vec::new();
    let mut count = 0usize;

    for exp in changed {
        if let Some(bytes) = &exp.w13_codes {
            let name = format!(
                "model.llm.layers.{}.mlp.experts.{}.w13_weight",
                exp.layer, exp.expert
            );
            let leaf_frag = put_leaf(
                &mut pile,
                Elem::E4m3,
                &[(2 * inter) as u64, hidden as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w13 leaf root")?;
            frag += leaf_frag;
            let path_h = pile.put::<blobencodings::UTF8String, _>(name)?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            members.push(member.root().context("w13 member root")?);
            frag += member;
            count += 1;
        }
        if let Some(bytes) = &exp.w2_codes {
            let name = format!(
                "model.llm.layers.{}.mlp.experts.{}.w2_weight",
                exp.layer, exp.expert
            );
            let leaf_frag = put_leaf(
                &mut pile,
                Elem::E4m3,
                &[hidden as u64, inter as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w2 leaf root")?;
            frag += leaf_frag;
            let path_h = pile.put::<blobencodings::UTF8String, _>(name)?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            members.push(member.root().context("w2 member root")?);
            frag += member;
            count += 1;
        }
    }

    let name_h = pile.put::<blobencodings::UTF8String, _>(meta.name.clone())?;
    let span_h = pile.put::<blobencodings::UTF8String, _>(meta.learned_span.clone())?;
    let expl_h = pile.put::<blobencodings::UTF8String, _>(meta.explanation.clone())?;
    let rev_h = pile.put::<blobencodings::UTF8String, _>(meta.code_revision.clone())?;
    let root_ent = entity! { _ @
        metadata::name: name_h,
        attrs::parent: base_root,
        attrs::member*: members.iter().copied(),
        ver_attrs::learn_lr: meta.lr,
        ver_attrs::learn_anchor?: meta.anchor,
        ver_attrs::learn_seed: meta.seed as u128,
        ver_attrs::learn_steps: meta.steps as u128,
        ver_attrs::learned_span: span_h,
        ver_attrs::explanation: expl_h,
        ver_attrs::code_revision: rev_h,
    };
    let overlay_root = root_ent.root().context("overlay root")?;
    frag += root_ent;

    crate::model_collection::publish_model_fragment(&mut pile, &signer, frag)?;
    pile.close()
        .map_err(|e| anyhow!("close scratch pile {scratch_pile:?}: {e:?}"))?;
    Ok((handle, overlay_root, count))
}

/// Load sparse per-expert [`Leaf`] overrides from a scratch pile written by
/// [`publish_expert_overrides_to_scratch_pile`].
pub fn load_expert_overrides_from_pile(
    scratch_pile: &Path,
    collection: CollectionHandle,
    overlay_root: Id,
) -> Result<HashMap<String, Leaf>> {
    let store = crate::persist::read_model_pile_snapshot_read_only(scratch_pile)?;
    let opened = crate::model_collection::open_model_collection(&store, collection)?;
    let snapshot = crate::model_collection::snapshot_model_collection_for(&store, opened)?;
    let facts = snapshot.facts();
    let mut map = HashMap::new();
    for (path_h, weight_id) in find!(
        (path_h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>, weight_id: Id),
        pattern!(facts, [
            { overlay_root @ attrs::member: _?m },
            { _?m @ attrs::safetensor_path: ?path_h, attrs::weight: ?weight_id }
        ])
    ) {
        let name: anybytes::View<str> = store
            .get(path_h)
            .map_err(|e| anyhow!("override path: {e}"))?;
        let leaf = crate::leaf::resolve(facts, &store, weight_id)?
            .ok_or_else(|| anyhow!("missing leaf payload for {}", &*name))?;
        map.insert(name.to_string(), leaf);
    }
    Ok(map)
}

/// Parse a per-expert leaf tensor path `model.llm.layers.<L>.mlp.experts.<E>.{w13,w2}_weight`.
fn parse_expert_override_path(name: &str) -> Option<(usize, usize, bool)> {
    let rest = name.strip_prefix("model.llm.layers.")?;
    let (layer_s, rest) = rest.split_once(".mlp.experts.")?;
    let layer: usize = layer_s.parse().ok()?;
    let (exp_s, suffix) = rest.split_once('.')?;
    let expert: usize = exp_s.parse().ok()?;
    match suffix {
        "w13_weight" => Some((layer, expert, true)),
        "w2_weight" => Some((layer, expert, false)),
        _ => None,
    }
}

/// Build a self-contained [`Fragment`] holding ONLY the changed per-expert `Elem::E4m3`
/// [`Leaf`] members attached to a new `MiniRoot` child (`attrs::parent: base_root`,
/// `ver_attrs::*`), suitable for committing directly into any TribleSpace collection via
/// `Storage::with_authored` (no sidecar files, no copying the 18 GiB base root).
pub fn build_resident_override_fragment(
    blobs: &mut impl BlobStorePut,
    base_root: Id,
    changed: &[LearnedMxfp8Expert],
    hidden: usize,
    inter: usize,
    meta: &MiniVersionMeta,
) -> Result<(Id, Fragment, usize)> {
    let mut frag = Fragment::empty();
    let mut members: Vec<Id> = Vec::new();
    let mut count = 0usize;
    for exp in changed {
        if let Some(bytes) = &exp.w13_codes {
            let name = format!(
                "model.llm.layers.{}.mlp.experts.{}.w13_weight",
                exp.layer, exp.expert
            );
            let leaf_frag = put_leaf(
                blobs,
                Elem::E4m3,
                &[(2 * inter) as u64, hidden as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w13 leaf root")?;
            frag += leaf_frag;
            let path_h = blobs.put::<blobencodings::UTF8String, _>(name)?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            members.push(member.root().context("w13 member root")?);
            frag += member;
            count += 1;
        }
        if let Some(bytes) = &exp.w2_codes {
            let name = format!(
                "model.llm.layers.{}.mlp.experts.{}.w2_weight",
                exp.layer, exp.expert
            );
            let leaf_frag = put_leaf(
                blobs,
                Elem::E4m3,
                &[hidden as u64, inter as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w2 leaf root")?;
            frag += leaf_frag;
            let path_h = blobs.put::<blobencodings::UTF8String, _>(name)?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            members.push(member.root().context("w2 member root")?);
            frag += member;
            count += 1;
        }
    }
    let name_h = blobs.put::<blobencodings::UTF8String, _>(meta.name.clone())?;
    let span_h = blobs.put::<blobencodings::UTF8String, _>(meta.learned_span.clone())?;
    let expl_h = blobs.put::<blobencodings::UTF8String, _>(meta.explanation.clone())?;
    let rev_h = blobs.put::<blobencodings::UTF8String, _>(meta.code_revision.clone())?;
    let root_ent = entity! { _ @
        metadata::name: name_h,
        attrs::parent: base_root,
        attrs::member*: members.iter().copied(),
        ver_attrs::learn_lr: meta.lr,
        ver_attrs::learn_anchor?: meta.anchor,
        ver_attrs::learn_seed: meta.seed as u128,
        ver_attrs::learn_steps: meta.steps as u128,
        ver_attrs::learned_span: span_h,
        ver_attrs::explanation: expl_h,
        ver_attrs::code_revision: rev_h,
    };
    let ov_root = root_ent.root().context("resident override root id")?;
    frag += root_ent;
    Ok((ov_root, frag, count))
}

/// Query a TribleSpace graph for the newest persisted resident override root under
/// `attrs::parent == base_root` matching `persona` (`ver_attrs::learned_span` starts
/// with `persona:<persona>;` or equals `persona:<persona>`), ordering by highest
/// `ver_attrs::learn_steps` (tie-break by root `Id`), and return
/// `Some((override_root_id, total_steps, experts))`.
pub fn load_latest_resident_expert_overrides<F: TriblePattern>(
    facts: &F,
    store: &impl BlobStoreGet,
    base_root: Id,
    persona: &str,
) -> Result<Option<(Id, u64, Vec<LearnedMxfp8Expert>)>> {
    let prefix = format!("persona:{persona};");
    let exact = format!("persona:{persona}");
    let mut best: Option<(u64, Id)> = None;
    for (ov_root, steps, span_h) in find!(
        (
            ov_root: Id,
            steps: u128,
            span_h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>
        ),
        pattern!(facts, [{
            ?ov_root @
            attrs::parent: base_root,
            ver_attrs::learn_steps: ?steps,
            ver_attrs::learned_span: ?span_h,
        }])
    ) {
        let Ok(span) = store.get::<anybytes::View<str>, _>(span_h) else {
            continue;
        };
        if &*span != exact && !span.starts_with(&prefix) {
            continue;
        }
        let steps_u64 = u64::try_from(steps).unwrap_or(u64::MAX);
        if best.is_none_or(|(b_steps, b_id)| (steps_u64, ov_root) > (b_steps, b_id)) {
            best = Some((steps_u64, ov_root));
        }
    }
    let Some((steps, ov_root)) = best else {
        return Ok(None);
    };

    let mut by_key: std::collections::BTreeMap<(usize, usize), (Option<Vec<u8>>, Option<Vec<u8>>)> =
        std::collections::BTreeMap::new();
    for (path_h, weight_id) in find!(
        (
            path_h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>,
            weight_id: Id
        ),
        pattern!(facts, [
            { ov_root @ attrs::member: _?member },
            { _?member @ attrs::safetensor_path: ?path_h, attrs::weight: ?weight_id }
        ])
    ) {
        let name: anybytes::View<str> = store
            .get(path_h)
            .map_err(|e| anyhow!("read override member path: {e:?}"))?;
        let Some((layer, expert, is_w13)) = parse_expert_override_path(&name) else {
            continue;
        };
        let leaf = crate::leaf::resolve(facts, store, weight_id)?
            .ok_or_else(|| anyhow!("missing leaf payload for {}", &*name))?;
        let entry = by_key.entry((layer, expert)).or_default();
        if is_w13 {
            entry.0 = Some(leaf.payload().to_vec());
        } else {
            entry.1 = Some(leaf.payload().to_vec());
        }
    }
    let experts = by_key
        .into_iter()
        .map(|((layer, expert), (w13_codes, w2_codes))| LearnedMxfp8Expert {
            layer,
            expert,
            w13_codes,
            w2_codes,
        })
        .collect();
    Ok(Some((ov_root, steps, experts)))
}

// ── Internal Head Forward/Backward & Kernel Launchers ───────────────────────

struct HeadIntermediates {
    /// `[t, n, h]` unweighted-RMS-normed block states (slot `n - 1` is `out`).
    normed_states: Tensor<Bk, 3>,
    /// `[t, n, 1]` softmax block-attention weights.
    weights: Tensor<Bk, 3>,
    /// `[t, h]` weighted sum of normed block states (`selected`).
    selected: Tensor<Bk, 2>,
    /// `[t, h]` final-normed BF16 input to `unembed`.
    normed: Tensor<Bk, 2>,
}

fn head_forward_intermediates(
    head: &DeviceHead,
    blocks: &[Tensor<Bk, 2>],
    out: &Tensor<Bk, 2>,
) -> HeadIntermediates {
    let [rows, h] = out.dims();
    let mut states: Vec<Tensor<Bk, 2>> = blocks.to_vec();
    states.push(out.clone());
    let x = Tensor::stack::<3>(states, 1);
    let ms = x.clone().powf_scalar(2.0).mean_dim(2);
    let normed_states = x / ms.add_scalar(RESIDUAL_EPS).sqrt();
    let scores = (normed_states.clone() * head.query.clone().reshape([1, 1, h])).sum_dim(2)
        * (h as f32).powf(-0.5);
    let weights = softmax(scores, 1);
    let selected = (normed_states.clone() * weights.clone())
        .sum_dim(1)
        .reshape([rows, h]);
    let normed = rms_norm_bf16(selected.clone(), head.gain.clone(), head.eps);
    HeadIntermediates {
        normed_states,
        weights,
        selected,
        normed,
    }
}

/// Exact `rms_norm` backward over `[rows, h]` with optional `gain`.
fn rms_norm_backward_f32(
    x: &Tensor<Bk, 2>,
    gain: Option<&Tensor<Bk, 1>>,
    eps: f64,
    g_y: &Tensor<Bk, 2>,
) -> Tensor<Bk, 2> {
    let [_, h] = x.dims();
    let ms = x.clone().powf_scalar(2.0).mean_dim(1); // [rows, 1]
    let inv_rms = ms.add_scalar(eps).sqrt().recip(); // [rows, 1]
    let x_hat = x.clone() * inv_rms.clone();
    let g_hat = match gain {
        Some(g) => g_y.clone() * g.clone().reshape([1, h]),
        None => g_y.clone(),
    };
    let dot = (g_hat.clone() * x_hat.clone()).mean_dim(1); // [rows, 1]
    (g_hat - x_hat * dot) * inv_rms
}

/// Exact analytical backward through `DeviceHead::normed` (`final_norm` + `one_query_residual`)
/// wrt the last slot `partial = out`.
fn head_norm_and_residual_backward(
    head: &DeviceHead,
    inter: &HeadIntermediates,
    out: &Tensor<Bk, 2>,
    g_normed: &Tensor<Bk, 2>,
) -> Tensor<Bk, 2> {
    let [rows, n, h] = inter.normed_states.dims();
    // 1. Backprop through final learned RMSNorm
    let g_sel = rms_norm_backward_f32(&inter.selected, Some(&head.gain), head.eps, g_normed);

    // 2. Backprop through one-query block attention wrt slot `last = n - 1`
    let u_last = inter
        .normed_states
        .clone()
        .slice([0..rows, n - 1..n, 0..h])
        .reshape([rows, h]);
    let w_last = inter
        .weights
        .clone()
        .slice([0..rows, n - 1..n, 0..1])
        .reshape([rows, 1]);
    let d_score = w_last.clone() * (g_sel.clone() * (u_last - inter.selected.clone())).sum_dim(1);
    let scale = (h as f32).powf(-0.5);
    let g_u_last = w_last * g_sel + (d_score * scale) * head.query.clone().reshape([1, h]);

    // 3. Backprop through unweighted RMSNorm on `out` (RESIDUAL_EPS)
    rms_norm_backward_f32(out, None, RESIDUAL_EPS, &g_u_last)
}

fn eval_head_logits_subset(
    head: &DeviceHead,
    blocks: &[Tensor<Bk, 2>],
    out: &Tensor<Bk, 2>,
    rows: &[usize],
) -> Result<Vec<f32>> {
    let inter = head_forward_intermediates(head, blocks, out);
    let [_, h] = out.dims();
    let mut all_logits = Vec::with_capacity(rows.len() * head.vocab);
    for chunk in rows.chunks(HEAD_CHUNK_ROWS) {
        let mut parts = Vec::with_capacity(chunk.len());
        for &r in chunk {
            parts.push(inter.normed.clone().slice([r..r + 1, 0..h]));
        }
        let y_sub = Tensor::cat(parts, 0);
        let raw = linear_bf16(y_sub, &head.unembed)
            .slice([0..chunk.len(), 0..head.vocab])
            .cast(FloatDType::BF16)
            .cast(FloatDType::F32);
        let logits = (raw / head.cap).tanh() * head.cap;
        let vals = logits.into_data().convert::<f32>().to_vec().map_err(|e| anyhow!("{e:?}"))?;
        all_logits.extend_from_slice(&vals);
    }
    Ok(all_logits)
}

pub(super) fn score_head_only(
    head: &DeviceHead,
    blocks: &[Tensor<Bk, 2>],
    out: &Tensor<Bk, 2>,
    targets: &[(usize, u32)],
) -> Result<Vec<f32>> {
    let inter = head_forward_intermediates(head, blocks, out);
    let [_, h] = out.dims();
    let client = client_of(out);
    let mut nlls = Vec::with_capacity(targets.len());
    for chunk in targets.chunks(HEAD_CHUNK_ROWS) {
        let mut parts = Vec::with_capacity(chunk.len());
        let mut tgts = Vec::with_capacity(chunk.len());
        for &(r, tgt) in chunk {
            parts.push(inter.normed.clone().slice([r..r + 1, 0..h]));
            tgts.push(tgt);
        }
        let y_sub = Tensor::cat(parts, 0);
        let raw = linear_bf16(y_sub, &head.unembed)
            .slice([0..chunk.len(), 0..head.vocab])
            .cast(FloatDType::BF16)
            .cast(FloatDType::F32);
        let logits = (raw / head.cap).tanh() * head.cap;
        let logits_h = handle_of(logits);
        let tgt_h = client.create_from_slice(u32::as_bytes(&tgts));
        let nll_h = client.empty(chunk.len() * 4);
        unsafe {
            softmax_ce_softcap_bwd_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(chunk.len() as u32, 1, 1),
                CubeDim::new_1d(256),
                AddressType::from_len(chunk.len() * head.vocab),
                ArrayArg::from_raw_parts(logits_h, chunk.len() * head.vocab),
                ArrayArg::from_raw_parts(tgt_h, chunk.len()),
                ArrayArg::from_raw_parts(nll_h.clone(), chunk.len()),
                1.0f32 / targets.len() as f32,
                head.cap,
                head.vocab,
            );
        }
        let bytes = client.read_one(nll_h).map_err(|e| anyhow!("read nll: {e:?}"))?;
        for b in bytes.chunks_exact(4) {
            nlls.push(f32::from_le_bytes(b.try_into().unwrap()));
        }
    }
    Ok(nlls)
}

fn head_loss_and_grad_out(
    head: &DeviceHead,
    blocks: &[Tensor<Bk, 2>],
    out: &Tensor<Bk, 2>,
    targets: &[(usize, u32)],
) -> Result<(Vec<f32>, Tensor<Bk, 2>)> {
    let inter = head_forward_intermediates(head, blocks, out);
    let [t, h] = out.dims();
    let dev = out.device();
    let client = client_of(out);
    let mut g_normed = Tensor::<Bk, 2>::zeros([t, h], &dev);
    let mut nlls = Vec::with_capacity(targets.len());
    let inv_n = 1.0f32 / targets.len() as f32;

    for chunk in targets.chunks(HEAD_CHUNK_ROWS) {
        let c = chunk.len();
        let mut parts = Vec::with_capacity(c);
        let mut tgts = Vec::with_capacity(c);
        for &(r, tgt) in chunk {
            parts.push(inter.normed.clone().slice([r..r + 1, 0..h]));
            tgts.push(tgt);
        }
        let y_sub = Tensor::cat(parts, 0);
        let raw = linear_bf16(y_sub, &head.unembed)
            .slice([0..c, 0..head.vocab])
            .cast(FloatDType::BF16)
            .cast(FloatDType::F32);
        let logits = (raw / head.cap).tanh() * head.cap;
        let logits_h = handle_of(logits);
        let tgt_h = client.create_from_slice(u32::as_bytes(&tgts));
        let nll_h = client.empty(c * 4);
        unsafe {
            softmax_ce_softcap_bwd_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(c as u32, 1, 1),
                CubeDim::new_1d(256),
                AddressType::from_len(c * head.vocab),
                ArrayArg::from_raw_parts(logits_h.clone(), c * head.vocab),
                ArrayArg::from_raw_parts(tgt_h, c),
                ArrayArg::from_raw_parts(nll_h.clone(), c),
                inv_n,
                head.cap,
                head.vocab,
            );
        }
        let nll_bytes = client.read_one(nll_h).map_err(|e| anyhow!("read nll: {e:?}"))?;
        for b in nll_bytes.chunks_exact(4) {
            nlls.push(f32::from_le_bytes(b.try_into().unwrap()));
        }

        // Contract g_raw [c, V] @ unembed [V, H] -> g_sub [c, H]
        let g_sub = launch_g_raw_matmul_unembed(&client, &dev, &logits_h, &head.unembed, c, head.vocab, h);
        for (idx, &(r, _)) in chunk.iter().enumerate() {
            let cur = g_normed.clone().slice([r..r + 1, 0..h]);
            let add = g_sub.clone().slice([idx..idx + 1, 0..h]);
            g_normed = g_normed.slice_assign([r..r + 1, 0..h], cur + add);
        }
    }

    let g_out = head_norm_and_residual_backward(head, &inter, out, &g_normed);
    Ok((nlls, g_out))
}

fn head_kl_and_grad_out(
    head: &DeviceHead,
    blocks: &[Tensor<Bk, 2>],
    out: &Tensor<Bk, 2>,
    rows: &[usize],
    ref_logits: &[f32],
    anchor_weight: f32,
) -> Result<(Vec<f32>, Tensor<Bk, 2>)> {
    let inter = head_forward_intermediates(head, blocks, out);
    let [t, h] = out.dims();
    let dev = out.device();
    let client = client_of(out);
    let mut g_normed = Tensor::<Bk, 2>::zeros([t, h], &dev);
    let mut kls = Vec::with_capacity(rows.len());
    let scale = anchor_weight / rows.len() as f32;

    for (chunk_idx, chunk) in rows.chunks(HEAD_CHUNK_ROWS).enumerate() {
        let c = chunk.len();
        let mut parts = Vec::with_capacity(c);
        for &r in chunk {
            parts.push(inter.normed.clone().slice([r..r + 1, 0..h]));
        }
        let y_sub = Tensor::cat(parts, 0);
        let raw = linear_bf16(y_sub, &head.unembed)
            .slice([0..c, 0..head.vocab])
            .cast(FloatDType::BF16)
            .cast(FloatDType::F32);
        let logits = (raw / head.cap).tanh() * head.cap;
        let logits_h = handle_of(logits);
        let ref_start = chunk_idx * HEAD_CHUNK_ROWS * head.vocab;
        let ref_slice = &ref_logits[ref_start..ref_start + c * head.vocab];
        let ref_h = client.create_from_slice(f32::as_bytes(ref_slice));
        let kl_h = client.empty(c * 4);
        unsafe {
            softmax_kl_softcap_bwd_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(c as u32, 1, 1),
                CubeDim::new_1d(256),
                AddressType::from_len(c * head.vocab),
                ArrayArg::from_raw_parts(logits_h.clone(), c * head.vocab),
                ArrayArg::from_raw_parts(ref_h, c * head.vocab),
                ArrayArg::from_raw_parts(kl_h.clone(), c),
                scale,
                head.cap,
                head.vocab,
            );
        }
        let kl_bytes = client.read_one(kl_h).map_err(|e| anyhow!("read kl: {e:?}"))?;
        for b in kl_bytes.chunks_exact(4) {
            kls.push(f32::from_le_bytes(b.try_into().unwrap()));
        }
        let g_sub = launch_g_raw_matmul_unembed(&client, &dev, &logits_h, &head.unembed, c, head.vocab, h);
        for (idx, &r) in chunk.iter().enumerate() {
            let cur = g_normed.clone().slice([r..r + 1, 0..h]);
            let add = g_sub.clone().slice([idx..idx + 1, 0..h]);
            g_normed = g_normed.slice_assign([r..r + 1, 0..h], cur + add);
        }
    }

    let g_out = head_norm_and_residual_backward(head, &inter, out, &g_normed);
    Ok((kls, g_out))
}

pub(super) fn launch_g_raw_matmul_unembed(
    client: &Client,
    dev: &burn::backend::cuda::CudaDevice,
    g_raw: &Handle,
    unembed: &Bf16W,
    rows: usize,
    vocab: usize,
    h: usize,
) -> Tensor<Bk, 2> {
    assert_eq!(h % 2, 0);
    let h_pairs = h / 2;
    let out = client.empty(rows * h * 4);
    unsafe {
        g_raw_matmul_unembed_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(h_pairs.div_ceil(32) as u32, rows.div_ceil(8) as u32, 1),
            CubeDim::new_1d(32),
            AddressType::from_len((unembed.n * h_pairs).max(rows * vocab)),
            ArrayArg::from_raw_parts(g_raw.clone(), rows * vocab),
            ArrayArg::from_raw_parts(unembed.h.clone(), unembed.n * h_pairs),
            ArrayArg::from_raw_parts(out.clone(), rows * h_pairs),
            rows,
            vocab,
            h_pairs,
        );
    }
    tensor_of(client.clone(), dev.clone(), out, rows, h)
}

pub(super) fn launch_conv_step_bwd(
    client: &Client,
    g_out: &Tensor<Bk, 2>,
    w: &Tensor<Bk, 2>,
    scale: f32,
    rows: usize,
    dim: usize,
    kernel: usize,
) -> Handle {
    let g_out_h = handle_of(g_out.clone());
    let w_h = handle_of(w.clone());
    let out = client.empty(rows * dim * 4);
    let total = rows * dim;
    unsafe {
        conv_step_bwd_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            AddressType::from_len(total),
            ArrayArg::from_raw_parts(g_out_h, total),
            ArrayArg::from_raw_parts(w_h, dim * kernel),
            ArrayArg::from_raw_parts(out.clone(), total),
            rows,
            scale,
            dim,
            kernel,
        );
    }
    out
}

pub(super) fn launch_gather_weighted_grad(
    client: &Client,
    g_acc: &Handle,
    row_src: &Handle,
    row_w: &Handle,
    m_max: usize,
    dim: usize,
) -> Handle {
    let total = m_max * dim;
    let out = client.empty(total * 4);
    unsafe {
        gather_weighted_grad_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            AddressType::from_len(total),
            ArrayArg::from_raw_parts(g_acc.clone(), g_acc.size() as usize / 4),
            ArrayArg::from_raw_parts(row_src.clone(), m_max),
            ArrayArg::from_raw_parts(row_w.clone(), m_max),
            ArrayArg::from_raw_parts(out.clone(), total),
            m_max,
            dim,
        );
    }
    out
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn softcapped_swiglu_forward_bf16_kernel(
    g: &Array<f32>,
    u: &Array<f32>,
    tile_slot: &Array<u32>,
    out: &mut Array<bf16>,
    total: usize,
    gate_cap: f32,
    up_cap: f32,
    #[comptime] inter: usize,
) {
    let p = ABSOLUTE_POS as usize;
    if p < total {
        let tile = p / comptime!(inter * 16usize);
        if tile_slot[tile] != 0xFFFF_FFFFu32 {
            let gv = g[p];
            let uv = u[p];
            let cg = Tanh::tanh(gv / gate_cap) * gate_cap;
            let cu = Tanh::tanh(uv / up_cap) * up_cap;
            let e = Exp::exp(-Abs::abs(gv));
            let mut s = e / (1.0f32 + e);
            if gv >= 0.0f32 {
                s = 1.0f32 / (1.0f32 + e);
            }
            out[p] = bf16::cast_from(cg * s * cu);
        } else {
            out[p] = bf16::cast_from(0.0f32);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_softcapped_swiglu_bf16(
    client: &Client,
    g: &Handle,
    u: &Handle,
    tile_slot: &Handle,
    m_max: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) -> Handle {
    let total = m_max * inter;
    let out = client.empty(total * 2);
    unsafe {
        softcapped_swiglu_forward_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            AddressType::from_len(total),
            ArrayArg::from_raw_parts(g.clone(), total),
            ArrayArg::from_raw_parts(u.clone(), total),
            ArrayArg::from_raw_parts(tile_slot.clone(), m_max / 16),
            ArrayArg::from_raw_parts(out.clone(), total),
            total,
            gate_cap,
            up_cap,
            inter,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_mxfp8_expert_gin(
    client: &Client,
    g_y: &Handle,
    codes: &Handle,
    scales: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    m_max: usize,
    n: usize,
    k: usize,
) -> Handle {
    let out = client.empty(m_max * k * 4);
    unsafe {
        mxfp8_expert_gin_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static((k / 32) as u32, m_max as u32, 1),
            CubeDim::new_1d(32),
            AddressType::from_len((codes.size() as usize / 4).max(m_max * n)),
            ArrayArg::from_raw_parts(g_y.clone(), m_max * n),
            ArrayArg::from_raw_parts(codes.clone(), codes.size() as usize / 4),
            ArrayArg::from_raw_parts(scales.clone(), scales.size() as usize),
            ArrayArg::from_raw_parts(tile_slot.clone(), m_max / 16),
            ArrayArg::from_raw_parts(row_src.clone(), m_max),
            ArrayArg::from_raw_parts(out.clone(), m_max * k),
            n,
            k,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_softcapped_swiglu_bwd(
    client: &Client,
    g: &Handle,
    u: &Handle,
    g_s: &Handle,
    tile_slot: &Handle,
    m_max: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) -> (Handle, Handle) {
    let total = m_max * inter;
    let g_g = client.empty(total * 4);
    let g_u = client.empty(total * 4);
    unsafe {
        softcapped_swiglu_bwd_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            AddressType::from_len(total),
            ArrayArg::from_raw_parts(g.clone(), total),
            ArrayArg::from_raw_parts(u.clone(), total),
            ArrayArg::from_raw_parts(g_s.clone(), total),
            ArrayArg::from_raw_parts(tile_slot.clone(), m_max / 16),
            ArrayArg::from_raw_parts(g_g.clone(), total),
            ArrayArg::from_raw_parts(g_u.clone(), total),
            total,
            gate_cap,
            up_cap,
            inter,
        );
    }
    (g_g, g_u)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_mxfp8_expert_update(
    client: &Client,
    codes: &Handle,
    scales: &Handle,
    g_out: &Handle,
    x_bf16: &Handle,
    row_src: &Handle,
    active_experts: &Handle,
    active_starts: &Handle,
    active_ends: &Handle,
    n_active: usize,
    lr: f32,
    seed: u32,
    n: usize,
    k: usize,
    stochastic: bool,
) {
    let grid_x = ((n / 8) * (k / 32)) as u32;
    let grid_y = n_active as u32;
    let m_max = row_src.size() as usize / 4;
    unsafe {
        mxfp8_expert_update_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(32),
            AddressType::from_len((codes.size() as usize / 4).max(m_max * n.max(k))),
            ArrayArg::from_raw_parts(codes.clone(), codes.size() as usize / 4),
            ArrayArg::from_raw_parts(scales.clone(), scales.size() as usize),
            ArrayArg::from_raw_parts(g_out.clone(), m_max * n),
            ArrayArg::from_raw_parts(x_bf16.clone(), m_max * k),
            ArrayArg::from_raw_parts(row_src.clone(), m_max),
            ArrayArg::from_raw_parts(active_experts.clone(), n_active),
            ArrayArg::from_raw_parts(active_starts.clone(), n_active),
            ArrayArg::from_raw_parts(active_ends.clone(), n_active),
            lr,
            seed,
            n,
            k,
            stochastic,
        );
    }
}

/// Extract contiguous `(expert_id, row_start, row_end)` spans for every active expert
/// from `plan.tile_slot` so every expert is updated by a strictly disjoint set of warps.
pub(super) fn extract_active_expert_spans(
    client: &Client,
    plan: &Plan,
) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
    let bytes = client
        .read_one(plan.tile_slot.clone())
        .map_err(|e| anyhow!("read tile_slot: {e:?}"))?;
    let mut spans: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    for (tile_idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let e = u32::from_le_bytes(chunk.try_into().unwrap());
        if e == u32::MAX {
            continue;
        }
        let r0 = (tile_idx * 16) as u32;
        let r1 = r0 + 16;
        spans
            .entry(e)
            .and_modify(|(s, end)| {
                *s = (*s).min(r0);
                *end = (*end).max(r1);
            })
            .or_insert((r0, r1));
    }
    let mut experts = Vec::with_capacity(spans.len());
    let mut starts = Vec::with_capacity(spans.len());
    let mut ends = Vec::with_capacity(spans.len());
    for (e, (s, end)) in spans {
        experts.push(e);
        starts.push(s);
        ends.push(end);
    }
    Ok((experts, starts, ends))
}

// ── CPU Unit Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn e4m3_mag_table_is_strictly_increasing_and_matches_nvfp4_codec() {
        let mut prev = -1.0f32;
        for mag in 0u32..=126u32 {
            let v = e4m3_mag_to_f32(mag);
            assert!(v > prev, "not strictly increasing at mag={mag}: {v} <= {prev}");
            let ref_v = crate::models::inkling::nvfp4::e4m3_to_f32(mag as u8);
            assert_eq!(v.to_bits(), ref_v.to_bits(), "mismatch at mag={mag}");
            prev = v;
        }
        assert_eq!(e4m3_mag_to_f32(126), 448.0);
        assert_eq!(e4m3_byte_to_f32(0xFE), -448.0);
    }

    #[test]
    fn e4m3_stochastic_rounding_is_unbiased_across_subnormals_normals_and_negatives() {
        let probes = [
            0.0007f32,
            0.0055,
            0.0149,
            0.015625,
            0.021,
            0.3333,
            1.17,
            7.4,
            123.45,
            430.0,
            -0.0031,
            -0.618,
            -19.3,
            -399.5,
        ];
        let trials = 40_000u32;
        for (p_idx, &q) in probes.iter().enumerate() {
            let mut sum = 0.0f64;
            for k in 0..trials {
                let u = mix_u32_unit(0x1234_5678u32 ^ (p_idx as u32 * 997), k);
                let code = e4m3_round_cpu(q, u, true);
                assert_ne!(code & 0x7F, 0x7F, "never emit NaN");
                sum += e4m3_byte_to_f32(code) as f64;
            }
            let mean = (sum / trials as f64) as f32;
            let tol = q.abs() * 0.015 + 5e-4;
            assert!(
                (mean - q).abs() <= tol,
                "biased SR at q={q}: mean={mean} (tol={tol})"
            );
        }
        // Saturation clamps cleanly to +/-448.0 without emitting NaN
        assert_eq!(e4m3_byte_to_f32(e4m3_round_cpu(1000.0, 0.5, true)), 448.0);
        assert_eq!(e4m3_byte_to_f32(e4m3_round_cpu(-1000.0, 0.5, true)), -448.0);
    }

    #[test]
    fn scratch_pile_expert_override_roundtrip_is_bit_exact() {
        let dir = std::env::temp_dir().join(format!(
            "mary-mini-learn-override-{}-{:X}",
            std::process::id(),
            genid().id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let pile_path = dir.join("overrides.pile");
        std::fs::File::create(&pile_path).unwrap();

        let hidden = 64usize;
        let inter = 32usize;
        let w13_bytes: Vec<u8> = (0..(2 * inter * hidden))
            .map(|i| ((i * 19 + 7) % 126) as u8)
            .collect();
        let w2_bytes: Vec<u8> = (0..(hidden * inter))
            .map(|i| ((i * 29 + 11) % 126) as u8)
            .collect();
        let changed = vec![LearnedMxfp8Expert {
            layer: 23,
            expert: 7,
            w13_codes: Some(w13_bytes.clone()),
            w2_codes: Some(w2_bytes.clone()),
        }];
        let meta = MiniVersionMeta {
            name: "test-mini-learn".into(),
            lr: 1.0,
            anchor: Some(1.0),
            seed: 42,
            steps: 5,
            learned_span: "unit-test".into(),
            explanation: "verify sparse per-expert leaf persistence".into(),
            code_revision: "test".into(),
        };
        let base_id = genid().id;
        let (col, ov_root, count) = publish_expert_overrides_to_scratch_pile(
            &pile_path, base_id, &changed, hidden, inter, &meta,
        )
        .unwrap();
        assert_eq!(count, 2);

        let loaded = load_expert_overrides_from_pile(&pile_path, col, ov_root).unwrap();
        assert_eq!(loaded.len(), 2);
        let l13 = loaded
            .get("model.llm.layers.23.mlp.experts.7.w13_weight")
            .unwrap();
        assert_eq!(l13.elem(), Elem::E4m3);
        assert_eq!(l13.dims(), &[(2 * inter) as u64, hidden as u64]);
        assert_eq!(&l13.payload()[..], w13_bytes.as_slice());

        let l2 = loaded
            .get("model.llm.layers.23.mlp.experts.7.w2_weight")
            .unwrap();
        assert_eq!(l2.elem(), Elem::E4m3);
        assert_eq!(l2.dims(), &[hidden as u64, inter as u64]);
        assert_eq!(&l2.payload()[..], w2_bytes.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_stage_by_stage_fd_check() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let rows = 6usize;
        let h = 64usize;
        let vocab = 128usize;
        let cap = 30.0f32;
        let eps = 1e-5f64;

        // Deterministic helper
        let mk_vec = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 37 + seed * 17) % 97) as f32 - 48.0) * 0.015)
                .collect()
        };

        // 1. Test softmax_ce_softcap_bwd + g_raw_matmul_unembed + head_norm_and_residual_backward
        let query = Tensor::<Bk, 1>::from_data(TensorData::new(mk_vec(h, 1), [h]), &dev);
        let gain = Tensor::<Bk, 1>::from_data(
            TensorData::new(mk_vec(h, 2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>(), [h]),
            &dev,
        );
        let unembed_f32 = mk_vec(vocab * h, 3);
        let unembed_bf16_bytes: Vec<u8> = unembed_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let client = client_of(&query);
        let head = DeviceHead {
            query,
            gain,
            unembed: Bf16W {
                h: client.create_from_slice(&unembed_bf16_bytes),
                n: vocab,
                k: h,
                align: 16,
            },
            eps,
            cap,
            vocab,
        };
        let b0 = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 4), [rows, h]), &dev);
        let b1 = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 5), [rows, h]), &dev);
        let out_vec = mk_vec(rows * h, 6);
        let out_t = Tensor::<Bk, 2>::from_data(TensorData::new(out_vec.clone(), [rows, h]), &dev);
        let blocks = vec![b0, b1];
        let targets: Vec<(usize, u32)> = vec![(0, 17), (1, 42), (2, 99), (3, 5), (4, 120)];

        // Check head_loss_and_grad_out against FD on `out_t`
        let (nlls, g_out) = head_loss_and_grad_out(&head, &blocks, &out_t, &targets).unwrap();
        let loss0 = nlls.iter().sum::<f32>() / nlls.len() as f32;
        let g_out_vec: Vec<f32> = g_out.into_data().convert::<f32>().to_vec().unwrap();
        let mut pert_out = out_vec.clone();
        let eps_fd = 1e-2f32;
        let mut exp_dl = 0.0f64;
        for idx in 0..pert_out.len() {
            let d = if g_out_vec[idx] >= 0.0 { eps_fd } else { -eps_fd };
            pert_out[idx] += d;
            exp_dl += (g_out_vec[idx] as f64) * (d as f64);
        }
        let out_p = Tensor::<Bk, 2>::from_data(TensorData::new(pert_out, [rows, h]), &dev);
        let nlls_p = score_head_only(&head, &blocks, &out_p, &targets).unwrap();
        let loss1 = nlls_p.iter().sum::<f32>() / nlls_p.len() as f32;
        let act_dl = (loss1 - loss0) as f64;
        let ratio_head = act_dl / exp_dl;
        eprintln!("[STAGE 1: HEAD+NORM+RESID] exp_dL={exp_dl:+.6e} act_dL={act_dl:+.6e} ratio={ratio_head:.4}");

        // 2. Test conv_step_bwd against conv_step_add FD
        let acc_vec = mk_vec(rows * h, 7);
        let res_vec = mk_vec(rows * h, 8);
        let w_vec = mk_vec(h * 4, 9);
        let hist_vec = mk_vec(3 * h, 10);
        let acc_t = Tensor::<Bk, 2>::from_data(TensorData::new(acc_vec.clone(), [rows, h]), &dev);
        let res_t = Tensor::<Bk, 2>::from_data(TensorData::new(res_vec.clone(), [rows, h]), &dev);
        let w_t = Tensor::<Bk, 2>::from_data(TensorData::new(w_vec.clone(), [h, 4]), &dev);
        let hist_t = Tensor::<Bk, 2>::from_data(TensorData::new(hist_vec.clone(), [3, h]), &dev);
        let conv_scale = (5.0f32).recip().sqrt();
        let mut h0 = hist_t.clone();
        let y0 = conv_step_add(&mut h0, acc_t.clone(), &w_t, conv_scale, Some(res_t.clone()));
        let probe_vec = mk_vec(rows * h, 11);
        let probe_t = Tensor::<Bk, 2>::from_data(TensorData::new(probe_vec.clone(), [rows, h]), &dev);
        let l0: f32 = (y0 * probe_t.clone()).sum().into_scalar();
        let g_acc_h = launch_conv_step_bwd(&client, &probe_t, &w_t, conv_scale, rows, h, 4);
        let g_acc_bytes = client.read_one(g_acc_h).unwrap();
        let g_acc_vec: Vec<f32> = g_acc_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut acc_p_vec = acc_vec.clone();
        let mut exp_conv = 0.0f64;
        for idx in 0..acc_p_vec.len() {
            let d = if g_acc_vec[idx] >= 0.0 { 1e-2f32 } else { -1e-2f32 };
            acc_p_vec[idx] += d;
            exp_conv += (g_acc_vec[idx] as f64) * (d as f64);
        }
        let acc_p = Tensor::<Bk, 2>::from_data(TensorData::new(acc_p_vec, [rows, h]), &dev);
        let mut h1 = hist_t.clone();
        let y1 = conv_step_add(&mut h1, acc_p, &w_t, conv_scale, Some(res_t));
        let l1: f32 = (y1 * probe_t).sum().into_scalar();
        let act_conv = (l1 - l0) as f64;
        let ratio_conv = act_conv / exp_conv;
        eprintln!("[STAGE 2: CONV_STEP_BWD]   exp_dL={exp_conv:+.6e} act_dL={act_conv:+.6e} ratio={ratio_conv:.4}");

        // 3. Test mxfp8_expert_gin + softcapped_swiglu_bwd + mxfp8::project on 2 experts (n=32, k=64)
        let e_n = 2usize;
        let inter = 32usize;
        let w_raw: Vec<u8> = (0..(e_n * h * inter)).map(|i| {
            let m = ((i * 23 + 7) % 50 + 10) as u8;
            if i % 3 == 0 { m | 0x80 } else { m }
        }).collect();
        let s_raw: Vec<u8> = vec![122u8; e_n * h * (inter / 32)];
        let down_proj = super::super::mxfp8::bind(&client, &w_raw, &s_raw, e_n, h, inter, 0, 1, false).unwrap();
        let (dc, ds) = match &down_proj.stack {
            super::super::moe::Stack::Mxfp8 { codes, scales, .. } => (codes, scales),
            _ => unreachable!(),
        };
        // 1 tile (16 rows) owned by expert 0, 4 valid rows
        let m_max = 16usize;
        let tile_slot_v = vec![0u32];
        let mut row_src_v = vec![u32::MAX; m_max];
        for r in 0..4 { row_src_v[r] = r as u32; }
        let tile_slot_h = client.create_from_slice(u32::as_bytes(&tile_slot_v));
        let row_src_h = client.create_from_slice(u32::as_bytes(&row_src_v));
        let blk = crate::models::inkling::moegroup::BlockPlanDev {
            slot: client.create_from_slice(u32::as_bytes(&[0u32])),
            tile0: client.create_from_slice(u32::as_bytes(&[0u32])),
            cnt: client.create_from_slice(u32::as_bytes(&[1u32])),
            blocks: 1,
            planes: 1,
            rows_real: 4,
        };
        let s_in_f32 = mk_vec(m_max * inter, 12);
        let s_in_bf16: Vec<bf16> = s_in_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let s_h = client.create_from_slice(bf16::as_bytes(&s_in_bf16));
        let y_h = super::super::mxfp8::project(&client, &s_h, dc, ds, &blk, m_max, h, inter);
        let y_bytes = client.read_one(y_h).unwrap();
        let y_f32: Vec<f32> = y_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let gy_vec = mk_vec(m_max * h, 13);
        let gy_h = client.create_from_slice(f32::as_bytes(&gy_vec));
        let l_gin0: f64 = y_f32.iter().zip(&gy_vec).take(4 * h).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let gs_h = launch_mxfp8_expert_gin(&client, &gy_h, dc, ds, &tile_slot_h, &row_src_h, m_max, h, inter);
        let gs_bytes = client.read_one(gs_h).unwrap();
        let gs_f32: Vec<f32> = gs_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut s_p_bf16 = s_in_bf16.clone();
        let mut exp_gin = 0.0f64;
        for idx in 0..(4 * inter) {
            let old = s_p_bf16[idx].to_f32();
            let d = if gs_f32[idx] >= 0.0 { 2e-2f32 } else { -2e-2f32 };
            let nv = bf16::from_f32(old + d);
            s_p_bf16[idx] = nv;
            exp_gin += (gs_f32[idx] as f64) * ((nv.to_f32() - old) as f64);
        }
        let s_ph = client.create_from_slice(bf16::as_bytes(&s_p_bf16));
        let y_ph = super::super::mxfp8::project(&client, &s_ph, dc, ds, &blk, m_max, h, inter);
        let yp_bytes = client.read_one(y_ph).unwrap();
        let yp_f32: Vec<f32> = yp_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let l_gin1: f64 = yp_f32.iter().zip(&gy_vec).take(4 * h).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let act_gin = l_gin1 - l_gin0;
        let ratio_gin = act_gin / exp_gin;
        eprintln!("[STAGE 3: MXFP8_GIN]       exp_dL={exp_gin:+.6e} act_dL={act_gin:+.6e} ratio={ratio_gin:.4}");

        // 4. Test block32_weight_grad_kernel against mxfp8::project FD on down_proj
        let o = 11usize;
        let out_g = client.empty(32 * 4);
        unsafe {
            slice_weight_grad_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                AddressType::from_len(m_max * h.max(inter)),
                ArrayArg::from_raw_parts(gy_h.clone(), m_max * h),
                ArrayArg::from_raw_parts(s_h.clone(), m_max * inter),
                ArrayArg::from_raw_parts(row_src_h.clone(), m_max),
                0u32,
                16u32,
                o as u32,
                0u32,
                ArrayArg::from_raw_parts(out_g.clone(), 32),
                h,
                inter,
            );
        }
        let wg_b = client.read_one(out_g).unwrap();
        let wg: Vec<f32> = wg_b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut dc_bytes = client.read_one(dc.clone()).unwrap();
        let ds_bytes = client.read_one(ds.clone()).unwrap();
        let tile = o / 8;
        let row = o % 8;
        let group = tile * (inter / 32);
        let sc = super::super::experts::e8m0_to_f32(ds_bytes[group * 8 + row]);
        let mut exp_wg = 0.0f64;
        for c in 0..32usize {
            let frag = c / 8;
            let bi = c % 8;
            let byte_idx = (group * 4 + frag) * 64 + row * 8 + bi;
            let old_code = dc_bytes[byte_idx];
            let w_old = e4m3_byte_to_f32(old_code) * sc;
            let dir = if wg[c] >= 0.0 { 1.0f32 } else { -1.0f32 };
            let new_code = e4m3_round_cpu((w_old + dir * 8.0 * sc) / sc, 0.5, false);
            let w_new = e4m3_byte_to_f32(new_code) * sc;
            dc_bytes[byte_idx] = new_code;
            exp_wg += (wg[c] as f64) * ((w_new - w_old) as f64);
        }
        let dc_p = client.create_from_slice(&dc_bytes);
        let y_wh = super::super::mxfp8::project(&client, &s_h, &dc_p, ds, &blk, m_max, h, inter);
        let yw_bytes = client.read_one(y_wh).unwrap();
        let yw_f32: Vec<f32> = yw_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let l_wg1: f64 = yw_f32.iter().zip(&gy_vec).take(4 * h).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let act_wg = l_wg1 - l_gin0;
        let ratio_wg = act_wg / exp_wg;
        eprintln!("[STAGE 4: MXFP8_WGRAD]     exp_dL={exp_wg:+.6e} act_dL={act_wg:+.6e} ratio={ratio_wg:.4}");

        // 5. Test softcapped_swiglu_bwd against softcapped_swiglu_bf16 FD
        let g_vec = mk_vec(m_max * inter, 14);
        let u_vec = mk_vec(m_max * inter, 15);
        let gs_probe = mk_vec(m_max * inter, 16);
        let g_h = client.create_from_slice(f32::as_bytes(&g_vec));
        let u_h = client.create_from_slice(f32::as_bytes(&u_vec));
        let gsp_h = client.create_from_slice(f32::as_bytes(&gs_probe));
        let sw0_h = launch_softcapped_swiglu_bf16(&client, &g_h, &u_h, &tile_slot_h, m_max, inter, 4.0, 25.0);
        let sw0_b = client.read_one(sw0_h).unwrap();
        let sw0: Vec<f32> = sw0_b.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        let l_sw0: f64 = sw0.iter().zip(&gs_probe).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let (gg_h, gu_h) = launch_softcapped_swiglu_bwd(&client, &g_h, &u_h, &gsp_h, &tile_slot_h, m_max, inter, 4.0, 25.0);
        let gg: Vec<f32> = client.read_one(gg_h).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let gu: Vec<f32> = client.read_one(gu_h).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut gp = g_vec.clone();
        let mut up = u_vec.clone();
        let mut exp_sw = 0.0f64;
        for idx in 0..gp.len() {
            let dg = if gg[idx] >= 0.0 { 1e-2f32 } else { -1e-2f32 };
            let du = if gu[idx] >= 0.0 { 1e-2f32 } else { -1e-2f32 };
            gp[idx] += dg;
            up[idx] += du;
            exp_sw += (gg[idx] as f64) * (dg as f64) + (gu[idx] as f64) * (du as f64);
        }
        let gp_h = client.create_from_slice(f32::as_bytes(&gp));
        let up_h = client.create_from_slice(f32::as_bytes(&up));
        let sw1_h = launch_softcapped_swiglu_bf16(&client, &gp_h, &up_h, &tile_slot_h, m_max, inter, 4.0, 25.0);
        let sw1_b = client.read_one(sw1_h).unwrap();
        let sw1: Vec<f32> = sw1_b.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        let l_sw1: f64 = sw1.iter().zip(&gs_probe).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let act_sw = l_sw1 - l_sw0;
        let ratio_sw = act_sw / exp_sw;
        eprintln!("[STAGE 5: SWIGLU_BWD]      exp_dL={exp_sw:+.6e} act_dL={act_sw:+.6e} ratio={ratio_sw:.4}");

        assert!((ratio_head - 1.0).abs() < 0.06, "stage 1 head ratio={ratio_head}");
        assert!((ratio_conv - 1.0).abs() < 0.02, "stage 2 conv ratio={ratio_conv}");
        assert!((ratio_gin - 1.0).abs() < 0.02, "stage 3 gin ratio={ratio_gin}");
        assert!((ratio_wg - 1.0).abs() < 0.02, "stage 4 wgrad ratio={ratio_wg}");
        assert!((ratio_sw - 1.0).abs() < 0.05, "stage 5 swiglu ratio={ratio_sw}");
    }

    #[test]
    fn gpu_stage6_end_to_end_native_mxfp8_bank_fd() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let rows = 36usize;
        let h = 256usize;
        let inter = 128usize;
        let vocab_pad = 512usize;
        let vocab = 500usize;
        let experts = 8usize;
        let top_k = 2usize;
        let cap = 30.0f32;
        let eps = 1e-5f64;

        let mk_vec = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 37 + seed * 17) % 97) as f32 - 48.0) * 0.015)
                .collect()
        };

        let query = Tensor::<Bk, 1>::from_data(TensorData::new(mk_vec(h, 1), [h]), &dev);
        let gain = Tensor::<Bk, 1>::from_data(
            TensorData::new(mk_vec(h, 2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>(), [h]),
            &dev,
        );
        let unembed_bf16: Vec<u8> = mk_vec(vocab_pad * h, 3)
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let client = client_of(&query);
        let head = DeviceHead {
            query,
            gain,
            unembed: Bf16W {
                h: client.create_from_slice(&unembed_bf16),
                n: vocab_pad,
                k: h,
                align: 16,
            },
            eps,
            cap,
            vocab,
        };
        let router_bf16: Vec<u8> = mk_vec(experts * h, 4)
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let router = Bf16W {
            h: client.create_from_slice(&router_bf16),
            n: experts,
            k: h,
            align: 16,
        };
        let bias = mk_vec(experts, 5);
        let mk_codes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    let m = ((i * 23 + seed * 13) % 45 + 12) as u8;
                    if (i + seed) % 3 == 0 { m | 0x80 } else { m }
                })
                .collect()
        };
        let w13_raw = mk_codes(experts * 2 * inter * h, 6);
        let s13_raw = vec![127u8; experts * 2 * inter * (h / 32)];
        let w2_raw = mk_codes(experts * h * inter, 7);
        let s2_raw = vec![127u8; experts * h * (inter / 32)];
        let native = super::super::mxfp8::native_supported(&client);
        let gate_p = super::super::mxfp8::bind(&client, &w13_raw, &s13_raw, experts, inter, h, 0, 2, native).unwrap();
        let up_p = super::super::mxfp8::bind(&client, &w13_raw, &s13_raw, experts, inter, h, 1, 2, native).unwrap();
        let down_p = super::super::mxfp8::bind(&client, &w2_raw, &s2_raw, experts, h, inter, 0, 1, native).unwrap();
        let bank = Bank::new(&client, router, bias, [gate_p, up_p, down_p], top_k, 1.0, 4.0, 25.0);
        let fault = fault_cell(&dev);

        let mn = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 8), [rows, h]), &dev).cast(FloatDType::BF16);
        let residual = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 9), [rows, h]), &dev);
        let pre_hist = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(3 * h, 10), [3, h]), &dev);
        let w_conv = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(h * 4, 11), [h, 4]), &dev);
        let conv_scale = (5.0f32).recip().sqrt();
        let blocks = vec![
            Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 12), [rows, h]), &dev),
            Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 13), [rows, h]), &dev),
        ];
        let targets: Vec<(usize, u32)> = (0..rows - 1).map(|r| (r, ((r * 19 + 7) % vocab) as u32)).collect();

        let (acc0, route) = bank.forward(&mn, &fault);
        let mut h0 = pre_hist.clone();
        let out0 = conv_step_add(&mut h0, acc0.clone(), &w_conv, conv_scale, Some(residual.clone()));
        let (nlls0, g_out) = head_loss_and_grad_out(&head, &blocks, &out0, &targets).unwrap();
        let loss0 = nlls0.iter().sum::<f32>() / nlls0.len() as f32;

        // Check Stage 6a: head_loss_and_grad_out with vocab=500 < vocab_pad=512 and rows=36!
        let g_out_v: Vec<f32> = g_out.clone().into_data().convert::<f32>().to_vec().unwrap();
        let out0_v: Vec<f32> = out0.clone().into_data().convert::<f32>().to_vec().unwrap();
        let mut out_pv = out0_v.clone();
        let mut exp_6a = 0.0f64;
        for idx in 0..out_pv.len() {
            let d = if g_out_v[idx] >= 0.0 { 1e-2f32 } else { -1e-2f32 };
            out_pv[idx] += d;
            exp_6a += (g_out_v[idx] as f64) * (d as f64);
        }
        let out_p = Tensor::<Bk, 2>::from_data(TensorData::new(out_pv, [rows, h]), &dev);
        let nlls_6a = score_head_only(&head, &blocks, &out_p, &targets).unwrap();
        let act_6a = (nlls_6a.iter().sum::<f32>() / nlls_6a.len() as f32 - loss0) as f64;
        eprintln!("[STAGE 6a: HEAD V=500<512 t=36] exp={exp_6a:+.6e} act={act_6a:+.6e} ratio={:.4}", act_6a / exp_6a);

        // Check 6b: Head + Conv combined (dL / d_acc)
        let g_acc_chk = launch_conv_step_bwd(&client, &g_out, &w_conv, conv_scale, rows, h, 4);
        let g_acc_v: Vec<f32> = client.read_one(g_acc_chk.clone()).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let acc0_v: Vec<f32> = acc0.clone().into_data().convert::<f32>().to_vec().unwrap();
        let mut acc_pv = acc0_v.clone();
        let mut exp_6b = 0.0f64;
        for idx in 0..acc_pv.len() {
            let d = if g_acc_v[idx] >= 0.0 { 1e-2f32 } else { -1e-2f32 };
            acc_pv[idx] += d;
            exp_6b += (g_acc_v[idx] as f64) * (d as f64);
        }
        let acc_pt = Tensor::<Bk, 2>::from_data(TensorData::new(acc_pv, [rows, h]), &dev);
        let mut h6b = pre_hist.clone();
        let out_6b = conv_step_add(&mut h6b, acc_pt, &w_conv, conv_scale, Some(residual.clone()));
        let nlls_6b = score_head_only(&head, &blocks, &out_6b, &targets).unwrap();
        let act_6b = (nlls_6b.iter().sum::<f32>() / nlls_6b.len() as f32 - loss0) as f64;
        eprintln!("[STAGE 6b: HEAD+CONV dL/d_acc] exp={exp_6b:+.6e} act={act_6b:+.6e} ratio={:.4}", act_6b / exp_6b);

        // Also check s_bf16 parity: scaled_gate_up_swiglu vs compact project+swiglu
        {
            let plan_chk = bank.plan_for_learn(&client, &route, &fault);
            let m_chk = plan_chk.max_tiles * 16;
            let (mn_h, _) = handle_of_any(mn.clone());
            let a_bf16_c = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan_chk.row_src, rows, m_chk, h);
            let g_c = bank.project_mxfp8_pub(&client, bank.gate_proj(), &a_bf16_c, &plan_chk);
            let u_c = bank.project_mxfp8_pub(&client, bank.up_proj(), &a_bf16_c, &plan_chk);
            let s_c = launch_softcapped_swiglu_bf16(&client, &g_c, &u_c, &plan_chk.tile_slot, m_chk, inter, 4.0, 25.0);
            let y_c = bank.project_mxfp8_pub(&client, bank.down_proj(), &s_c, &plan_chk);
            let acc_c = crate::models::inkling::moegroup::scatter_weighted(
                &client, &y_c, &plan_chk.row_w, &plan_chk.tok_rows, &plan_chk.tok_cnt, m_chk, rows, h, top_k
            );
            let acc_cv: Vec<f32> = client.read_one(acc_c).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let max_d = acc0_v.iter().zip(&acc_cv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let rms0 = (acc0_v.iter().map(|v| v * v).sum::<f32>() / acc0_v.len() as f32).sqrt();
            let rmsc = (acc_cv.iter().map(|v| v * v).sum::<f32>() / acc_cv.len() as f32).sqrt();
            eprintln!("[STAGE 6c: NATIVE vs COMPACT acc] rms_native={rms0:.4e} rms_compact={rmsc:.4e} max_diff={max_d:.4e}");
        }

        // Full Layer-23 backward!
        let g_acc = launch_conv_step_bwd(&client, &g_out, &w_conv, conv_scale, rows, h, 4);
        let plan = bank.plan_for_learn(&client, &route, &fault);
        let (active_experts, active_starts, active_ends) = extract_active_expert_spans(&client, &plan).unwrap();
        let m_max = plan.max_tiles * 16;
        let (mn_h, _) = handle_of_any(mn.clone());
        let a_bf16 = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan.row_src, rows, m_max, h);
        let g_f32 = bank.project_mxfp8_pub(&client, bank.gate_proj(), &a_bf16, &plan);
        let u_f32 = bank.project_mxfp8_pub(&client, bank.up_proj(), &a_bf16, &plan);
        let s_bf16 = launch_softcapped_swiglu_bf16(&client, &g_f32, &u_f32, &plan.tile_slot, m_max, inter, 4.0, 25.0);
        let g_y = launch_gather_weighted_grad(&client, &g_acc, &plan.row_src, &plan.row_w, m_max, h);
        let [(gc, gs), (uc, us), (dc, ds)] = bank.mxfp8_handles().unwrap();
        let g_s = launch_mxfp8_expert_gin(&client, &g_y, dc, ds, &plan.tile_slot, &plan.row_src, m_max, h, inter);
        let (g_g, g_u) = launch_softcapped_swiglu_bwd(&client, &g_f32, &u_f32, &g_s, &plan.tile_slot, m_max, inter, 4.0, 25.0);

        let e0 = active_experts[0] as usize;
        let r_start = active_starts[0];
        let r_end = active_ends[0];

        for (p_idx, name, ch, sh, goh, xh, nn, kk) in [
            (2usize, "down", dc, ds, &g_y, &s_bf16, h, inter),
            (0usize, "gate", gc, gs, &g_g, &a_bf16, inter, h),
            (1usize, "up", uc, us, &g_u, &a_bf16, inter, h),
        ] {
            let out_g = client.empty(nn * 32 * 4);
            unsafe {
                slice_weight_grad_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::Static(nn as u32, 1, 1),
                    CubeDim::new_1d(32),
                    AddressType::from_len(m_max * nn.max(kk)),
                    ArrayArg::from_raw_parts(goh.clone(), m_max * nn),
                    ArrayArg::from_raw_parts(xh.clone(), m_max * kk),
                    ArrayArg::from_raw_parts(plan.row_src.clone(), m_max),
                    r_start,
                    r_end,
                    0u32,
                    0u32,
                    ArrayArg::from_raw_parts(out_g.clone(), nn * 32),
                    nn,
                    kk,
                );
            }
            let grads: Vec<f32> = client.read_one(out_g).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let orig_cb = client.read_one(ch.clone()).unwrap();
            let mut cb_pos = orig_cb.clone();
            let mut cb_neg = orig_cb.clone();
            let sb = client.read_one(sh.clone()).unwrap();
            let mut exp_center = 0.0f64;
            for oo in 0..nn {
                let tile = oo / 8;
                let row = oo % 8;
                let group = (e0 * (nn / 8) + tile) * (kk / 32);
                let sc = super::super::experts::e8m0_to_f32(sb[group * 8 + row]);
                for c in 0..32usize {
                    let g_val = grads[oo * 32 + c];
                    let byte_idx = (group * 4 + (c / 8)) * 64 + row * 8 + (c % 8);
                    let w_old = e4m3_byte_to_f32(orig_cb[byte_idx]) * sc;
                    let dir = if g_val >= 0.0 { 1.0f32 } else { -1.0f32 };
                    // Tiny +/- 1 ULP in E4M3 space (~10% relative step, strictly inside linear regime!)
                    let q_old = e4m3_byte_to_f32(orig_cb[byte_idx]);
                    let step_q = (q_old.abs() * 0.15).max(0.005);
                    let c_pos = e4m3_round_cpu(q_old + dir * step_q, 0.5, false);
                    let c_neg = e4m3_round_cpu(q_old - dir * step_q, 0.5, false);
                    cb_pos[byte_idx] = c_pos;
                    cb_neg[byte_idx] = c_neg;
                    let dw = (e4m3_byte_to_f32(c_pos) - e4m3_byte_to_f32(c_neg)) * sc;
                    exp_center += 0.5 * (g_val as f64) * (dw as f64);
                }
            }
            let eval_cb = |cb_vec: &[u8]| -> f64 {
                let mut b_pert = bank.clone_mxfp8_for_learning(&client).unwrap();
                let slot = match p_idx {
                    0 => &mut b_pert.gate_proj_mut().stack,
                    1 => &mut b_pert.up_proj_mut().stack,
                    _ => &mut b_pert.down_proj_mut().stack,
                };
                if let super::super::moe::Stack::Mxfp8 { codes, .. } = slot {
                    *codes = client.create_from_slice(cb_vec);
                }
                let acc_p = b_pert.forward_with_route(&mn, &route, &fault);
                let mut hp = pre_hist.clone();
                let out_p = conv_step_add(&mut hp, acc_p, &w_conv, conv_scale, Some(residual.clone()));
                let nlls_p = score_head_only(&head, &blocks, &out_p, &targets).unwrap();
                (nlls_p.iter().sum::<f32>() / nlls_p.len() as f32) as f64
            };
            let lp = eval_cb(&cb_pos);
            let lm = eval_cb(&cb_neg);
            let act_center = 0.5 * (lp - lm);
            eprintln!("[STAGE 6 CENTERED native={native} {name:<4} e={e0}] exp={exp_center:+.6e} act={act_center:+.6e} ratio={:.4} (lp-l0={:+.3e}, lm-l0={:+.3e})",
                act_center / exp_center, lp - loss0 as f64, lm - loss0 as f64);
            let r = act_center / exp_center;
            assert!(r > 0.75 && r < 1.25, "Stage 6 {name} centered FD ratio {r} out of range");
        }
    }

    #[test]
    fn gpu_stage7_update_and_kl_anchor_smoke() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let rows = 16usize;
        let h = 256usize;
        let inter = 128usize;
        let vocab_pad = 512usize;
        let vocab = 500usize;
        let experts = 8usize;
        let top_k = 2usize;
        let cap = 30.0f32;
        let eps = 1e-5f64;

        let mk_vec = |len: usize, seed: usize| -> Vec<f32> {
            (0..len).map(|i| (((i * 37 + seed * 17) % 97) as f32 - 48.0) * 0.015).collect()
        };
        let query = Tensor::<Bk, 1>::from_data(TensorData::new(mk_vec(h, 1), [h]), &dev);
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(mk_vec(h, 2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>(), [h]), &dev);
        let unembed_bf16: Vec<u8> = mk_vec(vocab_pad * h, 3).iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let client = client_of(&query);
        let head = DeviceHead {
            query, gain,
            unembed: Bf16W { h: client.create_from_slice(&unembed_bf16), n: vocab_pad, k: h, align: 16 },
            eps, cap, vocab,
        };
        let router_bf16: Vec<u8> = mk_vec(experts * h, 4).iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let router = Bf16W { h: client.create_from_slice(&router_bf16), n: experts, k: h, align: 16 };
        let bias = mk_vec(experts, 5);
        let mk_codes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len).map(|i| { let m = ((i * 23 + seed * 13) % 45 + 12) as u8; if (i + seed) % 3 == 0 { m | 0x80 } else { m } }).collect()
        };
        let w13_raw = mk_codes(experts * 2 * inter * h, 6);
        let s13_raw = vec![127u8; experts * 2 * inter * (h / 32)];
        let w2_raw = mk_codes(experts * h * inter, 7);
        let s2_raw = vec![127u8; experts * h * (inter / 32)];
        let native = super::super::mxfp8::native_supported(&client);
        let gate_p = super::super::mxfp8::bind(&client, &w13_raw, &s13_raw, experts, inter, h, 0, 2, native).unwrap();
        let up_p = super::super::mxfp8::bind(&client, &w13_raw, &s13_raw, experts, inter, h, 1, 2, native).unwrap();
        let down_p = super::super::mxfp8::bind(&client, &w2_raw, &s2_raw, experts, h, inter, 0, 1, native).unwrap();
        let bank = Bank::new(&client, router, bias, [gate_p, up_p, down_p], top_k, 1.0, 4.0, 25.0);
        let fault = fault_cell(&dev);

        let mn = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 8), [rows, h]), &dev).cast(FloatDType::BF16);
        let residual = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 9), [rows, h]), &dev);
        let pre_hist = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(3 * h, 10), [3, h]), &dev);
        let w_conv = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(h * 4, 11), [h, 4]), &dev);
        let conv_scale = (5.0f32).recip().sqrt();
        let blocks = vec![Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(rows * h, 12), [rows, h]), &dev)];
        let targets: Vec<(usize, u32)> = (0..rows - 1).map(|r| (r, ((r * 19 + 7) % vocab) as u32)).collect();

        let (acc0, route) = bank.forward(&mn, &fault);
        let mut h0 = pre_hist.clone();
        let out0 = conv_step_add(&mut h0, acc0, &w_conv, conv_scale, Some(residual.clone()));
        let ref_logits = eval_head_logits_subset(&head, &blocks, &out0, &[0, 1, 2, 3]).unwrap();

        // Test 1: head_kl_and_grad_out BEFORE any update (should give KL ~ 0.0!)
        let (kls0, _gkl0) = head_kl_and_grad_out(&head, &blocks, &out0, &[0, 1, 2, 3], &ref_logits, 1.0).unwrap();
        let mean_kl0 = kls0.iter().sum::<f32>() / kls0.len() as f32;
        eprintln!("[STAGE 7a: KL before update] mean_kl0={mean_kl0:.6e}");

        // Test 2: 5 actual mxfp8_expert_update steps (loss MUST decrease!)
        let mut prev_loss = f32::INFINITY;
        for step in 0..5u32 {
            let acc = bank.forward_with_route(&mn, &route, &fault);
            let mut hc = pre_hist.clone();
            let out = conv_step_add(&mut hc, acc, &w_conv, conv_scale, Some(residual.clone()));
            let (nlls, g_out) = head_loss_and_grad_out(&head, &blocks, &out, &targets).unwrap();
            let loss = nlls.iter().sum::<f32>() / nlls.len() as f32;
            eprintln!("[STAGE 7b: step {step}] loss={loss:.6}");
            if step > 0 {
                assert!(loss < prev_loss, "loss did not decrease at step {step}: {loss} >= {prev_loss}");
            }
            prev_loss = loss;
            let g_acc = launch_conv_step_bwd(&client, &g_out, &w_conv, conv_scale, rows, h, 4);
            let plan = bank.plan_for_learn(&client, &route, &fault);
            let (ae, st, en) = extract_active_expert_spans(&client, &plan).unwrap();
            let m_max = plan.max_tiles * 16;
            let (mn_h, _) = handle_of_any(mn.clone());
            let a_bf16 = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan.row_src, rows, m_max, h);
            let g_f32 = bank.project_mxfp8_pub(&client, bank.gate_proj(), &a_bf16, &plan);
            let u_f32 = bank.project_mxfp8_pub(&client, bank.up_proj(), &a_bf16, &plan);
            let s_bf16 = launch_softcapped_swiglu_bf16(&client, &g_f32, &u_f32, &plan.tile_slot, m_max, inter, 4.0, 25.0);
            let g_y = launch_gather_weighted_grad(&client, &g_acc, &plan.row_src, &plan.row_w, m_max, h);
            let [(gc, gs), (uc, us), (dc, ds)] = bank.mxfp8_handles().unwrap();
            let g_s = launch_mxfp8_expert_gin(&client, &g_y, dc, ds, &plan.tile_slot, &plan.row_src, m_max, h, inter);
            let (g_g, g_u) = launch_softcapped_swiglu_bwd(&client, &g_f32, &u_f32, &g_s, &plan.tile_slot, m_max, inter, 4.0, 25.0);
            let ae_h = client.create_from_slice(u32::as_bytes(&ae));
            let st_h = client.create_from_slice(u32::as_bytes(&st));
            let en_h = client.create_from_slice(u32::as_bytes(&en));
            launch_mxfp8_expert_update(&client, dc, ds, &g_y, &s_bf16, &plan.row_src, &ae_h, &st_h, &en_h, ae.len(), 0.2, step + 1, h, inter, true);
            launch_mxfp8_expert_update(&client, gc, gs, &g_g, &a_bf16, &plan.row_src, &ae_h, &st_h, &en_h, ae.len(), 0.2, step + 2, inter, h, true);
            launch_mxfp8_expert_update(&client, uc, us, &g_u, &a_bf16, &plan.row_src, &ae_h, &st_h, &en_h, ae.len(), 0.2, step + 3, inter, h, true);
            // sync right after update to catch any illegal address immediately!
            let _ = client.read_one(ae_h).unwrap();
        }
        // Test 3: head_kl_and_grad_out AFTER update!
        let acc_after = bank.forward_with_route(&mn, &route, &fault);
        let mut ha = pre_hist.clone();
        let out_after = conv_step_add(&mut ha, acc_after, &w_conv, conv_scale, Some(residual));
        let (kls1, _) = head_kl_and_grad_out(&head, &blocks, &out_after, &[0, 1, 2, 3], &ref_logits, 1.0).unwrap();
        let mean_kl1 = kls1.iter().sum::<f32>() / kls1.len() as f32;
        eprintln!("[STAGE 7c: KL after 5 steps] mean_kl1={mean_kl1:.6e}");
        assert!(mean_kl0.abs() < 1e-4 && mean_kl1 > 0.0);
    }

    #[test]
    fn gpu_stage8_reeval_head_parity_diag() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let h = 64usize;
        let inter = 32usize;
        let experts = 2usize;
        let top_k = 2usize;
        let vocab = 500usize;
        let t = 36usize;
        let kernel = 4usize;
        let scale = 1.0f32 / (kernel as f32).sqrt();
        let mk_vec = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| ((((i * 37 + seed * 17) % 101) as f32) - 50.0) * 0.015).collect()
        };
        let query = Tensor::<Bk, 1>::from_data(TensorData::new(mk_vec(h, 1), [h]), &dev);
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(vec![1.0f32; h], [h]), &dev);
        let client = client_of(&query);
        let unembed_bf16: Vec<u8> = mk_vec(vocab * h, 2).iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let head = DeviceHead {
            query,
            gain,
            unembed: Bf16W { h: client.create_from_slice(&unembed_bf16), n: vocab, k: h, align: 16 },
            vocab,
            eps: 1e-6,
            cap: 30.0,
        };
        let router_bf16: Vec<u8> = mk_vec(experts * h, 4).iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let router = Bf16W { h: client.create_from_slice(&router_bf16), n: experts, k: h, align: 16 };
        let bias = mk_vec(experts, 5);
        let mk_codes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len).map(|i| { let m = ((i * 23 + seed * 13) % 45 + 12) as u8; if (i + seed) % 3 == 0 { m | 0x80 } else { m } }).collect()
        };
        let w13_raw = mk_codes(experts * 2 * inter * h, 6);
        let s13_raw = vec![127u8; experts * 2 * inter * (h / 32)];
        let w2_raw = mk_codes(experts * h * inter, 7);
        let s2_raw = vec![127u8; experts * h * (inter / 32)];
        let native = super::super::mxfp8::native_supported(&client);
        let gate_p = super::super::mxfp8::bind(&client, &w13_raw, &s13_raw, experts, inter, h, 0, 2, native).unwrap();
        let up_p = super::super::mxfp8::bind(&client, &w13_raw, &s13_raw, experts, inter, h, 1, 2, native).unwrap();
        let down_p = super::super::mxfp8::bind(&client, &w2_raw, &s2_raw, experts, h, inter, 0, 1, native).unwrap();
        let bank = Bank::new(&client, router, bias, [gate_p, up_p, down_p], top_k, 1.0, 4.0, 25.0);
        let conv_w = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(h * kernel, 11), [h, kernel]), &dev);
        let mn = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(t * h, 8), [t, h]), &dev).cast(FloatDType::BF16);
        let residual = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(t * h, 9), [t, h]), &dev);
        let blk0 = Tensor::<Bk, 2>::from_data(TensorData::new(mk_vec(t * h, 12), [t, h]), &dev);
        let pre_hist = Tensor::<Bk, 2>::zeros([kernel - 1, h], &dev);
        let fault = fault_cell(&dev);

        // Path A: eval_head_logits_subset on full [t, h] out
        let (acc, route) = bank.forward(&mn, &fault);
        let mut h1 = pre_hist.clone();
        let out1 = conv_step_add(&mut h1, acc, &conv_w, scale, Some(residual.clone()));
        let logits_sub = eval_head_logits_subset(&head, &[blk0.clone()], &out1, &[t - 1]).unwrap();

        // Check whether conv_step_add mutated pre_hist's underlying clone!
        let pre_hist_after: Vec<f32> = pre_hist.into_data().convert::<f32>().to_vec().unwrap();
        let pre_hist_max: f32 = pre_hist_after.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let h1_after: Vec<f32> = h1.into_data().convert::<f32>().to_vec().unwrap();
        let h1_max: f32 = h1_after.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        eprintln!("[STAGE 8] pre_hist_max_after_clone={pre_hist_max:.6e}, h1_max={h1_max:.6e}");

        // Path D: bank.forward_with_route vs bank.forward
        let acc2 = bank.forward_with_route(&mn, &route, &fault);
        let mut h2 = Tensor::<Bk, 2>::zeros([kernel - 1, h], &dev);
        let out2 = conv_step_add(&mut h2, acc2.clone(), &conv_w, scale, Some(residual));
        let logits_d = eval_head_logits_subset(&head, &[blk0], &out2, &[t - 1]).unwrap();
        let max_diff_ad: f32 = logits_sub.iter().zip(&logits_d).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[STAGE 8] forward vs forward_with_route max_diff = {max_diff_ad:.6e}");
        assert!(max_diff_ad == 0.0, "forward vs forward_with_route differed: {max_diff_ad}");

        // Path E: clone_mxfp8_for_learning + read_one + unpack_expert + bind_with_overrides bit-exactness!
        let cloned = bank.clone_mxfp8_for_learning(&client).unwrap();
        let acc_c = cloned.forward_with_route(&mn, &route, &fault);
        let a_orig: Vec<f32> = acc2.into_data().convert::<f32>().to_vec().unwrap();
        let a_clon: Vec<f32> = acc_c.into_data().convert::<f32>().to_vec().unwrap();
        let max_diff_clon: f32 = a_orig.iter().zip(&a_clon).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[STAGE 8] bank vs clone_mxfp8_for_learning max_diff = {max_diff_clon:.6e}");
        assert!(max_diff_clon == 0.0, "clone_mxfp8_for_learning differed: {max_diff_clon}");
    }

    #[test]
    fn pack_expert_into_inverts_unpack_and_resident_override_dag_selects_highest_step() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let h = 64usize;
        let inter = 32usize;
        let experts = 2usize;
        let mk_vec = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| ((((i * 37 + seed * 17) % 101) as f32) - 50.0) * 0.015).collect()
        };
        let query = Tensor::<Bk, 1>::from_data(TensorData::new(mk_vec(h, 1), [h]), &dev);
        let client = client_of(&query);
        let mk_codes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len).map(|i| { let m = ((i * 23 + seed * 13) % 45 + 12) as u8; if (i + seed) % 3 == 0 { m | 0x80 } else { m } }).collect()
        };
        let w13_a = mk_codes(experts * 2 * inter * h, 1);
        let w13_b = mk_codes(experts * 2 * inter * h, 9);
        let s13 = vec![127u8; experts * 2 * inter * (h / 32)];
        let native = super::super::mxfp8::native_supported(&client);
        let g_a = super::super::mxfp8::bind(&client, &w13_a, &s13, experts, inter, h, 0, 2, native).unwrap();
        let g_b = super::super::mxfp8::bind(&client, &w13_b, &s13, experts, inter, h, 0, 2, native).unwrap();
        let super::super::moe::Stack::Mxfp8 { codes: g_a_h, .. } = &g_a.stack else { unreachable!() };
        let super::super::moe::Stack::Mxfp8 { codes: g_b_h, .. } = &g_b.stack else { unreachable!() };
        let mut packed_a = client.read_one(g_a_h.clone()).unwrap();
        let packed_b = client.read_one(g_b_h.clone()).unwrap();
        let per13 = 2 * inter * h;
        pack_expert_into(&w13_b[per13..2 * per13], 1, inter, h, 0, 2, &mut packed_a);
        let per_g = packed_a.len() / experts;
        assert_eq!(&packed_a[per_g..2 * per_g], &packed_b[per_g..2 * per_g]);
        assert_ne!(&packed_a[0..per_g], &packed_b[0..per_g]);

        let mut store = triblespace::prelude::MemoryBlobStore::new();
        let base_root = genid().id;
        let exp1 = vec![LearnedMxfp8Expert {
            layer: 23,
            expert: 1,
            w13_codes: Some(w13_a[per13..2 * per13].to_vec()),
            w2_codes: None,
        }];
        let exp2 = vec![LearnedMxfp8Expert {
            layer: 23,
            expert: 1,
            w13_codes: Some(w13_b[per13..2 * per13].to_vec()),
            w2_codes: None,
        }];
        let meta1 = MiniVersionMeta {
            name: "pazaz-s1".into(), lr: 0.05, anchor: Some(1.0), seed: 0, steps: 3,
            learned_span: "persona:resident-alpha;archive_tail:AAA".into(),
            explanation: "step 3".into(), code_revision: "test".into(),
        };
        let meta2 = MiniVersionMeta {
            name: "pazaz-s2".into(), lr: 0.05, anchor: Some(1.0), seed: 0, steps: 7,
            learned_span: "persona:resident-alpha;archive_tail:BBB".into(),
            explanation: "step 7".into(), code_revision: "test".into(),
        };
        let meta_other = MiniVersionMeta {
            name: "makap-s9".into(), lr: 0.05, anchor: Some(1.0), seed: 0, steps: 99,
            learned_span: "persona:resident-beta;archive_tail:CCC".into(),
            explanation: "other persona".into(), code_revision: "test".into(),
        };
        let (_r1, f1, _) = build_resident_override_fragment(&mut store, base_root, &exp1, h, inter, &meta1).unwrap();
        let (r2, f2, _) = build_resident_override_fragment(&mut store, base_root, &exp2, h, inter, &meta2).unwrap();
        let (_r3, f3, _) = build_resident_override_fragment(&mut store, base_root, &exp1, h, inter, &meta_other).unwrap();
        let mut facts = TribleSet::new();
        facts += f1;
        facts += f2;
        facts += f3;
        let reader = triblespace::core::repo::SnapshotSource::snapshot(&mut store).unwrap();
        let (got_root, got_steps, got_exps) =
            load_latest_resident_expert_overrides(&facts, &reader, base_root, "resident-alpha")
                .unwrap()
                .expect("expected pazaz override");
        assert_eq!(got_root, r2);
        assert_eq!(got_steps, 7);
        assert_eq!(got_exps.len(), 1);
        assert_eq!(got_exps[0].w13_codes.as_deref(), Some(&w13_b[per13..2 * per13]));
        assert!(
            load_latest_resident_expert_overrides(&facts, &reader, base_root, "resident-unknown")
                .unwrap()
                .is_none()
        );
    }

}
