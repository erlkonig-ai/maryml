//! Multi-layer post-core MXFP8 (`L20..L22`, with `L23` frozen) differentiable
//! forward/backward, exact `O(T)` KV-attached chunk backward, and in-place
//! unbiased E4M3 stochastic-rounding online learning (`Goal 536b217b`).
//!
//! Composes Burn `Autodiff<Bk>` through frozen post-core attention / norms /
//! block-attention with exact native MXFP8 `Bank` forward/backward and
//! register-only in-place E4M3 stochastic-rounding updates across any subset
//! of Inkling 2 Mini's native MXFP8 post-core layers (`L20..L23`).
//!
//! Updating `L20..L22` while keeping `L23` frozen removes `L23`'s unigram
//! output shortcut and routes all gradients through `L23`'s frozen global
//! attention back into `L20..L22`, delivering `12.7x` stronger single-pass
//! cross-phrasing `ParaQA` binding at `10.3x` lower outgoing voice drift
//! (`ho_KL`) and superior 80-turn multi-domain retention (Knowledge `87a9d5f4`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, anyhow, bail, ensure};
use burn::backend::Autodiff;
use burn::tensor::Tensor;
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{DType, FloatDType, IndexingUpdateOp, Int, TensorData};
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::models::inkling::bf16gemm::Bf16W;
use crate::models::inkling::burn::linear_bf16;
use crate::models::inkling::moegroup::gather_grouped_bf16_from_bf16;
use crate::models::inkling::seam::{Bk, client_of, handle_of, handle_of_any, tensor_of, tensor_of_dt};
use crate::models::inkling2_loop::attend::{Kv, RelProj};
use crate::models::inkling2_loop::head::RESIDUAL_EPS;
use crate::models::inkling2_loop::learn::{
    HEAD_CHUNK_ROWS, LearnConfig, LearnedMxfp8Expert, e4m3_byte_to_f32, e4m3_round_cpu,
    extract_active_expert_spans, launch_conv_step_bwd, launch_g_raw_matmul_unembed,
    launch_gather_weighted_grad, launch_mxfp8_expert_gin, launch_mxfp8_expert_update,
    launch_softcapped_swiglu_bf16, launch_softcapped_swiglu_bwd, score_head_only,
    slice_weight_grad_kernel, softmax_ce_softcap_bwd_kernel, softmax_kl_softcap_bwd_kernel,
};
use crate::models::inkling2_loop::moe::{Bank, FaultCell, Plan, Route, fault_cell, read_fault};
use crate::models::inkling2_loop::mxfp8::{pack_expert_into, unpack_expert};
use crate::models::inkling2_loop::session::{DeviceHead, MiniModel, Outer};
use crate::models::inkling2_loop::sliding::{Dims, SlidingProj, State as LayerState, conv_step_add};

type Ad = Autodiff<Bk>;
type Client = ComputeClient<cubecl::cuda::CudaRuntime>;

/// Maximum key rows materialized per tiled block when streaming over frozen
/// `L23` `Kv` segments during `sdpa_full_tiled_{fwd,bwd}` (`O(T)` memory).
const FULL_ATTN_KEY_TILE: usize = 256;

/// Captured frozen state entering `post[start_post_idx]` (Layer 20 in Mini), stored in BF16.
#[derive(Clone)]
pub struct PostCapture {
    pub blocks_bf16: Vec<Tensor<Bk, 2>>,
    pub x_bf16: Tensor<Bk, 2>,
}

impl PostCapture {
    pub fn from_f32(blocks: Vec<Tensor<Bk, 2>>, x: Tensor<Bk, 2>) -> Self {
        Self {
            blocks_bf16: blocks.into_iter().map(|b| b.cast(FloatDType::BF16)).collect(),
            x_bf16: x.cast(FloatDType::BF16),
        }
    }

    pub fn to_f32(&self) -> (Vec<Tensor<Bk, 2>>, Tensor<Bk, 2>) {
        (
            self.blocks_bf16
                .iter()
                .map(|b| b.clone().cast(FloatDType::F32))
                .collect(),
            self.x_bf16.clone().cast(FloatDType::F32),
        )
    }

    pub fn rows(&self) -> usize {
        self.x_bf16.dims()[0]
    }
}

/// Self-contained outgoing-token anchor (`<= 16` rows, zero KV dependency).
pub struct MultiAnchor {
    pub cap: PostCapture,
    pub rows: Vec<usize>,
    pub ref_logits: Vec<f32>,
}

/// Read-only pre-chunk carry state for one post-core layer (`L20..L23`) at prefix position `P`.
pub struct LayerCarry<'a> {
    /// Absolute sequence position before this chunk (`P`).
    pub pre_pos: usize,
    /// Carry-in convolution histories `[K, V, attn_sconv, mlp_sconv]`, each `[k - 1, C]`.
    pub pre_conv: [Tensor<Bk, 2>; 4],
    /// For sliding layers (`window = Some(w)`): the last `<= w - 1` prior `(K, V)` rows
    /// and their starting absolute position `kv_base` (`pre_pos - rows`).
    pub pre_kv_window: Option<(usize, Tensor<Bk, 2>, Tensor<Bk, 2>)>,
    /// For full-attention layers (`window = None`): read-only borrow of the existing `Kv`
    /// segments `[0..pre_pos]`, streamed in `FULL_ATTN_KEY_TILE` blocks (`O(T)` memory).
    pub pre_kv_full: Option<&'a Kv>,
}

/// Extract at most the last `max_rows` `(K, V)` rows from a `Kv` cache ending at `pre_pos`.
fn extract_trailing_kv(
    kv: &Kv,
    pre_pos: usize,
    max_rows: usize,
) -> Option<(usize, Tensor<Bk, 2>, Tensor<Bk, 2>)> {
    if pre_pos == 0 || max_rows == 0 || kv.rows() == 0 {
        return None;
    }
    let want_start = pre_pos.saturating_sub(max_rows).max(kv.base());
    if want_start >= pre_pos {
        return None;
    }
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    let mut first_abs: Option<usize> = None;
    for (seg_base, k_seg, v_seg) in kv.segments() {
        let [seg_len, kv_dim] = k_seg.dims();
        let seg_end = seg_base + seg_len;
        if seg_end <= want_start || seg_base >= pre_pos {
            continue;
        }
        let lo = want_start.saturating_sub(seg_base);
        let hi = pre_pos.min(seg_end) - seg_base;
        if hi <= lo {
            continue;
        }
        if first_abs.is_none() {
            first_abs = Some(seg_base + lo);
        }
        ks.push(k_seg.slice([lo..hi, 0..kv_dim]).cast(FloatDType::F32));
        vs.push(v_seg.slice([lo..hi, 0..kv_dim]).cast(FloatDType::F32));
    }
    if ks.is_empty() {
        return None;
    }
    let k_cat = if ks.len() == 1 {
        ks.pop().unwrap()
    } else {
        Tensor::cat(ks, 0)
    };
    let v_cat = if vs.len() == 1 {
        vs.pop().unwrap()
    } else {
        Tensor::cat(vs, 0)
    };
    Some((first_abs.unwrap(), k_cat, v_cat))
}

impl<'a> LayerCarry<'a> {
    /// Snapshot a sliding or full layer's pre-chunk state without mutating `state`.
    pub fn from_state(state: &'a LayerState, window: Option<usize>) -> Self {
        let pre_pos = state.pos;
        let pre_conv = [
            state.conv[0].clone().cast(FloatDType::F32),
            state.conv[1].clone().cast(FloatDType::F32),
            state.conv[2].clone().cast(FloatDType::F32),
            state.conv[3].clone().cast(FloatDType::F32),
        ];
        match window {
            Some(w) => Self {
                pre_pos,
                pre_conv,
                pre_kv_window: extract_trailing_kv(&state.kv, pre_pos, w.saturating_sub(1)),
                pre_kv_full: None,
            },
            None => Self {
                pre_pos,
                pre_conv,
                pre_kv_window: None,
                pre_kv_full: if pre_pos > 0 && state.kv.rows() > 0 {
                    Some(&state.kv)
                } else {
                    None
                },
            },
        }
    }
}

fn bf16w_to_f32_t(w: &Bf16W, dev: &burn::backend::cuda::CudaDevice, client: &Client) -> Tensor<Bk, 2> {
    tensor_of_dt(client.clone(), dev.clone(), w.h.clone(), w.n, w.k, DType::BF16)
        .cast(FloatDType::F32)
        .transpose()
}

fn rel_proj_to_f32_t(rp: &RelProj, dev: &burn::backend::cuda::CudaDevice, client: &Client) -> Tensor<Bk, 2> {
    tensor_of_dt(client.clone(), dev.clone(), rp.w.h.clone(), rp.w.n, rp.w.k, DType::BF16)
        .cast(FloatDType::F32)
        .slice([0..rp.rel_extent, 0..rp.d_rel])
        .transpose()
}

struct FrozenPostLayer {
    layer: usize,
    is_full: bool,
    dims: Dims,
    is_block_boundary: bool,
    log_alpha: f32,
    log_floor: f32,
    attn_q_single: Option<Tensor<Bk, 1>>,
    attn_q_triple: Option<[Tensor<Bk, 1>; 3]>,
    mlp_q: Tensor<Bk, 1>,
    attn_norm_single: Option<Tensor<Bk, 1>>,
    in_norm_triple: Option<[Tensor<Bk, 1>; 3]>,
    mlp_norm: Tensor<Bk, 1>,
    packed_all_t: Option<Tensor<Bk, 2>>,
    qgrs_t: Option<Tensor<Bk, 2>>,
    wk_t: Option<Tensor<Bk, 2>>,
    wv_t: Option<Tensor<Bk, 2>>,
    wo_t: Tensor<Bk, 2>,
    q_scale: Tensor<Bk, 3>,
    rel_scale: Tensor<Bk, 3>,
    rel_proj_t: Tensor<Bk, 2>,
    k_sconv: Option<Tensor<Bk, 2>>,
    v_sconv: Option<Tensor<Bk, 2>>,
    k_static: Option<Tensor<Bk, 2>>,
    v_static: Option<Tensor<Bk, 2>>,
    attn_sconv: Tensor<Bk, 2>,
    mlp_sconv: Tensor<Bk, 2>,
    router_w: Tensor<Bk, 2>, // [experts, hidden] F32
}

impl FrozenPostLayer {
    fn from_outer(outer: &Outer) -> Result<Self> {
        match outer {
            Outer::Sliding(sl) => {
                let dev = sl.mlp_sconv.device();
                let client = client_of(&sl.mlp_sconv);
                let (packed_all_t, qgrs_t, wk_t, wv_t) = match &sl.proj {
                    SlidingProj::PackedAll(w) => (Some(bf16w_to_f32_t(w, &dev, &client)), None, None, None),
                    SlidingProj::SplitKv { qgrs, wk, wv } => (
                        None,
                        Some(bf16w_to_f32_t(qgrs, &dev, &client)),
                        Some(bf16w_to_f32_t(wk, &dev, &client)),
                        Some(bf16w_to_f32_t(wv, &dev, &client)),
                    ),
                };
                let rw = sl.moe.router_w();
                let router_w = tensor_of_dt(client.clone(), dev.clone(), rw.h.clone(), rw.n, rw.k, DType::BF16)
                    .cast(FloatDType::F32)
                    .slice([0..sl.dims.experts, 0..sl.dims.hidden]);
                Ok(Self {
                    layer: sl.layer,
                    is_full: false,
                    dims: sl.dims,
                    is_block_boundary: sl.is_block_boundary(),
                    log_alpha: 0.0,
                    log_floor: 1.0,
                    attn_q_single: sl.attention_input.clone(),
                    attn_q_triple: None,
                    mlp_q: sl.mlp_input.clone(),
                    attn_norm_single: Some(sl.attn_norm.clone()),
                    in_norm_triple: None,
                    mlp_norm: sl.mlp_norm.clone(),
                    packed_all_t,
                    qgrs_t,
                    wk_t,
                    wv_t,
                    wo_t: bf16w_to_f32_t(&sl.wo, &dev, &client),
                    q_scale: sl.q_scale.clone(),
                    rel_scale: sl.rel_scale.clone(),
                    rel_proj_t: rel_proj_to_f32_t(&sl.rel_proj, &dev, &client),
                    k_sconv: Some(sl.k_sconv.clone()),
                    v_sconv: Some(sl.v_sconv.clone()),
                    k_static: None,
                    v_static: None,
                    attn_sconv: sl.attn_sconv.clone(),
                    mlp_sconv: sl.mlp_sconv.clone(),
                    router_w,
                })
            }
            Outer::Full(fl) => {
                let dev = fl.mlp_sconv.device();
                let client = client_of(&fl.mlp_sconv);
                let rw = fl.moe.router_w();
                let router_w = tensor_of_dt(client.clone(), dev.clone(), rw.h.clone(), rw.n, rw.k, DType::BF16)
                    .cast(FloatDType::F32)
                    .slice([0..fl.dims.experts, 0..fl.dims.hidden]);
                Ok(Self {
                    layer: fl.layer,
                    is_full: true,
                    dims: fl.dims,
                    is_block_boundary: fl.is_block_boundary(),
                    log_alpha: fl.log_alpha,
                    log_floor: fl.log_floor,
                    attn_q_single: None,
                    attn_q_triple: fl.attention_input.clone(),
                    mlp_q: fl.mlp_input.clone(),
                    attn_norm_single: None,
                    in_norm_triple: Some(fl.in_norm.clone()),
                    mlp_norm: fl.mlp_norm.clone(),
                    packed_all_t: None,
                    qgrs_t: Some(bf16w_to_f32_t(&fl.qgrs, &dev, &client)),
                    wk_t: Some(bf16w_to_f32_t(&fl.wk_proj, &dev, &client)),
                    wv_t: Some(bf16w_to_f32_t(&fl.wv_proj, &dev, &client)),
                    wo_t: bf16w_to_f32_t(&fl.wo, &dev, &client),
                    q_scale: fl.q_scale.clone(),
                    rel_scale: fl.rel_scale.clone(),
                    rel_proj_t: rel_proj_to_f32_t(&fl.rel_proj, &dev, &client),
                    k_sconv: None,
                    v_sconv: None,
                    k_static: Some(fl.k_static.clone()),
                    v_static: Some(fl.v_static.clone()),
                    attn_sconv: fl.attn_sconv.clone(),
                    mlp_sconv: fl.mlp_sconv.clone(),
                    router_w,
                })
            }
        }
    }
}

// ── Generic Burn forward ops (work for BOTH `Bk` and `Ad = Autodiff<Bk>`!) ──

fn b_rms_norm<B: burn::tensor::backend::Backend>(
    x: Tensor<B, 2>,
    gain: Tensor<B, 1>,
    eps: f64,
) -> Tensor<B, 2> {
    let denom = x.clone().powf_scalar(2.0).mean_dim(1).add_scalar(eps).sqrt();
    (x / denom) * gain.unsqueeze_dim(0)
}

fn b_unit_rms_3d<B: burn::tensor::backend::Backend>(x: Tensor<B, 3>, eps: f64) -> Tensor<B, 3> {
    let denom = x.clone().powf_scalar(2.0).mean_dim(2).add_scalar(eps).sqrt();
    x / denom
}

fn b_l2_clip_3d<B: burn::tensor::backend::Backend>(x: Tensor<B, 3>, thr: f32) -> Tensor<B, 3> {
    let norm = x.clone().powf_scalar(2.0).sum_dim(2).sqrt();
    let f = (norm.clone().ones_like().mul_scalar(thr) / norm.add_scalar(1e-6)).clamp_max(1.0);
    x * f
}

fn b_block_attention<B: burn::tensor::backend::Backend>(
    query: Tensor<B, 1>,
    blocks: &[Tensor<B, 2>],
    partial: Tensor<B, 2>,
) -> Tensor<B, 2> {
    let [t, h] = partial.dims();
    let mut all: Vec<Tensor<B, 3>> = blocks
        .iter()
        .map(|b| b.clone().reshape([t, 1, h]))
        .collect();
    all.push(partial.reshape([t, 1, h]));
    let normed = b_unit_rms_3d(Tensor::cat(all, 1), RESIDUAL_EPS);
    let logits = (normed.clone() * query.reshape([1, 1, h]))
        .sum_dim(2)
        .mul_scalar((h as f32).powf(-0.5));
    let p = softmax(logits, 1);
    (normed * p).sum_dim(1).reshape([t, h])
}

fn b_sconv_with_hist<B: burn::tensor::backend::Backend>(
    x: Tensor<B, 2>,
    hist: Option<Tensor<B, 2>>,
    w: Tensor<B, 2>,
    scale: f32,
) -> Tensor<B, 2> {
    let [t, c] = x.dims();
    let [_, k] = w.dims();
    let keep = k - 1;
    let dev = x.device();
    let all = if keep > 0 {
        let prefix = hist.unwrap_or_else(|| Tensor::zeros([keep, c], &dev));
        Tensor::cat(vec![prefix, x.clone()], 0)
    } else {
        x.clone()
    };
    let mut acc = x;
    for j in 0..k {
        let rows = all.clone().slice([j..j + t, 0..c]);
        let tap = w.clone().slice([0..c, j..j + 1]).transpose();
        acc = acc + rows * tap;
    }
    acc.mul_scalar(scale)
}

fn b_dconv_with_hist<B: burn::tensor::backend::Backend>(
    x: Tensor<B, 2>,
    hist: Option<Tensor<B, 2>>,
    dynamic: Tensor<B, 2>,
    stat: Tensor<B, 2>,
    heads: usize,
    k: usize,
) -> Tensor<B, 2> {
    let [t, c] = x.dims();
    let hd = c / heads;
    let keep = k - 1;
    let dev = x.device();
    let all = if keep > 0 {
        let prefix = hist.unwrap_or_else(|| Tensor::zeros([keep, c], &dev));
        Tensor::cat(vec![prefix, x.clone()], 0)
    } else {
        x.clone()
    };
    let dynamic = dynamic.reshape([t, heads, k]);
    let mut acc: Tensor<B, 3> = Tensor::zeros([t, heads, hd], &dev);
    for lag in 0..k {
        let rows = all
            .clone()
            .slice([keep - lag..keep - lag + t, 0..c])
            .reshape([t, heads, hd]);
        let ws = stat.clone().slice([lag..lag + 1, 0..c]).reshape([1, heads, hd]);
        let wd = dynamic.clone().slice([0..t, 0..heads, lag..lag + 1]);
        acc = acc + rows.clone() * ws + rows * wd;
    }
    (acc.reshape([t, c]) + x).div_scalar(((2 * k + 1) as f32).sqrt())
}

fn repeat_kv_heads<B: burn::tensor::backend::Backend>(
    x: Tensor<B, 3>, // [len, kvh, hd]
    heads: usize,
) -> Tensor<B, 3> {
    let [len, kvh, hd] = x.dims();
    let rep = heads / kvh;
    if rep == 1 {
        x.swap_dims(0, 1)
    } else {
        x.reshape([len, kvh, 1, hd])
            .repeat_dim(2, rep)
            .reshape([len, heads, hd])
            .swap_dims(0, 1)
    }
}

/// Differentiable sliding-window SDPA with optional frozen prefix window
/// `pre_kv = Some((kv_base, k_pre, v_pre))` (`<= window - 1` rows).
fn b_sdpa_sliding<B: burn::tensor::backend::Backend>(
    q: Tensor<B, 3>,          // [t, heads, hd]
    k_new: Tensor<B, 3>,      // [t, kvh, hd]
    v_new: Tensor<B, 3>,      // [t, kvh, hd]
    rel: Tensor<B, 3>,        // [t, heads, d_rel]
    rel_proj_t: Tensor<B, 2>, // [d_rel, rel_extent]
    sinks: Tensor<B, 2>,      // [t, heads]
    window: usize,
    pre_pos: usize,
    pre_kv: Option<(usize, Tensor<B, 3>, Tensor<B, 3>)>,
) -> Tensor<B, 2> {
    let [t, heads, hd] = q.dims();
    let [_, _, d_rel] = rel.dims();
    let [_, rel_extent] = rel_proj_t.dims();
    let dev = q.device();

    let (kv_base, k_all, v_all) = match pre_kv {
        Some((base, kp, vp)) => (
            base,
            Tensor::cat(vec![kp, k_new], 0),
            Tensor::cat(vec![vp, v_new], 0),
        ),
        None => (pre_pos, k_new, v_new),
    };
    let k_len = k_all.dims()[0];
    let k_h = repeat_kv_heads(k_all, heads); // [heads, k_len, hd]
    let v_h = repeat_kv_heads(v_all, heads); // [heads, k_len, hd]
    let q_h = q.swap_dims(0, 1); // [heads, t, hd]

    let mut scores = q_h
        .matmul(k_h.swap_dims(1, 2))
        .mul_scalar((hd as f32).powf(-0.5)); // [heads, t, k_len]

    let bias_table = rel
        .reshape([t * heads, d_rel])
        .matmul(rel_proj_t)
        .reshape([t, heads, rel_extent])
        .swap_dims(0, 1); // [heads, t, rel_extent]
    let mut idx_v = vec![0i32; heads * t * k_len];
    let mut bmask_v = vec![0.0f32; t * k_len];
    let mut vmask_v = vec![0.0f32; t * k_len];
    for p in 0..t {
        let abs_p = pre_pos + p;
        for j in 0..k_len {
            let abs_j = kv_base + j;
            let visible = abs_p >= abs_j && (abs_p - abs_j) < window;
            vmask_v[p * k_len + j] = if visible { 0.0 } else { -1.0e9 };
            if visible {
                let dist = abs_p - abs_j;
                if dist < rel_extent {
                    bmask_v[p * k_len + j] = 1.0;
                    for h_i in 0..heads {
                        idx_v[(h_i * t + p) * k_len + j] = dist as i32;
                    }
                }
            }
        }
    }
    let idx_t = Tensor::<B, 3, Int>::from_data(TensorData::new(idx_v, [heads, t, k_len]), &dev);
    let bmask_t = Tensor::<B, 3>::from_data(TensorData::new(bmask_v, [1, t, k_len]), &dev);
    let vmask_t = Tensor::<B, 3>::from_data(TensorData::new(vmask_v, [1, t, k_len]), &dev);
    let rel_bias = bias_table.gather(2, idx_t) * bmask_t;
    scores = scores + rel_bias + vmask_t;

    let sink_col = sinks.swap_dims(0, 1).reshape([heads, t, 1]);
    let probs_all = softmax(Tensor::cat(vec![scores, sink_col], 2), 2);
    let probs = probs_all.slice([0..heads, 0..t, 0..k_len]);
    probs.matmul(v_h).swap_dims(0, 1).reshape([t, heads * hd])
}

/// Exact `O(T)` memory FlashAttention-2 streaming online-softmax forward for full-attention
/// (`L23`) over arbitrary frozen `Kv` segments `[0..pre_pos]` + causal in-chunk `[pre_pos..pre_pos+t]`.
///
/// Returns `(out: [t, heads * hd], lse: [heads, t, 1])`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sdpa_full_tiled_fwd(
    q: &Tensor<Bk, 3>,          // [t, heads, hd]
    k_new: &Tensor<Bk, 3>,      // [t, kvh, hd]
    v_new: &Tensor<Bk, 3>,      // [t, kvh, hd]
    rel: &Tensor<Bk, 3>,        // [t, heads, d_rel]
    rel_proj_t: &Tensor<Bk, 2>, // [d_rel, rel_extent]
    sinks: &Tensor<Bk, 2>,      // [t, heads]
    pre_kv: Option<&Kv>,
    pre_pos: usize,
) -> (Tensor<Bk, 2>, Tensor<Bk, 3>) {
    let [t, heads, hd] = q.dims();
    let [_, kvh, _] = k_new.dims();
    let [_, _, d_rel] = rel.dims();
    let [_, rel_extent] = rel_proj_t.dims();
    let dev = q.device();
    let scale = (hd as f32).powf(-0.5);

    let q_h = q.clone().swap_dims(0, 1); // [heads, t, hd]
    let bias_table = rel
        .clone()
        .reshape([t * heads, d_rel])
        .matmul(rel_proj_t.clone())
        .reshape([t, heads, rel_extent])
        .swap_dims(0, 1); // [heads, t, rel_extent]

    // Initialize online softmax with the sink column (`exp(sinks - m)` -> `l = 1.0`, `o = 0`).
    let mut m_max = sinks.clone().swap_dims(0, 1).reshape([heads, t, 1]);
    let mut l_sum = Tensor::<Bk, 3>::ones([heads, t, 1], &dev);
    let mut o_acc = Tensor::<Bk, 3>::zeros([heads, t, hd], &dev);

    let mut fold_tile = |blk_abs: usize,
                         k_blk: Tensor<Bk, 3>,
                         v_blk: Tensor<Bk, 3>,
                         is_causal_in_chunk: bool| {
        let bk = k_blk.dims()[0];
        let k_h = repeat_kv_heads(k_blk, heads);
        let v_h = repeat_kv_heads(v_blk, heads);
        let mut scores = q_h.clone().matmul(k_h.swap_dims(1, 2)).mul_scalar(scale);

        let min_dist = pre_pos.saturating_sub(blk_abs + bk.saturating_sub(1));
        if is_causal_in_chunk || min_dist < rel_extent {
            let mut idx_v = vec![0i32; heads * t * bk];
            let mut bmask_v = vec![0.0f32; t * bk];
            let mut vmask_v = if is_causal_in_chunk {
                vec![0.0f32; t * bk]
            } else {
                Vec::new()
            };
            for p in 0..t {
                let abs_p = pre_pos + p;
                for j in 0..bk {
                    let abs_j = blk_abs + j;
                    let visible = !is_causal_in_chunk || abs_p >= abs_j;
                    if is_causal_in_chunk {
                        vmask_v[p * bk + j] = if visible { 0.0 } else { -1.0e9 };
                    }
                    if visible {
                        let dist = abs_p - abs_j;
                        if dist < rel_extent {
                            bmask_v[p * bk + j] = 1.0;
                            for h_i in 0..heads {
                                idx_v[(h_i * t + p) * bk + j] = dist as i32;
                            }
                        }
                    }
                }
            }
            let idx_t = Tensor::<Bk, 3, Int>::from_data(TensorData::new(idx_v, [heads, t, bk]), &dev);
            let bmask_t = Tensor::<Bk, 3>::from_data(TensorData::new(bmask_v, [1, t, bk]), &dev);
            scores = scores + bias_table.clone().gather(2, idx_t) * bmask_t;
            if is_causal_in_chunk {
                let vmask_t = Tensor::<Bk, 3>::from_data(TensorData::new(vmask_v, [1, t, bk]), &dev);
                scores = scores + vmask_t;
            }
        }

        let tile_max = scores.clone().max_dim(2);
        let m_new = m_max.clone().max_pair(tile_max);
        let alpha = (m_max.clone() - m_new.clone()).exp();
        let p = (scores - m_new.clone()).exp();
        l_sum = l_sum.clone() * alpha.clone() + p.clone().sum_dim(2);
        o_acc = o_acc.clone() * alpha + p.matmul(v_h);
        m_max = m_new;
    };

    if let Some(kv) = pre_kv {
        for (seg_base, k_seg, v_seg) in kv.segments() {
            if seg_base >= pre_pos {
                break;
            }
            let [seg_len, kv_dim] = k_seg.dims();
            let valid = (pre_pos - seg_base).min(seg_len);
            let mut off = 0usize;
            while off < valid {
                let hi = (off + FULL_ATTN_KEY_TILE).min(valid);
                let bk = hi - off;
                let kb = k_seg
                    .clone()
                    .slice([off..hi, 0..kv_dim])
                    .cast(FloatDType::F32)
                    .reshape([bk, kvh, hd]);
                let vb = v_seg
                    .clone()
                    .slice([off..hi, 0..kv_dim])
                    .cast(FloatDType::F32)
                    .reshape([bk, kvh, hd]);
                fold_tile(seg_base + off, kb, vb, false);
                off = hi;
            }
        }
    }

    fold_tile(pre_pos, k_new.clone(), v_new.clone(), true);

    let out = (o_acc / l_sum.clone()).swap_dims(0, 1).reshape([t, heads * hd]);
    let lse = m_max + l_sum.log();
    (out, lse)
}

/// Exact `O(T)` memory FlashAttention-2 analytical backward for full-attention (`L23`)
/// matching [`sdpa_full_tiled_fwd`].
///
/// Returns `(g_q [t, heads, hd], g_k_new [t, kvh, hd], g_v_new [t, kvh, hd], g_rel [t, heads, d_rel], g_sinks [t, heads])`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sdpa_full_tiled_bwd(
    q: &Tensor<Bk, 3>,          // [t, heads, hd]
    k_new: &Tensor<Bk, 3>,      // [t, kvh, hd]
    v_new: &Tensor<Bk, 3>,      // [t, kvh, hd]
    rel: &Tensor<Bk, 3>,        // [t, heads, d_rel]
    rel_proj_t: &Tensor<Bk, 2>, // [d_rel, rel_extent]
    sinks: &Tensor<Bk, 2>,      // [t, heads]
    out: &Tensor<Bk, 2>,        // [t, heads * hd]
    lse: &Tensor<Bk, 3>,        // [heads, t, 1]
    g_out: &Tensor<Bk, 2>,      // [t, heads * hd]
    pre_kv: Option<&Kv>,
    pre_pos: usize,
) -> (
    Tensor<Bk, 3>,
    Tensor<Bk, 3>,
    Tensor<Bk, 3>,
    Tensor<Bk, 3>,
    Tensor<Bk, 2>,
) {
    let [t, heads, hd] = q.dims();
    let [_, kvh, _] = k_new.dims();
    let [_, _, d_rel] = rel.dims();
    let [_, rel_extent] = rel_proj_t.dims();
    let rep = heads / kvh;
    let dev = q.device();
    let scale = (hd as f32).powf(-0.5);

    let q_h = q.clone().swap_dims(0, 1);
    let o_h = out.clone().reshape([t, heads, hd]).swap_dims(0, 1);
    let go_h = g_out.clone().reshape([t, heads, hd]).swap_dims(0, 1);
    let d_row = (o_h * go_h.clone()).sum_dim(2); // [heads, t, 1]

    let bias_table = rel
        .clone()
        .reshape([t * heads, d_rel])
        .matmul(rel_proj_t.clone())
        .reshape([t, heads, rel_extent])
        .swap_dims(0, 1);

    let mut g_q_h = Tensor::<Bk, 3>::zeros([heads, t, hd], &dev);
    let mut g_bias_table = Tensor::<Bk, 3>::zeros([heads, t, rel_extent], &dev);

    let mut bwd_tile = |blk_abs: usize,
                        k_blk: Tensor<Bk, 3>,
                        v_blk: Tensor<Bk, 3>,
                        is_causal_in_chunk: bool|
     -> (Tensor<Bk, 3>, Tensor<Bk, 3>) {
        let bk = k_blk.dims()[0];
        let k_h = repeat_kv_heads(k_blk, heads);
        let v_h = repeat_kv_heads(v_blk, heads);
        let mut scores = q_h.clone().matmul(k_h.clone().swap_dims(1, 2)).mul_scalar(scale);

        let min_dist = pre_pos.saturating_sub(blk_abs + bk.saturating_sub(1));
        let has_rel = is_causal_in_chunk || min_dist < rel_extent;
        let mut idx_opt: Option<Tensor<Bk, 3, Int>> = None;
        let mut bmask_opt: Option<Tensor<Bk, 3>> = None;
        if has_rel {
            let mut idx_v = vec![0i32; heads * t * bk];
            let mut bmask_v = vec![0.0f32; t * bk];
            let mut vmask_v = if is_causal_in_chunk {
                vec![0.0f32; t * bk]
            } else {
                Vec::new()
            };
            for p in 0..t {
                let abs_p = pre_pos + p;
                for j in 0..bk {
                    let abs_j = blk_abs + j;
                    let visible = !is_causal_in_chunk || abs_p >= abs_j;
                    if is_causal_in_chunk {
                        vmask_v[p * bk + j] = if visible { 0.0 } else { -1.0e9 };
                    }
                    if visible {
                        let dist = abs_p - abs_j;
                        if dist < rel_extent {
                            bmask_v[p * bk + j] = 1.0;
                            for h_i in 0..heads {
                                idx_v[(h_i * t + p) * bk + j] = dist as i32;
                            }
                        }
                    }
                }
            }
            let idx_t = Tensor::<Bk, 3, Int>::from_data(TensorData::new(idx_v, [heads, t, bk]), &dev);
            let bmask_t = Tensor::<Bk, 3>::from_data(TensorData::new(bmask_v, [1, t, bk]), &dev);
            scores = scores + bias_table.clone().gather(2, idx_t.clone()) * bmask_t.clone();
            if is_causal_in_chunk {
                let vmask_t = Tensor::<Bk, 3>::from_data(TensorData::new(vmask_v, [1, t, bk]), &dev);
                scores = scores + vmask_t;
            }
            idx_opt = Some(idx_t);
            bmask_opt = Some(bmask_t);
        }

        let p = (scores - lse.clone()).exp();
        let d_p = go_h.clone().matmul(v_h.swap_dims(1, 2));
        let d_s = p.clone() * (d_p - d_row.clone());
        g_q_h = g_q_h.clone() + d_s.clone().matmul(k_h).mul_scalar(scale);

        if let (Some(idx_t), Some(bmask_t)) = (idx_opt, bmask_opt) {
            let masked_ds = d_s.clone() * bmask_t;
            g_bias_table = g_bias_table.clone().scatter(2, idx_t, masked_ds, IndexingUpdateOp::Add);
        }
        (d_s, p)
    };

    if let Some(kv) = pre_kv {
        for (seg_base, k_seg, v_seg) in kv.segments() {
            if seg_base >= pre_pos {
                break;
            }
            let [seg_len, kv_dim] = k_seg.dims();
            let valid = (pre_pos - seg_base).min(seg_len);
            let mut off = 0usize;
            while off < valid {
                let hi = (off + FULL_ATTN_KEY_TILE).min(valid);
                let bk = hi - off;
                let kb = k_seg
                    .clone()
                    .slice([off..hi, 0..kv_dim])
                    .cast(FloatDType::F32)
                    .reshape([bk, kvh, hd]);
                let vb = v_seg
                    .clone()
                    .slice([off..hi, 0..kv_dim])
                    .cast(FloatDType::F32)
                    .reshape([bk, kvh, hd]);
                let _ = bwd_tile(seg_base + off, kb, vb, false);
                off = hi;
            }
        }
    }

    let (d_s_new, p_new) = bwd_tile(pre_pos, k_new.clone(), v_new.clone(), true);
    let g_k_heads = d_s_new.swap_dims(1, 2).matmul(q_h).mul_scalar(scale);
    let g_v_heads = p_new.swap_dims(1, 2).matmul(go_h);
    let g_k_new = if rep == 1 {
        g_k_heads.swap_dims(0, 1)
    } else {
        g_k_heads
            .reshape([kvh, rep, t, hd])
            .sum_dim(1)
            .reshape([kvh, t, hd])
            .swap_dims(0, 1)
    };
    let g_v_new = if rep == 1 {
        g_v_heads.swap_dims(0, 1)
    } else {
        g_v_heads
            .reshape([kvh, rep, t, hd])
            .sum_dim(1)
            .reshape([kvh, t, hd])
            .swap_dims(0, 1)
    };

    let sinks_h = sinks.clone().swap_dims(0, 1).reshape([heads, t, 1]);
    let p_sink = (sinks_h - lse.clone()).exp();
    let g_sinks = (p_sink * d_row).neg().reshape([heads, t]).swap_dims(0, 1);

    let g_rel = g_bias_table
        .swap_dims(0, 1)
        .reshape([t * heads, rel_extent])
        .matmul(rel_proj_t.clone().transpose())
        .reshape([t, heads, d_rel]);

    let g_q = g_q_h.swap_dims(0, 1);
    (g_q, g_k_new, g_v_new, g_rel, g_sinks)
}

/// Forward pre-MoE for a `Sliding` layer (generic over `Bk` or `Ad`).
fn pre_moe_sliding<B: burn::tensor::backend::Backend>(
    fl: &FrozenPostLayer,
    x_in: Tensor<B, 2>,
    blocks: &[Tensor<B, 2>],
    carry: Option<&LayerCarry<'_>>,
) -> (Vec<Tensor<B, 2>>, Tensor<B, 2>, Tensor<B, 2>)
where
    B: LiftFromBk,
{
    let d = fl.dims;
    let [t, _] = x_in.dims();
    let (heads, kvh, hd) = (d.heads, d.kv_heads, d.head_dim);
    let (q_dim, kv_dim, rel_dim) = (d.q_dim(), d.kv_dim(), heads * d.d_rel);
    let gate_off = q_dim;
    let rel_off = 2 * q_dim;
    let sink_off = rel_off + rel_dim;

    let pre_pos = carry.map_or(0, |c| c.pre_pos);
    let h_k = carry.map(|c| B::lift(&c.pre_conv[0]));
    let h_v = carry.map(|c| B::lift(&c.pre_conv[1]));
    let h_attn = carry.map(|c| B::lift(&c.pre_conv[2]));
    let pre_kv = carry.and_then(|c| {
        c.pre_kv_window.as_ref().map(|(base, kp, vp)| {
            let p_len = kp.dims()[0];
            (
                *base,
                B::lift(kp).reshape([p_len, kvh, hd]),
                B::lift(vp).reshape([p_len, kvh, hd]),
            )
        })
    });

    let h_in = match &fl.attn_q_single {
        Some(q) => b_block_attention(B::lift(q), blocks, x_in.clone()),
        None => x_in.clone(),
    };
    let hn = b_rms_norm(h_in, B::lift(fl.attn_norm_single.as_ref().unwrap()), d.eps);
    let (q_raw, gate, rel_raw, sinks, k_raw, v_raw) = if let Some(w_all) = &fl.packed_all_t {
        let all = hn.matmul(B::lift(w_all));
        let k_off = sink_off + heads;
        let v_off = k_off + kv_dim;
        (
            all.clone().slice([0..t, 0..q_dim]).reshape([t, heads, hd]),
            all.clone().slice([0..t, gate_off..gate_off + q_dim]),
            all.clone().slice([0..t, rel_off..rel_off + rel_dim]).reshape([t, heads, d.d_rel]),
            all.clone().slice([0..t, sink_off..sink_off + heads]),
            all.clone().slice([0..t, k_off..k_off + kv_dim]),
            all.slice([0..t, v_off..v_off + kv_dim]),
        )
    } else {
        let packed = hn.clone().matmul(B::lift(fl.qgrs_t.as_ref().unwrap()));
        let k_raw = hn.clone().matmul(B::lift(fl.wk_t.as_ref().unwrap()));
        let v_raw = hn.matmul(B::lift(fl.wv_t.as_ref().unwrap()));
        (
            packed.clone().slice([0..t, 0..q_dim]).reshape([t, heads, hd]),
            packed.clone().slice([0..t, gate_off..gate_off + q_dim]),
            packed.clone().slice([0..t, rel_off..rel_off + rel_dim]).reshape([t, heads, d.d_rel]),
            packed.slice([0..t, sink_off..sink_off + heads]),
            k_raw,
            v_raw,
        )
    };
    let k_conv = b_sconv_with_hist(k_raw, h_k, B::lift(fl.k_sconv.as_ref().unwrap()), d.conv_scale())
        .reshape([t, kvh, hd]);
    let v_conv = b_sconv_with_hist(v_raw, h_v, B::lift(fl.v_sconv.as_ref().unwrap()), d.conv_scale())
        .reshape([t, kvh, hd]);
    let q = b_l2_clip_3d(q_raw * B::lift(&fl.q_scale), d.qk_clip);
    let k = b_l2_clip_3d(k_conv, d.qk_clip);
    let v = b_unit_rms_3d(v_conv, d.eps);
    let rel = b_l2_clip_3d(rel_raw * B::lift(&fl.rel_scale), d.rel_clip);
    let sdpa_out = b_sdpa_sliding(
        q,
        k,
        v,
        rel,
        B::lift(&fl.rel_proj_t),
        sinks,
        d.window,
        pre_pos,
        pre_kv,
    );
    let attn = (sdpa_out * sigmoid(gate)).matmul(B::lift(&fl.wo_t));

    let attn_conv = b_sconv_with_hist(attn, h_attn, B::lift(&fl.attn_sconv), d.conv_scale());
    let mut new_blocks = blocks.to_vec();
    let residual = if fl.is_block_boundary {
        new_blocks.push(x_in);
        attn_conv
    } else {
        x_in + attn_conv
    };
    let mlp_input = b_block_attention(B::lift(&fl.mlp_q), &new_blocks, residual.clone());
    let mn = b_rms_norm(mlp_input, B::lift(&fl.mlp_norm), d.eps);
    (new_blocks, residual, mn)
}

/// Forward pre-SDPA projections for a `Full` layer (`L23`), returning `(q, k, v, rel, sinks, gate)`.
fn full_pre_sdpa<B: burn::tensor::backend::Backend>(
    fl: &FrozenPostLayer,
    x_in: Tensor<B, 2>,
    blocks: &[Tensor<B, 2>],
    carry: Option<&LayerCarry<'_>>,
) -> (
    Tensor<B, 3>,
    Tensor<B, 3>,
    Tensor<B, 3>,
    Tensor<B, 3>,
    Tensor<B, 2>,
    Tensor<B, 2>,
)
where
    B: LiftFromBk,
{
    let d = fl.dims;
    let [t, _] = x_in.dims();
    let dev = x_in.device();
    let (heads, kvh, hd) = (d.heads, d.kv_heads, d.head_dim);
    let (q_dim, kv_dim, rel_dim) = (d.q_dim(), d.kv_dim(), heads * d.d_rel);
    let gate_off = q_dim;
    let rel_off = 2 * q_dim;
    let sink_off = rel_off + rel_dim;
    let pre_pos = carry.map_or(0, |c| c.pre_pos);
    let h_k = carry.map(|c| B::lift(&c.pre_conv[0]));
    let h_v = carry.map(|c| B::lift(&c.pre_conv[1]));

    let inputs = match &fl.attn_q_triple {
        Some(qs) => [
            b_block_attention(B::lift(&qs[0]), blocks, x_in.clone()),
            b_block_attention(B::lift(&qs[1]), blocks, x_in.clone()),
            b_block_attention(B::lift(&qs[2]), blocks, x_in.clone()),
        ],
        None => [x_in.clone(), x_in.clone(), x_in.clone()],
    };
    let in_n = fl.in_norm_triple.as_ref().unwrap();
    let qn = b_rms_norm(inputs[0].clone(), B::lift(&in_n[0]), d.eps);
    let kn = b_rms_norm(inputs[1].clone(), B::lift(&in_n[1]), d.eps);
    let vn = b_rms_norm(inputs[2].clone(), B::lift(&in_n[2]), d.eps);

    let packed = qn.matmul(B::lift(fl.qgrs_t.as_ref().unwrap()));
    let kp = kn.matmul(B::lift(fl.wk_t.as_ref().unwrap()));
    let vp = vn.matmul(B::lift(fl.wv_t.as_ref().unwrap()));

    let q_raw = packed.clone().slice([0..t, 0..q_dim]).reshape([t, heads, hd]);
    let gate = packed.clone().slice([0..t, gate_off..gate_off + q_dim]);
    let rel_raw = packed
        .clone()
        .slice([0..t, rel_off..rel_off + rel_dim])
        .reshape([t, heads, d.d_rel]);
    let sinks = packed.slice([0..t, sink_off..sink_off + heads]);

    let tau_v: Vec<f32> = (0..t)
        .map(|r| {
            let p = ((pre_pos + r + 1) as f32 / fl.log_floor).max(1.0);
            1.0 + fl.log_alpha * p.ln()
        })
        .collect();
    let tau = Tensor::<B, 3>::from_data(TensorData::new(tau_v, [t, 1, 1]), &dev);
    let q = b_l2_clip_3d(q_raw * B::lift(&fl.q_scale), d.qk_clip) * tau.clone();
    let rel = b_l2_clip_3d(rel_raw * B::lift(&fl.rel_scale), d.rel_clip) * tau;

    let dyn_n = kvh * d.kernel;
    let k_conv = b_dconv_with_hist(
        kp.clone().slice([0..t, 0..kv_dim]),
        h_k,
        kp.slice([0..t, kv_dim..kv_dim + dyn_n]),
        B::lift(fl.k_static.as_ref().unwrap()),
        kvh,
        d.kernel,
    );
    let v_conv = b_dconv_with_hist(
        vp.clone().slice([0..t, 0..kv_dim]),
        h_v,
        vp.slice([0..t, kv_dim..kv_dim + dyn_n]),
        B::lift(fl.v_static.as_ref().unwrap()),
        kvh,
        d.kernel,
    );
    let k = b_l2_clip_3d(k_conv.reshape([t, kvh, hd]), d.qk_clip);
    let v = b_unit_rms_3d(v_conv.reshape([t, kvh, hd]), d.eps);
    (q, k, v, rel, sinks, gate)
}

/// Forward post-SDPA tail of a `Full` layer (`L23`), from `(sdpa_out, gate, x_in, blocks)`
/// to `(new_blocks, residual, mn)`.
fn full_post_sdpa<B: burn::tensor::backend::Backend>(
    fl: &FrozenPostLayer,
    sdpa_out: Tensor<B, 2>,
    gate: Tensor<B, 2>,
    x_in: Tensor<B, 2>,
    blocks: &[Tensor<B, 2>],
    carry: Option<&LayerCarry<'_>>,
) -> (Vec<Tensor<B, 2>>, Tensor<B, 2>, Tensor<B, 2>)
where
    B: LiftFromBk,
{
    let d = fl.dims;
    let h_attn = carry.map(|c| B::lift(&c.pre_conv[2]));
    let attn = (sdpa_out * sigmoid(gate)).matmul(B::lift(&fl.wo_t));
    let attn_conv = b_sconv_with_hist(attn, h_attn, B::lift(&fl.attn_sconv), d.conv_scale());
    let mut new_blocks = blocks.to_vec();
    let residual = if fl.is_block_boundary {
        new_blocks.push(x_in);
        attn_conv
    } else {
        x_in + attn_conv
    };
    let mlp_input = b_block_attention(B::lift(&fl.mlp_q), &new_blocks, residual.clone());
    let mn = b_rms_norm(mlp_input, B::lift(&fl.mlp_norm), d.eps);
    (new_blocks, residual, mn)
}

trait LiftFromBk: burn::tensor::backend::Backend {
    fn lift<const D: usize>(t: &Tensor<Bk, D>) -> Tensor<Self, D>;
}

impl LiftFromBk for Bk {
    fn lift<const D: usize>(t: &Tensor<Bk, D>) -> Tensor<Bk, D> {
        t.clone()
    }
}

impl LiftFromBk for Ad {
    fn lift<const D: usize>(t: &Tensor<Bk, D>) -> Tensor<Ad, D> {
        Tensor::<Ad, D>::from_inner(t.clone())
    }
}

/// GPU scatter-add of expert input gradients `[m_max, H]` back to `[t, H]` using per-token
/// precomputed slot indices `tok_slots [t, top_k]` (`0xFFFF_FFFF` for absent). Zero atomics!
#[cube(launch_unchecked, address_type = "dynamic")]
fn scatter_tok_slots_sum_kernel(
    g_gate: &Array<f32>,
    g_up: &Array<f32>,
    tok_slots: &Array<u32>,
    out: &mut Array<f32>,
    t: usize,
    #[comptime] h: usize,
    #[comptime] top_k: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < t * h {
        let r = idx / h;
        let c = idx % h;
        let mut acc = 0.0f32;
        for s in 0usize..top_k {
            let sr = tok_slots[r * top_k + s];
            if sr != 0xFFFF_FFFFu32 {
                let p = (sr as usize) * h + c;
                acc += g_gate[p] + g_up[p];
            }
        }
        out[idx] = acc;
    }
}

/// GPU dot product per `(r, s)` between `g_acc[r, :]` and `y_e[tok_slots[r, s], :]` -> `g_w[r, s]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn router_gw_dot_kernel(
    g_acc: &Array<f32>,
    y_e: &Array<f32>,
    tok_slots: &Array<u32>,
    g_w: &mut Array<f32>,
    t: usize,
    #[comptime] h: usize,
    #[comptime] top_k: usize,
) {
    let idx = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let mut smem = SharedMemory::<f32>::new(256usize);
    if idx < t * top_k {
        let r = idx / top_k;
        let sr = tok_slots[idx];
        let mut acc = 0.0f32;
        if sr != 0xFFFF_FFFFu32 {
            let mut c = tid;
            while c < h {
                acc += g_acc[r * h + c] * y_e[(sr as usize) * h + c];
                c += 256usize;
            }
        }
        smem[tid] = acc;
    } else {
        smem[tid] = 0.0f32;
    }
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            let other = smem[tid + stride];
            smem[tid] = smem[tid] + other;
        }
        sync_cube();
        stride = stride / 2usize;
    }
    if tid == 0usize && idx < t * top_k {
        g_w[idx] = smem[0usize];
    }
}

/// Build `[t, top_k]` GPU slot-index table and host expert-id table from `Plan`.
fn build_tok_slots(client: &Client, plan: &Plan, t: usize, top_k: usize) -> Result<(Handle, Vec<u32>)> {
    let m_max = plan.max_tiles * 16;
    let row_src_b = client
        .read_one(plan.row_src.clone())
        .map_err(|e| anyhow!("read row_src: {e:?}"))?;
    let row_src: Vec<u32> = row_src_b
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let ts_b = client
        .read_one(plan.tile_slot.clone())
        .map_err(|e| anyhow!("read tile_slot: {e:?}"))?;
    let tile_slot: Vec<u32> = ts_b
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    let mut tok_slots = vec![0xFFFF_FFFFu32; t * top_k];
    let mut slot_experts = vec![0u32; t * top_k];
    let mut counts = vec![0usize; t];
    for sr in 0..m_max {
        let r = row_src[sr] as usize;
        if r < t {
            let s = counts[r];
            if s < top_k {
                let expert = tile_slot[sr / 16] >> 16;
                tok_slots[r * top_k + s] = sr as u32;
                slot_experts[r * top_k + s] = expert;
                counts[r] = s + 1;
            }
        }
    }
    let h_slots = client.create_from_slice(u32::as_bytes(&tok_slots));
    Ok((h_slots, slot_experts))
}

enum LayerForwardGraph {
    Sliding {
        x_in_ad: Tensor<Ad, 2>,
        blocks_in_ad: Vec<Tensor<Ad, 2>>,
        new_blocks_ad: Vec<Tensor<Ad, 2>>,
        residual_ad: Tensor<Ad, 2>,
        mn_ad: Tensor<Ad, 2>,
    },
    Full {
        x_in_ad: Tensor<Ad, 2>,
        blocks_in_ad: Vec<Tensor<Ad, 2>>,
        q_ad: Tensor<Ad, 3>,
        k_ad: Tensor<Ad, 3>,
        v_ad: Tensor<Ad, 3>,
        rel_ad: Tensor<Ad, 3>,
        sinks_ad: Tensor<Ad, 2>,
        gate_ad: Tensor<Ad, 2>,
        sdpa_out_bk: Tensor<Bk, 2>,
        lse_bk: Tensor<Bk, 3>,
        sdpa_out_ad: Tensor<Ad, 2>,
        gate_b_ad: Tensor<Ad, 2>,
        x_in_b_ad: Tensor<Ad, 2>,
        blocks_b_ad: Vec<Tensor<Ad, 2>>,
        new_blocks_ad: Vec<Tensor<Ad, 2>>,
        residual_ad: Tensor<Ad, 2>,
        mn_ad: Tensor<Ad, 2>,
    },
}

struct ForwardLayerSaved {
    graph: LayerForwardGraph,
    mn_bf16: Tensor<Bk, 2>,
    route: Route,
}

/// Differentiable stack over Inkling 2 Mini's native MXFP8 post-core layers (`L20..L23`).
///
/// Only clones MXFP8 `codes` for layers where `trainable[i] == true` (`L20..L22` by default:
/// `3` cloned banks = `~2.92 GiB`, leaving `L23` frozen zero-copy on `Arc<MiniModel>`).
pub struct PostMxfp8Stack {
    model: Arc<MiniModel>,
    start_post_idx: usize,
    frozen: Vec<FrozenPostLayer>,
    banks: Vec<Option<Bank>>,
    trainable: Vec<bool>,
    fault: FaultCell,
    steps: AtomicU64,
}

impl PostMxfp8Stack {
    /// Production default for Inkling 2 Mini: `L20..L22` trainable (`3` cloned MXFP8 banks,
    /// `~2.92 GiB`), `L23` frozen zero-copy on `Arc<MiniModel>`.
    pub fn new_post_l20_l22(model: &Arc<MiniModel>) -> Result<Self> {
        let post = model.post_layers();
        ensure!(
            post.len() >= 4,
            "MiniModel has {} post layers, expected >= 4",
            post.len()
        );
        let start_post_idx = post.len() - 4;
        Self::new(model, start_post_idx, vec![true, true, true, false])
    }

    /// Clone MXFP8 codes ONLY for `post[start_post_idx + i]` where `trainable[i] == true`.
    pub fn new(model: &Arc<MiniModel>, start_post_idx: usize, trainable: Vec<bool>) -> Result<Self> {
        let post = model.post_layers();
        ensure!(start_post_idx < post.len(), "start_post_idx out of range");
        let n_layers = post.len() - start_post_idx;
        ensure!(trainable.len() == n_layers, "trainable len mismatch");
        let mut frozen = Vec::with_capacity(n_layers);
        let mut banks = Vec::with_capacity(n_layers);
        let dev = model.device().clone();
        let client = client_of(model.post_last_full()?.mlp_sconv_weight());
        for (i, outer) in post[start_post_idx..].iter().enumerate() {
            frozen.push(FrozenPostLayer::from_outer(outer)?);
            if trainable[i] {
                let src_bank = Self::outer_bank(outer);
                banks.push(Some(src_bank.clone_mxfp8_for_learning(&client)?));
            } else {
                banks.push(None);
            }
        }
        let fault = fault_cell(&dev);
        Ok(Self {
            model: Arc::clone(model),
            start_post_idx,
            frozen,
            banks,
            trainable,
            fault,
            steps: AtomicU64::new(0),
        })
    }

    fn outer_bank(outer: &Outer) -> &Bank {
        match outer {
            Outer::Sliding(sl) => sl.moe_bank(),
            Outer::Full(fl) => fl.moe_bank(),
        }
    }

    fn active_bank(&self, slot: usize, use_frozen: bool) -> &Bank {
        if !use_frozen {
            if let Some(ref b) = self.banks[slot] {
                return b;
            }
        }
        Self::outer_bank(&self.model.post_layers()[self.start_post_idx + slot])
    }

    /// Return the session's mutable bank for `post[post_idx]`, or `None` when that layer stays frozen.
    pub(super) fn bank_for_post_idx(&self, post_idx: usize) -> Option<&Bank> {
        if post_idx < self.start_post_idx {
            return None;
        }
        self.banks.get(post_idx - self.start_post_idx)?.as_ref()
    }

    pub fn layer_ids(&self) -> Vec<usize> {
        self.frozen.iter().map(|f| f.layer).collect()
    }

    pub fn trainable_layers(&self) -> Vec<usize> {
        self.frozen
            .iter()
            .zip(self.trainable.iter())
            .filter_map(|(f, &tr)| tr.then_some(f.layer))
            .collect()
    }

    pub fn start_post_idx(&self) -> usize {
        self.start_post_idx
    }

    pub fn steps(&self) -> u64 {
        self.steps.load(Ordering::Relaxed)
    }

    /// Snapshot read-only `LayerCarry` for `post[start_post_idx..]` from live session states.
    pub(super) fn build_carries<'a>(&self, post_states: &'a [LayerState]) -> Vec<LayerCarry<'a>> {
        self.frozen
            .iter()
            .enumerate()
            .map(|(i, fl)| {
                let st = &post_states[self.start_post_idx + i];
                let window = if fl.is_full { None } else { Some(fl.dims.window) };
                LayerCarry::from_state(st, window)
            })
            .collect()
    }

    /// Fast non-autodiff forward through `post[start_post_idx..]`, optionally with pre-chunk KV/conv carry
    /// and optional `use_frozen = true` (uses base `Arc<MiniModel>` banks for exact frozen-vs-learned comparison).
    pub fn eval_forward_with_carry(
        &self,
        cap: &PostCapture,
        carries: Option<&[LayerCarry<'_>]>,
        use_frozen: bool,
    ) -> Result<(Vec<Tensor<Bk, 2>>, Tensor<Bk, 2>)> {
        let (mut blocks, mut x) = cap.to_f32();
        let dev = x.device();
        for (i, fl) in self.frozen.iter().enumerate() {
            let carry = carries.map(|cs| &cs[i]);
            let (new_blocks, residual, mn) = if fl.is_full {
                let (q, k, v, rel, sinks, gate) = full_pre_sdpa::<Bk>(fl, x.clone(), &blocks, carry);
                let pre_pos = carry.map_or(0, |c| c.pre_pos);
                let pre_kv = carry.and_then(|c| c.pre_kv_full);
                let (sdpa_out, _lse) =
                    sdpa_full_tiled_fwd(&q, &k, &v, &rel, &fl.rel_proj_t, &sinks, pre_kv, pre_pos);
                full_post_sdpa::<Bk>(fl, sdpa_out, gate, x, &blocks, carry)
            } else {
                pre_moe_sliding::<Bk>(fl, x, &blocks, carry)
            };
            let bank = self.active_bank(i, use_frozen);
            let mn_bf16 = mn.cast(FloatDType::BF16);
            let (acc, _route) = bank.forward(&mn_bf16, &self.fault);
            if let Some(flag) = read_fault(&self.fault) {
                bail!("layer {} router fault during eval: logit {}", fl.layer, flag - 1);
            }
            let k_sz = fl.mlp_sconv.dims()[1];
            let mut hist = carry
                .map(|c| c.pre_conv[3].clone())
                .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([k_sz - 1, fl.dims.hidden], &dev));
            x = conv_step_add(&mut hist, acc, &fl.mlp_sconv, fl.dims.conv_scale(), Some(residual));
            blocks = new_blocks;
        }
        Ok((blocks, x))
    }

    pub fn eval_forward(&self, cap: &PostCapture) -> Result<(Vec<Tensor<Bk, 2>>, Tensor<Bk, 2>)> {
        self.eval_forward_with_carry(cap, None, false)
    }

    pub fn score_nll_with_carry(
        &self,
        cap: &PostCapture,
        carries: Option<&[LayerCarry<'_>]>,
        targets: &[(usize, u32)],
        use_frozen: bool,
    ) -> Result<Vec<f32>> {
        let head = self.model.head_ref()?;
        let (blocks, out) = self.eval_forward_with_carry(cap, carries, use_frozen)?;
        score_head_only(head, &blocks, &out, targets)
    }

    pub fn score_nll(&self, cap: &PostCapture, targets: &[(usize, u32)]) -> Result<Vec<f32>> {
        self.score_nll_with_carry(cap, None, targets, false)
    }

    pub fn eval_last_logits(&self, cap: &PostCapture) -> Result<Vec<f32>> {
        let head = self.model.head_ref()?;
        let (blocks, out) = self.eval_forward(cap)?;
        let [t, h] = out.dims();
        let last_blocks: Vec<Tensor<Bk, 2>> = blocks
            .iter()
            .map(|b| b.clone().slice([t - 1..t, 0..h]))
            .collect();
        let last_out = out.slice([t - 1..t, 0..h]);
        let logits_t = head.forward(last_blocks, last_out);
        Ok(logits_t.into_data().convert::<f32>().to_vec().expect("f32"))
    }

    /// Record self-contained outgoing-row anchor logits on current weights (`KL_before = 0.0`).
    pub fn record_anchor(&self, cap: PostCapture, rows: &[usize]) -> Result<MultiAnchor> {
        ensure!(!rows.is_empty(), "record_anchor needs at least one row");
        let head = self.model.head_ref()?;
        let (blocks, out) = self.eval_forward(&cap)?;
        let [_, h] = out.dims();
        let mixed = b_block_attention(head.query.clone(), &blocks, out);
        let normed = b_rms_norm(mixed, head.gain.clone(), head.eps).cast(FloatDType::BF16);
        let mut ref_logits = Vec::with_capacity(rows.len() * head.vocab);
        for chunk in rows.chunks(HEAD_CHUNK_ROWS) {
            let parts: Vec<Tensor<Bk, 2>> = chunk
                .iter()
                .map(|&r| normed.clone().slice([r..r + 1, 0..h]))
                .collect();
            let c = parts.len();
            let y_sub = Tensor::cat(parts, 0);
            let raw = linear_bf16(y_sub, &head.unembed)
                .slice([0..c, 0..head.vocab])
                .cast(FloatDType::BF16)
                .cast(FloatDType::F32);
            let logits = (raw / head.cap).tanh() * head.cap;
            let vals = logits.into_data().convert::<f32>().to_vec().expect("f32");
            ref_logits.extend_from_slice(&vals);
        }
        Ok(MultiAnchor {
            cap,
            rows: rows.to_vec(),
            ref_logits,
        })
    }

    pub fn measure_anchor_kl(&self, anchor: &MultiAnchor) -> Result<f32> {
        let head = self.model.head_ref()?;
        let (blocks, out) = self.eval_forward(&anchor.cap)?;
        let [_, h] = out.dims();
        let mixed = b_block_attention(head.query.clone(), &blocks, out);
        let normed = b_rms_norm(mixed, head.gain.clone(), head.eps).cast(FloatDType::BF16);
        let mut sum_kl = 0.0f64;
        for (idx, &r) in anchor.rows.iter().enumerate() {
            let y_sub = normed.clone().slice([r..r + 1, 0..h]);
            let raw = linear_bf16(y_sub, &head.unembed)
                .slice([0..1, 0..head.vocab])
                .cast(FloatDType::BF16)
                .cast(FloatDType::F32);
            let logits = (raw / head.cap).tanh() * head.cap;
            let cur = logits.into_data().convert::<f32>().to_vec().expect("f32");
            let off = idx * head.vocab;
            let ref_s = &anchor.ref_logits[off..off + head.vocab];
            let m_r = ref_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let m_c = cur.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse_r = m_r + ref_s.iter().map(|&v| f64::from((v - m_r).exp())).sum::<f64>().ln() as f32;
            let lse_c = m_c + cur.iter().map(|&v| f64::from((v - m_c).exp())).sum::<f64>().ln() as f32;
            let mut kl = 0.0f64;
            for (&lr, &lc) in ref_s.iter().zip(cur.iter()) {
                let pr = f64::from((lr - lse_r).exp());
                kl += pr * f64::from((lr - lse_r) - (lc - lse_c));
            }
            sum_kl += kl;
        }
        Ok((sum_kl / anchor.rows.len() as f64) as f32)
    }

    fn forward_saved(
        &self,
        cap: &PostCapture,
        carries: Option<&[LayerCarry<'_>]>,
    ) -> Result<(Vec<ForwardLayerSaved>, Vec<Tensor<Bk, 2>>, Tensor<Bk, 2>)> {
        let (mut blocks, mut x) = cap.to_f32();
        let dev = x.device();
        let mut saved = Vec::with_capacity(self.frozen.len());
        for (i, fl) in self.frozen.iter().enumerate() {
            let carry = carries.map(|cs| &cs[i]);
            let (graph, new_blocks_bk, residual_bk, mn_bk) = if fl.is_full {
                let x_in_ad = Tensor::<Ad, 2>::from_inner(x.clone()).require_grad();
                let blocks_in_ad: Vec<Tensor<Ad, 2>> = blocks
                    .iter()
                    .map(|b| Tensor::<Ad, 2>::from_inner(b.clone()).require_grad())
                    .collect();
                let (q_ad, k_ad, v_ad, rel_ad, sinks_ad, gate_ad) =
                    full_pre_sdpa::<Ad>(fl, x_in_ad.clone(), &blocks_in_ad, carry);
                let pre_pos = carry.map_or(0, |c| c.pre_pos);
                let pre_kv = carry.and_then(|c| c.pre_kv_full);
                let (sdpa_out_bk, lse_bk) = sdpa_full_tiled_fwd(
                    &q_ad.clone().inner(),
                    &k_ad.clone().inner(),
                    &v_ad.clone().inner(),
                    &rel_ad.clone().inner(),
                    &fl.rel_proj_t,
                    &sinks_ad.clone().inner(),
                    pre_kv,
                    pre_pos,
                );
                let sdpa_out_ad = Tensor::<Ad, 2>::from_inner(sdpa_out_bk.clone()).require_grad();
                let gate_b_ad = Tensor::<Ad, 2>::from_inner(gate_ad.clone().inner()).require_grad();
                let x_in_b_ad = Tensor::<Ad, 2>::from_inner(x.clone()).require_grad();
                let blocks_b_ad: Vec<Tensor<Ad, 2>> = blocks
                    .iter()
                    .map(|b| Tensor::<Ad, 2>::from_inner(b.clone()).require_grad())
                    .collect();
                let (new_blocks_ad, residual_ad, mn_ad) = full_post_sdpa::<Ad>(
                    fl,
                    sdpa_out_ad.clone(),
                    gate_b_ad.clone(),
                    x_in_b_ad.clone(),
                    &blocks_b_ad,
                    carry,
                );
                let nb_bk: Vec<Tensor<Bk, 2>> = new_blocks_ad.iter().map(|b| b.clone().inner()).collect();
                let res_bk = residual_ad.clone().inner();
                let mn_bk = mn_ad.clone().inner();
                (
                    LayerForwardGraph::Full {
                        x_in_ad,
                        blocks_in_ad,
                        q_ad,
                        k_ad,
                        v_ad,
                        rel_ad,
                        sinks_ad,
                        gate_ad,
                        sdpa_out_bk,
                        lse_bk,
                        sdpa_out_ad,
                        gate_b_ad,
                        x_in_b_ad,
                        blocks_b_ad,
                        new_blocks_ad,
                        residual_ad,
                        mn_ad,
                    },
                    nb_bk,
                    res_bk,
                    mn_bk,
                )
            } else {
                let x_in_ad = Tensor::<Ad, 2>::from_inner(x.clone()).require_grad();
                let blocks_in_ad: Vec<Tensor<Ad, 2>> = blocks
                    .iter()
                    .map(|b| Tensor::<Ad, 2>::from_inner(b.clone()).require_grad())
                    .collect();
                let (new_blocks_ad, residual_ad, mn_ad) =
                    pre_moe_sliding::<Ad>(fl, x_in_ad.clone(), &blocks_in_ad, carry);
                let nb_bk: Vec<Tensor<Bk, 2>> = new_blocks_ad.iter().map(|b| b.clone().inner()).collect();
                let res_bk = residual_ad.clone().inner();
                let mn_bk = mn_ad.clone().inner();
                (
                    LayerForwardGraph::Sliding {
                        x_in_ad,
                        blocks_in_ad,
                        new_blocks_ad,
                        residual_ad,
                        mn_ad,
                    },
                    nb_bk,
                    res_bk,
                    mn_bk,
                )
            };

            let bank = self.active_bank(i, false);
            let mn_bf16 = mn_bk.cast(FloatDType::BF16);
            let (acc, route) = bank.forward(&mn_bf16, &self.fault);
            if let Some(flag) = read_fault(&self.fault) {
                bail!("layer {} router fault during train forward: logit {}", fl.layer, flag - 1);
            }
            let k_sz = fl.mlp_sconv.dims()[1];
            let mut hist = carry
                .map(|c| c.pre_conv[3].clone())
                .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([k_sz - 1, fl.dims.hidden], &dev));
            x = conv_step_add(&mut hist, acc, &fl.mlp_sconv, fl.dims.conv_scale(), Some(residual_bk));
            blocks = new_blocks_bk;
            saved.push(ForwardLayerSaved {
                graph,
                mn_bf16,
                route,
            });
        }
        Ok((saved, blocks, x))
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_from_head(
        &self,
        head: &DeviceHead,
        saved: Vec<ForwardLayerSaved>,
        carries: Option<&[LayerCarry<'_>]>,
        final_blocks: &[Tensor<Bk, 2>],
        final_out: &Tensor<Bk, 2>,
        g_normed: &Tensor<Bk, 2>,
        lr: f32,
        step_seed: u32,
        stochastic: bool,
    ) -> Result<usize> {
        let dev = final_out.device();
        let client = client_of(final_out);
        let [t, h] = final_out.dims();

        let first_trainable = self.trainable.iter().position(|&tr| tr).unwrap_or(self.frozen.len());
        let mut total_active_experts = 0usize;

        let out_ad = Tensor::<Ad, 2>::from_inner(final_out.clone()).require_grad();
        let blocks_ad: Vec<Tensor<Ad, 2>> = final_blocks
            .iter()
            .map(|b| Tensor::<Ad, 2>::from_inner(b.clone()).require_grad())
            .collect();
        let mixed_ad = b_block_attention(Ad::lift(&head.query), &blocks_ad, out_ad.clone());
        let normed_ad = b_rms_norm(mixed_ad, Ad::lift(&head.gain), head.eps);
        let grads = (normed_ad * Tensor::<Ad, 2>::from_inner(g_normed.clone()))
            .sum()
            .backward();
        let mut g_x = out_ad
            .grad(&grads)
            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
        let mut g_blocks: Vec<Tensor<Bk, 2>> = blocks_ad
            .iter()
            .map(|b| b.grad(&grads).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev)))
            .collect();

        for idx in (first_trainable..self.frozen.len()).rev() {
            let fl = &self.frozen[idx];
            let bank = self.active_bank(idx, false);
            let sv = &saved[idx];
            let carry = carries.map(|cs| &cs[idx]);
            let need_input_grad = idx > first_trainable;
            let do_update = self.trainable[idx] && lr > 0.0;

            let kernel = fl.mlp_sconv.dims()[1];
            let g_acc = launch_conv_step_bwd(&client, &g_x, &fl.mlp_sconv, fl.dims.conv_scale(), t, h, kernel);

            let plan = bank.plan_for_learn(&client, &sv.route, &self.fault);
            if let Some(flag) = read_fault(&self.fault) {
                bail!("layer {} router fault in backward: logit {}", fl.layer, flag - 1);
            }
            let (active_experts, active_starts, active_ends) = extract_active_expert_spans(&client, &plan)?;
            let m_max = plan.max_tiles * 16;
            let inter = bank.inter();
            let top_k = fl.dims.top_k;

            let g_mn = if !active_experts.is_empty() && (do_update || need_input_grad) {
                let (mn_h, _) = handle_of_any(sv.mn_bf16.clone());
                let a_bf16 = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan.row_src, t, m_max, h);
                let g_f32 = bank.project_mxfp8_pub(&client, bank.gate_proj(), &a_bf16, &plan);
                let u_f32 = bank.project_mxfp8_pub(&client, bank.up_proj(), &a_bf16, &plan);
                let s_bf16 = launch_softcapped_swiglu_bf16(
                    &client,
                    &g_f32,
                    &u_f32,
                    &plan.tile_slot,
                    m_max,
                    inter,
                    bank.gate_softcap(),
                    bank.up_softcap(),
                );
                let g_y = launch_gather_weighted_grad(&client, &g_acc, &plan.row_src, &plan.row_w, m_max, h);
                let [(gc, gs), (uc, us), (dc, ds)] = bank.mxfp8_handles()?;
                let g_s = launch_mxfp8_expert_gin(&client, &g_y, dc, ds, &plan.tile_slot, &plan.row_src, m_max, h, inter);
                let (g_g, g_u) = launch_softcapped_swiglu_bwd(
                    &client,
                    &g_f32,
                    &u_f32,
                    &g_s,
                    &plan.tile_slot,
                    m_max,
                    inter,
                    bank.gate_softcap(),
                    bank.up_softcap(),
                );

                let g_mn_opt = if need_input_grad {
                    let g_a_gate = launch_mxfp8_expert_gin(&client, &g_g, gc, gs, &plan.tile_slot, &plan.row_src, m_max, inter, h);
                    let g_a_up = launch_mxfp8_expert_gin(&client, &g_u, uc, us, &plan.tile_slot, &plan.row_src, m_max, inter, h);
                    let (tok_slots_h, slot_experts) = build_tok_slots(&client, &plan, t, top_k)?;
                    let out_h = client.empty(t * h * 4);
                    let n_el = t * h;
                    unsafe {
                        scatter_tok_slots_sum_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                            &client,
                            CubeCount::Static(n_el.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            AddressType::from_len(m_max * h),
                            ArrayArg::from_raw_parts(g_a_gate, m_max * h),
                            ArrayArg::from_raw_parts(g_a_up, m_max * h),
                            ArrayArg::from_raw_parts(tok_slots_h.clone(), t * top_k),
                            ArrayArg::from_raw_parts(out_h.clone(), t * h),
                            t,
                            h,
                            top_k,
                        );
                    }
                    let g_mn_experts = tensor_of(client.clone(), dev.clone(), out_h, t, h);

                    let y_e = bank.project_mxfp8_pub(&client, bank.down_proj(), &s_bf16, &plan);
                    let gw_h = client.empty(t * top_k * 4);
                    unsafe {
                        router_gw_dot_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                            &client,
                            CubeCount::Static((t * top_k) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            AddressType::from_len(m_max * h),
                            ArrayArg::from_raw_parts(g_acc.clone(), t * h),
                            ArrayArg::from_raw_parts(y_e, m_max * h),
                            ArrayArg::from_raw_parts(tok_slots_h, t * top_k),
                            ArrayArg::from_raw_parts(gw_h.clone(), t * top_k),
                            t,
                            h,
                            top_k,
                        );
                    }
                    let gw_bytes = client.read_one(gw_h).map_err(|e| anyhow!("read gw: {e:?}"))?;
                    let gw: Vec<f32> = gw_bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect();
                    let logits_cpu = sv.route.logits();
                    let n_exp = fl.dims.experts;
                    let r_scale = bank.route_scale();
                    let mut dz = vec![0.0f32; t * n_exp];
                    for r in 0..t {
                        let mut sigs = vec![0.0f32; top_k];
                        let mut sum_sig = 0.0f32;
                        for s in 0..top_k {
                            let e = slot_experts[r * top_k + s] as usize;
                            let z = logits_cpu[r * n_exp + e];
                            let sig = 1.0f32 / (1.0f32 + (-z).exp());
                            sigs[s] = sig;
                            sum_sig += sig;
                        }
                        if sum_sig > 0.0 {
                            let mut dot_wg = 0.0f32;
                            for s in 0..top_k {
                                let w = r_scale * sigs[s] / sum_sig;
                                dot_wg += w * gw[r * top_k + s];
                            }
                            for s in 0..top_k {
                                let e = slot_experts[r * top_k + s] as usize;
                                let w = r_scale * sigs[s] / sum_sig;
                                let dlp = w * gw[r * top_k + s] - (w / r_scale) * dot_wg;
                                dz[r * n_exp + e] += dlp * (1.0 - sigs[s]);
                            }
                        }
                    }
                    let dz_t = Tensor::<Bk, 2>::from_data(TensorData::new(dz, [t, n_exp]), &dev);
                    let g_mn_router = dz_t.matmul(fl.router_w.clone());
                    Some(g_mn_experts + g_mn_router)
                } else {
                    None
                };

                if do_update {
                    let layer_seed = step_seed.wrapping_add((fl.layer as u32).wrapping_mul(0x517C_C1B7));
                    let ae_h = client.create_from_slice(u32::as_bytes(&active_experts));
                    let as_h = client.create_from_slice(u32::as_bytes(&active_starts));
                    let aend_h = client.create_from_slice(u32::as_bytes(&active_ends));
                    let n_act = active_experts.len();
                    total_active_experts += n_act;
                    launch_mxfp8_expert_update(&client, dc, ds, &g_y, &s_bf16, &plan.row_src, &ae_h, &as_h, &aend_h, n_act, lr, layer_seed, h, inter, stochastic);
                    launch_mxfp8_expert_update(&client, gc, gs, &g_g, &a_bf16, &plan.row_src, &ae_h, &as_h, &aend_h, n_act, lr, layer_seed.wrapping_add(1), inter, h, stochastic);
                    launch_mxfp8_expert_update(&client, uc, us, &g_u, &a_bf16, &plan.row_src, &ae_h, &as_h, &aend_h, n_act, lr, layer_seed.wrapping_add(2), inter, h, stochastic);
                }
                g_mn_opt
            } else {
                None
            };

            if need_input_grad {
                match &sv.graph {
                    LayerForwardGraph::Sliding {
                        x_in_ad,
                        blocks_in_ad,
                        new_blocks_ad,
                        residual_ad,
                        mn_ad,
                    } => {
                        let mut scalar_l = (residual_ad.clone() * Tensor::<Ad, 2>::from_inner(g_x.clone())).sum();
                        if let Some(g_mn_t) = g_mn {
                            scalar_l = scalar_l + (mn_ad.clone() * Tensor::<Ad, 2>::from_inner(g_mn_t)).sum();
                        }
                        for (b_ad, gb) in new_blocks_ad.iter().zip(g_blocks.iter()) {
                            scalar_l = scalar_l + (b_ad.clone() * Tensor::<Ad, 2>::from_inner(gb.clone())).sum();
                        }
                        let g_layer = scalar_l.backward();
                        g_x = x_in_ad
                            .grad(&g_layer)
                            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
                        g_blocks = blocks_in_ad
                            .iter()
                            .map(|b| b.grad(&g_layer).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev)))
                            .collect();
                    }
                    LayerForwardGraph::Full {
                        x_in_ad,
                        blocks_in_ad,
                        q_ad,
                        k_ad,
                        v_ad,
                        rel_ad,
                        sinks_ad,
                        gate_ad,
                        sdpa_out_bk,
                        lse_bk,
                        sdpa_out_ad,
                        gate_b_ad,
                        x_in_b_ad,
                        blocks_b_ad,
                        new_blocks_ad,
                        residual_ad,
                        mn_ad,
                    } => {
                        let mut scalar_b = (residual_ad.clone() * Tensor::<Ad, 2>::from_inner(g_x.clone())).sum();
                        if let Some(g_mn_t) = g_mn {
                            scalar_b = scalar_b + (mn_ad.clone() * Tensor::<Ad, 2>::from_inner(g_mn_t)).sum();
                        }
                        for (b_ad, gb) in new_blocks_ad.iter().zip(g_blocks.iter()) {
                            scalar_b = scalar_b + (b_ad.clone() * Tensor::<Ad, 2>::from_inner(gb.clone())).sum();
                        }
                        let grads_b = scalar_b.backward();
                        let g_sdpa_out = sdpa_out_ad
                            .grad(&grads_b)
                            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros(sdpa_out_bk.dims(), &dev));
                        let g_gate = gate_b_ad
                            .grad(&grads_b)
                            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros(gate_ad.dims(), &dev));
                        let g_x_direct = x_in_b_ad
                            .grad(&grads_b)
                            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
                        let g_blocks_direct: Vec<Tensor<Bk, 2>> = blocks_b_ad
                            .iter()
                            .map(|b| b.grad(&grads_b).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev)))
                            .collect();

                        let pre_pos = carry.map_or(0, |c| c.pre_pos);
                        let pre_kv = carry.and_then(|c| c.pre_kv_full);
                        let (g_q, g_k, g_v, g_rel, g_sinks) = sdpa_full_tiled_bwd(
                            &q_ad.clone().inner(),
                            &k_ad.clone().inner(),
                            &v_ad.clone().inner(),
                            &rel_ad.clone().inner(),
                            &fl.rel_proj_t,
                            &sinks_ad.clone().inner(),
                            sdpa_out_bk,
                            lse_bk,
                            &g_sdpa_out,
                            pre_kv,
                            pre_pos,
                        );

                        let scalar_a = (q_ad.clone() * Tensor::<Ad, 3>::from_inner(g_q)).sum()
                            + (k_ad.clone() * Tensor::<Ad, 3>::from_inner(g_k)).sum()
                            + (v_ad.clone() * Tensor::<Ad, 3>::from_inner(g_v)).sum()
                            + (rel_ad.clone() * Tensor::<Ad, 3>::from_inner(g_rel)).sum()
                            + (sinks_ad.clone() * Tensor::<Ad, 2>::from_inner(g_sinks)).sum()
                            + (gate_ad.clone() * Tensor::<Ad, 2>::from_inner(g_gate)).sum();
                        let grads_a = scalar_a.backward();
                        let g_x_attn = x_in_ad
                            .grad(&grads_a)
                            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
                        g_x = g_x_direct + g_x_attn;
                        g_blocks = blocks_in_ad
                            .iter()
                            .zip(g_blocks_direct.into_iter())
                            .map(|(b, gb_d)| {
                                gb_d + b.grad(&grads_a).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev))
                            })
                            .collect();
                    }
                }
            }
        }
        Ok(total_active_experts)
    }

    /// Incoming-token NLL learning step with optional pre-chunk KV/conv carry.
    /// Returns `(per_target_nlls, total_active_expert_layers_updated)`.
    pub fn learn_incoming_with_carry(
        &self,
        cap: &PostCapture,
        carries: Option<&[LayerCarry<'_>]>,
        targets: &[(usize, u32)],
        cfg: &LearnConfig,
    ) -> Result<(Vec<f32>, usize)> {
        ensure!(!targets.is_empty(), "learn_incoming needs at least one target");
        let head = self.model.head_ref()?;
        let (saved, final_blocks, final_out) = self.forward_saved(cap, carries)?;
        let [t, h] = final_out.dims();
        let dev = final_out.device();
        let client = client_of(&final_out);
        let mixed = b_block_attention(head.query.clone(), &final_blocks, final_out.clone());
        let normed = b_rms_norm(mixed, head.gain.clone(), head.eps).cast(FloatDType::BF16);

        let mut g_normed = Tensor::<Bk, 2>::zeros([t, h], &dev);
        let mut nlls = Vec::with_capacity(targets.len());
        let inv_n = 1.0f32 / targets.len() as f32;
        for chunk in targets.chunks(HEAD_CHUNK_ROWS) {
            let c = chunk.len();
            let parts: Vec<Tensor<Bk, 2>> = chunk
                .iter()
                .map(|&(r, _)| normed.clone().slice([r..r + 1, 0..h]))
                .collect();
            let tgts: Vec<u32> = chunk.iter().map(|&(_, tgt)| tgt).collect();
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
            let nb = client.read_one(nll_h).map_err(|e| anyhow!("read nll: {e:?}"))?;
            for b in nb.chunks_exact(4) {
                nlls.push(f32::from_le_bytes(b.try_into().unwrap()));
            }
            let g_sub = launch_g_raw_matmul_unembed(&client, &dev, &logits_h, &head.unembed, c, head.vocab, h);
            for (idx, &(r, _)) in chunk.iter().enumerate() {
                let cur = g_normed.clone().slice([r..r + 1, 0..h]);
                let add = g_sub.clone().slice([idx..idx + 1, 0..h]);
                g_normed = g_normed.slice_assign([r..r + 1, 0..h], cur + add);
            }
        }
        let step_idx = self.steps.fetch_add(1, Ordering::Relaxed);
        let step_seed = cfg.seed.wrapping_add((step_idx as u32).wrapping_mul(0x9E37_79B9));
        let active = self.backward_from_head(
            head,
            saved,
            carries,
            &final_blocks,
            &final_out,
            &g_normed,
            cfg.lr,
            step_seed,
            cfg.stochastic,
        )?;
        Ok((nlls, active))
    }

    pub fn learn_incoming(
        &self,
        cap: &PostCapture,
        targets: &[(usize, u32)],
        cfg: &LearnConfig,
    ) -> Result<Vec<f32>> {
        Ok(self.learn_incoming_with_carry(cap, None, targets, cfg)?.0)
    }

    pub fn anchor_step(&self, anchor: &MultiAnchor, cfg: &LearnConfig) -> Result<f32> {
        let head = self.model.head_ref()?;
        let (saved, final_blocks, final_out) = self.forward_saved(&anchor.cap, None)?;
        let [t, h] = final_out.dims();
        let dev = final_out.device();
        let client = client_of(&final_out);
        let mixed = b_block_attention(head.query.clone(), &final_blocks, final_out.clone());
        let normed = b_rms_norm(mixed, head.gain.clone(), head.eps).cast(FloatDType::BF16);

        let mut g_normed = Tensor::<Bk, 2>::zeros([t, h], &dev);
        let mut kls = Vec::with_capacity(anchor.rows.len());
        let inv_n = cfg.anchor_weight / anchor.rows.len() as f32;
        for (chunk_idx, chunk) in anchor.rows.chunks(HEAD_CHUNK_ROWS).enumerate() {
            let c = chunk.len();
            let parts: Vec<Tensor<Bk, 2>> = chunk
                .iter()
                .map(|&r| normed.clone().slice([r..r + 1, 0..h]))
                .collect();
            let y_sub = Tensor::cat(parts, 0);
            let raw = linear_bf16(y_sub, &head.unembed)
                .slice([0..c, 0..head.vocab])
                .cast(FloatDType::BF16)
                .cast(FloatDType::F32);
            let logits = (raw / head.cap).tanh() * head.cap;
            let logits_h = handle_of(logits);
            let off = chunk_idx * HEAD_CHUNK_ROWS * head.vocab;
            let ref_slice = &anchor.ref_logits[off..off + c * head.vocab];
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
                    inv_n,
                    head.cap,
                    head.vocab,
                );
            }
            let kb = client.read_one(kl_h).map_err(|e| anyhow!("read kl: {e:?}"))?;
            for b in kb.chunks_exact(4) {
                kls.push(f32::from_le_bytes(b.try_into().unwrap()));
            }
            let g_sub = launch_g_raw_matmul_unembed(&client, &dev, &logits_h, &head.unembed, c, head.vocab, h);
            for (idx, &r) in chunk.iter().enumerate() {
                let cur = g_normed.clone().slice([r..r + 1, 0..h]);
                let add = g_sub.clone().slice([idx..idx + 1, 0..h]);
                g_normed = g_normed.slice_assign([r..r + 1, 0..h], cur + add);
            }
        }
        let step_idx = self.steps.fetch_add(1, Ordering::Relaxed);
        let step_seed = cfg.seed.wrapping_add((step_idx as u32).wrapping_mul(0x9E37_79B9));
        let _ = self.backward_from_head(
            head,
            saved,
            None,
            &final_blocks,
            &final_out,
            &g_normed,
            cfg.lr,
            step_seed,
            cfg.stochastic,
        )?;
        Ok(kls.iter().sum::<f32>() / kls.len() as f32)
    }

    /// Download all trainable MXFP8 layers' codes, diff byte-for-byte against `self.model`'s
    /// loaded base `moe_bank()`, and unpack ONLY experts whose bytes moved.
    pub fn export_changed_experts(&self) -> Result<Vec<LearnedMxfp8Expert>> {
        let client = client_of(self.model.post_last_full()?.mlp_sconv_weight());
        let post = self.model.post_layers();
        let mut changed = Vec::new();
        for (i, bank_opt) in self.banks.iter().enumerate() {
            let Some(bank) = bank_opt else { continue };
            let layer_id = self.frozen[i].layer;
            let base_bank = Self::outer_bank(&post[self.start_post_idx + i]);
            let [(gc, _), (uc, _), (dc, _)] = bank.mxfp8_handles()?;
            let [(bgc, _), (buc, _), (bdc, _)] = base_bank.mxfp8_handles()?;
            let g_bytes = client.read_one(gc.clone()).map_err(|e| anyhow!("read L{layer_id} gate: {e:?}"))?;
            let u_bytes = client.read_one(uc.clone()).map_err(|e| anyhow!("read L{layer_id} up: {e:?}"))?;
            let d_bytes = client.read_one(dc.clone()).map_err(|e| anyhow!("read L{layer_id} down: {e:?}"))?;
            let bg_bytes = client.read_one(bgc.clone()).map_err(|e| anyhow!("read base L{layer_id} gate: {e:?}"))?;
            let bu_bytes = client.read_one(buc.clone()).map_err(|e| anyhow!("read base L{layer_id} up: {e:?}"))?;
            let bd_bytes = client.read_one(bdc.clone()).map_err(|e| anyhow!("read base L{layer_id} down: {e:?}"))?;

            let experts = bank.experts();
            let h = bank.hidden();
            let inter = bank.inter();
            let per13 = 2 * inter * h;
            let per2 = h * inter;
            let g_per = g_bytes.len() / experts;
            let u_per = u_bytes.len() / experts;
            let d_per = d_bytes.len() / experts;

            for e in 0..experts {
                let g_moved = g_bytes[e * g_per..(e + 1) * g_per] != bg_bytes[e * g_per..(e + 1) * g_per];
                let u_moved = u_bytes[e * u_per..(e + 1) * u_per] != bu_bytes[e * u_per..(e + 1) * u_per];
                let d_moved = d_bytes[e * d_per..(e + 1) * d_per] != bd_bytes[e * d_per..(e + 1) * d_per];
                if !g_moved && !u_moved && !d_moved {
                    continue;
                }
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
                changed.push(LearnedMxfp8Expert {
                    layer: layer_id,
                    expert: e,
                    w13_codes,
                    w2_codes,
                });
            }
        }
        Ok(changed)
    }

    /// Upload persisted per-resident expert overrides directly into this stack's trainable
    /// GPU banks (`< 150 ms`, zero re-open of the `18 GiB` base `Arc<MiniModel>`).
    pub fn load_expert_overrides(&mut self, overrides: &[LearnedMxfp8Expert]) -> Result<usize> {
        if overrides.is_empty() {
            return Ok(0);
        }
        let client = client_of(self.model.post_last_full()?.mlp_sconv_weight());
        let mut applied = 0usize;
        for (i, fl) in self.frozen.iter().enumerate() {
            let layer_id = fl.layer;
            let layer_ovs: Vec<&LearnedMxfp8Expert> =
                overrides.iter().filter(|e| e.layer == layer_id).collect();
            if layer_ovs.is_empty() {
                continue;
            }
            if self.banks[i].is_none() {
                let src = Self::outer_bank(&self.model.post_layers()[self.start_post_idx + i]);
                self.banks[i] = Some(src.clone_mxfp8_for_learning(&client)?);
            }
            let bank = self.banks[i].as_mut().unwrap();
            let experts = bank.experts();
            let h = bank.hidden();
            let inter = bank.inter();
            let per13 = 2 * inter * h;
            let per2 = h * inter;
            let [(gc, _), (uc, _), (dc, _)] = bank.mxfp8_handles()?;
            let mut g_bytes = client.read_one(gc.clone()).map_err(|e| anyhow!("read L{layer_id} gate: {e:?}"))?;
            let mut u_bytes = client.read_one(uc.clone()).map_err(|e| anyhow!("read L{layer_id} up: {e:?}"))?;
            let mut d_bytes = client.read_one(dc.clone()).map_err(|e| anyhow!("read L{layer_id} down: {e:?}"))?;
            let mut touched_13 = false;
            let mut touched_2 = false;
            for exp in layer_ovs {
                ensure!(
                    exp.expert < experts,
                    "override expert {} out of range (experts={experts}) at L{layer_id}",
                    exp.expert
                );
                if let Some(w13) = &exp.w13_codes {
                    ensure!(w13.len() == per13, "L{layer_id} w13 len mismatch: {} != {per13}", w13.len());
                    pack_expert_into(w13, exp.expert, inter, h, 0, 2, &mut g_bytes);
                    pack_expert_into(w13, exp.expert, inter, h, 1, 2, &mut u_bytes);
                    touched_13 = true;
                    applied += 1;
                }
                if let Some(w2) = &exp.w2_codes {
                    ensure!(w2.len() == per2, "L{layer_id} w2 len mismatch: {} != {per2}", w2.len());
                    pack_expert_into(w2, exp.expert, h, inter, 0, 1, &mut d_bytes);
                    touched_2 = true;
                    applied += 1;
                }
            }
            if touched_13 {
                let new_g = client.create_from_slice(&g_bytes);
                let new_u = client.create_from_slice(&u_bytes);
                match &mut bank.gate_proj_mut().stack {
                    super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_g,
                    _ => bail!("expected Stack::Mxfp8 on gate"),
                }
                match &mut bank.up_proj_mut().stack {
                    super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_u,
                    _ => bail!("expected Stack::Mxfp8 on up"),
                }
            }
            if touched_2 {
                let new_d = client.create_from_slice(&d_bytes);
                match &mut bank.down_proj_mut().stack {
                    super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_d,
                    _ => bail!("expected Stack::Mxfp8 on down"),
                }
            }
        }
        Ok(applied)
    }

    /// Multi-block centered directional FD (`n_k_blocks * 32` columns) across any slot `0..4`.
    pub fn probe_layer_fd_blocks(
        &mut self,
        cap: &PostCapture,
        targets: &[(usize, u32)],
        slot_idx: usize,
        proj_idx: usize, // 0=gate, 1=up, 2=down
        n_k_blocks: usize,
    ) -> Result<(usize, &'static str, f32, f32)> {
        ensure!(slot_idx < self.frozen.len(), "slot_idx out of range");
        let head = self.model.head_ref()?;
        let (saved, final_blocks, final_out) = self.forward_saved(cap, None)?;
        let [t, h] = final_out.dims();
        let dev = final_out.device();
        let client = client_of(&final_out);
        let mixed = b_block_attention(head.query.clone(), &final_blocks, final_out.clone());
        let normed = b_rms_norm(mixed, head.gain.clone(), head.eps).cast(FloatDType::BF16);

        let mut g_normed = Tensor::<Bk, 2>::zeros([t, h], &dev);
        let inv_n = 1.0f32 / targets.len() as f32;
        for chunk in targets.chunks(HEAD_CHUNK_ROWS) {
            let c = chunk.len();
            let parts: Vec<Tensor<Bk, 2>> = chunk
                .iter()
                .map(|&(r, _)| normed.clone().slice([r..r + 1, 0..h]))
                .collect();
            let tgts: Vec<u32> = chunk.iter().map(|&(_, tgt)| tgt).collect();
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
                    ArrayArg::from_raw_parts(nll_h, c),
                    inv_n,
                    head.cap,
                    head.vocab,
                );
            }
            let g_sub = launch_g_raw_matmul_unembed(&client, &dev, &logits_h, &head.unembed, c, head.vocab, h);
            for (idx, &(r, _)) in chunk.iter().enumerate() {
                let cur = g_normed.clone().slice([r..r + 1, 0..h]);
                let add = g_sub.clone().slice([idx..idx + 1, 0..h]);
                g_normed = g_normed.slice_assign([r..r + 1, 0..h], cur + add);
            }
        }

        let out_ad = Tensor::<Ad, 2>::from_inner(final_out.clone()).require_grad();
        let blocks_ad: Vec<Tensor<Ad, 2>> = final_blocks
            .iter()
            .map(|b| Tensor::<Ad, 2>::from_inner(b.clone()).require_grad())
            .collect();
        let mixed_ad = b_block_attention(Ad::lift(&head.query), &blocks_ad, out_ad.clone());
        let normed_ad = b_rms_norm(mixed_ad, Ad::lift(&head.gain), head.eps);
        let grads = (normed_ad * Tensor::<Ad, 2>::from_inner(g_normed))
            .sum()
            .backward();
        let mut g_x = out_ad
            .grad(&grads)
            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
        let mut g_blocks: Vec<Tensor<Bk, 2>> = blocks_ad
            .iter()
            .map(|b| b.grad(&grads).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev)))
            .collect();

        for idx in (slot_idx..self.frozen.len()).rev() {
            let fl = &self.frozen[idx];
            let bank = self.active_bank(idx, false);
            let sv = &saved[idx];
            let kernel = fl.mlp_sconv.dims()[1];
            let g_acc = launch_conv_step_bwd(&client, &g_x, &fl.mlp_sconv, fl.dims.conv_scale(), t, h, kernel);
            let plan = bank.plan_for_learn(&client, &sv.route, &self.fault);
            let (active_experts, active_starts, active_ends) = extract_active_expert_spans(&client, &plan)?;
            let m_max = plan.max_tiles * 16;
            let inter = bank.inter();
            let top_k = fl.dims.top_k;
            let (mn_h, _) = handle_of_any(sv.mn_bf16.clone());
            let a_bf16 = gather_grouped_bf16_from_bf16(&client, &mn_h, &plan.row_src, t, m_max, h);
            let g_f32 = bank.project_mxfp8_pub(&client, bank.gate_proj(), &a_bf16, &plan);
            let u_f32 = bank.project_mxfp8_pub(&client, bank.up_proj(), &a_bf16, &plan);
            let s_bf16 = launch_softcapped_swiglu_bf16(
                &client,
                &g_f32,
                &u_f32,
                &plan.tile_slot,
                m_max,
                inter,
                bank.gate_softcap(),
                bank.up_softcap(),
            );
            let g_y = launch_gather_weighted_grad(&client, &g_acc, &plan.row_src, &plan.row_w, m_max, h);
            let [(gc, gs), (uc, us), (dc, ds)] = bank.mxfp8_handles()?;
            let g_s = launch_mxfp8_expert_gin(&client, &g_y, dc, ds, &plan.tile_slot, &plan.row_src, m_max, h, inter);
            let (g_g, g_u) = launch_softcapped_swiglu_bwd(
                &client,
                &g_f32,
                &u_f32,
                &g_s,
                &plan.tile_slot,
                m_max,
                inter,
                bank.gate_softcap(),
                bank.up_softcap(),
            );

            if idx == slot_idx {
                let best_ae = (0..active_experts.len())
                    .max_by_key(|&ai| active_ends[ai].saturating_sub(active_starts[ai]))
                    .unwrap_or(0);
                let expert = active_experts[best_ae] as usize;
                let (proj_name, codes_h, scales_h, go_h, x_h, n, k) = match proj_idx {
                    0 => ("gate", gc, gs, &g_g, &a_bf16, inter, h),
                    1 => ("up", uc, us, &g_u, &a_bf16, inter, h),
                    _ => ("down", dc, ds, &g_y, &s_bf16, h, inter),
                };
                let n_rows_probe = n;
                let max_kb = (k / 32).min(n_k_blocks.max(1));
                let orig_codes = client.read_one(codes_h.clone()).map_err(|e| anyhow!("read codes: {e:?}"))?;
                let scales_bytes = client.read_one(scales_h.clone()).map_err(|e| anyhow!("read scales: {e:?}"))?;
                let mut cb_pos = orig_codes.clone();
                let mut cb_neg = orig_codes.clone();
                let mut expected_dl = 0.0f64;
                for kb in 0..max_kb {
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
                            active_starts[best_ae],
                            active_ends[best_ae],
                            0u32,
                            (kb * 32) as u32,
                            ArrayArg::from_raw_parts(out_g.clone(), n_rows_probe * 32),
                            n,
                            k,
                        );
                    }
                    let gb = client.read_one(out_g).map_err(|e| anyhow!("read grad: {e:?}"))?;
                    let grad_vals: Vec<f32> = gb
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect();
                    for dr in 0..n_rows_probe {
                        let tile = dr / 8;
                        let row = dr % 8;
                        let group = (expert * (n / 8) + tile) * (k / 32) + kb;
                        let sc = super::experts::e8m0_to_f32(scales_bytes[group * 8 + row]);
                        for c in 0..32usize {
                            let g_val = grad_vals[dr * 32 + c];
                            let frag = c / 8;
                            let bi = c % 8;
                            let byte_idx = (group * 4 + frag) * 64 + row * 8 + bi;
                            let q_old = e4m3_byte_to_f32(cb_pos[byte_idx]);
                            let dir = if g_val >= 0.0 { 1.0f32 } else { -1.0f32 };
                            let step_q = (q_old.abs() * 0.20).max(0.05);
                            let c_pos = e4m3_round_cpu(q_old + dir * step_q, 0.5, false);
                            let c_neg = e4m3_round_cpu(q_old - dir * step_q, 0.5, false);
                            cb_pos[byte_idx] = c_pos;
                            cb_neg[byte_idx] = c_neg;
                            let dw_c = 0.5 * ((e4m3_byte_to_f32(c_pos) - e4m3_byte_to_f32(c_neg)) * sc) as f64;
                            expected_dl += (g_val as f64) * dw_c;
                        }
                    }
                }
                let layer_id = fl.layer;
                let prev_slot = self.banks[slot_idx].take();
                let mut temp_bank = match &prev_slot {
                    Some(b) => b.clone_mxfp8_for_learning(&client)?,
                    None => Self::outer_bank(&self.model.post_layers()[self.start_post_idx + slot_idx])
                        .clone_mxfp8_for_learning(&client)?,
                };
                let eval_with = |stack: &mut PostMxfp8Stack, b_tmp: &mut Bank, cb: &[u8]| -> Result<f32> {
                    let new_h = client.create_from_slice(cb);
                    let proj = match proj_idx {
                        0 => b_tmp.gate_proj_mut(),
                        1 => b_tmp.up_proj_mut(),
                        _ => b_tmp.down_proj_mut(),
                    };
                    match &mut proj.stack {
                        super::moe::Stack::Mxfp8 { codes, .. } => *codes = new_h,
                        _ => bail!("expected Stack::Mxfp8"),
                    }
                    stack.banks[slot_idx] = Some(b_tmp.clone_mxfp8_for_learning(&client)?);
                    let nlls = stack.score_nll(cap, targets)?;
                    Ok(nlls.iter().sum::<f32>() / nlls.len() as f32)
                };
                let loss_pos = eval_with(self, &mut temp_bank, &cb_pos)?;
                let loss_neg = eval_with(self, &mut temp_bank, &cb_neg)?;
                self.banks[slot_idx] = prev_slot;
                return Ok((layer_id, proj_name, expected_dl as f32, 0.5 * (loss_pos - loss_neg)));
            }

            let g_a_gate = launch_mxfp8_expert_gin(&client, &g_g, gc, gs, &plan.tile_slot, &plan.row_src, m_max, inter, h);
            let g_a_up = launch_mxfp8_expert_gin(&client, &g_u, uc, us, &plan.tile_slot, &plan.row_src, m_max, inter, h);
            let (tok_slots_h, slot_experts) = build_tok_slots(&client, &plan, t, top_k)?;
            let out_h = client.empty(t * h * 4);
            unsafe {
                scatter_tok_slots_sum_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::Static((t * h).div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    AddressType::from_len(m_max * h),
                    ArrayArg::from_raw_parts(g_a_gate, m_max * h),
                    ArrayArg::from_raw_parts(g_a_up, m_max * h),
                    ArrayArg::from_raw_parts(tok_slots_h.clone(), t * top_k),
                    ArrayArg::from_raw_parts(out_h.clone(), t * h),
                    t,
                    h,
                    top_k,
                );
            }
            let g_mn_experts = tensor_of(client.clone(), dev.clone(), out_h, t, h);
            let y_e = bank.project_mxfp8_pub(&client, bank.down_proj(), &s_bf16, &plan);
            let gw_h = client.empty(t * top_k * 4);
            unsafe {
                router_gw_dot_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::Static((t * top_k) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    AddressType::from_len(m_max * h),
                    ArrayArg::from_raw_parts(g_acc.clone(), t * h),
                    ArrayArg::from_raw_parts(y_e, m_max * h),
                    ArrayArg::from_raw_parts(tok_slots_h, t * top_k),
                    ArrayArg::from_raw_parts(gw_h.clone(), t * top_k),
                    t,
                    h,
                    top_k,
                );
            }
            let gw_bytes = client.read_one(gw_h).map_err(|e| anyhow!("read gw: {e:?}"))?;
            let gw: Vec<f32> = gw_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let logits_cpu = sv.route.logits();
            let n_exp = fl.dims.experts;
            let r_scale = bank.route_scale();
            let mut dz = vec![0.0f32; t * n_exp];
            for r in 0..t {
                let mut sigs = vec![0.0f32; top_k];
                let mut sum_sig = 0.0f32;
                for s in 0..top_k {
                    let e = slot_experts[r * top_k + s] as usize;
                    let z = logits_cpu[r * n_exp + e];
                    let sig = 1.0f32 / (1.0f32 + (-z).exp());
                    sigs[s] = sig;
                    sum_sig += sig;
                }
                if sum_sig > 0.0 {
                    let mut dot_wg = 0.0f32;
                    for s in 0..top_k {
                        let w = r_scale * sigs[s] / sum_sig;
                        dot_wg += w * gw[r * top_k + s];
                    }
                    for s in 0..top_k {
                        let e = slot_experts[r * top_k + s] as usize;
                        let w = r_scale * sigs[s] / sum_sig;
                        let dlp = w * gw[r * top_k + s] - (w / r_scale) * dot_wg;
                        dz[r * n_exp + e] += dlp * (1.0 - sigs[s]);
                    }
                }
            }
            let dz_t = Tensor::<Bk, 2>::from_data(TensorData::new(dz, [t, n_exp]), &dev);
            let g_mn = g_mn_experts + dz_t.matmul(fl.router_w.clone());

            match &sv.graph {
                LayerForwardGraph::Sliding {
                    x_in_ad,
                    blocks_in_ad,
                    new_blocks_ad,
                    residual_ad,
                    mn_ad,
                } => {
                    let mut scalar_l = (residual_ad.clone() * Tensor::<Ad, 2>::from_inner(g_x.clone())).sum()
                        + (mn_ad.clone() * Tensor::<Ad, 2>::from_inner(g_mn)).sum();
                    for (b_ad, gb) in new_blocks_ad.iter().zip(g_blocks.iter()) {
                        scalar_l = scalar_l + (b_ad.clone() * Tensor::<Ad, 2>::from_inner(gb.clone())).sum();
                    }
                    let g_layer = scalar_l.backward();
                    g_x = x_in_ad
                        .grad(&g_layer)
                        .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
                    g_blocks = blocks_in_ad
                        .iter()
                        .map(|b| b.grad(&g_layer).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev)))
                        .collect();
                }
                LayerForwardGraph::Full {
                    x_in_ad,
                    blocks_in_ad,
                    q_ad,
                    k_ad,
                    v_ad,
                    rel_ad,
                    sinks_ad,
                    gate_ad,
                    sdpa_out_bk,
                    lse_bk,
                    sdpa_out_ad,
                    gate_b_ad,
                    x_in_b_ad,
                    blocks_b_ad,
                    new_blocks_ad,
                    residual_ad,
                    mn_ad,
                } => {
                    let mut scalar_b = (residual_ad.clone() * Tensor::<Ad, 2>::from_inner(g_x.clone())).sum()
                        + (mn_ad.clone() * Tensor::<Ad, 2>::from_inner(g_mn)).sum();
                    for (b_ad, gb) in new_blocks_ad.iter().zip(g_blocks.iter()) {
                        scalar_b = scalar_b + (b_ad.clone() * Tensor::<Ad, 2>::from_inner(gb.clone())).sum();
                    }
                    let grads_b = scalar_b.backward();
                    let g_sdpa_out = sdpa_out_ad
                        .grad(&grads_b)
                        .unwrap_or_else(|| Tensor::<Bk, 2>::zeros(sdpa_out_bk.dims(), &dev));
                    let g_gate = gate_b_ad
                        .grad(&grads_b)
                        .unwrap_or_else(|| Tensor::<Bk, 2>::zeros(gate_ad.dims(), &dev));
                    let g_x_direct = x_in_b_ad
                        .grad(&grads_b)
                        .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
                    let g_blocks_direct: Vec<Tensor<Bk, 2>> = blocks_b_ad
                        .iter()
                        .map(|b| b.grad(&grads_b).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev)))
                        .collect();
                    let (g_q, g_k, g_v, g_rel, g_sinks) = sdpa_full_tiled_bwd(
                        &q_ad.clone().inner(),
                        &k_ad.clone().inner(),
                        &v_ad.clone().inner(),
                        &rel_ad.clone().inner(),
                        &fl.rel_proj_t,
                        &sinks_ad.clone().inner(),
                        sdpa_out_bk,
                        lse_bk,
                        &g_sdpa_out,
                        None,
                        0,
                    );
                    let scalar_a = (q_ad.clone() * Tensor::<Ad, 3>::from_inner(g_q)).sum()
                        + (k_ad.clone() * Tensor::<Ad, 3>::from_inner(g_k)).sum()
                        + (v_ad.clone() * Tensor::<Ad, 3>::from_inner(g_v)).sum()
                        + (rel_ad.clone() * Tensor::<Ad, 3>::from_inner(g_rel)).sum()
                        + (sinks_ad.clone() * Tensor::<Ad, 2>::from_inner(g_sinks)).sum()
                        + (gate_ad.clone() * Tensor::<Ad, 2>::from_inner(g_gate)).sum();
                    let grads_a = scalar_a.backward();
                    g_x = g_x_direct
                        + x_in_ad
                            .grad(&grads_a)
                            .unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev));
                    g_blocks = blocks_in_ad
                        .iter()
                        .zip(g_blocks_direct.into_iter())
                        .map(|(b, gb_d)| {
                            gb_d + b.grad(&grads_a).unwrap_or_else(|| Tensor::<Bk, 2>::zeros([t, h], &dev))
                        })
                        .collect();
                }
            }
        }
        bail!("slot_idx loop ended unexpectedly")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::inkling2_loop::attend::{Kv, KvFormat};

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn max_abs_diff<const D: usize>(a: &Tensor<Bk, D>, b: &Tensor<Bk, D>) -> f32 {
        let va: Vec<f32> = a.clone().into_data().convert::<f32>().to_vec().unwrap();
        let vb: Vec<f32> = b.clone().into_data().convert::<f32>().to_vec().unwrap();
        va.iter()
            .zip(vb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn sdpa_full_tiled_fwd_and_bwd_match_full_autodiff_bf16_and_nvfp4() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let p_len = 73usize;
        let t_len = 13usize;
        let heads = 8usize;
        let kvh = 2usize;
        let hd = 64usize;
        let kv_dim = kvh * hd;
        let d_rel = 16usize;
        let rel_extent = 24usize;

        let k_pre = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(p_len * kv_dim, 11, 0.5), [p_len, kv_dim]), &dev);
        let v_pre = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(p_len * kv_dim, 12, 0.5), [p_len, kv_dim]), &dev);
        let q = Tensor::<Bk, 3>::from_data(TensorData::new(det_vec(t_len * heads * hd, 13, 0.4), [t_len, heads, hd]), &dev);
        let k_new = Tensor::<Bk, 3>::from_data(TensorData::new(det_vec(t_len * kvh * hd, 14, 0.5), [t_len, kvh, hd]), &dev);
        let v_new = Tensor::<Bk, 3>::from_data(TensorData::new(det_vec(t_len * kvh * hd, 15, 0.5), [t_len, kvh, hd]), &dev);
        let rel = Tensor::<Bk, 3>::from_data(TensorData::new(det_vec(t_len * heads * d_rel, 16, 0.3), [t_len, heads, d_rel]), &dev);
        let rel_proj_t = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(d_rel * rel_extent, 17, 0.3), [d_rel, rel_extent]), &dev);
        let sinks = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(t_len * heads, 18, 0.4), [t_len, heads]), &dev);
        let g_out = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(t_len * heads * hd, 19, 0.3), [t_len, heads * hd]), &dev);

        for fmt in [KvFormat::Bf16, KvFormat::Nvfp4] {
            let mut kv = Kv::with_format(64, fmt);
            kv.append(k_pre.clone().cast(FloatDType::BF16), v_pre.clone().cast(FloatDType::BF16));

            let k_stored = kv.keys().unwrap().cast(FloatDType::F32).reshape([p_len, kvh, hd]);
            let v_stored = kv.values().unwrap().cast(FloatDType::F32).reshape([p_len, kvh, hd]);

            let (out_tiled, lse) = sdpa_full_tiled_fwd(
                &q,
                &k_new,
                &v_new,
                &rel,
                &rel_proj_t,
                &sinks,
                Some(&kv),
                p_len,
            );
            let (gq_t, gk_t, gv_t, grel_t, gs_t) = sdpa_full_tiled_bwd(
                &q,
                &k_new,
                &v_new,
                &rel,
                &rel_proj_t,
                &sinks,
                &out_tiled,
                &lse,
                &g_out,
                Some(&kv),
                p_len,
            );

            let q_ad = Tensor::<Ad, 3>::from_inner(q.clone()).require_grad();
            let kn_ad = Tensor::<Ad, 3>::from_inner(k_new.clone()).require_grad();
            let vn_ad = Tensor::<Ad, 3>::from_inner(v_new.clone()).require_grad();
            let rel_ad = Tensor::<Ad, 3>::from_inner(rel.clone()).require_grad();
            let sinks_ad = Tensor::<Ad, 2>::from_inner(sinks.clone()).require_grad();
            let out_ad = b_sdpa_sliding::<Ad>(
                q_ad.clone(),
                kn_ad.clone(),
                vn_ad.clone(),
                rel_ad.clone(),
                Ad::lift(&rel_proj_t),
                sinks_ad.clone(),
                p_len + t_len + 1,
                p_len,
                Some((0, Ad::lift(&k_stored), Ad::lift(&v_stored))),
            );
            let out_ref = out_ad.clone().inner();
            let grads = (out_ad * Tensor::<Ad, 2>::from_inner(g_out.clone())).sum().backward();
            let gq_r = q_ad.grad(&grads).unwrap();
            let gk_r = kn_ad.grad(&grads).unwrap();
            let gv_r = vn_ad.grad(&grads).unwrap();
            let grel_r = rel_ad.grad(&grads).unwrap();
            let gs_r = sinks_ad.grad(&grads).unwrap();

            assert!(max_abs_diff(&out_tiled, &out_ref) < 1e-4, "{fmt:?} out mismatch");
            assert!(max_abs_diff(&gq_t, &gq_r) < 1e-4, "{fmt:?} g_q mismatch");
            assert!(max_abs_diff(&gk_t, &gk_r) < 1e-4, "{fmt:?} g_k mismatch");
            assert!(max_abs_diff(&gv_t, &gv_r) < 1e-4, "{fmt:?} g_v mismatch");
            assert!(max_abs_diff(&grel_t, &grel_r) < 1e-4, "{fmt:?} g_rel mismatch");
            assert!(max_abs_diff(&gs_t, &gs_r) < 1e-4, "{fmt:?} g_sinks mismatch");
        }
    }

    #[test]
    fn sconv_and_dconv_with_hist_match_full_sequence_autodiff() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let p = 9usize;
        let t = 7usize;
        let k = 4usize;
        let heads = 2usize;
        let hd = 8usize;
        let c = heads * hd;

        let x_full = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec((p + t) * c, 21, 0.5), [p + t, c]), &dev);
        let w_s = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(c * k, 22, 0.3), [c, k]), &dev);
        let dyn_full = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec((p + t) * heads * k, 23, 0.3), [p + t, heads * k]), &dev);
        let stat = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(k * c, 24, 0.3), [k, c]), &dev);
        let g_out = Tensor::<Bk, 2>::from_data(TensorData::new(det_vec(t * c, 25, 0.4), [t, c]), &dev);

        let x_full_ad = Tensor::<Ad, 2>::from_inner(x_full.clone()).require_grad();
        let y_full = b_sconv_with_hist(x_full_ad.clone(), None, Ad::lift(&w_s), 0.5);
        let y_ref = y_full.clone().slice([p..p + t, 0..c]).inner();
        let g_ref = (y_full.slice([p..p + t, 0..c]) * Tensor::<Ad, 2>::from_inner(g_out.clone()))
            .sum()
            .backward();
        let gx_ref = x_full_ad.grad(&g_ref).unwrap().slice([p..p + t, 0..c]);

        let hist = x_full.clone().slice([p - (k - 1)..p, 0..c]);
        let x_chunk_ad = Tensor::<Ad, 2>::from_inner(x_full.clone().slice([p..p + t, 0..c])).require_grad();
        let y_chunk = b_sconv_with_hist(x_chunk_ad.clone(), Some(Ad::lift(&hist)), Ad::lift(&w_s), 0.5);
        let y_got = y_chunk.clone().inner();
        let g_got = (y_chunk * Tensor::<Ad, 2>::from_inner(g_out.clone())).sum().backward();
        let gx_got = x_chunk_ad.grad(&g_got).unwrap();
        assert!(max_abs_diff(&y_got, &y_ref) < 1e-5, "sconv forward mismatch");
        assert!(max_abs_diff(&gx_got, &gx_ref) < 1e-5, "sconv grad mismatch");

        let x_full_ad2 = Tensor::<Ad, 2>::from_inner(x_full.clone()).require_grad();
        let dyn_full_ad = Tensor::<Ad, 2>::from_inner(dyn_full.clone()).require_grad();
        let dy_full = b_dconv_with_hist(x_full_ad2.clone(), None, dyn_full_ad.clone(), Ad::lift(&stat), heads, k);
        let dy_ref = dy_full.clone().slice([p..p + t, 0..c]).inner();
        let dg_ref = (dy_full.slice([p..p + t, 0..c]) * Tensor::<Ad, 2>::from_inner(g_out.clone()))
            .sum()
            .backward();
        let dgx_ref = x_full_ad2.grad(&dg_ref).unwrap().slice([p..p + t, 0..c]);
        let dgd_ref = dyn_full_ad.grad(&dg_ref).unwrap().slice([p..p + t, 0..heads * k]);

        let x_c_ad = Tensor::<Ad, 2>::from_inner(x_full.slice([p..p + t, 0..c])).require_grad();
        let d_c_ad = Tensor::<Ad, 2>::from_inner(dyn_full.slice([p..p + t, 0..heads * k])).require_grad();
        let dy_chunk = b_dconv_with_hist(x_c_ad.clone(), Some(Ad::lift(&hist)), d_c_ad.clone(), Ad::lift(&stat), heads, k);
        let dy_got = dy_chunk.clone().inner();
        let dg_got = (dy_chunk * Tensor::<Ad, 2>::from_inner(g_out)).sum().backward();
        let dgx_got = x_c_ad.grad(&dg_got).unwrap();
        let dgd_got = d_c_ad.grad(&dg_got).unwrap();
        assert!(max_abs_diff(&dy_got, &dy_ref) < 1e-5, "dconv forward mismatch");
        assert!(max_abs_diff(&dgx_got, &dgx_ref) < 1e-5, "dconv x grad mismatch");
        assert!(max_abs_diff(&dgd_got, &dgd_ref) < 1e-5, "dconv dyn grad mismatch");
    }
}
