//! Inkling 2 Mini's drafter (`mtp.safetensors`, DSpark): a block of seven draft
//! tokens from the target's own hidden states, for speculative decoding.
//!
//! From vLLM 1fd30e4f (`models/inkling2/nvidia/dspark.py`, `ops/dspark.py`,
//! `speculator.py`), with the positions as its DFlash preparation sets them:
//!
//! ```text
//! f[0..4]    the target's hidden state at four points, per committed token
//! ctx_i      = rms_norm(sum_j softmax(fuse[i])_j f[j], dflare_norm_i)
//! K_i, V_i   = rope(rms_norm(k_proj_ctx ctx_i)), v_proj_ctx ctx_i       at the token's position
//! x          = [embed_norm(embed[anchor]), mask x 7]                    at P .. P+7, P the anchor's
//! layer i    : x += attn(norm x), x += mlp(norm x); every query sees the
//!              committed K, V (a local layer, the last 1024 before P) and the
//!              whole block, which is not causal
//! h          = norm(x);  base = unembed h[1..8]                         row i drafts position P+i
//! head       : s = 0, prev = anchor; for each draft
//!              g, c, o = rnn_proj [s, w1[prev], h_i, f_rnn]
//!              s = sigmoid(g) s + (1 - sigmoid(g)) tanh(c)
//!              logits = softcap(base_i + unembed (hidden_out tanh(o)));  prev = argmax
//! ```
//!
//! `f_rnn` is the fourth mix, of the last committed token. All stored weights
//! and intermediate activations stay in BF16 on the device (sharing the
//! target's bound unembedding, BF16 KV segments with vectorized FlashDecoding,
//! packed `kv_ctx`/`qkv`/`gate_up` projections, and fused GPU Markov RNN +
//! vocab-argmax kernels that never materialize intermediate `[vocab]` buffers).
//!
//! Scope, stated: greedy drafting of one sequence. The drafter's own state is
//! the committed context's keys and values, which only grow: a rejected draft
//! never reaches them, because the block's are per call.

use anyhow::{Result, anyhow, ensure};
use burn::tensor::{DType, Tensor, TensorData};
use cubecl::cuda::CudaRuntime;
use cubecl::prelude::*;
use cubecl::server::Handle;
use half::bf16;

use crate::models::inkling::bf16gemm::Bf16W;
use crate::models::inkling::burn::linear_bf16;
use crate::models::inkling::flash::{self, KeyRun, KvElem};
use crate::models::inkling::seam::{
    Bk, client_of, contiguous, handle_of, handle_of_any, tensor_of, tensor_of_dt,
};
use crate::models::inkling2_loop::attend::{KEY_TILE, Kv};
use crate::models::inkling2_loop::config::{Inkling2LoopConfig, Inkling2MtpConfig};
use crate::models::inkling2_loop::layout::Dtype;
use crate::models::inkling2_loop::pile::MiniRoot;
use crate::models::inkling2_loop::session::MiniModel;
use crate::models::inkling2_loop::sliding::{Dev, bf16_to_f32};

/// The rotary base the release's `mtp_config` states.
const ROPE_THETA: f64 = 1e6;
const WARP: u32 = 32;
const BLOCK_256: u32 = 256;
const ARGMAX_CUBES: u32 = 384;
const NEG_INF: f32 = -3.402_823_5e38;

#[cube]
fn cube_sum_256(val: f32, smem: &mut SharedMemory<f32>) -> f32 {
    let s = plane_sum(val);
    let lane = UNIT_POS_PLANE;
    let warp = (UNIT_POS_X / WARP) as usize;
    if lane == 0u32 {
        smem[warp] = s;
    }
    sync_cube();
    if warp == 0 {
        let v = if lane < 8u32 {
            smem[lane as usize]
        } else {
            f32::new(0.0f32)
        };
        let wsum = plane_sum(v);
        if lane == 0u32 {
            smem[0] = wsum;
        }
    }
    sync_cube();
    smem[0]
}

/// Fused 4-tap weighted mix + RMSNorm -> BF16.
/// `f0..f2` are F32 `[_, h]`; `f3` is BF16 when `f3_is_bf16` else F32.
/// Processes `rows` starting at `row_start` in each tap.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dspark_mix_rms_norm_kernel(
    f0: &Array<f32>,
    f1: &Array<f32>,
    f2: &Array<f32>,
    f3_f32: &Array<f32>,
    f3_bf16: &Array<bf16>,
    gain: &Array<f32>,
    out: &mut Array<bf16>,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    row_start: u32,
    eps: f32,
    #[comptime] h: u32,
    #[comptime] f3_is_bf16: bool,
) {
    let r = CUBE_POS_X;
    let tid = UNIT_POS_X;
    let src_base = (row_start + r) * h;
    let dst_base = r * h;
    let mut smem = SharedMemory::<f32>::new(8usize);

    let mut sq = 0.0f32;
    let mut c = tid;
    while c < h {
        let idx = (src_base + c) as usize;
        let v0 = f32::cast_from(bf16::cast_from(f0[idx]));
        let v1 = f32::cast_from(bf16::cast_from(f1[idx]));
        let v2 = f32::cast_from(bf16::cast_from(f2[idx]));
        let v3 = if comptime!(f3_is_bf16) {
            f32::cast_from(f3_bf16[idx])
        } else {
            f32::cast_from(bf16::cast_from(f3_f32[idx]))
        };
        let m = v0 * a0 + v1 * a1 + v2 * a2 + v3 * a3;
        sq += m * m;
        c += BLOCK_256;
    }
    let total_sq = cube_sum_256(sq, &mut smem);
    let inv = 1.0f32 / Sqrt::sqrt(total_sq / f32::cast_from(h) + eps);

    let mut c = tid;
    while c < h {
        let idx = (src_base + c) as usize;
        let v0 = f32::cast_from(bf16::cast_from(f0[idx]));
        let v1 = f32::cast_from(bf16::cast_from(f1[idx]));
        let v2 = f32::cast_from(bf16::cast_from(f2[idx]));
        let v3 = if comptime!(f3_is_bf16) {
            f32::cast_from(f3_bf16[idx])
        } else {
            f32::cast_from(bf16::cast_from(f3_f32[idx]))
        };
        let m = v0 * a0 + v1 * a1 + v2 * a2 + v3 * a3;
        out[(dst_base + c) as usize] = bf16::cast_from(m * inv * gain[c as usize]);
        c += BLOCK_256;
    }
}

/// Fused packed `kv_ctx` (`[total_rows, 2 * kvd]` F32) -> per-head RMSNorm + NeoX
/// RoPE on K, BF16 cast on V, written directly into a `Kv` BF16 segment at
/// `dst_row_off .. dst_row_off + take`.
/// One warp (32 lanes) per `(row, kv_head)` across `2 * kvh` streams (first
/// `kvh` for K, second `kvh` for V).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dspark_kv_ctx_into_kv_kernel(
    packed: &Array<f32>,
    k_norm: &Array<f32>,
    inv_freq: &Array<f64>,
    k_seg: &mut Array<bf16>,
    v_seg: &mut Array<bf16>,
    src_row_off: u32,
    dst_row_off: u32,
    first_pos: u32,
    take: u32,
    eps: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
) {
    let warp_id = CUBE_POS_X * 4u32 + (UNIT_POS_X / WARP);
    let lane = UNIT_POS_PLANE;
    let total_warps = take * (2u32 * kvh);
    if warp_id >= total_warps {
        terminate!();
    }
    let streams = 2u32 * kvh;
    let r = warp_id / streams;
    let s = warp_id % streams;
    let kvd = kvh * hd;
    let packed_stride = 2u32 * kvd;
    let half = hd / 2u32;

    if s < kvh {
        let src_base = (src_row_off + r) * packed_stride + s * hd;
        let dst_base = (dst_row_off + r) * kvd + s * hd;
        let pos = first_pos + r;

        let mut sq = 0.0f32;
        let mut j = lane;
        while j < half {
            let lo = f32::cast_from(bf16::cast_from(packed[(src_base + j) as usize]));
            let hi = f32::cast_from(bf16::cast_from(packed[(src_base + half + j) as usize]));
            sq += lo * lo + hi * hi;
            j += WARP;
        }
        let total_sq = plane_sum(sq);
        let inv = 1.0f32 / Sqrt::sqrt(total_sq / f32::cast_from(hd) + eps);

        let mut j = lane;
        while j < half {
            let lo = f32::cast_from(bf16::cast_from(packed[(src_base + j) as usize]));
            let hi = f32::cast_from(bf16::cast_from(packed[(src_base + half + j) as usize]));
            let a = f32::cast_from(bf16::cast_from(lo * inv * k_norm[j as usize]));
            let b = f32::cast_from(bf16::cast_from(hi * inv * k_norm[(half + j) as usize]));
            let angle = f64::cast_from(pos) * inv_freq[j as usize];
            let cos = f32::cast_from(Cos::cos(angle));
            let sin = f32::cast_from(Sin::sin(angle));
            k_seg[(dst_base + j) as usize] = bf16::cast_from(a * cos - b * sin);
            k_seg[(dst_base + half + j) as usize] = bf16::cast_from(b * cos + a * sin);
            j += WARP;
        }
    } else {
        let h_idx = s - kvh;
        let src_base = (src_row_off + r) * packed_stride + kvd + h_idx * hd;
        let dst_base = (dst_row_off + r) * kvd + h_idx * hd;
        let mut j = lane;
        while j < hd {
            v_seg[(dst_base + j) as usize] = bf16::cast_from(packed[(src_base + j) as usize]);
            j += WARP;
        }
    }
}

/// Fused packed `qkv` (`[t, qd + 2 * kvd]` F32) -> Q (F32, BF16-rounded, per-head
/// RMSNorm + RoPE), K (BF16, per-head RMSNorm + RoPE), V (BF16).
/// One warp (32 lanes) per `(row, head)` across `heads + 2 * kvh` streams.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dspark_qkv_prep_kernel(
    packed: &Array<f32>,
    q_norm: &Array<f32>,
    k_norm: &Array<f32>,
    inv_freq: &Array<f64>,
    q_out: &mut Array<f32>,
    k_out: &mut Array<bf16>,
    v_out: &mut Array<bf16>,
    first_pos: u32,
    t: u32,
    eps: f32,
    #[comptime] heads: u32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
) {
    let warp_id = CUBE_POS_X * 4u32 + (UNIT_POS_X / WARP);
    let lane = UNIT_POS_PLANE;
    let streams = heads + 2u32 * kvh;
    if warp_id >= t * streams {
        terminate!();
    }
    let r = warp_id / streams;
    let s = warp_id % streams;
    let qd = heads * hd;
    let kvd = kvh * hd;
    let packed_stride = qd + 2u32 * kvd;
    let half = hd / 2u32;
    let pos = first_pos + r;

    if s < heads {
        let src_base = r * packed_stride + s * hd;
        let dst_base = r * qd + s * hd;
        let mut sq = 0.0f32;
        let mut j = lane;
        while j < half {
            let lo = f32::cast_from(bf16::cast_from(packed[(src_base + j) as usize]));
            let hi = f32::cast_from(bf16::cast_from(packed[(src_base + half + j) as usize]));
            sq += lo * lo + hi * hi;
            j += WARP;
        }
        let total_sq = plane_sum(sq);
        let inv = 1.0f32 / Sqrt::sqrt(total_sq / f32::cast_from(hd) + eps);
        let mut j = lane;
        while j < half {
            let lo = f32::cast_from(bf16::cast_from(packed[(src_base + j) as usize]));
            let hi = f32::cast_from(bf16::cast_from(packed[(src_base + half + j) as usize]));
            let a = f32::cast_from(bf16::cast_from(lo * inv * q_norm[j as usize]));
            let b = f32::cast_from(bf16::cast_from(hi * inv * q_norm[(half + j) as usize]));
            let angle = f64::cast_from(pos) * inv_freq[j as usize];
            let cos = f32::cast_from(Cos::cos(angle));
            let sin = f32::cast_from(Sin::sin(angle));
            q_out[(dst_base + j) as usize] = f32::cast_from(bf16::cast_from(a * cos - b * sin));
            q_out[(dst_base + half + j) as usize] =
                f32::cast_from(bf16::cast_from(b * cos + a * sin));
            j += WARP;
        }
    } else if s < heads + kvh {
        let h_idx = s - heads;
        let src_base = r * packed_stride + qd + h_idx * hd;
        let dst_base = r * kvd + h_idx * hd;
        let mut sq = 0.0f32;
        let mut j = lane;
        while j < half {
            let lo = f32::cast_from(bf16::cast_from(packed[(src_base + j) as usize]));
            let hi = f32::cast_from(bf16::cast_from(packed[(src_base + half + j) as usize]));
            sq += lo * lo + hi * hi;
            j += WARP;
        }
        let total_sq = plane_sum(sq);
        let inv = 1.0f32 / Sqrt::sqrt(total_sq / f32::cast_from(hd) + eps);
        let mut j = lane;
        while j < half {
            let lo = f32::cast_from(bf16::cast_from(packed[(src_base + j) as usize]));
            let hi = f32::cast_from(bf16::cast_from(packed[(src_base + half + j) as usize]));
            let a = f32::cast_from(bf16::cast_from(lo * inv * k_norm[j as usize]));
            let b = f32::cast_from(bf16::cast_from(hi * inv * k_norm[(half + j) as usize]));
            let angle = f64::cast_from(pos) * inv_freq[j as usize];
            let cos = f32::cast_from(Cos::cos(angle));
            let sin = f32::cast_from(Sin::sin(angle));
            k_out[(dst_base + j) as usize] = bf16::cast_from(a * cos - b * sin);
            k_out[(dst_base + half + j) as usize] = bf16::cast_from(b * cos + a * sin);
            j += WARP;
        }
    } else {
        let h_idx = s - heads - kvh;
        let src_base = r * packed_stride + qd + kvd + h_idx * hd;
        let dst_base = r * kvd + h_idx * hd;
        let mut j = lane;
        while j < hd {
            v_out[(dst_base + j) as usize] = bf16::cast_from(packed[(src_base + j) as usize]);
            j += WARP;
        }
    }
}

/// Build the draft block input `residual = [bf16(anchor_embed), mask x (b-1)]`
/// and its RMS-normed layer-0 input `x_out = bf16(rms_norm(residual, norm0))`.
#[cube(launch_unchecked)]
fn dspark_build_block_input_kernel(
    anchor: &Array<f32>,
    mask: &Array<bf16>,
    norm0: &Array<f32>,
    res_out: &mut Array<bf16>,
    x_out: &mut Array<bf16>,
    eps: f32,
    #[comptime] h: u32,
) {
    let r = CUBE_POS_X;
    let tid = UNIT_POS_X;
    let dst_base = r * h;
    let mut smem = SharedMemory::<f32>::new(8usize);

    let mut sq = 0.0f32;
    let mut c = tid;
    while c < h {
        let v_bf16 = if r == 0u32 {
            bf16::cast_from(anchor[c as usize])
        } else {
            mask[c as usize]
        };
        res_out[(dst_base + c) as usize] = v_bf16;
        let v = f32::cast_from(v_bf16);
        sq += v * v;
        c += BLOCK_256;
    }
    let total_sq = cube_sum_256(sq, &mut smem);
    let inv = 1.0f32 / Sqrt::sqrt(total_sq / f32::cast_from(h) + eps);

    let mut c = tid;
    while c < h {
        let v = f32::cast_from(res_out[(dst_base + c) as usize]);
        x_out[(dst_base + c) as usize] = bf16::cast_from(v * inv * norm0[c as usize]);
        c += BLOCK_256;
    }
}

/// Fused `sum = res_bf16 + bf16(delta_f32)`, writing `res_out = bf16(sum)` and
/// `norm_out = bf16(rms_norm(sum, gain, eps))`.
#[cube(launch_unchecked)]
fn dspark_add_rms_norm_kernel(
    res_in: &Array<bf16>,
    delta: &Array<f32>,
    gain: &Array<f32>,
    res_out: &mut Array<bf16>,
    norm_out: &mut Array<bf16>,
    eps: f32,
    #[comptime] h: u32,
) {
    let r = CUBE_POS_X;
    let tid = UNIT_POS_X;
    let base = r * h;
    let mut smem = SharedMemory::<f32>::new(8usize);

    let mut sq = 0.0f32;
    let mut c = tid;
    while c < h {
        let idx = (base + c) as usize;
        let sum = f32::cast_from(res_in[idx]) + f32::cast_from(bf16::cast_from(delta[idx]));
        res_out[idx] = bf16::cast_from(sum);
        sq += sum * sum;
        c += BLOCK_256;
    }
    let total_sq = cube_sum_256(sq, &mut smem);
    let inv = 1.0f32 / Sqrt::sqrt(total_sq / f32::cast_from(h) + eps);

    let mut c = tid;
    while c < h {
        let idx = (base + c) as usize;
        let sum = f32::cast_from(res_in[idx]) + f32::cast_from(bf16::cast_from(delta[idx]));
        norm_out[idx] = bf16::cast_from(sum * inv * gain[c as usize]);
        c += BLOCK_256;
    }
}

/// Fused packed `[gate, up]` (`[rows, 2 * inter]` F32) -> `bf16(silu(bf16(gate)) * bf16(up))`.
#[cube(launch_unchecked)]
fn dspark_swiglu_bf16_kernel(
    packed: &Array<f32>,
    out: &mut Array<bf16>,
    total: u32,
    #[comptime] inter: u32,
) {
    let p = ABSOLUTE_POS as u32;
    if p < total {
        let r = p / inter;
        let c = p % inter;
        let row_base = r * (2u32 * inter);
        let g = f32::cast_from(bf16::cast_from(packed[(row_base + c) as usize]));
        let u = f32::cast_from(bf16::cast_from(packed[(row_base + inter + c) as usize]));
        let silu_g = g / (1.0f32 + Exp::exp(-g));
        out[p as usize] = bf16::cast_from(silu_g * u);
    }
}

/// Transpose `[r + 1, vocab_rows]` F32 (from `linear_bf16([out_w^T; out_b^T], &unembed)`)
/// into `fold_out` (`[vocab_rows, r]` BF16) and `fold_bias_out` (`[vocab_rows]` BF16).
#[cube(launch_unchecked)]
fn dspark_transpose_fold_bf16_kernel(
    folded_t: &Array<f32>,
    fold_out: &mut Array<bf16>,
    fold_bias_out: &mut Array<bf16>,
    vocab_rows: u32,
    #[comptime] r: u32,
) {
    let p = ABSOLUTE_POS as u32;
    let total = vocab_rows * r;
    if p < total {
        let v = p / r;
        let j = p % r;
        fold_out[p as usize] = bf16::cast_from(folded_t[(j * vocab_rows + v) as usize]);
        if j == 0u32 {
            fold_bias_out[v as usize] = bf16::cast_from(folded_t[(r * vocab_rows + v) as usize]);
        }
    }
}

/// Fused vectorized multi-cube Markov RNN step (`r / 16` cubes × 256 threads =
/// 16 half-warps per cube, 16 lanes per output channel):
/// loads `[s_in, w1[prev]]` into shared memory, computes `g, c, o` via `rnn_step`
/// (`Vector<bf16, Const<8>>` loads, input vector reused across all 3 gates) plus
/// `ctx_h[step] + f_proj + rnn_bias`, rounds to BF16, updates `s_out`, and emits
/// `latent_out = bf16(tanh(o))`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dspark_markov_rnn_step_kernel(
    s_in: &Array<bf16>,
    w1: &Array<bf16>,
    prev_buf: &Array<u32>,
    rnn_step: &Array<Vector<bf16, Const<8>>>,
    ctx_h: &Array<f32>,
    f_proj: &Array<f32>,
    rnn_bias: &Array<f32>,
    s_out: &mut Array<bf16>,
    latent_out: &mut Array<bf16>,
    step_idx: u32,
    #[comptime] r: u32,
) {
    let tid = UNIT_POS_X;
    let sub_id = tid / 16u32;
    let sub_lane = tid % 16u32;
    let two_r = 2u32 * r;
    let two_r_vecs = two_r / 8u32;
    let three_r = 3u32 * r;
    let mut inp = SharedMemory::<f32>::new(two_r as usize);

    let prev = prev_buf[0];
    let mut j = tid;
    while j < r {
        inp[j as usize] = f32::cast_from(s_in[j as usize]);
        inp[(r + j) as usize] = f32::cast_from(w1[(prev * r + j) as usize]);
        j += BLOCK_256;
    }
    sync_cube();

    let out_i = CUBE_POS_X * 16u32 + sub_id;
    let row0 = out_i;
    let row1 = r + out_i;
    let row2 = two_r + out_i;
    let w0_base = row0 * two_r_vecs;
    let w1_base = row1 * two_r_vecs;
    let w2_base = row2 * two_r_vecs;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut vi = sub_lane;
    while vi < two_r_vecs {
        let mut lv = Vector::<f32, Const<8>>::new(0.0f32);
        let lbase = vi * 8u32;
        #[unroll]
        for lane_j in 0..8u32 {
            lv[lane_j as usize] = inp[(lbase + lane_j) as usize];
        }
        let wv0 = Vector::<f32, Const<8>>::cast_from(rnn_step[(w0_base + vi) as usize]);
        let wv1 = Vector::<f32, Const<8>>::cast_from(rnn_step[(w1_base + vi) as usize]);
        let wv2 = Vector::<f32, Const<8>>::cast_from(rnn_step[(w2_base + vi) as usize]);
        acc0 += f32::cast_from(Vector::vector_sum(wv0 * lv));
        acc1 += f32::cast_from(Vector::vector_sum(wv1 * lv));
        acc2 += f32::cast_from(Vector::vector_sum(wv2 * lv));
        vi += 16u32;
    }

    acc0 += plane_shuffle_xor(acc0, 8u32);
    acc0 += plane_shuffle_xor(acc0, 4u32);
    acc0 += plane_shuffle_xor(acc0, 2u32);
    acc0 += plane_shuffle_xor(acc0, 1u32);

    acc1 += plane_shuffle_xor(acc1, 8u32);
    acc1 += plane_shuffle_xor(acc1, 4u32);
    acc1 += plane_shuffle_xor(acc1, 2u32);
    acc1 += plane_shuffle_xor(acc1, 1u32);

    acc2 += plane_shuffle_xor(acc2, 8u32);
    acc2 += plane_shuffle_xor(acc2, 4u32);
    acc2 += plane_shuffle_xor(acc2, 2u32);
    acc2 += plane_shuffle_xor(acc2, 1u32);

    if sub_lane == 0u32 {
        let ctx_base = step_idx * three_r;
        let raw0 = f32::cast_from(bf16::cast_from(
            acc0 + ctx_h[(ctx_base + row0) as usize]
                + f_proj[row0 as usize]
                + rnn_bias[row0 as usize],
        ));
        let raw1 = f32::cast_from(bf16::cast_from(
            acc1 + ctx_h[(ctx_base + row1) as usize]
                + f_proj[row1 as usize]
                + rnn_bias[row1 as usize],
        ));
        let raw2 = f32::cast_from(bf16::cast_from(
            acc2 + ctx_h[(ctx_base + row2) as usize]
                + f_proj[row2 as usize]
                + rnn_bias[row2 as usize],
        ));

        let g = f32::cast_from(bf16::cast_from(1.0f32 / (1.0f32 + Exp::exp(-raw0))));
        let c = f32::cast_from(bf16::cast_from(Tanh::tanh(raw1)));
        let lat = bf16::cast_from(Tanh::tanh(raw2));

        let s_val = inp[out_i as usize];
        let one_minus_g = f32::cast_from(bf16::cast_from(1.0f32 - g));
        let keep = f32::cast_from(bf16::cast_from(g * s_val));
        let upd = f32::cast_from(bf16::cast_from(one_minus_g * c));
        s_out[out_i as usize] = bf16::cast_from(keep + upd);
        latent_out[out_i as usize] = lat;
    }
}

/// Fused Markov vocabulary GEMV + bias + base + softcap + online safe-softmax
/// + cube-level argmax.
///
/// Each cube has 256 threads = 16 half-warps (16 lanes per vocab row). Every
/// 32-lane warp executes the same loop count (looping on `v_warp_base < vocab`)
/// so `plane_shuffle_xor` is always warp-converged. Never writes `[vocab]` to DRAM;
/// maintaining online `sum_exp` alongside `(best_val, best_idx)` gives exact
/// `T = 1` softmax probability `p_draft` at zero extra DRAM traffic.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dspark_markov_vocab_argmax_kernel(
    fold: &Array<Vector<bf16, Const<8>>>,
    fold_bias: &Array<bf16>,
    base_bf16: &Array<bf16>,
    latent: &Array<bf16>,
    partial_val: &mut Array<f32>,
    partial_idx: &mut Array<u32>,
    partial_sum: &mut Array<f32>,
    step_idx: u32,
    vocab: u32,
    vocab_rows: u32,
    cap: f32,
    #[comptime] r: u32,
) {
    let tid = UNIT_POS_X;
    let sub_id = tid / 16u32;
    let sub_lane = tid % 16u32;
    let r_vecs = r / 8u32;

    let mut s_lat = SharedMemory::<f32>::new(r as usize);
    let mut s_val = SharedMemory::<f32>::new(16usize);
    let mut s_idx = SharedMemory::<u32>::new(16usize);
    let mut s_sum = SharedMemory::<f32>::new(16usize);

    let mut i = tid;
    while i < r {
        s_lat[i as usize] = f32::cast_from(latent[i as usize]);
        i += BLOCK_256;
    }
    sync_cube();

    let mut best_val = f32::new(NEG_INF);
    let mut best_idx = 0u32;
    let mut sum_exp = 0.0f32;
    let base_row_off = step_idx * vocab_rows;
    let inv_cap = 1.0f32 / cap;
    let stride = CUBE_COUNT_X * 16u32;
    let mut v_warp_base = CUBE_POS_X * 16u32 + (sub_id & 0xFFFF_FFFEu32);

    while v_warp_base < vocab {
        let v = v_warp_base + (sub_id & 1u32);
        let active = v < vocab;
        let mut dot = 0.0f32;
        if active {
            let row_vec_base = v * r_vecs;
            let mut vi = sub_lane;
            while vi < r_vecs {
                let wv = Vector::<f32, Const<8>>::cast_from(fold[(row_vec_base + vi) as usize]);
                let mut lv = Vector::<f32, Const<8>>::new(0.0f32);
                let lbase = vi * 8u32;
                #[unroll]
                for lane_j in 0..8u32 {
                    lv[lane_j as usize] = s_lat[(lbase + lane_j) as usize];
                }
                dot += f32::cast_from(Vector::vector_sum(wv * lv));
                vi += 16u32;
            }
        }
        dot += plane_shuffle_xor(dot, 8u32);
        dot += plane_shuffle_xor(dot, 4u32);
        dot += plane_shuffle_xor(dot, 2u32);
        dot += plane_shuffle_xor(dot, 1u32);

        if active && sub_lane == 0u32 {
            let bias = f32::cast_from(bf16::cast_from(dot + f32::cast_from(fold_bias[v as usize])));
            let base_v = f32::cast_from(base_bf16[(base_row_off + v) as usize]);
            let logit = f32::cast_from(bf16::cast_from(base_v + bias));
            let capped = f32::cast_from(bf16::cast_from(Tanh::tanh(logit * inv_cap) * cap));
            if capped > best_val {
                if sum_exp > 0.0f32 {
                    sum_exp = sum_exp * Exp::exp(best_val - capped) + 1.0f32;
                } else {
                    sum_exp = 1.0f32;
                }
                best_val = capped;
                best_idx = v;
            } else {
                if capped == best_val && v < best_idx {
                    best_idx = v;
                }
                sum_exp += Exp::exp(capped - best_val);
            }
        }
        v_warp_base += stride;
    }

    if sub_lane == 0u32 {
        s_val[sub_id as usize] = best_val;
        s_idx[sub_id as usize] = best_idx;
        s_sum[sub_id as usize] = sum_exp;
    }
    sync_cube();

    if tid == 0u32 {
        let mut cv = s_val[0];
        let mut ci = s_idx[0];
        let mut cs = s_sum[0];
        for s in 1..16u32 {
            let vv = s_val[s as usize];
            let ii = s_idx[s as usize];
            let vs = s_sum[s as usize];
            if vs > 0.0f32 {
                if cs == 0.0f32 {
                    cv = vv;
                    ci = ii;
                    cs = vs;
                } else if vv > cv {
                    cs = cs * Exp::exp(cv - vv) + vs;
                    cv = vv;
                    ci = ii;
                } else {
                    if vv == cv && ii < ci {
                        ci = ii;
                    }
                    cs += vs * Exp::exp(vv - cv);
                }
            }
        }
        partial_val[CUBE_POS_X as usize] = cv;
        partial_idx[CUBE_POS_X as usize] = ci;
        partial_sum[CUBE_POS_X as usize] = cs;
    }
}

#[cube]
fn reduce_argmax_step(
    s_val: &mut SharedMemory<f32>,
    s_idx: &mut SharedMemory<u32>,
    s_sum: &mut SharedMemory<f32>,
    tid: u32,
    #[comptime] stride: u32,
) {
    if tid < stride {
        let vv = s_val[(tid + stride) as usize];
        let ii = s_idx[(tid + stride) as usize];
        let vs = s_sum[(tid + stride) as usize];
        let cv = s_val[tid as usize];
        let ci = s_idx[tid as usize];
        let cs = s_sum[tid as usize];
        if vs > 0.0f32 {
            if cs == 0.0f32 {
                s_val[tid as usize] = vv;
                s_idx[tid as usize] = ii;
                s_sum[tid as usize] = vs;
            } else if vv > cv {
                s_val[tid as usize] = vv;
                s_idx[tid as usize] = ii;
                s_sum[tid as usize] = cs * Exp::exp(cv - vv) + vs;
            } else {
                if vv == cv && ii < ci {
                    s_idx[tid as usize] = ii;
                }
                s_sum[tid as usize] = cs + vs * Exp::exp(vv - cv);
            }
        }
    }
    sync_cube();
}

/// Final 1-cube reduction of `num_partials` `(val, idx, sum_exp)` triples into
/// `prev_buf[0]`, `drafts_out[step_idx]`, `probs_out[step_idx]`, and `step_prob[0]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dspark_argmax_reduce_kernel(
    partial_val: &Array<f32>,
    partial_idx: &Array<u32>,
    partial_sum: &Array<f32>,
    prev_buf: &mut Array<u32>,
    drafts_out: &mut Array<u32>,
    probs_out: &mut Array<f32>,
    step_prob: &mut Array<f32>,
    step_idx: u32,
    num_partials: u32,
) {
    let tid = UNIT_POS_X;
    let mut s_val = SharedMemory::<f32>::new(BLOCK_256 as usize);
    let mut s_idx = SharedMemory::<u32>::new(BLOCK_256 as usize);
    let mut s_sum = SharedMemory::<f32>::new(BLOCK_256 as usize);

    let mut bv = f32::new(NEG_INF);
    let mut bi = 0u32;
    let mut bs = 0.0f32;
    let mut i = tid;
    while i < num_partials {
        let vv = partial_val[i as usize];
        let ii = partial_idx[i as usize];
        let vs = partial_sum[i as usize];
        if vs > 0.0f32 {
            if bs == 0.0f32 {
                bv = vv;
                bi = ii;
                bs = vs;
            } else if vv > bv {
                bs = bs * Exp::exp(bv - vv) + vs;
                bv = vv;
                bi = ii;
            } else {
                if vv == bv && ii < bi {
                    bi = ii;
                }
                bs += vs * Exp::exp(vv - bv);
            }
        }
        i += BLOCK_256;
    }
    s_val[tid as usize] = bv;
    s_idx[tid as usize] = bi;
    s_sum[tid as usize] = bs;
    sync_cube();

    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 128u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 64u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 32u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 16u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 8u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 4u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 2u32);
    reduce_argmax_step(&mut s_val, &mut s_idx, &mut s_sum, tid, 1u32);

    if tid == 0u32 {
        let winner = s_idx[0];
        let denom = s_sum[0];
        let mut prob = 0.0f32;
        if denom > 0.0f32 {
            prob = 1.0f32 / denom;
        }
        prev_buf[0] = winner;
        drafts_out[step_idx as usize] = winner;
        probs_out[step_idx as usize] = prob;
        step_prob[0] = prob;
    }
}

struct Layer {
    local: bool,
    input_norm: Handle,
    post_norm: Handle,
    dflare_norm: Handle,
    q_norm: Handle,
    k_norm: Handle,
    k_norm_ctx: Handle,
    /// Packed `[q; k; v]` (`[qd + 2 * kvd, h]`).
    qkv: Bf16W,
    o: Bf16W,
    /// Packed `[k_ctx; v_ctx]` (`[2 * kvd, h]`).
    kv_ctx: Bf16W,
    /// Packed `[gate; up]` (`[2 * inter, h]`).
    gate_up: Bf16W,
    down: Bf16W,
}

/// The drafter's weights, bound once beside a [`MiniModel`]'s.
pub struct Drafter {
    cfg: Inkling2MtpConfig,
    eps: f32,
    window: usize,
    cap: f32,
    vocab: usize,
    vocab_rows: usize,
    layers: Vec<Layer>,
    norm: Handle,
    /// `[h]` BF16 mask embedding.
    mask: Handle,
    /// `[hd / 2]` F64 inverse rotary frequencies.
    inv_freq: Handle,
    /// `[block_size * heads, 1]` F32 zeros for non-causal zero-bias FlashDecoding.
    zero_rel: Handle,
    /// One row of 4 fusion weights per layer, then the head's.
    alpha: Vec<[f32; 4]>,
    head_norm: Handle,
    /// Shared target unembedding (`[vocab_rows, h]` BF16).
    unembed: Bf16W,
    /// `[vocab_rows, r]` BF16 `markov_w1`.
    w1: Handle,
    /// `[3 * r, 2 * r]` BF16 `rnn_proj[:, 0..2*r]`.
    rnn_step: Handle,
    /// `[3 * r, h]` BF16 `rnn_proj[:, 2*r..2*r+h]` (hidden projection).
    rnn_ctx_h: Bf16W,
    /// `[3 * r, h]` BF16 `rnn_proj[:, 2*r+h..2*r+2*h]` (`f_rnn` projection).
    rnn_ctx_f: Bf16W,
    /// `[3 * r]` F32 `rnn_proj.bias`.
    rnn_bias: Handle,
    /// `[vocab_rows, r]` BF16 folded `unembed @ hidden_out.weight`.
    fold: Handle,
    /// `[vocab_rows]` BF16 folded `unembed @ hidden_out.bias`.
    fold_bias: Handle,
    dev: Dev,
}

/// One sequence's drafting context.
pub struct DraftState {
    kv: Vec<Kv>,
    /// Projected `[1, 3 * r]` F32 `f_rnn @ rnn_ctx_f^T` for the newest committed token.
    f_rnn_proj: Option<Tensor<Bk, 2>>,
    position: usize,
}

/// Drafted tokens paired with each step's exact `T = 1` Markov softmax
/// probability `softmax(capped_logits)[token]`, computed inside the fused
/// vocab argmax pass at zero extra DRAM traffic.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftBlock {
    pub tokens: Vec<u32>,
    pub probs: Vec<f32>,
}

/// Confidence-gating policy for [`Drafter::draft_adaptive`].
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveDraftPolicy {
    /// Minimum drafts emitted regardless of confidence (`0..=max_drafts`).
    pub min_drafts: usize,
    /// Maximum drafts emitted (`1..=drafter.depth()`).
    pub max_drafts: usize,
    /// Stop once a step's own draft probability falls below this floor.
    pub min_step_prob: f32,
    /// Stop once the cumulative probability `prod_{j=0..=step} p_j` falls
    /// below this floor.
    pub min_cum_prob: f32,
    /// When true, exclude the triggering low-confidence token (subject to
    /// `min_drafts`) so target verification does not pay MoE cost for it.
    pub drop_trigger: bool,
}

impl AdaptiveDraftPolicy {
    /// Default Mini speculative policy: stops early when cumulative draft
    /// confidence drops below `0.15`, excluding the triggering low-confidence
    /// token (may emit 0 drafts so the caller runs plain `m = 1` decode).
    pub fn mini_default(depth: usize) -> Self {
        Self {
            min_drafts: 0,
            max_drafts: depth,
            min_step_prob: 0.0,
            min_cum_prob: 0.15,
            drop_trigger: true,
        }
    }

    /// Fixed-depth policy with no early-exit syncs.
    pub fn fixed(n: usize) -> Self {
        Self {
            min_drafts: n,
            max_drafts: n,
            min_step_prob: 0.0,
            min_cum_prob: 0.0,
            drop_trigger: false,
        }
    }
}

impl DraftState {
    /// Absolute sequence length ingested into the drafter's context.
    pub fn position(&self) -> usize {
        self.position
    }
}

fn concat_bf16_weights(
    client: &ComputeClient<CudaRuntime>,
    parts: &[(&[u8], usize)],
    k: usize,
    label: &str,
) -> Result<Bf16W> {
    let n: usize = parts.iter().map(|(_, rows)| *rows).sum();
    ensure!(Bf16W::tileable(n, k), "{label}: {n}x{k} does not tile");
    let mut buf = Vec::with_capacity(n * k * 2);
    for (bytes, rows) in parts {
        ensure!(
            bytes.len() == rows * k * 2,
            "{label}: expected {} bytes, got {}",
            rows * k * 2,
            bytes.len()
        );
        buf.extend_from_slice(bytes);
    }
    Ok(Bf16W {
        h: client.create_from_slice(&buf),
        n,
        k,
        align: 16,
    })
}

fn f32_handle_from_slice(client: &ComputeClient<CudaRuntime>, vals: &[f32]) -> Handle {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn inv_freq_handle(client: &ComputeClient<CudaRuntime>, head_dim: usize) -> Handle {
    let half = head_dim / 2;
    let mut bytes = Vec::with_capacity(half * 8);
    for i in 0..half {
        let v = 1.0 / ROPE_THETA.powf(2.0 * i as f64 / head_dim as f64);
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

impl Drafter {
    pub fn bind(model: &MiniModel) -> Result<Drafter> {
        let root = model.root();
        let cfg = Inkling2LoopConfig::from_json(&root.config()?.to_string())
            .map_err(|e| anyhow!("config: {e}"))?;
        let t = &cfg.text_config;
        let m = cfg
            .mtp_config
            .clone()
            .ok_or_else(|| anyhow!("the release declares no drafter"))?;
        ensure!(
            m.markov_head_type == "rnn_hidden",
            "markov head {:?}",
            m.markov_head_type
        );
        ensure!(
            m.hidden_size == t.hidden_size,
            "drafter hidden {}",
            m.hidden_size
        );
        ensure!(
            m.target_layer_ids.len() == 4,
            "taps {:?}",
            m.target_layer_ids
        );
        let (h, r) = (m.hidden_size, m.markov_rank);
        ensure!(
            r > 0 && r % 16 == 0 && r <= 1024,
            "markov_rank {r} must be a multiple of 16 <= 1024"
        );
        ensure!(m.head_dim % 2 == 0, "head_dim {} must be even", m.head_dim);
        let (qd, kvd) = (
            m.num_attention_heads * m.head_dim,
            m.num_key_value_heads * m.head_dim,
        );
        let vocab_rows = t.vocab_size;

        let dev = model.device().clone();
        let anchor = Tensor::<Bk, 1>::zeros([1], &dev);
        let client = client_of(&anchor);

        let vec1_h = |name: &str, len: usize| -> Result<Handle> {
            let vals = bf16_to_f32(stored(root, name, &[len])?);
            Ok(f32_handle_from_slice(&client, &vals))
        };
        let bf16_w = |name: &str, n: usize, k: usize| -> Result<Bf16W> {
            let bytes = stored(root, name, &[n, k])?;
            ensure!(Bf16W::tileable(n, k), "{name}: {n}x{k} does not tile");
            Ok(Bf16W {
                h: client.create_from_slice(bytes),
                n,
                k,
                align: 16,
            })
        };

        let layers = (0..m.num_hidden_layers)
            .map(|i| -> Result<Layer> {
                let p = |s: &str| format!("layers.{i}.{s}.weight");
                let q_b = stored(root, &p("self_attn.q_proj"), &[qd, h])?;
                let k_b = stored(root, &p("self_attn.k_proj"), &[kvd, h])?;
                let v_b = stored(root, &p("self_attn.v_proj"), &[kvd, h])?;
                let k_ctx_b = stored(root, &p("self_attn.k_proj_ctx"), &[kvd, h])?;
                let v_ctx_b = stored(root, &p("self_attn.v_proj_ctx"), &[kvd, h])?;
                let gate_b = stored(root, &p("mlp.gate_proj"), &[m.intermediate_size, h])?;
                let up_b = stored(root, &p("mlp.up_proj"), &[m.intermediate_size, h])?;
                Ok(Layer {
                    local: m.local_layer_ids.contains(&i),
                    input_norm: vec1_h(&p("input_layernorm"), h)?,
                    post_norm: vec1_h(&p("post_attention_layernorm"), h)?,
                    dflare_norm: vec1_h(&p("dflare_norm"), h)?,
                    q_norm: vec1_h(&p("self_attn.q_norm"), m.head_dim)?,
                    k_norm: vec1_h(&p("self_attn.k_norm"), m.head_dim)?,
                    k_norm_ctx: vec1_h(&p("self_attn.k_norm_ctx"), m.head_dim)?,
                    qkv: concat_bf16_weights(
                        &client,
                        &[(q_b, qd), (k_b, kvd), (v_b, kvd)],
                        h,
                        &format!("layers.{i}.qkv"),
                    )?,
                    o: bf16_w(&p("self_attn.o_proj"), h, qd)?,
                    kv_ctx: concat_bf16_weights(
                        &client,
                        &[(k_ctx_b, kvd), (v_ctx_b, kvd)],
                        h,
                        &format!("layers.{i}.kv_ctx"),
                    )?,
                    gate_up: concat_bf16_weights(
                        &client,
                        &[(gate_b, m.intermediate_size), (up_b, m.intermediate_size)],
                        h,
                        &format!("layers.{i}.gate_up"),
                    )?,
                    down: bf16_w(&p("mlp.down_proj"), h, m.intermediate_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let taps = m.target_layer_ids.len();
        let fuse = bf16_to_f32(stored(
            root,
            "fuse_weight",
            &[m.num_hidden_layers + 1, taps],
        )?);
        let alpha: Vec<[f32; 4]> = fuse
            .chunks_exact(taps)
            .map(|row| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
                let s: f32 = e.iter().sum();
                [e[0] / s, e[1] / s, e[2] / s, e[3] / s]
            })
            .collect();

        // Share the target's already-bound BF16 unembedding and fold `unembed @ [out_w, out_b]`
        // directly on the GPU in one GEMM + transpose.
        let unembed = model.unembed();
        ensure!(
            unembed.n == vocab_rows && unembed.k == h,
            "shared unembedding {}x{} != {vocab_rows}x{h}",
            unembed.n,
            unembed.k
        );
        let out_w_bytes = stored(root, "markov_head.hidden_out.weight", &[h, r])?;
        let out_b_bytes = stored(root, "markov_head.hidden_out.bias", &[h])?;
        let out_w_f32 = bf16_to_f32(out_w_bytes);
        let out_b_f32 = bf16_to_f32(out_b_bytes);
        let mut side_t = vec![0.0f32; (r + 1) * h];
        for d in 0..h {
            for j in 0..r {
                side_t[j * h + d] = out_w_f32[d * r + j];
            }
            side_t[r * h + d] = out_b_f32[d];
        }
        let side_t_tensor = Tensor::<Bk, 2>::from_data(TensorData::new(side_t, [r + 1, h]), &dev);
        let folded_t = contiguous(linear_bf16(side_t_tensor, &unembed));
        let (fold, fold_bias) = transpose_fold_bf16(&client, &handle_of(folded_t), vocab_rows, r);

        // Split `rnn_proj.weight` (`[3*r, 2*r + 2*h]`) into raw BF16 row slices:
        // `rnn_step` (`[3*r, 2*r]`), `rnn_ctx_h` (`[3*r, h]`), `rnn_ctx_f` (`[3*r, h]`).
        let rnn_total_cols = 2 * r + 2 * h;
        let rnn_bytes = stored(
            root,
            "markov_head.rnn_proj.weight",
            &[3 * r, rnn_total_cols],
        )?;
        let mut step_b = Vec::with_capacity(3 * r * 2 * r * 2);
        let mut ctx_h_b = Vec::with_capacity(3 * r * h * 2);
        let mut ctx_f_b = Vec::with_capacity(3 * r * h * 2);
        let row_bytes = rnn_total_cols * 2;
        let step_split = 2 * r * 2;
        let ctx_h_split = step_split + h * 2;
        for row in rnn_bytes.chunks_exact(row_bytes) {
            step_b.extend_from_slice(&row[..step_split]);
            ctx_h_b.extend_from_slice(&row[step_split..ctx_h_split]);
            ctx_f_b.extend_from_slice(&row[ctx_h_split..]);
        }
        ensure!(
            Bf16W::tileable(3 * r, h),
            "rnn_ctx {}x{h} does not tile",
            3 * r
        );
        let rnn_step = client.create_from_slice(&step_b);
        let rnn_ctx_h = Bf16W {
            h: client.create_from_slice(&ctx_h_b),
            n: 3 * r,
            k: h,
            align: 16,
        };
        let rnn_ctx_f = Bf16W {
            h: client.create_from_slice(&ctx_f_b),
            n: 3 * r,
            k: h,
            align: 16,
        };

        let w1_bytes = stored(root, "markov_head.markov_w1.weight", &[vocab_rows, r])?;
        let w1 = client.create_from_slice(w1_bytes);
        let mask_bytes = stored(root, "mask_embed", &[h])?;
        let mask = client.create_from_slice(mask_bytes);
        let inv_freq = inv_freq_handle(&client, m.head_dim);
        let zero_rel =
            f32_handle_from_slice(&client, &vec![0.0f32; m.block_size * m.num_attention_heads]);

        Ok(Drafter {
            eps: t.rms_norm_eps as f32,
            window: t.sliding_window_size,
            cap: t.final_logit_softcapping as f32,
            vocab: t.unpadded_vocab_size,
            vocab_rows,
            norm: vec1_h("norm.weight", h)?,
            mask,
            inv_freq,
            zero_rel,
            alpha,
            head_norm: vec1_h("markov_head.dflare_norm.weight", h)?,
            unembed,
            w1,
            rnn_step,
            rnn_ctx_h,
            rnn_ctx_f,
            rnn_bias: vec1_h("markov_head.rnn_proj.bias", 3 * r)?,
            fold,
            fold_bias,
            layers,
            cfg: m,
            dev,
        })
    }

    /// Where the target's hidden states are read, as the release lists them.
    pub fn taps(&self) -> &[usize] {
        &self.cfg.target_layer_ids
    }

    /// Drafts one block holds.
    pub fn depth(&self) -> usize {
        self.cfg.block_size - 1
    }

    pub fn new_state(&self) -> DraftState {
        DraftState {
            kv: self.layers.iter().map(|_| Kv::new(KEY_TILE)).collect(),
            f_rnn_proj: None,
            position: 0,
        }
    }

    fn mix_bf16(
        &self,
        taps: &[Tensor<Bk, 2>],
        alpha_row: usize,
        norm: &Handle,
        row_start: usize,
        rows: usize,
    ) -> Tensor<Bk, 2> {
        assert_eq!(taps.len(), 4, "DSpark expects 4 target taps");
        let h = self.cfg.hidden_size;
        let client = client_of(&taps[0]);
        let f0 = handle_of(contiguous(taps[0].clone()));
        let f1 = handle_of(contiguous(taps[1].clone()));
        let f2 = handle_of(contiguous(taps[2].clone()));
        let (f3_h, f3_dt) = handle_of_any(contiguous(taps[3].clone()));
        let f3_is_bf16 = match f3_dt {
            DType::BF16 => true,
            DType::F32 => false,
            other => panic!("mix_bf16: unsupported tap dtype {other:?}"),
        };
        let tap_rows = taps[0].dims()[0];
        let tap_elems = tap_rows * h;
        let out = client.empty(rows * h * 2);
        let a = self.alpha[alpha_row];
        unsafe {
            let (f3_f32_arg, f3_bf16_arg) = if f3_is_bf16 {
                (
                    ArrayArg::from_raw_parts(norm.clone(), h),
                    ArrayArg::from_raw_parts(f3_h, tap_elems),
                )
            } else {
                (
                    ArrayArg::from_raw_parts(f3_h, tap_elems),
                    ArrayArg::from_raw_parts(self.mask.clone(), h),
                )
            };
            dspark_mix_rms_norm_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::new_1d(rows as u32),
                CubeDim::new_1d(BLOCK_256),
                ArrayArg::from_raw_parts(f0, tap_elems),
                ArrayArg::from_raw_parts(f1, tap_elems),
                ArrayArg::from_raw_parts(f2, tap_elems),
                f3_f32_arg,
                f3_bf16_arg,
                ArrayArg::from_raw_parts(norm.clone(), h),
                ArrayArg::from_raw_parts(out.clone(), rows * h),
                a[0],
                a[1],
                a[2],
                a[3],
                row_start as u32,
                self.eps,
                h as u32,
                f3_is_bf16,
            );
        }
        tensor_of_dt(client, self.dev.clone(), out, rows, h, DType::BF16)
    }

    /// Take the committed tokens' hidden states (each `[t, hidden]`, positions
    /// `state.position ..`, only their first `keep` rows) into the context.
    pub fn ingest(&self, state: &mut DraftState, taps: &[Tensor<Bk, 2>], keep: usize) {
        assert!(keep > 0, "ingest requires at least one committed row");
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kvd = kvh * hd;
        let client = client_of(&taps[0]);

        for (i, l) in self.layers.iter().enumerate() {
            let ctx = self.mix_bf16(taps, i, &l.dflare_norm, 0, keep);
            let packed = contiguous(linear_bf16(ctx, &l.kv_ctx));
            let packed_h = handle_of(packed);
            let mut done = 0usize;
            while done < keep {
                let (kh, vh, cap, row_off, take) =
                    state.kv[i].reserve_chunk(keep - done, kvd, &client, &self.dev);
                let total_warps = take * (2 * kvh);
                let cubes = total_warps.div_ceil(4) as u32;
                unsafe {
                    dspark_kv_ctx_into_kv_kernel::launch_unchecked::<CudaRuntime>(
                        &client,
                        CubeCount::new_1d(cubes),
                        CubeDim::new_1d(4 * WARP),
                        ArrayArg::from_raw_parts(packed_h.clone(), keep * 2 * kvd),
                        ArrayArg::from_raw_parts(l.k_norm_ctx.clone(), hd),
                        ArrayArg::from_raw_parts(self.inv_freq.clone(), hd / 2),
                        ArrayArg::from_raw_parts(kh, cap * kvd),
                        ArrayArg::from_raw_parts(vh, cap * kvd),
                        done as u32,
                        row_off as u32,
                        (state.position + done) as u32,
                        take as u32,
                        self.eps,
                        kvh as u32,
                        hd as u32,
                    );
                }
                done += take;
            }
        }
        state.position += keep;
        for (kv, l) in state.kv.iter_mut().zip(&self.layers) {
            if l.local {
                kv.evict_before(state.position.saturating_sub(self.window));
            }
        }
        let f_rnn = self.mix_bf16(taps, self.layers.len(), &self.head_norm, keep - 1, 1);
        state.f_rnn_proj = Some(contiguous(linear_bf16(f_rnn, &self.rnn_ctx_f)));
    }

    fn attention(&self, l: &Layer, kv: &Kv, x_bf16: Tensor<Bk, 2>, first: usize) -> Tensor<Bk, 2> {
        let c = &self.cfg;
        let [t, _] = x_bf16.dims();
        let (heads, kvh, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (qd, kvd) = (heads * hd, kvh * hd);
        let client = client_of(&x_bf16);

        let packed = contiguous(linear_bf16(x_bf16, &l.qkv));
        let packed_h = handle_of(packed);
        let q_h = client.empty(t * qd * 4);
        let k_h = client.empty(t * kvd * 2);
        let v_h = client.empty(t * kvd * 2);
        let total_warps = t * (heads + 2 * kvh);
        unsafe {
            dspark_qkv_prep_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::new_1d(total_warps.div_ceil(4) as u32),
                CubeDim::new_1d(4 * WARP),
                ArrayArg::from_raw_parts(packed_h, t * (qd + 2 * kvd)),
                ArrayArg::from_raw_parts(l.q_norm.clone(), hd),
                ArrayArg::from_raw_parts(l.k_norm.clone(), hd),
                ArrayArg::from_raw_parts(self.inv_freq.clone(), hd / 2),
                ArrayArg::from_raw_parts(q_h.clone(), t * qd),
                ArrayArg::from_raw_parts(k_h.clone(), t * kvd),
                ArrayArg::from_raw_parts(v_h.clone(), t * kvd),
                first as u32,
                t as u32,
                self.eps,
                heads as u32,
                kvh as u32,
                hd as u32,
            );
        }

        let oldest = if l.local {
            first.saturating_sub(self.window)
        } else {
            0
        };
        let mut held: Vec<(Handle, Handle, usize, usize, usize, usize)> = kv
            .whole_segments()
            .filter(|(base, _, _, filled)| base + filled > oldest)
            .map(|(base, k, v, filled)| {
                let [tile, _] = k.dims();
                let (skh, _) = handle_of_any(k.clone());
                let (svh, _) = handle_of_any(v.clone());
                (skh, svh, tile, base, oldest.saturating_sub(base), filled)
            })
            .collect();
        held.push((k_h, v_h, t, first, 0, t));
        let runs: Vec<KeyRun<'_>> = held
            .iter()
            .map(|(k, v, rows, base, lo, hi)| KeyRun {
                k,
                v,
                k_scales: None,
                v_scales: None,
                rows: *rows,
                base: *base,
                lo: *lo,
                hi: *hi,
                row0: 0,
            })
            .collect();

        // The block is not causal and has no relative bias: the kernel is told
        // its queries start at the block's last position, so every key is in
        // every query's past, the window is the runs' `lo`, and the bias is zero.
        let rows = flash::decode_rows(heads / kvh);
        let scale = (hd as f32).powf(-0.5);
        let out = flash::flash_attention_launch(
            &client,
            &q_h,
            &runs,
            &self.zero_rel,
            KvElem::Bf16,
            t,
            first + t - 1,
            heads,
            kvh,
            hd,
            1,
            None,
            scale,
            rows,
            None,
        );
        let attn_bf16 = super::rows::cast_to_bf16(tensor_of(client, self.dev.clone(), out, t, qd))
            .expect("flash attention returns f32");
        linear_bf16(attn_bf16, &l.o)
    }

    fn build_block_input(&self, anchor_embed: Tensor<Bk, 2>) -> (Tensor<Bk, 2>, Tensor<Bk, 2>) {
        let (h, b) = (self.cfg.hidden_size, self.cfg.block_size);
        let client = client_of(&anchor_embed);
        let anchor_h = handle_of(contiguous(anchor_embed));
        let res_h = client.empty(b * h * 2);
        let x_h = client.empty(b * h * 2);
        unsafe {
            dspark_build_block_input_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::new_1d(b as u32),
                CubeDim::new_1d(BLOCK_256),
                ArrayArg::from_raw_parts(anchor_h, h),
                ArrayArg::from_raw_parts(self.mask.clone(), h),
                ArrayArg::from_raw_parts(self.layers[0].input_norm.clone(), h),
                ArrayArg::from_raw_parts(res_h.clone(), b * h),
                ArrayArg::from_raw_parts(x_h.clone(), b * h),
                self.eps,
                h as u32,
            );
        }
        (
            tensor_of_dt(client.clone(), self.dev.clone(), res_h, b, h, DType::BF16),
            tensor_of_dt(client, self.dev.clone(), x_h, b, h, DType::BF16),
        )
    }

    fn add_rms_norm_bf16(
        &self,
        res_bf16: Tensor<Bk, 2>,
        delta_f32: Tensor<Bk, 2>,
        gain: &Handle,
    ) -> (Tensor<Bk, 2>, Tensor<Bk, 2>) {
        let [b, h] = res_bf16.dims();
        let client = client_of(&res_bf16);
        let (res_h, _) = handle_of_any(contiguous(res_bf16));
        let delta_h = handle_of(contiguous(delta_f32));
        let res_out = client.empty(b * h * 2);
        let norm_out = client.empty(b * h * 2);
        unsafe {
            dspark_add_rms_norm_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::new_1d(b as u32),
                CubeDim::new_1d(BLOCK_256),
                ArrayArg::from_raw_parts(res_h, b * h),
                ArrayArg::from_raw_parts(delta_h, b * h),
                ArrayArg::from_raw_parts(gain.clone(), h),
                ArrayArg::from_raw_parts(res_out.clone(), b * h),
                ArrayArg::from_raw_parts(norm_out.clone(), b * h),
                self.eps,
                h as u32,
            );
        }
        (
            tensor_of_dt(client.clone(), self.dev.clone(), res_out, b, h, DType::BF16),
            tensor_of_dt(client, self.dev.clone(), norm_out, b, h, DType::BF16),
        )
    }

    fn swiglu_bf16(&self, packed_gate_up: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        let [b, two_inter] = packed_gate_up.dims();
        let inter = two_inter / 2;
        let total = b * inter;
        let client = client_of(&packed_gate_up);
        let packed_h = handle_of(contiguous(packed_gate_up));
        let out_h = client.empty(total * 2);
        unsafe {
            dspark_swiglu_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::new_1d((total as u32).div_ceil(BLOCK_256)),
                CubeDim::new_1d(BLOCK_256),
                ArrayArg::from_raw_parts(packed_h, b * two_inter),
                ArrayArg::from_raw_parts(out_h.clone(), total),
                total as u32,
                inter as u32,
            );
        }
        tensor_of_dt(client, self.dev.clone(), out_h, b, inter, DType::BF16)
    }

    /// `n` (at most [`Self::depth`]) greedy drafts after `anchor`, the token at
    /// the context's end that the target has not seen yet.
    pub fn draft(
        &self,
        model: &MiniModel,
        state: &DraftState,
        anchor: u32,
        n: usize,
    ) -> Result<Vec<u32>> {
        Ok(self.draft_with_probs(model, state, anchor, n)?.tokens)
    }

    /// `n` (at most [`Self::depth`]) greedy drafts paired with each step's exact
    /// `T = 1` Markov softmax probability `p_draft` (zero extra DRAM reads and
    /// zero mid-loop host syncs).
    pub fn draft_with_probs(
        &self,
        model: &MiniModel,
        state: &DraftState,
        anchor: u32,
        n: usize,
    ) -> Result<DraftBlock> {
        self.draft_from_embed(
            model.embed(&[anchor]),
            state,
            anchor,
            AdaptiveDraftPolicy::fixed(n),
        )
    }

    /// Confidence-gated adaptive drafting after `anchor`.
    ///
    /// Runs the 3-layer block transformer and unembed once, then checks each
    /// Markov step's exact online-softmax probability via a 4-byte device read
    /// and stops early once `policy`'s step or cumulative floor is crossed.
    pub fn draft_adaptive(
        &self,
        model: &MiniModel,
        state: &DraftState,
        anchor: u32,
        policy: AdaptiveDraftPolicy,
    ) -> Result<DraftBlock> {
        self.draft_from_embed(model.embed(&[anchor]), state, anchor, policy)
    }

    /// Core drafting path taking the pre-looked-up `[1, hidden]` anchor embedding.
    fn draft_from_embed(
        &self,
        anchor_embed: Tensor<Bk, 2>,
        state: &DraftState,
        anchor: u32,
        policy: AdaptiveDraftPolicy,
    ) -> Result<DraftBlock> {
        let n = policy.max_drafts;
        ensure!(
            (1..=self.depth()).contains(&n),
            "{n} drafts of a block of {}",
            self.depth()
        );
        ensure!(
            policy.min_drafts <= n,
            "min_drafts {} exceeds max_drafts {n}",
            policy.min_drafts
        );
        let f_proj = state
            .f_rnn_proj
            .clone()
            .ok_or_else(|| anyhow!("no context to draft from"))?;
        let (h, r) = (self.cfg.hidden_size, self.cfg.markov_rank);

        let (mut residual, mut x) = self.build_block_input(anchor_embed);
        for (i, l) in self.layers.iter().enumerate() {
            let attn_out = self.attention(l, &state.kv[i], x, state.position);
            let (res1, y) = self.add_rms_norm_bf16(residual, attn_out, &l.post_norm);
            let gated = self.swiglu_bf16(linear_bf16(y, &l.gate_up));
            let mlp_out = linear_bf16(gated, &l.down);
            let next_norm = self
                .layers
                .get(i + 1)
                .map_or(&self.norm, |next| &next.input_norm);
            let (res2, x_next) = self.add_rms_norm_bf16(res1, mlp_out, next_norm);
            residual = res2;
            x = x_next;
        }

        let hidden = contiguous(x.slice([1..1 + n, 0..h]));
        let base_bf16 = super::rows::cast_to_bf16(linear_bf16(hidden.clone(), &self.unembed))
            .expect("unembed returns f32");
        let ctx_h = contiguous(linear_bf16(hidden, &self.rnn_ctx_h));

        let client = client_of(&ctx_h);
        let (base_h, _) = handle_of_any(contiguous(base_bf16));
        let ctx_h_handle = handle_of(ctx_h);
        let f_proj_handle = handle_of(f_proj);

        let mut s_cur = client.create_from_slice(&vec![0u8; r * 2]);
        let mut s_nxt = client.empty(r * 2);
        let latent_h = client.empty(r * 2);
        let prev_buf = client.create_from_slice(&anchor.to_le_bytes());
        let drafts_out = client.empty(n * 4);
        let probs_out = client.empty(n * 4);
        let step_prob = client.empty(4);
        let num_cubes = ARGMAX_CUBES.min((self.vocab as u32).div_ceil(16)).max(1);
        let partial_val = client.empty(num_cubes as usize * 4);
        let partial_idx = client.empty(num_cubes as usize * 4);
        let partial_sum = client.empty(num_cubes as usize * 4);

        let check_early =
            policy.min_drafts < n && (policy.min_step_prob > 0.0 || policy.min_cum_prob > 0.0);
        let mut cum_prob = 1.0f32;
        let mut kept = n;
        let mut host_probs = Vec::with_capacity(n);

        for step in 0..n {
            unsafe {
                dspark_markov_rnn_step_kernel::launch_unchecked::<CudaRuntime>(
                    &client,
                    CubeCount::new_1d((r / 16) as u32),
                    CubeDim::new_1d(BLOCK_256),
                    ArrayArg::from_raw_parts(s_cur.clone(), r),
                    ArrayArg::from_raw_parts(self.w1.clone(), self.vocab_rows * r),
                    ArrayArg::from_raw_parts(prev_buf.clone(), 1),
                    ArrayArg::from_raw_parts(self.rnn_step.clone(), 3 * r * (2 * r / 8)),
                    ArrayArg::from_raw_parts(ctx_h_handle.clone(), n * 3 * r),
                    ArrayArg::from_raw_parts(f_proj_handle.clone(), 3 * r),
                    ArrayArg::from_raw_parts(self.rnn_bias.clone(), 3 * r),
                    ArrayArg::from_raw_parts(s_nxt.clone(), r),
                    ArrayArg::from_raw_parts(latent_h.clone(), r),
                    step as u32,
                    r as u32,
                );
                dspark_markov_vocab_argmax_kernel::launch_unchecked::<CudaRuntime>(
                    &client,
                    CubeCount::new_1d(num_cubes),
                    CubeDim::new_1d(BLOCK_256),
                    ArrayArg::from_raw_parts(self.fold.clone(), self.vocab_rows * (r / 8)),
                    ArrayArg::from_raw_parts(self.fold_bias.clone(), self.vocab_rows),
                    ArrayArg::from_raw_parts(base_h.clone(), n * self.vocab_rows),
                    ArrayArg::from_raw_parts(latent_h.clone(), r),
                    ArrayArg::from_raw_parts(partial_val.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_idx.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_sum.clone(), num_cubes as usize),
                    step as u32,
                    self.vocab as u32,
                    self.vocab_rows as u32,
                    self.cap,
                    r as u32,
                );
                dspark_argmax_reduce_kernel::launch_unchecked::<CudaRuntime>(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(BLOCK_256),
                    ArrayArg::from_raw_parts(partial_val.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_idx.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_sum.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(prev_buf.clone(), 1),
                    ArrayArg::from_raw_parts(drafts_out.clone(), n),
                    ArrayArg::from_raw_parts(probs_out.clone(), n),
                    ArrayArg::from_raw_parts(step_prob.clone(), 1),
                    step as u32,
                    num_cubes,
                );
            }
            std::mem::swap(&mut s_cur, &mut s_nxt);

            if check_early {
                let pbytes = client
                    .read_one(step_prob.clone())
                    .map_err(|e| anyhow!("reading step draft prob from device: {e}"))?;
                let p = f32::from_le_bytes([pbytes[0], pbytes[1], pbytes[2], pbytes[3]]);
                cum_prob *= p;
                host_probs.push(p);
                let below = p < policy.min_step_prob || cum_prob < policy.min_cum_prob;
                if below && step + 1 >= policy.min_drafts {
                    kept = if policy.drop_trigger {
                        step.max(policy.min_drafts)
                    } else {
                        step + 1
                    };
                    host_probs.truncate(kept);
                    break;
                }
            }
        }

        if kept == 0 {
            return Ok(DraftBlock {
                tokens: Vec::new(),
                probs: Vec::new(),
            });
        }
        let bytes = client
            .read_one(drafts_out)
            .map_err(|e| anyhow!("reading drafted tokens from device: {e}"))?;
        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .take(kept)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let probs = if check_early {
            host_probs
        } else {
            let pbytes = client
                .read_one(probs_out)
                .map_err(|e| anyhow!("reading draft probs from device: {e}"))?;
            pbytes
                .chunks_exact(4)
                .take(kept)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        Ok(DraftBlock { tokens, probs })
    }
}

fn transpose_fold_bf16(
    client: &ComputeClient<CudaRuntime>,
    folded_t: &Handle,
    vocab_rows: usize,
    r: usize,
) -> (Handle, Handle) {
    let fold_out = client.empty(vocab_rows * r * 2);
    let fold_bias_out = client.empty(vocab_rows * 2);
    let total = vocab_rows * r;
    unsafe {
        dspark_transpose_fold_bf16_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::new_1d((total as u32).div_ceil(BLOCK_256)),
            CubeDim::new_1d(BLOCK_256),
            ArrayArg::from_raw_parts(folded_t.clone(), (r + 1) * vocab_rows),
            ArrayArg::from_raw_parts(fold_out.clone(), total),
            ArrayArg::from_raw_parts(fold_bias_out.clone(), vocab_rows),
            vocab_rows as u32,
            r as u32,
        );
    }
    (fold_out, fold_bias_out)
}

fn stored<'a>(root: &'a MiniRoot, name: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let (dt, got, bytes) = root.tensor(name).map_err(|e| anyhow!(e))?;
    ensure!(
        dt == Dtype::Bf16 && got == shape,
        "{name}: stored {dt:?} {got:?}, the drafter reads BF16 {shape:?}"
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Int;
    use burn::tensor::activation::{sigmoid, silu};

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 30) as f32) - 1.0;
                u * scale
            })
            .collect()
    }

    fn ref_bf16(x: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        super::super::rows::round_to_bf16(x).expect("f32")
    }

    fn ref_rms(x: Tensor<Bk, 2>, g: &Tensor<Bk, 1>, eps: f64) -> Tensor<Bk, 2> {
        super::super::sliding::rms_norm(x, g.clone(), eps)
    }

    fn ref_head_norm(x: Tensor<Bk, 2>, g: &Tensor<Bk, 1>, hd: usize, eps: f64) -> Tensor<Bk, 2> {
        let [t, w] = x.dims();
        ref_bf16(ref_rms(x.reshape([t * w / hd, hd]), g, eps)).reshape([t, w])
    }

    fn ref_rope(x: Tensor<Bk, 2>, first: usize, hd: usize, dev: &Dev) -> Tensor<Bk, 2> {
        let [t, w] = x.dims();
        let (heads, half) = (w / hd, hd / 2);
        let (mut cos, mut sin) = (Vec::with_capacity(t * half), Vec::with_capacity(t * half));
        for p in first..first + t {
            for i in 0..half {
                let a = p as f64 / ROPE_THETA.powf(2.0 * i as f64 / hd as f64);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let cos = Tensor::<Bk, 3>::from_data(TensorData::new(cos, [t, 1, half]), dev);
        let sin = Tensor::<Bk, 3>::from_data(TensorData::new(sin, [t, 1, half]), dev);
        let x = x.reshape([t, heads, hd]);
        let a = x.clone().slice([0..t, 0..heads, 0..half]);
        let b = x.slice([0..t, 0..heads, half..hd]);
        let lo = a.clone() * cos.clone() - b.clone() * sin.clone();
        let hi = b * cos + a * sin;
        ref_bf16(Tensor::cat(vec![lo, hi], 2).reshape([t, w]))
    }

    fn ref_mix(
        f: &[Tensor<Bk, 2>],
        alpha: &[f32; 4],
        g: &Tensor<Bk, 1>,
        eps: f64,
    ) -> Tensor<Bk, 2> {
        let mut acc: Option<Tensor<Bk, 2>> = None;
        for (x, &a) in f.iter().zip(alpha) {
            let y = x.clone().mul_scalar(a);
            acc = Some(match acc {
                None => y,
                Some(s) => s + y,
            });
        }
        ref_bf16(ref_rms(acc.unwrap(), g, eps))
    }

    /// End-to-end synthetic GPU test comparing fused `Drafter::ingest` + `Drafter::draft`
    /// (including multi-chunk ingest across `KEY_TILE` and local window eviction) against
    /// the unfused reference math from `vLLM 1fd30e4f`.
    #[test]
    fn dspark_fused_matches_unfused_reference_synthetic() {
        let dev = Dev::default();
        let anchor_probe = Tensor::<Bk, 1>::zeros([1], &dev);
        let client = client_of(&anchor_probe);

        // Mini-faithful ratios scaled down for fast unit testing (head_dim=128 exercises
        // flash_decode_bf16_kernel directly!).
        let h = 256usize;
        let heads = 6usize;
        let kvh = 2usize;
        let hd = 128usize;
        let qd = heads * hd;
        let kvd = kvh * hd;
        let inter = 512usize;
        let r = 64usize;
        let vocab_rows = 512usize;
        let vocab = 500usize;
        let block_size = 8usize;
        let num_layers = 2usize;
        let window = 64usize;
        let eps = 1e-6f64;
        let cap = 30.0f32;

        let mk_bf16w = |vals: &[f32], n: usize, k: usize| Bf16W {
            h: client.create_from_slice(&bf16_bytes(vals)),
            n,
            k,
            align: 16,
        };
        let mk_t1 = |vals: &[f32]| {
            Tensor::<Bk, 1>::from_data(TensorData::new(vals.to_vec(), [vals.len()]), &dev)
        };
        let mk_t2 = |vals: &[f32], rows: usize, cols: usize| {
            Tensor::<Bk, 2>::from_data(TensorData::new(vals.to_vec(), [rows, cols]), &dev)
        };

        struct RefLayer {
            local: bool,
            input_norm: Tensor<Bk, 1>,
            post_norm: Tensor<Bk, 1>,
            dflare_norm: Tensor<Bk, 1>,
            q_norm: Tensor<Bk, 1>,
            k_norm: Tensor<Bk, 1>,
            k_norm_ctx: Tensor<Bk, 1>,
            q: Bf16W,
            k: Bf16W,
            v: Bf16W,
            o: Bf16W,
            k_ctx: Bf16W,
            v_ctx: Bf16W,
            gate: Bf16W,
            up: Bf16W,
            down: Bf16W,
        }

        let mut layers = Vec::new();
        let mut ref_layers = Vec::new();
        for i in 0..num_layers {
            let s = (i as u64 + 1) * 100;
            let in_n = det_vec(h, s + 1, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let post_n = det_vec(h, s + 2, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let df_n = det_vec(h, s + 3, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let q_n = det_vec(hd, s + 4, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let k_n = det_vec(hd, s + 5, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let kc_n = det_vec(hd, s + 6, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();

            let q_v = det_vec(qd * h, s + 10, 0.08);
            let k_v = det_vec(kvd * h, s + 11, 0.08);
            let v_v = det_vec(kvd * h, s + 12, 0.08);
            let o_v = det_vec(h * qd, s + 13, 0.08);
            let kc_v = det_vec(kvd * h, s + 14, 0.08);
            let vc_v = det_vec(kvd * h, s + 15, 0.08);
            let g_v = det_vec(inter * h, s + 16, 0.08);
            let u_v = det_vec(inter * h, s + 17, 0.08);
            let d_v = det_vec(h * inter, s + 18, 0.08);

            let q_b = bf16_bytes(&q_v);
            let k_b = bf16_bytes(&k_v);
            let v_b = bf16_bytes(&v_v);
            let kc_b = bf16_bytes(&kc_v);
            let vc_b = bf16_bytes(&vc_v);
            let g_b = bf16_bytes(&g_v);
            let u_b = bf16_bytes(&u_v);

            layers.push(Layer {
                local: i == 0,
                input_norm: f32_handle_from_slice(&client, &in_n),
                post_norm: f32_handle_from_slice(&client, &post_n),
                dflare_norm: f32_handle_from_slice(&client, &df_n),
                q_norm: f32_handle_from_slice(&client, &q_n),
                k_norm: f32_handle_from_slice(&client, &k_n),
                k_norm_ctx: f32_handle_from_slice(&client, &kc_n),
                qkv: concat_bf16_weights(
                    &client,
                    &[(&q_b, qd), (&k_b, kvd), (&v_b, kvd)],
                    h,
                    "qkv",
                )
                .unwrap(),
                o: mk_bf16w(&o_v, h, qd),
                kv_ctx: concat_bf16_weights(&client, &[(&kc_b, kvd), (&vc_b, kvd)], h, "kv_ctx")
                    .unwrap(),
                gate_up: concat_bf16_weights(&client, &[(&g_b, inter), (&u_b, inter)], h, "gu")
                    .unwrap(),
                down: mk_bf16w(&d_v, h, inter),
            });
            ref_layers.push(RefLayer {
                local: i == 0,
                input_norm: mk_t1(&in_n),
                post_norm: mk_t1(&post_n),
                dflare_norm: mk_t1(&df_n),
                q_norm: mk_t1(&q_n),
                k_norm: mk_t1(&k_n),
                k_norm_ctx: mk_t1(&kc_n),
                q: mk_bf16w(&q_v, qd, h),
                k: mk_bf16w(&k_v, kvd, h),
                v: mk_bf16w(&v_v, kvd, h),
                o: mk_bf16w(&o_v, h, qd),
                k_ctx: mk_bf16w(&kc_v, kvd, h),
                v_ctx: mk_bf16w(&vc_v, kvd, h),
                gate: mk_bf16w(&g_v, inter, h),
                up: mk_bf16w(&u_v, inter, h),
                down: mk_bf16w(&d_v, h, inter),
            });
        }

        let alpha = vec![
            [0.4, 0.3, 0.2, 0.1],
            [0.15, 0.35, 0.25, 0.25],
            [0.1, 0.2, 0.3, 0.4],
        ];
        let norm_v: Vec<f32> = det_vec(h, 500, 0.2).into_iter().map(|v| 1.0 + v).collect();
        let head_norm_v: Vec<f32> = det_vec(h, 501, 0.2).into_iter().map(|v| 1.0 + v).collect();
        let mask_v = det_vec(h, 502, 0.5);
        let unembed_v = det_vec(vocab_rows * h, 503, 0.3);
        let unembed_w = mk_bf16w(&unembed_v, vocab_rows, h);
        let out_w_v = det_vec(h * r, 504, 0.2);
        let out_b_v = det_vec(h, 505, 0.2);
        // Round weights to BF16 before reference folding so both arms see identical BF16 weights.
        let out_w_bf16: Vec<f32> = out_w_v
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect();
        let out_b_bf16: Vec<f32> = out_b_v
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect();

        let mut side_t = vec![0.0f32; (r + 1) * h];
        for d in 0..h {
            for j in 0..r {
                side_t[j * h + d] = out_w_bf16[d * r + j];
            }
            side_t[r * h + d] = out_b_bf16[d];
        }
        let folded_t = contiguous(linear_bf16(mk_t2(&side_t, r + 1, h), &unembed_w));
        let folded_t_vec: Vec<f32> = folded_t
            .clone()
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        let (fold_h, fold_bias_h) =
            transpose_fold_bf16(&client, &handle_of(folded_t), vocab_rows, r);
        let mut ref_fold_bytes = Vec::with_capacity(vocab_rows * r * 2);
        let mut ref_fold_bias = Vec::with_capacity(vocab_rows);
        for v in 0..vocab_rows {
            for j in 0..r {
                ref_fold_bytes.extend_from_slice(
                    &bf16::from_f32(folded_t_vec[j * vocab_rows + v]).to_le_bytes(),
                );
            }
            ref_fold_bias.push(bf16::from_f32(folded_t_vec[r * vocab_rows + v]).to_f32());
        }
        let ref_fold_w = Bf16W {
            h: client.create_from_slice(&ref_fold_bytes),
            n: vocab_rows,
            k: r,
            align: 16,
        };
        let ref_fold_bias_t = mk_t2(&ref_fold_bias, 1, vocab_rows);

        let w1_v: Vec<f32> = det_vec(vocab_rows * r, 506, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let rnn_cols = 2 * r + 2 * h;
        let rnn_v: Vec<f32> = det_vec(3 * r * rnn_cols, 507, 0.15)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let rnn_bias_v: Vec<f32> = det_vec(3 * r, 508, 0.1)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();

        let rnn_bytes = bf16_bytes(&rnn_v);
        let mut step_b = Vec::new();
        let mut ctx_h_b = Vec::new();
        let mut ctx_f_b = Vec::new();
        for row in rnn_bytes.chunks_exact(rnn_cols * 2) {
            step_b.extend_from_slice(&row[..2 * r * 2]);
            ctx_h_b.extend_from_slice(&row[2 * r * 2..(2 * r + h) * 2]);
            ctx_f_b.extend_from_slice(&row[(2 * r + h) * 2..]);
        }

        let drafter = Drafter {
            cfg: Inkling2MtpConfig {
                hidden_size: h,
                num_hidden_layers: num_layers,
                num_attention_heads: heads,
                num_key_value_heads: kvh,
                head_dim: hd,
                intermediate_size: inter,
                local_layer_ids: vec![0],
                block_size,
                markov_rank: r,
                markov_head_type: "rnn_hidden".into(),
                target_layer_ids: vec![0, 1, 2, 3],
            },
            eps: eps as f32,
            window,
            cap,
            vocab,
            vocab_rows,
            layers,
            norm: f32_handle_from_slice(&client, &norm_v),
            mask: client.create_from_slice(&bf16_bytes(&mask_v)),
            inv_freq: inv_freq_handle(&client, hd),
            zero_rel: f32_handle_from_slice(&client, &vec![0.0f32; block_size * heads]),
            alpha: alpha.clone(),
            head_norm: f32_handle_from_slice(&client, &head_norm_v),
            unembed: unembed_w.clone(),
            w1: client.create_from_slice(&bf16_bytes(&w1_v)),
            rnn_step: client.create_from_slice(&step_b),
            rnn_ctx_h: Bf16W {
                h: client.create_from_slice(&ctx_h_b),
                n: 3 * r,
                k: h,
                align: 16,
            },
            rnn_ctx_f: Bf16W {
                h: client.create_from_slice(&ctx_f_b),
                n: 3 * r,
                k: h,
                align: 16,
            },
            rnn_bias: f32_handle_from_slice(&client, &rnn_bias_v),
            fold: fold_h,
            fold_bias: fold_bias_h,
            dev: dev.clone(),
        };

        // Ingest two batches crossing both a small segment tile and window eviction.
        let mut fused_state = DraftState {
            kv: (0..num_layers).map(|_| Kv::new(32)).collect(),
            f_rnn_proj: None,
            position: 0,
        };
        let mut ref_kv: Vec<Kv> = (0..num_layers).map(|_| Kv::new(32)).collect();
        let mut ref_pos = 0usize;
        let mut ref_f_rnn = None;

        for (batch_idx, (total_t, keep)) in [(50usize, 45usize), (40usize, 35usize)]
            .into_iter()
            .enumerate()
        {
            let base_seed = 900 + batch_idx as u64 * 10;
            let t0 = mk_t2(&det_vec(total_t * h, base_seed, 0.8), total_t, h);
            let t1 = mk_t2(&det_vec(total_t * h, base_seed + 1, 0.8), total_t, h);
            let t2 = mk_t2(&det_vec(total_t * h, base_seed + 2, 0.8), total_t, h);
            let t3_f32 = mk_t2(&det_vec(total_t * h, base_seed + 3, 0.8), total_t, h);
            // Tap 3 arrives as BF16 in MiniSession (from head.normed).
            let t3_bf16 = super::super::rows::cast_to_bf16(t3_f32.clone()).unwrap();
            let fused_taps = vec![t0.clone(), t1.clone(), t2.clone(), t3_bf16];
            drafter.ingest(&mut fused_state, &fused_taps, keep);

            let ref_f: Vec<Tensor<Bk, 2>> = [t0, t1, t2, t3_f32]
                .into_iter()
                .map(|x| ref_bf16(x.slice([0..keep, 0..h])))
                .collect();
            for (i, rl) in ref_layers.iter().enumerate() {
                let ctx = ref_mix(&ref_f, &alpha[i], &rl.dflare_norm, eps);
                let k = ref_rope(
                    ref_head_norm(
                        ref_bf16(linear_bf16(ctx.clone(), &rl.k_ctx)),
                        &rl.k_norm_ctx,
                        hd,
                        eps,
                    ),
                    ref_pos,
                    hd,
                    &dev,
                );
                let v = ref_bf16(linear_bf16(ctx, &rl.v_ctx));
                ref_kv[i].append(k, v);
            }
            ref_pos += keep;
            for (kv, rl) in ref_kv.iter_mut().zip(&ref_layers) {
                if rl.local {
                    kv.evict_before(ref_pos.saturating_sub(window));
                }
            }
            let last: Vec<Tensor<Bk, 2>> = ref_f
                .iter()
                .map(|x| x.clone().slice([keep - 1..keep, 0..h]))
                .collect();
            ref_f_rnn = Some(ref_mix(
                &last,
                &alpha[num_layers],
                &mk_t1(&head_norm_v),
                eps,
            ));
        }

        assert_eq!(fused_state.position(), ref_pos);
        let anchor_id = 42u32;
        let anchor_embed = mk_t2(&det_vec(h, 777, 0.8), 1, h);
        let fused_block = drafter
            .draft_from_embed(
                anchor_embed.clone(),
                &fused_state,
                anchor_id,
                AdaptiveDraftPolicy::fixed(7),
            )
            .unwrap();
        let fused_ids = fused_block.tokens.clone();
        let fused_probs = fused_block.probs.clone();

        // Unfused reference draft (exact copy of vLLM 1fd30e4f math).
        let ref_mask = mk_t2(
            &mask_v
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect::<Vec<_>>(),
            1,
            h,
        );
        let mut residual = Tensor::cat(
            vec![
                ref_bf16(anchor_embed.clone()),
                ref_mask.repeat_dim(0, block_size - 1),
            ],
            0,
        );
        let mut x = ref_bf16(ref_rms(residual.clone(), &ref_layers[0].input_norm, eps));
        let zero_rel_t = Tensor::<Bk, 2>::zeros([block_size * heads, 1], &dev);
        let zero_rel_h = handle_of(zero_rel_t);
        for (i, rl) in ref_layers.iter().enumerate() {
            let q = ref_rope(
                ref_head_norm(ref_bf16(linear_bf16(x.clone(), &rl.q)), &rl.q_norm, hd, eps),
                ref_pos,
                hd,
                &dev,
            );
            let k = ref_rope(
                ref_head_norm(ref_bf16(linear_bf16(x.clone(), &rl.k)), &rl.k_norm, hd, eps),
                ref_pos,
                hd,
                &dev,
            )
            .cast(DType::BF16);
            let v = ref_bf16(linear_bf16(x, &rl.v)).cast(DType::BF16);
            let oldest = if rl.local {
                ref_pos.saturating_sub(window)
            } else {
                0
            };
            let mut held: Vec<_> = ref_kv[i]
                .whole_segments()
                .filter(|(base, _, _, filled)| base + filled > oldest)
                .map(|(base, sk, sv, filled)| {
                    let [tile, _] = sk.dims();
                    let (kh, _) = handle_of_any(sk.clone());
                    let (vh, _) = handle_of_any(sv.clone());
                    (kh, vh, tile, base, oldest.saturating_sub(base), filled)
                })
                .collect();
            let (kh, _) = handle_of_any(k);
            let (vh, _) = handle_of_any(v);
            held.push((kh, vh, block_size, ref_pos, 0, block_size));
            let runs: Vec<KeyRun<'_>> = held
                .iter()
                .map(|(k, v, rows, base, lo, hi)| KeyRun {
                    k,
                    v,
                    k_scales: None,
                    v_scales: None,
                    rows: *rows,
                    base: *base,
                    lo: *lo,
                    hi: *hi,
                    row0: 0,
                })
                .collect();
            let out = flash::flash_attention_launch(
                &client,
                &handle_of(q),
                &runs,
                &zero_rel_h,
                KvElem::Bf16,
                block_size,
                ref_pos + block_size - 1,
                heads,
                kvh,
                hd,
                1,
                None,
                (hd as f32).powf(-0.5),
                flash::decode_rows(heads / kvh),
                None,
            );
            let attn = ref_bf16(linear_bf16(
                ref_bf16(tensor_of(client.clone(), dev.clone(), out, block_size, qd)),
                &rl.o,
            ));
            let sum = residual + attn;
            residual = ref_bf16(sum.clone());
            let y = ref_bf16(ref_rms(sum, &rl.post_norm, eps));
            let gated = ref_bf16(
                silu(ref_bf16(linear_bf16(y.clone(), &rl.gate))) * ref_bf16(linear_bf16(y, &rl.up)),
            );
            let sum = residual + ref_bf16(linear_bf16(gated, &rl.down));
            residual = ref_bf16(sum.clone());
            let next_norm = ref_layers
                .get(i + 1)
                .map_or_else(|| mk_t1(&norm_v), |n| n.input_norm.clone());
            x = ref_bf16(ref_rms(sum, &next_norm, eps));
        }

        let hidden = x.slice([1..1 + 7, 0..h]);
        let base = ref_bf16(linear_bf16(hidden.clone(), &unembed_w));
        let rnn_t = mk_t2(&rnn_v, 3 * r, rnn_cols);
        let rnn_step_t = rnn_t.clone().slice([0..3 * r, 0..2 * r]).transpose();
        let rnn_ctx_t = rnn_t.slice([0..3 * r, 2 * r..rnn_cols]).transpose();
        let rnn_bias_t = mk_t2(&rnn_bias_v, 1, 3 * r);
        let w1_t = mk_t2(&w1_v, vocab_rows, r);
        let context = Tensor::cat(vec![hidden, ref_f_rnn.unwrap().repeat_dim(0, 7)], 1)
            .matmul(rnn_ctx_t)
            + rnn_bias_t;

        let mut s = Tensor::<Bk, 2>::zeros([1, r], &dev);
        let mut prev =
            Tensor::<Bk, 1, Int>::from_data(TensorData::new(vec![anchor_id as i32], [1]), &dev);
        let mut ref_ids = Vec::with_capacity(7);
        let mut ref_probs = Vec::with_capacity(7);
        for step in 0..7 {
            let input = Tensor::cat(vec![s.clone(), w1_t.clone().select(0, prev)], 1);
            let raw = ref_bf16(
                context.clone().slice([step..step + 1, 0..3 * r])
                    + input.matmul(rnn_step_t.clone()),
            );
            let part = |j: usize| raw.clone().slice([0..1, j * r..(j + 1) * r]);
            let g = ref_bf16(sigmoid(part(0)));
            let c = ref_bf16(part(1).tanh());
            let latent = ref_bf16(part(2).tanh());
            let keep = ref_bf16(g.clone() * s);
            let upd = ref_bf16(ref_bf16(g.neg().add_scalar(1.0)) * c);
            s = ref_bf16(keep + upd);
            let bias = ref_bf16(linear_bf16(latent, &ref_fold_w) + ref_fold_bias_t.clone());
            let row = base.clone().slice([step..step + 1, 0..vocab_rows]);
            let logits = ref_bf16(row + bias).slice([0..1, 0..vocab]);
            let logits = ref_bf16((logits / cap).tanh() * cap);
            let row_vals: Vec<f32> = logits
                .clone()
                .into_data()
                .convert::<f32>()
                .to_vec()
                .unwrap();
            let mut max_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (vi, &v) in row_vals.iter().enumerate() {
                if v > max_v {
                    max_v = v;
                    best_i = vi;
                }
            }
            let sum_exp: f64 = row_vals.iter().map(|&v| f64::from(v - max_v).exp()).sum();
            let p_ref = (1.0f64 / sum_exp) as f32;
            prev = Tensor::<Bk, 1, Int>::from_data(TensorData::new(vec![best_i as i32], [1]), &dev);
            ref_ids.push(best_i as u32);
            ref_probs.push(p_ref);
        }

        eprintln!(
            "SYNTHETIC_DSPARK fused={fused_ids:?} ref={ref_ids:?} probs={fused_probs:?} ref_probs={ref_probs:?}"
        );
        assert!(
            ref_ids.iter().any(|&id| id != 0),
            "synthetic test must not degenerate to all-zero argmax: {ref_ids:?}"
        );
        assert!(
            ref_ids.windows(2).any(|w| w[0] != w[1]),
            "synthetic test must produce varied tokens across steps: {ref_ids:?}"
        );
        assert_eq!(
            fused_ids, ref_ids,
            "fused DSpark drafts must match unfused reference"
        );
        assert_eq!(fused_probs.len(), ref_probs.len());
        for (step, (&fp, &rp)) in fused_probs.iter().zip(&ref_probs).enumerate() {
            assert!(
                fp.is_finite() && fp > 0.0 && fp <= 1.0,
                "step {step}: invalid draft prob {fp}"
            );
            let abs = (fp - rp).abs();
            assert!(
                abs < 0.025,
                "step {step}: fused prob {fp} diverged from unfused ref {rp} (abs={abs})"
            );
        }

        // Verify confidence-gated adaptive early-exit honors cumulative floor,
        // drop_trigger, and min_drafts without perturbing kept prefix tokens/probs.
        let mut cum = Vec::with_capacity(7);
        let mut acc = 1.0f32;
        for &p in &fused_probs {
            acc *= p;
            cum.push(acc);
        }
        let mid_thresh = 0.5 * (cum[1] + cum[2]);
        assert!(
            cum[2] < mid_thresh && mid_thresh < cum[1],
            "expected strictly decreasing cumulative probs at steps 1..2: {cum:?}"
        );

        let drop_block = drafter
            .draft_from_embed(
                anchor_embed.clone(),
                &fused_state,
                anchor_id,
                AdaptiveDraftPolicy {
                    min_drafts: 0,
                    max_drafts: 7,
                    min_step_prob: 0.0,
                    min_cum_prob: mid_thresh,
                    drop_trigger: true,
                },
            )
            .unwrap();
        assert_eq!(drop_block.tokens, fused_ids[..2]);
        assert_eq!(drop_block.probs, fused_probs[..2]);

        let keep_block = drafter
            .draft_from_embed(
                anchor_embed.clone(),
                &fused_state,
                anchor_id,
                AdaptiveDraftPolicy {
                    min_drafts: 0,
                    max_drafts: 7,
                    min_step_prob: 0.0,
                    min_cum_prob: mid_thresh,
                    drop_trigger: false,
                },
            )
            .unwrap();
        assert_eq!(keep_block.tokens, fused_ids[..3]);
        assert_eq!(keep_block.probs, fused_probs[..3]);

        let zero_block = drafter
            .draft_from_embed(
                anchor_embed.clone(),
                &fused_state,
                anchor_id,
                AdaptiveDraftPolicy {
                    min_drafts: 0,
                    max_drafts: 7,
                    min_step_prob: 1.0,
                    min_cum_prob: 0.0,
                    drop_trigger: true,
                },
            )
            .unwrap();
        assert!(zero_block.tokens.is_empty() && zero_block.probs.is_empty());

        let floor_block = drafter
            .draft_from_embed(
                anchor_embed,
                &fused_state,
                anchor_id,
                AdaptiveDraftPolicy {
                    min_drafts: 2,
                    max_drafts: 7,
                    min_step_prob: 1.0,
                    min_cum_prob: 0.0,
                    drop_trigger: true,
                },
            )
            .unwrap();
        assert_eq!(floor_block.tokens, fused_ids[..2]);
        assert_eq!(floor_block.probs, fused_probs[..2]);
    }

    #[test]
    fn dspark_online_softmax_matches_exact_host_softmax() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe = Tensor::<Bk, 2>::zeros([1, 1], &dev);
        let client = client_of(&probe);

        let r = 64usize;
        let cap = 30.0f32;
        for &(vocab, vocab_rows) in &[(300usize, 320usize), (5003usize, 5008usize)] {
            let fold_v: Vec<f32> = det_vec(vocab_rows * r, 0xA100 + vocab as u64, 0.35)
                .into_iter()
                .map(|x| bf16::from_f32(x).to_f32())
                .collect();
            let fold_bias_v: Vec<f32> = det_vec(vocab_rows, 0xA200 + vocab as u64, 0.25)
                .into_iter()
                .map(|x| bf16::from_f32(x).to_f32())
                .collect();
            let base_v: Vec<f32> = det_vec(vocab_rows, 0xA300 + vocab as u64, 1.5)
                .into_iter()
                .map(|x| bf16::from_f32(x).to_f32())
                .collect();
            let latent_v: Vec<f32> = det_vec(r, 0xA400 + vocab as u64, 0.5)
                .into_iter()
                .map(|x| bf16::from_f32(x).to_f32())
                .collect();

            let fold_h = client.create_from_slice(&bf16_bytes(&fold_v));
            let fold_bias_h = client.create_from_slice(&bf16_bytes(&fold_bias_v));
            let base_h = client.create_from_slice(&bf16_bytes(&base_v));
            let latent_h = client.create_from_slice(&bf16_bytes(&latent_v));
            let num_cubes = ARGMAX_CUBES.min((vocab as u32).div_ceil(16)).max(1);
            let partial_val = client.empty(num_cubes as usize * 4);
            let partial_idx = client.empty(num_cubes as usize * 4);
            let partial_sum = client.empty(num_cubes as usize * 4);
            let prev_buf = client.empty(4);
            let drafts_out = client.empty(4);
            let probs_out = client.empty(4);
            let step_prob = client.empty(4);

            unsafe {
                dspark_markov_vocab_argmax_kernel::launch_unchecked::<CudaRuntime>(
                    &client,
                    CubeCount::new_1d(num_cubes),
                    CubeDim::new_1d(BLOCK_256),
                    ArrayArg::from_raw_parts(fold_h, vocab_rows * (r / 8)),
                    ArrayArg::from_raw_parts(fold_bias_h, vocab_rows),
                    ArrayArg::from_raw_parts(base_h, vocab_rows),
                    ArrayArg::from_raw_parts(latent_h, r),
                    ArrayArg::from_raw_parts(partial_val.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_idx.clone(), num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_sum.clone(), num_cubes as usize),
                    0u32,
                    vocab as u32,
                    vocab_rows as u32,
                    cap,
                    r as u32,
                );
                dspark_argmax_reduce_kernel::launch_unchecked::<CudaRuntime>(
                    &client,
                    CubeCount::new_1d(1),
                    CubeDim::new_1d(BLOCK_256),
                    ArrayArg::from_raw_parts(partial_val, num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_idx, num_cubes as usize),
                    ArrayArg::from_raw_parts(partial_sum, num_cubes as usize),
                    ArrayArg::from_raw_parts(prev_buf, 1),
                    ArrayArg::from_raw_parts(drafts_out.clone(), 1),
                    ArrayArg::from_raw_parts(probs_out.clone(), 1),
                    ArrayArg::from_raw_parts(step_prob.clone(), 1),
                    0u32,
                    num_cubes,
                );
            }

            let tb = client.read_one(drafts_out).unwrap();
            let pb = client.read_one(probs_out).unwrap();
            let sb = client.read_one(step_prob).unwrap();
            let gpu_tok = u32::from_le_bytes([tb[0], tb[1], tb[2], tb[3]]);
            let gpu_prob = f32::from_le_bytes([pb[0], pb[1], pb[2], pb[3]]);
            let gpu_step_prob = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
            assert_eq!(gpu_prob.to_bits(), gpu_step_prob.to_bits());

            // Exact host f64 softmax over the exact kernel formula.
            let inv_cap = 1.0f32 / cap;
            let mut capped_logits = Vec::with_capacity(vocab);
            let mut host_max = f32::NEG_INFINITY;
            let mut host_tok = 0u32;
            for v in 0..vocab {
                let mut dot = 0.0f32;
                for j in 0..r {
                    dot += fold_v[v * r + j] * latent_v[j];
                }
                let bias = bf16::from_f32(dot + fold_bias_v[v]).to_f32();
                let logit = bf16::from_f32(base_v[v] + bias).to_f32();
                let capped = bf16::from_f32((logit * inv_cap).tanh() * cap).to_f32();
                if capped > host_max {
                    host_max = capped;
                    host_tok = v as u32;
                }
                capped_logits.push(capped);
            }
            let sum_exp: f64 = capped_logits
                .iter()
                .map(|&x| f64::from(x - host_max).exp())
                .sum();
            let host_prob = (1.0f64 / sum_exp) as f32;
            let rel = (gpu_prob - host_prob).abs() / host_prob.max(1e-6);
            assert_eq!(gpu_tok, host_tok, "vocab={vocab}: winner mismatch");
            assert!(
                rel < 1e-5,
                "vocab={vocab}: online softmax prob {gpu_prob} != exact host {host_prob} (rel={rel})"
            );
        }
    }
}
