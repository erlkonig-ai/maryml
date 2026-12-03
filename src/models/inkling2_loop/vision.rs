//! Inkling 2 Mini's vision tower and projector on the device: the processor's
//! image tokens in, one projected feature per image token out, `text_hidden`
//! wide, ready to stand in for the image placeholders in the text stream.
//!
//! Read off `Inkling2VisionModel.forward` at transformers 046bdb8
//! (`models/inkling2/modeling_inkling2.py`), with the release's
//! `vision_config` (b85c3cfa). Per image:
//!
//! ```text
//! e      = patch_embedding(native rows)                 [P, H], no bias
//!        + bilinear(position_embedding, native grid)    the 32x32 table resampled
//! seq    = [class_embedding + cls_position_embedding; e] the class token in front
//! seq    = layernorm_pre(seq)
//! for each of the 23 layers (pre-norm, layer scale):
//!   seq += lambda_1 * out_proj(attn(rope(q), rope(k), v))  over this image only
//!   seq += lambda_2 * fc2(gelu(fc1(layernorm_after(seq))))
//! feats  = proj_out(gelu(proj_in(seq[1..] as [P / 4, 4H])))  the class row is dropped
//! ```
//!
//! Attention is non-causal and block-diagonal over images (upstream's
//! `cu_seqlens`), so each image runs as its own sequence and the results are
//! concatenated. The rotary embedding is axial over `(h, w)`: the class token
//! at `(0, 0)`, each native patch at its 1-indexed `(row + 1, col + 1)`; the
//! first half of the head's channel pairs rotate by the width position and the
//! second half by the height, interleaved pairs `(x1, x2) -> (-x2, x1)`, theta
//! 10000 (upstream's default; `vision_config` names none).
//!
//! Execution path. Every BF16 linear projection stays in BF16 on the device
//! (`linear_bf16_narrow`), with per-layer Q/K/V packed into one `[3H, H]`
//! weight matrix at bind time. LayerNorm, axial RoPE, non-causal tensor-core
//! flash attention (`vision_attend_mma_kernel`, BF16 Q/K/V/P/O with f32
//! scores, softmax and accumulators), GELU, residual LayerScale updates,
//! position-embedding bilinear interpolation, and rotary table generation all
//! run as fused CubeCL kernels on the device. Norms, rotary angles, residuals,
//! biases, and layer scales stay in f32; GEMM inputs and attention operands
//! match the trained BF16 precision without intermediate `to_bf16` launches.
//!
//! Failure. [`VisionTower::bind`] refuses a configuration or a stored tensor
//! it does not read, and [`VisionTower::forward`] refuses an image whose
//! geometry is not the tower's, whose values do not fill its grid, or whose
//! native patch count exceeds [`MAX_NATIVE_PATCHES`]; nothing at either call
//! boundary panics on malformed input.

use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::{Tensor, TensorData};
use cubecl::cuda::CudaRuntime;
use cubecl::{ir::MatrixIdent, prelude::*, server::Handle};
use half::bf16;

use crate::models::inkling::bf16gemm::{Bf16W, linear_bf16 as linear_bf16_raw, linear_bf16_narrow};
use crate::models::inkling::flash::{NEG_INF, PLANE};
use crate::models::inkling::seam::{Bk, client_of, contiguous, handle_of, tensor_of};
use crate::models::inkling2_loop::config::Inkling2VisionConfig;
use crate::models::inkling2_loop::layout::{Dtype, Slot, VisionLayerPart, VisionPart, VisionProj};
use crate::models::inkling2_loop::sliding::{Dev, Weights, bf16_to_f32, want};
use crate::models::inkling2_loop::vision_input::{Geometry, ImageTokens, posemb_taps};

/// Upstream's rotary base: `Inkling2VisionConfig` declares an axial rope with
/// no theta, so `RotaryEmbeddingConfigMixin.default_theta` applies.
pub const ROPE_THETA: f32 = 10_000.0;

/// The most native patches one image may bring (a 2560 x 2560 pixel image).
/// Above it the image is refused rather than allocated.
pub const MAX_NATIVE_PATCHES: usize = 16_384;

/// Attention scores one query tile may hold on the small-head fallback path,
/// `heads * tile * sequence` f32s (256 MiB).
pub const SCORE_BUDGET: usize = 1 << 26;

/// Keys per staged tile in [`vision_attend_mma_kernel`].
const VISION_ATTN_NK: usize = 64;
/// Sixteen-query fragments per cube in [`vision_attend_mma_kernel`] (4 warps = 64 queries).
const VISION_ATTN_QB: usize = 4;
/// Words (BF16 pairs) per staged V^T row in [`vision_attend_mma_kernel`].
const VISION_ATTN_V_WORDS: usize = VISION_ATTN_NK / 2 + 4;

fn vision_attend_mma_applies(head_dim: usize) -> bool {
    let shared_bytes = (VISION_ATTN_NK * (head_dim / 2 + 4) + head_dim * VISION_ATTN_V_WORDS) * 4;
    head_dim >= 16 && head_dim % 16 == 0 && shared_bytes <= 48 * 1024
}

#[cube]
fn cube_sum_256(val: f32, smem: &mut SharedMemory<f32>) -> f32 {
    let s = plane_sum(val);
    let lane = UNIT_POS_PLANE;
    let warp = (UNIT_POS_X / 32u32) as usize;
    if lane == 0u32 {
        smem[warp] = s;
    }
    sync_cube();
    if UNIT_POS_X == 0u32 {
        let mut total = f32::new(0.0f32);
        #[unroll]
        for w in 0..8usize {
            total += smem[w];
        }
        smem[0usize] = total;
    }
    sync_cube();
    let res = smem[0usize];
    sync_cube();
    res
}

/// Row 0 gets `cls`; rows `1..=p` get `patch_out[row - 1] + bilinear(posemb)`.
/// Then applies `ln_pre` in-place to produce the post-`ln_pre` f32 sequence `[1 + p, h]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn vision_embed_add_cls_ln_pre_kernel(
    patch_out: &Array<f32>,
    posemb: &Array<f32>,
    tap_idx: &Array<u32>,
    tap_wt: &Array<f32>,
    cls: &Array<f32>,
    ln_w: &Array<f32>,
    ln_b: &Array<f32>,
    x: &mut Array<f32>,
    eps: f32,
    h: u32,
) {
    let row = CUBE_POS_X;
    let mut smem = SharedMemory::<f32>::new(8usize);
    let mut sum = f32::new(0.0f32);
    let mut c = UNIT_POS_X;
    while c < h {
        let cu = c as usize;
        let xv = if row == 0u32 {
            cls[cu]
        } else {
            let r = row - 1u32;
            let tb = (r * 4u32) as usize;
            let i0 = tap_idx[tb];
            let i1 = tap_idx[tb + 1usize];
            let i2 = tap_idx[tb + 2usize];
            let i3 = tap_idx[tb + 3usize];
            let p_acc = posemb[(i0 * h + c) as usize] * tap_wt[tb]
                + posemb[(i1 * h + c) as usize] * tap_wt[tb + 1usize]
                + posemb[(i2 * h + c) as usize] * tap_wt[tb + 2usize]
                + posemb[(i3 * h + c) as usize] * tap_wt[tb + 3usize];
            patch_out[(r * h + c) as usize] + p_acc
        };
        x[(row * h + c) as usize] = xv;
        sum += xv;
        c += 256u32;
    }
    let mean = cube_sum_256(sum, &mut smem) / f32::cast_from(h);
    let mut var_sum = f32::new(0.0f32);
    let mut c2 = UNIT_POS_X;
    while c2 < h {
        let d = x[(row * h + c2) as usize] - mean;
        var_sum += d * d;
        c2 += 256u32;
    }
    let inv_std = 1.0f32 / Sqrt::sqrt(cube_sum_256(var_sum, &mut smem) / f32::cast_from(h) + eps);
    let mut c3 = UNIT_POS_X;
    while c3 < h {
        let idx = (row * h + c3) as usize;
        let cu = c3 as usize;
        x[idx] = (x[idx] - mean) * inv_std * ln_w[cu] + ln_b[cu];
        c3 += 256u32;
    }
}

/// Fused LayerNorm `[n, h]` f32 -> `[n, h]` bf16.
#[cube(launch_unchecked)]
fn vision_layernorm_bf16_kernel(
    x: &Array<f32>,
    ln_w: &Array<f32>,
    ln_b: &Array<f32>,
    out: &mut Array<bf16>,
    eps: f32,
    h: u32,
) {
    let row = CUBE_POS_X;
    let mut smem = SharedMemory::<f32>::new(8usize);
    let mut sum = f32::new(0.0f32);
    let mut c = UNIT_POS_X;
    while c < h {
        sum += x[(row * h + c) as usize];
        c += 256u32;
    }
    let mean = cube_sum_256(sum, &mut smem) / f32::cast_from(h);
    let mut var_sum = f32::new(0.0f32);
    let mut c2 = UNIT_POS_X;
    while c2 < h {
        let d = x[(row * h + c2) as usize] - mean;
        var_sum += d * d;
        c2 += 256u32;
    }
    let inv_std = 1.0f32 / Sqrt::sqrt(cube_sum_256(var_sum, &mut smem) / f32::cast_from(h) + eps);
    let mut c3 = UNIT_POS_X;
    while c3 < h {
        let idx = (row * h + c3) as usize;
        let cu = c3 as usize;
        out[idx] = bf16::cast_from((x[idx] - mean) * inv_std * ln_w[cu] + ln_b[cu]);
        c3 += 256u32;
    }
}

/// Fused `x += ls * (y + y_bias)` (in-place f32) followed by `out = bf16(layernorm(x))`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn vision_residual_ls_layernorm_bf16_kernel(
    x: &mut Array<f32>,
    y: &Array<f32>,
    y_bias: &Array<f32>,
    ls: &Array<f32>,
    ln_w: &Array<f32>,
    ln_b: &Array<f32>,
    out: &mut Array<bf16>,
    eps: f32,
    h: u32,
) {
    let row = CUBE_POS_X;
    let mut smem = SharedMemory::<f32>::new(8usize);
    let mut sum = f32::new(0.0f32);
    let mut c = UNIT_POS_X;
    while c < h {
        let idx = (row * h + c) as usize;
        let cu = c as usize;
        let xv = x[idx] + ls[cu] * (y[idx] + y_bias[cu]);
        x[idx] = xv;
        sum += xv;
        c += 256u32;
    }
    let mean = cube_sum_256(sum, &mut smem) / f32::cast_from(h);
    let mut var_sum = f32::new(0.0f32);
    let mut c2 = UNIT_POS_X;
    while c2 < h {
        let d = x[(row * h + c2) as usize] - mean;
        var_sum += d * d;
        c2 += 256u32;
    }
    let inv_std = 1.0f32 / Sqrt::sqrt(cube_sum_256(var_sum, &mut smem) / f32::cast_from(h) + eps);
    let mut c3 = UNIT_POS_X;
    while c3 < h {
        let idx = (row * h + c3) as usize;
        let cu = c3 as usize;
        out[idx] = bf16::cast_from((x[idx] - mean) * inv_std * ln_w[cu] + ln_b[cu]);
        c3 += 256u32;
    }
}

/// Fused final `x += ls * (y + y_bias)` (in-place f32).
#[cube(launch_unchecked)]
fn vision_residual_ls_add_kernel(
    x: &mut Array<f32>,
    y: &Array<f32>,
    y_bias: &Array<f32>,
    ls: &Array<f32>,
    h: u32,
    total: u32,
) {
    let idx = ABSOLUTE_POS as u32;
    if idx < total {
        let cu = (idx % h) as usize;
        let iu = idx as usize;
        x[iu] = x[iu] + ls[cu] * (y[iu] + y_bias[cu]);
    }
}

/// Axial 2D rotary cos/sin table `[n, head_dim / 2]` on device.
#[cube(launch_unchecked)]
fn vision_rotary_table_kernel(
    positions: &Array<u32>,
    inv_freq: &Array<f32>,
    cos_out: &mut Array<f32>,
    sin_out: &mut Array<f32>,
    half_hd: u32,
    nf: u32,
    total: u32,
) {
    let tid = ABSOLUTE_POS as u32;
    if tid < total {
        let row = tid / half_hd;
        let j = tid % half_hd;
        let ph = positions[(row * 2u32) as usize];
        let pw = positions[(row * 2u32 + 1u32) as usize];
        let angle = if j < nf {
            f32::cast_from(pw) * inv_freq[j as usize]
        } else {
            f32::cast_from(ph) * inv_freq[(j - nf) as usize]
        };
        cos_out[tid as usize] = Cos::cos(angle);
        sin_out[tid as usize] = Sin::sin(angle);
    }
}

/// Fused Q/K/V split + bias + axial 2D RoPE on Q/K + BF16 cast.
/// `qkv` is `[n, 3 * h]` f32; outputs `q_out`, `k_out`, `v_out` are `[n, h]` bf16.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn vision_qkv_bias_rope_bf16_kernel(
    qkv: &Array<f32>,
    bias: &Array<f32>,
    cos: &Array<f32>,
    sin: &Array<f32>,
    q_out: &mut Array<bf16>,
    k_out: &mut Array<bf16>,
    v_out: &mut Array<bf16>,
    h: u32,
    half_h: u32,
    half_hd: u32,
    total_pairs: u32,
) {
    let tid = ABSOLUTE_POS as u32;
    if tid < total_pairs {
        let row = tid / half_h;
        let p = tid % half_h;
        let c0 = (p * 2u32) as usize;
        let c1 = c0 + 1usize;
        let pair_in_head = p % half_hd;
        let r_idx = (row * half_hd + pair_in_head) as usize;
        let cs = cos[r_idx];
        let sn = sin[r_idx];
        let hu = h as usize;
        let qkv_base = (row * 3u32 * h) as usize;
        let out_base = (row * h) as usize;

        let q0 = qkv[qkv_base + c0] + bias[c0];
        let q1 = qkv[qkv_base + c1] + bias[c1];
        q_out[out_base + c0] = bf16::cast_from(q0 * cs - q1 * sn);
        q_out[out_base + c1] = bf16::cast_from(q1 * cs + q0 * sn);

        let k0 = qkv[qkv_base + hu + c0] + bias[hu + c0];
        let k1 = qkv[qkv_base + hu + c1] + bias[hu + c1];
        k_out[out_base + c0] = bf16::cast_from(k0 * cs - k1 * sn);
        k_out[out_base + c1] = bf16::cast_from(k1 * cs + k0 * sn);

        let v0 = qkv[qkv_base + 2usize * hu + c0] + bias[2usize * hu + c0];
        let v1 = qkv[qkv_base + 2usize * hu + c1] + bias[2usize * hu + c1];
        v_out[out_base + c0] = bf16::cast_from(v0);
        v_out[out_base + c1] = bf16::cast_from(v1);
    }
}

/// Non-causal BF16 tensor-core flash attention for VisionTower (`[n, heads * head_dim]`
/// BF16 Q, K, V -> `[n, heads * head_dim]` normalized BF16 output).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn vision_attend_mma_kernel<N: Size>(
    q: &Array<Vector<bf16, N>>,
    k: &Array<Vector<bf16, N>>,
    v: &Array<Vector<bf16, N>>,
    out: &mut Array<Vector<bf16, N>>,
    scaling: f32,
    n: u32,
    #[comptime] heads: usize,
    #[comptime] head_dim: usize,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let units = comptime!(VISION_ATTN_QB * PLANE as usize);
    let qt = CUBE_POS_X;
    let head = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE;
    let sub = UNIT_POS_X / PLANE;

    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    let row_pairs = comptime!(heads * head_dim / 2);
    let head_pairs = comptime!(head_dim / 2);
    let k_words = comptime!(head_dim / 2 + 4);
    let k_steps = comptime!(head_dim / 16);
    let dim_tiles = comptime!(head_dim / 8);
    let key_tiles = comptime!(VISION_ATTN_NK / 8);
    let pv_steps = comptime!(VISION_ATTN_NK / 16);

    let bq = comptime!((VISION_ATTN_QB * 16) as u32);
    let qp = qt * bq + sub * 16u32;

    // Load Q fragments into registers once.
    let mut qf = Array::<Vector<bf16, N>>::new(comptime!(k_steps * vc_a));
    #[unroll]
    for kk in 0..k_steps {
        #[unroll]
        for i in 0..vc_a {
            let (row, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
            let mut val = Vector::<bf16, N>::cast_from(0.0f32);
            let qrow = qp + row;
            if qrow < n {
                let at = qrow as usize * row_pairs
                    + head * head_pairs
                    + (kk * 16usize + col as usize) / 2usize;
                val = q[at];
            }
            qf[kk * vc_a + i] = val;
        }
    }

    let mut m = Array::<f32>::new(vc_c);
    let mut l = Array::<f32>::new(vc_c);
    let mut of = Array::<Vector<f32, N>>::new(comptime!(dim_tiles * vc_c));
    #[unroll]
    for i in 0..vc_c {
        m[i] = f32::new(NEG_INF);
        l[i] = f32::new(0.0f32);
        #[unroll]
        for dt in 0..dim_tiles {
            of[dt * vc_c + i] = Vector::<f32, N>::cast_from(0.0f32);
        }
    }
    let mut sacc = Array::<Vector<f32, N>>::new(comptime!(key_tiles * vc_c));

    let mut sk =
        SharedMemory::<Vector<bf16, N>>::new(comptime!(VISION_ATTN_NK * (head_dim / 2 + 4)));
    let mut svt = SharedMemory::<Vector<bf16, N>>::new(comptime!(head_dim * VISION_ATTN_V_WORDS));
    let k_total = comptime!(VISION_ATTN_NK * head_dim / 2);
    let k_rounds =
        comptime!((VISION_ATTN_NK * head_dim / 2).div_ceil(VISION_ATTN_QB * PLANE as usize));
    let v_total = comptime!(VISION_ATTN_NK / 2 * head_dim / 2);
    let v_rounds =
        comptime!((VISION_ATTN_NK / 2 * head_dim / 2).div_ceil(VISION_ATTN_QB * PLANE as usize));

    let mut t = 0u32;
    while t < n {
        // Stage K [key][dim] and V^T [dim][key].
        #[unroll]
        for r in 0..k_rounds {
            let i = r * units + u;
            if i < k_total {
                let j = i / head_pairs;
                let dp = i % head_pairs;
                let key = t + j as u32;
                let mut val = Vector::<bf16, N>::cast_from(0.0f32);
                if key < n {
                    val = k[key as usize * row_pairs + head * head_pairs + dp];
                }
                sk[j * k_words + dp] = val;
            }
        }
        #[unroll]
        for r in 0..v_rounds {
            let i = r * units + u;
            if i < v_total {
                let dp = (i / 32usize) % comptime!(head_dim / 8) * 4usize + i % 4usize;
                let kp = i / comptime!(4 * head_dim) * 8usize + (i / 4usize) % 8usize;
                let key = t + (kp * 2usize) as u32;
                let mut v0 = Vector::<bf16, N>::cast_from(0.0f32);
                let mut v1 = Vector::<bf16, N>::cast_from(0.0f32);
                if key < n {
                    v0 = v[key as usize * row_pairs + head * head_pairs + dp];
                }
                if key + 1u32 < n {
                    v1 = v[(key + 1u32) as usize * row_pairs + head * head_pairs + dp];
                }
                let mut w0 = Vector::<bf16, N>::empty();
                let mut w1 = Vector::<bf16, N>::empty();
                w0[0usize] = v0[0usize];
                w0[1usize] = v1[0usize];
                w1[0usize] = v0[1usize];
                w1[1usize] = v1[1usize];
                svt[(dp * 2usize) * VISION_ATTN_V_WORDS + kp] = w0;
                svt[(dp * 2usize + 1usize) * VISION_ATTN_V_WORDS + kp] = w1;
            }
        }
        sync_cube();

        // S = Q K^T
        #[unroll]
        for nt in 0..key_tiles {
            let mut c = Array::<Vector<f32, N>>::new(vc_c);
            #[unroll]
            for i in 0..vc_c {
                c[i] = Vector::<f32, N>::cast_from(0.0f32);
            }
            #[unroll]
            for kk in 0..k_steps {
                let mut a = Array::<Vector<bf16, N>>::new(vc_a);
                #[unroll]
                for i in 0..vc_a {
                    a[i] = qf[kk * vc_a + i];
                }
                let mut b = Array::<Vector<bf16, N>>::new(vc_b);
                #[unroll]
                for i in 0..vc_b {
                    let (row, col) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
                    let key = nt * 8usize + col as usize;
                    let dim = kk * 16usize + row as usize;
                    b[i] = sk[key * k_words + dim / 2usize];
                }
                let d = def.execute(&a, &b, &c);
                #[unroll]
                for i in 0..vc_c {
                    c[i] = d[i];
                }
            }
            #[unroll]
            for i in 0..vc_c {
                sacc[nt * vc_c + i] = c[i];
            }
        }

        // Online softmax over all valid keys [0..n).
        #[unroll]
        for i in 0..vc_c {
            let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
            let qrow = qp + row;
            let mut tile_max = f32::new(NEG_INF);
            #[unroll]
            for nt in 0..key_tiles {
                let mut sv = sacc[nt * vc_c + i];
                #[unroll]
                for e in 0..vs_c {
                    let key = t + (nt * 8usize + e) as u32 + col;
                    let mut s = sv[e] * scaling;
                    if key >= n || qrow >= n {
                        s = f32::new(NEG_INF);
                    }
                    sv[e] = s;
                    if s > tile_max {
                        tile_max = s;
                    }
                }
                sacc[nt * vc_c + i] = sv;
            }
            let x1 = plane_shuffle_xor(tile_max, 1u32);
            if x1 > tile_max {
                tile_max = x1;
            }
            let x2 = plane_shuffle_xor(tile_max, 2u32);
            if x2 > tile_max {
                tile_max = x2;
            }
            let mut m_new = m[i];
            if tile_max > m_new {
                m_new = tile_max;
            }
            let mut alpha = f32::new(1.0f32);
            if m_new > f32::new(NEG_INF) {
                alpha = Exp::exp(m[i] - m_new);
            }
            let mut row_sum = f32::new(0.0f32);
            #[unroll]
            for nt in 0..key_tiles {
                let mut sv = sacc[nt * vc_c + i];
                #[unroll]
                for e in 0..vs_c {
                    let mut pe = f32::new(0.0f32);
                    if sv[e] > f32::new(NEG_INF) {
                        pe = Exp::exp(sv[e] - m_new);
                    }
                    sv[e] = pe;
                    row_sum += pe;
                }
                sacc[nt * vc_c + i] = sv;
            }
            row_sum += plane_shuffle_xor(row_sum, 1u32);
            row_sum += plane_shuffle_xor(row_sum, 2u32);
            l[i] = l[i] * alpha + row_sum;
            m[i] = m_new;
            #[unroll]
            for dt in 0..dim_tiles {
                of[dt * vc_c + i] = of[dt * vc_c + i] * Vector::<f32, N>::cast_from(alpha);
            }
        }

        // O += P V
        #[unroll]
        for kk in 0..pv_steps {
            let mut p = Array::<Vector<bf16, N>>::new(vc_a);
            #[unroll]
            for i in 0..vc_c {
                p[i] = Vector::<bf16, N>::cast_from(sacc[(kk * 2usize) * vc_c + i]);
                p[i + vc_c] = Vector::<bf16, N>::cast_from(sacc[(kk * 2usize + 1usize) * vc_c + i]);
            }
            #[unroll]
            for dt in 0..dim_tiles {
                let mut b = Array::<Vector<bf16, N>>::new(vc_b);
                #[unroll]
                for i in 0..vc_b {
                    let (row, col) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
                    let key = kk * 16usize + row as usize;
                    let dim = dt * 8usize + col as usize;
                    b[i] = svt[dim * VISION_ATTN_V_WORDS + key / 2usize];
                }
                let mut c = Array::<Vector<f32, N>>::new(vc_c);
                #[unroll]
                for i in 0..vc_c {
                    c[i] = of[dt * vc_c + i];
                }
                let d = def.execute(&p, &b, &c);
                #[unroll]
                for i in 0..vc_c {
                    of[dt * vc_c + i] = d[i];
                }
            }
        }
        sync_cube();
        t += comptime!(VISION_ATTN_NK as u32);
    }

    // Normalise and write BF16 directly for out_proj.
    #[unroll]
    for i in 0..vc_c {
        let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
        let qrow = qp + row;
        if qrow < n {
            let inv_l = Vector::<f32, N>::cast_from(1.0f32 / l[i]);
            let base = qrow as usize * row_pairs + head * head_pairs;
            #[unroll]
            for dt in 0..dim_tiles {
                let ov = of[dt * vc_c + i] * inv_l;
                out[base + (dt * 8usize + col as usize) / 2usize] =
                    Vector::<bf16, N>::cast_from(ov);
            }
        }
    }
}

/// Fused optional bias + exact GELU -> BF16.
#[cube(launch_unchecked)]
fn vision_bias_gelu_bf16_kernel<N: Size>(
    x: &Array<Vector<f32, N>>,
    bias: &Array<Vector<f32, N>>,
    out: &mut Array<Vector<bf16, N>>,
    cols_v: u32,
    total_v: u32,
    #[comptime] has_bias: bool,
) {
    let tid = ABSOLUTE_POS as u32;
    if tid < total_v {
        let mut v = x[tid as usize];
        if comptime!(has_bias) {
            v = v + bias[(tid % cols_v) as usize];
        }
        let inv_sqrt2 = Vector::<f32, N>::new(comptime!(std::f32::consts::FRAC_1_SQRT_2));
        let g = v
            * (Erf::erf(v * inv_sqrt2) + Vector::<f32, N>::new(1.0f32))
            * Vector::<f32, N>::new(0.5f32);
        out[tid as usize] = Vector::<bf16, N>::cast_from(g);
    }
}

/// Skip the leading `skip` f32 elements (class token) and cast the remaining `total` f32s to BF16.
#[cube(launch_unchecked)]
fn vision_skip_to_bf16_kernel<N: Size>(
    x: &Array<Vector<f32, N>>,
    out: &mut Array<Vector<bf16, N>>,
    skip_v: u32,
    total_v: u32,
) {
    let tid = ABSOLUTE_POS as u32;
    if tid < total_v {
        out[tid as usize] = Vector::<bf16, N>::cast_from(x[(skip_v + tid) as usize]);
    }
}

fn launch_layernorm_bf16(
    client: &ComputeClient<CudaRuntime>,
    x: &Handle,
    ln_w: &Handle,
    ln_b: &Handle,
    n: usize,
    h: usize,
    eps: f32,
) -> Handle {
    let out = client.empty(n * h * core::mem::size_of::<bf16>());
    unsafe {
        vision_layernorm_bf16_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(x.clone(), n * h),
            ArrayArg::from_raw_parts(ln_w.clone(), h),
            ArrayArg::from_raw_parts(ln_b.clone(), h),
            ArrayArg::from_raw_parts(out.clone(), n * h),
            eps,
            h as u32,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn launch_residual_ls_layernorm_bf16(
    client: &ComputeClient<CudaRuntime>,
    x: &Handle,
    y: &Handle,
    y_bias: &Handle,
    ls: &Handle,
    ln_w: &Handle,
    ln_b: &Handle,
    n: usize,
    h: usize,
    eps: f32,
) -> Handle {
    let out = client.empty(n * h * core::mem::size_of::<bf16>());
    unsafe {
        vision_residual_ls_layernorm_bf16_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(x.clone(), n * h),
            ArrayArg::from_raw_parts(y.clone(), n * h),
            ArrayArg::from_raw_parts(y_bias.clone(), h),
            ArrayArg::from_raw_parts(ls.clone(), h),
            ArrayArg::from_raw_parts(ln_w.clone(), h),
            ArrayArg::from_raw_parts(ln_b.clone(), h),
            ArrayArg::from_raw_parts(out.clone(), n * h),
            eps,
            h as u32,
        );
    }
    out
}

fn launch_residual_ls_add(
    client: &ComputeClient<CudaRuntime>,
    x: &Handle,
    y: &Handle,
    y_bias: &Handle,
    ls: &Handle,
    n: usize,
    h: usize,
) {
    let total = n * h;
    let blocks = total.div_ceil(256) as u32;
    unsafe {
        vision_residual_ls_add_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(x.clone(), total),
            ArrayArg::from_raw_parts(y.clone(), total),
            ArrayArg::from_raw_parts(y_bias.clone(), h),
            ArrayArg::from_raw_parts(ls.clone(), h),
            h as u32,
            total as u32,
        );
    }
}

fn launch_bias_gelu_bf16(
    client: &ComputeClient<CudaRuntime>,
    x: &Handle,
    bias: Option<&Handle>,
    n: usize,
    cols: usize,
) -> Handle {
    let total = n * cols;
    let out = client.empty(total * core::mem::size_of::<bf16>());
    let has_bias = bias.is_some();
    let bias_h = bias.unwrap_or(x);
    let vec = if cols % 4 == 0 { 4usize } else { 1usize };
    let cols_v = cols / vec;
    let total_v = total / vec;
    let blocks = total_v.div_ceil(256) as u32;
    unsafe {
        vision_bias_gelu_bf16_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            vec,
            ArrayArg::from_raw_parts(x.clone(), total_v),
            ArrayArg::from_raw_parts(bias_h.clone(), if has_bias { cols_v } else { total_v }),
            ArrayArg::from_raw_parts(out.clone(), total_v),
            cols_v as u32,
            total_v as u32,
            has_bias,
        );
    }
    out
}

fn launch_skip_to_bf16(
    client: &ComputeClient<CudaRuntime>,
    x: &Handle,
    skip: usize,
    total: usize,
) -> Handle {
    let out = client.empty(total * core::mem::size_of::<bf16>());
    let vec = if skip % 4 == 0 && total % 4 == 0 {
        4usize
    } else {
        1usize
    };
    let skip_v = skip / vec;
    let total_v = total / vec;
    let blocks = total_v.div_ceil(256) as u32;
    unsafe {
        vision_skip_to_bf16_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            vec,
            ArrayArg::from_raw_parts(x.clone(), skip_v + total_v),
            ArrayArg::from_raw_parts(out.clone(), total_v),
            skip_v as u32,
            total_v as u32,
        );
    }
    out
}

/// The tower's shape, from `vision_config`, checked once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionDims {
    pub geometry: Geometry,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mlp: usize,
    pub layers: usize,
    pub eps: f64,
    /// Side of the learned position table.
    pub posemb_side: usize,
    pub proj_hidden: usize,
    pub text_hidden: usize,
}

impl VisionDims {
    pub fn of(c: &Inkling2VisionConfig) -> Result<VisionDims, String> {
        let geometry = Geometry::of(c)?;
        if c.hidden_size == 0
            || c.num_attention_heads == 0
            || c.hidden_size % c.num_attention_heads != 0
        {
            return Err(format!(
                "vision_config: hidden_size {} is not a positive multiple of num_attention_heads {}",
                c.hidden_size, c.num_attention_heads
            ));
        }
        let head_dim = c.hidden_size / c.num_attention_heads;
        // axial: half the channel pairs per axis
        if head_dim % 4 != 0 {
            return Err(format!(
                "vision head_dim {head_dim} is not a multiple of 4 (axial rotary)"
            ));
        }
        let mlp = c.hidden_size as f64 * c.mlp_ratio;
        if !(mlp.is_finite() && mlp >= 1.0 && mlp.fract() == 0.0) {
            return Err(format!(
                "vision mlp_ratio {} gives no whole width",
                c.mlp_ratio
            ));
        }
        if c.projector_bias {
            return Err(
                "vision projector_bias: the release has none and this tower reads none".into(),
            );
        }
        if c.num_hidden_layers == 0 || c.posemb_grid_size == 0 || !(c.layer_norm_eps > 0.0) {
            return Err(
                "vision_config: no layers, no position table, or a non-positive eps".into(),
            );
        }
        Ok(VisionDims {
            geometry,
            hidden: c.hidden_size,
            heads: c.num_attention_heads,
            head_dim,
            mlp: mlp as usize,
            layers: c.num_hidden_layers,
            eps: c.layer_norm_eps,
            posemb_side: c.posemb_grid_size,
            proj_hidden: c.projection_hidden_dim,
            text_hidden: c.text_hidden_size,
        })
    }

    fn merged(&self) -> usize {
        self.geometry.merge * self.geometry.merge
    }
}

struct Layer {
    ln1_w: Handle,
    ln1_b: Handle,
    ln2_w: Handle,
    ln2_b: Handle,
    ls1: Handle,
    ls2: Handle,
    /// Fused `[3 * hidden, hidden]` BF16 Q/K/V weight matrix.
    qkv: Bf16W,
    /// Fused `[3 * hidden]` f32 Q/K/V bias.
    qkv_bias: Handle,
    o: Bf16W,
    o_bias: Handle,
    fc1: Bf16W,
    fc1_bias: Handle,
    fc2: Bf16W,
    fc2_bias: Handle,
}

/// The vision tower and projector, bound once.
pub struct VisionTower {
    d: VisionDims,
    dev: Dev,
    client: ComputeClient<CudaRuntime>,
    patch: Bf16W,
    /// The position table on the device, `[side * side, hidden]` f32.
    posemb: Handle,
    /// `class_embedding + cls_position_embedding`, `[hidden]` f32 on device.
    cls: Handle,
    ln_pre_w: Handle,
    ln_pre_b: Handle,
    layers: Vec<Layer>,
    proj_in: Bf16W,
    proj_out: Bf16W,
    /// Axial inverse frequencies, `[head_dim / 4]` f32 on device.
    inv_freq: Handle,
}

/// One image's projected features: `tokens` rows of `text_hidden` f32.
#[derive(Debug, Clone)]
pub struct ImageFeatures {
    pub tokens: usize,
    pub width: usize,
    pub values: Vec<f32>,
}

impl VisionTower {
    /// Bind the tower from `w` on `dev`. Every tensor's dtype and shape is
    /// checked against the layout before anything is uploaded.
    pub fn bind(
        w: &dyn Weights,
        cfg: &Inkling2VisionConfig,
        dev: &Dev,
    ) -> Result<VisionTower, String> {
        let d = VisionDims::of(cfg)?;
        let probe = Tensor::<Bk, 1>::zeros([1], dev);
        let client = client_of(&probe);
        let row = |s: Slot, n: usize| -> Result<Vec<f32>, String> {
            Ok(bf16_to_f32(want(w, s, Dtype::Bf16, &[n])?.bytes))
        };
        let upload_f32 = |v: &[f32]| -> Handle { client.create_from_slice(f32::as_bytes(v)) };
        let dev_row = |s: Slot, n: usize| -> Result<Handle, String> { Ok(upload_f32(&row(s, n)?)) };
        let mat = |s: Slot, n: usize, k: usize| -> Result<Bf16W, String> {
            let st = want(w, s, Dtype::Bf16, &[n, k])?;
            if !Bf16W::tileable(n, k) {
                return Err(format!("{}: {n}x{k} does not tile", s.tensor_name()));
            }
            Ok(Bf16W {
                h: client.create_from_slice(st.bytes),
                n,
                k,
                align: 16,
            })
        };
        let v = |p: VisionPart| Slot::Vision(p);
        let (h, side) = (d.hidden, d.posemb_side);
        let mut layers = Vec::with_capacity(d.layers);
        for i in 0..d.layers {
            let lp = |p: VisionLayerPart| v(VisionPart::Layer(i, p));
            let att =
                |p: VisionProj, bias: bool| v(VisionPart::Layer(i, VisionLayerPart::Attn(p, bias)));
            let qw = want(w, att(VisionProj::Q, false), Dtype::Bf16, &[h, h])?;
            let kw = want(w, att(VisionProj::K, false), Dtype::Bf16, &[h, h])?;
            let vw = want(w, att(VisionProj::V, false), Dtype::Bf16, &[h, h])?;
            if !Bf16W::tileable(3 * h, h) {
                return Err(format!("layer {i} qkv: {}x{h} does not tile", 3 * h));
            }
            let mut qkv_bytes = Vec::with_capacity(qw.bytes.len() * 3);
            qkv_bytes.extend_from_slice(qw.bytes);
            qkv_bytes.extend_from_slice(kw.bytes);
            qkv_bytes.extend_from_slice(vw.bytes);
            let qkv = Bf16W {
                h: client.create_from_slice(&qkv_bytes),
                n: 3 * h,
                k: h,
                align: 16,
            };
            let mut qkv_bias = Vec::with_capacity(3 * h);
            qkv_bias.extend(row(att(VisionProj::Q, true), h)?);
            qkv_bias.extend(row(att(VisionProj::K, true), h)?);
            qkv_bias.extend(row(att(VisionProj::V, true), h)?);

            layers.push(Layer {
                ln1_w: dev_row(lp(VisionLayerPart::Ln1Weight), h)?,
                ln1_b: dev_row(lp(VisionLayerPart::Ln1Bias), h)?,
                ln2_w: dev_row(lp(VisionLayerPart::Ln2Weight), h)?,
                ln2_b: dev_row(lp(VisionLayerPart::Ln2Bias), h)?,
                ls1: dev_row(lp(VisionLayerPart::Ls1Gamma), h)?,
                ls2: dev_row(lp(VisionLayerPart::Ls2Gamma), h)?,
                qkv,
                qkv_bias: upload_f32(&qkv_bias),
                o: mat(att(VisionProj::Out, false), h, h)?,
                o_bias: dev_row(att(VisionProj::Out, true), h)?,
                fc1: mat(lp(VisionLayerPart::FcWeight), d.mlp, h)?,
                fc1_bias: dev_row(lp(VisionLayerPart::FcBias), d.mlp)?,
                fc2: mat(lp(VisionLayerPart::ProjWeight), h, d.mlp)?,
                fc2_bias: dev_row(lp(VisionLayerPart::ProjBias), h)?,
            });
        }
        let class = row(v(VisionPart::ClassEmbedding), h)?;
        let cls_pos = row(v(VisionPart::ClsPositionEmbedding), h)?;
        let cls: Vec<f32> = class.iter().zip(&cls_pos).map(|(a, b)| a + b).collect();
        let posemb = bf16_to_f32(
            want(
                w,
                v(VisionPart::PositionEmbedding),
                Dtype::Bf16,
                &[side * side, h],
            )?
            .bytes,
        );
        let nf = d.head_dim / 4;
        let spatial = (d.head_dim / 2) as f32;
        let inv_freq: Vec<f32> = (0..nf)
            .map(|j| 1.0 / ROPE_THETA.powf((2 * j) as f32 / spatial))
            .collect();
        Ok(VisionTower {
            patch: mat(v(VisionPart::PatchEmbedding), h, d.geometry.native_values())?,
            posemb: upload_f32(&posemb),
            cls: upload_f32(&cls),
            ln_pre_w: dev_row(v(VisionPart::LnPreWeight), h)?,
            ln_pre_b: dev_row(v(VisionPart::LnPreBias), h)?,
            layers,
            proj_in: mat(v(VisionPart::ProjIn), d.proj_hidden, h * d.merged())?,
            proj_out: mat(v(VisionPart::ProjOut), d.text_hidden, d.proj_hidden)?,
            inv_freq: upload_f32(&inv_freq),
            client,
            dev: dev.clone(),
            d,
        })
    }

    pub fn dims(&self) -> &VisionDims {
        &self.d
    }

    /// Projected features for each image, concatenated in order.
    pub fn forward_images(&self, images: &[ImageTokens]) -> Result<Vec<ImageFeatures>, String> {
        images.iter().map(|im| self.forward(im)).collect()
    }

    /// One image's projected features on the device, `[tokens, text_hidden]` f32.
    pub fn forward_device(&self, image: &ImageTokens) -> Result<Tensor<Bk, 2>, String> {
        let seq = self.sequence(image, self.d.layers)?;
        self.project(seq, image.tokens())
    }

    /// One image's projected features.
    pub fn forward(&self, image: &ImageTokens) -> Result<ImageFeatures, String> {
        let tokens = image.tokens();
        let values = self
            .forward_device(image)?
            .into_data()
            .convert::<f32>()
            .to_vec()
            .map_err(|e| format!("{e:?}"))?;
        Ok(ImageFeatures {
            tokens,
            width: self.d.text_hidden,
            values,
        })
    }

    /// The image's sequence `[1 + P, hidden]` (class row first) after the
    /// embedding, the pre-norm and the first `layers` encoder layers: the
    /// prefix the tower's own activations can be compared at.
    pub fn sequence(&self, image: &ImageTokens, layers: usize) -> Result<Tensor<Bk, 2>, String> {
        let d = &self.d;
        if layers > d.layers {
            return Err(format!("the tower has {} layers, not {layers}", d.layers));
        }
        self.check(image)?;
        let positions = image.native_positions();
        let p = positions.len();
        let n = 1 + p;
        let h = d.hidden;
        let eps = d.eps as f32;

        // Patch embedding linear on device.
        let native_patches = image.native_patches();
        let rows_h = self
            .client
            .create_from_slice(f32::as_bytes(&native_patches));
        let patch_out = linear_bf16_raw(&self.client, &rows_h, &self.patch, p);

        // On-device bilinear posemb + cls + ln_pre -> x [n, h] f32.
        let taps = posemb_taps(&positions, image.patch_grid(), d.posemb_side)?;
        let mut tap_idx = Vec::with_capacity(p * 4);
        let mut tap_wt = Vec::with_capacity(p * 4);
        for tap in &taps {
            for &(idx, wt) in tap {
                tap_idx.push(idx as u32);
                tap_wt.push(wt);
            }
        }
        let tap_idx_h = self.client.create_from_slice(u32::as_bytes(&tap_idx));
        let tap_wt_h = self.client.create_from_slice(f32::as_bytes(&tap_wt));
        let x_h = self.client.empty(n * h * core::mem::size_of::<f32>());
        unsafe {
            vision_embed_add_cls_ln_pre_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                CubeCount::Static(n as u32, 1, 1),
                CubeDim::new_1d(256),
                ArrayArg::from_raw_parts(patch_out, p * h),
                ArrayArg::from_raw_parts(self.posemb.clone(), d.posemb_side * d.posemb_side * h),
                ArrayArg::from_raw_parts(tap_idx_h, p * 4),
                ArrayArg::from_raw_parts(tap_wt_h, p * 4),
                ArrayArg::from_raw_parts(self.cls.clone(), h),
                ArrayArg::from_raw_parts(self.ln_pre_w.clone(), h),
                ArrayArg::from_raw_parts(self.ln_pre_b.clone(), h),
                ArrayArg::from_raw_parts(x_h.clone(), n * h),
                eps,
                h as u32,
            );
        }

        if layers == 0 {
            return Ok(tensor_of(self.client.clone(), self.dev.clone(), x_h, n, h));
        }

        // Axial rotary table [n, head_dim / 2] on device.
        let seq_pos = image.sequence_positions();
        let mut pos_u32 = Vec::with_capacity(n * 2);
        for &[ph, pw] in &seq_pos {
            pos_u32.push(ph as u32);
            pos_u32.push(pw as u32);
        }
        let pos_h = self.client.create_from_slice(u32::as_bytes(&pos_u32));
        let half_hd = d.head_dim / 2;
        let nf = d.head_dim / 4;
        let rot_elems = n * half_hd;
        let cos_h = self.client.empty(rot_elems * core::mem::size_of::<f32>());
        let sin_h = self.client.empty(rot_elems * core::mem::size_of::<f32>());
        unsafe {
            vision_rotary_table_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                CubeCount::Static(rot_elems.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                ArrayArg::from_raw_parts(pos_h, n * 2),
                ArrayArg::from_raw_parts(self.inv_freq.clone(), nf),
                ArrayArg::from_raw_parts(cos_h.clone(), rot_elems),
                ArrayArg::from_raw_parts(sin_h.clone(), rot_elems),
                half_hd as u32,
                nf as u32,
                rot_elems as u32,
            );
        }

        // Layer 0 input norm -> BF16; subsequent layers receive their ln1 output
        // fused into the previous layer's residual LayerScale update.
        let mut hn_bf16 = launch_layernorm_bf16(
            &self.client,
            &x_h,
            &self.layers[0].ln1_w,
            &self.layers[0].ln1_b,
            n,
            h,
            eps,
        );
        let use_mma = vision_attend_mma_applies(d.head_dim);
        let scaling = (d.head_dim as f32).powf(-0.5);
        let half_h = h / 2;
        let total_pairs = n * half_h;
        let qkv_blocks = total_pairs.div_ceil(256) as u32;
        let attn_tiles = n.div_ceil(VISION_ATTN_QB * 16) as u32;
        let row_pairs = h / 2;

        for (li, l) in self.layers[..layers].iter().enumerate() {
            let qkv_h = linear_bf16_narrow(&self.client, &hn_bf16, &l.qkv, n);
            let q_bf16 = self.client.empty(n * h * core::mem::size_of::<bf16>());
            let k_bf16 = self.client.empty(n * h * core::mem::size_of::<bf16>());
            let v_bf16 = self.client.empty(n * h * core::mem::size_of::<bf16>());
            unsafe {
                vision_qkv_bias_rope_bf16_kernel::launch_unchecked::<CudaRuntime>(
                    &self.client,
                    CubeCount::Static(qkv_blocks, 1, 1),
                    CubeDim::new_1d(256),
                    ArrayArg::from_raw_parts(qkv_h, n * 3 * h),
                    ArrayArg::from_raw_parts(l.qkv_bias.clone(), 3 * h),
                    ArrayArg::from_raw_parts(cos_h.clone(), rot_elems),
                    ArrayArg::from_raw_parts(sin_h.clone(), rot_elems),
                    ArrayArg::from_raw_parts(q_bf16.clone(), n * h),
                    ArrayArg::from_raw_parts(k_bf16.clone(), n * h),
                    ArrayArg::from_raw_parts(v_bf16.clone(), n * h),
                    h as u32,
                    half_h as u32,
                    half_hd as u32,
                    total_pairs as u32,
                );
            }

            let attn_bf16 = if use_mma {
                let out_bf16 = self.client.empty(n * h * core::mem::size_of::<bf16>());
                unsafe {
                    vision_attend_mma_kernel::launch_unchecked::<CudaRuntime>(
                        &self.client,
                        CubeCount::Static(attn_tiles, d.heads as u32, 1),
                        CubeDim::new_1d((VISION_ATTN_QB * PLANE as usize) as u32),
                        2,
                        ArrayArg::from_raw_parts(q_bf16, n * row_pairs),
                        ArrayArg::from_raw_parts(k_bf16, n * row_pairs),
                        ArrayArg::from_raw_parts(v_bf16, n * row_pairs),
                        ArrayArg::from_raw_parts(out_bf16.clone(), n * row_pairs),
                        scaling,
                        n as u32,
                        d.heads,
                        d.head_dim,
                    );
                }
                out_bf16
            } else {
                self.attend_small_fallback(q_bf16, k_bf16, v_bf16, n, scaling)
            };

            let o_out = linear_bf16_narrow(&self.client, &attn_bf16, &l.o, n);
            let hn2_bf16 = launch_residual_ls_layernorm_bf16(
                &self.client,
                &x_h,
                &o_out,
                &l.o_bias,
                &l.ls1,
                &l.ln2_w,
                &l.ln2_b,
                n,
                h,
                eps,
            );
            let fc1_out = linear_bf16_narrow(&self.client, &hn2_bf16, &l.fc1, n);
            let gelu_bf16 =
                launch_bias_gelu_bf16(&self.client, &fc1_out, Some(&l.fc1_bias), n, d.mlp);
            let fc2_out = linear_bf16_narrow(&self.client, &gelu_bf16, &l.fc2, n);
            if li + 1 < layers {
                let next = &self.layers[li + 1];
                hn_bf16 = launch_residual_ls_layernorm_bf16(
                    &self.client,
                    &x_h,
                    &fc2_out,
                    &l.fc2_bias,
                    &l.ls2,
                    &next.ln1_w,
                    &next.ln1_b,
                    n,
                    h,
                    eps,
                );
            } else {
                launch_residual_ls_add(&self.client, &x_h, &fc2_out, &l.fc2_bias, &l.ls2, n, h);
            }
        }

        Ok(tensor_of(self.client.clone(), self.dev.clone(), x_h, n, h))
    }

    /// Fallback attention for synthetic small `head_dim < 16` shapes where
    /// `mma.sync.m16n8k16` does not apply. Never called on the release (`head_dim = 64`).
    fn attend_small_fallback(
        &self,
        q_bf16: Handle,
        k_bf16: Handle,
        v_bf16: Handle,
        n: usize,
        scaling: f32,
    ) -> Handle {
        let d = &self.d;
        let (heads, hd, h) = (d.heads, d.head_dim, d.hidden);
        let to_f32_tensor = |handle: Handle| -> Tensor<Bk, 3> {
            let t = crate::models::inkling::seam::tensor_of_dt(
                self.client.clone(),
                self.dev.clone(),
                handle,
                n,
                h,
                burn::tensor::DType::BF16,
            );
            let vals: Vec<f32> = t.into_data().convert::<f32>().to_vec().expect("f32");
            Tensor::<Bk, 3>::from_data(TensorData::new(vals, [n, heads, hd]), &self.dev)
        };
        let q = to_f32_tensor(q_bf16).swap_dims(0, 1);
        let kt = to_f32_tensor(k_bf16).swap_dims(0, 1).swap_dims(1, 2);
        let v = to_f32_tensor(v_bf16).swap_dims(0, 1);
        let tile = (SCORE_BUDGET / (heads * n)).clamp(1, n);
        let mut outs = Vec::with_capacity(n.div_ceil(tile));
        let mut i0 = 0;
        while i0 < n {
            let tq = tile.min(n - i0);
            let s = q
                .clone()
                .slice([0..heads, i0..i0 + tq, 0..hd])
                .matmul(kt.clone())
                .mul_scalar(scaling);
            let o = softmax(s, 2).matmul(v.clone());
            outs.push(o.swap_dims(0, 1).reshape([tq, h]));
            i0 += tq;
        }
        let attn = if outs.len() == 1 {
            outs.pop().expect("one tile")
        } else {
            Tensor::cat(outs, 0)
        };
        let attn_h = handle_of(contiguous(attn));
        crate::models::inkling::bf16gemm::to_bf16_launch(&self.client, &attn_h, n * h, n * h)
    }

    /// The projector over a finished sequence: drop the class row, group each
    /// token's native patches, `proj_out(gelu(proj_in(.)))`.
    pub fn project(&self, seq: Tensor<Bk, 2>, tokens: usize) -> Result<Tensor<Bk, 2>, String> {
        let d = &self.d;
        let [n, h] = seq.dims();
        if h != d.hidden || n != 1 + tokens * d.merged() {
            return Err(format!(
                "project: sequence [{n}, {h}] is not 1 + {tokens} tokens of {}",
                d.merged()
            ));
        }
        let seq_h = handle_of(contiguous(seq));
        let patch_elems = tokens * d.merged() * h;
        let patches_bf16 = launch_skip_to_bf16(&self.client, &seq_h, h, patch_elems);
        let mid_f32 = linear_bf16_narrow(&self.client, &patches_bf16, &self.proj_in, tokens);
        let mid_bf16 = launch_bias_gelu_bf16(&self.client, &mid_f32, None, tokens, d.proj_hidden);
        let out_f32 = linear_bf16_narrow(&self.client, &mid_bf16, &self.proj_out, tokens);
        // `linear_bf16_narrow` may pad rows only if `INK_GEMM=hand mma`; slice to exact `tokens`.
        let rows = crate::models::inkling::bf16gemm::rows_for(self.proj_out.align, tokens);
        let t = tensor_of(
            self.client.clone(),
            self.dev.clone(),
            out_f32,
            rows,
            d.text_hidden,
        );
        if rows == tokens {
            Ok(t)
        } else {
            Ok(t.slice([0..tokens, 0..d.text_hidden]))
        }
    }

    fn check(&self, image: &ImageTokens) -> Result<(), String> {
        let g = self.d.geometry;
        if image.geometry != g {
            return Err(format!(
                "image geometry {:?} is not the tower's {:?}",
                image.geometry, g
            ));
        }
        let tokens = image.tokens();
        if tokens == 0 {
            return Err("an image with no tokens".into());
        }
        let native = tokens * self.d.merged();
        if native > MAX_NATIVE_PATCHES {
            return Err(format!(
                "{native} native patches exceed {MAX_NATIVE_PATCHES}"
            ));
        }
        if image.pixel_values.len() != tokens * g.token_values() {
            return Err(format!(
                "{} pixel values for a {}x{} token grid of {} each",
                image.pixel_values.len(),
                image.grid.0,
                image.grid.1,
                g.token_values()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::inkling::burn::linear_bf16;
    use crate::models::inkling2_loop::sliding::Stored;
    use crate::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
    use burn::tensor::activation::gelu;
    use std::collections::HashMap;
    use std::time::Instant;

    struct SyntheticWeights {
        tensors: HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    }

    impl Weights for SyntheticWeights {
        fn tensor(&self, name: &str) -> Result<Stored<'_>, String> {
            let (dtype, shape, bytes) = self
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing synthetic tensor {name}"))?;
            Ok(Stored {
                dtype: *dtype,
                shape: shape.clone(),
                bytes: bytes.as_slice(),
            })
        }
    }

    fn deterministic_bf16(seed: u64, len: usize, scale: f32) -> Vec<u8> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            let b = bf16::from_f32(u * scale).to_bits();
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    fn build_synthetic_weights(cfg: &Inkling2VisionConfig) -> SyntheticWeights {
        let d = VisionDims::of(cfg).expect("dims");
        let h = d.hidden;
        let side = d.posemb_side;
        let mut tensors = HashMap::new();
        let mut add = |slot: Slot, shape: Vec<usize>, seed: u64, scale: f32| {
            let len: usize = shape.iter().product();
            tensors.insert(
                slot.tensor_name(),
                (Dtype::Bf16, shape, deterministic_bf16(seed, len, scale)),
            );
        };
        let v = |p: VisionPart| Slot::Vision(p);
        let w_scale = (h as f32).powf(-0.5) * 0.5;
        add(
            v(VisionPart::PatchEmbedding),
            vec![h, d.geometry.native_values()],
            1,
            w_scale,
        );
        add(v(VisionPart::ClassEmbedding), vec![h], 2, 0.2);
        add(v(VisionPart::ClsPositionEmbedding), vec![h], 3, 0.1);
        add(
            v(VisionPart::PositionEmbedding),
            vec![side * side, h],
            4,
            0.1,
        );
        add(v(VisionPart::LnPreWeight), vec![h], 5, 0.5);
        add(v(VisionPart::LnPreBias), vec![h], 6, 0.05);
        add(
            v(VisionPart::ProjIn),
            vec![d.proj_hidden, h * d.merged()],
            7,
            w_scale,
        );
        add(
            v(VisionPart::ProjOut),
            vec![d.text_hidden, d.proj_hidden],
            8,
            w_scale,
        );
        for i in 0..d.layers {
            let base = 100 + (i as u64) * 32;
            let lp = |p: VisionLayerPart| v(VisionPart::Layer(i, p));
            let att =
                |p: VisionProj, bias: bool| v(VisionPart::Layer(i, VisionLayerPart::Attn(p, bias)));
            add(lp(VisionLayerPart::Ln1Weight), vec![h], base + 1, 0.5);
            add(lp(VisionLayerPart::Ln1Bias), vec![h], base + 2, 0.05);
            add(lp(VisionLayerPart::Ln2Weight), vec![h], base + 3, 0.5);
            add(lp(VisionLayerPart::Ln2Bias), vec![h], base + 4, 0.05);
            add(lp(VisionLayerPart::Ls1Gamma), vec![h], base + 5, 0.3);
            add(lp(VisionLayerPart::Ls2Gamma), vec![h], base + 6, 0.3);
            add(att(VisionProj::Q, false), vec![h, h], base + 7, w_scale);
            add(att(VisionProj::Q, true), vec![h], base + 8, 0.05);
            add(att(VisionProj::K, false), vec![h, h], base + 9, w_scale);
            add(att(VisionProj::K, true), vec![h], base + 10, 0.05);
            add(att(VisionProj::V, false), vec![h, h], base + 11, w_scale);
            add(att(VisionProj::V, true), vec![h], base + 12, 0.05);
            add(att(VisionProj::Out, false), vec![h, h], base + 13, w_scale);
            add(att(VisionProj::Out, true), vec![h], base + 14, 0.05);
            add(
                lp(VisionLayerPart::FcWeight),
                vec![d.mlp, h],
                base + 15,
                w_scale,
            );
            add(lp(VisionLayerPart::FcBias), vec![d.mlp], base + 16, 0.05);
            add(
                lp(VisionLayerPart::ProjWeight),
                vec![h, d.mlp],
                base + 17,
                w_scale,
            );
            add(lp(VisionLayerPart::ProjBias), vec![h], base + 18, 0.05);
        }
        SyntheticWeights { tensors }
    }

    /// Reference Burn implementation (exact pre-fusion math) for parity checks.
    struct ReferenceVisionTower {
        d: VisionDims,
        dev: Dev,
        patch: Bf16W,
        posemb: Vec<f32>,
        cls: Tensor<Bk, 2>,
        ln_pre: (Tensor<Bk, 2>, Tensor<Bk, 2>),
        layers: Vec<RefLayer>,
        proj_in: Bf16W,
        proj_out: Bf16W,
        inv_freq: Vec<f32>,
    }

    struct RefLinear {
        w: Bf16W,
        b: Option<Tensor<Bk, 2>>,
    }
    impl RefLinear {
        fn forward(&self, x: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
            let y = linear_bf16(x, &self.w);
            match &self.b {
                Some(b) => y + b.clone(),
                None => y,
            }
        }
    }
    struct RefLayer {
        ln1: (Tensor<Bk, 2>, Tensor<Bk, 2>),
        ln2: (Tensor<Bk, 2>, Tensor<Bk, 2>),
        ls1: Tensor<Bk, 2>,
        ls2: Tensor<Bk, 2>,
        q: RefLinear,
        k: RefLinear,
        v: RefLinear,
        o: RefLinear,
        fc1: RefLinear,
        fc2: RefLinear,
    }

    fn ref_layer_norm(
        x: Tensor<Bk, 2>,
        w: &Tensor<Bk, 2>,
        b: &Tensor<Bk, 2>,
        eps: f64,
    ) -> Tensor<Bk, 2> {
        let mean = x.clone().mean_dim(1);
        let xc = x - mean;
        let var = xc.clone().powi_scalar(2).mean_dim(1);
        xc / var.add_scalar(eps).sqrt() * w.clone() + b.clone()
    }

    impl ReferenceVisionTower {
        fn bind(w: &dyn Weights, cfg: &Inkling2VisionConfig, dev: &Dev) -> Self {
            let d = VisionDims::of(cfg).unwrap();
            let probe = Tensor::<Bk, 1>::zeros([1], dev);
            let client = client_of(&probe);
            let row = |s: Slot, n: usize| bf16_to_f32(want(w, s, Dtype::Bf16, &[n]).unwrap().bytes);
            let dev_row =
                |s: Slot, n: usize| Tensor::from_data(TensorData::new(row(s, n), [1, n]), dev);
            let mat = |s: Slot, n: usize, k: usize| Bf16W {
                h: client.create_from_slice(want(w, s, Dtype::Bf16, &[n, k]).unwrap().bytes),
                n,
                k,
                align: 16,
            };
            let v = |p: VisionPart| Slot::Vision(p);
            let (h, side) = (d.hidden, d.posemb_side);
            let lin = |i: usize, p: VisionProj| {
                let l = |x| v(VisionPart::Layer(i, VisionLayerPart::Attn(p, x)));
                RefLinear {
                    w: mat(l(false), h, h),
                    b: Some(dev_row(l(true), h)),
                }
            };
            let mut layers = Vec::with_capacity(d.layers);
            for i in 0..d.layers {
                let lp = |p: VisionLayerPart| v(VisionPart::Layer(i, p));
                layers.push(RefLayer {
                    ln1: (
                        dev_row(lp(VisionLayerPart::Ln1Weight), h),
                        dev_row(lp(VisionLayerPart::Ln1Bias), h),
                    ),
                    ln2: (
                        dev_row(lp(VisionLayerPart::Ln2Weight), h),
                        dev_row(lp(VisionLayerPart::Ln2Bias), h),
                    ),
                    ls1: dev_row(lp(VisionLayerPart::Ls1Gamma), h),
                    ls2: dev_row(lp(VisionLayerPart::Ls2Gamma), h),
                    q: lin(i, VisionProj::Q),
                    k: lin(i, VisionProj::K),
                    v: lin(i, VisionProj::V),
                    o: lin(i, VisionProj::Out),
                    fc1: RefLinear {
                        w: mat(lp(VisionLayerPart::FcWeight), d.mlp, h),
                        b: Some(dev_row(lp(VisionLayerPart::FcBias), d.mlp)),
                    },
                    fc2: RefLinear {
                        w: mat(lp(VisionLayerPart::ProjWeight), h, d.mlp),
                        b: Some(dev_row(lp(VisionLayerPart::ProjBias), h)),
                    },
                });
            }
            let cls: Vec<f32> = row(v(VisionPart::ClassEmbedding), h)
                .into_iter()
                .zip(row(v(VisionPart::ClsPositionEmbedding), h))
                .map(|(a, b)| a + b)
                .collect();
            let posemb = bf16_to_f32(
                want(
                    w,
                    v(VisionPart::PositionEmbedding),
                    Dtype::Bf16,
                    &[side * side, h],
                )
                .unwrap()
                .bytes,
            );
            let nf = d.head_dim / 4;
            let spatial = (d.head_dim / 2) as f32;
            let inv_freq = (0..nf)
                .map(|j| 1.0 / ROPE_THETA.powf((2 * j) as f32 / spatial))
                .collect();
            Self {
                patch: mat(v(VisionPart::PatchEmbedding), h, d.geometry.native_values()),
                posemb,
                cls: Tensor::from_data(TensorData::new(cls, [1, h]), dev),
                ln_pre: (
                    dev_row(v(VisionPart::LnPreWeight), h),
                    dev_row(v(VisionPart::LnPreBias), h),
                ),
                layers,
                proj_in: mat(v(VisionPart::ProjIn), d.proj_hidden, h * d.merged()),
                proj_out: mat(v(VisionPart::ProjOut), d.text_hidden, d.proj_hidden),
                inv_freq,
                dev: dev.clone(),
                d,
            }
        }

        fn forward_device(&self, image: &ImageTokens, layers: usize) -> Tensor<Bk, 2> {
            let d = &self.d;
            let positions = image.native_positions();
            let p = positions.len();
            let h = d.hidden;
            let taps = posemb_taps(&positions, image.patch_grid(), d.posemb_side).unwrap();
            let mut pos = vec![0f32; p * h];
            for (out, tap) in pos.chunks_exact_mut(h).zip(&taps) {
                for (c, o) in out.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    for &(i, wt) in tap {
                        acc += self.posemb[i * h + c] * wt;
                    }
                    *o = acc;
                }
            }
            let rows = Tensor::<Bk, 2>::from_data(
                TensorData::new(image.native_patches(), [p, d.geometry.native_values()]),
                &self.dev,
            );
            let e = linear_bf16(rows, &self.patch)
                + Tensor::<Bk, 2>::from_data(TensorData::new(pos, [p, h]), &self.dev);
            let seq = Tensor::cat(vec![self.cls.clone(), e], 0);
            let mut x = ref_layer_norm(seq, &self.ln_pre.0, &self.ln_pre.1, d.eps);
            let seq_pos = image.sequence_positions();
            let n = seq_pos.len();
            let hd = d.head_dim;
            let nf = self.inv_freq.len();
            let (mut cos_v, mut sin_v) = (Vec::with_capacity(n * hd), Vec::with_capacity(n * hd));
            for &[ph, pw] in &seq_pos {
                for c in 0..hd {
                    let j = c / 2;
                    let f = if j < nf {
                        pw as f32 * self.inv_freq[j]
                    } else {
                        ph as f32 * self.inv_freq[j - nf]
                    };
                    cos_v.push(f.cos());
                    sin_v.push(f.sin());
                }
            }
            let cos = Tensor::<Bk, 3>::from_data(TensorData::new(cos_v, [n, 1, hd]), &self.dev);
            let sin = Tensor::<Bk, 3>::from_data(TensorData::new(sin_v, [n, 1, hd]), &self.dev);
            let heads = d.heads;
            let scale = (hd as f32).powf(-0.5);
            for l in &self.layers[..layers] {
                let hn = ref_layer_norm(x.clone(), &l.ln1.0, &l.ln1.1, d.eps);
                let rope = |t: Tensor<Bk, 2>| -> Tensor<Bk, 3> {
                    let t = t.reshape([n, heads, hd]);
                    let pairs = t.clone().reshape([n, heads, hd / 2, 2]);
                    let x1 = pairs.clone().slice([0..n, 0..heads, 0..hd / 2, 0..1]);
                    let x2 = pairs.slice([0..n, 0..heads, 0..hd / 2, 1..2]);
                    let rotated = Tensor::cat(vec![x2.neg(), x1], 3).reshape([n, heads, hd]);
                    t * cos.clone() + rotated * sin.clone()
                };
                let q = rope(l.q.forward(hn.clone())).swap_dims(0, 1);
                let kt = rope(l.k.forward(hn.clone()))
                    .swap_dims(0, 1)
                    .swap_dims(1, 2);
                let v = l.v.forward(hn).reshape([n, heads, hd]).swap_dims(0, 1);
                let tile = (SCORE_BUDGET / (heads * n)).clamp(1, n);
                let mut outs = Vec::new();
                let mut i0 = 0;
                while i0 < n {
                    let tq = tile.min(n - i0);
                    let s = q
                        .clone()
                        .slice([0..heads, i0..i0 + tq, 0..hd])
                        .matmul(kt.clone())
                        .mul_scalar(scale);
                    let o = softmax(s, 2).matmul(v.clone());
                    outs.push(o.swap_dims(0, 1).reshape([tq, h]));
                    i0 += tq;
                }
                let attn = if outs.len() == 1 {
                    outs.pop().unwrap()
                } else {
                    Tensor::cat(outs, 0)
                };
                x = x + l.ls1.clone() * l.o.forward(attn);
                let m = l.fc2.forward(gelu(l.fc1.forward(ref_layer_norm(
                    x.clone(),
                    &l.ln2.0,
                    &l.ln2.1,
                    d.eps,
                ))));
                x = x + l.ls2.clone() * m;
            }
            let tokens = image.tokens();
            let patches = x.slice([1..n, 0..h]).reshape([tokens, d.merged() * h]);
            linear_bf16(gelu(linear_bf16(patches, &self.proj_in)), &self.proj_out)
        }
    }

    fn make_image(g: Geometry, width: usize, height: usize) -> ImageTokens {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                rgb.push(if x < width / 2 { 224 } else { 24 });
                rgb.push((y % 181) as u8);
                rgb.push(((x + y) % 113) as u8);
            }
        }
        preprocess(
            g,
            Raster {
                width,
                height,
                pixels: Pixels::Rgb8(&rgb),
            },
        )
        .expect("preprocess")
    }

    fn release_vision_cfg(layers: usize) -> Inkling2VisionConfig {
        Inkling2VisionConfig {
            model_type: None,
            temporal_patch_size: 1,
            hidden_size: 1024,
            num_hidden_layers: layers,
            num_attention_heads: 16,
            mlp_ratio: 4.0,
            native_patch_size: 20,
            adapter_merge_size: 2,
            posemb_grid_size: 32,
            layer_norm_eps: 1e-5,
            projection_hidden_dim: 4096,
            text_hidden_size: 2304,
            projector_bias: false,
        }
    }

    fn stats(a: &[f32], b: &[f32]) -> (f32, f64) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f32;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite());
            max_abs = max_abs.max((x - y).abs());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        (max_abs, cos)
    }

    #[test]
    fn fused_vision_matches_reference_release_shapes() {
        let dev = Dev::default();
        let cfg = release_vision_cfg(3);
        let w = build_synthetic_weights(&cfg);
        let tower = VisionTower::bind(&w, &cfg, &dev).expect("bind fused");
        let ref_tower = ReferenceVisionTower::bind(&w, &cfg, &dev);
        let g = tower.dims().geometry;

        // Test 1-token (n=5), tile boundary (n=65 -> 16 tokens = 160x160), and 320x200 (n=161).
        for (width, height) in [(40, 40), (160, 160), (320, 200)] {
            let im = make_image(g, width, height);
            let got = tower.forward(&im).expect("fused forward");
            let expected: Vec<f32> = ref_tower
                .forward_device(&im, cfg.num_hidden_layers)
                .into_data()
                .convert::<f32>()
                .to_vec()
                .expect("ref vec");
            let (max_abs, cos) = stats(&got.values, &expected);
            eprintln!(
                "vision parity {width}x{height} (n={}): max_abs={max_abs:.6} cos={cos:.8}",
                1 + im.tokens() * 4
            );
            assert!(cos > 0.9999, "{width}x{height}: cos={cos} too low");
            assert!(
                max_abs < 0.05,
                "{width}x{height}: max_abs={max_abs} too large"
            );
        }

        // Also test layers=0 sequence path.
        let im = make_image(g, 80, 80);
        let seq0: Vec<f32> = tower
            .sequence(&im, 0)
            .expect("seq0")
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        assert_eq!(seq0.len(), (1 + im.tokens() * 4) * cfg.hidden_size);
        assert!(seq0.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fused_vision_small_head_fallback_matches_reference() {
        let dev = Dev::default();
        let cfg = Inkling2VisionConfig {
            model_type: None,
            temporal_patch_size: 1,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4, // head_dim = 8 < 16 -> fallback path
            mlp_ratio: 2.0,
            native_patch_size: 4,
            adapter_merge_size: 2,
            posemb_grid_size: 4,
            layer_norm_eps: 1e-5,
            projection_hidden_dim: 64,
            text_hidden_size: 48,
            projector_bias: false,
        };
        let w = build_synthetic_weights(&cfg);
        let tower = VisionTower::bind(&w, &cfg, &dev).expect("bind fallback");
        let ref_tower = ReferenceVisionTower::bind(&w, &cfg, &dev);
        let im = make_image(tower.dims().geometry, 16, 16);
        let got = tower.forward(&im).expect("forward fallback");
        let expected: Vec<f32> = ref_tower
            .forward_device(&im, cfg.num_hidden_layers)
            .into_data()
            .convert::<f32>()
            .to_vec()
            .expect("ref vec");
        let (max_abs, cos) = stats(&got.values, &expected);
        eprintln!("vision fallback head_dim=8 parity: max_abs={max_abs:.6} cos={cos:.8}");
        assert!(cos > 0.9999, "fallback cos={cos}");
        assert!(max_abs < 0.05, "fallback max_abs={max_abs}");
    }

    #[test]
    #[ignore]
    fn vision_tower_bench_all_resolutions() {
        let dev = Dev::default();
        let cfg = release_vision_cfg(23);
        let w = build_synthetic_weights(&cfg);
        let tower = VisionTower::bind(&w, &cfg, &dev).expect("bind fused");
        let ref_tower = ReferenceVisionTower::bind(&w, &cfg, &dev);
        let g = tower.dims().geometry;
        let sync = || <Bk as burn::tensor::backend::Backend>::sync(&dev).expect("sync");

        for (label, width, height) in [
            ("320x200", 320, 200),
            ("480x280_crop", 480, 280),
            ("640x360", 640, 360),
            ("1280x720", 1280, 720),
        ] {
            let im = make_image(g, width, height);
            // Parity check first
            let got = tower.forward(&im).expect("fused");
            let expected: Vec<f32> = ref_tower
                .forward_device(&im, 23)
                .into_data()
                .convert::<f32>()
                .to_vec()
                .unwrap();
            let (max_abs, cos) = stats(&got.values, &expected);

            let mut ref_ms = Vec::new();
            let mut fused_dev_ms = Vec::new();
            let mut fused_host_ms = Vec::new();
            let reps = if width >= 1280 { 4 } else { 8 };
            for r in 0..=reps {
                sync();
                let t0 = Instant::now();
                let _ = ref_tower.forward_device(&im, 23);
                sync();
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if r > 0 {
                    ref_ms.push(dt);
                }

                sync();
                let t0 = Instant::now();
                let _ = tower.forward_device(&im).unwrap();
                sync();
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if r > 0 {
                    fused_dev_ms.push(dt);
                }

                sync();
                let t0 = Instant::now();
                let _ = tower.forward(&im).unwrap();
                sync();
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if r > 0 {
                    fused_host_ms.push(dt);
                }
            }
            ref_ms.sort_by(f64::total_cmp);
            fused_dev_ms.sort_by(f64::total_cmp);
            fused_host_ms.sort_by(f64::total_cmp);
            let rm = ref_ms[ref_ms.len() / 2];
            let fm = fused_dev_ms[fused_dev_ms.len() / 2];
            let fhm = fused_host_ms[fused_host_ms.len() / 2];
            eprintln!(
                "BENCH {label:12} (n={:4}): ref={rm:7.2} ms  fused_dev={fm:6.2} ms ({:.2}x)  fused_host={fhm:6.2} ms ({:.2}x)  cos={cos:.7} max_abs={max_abs:.5}",
                1 + im.tokens() * 4,
                rm / fm,
                rm / fhm,
            );
        }
    }
}
