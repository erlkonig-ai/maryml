//! Row-local kernels for Mini's small per-row chains: one launch each where
//! the Burn composition launched one kernel per elementwise or reduction op.
//!
//! A decode step runs about forty-five layer visits, and each visit's clips,
//! norms and block attention were five to sixteen Burn launches apiece over a
//! few kilobytes. The work is tiny; the launches were the cost (the
//! 2026-11-23 profile: about 10,900 kernels per decode token, the GPU 54%
//! busy). Each kernel here is one plane per row: a strided pass for the row's
//! reduction(s), `plane_sum`, then a strided pass that writes. No stage waits
//! on another cube, so this changes launch count and grid, not the number of
//! dependent device stages.
//!
//! The arithmetic is the Burn composition's, in the same order per element;
//! the reductions are a plane tree instead of Burn's, so the last bits differ.
//! Each entry point takes f32 inputs (a strided view is made contiguous first)
//! within its shape limits and returns `None` otherwise; the caller then runs
//! the Burn composition.

use burn::tensor::{DType, Tensor};
use cubecl::e4m3;
use cubecl::ir::MatrixIdent;
use cubecl::prelude::*;
use cubecl::server::Handle;
use half::bf16;

use crate::models::inkling::fp4quant::{e2m1_bits, recip_or_zero};
use crate::models::inkling::seam::{Bk, client_of, handle_of_any, tensor_of, tensor_of_dt};

const PLANE: u32 = 32;

/// Choose `(planes, steps)` for a 1-pass `Vector<f32, Const<4>>` row kernel
/// covering `d_vec = d / 4` vec4s with `steps <= 4` register slots per thread.
/// For Mini's `H = 2304` (`d_vec = 576`), returns `(9, 2)` with zero tail.
fn choose_vec4_planes(d_vec: usize) -> Option<(usize, usize)> {
    if d_vec == 0 {
        return None;
    }
    for planes in [9usize, 8, 6, 4] {
        let width = 32 * planes;
        if d_vec % width == 0 && d_vec / width <= 4 {
            return Some((planes, d_vec / width));
        }
    }
    let planes = 8usize;
    let steps = d_vec.div_ceil(32 * planes);
    (steps <= 4).then_some((planes, steps))
}

#[cube]
fn vec4_sum_sq(v: Vector<f32, Const<4>>) -> f32 {
    let sq = v * v;
    sq[0] + sq[1] + sq[2] + sq[3]
}

#[cube]
fn vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    let p = a * b;
    p[0] + p[1] + p[2] + p[3]
}

/// The most block states [`block_attention`] reads besides the partial one.
pub const MAX_BLOCKS: usize = 6;

/// `x * min(thr / (|x| + 1e-6), 1)` per row (`mode` 0); `x / sqrt(mean(x^2) + eps)`
/// (1); the same times `gain` (2).
#[cube(launch_unchecked)]
fn row_scale(
    x: &Array<f32>,
    gain: &Array<f32>,
    out: &mut Array<f32>,
    rows: u32,
    param: f32,
    #[comptime] d: u32,
    #[comptime] mode: u32,
) {
    let r = CUBE_POS_X;
    if r < rows {
        let l = UNIT_POS_PLANE;
        let base = r * d;
        let steps = comptime!(d.div_ceil(32));
        let mut ss = 0.0f32;
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < d {
                let v = x[(base + j) as usize];
                ss += v * v;
            }
        }
        let total = plane_sum(ss);
        let mut f = 1.0f32;
        if comptime!(mode == 0) {
            let norm = Sqrt::sqrt(total);
            f = param / (norm + 1e-6f32);
            if f > 1.0f32 {
                f = 1.0f32;
            }
        } else {
            f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(d) + param);
        }
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < d {
                let i = (base + j) as usize;
                if comptime!(mode == 2) {
                    out[i] = x[i] * f * gain[j as usize];
                } else {
                    out[i] = x[i] * f;
                }
            }
        }
    }
}

fn f32_handle<const D: usize>(x: Tensor<Bk, D>) -> Option<cubecl::server::Handle> {
    let (h, dt) = handle_of_any(x);
    (dt == burn::tensor::DType::F32).then_some(h)
}

fn launch_scale(
    x: Tensor<Bk, 2>,
    gain: Option<Tensor<Bk, 1>>,
    param: f32,
    mode: u32,
) -> Tensor<Bk, 2> {
    let [rows, d] = x.dims();
    let client = client_of(&x);
    let dev = x.device();
    let xh = f32_handle(x).expect("row kernels take f32");
    let gh = match gain {
        Some(g) => f32_handle(g).expect("row kernels take an f32 gain"),
        None => xh.clone(),
    };
    let out = client.empty(rows * d * 4);
    if rows > 0 {
        unsafe {
            row_scale::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d(rows as u32),
                CubeDim::new_1d(PLANE),
                ArrayArg::from_raw_parts(xh, rows * d),
                ArrayArg::from_raw_parts(gh, if mode == 2 { d } else { rows * d }),
                ArrayArg::from_raw_parts(out.clone(), rows * d),
                rows as u32,
                param,
                d as u32,
                mode,
            );
        }
    }
    tensor_of(client, dev, out, rows, d)
}

fn is_f32<const D: usize>(x: &Tensor<Bk, D>) -> bool {
    x.dtype() == burn::tensor::DType::F32
}

// The entry points' operand contracts, checked on the dimensions before
// anything reaches the device: the kernels index raw arrays, so a mismatch
// would read or write past an operand instead of failing. A mismatch is a
// caller's bug and panics; a dtype or size the kernels do not cover is not,
// and returns `None` for the Burn path.

fn check_gain(x: [usize; 2], gain: [usize; 1]) {
    assert_eq!(
        gain[0], x[1],
        "row kernels: rms_norm gain is {gain:?}, x is {x:?}"
    );
}

fn check_block_attention(query: [usize; 1], blocks: &[[usize; 2]], partial: [usize; 2]) {
    assert_eq!(
        query[0], partial[1],
        "row kernels: block attention query is {query:?}, partial is {partial:?}"
    );
    for b in blocks {
        assert_eq!(
            *b, partial,
            "row kernels: block attention block is {b:?}, partial is {partial:?}"
        );
    }
}

fn check_gate_input(hidden: [usize; 2], message: [usize; 2]) {
    assert_eq!(
        message, hidden,
        "row kernels: gate message is {message:?}, hidden is {hidden:?}"
    );
}

fn check_gate_output(fg: [usize; 2], hidden: [usize; 2], message: [usize; 2]) {
    assert_eq!(
        message, hidden,
        "row kernels: gate message is {message:?}, hidden is {hidden:?}"
    );
    assert_eq!(
        fg,
        [hidden[0], 2 * hidden[1]],
        "row kernels: gate fg is {fg:?}, hidden is {hidden:?}"
    );
}

fn check_read(normed: [usize; 3], queries: [usize; 3]) {
    assert_eq!(
        queries,
        [1, 4, normed[2]],
        "row kernels: message queries are {queries:?}, normed is {normed:?}"
    );
}

fn check_devices(devs: &[Dev]) {
    assert!(
        devs.windows(2).all(|w| w[0] == w[1]),
        "row kernels: operands on different devices: {devs:?}"
    );
}

type Dev = burn::backend::cuda::CudaDevice;

/// [`super::sliding::l2_clip`] over the last axis, one launch.
pub fn l2_clip(x: Tensor<Bk, 3>, thr: f32) -> Option<Tensor<Bk, 3>> {
    if !is_f32(&x) {
        return None;
    }
    let [a, b, d] = x.dims();
    Some(launch_scale(x.reshape([a * b, d]), None, thr, 0).reshape([a, b, d]))
}

/// [`super::sliding::unit_rms`] over the last axis, one launch.
pub fn unit_rms(x: Tensor<Bk, 3>, eps: f64) -> Option<Tensor<Bk, 3>> {
    if !is_f32(&x) {
        return None;
    }
    let [a, b, d] = x.dims();
    Some(launch_scale(x.reshape([a * b, d]), None, eps as f32, 1).reshape([a, b, d]))
}

/// `x / sqrt(mean(x^2) + eps) * gain` per row, writing BF16 directly.
#[cube(launch_unchecked)]
fn row_scale_bf16(
    x: &Array<f32>,
    gain: &Array<f32>,
    out: &mut Array<bf16>,
    rows: u32,
    eps: f32,
    #[comptime] d: u32,
) {
    let r = CUBE_POS_X;
    if r < rows {
        let l = UNIT_POS_PLANE;
        let base = r * d;
        let steps = comptime!(d.div_ceil(32));
        let mut ss = 0.0f32;
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < d {
                let v = x[(base + j) as usize];
                ss += v * v;
            }
        }
        let total = plane_sum(ss);
        let f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(d) + eps);
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < d {
                let i = (base + j) as usize;
                out[i] = bf16::cast_from(x[i] * f * gain[j as usize]);
            }
        }
    }
}

/// 1-pass `Vector<f32, Const<4>>` weighted RMSNorm -> BF16 (buffers `steps`
/// vec4s per thread in registers, eliminating the second DRAM read of `x`).
#[cube(launch_unchecked)]
fn row_scale_bf16_vec4(
    x: &Array<Vector<f32, Const<4>>>,
    gain: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<bf16, Const<4>>>,
    rows: usize,
    eps: f32,
    #[comptime] d_vec: usize,
    #[comptime] planes: usize,
    #[comptime] steps: usize,
) {
    let r = CUBE_POS_X as usize;
    let l = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let tid = plane * 32usize + l;
    let threads = comptime!(32usize * planes);
    let inv_d = comptime!(1.0f32 / (d_vec * 4usize) as f32);
    let mut part_ss = SharedMemory::<f32>::new(planes);
    let mut vals = Array::<Vector<f32, Const<4>>>::new(steps);
    let live = r < rows;
    let base = r * d_vec;
    let mut ss = 0.0f32;
    if live {
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d_vec {
                let v = x[base + j];
                vals[t] = v;
                ss += vec4_sum_sq(v);
            }
        }
    }
    let ps = plane_sum(ss);
    if l == 0usize {
        part_ss[plane] = ps;
    }
    sync_cube();
    if live {
        let mut total = 0.0f32;
        #[unroll]
        for k in 0..planes {
            total += part_ss[k];
        }
        let inv = Vector::<f32, Const<4>>::cast_from(1.0f32 / Sqrt::sqrt(total * inv_d + eps));
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d_vec {
                let v = vals[t] * inv * gain[j];
                out[base + j] = Vector::<bf16, Const<4>>::cast_from(v);
            }
        }
    }
}

/// `rms_norm` with a gain, one launch.
pub fn rms_norm(x: Tensor<Bk, 2>, gain: Tensor<Bk, 1>, eps: f64) -> Option<Tensor<Bk, 2>> {
    check_gain(x.dims(), gain.dims());
    check_devices(&[x.device(), gain.device()]);
    if !is_f32(&x) || !is_f32(&gain) {
        return None;
    }
    Some(launch_scale(x, Some(gain), eps as f32, 2))
}

/// `rms_norm` with a gain, writing `DType::BF16` directly in one launch.
pub fn rms_norm_bf16(x: Tensor<Bk, 2>, gain: Tensor<Bk, 1>, eps: f64) -> Option<Tensor<Bk, 2>> {
    check_gain(x.dims(), gain.dims());
    check_devices(&[x.device(), gain.device()]);
    if !is_f32(&x) || !is_f32(&gain) {
        return None;
    }
    let [rows, d] = x.dims();
    let client = client_of(&x);
    let dev = x.device();
    let xh = f32_handle(x).expect("row kernels take f32");
    let gh = f32_handle(gain).expect("row kernels take an f32 gain");
    let out = client.empty(rows * d * 2);
    if rows > 0 {
        if d % 4 == 0
            && let Some((planes, steps)) = choose_vec4_planes(d / 4)
        {
            let d_vec = d / 4;
            unsafe {
                row_scale_bf16_vec4::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_2d(PLANE, planes as u32),
                    ArrayArg::from_raw_parts(xh, rows * d_vec),
                    ArrayArg::from_raw_parts(gh, d_vec),
                    ArrayArg::from_raw_parts(out.clone(), rows * d_vec),
                    rows,
                    eps as f32,
                    d_vec,
                    planes,
                    steps,
                );
            }
        } else {
            unsafe {
                row_scale_bf16::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_1d(PLANE),
                    ArrayArg::from_raw_parts(xh, rows * d),
                    ArrayArg::from_raw_parts(gh, d),
                    ArrayArg::from_raw_parts(out.clone(), rows * d),
                    rows as u32,
                    eps as f32,
                    d as u32,
                );
            }
        }
    }
    Some(tensor_of_dt(client, dev, out, rows, d, DType::BF16))
}

/// State `s` of a row's `[b0.., p]` at element `i`: block `s` below `n`, the
/// partial state at `n`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn pick(
    b0: &Array<f32>,
    b1: &Array<f32>,
    b2: &Array<f32>,
    b3: &Array<f32>,
    b4: &Array<f32>,
    b5: &Array<f32>,
    p: &Array<f32>,
    s: u32,
    n: u32,
    i: usize,
) -> f32 {
    let mut v = 0.0f32;
    if s == n {
        v = p[i];
    } else if s == 0u32 {
        v = b0[i];
    } else if s == 1u32 {
        v = b1[i];
    } else if s == 2u32 {
        v = b2[i];
    } else if s == 3u32 {
        v = b3[i];
    } else if s == 4u32 {
        v = b4[i];
    } else {
        v = b5[i];
    }
    v
}

/// Planes per row in [`block_attend`]: one plane walking seven 2304-wide
/// states left a decode row latency-bound (about 96 us a launch).
const BA_PLANES: u32 = 8;

/// Attention from one learned query over the unit-RMS-normed
/// `[b0.., partial]` states of a row, whose values are the same normed
/// states. `n` block arrays are read; the rest are bound to `p` and unused.
/// One cube of [`BA_PLANES`] planes per row: each plane reduces its strided
/// share, the planes' partial sums meet in shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn block_attend(
    b0: &Array<f32>,
    b1: &Array<f32>,
    b2: &Array<f32>,
    b3: &Array<f32>,
    b4: &Array<f32>,
    b5: &Array<f32>,
    p: &Array<f32>,
    q: &Array<f32>,
    out: &mut Array<f32>,
    rows: u32,
    n: u32,
    #[comptime] d: u32,
) {
    let r = CUBE_POS_X;
    let l = UNIT_POS_X;
    let plane = UNIT_POS_Y;
    let tid = plane * 32u32 + l;
    let threads = comptime!(32 * BA_PLANES);
    let steps = comptime!(d.div_ceil(32 * BA_PLANES));
    let scale = comptime!(1.0f32 / (d as f32).sqrt());
    let slots = comptime!((MAX_BLOCKS as u32 + 1) * BA_PLANES);
    let mut part_ss = SharedMemory::<f32>::new(slots as usize);
    let mut part_dot = SharedMemory::<f32>::new(slots as usize);
    let live = r < rows;
    let base = r * d;
    for s in 0..n + 1u32 {
        let mut ss = 0.0f32;
        let mut dot = 0.0f32;
        if live {
            for t in 0..steps {
                let j = tid + t * threads;
                if j < d {
                    let v = pick(b0, b1, b2, b3, b4, b5, p, s, n, (base + j) as usize);
                    ss += v * v;
                    dot += v * q[j as usize];
                }
            }
        }
        let a = plane_sum(ss);
        let b = plane_sum(dot);
        if l == 0u32 {
            part_ss[(s * BA_PLANES + plane) as usize] = a;
            part_dot[(s * BA_PLANES + plane) as usize] = b;
        }
    }
    sync_cube();
    if live {
        let mut w = Array::<f32>::new(comptime!(MAX_BLOCKS + 1));
        let mut logit = Array::<f32>::new(comptime!(MAX_BLOCKS + 1));
        let mut mx = f32::new(-3.0e38);
        for s in 0..n + 1u32 {
            let mut ss = 0.0f32;
            let mut dot = 0.0f32;
            #[unroll]
            for k in 0..BA_PLANES {
                ss += part_ss[(s * BA_PLANES + k) as usize];
                dot += part_dot[(s * BA_PLANES + k) as usize];
            }
            let iv = 1.0f32 / Sqrt::sqrt(ss / f32::cast_from(d) + 1e-6f32);
            let lg = dot * iv * scale;
            w[s as usize] = iv;
            logit[s as usize] = lg;
            if lg > mx {
                mx = lg;
            }
        }
        let mut sum = 0.0f32;
        for s in 0..n + 1u32 {
            let e = Exp::exp(logit[s as usize] - mx);
            logit[s as usize] = e;
            sum += e;
        }
        for s in 0..n + 1u32 {
            w[s as usize] = w[s as usize] * (logit[s as usize] / sum);
        }
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d {
                let i = (base + j) as usize;
                let mut acc = 0.0f32;
                for s in 0..n + 1u32 {
                    acc += pick(b0, b1, b2, b3, b4, b5, p, s, n, i) * w[s as usize];
                }
                out[i] = acc;
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn pick_vec4(
    b0: &Array<Vector<f32, Const<4>>>,
    b1: &Array<Vector<f32, Const<4>>>,
    b2: &Array<Vector<f32, Const<4>>>,
    b3: &Array<Vector<f32, Const<4>>>,
    b4: &Array<Vector<f32, Const<4>>>,
    b5: &Array<Vector<f32, Const<4>>>,
    p: &Array<Vector<f32, Const<4>>>,
    #[comptime] s: usize,
    #[comptime] n_blocks: usize,
    i: usize,
) -> Vector<f32, Const<4>> {
    if comptime!(s + 1 == n_blocks) {
        p[i]
    } else if comptime!(s == 0) {
        b0[i]
    } else if comptime!(s == 1) {
        b1[i]
    } else if comptime!(s == 2) {
        b2[i]
    } else if comptime!(s == 3) {
        b3[i]
    } else if comptime!(s == 4) {
        b4[i]
    } else {
        b5[i]
    }
}

/// 1-pass `Vector<f32, Const<4>>` block attention: reads each `[b0..b5, p]`
/// block ONCE into registers (`Sequence`), eliminating the second DRAM pass
/// and runtime `pick` branching (`n_blocks = n + 1` is comptime in `1..=7`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn block_attend_vec4(
    b0: &Array<Vector<f32, Const<4>>>,
    b1: &Array<Vector<f32, Const<4>>>,
    b2: &Array<Vector<f32, Const<4>>>,
    b3: &Array<Vector<f32, Const<4>>>,
    b4: &Array<Vector<f32, Const<4>>>,
    b5: &Array<Vector<f32, Const<4>>>,
    p: &Array<Vector<f32, Const<4>>>,
    q: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<f32, Const<4>>>,
    rows: usize,
    #[comptime] d_vec: usize,
    #[comptime] n_blocks: usize,
    #[comptime] planes: usize,
    #[comptime] steps: usize,
) {
    let r = CUBE_POS_X as usize;
    let l = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let tid = plane * 32usize + l;
    let threads = comptime!(32usize * planes);
    let inv_d = comptime!(1.0f32 / (d_vec * 4usize) as f32);
    let scale = comptime!(1.0f32 / ((d_vec * 4usize) as f32).sqrt());
    let mut part_ss = SharedMemory::<f32>::new(comptime!(n_blocks * planes));
    let mut part_dot = SharedMemory::<f32>::new(comptime!(n_blocks * planes));
    let mut qs = Array::<Vector<f32, Const<4>>>::new(steps);
    let mut vals = Array::<Vector<f32, Const<4>>>::new(comptime!(n_blocks * steps));
    let live = r < rows;
    let base = r * d_vec;
    if live {
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d_vec {
                qs[t] = q[j];
            }
        }
    }
    #[unroll]
    for s in 0..n_blocks {
        let mut ss = 0.0f32;
        let mut dot = 0.0f32;
        if live {
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < d_vec {
                    let v = pick_vec4(b0, b1, b2, b3, b4, b5, p, s, n_blocks, base + j);
                    vals[s * steps + t] = v;
                    ss += vec4_sum_sq(v);
                    dot += vec4_dot(v, qs[t]);
                }
            }
        }
        let a = plane_sum(ss);
        let b = plane_sum(dot);
        if l == 0usize {
            part_ss[s * planes + plane] = a;
            part_dot[s * planes + plane] = b;
        }
    }
    sync_cube();
    if live {
        let mut w = Array::<f32>::new(n_blocks);
        let mut logit = Array::<f32>::new(n_blocks);
        let mut mx = f32::new(-3.0e38);
        #[unroll]
        for s in 0..n_blocks {
            let mut ss = 0.0f32;
            let mut dot = 0.0f32;
            #[unroll]
            for k in 0..planes {
                ss += part_ss[s * planes + k];
                dot += part_dot[s * planes + k];
            }
            let iv = 1.0f32 / Sqrt::sqrt(ss * inv_d + 1e-6f32);
            let lg = dot * iv * scale;
            w[s] = iv;
            logit[s] = lg;
            if lg > mx {
                mx = lg;
            }
        }
        let mut sum = 0.0f32;
        #[unroll]
        for s in 0..n_blocks {
            let e = Exp::exp(logit[s] - mx);
            logit[s] = e;
            sum += e;
        }
        let inv_sum = 1.0f32 / sum;
        #[unroll]
        for s in 0..n_blocks {
            w[s] = w[s] * (logit[s] * inv_sum);
        }
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d_vec {
                let mut acc = Vector::<f32, Const<4>>::cast_from(0.0f32);
                #[unroll]
                for s in 0..n_blocks {
                    acc += vals[s * steps + t] * Vector::<f32, Const<4>>::cast_from(w[s]);
                }
                out[base + j] = acc;
            }
        }
    }
}

/// Fused 3-query 1-pass `Vector<f32, Const<4>>` block attention for FullLayer
/// Q/K/V inputs: reads `[b0..b5, p]` ONCE for all three queries, computing
/// shared RMS norms and emitting `out0`, `out1`, `out2` straight from registers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn block_attend_triple_vec4(
    b0: &Array<Vector<f32, Const<4>>>,
    b1: &Array<Vector<f32, Const<4>>>,
    b2: &Array<Vector<f32, Const<4>>>,
    b3: &Array<Vector<f32, Const<4>>>,
    b4: &Array<Vector<f32, Const<4>>>,
    b5: &Array<Vector<f32, Const<4>>>,
    p: &Array<Vector<f32, Const<4>>>,
    q0: &Array<Vector<f32, Const<4>>>,
    q1: &Array<Vector<f32, Const<4>>>,
    q2: &Array<Vector<f32, Const<4>>>,
    out0: &mut Array<Vector<f32, Const<4>>>,
    out1: &mut Array<Vector<f32, Const<4>>>,
    out2: &mut Array<Vector<f32, Const<4>>>,
    rows: usize,
    #[comptime] d_vec: usize,
    #[comptime] n_blocks: usize,
    #[comptime] planes: usize,
    #[comptime] steps: usize,
) {
    let r = CUBE_POS_X as usize;
    let l = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let tid = plane * 32usize + l;
    let threads = comptime!(32usize * planes);
    let inv_d = comptime!(1.0f32 / (d_vec * 4usize) as f32);
    let scale = comptime!(1.0f32 / ((d_vec * 4usize) as f32).sqrt());
    let mut part_ss = SharedMemory::<f32>::new(comptime!(n_blocks * planes));
    let mut part_d0 = SharedMemory::<f32>::new(comptime!(n_blocks * planes));
    let mut part_d1 = SharedMemory::<f32>::new(comptime!(n_blocks * planes));
    let mut part_d2 = SharedMemory::<f32>::new(comptime!(n_blocks * planes));
    let mut qv0 = Array::<Vector<f32, Const<4>>>::new(steps);
    let mut qv1 = Array::<Vector<f32, Const<4>>>::new(steps);
    let mut qv2 = Array::<Vector<f32, Const<4>>>::new(steps);
    let mut vals = Array::<Vector<f32, Const<4>>>::new(comptime!(n_blocks * steps));
    let live = r < rows;
    let base = r * d_vec;
    if live {
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d_vec {
                qv0[t] = q0[j];
                qv1[t] = q1[j];
                qv2[t] = q2[j];
            }
        }
    }
    #[unroll]
    for s in 0..n_blocks {
        let mut ss = 0.0f32;
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        if live {
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < d_vec {
                    let v = pick_vec4(b0, b1, b2, b3, b4, b5, p, s, n_blocks, base + j);
                    vals[s * steps + t] = v;
                    ss += vec4_sum_sq(v);
                    d0 += vec4_dot(v, qv0[t]);
                    d1 += vec4_dot(v, qv1[t]);
                    d2 += vec4_dot(v, qv2[t]);
                }
            }
        }
        let a = plane_sum(ss);
        let p0 = plane_sum(d0);
        let p1 = plane_sum(d1);
        let p2 = plane_sum(d2);
        if l == 0usize {
            let slot = s * planes + plane;
            part_ss[slot] = a;
            part_d0[slot] = p0;
            part_d1[slot] = p1;
            part_d2[slot] = p2;
        }
    }
    sync_cube();
    if live {
        let mut ivs = Array::<f32>::new(n_blocks);
        let mut w0 = Array::<f32>::new(n_blocks);
        let mut w1 = Array::<f32>::new(n_blocks);
        let mut w2 = Array::<f32>::new(n_blocks);
        let mut mx0 = f32::new(-3.0e38);
        let mut mx1 = f32::new(-3.0e38);
        let mut mx2 = f32::new(-3.0e38);
        #[unroll]
        for s in 0..n_blocks {
            let mut ss = 0.0f32;
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            #[unroll]
            for k in 0..planes {
                let slot = s * planes + k;
                ss += part_ss[slot];
                d0 += part_d0[slot];
                d1 += part_d1[slot];
                d2 += part_d2[slot];
            }
            let iv = 1.0f32 / Sqrt::sqrt(ss * inv_d + 1e-6f32);
            ivs[s] = iv;
            let l0 = d0 * iv * scale;
            let l1 = d1 * iv * scale;
            let l2 = d2 * iv * scale;
            w0[s] = l0;
            w1[s] = l1;
            w2[s] = l2;
            if l0 > mx0 {
                mx0 = l0;
            }
            if l1 > mx1 {
                mx1 = l1;
            }
            if l2 > mx2 {
                mx2 = l2;
            }
        }
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        #[unroll]
        for s in 0..n_blocks {
            let e0 = Exp::exp(w0[s] - mx0);
            let e1 = Exp::exp(w1[s] - mx1);
            let e2 = Exp::exp(w2[s] - mx2);
            w0[s] = e0;
            w1[s] = e1;
            w2[s] = e2;
            s0 += e0;
            s1 += e1;
            s2 += e2;
        }
        let inv0 = 1.0f32 / s0;
        let inv1 = 1.0f32 / s1;
        let inv2 = 1.0f32 / s2;
        #[unroll]
        for s in 0..n_blocks {
            let iv = ivs[s];
            w0[s] = iv * (w0[s] * inv0);
            w1[s] = iv * (w1[s] * inv1);
            w2[s] = iv * (w2[s] * inv2);
        }
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < d_vec {
                let mut a0 = Vector::<f32, Const<4>>::cast_from(0.0f32);
                let mut a1 = Vector::<f32, Const<4>>::cast_from(0.0f32);
                let mut a2 = Vector::<f32, Const<4>>::cast_from(0.0f32);
                #[unroll]
                for s in 0..n_blocks {
                    let v = vals[s * steps + t];
                    a0 += v * Vector::<f32, Const<4>>::cast_from(w0[s]);
                    a1 += v * Vector::<f32, Const<4>>::cast_from(w1[s]);
                    a2 += v * Vector::<f32, Const<4>>::cast_from(w2[s]);
                }
                out0[base + j] = a0;
                out1[base + j] = a1;
                out2[base + j] = a2;
            }
        }
    }
}

/// [`super::sliding::block_attention`] in one launch, with no concatenation:
/// each block state is read where it is.
pub fn block_attention(
    query: Tensor<Bk, 1>,
    blocks: &[Tensor<Bk, 2>],
    partial: Tensor<Bk, 2>,
) -> Option<Tensor<Bk, 2>> {
    let dims: Vec<[usize; 2]> = blocks.iter().map(|b| b.dims()).collect();
    check_block_attention(query.dims(), &dims, partial.dims());
    let mut devs: Vec<Dev> = blocks.iter().map(|b| b.device()).collect();
    devs.extend([query.device(), partial.device()]);
    check_devices(&devs);
    if blocks.len() > MAX_BLOCKS
        || !is_f32(&partial)
        || !is_f32(&query)
        || blocks.iter().any(|b| !is_f32(b))
    {
        return None;
    }
    let [rows, d] = partial.dims();
    let client = client_of(&partial);
    let dev = partial.device();
    let n = blocks.len();
    let ph = f32_handle(partial).expect("f32");
    let qh = f32_handle(query).expect("f32");
    let bh: Vec<_> = (0..MAX_BLOCKS)
        .map(|i| match blocks.get(i) {
            Some(b) => f32_handle(b.clone()).expect("f32"),
            None => ph.clone(),
        })
        .collect();
    let out = client.empty(rows * d * 4);
    let len = rows * d;
    if rows > 0 {
        if d % 4 == 0
            && let Some((planes, steps)) = choose_vec4_planes(d / 4)
            && (n + 1) * steps <= 16
        {
            let d_vec = d / 4;
            let len_v = rows * d_vec;
            unsafe {
                block_attend_vec4::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_2d(PLANE, planes as u32),
                    ArrayArg::from_raw_parts(bh[0].clone(), len_v),
                    ArrayArg::from_raw_parts(bh[1].clone(), len_v),
                    ArrayArg::from_raw_parts(bh[2].clone(), len_v),
                    ArrayArg::from_raw_parts(bh[3].clone(), len_v),
                    ArrayArg::from_raw_parts(bh[4].clone(), len_v),
                    ArrayArg::from_raw_parts(bh[5].clone(), len_v),
                    ArrayArg::from_raw_parts(ph, len_v),
                    ArrayArg::from_raw_parts(qh, d_vec),
                    ArrayArg::from_raw_parts(out.clone(), len_v),
                    rows,
                    d_vec,
                    n + 1,
                    planes,
                    steps,
                );
            }
        } else {
            unsafe {
                block_attend::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_2d(PLANE, BA_PLANES),
                    ArrayArg::from_raw_parts(bh[0].clone(), len),
                    ArrayArg::from_raw_parts(bh[1].clone(), len),
                    ArrayArg::from_raw_parts(bh[2].clone(), len),
                    ArrayArg::from_raw_parts(bh[3].clone(), len),
                    ArrayArg::from_raw_parts(bh[4].clone(), len),
                    ArrayArg::from_raw_parts(bh[5].clone(), len),
                    ArrayArg::from_raw_parts(ph, len),
                    ArrayArg::from_raw_parts(qh, d),
                    ArrayArg::from_raw_parts(out.clone(), len),
                    rows as u32,
                    n as u32,
                    d as u32,
                );
            }
        }
    }
    Some(tensor_of(client, dev, out, rows, d))
}

/// Three [`block_attention`] queries over the same `[blocks.., partial]` in a
/// single 1-pass launch (used by `FullLayer` for Q/K/V inputs).
pub fn block_attention_triple(
    queries: &[Tensor<Bk, 1>; 3],
    blocks: &[Tensor<Bk, 2>],
    partial: Tensor<Bk, 2>,
) -> Option<[Tensor<Bk, 2>; 3]> {
    let dims: Vec<[usize; 2]> = blocks.iter().map(|b| b.dims()).collect();
    for q in queries {
        check_block_attention(q.dims(), &dims, partial.dims());
    }
    let mut devs: Vec<Dev> = blocks.iter().map(|b| b.device()).collect();
    devs.push(partial.device());
    devs.extend(queries.iter().map(|q| q.device()));
    check_devices(&devs);
    let [rows, d] = partial.dims();
    let n = blocks.len();
    if n > MAX_BLOCKS
        || d % 4 != 0
        || !is_f32(&partial)
        || queries.iter().any(|q| !is_f32(q))
        || blocks.iter().any(|b| !is_f32(b))
    {
        return None;
    }
    let (planes, steps) = choose_vec4_planes(d / 4)?;
    if (n + 1) * steps > 16 {
        return None;
    }
    let client = client_of(&partial);
    let dev = partial.device();
    let ph = f32_handle(partial).expect("f32");
    let qh: Vec<_> = queries
        .iter()
        .map(|q| f32_handle(q.clone()).expect("f32"))
        .collect();
    let bh: Vec<_> = (0..MAX_BLOCKS)
        .map(|i| match blocks.get(i) {
            Some(b) => f32_handle(b.clone()).expect("f32"),
            None => ph.clone(),
        })
        .collect();
    let out0 = client.empty(rows * d * 4);
    let out1 = client.empty(rows * d * 4);
    let out2 = client.empty(rows * d * 4);
    if rows > 0 {
        let d_vec = d / 4;
        let len_v = rows * d_vec;
        unsafe {
            block_attend_triple_vec4::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d(rows as u32),
                CubeDim::new_2d(PLANE, planes as u32),
                ArrayArg::from_raw_parts(bh[0].clone(), len_v),
                ArrayArg::from_raw_parts(bh[1].clone(), len_v),
                ArrayArg::from_raw_parts(bh[2].clone(), len_v),
                ArrayArg::from_raw_parts(bh[3].clone(), len_v),
                ArrayArg::from_raw_parts(bh[4].clone(), len_v),
                ArrayArg::from_raw_parts(bh[5].clone(), len_v),
                ArrayArg::from_raw_parts(ph, len_v),
                ArrayArg::from_raw_parts(qh[0].clone(), d_vec),
                ArrayArg::from_raw_parts(qh[1].clone(), d_vec),
                ArrayArg::from_raw_parts(qh[2].clone(), d_vec),
                ArrayArg::from_raw_parts(out0.clone(), len_v),
                ArrayArg::from_raw_parts(out1.clone(), len_v),
                ArrayArg::from_raw_parts(out2.clone(), len_v),
                rows,
                d_vec,
                n + 1,
                planes,
                steps,
            );
        }
    }
    Some([
        tensor_of(client.clone(), dev.clone(), out0, rows, d),
        tensor_of(client.clone(), dev.clone(), out1, rows, d),
        tensor_of(client, dev, out2, rows, d),
    ])
}

/// A message gate's input: `[rms(hidden), rms(message)]` per row, `[rows, 2H]`,
/// reading `ms` at `(r * ms_streams + stream) * h + j`, rounded to bf16 when
/// `round` and written as `O` (`f32` or `bf16`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_in<O: Float>(
    hs: &Array<f32>,
    ms: &Array<f32>,
    out: &mut Array<O>,
    rows: u32,
    stream: u32,
    ms_streams: u32,
    eps: f32,
    #[comptime] h: u32,
    #[comptime] round: bool,
) {
    let r = CUBE_POS_X;
    if r < rows {
        let l = UNIT_POS_PLANE;
        let steps = comptime!(h.div_ceil(32));
        let ms_base = (r * ms_streams + stream) * h;
        let mut sh = 0.0f32;
        let mut sm = 0.0f32;
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < h {
                let a = hs[(r * h + j) as usize];
                let b = ms[(ms_base + j) as usize];
                sh += a * a;
                sm += b * b;
            }
        }
        let ih = 1.0f32 / Sqrt::sqrt(plane_sum(sh) / f32::cast_from(h) + eps);
        let im = 1.0f32 / Sqrt::sqrt(plane_sum(sm) / f32::cast_from(h) + eps);
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < h {
                let mut a = hs[(r * h + j) as usize] * ih;
                let mut b = ms[(ms_base + j) as usize] * im;
                if comptime!(round) {
                    a = f32::cast_from(bf16::cast_from(a));
                    b = f32::cast_from(bf16::cast_from(b));
                }
                out[(r * 2u32 * h + j) as usize] = O::cast_from(a);
                out[(r * 2u32 * h + h + j) as usize] = O::cast_from(b);
            }
        }
    }
}

/// Every value rounded to the nearest bf16, kept as f32.
#[cube(launch_unchecked)]
fn round_bf16(x: &Array<f32>, out: &mut Array<f32>, total: u32) {
    let p = ABSOLUTE_POS as u32;
    if p < total {
        out[p as usize] = f32::cast_from(bf16::cast_from(x[p as usize]));
    }
}

/// Cast f32 to bf16 in one launch.
#[cube(launch_unchecked)]
fn cast_bf16_kernel(x: &Array<f32>, out: &mut Array<bf16>, total: u32) {
    let p = ABSOLUTE_POS as u32;
    if p < total {
        out[p as usize] = bf16::cast_from(x[p as usize]);
    }
}

/// `(1 - tanh(f)) * hidden + tanh(g) * message` with `fg` `[rows, 2H]`
/// holding `f` then `g` per row, reading `ms` at `(r * ms_streams + stream) * h + c`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_out(
    fg: &Array<f32>,
    hs: &Array<f32>,
    ms: &Array<f32>,
    out: &mut Array<f32>,
    total: u32,
    stream: u32,
    ms_streams: u32,
    #[comptime] h: u32,
) {
    let p = ABSOLUTE_POS as u32;
    if p < total {
        let r = p / h;
        let c = p % h;
        let f = fg[(r * 2u32 * h + c) as usize];
        let g = fg[(r * 2u32 * h + h + c) as usize];
        let mv = ms[((r * ms_streams + stream) * h + c) as usize];
        out[p as usize] = (1.0f32 - Tanh::tanh(f)) * hs[p as usize] + Tanh::tanh(g) * mv;
    }
}

/// Fused `(1 - tanh(f)) * hidden + tanh(g) * message` followed immediately by
/// weighted RMSNorm into `DType::BF16`, reading `ms` strided out of `[t, 4, H]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_out_norm_bf16_kernel(
    fg: &Array<f32>,
    hs: &Array<f32>,
    ms: &Array<f32>,
    gain: &Array<f32>,
    out: &mut Array<bf16>,
    rows: u32,
    stream: u32,
    ms_streams: u32,
    eps: f32,
    #[comptime] h: u32,
) {
    let r = CUBE_POS_X;
    let l = UNIT_POS_X;
    let plane = UNIT_POS_Y;
    let tid = plane * 32u32 + l;
    let threads = comptime!(32 * BA_PLANES);
    let steps = comptime!(h.div_ceil(32 * BA_PLANES));
    let mut vals = SharedMemory::<f32>::new(comptime!(h as usize));
    let mut part_ss = SharedMemory::<f32>::new(comptime!(BA_PLANES as usize));
    let live = r < rows;
    let base = r * h;
    let fg_base = r * 2u32 * h;
    let ms_base = (r * ms_streams + stream) * h;
    let mut ss = 0.0f32;
    if live {
        for t in 0..steps {
            let j = tid + t * threads;
            if j < h {
                let f = fg[(fg_base + j) as usize];
                let g = fg[(fg_base + h + j) as usize];
                let v = (1.0f32 - Tanh::tanh(f)) * hs[(base + j) as usize]
                    + Tanh::tanh(g) * ms[(ms_base + j) as usize];
                vals[j as usize] = v;
                ss += v * v;
            }
        }
    }
    let ps = plane_sum(ss);
    if l == 0u32 {
        part_ss[plane as usize] = ps;
    }
    sync_cube();
    if live {
        let mut total = 0.0f32;
        #[unroll]
        for k in 0..BA_PLANES {
            total += part_ss[k as usize];
        }
        let inv = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(h) + eps);
        for t in 0..steps {
            let j = tid + t * threads;
            if j < h {
                out[(base + j) as usize] =
                    bf16::cast_from(vals[j as usize] * inv * gain[j as usize]);
            }
        }
    }
}

/// 1-pass `Vector<f32, Const<4>>` `gate_in`: reads `hs` and `ms` ONCE into
/// registers (`Sequence`) across `planes` warps per row and writes `Vector<O, Const<4>>`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_in_vec4<O: Scalar + Cast>(
    hs: &Array<Vector<f32, Const<4>>>,
    ms: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<O, Const<4>>>,
    rows: usize,
    stream: usize,
    ms_streams: usize,
    eps: f32,
    #[comptime] h_vec: usize,
    #[comptime] planes: usize,
    #[comptime] steps: usize,
    #[comptime] round: bool,
) {
    let r = CUBE_POS_X as usize;
    let l = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let tid = plane * 32usize + l;
    let threads = comptime!(32usize * planes);
    let inv_h = comptime!(1.0f32 / (h_vec * 4usize) as f32);
    let mut part_sh = SharedMemory::<f32>::new(planes);
    let mut part_sm = SharedMemory::<f32>::new(planes);
    let mut hvals = Array::<Vector<f32, Const<4>>>::new(steps);
    let mut mvals = Array::<Vector<f32, Const<4>>>::new(steps);
    let live = r < rows;
    let h_base = r * h_vec;
    let m_base = (r * ms_streams + stream) * h_vec;
    let mut sh = 0.0f32;
    let mut sm = 0.0f32;
    if live {
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < h_vec {
                let a = hs[h_base + j];
                let b = ms[m_base + j];
                hvals[t] = a;
                mvals[t] = b;
                sh += vec4_sum_sq(a);
                sm += vec4_sum_sq(b);
            }
        }
    }
    let psh = plane_sum(sh);
    let psm = plane_sum(sm);
    if l == 0usize {
        part_sh[plane] = psh;
        part_sm[plane] = psm;
    }
    sync_cube();
    if live {
        let mut th = 0.0f32;
        let mut tm = 0.0f32;
        #[unroll]
        for k in 0..planes {
            th += part_sh[k];
            tm += part_sm[k];
        }
        let ih = Vector::<f32, Const<4>>::cast_from(1.0f32 / Sqrt::sqrt(th * inv_h + eps));
        let im = Vector::<f32, Const<4>>::cast_from(1.0f32 / Sqrt::sqrt(tm * inv_h + eps));
        let o_base = r * 2usize * h_vec;
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < h_vec {
                let mut a = hvals[t] * ih;
                let mut b = mvals[t] * im;
                if comptime!(round) {
                    a = Vector::<f32, Const<4>>::cast_from(Vector::<bf16, Const<4>>::cast_from(a));
                    b = Vector::<f32, Const<4>>::cast_from(Vector::<bf16, Const<4>>::cast_from(b));
                }
                out[o_base + j] = Vector::<O, Const<4>>::cast_from(a);
                out[o_base + h_vec + j] = Vector::<O, Const<4>>::cast_from(b);
            }
        }
    }
}

const ELEMS: u32 = 256;

fn launch_gate_input(
    hidden: Tensor<Bk, 2>,
    ms_handle: Handle,
    ms_len: usize,
    stream: usize,
    ms_streams: usize,
    eps: f64,
    round: bool,
    bf16_out: bool,
) -> Tensor<Bk, 2> {
    let [rows, h] = hidden.dims();
    let client = client_of(&hidden);
    let dev = hidden.device();
    let hh = f32_handle(hidden).expect("f32");
    let elem_bytes = if bf16_out { 2 } else { 4 };
    let out = client.empty(rows * 2 * h * elem_bytes);
    if rows > 0 {
        if h % 4 == 0
            && let Some((planes, steps)) = choose_vec4_planes(h / 4)
        {
            let h_vec = h / 4;
            let ms_vec = ms_len / 4;
            if bf16_out {
                unsafe {
                    gate_in_vec4::launch_unchecked::<bf16, cubecl::cuda::CudaRuntime>(
                        &client,
                        CubeCount::new_1d(rows as u32),
                        CubeDim::new_2d(PLANE, planes as u32),
                        ArrayArg::from_raw_parts(hh, rows * h_vec),
                        ArrayArg::from_raw_parts(ms_handle, ms_vec),
                        ArrayArg::from_raw_parts(out.clone(), rows * 2 * h_vec),
                        rows,
                        stream,
                        ms_streams,
                        eps as f32,
                        h_vec,
                        planes,
                        steps,
                        false,
                    );
                }
            } else {
                unsafe {
                    gate_in_vec4::launch_unchecked::<f32, cubecl::cuda::CudaRuntime>(
                        &client,
                        CubeCount::new_1d(rows as u32),
                        CubeDim::new_2d(PLANE, planes as u32),
                        ArrayArg::from_raw_parts(hh, rows * h_vec),
                        ArrayArg::from_raw_parts(ms_handle, ms_vec),
                        ArrayArg::from_raw_parts(out.clone(), rows * 2 * h_vec),
                        rows,
                        stream,
                        ms_streams,
                        eps as f32,
                        h_vec,
                        planes,
                        steps,
                        round,
                    );
                }
            }
        } else if bf16_out {
            unsafe {
                gate_in::launch_unchecked::<bf16, cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_1d(PLANE),
                    ArrayArg::from_raw_parts(hh, rows * h),
                    ArrayArg::from_raw_parts(ms_handle, ms_len),
                    ArrayArg::from_raw_parts(out.clone(), rows * 2 * h),
                    rows as u32,
                    stream as u32,
                    ms_streams as u32,
                    eps as f32,
                    h as u32,
                    false,
                );
            }
        } else {
            unsafe {
                gate_in::launch_unchecked::<f32, cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(rows as u32),
                    CubeDim::new_1d(PLANE),
                    ArrayArg::from_raw_parts(hh, rows * h),
                    ArrayArg::from_raw_parts(ms_handle, ms_len),
                    ArrayArg::from_raw_parts(out.clone(), rows * 2 * h),
                    rows as u32,
                    stream as u32,
                    ms_streams as u32,
                    eps as f32,
                    h as u32,
                    round,
                );
            }
        }
    }
    tensor_of_dt(
        client,
        dev,
        out,
        rows,
        2 * h,
        if bf16_out { DType::BF16 } else { DType::F32 },
    )
}

/// [`super::messages::DeviceGate::apply`]'s input: `[rms(hidden), rms(message)]`,
/// `[t, 2H]`, bf16-rounded when `round`. One launch.
pub fn gate_input(
    hidden: Tensor<Bk, 2>,
    message: Tensor<Bk, 2>,
    eps: f64,
    round: bool,
) -> Option<Tensor<Bk, 2>> {
    check_gate_input(hidden.dims(), message.dims());
    check_devices(&[hidden.device(), message.device()]);
    if !is_f32(&hidden) || !is_f32(&message) {
        return None;
    }
    let [rows, h] = hidden.dims();
    let mh = f32_handle(message).expect("f32");
    Some(launch_gate_input(
        hidden,
        mh,
        rows * h,
        0,
        1,
        eps,
        round,
        false,
    ))
}

/// Like [`gate_input`], writing `DType::BF16` directly when `bf16_out` is set.
pub fn gate_input_typed(
    hidden: Tensor<Bk, 2>,
    message: Tensor<Bk, 2>,
    eps: f64,
    round: bool,
    bf16_out: bool,
) -> Option<Tensor<Bk, 2>> {
    check_gate_input(hidden.dims(), message.dims());
    check_devices(&[hidden.device(), message.device()]);
    if !is_f32(&hidden) || !is_f32(&message) {
        return None;
    }
    let [rows, h] = hidden.dims();
    let mh = f32_handle(message).expect("f32");
    Some(launch_gate_input(
        hidden,
        mh,
        rows * h,
        0,
        1,
        eps,
        round,
        bf16_out,
    ))
}

/// [`gate_input`] reading stream `stream` directly out of `[t, 4, H]`
/// `messages` with zero slice/copy, optionally writing `DType::BF16` directly.
pub fn gate_input_strided(
    hidden: Tensor<Bk, 2>,
    messages: &Tensor<Bk, 3>,
    stream: usize,
    eps: f64,
    round: bool,
    bf16_out: bool,
) -> Option<Tensor<Bk, 2>> {
    let [rows, h] = hidden.dims();
    let [mt, ms, mh] = messages.dims();
    assert_eq!(
        (mt, mh),
        (rows, h),
        "row kernels: gate messages are [{mt}, {ms}, {mh}], hidden is [{rows}, {h}]"
    );
    assert!(stream < ms, "row kernels: gate stream {stream} out of {ms}");
    check_devices(&[hidden.device(), messages.device()]);
    if !is_f32(&hidden) || !is_f32(messages) {
        return None;
    }
    let mh_handle = f32_handle(messages.clone()).expect("f32");
    Some(launch_gate_input(
        hidden,
        mh_handle,
        rows * ms * h,
        stream,
        ms,
        eps,
        round,
        bf16_out,
    ))
}

/// Cast `[rows, cols]` f32 to `DType::BF16` in one launch.
pub fn cast_to_bf16(x: Tensor<Bk, 2>) -> Option<Tensor<Bk, 2>> {
    if !is_f32(&x) {
        return None;
    }
    let [rows, c] = x.dims();
    let total = rows * c;
    let client = client_of(&x);
    let dev = x.device();
    let xh = f32_handle(x).expect("f32");
    let out = client.empty(total * 2);
    if total > 0 {
        unsafe {
            cast_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(xh, total),
                ArrayArg::from_raw_parts(out.clone(), total),
                total as u32,
            );
        }
    }
    Some(tensor_of_dt(client, dev, out, rows, c, DType::BF16))
}

/// Round to bf16, kept as f32, in one launch.
pub fn round_to_bf16(x: Tensor<Bk, 2>) -> Option<Tensor<Bk, 2>> {
    if !is_f32(&x) {
        return None;
    }
    let [rows, c] = x.dims();
    let total = rows * c;
    let client = client_of(&x);
    let dev = x.device();
    let xh = f32_handle(x).expect("f32");
    let out = client.empty(total * 4);
    if total > 0 {
        unsafe {
            round_bf16::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(xh, total),
                ArrayArg::from_raw_parts(out.clone(), total),
                total as u32,
            );
        }
    }
    Some(tensor_of(client, dev, out, rows, c))
}

/// [`super::messages::DeviceGate::apply`]'s output from the stacked forget
/// and gain pre-activations `fg` (`[t, 2H]`), in one launch.
pub fn gate_output(
    fg: Tensor<Bk, 2>,
    hidden: Tensor<Bk, 2>,
    message: Tensor<Bk, 2>,
) -> Option<Tensor<Bk, 2>> {
    check_gate_output(fg.dims(), hidden.dims(), message.dims());
    check_devices(&[fg.device(), hidden.device(), message.device()]);
    if !is_f32(&fg) || !is_f32(&hidden) || !is_f32(&message) {
        return None;
    }
    let [rows, h] = hidden.dims();
    let total = rows * h;
    let client = client_of(&hidden);
    let dev = hidden.device();
    let (fh, hh, mh) = (
        f32_handle(fg).expect("f32"),
        f32_handle(hidden).expect("f32"),
        f32_handle(message).expect("f32"),
    );
    let out = client.empty(total * 4);
    if total > 0 {
        unsafe {
            gate_out::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(fh, 2 * total),
                ArrayArg::from_raw_parts(hh, total),
                ArrayArg::from_raw_parts(mh, total),
                ArrayArg::from_raw_parts(out.clone(), total),
                total as u32,
                0u32,
                1u32,
                h as u32,
            );
        }
    }
    Some(tensor_of(client, dev, out, rows, h))
}

/// [`gate_output`] reading stream `stream` directly from `[t, 4, H]` `messages`.
pub fn gate_output_strided(
    fg: Tensor<Bk, 2>,
    hidden: Tensor<Bk, 2>,
    messages: &Tensor<Bk, 3>,
    stream: usize,
) -> Option<Tensor<Bk, 2>> {
    let [rows, h] = hidden.dims();
    let [mt, ms, mh] = messages.dims();
    assert_eq!(
        (mt, mh),
        (rows, h),
        "row kernels: gate messages are [{mt}, {ms}, {mh}], hidden is [{rows}, {h}]"
    );
    assert!(stream < ms, "row kernels: gate stream {stream} out of {ms}");
    assert_eq!(
        fg.dims(),
        [rows, 2 * h],
        "row kernels: gate fg is {:?}, hidden is [{rows}, {h}]",
        fg.dims()
    );
    check_devices(&[fg.device(), hidden.device(), messages.device()]);
    if !is_f32(&fg) || !is_f32(&hidden) || !is_f32(messages) {
        return None;
    }
    let total = rows * h;
    let client = client_of(&hidden);
    let dev = hidden.device();
    let (fh, hh, mh_handle) = (
        f32_handle(fg).expect("f32"),
        f32_handle(hidden).expect("f32"),
        f32_handle(messages.clone()).expect("f32"),
    );
    let out = client.empty(total * 4);
    if total > 0 {
        unsafe {
            gate_out::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(fh, 2 * total),
                ArrayArg::from_raw_parts(hh, total),
                ArrayArg::from_raw_parts(mh_handle, rows * ms * h),
                ArrayArg::from_raw_parts(out.clone(), total),
                total as u32,
                stream as u32,
                ms as u32,
                h as u32,
            );
        }
    }
    Some(tensor_of(client, dev, out, rows, h))
}

/// Fused low-rank `fg = d @ [W_f; W_g]^T` + `(1 - tanh(f)) * hs + tanh(g) * ms`
/// + weighted RMSNorm -> `DType::BF16`, never materializing the `[rows, 2H]` F32
/// `fg` tensor in DRAM. Processes `r_tile` rows per CTA so `fg_col` (`[2, rank, H]`
/// BF16) is loaded coalesced once per `r_tile` rows.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_fg_norm_bf16_vec4(
    d: &Array<bf16>,
    fg_col: &Array<Vector<bf16, Const<4>>>,
    hs: &Array<Vector<f32, Const<4>>>,
    ms: &Array<Vector<f32, Const<4>>>,
    gain: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<bf16, Const<4>>>,
    rows: usize,
    stream: usize,
    ms_streams: usize,
    eps: f32,
    #[comptime] h_vec: usize,
    #[comptime] rank: usize,
    #[comptime] planes: usize,
    #[comptime] steps: usize,
    #[comptime] r_tile: usize,
) {
    let row0 = CUBE_POS_X as usize * r_tile;
    let l = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let tid = plane * 32usize + l;
    let threads = comptime!(32usize * planes);
    let inv_h = comptime!(1.0f32 / (h_vec * 4usize) as f32);
    let mut d_smem = SharedMemory::<f32>::new(comptime!(r_tile * rank));
    let mut part_ss = SharedMemory::<f32>::new(comptime!(r_tile * planes));

    // Cooperatively load d[row0..row0+r_tile, 0..rank] into SMEM.
    let d_total = comptime!(r_tile * rank);
    let mut idx = tid;
    while idx < d_total {
        let rr = idx / rank;
        let kk = idx % rank;
        let gr = row0 + rr;
        let mut dv = 0.0f32;
        if gr < rows {
            dv = f32::cast_from(d[gr * rank + kk]);
        }
        d_smem[idx] = dv;
        idx += threads;
    }
    sync_cube();

    let mut acc = Array::<Vector<f32, Const<4>>>::new(comptime!(r_tile * steps));
    let mut vals = Array::<Vector<f32, Const<4>>>::new(comptime!(r_tile * steps));
    #[unroll]
    for i in 0..comptime!(r_tile * steps) {
        acc[i] = Vector::<f32, Const<4>>::cast_from(0.0f32);
    }

    // Pass A: f = d @ W_f^T, then vals = (1 - tanh(f)) * hs.
    for k in 0..rank {
        let w_row = k * h_vec;
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < h_vec {
                let wf = Vector::<f32, Const<4>>::cast_from(fg_col[w_row + j]);
                #[unroll]
                for rr in 0..r_tile {
                    let dk = Vector::<f32, Const<4>>::cast_from(d_smem[rr * rank + k]);
                    acc[rr * steps + t] += wf * dk;
                }
            }
        }
    }
    #[unroll]
    for rr in 0..r_tile {
        let gr = row0 + rr;
        if gr < rows {
            let h_base = gr * h_vec;
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < h_vec {
                    let fv = acc[rr * steps + t];
                    let mut one_m_tf = Vector::<f32, Const<4>>::empty();
                    #[unroll]
                    for c in 0..4usize {
                        one_m_tf[c] = 1.0f32 - Tanh::tanh(fv[c]);
                    }
                    vals[rr * steps + t] = one_m_tf * hs[h_base + j];
                }
                acc[rr * steps + t] = Vector::<f32, Const<4>>::cast_from(0.0f32);
            }
        }
    }

    // Pass B: g = d @ W_g^T, then vals += tanh(g) * ms and accumulate ss.
    let g_base = comptime!(rank * h_vec);
    for k in 0..rank {
        let w_row = g_base + k * h_vec;
        #[unroll]
        for t in 0..steps {
            let j = tid + t * threads;
            if j < h_vec {
                let wg = Vector::<f32, Const<4>>::cast_from(fg_col[w_row + j]);
                #[unroll]
                for rr in 0..r_tile {
                    let dk = Vector::<f32, Const<4>>::cast_from(d_smem[rr * rank + k]);
                    acc[rr * steps + t] += wg * dk;
                }
            }
        }
    }
    #[unroll]
    for rr in 0..r_tile {
        let gr = row0 + rr;
        let mut ss = 0.0f32;
        if gr < rows {
            let m_base = (gr * ms_streams + stream) * h_vec;
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < h_vec {
                    let gv = acc[rr * steps + t];
                    let mut tg = Vector::<f32, Const<4>>::empty();
                    #[unroll]
                    for c in 0..4usize {
                        tg[c] = Tanh::tanh(gv[c]);
                    }
                    let v = vals[rr * steps + t] + tg * ms[m_base + j];
                    vals[rr * steps + t] = v;
                    ss += vec4_sum_sq(v);
                }
            }
        }
        let ps = plane_sum(ss);
        if l == 0usize {
            part_ss[rr * planes + plane] = ps;
        }
    }
    sync_cube();

    let mut gns = Array::<Vector<f32, Const<4>>>::new(steps);
    #[unroll]
    for t in 0..steps {
        let j = tid + t * threads;
        if j < h_vec {
            gns[t] = gain[j];
        }
    }
    #[unroll]
    for rr in 0..r_tile {
        let gr = row0 + rr;
        if gr < rows {
            let mut total = 0.0f32;
            #[unroll]
            for k in 0..planes {
                total += part_ss[rr * planes + k];
            }
            let inv = Vector::<f32, Const<4>>::cast_from(1.0f32 / Sqrt::sqrt(total * inv_h + eps));
            let o_base = gr * h_vec;
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < h_vec {
                    let v = vals[rr * steps + t] * inv * gns[t];
                    out[o_base + j] = Vector::<bf16, Const<4>>::cast_from(v);
                }
            }
        }
    }
}

/// Fused unit-RMSNorm on `(hs, ms[:, stream, :])` + `W_down` BF16 MMA
/// (`[rows, 2*H] @ [2*H, rank] -> [rows, rank]` BF16) in one pass over `hs`/`ms`.
///
/// Uses linearity of `W_down`: `bf16(h) @ W_h^T * inv_h + bf16(m) @ W_m^T * inv_m`,
/// eliminating the `[rows, 2*H]` intermediate buffer and separate GEMM launch.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn gate_down_bf16_mma_kernel(
    hs: &Array<Vector<f32, Const<4>>>,
    ms: &Array<Vector<f32, Const<4>>>,
    down_w: &Array<Vector<bf16, Const<2>>>,
    out: &mut Array<Vector<bf16, Const<2>>>,
    rows: usize,
    stream: usize,
    ms_streams: usize,
    eps: f32,
    #[comptime] h: usize,
    #[comptime] rank: usize,
    #[comptime] n_per_warp: usize,
) {
    let row0 = CUBE_POS_X as usize * 16usize;
    let warp = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE;
    let tid = warp * 32usize + lane as usize;
    let rr = tid / 16usize;
    let cc = tid % 16usize;
    let gr_load = row0 + rr;
    let live_load = gr_load < rows;

    let h_vec4 = comptime!(h / 4usize);
    let h_vec2 = comptime!(h / 2usize);
    let rank_vec = comptime!(rank / 2usize);
    let k_chunks = comptime!(h / 64usize);
    let inv_h = comptime!(1.0f32 / h as f32);

    // 36 vec2s per row (32 active + 4 pad) -> bank-conflict-free for m16n8k16 A reads.
    let stride = comptime!(36usize);
    let buf_elems = comptime!(16usize * 36usize);
    let mut smem_h =
        SharedMemory::<Vector<bf16, Const<2>>>::new(comptime!(2usize * 16usize * 36usize));
    let mut smem_m =
        SharedMemory::<Vector<bf16, Const<2>>>::new(comptime!(2usize * 16usize * 36usize));

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let mut a_row = Array::<usize>::new(4usize);
    let mut a_col = Array::<usize>::new(4usize);
    #[unroll]
    for i in 0..4usize {
        let (ar, ac) = def.position_of_nth(lane, (i * 2) as u32, MatrixIdent::A);
        a_row[i] = ar as usize;
        a_col[i] = ac as usize / 2usize;
    }
    let mut b_kvec = Array::<usize>::new(2usize);
    let mut b_col = Array::<usize>::new(2usize);
    #[unroll]
    for i in 0..2usize {
        let (bk, bn) = def.position_of_nth(lane, (i * 2) as u32, MatrixIdent::B);
        b_kvec[i] = bk as usize / 2usize;
        b_col[i] = bn as usize;
    }

    let mut reg_ah = Array::<Vector<bf16, Const<2>>>::new(4usize);
    let mut reg_am = Array::<Vector<bf16, Const<2>>>::new(4usize);
    let mut reg_bh = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut reg_bm = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut acc_h = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    let mut acc_m = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    #[unroll]
    for _ in 0..n_per_warp {
        let mut ah = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut am = Array::<Vector<f32, Const<2>>>::new(2usize);
        ah[0] = Vector::<f32, Const<2>>::cast_from(0.0f32);
        ah[1] = Vector::<f32, Const<2>>::cast_from(0.0f32);
        am[0] = Vector::<f32, Const<2>>::cast_from(0.0f32);
        am[1] = Vector::<f32, Const<2>>::cast_from(0.0f32);
        acc_h.push(ah);
        acc_m.push(am);
    }

    let mut ss_h = 0.0f32;
    let mut ss_m = 0.0f32;
    let zero_v2 = Vector::<bf16, Const<2>>::cast_from(0.0f32);

    // Preload chunk 0 into buffer 0.
    let mut h_off = rr * stride + cc * 2usize;
    if live_load {
        let hv = hs[gr_load * h_vec4 + cc];
        let mv = ms[(gr_load * ms_streams + stream) * h_vec4 + cc];
        ss_h += vec4_sum_sq(hv);
        ss_m += vec4_sum_sq(mv);
        let mut h0 = Vector::<bf16, Const<2>>::empty();
        let mut h1 = Vector::<bf16, Const<2>>::empty();
        h0[0] = bf16::cast_from(hv[0]);
        h0[1] = bf16::cast_from(hv[1]);
        h1[0] = bf16::cast_from(hv[2]);
        h1[1] = bf16::cast_from(hv[3]);
        smem_h[h_off] = h0;
        smem_h[h_off + 1usize] = h1;
        let mut m0 = Vector::<bf16, Const<2>>::empty();
        let mut m1 = Vector::<bf16, Const<2>>::empty();
        m0[0] = bf16::cast_from(mv[0]);
        m0[1] = bf16::cast_from(mv[1]);
        m1[0] = bf16::cast_from(mv[2]);
        m1[1] = bf16::cast_from(mv[3]);
        smem_m[h_off] = m0;
        smem_m[h_off + 1usize] = m1;
    } else {
        smem_h[h_off] = zero_v2;
        smem_h[h_off + 1usize] = zero_v2;
        smem_m[h_off] = zero_v2;
        smem_m[h_off + 1usize] = zero_v2;
    }
    sync_cube();

    for ch in 0..k_chunks {
        let cur = ch & 1usize;
        let next = 1usize - cur;
        let cur_base = cur * buf_elems;

        // Overlap global load of chunk ch+1 with MMAs on cur.
        let mut nh0 = zero_v2;
        let mut nh1 = zero_v2;
        let mut nm0 = zero_v2;
        let mut nm1 = zero_v2;
        let has_next = ch + 1usize < k_chunks;
        if has_next && live_load {
            let kv4 = (ch + 1usize) * 16usize + cc;
            let hv = hs[gr_load * h_vec4 + kv4];
            let mv = ms[(gr_load * ms_streams + stream) * h_vec4 + kv4];
            ss_h += vec4_sum_sq(hv);
            ss_m += vec4_sum_sq(mv);
            nh0[0] = bf16::cast_from(hv[0]);
            nh0[1] = bf16::cast_from(hv[1]);
            nh1[0] = bf16::cast_from(hv[2]);
            nh1[1] = bf16::cast_from(hv[3]);
            nm0[0] = bf16::cast_from(mv[0]);
            nm0[1] = bf16::cast_from(mv[1]);
            nm1[0] = bf16::cast_from(mv[2]);
            nm1[1] = bf16::cast_from(mv[3]);
        }

        let k_vec2_base = ch * 32usize;
        #[unroll]
        for kt in 0..4usize {
            let kt_off = kt * 8usize;
            #[unroll]
            for i in 0..4usize {
                let s_idx = cur_base + a_row[i] * stride + kt_off + a_col[i];
                reg_ah[i] = smem_h[s_idx];
                reg_am[i] = smem_m[s_idx];
            }
            #[unroll]
            for ni in 0..n_per_warp {
                let n_base = (warp + ni * 8usize) * 8usize;
                #[unroll]
                for i in 0..2usize {
                    let w_row = (n_base + b_col[i]) * h;
                    let k_idx = k_vec2_base + kt_off + b_kvec[i];
                    reg_bh[i] = down_w[w_row + k_idx];
                    reg_bm[i] = down_w[w_row + h_vec2 + k_idx];
                }
                let dh = def.execute(&reg_ah, &reg_bh, acc_h.index(ni));
                let dm = def.execute(&reg_am, &reg_bm, acc_m.index(ni));
                let ah = acc_h.index_mut(ni);
                let am = acc_m.index_mut(ni);
                ah[0] = dh[0];
                ah[1] = dh[1];
                am[0] = dm[0];
                am[1] = dm[1];
            }
        }

        if has_next {
            h_off = next * buf_elems + rr * stride + cc * 2usize;
            smem_h[h_off] = nh0;
            smem_h[h_off + 1usize] = nh1;
            smem_m[h_off] = nm0;
            smem_m[h_off + 1usize] = nm1;
            sync_cube();
        }
    }

    // Reduce sum-of-squares across the 16 threads of row `rr` (half-warp).
    ss_h += plane_shuffle_xor(ss_h, 1u32);
    ss_h += plane_shuffle_xor(ss_h, 2u32);
    ss_h += plane_shuffle_xor(ss_h, 4u32);
    ss_h += plane_shuffle_xor(ss_h, 8u32);
    ss_m += plane_shuffle_xor(ss_m, 1u32);
    ss_m += plane_shuffle_xor(ss_m, 2u32);
    ss_m += plane_shuffle_xor(ss_m, 4u32);
    ss_m += plane_shuffle_xor(ss_m, 8u32);

    let mut inv_h_s = SharedMemory::<f32>::new(16usize);
    let mut inv_m_s = SharedMemory::<f32>::new(16usize);
    if cc == 0usize {
        inv_h_s[rr] = 1.0f32 / Sqrt::sqrt(ss_h * inv_h + eps);
        inv_m_s[rr] = 1.0f32 / Sqrt::sqrt(ss_m * inv_h + eps);
    }
    sync_cube();

    let (cr0, cc0) = def.position_of_nth(lane, 0u32, MatrixIdent::Accumulator);
    let (cr1, cc1) = def.position_of_nth(lane, 2u32, MatrixIdent::Accumulator);
    let gr0 = row0 + cr0 as usize;
    let gr1 = row0 + cr1 as usize;
    let ih0 = Vector::<f32, Const<2>>::cast_from(inv_h_s[cr0 as usize]);
    let im0 = Vector::<f32, Const<2>>::cast_from(inv_m_s[cr0 as usize]);
    let ih1 = Vector::<f32, Const<2>>::cast_from(inv_h_s[cr1 as usize]);
    let im1 = Vector::<f32, Const<2>>::cast_from(inv_m_s[cr1 as usize]);
    #[unroll]
    for ni in 0..n_per_warp {
        let n_base = (warp + ni * 8usize) * 8usize;
        let ah = acc_h.index(ni);
        let am = acc_m.index(ni);
        if gr0 < rows {
            let v0 = ah[0] * ih0 + am[0] * im0;
            out[gr0 * rank_vec + (n_base + cc0 as usize) / 2usize] =
                Vector::<bf16, Const<2>>::cast_from(v0);
        }
        if gr1 < rows {
            let v1 = ah[1] * ih1 + am[1] * im1;
            out[gr1 * rank_vec + (n_base + cc1 as usize) / 2usize] =
                Vector::<bf16, Const<2>>::cast_from(v1);
        }
    }
}

/// Fused unit-RMSNorm + BF16 MMA `down` projection (`[rows, rank]` BF16) for
/// large-M prefill batches.
pub fn gate_down_bf16_mma_strided(
    hidden: Tensor<Bk, 2>,
    messages: &Tensor<Bk, 3>,
    stream: usize,
    down_w: &Handle,
    rank: usize,
    eps: f64,
) -> Option<Tensor<Bk, 2>> {
    let [rows, h] = hidden.dims();
    let [mt, ms, mh] = messages.dims();
    assert_eq!((mt, mh), (rows, h));
    assert!(stream < ms);
    check_devices(&[hidden.device(), messages.device()]);
    if h % 64 != 0
        || rank == 0
        || rank % 64 != 0
        || rank > 128
        || !is_f32(&hidden)
        || !is_f32(messages)
    {
        return None;
    }
    let n_per_warp = rank / 64;
    let client = client_of(&hidden);
    let dev = hidden.device();
    let hh = f32_handle(hidden).expect("f32");
    let mh_handle = f32_handle(messages.clone()).expect("f32");
    let out = client.empty(rows * rank * 2);
    if rows > 0 {
        let h_vec4 = h / 4;
        let max_len = (rows * ms * h_vec4)
            .max(rows * h_vec4)
            .max(rank * h)
            .max(rows * (rank / 2));
        unsafe {
            gate_down_bf16_mma_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d(rows.div_ceil(16) as u32),
                CubeDim::new_1d(32 * 8),
                AddressType::from_len(max_len),
                ArrayArg::from_raw_parts(hh, rows * h_vec4),
                ArrayArg::from_raw_parts(mh_handle, rows * ms * h_vec4),
                ArrayArg::from_raw_parts(down_w.clone(), rank * h),
                ArrayArg::from_raw_parts(out.clone(), rows * (rank / 2)),
                rows,
                stream,
                ms,
                eps as f32,
                h,
                rank,
                n_per_warp,
            );
        }
    }
    Some(tensor_of_dt(client, dev, out, rows, rank, DType::BF16))
}

/// Fused low-rank `d @ [W_f; W_g]^T` + gate output + weighted RMSNorm -> BF16,
/// taking `[rows, rank]` BF16 `d` and `[2, rank, H]` BF16 `fg_col`.
#[allow(clippy::too_many_arguments)]
pub fn gate_fg_norm_bf16_strided(
    d: Tensor<Bk, 2>,
    fg_col: &Handle,
    hidden: Tensor<Bk, 2>,
    messages: &Tensor<Bk, 3>,
    stream: usize,
    gain: &Tensor<Bk, 1>,
    eps: f64,
) -> Option<Tensor<Bk, 2>> {
    let [rows, h] = hidden.dims();
    let [dr, rank] = d.dims();
    let [mt, ms, mh] = messages.dims();
    assert_eq!(dr, rows);
    assert_eq!((mt, mh), (rows, h));
    assert!(stream < ms);
    check_gain([rows, h], gain.dims());
    check_devices(&[
        d.device(),
        hidden.device(),
        messages.device(),
        gain.device(),
    ]);
    if h % 4 != 0
        || rank == 0
        || rank > 128
        || d.dtype() != DType::BF16
        || !is_f32(&hidden)
        || !is_f32(messages)
        || !is_f32(gain)
    {
        return None;
    }
    let (planes, steps) = choose_vec4_planes(h / 4)?;
    let r_tile = if rows >= 4 && steps <= 2 {
        4usize
    } else {
        1usize
    };
    let h_vec = h / 4;
    let client = client_of(&hidden);
    let dev = hidden.device();
    let (dh, _) = handle_of_any(d);
    let (hh, mh_handle, gh) = (
        f32_handle(hidden).expect("f32"),
        f32_handle(messages.clone()).expect("f32"),
        f32_handle(gain.clone()).expect("f32"),
    );
    let out = client.empty(rows * h * 2);
    if rows > 0 {
        unsafe {
            gate_fg_norm_bf16_vec4::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d(rows.div_ceil(r_tile) as u32),
                CubeDim::new_2d(PLANE, planes as u32),
                ArrayArg::from_raw_parts(dh, rows * rank),
                ArrayArg::from_raw_parts(fg_col.clone(), 2 * rank * h_vec),
                ArrayArg::from_raw_parts(hh, rows * h_vec),
                ArrayArg::from_raw_parts(mh_handle, rows * ms * h_vec),
                ArrayArg::from_raw_parts(gh, h_vec),
                ArrayArg::from_raw_parts(out.clone(), rows * h_vec),
                rows,
                stream,
                ms,
                eps as f32,
                h_vec,
                rank,
                planes,
                steps,
                r_tile,
            );
        }
    }
    Some(tensor_of_dt(client, dev, out, rows, h, DType::BF16))
}

/// Fused [`gate_output_strided`] + [`rms_norm_bf16`] in one launch.
pub fn gate_output_norm_bf16_strided(
    fg: Tensor<Bk, 2>,
    hidden: Tensor<Bk, 2>,
    messages: &Tensor<Bk, 3>,
    stream: usize,
    gain: &Tensor<Bk, 1>,
    eps: f64,
) -> Option<Tensor<Bk, 2>> {
    let [rows, h] = hidden.dims();
    let [mt, ms, mh] = messages.dims();
    assert_eq!(
        (mt, mh),
        (rows, h),
        "row kernels: gate messages are [{mt}, {ms}, {mh}], hidden is [{rows}, {h}]"
    );
    assert!(stream < ms, "row kernels: gate stream {stream} out of {ms}");
    assert_eq!(
        fg.dims(),
        [rows, 2 * h],
        "row kernels: gate fg is {:?}, hidden is [{rows}, {h}]",
        fg.dims()
    );
    check_gain([rows, h], gain.dims());
    check_devices(&[
        fg.device(),
        hidden.device(),
        messages.device(),
        gain.device(),
    ]);
    if h > 8192 || !is_f32(&fg) || !is_f32(&hidden) || !is_f32(messages) || !is_f32(gain) {
        return None;
    }
    let client = client_of(&hidden);
    let dev = hidden.device();
    let (fh, hh, mh_handle, gh) = (
        f32_handle(fg).expect("f32"),
        f32_handle(hidden).expect("f32"),
        f32_handle(messages.clone()).expect("f32"),
        f32_handle(gain.clone()).expect("f32"),
    );
    let out = client.empty(rows * h * 2);
    if rows > 0 {
        unsafe {
            gate_out_norm_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d(rows as u32),
                CubeDim::new_2d(PLANE, BA_PLANES),
                ArrayArg::from_raw_parts(fh, 2 * rows * h),
                ArrayArg::from_raw_parts(hh, rows * h),
                ArrayArg::from_raw_parts(mh_handle, rows * ms * h),
                ArrayArg::from_raw_parts(gh, h),
                ArrayArg::from_raw_parts(out.clone(), rows * h),
                rows as u32,
                stream as u32,
                ms as u32,
                eps as f32,
                h as u32,
            );
        }
    }
    Some(tensor_of_dt(client, dev, out, rows, h, DType::BF16))
}

/// One layer's four messages from the normed sources `[t, keys, H]` and its
/// queries `[4, H]`: per (row, stream), a softmax over the keys of the scaled
/// dot products, then the weighted sum of the keys. One cube per (row, stream).
#[cube(launch_unchecked)]
fn msg_read(
    normed: &Array<f32>,
    q: &Array<f32>,
    out: &mut Array<f32>,
    cells: u32,
    keys: u32,
    #[comptime] h: u32,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / 4u32;
        let s = cell % 4u32;
        let steps = comptime!(h.div_ceil(32));
        let scale = comptime!(1.0f32 / (h as f32).sqrt());
        let mut logit = Array::<f32>::new(comptime!(MAX_BLOCKS + 2));
        let mut mx = f32::new(-3.0e38);
        for k in 0..keys {
            let mut dot = 0.0f32;
            for t in 0..steps {
                let j = l + t * 32u32;
                if j < h {
                    dot += normed[((r * keys + k) * h + j) as usize] * q[(s * h + j) as usize];
                }
            }
            let lg = plane_sum(dot) * scale;
            logit[k as usize] = lg;
            if lg > mx {
                mx = lg;
            }
        }
        let mut sum = 0.0f32;
        for k in 0..keys {
            let e = Exp::exp(logit[k as usize] - mx);
            logit[k as usize] = e;
            sum += e;
        }
        for t in 0..steps {
            let j = l + t * 32u32;
            if j < h {
                let mut acc = 0.0f32;
                for k in 0..keys {
                    acc += (logit[k as usize] / sum) * normed[((r * keys + k) * h + j) as usize];
                }
                out[(cell * h + j) as usize] = acc;
            }
        }
    }
}

/// 1-cube-per-row 1-pass `Vector<f32, Const<4>>` `msg_read`: loads `normed`
/// `[t, keys, H]` ONCE into registers and computes all 4 message streams
/// simultaneously (8x fewer DRAM reads of `normed` vs 4 streams x 2 passes).
#[cube(launch_unchecked)]
fn msg_read_vec4(
    normed: &Array<Vector<f32, Const<4>>>,
    q: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<f32, Const<4>>>,
    rows: usize,
    #[comptime] h_vec: usize,
    #[comptime] keys: usize,
    #[comptime] planes: usize,
    #[comptime] steps: usize,
) {
    let r = CUBE_POS_X as usize;
    let l = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let tid = plane * 32usize + l;
    let threads = comptime!(32usize * planes);
    let scale = comptime!(1.0f32 / ((h_vec * 4usize) as f32).sqrt());
    let mut part_dot = SharedMemory::<f32>::new(comptime!(4usize * keys * planes));
    let mut vals = Array::<Vector<f32, Const<4>>>::new(comptime!(keys * steps));
    let live = r < rows;
    #[unroll]
    for k in 0..keys {
        let n_base = (r * keys + k) * h_vec;
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        if live {
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < h_vec {
                    let v = normed[n_base + j];
                    vals[k * steps + t] = v;
                    d0 += vec4_dot(v, q[j]);
                    d1 += vec4_dot(v, q[h_vec + j]);
                    d2 += vec4_dot(v, q[2usize * h_vec + j]);
                    d3 += vec4_dot(v, q[3usize * h_vec + j]);
                }
            }
        }
        let p0 = plane_sum(d0);
        let p1 = plane_sum(d1);
        let p2 = plane_sum(d2);
        let p3 = plane_sum(d3);
        if l == 0usize {
            part_dot[(0usize * keys + k) * planes + plane] = p0;
            part_dot[(1usize * keys + k) * planes + plane] = p1;
            part_dot[(2usize * keys + k) * planes + plane] = p2;
            part_dot[(3usize * keys + k) * planes + plane] = p3;
        }
    }
    sync_cube();
    if live {
        #[unroll]
        for s in 0..4usize {
            let mut logit = Array::<f32>::new(keys);
            let mut mx = f32::new(-3.0e38);
            #[unroll]
            for k in 0..keys {
                let mut dot = 0.0f32;
                #[unroll]
                for p in 0..planes {
                    dot += part_dot[(s * keys + k) * planes + p];
                }
                let lg = dot * scale;
                logit[k] = lg;
                if lg > mx {
                    mx = lg;
                }
            }
            let mut sum = 0.0f32;
            #[unroll]
            for k in 0..keys {
                let e = Exp::exp(logit[k] - mx);
                logit[k] = e;
                sum += e;
            }
            let inv_sum = 1.0f32 / sum;
            let o_base = (r * 4usize + s) * h_vec;
            #[unroll]
            for t in 0..steps {
                let j = tid + t * threads;
                if j < h_vec {
                    let mut acc = Vector::<f32, Const<4>>::cast_from(0.0f32);
                    #[unroll]
                    for k in 0..keys {
                        let w = Vector::<f32, Const<4>>::cast_from(logit[k] * inv_sum);
                        acc += w * vals[k * steps + t];
                    }
                    out[o_base + j] = acc;
                }
            }
        }
    }
}

/// [`super::messages::MessageSources::read`] in one launch: `normed`
/// `[t, keys, H]`, `queries` `[1, 4, H]`, the messages `[t, 4, H]`.
pub fn read_messages(normed: &Tensor<Bk, 3>, queries: Tensor<Bk, 3>) -> Option<Tensor<Bk, 3>> {
    let [t, keys, h] = normed.dims();
    check_read(normed.dims(), queries.dims());
    check_devices(&[normed.device(), queries.device()]);
    if keys > MAX_BLOCKS + 2 || !is_f32(normed) || !is_f32(&queries) {
        return None;
    }
    let client = client_of(normed);
    let dev = normed.device();
    let nh = f32_handle(normed.clone()).expect("f32");
    let qh = f32_handle(queries).expect("f32");
    let cells = t * 4;
    let out = client.empty(cells * h * 4);
    if cells > 0 {
        if h % 4 == 0
            && keys > 0
            && let Some((planes, steps)) = choose_vec4_planes(h / 4)
            && keys * steps <= 16
        {
            let h_vec = h / 4;
            unsafe {
                msg_read_vec4::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(t as u32),
                    CubeDim::new_2d(PLANE, planes as u32),
                    ArrayArg::from_raw_parts(nh, t * keys * h_vec),
                    ArrayArg::from_raw_parts(qh, 4 * h_vec),
                    ArrayArg::from_raw_parts(out.clone(), cells * h_vec),
                    t,
                    h_vec,
                    keys,
                    planes,
                    steps,
                );
            }
        } else {
            unsafe {
                msg_read::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d(cells as u32),
                    CubeDim::new_1d(PLANE),
                    ArrayArg::from_raw_parts(nh, t * keys * h),
                    ArrayArg::from_raw_parts(qh, 4 * h),
                    ArrayArg::from_raw_parts(out.clone(), cells * h),
                    cells as u32,
                    keys as u32,
                    h as u32,
                );
            }
        }
    }
    Some(crate::models::inkling::seam::tensor_of3(
        client, dev, out, t, 4, h,
    ))
}

/// One short-convolution step over the window `[hist; x]` without building
/// it: `out[i] = scale * (x_i + sum_j w[d, j] * window[i + j])` per channel,
/// optionally added to `res[i]`, taps in ascending `j` as
/// [`crate::models::inkling::sconv`]'s batched kernel, and `next` the window's
/// last `keep` rows, the history the next call reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn conv_step_kernel(
    hist: &Array<f32>,
    x: &Array<f32>,
    w: &Array<f32>,
    res: &Array<f32>,
    out: &mut Array<f32>,
    next: &mut Array<f32>,
    rows: u32,
    span: u32,
    scale: f32,
    src_stride: u32,
    src_off: u32,
    src_row_off: u32,
    res_row_off: u32,
    out_row_off: u32,
    #[comptime] dim: u32,
    #[comptime] kernel: u32,
    #[comptime] has_res: bool,
) {
    let p = ABSOLUTE_POS as u32;
    if p < span {
        let i = p / dim;
        let d = p % dim;
        let keep = comptime!(kernel - 1);
        if i < rows {
            let xv = x[((src_row_off + i) * src_stride + src_off + d) as usize];
            let mut acc = 0.0f32;
            #[unroll]
            for j in 0..keep {
                let a = i + j;
                let mut v = 0.0f32;
                if a < keep {
                    v = hist[(a * dim + d) as usize];
                } else {
                    v = x[((src_row_off + a - keep) * src_stride + src_off + d) as usize];
                }
                // from zero: the first fused multiply-add rounds the first
                // product once, as the batched kernel's plain first product does
                acc += w[(d * kernel + j) as usize] * v;
            }
            acc += w[(d * kernel + keep) as usize] * xv;
            let y = (xv + acc) * scale;
            if comptime!(has_res) {
                out[((out_row_off + i) * dim + d) as usize] =
                    res[((res_row_off + i) * dim + d) as usize] + y;
            } else {
                out[((out_row_off + i) * dim + d) as usize] = y;
            }
        }
        if i < keep {
            let a = rows + i;
            let mut v = 0.0f32;
            if a < keep {
                v = hist[(a * dim + d) as usize];
            } else {
                v = x[((src_row_off + a - keep) * src_stride + src_off + d) as usize];
            }
            next[p as usize] = v;
        }
    }
}

/// Flat row-major `Vector<f32, Const<4>>` `conv_step` for `kernel == 4` and
/// 4-aligned channels: preserves row-major L2 locality with adjacent ops while
/// issuing 128-bit coalesced loads and stores with zero tail waste.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn conv_step_vec4_kernel(
    hist: &Array<Vector<f32, Const<4>>>,
    x: &Array<Vector<f32, Const<4>>>,
    w: &Array<Vector<f32, Const<4>>>,
    res: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<f32, Const<4>>>,
    next: &mut Array<Vector<f32, Const<4>>>,
    rows: u32,
    span_v: u32,
    scale: f32,
    src_stride_v: u32,
    src_off_v: u32,
    src_row_off: u32,
    res_row_off: u32,
    out_row_off: u32,
    #[comptime] dim_v: u32,
    #[comptime] has_res: bool,
) {
    let p = ABSOLUTE_POS as u32;
    if p < span_v {
        let i = p / dim_v;
        let cv = p % dim_v;
        let cv_u = cv as usize;
        if i < rows {
            let wc0 = w[4usize * cv_u];
            let wc1 = w[4usize * cv_u + 1usize];
            let wc2 = w[4usize * cv_u + 2usize];
            let wc3 = w[4usize * cv_u + 3usize];
            let mut w0 = Vector::<f32, Const<4>>::empty();
            let mut w1 = Vector::<f32, Const<4>>::empty();
            let mut w2 = Vector::<f32, Const<4>>::empty();
            let mut w3 = Vector::<f32, Const<4>>::empty();
            w0[0] = wc0[0];
            w0[1] = wc1[0];
            w0[2] = wc2[0];
            w0[3] = wc3[0];
            w1[0] = wc0[1];
            w1[1] = wc1[1];
            w1[2] = wc2[1];
            w1[3] = wc3[1];
            w2[0] = wc0[2];
            w2[1] = wc1[2];
            w2[2] = wc2[2];
            w2[3] = wc3[2];
            w3[0] = wc0[3];
            w3[1] = wc1[3];
            w3[2] = wc2[3];
            w3[3] = wc3[3];

            let xv = x[((src_row_off + i) * src_stride_v + src_off_v + cv) as usize];
            let v0 = if i < 3u32 {
                hist[(i * dim_v + cv) as usize]
            } else {
                x[((src_row_off + i - 3u32) * src_stride_v + src_off_v + cv) as usize]
            };
            let v1 = if i + 1u32 < 3u32 {
                hist[((i + 1u32) * dim_v + cv) as usize]
            } else {
                x[((src_row_off + i - 2u32) * src_stride_v + src_off_v + cv) as usize]
            };
            let v2 = if i + 2u32 < 3u32 {
                hist[((i + 2u32) * dim_v + cv) as usize]
            } else {
                x[((src_row_off + i - 1u32) * src_stride_v + src_off_v + cv) as usize]
            };
            let mut acc = w0 * v0;
            acc += w1 * v1;
            acc += w2 * v2;
            acc += w3 * xv;
            let y = (xv + acc) * Vector::<f32, Const<4>>::cast_from(scale);
            let out_idx = ((out_row_off + i) * dim_v + cv) as usize;
            if comptime!(has_res) {
                out[out_idx] = res[((res_row_off + i) * dim_v + cv) as usize] + y;
            } else {
                out[out_idx] = y;
            }
        }
        if i < 3u32 {
            let a = rows + i;
            let v = if a < 3u32 {
                hist[(a * dim_v + cv) as usize]
            } else {
                x[((src_row_off + a - 3u32) * src_stride_v + src_off_v + cv) as usize]
            };
            next[p as usize] = v;
        }
    }
}

/// [`super::sliding::conv_step`] in one launch: the output `[t, c]`, and
/// `hist` replaced by the new history. `w` is `[c, kernel]`.
pub fn conv_step(
    hist: &mut Tensor<Bk, 2>,
    x: Tensor<Bk, 2>,
    w: &Tensor<Bk, 2>,
    scale: f32,
) -> Option<Tensor<Bk, 2>> {
    conv_step_add(hist, x, w, scale, None)
}

/// Like [`conv_step`], optionally fusing `residual + conv_out` into the same launch.
pub fn conv_step_add(
    hist: &mut Tensor<Bk, 2>,
    x: Tensor<Bk, 2>,
    w: &Tensor<Bk, 2>,
    scale: f32,
    residual: Option<Tensor<Bk, 2>>,
) -> Option<Tensor<Bk, 2>> {
    let [_, c] = x.dims();
    conv_step_strided_add(hist, &x, 0, c, w, scale, residual)
}

/// [`conv_step_add`] reading `[t, c]` from columns `src_off..src_off+c` of `x`.
pub fn conv_step_strided_add(
    hist: &mut Tensor<Bk, 2>,
    x: &Tensor<Bk, 2>,
    src_off: usize,
    c: usize,
    w: &Tensor<Bk, 2>,
    scale: f32,
    residual: Option<Tensor<Bk, 2>>,
) -> Option<Tensor<Bk, 2>> {
    let [t, _] = x.dims();
    let client = client_of(x);
    let dev = x.device();
    let out = client.empty(t * c * 4);
    if !conv_step_strided_into(
        hist,
        x,
        0,
        t,
        src_off,
        c,
        w,
        scale,
        residual.as_ref(),
        0,
        &out,
        t,
        0,
    ) {
        return None;
    }
    Some(tensor_of(client, dev, out, t, c))
}

/// [`conv_step_strided_add`] reading `rows` rows starting at `src_row_off` of `x`
/// (and optionally `res_row_off` of `residual`), writing directly into
/// `out_buf` (`[out_total_rows, c]` f32) at `out_row_off`, and updating `hist`.
#[allow(clippy::too_many_arguments)]
pub fn conv_step_strided_into(
    hist: &mut Tensor<Bk, 2>,
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    rows: usize,
    src_off: usize,
    c: usize,
    w: &Tensor<Bk, 2>,
    scale: f32,
    residual: Option<&Tensor<Bk, 2>>,
    res_row_off: usize,
    out_buf: &Handle,
    out_total_rows: usize,
    out_row_off: usize,
) -> bool {
    let [x_total_rows, src_stride] = x.dims();
    let [keep, hc] = hist.dims();
    let [wc, kernel] = w.dims();
    let res_total_rows = if let Some(r) = residual {
        let [rt, rc] = r.dims();
        assert_eq!(rc, c, "row kernels: conv_step residual width mismatch");
        assert!(
            res_row_off + rows <= rt,
            "row kernels: conv_step residual rows out of bounds"
        );
        check_devices(&[x.device(), hist.device(), w.device(), r.device()]);
        if !is_f32(r) {
            return false;
        }
        rt
    } else {
        check_devices(&[x.device(), hist.device(), w.device()]);
        0
    };
    if !is_f32(x)
        || !is_f32(hist)
        || !is_f32(w)
        || rows == 0
        || src_row_off + rows > x_total_rows
        || out_row_off + rows > out_total_rows
        || src_off + c > src_stride
        || hc != c
        || wc != c
        || kernel != keep + 1
        || keep == 0
    {
        return false;
    }
    let client = client_of(x);
    let dev = x.device();
    let (hh, xh, wh) = (
        f32_handle(hist.clone()).expect("f32"),
        f32_handle(x.clone()).expect("f32"),
        f32_handle(w.clone()).expect("f32"),
    );
    let has_res = residual.is_some();
    let rh = match residual {
        Some(r) => f32_handle(r.clone()).expect("f32"),
        None => xh.clone(),
    };
    let next = client.empty(keep * c * 4);
    if kernel == 4 && c % 4 == 0 && src_stride % 4 == 0 && src_off % 4 == 0 {
        let c_v = c / 4;
        let src_stride_v = src_stride / 4;
        let src_off_v = src_off / 4;
        let span_v = rows.max(keep) * c_v;
        unsafe {
            conv_step_vec4_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((span_v as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(hh, keep * c_v),
                ArrayArg::from_raw_parts(xh, x_total_rows * src_stride_v),
                ArrayArg::from_raw_parts(wh, c),
                ArrayArg::from_raw_parts(
                    rh,
                    if has_res {
                        res_total_rows * c_v
                    } else {
                        x_total_rows * src_stride_v
                    },
                ),
                ArrayArg::from_raw_parts(out_buf.clone(), out_total_rows * c_v),
                ArrayArg::from_raw_parts(next.clone(), keep * c_v),
                rows as u32,
                span_v as u32,
                scale,
                src_stride_v as u32,
                src_off_v as u32,
                src_row_off as u32,
                res_row_off as u32,
                out_row_off as u32,
                c_v as u32,
                has_res,
            );
        }
    } else {
        let span = rows.max(keep) * c;
        unsafe {
            conv_step_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((span as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(hh, keep * c),
                ArrayArg::from_raw_parts(xh, x_total_rows * src_stride),
                ArrayArg::from_raw_parts(wh, c * kernel),
                ArrayArg::from_raw_parts(
                    rh,
                    if has_res {
                        res_total_rows * c
                    } else {
                        x_total_rows * src_stride
                    },
                ),
                ArrayArg::from_raw_parts(out_buf.clone(), out_total_rows * c),
                ArrayArg::from_raw_parts(next.clone(), keep * c),
                rows as u32,
                span as u32,
                scale,
                src_stride as u32,
                src_off as u32,
                src_row_off as u32,
                res_row_off as u32,
                out_row_off as u32,
                c as u32,
                kernel as u32,
                has_res,
            );
        }
    }
    *hist = tensor_of(client, dev, next, keep, c);
    true
}

const GROUPED_CONV_CAP: usize = 8;

/// Multi-owner 1-row static depthwise short-conv (with optional residual add),
/// batching up to `GROUPED_CONV_CAP` independent owners into one launch so
/// `decode_grouped` avoids `96 * N` tiny per-owner conv launches per token.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn conv_step_grouped_kernel(
    hists_in: &Sequence<Array<f32>>,
    hists_out: &mut Sequence<Array<f32>>,
    x: &Array<f32>,
    w: &Array<f32>,
    res: &Array<f32>,
    out: &mut Array<f32>,
    n_owners: u32,
    row0: u32,
    scale: f32,
    #[comptime] dim: u32,
    #[comptime] kernel: u32,
    #[comptime] has_res: bool,
    #[comptime] cap: usize,
) {
    let d = CUBE_POS_X * 256u32 + UNIT_POS_X;
    let owner = CUBE_POS_Y;
    if d < dim && owner < n_owners {
        let keep = comptime!(kernel - 1u32);
        let row = row0 + owner;
        let xv = x[(row * dim + d) as usize];
        #[unroll]
        for oi in 0..cap {
            if (oi as u32) == owner {
                let h = hists_in.index(oi);
                let mut acc = 0.0f32;
                #[unroll]
                for tap in 0..keep {
                    acc += w[(d * kernel + tap) as usize] * h[(tap * dim + d) as usize];
                }
                acc += w[(d * kernel + keep) as usize] * xv;
                let y = (xv + acc) * scale;
                if comptime!(has_res) {
                    out[(row * dim + d) as usize] = res[(row * dim + d) as usize] + y;
                } else {
                    out[(row * dim + d) as usize] = y;
                }
                let nxt = hists_out.index_mut(oi);
                #[unroll]
                for i in 0..keep {
                    let v = if i + 1u32 < keep {
                        h[((i + 1u32) * dim + d) as usize]
                    } else {
                        xv
                    };
                    nxt[(i * dim + d) as usize] = v;
                }
            }
        }
    }
}

/// Batched 1-row-per-owner static short-conv across `hists.len()` owners,
/// reading `[t, c]` `x` (and optional `[t, c]` `residual`), writing directly
/// into `out_buf` (`[t, c]` f32), and updating each owner's history tensor.
#[allow(clippy::too_many_arguments)]
pub fn conv_step_grouped_into(
    hists: &mut [&mut Tensor<Bk, 2>],
    x: &Tensor<Bk, 2>,
    w: &Tensor<Bk, 2>,
    scale: f32,
    residual: Option<&Tensor<Bk, 2>>,
    out_buf: &Handle,
) -> bool {
    let t = hists.len();
    if t == 0 {
        return true;
    }
    let [x_rows, c] = x.dims();
    let [wc, kernel] = w.dims();
    if x_rows != t || wc != c || kernel < 2 || !is_f32(x) || !is_f32(w) {
        return false;
    }
    let keep = kernel - 1;
    let dev = x.device();
    if let Some(r) = residual {
        if r.dims() != [t, c] || !is_f32(r) || r.device() != dev {
            return false;
        }
    }
    if w.device() != dev {
        return false;
    }
    for h in hists.iter() {
        if h.dims() != [keep, c] || !is_f32(h) || h.device() != dev {
            return false;
        }
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    let wh = f32_handle(w.clone()).expect("f32");
    let has_res = residual.is_some();
    let rh = match residual {
        Some(r) => f32_handle(r.clone()).expect("f32"),
        None => xh.clone(),
    };
    let hist_elems = keep * c;
    let blocks_x = (c as u32).div_ceil(256);

    let mut row0 = 0usize;
    while row0 < t {
        let n = (t - row0).min(GROUPED_CONV_CAP);
        let mut in_seq = SequenceArg::new();
        let mut out_seq = SequenceArg::new();
        let mut nexts: Vec<Handle> = Vec::with_capacity(n);
        for i in 0..n {
            let hh = f32_handle(hists[row0 + i].clone()).expect("f32");
            let nh = client.empty(hist_elems * 4);
            unsafe {
                in_seq.push(ArrayArg::from_raw_parts(hh, hist_elems));
                out_seq.push(ArrayArg::from_raw_parts(nh.clone(), hist_elems));
            }
            nexts.push(nh);
        }
        let pad_in = f32_handle(hists[row0].clone()).expect("f32");
        let pad_out = nexts[0].clone();
        for _ in n..GROUPED_CONV_CAP {
            unsafe {
                in_seq.push(ArrayArg::from_raw_parts(pad_in.clone(), hist_elems));
                out_seq.push(ArrayArg::from_raw_parts(pad_out.clone(), hist_elems));
            }
        }
        unsafe {
            conv_step_grouped_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(blocks_x, n as u32, 1),
                CubeDim::new_1d(256),
                in_seq,
                out_seq,
                ArrayArg::from_raw_parts(xh.clone(), t * c),
                ArrayArg::from_raw_parts(wh.clone(), c * kernel),
                ArrayArg::from_raw_parts(rh.clone(), t * c),
                ArrayArg::from_raw_parts(out_buf.clone(), t * c),
                n as u32,
                row0 as u32,
                scale,
                c as u32,
                kernel as u32,
                has_res,
                GROUPED_CONV_CAP,
            );
        }
        for (i, nh) in nexts.into_iter().enumerate() {
            *hists[row0 + i] = tensor_of(client.clone(), dev.clone(), nh, keep, c);
        }
        row0 += n;
    }
    true
}

/// Fused static short-conv + per-head L2-clip (`is_l2_clip`) or unit-RMS
/// (`!is_l2_clip`), writing BF16 directly into a single KV segment slice and
/// updating `next` history in one launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn conv_step_kv_bf16_kernel(
    hist: &Array<f32>,
    src: &Array<f32>,
    w: &Array<f32>,
    kv_out: &mut Array<bf16>,
    next: &mut Array<f32>,
    rows: u32,
    cells: u32,
    src_stride: u32,
    src_off: u32,
    src_row_off: u32,
    kv_row_off: u32,
    scale: f32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let keep = comptime!(kernel - 1);
        let steps = comptime!(hd.div_ceil(32));
        if r < rows {
            let mut vals = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
            let mut ss = 0.0f32;
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let xv = src[((src_row_off + r) * src_stride + src_off + d) as usize];
                    let mut acc = 0.0f32;
                    #[unroll]
                    for tap in 0..keep {
                        let a = r + tap;
                        let mut v = 0.0f32;
                        if a < keep {
                            v = hist[(a * kv_dim + d) as usize];
                        } else {
                            v = src[((src_row_off + a - keep) * src_stride + src_off + d) as usize];
                        }
                        acc += w[(d * kernel + tap) as usize] * v;
                    }
                    acc += w[(d * kernel + keep) as usize] * xv;
                    let y = (xv + acc) * scale;
                    vals[s as usize] = y;
                    ss += y * y;
                }
            }
            let total = plane_sum(ss);
            let mut f = 1.0f32;
            if comptime!(is_l2_clip) {
                f = param / (Sqrt::sqrt(total) + 1e-6f32);
                if f > 1.0f32 {
                    f = 1.0f32;
                }
            } else {
                f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
            }
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    kv_out[((kv_row_off + r) * kv_dim + d) as usize] =
                        bf16::cast_from(vals[s as usize] * f);
                }
            }
        }
        if r < keep {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let a = rows + r;
                    let mut v = 0.0f32;
                    if a < keep {
                        v = hist[(a * kv_dim + d) as usize];
                    } else {
                        v = src[((src_row_off + a - keep) * src_stride + src_off + d) as usize];
                    }
                    next[(r * kv_dim + d) as usize] = v;
                }
            }
        }
    }
}

/// Fused dynamic short-conv (for full-attention K/V) + per-head L2-clip or
/// unit-RMS, reading `x` at cols `0..kv_dim` and dynamic taps at cols
/// `dyn_off..dyn_off+kvh*kernel` of `src`, writing BF16 directly into a KV
/// segment and updating `next` history in one launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dyn_conv_step_kv_bf16_kernel(
    hist: &Array<f32>,
    src: &Array<f32>,
    stat: &Array<f32>,
    kv_out: &mut Array<bf16>,
    next: &mut Array<f32>,
    rows: u32,
    cells: u32,
    src_stride: u32,
    dyn_off: u32,
    src_row_off: u32,
    kv_row_off: u32,
    inv_scale: f32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let keep = comptime!(kernel - 1);
        let steps = comptime!(hd.div_ceil(32));
        if r < rows {
            let mut vals = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
            let mut ss = 0.0f32;
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let xv = src[((src_row_off + r) * src_stride + d) as usize];
                    let mut acc = 0.0f32;
                    #[unroll]
                    for lag in 0..kernel {
                        let a = r + keep - lag;
                        let mut v = 0.0f32;
                        if a < keep {
                            v = hist[(a * kv_dim + d) as usize];
                        } else {
                            v = src[((src_row_off + a - keep) * src_stride + d) as usize];
                        }
                        let ws = stat[(lag * kv_dim + d) as usize];
                        let wd = src[((src_row_off + r) * src_stride + dyn_off + h * kernel + lag)
                            as usize];
                        acc = acc + v * ws + v * wd;
                    }
                    let y = (acc + xv) * inv_scale;
                    vals[s as usize] = y;
                    ss += y * y;
                }
            }
            let total = plane_sum(ss);
            let mut f = 1.0f32;
            if comptime!(is_l2_clip) {
                f = param / (Sqrt::sqrt(total) + 1e-6f32);
                if f > 1.0f32 {
                    f = 1.0f32;
                }
            } else {
                f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
            }
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    kv_out[((kv_row_off + r) * kv_dim + d) as usize] =
                        bf16::cast_from(vals[s as usize] * f);
                }
            }
        }
        if r < keep {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let a = rows + r;
                    let mut v = 0.0f32;
                    if a < keep {
                        v = hist[(a * kv_dim + d) as usize];
                    } else {
                        v = src[((src_row_off + a - keep) * src_stride + d) as usize];
                    }
                    next[(r * kv_dim + d) as usize] = v;
                }
            }
        }
    }
}

/// Standalone fused dynamic short-conv returning f32 `[t, kv_dim]` (used when
/// a call crosses a KV segment boundary so each segment slice is written separately).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dyn_conv_step_f32_kernel(
    hist: &Array<f32>,
    src: &Array<f32>,
    stat: &Array<f32>,
    out: &mut Array<f32>,
    next: &mut Array<f32>,
    rows: u32,
    span: u32,
    src_stride: u32,
    dyn_off: u32,
    inv_scale: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
) {
    let p = ABSOLUTE_POS as u32;
    if p < span {
        let kv_dim = comptime!(kvh * hd);
        let keep = comptime!(kernel - 1);
        let r = p / kv_dim;
        let d = p % kv_dim;
        let h = d / hd;
        if r < rows {
            let xv = src[(r * src_stride + d) as usize];
            let mut acc = 0.0f32;
            #[unroll]
            for lag in 0..kernel {
                let a = r + keep - lag;
                let mut v = 0.0f32;
                if a < keep {
                    v = hist[(a * kv_dim + d) as usize];
                } else {
                    v = src[((a - keep) * src_stride + d) as usize];
                }
                let ws = stat[(lag * kv_dim + d) as usize];
                let wd = src[(r * src_stride + dyn_off + h * kernel + lag) as usize];
                acc = acc + v * ws + v * wd;
            }
            out[p as usize] = (acc + xv) * inv_scale;
        }
        if r < keep {
            let a = rows + r;
            let mut v = 0.0f32;
            if a < keep {
                v = hist[(a * kv_dim + d) as usize];
            } else {
                v = src[((a - keep) * src_stride + d) as usize];
            }
            next[p as usize] = v;
        }
    }
}

/// Per-head L2-clip or unit-RMS writing a slice of `[t, kv_dim]` f32 directly
/// into a BF16 KV segment at `kv_row_off`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scale_into_kv_bf16_kernel(
    x: &Array<f32>,
    kv_out: &mut Array<bf16>,
    cells: u32,
    src_row_off: u32,
    kv_row_off: u32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let steps = comptime!(hd.div_ceil(32));
        let mut ss = 0.0f32;
        for s in 0..steps {
            let j = l + s * 32u32;
            if j < hd {
                let v = x[((src_row_off + r) * kv_dim + h * hd + j) as usize];
                ss += v * v;
            }
        }
        let total = plane_sum(ss);
        let mut f = 1.0f32;
        if comptime!(is_l2_clip) {
            f = param / (Sqrt::sqrt(total) + 1e-6f32);
            if f > 1.0f32 {
                f = 1.0f32;
            }
        } else {
            f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
        }
        for s in 0..steps {
            let j = l + s * 32u32;
            if j < hd {
                let d = h * hd + j;
                let v = x[((src_row_off + r) * kv_dim + d) as usize];
                kv_out[((kv_row_off + r) * kv_dim + d) as usize] = bf16::cast_from(v * f);
            }
        }
    }
}

/// Fused static short-conv + L2-clip/unit-RMS straight into one BF16 KV segment.
#[allow(clippy::too_many_arguments)]
pub fn conv_step_into_kv_bf16(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    src_off: usize,
    w: &Tensor<Bk, 2>,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    scale: f32,
    param: f32,
    kvh: usize,
    hd: usize,
    is_l2_clip: bool,
) -> bool {
    let [t, _] = src.dims();
    conv_step_into_kv_bf16_rows(
        hist,
        src,
        0,
        t,
        src_off,
        w,
        kv_seg,
        kv_cap_rows,
        kv_row_off,
        scale,
        param,
        kvh,
        hd,
        is_l2_clip,
    )
}

/// [`conv_step_into_kv_bf16`] reading `rows` rows starting at `src_row_off` of `src`.
#[allow(clippy::too_many_arguments)]
pub fn conv_step_into_kv_bf16_rows(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    src_row_off: usize,
    rows: usize,
    src_off: usize,
    w: &Tensor<Bk, 2>,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    scale: f32,
    param: f32,
    kvh: usize,
    hd: usize,
    is_l2_clip: bool,
) -> bool {
    let kv_dim = kvh * hd;
    let [src_total_rows, src_stride] = src.dims();
    let [keep, hc] = hist.dims();
    let [wc, kernel] = w.dims();
    check_devices(&[src.device(), hist.device(), w.device()]);
    if !is_f32(src)
        || !is_f32(hist)
        || !is_f32(w)
        || rows == 0
        || src_row_off + rows > src_total_rows
        || kv_dim == 0
        || src_off + kv_dim > src_stride
        || kv_row_off + rows > kv_cap_rows
        || hc != kv_dim
        || wc != kv_dim
        || kernel != keep + 1
        || keep == 0
    {
        return false;
    }
    let client = client_of(src);
    let dev = src.device();
    let (hh, sh, wh) = (
        f32_handle(hist.clone()).expect("f32"),
        f32_handle(src.clone()).expect("f32"),
        f32_handle(w.clone()).expect("f32"),
    );
    let next = client.empty(keep * kv_dim * 4);
    let cells = rows.max(keep) * kvh;
    unsafe {
        conv_step_kv_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(hh, keep * kv_dim),
            ArrayArg::from_raw_parts(sh, src_total_rows * src_stride),
            ArrayArg::from_raw_parts(wh, kv_dim * kernel),
            ArrayArg::from_raw_parts(kv_seg.clone(), kv_cap_rows * kv_dim),
            ArrayArg::from_raw_parts(next.clone(), keep * kv_dim),
            rows as u32,
            cells as u32,
            src_stride as u32,
            src_off as u32,
            src_row_off as u32,
            kv_row_off as u32,
            scale,
            param,
            kvh as u32,
            hd as u32,
            kernel as u32,
            is_l2_clip,
        );
    }
    *hist = tensor_of(client, dev, next, keep, kv_dim);
    true
}

/// Multi-owner 1-row fused static short-conv + L2-clip/unit-RMS straight into
/// each owner's BF16 KV segment, batching up to `GROUPED_CONV_CAP` owners into
/// one launch (`80 * N` launches -> `80` launches per decode token).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn conv_step_kv_bf16_grouped_kernel(
    hists_in: &Sequence<Array<f32>>,
    hists_out: &mut Sequence<Array<f32>>,
    kv_outs: &mut Sequence<Array<bf16>>,
    kv_row_offs: &Sequence<u32>,
    src: &Array<f32>,
    w: &Array<f32>,
    n_owners: u32,
    row0: u32,
    src_stride: u32,
    src_off: u32,
    scale: f32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
    #[comptime] is_l2_clip: bool,
    #[comptime] cap: usize,
) {
    let h = CUBE_POS_X;
    let owner = CUBE_POS_Y;
    if h < kvh && owner < n_owners {
        let l = UNIT_POS_PLANE;
        let kv_dim = comptime!(kvh * hd);
        let keep = comptime!(kernel - 1u32);
        let steps = comptime!(hd.div_ceil(32));
        let row = row0 + owner;
        #[unroll]
        for oi in 0..cap {
            if (oi as u32) == owner {
                let hist = hists_in.index(oi);
                let mut vals = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
                let mut ss = 0.0f32;
                for s in 0..steps {
                    let j = l + s * 32u32;
                    if j < hd {
                        let d = h * hd + j;
                        let xv = src[(row * src_stride + src_off + d) as usize];
                        let mut acc = 0.0f32;
                        #[unroll]
                        for tap in 0..keep {
                            acc += w[(d * kernel + tap) as usize] * hist[(tap * kv_dim + d) as usize];
                        }
                        acc += w[(d * kernel + keep) as usize] * xv;
                        let y = (xv + acc) * scale;
                        vals[s as usize] = y;
                        ss += y * y;
                    }
                }
                let total = plane_sum(ss);
                let mut f = 1.0f32;
                if comptime!(is_l2_clip) {
                    f = param / (Sqrt::sqrt(total) + 1e-6f32);
                    if f > 1.0f32 {
                        f = 1.0f32;
                    }
                } else {
                    f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
                }
                let kv_off = *kv_row_offs.index(oi);
                let kv_out = kv_outs.index_mut(oi);
                for s in 0..steps {
                    let j = l + s * 32u32;
                    if j < hd {
                        let d = h * hd + j;
                        kv_out[(kv_off * kv_dim + d) as usize] =
                            bf16::cast_from(vals[s as usize] * f);
                    }
                }
                let nxt = hists_out.index_mut(oi);
                #[unroll]
                for r in 0..keep {
                    for s in 0..steps {
                        let j = l + s * 32u32;
                        if j < hd {
                            let d = h * hd + j;
                            let v = if r + 1u32 < keep {
                                hist[((r + 1u32) * kv_dim + d) as usize]
                            } else {
                                src[(row * src_stride + src_off + d) as usize]
                            };
                            nxt[(r * kv_dim + d) as usize] = v;
                        }
                    }
                }
            }
        }
    }
}

/// Batched 1-row-per-owner [`conv_step_into_kv_bf16_rows`] across `hists.len()`
/// owners writing directly into each owner's reserved BF16 KV segment slice.
#[allow(clippy::too_many_arguments)]
pub fn conv_step_into_kv_bf16_grouped(
    hists: &mut [&mut Tensor<Bk, 2>],
    src: &Tensor<Bk, 2>,
    src_off: usize,
    w: &Tensor<Bk, 2>,
    kv_targets: &[(&Handle, usize, usize)],
    scale: f32,
    param: f32,
    kvh: usize,
    hd: usize,
    is_l2_clip: bool,
) -> bool {
    let t = hists.len();
    if t == 0 {
        return true;
    }
    let kv_dim = kvh * hd;
    let [src_rows, src_stride] = src.dims();
    let [wc, kernel] = w.dims();
    let dev = src.device();
    if src_rows != t
        || kv_targets.len() != t
        || wc != kv_dim
        || kernel < 2
        || src_off + kv_dim > src_stride
        || !is_f32(src)
        || !is_f32(w)
        || w.device() != dev
    {
        return false;
    }
    let keep = kernel - 1;
    for (h, &(_, cap, row_off)) in hists.iter().zip(kv_targets) {
        if h.dims() != [keep, kv_dim]
            || !is_f32(h)
            || h.device() != dev
            || row_off + 1 > cap
        {
            return false;
        }
    }
    let client = client_of(src);
    let sh = f32_handle(src.clone()).expect("f32");
    let wh = f32_handle(w.clone()).expect("f32");
    let hist_elems = keep * kv_dim;

    let mut row0 = 0usize;
    while row0 < t {
        let n = (t - row0).min(GROUPED_CONV_CAP);
        let mut in_seq = SequenceArg::new();
        let mut out_seq = SequenceArg::new();
        let mut kv_seq = SequenceArg::new();
        let mut off_seq = SequenceArg::new();
        let mut nexts: Vec<Handle> = Vec::with_capacity(n);
        for i in 0..n {
            let hh = f32_handle(hists[row0 + i].clone()).expect("f32");
            let nh = client.empty(hist_elems * 4);
            let (kv_h, kv_cap, kv_off) = kv_targets[row0 + i];
            unsafe {
                in_seq.push(ArrayArg::from_raw_parts(hh, hist_elems));
                out_seq.push(ArrayArg::from_raw_parts(nh.clone(), hist_elems));
                kv_seq.push(ArrayArg::from_raw_parts(kv_h.clone(), kv_cap * kv_dim));
            }
            off_seq.push(kv_off as u32);
            nexts.push(nh);
        }
        let pad_in = f32_handle(hists[row0].clone()).expect("f32");
        let pad_out = nexts[0].clone();
        let (pad_kv, pad_cap, pad_off) = kv_targets[row0];
        for _ in n..GROUPED_CONV_CAP {
            unsafe {
                in_seq.push(ArrayArg::from_raw_parts(pad_in.clone(), hist_elems));
                out_seq.push(ArrayArg::from_raw_parts(pad_out.clone(), hist_elems));
                kv_seq.push(ArrayArg::from_raw_parts(pad_kv.clone(), pad_cap * kv_dim));
            }
            off_seq.push(pad_off as u32);
        }
        unsafe {
            conv_step_kv_bf16_grouped_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(kvh as u32, n as u32, 1),
                CubeDim::new_1d(32),
                in_seq,
                out_seq,
                kv_seq,
                off_seq,
                ArrayArg::from_raw_parts(sh.clone(), t * src_stride),
                ArrayArg::from_raw_parts(wh.clone(), kv_dim * kernel),
                n as u32,
                row0 as u32,
                src_stride as u32,
                src_off as u32,
                scale,
                param,
                kvh as u32,
                hd as u32,
                kernel as u32,
                is_l2_clip,
                GROUPED_CONV_CAP,
            );
        }
        for (i, nh) in nexts.into_iter().enumerate() {
            *hists[row0 + i] = tensor_of(client.clone(), dev.clone(), nh, keep, kv_dim);
        }
        row0 += n;
    }
    true
}

/// Fused dynamic short-conv + L2-clip/unit-RMS straight into one BF16 KV segment.
#[allow(clippy::too_many_arguments)]
pub fn dyn_conv_step_into_kv_bf16(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    dyn_off: usize,
    stat: &Tensor<Bk, 2>,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    kernel: usize,
    is_l2_clip: bool,
) -> bool {
    let [t, _] = src.dims();
    dyn_conv_step_into_kv_bf16_rows(
        hist,
        src,
        0,
        t,
        dyn_off,
        stat,
        kv_seg,
        kv_cap_rows,
        kv_row_off,
        param,
        kvh,
        hd,
        kernel,
        is_l2_clip,
    )
}

/// [`dyn_conv_step_into_kv_bf16`] reading `rows` rows starting at `src_row_off` of `src`.
#[allow(clippy::too_many_arguments)]
pub fn dyn_conv_step_into_kv_bf16_rows(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    src_row_off: usize,
    rows: usize,
    dyn_off: usize,
    stat: &Tensor<Bk, 2>,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    kernel: usize,
    is_l2_clip: bool,
) -> bool {
    let kv_dim = kvh * hd;
    let [src_total_rows, src_stride] = src.dims();
    let [keep, hc] = hist.dims();
    let [sk, sc] = stat.dims();
    check_devices(&[src.device(), hist.device(), stat.device()]);
    if !is_f32(src)
        || !is_f32(hist)
        || !is_f32(stat)
        || rows == 0
        || src_row_off + rows > src_total_rows
        || kv_dim == 0
        || dyn_off < kv_dim
        || dyn_off + kvh * kernel > src_stride
        || kv_row_off + rows > kv_cap_rows
        || hc != kv_dim
        || sk != kernel
        || sc != kv_dim
        || kernel != keep + 1
        || keep == 0
    {
        return false;
    }
    let client = client_of(src);
    let dev = src.device();
    let (hh, sh, sth) = (
        f32_handle(hist.clone()).expect("f32"),
        f32_handle(src.clone()).expect("f32"),
        f32_handle(stat.clone()).expect("f32"),
    );
    let next = client.empty(keep * kv_dim * 4);
    let cells = rows.max(keep) * kvh;
    let inv_scale = 1.0 / ((2 * kernel + 1) as f32).sqrt();
    unsafe {
        dyn_conv_step_kv_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(hh, keep * kv_dim),
            ArrayArg::from_raw_parts(sh, src_total_rows * src_stride),
            ArrayArg::from_raw_parts(sth, kernel * kv_dim),
            ArrayArg::from_raw_parts(kv_seg.clone(), kv_cap_rows * kv_dim),
            ArrayArg::from_raw_parts(next.clone(), keep * kv_dim),
            rows as u32,
            cells as u32,
            src_stride as u32,
            dyn_off as u32,
            src_row_off as u32,
            kv_row_off as u32,
            inv_scale,
            param,
            kvh as u32,
            hd as u32,
            kernel as u32,
            is_l2_clip,
        );
    }
    *hist = tensor_of(client, dev, next, keep, kv_dim);
    true
}

/// Fused dynamic short-conv returning f32 `[t, kv_dim]` (for multi-segment calls).
pub fn dyn_conv_step_strided(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    dyn_off: usize,
    stat: &Tensor<Bk, 2>,
    kvh: usize,
    hd: usize,
    kernel: usize,
) -> Option<Tensor<Bk, 2>> {
    let kv_dim = kvh * hd;
    let [t, src_stride] = src.dims();
    let [keep, hc] = hist.dims();
    let [sk, sc] = stat.dims();
    check_devices(&[src.device(), hist.device(), stat.device()]);
    if !is_f32(src)
        || !is_f32(hist)
        || !is_f32(stat)
        || t == 0
        || kv_dim == 0
        || dyn_off < kv_dim
        || dyn_off + kvh * kernel > src_stride
        || hc != kv_dim
        || sk != kernel
        || sc != kv_dim
        || kernel != keep + 1
        || keep == 0
    {
        return None;
    }
    let client = client_of(src);
    let dev = src.device();
    let (hh, sh, sth) = (
        f32_handle(hist.clone()).expect("f32"),
        f32_handle(src.clone()).expect("f32"),
        f32_handle(stat.clone()).expect("f32"),
    );
    let out = client.empty(t * kv_dim * 4);
    let next = client.empty(keep * kv_dim * 4);
    let span = t.max(keep) * kv_dim;
    let inv_scale = 1.0 / ((2 * kernel + 1) as f32).sqrt();
    unsafe {
        dyn_conv_step_f32_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d((span as u32).div_ceil(ELEMS)),
            CubeDim::new_1d(ELEMS),
            ArrayArg::from_raw_parts(hh, keep * kv_dim),
            ArrayArg::from_raw_parts(sh, t * src_stride),
            ArrayArg::from_raw_parts(sth, kernel * kv_dim),
            ArrayArg::from_raw_parts(out.clone(), t * kv_dim),
            ArrayArg::from_raw_parts(next.clone(), keep * kv_dim),
            t as u32,
            span as u32,
            src_stride as u32,
            dyn_off as u32,
            inv_scale,
            kvh as u32,
            hd as u32,
            kernel as u32,
        );
    }
    *hist = tensor_of(client.clone(), dev.clone(), next, keep, kv_dim);
    Some(tensor_of(client, dev, out, t, kv_dim))
}

/// Write `count` rows starting at `src_row_off` of `x` (`[t, kv_dim]` f32) into
/// `kv_seg` (`[kv_cap_rows, kv_dim]` BF16) at `kv_row_off` with per-head
/// L2-clip or unit-RMS.
#[allow(clippy::too_many_arguments)]
pub fn scale_into_kv_bf16(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    is_l2_clip: bool,
) {
    let kv_dim = kvh * hd;
    let [t, c] = x.dims();
    assert_eq!(c, kv_dim);
    assert!(src_row_off + count <= t);
    assert!(kv_row_off + count <= kv_cap_rows);
    if count == 0 {
        return;
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    let cells = count * kvh;
    unsafe {
        scale_into_kv_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(xh, t * kv_dim),
            ArrayArg::from_raw_parts(kv_seg.clone(), kv_cap_rows * kv_dim),
            cells as u32,
            src_row_off as u32,
            kv_row_off as u32,
            param,
            kvh as u32,
            hd as u32,
            is_l2_clip,
        );
    }
}

#[cube]
fn clamp_e4m3(v: f32) -> e4m3 {
    e4m3::cast_from(max(min(v, 448.0f32), -448.0f32))
}

/// Exact round-to-nearest-even from `f32` to 4-bit E2M1 code (bits 0..3).
#[cube]
fn e2m1_encode_rn(v: f32) -> u32 {
    let a = Abs::abs(v);
    let mut c = 0u32;
    if a > 0.25f32 {
        c = 1u32;
    }
    if a >= 0.75f32 {
        c = 2u32;
    }
    if a > 1.25f32 {
        c = 3u32;
    }
    if a >= 1.75f32 {
        c = 4u32;
    }
    if a > 2.5f32 {
        c = 5u32;
    }
    if a >= 3.5f32 {
        c = 6u32;
    }
    if a > 5.0f32 {
        c = 7u32;
    }
    if v < 0.0f32 {
        c |= 8u32;
    }
    c
}

/// Warp-uniform Four-Over-Six NVFP4 quantization over two independent 16-lane
/// half-warps (`l / 16` in `{0, 1}`), `alpha = 1.0`.
///
/// Returns `(packed_u32, block_scale_e4m3)` where `packed_u32` holds 8 packed
/// 4-bit E2M1 codes for each 8-lane quarter-warp (valid on `l & 7 == 0`) and
/// `block_scale_e4m3` holds the block-16 E4M3 scale (valid on `l & 15 == 0`).
#[cube]
fn quantize_halfwarp_nvfp4_46(y: f32, l: u32) -> (u32, e4m3) {
    let mut amax = Abs::abs(y);
    amax = max(amax, plane_shuffle_xor(amax, 8u32));
    amax = max(amax, plane_shuffle_xor(amax, 4u32));
    amax = max(amax, plane_shuffle_xor(amax, 2u32));
    amax = max(amax, plane_shuffle_xor(amax, 1u32));

    let s6 = clamp_e4m3(amax / 6.0f32);
    let a6 = f32::cast_from(s6);
    let c6 = e2m1_encode_rn(y * recip_or_zero(a6));
    let mut e6 = Abs::abs(e2m1_bits(c6) * a6 - y);
    e6 += plane_shuffle_xor(e6, 8u32);
    e6 += plane_shuffle_xor(e6, 4u32);
    e6 += plane_shuffle_xor(e6, 2u32);
    e6 += plane_shuffle_xor(e6, 1u32);

    let s4 = clamp_e4m3(amax / 4.0f32);
    let a4 = f32::cast_from(s4);
    let c4 = e2m1_encode_rn(y * recip_or_zero(a4));
    let mut e4 = Abs::abs(e2m1_bits(c4) * a4 - y);
    e4 += plane_shuffle_xor(e4, 8u32);
    e4 += plane_shuffle_xor(e4, 4u32);
    e4 += plane_shuffle_xor(e4, 2u32);
    e4 += plane_shuffle_xor(e4, 1u32);

    let mut se = e4m3::cast_from(0.0f32);
    let mut code = 0u32;
    if amax > 0.0f32 {
        se = s6;
        code = c6;
        if e4 < e6 {
            se = s4;
            code = c4;
        }
    }

    let sub8 = l & 7u32;
    let mut packed = code << (sub8 * 4u32);
    packed |= plane_shuffle_xor(packed, 1u32);
    packed |= plane_shuffle_xor(packed, 2u32);
    packed |= plane_shuffle_xor(packed, 4u32);
    (packed, se)
}

/// Fused dynamic short-conv + per-head L2-clip or unit-RMS directly into an
/// unscaled FP8 E4M3 KV segment at `kv_row_off`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dyn_conv_step_kv_fp8_kernel(
    hist: &Array<f32>,
    src: &Array<f32>,
    stat: &Array<f32>,
    kv_out: &mut Array<e4m3>,
    next: &mut Array<f32>,
    rows: u32,
    cells: u32,
    src_stride: u32,
    dyn_off: u32,
    src_row_off: u32,
    kv_row_off: u32,
    inv_scale: f32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let keep = comptime!(kernel - 1);
        let steps = comptime!(hd.div_ceil(32));
        if r < rows {
            let mut vals = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
            let mut ss = 0.0f32;
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let xv = src[((src_row_off + r) * src_stride + d) as usize];
                    let mut acc = 0.0f32;
                    #[unroll]
                    for lag in 0..kernel {
                        let a = r + keep - lag;
                        let mut v = 0.0f32;
                        if a < keep {
                            v = hist[(a * kv_dim + d) as usize];
                        } else {
                            v = src[((src_row_off + a - keep) * src_stride + d) as usize];
                        }
                        let ws = stat[(lag * kv_dim + d) as usize];
                        let wd = src[((src_row_off + r) * src_stride + dyn_off + h * kernel + lag)
                            as usize];
                        acc = acc + v * ws + v * wd;
                    }
                    let y = (acc + xv) * inv_scale;
                    vals[s as usize] = y;
                    ss += y * y;
                }
            }
            let total = plane_sum(ss);
            let mut f = 1.0f32;
            if comptime!(is_l2_clip) {
                f = param / (Sqrt::sqrt(total) + 1e-6f32);
                if f > 1.0f32 {
                    f = 1.0f32;
                }
            } else {
                f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
            }
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    kv_out[((kv_row_off + r) * kv_dim + d) as usize] =
                        clamp_e4m3(vals[s as usize] * f);
                }
            }
        }
        if r < keep {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let a = rows + r;
                    let mut v = 0.0f32;
                    if a < keep {
                        v = hist[(a * kv_dim + d) as usize];
                    } else {
                        v = src[((src_row_off + a - keep) * src_stride + d) as usize];
                    }
                    next[(r * kv_dim + d) as usize] = v;
                }
            }
        }
    }
}

/// Fused dynamic short-conv + per-head L2-clip or unit-RMS directly into a
/// packed NVFP4 KV segment (`codes` `[cap, kv_dim / 8] u32`, `scales` `[cap, kv_dim / 16] e4m3`)
/// with Four-Over-Six MAE selection (`alpha = 1.0`, requires `hd % 16 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dyn_conv_step_kv_nvfp4_kernel(
    hist: &Array<f32>,
    src: &Array<f32>,
    stat: &Array<f32>,
    kv_codes: &mut Array<u32>,
    kv_scales: &mut Array<e4m3>,
    next: &mut Array<f32>,
    rows: u32,
    cells: u32,
    src_stride: u32,
    dyn_off: u32,
    src_row_off: u32,
    kv_row_off: u32,
    inv_scale: f32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let keep = comptime!(kernel - 1);
        let steps = comptime!(hd.div_ceil(32));
        if r < rows {
            let mut vals = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
            let mut ss = 0.0f32;
            for s in 0..steps {
                let j = l + s * 32u32;
                let mut y = 0.0f32;
                if j < hd {
                    let d = h * hd + j;
                    let xv = src[((src_row_off + r) * src_stride + d) as usize];
                    let mut acc = 0.0f32;
                    #[unroll]
                    for lag in 0..kernel {
                        let a = r + keep - lag;
                        let mut v = 0.0f32;
                        if a < keep {
                            v = hist[(a * kv_dim + d) as usize];
                        } else {
                            v = src[((src_row_off + a - keep) * src_stride + d) as usize];
                        }
                        let ws = stat[(lag * kv_dim + d) as usize];
                        let wd = src[((src_row_off + r) * src_stride + dyn_off + h * kernel + lag)
                            as usize];
                        acc = acc + v * ws + v * wd;
                    }
                    y = (acc + xv) * inv_scale;
                    ss += y * y;
                }
                vals[s as usize] = y;
            }
            let total = plane_sum(ss);
            let mut f = 1.0f32;
            if comptime!(is_l2_clip) {
                f = param / (Sqrt::sqrt(total) + 1e-6f32);
                if f > 1.0f32 {
                    f = 1.0f32;
                }
            } else {
                f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
            }
            for s in 0..steps {
                let j = l + s * 32u32;
                let y = vals[s as usize] * f;
                let (packed, se) = quantize_halfwarp_nvfp4_46(y, l);
                if j < hd {
                    let elem_idx = (kv_row_off + r) * kv_dim + h * hd + j;
                    if (l & 7u32) == 0u32 {
                        kv_codes[(elem_idx / 8u32) as usize] = packed;
                    }
                    if (l & 15u32) == 0u32 {
                        kv_scales[(elem_idx / 16u32) as usize] = se;
                    }
                }
            }
        }
        if r < keep {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let a = rows + r;
                    let mut v = 0.0f32;
                    if a < keep {
                        v = hist[(a * kv_dim + d) as usize];
                    } else {
                        v = src[((src_row_off + a - keep) * src_stride + d) as usize];
                    }
                    next[(r * kv_dim + d) as usize] = v;
                }
            }
        }
    }
}

/// Per-head L2-clip or unit-RMS writing a slice of `[t, kv_dim]` f32 directly
/// into an unscaled FP8 E4M3 KV segment at `kv_row_off`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scale_into_kv_fp8_kernel(
    x: &Array<f32>,
    kv_out: &mut Array<e4m3>,
    cells: u32,
    src_row_off: u32,
    kv_row_off: u32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let steps = comptime!(hd.div_ceil(32));
        let mut ss = 0.0f32;
        for s in 0..steps {
            let j = l + s * 32u32;
            if j < hd {
                let v = x[((src_row_off + r) * kv_dim + h * hd + j) as usize];
                ss += v * v;
            }
        }
        let total = plane_sum(ss);
        let mut f = 1.0f32;
        if comptime!(is_l2_clip) {
            f = param / (Sqrt::sqrt(total) + 1e-6f32);
            if f > 1.0f32 {
                f = 1.0f32;
            }
        } else {
            f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
        }
        for s in 0..steps {
            let j = l + s * 32u32;
            if j < hd {
                let d = h * hd + j;
                let v = x[((src_row_off + r) * kv_dim + d) as usize];
                kv_out[((kv_row_off + r) * kv_dim + d) as usize] = clamp_e4m3(v * f);
            }
        }
    }
}

/// Per-head L2-clip or unit-RMS writing a slice of `[t, kv_dim]` f32 directly
/// into a packed NVFP4 KV segment at `kv_row_off` (Four-Over-Six, `alpha = 1.0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scale_into_kv_nvfp4_kernel(
    x: &Array<f32>,
    kv_codes: &mut Array<u32>,
    kv_scales: &mut Array<e4m3>,
    cells: u32,
    src_row_off: u32,
    kv_row_off: u32,
    param: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] is_l2_clip: bool,
) {
    let cell = CUBE_POS_X;
    if cell < cells {
        let l = UNIT_POS_PLANE;
        let r = cell / kvh;
        let h = cell % kvh;
        let kv_dim = comptime!(kvh * hd);
        let steps = comptime!(hd.div_ceil(32));
        let mut ss = 0.0f32;
        for s in 0..steps {
            let j = l + s * 32u32;
            if j < hd {
                let v = x[((src_row_off + r) * kv_dim + h * hd + j) as usize];
                ss += v * v;
            }
        }
        let total = plane_sum(ss);
        let mut f = 1.0f32;
        if comptime!(is_l2_clip) {
            f = param / (Sqrt::sqrt(total) + 1e-6f32);
            if f > 1.0f32 {
                f = 1.0f32;
            }
        } else {
            f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + param);
        }
        for s in 0..steps {
            let j = l + s * 32u32;
            let mut y = 0.0f32;
            if j < hd {
                y = x[((src_row_off + r) * kv_dim + h * hd + j) as usize] * f;
            }
            let (packed, se) = quantize_halfwarp_nvfp4_46(y, l);
            if j < hd {
                let elem_idx = (kv_row_off + r) * kv_dim + h * hd + j;
                if (l & 7u32) == 0u32 {
                    kv_codes[(elem_idx / 8u32) as usize] = packed;
                }
                if (l & 15u32) == 0u32 {
                    kv_scales[(elem_idx / 16u32) as usize] = se;
                }
            }
        }
    }
}

/// Direct f32 -> unscaled FP8 E4M3 quantization into a KV segment slice.
#[cube(launch_unchecked)]
fn quantize_into_kv_fp8_kernel(
    x: &Array<f32>,
    kv_out: &mut Array<e4m3>,
    span: u32,
    src_elem_off: u32,
    kv_elem_off: u32,
) {
    let p = ABSOLUTE_POS as u32;
    if p < span {
        kv_out[(kv_elem_off + p) as usize] = clamp_e4m3(x[(src_elem_off + p) as usize]);
    }
}

/// Direct f32 -> packed NVFP4 (Four-Over-Six, `alpha = 1.0`) quantization into a
/// KV segment slice (`cols % 16 == 0`).
#[cube(launch_unchecked)]
fn quantize_into_kv_nvfp4_kernel(
    x: &Array<f32>,
    kv_codes: &mut Array<u32>,
    kv_scales: &mut Array<e4m3>,
    rows: u32,
    src_row_off: u32,
    kv_row_off: u32,
    #[comptime] cols: u32,
) {
    let r = CUBE_POS_X;
    if r < rows {
        let l = UNIT_POS_PLANE;
        let steps = comptime!(cols.div_ceil(32));
        for s in 0..steps {
            let j = l + s * 32u32;
            let mut y = 0.0f32;
            if j < cols {
                y = x[((src_row_off + r) * cols + j) as usize];
            }
            let (packed, se) = quantize_halfwarp_nvfp4_46(y, l);
            if j < cols {
                let elem_idx = (kv_row_off + r) * cols + j;
                if (l & 7u32) == 0u32 {
                    kv_codes[(elem_idx / 8u32) as usize] = packed;
                }
                if (l & 15u32) == 0u32 {
                    kv_scales[(elem_idx / 16u32) as usize] = se;
                }
            }
        }
    }
}

/// Diagnostic dequantization: unscaled FP8 E4M3 `[rows, cols]` -> f32.
#[cube(launch_unchecked)]
fn dequant_kv_fp8_to_f32_kernel(src: &Array<e4m3>, out: &mut Array<f32>, span: u32) {
    let p = ABSOLUTE_POS as u32;
    if p < span {
        out[p as usize] = f32::cast_from(src[p as usize]);
    }
}

/// Fused dynamic short-conv + L2-clip/unit-RMS straight into one FP8 E4M3 KV segment.
#[allow(clippy::too_many_arguments)]
pub fn dyn_conv_step_into_kv_fp8_rows(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    src_row_off: usize,
    rows: usize,
    dyn_off: usize,
    stat: &Tensor<Bk, 2>,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    kernel: usize,
    is_l2_clip: bool,
) -> bool {
    let kv_dim = kvh * hd;
    let [src_total_rows, src_stride] = src.dims();
    let [keep, hc] = hist.dims();
    let [sk, sc] = stat.dims();
    check_devices(&[src.device(), hist.device(), stat.device()]);
    if !is_f32(src)
        || !is_f32(hist)
        || !is_f32(stat)
        || rows == 0
        || src_row_off + rows > src_total_rows
        || kv_dim == 0
        || dyn_off < kv_dim
        || dyn_off + kvh * kernel > src_stride
        || kv_row_off + rows > kv_cap_rows
        || hc != kv_dim
        || sk != kernel
        || sc != kv_dim
        || kernel != keep + 1
        || keep == 0
    {
        return false;
    }
    let client = client_of(src);
    let dev = src.device();
    let (hh, sh, sth) = (
        f32_handle(hist.clone()).expect("f32"),
        f32_handle(src.clone()).expect("f32"),
        f32_handle(stat.clone()).expect("f32"),
    );
    let next = client.empty(keep * kv_dim * 4);
    let cells = rows.max(keep) * kvh;
    let inv_scale = 1.0 / ((2 * kernel + 1) as f32).sqrt();
    unsafe {
        dyn_conv_step_kv_fp8_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(hh, keep * kv_dim),
            ArrayArg::from_raw_parts(sh, src_total_rows * src_stride),
            ArrayArg::from_raw_parts(sth, kernel * kv_dim),
            ArrayArg::from_raw_parts(kv_seg.clone(), kv_cap_rows * kv_dim),
            ArrayArg::from_raw_parts(next.clone(), keep * kv_dim),
            rows as u32,
            cells as u32,
            src_stride as u32,
            dyn_off as u32,
            src_row_off as u32,
            kv_row_off as u32,
            inv_scale,
            param,
            kvh as u32,
            hd as u32,
            kernel as u32,
            is_l2_clip,
        );
    }
    *hist = tensor_of(client, dev, next, keep, kv_dim);
    true
}

/// Fused dynamic short-conv + L2-clip/unit-RMS straight into one packed NVFP4 KV segment.
#[allow(clippy::too_many_arguments)]
pub fn dyn_conv_step_into_kv_nvfp4_rows(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    src_row_off: usize,
    rows: usize,
    dyn_off: usize,
    stat: &Tensor<Bk, 2>,
    kv_codes: &Handle,
    kv_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    kernel: usize,
    is_l2_clip: bool,
) -> bool {
    let kv_dim = kvh * hd;
    let [src_total_rows, src_stride] = src.dims();
    let [keep, hc] = hist.dims();
    let [sk, sc] = stat.dims();
    check_devices(&[src.device(), hist.device(), stat.device()]);
    if !is_f32(src)
        || !is_f32(hist)
        || !is_f32(stat)
        || rows == 0
        || src_row_off + rows > src_total_rows
        || kv_dim == 0
        || !hd.is_multiple_of(16)
        || dyn_off < kv_dim
        || dyn_off + kvh * kernel > src_stride
        || kv_row_off + rows > kv_cap_rows
        || hc != kv_dim
        || sk != kernel
        || sc != kv_dim
        || kernel != keep + 1
        || keep == 0
    {
        return false;
    }
    let client = client_of(src);
    let dev = src.device();
    let (hh, sh, sth) = (
        f32_handle(hist.clone()).expect("f32"),
        f32_handle(src.clone()).expect("f32"),
        f32_handle(stat.clone()).expect("f32"),
    );
    let next = client.empty(keep * kv_dim * 4);
    let cells = rows.max(keep) * kvh;
    let inv_scale = 1.0 / ((2 * kernel + 1) as f32).sqrt();
    unsafe {
        dyn_conv_step_kv_nvfp4_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(hh, keep * kv_dim),
            ArrayArg::from_raw_parts(sh, src_total_rows * src_stride),
            ArrayArg::from_raw_parts(sth, kernel * kv_dim),
            ArrayArg::from_raw_parts(kv_codes.clone(), kv_cap_rows * (kv_dim / 8)),
            ArrayArg::from_raw_parts(kv_scales.clone(), kv_cap_rows * (kv_dim / 16)),
            ArrayArg::from_raw_parts(next.clone(), keep * kv_dim),
            rows as u32,
            cells as u32,
            src_stride as u32,
            dyn_off as u32,
            src_row_off as u32,
            kv_row_off as u32,
            inv_scale,
            param,
            kvh as u32,
            hd as u32,
            kernel as u32,
            is_l2_clip,
        );
    }
    *hist = tensor_of(client, dev, next, keep, kv_dim);
    true
}

/// Write `count` rows starting at `src_row_off` of `x` (`[t, kv_dim]` f32) into
/// `kv_seg` (`[kv_cap_rows, kv_dim]` FP8 E4M3) at `kv_row_off` with per-head
/// L2-clip or unit-RMS.
#[allow(clippy::too_many_arguments)]
pub fn scale_into_kv_fp8(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    is_l2_clip: bool,
) {
    let kv_dim = kvh * hd;
    let [t, c] = x.dims();
    assert_eq!(c, kv_dim);
    assert!(src_row_off + count <= t);
    assert!(kv_row_off + count <= kv_cap_rows);
    if count == 0 {
        return;
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    let cells = count * kvh;
    unsafe {
        scale_into_kv_fp8_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(xh, t * kv_dim),
            ArrayArg::from_raw_parts(kv_seg.clone(), kv_cap_rows * kv_dim),
            cells as u32,
            src_row_off as u32,
            kv_row_off as u32,
            param,
            kvh as u32,
            hd as u32,
            is_l2_clip,
        );
    }
}

/// Write `count` rows starting at `src_row_off` of `x` (`[t, kv_dim]` f32) into
/// packed NVFP4 (`kv_codes` + `kv_scales`) at `kv_row_off` with per-head
/// L2-clip or unit-RMS (Four-Over-Six, `alpha = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn scale_into_kv_nvfp4(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    kv_codes: &Handle,
    kv_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    param: f32,
    kvh: usize,
    hd: usize,
    is_l2_clip: bool,
) {
    let kv_dim = kvh * hd;
    let [t, c] = x.dims();
    assert_eq!(c, kv_dim);
    assert!(hd.is_multiple_of(16), "NVFP4 requires head_dim % 16 == 0");
    assert!(src_row_off + count <= t);
    assert!(kv_row_off + count <= kv_cap_rows);
    if count == 0 {
        return;
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    let cells = count * kvh;
    unsafe {
        scale_into_kv_nvfp4_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(cells as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(xh, t * kv_dim),
            ArrayArg::from_raw_parts(kv_codes.clone(), kv_cap_rows * (kv_dim / 8)),
            ArrayArg::from_raw_parts(kv_scales.clone(), kv_cap_rows * (kv_dim / 16)),
            cells as u32,
            src_row_off as u32,
            kv_row_off as u32,
            param,
            kvh as u32,
            hd as u32,
            is_l2_clip,
        );
    }
}

/// Quantize `count` rows of `x` (`[t, cols]` f32) directly into unscaled FP8 E4M3
/// segment `kv_seg` at `kv_row_off`.
pub fn quantize_into_kv_fp8(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    kv_seg: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
) {
    let [t, cols] = x.dims();
    assert!(src_row_off + count <= t);
    assert!(kv_row_off + count <= kv_cap_rows);
    if count == 0 {
        return;
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    let span = count * cols;
    unsafe {
        quantize_into_kv_fp8_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d((span as u32).div_ceil(ELEMS)),
            CubeDim::new_1d(ELEMS),
            ArrayArg::from_raw_parts(xh, t * cols),
            ArrayArg::from_raw_parts(kv_seg.clone(), kv_cap_rows * cols),
            span as u32,
            (src_row_off * cols) as u32,
            (kv_row_off * cols) as u32,
        );
    }
}

/// Quantize `count` rows of `x` (`[t, cols]` f32) directly into packed NVFP4
/// (`kv_codes` + `kv_scales`, Four-Over-Six, `alpha = 1.0`) at `kv_row_off`.
pub fn quantize_into_kv_nvfp4(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    kv_codes: &Handle,
    kv_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
) {
    let [t, cols] = x.dims();
    assert!(cols.is_multiple_of(16), "NVFP4 requires cols % 16 == 0");
    assert!(src_row_off + count <= t);
    assert!(kv_row_off + count <= kv_cap_rows);
    if count == 0 {
        return;
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    unsafe {
        quantize_into_kv_nvfp4_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            &client,
            CubeCount::new_1d(count as u32),
            CubeDim::new_1d(PLANE),
            ArrayArg::from_raw_parts(xh, t * cols),
            ArrayArg::from_raw_parts(kv_codes.clone(), kv_cap_rows * (cols / 8)),
            ArrayArg::from_raw_parts(kv_scales.clone(), kv_cap_rows * (cols / 16)),
            count as u32,
            src_row_off as u32,
            kv_row_off as u32,
            cols as u32,
        );
    }
}

/// Diagnostic readback: dequantize the first `rows` of an FP8 E4M3 segment to f32.
pub fn dequant_kv_fp8_to_f32(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    dev: &burn::backend::cuda::CudaDevice,
    src: &Handle,
    rows: usize,
    cols: usize,
) -> Tensor<Bk, 2> {
    let span = rows * cols;
    let out = client.empty(span * 4);
    if span > 0 {
        unsafe {
            dequant_kv_fp8_to_f32_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::new_1d((span as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(src.clone(), span),
                ArrayArg::from_raw_parts(out.clone(), span),
                span as u32,
            );
        }
    }
    tensor_of(client.clone(), dev.clone(), out, rows, cols)
}

#[cube(launch_unchecked)]
fn copy_u32_kernel(src: &Array<u32>, dst: &mut Array<u32>, len: u32) {
    let i = ABSOLUTE_POS;
    if i < len as usize {
        dst[i] = src[i];
    }
}

/// Device-to-device copy of `bytes` from `src` into a fresh `Handle` with zero
/// host synchronization for 4-byte-aligned buffers.
pub(super) fn clone_device_buf(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    src: &Handle,
    bytes: usize,
) -> Handle {
    if bytes == 0 {
        return client.empty(0);
    }
    if bytes.is_multiple_of(4) {
        let words = bytes / 4;
        let dst = client.empty(bytes);
        const ELEMS: u32 = 256;
        let blocks = words.div_ceil(ELEMS as usize) as u32;
        unsafe {
            copy_u32_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(src.clone(), words),
                ArrayArg::from_raw_parts(dst.clone(), words),
                words as u32,
            );
        }
        return dst;
    }
    let raw = client
        .read_one(src.clone())
        .expect("read small unaligned KV buffer for CoW clone");
    client.create_from_slice(&raw[..bytes])
}

// =============================================================================
// Token-block-16 pre-transposed V^T NVFP4 writers, decoder, and tail retract
// =============================================================================
// Layout per page of `tile` rows (`tile % 64 == 0`, `tiles_64 = tile / 64`):
//   vt_codes  : `[tiles_64, kv_dim, 8]` u32  (64 E2M1 nibbles along tokens)
//   vt_scales : `[tiles_64, kv_dim, 4]` e4m3 (4 block-16 scales; 1 u32 / dim)
// Identical byte footprint to token-major NVFP4 (`tile * kv_dim / 2` codes,
// `tile * kv_dim / 16` scales). A 16-row `v_tail_f32` staging buffer per `Kv`
// holds the active incomplete 16-token sub-block so single-token decode appends
// never compound NVFP4 re-quantization error while every attention kernel sees
// valid V^T up to `self.last` with zero tail branching.

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pack_v_into_kv_nvfp4_vt_kernel(
    x: &Array<f32>,
    v_tail_f32: &mut Array<f32>,
    vt_codes: &mut Array<u32>,
    vt_scales: &mut Array<e4m3>,
    tb_start: u32,
    src_row_off: u32,
    kv_row_off: u32,
    count: u32,
    eps: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] do_rms: bool,
) {
    let cell = CUBE_POS_X;
    let b_idx = cell / kvh;
    let h = cell % kvh;
    let tb = tb_start + b_idx;
    let kv_dim = comptime!(kvh * hd);
    let steps = comptime!(hd.div_ceil(32));

    let u = UNIT_POS_X;
    let warp = u / 32u32;
    let l = UNIT_POS_PLANE;

    let block_row0 = tb * 16u32;
    let end_row = kv_row_off + count;
    let r_lo = select(kv_row_off > block_row0, kv_row_off - block_row0, 0u32);
    let r_hi = select(end_row < block_row0 + 16u32, end_row - block_row0, 16u32);
    let save_tail = r_hi < 16u32;
    let is_last_block = (block_row0 + 16u32) >= end_row;

    let mut sm = SharedMemory::<f32>::new(comptime!((16 * hd) as usize));

    #[unroll]
    for it in 0..4u32 {
        let r = warp + it * 4u32;
        if r < r_lo {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    sm[(r * hd + j) as usize] = v_tail_f32[(r * kv_dim + h * hd + j) as usize];
                }
            }
        } else if r < r_hi {
            let src_r = src_row_off + (block_row0 + r - kv_row_off);
            let mut f = 1.0f32;
            if comptime!(do_rms) {
                let mut ss = 0.0f32;
                for s in 0..steps {
                    let j = l + s * 32u32;
                    if j < hd {
                        let v = x[(src_r * kv_dim + h * hd + j) as usize];
                        ss += v * v;
                    }
                }
                let total = plane_sum(ss);
                f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + eps);
            }
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let y = x[(src_r * kv_dim + h * hd + j) as usize] * f;
                    sm[(r * hd + j) as usize] = y;
                    if save_tail {
                        v_tail_f32[(r * kv_dim + h * hd + j) as usize] = y;
                    }
                }
            }
        } else {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    sm[(r * hd + j) as usize] = 0.0f32;
                }
            }
        }
    }

    sync_cube();

    let hw = u / 16u32;
    let lane16 = u & 15u32;
    let t64 = tb / 4u32;
    let sub = tb & 3u32;
    let c_steps = comptime!(hd / 8);
    for cs in 0..c_steps {
        let j = hw + cs * 8u32;
        let y = sm[(lane16 * hd + j) as usize];
        let (packed, se) = quantize_halfwarp_nvfp4_46(y, l);
        let vt_idx = t64 * kv_dim + h * hd + j;
        if lane16 == 0u32 {
            vt_codes[(vt_idx * 8u32 + sub * 2u32) as usize] = packed;
            vt_scales[(vt_idx * 4u32 + sub) as usize] = se;
            if is_last_block {
                let mut z = sub + 1u32;
                while z < 4u32 {
                    vt_codes[(vt_idx * 8u32 + z * 2u32) as usize] = 0u32;
                    vt_codes[(vt_idx * 8u32 + z * 2u32 + 1u32) as usize] = 0u32;
                    vt_scales[(vt_idx * 4u32 + z) as usize] = e4m3::cast_from(0.0f32);
                    z += 1u32;
                }
            }
        }
        if lane16 == 8u32 {
            vt_codes[(vt_idx * 8u32 + sub * 2u32 + 1u32) as usize] = packed;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_pack_v_into_kv_nvfp4_vt(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    v_tail_f32: &Handle,
    vt_codes: &Handle,
    vt_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    eps: f32,
    kvh: usize,
    hd: usize,
    do_rms: bool,
) {
    let kv_dim = kvh * hd;
    let [t, c] = x.dims();
    assert_eq!(c, kv_dim);
    assert!(hd.is_multiple_of(16), "NVFP4 V^T requires hd % 16 == 0");
    assert!(
        kv_cap_rows.is_multiple_of(64),
        "NVFP4 V^T requires kv_cap_rows ({kv_cap_rows}) % 64 == 0"
    );
    assert!(src_row_off + count <= t);
    assert!(kv_row_off + count <= kv_cap_rows);
    if count == 0 {
        return;
    }
    let client = client_of(x);
    let xh = f32_handle(x.clone()).expect("f32");
    let code_words = kv_cap_rows * (kv_dim / 8);
    let scale_bytes = kv_cap_rows * (kv_dim / 16);

    // Split a leading partial block from subsequent blocks so `v_tail_f32` is
    // never simultaneously read (for the leading block) and overwritten (for a
    // trailing partial block) across CTAs in one launch.
    let mut cur_src = src_row_off;
    let mut cur_kv = kv_row_off;
    let mut rem = count;
    while rem > 0 {
        let tb0 = cur_kv / 16;
        let tb_last = (cur_kv + rem - 1) / 16;
        let step = if !cur_kv.is_multiple_of(16) && tb0 != tb_last {
            16 - (cur_kv % 16)
        } else {
            rem
        };
        let n_blocks = (cur_kv + step - 1) / 16 - tb0 + 1;
        unsafe {
            pack_v_into_kv_nvfp4_vt_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((n_blocks * kvh) as u32),
                CubeDim::new_1d(128),
                ArrayArg::from_raw_parts(xh.clone(), t * kv_dim),
                ArrayArg::from_raw_parts(v_tail_f32.clone(), 16 * kv_dim),
                ArrayArg::from_raw_parts(vt_codes.clone(), code_words),
                ArrayArg::from_raw_parts(vt_scales.clone(), scale_bytes),
                tb0 as u32,
                cur_src as u32,
                cur_kv as u32,
                step as u32,
                eps,
                kvh as u32,
                hd as u32,
                do_rms,
            );
        }
        cur_src += step;
        cur_kv += step;
        rem -= step;
    }
}

/// Unit-RMS scale and pack `count` rows of V (`[t, kv_dim]` f32) into token-block-16
/// pre-transposed NVFP4 `V^T` (`vt_codes` + `vt_scales`) at `kv_row_off`.
#[allow(clippy::too_many_arguments)]
pub fn scale_v_into_kv_nvfp4_vt(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    v_tail_f32: &Handle,
    vt_codes: &Handle,
    vt_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    eps: f32,
    kvh: usize,
    hd: usize,
) {
    launch_pack_v_into_kv_nvfp4_vt(
        x,
        src_row_off,
        count,
        v_tail_f32,
        vt_codes,
        vt_scales,
        kv_cap_rows,
        kv_row_off,
        eps,
        kvh,
        hd,
        true,
    );
}

/// Unscaled pack of `count` rows of V (`[t, cols]` f32) into token-block-16
/// pre-transposed NVFP4 `V^T` (`vt_codes` + `vt_scales`) at `kv_row_off`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_v_into_kv_nvfp4_vt(
    x: &Tensor<Bk, 2>,
    src_row_off: usize,
    count: usize,
    v_tail_f32: &Handle,
    vt_codes: &Handle,
    vt_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
) {
    let cols = x.dims()[1];
    assert!(cols.is_multiple_of(16), "NVFP4 V^T requires cols % 16 == 0");
    let hd_eff = if cols.is_multiple_of(128) { 128 } else { 16 };
    let kvh_eff = cols / hd_eff;
    launch_pack_v_into_kv_nvfp4_vt(
        x,
        src_row_off,
        count,
        v_tail_f32,
        vt_codes,
        vt_scales,
        kv_cap_rows,
        kv_row_off,
        0.0,
        kvh_eff,
        hd_eff,
        false,
    );
}

/// Single-row fused dynamic short-conv + unit-RMS + `v_tail_f32` update +
/// token-block-16 `V^T` NVFP4 pack in one kernel launch (decode fast path).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dyn_conv_step_kv_nvfp4_vt_decode_kernel(
    hist: &Array<f32>,
    src: &Array<f32>,
    stat: &Array<f32>,
    v_tail_f32: &mut Array<f32>,
    vt_codes: &mut Array<u32>,
    vt_scales: &mut Array<e4m3>,
    next: &mut Array<f32>,
    src_stride: u32,
    dyn_off: u32,
    src_row_off: u32,
    kv_row_off: u32,
    inv_scale: f32,
    eps: f32,
    #[comptime] kvh: u32,
    #[comptime] hd: u32,
    #[comptime] kernel: u32,
) {
    let h = CUBE_POS_X;
    let kv_dim = comptime!(kvh * hd);
    let keep = comptime!(kernel - 1);
    let steps = comptime!(hd.div_ceil(32));

    let u = UNIT_POS_X;
    let warp = u / 32u32;
    let l = UNIT_POS_PLANE;

    let tb = kv_row_off / 16u32;
    let r_tail = kv_row_off & 15u32;
    let mut sm = SharedMemory::<f32>::new(comptime!((16 * hd) as usize));

    if warp == 0u32 {
        let mut vals = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
        let mut ss = 0.0f32;
        for s in 0..steps {
            let j = l + s * 32u32;
            let mut y = 0.0f32;
            if j < hd {
                let d = h * hd + j;
                let xv = src[(src_row_off * src_stride + d) as usize];
                let mut acc = 0.0f32;
                #[unroll]
                for lag in 0..kernel {
                    let a = keep - lag;
                    let mut v = 0.0f32;
                    if a < keep {
                        v = hist[(a * kv_dim + d) as usize];
                    } else {
                        v = src[(src_row_off * src_stride + d) as usize];
                    }
                    let ws = stat[(lag * kv_dim + d) as usize];
                    let wd =
                        src[(src_row_off * src_stride + dyn_off + h * kernel + lag) as usize];
                    acc = acc + v * ws + v * wd;
                }
                y = (acc + xv) * inv_scale;
                ss += y * y;
            }
            vals[s as usize] = y;
        }
        let total = plane_sum(ss);
        let f = 1.0f32 / Sqrt::sqrt(total / f32::cast_from(hd) + eps);
        for s in 0..steps {
            let j = l + s * 32u32;
            if j < hd {
                let y = vals[s as usize] * f;
                sm[(r_tail * hd + j) as usize] = y;
                if r_tail < 15u32 {
                    v_tail_f32[(r_tail * kv_dim + h * hd + j) as usize] = y;
                }
            }
        }
        #[unroll]
        for rk in 0..keep {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    let d = h * hd + j;
                    let a = 1u32 + rk;
                    let mut v = 0.0f32;
                    if a < keep {
                        v = hist[(a * kv_dim + d) as usize];
                    } else {
                        v = src[(src_row_off * src_stride + d) as usize];
                    }
                    next[(rk * kv_dim + d) as usize] = v;
                }
            }
        }
    }

    #[unroll]
    for it in 0..4u32 {
        let r = warp + it * 4u32;
        if r < r_tail {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    sm[(r * hd + j) as usize] = v_tail_f32[(r * kv_dim + h * hd + j) as usize];
                }
            }
        } else if r > r_tail {
            for s in 0..steps {
                let j = l + s * 32u32;
                if j < hd {
                    sm[(r * hd + j) as usize] = 0.0f32;
                }
            }
        }
    }

    sync_cube();

    let hw = u / 16u32;
    let lane16 = u & 15u32;
    let t64 = tb / 4u32;
    let sub = tb & 3u32;
    let c_steps = comptime!(hd / 8);
    for cs in 0..c_steps {
        let j = hw + cs * 8u32;
        let y = sm[(lane16 * hd + j) as usize];
        let (packed, se) = quantize_halfwarp_nvfp4_46(y, l);
        let vt_idx = t64 * kv_dim + h * hd + j;
        if lane16 == 0u32 {
            vt_codes[(vt_idx * 8u32 + sub * 2u32) as usize] = packed;
            vt_scales[(vt_idx * 4u32 + sub) as usize] = se;
            let mut z = sub + 1u32;
            while z < 4u32 {
                vt_codes[(vt_idx * 8u32 + z * 2u32) as usize] = 0u32;
                vt_codes[(vt_idx * 8u32 + z * 2u32 + 1u32) as usize] = 0u32;
                vt_scales[(vt_idx * 4u32 + z) as usize] = e4m3::cast_from(0.0f32);
                z += 1u32;
            }
        }
        if lane16 == 8u32 {
            vt_codes[(vt_idx * 8u32 + sub * 2u32 + 1u32) as usize] = packed;
        }
    }
}

/// Fused dynamic short-conv + unit-RMS into token-block-16 pre-transposed `V^T`
/// NVFP4 segment at `kv_row_off`. Runs a single fused launch for decode
/// (`rows == 1`) and `dyn_conv_step_strided` + `scale_v_into_kv_nvfp4_vt` for
/// multi-row prefill chunks.
#[allow(clippy::too_many_arguments)]
pub fn dyn_conv_step_into_kv_nvfp4_vt_rows(
    hist: &mut Tensor<Bk, 2>,
    src: &Tensor<Bk, 2>,
    src_row_off: usize,
    rows: usize,
    dyn_off: usize,
    stat: &Tensor<Bk, 2>,
    v_tail_f32: &Handle,
    vt_codes: &Handle,
    vt_scales: &Handle,
    kv_cap_rows: usize,
    kv_row_off: usize,
    eps: f32,
    kvh: usize,
    hd: usize,
    kernel: usize,
) -> bool {
    let kv_dim = kvh * hd;
    let [src_total_rows, src_stride] = src.dims();
    let [keep, hc] = hist.dims();
    let [sk, sc] = stat.dims();
    check_devices(&[src.device(), hist.device(), stat.device()]);
    if !is_f32(src)
        || !is_f32(hist)
        || !is_f32(stat)
        || rows == 0
        || src_row_off + rows > src_total_rows
        || kv_dim == 0
        || !hd.is_multiple_of(16)
        || !kv_cap_rows.is_multiple_of(64)
        || dyn_off < kv_dim
        || dyn_off + kvh * kernel > src_stride
        || kv_row_off + rows > kv_cap_rows
        || hc != kv_dim
        || sk != kernel
        || sc != kv_dim
        || kernel != keep + 1
        || keep == 0
    {
        return false;
    }

    if rows == 1 {
        let client = client_of(src);
        let dev = src.device();
        let next = client.empty(keep * kv_dim * 4);
        let inv_scale = 1.0f32 / (kernel as f32).sqrt();
        unsafe {
            dyn_conv_step_kv_nvfp4_vt_decode_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d(kvh as u32),
                CubeDim::new_1d(128),
                ArrayArg::from_raw_parts(f32_handle(hist.clone()).expect("f32"), keep * kv_dim),
                ArrayArg::from_raw_parts(
                    f32_handle(src.clone()).expect("f32"),
                    src_total_rows * src_stride,
                ),
                ArrayArg::from_raw_parts(f32_handle(stat.clone()).expect("f32"), kernel * kv_dim),
                ArrayArg::from_raw_parts(v_tail_f32.clone(), 16 * kv_dim),
                ArrayArg::from_raw_parts(vt_codes.clone(), kv_cap_rows * (kv_dim / 8)),
                ArrayArg::from_raw_parts(vt_scales.clone(), kv_cap_rows * (kv_dim / 16)),
                ArrayArg::from_raw_parts(next.clone(), keep * kv_dim),
                src_stride as u32,
                dyn_off as u32,
                src_row_off as u32,
                kv_row_off as u32,
                inv_scale,
                eps,
                kvh as u32,
                hd as u32,
                kernel as u32,
            );
        }
        *hist = tensor_of(client, dev, next, keep, kv_dim);
        return true;
    }

    let sliced;
    let src_ref = if src_row_off == 0 && rows == src_total_rows {
        src
    } else {
        sliced = src.clone().slice([src_row_off..src_row_off + rows, 0..src_stride]);
        &sliced
    };
    let Some(v_f32) = dyn_conv_step_strided(hist, src_ref, dyn_off, stat, kvh, hd, kernel) else {
        return false;
    };
    scale_v_into_kv_nvfp4_vt(
        &v_f32,
        0,
        rows,
        v_tail_f32,
        vt_codes,
        vt_scales,
        kv_cap_rows,
        kv_row_off,
        eps,
        kvh,
        hd,
    );
    true
}

#[cube(launch_unchecked)]
fn dequantize_nvfp4_vt_kernel(
    vt_codes: &Array<u32>,
    vt_scales: &Array<e4m3>,
    out: &mut Array<f32>,
    filled: u32,
    cols: u32,
) {
    let idx = ABSOLUTE_POS as u32;
    let total = filled * cols;
    if idx < total {
        let row = idx / cols;
        let c = idx % cols;
        let t64 = row / 64u32;
        let r64 = row & 63u32;
        let sub = r64 / 16u32;
        let w = r64 / 8u32;
        let nib = r64 & 7u32;
        let vt_idx = t64 * cols + c;
        let word = vt_codes[(vt_idx * 8u32 + w) as usize];
        let code = (word >> (nib * 4u32)) & 0xFu32;
        let sc = f32::cast_from(vt_scales[(vt_idx * 4u32 + sub) as usize]);
        out[idx as usize] = e2m1_bits(code) * sc;
    }
}

/// Diagnostic readback: dequantize the first `filled` rows of a token-block-16
/// `V^T` NVFP4 segment into `[filled, cols]` f32.
pub fn dequantize_nvfp4_vt(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    vt_codes: &Handle,
    vt_scales: &Handle,
    kv_cap_rows: usize,
    filled: usize,
    cols: usize,
) -> Handle {
    assert!(kv_cap_rows.is_multiple_of(64));
    assert!(filled <= kv_cap_rows);
    let total = filled * cols;
    let out = client.empty(total * 4);
    if total > 0 {
        unsafe {
            dequantize_nvfp4_vt_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(vt_codes.clone(), kv_cap_rows * (cols / 8)),
                ArrayArg::from_raw_parts(vt_scales.clone(), kv_cap_rows * (cols / 16)),
                ArrayArg::from_raw_parts(out.clone(), total),
                filled as u32,
                cols as u32,
            );
        }
    }
    out
}

/// After `Kv::truncate` to `new_last > 0` in the last segment, restore/repack
/// the partial 16-token sub-block (if `new_last % 16 != 0`) and zero trailing
/// sub-block scales inside that 64-token tile so no stale scales remain.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn truncate_kv_nvfp4_vt_tail_kernel(
    v_tail_f32: &mut Array<f32>,
    vt_codes: &mut Array<u32>,
    vt_scales: &mut Array<e4m3>,
    new_last: u32,
    same_block: u32,
    #[comptime] cols: u32,
) {
    let hw_global = CUBE_POS_X * 8u32 + UNIT_POS_X / 16u32;
    let lane16 = UNIT_POS_X & 15u32;
    let l = UNIT_POS_PLANE;
    if hw_global < cols {
        let r = new_last & 15u32;
        if r > 0u32 {
            let tb = new_last / 16u32;
            let t64 = tb / 4u32;
            let sub = tb & 3u32;
            let vt_idx = t64 * cols + hw_global;
            let mut y = 0.0f32;
            if lane16 < r {
                if same_block != 0u32 {
                    y = v_tail_f32[(lane16 * cols + hw_global) as usize];
                } else {
                    let w = sub * 2u32 + lane16 / 8u32;
                    let nib = lane16 & 7u32;
                    let word = vt_codes[(vt_idx * 8u32 + w) as usize];
                    let code = (word >> (nib * 4u32)) & 0xFu32;
                    let sc = f32::cast_from(vt_scales[(vt_idx * 4u32 + sub) as usize]);
                    y = e2m1_bits(code) * sc;
                    v_tail_f32[(lane16 * cols + hw_global) as usize] = y;
                }
            }
            let (packed, se) = quantize_halfwarp_nvfp4_46(y, l);
            if lane16 == 0u32 {
                vt_codes[(vt_idx * 8u32 + sub * 2u32) as usize] = packed;
                vt_scales[(vt_idx * 4u32 + sub) as usize] = se;
                let mut z = sub + 1u32;
                while z < 4u32 {
                    vt_codes[(vt_idx * 8u32 + z * 2u32) as usize] = 0u32;
                    vt_codes[(vt_idx * 8u32 + z * 2u32 + 1u32) as usize] = 0u32;
                    vt_scales[(vt_idx * 4u32 + z) as usize] = e4m3::cast_from(0.0f32);
                    z += 1u32;
                }
            }
            if lane16 == 8u32 {
                vt_codes[(vt_idx * 8u32 + sub * 2u32 + 1u32) as usize] = packed;
            }
        } else {
            // Landed cleanly on a 16-token boundary; zero any trailing
            // sub-block codes and scales inside the same 64-token tile.
            let last_tb = (new_last - 1u32) / 16u32;
            let t64 = last_tb / 4u32;
            let last_sub = last_tb & 3u32;
            if lane16 == 0u32 {
                let vt_idx = t64 * cols + hw_global;
                let mut z = last_sub + 1u32;
                while z < 4u32 {
                    vt_codes[(vt_idx * 8u32 + z * 2u32) as usize] = 0u32;
                    vt_codes[(vt_idx * 8u32 + z * 2u32 + 1u32) as usize] = 0u32;
                    vt_scales[(vt_idx * 4u32 + z) as usize] = e4m3::cast_from(0.0f32);
                    z += 1u32;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn truncate_kv_nvfp4_vt_tail(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    v_tail_f32: &Handle,
    vt_codes: &Handle,
    vt_scales: &Handle,
    kv_cap_rows: usize,
    new_last: usize,
    same_block: bool,
    cols: usize,
) {
    if new_last == 0 {
        return;
    }
    assert!(kv_cap_rows.is_multiple_of(64));
    assert!(cols.is_multiple_of(8));
    unsafe {
        truncate_kv_nvfp4_vt_tail_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::new_1d((cols / 8) as u32),
            CubeDim::new_1d(128),
            ArrayArg::from_raw_parts(v_tail_f32.clone(), 16 * cols),
            ArrayArg::from_raw_parts(vt_codes.clone(), kv_cap_rows * (cols / 8)),
            ArrayArg::from_raw_parts(vt_scales.clone(), kv_cap_rows * (cols / 16)),
            new_last as u32,
            u32::from(same_block),
            cols as u32,
        );
    }
}

/// Per-row sequence positions for [`attn_qrs_prep_with_pos`].
pub enum RowPos<'a> {
    /// Consecutive positions `first .. first + t` of one sequence.
    Consecutive(usize),
    /// Device `[t]` `u32` buffer carrying each row's absolute position (used for
    /// grouped decode across heterogeneous-position residents).
    DeviceBuf(&'a Handle),
}

/// Fused Q/Rel/Sink prep directly from a packed `[t, stride]` projection
/// buffer: applies `q_scale` + L2-clip + optional inline log-scale to `q`,
/// `rel_scale` + L2-clip + optional inline log-scale into padded BF16 `rel`,
/// and extracts `sinks` (`[t, heads]`) in one launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attn_qrs_prep_kernel<Q: Float>(
    packed: &Array<f32>,
    q_scale: &Array<f32>,
    rel_scale: &Array<f32>,
    row_pos: &Array<u32>,
    q_out: &mut Array<Q>,
    rel_out: &mut Array<bf16>,
    sinks_out: &mut Array<f32>,
    rows: u32,
    pad_cells: u32,
    stride: u32,
    rel_off: u32,
    sink_off: u32,
    qk_clip: f32,
    rel_clip: f32,
    first_pos: u32,
    log_alpha: f32,
    log_floor: f32,
    #[comptime] heads: u32,
    #[comptime] hd: u32,
    #[comptime] d_rel: u32,
    #[comptime] d_rel_pad: u32,
    #[comptime] use_log_scale: bool,
    #[comptime] pos_from_buf: bool,
) {
    let cell = CUBE_POS_X;
    let l = UNIT_POS_PLANE;
    let live_cells = rows * heads;
    if cell < live_cells {
        let r = cell / heads;
        let h = cell % heads;
        let mut tau = 1.0f32;
        if comptime!(use_log_scale) {
            let pos = if comptime!(pos_from_buf) {
                row_pos[r as usize]
            } else {
                first_pos + r
            };
            let mut p = f32::cast_from(pos + 1u32) / log_floor;
            if p < 1.0f32 {
                p = 1.0f32;
            }
            tau = 1.0f32 + log_alpha * Log::ln(p);
        }
        // Q: [r, h, 0..hd]
        let steps_q = comptime!(hd.div_ceil(32));
        let mut qv = Array::<f32>::new(comptime!(hd.div_ceil(32) as usize));
        let mut qss = 0.0f32;
        for s in 0..steps_q {
            let j = l + s * 32u32;
            if j < hd {
                let c = h * hd + j;
                let v = packed[(r * stride + c) as usize] * q_scale[c as usize];
                qv[s as usize] = v;
                qss += v * v;
            }
        }
        let mut qf = qk_clip / (Sqrt::sqrt(plane_sum(qss)) + 1e-6f32);
        if qf > 1.0f32 {
            qf = 1.0f32;
        }
        qf *= tau;
        for s in 0..steps_q {
            let j = l + s * 32u32;
            if j < hd {
                q_out[(cell * hd + j) as usize] = Q::cast_from(qv[s as usize] * qf);
            }
        }
        // Rel: [r, h, 0..d_rel] -> padded BF16 [cell, 0..d_rel_pad]
        let steps_r = comptime!(d_rel_pad.div_ceil(32));
        let mut rv = Array::<f32>::new(comptime!(d_rel_pad.div_ceil(32) as usize));
        let mut rss = 0.0f32;
        for s in 0..steps_r {
            let j = l + s * 32u32;
            if j < d_rel {
                let c = h * d_rel + j;
                let v = packed[(r * stride + rel_off + c) as usize] * rel_scale[c as usize];
                rv[s as usize] = v;
                rss += v * v;
            }
        }
        let mut rf = rel_clip / (Sqrt::sqrt(plane_sum(rss)) + 1e-6f32);
        if rf > 1.0f32 {
            rf = 1.0f32;
        }
        rf *= tau;
        for s in 0..steps_r {
            let j = l + s * 32u32;
            if j < d_rel_pad {
                if j < d_rel {
                    rel_out[(cell * d_rel_pad + j) as usize] = bf16::cast_from(rv[s as usize] * rf);
                } else {
                    rel_out[(cell * d_rel_pad + j) as usize] = bf16::cast_from(0.0f32);
                }
            }
        }
        // Sink: [r, h]
        if l == 0u32 {
            sinks_out[cell as usize] = packed[(r * stride + sink_off + h) as usize];
        }
    } else if cell < pad_cells {
        let steps_r = comptime!(d_rel_pad.div_ceil(32));
        for s in 0..steps_r {
            let j = l + s * 32u32;
            if j < d_rel_pad {
                rel_out[(cell * d_rel_pad + j) as usize] = bf16::cast_from(0.0f32);
            }
        }
    }
}

/// Launch [`attn_qrs_prep_kernel`] over packed `[t, stride]` f32 output,
/// returning `(q, rel_bf16_handle, rel_pad_rows, sinks)`.
#[allow(clippy::too_many_arguments)]
pub fn attn_qrs_prep(
    packed: &Tensor<Bk, 2>,
    q_scale: &Tensor<Bk, 3>,
    rel_scale: &Tensor<Bk, 3>,
    rel_off: usize,
    sink_off: usize,
    heads: usize,
    hd: usize,
    d_rel: usize,
    d_rel_pad: usize,
    qk_clip: f32,
    rel_clip: f32,
    first_pos: usize,
    log_scale: Option<(f32, f32)>,
    q_bf16: bool,
) -> (Tensor<Bk, 3>, Handle, usize, Tensor<Bk, 2>) {
    attn_qrs_prep_with_pos(
        packed,
        q_scale,
        rel_scale,
        rel_off,
        sink_off,
        heads,
        hd,
        d_rel,
        d_rel_pad,
        qk_clip,
        rel_clip,
        RowPos::Consecutive(first_pos),
        log_scale,
        q_bf16,
    )
}

/// [`attn_qrs_prep`] accepting either consecutive positions or a `[t]` `u32`
/// device buffer of per-row positions for grouped decode.
#[allow(clippy::too_many_arguments)]
pub fn attn_qrs_prep_with_pos(
    packed: &Tensor<Bk, 2>,
    q_scale: &Tensor<Bk, 3>,
    rel_scale: &Tensor<Bk, 3>,
    rel_off: usize,
    sink_off: usize,
    heads: usize,
    hd: usize,
    d_rel: usize,
    d_rel_pad: usize,
    qk_clip: f32,
    rel_clip: f32,
    positions: RowPos<'_>,
    log_scale: Option<(f32, f32)>,
    q_bf16: bool,
) -> (Tensor<Bk, 3>, Handle, usize, Tensor<Bk, 2>) {
    let [t, stride] = packed.dims();
    assert_eq!(q_scale.dims(), [1, heads, hd]);
    assert_eq!(rel_scale.dims(), [1, heads, d_rel]);
    assert!(heads * hd <= stride);
    assert!(rel_off + heads * d_rel <= stride);
    assert!(sink_off + heads <= stride);
    assert!(d_rel_pad >= d_rel);
    check_devices(&[packed.device(), q_scale.device(), rel_scale.device()]);
    let client = client_of(packed);
    let dev = packed.device();
    let (ph, qsh, rsh) = (
        f32_handle(packed.clone()).expect("f32"),
        f32_handle(q_scale.clone()).expect("f32"),
        f32_handle(rel_scale.clone()).expect("f32"),
    );
    let m_rel = t * heads;
    let pad_rows = m_rel.next_multiple_of(crate::models::inkling::bf16gemm::MTILE);
    let q_elem_bytes = if q_bf16 { 2 } else { 4 };
    let q_out = client.empty(t * heads * hd * q_elem_bytes);
    let rel_out = client.empty(pad_rows * d_rel_pad * 2);
    let sinks_out = client.empty(t * heads * 4);
    let (use_log_scale, log_alpha, log_floor) = match log_scale {
        Some((a, fl)) => (true, a, fl),
        None => (false, 0.0f32, 1.0f32),
    };
    let (pos_from_buf, first_pos, row_pos_h, row_pos_len) = match positions {
        RowPos::Consecutive(p0) => (false, p0, ph.clone(), 1usize),
        RowPos::DeviceBuf(h) if use_log_scale => (true, 0usize, h.clone(), t.max(1)),
        RowPos::DeviceBuf(_) => (false, 0usize, ph.clone(), 1usize),
    };
    if pad_rows > 0 {
        macro_rules! launch {
            ($q:ty) => {
                unsafe {
                    attn_qrs_prep_kernel::launch_unchecked::<$q, cubecl::cuda::CudaRuntime>(
                        &client,
                        CubeCount::new_1d(pad_rows as u32),
                        CubeDim::new_1d(PLANE),
                        ArrayArg::from_raw_parts(ph, t * stride),
                        ArrayArg::from_raw_parts(qsh, heads * hd),
                        ArrayArg::from_raw_parts(rsh, heads * d_rel),
                        ArrayArg::from_raw_parts(row_pos_h, row_pos_len),
                        ArrayArg::from_raw_parts(q_out.clone(), t * heads * hd),
                        ArrayArg::from_raw_parts(rel_out.clone(), pad_rows * d_rel_pad),
                        ArrayArg::from_raw_parts(sinks_out.clone(), t * heads),
                        t as u32,
                        pad_rows as u32,
                        stride as u32,
                        rel_off as u32,
                        sink_off as u32,
                        qk_clip,
                        rel_clip,
                        first_pos as u32,
                        log_alpha,
                        log_floor,
                        heads as u32,
                        hd as u32,
                        d_rel as u32,
                        d_rel_pad as u32,
                        use_log_scale,
                        pos_from_buf,
                    );
                }
            };
        }
        if q_bf16 {
            launch!(bf16);
        } else {
            launch!(f32);
        }
    }
    let q_dt = if q_bf16 { DType::BF16 } else { DType::F32 };
    let q = tensor_of_dt(client.clone(), dev.clone(), q_out, t * heads, hd, q_dt)
        .reshape([t, heads, hd]);
    let sinks = tensor_of(client, dev, sinks_out, t, heads);
    (q, rel_out, pad_rows, sinks)
}

/// Fused `bf16(o * sigmoid(packed[:, gate_off..gate_off+q_dim]))` in one launch.
#[cube(launch_unchecked)]
fn gated_sigmoid_to_bf16_kernel(
    o: &Array<f32>,
    packed: &Array<f32>,
    out: &mut Array<bf16>,
    total: u32,
    stride: u32,
    gate_off: u32,
    #[comptime] q_dim: u32,
) {
    let p = ABSOLUTE_POS as u32;
    if p < total {
        let r = p / q_dim;
        let c = p % q_dim;
        let g = packed[(r * stride + gate_off + c) as usize];
        let mut sig = 0.0f32;
        if g >= 0.0f32 {
            sig = 1.0f32 / (1.0f32 + Exp::exp(-g));
        } else {
            let e = Exp::exp(g);
            sig = e / (1.0f32 + e);
        }
        out[p as usize] = bf16::cast_from(o[p as usize] * sig);
    }
}

/// Vectorized `bf16(o * sigmoid(packed[:, gate_off..gate_off+q_dim]))`.
#[cube(launch_unchecked)]
fn gated_sigmoid_to_bf16_vec4_kernel(
    o: &Array<Vector<f32, Const<4>>>,
    packed: &Array<Vector<f32, Const<4>>>,
    out: &mut Array<Vector<bf16, Const<4>>>,
    total_v: usize,
    stride_v: usize,
    gate_off_v: usize,
    #[comptime] q_dim_v: usize,
) {
    let p = ABSOLUTE_POS as usize;
    if p < total_v {
        let r = p / q_dim_v;
        let c = p % q_dim_v;
        let ov = o[p];
        let gv = packed[r * stride_v + gate_off_v + c];
        let mut res = Vector::<f32, Const<4>>::empty();
        #[unroll]
        for k in 0..4usize {
            let g = gv[k];
            let mut sig = 0.0f32;
            if g >= 0.0f32 {
                sig = 1.0f32 / (1.0f32 + Exp::exp(-g));
            } else {
                let e = Exp::exp(g);
                sig = e / (1.0f32 + e);
            }
            res[k] = ov[k] * sig;
        }
        out[p] = Vector::<bf16, Const<4>>::cast_from(res);
    }
}

/// Compute `o * sigmoid(packed[:, gate_off..gate_off+q_dim])` as `DType::BF16`
/// in one launch.
pub fn gated_sigmoid_to_bf16(
    o: Tensor<Bk, 2>,
    packed: &Tensor<Bk, 2>,
    gate_off: usize,
) -> Tensor<Bk, 2> {
    let [t, q_dim] = o.dims();
    let [pt, stride] = packed.dims();
    assert_eq!(pt, t);
    assert!(gate_off + q_dim <= stride);
    check_devices(&[o.device(), packed.device()]);
    let client = client_of(&o);
    let dev = o.device();
    let (oh, ph) = (
        f32_handle(o).expect("f32"),
        f32_handle(packed.clone()).expect("f32"),
    );
    let total = t * q_dim;
    let out = client.empty(total * 2);
    if total > 0 {
        if q_dim % 4 == 0 && stride % 4 == 0 && gate_off % 4 == 0 {
            let total_v = total / 4;
            let stride_v = stride / 4;
            let gate_off_v = gate_off / 4;
            let q_dim_v = q_dim / 4;
            unsafe {
                gated_sigmoid_to_bf16_vec4_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d((total_v as u32).div_ceil(ELEMS)),
                    CubeDim::new_1d(ELEMS),
                    ArrayArg::from_raw_parts(oh, total_v),
                    ArrayArg::from_raw_parts(ph, t * stride_v),
                    ArrayArg::from_raw_parts(out.clone(), total_v),
                    total_v,
                    stride_v,
                    gate_off_v,
                    q_dim_v,
                );
            }
        } else {
            unsafe {
                gated_sigmoid_to_bf16_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                    CubeDim::new_1d(ELEMS),
                    ArrayArg::from_raw_parts(oh, total),
                    ArrayArg::from_raw_parts(ph, t * stride),
                    ArrayArg::from_raw_parts(out.clone(), total),
                    total as u32,
                    stride as u32,
                    gate_off as u32,
                    q_dim as u32,
                );
            }
        }
    }
    tensor_of_dt(client, dev, out, t, q_dim, DType::BF16)
}

/// Outputs per cube in [`gemv_rows`], one plane each.
const GEMV_PLANES: u32 = 8;

/// `out[t, j] = sum_k x[t, k] * w[j, k]`, one plane per output, `w`
/// `[n, k]` row-major (the layout the transposed Burn weight views). Input,
/// weight and output storage may be f32 or BF16; products and the plane
/// reduction remain f32.
#[cube(launch_unchecked)]
fn gemv_rows<X: Float, W: Float, O: Float>(
    x: &Array<X>,
    w: &Array<W>,
    out: &mut Array<O>,
    cells: u32,
    #[comptime] n: u32,
    #[comptime] k: u32,
) {
    let cell = CUBE_POS_X * GEMV_PLANES + UNIT_POS_Y;
    if cell < cells {
        let l = UNIT_POS_X;
        let t = cell / n;
        let j = cell % n;
        let steps = comptime!(k.div_ceil(32));
        let mut acc = 0.0f32;
        for s in 0..steps {
            let i = l + s * 32u32;
            if i < k {
                acc += f32::cast_from(x[(t * k + i) as usize])
                    * f32::cast_from(w[(j * k + i) as usize]);
            }
        }
        let total = plane_sum(acc);
        if l == 0u32 {
            out[cell as usize] = O::cast_from(total);
        }
    }
}

/// The most rows [`gemv`] takes; longer calls use the caller's matrix path.
pub const GEMV_MAX_ROWS: usize = 16;

fn gemv_typed(x: Tensor<Bk, 2>, w_t: &Tensor<Bk, 2>, bf16_out: bool) -> Option<Tensor<Bk, 2>> {
    let [t, k] = x.dims();
    let [wk, n] = w_t.dims();
    check_devices(&[x.device(), w_t.device()]);
    let bf16_x = x.dtype() == DType::BF16;
    let bf16_w = w_t.dtype() == DType::BF16;
    if t == 0 || t > GEMV_MAX_ROWS || wk != k || !(is_f32(&x) || bf16_x) || !(is_f32(w_t) || bf16_w)
    {
        return None;
    }
    let w = w_t.clone().transpose();
    let wc: burn_cubecl::tensor::CubeTensor<cubecl::cuda::CudaRuntime> = match w.into_primitive() {
        burn::tensor::TensorPrimitive::Float(c) => c,
        _ => return None,
    };
    if !wc.is_contiguous() {
        return None;
    }
    let client = client_of(&x);
    let dev = x.device();
    let (xh, _) = handle_of_any(x);
    let cells = t * n;
    let elem_bytes = if bf16_out { 2 } else { 4 };
    let out = client.empty(cells * elem_bytes);
    macro_rules! launch {
        ($x:ty, $w:ty, $o:ty) => {
            unsafe {
                gemv_rows::launch_unchecked::<$x, $w, $o, cubecl::cuda::CudaRuntime>(
                    &client,
                    CubeCount::new_1d((cells as u32).div_ceil(GEMV_PLANES)),
                    CubeDim::new_2d(PLANE, GEMV_PLANES),
                    ArrayArg::from_raw_parts(xh, t * k),
                    ArrayArg::from_raw_parts(wc.handle, n * k),
                    ArrayArg::from_raw_parts(out.clone(), cells),
                    cells as u32,
                    n as u32,
                    k as u32,
                )
            }
        };
    }
    match (bf16_x, bf16_w, bf16_out) {
        (false, false, false) => launch!(f32, f32, f32),
        (false, true, false) => launch!(f32, bf16, f32),
        (true, false, false) => launch!(bf16, f32, f32),
        (true, true, false) => launch!(bf16, bf16, f32),
        (false, false, true) => launch!(f32, f32, bf16),
        (false, true, true) => launch!(f32, bf16, bf16),
        (true, false, true) => launch!(bf16, f32, bf16),
        (true, true, true) => launch!(bf16, bf16, bf16),
    }
    Some(tensor_of_dt(
        client,
        dev,
        out,
        t,
        n,
        if bf16_out { DType::BF16 } else { DType::F32 },
    ))
}

/// `x @ w_t` for a short call, `x` `[t, k]` (f32 or BF16), `w_t` `[k, n]` the
/// transpose of a contiguous `[n, k]` weight (f32 or BF16). f32 products and an
/// f32 plane-tree sum, returning f32.
pub fn gemv(x: Tensor<Bk, 2>, w_t: &Tensor<Bk, 2>) -> Option<Tensor<Bk, 2>> {
    gemv_typed(x, w_t, false)
}

/// Like [`gemv`], rounding the plane sum straight to `DType::BF16`.
pub fn gemv_bf16_out(x: Tensor<Bk, 2>, w_t: &Tensor<Bk, 2>) -> Option<Tensor<Bk, 2>> {
    gemv_typed(x, w_t, true)
}

/// Fused convolution-history retract: builds the `[h, c]` history after keeping
/// the first `keep` rows of `x` (`[t, x_stride]`, slice `col_off..col_off + c`)
/// on top of pre-visit history `before` (`[h, c]`), in a single GPU launch.
#[cube(launch_unchecked)]
fn retract_conv_kernel(
    before: &Array<f32>,
    x: &Array<f32>,
    out: &mut Array<f32>,
    h: u32,
    c: u32,
    x_stride: u32,
    col_off: u32,
    keep: u32,
) {
    let p = ABSOLUTE_POS as u32;
    let total = h * c;
    if p < total {
        let row = p / c;
        let col = p % c;
        let v = if keep >= h {
            let xr = keep - h + row;
            x[(xr * x_stride + col_off + col) as usize]
        } else {
            let from_before = h - keep;
            if row < from_before {
                before[((keep + row) * c + col) as usize]
            } else {
                let xr = row - from_before;
                x[(xr * x_stride + col_off + col) as usize]
            }
        };
        out[p as usize] = v;
    }
}

/// Fused convolution-history rollback for [`super::sliding::State::retract`].
pub(super) fn retract_conv(
    before: Tensor<Bk, 2>,
    x: Tensor<Bk, 2>,
    col_off: usize,
    keep: usize,
) -> Tensor<Bk, 2> {
    let ([h, c], [t, x_stride]) = (before.dims(), x.dims());
    assert!(
        keep >= 1 && keep <= t && col_off + c <= x_stride,
        "row kernels: retract_conv before=[{h},{c}] x=[{t},{x_stride}] col_off={col_off} keep={keep}"
    );
    check_devices(&[before.device(), x.device()]);
    let client = client_of(&before);
    let dev = before.device();
    let bh = f32_handle(before).expect("retract_conv before is f32");
    let xh = f32_handle(x).expect("retract_conv x is f32");
    let total = h * c;
    let out = client.empty(total * 4);
    if total > 0 {
        unsafe {
            retract_conv_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::new_1d((total as u32).div_ceil(ELEMS)),
                CubeDim::new_1d(ELEMS),
                ArrayArg::from_raw_parts(bh, total),
                ArrayArg::from_raw_parts(xh, t * x_stride),
                ArrayArg::from_raw_parts(out.clone(), total),
                h as u32,
                c as u32,
                x_stride as u32,
                col_off as u32,
                keep as u32,
            );
        }
    }
    tensor_of(client, dev, out, h, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The contracts alone, with no device: each mismatch panics in the check,
    // which every entry point runs before it touches a client.

    #[test]
    #[should_panic(expected = "rms_norm gain")]
    fn a_short_gain_is_refused() {
        check_gain([3, 2304], [2303]);
    }

    #[test]
    #[should_panic(expected = "block attention query")]
    fn a_narrow_block_query_is_refused() {
        check_block_attention([64], &[[3, 2304]], [3, 2304]);
    }

    #[test]
    #[should_panic(expected = "block attention block")]
    fn a_mismatched_block_is_refused() {
        check_block_attention([2304], &[[3, 2304], [2, 2304]], [3, 2304]);
    }

    #[test]
    #[should_panic(expected = "gate message")]
    fn a_gate_input_message_of_other_rows_is_refused() {
        check_gate_input([3, 2304], [1, 2304]);
    }

    #[test]
    #[should_panic(expected = "gate message")]
    fn a_gate_output_message_of_other_width_is_refused() {
        check_gate_output([3, 4608], [3, 2304], [3, 2048]);
    }

    #[test]
    #[should_panic(expected = "gate fg")]
    fn a_gate_output_fg_of_other_width_is_refused() {
        check_gate_output([3, 2304], [3, 2304], [3, 2304]);
    }

    #[test]
    #[should_panic(expected = "message queries")]
    fn message_queries_of_other_width_are_refused() {
        check_read([3, 8, 2304], [1, 4, 2048]);
    }

    #[test]
    fn matching_shapes_pass_every_check() {
        check_gain([3, 2304], [2304]);
        check_block_attention([2304], &[[3, 2304]; 6], [3, 2304]);
        check_gate_input([3, 2304], [3, 2304]);
        check_gate_output([3, 4608], [3, 2304], [3, 2304]);
        check_read([3, 8, 2304], [1, 4, 2304]);
    }

    /// Through the entry points on the device: each mismatch panics with its
    /// check's message (so before the launch code), and the client still
    /// runs a well-formed call afterwards.
    #[test]
    fn the_entry_points_refuse_mismatches_before_launching() {
        let dev = Dev::default();
        let t2 = |r: usize, c: usize| Tensor::<Bk, 2>::ones([r, c], &dev);
        let t1 = |c: usize| Tensor::<Bk, 1>::ones([c], &dev);
        let refused = |what: &str, f: &mut dyn FnMut()| {
            let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err(what);
            let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
            assert!(
                msg.contains("row kernels:"),
                "{what}: panicked elsewhere: {msg}"
            );
        };
        refused("rms_norm", &mut || {
            rms_norm(t2(3, 64), t1(63), 1e-6);
        });
        refused("block_attention", &mut || {
            block_attention(t1(32), &[t2(3, 64)], t2(3, 64));
        });
        refused("gate_input", &mut || {
            gate_input(t2(3, 64), t2(2, 64), 1e-6, true);
        });
        refused("gate_output", &mut || {
            gate_output(t2(3, 128), t2(3, 64), t2(3, 32));
        });
        refused("read_messages", &mut || {
            read_messages(
                &Tensor::<Bk, 3>::ones([3, 4, 64], &dev),
                Tensor::<Bk, 3>::ones([1, 4, 32], &dev),
            );
        });
        let y = rms_norm(t2(3, 64), t1(64), 1e-6).expect("f32 takes the kernel");
        let v = y.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 3 * 64);
        assert!(
            v.iter().all(|&x| (x - 1.0).abs() < 1e-5),
            "rms_norm of ones is ones: {:?}",
            &v[..4]
        );
    }

    #[test]
    fn fused_core_kernels_match_burn_reference() {
        use burn::tensor::{FloatDType, TensorData, activation::sigmoid};

        let dev = Dev::default();
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + seed * 13 + 7) % 199) as f32 - 99.0) * 0.017)
                .collect()
        };

        // 1. rms_norm_bf16 vs rms_norm.cast(BF16)
        let (t, h) = (5, 128);
        let x = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 1), [t, h]), &dev);
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 2), [h]), &dev);
        let got = rms_norm_bf16(x.clone(), gain.clone(), 1e-6)
            .expect("rms_norm_bf16")
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let ref_v = rms_norm(x.clone(), gain.clone(), 1e-6)
            .expect("rms_norm")
            .cast(FloatDType::BF16)
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let max_err = got
            .iter()
            .zip(&ref_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-2, "rms_norm_bf16 max_err={max_err}");

        // 2. gate_input_strided + gate_output_norm_bf16_strided
        let msgs = Tensor::<Bk, 3>::from_data(TensorData::new(seq(t * 4 * h, 3), [t, 4, h]), &dev);
        let m2 = msgs.clone().slice([0..t, 2..3, 0..h]).reshape([t, h]);
        let gi_got = gate_input_strided(x.clone(), &msgs, 2, 1e-6, true, true)
            .expect("gate_input_strided")
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let gi_ref = gate_input(x.clone(), m2.clone(), 1e-6, true)
            .expect("gate_input")
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let max_err = gi_got
            .iter()
            .zip(&gi_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-5, "gate_input_strided max_err={max_err}");

        let fg = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * 2 * h, 4), [t, 2 * h]), &dev);
        let gon_got = gate_output_norm_bf16_strided(fg.clone(), x.clone(), &msgs, 2, &gain, 1e-6)
            .expect("gate_output_norm_bf16_strided")
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let gon_ref = rms_norm_bf16(
            gate_output(fg, x.clone(), m2).expect("gate_output"),
            gain,
            1e-6,
        )
        .expect("rms_norm_bf16")
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();
        let max_err = gon_got
            .iter()
            .zip(&gon_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-2,
            "gate_output_norm_bf16_strided max_err={max_err}"
        );

        // 3. conv_step_into_kv_bf16 + dyn_conv_step_into_kv_bf16
        let (kvh, hd, kernel) = (4, 64, 4);
        let kv_dim = kvh * hd;
        let dyn_n = kvh * kernel;
        let packed_kv = Tensor::<Bk, 2>::from_data(
            TensorData::new(seq(t * (kv_dim + dyn_n), 5), [t, kv_dim + dyn_n]),
            &dev,
        );
        let stat = Tensor::<Bk, 2>::from_data(
            TensorData::new(seq(kernel * kv_dim, 6), [kernel, kv_dim]),
            &dev,
        );
        let hist0 = Tensor::<Bk, 2>::from_data(
            TensorData::new(seq((kernel - 1) * kv_dim, 7), [kernel - 1, kv_dim]),
            &dev,
        );
        let client = client_of(&packed_kv);
        let seg = client.empty(16 * kv_dim * 2);
        let mut hist_a = hist0.clone();
        assert!(dyn_conv_step_into_kv_bf16(
            &mut hist_a,
            &packed_kv,
            kv_dim,
            &stat,
            &seg,
            16,
            3,
            1.5,
            kvh,
            hd,
            kernel,
            true,
        ));
        let mut hist_b = hist0;
        let ref_f32 =
            dyn_conv_step_strided(&mut hist_b, &packed_kv, kv_dim, &stat, kvh, hd, kernel)
                .expect("dyn_conv_step_strided");
        let ref_clipped = l2_clip(ref_f32.reshape([t, kvh, hd]), 1.5)
            .expect("l2_clip")
            .reshape([t, kv_dim])
            .cast(FloatDType::BF16)
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let got_kv = tensor_of_dt(client.clone(), dev.clone(), seg, 16, kv_dim, DType::BF16)
            .slice([3..3 + t, 0..kv_dim])
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let max_err = got_kv
            .iter()
            .zip(&ref_clipped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 2e-2,
            "dyn_conv_step_into_kv_bf16 max_err={max_err}"
        );

        // 4. attn_qrs_prep (with log_scale) + gated_sigmoid_to_bf16
        let (heads, d_rel, d_rel_pad) = (8, 32, 32);
        let q_dim = heads * hd;
        let rel_dim = heads * d_rel;
        let stride = 2 * q_dim + rel_dim + heads;
        let packed =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * stride, 8), [t, stride]), &dev);
        let q_scale =
            Tensor::<Bk, 3>::from_data(TensorData::new(seq(q_dim, 9), [1, heads, hd]), &dev);
        let rel_scale =
            Tensor::<Bk, 3>::from_data(TensorData::new(seq(rel_dim, 10), [1, heads, d_rel]), &dev);
        let (q_got, rel_h, rel_pad, sinks_got) = attn_qrs_prep(
            &packed,
            &q_scale,
            &rel_scale,
            2 * q_dim,
            2 * q_dim + rel_dim,
            heads,
            hd,
            d_rel,
            d_rel_pad,
            1.2,
            0.9,
            100,
            Some((0.15, 64.0)),
            false,
        );
        assert!(rel_pad >= t * heads);
        let _ = rel_h;
        let sinks_ref = packed
            .clone()
            .slice([0..t, 2 * q_dim + rel_dim..stride])
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let sinks_v = sinks_got
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(sinks_v, sinks_ref);
        let q_v = q_got.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert!(q_v.iter().all(|v| v.is_finite()));

        let o = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * q_dim, 11), [t, q_dim]), &dev);
        let gs_got = gated_sigmoid_to_bf16(o.clone(), &packed, q_dim)
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let gs_ref = (o * sigmoid(packed.slice([0..t, q_dim..2 * q_dim])))
            .cast(FloatDType::BF16)
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let max_err = gs_got
            .iter()
            .zip(&gs_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-2, "gated_sigmoid_to_bf16 max_err={max_err}");
    }

    #[test]
    fn fused_core_mini_shapes_match_unfused_reference() {
        use crate::models::inkling::{bf16gemm::Bf16W, burn::linear_bf16};
        use crate::models::inkling2_loop::{
            layout::Stream,
            messages::{DeviceGate, DownPrecision, MessageGate},
            sliding::{conv_step as ref_conv_step, pack_bf16},
        };
        use burn::tensor::{FloatDType, TensorData};

        let dev = Dev::default();
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + seed * 13 + 7) % 199) as f32 - 99.0) * 0.017)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        let (h, heads, kvh, hd, d_rel, kernel) = (2304, 16, 4, 128, 16, 4);
        let (q_dim, kv_dim, rel_dim) = (heads * hd, kvh * hd, heads * d_rel);
        let dyn_n = kvh * kernel;
        let keep = kernel - 1;
        let scale = 1.0 / ((kernel + 1) as f32).sqrt();
        let eps = 1e-6f64;

        for &t in &[1usize, 40usize] {
            // 1. conv_step_into_kv_bf16 (both L2-clip and unit-RMS) at Mini shape & PackedAll stride
            let stride = 2 * q_dim + rel_dim + heads + 2 * kv_dim;
            let k_off = 2 * q_dim + rel_dim + heads;
            let v_off = k_off + kv_dim;
            let packed = Tensor::<Bk, 2>::from_data(
                TensorData::new(seq(t * stride, 10 + t), [t, stride]),
                &dev,
            );
            let w_k = Tensor::<Bk, 2>::from_data(
                TensorData::new(seq(kv_dim * kernel, 20), [kv_dim, kernel]),
                &dev,
            );
            let w_v = Tensor::<Bk, 2>::from_data(
                TensorData::new(seq(kv_dim * kernel, 21), [kv_dim, kernel]),
                &dev,
            );
            let hist0 = Tensor::<Bk, 2>::from_data(
                TensorData::new(seq(keep * kv_dim, 22), [keep, kv_dim]),
                &dev,
            );
            let client = client_of(&packed);
            let seg_k = client.empty(64 * kv_dim * 2);
            let seg_v = client.empty(64 * kv_dim * 2);
            let mut hk_got = hist0.clone();
            let mut hv_got = hist0.clone();
            assert!(conv_step_into_kv_bf16(
                &mut hk_got,
                &packed,
                k_off,
                &w_k,
                &seg_k,
                64,
                5,
                scale,
                1.5,
                kvh,
                hd,
                true
            ));
            assert!(conv_step_into_kv_bf16(
                &mut hv_got,
                &packed,
                v_off,
                &w_v,
                &seg_v,
                64,
                5,
                scale,
                eps as f32,
                kvh,
                hd,
                false
            ));
            let mut hk_ref = hist0.clone();
            let mut hv_ref = hist0.clone();
            let k_ref = l2_clip(
                ref_conv_step(
                    &mut hk_ref,
                    packed.clone().slice([0..t, k_off..k_off + kv_dim]),
                    &w_k,
                    scale,
                )
                .reshape([t, kvh, hd]),
                1.5,
            )
            .unwrap()
            .reshape([t, kv_dim])
            .cast(FloatDType::BF16);
            let v_ref = unit_rms(
                ref_conv_step(
                    &mut hv_ref,
                    packed.clone().slice([0..t, v_off..v_off + kv_dim]),
                    &w_v,
                    scale,
                )
                .reshape([t, kvh, hd]),
                eps,
            )
            .unwrap()
            .reshape([t, kv_dim])
            .cast(FloatDType::BF16);
            let k_got = tensor_of_dt(client.clone(), dev.clone(), seg_k, 64, kv_dim, DType::BF16)
                .slice([5..5 + t, 0..kv_dim]);
            let v_got = tensor_of_dt(client.clone(), dev.clone(), seg_v, 64, kv_dim, DType::BF16)
                .slice([5..5 + t, 0..kv_dim]);
            let ek = max_diff(&to_vec(k_got), &to_vec(k_ref));
            let ev = max_diff(&to_vec(v_got), &to_vec(v_ref));
            let ehk = max_diff(&to_vec(hk_got), &to_vec(hk_ref));
            let ehv = max_diff(&to_vec(hv_got), &to_vec(hv_ref));
            assert!(
                ek <= 2e-2 && ev <= 2e-2 && ehk == 0.0 && ehv == 0.0,
                "t={t} conv_step_into_kv_bf16 ek={ek} ev={ev} ehk={ehk} ehv={ehv}"
            );

            // 2. dyn_conv_step_into_kv_bf16 vs exact Burn dyn_conv_step (K=L2-clip, V=unit-RMS)
            let dstride = kv_dim + dyn_n;
            let dp = Tensor::<Bk, 2>::from_data(
                TensorData::new(seq(t * dstride, 30 + t), [t, dstride]),
                &dev,
            );
            let stat = Tensor::<Bk, 2>::from_data(
                TensorData::new(seq(kernel * kv_dim, 31), [kernel, kv_dim]),
                &dev,
            );
            let seg_dk = client.empty(64 * kv_dim * 2);
            let seg_dv = client.empty(64 * kv_dim * 2);
            let mut hdk_got = hist0.clone();
            let mut hdv_got = hist0.clone();
            assert!(dyn_conv_step_into_kv_bf16(
                &mut hdk_got,
                &dp,
                kv_dim,
                &stat,
                &seg_dk,
                64,
                7,
                1.5,
                kvh,
                hd,
                kernel,
                true
            ));
            assert!(dyn_conv_step_into_kv_bf16(
                &mut hdv_got,
                &dp,
                kv_dim,
                &stat,
                &seg_dv,
                64,
                7,
                eps as f32,
                kvh,
                hd,
                kernel,
                false
            ));
            // Exact Burn reference for dyn_conv_step
            let x_part = dp.clone().slice([0..t, 0..kv_dim]);
            let d_part = dp
                .clone()
                .slice([0..t, kv_dim..kv_dim + dyn_n])
                .reshape([t, kvh, kernel]);
            let all = Tensor::cat(vec![hist0.clone(), x_part.clone()], 0);
            let hd_ref_hist = all.clone().slice([t..t + keep, 0..kv_dim]);
            let mut acc: Tensor<Bk, 3> = Tensor::zeros([t, kvh, hd], &dev);
            for lag in 0..kernel {
                let rows_l = all
                    .clone()
                    .slice([keep - lag..keep - lag + t, 0..kv_dim])
                    .reshape([t, kvh, hd]);
                let ws = stat
                    .clone()
                    .slice([lag..lag + 1, 0..kv_dim])
                    .reshape([1, kvh, hd]);
                let wd = d_part.clone().slice([0..t, 0..kvh, lag..lag + 1]);
                acc = acc + rows_l.clone() * ws + rows_l * wd;
            }
            let dyn_ref =
                (acc.reshape([t, kv_dim]) + x_part).div_scalar(((2 * kernel + 1) as f32).sqrt());
            let dk_ref = l2_clip(dyn_ref.clone().reshape([t, kvh, hd]), 1.5)
                .unwrap()
                .reshape([t, kv_dim])
                .cast(FloatDType::BF16);
            let dv_ref = unit_rms(dyn_ref.reshape([t, kvh, hd]), eps)
                .unwrap()
                .reshape([t, kv_dim])
                .cast(FloatDType::BF16);
            let dk_got = tensor_of_dt(client.clone(), dev.clone(), seg_dk, 64, kv_dim, DType::BF16)
                .slice([7..7 + t, 0..kv_dim]);
            let dv_got = tensor_of_dt(client.clone(), dev.clone(), seg_dv, 64, kv_dim, DType::BF16)
                .slice([7..7 + t, 0..kv_dim]);
            let edk = max_diff(&to_vec(dk_got), &to_vec(dk_ref));
            let edv = max_diff(&to_vec(dv_got), &to_vec(dv_ref));
            let ehdk = max_diff(&to_vec(hdk_got), &to_vec(hd_ref_hist.clone()));
            let ehdv = max_diff(&to_vec(hdv_got), &to_vec(hd_ref_hist));
            assert!(
                edk <= 2e-2 && edv <= 2e-2 && ehdk == 0.0 && ehdv == 0.0,
                "t={t} dyn_conv_step_into_kv_bf16 edk={edk} edv={edv} ehdk={ehdk} ehdv={ehdv}"
            );

            // 3. attn_qrs_prep (both q_bf16=false and true, with and without log_scale)
            let q_scale =
                Tensor::<Bk, 3>::from_data(TensorData::new(seq(q_dim, 40), [1, heads, hd]), &dev);
            let rel_scale = Tensor::<Bk, 3>::from_data(
                TensorData::new(seq(rel_dim, 41), [1, heads, d_rel]),
                &dev,
            );
            for &(q_bf16, use_log) in &[(false, false), (true, false), (false, true), (true, true)]
            {
                let first_pos = 100usize;
                let log_opt = use_log.then_some((0.15f32, 64.0f32));
                let (q_got, rel_h, rel_pad, sinks_got) = attn_qrs_prep(
                    &packed,
                    &q_scale,
                    &rel_scale,
                    2 * q_dim,
                    2 * q_dim + rel_dim,
                    heads,
                    hd,
                    d_rel,
                    d_rel,
                    1.2,
                    0.9,
                    first_pos,
                    log_opt,
                    q_bf16,
                );
                let tau_v: Vec<f32> = (0..t)
                    .map(|i| {
                        if use_log {
                            let p = ((first_pos + i + 1) as f32 / 64.0).max(1.0);
                            1.0 + 0.15 * p.ln()
                        } else {
                            1.0
                        }
                    })
                    .collect();
                let tau = Tensor::<Bk, 3>::from_data(TensorData::new(tau_v, [t, 1, 1]), &dev);
                let mut q_ref = l2_clip(
                    packed
                        .clone()
                        .slice([0..t, 0..q_dim])
                        .reshape([t, heads, hd])
                        * q_scale.clone(),
                    1.2,
                )
                .unwrap()
                    * tau.clone();
                if q_bf16 {
                    q_ref = q_ref.cast(FloatDType::BF16);
                }
                let rel_ref = (l2_clip(
                    packed
                        .clone()
                        .slice([0..t, 2 * q_dim..2 * q_dim + rel_dim])
                        .reshape([t, heads, d_rel])
                        * rel_scale.clone(),
                    0.9,
                )
                .unwrap()
                    * tau)
                    .reshape([t * heads, d_rel])
                    .cast(FloatDType::BF16);
                let rel_got_all = tensor_of_dt(
                    client.clone(),
                    dev.clone(),
                    rel_h,
                    rel_pad,
                    d_rel,
                    DType::BF16,
                );
                let rel_got = rel_got_all.clone().slice([0..t * heads, 0..d_rel]);
                let eq = max_diff(
                    &to_vec(q_got.reshape([t, q_dim])),
                    &to_vec(q_ref.reshape([t, q_dim])),
                );
                let er = max_diff(&to_vec(rel_got), &to_vec(rel_ref));
                let es = max_diff(
                    &to_vec(sinks_got),
                    &to_vec(
                        packed
                            .clone()
                            .slice([0..t, 2 * q_dim + rel_dim..2 * q_dim + rel_dim + heads]),
                    ),
                );
                assert!(
                    eq <= 2e-2 && er <= 2e-2 && es == 0.0,
                    "t={t} q_bf16={q_bf16} use_log={use_log} eq={eq} er={er} es={es}"
                );
                if rel_pad > t * heads {
                    let pad_slice = to_vec(rel_got_all.slice([t * heads..rel_pad, 0..d_rel]));
                    assert!(
                        pad_slice.iter().all(|&v| v == 0.0),
                        "t={t} rel_pad tail not zero"
                    );
                }
            }

            // 4. conv_step_add at H=2304
            let xh = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 50 + t), [t, h]), &dev);
            let res = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 51 + t), [t, h]), &dev);
            let wh =
                Tensor::<Bk, 2>::from_data(TensorData::new(seq(h * kernel, 52), [h, kernel]), &dev);
            let hh0 =
                Tensor::<Bk, 2>::from_data(TensorData::new(seq(keep * h, 53), [keep, h]), &dev);
            let mut h_a = hh0.clone();
            let mut h_b = hh0;
            let got_add =
                conv_step_add(&mut h_a, xh.clone(), &wh, scale, Some(res.clone())).unwrap();
            let ref_add = res + ref_conv_step(&mut h_b, xh, &wh, scale);
            let e_add = max_diff(&to_vec(got_add), &to_vec(ref_add));
            let e_h = max_diff(&to_vec(h_a), &to_vec(h_b));
            assert!(
                e_add <= 1e-5 && e_h == 0.0,
                "t={t} conv_step_add e_add={e_add} e_h={e_h}"
            );

            // 5. DeviceGate::apply_norm_bf16_strided vs DeviceGate::apply + rms_norm.cast(BF16)
            let mg = MessageGate::new(
                seq(64 * 2 * h, 60),
                seq(h * 64, 61),
                seq(h * 64, 62),
                h,
                64,
                eps as f32,
                DownPrecision::Bf16,
            )
            .unwrap();
            let dg = DeviceGate::new(&mg, &dev);
            let hs = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 63 + t), [t, h]), &dev);
            let msgs = Tensor::<Bk, 3>::from_data(
                TensorData::new(seq(t * 4 * h, 64 + t), [t, 4, h]),
                &dev,
            );
            let gain = Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 65), [h]), &dev);
            let got_g = dg.apply_norm_bf16_strided(hs.clone(), &msgs, Stream::Value, &gain, eps);
            let m_v = msgs.clone().slice([0..t, 2..3, 0..h]).reshape([t, h]);
            let ref_g = rms_norm(dg.apply(hs, m_v), gain, eps)
                .unwrap()
                .cast(FloatDType::BF16);
            let eg = max_diff(&to_vec(got_g), &to_vec(ref_g));
            assert!(
                eg <= 5e-2,
                "t={t} DeviceGate::apply_norm_bf16_strided eg={eg}"
            );
        }

        // 6. pack_bf16 + linear_bf16 vs separate linear_bf16 at real Mini N (5392, 4368, 528) and M (1, 3, 40, 64)
        let probe = Tensor::<Bk, 1>::zeros([1], &dev);
        let client = client_of(&probe);
        let bf16_bytes = |n: usize, seed: usize| -> Vec<u8> {
            seq(n, seed)
                .into_iter()
                .flat_map(|v| bf16::from_f32(v).to_le_bytes())
                .collect()
        };
        let b_wq = bf16_bytes(q_dim * h, 70);
        let b_gate = bf16_bytes(q_dim * h, 71);
        let b_wr = bf16_bytes(rel_dim * h, 72);
        let b_sink = bf16_bytes(heads * h, 73);
        let b_wk = bf16_bytes(kv_dim * h, 74);
        let b_wv = bf16_bytes(kv_dim * h, 75);
        let b_kp = bf16_bytes(dyn_n * h, 76);
        let mk_w = |bytes: &[u8], n: usize| Bf16W {
            h: client.create_from_slice(bytes),
            n,
            k: h,
            align: 16,
        };
        let w_all = pack_bf16(
            &client,
            &[
                (&b_wq, q_dim),
                (&b_gate, q_dim),
                (&b_wr, rel_dim),
                (&b_sink, heads),
                (&b_wk, kv_dim),
                (&b_wv, kv_dim),
            ],
            h,
            "test packed_all",
        )
        .unwrap();
        let w_qgrs = pack_bf16(
            &client,
            &[
                (&b_wq, q_dim),
                (&b_gate, q_dim),
                (&b_wr, rel_dim),
                (&b_sink, heads),
            ],
            h,
            "test qgrs",
        )
        .unwrap();
        let w_wk_proj = pack_bf16(
            &client,
            &[(&b_wk, kv_dim), (&b_kp, dyn_n)],
            h,
            "test wk_proj",
        )
        .unwrap();
        let sep = [
            mk_w(&b_wq, q_dim),
            mk_w(&b_gate, q_dim),
            mk_w(&b_wr, rel_dim),
            mk_w(&b_sink, heads),
            mk_w(&b_wk, kv_dim),
            mk_w(&b_wv, kv_dim),
            mk_w(&b_kp, dyn_n),
        ];
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 77), [h]), &dev);
        for &m in &[1usize, 3, 40, 64] {
            let x_f32 =
                Tensor::<Bk, 2>::from_data(TensorData::new(seq(m * h, 80 + m), [m, h]), &dev);
            let x_bf16 = rms_norm_bf16(x_f32.clone(), gain.clone(), eps).unwrap();
            let x_norm_f32 = rms_norm(x_f32, gain.clone(), eps).unwrap();

            let y_all = linear_bf16(x_bf16.clone(), &w_all);
            let y_qgrs = linear_bf16(x_bf16.clone(), &w_qgrs);
            let y_wk_proj = linear_bf16(x_bf16, &w_wk_proj);

            let ref_parts: Vec<Tensor<Bk, 2>> = sep
                .iter()
                .map(|w| linear_bf16(x_norm_f32.clone(), w))
                .collect();
            let ref_all = Tensor::cat(ref_parts[0..6].to_vec(), 1);
            let ref_qgrs = Tensor::cat(ref_parts[0..4].to_vec(), 1);
            let ref_wk_proj = Tensor::cat(vec![ref_parts[4].clone(), ref_parts[6].clone()], 1);

            let e_all = max_diff(&to_vec(y_all), &to_vec(ref_all));
            let e_qgrs = max_diff(&to_vec(y_qgrs), &to_vec(ref_qgrs));
            let e_wkp = max_diff(&to_vec(y_wk_proj), &to_vec(ref_wk_proj));
            assert!(
                e_all <= 1e-2 && e_qgrs <= 1e-2 && e_wkp <= 1e-2,
                "m={m} packed linear_bf16 mismatch: e_all={e_all} e_qgrs={e_qgrs} e_wkp={e_wkp}"
            );
        }
    }

    #[test]
    fn grouped_row_offset_kernels_match_single_row() {
        use burn::tensor::TensorData;
        use cubecl::prelude::CubeElement;

        let dev = Dev::default();
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 41 + seed * 19 + 11) % 211) as f32 - 105.0) * 0.015)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let max_abs = |a: &[f32]| -> f32 { a.iter().map(|x| x.abs()).fold(0.0f32, f32::max) };

        let n = 4usize;
        let (heads, kvh, hd, d_rel, kernel) = (24usize, 8usize, 128usize, 64usize, 4usize);
        let (q_dim, kv_dim, rel_dim) = (heads * hd, kvh * hd, heads * d_rel);
        let keep = kernel - 1;
        let scale = 1.0 / ((kernel + 1) as f32).sqrt();
        let probe = Tensor::<Bk, 1>::zeros([1], &dev);
        let client = client_of(&probe);

        // 1. conv_step_strided_into (with and without residual) across 4 owners.
        let c = 256usize;
        let x_all = Tensor::<Bk, 2>::from_data(TensorData::new(seq(n * c, 1), [n, c]), &dev);
        let r_all = Tensor::<Bk, 2>::from_data(TensorData::new(seq(n * c, 2), [n, c]), &dev);
        let w_conv =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(c * kernel, 3), [c, kernel]), &dev);
        for with_res in [false, true] {
            let out_buf = client.empty(n * c * 4);
            let mut h_grp: Vec<_> = (0..n)
                .map(|i| {
                    Tensor::<Bk, 2>::from_data(
                        TensorData::new(seq(keep * c, 10 + i), [keep, c]),
                        &dev,
                    )
                })
                .collect();
            let mut h_ref = h_grp.clone();
            let mut ref_rows = Vec::with_capacity(n);
            for i in 0..n {
                let ok = conv_step_strided_into(
                    &mut h_grp[i],
                    &x_all,
                    i,
                    1,
                    0,
                    c,
                    &w_conv,
                    scale,
                    with_res.then_some(&r_all),
                    i,
                    &out_buf,
                    n,
                    i,
                );
                assert!(ok, "conv_step_strided_into refused owner {i}");
                let xi = x_all.clone().slice([i..i + 1, 0..c]);
                let ri = with_res.then(|| r_all.clone().slice([i..i + 1, 0..c]));
                ref_rows.push(conv_step_add(&mut h_ref[i], xi, &w_conv, scale, ri).unwrap());
                assert_eq!(
                    max_diff(&to_vec(h_grp[i].clone()), &to_vec(h_ref[i].clone())),
                    0.0,
                    "conv_step_strided_into hist mismatch owner {i}"
                );
            }
            let got = to_vec(tensor_of(client.clone(), dev.clone(), out_buf, n, c));
            let expected = to_vec(Tensor::cat(ref_rows, 0));
            assert!(
                max_abs(&expected) > 1e-2,
                "degenerate conv_step_strided_into"
            );
            assert_eq!(
                max_diff(&got, &expected),
                0.0,
                "conv_step_strided_into output mismatch (with_res={with_res})"
            );
        }

        // 2. conv_step_into_kv_bf16_rows (both L2-clip K and unit-RMS V) with non-zero src_off.
        let stride = kv_dim + 64;
        let src_off = 32usize;
        let src_all =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(n * stride, 20), [n, stride]), &dev);
        let w_kv = Tensor::<Bk, 2>::from_data(
            TensorData::new(seq(kv_dim * kernel, 21), [kv_dim, kernel]),
            &dev,
        );
        for is_l2 in [true, false] {
            let param = if is_l2 { 1.5f32 } else { 1e-6f32 };
            for i in 0..n {
                let cap = 16usize;
                let kv_off = i * 3 + 1;
                let mut h_grp = Tensor::<Bk, 2>::from_data(
                    TensorData::new(seq(keep * kv_dim, 30 + i), [keep, kv_dim]),
                    &dev,
                );
                let mut h_ref = h_grp.clone();
                let seg_grp = client.empty(cap * kv_dim * 2);
                let seg_ref = client.empty(cap * kv_dim * 2);
                assert!(conv_step_into_kv_bf16_rows(
                    &mut h_grp, &src_all, i, 1, src_off, &w_kv, &seg_grp, cap, kv_off, scale,
                    param, kvh, hd, is_l2,
                ));
                let row_slice = src_all.clone().slice([i..i + 1, 0..stride]);
                assert!(conv_step_into_kv_bf16(
                    &mut h_ref, &row_slice, src_off, &w_kv, &seg_ref, cap, kv_off, scale, param,
                    kvh, hd, is_l2,
                ));
                let got_row = to_vec(
                    tensor_of_dt(
                        client.clone(),
                        dev.clone(),
                        seg_grp,
                        cap,
                        kv_dim,
                        DType::BF16,
                    )
                    .slice([kv_off..kv_off + 1, 0..kv_dim])
                    .cast(DType::F32),
                );
                let ref_row = to_vec(
                    tensor_of_dt(
                        client.clone(),
                        dev.clone(),
                        seg_ref,
                        cap,
                        kv_dim,
                        DType::BF16,
                    )
                    .slice([kv_off..kv_off + 1, 0..kv_dim])
                    .cast(DType::F32),
                );
                assert!(
                    max_abs(&ref_row) > 1e-2,
                    "degenerate conv_step_into_kv_bf16_rows"
                );
                assert_eq!(
                    max_diff(&got_row, &ref_row),
                    0.0,
                    "conv_step_into_kv_bf16_rows mismatch owner {i} is_l2={is_l2}"
                );
                assert_eq!(max_diff(&to_vec(h_grp), &to_vec(h_ref)), 0.0);
            }
        }

        // 3. dyn_conv_step_into_kv_bf16_rows (both L2-clip K and unit-RMS V).
        let dyn_stride = kv_dim + kvh * kernel;
        let dyn_src = Tensor::<Bk, 2>::from_data(
            TensorData::new(seq(n * dyn_stride, 40), [n, dyn_stride]),
            &dev,
        );
        let stat = Tensor::<Bk, 2>::from_data(
            TensorData::new(seq(kernel * kv_dim, 41), [kernel, kv_dim]),
            &dev,
        );
        for is_l2 in [true, false] {
            let param = if is_l2 { 1.5f32 } else { 1e-6f32 };
            for i in 0..n {
                let cap = 16usize;
                let kv_off = i * 2 + 3;
                let mut h_grp = Tensor::<Bk, 2>::from_data(
                    TensorData::new(seq(keep * kv_dim, 50 + i), [keep, kv_dim]),
                    &dev,
                );
                let mut h_ref = h_grp.clone();
                let seg_grp = client.empty(cap * kv_dim * 2);
                let seg_ref = client.empty(cap * kv_dim * 2);
                assert!(dyn_conv_step_into_kv_bf16_rows(
                    &mut h_grp, &dyn_src, i, 1, kv_dim, &stat, &seg_grp, cap, kv_off, param, kvh,
                    hd, kernel, is_l2,
                ));
                let row_slice = dyn_src.clone().slice([i..i + 1, 0..dyn_stride]);
                assert!(dyn_conv_step_into_kv_bf16(
                    &mut h_ref, &row_slice, kv_dim, &stat, &seg_ref, cap, kv_off, param, kvh, hd,
                    kernel, is_l2,
                ));
                let got_row = to_vec(
                    tensor_of_dt(
                        client.clone(),
                        dev.clone(),
                        seg_grp,
                        cap,
                        kv_dim,
                        DType::BF16,
                    )
                    .slice([kv_off..kv_off + 1, 0..kv_dim])
                    .cast(DType::F32),
                );
                let ref_row = to_vec(
                    tensor_of_dt(
                        client.clone(),
                        dev.clone(),
                        seg_ref,
                        cap,
                        kv_dim,
                        DType::BF16,
                    )
                    .slice([kv_off..kv_off + 1, 0..kv_dim])
                    .cast(DType::F32),
                );
                assert!(
                    max_abs(&ref_row) > 1e-2,
                    "degenerate dyn_conv_step_into_kv_bf16_rows"
                );
                assert_eq!(
                    max_diff(&got_row, &ref_row),
                    0.0,
                    "dyn_conv_step_into_kv_bf16_rows mismatch owner {i} is_l2={is_l2}"
                );
                assert_eq!(max_diff(&to_vec(h_grp), &to_vec(h_ref)), 0.0);
            }
        }

        // 4. attn_qrs_prep_with_pos with heterogeneous DeviceBuf positions + log_scale.
        let rel_off = 2 * q_dim;
        let sink_off = rel_off + rel_dim;
        let p_stride = sink_off + heads;
        let packed =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(n * p_stride, 60), [n, p_stride]), &dev);
        let q_scale =
            Tensor::<Bk, 3>::from_data(TensorData::new(seq(heads * hd, 61), [1, heads, hd]), &dev);
        let rel_scale = Tensor::<Bk, 3>::from_data(
            TensorData::new(seq(heads * d_rel, 62), [1, heads, d_rel]),
            &dev,
        );
        let positions: [u32; 4] = [0, 17, 512, 4099];
        let pos_h = client.create_from_slice(u32::as_bytes(&positions));
        let log_scale = Some((0.25f32, 64.0f32));
        let (q_grp, rel_grp_h, rel_pad_grp, s_grp) = attn_qrs_prep_with_pos(
            &packed,
            &q_scale,
            &rel_scale,
            rel_off,
            sink_off,
            heads,
            hd,
            d_rel,
            d_rel,
            2.0,
            2.0,
            RowPos::DeviceBuf(&pos_h),
            log_scale,
            false,
        );
        let rel_grp = to_vec(
            tensor_of_dt(
                client.clone(),
                dev.clone(),
                rel_grp_h,
                rel_pad_grp,
                d_rel,
                DType::BF16,
            )
            .slice([0..n * heads, 0..d_rel])
            .cast(DType::F32),
        );
        let q_grp_v = to_vec(q_grp.reshape([n, heads * hd]));
        let s_grp_v = to_vec(s_grp);
        for (i, &pos) in positions.iter().enumerate() {
            let row = packed.clone().slice([i..i + 1, 0..p_stride]);
            let (qr, rrh, rpr, sr) = attn_qrs_prep(
                &row,
                &q_scale,
                &rel_scale,
                rel_off,
                sink_off,
                heads,
                hd,
                d_rel,
                d_rel,
                2.0,
                2.0,
                pos as usize,
                log_scale,
                false,
            );
            let qrv = to_vec(qr.reshape([1, heads * hd]));
            let rrv = to_vec(
                tensor_of_dt(client.clone(), dev.clone(), rrh, rpr, d_rel, DType::BF16)
                    .slice([0..heads, 0..d_rel])
                    .cast(DType::F32),
            );
            let srv = to_vec(sr);
            assert!(max_abs(&qrv) > 1e-2 && max_abs(&rrv) > 1e-2);
            assert_eq!(
                max_diff(&q_grp_v[i * q_dim..(i + 1) * q_dim], &qrv),
                0.0,
                "attn_qrs_prep_with_pos Q mismatch owner {i} pos {pos}"
            );
            assert_eq!(
                max_diff(&rel_grp[i * rel_dim..(i + 1) * rel_dim], &rrv),
                0.0,
                "attn_qrs_prep_with_pos rel mismatch owner {i} pos {pos}"
            );
            assert_eq!(
                max_diff(&s_grp_v[i * heads..(i + 1) * heads], &srv),
                0.0,
                "attn_qrs_prep_with_pos sinks mismatch owner {i} pos {pos}"
            );
        }
    }

    #[test]
    fn wave3_vec4_kernels_match_reference() {
        use burn::tensor::TensorData;
        let dev = Dev::default();
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 41 + seed * 19 + 11) % 211) as f32 - 105.0) * 0.015)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let max_abs = |a: &[f32]| -> f32 { a.iter().map(|x| x.abs()).fold(0.0f32, f32::max) };

        let t = 37usize;
        let h = 2304usize;
        let rank = 64usize;
        let eps = 1e-6f64;

        // 1. block_attention_triple vs 3x block_attention (6 blocks + partial = 7 keys)
        let blocks: Vec<Tensor<Bk, 2>> = (0..6)
            .map(|b| Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 10 + b), [t, h]), &dev))
            .collect();
        let partial = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 20), [t, h]), &dev);
        let qs: [Tensor<Bk, 1>; 3] = [
            Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 21), [h]), &dev),
            Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 22), [h]), &dev),
            Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 23), [h]), &dev),
        ];
        let tri =
            block_attention_triple(&qs, &blocks, partial.clone()).expect("block_attention_triple");
        for i in 0..3 {
            let single =
                block_attention(qs[i].clone(), &blocks, partial.clone()).expect("block_attention");
            let gv = to_vec(tri[i].clone());
            let wv = to_vec(single);
            assert!(max_abs(&gv) > 1e-2);
            let err = max_diff(&gv, &wv);
            assert!(err < 1e-5, "block_attention_triple[{i}] err={err}");
        }

        // 2. gate_fg_norm_bf16_strided vs bf16 matmul + gate_output_norm_bf16_strided
        let d_f32 = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * rank, 30), [t, rank]), &dev);
        let d_bf16 = d_f32.cast(burn::tensor::FloatDType::BF16);
        let wf = seq(h * rank, 31);
        let wg = seq(h * rank, 32);
        let mut fg_col_data = vec![0.0f32; 2 * rank * h];
        for row in 0..h {
            for k in 0..rank {
                fg_col_data[k * h + row] = wf[row * rank + k];
                fg_col_data[(rank + k) * h + row] = wg[row * rank + k];
            }
        }
        let fg_col_t =
            Tensor::<Bk, 2>::from_data(TensorData::new(fg_col_data, [2 * rank, h]), &dev)
                .cast(burn::tensor::FloatDType::BF16);
        let (fg_col_h, _) = handle_of_any(fg_col_t.clone());
        let wf_t = Tensor::<Bk, 2>::from_data(TensorData::new(wf, [h, rank]), &dev)
            .cast(burn::tensor::FloatDType::BF16)
            .transpose();
        let wg_t = Tensor::<Bk, 2>::from_data(TensorData::new(wg, [h, rank]), &dev)
            .cast(burn::tensor::FloatDType::BF16)
            .transpose();
        let fg_ref = Tensor::cat(
            vec![
                d_bf16
                    .clone()
                    .cast(burn::tensor::FloatDType::F32)
                    .matmul(wf_t.cast(burn::tensor::FloatDType::F32)),
                d_bf16
                    .clone()
                    .cast(burn::tensor::FloatDType::F32)
                    .matmul(wg_t.cast(burn::tensor::FloatDType::F32)),
            ],
            1,
        );
        let hs = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 33), [t, h]), &dev);
        let msgs = Tensor::<Bk, 3>::from_data(TensorData::new(seq(t * 4 * h, 34), [t, 4, h]), &dev);
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 35), [h]), &dev);
        let fused = gate_fg_norm_bf16_strided(d_bf16, &fg_col_h, hs.clone(), &msgs, 2, &gain, eps)
            .expect("gate_fg_norm_bf16_strided");
        let want = gate_output_norm_bf16_strided(fg_ref, hs, &msgs, 2, &gain, eps)
            .expect("gate_output_norm_bf16_strided");
        let fv = to_vec(fused.cast(DType::F32));
        let wv = to_vec(want.cast(DType::F32));
        assert!(max_abs(&fv) > 1e-2);
        let err = max_diff(&fv, &wv);
        assert!(err < 2e-2, "gate_fg_norm_bf16_strided err={err}");

        // 3. conv_step_vec4_kernel (rows=37, kernel=4, c=2304, with residual) vs host ref
        let hist_v = seq(3 * h, 40);
        let x_v = seq(t * h, 41);
        let w_v = seq(h * 4, 42);
        let res_v = seq(t * h, 43);
        let scale = 0.70710677f32;
        let mut hist_t = Tensor::<Bk, 2>::from_data(TensorData::new(hist_v.clone(), [3, h]), &dev);
        let x_t = Tensor::<Bk, 2>::from_data(TensorData::new(x_v.clone(), [t, h]), &dev);
        let w_t = Tensor::<Bk, 2>::from_data(TensorData::new(w_v.clone(), [h, 4]), &dev);
        let res_t = Tensor::<Bk, 2>::from_data(TensorData::new(res_v.clone(), [t, h]), &dev);
        let got_t =
            conv_step_add(&mut hist_t, x_t, &w_t, scale, Some(res_t)).expect("conv_step_add");
        let got_out = to_vec(got_t);
        let got_hist = to_vec(hist_t);
        let mut want_out = vec![0.0f32; t * h];
        for i in 0..t {
            for d in 0..h {
                let xv = x_v[i * h + d];
                let mut acc = 0.0f32;
                for j in 0..3 {
                    let v = if i + j < 3 {
                        hist_v[(i + j) * h + d]
                    } else {
                        x_v[(i + j - 3) * h + d]
                    };
                    acc += w_v[d * 4 + j] * v;
                }
                acc += w_v[d * 4 + 3] * xv;
                want_out[i * h + d] = res_v[i * h + d] + (xv + acc) * scale;
            }
        }
        let want_hist = &x_v[(t - 3) * h..t * h];
        assert!(max_abs(&got_out) > 1e-2);
        let err_o = max_diff(&got_out, &want_out);
        let err_h = max_diff(&got_hist, want_hist);
        assert!(err_o < 1e-5, "conv_step_vec4 out err={err_o}");
        assert_eq!(err_h, 0.0, "conv_step_vec4 hist err={err_h}");

        // 4. gated_sigmoid_to_bf16_vec4 vs host ref
        let q_dim = 3072usize;
        let stride = 6144usize;
        let gate_off = 3072usize;
        let o_v = seq(t * q_dim, 50);
        let p_v = seq(t * stride, 51);
        let o_t = Tensor::<Bk, 2>::from_data(TensorData::new(o_v.clone(), [t, q_dim]), &dev);
        let p_t = Tensor::<Bk, 2>::from_data(TensorData::new(p_v.clone(), [t, stride]), &dev);
        let gs = to_vec(gated_sigmoid_to_bf16(o_t, &p_t, gate_off).cast(DType::F32));
        let mut gs_want = vec![0.0f32; t * q_dim];
        for r in 0..t {
            for c in 0..q_dim {
                let g = p_v[r * stride + gate_off + c];
                let sig = 1.0f32 / (1.0f32 + (-g).exp());
                gs_want[r * q_dim + c] = half::bf16::from_f32(o_v[r * q_dim + c] * sig).to_f32();
            }
        }
        let err_gs = max_diff(&gs, &gs_want);
        assert!(err_gs < 1e-2, "gated_sigmoid_to_bf16_vec4 err={err_gs}");
    }

    #[test]
    fn gate_down_mma_matches_reference() {
        use burn::tensor::TensorData;
        let dev = Dev::default();
        let h = 2304usize;
        let rank = 64usize;
        let eps = 1e-6f64;
        let seq = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + seed * 23 + 7) % 199) as f32 - 99.0) * scale)
                .collect()
        };
        let host =
            |t: Tensor<Bk, 2>| -> Vec<f32> { t.into_data().convert::<f32>().to_vec().unwrap() };
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };
        let down_w_v = seq(rank * 2 * h, 1, 0.002);
        let down_w_t = Tensor::<Bk, 2>::from_data(TensorData::new(down_w_v, [rank, 2 * h]), &dev)
            .cast(burn::tensor::FloatDType::BF16);
        let (down_w_h, _) = handle_of_any(down_w_t.clone());

        for t in [17usize, 32, 263] {
            let hs =
                Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 10 + t, 0.08), [t, h]), &dev);
            let ms = Tensor::<Bk, 3>::from_data(
                TensorData::new(seq(t * 4 * h, 20 + t, 0.04), [t, 4, h]),
                &dev,
            );
            let x_ref = gate_input_strided(hs.clone(), &ms, 2, eps, true, true).unwrap();
            let d_ref = x_ref
                .cast(burn::tensor::FloatDType::F32)
                .matmul(
                    down_w_t
                        .clone()
                        .cast(burn::tensor::FloatDType::F32)
                        .transpose(),
                )
                .cast(burn::tensor::FloatDType::BF16);
            let d_got = gate_down_bf16_mma_strided(hs, &ms, 2, &down_w_h, rank, eps).unwrap();
            let d_ref_v = host(d_ref.cast(burn::tensor::FloatDType::F32));
            let d_got_v = host(d_got.cast(burn::tensor::FloatDType::F32));
            let d_peak = d_ref_v.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d_err = max_diff(&d_got_v, &d_ref_v) / d_peak.max(1e-6);
            eprintln!("gate_down_bf16_mma t={t}: rel_err={d_err:.3e}");
            assert!(d_err < 1.5e-2, "gate_down_bf16_mma t={t} rel_err={d_err}");
        }
    }

    #[test]
    #[ignore = "GPU timing microbench for Wave 3 4096-token row kernels"]
    fn wave3_prefill_4096_bench() {
        use burn::tensor::TensorData;
        let dev = Dev::default();
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 41 + seed * 19 + 11) % 211) as f32 - 105.0) * 0.015)
                .collect()
        };
        let t = 4096usize;
        let h = 2304usize;
        let rank = 64usize;
        let eps = 1e-6f64;
        let blocks: Vec<Tensor<Bk, 2>> = (0..6)
            .map(|b| Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 10 + b), [t, h]), &dev))
            .collect();
        let partial = Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * h, 20), [t, h]), &dev);
        let qs: [Tensor<Bk, 1>; 3] = [
            Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 21), [h]), &dev),
            Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 22), [h]), &dev),
            Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 23), [h]), &dev),
        ];
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(seq(h, 24), [h]), &dev);
        let msgs = Tensor::<Bk, 3>::from_data(TensorData::new(seq(t * 4 * h, 25), [t, 4, h]), &dev);
        let d_bf16 =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(t * rank, 26), [t, rank]), &dev)
                .cast(burn::tensor::FloatDType::BF16);
        let fg_col_t =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(2 * rank * h, 27), [2 * rank, h]), &dev)
                .cast(burn::tensor::FloatDType::BF16);
        let (fg_col_h, _) = handle_of_any(fg_col_t);
        let down_w_t =
            Tensor::<Bk, 2>::from_data(TensorData::new(seq(rank * 2 * h, 33), [rank, 2 * h]), &dev)
                .cast(burn::tensor::FloatDType::BF16);
        let (down_w_h, _) = handle_of_any(down_w_t);
        let normed_7k =
            Tensor::<Bk, 3>::from_data(TensorData::new(seq(t * 7 * h, 28), [t, 7, h]), &dev);
        let m_qs = Tensor::<Bk, 3>::from_data(TensorData::new(seq(4 * h, 29), [1, 4, h]), &dev);
        let mut hist = Tensor::<Bk, 2>::from_data(TensorData::new(seq(3 * h, 30), [3, h]), &dev);
        let cw = Tensor::<Bk, 2>::from_data(TensorData::new(seq(h * 4, 31), [h, 4]), &dev);
        let client = client_of(&partial);
        let sync = || {
            let _ = client.read_one(client.create_from_slice(&[0u8; 4]));
        };
        let bench = |name: &str, reps: usize, mut f: Box<dyn FnMut()>| {
            f();
            sync();
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = std::time::Instant::now();
                f();
                sync();
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "{name:26} med={:.3} ms min={:.3} ms",
                times[reps / 2],
                times[0]
            );
        };
        bench(
            "block_attn_single_7k",
            7,
            Box::new(|| {
                let _ = block_attention(qs[0].clone(), &blocks, partial.clone()).unwrap();
            }),
        );
        bench(
            "block_attn_triple_7k",
            7,
            Box::new(|| {
                let _ = block_attention_triple(&qs, &blocks, partial.clone()).unwrap();
            }),
        );
        bench(
            "rms_norm_bf16",
            7,
            Box::new(|| {
                let _ = rms_norm_bf16(partial.clone(), gain.clone(), eps).unwrap();
            }),
        );
        bench(
            "gate_input_strided_bf16",
            7,
            Box::new(|| {
                let _ = gate_input_strided(partial.clone(), &msgs, 1, eps, true, true).unwrap();
            }),
        );
        bench(
            "gate_fg_norm_bf16_strided",
            7,
            Box::new(|| {
                let _ = gate_fg_norm_bf16_strided(
                    d_bf16.clone(),
                    &fg_col_h,
                    partial.clone(),
                    &msgs,
                    1,
                    &gain,
                    eps,
                )
                .unwrap();
            }),
        );
        bench(
            "gate_down_bf16_mma",
            7,
            Box::new(|| {
                let _ = gate_down_bf16_mma_strided(partial.clone(), &msgs, 1, &down_w_h, rank, eps)
                    .unwrap();
            }),
        );
        bench(
            "msg_read_7k",
            7,
            Box::new(|| {
                let _ = read_messages(&normed_7k, m_qs.clone()).unwrap();
            }),
        );
        bench(
            "conv_step_vec4_add",
            7,
            Box::new(|| {
                let _ = conv_step_add(
                    &mut hist,
                    partial.clone(),
                    &cw,
                    0.7071,
                    Some(blocks[0].clone()),
                )
                .unwrap();
            }),
        );
    }
}
