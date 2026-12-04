//! Mini's attention on tensor cores, for calls of many queries: BF16 Q, K, V
//! and relative-bias operands, f32 accumulators, on-the-fly relative bias
//! projection, causal and window masks, online softmax across batched key
//! segments, and direct sink normalization on the final 1-slot batch.
//!
//! [`crate::models::inkling::flash`]'s kernel multiplies in f32 on the plain
//! lanes; it is bound by the bytes a cube reads per row it serves. Here a cube
//! serves [`rows_per_cube`] rows from two double-buffered `cp.async` key/value
//! stages (`NK = 32`), read via `ldmatrix.x4` (K) and `ldmatrix.x4.trans` (V)
//! into `mma.sync.m16n8k16`. The staging and fragment maps follow Nemotron-H's
//! MMA kernel ([`crate::models::nemotron_h`]); what differs is Mini's shape
//! (three query heads per KV head, so a fragment's sixteen rows are sixteen
//! consecutive QUERIES of one head, not sixteen heads of one query), the
//! on-the-fly relative bias (`rel_state[q, h] . rel_w[q - k]`), the window,
//! and batching up to [`MAX_RUNS_PER_LAUNCH`] KV segments per launch so `Q`
//! and the running softmax `(of, m, l)` stay in registers across segments.
//!
//! # Shape
//!
//! The grid is `(query tiles, KV heads, splits)`. A cube is `groups * QB`
//! planes; plane `w` owns head `kvh * groups + w % groups` and the sixteen
//! queries `qt * bq + (w / groups) * 16 ..`, `bq = 16 * QB`. Query tiles launch
//! in reverse order (`qt = CUBE_COUNT_X - 1 - CUBE_POS_X`) so heavier late
//! causal tiles start first and shorter early tiles fill the tail wave. When
//! `query_tiles * kv_heads` underfills the GPU, each key segment's visible
//! `NK`-key tiles are partitioned across `splits` along `CUBE_POS_Z`.
//!
//! # State
//!
//! Visible key runs are grouped into batches of up to [`MAX_RUNS_PER_LAUNCH`]
//! segments (padded to `{1, 16}` so multi-segment prefill compiles a single
//! batched kernel once on the first chunk). When
//! `slots == 1` (all long prefills), the final batch normalizes with `sinks`
//! directly in the epilogue and writes `out` in place, eliminating
//! [`flash::flash_combine_sinks_kernel`] and avoiding `po`/`pml` scratch
//! altogether whenever `runs.len() <= MAX_RUNS_PER_LAUNCH`. When `slots > 1`
//! (short image/vision prefills), `po` (`[slots, nq, heads, head_dim]`) and
//! `pml` (`[slots, nq, heads, 2]`) carry between batches and
//! [`flash::flash_combine_sinks_kernel`] merges the `slots` partials.
//!
//! # Precision
//!
//! Q, K, V, `rel_state` and `rel_w` are BF16, which is what upstream's clips
//! and norms hand to its attention. The scores, relative bias dot product and
//! softmax are f32 (using hardware `__expf` via `FastMath::ReducedPrecision`,
//! safe because masked scores use finite `NEG_INF = -1e30`). P is rounded to
//! BF16 for `P V`, as upstream casts its softmax to the query's dtype; the
//! accumulator is f32, and the denominator is the unrounded softmax's.

use cubecl::{
    e4m3,
    ir::{FastMath, MatrixIdent},
    prelude::barrier::{Barrier, copy_async_checked},
    prelude::*,
    server::Handle,
};
use half::bf16;

use crate::models::inkling::flash::{self, KeyRun, KvElem, NEG_INF, PLANE};
use crate::models::inkling::fp4quant::e2m1_bits;

const KV_BF16: u32 = 0;
const KV_FP8: u32 = 1;
const KV_NVFP4: u32 = 2;

/// Keys per staged tile.
const NK: usize = 32;
/// `cp.async` double-buffering stages.
const STAGES: usize = 2;
/// Shared-memory bytes reserved at offset 0 for the block-scope mbarrier.
const BARRIER_BYTES: usize = 16;
/// Maximum KV segments processed in a single kernel launch.
const MAX_RUNS_PER_LAUNCH: usize = 16;
/// Minimum `(query_tiles * kv_heads * splits)` cube count to aim for before
/// stopping Split-K along keys. Swept on GB10 (48 SMs, 1 active cube/SM):
/// 48 = 1 full wave gave ~3.0x speedup over 1-slot carry at `nq=40` across
/// `prior=1000..32768` with half the scratch and combine slots of 96.
const TARGET_MMA_CUBES: usize = 48;
/// Fewest visible keys worth giving a Split-K partition (one `NK`-key tile).
const MIN_MMA_KEYS_PER_SPLIT: usize = NK;
/// Upper bound on Split-K partial output scratch (`po`).
const MAX_SPLIT_SCRATCH_BYTES: usize = 64 * 1024 * 1024;
/// Sixteen-query fragments per head in a cube. A cube reads every key its
/// queries can see, so more queries per cube read each key less often: two to
/// four took a warm 4,096-token call's attention from 1.16 to 0.88 s at 32,768
/// tokens. Eight (24 planes a cube) was 8 to 12 times slower than four.
const QB: usize = 4;
/// Maximum padded relative-state width (`d_rel_pad`) supported inline.
const MAX_D_REL_PAD: usize = 64;

/// 16-byte (`Vector<bf16, 8>`) units per staged K or V row: `head_dim / 8`
/// plus 1 unit of padding. For `head_dim % 16 == 0` this count is odd (e.g.
/// 17 = 272 bytes for `head_dim = 128`), putting the 8 rows of every
/// `ldmatrix.x4` / `ldmatrix.x4.trans` matrix on 8 distinct 16-byte bank
/// groups with zero conflicts.
const fn row_v8(head_dim: usize) -> usize {
    head_dim / 8 + 1
}

fn batch_cap(n: usize) -> usize {
    if n <= 1 { 1 } else { MAX_RUNS_PER_LAUNCH }
}

/// `(head, query)` rows one cube serves.
pub fn rows_per_cube(heads: usize, kv_heads: usize) -> usize {
    heads / kv_heads * QB * 16
}

fn shared_bytes(head_dim: usize) -> usize {
    BARRIER_BYTES + 2 * STAGES * NK * row_v8(head_dim) * 16
}

/// Whether the kernel covers this shape: whole `k16` steps of a head, no more
/// planes than a cube may have, inline `rel_state`/`rel_w` width compatible
/// with 128-bit BF16 loads, and staging within the default 48 KiB.
pub fn applies(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    kv_heads > 0
        && heads > 0
        && heads % kv_heads == 0
        && heads / kv_heads <= 4
        && head_dim > 0
        && head_dim % 16 == 0
        && shared_bytes(head_dim) <= 48 * 1024
}

/// Whether inline relative-bias projection covers `d_rel_pad` (multiple of MMA `k = 16`).
pub fn applies_rel(d_rel_pad: usize) -> bool {
    d_rel_pad > 0 && d_rel_pad.is_multiple_of(16) && d_rel_pad <= MAX_D_REL_PAD
}

#[cube]
fn run_split_bounds(
    q_lo: u32,
    q_hi: u32,
    k0: u32,
    khi: u32,
    window: u32,
    splits: u32,
    sp: u32,
) -> (u32, u32) {
    let mut lo = 0u32;
    let mut hi = khi;
    if q_hi + 1u32 <= k0 {
        hi = lo;
    } else if q_hi + 1u32 - k0 < hi {
        hi = q_hi + 1u32 - k0;
    }
    if window > 0u32 && q_lo + 1u32 > window + k0 {
        lo = q_lo + 1u32 - window - k0;
    }
    if hi < lo {
        hi = lo;
    }
    let mut s_lo = lo;
    let mut s_hi = hi;
    if splits > 1u32 {
        let nk = comptime!(NK as u32);
        let tiles = (hi - lo + nk - 1u32) / nk;
        let base = tiles / splits;
        let rem = tiles % splits;
        let mut extra = sp;
        let mut own = base;
        if sp < rem {
            own += 1u32;
        } else {
            extra = rem;
        }
        let start_tile = sp * base + extra;
        let cand_lo = lo + start_tile * nk;
        if cand_lo < hi {
            s_lo = cand_lo;
        } else {
            s_lo = hi;
        }
        let cand_hi = s_lo + own * nk;
        if cand_hi < hi {
            s_hi = cand_hi;
        } else {
            s_hi = hi;
        }
    }
    (s_lo, s_hi)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn copy_tile_kv_async(
    ks: &Sequence<Array<Vector<bf16, Const<8>>>>,
    vs: &Sequence<Array<Vector<bf16, Const<8>>>>,
    sk: &mut SharedMemory<Vector<bf16, Const<8>>>,
    sv: &mut SharedMemory<Vector<bf16, Const<8>>>,
    r: u32,
    tile_t: u32,
    s_hi: u32,
    kvh: usize,
    u: usize,
    stage_base: usize,
    #[comptime] units: usize,
    #[comptime] kv_row_v8: usize,
    #[comptime] head_v8: usize,
    #[comptime] stride_v8: usize,
) {
    let tile_v8_active = comptime!(NK * head_v8);
    let rounds = comptime!(tile_v8_active.div_ceil(units));
    #[unroll]
    for rr in 0..ks.len() {
        if r == rr as u32 {
            let k = ks.index(rr);
            let v = vs.index(rr);
            #[unroll]
            for rd in 0..rounds {
                let i = rd * units + u;
                if i < tile_v8_active {
                    let j = i / head_v8;
                    let d8 = i % head_v8;
                    let key = tile_t + j as u32;
                    let live = key < s_hi;
                    let row = select(live, key, tile_t) as usize;
                    let len = u32::cast_from(live) as usize;
                    let src = row * kv_row_v8 + kvh * head_v8 + d8;
                    let dst = stage_base + j * stride_v8 + d8;
                    copy_async_checked(
                        &k.slice(src, src + len),
                        &mut sk.slice_mut(dst, dst + 1usize),
                        8u32,
                    );
                    copy_async_checked(
                        &v.slice(src, src + len),
                        &mut sv.slice_mut(dst, dst + 1usize),
                        8u32,
                    );
                }
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_tile_kv_fp8(
    ks: &Sequence<Array<Vector<e4m3, Const<8>>>>,
    vs: &Sequence<Array<Vector<e4m3, Const<8>>>>,
    sk: &mut SharedMemory<Vector<bf16, Const<8>>>,
    sv: &mut SharedMemory<Vector<bf16, Const<8>>>,
    r: u32,
    tile_t: u32,
    s_hi: u32,
    kvh: usize,
    u: usize,
    stage_base: usize,
    #[comptime] units: usize,
    #[comptime] kv_row_v8: usize,
    #[comptime] head_v8: usize,
    #[comptime] stride_v8: usize,
) {
    let tile_v8_active = comptime!(NK * head_v8);
    let rounds = comptime!(tile_v8_active.div_ceil(units));
    #[unroll]
    for rr in 0..ks.len() {
        if r == rr as u32 {
            let k = ks.index(rr);
            let v = vs.index(rr);
            #[unroll]
            for rd in 0..rounds {
                let i = rd * units + u;
                if i < tile_v8_active {
                    let j = i / head_v8;
                    let d8 = i % head_v8;
                    let key = tile_t + j as u32;
                    let dst = stage_base + j * stride_v8 + d8;
                    if key < s_hi {
                        let src = key as usize * kv_row_v8 + kvh * head_v8 + d8;
                        sk[dst] = Vector::<bf16, Const<8>>::cast_from(
                            Vector::<f32, Const<8>>::cast_from(k[src]),
                        );
                        sv[dst] = Vector::<bf16, Const<8>>::cast_from(
                            Vector::<f32, Const<8>>::cast_from(v[src]),
                        );
                    } else {
                        sk[dst] = Vector::<bf16, Const<8>>::cast_from(0.0f32);
                        sv[dst] = Vector::<bf16, Const<8>>::cast_from(0.0f32);
                    }
                }
            }
        }
    }
}

#[cube]
fn unpack_nvfp4_bf16_v8(word: u32, scale: f32) -> Vector<bf16, Const<8>> {
    let mut out = Vector::<bf16, Const<8>>::empty();
    #[unroll]
    for i in 0..8usize {
        out[i] = bf16::cast_from(e2m1_bits((word >> ((i * 4) as u32)) & 15u32) * scale);
    }
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_tile_kv_nvfp4(
    ks: &Sequence<Array<u32>>,
    vs: &Sequence<Array<u32>>,
    ks_sc: &Sequence<Array<e4m3>>,
    vs_sc: &Sequence<Array<e4m3>>,
    sk: &mut SharedMemory<Vector<bf16, Const<8>>>,
    sv: &mut SharedMemory<Vector<bf16, Const<8>>>,
    r: u32,
    tile_t: u32,
    s_hi: u32,
    kvh: usize,
    u: usize,
    stage_base: usize,
    #[comptime] units: usize,
    #[comptime] kv_row_v8: usize,
    #[comptime] head_v8: usize,
    #[comptime] stride_v8: usize,
) {
    let tile_v8_active = comptime!(NK * head_v8);
    let rounds = comptime!(tile_v8_active.div_ceil(units));
    #[unroll]
    for rr in 0..ks.len() {
        if r == rr as u32 {
            let k = ks.index(rr);
            let v = vs.index(rr);
            let ksc = ks_sc.index(rr);
            let vsc = vs_sc.index(rr);
            #[unroll]
            for rd in 0..rounds {
                let i = rd * units + u;
                if i < tile_v8_active {
                    let j = i / head_v8;
                    let d8 = i % head_v8;
                    let key = tile_t + j as u32;
                    let dst = stage_base + j * stride_v8 + d8;
                    if key < s_hi {
                        let src = key as usize * kv_row_v8 + kvh * head_v8 + d8;
                        let s_src = src / 2usize;
                        sk[dst] = unpack_nvfp4_bf16_v8(k[src], f32::cast_from(ksc[s_src]));
                        sv[dst] = unpack_nvfp4_bf16_v8(v[src], f32::cast_from(vsc[s_src]));
                    } else {
                        sk[dst] = Vector::<bf16, Const<8>>::cast_from(0.0f32);
                        sv[dst] = Vector::<bf16, Const<8>>::cast_from(0.0f32);
                    }
                }
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn rel_bias_mma_tile<N: Size>(
    rf: &Array<Vector<bf16, N>>,
    rel_w: &Array<Vector<bf16, N>>,
    q_base: u32,
    k_end: u32,
    eff: u32,
    lane: u32,
    #[comptime] bt: usize,
    #[comptime] check_lo: bool,
    #[comptime] check_hi: bool,
    #[comptime] rel_k_steps: usize,
    #[comptime] rel_v2: usize,
) -> Array<Vector<f32, N>> {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);
    let zero_b = Vector::<bf16, N>::cast_from(0.0f32);
    let zero_c = Vector::<f32, N>::cast_from(0.0f32);
    let mut c = Array::<Vector<f32, N>>::new(vc_c);
    #[unroll]
    for i in 0..vc_c {
        c[i] = zero_c;
    }
    #[unroll]
    for rk in 0..rel_k_steps {
        let mut a = Array::<Vector<bf16, N>>::new(vc_a);
        #[unroll]
        for i in 0..vc_a {
            a[i] = rf[rk * vc_a + i];
        }
        let mut b = Array::<Vector<bf16, N>>::new(vc_b);
        #[unroll]
        for i in 0..vc_b {
            let (bk, bn) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
            let kvec = rk * 8usize + (bk as usize / 2usize);
            let d_lhs = q_base + comptime!((bt * 8usize) as u32) + bn;
            if comptime!(!check_lo && !check_hi) {
                let d = (d_lhs - k_end) as usize;
                b[i] = rel_w[d * rel_v2 + kvec];
            } else if comptime!(!check_lo) {
                let d = d_lhs - k_end;
                let mut wv = zero_b;
                if d < eff {
                    wv = rel_w[d as usize * rel_v2 + kvec];
                }
                b[i] = wv;
            } else {
                let mut wv = zero_b;
                if d_lhs >= k_end && d_lhs - k_end < eff {
                    let d = (d_lhs - k_end) as usize;
                    wv = rel_w[d * rel_v2 + kvec];
                }
                b[i] = wv;
            }
        }
        let d = def.execute(&a, &b, &c);
        #[unroll]
        for i in 0..vc_c {
            c[i] = d[i];
        }
    }
    c
}

/// Stream the 6 Toeplitz relative-bias N-tiles through a 2-tile register window
/// (`b_prev`, `b_curr` = 8 f32 regs instead of 36), applying `sacc * scaling + bias`
/// directly into `sacc` for all 8 `(nt, i)` slots.
#[cube]
#[allow(clippy::too_many_arguments)]
fn stream_toeplitz_rel_bias<N: Size>(
    sacc: &mut Array<Vector<f32, N>>,
    rel_state: &Array<Vector<bf16, N>>,
    rel_w: &Array<Vector<bf16, N>>,
    scaling: f32,
    qp: u32,
    nq: u32,
    q_base: u32,
    k_end: u32,
    eff: u32,
    head: usize,
    lane: u32,
    #[comptime] heads: usize,
    #[comptime] rel_k_steps: usize,
    #[comptime] rel_v2: usize,
    #[comptime] bounded: bool,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    // Load rel_state A-fragments from L1-cached rel_state only when near.
    let mut rf = Array::<Vector<bf16, N>>::new(comptime!(rel_k_steps * vc_a));
    #[unroll]
    for rk in 0..rel_k_steps {
        #[unroll]
        for i in 0..vc_a {
            let (row, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
            let mut val = Vector::<bf16, N>::cast_from(0.0f32);
            let qrow = qp + row;
            if qrow < nq {
                let at =
                    (qrow as usize * heads + head) * rel_v2 + rk * 8usize + (col as usize / 2usize);
                val = rel_state[at];
            }
            rf[rk * vc_a + i] = val;
        }
    }

    let (row0, col0) = def.position_of_nth(lane, 0u32, MatrixIdent::Accumulator);
    let (row1, col1) = def.position_of_nth(lane, vs_c as u32, MatrixIdent::Accumulator);
    let quad_base = lane & 0xFFFF_FFFCu32;
    let r_even = (row0 & 1u32) == 0u32;

    let mut b_prev = rel_bias_mma_tile(
        &rf,
        rel_w,
        q_base,
        k_end,
        eff,
        lane,
        0usize,
        bounded,
        bounded,
        rel_k_steps,
        rel_v2,
    );

    #[unroll]
    for step in 0..5usize {
        let b_curr = rel_bias_mma_tile(
            &rf,
            rel_w,
            q_base,
            k_end,
            eff,
            lane,
            comptime!(step + 1usize),
            bounded,
            comptime!(bounded || step == 4usize),
            rel_k_steps,
            rel_v2,
        );
        let t1_base = comptime!(((step + 1usize) * 8usize) as u32);

        if comptime!(step < 4usize) {
            let nt = comptime!(3usize - step);
            let pv = b_prev[0usize];
            let cv = b_curr[0usize];
            let p_e0 = select(r_even, pv[1], pv[0]);
            let p_e1 = select(r_even, pv[0], pv[1]);
            let c_e0 = select(r_even, cv[1], cv[0]);
            let c_e1 = select(r_even, cv[0], cv[1]);

            let u0 = row0 + comptime!((31usize - nt * 8usize) as u32) - col0;
            let u1 = u0 - 1u32;
            let src0 = quad_base | ((u0 & 7u32) >> 1u32);
            let src1 = quad_base | ((u1 & 7u32) >> 1u32);
            let bias0 = select(
                u0 >= t1_base,
                plane_shuffle(c_e0, src0),
                plane_shuffle(p_e0, src0),
            );
            let bias1 = select(
                u1 >= t1_base,
                plane_shuffle(c_e1, src1),
                plane_shuffle(p_e1, src1),
            );
            let mut sv = sacc[nt * vc_c];
            sv[0] = sv[0] * scaling + bias0;
            sv[1] = sv[1] * scaling + bias1;
            sacc[nt * vc_c] = sv;
        }

        if comptime!(step >= 1usize) {
            let nt = comptime!(4usize - step);
            let pv = b_prev[1usize];
            let cv = b_curr[1usize];
            let p_e0 = select(r_even, pv[1], pv[0]);
            let p_e1 = select(r_even, pv[0], pv[1]);
            let c_e0 = select(r_even, cv[1], cv[0]);
            let c_e1 = select(r_even, cv[0], cv[1]);

            let u0 = row1 + comptime!((31usize - nt * 8usize) as u32) - col1;
            let u1 = u0 - 1u32;
            let src0 = quad_base | ((u0 & 7u32) >> 1u32);
            let src1 = quad_base | ((u1 & 7u32) >> 1u32);
            let bias0 = select(
                u0 >= t1_base,
                plane_shuffle(c_e0, src0),
                plane_shuffle(p_e0, src0),
            );
            let bias1 = select(
                u1 >= t1_base,
                plane_shuffle(c_e1, src1),
                plane_shuffle(p_e1, src1),
            );
            let mut sv = sacc[nt * vc_c + 1usize];
            sv[0] = sv[0] * scaling + bias0;
            sv[1] = sv[1] * scaling + bias1;
            sacc[nt * vc_c + 1usize] = sv;
        }

        #[unroll]
        for i in 0..vc_c {
            b_prev[i] = b_curr[i];
        }
    }
}

#[cube(launch_unchecked, fast_math = FastMath::ReducedPrecision | FastMath::NotNaN | FastMath::NotInf)]
#[allow(clippy::too_many_arguments)]
fn attend_mma_kernel<N: Size, G: Float>(
    q: &Array<Vector<bf16, N>>,
    ks: &Sequence<Array<Vector<bf16, Const<8>>>>,
    vs: &Sequence<Array<Vector<bf16, Const<8>>>>,
    ks_fp8: &Sequence<Array<Vector<e4m3, Const<8>>>>,
    vs_fp8: &Sequence<Array<Vector<e4m3, Const<8>>>>,
    ks_fp4: &Sequence<Array<u32>>,
    vs_fp4: &Sequence<Array<u32>>,
    ks_sc: &Sequence<Array<e4m3>>,
    vs_sc: &Sequence<Array<e4m3>>,
    k0s: &Sequence<u32>,
    khis: &Sequence<u32>,
    rel_state: &Array<Vector<bf16, N>>,
    rel_w: &Array<Vector<bf16, N>>,
    sinks: &Array<f32>,
    gate: &Array<Vector<G, N>>,
    po: &mut Array<Vector<f32, N>>,
    po_bf16: &mut Array<Vector<bf16, N>>,
    pml: &mut Array<f32>,
    scaling: f32,
    nq: u32,
    q0: u32,
    n_runs: u32,
    eff: u32,
    window: u32,
    carry: u32,
    finalize: u32,
    fuse_gate: u32,
    splits: u32,
    gate_stride_pairs: usize,
    gate_off_pairs: usize,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] head_dim: usize,
    #[comptime] d_rel_pad: usize,
    #[comptime] kv_mode: u32,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    // Created in the entry block so CubeCL places the mbarrier at shared
    // offset 0 ahead of the 16-byte-aligned K/V stage buffers.
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    let stride_v8 = comptime!(row_v8(head_dim));
    let tile_v8 = comptime!(NK * stride_v8);
    let stages = comptime!(if kv_mode == KV_BF16 { STAGES } else { 1usize });
    let mut sk = SharedMemory::<Vector<bf16, Const<8>>>::new_aligned(
        comptime!(stages * NK * stride_v8),
        16usize,
    );
    let mut sv = SharedMemory::<Vector<bf16, Const<8>>>::new_aligned(
        comptime!(stages * NK * stride_v8),
        16usize,
    );

    let groups = comptime!(heads / kv_heads);
    let units = comptime!(heads / kv_heads * QB * PLANE as usize);
    let q_tiles = (nq + comptime!((QB * 16 - 1) as u32)) / comptime!((QB * 16) as u32);
    let qt = q_tiles - 1u32 - CUBE_POS_X;
    let kvh = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z;
    let u = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE;
    let warp = (UNIT_POS_X / PLANE) as usize;
    let head = kvh * groups + warp % groups;
    let sub = (warp / groups) as u32;

    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    // Q indices are in BF16 pairs; K and V global loads are 128-bit BF16x8 vectors.
    let q_row_pairs = comptime!(heads * head_dim / 2);
    let head_pairs = comptime!(head_dim / 2);
    let head_v8 = comptime!(head_dim / 8);
    let kv_row_v8 = comptime!(kv_heads * head_dim / 8);
    let k_steps = comptime!(head_dim / 16);
    let dim_tiles = comptime!(head_dim / 8);
    let dim_tile_pairs = comptime!(dim_tiles / 2);
    let key_tiles = comptime!(NK / 8);
    let key_tile_pairs = comptime!(key_tiles / 2);
    let pv_steps = comptime!(NK / 16);
    let rel_k_steps = comptime!(d_rel_pad / 16);
    let rel_v2 = comptime!(d_rel_pad / 2);

    let bq = comptime!((QB * 16) as u32);
    let q_first = qt * bq;
    // This plane's first query, block-local.
    let qp = q_first + sub * 16u32;

    let q_lo = q0 + q_first;
    let mut q_hi = q0 + nq - 1u32;
    if q_first + bq <= nq {
        q_hi = q_lo + bq - 1u32;
    }

    // Check whether any run in this batch has visible keys for this (qt, sp).
    let mut any_work = false;
    #[unroll]
    for rr in 0..k0s.len() {
        if (rr as u32) < n_runs {
            let k0 = *k0s.index(rr);
            let khi = *khis.index(rr);
            let (s_lo, s_hi) = run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp);
            if s_lo < s_hi {
                any_work = true;
            }
        }
    }

    let need_run = carry == 0u32 || finalize != 0u32 || any_work;
    if need_run {
        // --- Q as k16 A fragments, held in registers across the whole batch --
        let mut qf = Array::<Vector<bf16, N>>::new(comptime!(k_steps * vc_a));
        if any_work {
            #[unroll]
            for kk in 0..k_steps {
                #[unroll]
                for i in 0..vc_a {
                    let (row, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
                    let mut val = Vector::<bf16, N>::cast_from(0.0f32);
                    let qrow = qp + row;
                    if qrow < nq {
                        let at = qrow as usize * q_row_pairs
                            + head * head_pairs
                            + (kk * 16usize + col as usize) / 2usize;
                        val = q[at];
                    }
                    qf[kk * vc_a + i] = val;
                }
            }
        }

        // --- running softmax state for the rows this lane holds --------------
        let mut m = Array::<f32>::new(vc_c);
        let mut l = Array::<f32>::new(vc_c);
        let mut of = Array::<Vector<f32, N>>::new(comptime!(dim_tiles * vc_c));
        #[unroll]
        for i in 0..vc_c {
            let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
            let qrow = qp + row;
            let cell = (sp * nq + qrow) * comptime!(heads as u32) + head as u32;
            let mut mi = f32::new(NEG_INF);
            let mut li = f32::new(0.0f32);
            let resume = carry != 0u32 && qrow < nq;
            if resume {
                mi = pml[(cell * 2u32) as usize];
                li = pml[(cell * 2u32 + 1u32) as usize];
            }
            m[i] = mi;
            l[i] = li;
            #[unroll]
            for dt in 0..dim_tiles {
                let mut ov = Vector::<f32, N>::cast_from(0.0f32);
                if resume {
                    let base = cell * comptime!(head_dim as u32);
                    ov = po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize];
                }
                of[dt * vc_c + i] = ov;
            }
        }
        let mut sacc = Array::<Vector<f32, N>>::new(comptime!(key_tiles * vc_c));

        // ldmatrix.x4 lane offsets in 16-byte (`Vector<bf16, 8>`) units:
        // K (non-transposed): matrices 0,1 = keys 0..8 dims 0..8, 8..16;
        //                     matrices 2,3 = keys 8..16 dims 0..8, 8..16.
        // V (transposed):     matrices 0,1 = keys 0..8, 8..16 dims 0..8;
        //                     matrices 2,3 = keys 0..8, 8..16 dims 8..16.
        let k_lane = ((lane as usize / 16usize) * 8usize + (lane as usize % 8usize)) * stride_v8
            + ((lane as usize / 8usize) & 1usize);
        let v_lane = (lane as usize % 16usize) * stride_v8 + (lane as usize / 16usize);
        let mut bphase = 0u32;

        if any_work {
            let mut r = 0u32;
            while r < n_runs {
                let mut k0 = 0u32;
                let mut khi = 0u32;
                #[unroll]
                for rr in 0..k0s.len() {
                    if r == rr as u32 {
                        k0 = *k0s.index(rr);
                        khi = *khis.index(rr);
                    }
                }
                let (s_lo, s_hi) = run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp);
                if s_lo < s_hi {
                    if comptime!(kv_mode == KV_BF16) {
                        let first_stage = (bphase & 1u32) as usize;
                        copy_tile_kv_async(
                            ks,
                            vs,
                            &mut sk,
                            &mut sv,
                            r,
                            s_lo,
                            s_hi,
                            kvh,
                            u,
                            first_stage * tile_v8,
                            units,
                            kv_row_v8,
                            head_v8,
                            stride_v8,
                        );
                        barrier.commit_copy_async();
                        barrier.arrive();
                    }

                    let mut t = s_lo;
                    while t < s_hi {
                        let mut stage_base = 0usize;
                        let next = t + comptime!(NK as u32);
                        if comptime!(kv_mode == KV_BF16) {
                            let stage = (bphase & 1u32) as usize;
                            stage_base = stage * tile_v8;
                            barrier.wait_parity(bphase & 1u32);
                            bphase += 1u32;

                            if next < s_hi {
                                let next_stage = (bphase & 1u32) as usize;
                                copy_tile_kv_async(
                                    ks,
                                    vs,
                                    &mut sk,
                                    &mut sv,
                                    r,
                                    next,
                                    s_hi,
                                    kvh,
                                    u,
                                    next_stage * tile_v8,
                                    units,
                                    kv_row_v8,
                                    head_v8,
                                    stride_v8,
                                );
                            }
                            barrier.commit_copy_async();
                        } else if comptime!(kv_mode == KV_FP8) {
                            load_tile_kv_fp8(
                                ks_fp8, vs_fp8, &mut sk, &mut sv, r, t, s_hi, kvh, u, 0usize,
                                units, kv_row_v8, head_v8, stride_v8,
                            );
                            sync_cube();
                        } else {
                            load_tile_kv_nvfp4(
                                ks_fp4, vs_fp4, ks_sc, vs_sc, &mut sk, &mut sv, r, t, s_hi, kvh, u,
                                0usize, units, kv_row_v8, head_v8, stride_v8,
                            );
                            sync_cube();
                        }

                        // --- S = Q K^T via ldmatrix.x4 -----------------------
                        #[unroll]
                        for idx in 0..comptime!(key_tiles * vc_c) {
                            sacc[idx] = Vector::<f32, N>::cast_from(0.0f32);
                        }
                        #[unroll]
                        for kk in 0..k_steps {
                            let mut a = Array::<Vector<bf16, N>>::new(vc_a);
                            #[unroll]
                            for i in 0..vc_a {
                                a[i] = qf[kk * vc_a + i];
                            }
                            #[unroll]
                            for nt2 in 0..key_tile_pairs {
                                let at = stage_base
                                    + nt2 * comptime!(16 * stride_v8)
                                    + kk * 2usize
                                    + k_lane;
                                let quad = def.load_matrix::<_, N>(
                                    &sk.slice(at, at + 1usize),
                                    MatrixIdent::B,
                                    4usize,
                                    false,
                                );
                                #[unroll]
                                for h in 0..2usize {
                                    let nt = nt2 * 2usize + h;
                                    let mut b = Array::<Vector<bf16, N>>::new(vc_b);
                                    #[unroll]
                                    for i in 0..vc_b {
                                        b[i] = quad[h * vc_b + i];
                                    }
                                    let mut c = Array::<Vector<f32, N>>::new(vc_c);
                                    #[unroll]
                                    for i in 0..vc_c {
                                        c[i] = sacc[nt * vc_c + i];
                                    }
                                    let d = def.execute(&a, &b, &c);
                                    #[unroll]
                                    for i in 0..vc_c {
                                        sacc[nt * vc_c + i] = d[i];
                                    }
                                }
                            }
                        }

                        // --- bias, masks and online softmax ----------------------
                        let near = eff > 0u32 && q_lo < k0 + t + comptime!(NK as u32) + eff;
                        let interior = t + comptime!(NK as u32) <= s_hi
                            && q_first + bq <= nq
                            && k0 + t + comptime!(NK as u32) <= q_lo + 1u32
                            && (window == 0u32 || q_hi < k0 + t + window);
                        let unmasked_fast = interior && (!near || q_hi < k0 + t + eff);

                        if unmasked_fast {
                            // Unmasked interior fast path: either no bias (`!near`, dominant at
                            // long context) or all-in-range Toeplitz bias (`near`, dominant in
                            // sliding layers), sharing one unmasked softmax epilogue.
                            if near {
                                stream_toeplitz_rel_bias(
                                    &mut sacc,
                                    rel_state,
                                    rel_w,
                                    scaling,
                                    qp,
                                    nq,
                                    q0 + qp,
                                    k0 + t + comptime!((NK - 1) as u32),
                                    eff,
                                    head,
                                    lane,
                                    heads,
                                    rel_k_steps,
                                    rel_v2,
                                    false,
                                );
                            } else {
                                let scale_v = Vector::<f32, N>::cast_from(scaling);
                                #[unroll]
                                for idx in 0..comptime!(key_tiles * vc_c) {
                                    sacc[idx] = sacc[idx] * scale_v;
                                }
                            }
                            #[unroll]
                            for i in 0..vc_c {
                                let mut tile_max = f32::new(NEG_INF);
                                #[unroll]
                                for nt in 0..key_tiles {
                                    let sv = sacc[nt * vc_c + i];
                                    #[unroll]
                                    for e in 0..vs_c {
                                        if sv[e] > tile_max {
                                            tile_max = sv[e];
                                        }
                                    }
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
                                let alpha = Exp::exp(m[i] - m_new);
                                let mut row_sum = f32::new(0.0f32);
                                #[unroll]
                                for nt in 0..key_tiles {
                                    let mut sv = sacc[nt * vc_c + i];
                                    #[unroll]
                                    for e in 0..vs_c {
                                        let pe = Exp::exp(sv[e] - m_new);
                                        sv[e] = pe;
                                        row_sum += pe;
                                    }
                                    sacc[nt * vc_c + i] = sv;
                                }
                                row_sum += plane_shuffle_xor(row_sum, 1u32);
                                row_sum += plane_shuffle_xor(row_sum, 2u32);
                                l[i] = l[i] * alpha + row_sum;
                                m[i] = m_new;
                                let alpha_v = Vector::<f32, N>::cast_from(alpha);
                                #[unroll]
                                for dt in 0..dim_tiles {
                                    of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                                }
                            }
                        } else {
                            let q_base = q0 + qp;
                            let k_base = k0 + t;
                            let k_end = k_base + comptime!((NK - 1) as u32);
                            let warp_near =
                                near && q_base + 15u32 >= k_base && q_base < k_end + eff;
                            if warp_near {
                                stream_toeplitz_rel_bias(
                                    &mut sacc,
                                    rel_state,
                                    rel_w,
                                    scaling,
                                    qp,
                                    nq,
                                    q_base,
                                    k_end,
                                    eff,
                                    head,
                                    lane,
                                    heads,
                                    rel_k_steps,
                                    rel_v2,
                                    true,
                                );
                            } else {
                                let scale_v = Vector::<f32, N>::cast_from(scaling);
                                #[unroll]
                                for idx in 0..comptime!(key_tiles * vc_c) {
                                    sacc[idx] = sacc[idx] * scale_v;
                                }
                            }

                            #[unroll]
                            for i in 0..vc_c {
                                let (row, col) = def.position_of_nth(
                                    lane,
                                    (i * vs_c) as u32,
                                    MatrixIdent::Accumulator,
                                );
                                let qrow = qp + row;
                                let q_abs = q0 + qrow;
                                let mut tile_max = f32::new(NEG_INF);
                                #[unroll]
                                for nt in 0..key_tiles {
                                    let mut sv = sacc[nt * vc_c + i];
                                    #[unroll]
                                    for e in 0..vs_c {
                                        let key = t + (nt * 8usize + e) as u32 + col;
                                        let key_abs = k0 + key;
                                        let mut vis = key < s_hi && qrow < nq && key_abs <= q_abs;
                                        if window > 0u32 && vis && q_abs - key_abs >= window {
                                            vis = false;
                                        }
                                        let mut s = sv[e];
                                        if !vis {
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
                                let alpha_v = Vector::<f32, N>::cast_from(alpha);
                                #[unroll]
                                for dt in 0..dim_tiles {
                                    of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                                }
                            }
                        }

                        // --- O += P V via ldmatrix.x4.trans ------------------
                        #[unroll]
                        for kk in 0..pv_steps {
                            let mut p = Array::<Vector<bf16, N>>::new(vc_a);
                            #[unroll]
                            for i in 0..vc_c {
                                p[i] = Vector::<bf16, N>::cast_from(sacc[(kk * 2usize) * vc_c + i]);
                                p[i + vc_c] = Vector::<bf16, N>::cast_from(
                                    sacc[(kk * 2usize + 1usize) * vc_c + i],
                                );
                            }
                            #[unroll]
                            for dt2 in 0..dim_tile_pairs {
                                let at = stage_base
                                    + kk * comptime!(16 * stride_v8)
                                    + dt2 * 2usize
                                    + v_lane;
                                let quad = def.load_matrix::<_, N>(
                                    &sv.slice(at, at + 1usize),
                                    MatrixIdent::B,
                                    4usize,
                                    true,
                                );
                                #[unroll]
                                for h in 0..2usize {
                                    let dt = dt2 * 2usize + h;
                                    let mut b = Array::<Vector<bf16, N>>::new(vc_b);
                                    #[unroll]
                                    for i in 0..vc_b {
                                        b[i] = quad[h * vc_b + i];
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
                        }
                        if comptime!(kv_mode == KV_BF16) {
                            barrier.arrive();
                        } else {
                            sync_cube();
                        }

                        t = next;
                    }
                    if comptime!(kv_mode == KV_BF16) {
                        barrier.wait_parity(bphase & 1u32);
                        bphase += 1u32;
                    }
                }
                r += 1u32;
            }
        }

        // --- epilogue: either normalize directly with sinks, or spill state --
        if finalize != 0u32 {
            #[unroll]
            for i in 0..vc_c {
                let (row, col) =
                    def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
                let qrow = qp + row;
                if qrow < nq {
                    let cell = qrow * comptime!(heads as u32) + head as u32;
                    let sink = sinks[cell as usize];
                    let mut mx = sink;
                    if m[i] > mx {
                        mx = m[i];
                    }
                    let mut wt = f32::new(0.0f32);
                    if m[i] > f32::new(NEG_INF) {
                        wt = Exp::exp(m[i] - mx);
                    }
                    let den = Exp::exp(sink - mx) + wt * l[i];
                    let scale_o = Vector::<f32, N>::cast_from(wt / den);
                    let base = cell * comptime!(head_dim as u32);
                    if fuse_gate != 0u32 {
                        let g_base = qrow as usize * gate_stride_pairs
                            + gate_off_pairs
                            + head * head_pairs
                            + (col as usize / 2usize);
                        #[unroll]
                        for dt in 0..dim_tiles {
                            let ov = of[dt * vc_c + i] * scale_o;
                            let gv = Vector::<f32, N>::cast_from(gate[g_base + dt * 4usize]);
                            let mut out_v = Vector::<bf16, N>::empty();
                            #[unroll]
                            for e in 0..2usize {
                                let x = gv[e];
                                let ex = Exp::exp(-Abs::abs(x));
                                let sig =
                                    select(x >= 0.0f32, 1.0f32 / (1.0f32 + ex), ex / (1.0f32 + ex));
                                out_v[e] = bf16::cast_from(ov[e] * sig);
                            }
                            po_bf16[((base + (dt * 8usize) as u32 + col) / 2u32) as usize] = out_v;
                        }
                    } else {
                        #[unroll]
                        for dt in 0..dim_tiles {
                            po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize] =
                                of[dt * vc_c + i] * scale_o;
                        }
                    }
                }
            }
        } else {
            #[unroll]
            for i in 0..vc_c {
                let (row, col) =
                    def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
                let qrow = qp + row;
                if qrow < nq {
                    let cell = (sp * nq + qrow) * comptime!(heads as u32) + head as u32;
                    let base = cell * comptime!(head_dim as u32);
                    #[unroll]
                    for dt in 0..dim_tiles {
                        po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize] =
                            of[dt * vc_c + i];
                    }
                    if col == 0u32 {
                        pml[(cell * 2u32) as usize] = m[i];
                        pml[(cell * 2u32 + 1u32) as usize] = l[i];
                    }
                }
            }
        }
    }
}

fn visible_span_bounds(
    run_lo: usize,
    run_hi: usize,
    run_base: usize,
    q0: usize,
    nq: usize,
    window: Option<usize>,
) -> usize {
    let q_hi = q0 + nq - 1;
    let hi = run_hi.min((q_hi + 1).saturating_sub(run_base));
    let lo = window
        .filter(|&w| w > 0)
        .map_or(0, |w| (q0 + 1).saturating_sub(w.saturating_add(run_base)));
    hi.saturating_sub(lo.max(run_lo))
}

fn visible_span(run: &KeyRun<'_>, q0: usize, nq: usize, window: Option<usize>) -> usize {
    visible_span_bounds(run.lo, run.hi, run.base, q0, nq, window)
}

/// Choose how many parallel key-split slots `attend_mma_launch` allocates.
///
/// Every batch of key segments carries into the same `slots` partials,
/// so scratch memory and the final combine stay bounded by `slots` regardless
/// of how many KV segments the context spans.
pub(crate) fn plan_slots_with(
    max_vis_span: usize,
    q_tiles: usize,
    kv_heads: usize,
    q_elems: usize,
    target_cubes: usize,
    min_keys_per_split: usize,
    max_scratch_bytes: usize,
) -> usize {
    let base_cubes = q_tiles.saturating_mul(kv_heads);
    if base_cubes == 0 || base_cubes >= target_cubes || min_keys_per_split == 0 || q_elems == 0 {
        return 1;
    }
    let want = target_cubes.div_ceil(base_cubes);
    let max_by_span = max_vis_span.div_ceil(min_keys_per_split).max(1);
    let per_slot_bytes = q_elems.saturating_mul(core::mem::size_of::<f32>());
    let max_by_scratch = (max_scratch_bytes / per_slot_bytes)
        .min(u32::MAX as usize / q_elems)
        .max(1);
    want.min(max_by_span).min(max_by_scratch).max(1)
}

/// Attention of `nq` queries at absolute positions `q0 ..` over `runs`.
///
/// `q` is `[nq, heads * head_dim]` BF16, `rel_state` `[nq * heads, d_rel_pad]`
/// BF16 (zero-padded from `d_rel` to `d_rel_pad`), `rel_w`
/// `[rel_extent_pad, d_rel_pad]` BF16 (row-major per distance `d`), `sinks`
/// `[nq, heads]` f32, all contiguous; a run's `k` and `v` are `[rows, kv_heads
/// * head_dim]` BF16 of which the first `hi` rows are keys, `base` the
/// absolute position of row 0 (`lo` must be 0). Returns `[nq, heads *
/// head_dim]` f32.
#[allow(clippy::too_many_arguments)]
pub fn attend_mma_launch<R: Runtime>(
    client: &ComputeClient<R>,
    q: &Handle,
    runs: &[KeyRun<'_>],
    rel_state: &Handle,
    rel_w: &Handle,
    rel_w_rows: usize,
    d_rel_pad: usize,
    sinks: &Handle,
    nq: usize,
    q0: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eff: usize,
    window: Option<usize>,
    scaling: f32,
) -> Handle {
    attend_mma_launch_kv(
        client,
        q,
        runs,
        KvElem::Bf16,
        rel_state,
        rel_w,
        rel_w_rows,
        d_rel_pad,
        sinks,
        nq,
        q0,
        heads,
        kv_heads,
        head_dim,
        eff,
        window,
        scaling,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attend_mma_launch_kv<R: Runtime>(
    client: &ComputeClient<R>,
    q: &Handle,
    runs: &[KeyRun<'_>],
    kv: KvElem,
    rel_state: &Handle,
    rel_w: &Handle,
    rel_w_rows: usize,
    d_rel_pad: usize,
    sinks: &Handle,
    nq: usize,
    q0: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eff: usize,
    window: Option<usize>,
    scaling: f32,
) -> Handle {
    let dummy_gate = client.empty(8);
    attend_mma_launch_inner::<R, f32>(
        client,
        q,
        runs,
        kv,
        rel_state,
        rel_w,
        rel_w_rows,
        d_rel_pad,
        sinks,
        None,
        &dummy_gate,
        0,
        0,
        nq,
        q0,
        heads,
        kv_heads,
        head_dim,
        eff,
        window,
        scaling,
        TARGET_MMA_CUBES,
        MIN_MMA_KEYS_PER_SPLIT,
        MAX_SPLIT_SCRATCH_BYTES,
    )
    .expect_f32()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_mma_launch_with<R: Runtime>(
    client: &ComputeClient<R>,
    q: &Handle,
    runs: &[KeyRun<'_>],
    rel_state: &Handle,
    rel_w: &Handle,
    rel_w_rows: usize,
    d_rel_pad: usize,
    sinks: &Handle,
    nq: usize,
    q0: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eff: usize,
    window: Option<usize>,
    scaling: f32,
    target_cubes: usize,
    min_keys_per_split: usize,
    max_scratch_bytes: usize,
) -> Handle {
    let dummy_gate = client.empty(8);
    attend_mma_launch_inner::<R, f32>(
        client,
        q,
        runs,
        KvElem::Bf16,
        rel_state,
        rel_w,
        rel_w_rows,
        d_rel_pad,
        sinks,
        None,
        &dummy_gate,
        0,
        0,
        nq,
        q0,
        heads,
        kv_heads,
        head_dim,
        eff,
        window,
        scaling,
        target_cubes,
        min_keys_per_split,
        max_scratch_bytes,
    )
    .expect_f32()
}

/// Output of [`attend_mma_launch_gated_bf16`]: either already gated and cast
/// to BF16 in the attention epilogue (`slots == 1`), or raw F32 (`slots > 1`)
/// for the caller to apply [`super::rows::gated_sigmoid_to_bf16`].
pub(crate) enum GatedMmaOut {
    Bf16(Handle),
    F32(Handle),
}

impl GatedMmaOut {
    fn expect_f32(self) -> Handle {
        match self {
            GatedMmaOut::F32(h) => h,
            GatedMmaOut::Bf16(_) => unreachable!("unfused launch returns F32"),
        }
    }
}

/// Like [`attend_mma_launch_kv`], but when `slots == 1` fuses
/// `bf16(o * sigmoid(gate))` directly into the finalizing attention epilogue,
/// skipping both the F32 `o` output buffer and `gated_sigmoid_to_bf16`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_mma_launch_gated_bf16<R: Runtime, G: Float + CubeElement>(
    client: &ComputeClient<R>,
    q: &Handle,
    runs: &[KeyRun<'_>],
    kv: KvElem,
    rel_state: &Handle,
    rel_w: &Handle,
    rel_w_rows: usize,
    d_rel_pad: usize,
    sinks: &Handle,
    gate: &Handle,
    gate_stride: usize,
    gate_off: usize,
    nq: usize,
    q0: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eff: usize,
    window: Option<usize>,
    scaling: f32,
) -> GatedMmaOut {
    assert!(
        gate_stride.is_multiple_of(2) && gate_off.is_multiple_of(2),
        "fused gate requires even stride ({gate_stride}) and offset ({gate_off})"
    );
    assert!(gate_off + heads * head_dim <= gate_stride);
    attend_mma_launch_inner::<R, G>(
        client,
        q,
        runs,
        kv,
        rel_state,
        rel_w,
        rel_w_rows,
        d_rel_pad,
        sinks,
        Some(gate),
        gate,
        gate_stride,
        gate_off,
        nq,
        q0,
        heads,
        kv_heads,
        head_dim,
        eff,
        window,
        scaling,
        TARGET_MMA_CUBES,
        MIN_MMA_KEYS_PER_SPLIT,
        MAX_SPLIT_SCRATCH_BYTES,
    )
}

#[allow(clippy::too_many_arguments)]
fn attend_mma_launch_inner<R: Runtime, G: Float + CubeElement>(
    client: &ComputeClient<R>,
    q: &Handle,
    runs: &[KeyRun<'_>],
    kv: KvElem,
    rel_state: &Handle,
    rel_w: &Handle,
    rel_w_rows: usize,
    d_rel_pad: usize,
    sinks: &Handle,
    gate_opt: Option<&Handle>,
    gate_bind: &Handle,
    gate_stride: usize,
    gate_off: usize,
    nq: usize,
    q0: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eff: usize,
    window: Option<usize>,
    scaling: f32,
    target_cubes: usize,
    min_keys_per_split: usize,
    max_scratch_bytes: usize,
) -> GatedMmaOut {
    assert!(
        nq > 0 && !runs.is_empty(),
        "attention of no queries or over no keys"
    );
    assert!(
        applies(heads, kv_heads, head_dim) && applies_rel(d_rel_pad),
        "no tensor-core attention at {heads}/{kv_heads} heads of {head_dim} (d_rel_pad={d_rel_pad})"
    );
    assert!(
        rel_w_rows >= eff,
        "relative projection rows {rel_w_rows} < eff {eff}"
    );
    let vs = 32 / bf16::cube_type().size_bits();
    let q_elems = nq * heads * head_dim;
    let rel_state_elems = nq * heads * d_rel_pad;
    let rel_w_elems = rel_w_rows * d_rel_pad;
    assert!(
        q_elems <= u32::MAX as usize
            && rel_state_elems <= u32::MAX as usize
            && rel_w_elems <= u32::MAX as usize,
        "{nq} queries are past the 32-bit index"
    );

    let mut vis_runs: Vec<&KeyRun<'_>> = Vec::with_capacity(runs.len());
    for (i, run) in runs.iter().enumerate() {
        let kv_elems = run.rows * kv_heads * head_dim;
        assert!(
            run.lo == 0 && run.hi <= run.rows,
            "key run {i}: rows {}..{} of {}",
            run.lo,
            run.hi,
            run.rows
        );
        assert!(
            kv_elems <= u32::MAX as usize && run.base + run.rows <= u32::MAX as usize,
            "key run {i} is past the 32-bit index"
        );
        if visible_span(run, q0, nq, window) > 0 {
            vis_runs.push(run);
        }
    }
    if vis_runs.is_empty() {
        vis_runs.push(&runs[0]);
    }

    let q_tiles = nq.div_ceil(QB * 16);
    let max_span = vis_runs
        .iter()
        .map(|run| visible_span(run, q0, nq, window))
        .max()
        .unwrap_or(0);
    let slots = plan_slots_with(
        max_span,
        q_tiles,
        kv_heads,
        q_elems,
        target_cubes,
        min_keys_per_split,
        max_scratch_bytes,
    );

    let batches: Vec<&[&KeyRun<'_>]> = vis_runs.chunks(MAX_RUNS_PER_LAUNCH).collect();
    let single_direct = slots == 1 && batches.len() == 1;
    let fuse_final = gate_opt.is_some() && slots == 1;
    let po_elems = if fuse_final && single_direct {
        2
    } else {
        slots * q_elems
    };
    let po_bf16_elems = if fuse_final { q_elems } else { 2 };
    let pml_elems = if single_direct {
        2
    } else {
        slots * nq * heads * 2
    };
    let gate_elems = if fuse_final { nq * gate_stride } else { 2 };
    let po = client.empty(po_elems * core::mem::size_of::<f32>());
    let po_bf16 = client.empty(po_bf16_elems * core::mem::size_of::<bf16>());
    let pml = client.empty(pml_elems * core::mem::size_of::<f32>());
    let dim = CubeDim::new_1d((heads / kv_heads * QB) as u32 * PLANE);
    let count = CubeCount::Static(q_tiles as u32, kv_heads as u32, slots as u32);

    let kv_mode = match kv {
        KvElem::Bf16 => KV_BF16,
        KvElem::Fp8E4m3 => KV_FP8,
        KvElem::Nvfp4 => KV_NVFP4,
        KvElem::F32 => panic!("attend_mma does not accept F32 KV"),
    };
    let packed = kv == KvElem::Nvfp4;
    for (b, batch) in batches.iter().enumerate() {
        let n_runs = batch.len();
        let cap = batch_cap(n_runs);
        let mut ks = SequenceArg::new();
        let mut vs_arg = SequenceArg::new();
        let mut ks_fp8 = SequenceArg::new();
        let mut vs_fp8 = SequenceArg::new();
        let mut ks_fp4 = SequenceArg::new();
        let mut vs_fp4 = SequenceArg::new();
        let mut ks_sc = SequenceArg::new();
        let mut vs_sc = SequenceArg::new();
        let mut k0s = SequenceArg::new();
        let mut khis = SequenceArg::new();
        for idx in 0..cap {
            let run = if idx < n_runs { batch[idx] } else { batch[0] };
            let kv_elems = run.rows * kv_heads * head_dim;
            assert!(
                run.k_scales.is_some() == packed && run.v_scales.is_some() == packed,
                "attend_mma scale-handle presence must match KvElem::{kv:?}"
            );
            unsafe {
                match kv_mode {
                    KV_BF16 => {
                        ks.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 8));
                        vs_arg.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 8));
                    }
                    KV_FP8 => {
                        ks_fp8.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 8));
                        vs_fp8.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 8));
                    }
                    KV_NVFP4 => {
                        ks_fp4.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 8));
                        vs_fp4.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 8));
                        ks_sc.push(ArrayArg::from_raw_parts(
                            run.k_scales.unwrap().clone(),
                            kv_elems / 16,
                        ));
                        vs_sc.push(ArrayArg::from_raw_parts(
                            run.v_scales.unwrap().clone(),
                            kv_elems / 16,
                        ));
                    }
                    _ => unreachable!(),
                }
            }
            if idx < n_runs {
                k0s.push(run.base as u32);
                khis.push(run.hi as u32);
            } else {
                k0s.push(0u32);
                khis.push(0u32);
            }
        }
        let carry = (b > 0) as u32;
        let finalize = (slots == 1 && b + 1 == batches.len()) as u32;
        let fuse_gate = (fuse_final && finalize != 0) as u32;
        unsafe {
            attend_mma_kernel::launch_unchecked::<G, R>(
                client,
                count.clone(),
                dim,
                vs,
                ArrayArg::from_raw_parts(q.clone(), q_elems),
                ks,
                vs_arg,
                ks_fp8,
                vs_fp8,
                ks_fp4,
                vs_fp4,
                ks_sc,
                vs_sc,
                k0s,
                khis,
                ArrayArg::from_raw_parts(rel_state.clone(), rel_state_elems),
                ArrayArg::from_raw_parts(rel_w.clone(), rel_w_elems),
                ArrayArg::from_raw_parts(sinks.clone(), nq * heads),
                ArrayArg::from_raw_parts(gate_bind.clone(), gate_elems),
                ArrayArg::from_raw_parts(po.clone(), po_elems),
                ArrayArg::from_raw_parts(po_bf16.clone(), po_bf16_elems),
                ArrayArg::from_raw_parts(pml.clone(), pml_elems),
                scaling,
                nq as u32,
                q0 as u32,
                n_runs as u32,
                eff as u32,
                window.unwrap_or(0) as u32,
                carry,
                finalize,
                fuse_gate,
                slots as u32,
                gate_stride / 2,
                gate_off / 2,
                heads,
                kv_heads,
                head_dim,
                d_rel_pad,
                kv_mode,
            )
        };
    }

    if fuse_final {
        return GatedMmaOut::Bf16(po_bf16);
    }
    if slots == 1 {
        return GatedMmaOut::F32(po);
    }

    let out = client.empty(q_elems * core::mem::size_of::<f32>());
    unsafe {
        flash::flash_combine_sinks_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static(nq as u32, heads as u32, 1),
            CubeDim::new_1d(head_dim as u32),
            ArrayArg::from_raw_parts(po, po_elems),
            ArrayArg::from_raw_parts(pml, pml_elems),
            ArrayArg::from_raw_parts(sinks.clone(), nq * heads),
            ArrayArg::from_raw_parts(out.clone(), q_elems),
            slots as u32,
            nq as u32,
            0u32,
            0u32,
            heads as u32,
            head_dim as u32,
        )
    };
    GatedMmaOut::F32(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_slots_bounds_and_fallbacks() {
        let q_elems_40 = 40 * 24 * 128;
        let q_elems_4096 = 4096 * 24 * 128;
        let cap = 64 * 1024 * 1024;

        // Long prefill already fills the GPU -> 1 slot, zero extra scratch.
        assert_eq!(plan_slots_with(1024, 64, 8, q_elems_4096, 48, 64, cap), 1);
        assert_eq!(
            plan_slots_with(1024, 16, 8, 1024 * 24 * 128, 48, 64, cap),
            1
        );
        assert_eq!(plan_slots_with(1024, 6, 8, 384 * 24 * 128, 48, 64, cap), 1);

        // Short sequence (nq=40, prior=0) has only 1 key tile -> 1 slot.
        assert_eq!(plan_slots_with(40, 1, 8, q_elems_40, 48, 64, cap), 1);
        assert_eq!(plan_slots_with(0, 1, 8, q_elems_40, 48, 64, cap), 1);

        // Underfilled grid with 1024-key segment -> fills target_cubes = 48.
        assert_eq!(plan_slots_with(1024, 1, 8, q_elems_40, 48, 64, cap), 6);
        assert_eq!(plan_slots_with(1024, 2, 8, 128 * 24 * 128, 48, 64, cap), 3);

        // Scratch cap clamps slots cleanly instead of dropping all the way to 1.
        let small_cap = 3 * q_elems_40 * 4;
        assert_eq!(
            plan_slots_with(1024, 1, 8, q_elems_40, 48, 64, small_cap),
            3
        );

        // Disabled split or zero min_keys -> 1 slot, no div-by-zero.
        assert_eq!(plan_slots_with(1024, 1, 8, q_elems_40, 1, 64, cap), 1);
        assert_eq!(plan_slots_with(1024, 1, 8, q_elems_40, 48, 0, cap), 1);

        // u32::MAX index cap prevents overflow.
        assert_eq!(
            plan_slots_with(1024, 1, 8, (u32::MAX as usize / 2) + 1, 48, 64, usize::MAX),
            1
        );
    }

    #[test]
    fn visible_span_matches_kernel_window_and_causal_bounds() {
        // Full attention clipped causally at q_hi.
        assert_eq!(visible_span_bounds(0, 1024, 0, 1000, 40, None), 1024);
        assert_eq!(visible_span_bounds(0, 16, 1024, 1000, 40, None), 16);
        // Past the last query -> 0.
        assert_eq!(visible_span_bounds(0, 16, 1040, 1000, 40, None), 0);
        // Sliding window clips old keys; Some(0) matches kernel's window > 0 (unbounded).
        assert_eq!(visible_span_bounds(0, 1024, 0, 2040, 40, Some(1024)), 7);
        assert_eq!(visible_span_bounds(0, 1024, 0, 2040, 40, Some(0)), 1024);
        assert_eq!(visible_span_bounds(0, 1024, 0, 3000, 40, Some(1024)), 0);
    }
}
