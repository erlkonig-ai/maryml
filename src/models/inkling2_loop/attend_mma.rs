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
    e2m1x2, e4m3,
    ir::{FastMath, MatrixIdent},
    prelude::barrier::{Barrier, copy_async_checked},
    prelude::*,
    server::Handle,
};
use half::bf16;

use crate::models::inkling::flash::{self, KeyRun, KvElem, NEG_INF, PLANE};

/// Keys per staged tile (BF16).
const NK: usize = 32;
/// Keys per staged tile (FP8 and NVFP4).
const NK_QUANT: usize = 64;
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
#[allow(clippy::too_many_arguments)]
fn run_split_bounds(
    q_lo: u32,
    q_hi: u32,
    k0: u32,
    khi: u32,
    window: u32,
    splits: u32,
    sp: u32,
    #[comptime] nk_tile: usize,
    #[comptime] align_lo: bool,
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
    if hi <= lo {
        lo = 0u32;
        hi = 0u32;
    } else if comptime!(align_lo) {
        let nk = comptime!(nk_tile as u32);
        lo = (lo / nk) * nk;
    }
    let mut s_lo = lo;
    let mut s_hi = hi;
    if splits > 1u32 {
        let nk = comptime!(nk_tile as u32);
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

/// Power-of-two multiplier applied to softmax weights `P = exp(s - m) in [0, 1]`
/// before casting to `e4m3` for FP8 `P V` tensor-core MMA, keeping weights down
/// to `2^-17` representable in `e4m3` without overflowing `448.0`. Undone once
/// when writing unscaled `po` or finalizing outputs.
const P_FP8_SCALE: f32 = 256.0;
const P_FP8_INV_SCALE: f32 = 1.0 / 256.0;
/// `ln(256.0)` subtracted from `m_new` when computing `exp(s - m_new) * 256`
/// directly in `attend_mma_fp8_kernel`.
const LN_256: f32 = 5.545_177_5;
/// SageAttention3 2-level NVFP4 softmax scale: per-tile `exp(s - tile_max) * 2048`
/// places every tile's peak at `2048.0` (`2048 / 6 = 341.33 <= 448.0` in `e4m3`),
/// preserving 16-key sub-blocks down to `~1e-5` of the tile max, while `beta =
/// exp(tile_max - m_new) / 2048` rescales each tile's FP32 MMA output cleanly
/// into unscaled `of` with zero underflow even at 1M context.
const P_NVFP4_INV_SCALE: f32 = 1.0 / 2048.0;
const LN_2048: f32 = 7.624_619;

/// Copy one `NK_QUANT`-key tile of FP8 `K` and `V` asynchronously (`LDGSTS.128`)
/// into XOR-swizzled row-major shared memory (`sk`, `sv`).
///
/// When `head_k16` is a multiple of 8 (e.g. `head_dim = 128` -> `head_k16 = 8`):
/// - `sk` swizzles 16B column `d16` by `j & 7`, giving zero bank conflicts for
///   `ldmatrix.m8n8.x4.b16` across consecutive rows `0..7`.
/// - `sv` swizzles 16B column `d16` by `((j >> 1) & 4) | (j & 3)`, giving zero
///   bank conflicts for Blackwell `ldmatrix.m16n16.x2.trans.b8` under the
///   key-slot permutation `{0,1,8,9,2,3,10,11}` / `{4,5,12,13,6,7,14,15}`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn copy_tile_kv_fp8_async(
    ks: &Sequence<Array<Vector<e4m3, Const<16>>>>,
    vs: &Sequence<Array<Vector<e4m3, Const<16>>>>,
    sk: &mut SharedMemory<Vector<e4m3, Const<16>>>,
    sv: &mut SharedMemory<Vector<e4m3, Const<16>>>,
    r: u32,
    tile_t: u32,
    s_hi: u32,
    kvh: usize,
    u: usize,
    stage_base: usize,
    #[comptime] units: usize,
    #[comptime] kv_row_k16: usize,
    #[comptime] head_k16: usize,
) {
    let tile_active = comptime!(NK_QUANT * head_k16);
    let rounds = comptime!(tile_active.div_ceil(units));
    let use_swz = comptime!(head_k16 >= 8usize && (head_k16 & 7usize) == 0usize);
    #[unroll]
    for rr in 0..ks.len() {
        if r == rr as u32 {
            let k = ks.index(rr);
            let v = vs.index(rr);
            #[unroll]
            for rd in 0..rounds {
                let i = rd * units + u;
                if i < tile_active {
                    let j = i / head_k16;
                    let d16 = i % head_k16;
                    let key = tile_t + j as u32;
                    let live = key < s_hi;
                    let row = select(live, key, tile_t) as usize;
                    let len = u32::cast_from(live) as usize;
                    let src = row * kv_row_k16 + kvh * head_k16 + d16;
                    let col_k = if comptime!(use_swz) {
                        d16 ^ (j & 7usize)
                    } else {
                        d16
                    };
                    let col_v = if comptime!(use_swz) {
                        d16 ^ (((j >> 1usize) & 4usize) | (j & 3usize))
                    } else {
                        d16
                    };
                    let dst_k = stage_base + j * head_k16 + col_k;
                    let dst_v = stage_base + j * head_k16 + col_v;
                    copy_async_checked(
                        &k.slice(src, src + len),
                        &mut sk.slice_mut(dst_k, dst_k + 1usize),
                        16u32,
                    );
                    copy_async_checked(
                        &v.slice(src, src + len),
                        &mut sv.slice_mut(dst_v, dst_v + 1usize),
                        16u32,
                    );
                }
            }
        }
    }
}

/// Copy one `NK_QUANT`-key tile of NVFP4 `K` codes (`LDGSTS.128`) and `K`
/// scales (`LDGSTS.32`) asynchronously into shared memory.
#[cube]
#[allow(clippy::too_many_arguments)]
fn copy_tile_k_nvfp4_async(
    ks: &Sequence<Array<Vector<e2m1x2, Const<16>>>>,
    ks_sc: &Sequence<Array<Vector<e4m3, Const<4>>>>,
    sk: &mut SharedMemory<Vector<e2m1x2, Const<16>>>,
    sk_sc: &mut SharedMemory<Vector<e4m3, Const<4>>>,
    r: u32,
    tile_t: u32,
    s_hi: u32,
    kvh: usize,
    u: usize,
    stage_k: usize,
    stage_ksc: usize,
    #[comptime] units: usize,
    #[comptime] kv_row_k16: usize,
    #[comptime] head_k16: usize,
    #[comptime] stride_k16: usize,
    #[comptime] kv_row_sc4: usize,
    #[comptime] head_sc4: usize,
) {
    let k_active = comptime!(NK_QUANT * head_k16);
    let k_rounds = comptime!(k_active.div_ceil(units));
    let sc_active = comptime!(NK_QUANT * head_sc4);
    let sc_rounds = comptime!(sc_active.div_ceil(units));
    #[unroll]
    for rr in 0..ks.len() {
        if r == rr as u32 {
            let k = ks.index(rr);
            let ksc = ks_sc.index(rr);
            #[unroll]
            for rd in 0..k_rounds {
                let i = rd * units + u;
                if i < k_active {
                    let j = i / head_k16;
                    let d16 = i % head_k16;
                    let key = tile_t + j as u32;
                    let live = key < s_hi;
                    let row = select(live, key, tile_t) as usize;
                    let len = u32::cast_from(live) as usize;
                    let src = row * kv_row_k16 + kvh * head_k16 + d16;
                    let dst = stage_k + j * stride_k16 + d16;
                    copy_async_checked(
                        &k.slice(src, src + len),
                        &mut sk.slice_mut(dst, dst + 1usize),
                        16u32,
                    );
                }
            }
            #[unroll]
            for rd in 0..sc_rounds {
                let i = rd * units + u;
                if i < sc_active {
                    let j = i / head_sc4;
                    let s4 = i % head_sc4;
                    let key = tile_t + j as u32;
                    let live = key < s_hi;
                    let row = select(live, key, tile_t) as usize;
                    let len = u32::cast_from(live) as usize;
                    let src = row * kv_row_sc4 + kvh * head_sc4 + s4;
                    let dst = stage_ksc + i;
                    copy_async_checked(
                        &ksc.slice(src, src + len),
                        &mut sk_sc.slice_mut(dst, dst + 1usize),
                        4u32,
                    );
                }
            }
        }
    }
}

/// Copy one 64-key tile of token-block-16 pre-transposed NVFP4 `V^T` codes
/// (`LDGSTS.128`) and packed 4-block `e4m3` scales (`LDGSTS.32`) asynchronously
/// into padded row-major shared memory (`sv`, `sv_sc`).
///
/// `vs` has layout `[tiles_64, kv_heads, head_dim, 2]` of `Vector<e2m1x2, Const<16>>`
/// (32 bytes = 64 packed E2M1 nibbles per `d` coordinate) and `vs_sc` has layout
/// `[tiles_64, kv_heads, head_dim]` of `Vector<e4m3, Const<4>>`. Padding `sv` to
/// `stride_v16 = 3` (48 bytes = 12 banks per `d`-row) gives zero bank conflicts
/// across all 8 rows of `ldmatrix.m8n8.x4` (`MatrixIdent::B`, non-transposed).
#[cube]
#[allow(clippy::too_many_arguments)]
fn copy_tile_vt_nvfp4_async(
    vs: &Sequence<Array<Vector<e2m1x2, Const<16>>>>,
    vs_sc: &Sequence<Array<Vector<e4m3, Const<4>>>>,
    sv: &mut SharedMemory<Vector<e2m1x2, Const<16>>>,
    sv_sc: &mut SharedMemory<Vector<e4m3, Const<4>>>,
    r: u32,
    tile_t: u32,
    kvh: usize,
    u: usize,
    stage_v: usize,
    stage_vsc: usize,
    #[comptime] units: usize,
    #[comptime] kv_heads: usize,
    #[comptime] head_dim: usize,
    #[comptime] stride_v16: usize,
) {
    let t64 = (tile_t >> 6u32) as usize;
    let vt_head_base = (t64 * kv_heads + kvh) * head_dim;
    let vc_active = comptime!(head_dim * 2usize);
    let vc_rounds = comptime!(vc_active.div_ceil(units));
    let sc_active = comptime!(head_dim);
    let sc_rounds = comptime!(sc_active.div_ceil(units));
    #[unroll]
    for rr in 0..vs.len() {
        if r == rr as u32 {
            let v = vs.index(rr);
            let vsc = vs_sc.index(rr);
            #[unroll]
            for rd in 0..vc_rounds {
                let i = rd * units + u;
                if i < vc_active {
                    let d = i / 2usize;
                    let half = i % 2usize;
                    let src = (vt_head_base + d) * 2usize + half;
                    let dst = stage_v + d * stride_v16 + half;
                    copy_async_checked(
                        &v.slice(src, src + 1usize),
                        &mut sv.slice_mut(dst, dst + 1usize),
                        16u32,
                    );
                }
            }
            #[unroll]
            for rd in 0..sc_rounds {
                let i = rd * units + u;
                if i < sc_active {
                    let src = vt_head_base + i;
                    let dst = stage_vsc + i;
                    copy_async_checked(
                        &vsc.slice(src, src + 1usize),
                        &mut sv_sc.slice_mut(dst, dst + 1usize),
                        4u32,
                    );
                }
            }
        }
    }
}

/// Fast-path SageAttention3 2-level online softmax for far unmasked interior
/// 64-key tiles in `attend_mma_nvfp4_kernel`. Writes `P_scaled = exp(s - m_new + LN_2048)`
/// into `sacc` so `OMMA.SF.16864` accumulates directly into `2048x`-scaled `of`,
/// unscaled once in `write_epilogue`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn softmax_nvfp4_far<N: Size>(
    sacc: &mut Array<Vector<f32, N>>,
    m: &mut Array<f32>,
    l: &mut Array<f32>,
    of: &mut Array<Vector<f32, N>>,
    scaling0: f32,
    scaling1: f32,
    #[comptime] key_tiles: usize,
    #[comptime] dim_tiles: usize,
) {
    let vc_c = 2usize;
    let vs_c = 2usize;
    #[unroll]
    for i in 0..vc_c {
        let scale_i = if comptime!(i == 0usize) {
            scaling0
        } else {
            scaling1
        };
        let mut raw_max = f32::new(NEG_INF);
        #[unroll]
        for nt in 0..key_tiles {
            let sv = sacc[nt * vc_c + i];
            #[unroll]
            for e in 0..vs_c {
                if sv[e] > raw_max {
                    raw_max = sv[e];
                }
            }
        }
        let mut tile_max = raw_max * scale_i;
        let x1 = plane_shuffle_xor(tile_max, 1u32);
        if x1 > tile_max {
            tile_max = x1;
        }
        let x2 = plane_shuffle_xor(tile_max, 2u32);
        if x2 > tile_max {
            tile_max = x2;
        }
        let grew = tile_max > m[i];
        let m_new = select(grew, tile_max, m[i]);
        let neg_m_shift = f32::new(LN_2048) - m_new;
        let mut row_sum_scaled = f32::new(0.0f32);
        #[unroll]
        for nt in 0..key_tiles {
            let mut sv = sacc[nt * vc_c + i];
            #[unroll]
            for e in 0..vs_c {
                let pe = Exp::exp(sv[e] * scale_i + neg_m_shift);
                sv[e] = pe;
                row_sum_scaled += pe;
            }
            sacc[nt * vc_c + i] = sv;
        }
        row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
        row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
        let row_sum = row_sum_scaled * f32::new(P_NVFP4_INV_SCALE);
        if grew {
            let alpha = Exp::exp(m[i] - tile_max);
            l[i] = l[i] * alpha + row_sum;
            m[i] = tile_max;
            let alpha_v = Vector::<f32, N>::cast_from(alpha);
            #[unroll]
            for dt in 0..dim_tiles {
                of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
            }
        } else {
            l[i] += row_sum;
        }
    }
}

/// Near / causal / boundary SageAttention3 2-level online softmax for
/// `attend_mma_nvfp4_kernel`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn softmax_nvfp4_tile<N: Size>(
    sacc: &mut Array<Vector<f32, N>>,
    m: &mut Array<f32>,
    l: &mut Array<f32>,
    of: &mut Array<Vector<f32, N>>,
    rel_state: &Array<Vector<bf16, N>>,
    rel_w: &Array<Vector<bf16, N>>,
    scaling0: f32,
    scaling1: f32,
    q0: u32,
    qp: u32,
    nq: u32,
    q_first: u32,
    bq: u32,
    q_lo: u32,
    q_hi: u32,
    k0: u32,
    t: u32,
    s_hi: u32,
    eff: u32,
    window: u32,
    head: usize,
    lane: u32,
    #[comptime] heads: usize,
    #[comptime] rel_k_steps: usize,
    #[comptime] rel_v2: usize,
    #[comptime] key_tiles: usize,
    #[comptime] dim_tiles: usize,
    #[comptime] has_rel: bool,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let vc_c = 2usize;
    let vs_c = 2usize;

    let nk_tile = comptime!((key_tiles * 8usize) as u32);
    let near = if comptime!(has_rel) {
        eff > 0u32 && q_lo < k0 + t + nk_tile + eff
    } else {
        bool::new(false)
    };
    let interior = t + nk_tile <= s_hi
        && q_first + bq <= nq
        && k0 + t + nk_tile <= q_lo + 1u32
        && (window == 0u32 || q_hi < k0 + t + window);
    let unmasked_fast = if comptime!(has_rel) {
        interior && (!near || q_hi < k0 + t + eff)
    } else {
        interior
    };

    if unmasked_fast {
        if comptime!(has_rel) {
            if near {
                stream_toeplitz_rel_bias(
                    sacc,
                    rel_state,
                    rel_w,
                    scaling0,
                    scaling1,
                    qp,
                    nq,
                    q0 + qp,
                    k0 + t + comptime!((key_tiles * 8usize - 1usize) as u32),
                    eff,
                    head,
                    lane,
                    heads,
                    rel_k_steps,
                    rel_v2,
                    key_tiles,
                    false,
                );
            } else {
                let s0_v = Vector::<f32, N>::cast_from(scaling0);
                let s1_v = Vector::<f32, N>::cast_from(scaling1);
                #[unroll]
                for nt in 0..key_tiles {
                    sacc[nt * vc_c] = sacc[nt * vc_c] * s0_v;
                    sacc[nt * vc_c + 1usize] = sacc[nt * vc_c + 1usize] * s1_v;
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
                let grew = tile_max > m[i];
                let m_new = select(grew, tile_max, m[i]);
                let m_shift = m_new - f32::new(LN_2048);
                let mut row_sum_scaled = f32::new(0.0f32);
                #[unroll]
                for nt in 0..key_tiles {
                    let mut sv = sacc[nt * vc_c + i];
                    #[unroll]
                    for e in 0..vs_c {
                        let pe = Exp::exp(sv[e] - m_shift);
                        sv[e] = pe;
                        row_sum_scaled += pe;
                    }
                    sacc[nt * vc_c + i] = sv;
                }
                row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
                row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
                let row_sum = row_sum_scaled * f32::new(P_NVFP4_INV_SCALE);
                if grew {
                    let alpha = Exp::exp(m[i] - tile_max);
                    l[i] = l[i] * alpha + row_sum;
                    m[i] = tile_max;
                    let alpha_v = Vector::<f32, N>::cast_from(alpha);
                    #[unroll]
                    for dt in 0..dim_tiles {
                        of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                    }
                } else {
                    l[i] += row_sum;
                }
            }
        } else {
            softmax_nvfp4_far(sacc, m, l, of, scaling0, scaling1, key_tiles, dim_tiles);
        }
    } else {
        if comptime!(has_rel) {
            let q_base = q0 + qp;
            let k_base = k0 + t;
            let k_end = k_base + comptime!((key_tiles * 8usize - 1usize) as u32);
            let warp_near = near && q_base + 15u32 >= k_base && q_base < k_end + eff;
            if warp_near {
                stream_toeplitz_rel_bias(
                    sacc,
                    rel_state,
                    rel_w,
                    scaling0,
                    scaling1,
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
                    key_tiles,
                    true,
                );
            } else {
                let s0_v = Vector::<f32, N>::cast_from(scaling0);
                let s1_v = Vector::<f32, N>::cast_from(scaling1);
                #[unroll]
                for nt in 0..key_tiles {
                    sacc[nt * vc_c] = sacc[nt * vc_c] * s0_v;
                    sacc[nt * vc_c + 1usize] = sacc[nt * vc_c + 1usize] * s1_v;
                }
            }
        }
        #[unroll]
        for i in 0..vc_c {
            let scale_i = if comptime!(i == 0usize) {
                scaling0
            } else {
                scaling1
            };
            let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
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
                    let mut s = if comptime!(has_rel) {
                        sv[e]
                    } else {
                        sv[e] * scale_i
                    };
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
            let has_valid = tile_max > f32::new(NEG_INF);
            let grew = tile_max > m[i];
            let m_new = select(grew, tile_max, m[i]);
            let m_shift = m_new - f32::new(LN_2048);
            let mut row_sum_scaled = f32::new(0.0f32);
            #[unroll]
            for nt in 0..key_tiles {
                let mut sv = sacc[nt * vc_c + i];
                #[unroll]
                for e in 0..vs_c {
                    let mut pe = f32::new(0.0f32);
                    if sv[e] > f32::new(NEG_INF) {
                        pe = Exp::exp(sv[e] - m_shift);
                    }
                    sv[e] = pe;
                    row_sum_scaled += pe;
                }
                sacc[nt * vc_c + i] = sv;
            }
            row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
            row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
            let row_sum = row_sum_scaled * f32::new(P_NVFP4_INV_SCALE);
            if grew {
                let alpha = Exp::exp(m[i] - tile_max);
                l[i] = l[i] * alpha + row_sum;
                m[i] = tile_max;
                let alpha_v = Vector::<f32, N>::cast_from(alpha);
                #[unroll]
                for dt in 0..dim_tiles {
                    of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                }
            } else if has_valid {
                l[i] += row_sum;
            }
        }
    }
}

/// Native Blackwell NVFP4 `O += P_scaled @ V` over 64 keys using
/// `OMMA.SF.16864` directly on pre-transposed `V^T` in SMEM (`sv`, `sv_sc`).
///
/// Quantizes `sacc` (`P_scaled` in `[0, 2048]`) per 16-key sub-block into
/// `e2m1x2` + `e4m3` in registers, reorders the 4 bytes per lane into linear
/// `m16n8k64` `A`-fragment order via a 2-step warp-XOR 4x4 byte transpose
/// (zero SMEM), loads `V^T` via non-transposed `ldmatrix.m8n8.x4`, and
/// accumulates 16 `OMMA.SF.16864` instructions (`head_dim = 128`) directly
/// into `2048x`-scaled `of`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn pv_nvfp4_mma<N: Size>(
    sacc: &Array<Vector<f32, N>>,
    sv: &SharedMemory<Vector<e2m1x2, Const<16>>>,
    sv_sc: &SharedMemory<Vector<e4m3, Const<4>>>,
    of: &mut Array<Vector<f32, N>>,
    stage_v: usize,
    stage_vsc: usize,
    v_lane: usize,
    sib: usize,
    lane: u32,
    #[comptime] stride_v16: usize,
    #[comptime] dim_tile_pairs: usize,
) {
    let def_fp4 = cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(
        16usize, 8usize, 64usize, 4usize,
    );
    let size!(NS) = def_fp4.scales_vector_size();
    let vc_c = 2usize;

    let mut p_a = Array::<Vector<e2m1x2, Const<4>>>::new(4usize);
    let mut pa_sc = Vector::<e4m3, NS>::empty();
    let odd_lane = (lane & 1u32) != 0u32;
    let hi_half = (lane & 2u32) != 0u32;
    let inv6 = f32::new(1.0f32 / 6.0f32);

    #[unroll]
    for i in 0..2usize {
        #[unroll]
        for half in 0..2usize {
            let nt0 = half * 4usize;
            let v0 = sacc[nt0 * vc_c + i];
            let v1 = sacc[(nt0 + 1usize) * vc_c + i];
            let m4_0 = max(max(v0[0usize], v0[1usize]), max(v1[0usize], v1[1usize]));
            let mut m16_0 = max(m4_0, plane_shuffle_xor(m4_0, 1u32));
            m16_0 = max(m16_0, plane_shuffle_xor(m16_0, 2u32));
            let se0 = e4m3::cast_from(m16_0 * inv6);
            let sf0 = f32::cast_from(se0);
            let inv0 = select(sf0 > 0.0f32, f32::new(1.0f32) / sf0, f32::new(0.0f32));

            let v2 = sacc[(nt0 + 2usize) * vc_c + i];
            let v3 = sacc[(nt0 + 3usize) * vc_c + i];
            let m4_1 = max(max(v2[0usize], v2[1usize]), max(v3[0usize], v3[1usize]));
            let mut m16_1 = max(m4_1, plane_shuffle_xor(m4_1, 1u32));
            m16_1 = max(m16_1, plane_shuffle_xor(m16_1, 2u32));
            let se1 = e4m3::cast_from(m16_1 * inv6);
            let sf1 = f32::cast_from(se1);
            let inv1 = select(sf1 > 0.0f32, f32::new(1.0f32) / sf1, f32::new(0.0f32));

            let mut v8 = Vector::<f32, Const<8>>::empty();
            v8[0usize] = v0[0usize] * inv0;
            v8[1usize] = v0[1usize] * inv0;
            v8[2usize] = v1[0usize] * inv0;
            v8[3usize] = v1[1usize] * inv0;
            v8[4usize] = v2[0usize] * inv1;
            v8[5usize] = v2[1usize] * inv1;
            v8[6usize] = v3[0usize] * inv1;
            v8[7usize] = v3[1usize] * inv1;

            let q8 = Vector::<e2m1x2, Const<4>>::cast_from(v8);
            let w = u32::reinterpret(q8);
            let p1 = plane_shuffle_xor(w, 1u32);
            let t = select(
                odd_lane,
                ((p1 >> 8u32) & 0x00FF_00FFu32) | (w & 0xFF00_FF00u32),
                (w & 0x00FF_00FFu32) | ((p1 & 0x00FF_00FFu32) << 8u32),
            );
            let p2 = plane_shuffle_xor(t, 2u32);
            let out = select(
                hi_half,
                (p2 >> 16u32) | (t & 0xFFFF_0000u32),
                (t & 0x0000_FFFFu32) | ((p2 & 0x0000_FFFFu32) << 16u32),
            );
            p_a[half * 2usize + i] = Vector::<e2m1x2, Const<4>>::reinterpret(out);

            if (lane & 1u32) == comptime!(i as u32) {
                pa_sc[half * 2usize] = se0;
                pa_sc[half * 2usize + 1usize] = se1;
            }
        }
    }

    #[unroll]
    for dt2 in 0..dim_tile_pairs {
        let at = stage_v + dt2 * comptime!(16 * stride_v16) + v_lane;
        let quad = def_fp4.load_matrix::<_, Const<4>>(
            &sv.slice(at, at + 1usize),
            MatrixIdent::B,
            4usize,
            false,
        );
        #[unroll]
        for h in 0..2usize {
            let dt = dt2 * 2usize + h;
            let mut b = Array::<Vector<e2m1x2, Const<4>>>::new(2usize);
            b[0usize] = quad[h * 2usize];
            b[1usize] = quad[h * 2usize + 1usize];
            let sb_raw = sv_sc[stage_vsc + dt * 8usize + sib];
            let mut sb = Vector::<e4m3, NS>::empty();
            #[unroll]
            for s_i in 0..4usize {
                sb[s_i] = sb_raw[s_i];
            }
            let mut c = Array::<Vector<f32, N>>::new(vc_c);
            c[0usize] = of[dt * vc_c];
            c[1usize] = of[dt * vc_c + 1usize];
            let d = def_fp4.execute_scaled(&p_a, &b, &c, pa_sc, sb);
            of[dt * vc_c] = d[0usize];
            of[dt * vc_c + 1usize] = d[1usize];
        }
    }
}

/// Shared `O += P V` over `NK_QUANT` keys (`key_halves` x 32 keys) using native
/// FP8 `m16n8k32` tensor cores (`def_fp8`) and Blackwell
/// `ldmatrix.m16n16.x2.trans.b8` directly on XOR-swizzled row-major `sv`.
///
/// Each lane supplies its key-slot-permuted row `v_row` in `0..32` so the
/// hardware transpose matches `sacc`'s `(j0, j0+1, j0+8, j0+9)` layout with
/// zero warp shuffles on `P` and zero register `reinterpret`s.
#[cube]
#[allow(clippy::too_many_arguments)]
fn pv_fp8_mma<N: Size>(
    sacc: &Array<Vector<f32, N>>,
    sv: &SharedMemory<Vector<e4m3, Const<16>>>,
    of: &mut Array<Vector<f32, N>>,
    stage_v: usize,
    v_row: usize,
    v_swz: usize,
    #[comptime] head_v16: usize,
    #[comptime] key_halves: usize,
    #[comptime] dim_tile_pairs: usize,
) {
    let def_fp8 = cmma::MmaDefinition::<e4m3, e4m3, f32>::new(16usize, 8usize, 32usize);
    let vc_c = 2usize;
    let use_swz = comptime!(head_v16 >= 8usize && (head_v16 & 7usize) == 0usize);

    #[unroll]
    for kh in 0..key_halves {
        let mut p_a = Array::<Vector<e4m3, Const<4>>>::new(4usize);
        #[unroll]
        for h16 in 0..2usize {
            let nt0 = kh * 4usize + h16 * 2usize;
            let nt1 = nt0 + 1usize;
            #[unroll]
            for i in 0..2usize {
                let s0 = sacc[nt0 * vc_c + i];
                let s1 = sacc[nt1 * vc_c + i];
                let mut v4 = Vector::<f32, Const<4>>::empty();
                v4[0usize] = s0[0usize];
                v4[1usize] = s0[1usize];
                v4[2usize] = s1[0usize];
                v4[3usize] = s1[1usize];
                p_a[h16 * 2usize + i] = Vector::<e4m3, Const<4>>::cast_from(v4);
            }
        }

        let row_base = stage_v + (kh * 32usize + v_row) * head_v16;
        #[unroll]
        for dt2 in 0..dim_tile_pairs {
            let at = if comptime!(use_swz) {
                row_base + (dt2 ^ v_swz)
            } else {
                row_base + dt2
            };
            let quad = def_fp8.load_matrix::<_, Const<4>>(
                &sv.slice(at, at + 1usize),
                MatrixIdent::B,
                4usize,
                true,
            );
            // Blackwell m16n16.x2.trans.b8 yields:
            //   quad[0] = (k 0..15,  col g),     quad[1] = (k 0..15,  col g+8)
            //   quad[2] = (k 16..31, col g),     quad[3] = (k 16..31, col g+8)
            #[unroll]
            for h in 0..2usize {
                let dt = dt2 * 2usize + h;
                let mut b = Array::<Vector<e4m3, Const<4>>>::new(2usize);
                b[0usize] = quad[h];
                b[1usize] = quad[h + 2usize];
                let mut c = Array::<Vector<f32, N>>::new(vc_c);
                c[0usize] = of[dt * vc_c];
                c[1usize] = of[dt * vc_c + 1usize];
                let d = def_fp8.execute(&p_a, &b, &c);
                of[dt * vc_c] = d[0usize];
                of[dt * vc_c + 1usize] = d[1usize];
            }
        }
    }
}

/// End of the far unmasked interior sub-range `[s_lo, far_hi)` of `[s_lo, s_hi)`
/// where every `NK_QUANT`-key tile is wholly causal, in-bounds, outside any
/// sliding window, and outside the Toeplitz relative-bias band `eff`.
#[cube]
fn far_tile_end(
    q_first: u32,
    bq: u32,
    nq: u32,
    q_lo: u32,
    k0: u32,
    s_lo: u32,
    s_hi: u32,
    eff: u32,
    window: u32,
    #[comptime] nk_tile: usize,
) -> u32 {
    let mut far_hi = s_lo;
    if window == 0u32 && q_first + bq <= nq {
        let has_room = (eff == 0u32) || (q_lo >= eff);
        if has_room {
            let max_k_end = select(eff == 0u32, q_lo + 1u32, q_lo - eff);
            let start_abs = k0 + s_lo;
            if max_k_end > start_abs {
                let mut far_span = max_k_end - start_abs;
                let run_span = s_hi - s_lo;
                if far_span > run_span {
                    far_span = run_span;
                }
                far_hi = s_lo + (far_span / comptime!(nk_tile as u32)) * comptime!(nk_tile as u32);
            }
        }
    }
    far_hi
}

/// Fast-path online softmax for far unmasked interior tiles (no relative bias,
/// no causal/window/bounds masking). Finds `raw_max` on unscaled `sacc`, folds
/// score scaling into `FFMA`, and skips `exp(m_old - m_new)` + `of` rescaling
/// on tiles whose row max does not advance.
#[cube]
#[allow(clippy::too_many_arguments)]
fn softmax_quant_far<N: Size>(
    sacc: &mut Array<Vector<f32, N>>,
    m: &mut Array<f32>,
    l: &mut Array<f32>,
    of: &mut Array<Vector<f32, N>>,
    scaling0: f32,
    scaling1: f32,
    #[comptime] key_tiles: usize,
    #[comptime] dim_tiles: usize,
) {
    let vc_c = 2usize;
    let vs_c = 2usize;
    #[unroll]
    for i in 0..vc_c {
        let scale_i = if comptime!(i == 0usize) {
            scaling0
        } else {
            scaling1
        };
        let mut raw_max = f32::new(NEG_INF);
        #[unroll]
        for nt in 0..key_tiles {
            let sv = sacc[nt * vc_c + i];
            #[unroll]
            for e in 0..vs_c {
                if sv[e] > raw_max {
                    raw_max = sv[e];
                }
            }
        }
        let mut tile_max = raw_max * scale_i;
        let x1 = plane_shuffle_xor(tile_max, 1u32);
        if x1 > tile_max {
            tile_max = x1;
        }
        let x2 = plane_shuffle_xor(tile_max, 2u32);
        if x2 > tile_max {
            tile_max = x2;
        }
        let grew = tile_max > m[i];
        let m_new = select(grew, tile_max, m[i]);
        let neg_m_shift = f32::new(LN_256) - m_new;
        let mut row_sum_scaled = f32::new(0.0f32);
        #[unroll]
        for nt in 0..key_tiles {
            let mut sv = sacc[nt * vc_c + i];
            #[unroll]
            for e in 0..vs_c {
                let pe = Exp::exp(sv[e] * scale_i + neg_m_shift);
                sv[e] = pe;
                row_sum_scaled += pe;
            }
            sacc[nt * vc_c + i] = sv;
        }
        row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
        row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
        if grew {
            let alpha = Exp::exp(m[i] - m_new);
            l[i] = l[i] * alpha + row_sum_scaled * f32::new(P_FP8_INV_SCALE);
            m[i] = m_new;
            let alpha_v = Vector::<f32, N>::cast_from(alpha);
            #[unroll]
            for dt in 0..dim_tiles {
                of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
            }
        } else {
            l[i] += row_sum_scaled * f32::new(P_FP8_INV_SCALE);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn softmax_quant_tile<N: Size>(
    sacc: &mut Array<Vector<f32, N>>,
    m: &mut Array<f32>,
    l: &mut Array<f32>,
    of: &mut Array<Vector<f32, N>>,
    rel_state: &Array<Vector<bf16, N>>,
    rel_w: &Array<Vector<bf16, N>>,
    scaling0: f32,
    scaling1: f32,
    q0: u32,
    qp: u32,
    nq: u32,
    q_first: u32,
    bq: u32,
    q_lo: u32,
    q_hi: u32,
    k0: u32,
    t: u32,
    s_hi: u32,
    eff: u32,
    window: u32,
    head: usize,
    lane: u32,
    #[comptime] heads: usize,
    #[comptime] rel_k_steps: usize,
    #[comptime] rel_v2: usize,
    #[comptime] key_tiles: usize,
    #[comptime] dim_tiles: usize,
    #[comptime] has_rel: bool,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let vc_c = 2usize;
    let vs_c = 2usize;

    let nk_tile = comptime!((key_tiles * 8usize) as u32);
    let near = if comptime!(has_rel) {
        eff > 0u32 && q_lo < k0 + t + nk_tile + eff
    } else {
        bool::new(false)
    };
    let interior = t + nk_tile <= s_hi
        && q_first + bq <= nq
        && k0 + t + nk_tile <= q_lo + 1u32
        && (window == 0u32 || q_hi < k0 + t + window);
    let unmasked_fast = if comptime!(has_rel) {
        interior && (!near || q_hi < k0 + t + eff)
    } else {
        interior
    };

    if unmasked_fast {
        if comptime!(has_rel) {
            if near {
                stream_toeplitz_rel_bias(
                    sacc,
                    rel_state,
                    rel_w,
                    scaling0,
                    scaling1,
                    qp,
                    nq,
                    q0 + qp,
                    k0 + t + comptime!((key_tiles * 8usize - 1usize) as u32),
                    eff,
                    head,
                    lane,
                    heads,
                    rel_k_steps,
                    rel_v2,
                    key_tiles,
                    false,
                );
            } else {
                let s0_v = Vector::<f32, N>::cast_from(scaling0);
                let s1_v = Vector::<f32, N>::cast_from(scaling1);
                #[unroll]
                for nt in 0..key_tiles {
                    sacc[nt * vc_c] = sacc[nt * vc_c] * s0_v;
                    sacc[nt * vc_c + 1usize] = sacc[nt * vc_c + 1usize] * s1_v;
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
                let grew = tile_max > m[i];
                let m_new = select(grew, tile_max, m[i]);
                let m_shift = m_new - f32::new(LN_256);
                let mut row_sum_scaled = f32::new(0.0f32);
                #[unroll]
                for nt in 0..key_tiles {
                    let mut sv = sacc[nt * vc_c + i];
                    #[unroll]
                    for e in 0..vs_c {
                        let pe = Exp::exp(sv[e] - m_shift);
                        sv[e] = pe;
                        row_sum_scaled += pe;
                    }
                    sacc[nt * vc_c + i] = sv;
                }
                row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
                row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
                if grew {
                    let alpha = Exp::exp(m[i] - m_new);
                    l[i] = l[i] * alpha + row_sum_scaled * f32::new(P_FP8_INV_SCALE);
                    m[i] = m_new;
                    let alpha_v = Vector::<f32, N>::cast_from(alpha);
                    #[unroll]
                    for dt in 0..dim_tiles {
                        of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                    }
                } else {
                    l[i] += row_sum_scaled * f32::new(P_FP8_INV_SCALE);
                }
            }
        } else {
            #[unroll]
            for i in 0..vc_c {
                let scale_i = if comptime!(i == 0usize) {
                    scaling0
                } else {
                    scaling1
                };
                let mut raw_max = f32::new(NEG_INF);
                #[unroll]
                for nt in 0..key_tiles {
                    let sv = sacc[nt * vc_c + i];
                    #[unroll]
                    for e in 0..vs_c {
                        if sv[e] > raw_max {
                            raw_max = sv[e];
                        }
                    }
                }
                let mut tile_max = raw_max * scale_i;
                let x1 = plane_shuffle_xor(tile_max, 1u32);
                if x1 > tile_max {
                    tile_max = x1;
                }
                let x2 = plane_shuffle_xor(tile_max, 2u32);
                if x2 > tile_max {
                    tile_max = x2;
                }
                let grew = tile_max > m[i];
                let m_new = select(grew, tile_max, m[i]);
                let neg_m_shift = f32::new(LN_256) - m_new;
                let mut row_sum_scaled = f32::new(0.0f32);
                #[unroll]
                for nt in 0..key_tiles {
                    let mut sv = sacc[nt * vc_c + i];
                    #[unroll]
                    for e in 0..vs_c {
                        let pe = Exp::exp(sv[e] * scale_i + neg_m_shift);
                        sv[e] = pe;
                        row_sum_scaled += pe;
                    }
                    sacc[nt * vc_c + i] = sv;
                }
                row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
                row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
                if grew {
                    let alpha = Exp::exp(m[i] - m_new);
                    l[i] = l[i] * alpha + row_sum_scaled * f32::new(P_FP8_INV_SCALE);
                    m[i] = m_new;
                    let alpha_v = Vector::<f32, N>::cast_from(alpha);
                    #[unroll]
                    for dt in 0..dim_tiles {
                        of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                    }
                } else {
                    l[i] += row_sum_scaled * f32::new(P_FP8_INV_SCALE);
                }
            }
        }
    } else {
        if comptime!(has_rel) {
            let q_base = q0 + qp;
            let k_base = k0 + t;
            let k_end = k_base + comptime!((key_tiles * 8usize - 1usize) as u32);
            let warp_near = near && q_base + 15u32 >= k_base && q_base < k_end + eff;
            if warp_near {
                stream_toeplitz_rel_bias(
                    sacc,
                    rel_state,
                    rel_w,
                    scaling0,
                    scaling1,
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
                    key_tiles,
                    true,
                );
            } else {
                let s0_v = Vector::<f32, N>::cast_from(scaling0);
                let s1_v = Vector::<f32, N>::cast_from(scaling1);
                #[unroll]
                for nt in 0..key_tiles {
                    sacc[nt * vc_c] = sacc[nt * vc_c] * s0_v;
                    sacc[nt * vc_c + 1usize] = sacc[nt * vc_c + 1usize] * s1_v;
                }
            }
        }
        #[unroll]
        for i in 0..vc_c {
            let scale_i = if comptime!(i == 0usize) {
                scaling0
            } else {
                scaling1
            };
            let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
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
                    let mut s = if comptime!(has_rel) {
                        sv[e]
                    } else {
                        sv[e] * scale_i
                    };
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
            let grew = tile_max > m[i];
            let m_new = select(grew, tile_max, m[i]);
            let m_shift = m_new - f32::new(LN_256);
            let mut row_sum_scaled = f32::new(0.0f32);
            #[unroll]
            for nt in 0..key_tiles {
                let mut sv = sacc[nt * vc_c + i];
                #[unroll]
                for e in 0..vs_c {
                    let mut pe = f32::new(0.0f32);
                    if sv[e] > f32::new(NEG_INF) {
                        pe = Exp::exp(sv[e] - m_shift);
                    }
                    sv[e] = pe;
                    row_sum_scaled += pe;
                }
                sacc[nt * vc_c + i] = sv;
            }
            row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 1u32);
            row_sum_scaled += plane_shuffle_xor(row_sum_scaled, 2u32);
            if grew {
                let alpha = Exp::exp(m[i] - m_new);
                l[i] = l[i] * alpha + row_sum_scaled * f32::new(P_FP8_INV_SCALE);
                m[i] = m_new;
                let alpha_v = Vector::<f32, N>::cast_from(alpha);
                #[unroll]
                for dt in 0..dim_tiles {
                    of[dt * vc_c + i] = of[dt * vc_c + i] * alpha_v;
                }
            } else {
                l[i] += row_sum_scaled * f32::new(P_FP8_INV_SCALE);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn write_epilogue<N: Size, G: Float>(
    of: &Array<Vector<f32, N>>,
    m: &Array<f32>,
    l: &Array<f32>,
    sinks: &Array<f32>,
    gate: &Array<Vector<G, N>>,
    po: &mut Array<Vector<f32, N>>,
    po_bf16: &mut Array<Vector<bf16, N>>,
    pml: &mut Array<f32>,
    o_post_scale: f32,
    nq: u32,
    qp: u32,
    sp: u32,
    head: usize,
    lane: u32,
    finalize: u32,
    fuse_gate: u32,
    gate_stride_pairs: usize,
    gate_off_pairs: usize,
    #[comptime] heads: usize,
    #[comptime] head_dim: usize,
    #[comptime] head_pairs: usize,
    #[comptime] dim_tiles: usize,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let vc_c = 2usize;
    let vs_c = 2usize;
    if finalize != 0u32 {
        #[unroll]
        for i in 0..vc_c {
            let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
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
                let scale_o = Vector::<f32, N>::cast_from((wt / den) * o_post_scale);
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
        let post_v = Vector::<f32, N>::cast_from(o_post_scale);
        #[unroll]
        for i in 0..vc_c {
            let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
            let qrow = qp + row;
            if qrow < nq {
                let cell = (sp * nq + qrow) * comptime!(heads as u32) + head as u32;
                let base = cell * comptime!(head_dim as u32);
                #[unroll]
                for dt in 0..dim_tiles {
                    po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize] =
                        of[dt * vc_c + i] * post_v;
                }
                if col == 0u32 {
                    pml[(cell * 2u32) as usize] = m[i];
                    pml[(cell * 2u32 + 1u32) as usize] = l[i];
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
    scaling0: f32,
    scaling1: f32,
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
    #[comptime] key_tiles: usize,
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
    for step in 0..comptime!(key_tiles + 1usize) {
        let b_curr = rel_bias_mma_tile(
            &rf,
            rel_w,
            q_base,
            k_end,
            eff,
            lane,
            comptime!(step + 1usize),
            bounded,
            comptime!(bounded || step == key_tiles),
            rel_k_steps,
            rel_v2,
        );
        let t1_base = comptime!(((step + 1usize) * 8usize) as u32);

        if comptime!(step < key_tiles) {
            let nt = comptime!(key_tiles - 1usize - step);
            let pv = b_prev[0usize];
            let cv = b_curr[0usize];
            let p_e0 = select(r_even, pv[1], pv[0]);
            let p_e1 = select(r_even, pv[0], pv[1]);
            let c_e0 = select(r_even, cv[1], cv[0]);
            let c_e1 = select(r_even, cv[0], cv[1]);

            let u0 = row0 + comptime!((key_tiles * 8usize - 1usize - nt * 8usize) as u32) - col0;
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
            sv[0] = sv[0] * scaling0 + bias0;
            sv[1] = sv[1] * scaling0 + bias1;
            sacc[nt * vc_c] = sv;
        }

        if comptime!(step >= 1usize) {
            let nt = comptime!(key_tiles - step);
            let pv = b_prev[1usize];
            let cv = b_curr[1usize];
            let p_e0 = select(r_even, pv[1], pv[0]);
            let p_e1 = select(r_even, pv[0], pv[1]);
            let c_e0 = select(r_even, cv[1], cv[0]);
            let c_e1 = select(r_even, cv[0], cv[1]);

            let u0 = row1 + comptime!((key_tiles * 8usize - 1usize - nt * 8usize) as u32) - col1;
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
            sv[0] = sv[0] * scaling1 + bias0;
            sv[1] = sv[1] * scaling1 + bias1;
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
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    // Created in the entry block so CubeCL places the mbarrier at shared
    // offset 0 ahead of the 16-byte-aligned K/V stage buffers.
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    let stride_v8 = comptime!(row_v8(head_dim));
    let tile_v8 = comptime!(NK * stride_v8);
    let mut sk = SharedMemory::<Vector<bf16, Const<8>>>::new_aligned(
        comptime!(STAGES * NK * stride_v8),
        16usize,
    );
    let mut sv = SharedMemory::<Vector<bf16, Const<8>>>::new_aligned(
        comptime!(STAGES * NK * stride_v8),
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
            let (s_lo, s_hi) = run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp, NK, false);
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
                let (s_lo, s_hi) =
                    run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp, NK, false);
                if s_lo < s_hi {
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

                    let mut t = s_lo;
                    while t < s_hi {
                        let next = t + comptime!(NK as u32);
                        let stage = (bphase & 1u32) as usize;
                        let stage_base = stage * tile_v8;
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
                                    key_tiles,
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
                                    key_tiles,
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
                        barrier.arrive();

                        t = next;
                    }
                    barrier.wait_parity(bphase & 1u32);
                    bphase += 1u32;
                }
                r += 1u32;
            }
        }

        // --- epilogue: either normalize directly with sinks, or spill state --
        write_epilogue(
            &of,
            &m,
            &l,
            sinks,
            gate,
            po,
            po_bf16,
            pml,
            f32::new(1.0f32),
            nq,
            qp,
            sp,
            head,
            lane,
            finalize,
            fuse_gate,
            gate_stride_pairs,
            gate_off_pairs,
            heads,
            head_dim,
            head_pairs,
            dim_tiles,
        );
    }
}

/// Native Blackwell FP8 (`e4m3`) tensor-core attention kernel:
/// - `Q` is quantized once per warp to per-row scaled `e4m3` in registers.
/// - `K` is `cp.async`-pipelined in 2-stage SMEM and read with `ldmatrix.m8n8.x4`
/// Native Blackwell FP8 E4M3 tensor-core attention kernel (`NK_QUANT = 64`):
/// - `Q` is quantized once per warp to per-row scaled `e4m3` in registers.
/// - `K` and `V` are both `cp.async`-pipelined (`LDGSTS.128`) into XOR-swizzled
///   row-major shared memory with zero padding and zero bank conflicts.
/// - `K` loads directly via `ldmatrix.m8n8.x4.b16` into `e4m3x4` (`QK^T`).
/// - `V` loads directly via Blackwell `ldmatrix.m16n16.x2.trans.b8` into
///   `e4m3x4` (`PV`) with key-slot permutation matching `sacc` (zero `sv_t`,
///   zero warp shuffles on `P`, zero register `reinterpret`s).
#[cube(launch_unchecked, fast_math = FastMath::ReducedPrecision | FastMath::NotNaN | FastMath::NotInf)]
#[allow(clippy::too_many_arguments)]
fn attend_mma_fp8_kernel<N: Size, G: Float>(
    q: &Array<Vector<bf16, N>>,
    ks: &Sequence<Array<Vector<e4m3, Const<16>>>>,
    vs: &Sequence<Array<Vector<e4m3, Const<16>>>>,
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
    #[comptime] has_rel: bool,
) {
    let def_ld = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let def_fp8 = cmma::MmaDefinition::<e4m3, e4m3, f32>::new(16usize, 8usize, 32usize);
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    let head_k16 = comptime!(head_dim / 16usize);
    let tile_k16 = comptime!(NK_QUANT * head_k16);
    let use_swz = comptime!(head_k16 >= 8usize && (head_k16 & 7usize) == 0usize);
    let mut sk = SharedMemory::<Vector<e4m3, Const<16>>>::new_aligned(
        comptime!(STAGES * NK_QUANT * head_k16),
        16usize,
    );
    let mut sv = SharedMemory::<Vector<e4m3, Const<16>>>::new_aligned(
        comptime!(STAGES * NK_QUANT * head_k16),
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

    let vc_c = 2usize;
    let vs_c = 2usize;
    let q_row_pairs = comptime!(heads * head_dim / 2);
    let head_pairs = comptime!(head_dim / 2);
    let kv_row_k16 = comptime!(kv_heads * head_dim / 16);
    let k_steps = comptime!(head_dim / 32);
    let dim_tiles = comptime!(head_dim / 8);
    let dim_tile_pairs = comptime!(dim_tiles / 2);
    let key_tiles = comptime!(NK_QUANT / 8);
    let key_tile_pairs = comptime!(key_tiles / 2);
    let key_halves = comptime!(NK_QUANT / 32);
    let rel_k_steps = comptime!(d_rel_pad / 16);
    let rel_v2 = comptime!(d_rel_pad / 2);

    let bq = comptime!((QB * 16) as u32);
    let q_first = qt * bq;
    let qp = q_first + sub * 16u32;

    let q_lo = q0 + q_first;
    let mut q_hi = q0 + nq - 1u32;
    if q_first + bq <= nq {
        q_hi = q_lo + bq - 1u32;
    }

    let mut any_work = false;
    #[unroll]
    for rr in 0..k0s.len() {
        if (rr as u32) < n_runs {
            let k0 = *k0s.index(rr);
            let khi = *khis.index(rr);
            let (s_lo, s_hi) =
                run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp, NK_QUANT, false);
            if s_lo < s_hi {
                any_work = true;
            }
        }
    }

    let need_run = carry == 0u32 || finalize != 0u32 || any_work;
    if need_run {
        // --- Q quantized once per warp into per-row scaled e4m3 A fragments --
        let mut qf = Array::<Vector<e4m3, Const<4>>>::new(comptime!(k_steps * 4usize));
        let mut scaling0 = scaling;
        let mut scaling1 = scaling;
        if any_work {
            let g = lane >> 2u32;
            let r_in_q = lane & 3u32;
            #[unroll]
            for i_row in 0..2usize {
                let row = g + comptime!((i_row * 8usize) as u32);
                let qrow = qp + row;
                let mut raw = Array::<Vector<f32, Const<4>>>::new(comptime!(k_steps * 2usize));
                let mut amax = f32::new(0.0f32);
                #[unroll]
                for kk in 0..k_steps {
                    #[unroll]
                    for h in 0..2usize {
                        let col = (kk * 32usize + h * 16usize) + (r_in_q as usize * 4usize);
                        let mut v4 = Vector::<f32, Const<4>>::cast_from(0.0f32);
                        if qrow < nq {
                            let at = qrow as usize * q_row_pairs + head * head_pairs + col / 2usize;
                            let p0 = Vector::<f32, N>::cast_from(q[at]);
                            let p1 = Vector::<f32, N>::cast_from(q[at + 1usize]);
                            v4[0usize] = p0[0usize];
                            v4[1usize] = p0[1usize];
                            v4[2usize] = p1[0usize];
                            v4[3usize] = p1[1usize];
                        }
                        let a01 = max(Abs::abs(v4[0usize]), Abs::abs(v4[1usize]));
                        let a23 = max(Abs::abs(v4[2usize]), Abs::abs(v4[3usize]));
                        amax = max(amax, max(a01, a23));
                        raw[kk * 2usize + h] = v4;
                    }
                }
                amax = max(amax, plane_shuffle_xor(amax, 1u32));
                amax = max(amax, plane_shuffle_xor(amax, 2u32));
                let row_scale = select(amax > 0.0f32, amax / f32::new(256.0f32), f32::new(1.0f32));
                let inv = select(
                    amax > 0.0f32,
                    f32::new(1.0f32) / row_scale,
                    f32::new(0.0f32),
                );
                let inv_v = Vector::<f32, Const<4>>::new(inv);
                #[unroll]
                for kk in 0..k_steps {
                    #[unroll]
                    for h in 0..2usize {
                        qf[kk * 4usize + h * 2usize + i_row] =
                            Vector::<e4m3, Const<4>>::cast_from(raw[kk * 2usize + h] * inv_v);
                    }
                }
                if comptime!(i_row == 0usize) {
                    scaling0 = scaling * row_scale;
                } else {
                    scaling1 = scaling * row_scale;
                }
            }
        }

        // --- running softmax state (of scaled by P_FP8_SCALE internally) -----
        let mut m = Array::<f32>::new(vc_c);
        let mut l = Array::<f32>::new(vc_c);
        let mut of = Array::<Vector<f32, N>>::new(comptime!(dim_tiles * vc_c));
        let p_scale_v = Vector::<f32, N>::cast_from(f32::new(P_FP8_SCALE));
        #[unroll]
        for i in 0..vc_c {
            let (row, col) =
                def_ld.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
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
                    ov = po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize] * p_scale_v;
                }
                of[dt * vc_c + i] = ov;
            }
        }
        let mut sacc = Array::<Vector<f32, N>>::new(comptime!(key_tiles * vc_c));

        let k_row_in_16 = (lane as usize / 16usize) * 8usize + (lane as usize % 8usize);
        let k_half = (lane as usize / 8usize) & 1usize;
        let k_swz = k_row_in_16 & 7usize;

        let v_h16 = (lane as usize >> 4usize) & 1usize;
        let v_q4 = (lane as usize >> 2usize) & 3usize;
        let v_e = lane as usize & 3usize;
        let v_row =
            v_h16 * 16usize + ((v_e >> 1usize) << 3usize) + (v_q4 << 1usize) + (v_e & 1usize);
        let v_swz = ((v_row >> 1usize) & 4usize) | (v_row & 3usize);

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
                let (s_lo, s_hi) =
                    run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp, NK_QUANT, false);
                if s_lo < s_hi {
                    let first_stage = (bphase & 1u32) as usize;
                    copy_tile_kv_fp8_async(
                        ks,
                        vs,
                        &mut sk,
                        &mut sv,
                        r,
                        s_lo,
                        s_hi,
                        kvh,
                        u,
                        first_stage * tile_k16,
                        units,
                        kv_row_k16,
                        head_k16,
                    );
                    barrier.commit_copy_async();
                    barrier.arrive();

                    let far_hi =
                        far_tile_end(q_first, bq, nq, q_lo, k0, s_lo, s_hi, eff, window, NK_QUANT);
                    let mut t = s_lo;
                    // --- Loop A: far unmasked interior (no rel-bias / mask) ---
                    while t < far_hi {
                        let next = t + comptime!(NK_QUANT as u32);
                        let stage = (bphase & 1u32) as usize;
                        let stage_kv = stage * tile_k16;
                        barrier.wait_parity(bphase & 1u32);
                        bphase += 1u32;

                        let next_stage = (bphase & 1u32) as usize;
                        if next < s_hi {
                            copy_tile_kv_fp8_async(
                                ks,
                                vs,
                                &mut sk,
                                &mut sv,
                                r,
                                next,
                                s_hi,
                                kvh,
                                u,
                                next_stage * tile_k16,
                                units,
                                kv_row_k16,
                                head_k16,
                            );
                        }
                        barrier.commit_copy_async();

                        #[unroll]
                        for idx in 0..comptime!(key_tiles * vc_c) {
                            sacc[idx] = Vector::<f32, N>::cast_from(0.0f32);
                        }
                        #[unroll]
                        for kk in 0..k_steps {
                            let mut a = Array::<Vector<e4m3, Const<4>>>::new(4usize);
                            #[unroll]
                            for i in 0..4usize {
                                a[i] = qf[kk * 4usize + i];
                            }
                            let col = if comptime!(use_swz) {
                                (kk * 2usize + k_half) ^ k_swz
                            } else {
                                kk * 2usize + k_half
                            };
                            #[unroll]
                            for nt2 in 0..key_tile_pairs {
                                let at = stage_kv + (nt2 * 16usize + k_row_in_16) * head_k16 + col;
                                let quad = def_fp8.load_matrix::<_, Const<4>>(
                                    &sk.slice(at, at + 1usize),
                                    MatrixIdent::B,
                                    4usize,
                                    false,
                                );
                                #[unroll]
                                for h in 0..2usize {
                                    let nt = nt2 * 2usize + h;
                                    let mut b = Array::<Vector<e4m3, Const<4>>>::new(2usize);
                                    b[0usize] = quad[h * 2usize];
                                    b[1usize] = quad[h * 2usize + 1usize];
                                    let mut c = Array::<Vector<f32, N>>::new(vc_c);
                                    c[0usize] = sacc[nt * vc_c];
                                    c[1usize] = sacc[nt * vc_c + 1usize];
                                    let d = def_fp8.execute(&a, &b, &c);
                                    sacc[nt * vc_c] = d[0usize];
                                    sacc[nt * vc_c + 1usize] = d[1usize];
                                }
                            }
                        }

                        softmax_quant_far(
                            &mut sacc, &mut m, &mut l, &mut of, scaling0, scaling1, key_tiles,
                            dim_tiles,
                        );

                        pv_fp8_mma(
                            &sacc,
                            &sv,
                            &mut of,
                            stage_kv,
                            v_row,
                            v_swz,
                            head_k16,
                            key_halves,
                            dim_tile_pairs,
                        );
                        barrier.arrive();

                        t = next;
                    }
                    // --- Loop B: near / causal / boundary tail tiles ---------
                    while t < s_hi {
                        let next = t + comptime!(NK_QUANT as u32);
                        let stage = (bphase & 1u32) as usize;
                        let stage_kv = stage * tile_k16;
                        barrier.wait_parity(bphase & 1u32);
                        bphase += 1u32;

                        let next_stage = (bphase & 1u32) as usize;
                        if next < s_hi {
                            copy_tile_kv_fp8_async(
                                ks,
                                vs,
                                &mut sk,
                                &mut sv,
                                r,
                                next,
                                s_hi,
                                kvh,
                                u,
                                next_stage * tile_k16,
                                units,
                                kv_row_k16,
                                head_k16,
                            );
                        }
                        barrier.commit_copy_async();

                        // --- S = Q K^T via FP8 m16n8k32 ----------------------
                        #[unroll]
                        for idx in 0..comptime!(key_tiles * vc_c) {
                            sacc[idx] = Vector::<f32, N>::cast_from(0.0f32);
                        }
                        #[unroll]
                        for kk in 0..k_steps {
                            let mut a = Array::<Vector<e4m3, Const<4>>>::new(4usize);
                            #[unroll]
                            for i in 0..4usize {
                                a[i] = qf[kk * 4usize + i];
                            }
                            let col = if comptime!(use_swz) {
                                (kk * 2usize + k_half) ^ k_swz
                            } else {
                                kk * 2usize + k_half
                            };
                            #[unroll]
                            for nt2 in 0..key_tile_pairs {
                                let at = stage_kv + (nt2 * 16usize + k_row_in_16) * head_k16 + col;
                                let quad = def_fp8.load_matrix::<_, Const<4>>(
                                    &sk.slice(at, at + 1usize),
                                    MatrixIdent::B,
                                    4usize,
                                    false,
                                );
                                #[unroll]
                                for h in 0..2usize {
                                    let nt = nt2 * 2usize + h;
                                    let mut b = Array::<Vector<e4m3, Const<4>>>::new(2usize);
                                    b[0usize] = quad[h * 2usize];
                                    b[1usize] = quad[h * 2usize + 1usize];
                                    let mut c = Array::<Vector<f32, N>>::new(vc_c);
                                    c[0usize] = sacc[nt * vc_c];
                                    c[1usize] = sacc[nt * vc_c + 1usize];
                                    let d = def_fp8.execute(&a, &b, &c);
                                    sacc[nt * vc_c] = d[0usize];
                                    sacc[nt * vc_c + 1usize] = d[1usize];
                                }
                            }
                        }

                        // --- bias, masks and online softmax ------------------
                        softmax_quant_tile(
                            &mut sacc,
                            &mut m,
                            &mut l,
                            &mut of,
                            rel_state,
                            rel_w,
                            scaling0,
                            scaling1,
                            q0,
                            qp,
                            nq,
                            q_first,
                            bq,
                            q_lo,
                            q_hi,
                            k0,
                            t,
                            s_hi,
                            eff,
                            window,
                            head,
                            lane,
                            heads,
                            rel_k_steps,
                            rel_v2,
                            key_tiles,
                            dim_tiles,
                            has_rel,
                        );

                        // --- O += P V via FP8 m16n8k32 + LDSM.8.MT1616.2 -----
                        pv_fp8_mma(
                            &sacc,
                            &sv,
                            &mut of,
                            stage_kv,
                            v_row,
                            v_swz,
                            head_k16,
                            key_halves,
                            dim_tile_pairs,
                        );
                        barrier.arrive();

                        t = next;
                    }
                    barrier.wait_parity(bphase & 1u32);
                    bphase += 1u32;
                }
                r += 1u32;
            }
        }

        write_epilogue(
            &of,
            &m,
            &l,
            sinks,
            gate,
            po,
            po_bf16,
            pml,
            f32::new(P_FP8_INV_SCALE),
            nq,
            qp,
            sp,
            head,
            lane,
            finalize,
            fuse_gate,
            gate_stride_pairs,
            gate_off_pairs,
            heads,
            head_dim,
            head_pairs,
            dim_tiles,
        );
    }
}

/// Native Blackwell NVFP4 + FP8 tensor-core attention kernel (`NK_QUANT = 64`):
/// - `Q` is quantized once per warp to block-16 NVFP4 (`e2m1x2` + `e4m3` scales)
///   with per-row normalization in registers (zero SMEM).
/// - `K` codes (`LDGSTS.128`) and `K` scales (`LDGSTS.32`) are `cp.async`-
///   pipelined in 2-stage SMEM and read directly via `ldmatrix.m8n8.x4.b16`
///   into `mma.sync.aligned.kind::mxf4nvf4.block_scale` `m16n8k64` (`QK^T`,
///   502 TFLOP/s peak on GB10) with zero `reinterpret`s.
/// - `V` codes (`LDG.128`) + scales (`LDG.16`) are prefetched behind the
/// Native Blackwell NVFP4 (`OMMA.SF.16864`) prefill kernel consuming
/// token-major NVFP4 `K` and token-block-16 pre-transposed NVFP4 `V^T`
/// (`KvElem::Nvfp4Vt`). Both `Q K^T` and SageAttention3 2-level `P V` execute
/// natively on `OMMA.SF.16864` with zero `V` dequantization and full 2-stage
/// async `LDGSTS` double buffering.
#[cube(
    launch_unchecked,
    fast_math = FastMath::ReducedPrecision | FastMath::AllowReciprocal | FastMath::UnsignedZero | FastMath::NotNaN | FastMath::NotInf
)]
#[allow(clippy::too_many_arguments)]
fn attend_mma_nvfp4_kernel<N: Size, G: Float>(
    q: &Array<Vector<bf16, N>>,
    ks: &Sequence<Array<Vector<e2m1x2, Const<16>>>>,
    ks_sc: &Sequence<Array<Vector<e4m3, Const<4>>>>,
    vs: &Sequence<Array<Vector<e2m1x2, Const<16>>>>,
    vs_sc: &Sequence<Array<Vector<e4m3, Const<4>>>>,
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
    #[comptime] has_rel: bool,
) {
    let def_ld = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let def_fp4 = cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(
        16usize, 8usize, 64usize, 4usize,
    );
    let size!(NS) = def_fp4.scales_vector_size();
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    let head_k16 = comptime!(head_dim / 32usize);
    let stride_k16 = comptime!(head_k16 + 1usize);
    let tile_k16 = comptime!(NK_QUANT * stride_k16);
    let head_sc4 = comptime!(head_dim / 64usize);
    let tile_ksc = comptime!(NK_QUANT * head_sc4);
    let stride_v16 = comptime!(3usize);
    let tile_v16 = comptime!(head_dim * stride_v16);
    let tile_vsc = comptime!(head_dim);
    let mut sk = SharedMemory::<Vector<e2m1x2, Const<16>>>::new_aligned(
        comptime!(STAGES * NK_QUANT * stride_k16),
        16usize,
    );
    let mut sk_sc = SharedMemory::<Vector<e4m3, Const<4>>>::new_aligned(
        comptime!(STAGES * NK_QUANT * head_sc4),
        16usize,
    );
    let mut sv = SharedMemory::<Vector<e2m1x2, Const<16>>>::new_aligned(
        comptime!(STAGES * head_dim * stride_v16),
        16usize,
    );
    let mut sv_sc = SharedMemory::<Vector<e4m3, Const<4>>>::new_aligned(
        comptime!(STAGES * head_dim),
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

    let vc_c = 2usize;
    let vs_c = 2usize;
    let q_row_pairs = comptime!(heads * head_dim / 2);
    let head_pairs = comptime!(head_dim / 2);
    let kv_row_k16 = comptime!(kv_heads * head_dim / 32);
    let kv_row_sc4 = comptime!(kv_heads * head_dim / 64);
    let k_steps = comptime!(head_dim / 64);
    let dim_tiles = comptime!(head_dim / 8);
    let dim_tile_pairs = comptime!(dim_tiles / 2);
    let key_tiles = comptime!(NK_QUANT / 8);
    let key_tile_pairs = comptime!(key_tiles / 2);
    let rel_k_steps = comptime!(d_rel_pad / 16);
    let rel_v2 = comptime!(d_rel_pad / 2);

    let bq = comptime!((QB * 16) as u32);
    let q_first = qt * bq;
    let qp = q_first + sub * 16u32;

    let q_lo = q0 + q_first;
    let mut q_hi = q0 + nq - 1u32;
    if q_first + bq <= nq {
        q_hi = q_lo + bq - 1u32;
    }

    let mut any_work = false;
    #[unroll]
    for rr in 0..k0s.len() {
        if (rr as u32) < n_runs {
            let k0 = *k0s.index(rr);
            let khi = *khis.index(rr);
            let (s_lo, s_hi) =
                run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp, NK_QUANT, true);
            if s_lo < s_hi {
                any_work = true;
            }
        }
    }

    let need_run = carry == 0u32 || finalize != 0u32 || any_work;
    if need_run {
        // --- Q quantized once per warp into NVFP4 m16n8k64 A fragments + scales
        let mut qf = Array::<Vector<e2m1x2, Const<4>>>::new(comptime!(k_steps * 4usize));
        let mut q_sc = Array::<Vector<e4m3, NS>>::new(k_steps);
        let mut scaling0 = scaling;
        let mut scaling1 = scaling;
        if any_work {
            let g = lane >> 2u32;
            let r_in_q = lane & 3u32;
            #[unroll]
            for i_row in 0..2usize {
                let row = g + comptime!((i_row * 8usize) as u32);
                let qrow = qp + row;
                let mut raw = Array::<Vector<f32, Const<8>>>::new(comptime!(k_steps * 2usize));
                let mut blk_amax = Array::<f32>::new(comptime!(k_steps * 2usize));
                let mut row_amax = f32::new(0.0f32);
                #[unroll]
                for kk in 0..k_steps {
                    #[unroll]
                    for h in 0..2usize {
                        let col = (kk * 64usize + h * 32usize) + (r_in_q as usize * 8usize);
                        let mut v8 = Vector::<f32, Const<8>>::cast_from(0.0f32);
                        if qrow < nq {
                            let at = qrow as usize * q_row_pairs + head * head_pairs + col / 2usize;
                            #[unroll]
                            for p in 0..4usize {
                                let pair = Vector::<f32, N>::cast_from(q[at + p]);
                                v8[p * 2usize] = pair[0usize];
                                v8[p * 2usize + 1usize] = pair[1usize];
                            }
                        }
                        let a0 = max(
                            max(Abs::abs(v8[0usize]), Abs::abs(v8[1usize])),
                            max(Abs::abs(v8[2usize]), Abs::abs(v8[3usize])),
                        );
                        let a1 = max(
                            max(Abs::abs(v8[4usize]), Abs::abs(v8[5usize])),
                            max(Abs::abs(v8[6usize]), Abs::abs(v8[7usize])),
                        );
                        let am8 = max(a0, a1);
                        let am16 = max(am8, plane_shuffle_xor(am8, 1u32));
                        blk_amax[kk * 2usize + h] = am16;
                        row_amax = max(row_amax, am16);
                        raw[kk * 2usize + h] = v8;
                    }
                }
                row_amax = max(row_amax, plane_shuffle_xor(row_amax, 2u32));
                let row_scale = select(
                    row_amax > 0.0f32,
                    row_amax * f32::new(1.0f32 / 24.0f32),
                    f32::new(1.0f32),
                );
                let inv_row = select(
                    row_amax > 0.0f32,
                    f32::new(1.0f32) / row_scale,
                    f32::new(0.0f32),
                );
                #[unroll]
                for kk in 0..k_steps {
                    let sf0 = min(
                        blk_amax[kk * 2usize] * inv_row * f32::new(1.0f32 / 6.0f32),
                        f32::new(448.0f32),
                    );
                    let se0 = e4m3::cast_from(sf0);
                    let s0 = f32::cast_from(se0);
                    let inv0 = select(s0 > 0.0f32, inv_row / s0, f32::new(0.0f32));
                    qf[kk * 4usize + i_row] = Vector::<e2m1x2, Const<4>>::cast_from(
                        raw[kk * 2usize] * Vector::<f32, Const<8>>::new(inv0),
                    );

                    let sf1 = min(
                        blk_amax[kk * 2usize + 1usize] * inv_row * f32::new(1.0f32 / 6.0f32),
                        f32::new(448.0f32),
                    );
                    let se1 = e4m3::cast_from(sf1);
                    let s1 = f32::cast_from(se1);
                    let inv1 = select(s1 > 0.0f32, inv_row / s1, f32::new(0.0f32));
                    qf[kk * 4usize + 2usize + i_row] = Vector::<e2m1x2, Const<4>>::cast_from(
                        raw[kk * 2usize + 1usize] * Vector::<f32, Const<8>>::new(inv1),
                    );

                    let s0_other = plane_shuffle_xor(s0, 2u32);
                    let s1_other = plane_shuffle_xor(s1, 2u32);
                    let lo_half = r_in_q < 2u32;
                    let mut sc_v = Vector::<e4m3, NS>::empty();
                    sc_v[0usize] = e4m3::cast_from(select(lo_half, s0, s0_other));
                    sc_v[1usize] = e4m3::cast_from(select(lo_half, s0_other, s0));
                    sc_v[2usize] = e4m3::cast_from(select(lo_half, s1, s1_other));
                    sc_v[3usize] = e4m3::cast_from(select(lo_half, s1_other, s1));
                    if (r_in_q & 1u32) == comptime!(i_row as u32) {
                        q_sc[kk] = sc_v;
                    }
                }
                if comptime!(i_row == 0usize) {
                    scaling0 = scaling * row_scale;
                } else {
                    scaling1 = scaling * row_scale;
                }
            }
        }

        // --- running softmax state (`of` held 2048x-scaled, unscaled in epilogue) ---
        let mut m = Array::<f32>::new(vc_c);
        let mut l = Array::<f32>::new(vc_c);
        let mut of = Array::<Vector<f32, N>>::new(comptime!(dim_tiles * vc_c));
        #[unroll]
        for i in 0..vc_c {
            let (row, col) =
                def_ld.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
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
                    ov = po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize]
                        * Vector::<f32, N>::cast_from(2048.0f32);
                }
                of[dt * vc_c + i] = ov;
            }
        }
        let mut sacc = Array::<Vector<f32, N>>::new(comptime!(key_tiles * vc_c));

        let k_lane = ((lane as usize / 16usize) * 8usize + (lane as usize % 8usize)) * stride_k16
            + ((lane as usize / 8usize) & 1usize);
        let v_lane = ((lane as usize / 16usize) * 8usize + (lane as usize % 8usize)) * stride_v16
            + ((lane as usize / 8usize) & 1usize);
        let sib = def_fp4.scales_index(lane, MatrixIdent::B) as usize;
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
                let (s_lo, s_hi) =
                    run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp, NK_QUANT, true);
                if s_lo < s_hi {
                    let first_stage = (bphase & 1u32) as usize;
                    copy_tile_k_nvfp4_async(
                        ks,
                        ks_sc,
                        &mut sk,
                        &mut sk_sc,
                        r,
                        s_lo,
                        s_hi,
                        kvh,
                        u,
                        first_stage * tile_k16,
                        first_stage * tile_ksc,
                        units,
                        kv_row_k16,
                        head_k16,
                        stride_k16,
                        kv_row_sc4,
                        head_sc4,
                    );
                    copy_tile_vt_nvfp4_async(
                        vs,
                        vs_sc,
                        &mut sv,
                        &mut sv_sc,
                        r,
                        s_lo,
                        kvh,
                        u,
                        first_stage * tile_v16,
                        first_stage * tile_vsc,
                        units,
                        kv_heads,
                        head_dim,
                        stride_v16,
                    );
                    barrier.commit_copy_async();
                    barrier.arrive();

                    let far_hi =
                        far_tile_end(q_first, bq, nq, q_lo, k0, s_lo, s_hi, eff, window, NK_QUANT);
                    let mut t = s_lo;
                    // --- Loop A: far unmasked interior (no rel-bias / mask) ---
                    while t < far_hi {
                        let next = t + comptime!(NK_QUANT as u32);
                        let stage = (bphase & 1u32) as usize;
                        let stage_k = stage * tile_k16;
                        let stage_ksc = stage * tile_ksc;
                        let stage_v = stage * tile_v16;
                        let stage_vsc = stage * tile_vsc;
                        barrier.wait_parity(bphase & 1u32);
                        bphase += 1u32;

                        let next_stage = (bphase & 1u32) as usize;
                        if next < s_hi {
                            copy_tile_k_nvfp4_async(
                                ks,
                                ks_sc,
                                &mut sk,
                                &mut sk_sc,
                                r,
                                next,
                                s_hi,
                                kvh,
                                u,
                                next_stage * tile_k16,
                                next_stage * tile_ksc,
                                units,
                                kv_row_k16,
                                head_k16,
                                stride_k16,
                                kv_row_sc4,
                                head_sc4,
                            );
                            copy_tile_vt_nvfp4_async(
                                vs,
                                vs_sc,
                                &mut sv,
                                &mut sv_sc,
                                r,
                                next,
                                kvh,
                                u,
                                next_stage * tile_v16,
                                next_stage * tile_vsc,
                                units,
                                kv_heads,
                                head_dim,
                                stride_v16,
                            );
                        }
                        barrier.commit_copy_async();

                        #[unroll]
                        for idx in 0..comptime!(key_tiles * vc_c) {
                            sacc[idx] = Vector::<f32, N>::cast_from(0.0f32);
                        }
                        #[unroll]
                        for kk in 0..k_steps {
                            let mut a = Array::<Vector<e2m1x2, Const<4>>>::new(4usize);
                            #[unroll]
                            for i in 0..4usize {
                                a[i] = qf[kk * 4usize + i];
                            }
                            let sa_raw = q_sc[kk];
                            let mut sa = Vector::<e4m3, NS>::empty();
                            #[unroll]
                            for s_i in 0..4usize {
                                sa[s_i] = sa_raw[s_i];
                            }
                            #[unroll]
                            for nt2 in 0..key_tile_pairs {
                                let at = stage_k
                                    + nt2 * comptime!(16 * stride_k16)
                                    + kk * 2usize
                                    + k_lane;
                                let quad = def_fp4.load_matrix::<_, Const<4>>(
                                    &sk.slice(at, at + 1usize),
                                    MatrixIdent::B,
                                    4usize,
                                    false,
                                );
                                #[unroll]
                                for h in 0..2usize {
                                    let nt = nt2 * 2usize + h;
                                    let mut b = Array::<Vector<e2m1x2, Const<4>>>::new(2usize);
                                    b[0usize] = quad[h * 2usize];
                                    b[1usize] = quad[h * 2usize + 1usize];
                                    let sb_raw =
                                        sk_sc[stage_ksc + (nt * 8usize + sib) * head_sc4 + kk];
                                    let mut sb = Vector::<e4m3, NS>::empty();
                                    #[unroll]
                                    for s_i in 0..4usize {
                                        sb[s_i] = sb_raw[s_i];
                                    }
                                    let mut c = Array::<Vector<f32, N>>::new(vc_c);
                                    c[0usize] = sacc[nt * vc_c];
                                    c[1usize] = sacc[nt * vc_c + 1usize];
                                    let d = def_fp4.execute_scaled(&a, &b, &c, sa, sb);
                                    sacc[nt * vc_c] = d[0usize];
                                    sacc[nt * vc_c + 1usize] = d[1usize];
                                }
                            }
                        }

                        softmax_nvfp4_far(
                            &mut sacc, &mut m, &mut l, &mut of, scaling0, scaling1, key_tiles,
                            dim_tiles,
                        );

                        pv_nvfp4_mma(
                            &sacc,
                            &sv,
                            &sv_sc,
                            &mut of,
                            stage_v,
                            stage_vsc,
                            v_lane,
                            sib,
                            lane,
                            stride_v16,
                            dim_tile_pairs,
                        );
                        barrier.arrive();

                        t = next;
                    }
                    // --- Loop B: near / causal / boundary tail tiles ---------
                    while t < s_hi {
                        let next = t + comptime!(NK_QUANT as u32);
                        let stage = (bphase & 1u32) as usize;
                        let stage_k = stage * tile_k16;
                        let stage_ksc = stage * tile_ksc;
                        let stage_v = stage * tile_v16;
                        let stage_vsc = stage * tile_vsc;
                        barrier.wait_parity(bphase & 1u32);
                        bphase += 1u32;

                        let next_stage = (bphase & 1u32) as usize;
                        if next < s_hi {
                            copy_tile_k_nvfp4_async(
                                ks,
                                ks_sc,
                                &mut sk,
                                &mut sk_sc,
                                r,
                                next,
                                s_hi,
                                kvh,
                                u,
                                next_stage * tile_k16,
                                next_stage * tile_ksc,
                                units,
                                kv_row_k16,
                                head_k16,
                                stride_k16,
                                kv_row_sc4,
                                head_sc4,
                            );
                            copy_tile_vt_nvfp4_async(
                                vs,
                                vs_sc,
                                &mut sv,
                                &mut sv_sc,
                                r,
                                next,
                                kvh,
                                u,
                                next_stage * tile_v16,
                                next_stage * tile_vsc,
                                units,
                                kv_heads,
                                head_dim,
                                stride_v16,
                            );
                        }
                        barrier.commit_copy_async();

                        // --- S = Q K^T via NVFP4 m16n8k64 --------------------
                        #[unroll]
                        for idx in 0..comptime!(key_tiles * vc_c) {
                            sacc[idx] = Vector::<f32, N>::cast_from(0.0f32);
                        }
                        #[unroll]
                        for kk in 0..k_steps {
                            let mut a = Array::<Vector<e2m1x2, Const<4>>>::new(4usize);
                            #[unroll]
                            for i in 0..4usize {
                                a[i] = qf[kk * 4usize + i];
                            }
                            let sa_raw = q_sc[kk];
                            let mut sa = Vector::<e4m3, NS>::empty();
                            #[unroll]
                            for s_i in 0..4usize {
                                sa[s_i] = sa_raw[s_i];
                            }
                            #[unroll]
                            for nt2 in 0..key_tile_pairs {
                                let at = stage_k
                                    + nt2 * comptime!(16 * stride_k16)
                                    + kk * 2usize
                                    + k_lane;
                                let quad = def_fp4.load_matrix::<_, Const<4>>(
                                    &sk.slice(at, at + 1usize),
                                    MatrixIdent::B,
                                    4usize,
                                    false,
                                );
                                #[unroll]
                                for h in 0..2usize {
                                    let nt = nt2 * 2usize + h;
                                    let mut b = Array::<Vector<e2m1x2, Const<4>>>::new(2usize);
                                    b[0usize] = quad[h * 2usize];
                                    b[1usize] = quad[h * 2usize + 1usize];
                                    let sb_raw =
                                        sk_sc[stage_ksc + (nt * 8usize + sib) * head_sc4 + kk];
                                    let mut sb = Vector::<e4m3, NS>::empty();
                                    #[unroll]
                                    for s_i in 0..4usize {
                                        sb[s_i] = sb_raw[s_i];
                                    }
                                    let mut c = Array::<Vector<f32, N>>::new(vc_c);
                                    c[0usize] = sacc[nt * vc_c];
                                    c[1usize] = sacc[nt * vc_c + 1usize];
                                    let d = def_fp4.execute_scaled(&a, &b, &c, sa, sb);
                                    sacc[nt * vc_c] = d[0usize];
                                    sacc[nt * vc_c + 1usize] = d[1usize];
                                }
                            }
                        }

                        // --- bias, masks and Sage3 2-level online softmax ----
                        softmax_nvfp4_tile(
                            &mut sacc,
                            &mut m,
                            &mut l,
                            &mut of,
                            rel_state,
                            rel_w,
                            scaling0,
                            scaling1,
                            q0,
                            qp,
                            nq,
                            q_first,
                            bq,
                            q_lo,
                            q_hi,
                            k0,
                            t,
                            s_hi,
                            eff,
                            window,
                            head,
                            lane,
                            heads,
                            rel_k_steps,
                            rel_v2,
                            key_tiles,
                            dim_tiles,
                            has_rel,
                        );

                        // --- O += P_scaled @ V directly via OMMA.SF.16864 ----
                        pv_nvfp4_mma(
                            &sacc,
                            &sv,
                            &sv_sc,
                            &mut of,
                            stage_v,
                            stage_vsc,
                            v_lane,
                            sib,
                            lane,
                            stride_v16,
                            dim_tile_pairs,
                        );
                        barrier.arrive();

                        t = next;
                    }
                    barrier.wait_parity(bphase & 1u32);
                    bphase += 1u32;
                }
                r += 1u32;
            }
        }

        write_epilogue(
            &of,
            &m,
            &l,
            sinks,
            gate,
            po,
            po_bf16,
            pml,
            f32::new(P_NVFP4_INV_SCALE),
            nq,
            qp,
            sp,
            head,
            lane,
            finalize,
            fuse_gate,
            gate_stride_pairs,
            gate_off_pairs,
            heads,
            head_dim,
            head_pairs,
            dim_tiles,
        );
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
    let min_keys = if kv == KvElem::Bf16 {
        min_keys_per_split
    } else {
        min_keys_per_split.max(NK_QUANT)
    };
    let slots = plan_slots_with(
        max_span,
        q_tiles,
        kv_heads,
        q_elems,
        target_cubes,
        min_keys,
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

    let packed = matches!(kv, KvElem::Nvfp4 | KvElem::Nvfp4Vt);
    if kv == KvElem::Fp8E4m3 {
        assert!(
            head_dim.is_multiple_of(32),
            "FP8 attend_mma requires head_dim % 32 == 0, got {head_dim}"
        );
    } else if kv == KvElem::Nvfp4Vt {
        assert!(
            head_dim.is_multiple_of(64),
            "NVFP4 V^T attend_mma requires head_dim % 64 == 0, got {head_dim}"
        );
    } else if kv == KvElem::Nvfp4 {
        panic!("attend_mma requires KvElem::Nvfp4Vt (token-block-16 V^T) for NVFP4 KV");
    }
    for (b, batch) in batches.iter().enumerate() {
        let n_runs = batch.len();
        let cap = batch_cap(n_runs);
        let mut k0s = SequenceArg::new();
        let mut khis = SequenceArg::new();
        for idx in 0..cap {
            let run = if idx < n_runs { batch[idx] } else { batch[0] };
            assert!(
                run.k_scales.is_some() == packed && run.v_scales.is_some() == packed,
                "attend_mma scale-handle presence must match KvElem::{kv:?}"
            );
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
        match kv {
            KvElem::Bf16 => {
                let mut ks = SequenceArg::new();
                let mut vs_arg = SequenceArg::new();
                for idx in 0..cap {
                    let run = if idx < n_runs { batch[idx] } else { batch[0] };
                    let kv_elems = run.rows * kv_heads * head_dim;
                    unsafe {
                        ks.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 8));
                        vs_arg.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 8));
                    }
                }
                unsafe {
                    attend_mma_kernel::launch_unchecked::<G, R>(
                        client,
                        count.clone(),
                        dim,
                        vs,
                        ArrayArg::from_raw_parts(q.clone(), q_elems),
                        ks,
                        vs_arg,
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
                    )
                };
            }
            KvElem::Fp8E4m3 => {
                let mut ks_fp8 = SequenceArg::new();
                let mut vs_fp8 = SequenceArg::new();
                for idx in 0..cap {
                    let run = if idx < n_runs { batch[idx] } else { batch[0] };
                    let kv_elems = run.rows * kv_heads * head_dim;
                    unsafe {
                        ks_fp8.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 16));
                        vs_fp8.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 16));
                    }
                }
                unsafe {
                    attend_mma_fp8_kernel::launch_unchecked::<G, R>(
                        client,
                        count.clone(),
                        dim,
                        vs,
                        ArrayArg::from_raw_parts(q.clone(), q_elems),
                        ks_fp8,
                        vs_fp8,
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
                        eff > 0,
                    )
                };
            }
            KvElem::Nvfp4Vt => {
                let mut ks_fp4 = SequenceArg::new();
                let mut ks_sc = SequenceArg::new();
                let mut vs_fp4 = SequenceArg::new();
                let mut vs_sc = SequenceArg::new();
                for idx in 0..cap {
                    let run = if idx < n_runs { batch[idx] } else { batch[0] };
                    assert!(
                        run.rows.is_multiple_of(64),
                        "attend_mma Nvfp4Vt requires run.rows ({}) divisible by 64",
                        run.rows
                    );
                    let kv_elems = run.rows * kv_heads * head_dim;
                    unsafe {
                        ks_fp4.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 32));
                        ks_sc.push(ArrayArg::from_raw_parts(
                            run.k_scales.unwrap().clone(),
                            kv_elems / 64,
                        ));
                        vs_fp4.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 32));
                        vs_sc.push(ArrayArg::from_raw_parts(
                            run.v_scales.unwrap().clone(),
                            kv_elems / 64,
                        ));
                    }
                }
                unsafe {
                    attend_mma_nvfp4_kernel::launch_unchecked::<G, R>(
                        client,
                        count.clone(),
                        dim,
                        vs,
                        ArrayArg::from_raw_parts(q.clone(), q_elems),
                        ks_fp4,
                        ks_sc,
                        vs_fp4,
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
                        eff > 0,
                    )
                };
            }
            KvElem::Nvfp4 => {
                panic!("attend_mma requires KvElem::Nvfp4Vt (token-block-16 V^T) for NVFP4 KV")
            }
            KvElem::F32 => panic!("attend_mma does not accept F32 KV"),
        }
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

    #[test]
    #[ignore = "requires an explicitly reserved CUDA device; Mini 32K/64K prefill quant KV bench"]
    fn bench_attend_mma_quant_64k() {
        use cubecl::cuda::CudaRuntime;
        use std::time::Instant;

        let client = <CudaRuntime as Runtime>::client(&Default::default());
        let heads = 24usize;
        let kv_heads = 8usize;
        let head_dim = 128usize;
        let nq = 4096usize;
        let eff = 512usize;
        let d_rel_pad = 16usize;
        let kv_row = kv_heads * head_dim;
        let scale = (head_dim as f32).powf(-0.5);

        let fill_f32 = |n: usize, step: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i as f32 * step).sin() * 1.3) + ((i as f32 * 0.017).cos() * 0.4)))
                .collect()
        };
        let q_bf: Vec<bf16> = fill_f32(nq * heads * head_dim, 0.13)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let rel_state_bf: Vec<bf16> = fill_f32(nq * heads * d_rel_pad, 0.21)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let rel_w_bf: Vec<bf16> = fill_f32(eff * d_rel_pad, 0.11)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let sinks = fill_f32(nq * heads, 0.5);

        let qh = client.create_from_slice(bf16::as_bytes(&q_bf));
        let rsh = client.create_from_slice(bf16::as_bytes(&rel_state_bf));
        let rwh = client.create_from_slice(bf16::as_bytes(&rel_w_bf));
        let sh = client.create_from_slice(f32::as_bytes(&sinks));

        let k_f32 = fill_f32(1024 * kv_row, 0.07);
        let v_f32 = fill_f32(1024 * kv_row, 0.19);
        let k_bf: Vec<bf16> = k_f32.iter().map(|&x| bf16::from_f32(x)).collect();
        let v_bf: Vec<bf16> = v_f32.iter().map(|&x| bf16::from_f32(x)).collect();
        let k_fp8: Vec<e4m3> = k_f32.iter().map(|&x| e4m3::from_f32(x)).collect();
        let v_fp8: Vec<e4m3> = v_f32.iter().map(|&x| e4m3::from_f32(x)).collect();

        let k_bf_h = client.create_from_slice(bf16::as_bytes(&k_bf));
        let v_bf_h = client.create_from_slice(bf16::as_bytes(&v_bf));
        let (k_nv_h, ks_nv_h) =
            crate::models::inkling::fp4quant::quantize_nvfp4_bf16(&client, &k_bf_h, 1024, kv_row);
        let (v_nv_h, vs_nv_h) =
            crate::models::inkling::fp4quant::quantize_nvfp4_bf16(&client, &v_bf_h, 1024, kv_row);
        let k_nv_bytes = client.read_one(k_nv_h).expect("read");
        let ks_nv_bytes = client.read_one(ks_nv_h).expect("read");
        let v_nv_bytes = client.read_one(v_nv_h).expect("read");
        let vs_nv_bytes = client.read_one(vs_nv_h).expect("read");

        for &(prior, iters) in &[(28672usize, 6usize), (61440usize, 4usize)] {
            let total = prior + nq;
            let pages = total.div_ceil(1024);
            eprintln!(
                "=== attend_mma prefill bench: nq={nq} prior={prior} total={total} ({pages} pages) ==="
            );
            // BF16
            {
                let mut held = Vec::with_capacity(pages);
                for p in 0..pages {
                    held.push((
                        client.create_from_slice(bf16::as_bytes(&k_bf)),
                        client.create_from_slice(bf16::as_bytes(&v_bf)),
                        p * 1024,
                    ));
                }
                let runs: Vec<KeyRun<'_>> = held
                    .iter()
                    .map(|(k, v, base)| KeyRun {
                        k,
                        v,
                        k_scales: None,
                        v_scales: None,
                        rows: 1024,
                        base: *base,
                        lo: 0,
                        hi: 1024,
                        row0: 0,
                    })
                    .collect();
                for _ in 0..2 {
                    let _ = attend_mma_launch_kv(
                        &client,
                        &qh,
                        &runs,
                        KvElem::Bf16,
                        &rsh,
                        &rwh,
                        eff,
                        d_rel_pad,
                        &sh,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        None,
                        scale,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = attend_mma_launch_kv(
                        &client,
                        &qh,
                        &runs,
                        KvElem::Bf16,
                        &rsh,
                        &rwh,
                        eff,
                        d_rel_pad,
                        &sh,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        None,
                        scale,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                eprintln!(
                    "  BF16 : {:7.2} ms/visit ({:6.1} ms x8 visits)",
                    ms,
                    ms * 8.0
                );
            }
            // FP8
            {
                let mut held = Vec::with_capacity(pages);
                for p in 0..pages {
                    held.push((
                        client.create_from_slice(e4m3::as_bytes(&k_fp8)),
                        client.create_from_slice(e4m3::as_bytes(&v_fp8)),
                        p * 1024,
                    ));
                }
                let runs: Vec<KeyRun<'_>> = held
                    .iter()
                    .map(|(k, v, base)| KeyRun {
                        k,
                        v,
                        k_scales: None,
                        v_scales: None,
                        rows: 1024,
                        base: *base,
                        lo: 0,
                        hi: 1024,
                        row0: 0,
                    })
                    .collect();
                for _ in 0..2 {
                    let _ = attend_mma_launch_kv(
                        &client,
                        &qh,
                        &runs,
                        KvElem::Fp8E4m3,
                        &rsh,
                        &rwh,
                        eff,
                        d_rel_pad,
                        &sh,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        None,
                        scale,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = attend_mma_launch_kv(
                        &client,
                        &qh,
                        &runs,
                        KvElem::Fp8E4m3,
                        &rsh,
                        &rwh,
                        eff,
                        d_rel_pad,
                        &sh,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        None,
                        scale,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                eprintln!(
                    "  FP8  : {:7.2} ms/visit ({:6.1} ms x8 visits)",
                    ms,
                    ms * 8.0
                );
            }
            // NVFP4
            {
                let mut held = Vec::with_capacity(pages);
                for p in 0..pages {
                    held.push((
                        client.create_from_slice(&k_nv_bytes),
                        client.create_from_slice(&ks_nv_bytes),
                        client.create_from_slice(&v_nv_bytes),
                        client.create_from_slice(&vs_nv_bytes),
                        p * 1024,
                    ));
                }
                let runs: Vec<KeyRun<'_>> = held
                    .iter()
                    .map(|(kc, ks, vc, vs, base)| KeyRun {
                        k: kc,
                        v: vc,
                        k_scales: Some(ks),
                        v_scales: Some(vs),
                        rows: 1024,
                        base: *base,
                        lo: 0,
                        hi: 1024,
                        row0: 0,
                    })
                    .collect();
                for _ in 0..2 {
                    let _ = attend_mma_launch_kv(
                        &client,
                        &qh,
                        &runs,
                        KvElem::Nvfp4Vt,
                        &rsh,
                        &rwh,
                        eff,
                        d_rel_pad,
                        &sh,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        None,
                        scale,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = attend_mma_launch_kv(
                        &client,
                        &qh,
                        &runs,
                        KvElem::Nvfp4Vt,
                        &rsh,
                        &rwh,
                        eff,
                        d_rel_pad,
                        &sh,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        None,
                        scale,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                eprintln!(
                    "  NVFP4: {:7.2} ms/visit ({:6.1} ms x8 visits)",
                    ms,
                    ms * 8.0
                );
            }
        }
    }
}
