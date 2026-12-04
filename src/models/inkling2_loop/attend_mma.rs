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
    ir::{FastMath, MatrixIdent},
    prelude::barrier::{Barrier, copy_async_checked},
    prelude::*,
    server::Handle,
};
use half::bf16;

use crate::models::inkling::flash::{self, KeyRun, NEG_INF, PLANE};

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

/// Whether inline relative-bias projection covers `d_rel_pad`.
pub fn applies_rel(d_rel_pad: usize) -> bool {
    d_rel_pad > 0 && d_rel_pad.is_multiple_of(8) && d_rel_pad <= MAX_D_REL_PAD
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

#[cube(launch_unchecked, fast_math = FastMath::ReducedPrecision | FastMath::NotNaN | FastMath::NotInf)]
#[allow(clippy::too_many_arguments)]
fn attend_mma_kernel<N: Size>(
    q: &Array<Vector<bf16, N>>,
    ks: &Sequence<Array<Vector<bf16, Const<8>>>>,
    vs: &Sequence<Array<Vector<bf16, Const<8>>>>,
    k0s: &Sequence<u32>,
    khis: &Sequence<u32>,
    rel_state: &Array<Vector<bf16, Const<8>>>,
    rel_w: &Array<Vector<bf16, Const<8>>>,
    sinks: &Array<f32>,
    po: &mut Array<Vector<f32, N>>,
    pml: &mut Array<f32>,
    scaling: f32,
    nq: u32,
    q0: u32,
    n_runs: u32,
    eff: u32,
    window: u32,
    carry: u32,
    finalize: u32,
    splits: u32,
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
    let d_rel_v8 = comptime!(d_rel_pad / 8);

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
    for rr in 0..ks.len() {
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
                for rr in 0..ks.len() {
                    if r == rr as u32 {
                        k0 = *k0s.index(rr);
                        khi = *khis.index(rr);
                    }
                }
                let (s_lo, s_hi) = run_split_bounds(q_lo, q_hi, k0, khi, window, splits, sp);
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
                        let stage = (bphase & 1u32) as usize;
                        let stage_base = stage * tile_v8;
                        barrier.wait_parity(bphase & 1u32);
                        bphase += 1u32;

                        let next = t + comptime!(NK as u32);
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
                        let full_tile = !near && interior;
                        let interior_near = near && interior && q_hi < k0 + t + eff;

                        if full_tile {
                            // Interior unmasked, no-bias fast path (dominant at long context).
                            let scale_v = Vector::<f32, N>::cast_from(scaling);
                            #[unroll]
                            for i in 0..vc_c {
                                let mut tile_max = f32::new(NEG_INF);
                                #[unroll]
                                for nt in 0..key_tiles {
                                    let sv = sacc[nt * vc_c + i] * scale_v;
                                    sacc[nt * vc_c + i] = sv;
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
                        } else if interior_near {
                            // Interior unmasked, all-in-range relative bias fast path (dominant in sliding layers).
                            #[unroll]
                            for i in 0..vc_c {
                                let (row, col) = def.position_of_nth(
                                    lane,
                                    (i * vs_c) as u32,
                                    MatrixIdent::Accumulator,
                                );
                                let qrow = qp + row;
                                let q_abs = q0 + qrow;

                                let mut rs_f32 = Array::<Vector<f32, Const<4>>>::new(comptime!(
                                    d_rel_v8 * 2usize
                                ));
                                let rbase = (qrow as usize * heads + head) * d_rel_v8;
                                #[unroll]
                                for p in 0..d_rel_v8 {
                                    let rv = rel_state[rbase + p];
                                    let mut r0 = Vector::<f32, Const<4>>::empty();
                                    let mut r1 = Vector::<f32, Const<4>>::empty();
                                    #[unroll]
                                    for c in 0..4usize {
                                        r0[c] = f32::cast_from(rv[c]);
                                        r1[c] = f32::cast_from(rv[c + 4usize]);
                                    }
                                    rs_f32[p * 2usize] = r0;
                                    rs_f32[p * 2usize + 1usize] = r1;
                                }

                                let mut tile_max = f32::new(NEG_INF);
                                #[unroll]
                                for nt in 0..key_tiles {
                                    let mut sv = sacc[nt * vc_c + i];
                                    #[unroll]
                                    for e in 0..vs_c {
                                        let key_abs = k0 + t + (nt * 8usize + e) as u32 + col;
                                        let wbase = (q_abs - key_abs) as usize * d_rel_v8;
                                        let mut bacc = Vector::<f32, Const<4>>::cast_from(0.0f32);
                                        #[unroll]
                                        for p in 0..d_rel_v8 {
                                            let wv = rel_w[wbase + p];
                                            let mut w0 = Vector::<f32, Const<4>>::empty();
                                            let mut w1 = Vector::<f32, Const<4>>::empty();
                                            #[unroll]
                                            for c in 0..4usize {
                                                w0[c] = f32::cast_from(wv[c]);
                                                w1[c] = f32::cast_from(wv[c + 4usize]);
                                            }
                                            bacc += rs_f32[p * 2usize] * w0;
                                            bacc += rs_f32[p * 2usize + 1usize] * w1;
                                        }
                                        let bias = (bacc[0usize] + bacc[1usize])
                                            + (bacc[2usize] + bacc[3usize]);
                                        let s = sv[e] * scaling + bias;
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
                            #[unroll]
                            for i in 0..vc_c {
                                let (row, col) = def.position_of_nth(
                                    lane,
                                    (i * vs_c) as u32,
                                    MatrixIdent::Accumulator,
                                );
                                let qrow = qp + row;
                                let q_abs = q0 + qrow;

                                // Load and widen this row's relative state once across its 16 keys.
                                let mut rs_f32 = Array::<Vector<f32, Const<4>>>::new(comptime!(
                                    d_rel_v8 * 2usize
                                ));
                                if near && qrow < nq {
                                    let rbase = (qrow as usize * heads + head) * d_rel_v8;
                                    #[unroll]
                                    for p in 0..d_rel_v8 {
                                        let rv = rel_state[rbase + p];
                                        let mut r0 = Vector::<f32, Const<4>>::empty();
                                        let mut r1 = Vector::<f32, Const<4>>::empty();
                                        #[unroll]
                                        for c in 0..4usize {
                                            r0[c] = f32::cast_from(rv[c]);
                                            r1[c] = f32::cast_from(rv[c + 4usize]);
                                        }
                                        rs_f32[p * 2usize] = r0;
                                        rs_f32[p * 2usize + 1usize] = r1;
                                    }
                                }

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
                                        let mut s = sv[e] * scaling;
                                        if vis {
                                            if near && q_abs - key_abs < eff {
                                                let wbase = (q_abs - key_abs) as usize * d_rel_v8;
                                                let mut bacc =
                                                    Vector::<f32, Const<4>>::cast_from(0.0f32);
                                                #[unroll]
                                                for p in 0..d_rel_v8 {
                                                    let wv = rel_w[wbase + p];
                                                    let mut w0 = Vector::<f32, Const<4>>::empty();
                                                    let mut w1 = Vector::<f32, Const<4>>::empty();
                                                    #[unroll]
                                                    for c in 0..4usize {
                                                        w0[c] = f32::cast_from(wv[c]);
                                                        w1[c] = f32::cast_from(wv[c + 4usize]);
                                                    }
                                                    bacc += rs_f32[p * 2usize] * w0;
                                                    bacc += rs_f32[p * 2usize + 1usize] * w1;
                                                }
                                                s += (bacc[0usize] + bacc[1usize])
                                                    + (bacc[2usize] + bacc[3usize]);
                                            }
                                        } else {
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
                    #[unroll]
                    for dt in 0..dim_tiles {
                        po[((base + (dt * 8usize) as u32 + col) / 2u32) as usize] =
                            of[dt * vc_c + i] * scale_o;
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
    attend_mma_launch_with(
        client,
        q,
        runs,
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
        TARGET_MMA_CUBES,
        MIN_MMA_KEYS_PER_SPLIT,
        MAX_SPLIT_SCRATCH_BYTES,
    )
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
    let po_elems = slots * q_elems;
    let pml_elems = if single_direct {
        2
    } else {
        slots * nq * heads * 2
    };
    let po = client.empty(po_elems * core::mem::size_of::<f32>());
    let pml = client.empty(pml_elems * core::mem::size_of::<f32>());
    let dim = CubeDim::new_1d((heads / kv_heads * QB) as u32 * PLANE);
    let count = CubeCount::Static(q_tiles as u32, kv_heads as u32, slots as u32);

    for (b, batch) in batches.iter().enumerate() {
        let n_runs = batch.len();
        let cap = batch_cap(n_runs);
        let mut ks = SequenceArg::new();
        let mut vs_arg = SequenceArg::new();
        let mut k0s = SequenceArg::new();
        let mut khis = SequenceArg::new();
        for idx in 0..cap {
            if idx < n_runs {
                let run = batch[idx];
                let kv_elems = run.rows * kv_heads * head_dim;
                unsafe {
                    ks.push(ArrayArg::from_raw_parts(run.k.clone(), kv_elems / 8));
                    vs_arg.push(ArrayArg::from_raw_parts(run.v.clone(), kv_elems / 8));
                }
                k0s.push(run.base as u32);
                khis.push(run.hi as u32);
            } else {
                let pad = batch[0];
                let kv_elems = pad.rows * kv_heads * head_dim;
                unsafe {
                    ks.push(ArrayArg::from_raw_parts(pad.k.clone(), kv_elems / 8));
                    vs_arg.push(ArrayArg::from_raw_parts(pad.v.clone(), kv_elems / 8));
                }
                k0s.push(0u32);
                khis.push(0u32);
            }
        }
        let carry = (b > 0) as u32;
        let finalize = (slots == 1 && b + 1 == batches.len()) as u32;
        unsafe {
            attend_mma_kernel::launch_unchecked::<R>(
                client,
                count.clone(),
                dim,
                vs,
                ArrayArg::from_raw_parts(q.clone(), q_elems),
                ks,
                vs_arg,
                k0s,
                khis,
                ArrayArg::from_raw_parts(rel_state.clone(), rel_state_elems / 8),
                ArrayArg::from_raw_parts(rel_w.clone(), rel_w_elems / 8),
                ArrayArg::from_raw_parts(sinks.clone(), nq * heads),
                ArrayArg::from_raw_parts(po.clone(), po_elems),
                ArrayArg::from_raw_parts(pml.clone(), pml_elems),
                scaling,
                nq as u32,
                q0 as u32,
                n_runs as u32,
                eff as u32,
                window.unwrap_or(0) as u32,
                carry,
                finalize,
                slots as u32,
                heads,
                kv_heads,
                head_dim,
                d_rel_pad,
            )
        };
    }

    if slots == 1 {
        return po;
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
    out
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
