//! Routed-expert FFN on the native BF16 tensor-core path.
//!
//! Inkling-Small is mixed precision: 41 of its 42 layers carry NVFP4 experts and
//! layer 2 carries plain BF16 ones — `w13_weight` `[256, 4096, 4096]` and
//! `w2_weight` `[256, 4096, 2048]`, 12.9 GiB, with no `.scale` sidecar because
//! nothing quantised them. The authors left an early, sensitive layer
//! unquantised; the runtime's job is to run it AS BF16, not to re-quantise it
//! and not to widen it.
//!
//! This is [`super::fp4gemm::fp4_linear`] minus the block-scale plumbing.
//! Everything structural is the same — one plane per `(m_tile, n_tile)`, the
//! weights streamed once out of global memory, the activation re-read per plane
//! out of L2, the accumulation in the MMA's own f32 accumulator — and the two
//! differences are both consequences of the format:
//!
//! * [`cmma::MmaDefinition::new`] instead of `new_scaled`, because BF16 carries
//!   no scales. Same type, same `execute` protocol, different constructor.
//! * `m16n8k16` instead of `m16n8k64`: the k of one instruction is a property of
//!   the operand width, and 16 bits per element buys a quarter of the k that 4
//!   bits did.
//!
//! ## f32 accumulation is not widening
//!
//! `mma.sync…bf16` has no BF16-accumulator form: the instruction multiplies
//! BF16 by BF16 and accumulates into f32, and f32 is its OWN output type. The
//! weight is never materialised wider than it is stored — the bytes go from the
//! checkpoint's mapping into A/B registers as `bf16`. What the f32 lane this
//! replaces did, and what the standing spec forbids, is something else: it read
//! the stored BF16 and wrote 604 MB of f32 per token to hold weights the
//! checkpoint keeps in 151 MB.
//!
//! ## The activation is BF16 too
//!
//! For the same reason the NVFP4 lane's activation is E2M1: the instruction
//! takes the same type for both operands. Here that costs nothing to justify —
//! the reference implementation runs the whole model in BF16, so a BF16
//! activation is what `transformers` multiplies as well. The cast is
//! [`to_bf16`], on the DEVICE, so its rounding is the hardware's
//! round-to-nearest-even and matches `torch.Tensor.to(torch.bfloat16)` rather
//! than a hand-rolled host twin of it.

use cubecl::ir::MatrixIdent;
use cubecl::prelude::*;
use cubecl::server::Handle;
use half::bf16;

/// Rows of one MMA tile — the M granularity everything here is padded to.
pub const MTILE: usize = 16;
/// Columns of one MMA tile.
pub const NTILE: usize = 8;
/// K covered by one `m16n8k16` instruction.
///
/// A quarter of the NVFP4 lane's, and for the same reason its operands are a
/// quarter the width: one `.b32` register holds two BF16 where it held eight
/// E2M1 codes.
pub const KTILE: usize = 16;

/// `out = a @ b^T`, with `a` and `b` both BF16.
///
/// `a` is `[m_pad, k]` and `b` is `[n, k]`, i.e. the checkpoint's own
/// `[out, in]` orientation, which is already the column-major B the instruction
/// wants. `out` is `[m_pad, n]` f32 — the accumulator's type, read out as it
/// stands.
#[cube(launch)]
pub fn bf16_linear<AB: Scalar, NA: Size, NC: Size>(
    a: &Array<Vector<AB, NA>>,
    b: &Array<Vector<AB, NA>>,
    out: &mut Array<Vector<f32, NC>>,
    #[comptime] size_k: usize,
    #[comptime] size_n: usize,
) {
    let def = cmma::MmaDefinition::<AB, AB, f32>::new(MTILE, NTILE, KTILE);
    let lane = UNIT_POS_PLANE;
    // 1 for BF16. Kept in the index arithmetic anyway so this reads as the same
    // kernel as the packed one rather than a second dialect of it.
    let pack = AB::packing_factor();

    let n_tile = CUBE_POS_X as usize;
    let m_tile = CUBE_POS_Y as usize;
    let n_base = n_tile * NTILE;
    let m_base = m_tile * MTILE;

    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    let mut reg_a = Array::<Vector<AB, NA>>::new(vc_a);
    let mut reg_b = Array::<Vector<AB, NA>>::new(vc_b);
    let mut acc = Array::<Vector<f32, NC>>::new(vc_c);
    #[unroll]
    for i in 0..vc_c {
        acc[i] = Vector::<f32, NC>::cast_from(0.0f32);
    }

    let a_vpr = size_k / a.vector_size();
    let b_vpr = size_k / b.vector_size();
    let k_tiles = comptime!(size_k / KTILE);

    for t in 0..k_tiles {
        let kbase = t * KTILE;
        #[unroll]
        for i in 0..vc_a {
            let (row, col) = def.position_of_nth(lane, (i * vs_a * pack) as u32, MatrixIdent::A);
            let gr = row as usize + m_base;
            let gc = col as usize + kbase;
            reg_a[i] = a[gr * a_vpr + gc / a.vector_size()];
        }
        #[unroll]
        for i in 0..vc_b {
            // B is column-major w.r.t. the tile: `col` indexes n, `row` indexes
            // k, and the checkpoint's `[out, in]` rows are exactly that.
            let (row, col) = def.position_of_nth(lane, (i * vs_b * pack) as u32, MatrixIdent::B);
            let gr = col as usize + n_base;
            let gc = row as usize + kbase;
            reg_b[i] = b[gr * b_vpr + gc / b.vector_size()];
        }

        let d = def.execute(&reg_a, &reg_b, &acc);
        #[unroll]
        for i in 0..vc_c {
            acc[i] = d[i];
        }
    }

    #[unroll]
    for i in 0..vc_c {
        let (row, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
        let gr = row as usize + m_base;
        let gc = col as usize + n_base;
        out[(gr * size_n + gc) / out.vector_size()] = acc[i];
    }
}

/// Round an f32 buffer to BF16, elementwise, on the device.
///
/// The residual stream is f32 on the host, the MMA takes BF16 on both operands,
/// and this is the one place that difference is paid. Deliberately a device
/// kernel and not a host loop: `bf16::cast_from` lowers to the hardware's
/// `cvt.rn.bf16.f32`, which is round-to-nearest-even — the same rounding
/// `torch.Tensor.to(torch.bfloat16)` performs, so the oracle and the lane agree
/// on the operand BITS and every remaining difference is the accumulation's.
/// `n_in` is how much of `y` `x` actually covers; the rest is the MMA's M
/// padding and is written as zero. The lane this replaces built the padded f32
/// buffer first — `Tensor::cat(x, Tensor::zeros(…))`, an allocation and two
/// scatters — and then cast the whole thing. A decode step feeds one token
/// against a sixteen-row tile, so that was fifteen rows of zeros materialised
/// in f32, cast to BF16, and multiplied, 127 times a token. The cast was
/// already visiting every element; it may as well decide which ones exist.
#[cube(launch)]
pub fn to_bf16(x: &Array<f32>, y: &mut Array<bf16>, n_in: usize) {
    let idx = ABSOLUTE_POS as usize;
    if idx < y.len() {
        let mut v = f32::new(0.0f32);
        if idx < n_in {
            v = x[idx];
        }
        y[idx] = bf16::cast_from(v);
    }
}

/// A census of the hand lane, so "how much still goes through it" is a number.
///
/// Slots: 0 = launches, 1 = summed `m*k*n` MACs, 2 = launches reached via the
/// `align < MIN_TUNED_ALIGN` gate in [`bf16_gemm`], 3 = launches reached
/// because `INK_GEMM=hand mma` forced it.
pub static HAND: [core::sync::atomic::AtomicU64; 4] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 4];

/// Print the hand-lane census. Prints nothing when the lane never ran.
pub fn report_hand() {
    use core::sync::atomic::Ordering::Relaxed;
    let a: Vec<u64> = HAND.iter().map(|c| c.load(Relaxed)).collect();
    if a[0] == 0 {
        println!("  hand BF16 lane: 0 launches -- every plain-BF16 GEMM went to a tuned lane");
        return;
    }
    println!(
        "  hand BF16 lane: {} launches, {:.3} GMAC, {} via the alignment gate, {} forced",
        a[0],
        a[1] as f64 / 1e9,
        a[2],
        a[3]
    );
}

/// Launch [`bf16_linear`] for a `[m_pad, k] x [n, k]^T` product.
pub fn bf16_linear_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m_pad: usize,
    k: usize,
    n: usize,
) -> Handle {
    {
        use core::sync::atomic::Ordering::Relaxed;
        HAND[0].fetch_add(1, Relaxed);
        HAND[1].fetch_add((m_pad * k * n) as u64, Relaxed);
    }
    assert_eq!(
        m_pad % MTILE,
        0,
        "m_pad {m_pad} is not a multiple of {MTILE}"
    );
    assert_eq!(n % NTILE, 0, "n {n} is not a multiple of {NTILE}");
    assert_eq!(k % KTILE, 0, "k {k} is not a multiple of {KTILE}");

    let out = client.empty(m_pad * n * core::mem::size_of::<f32>());
    // One 32-bit register's worth of operand per vector, which is what
    // `contiguous_elements` reports for A and B and what the fragment layout
    // actually is: two BF16 per `.b32`.
    let vs = 32 / bf16::cube_type().size_bits();

    unsafe {
        bf16_linear::launch::<bf16, R>(
            client,
            CubeCount::Static((n / NTILE) as u32, (m_pad / MTILE) as u32, 1),
            CubeDim::new_1d(32),
            vs,
            2,
            ArrayArg::from_raw_parts(a.clone(), m_pad * k),
            ArrayArg::from_raw_parts(b.clone(), n * k),
            ArrayArg::from_raw_parts(out.clone(), m_pad * n),
            k,
            n,
        )
    };
    out
}

/// [`bf16_linear`] for ONE activation row (decode): one plane per 8 output
/// columns, the whole K in order as m16n8k16 MMAs into one f32 fragment, so
/// the stored row is byte-identical to row 0 of `bf16_linear` on that row
/// zero-padded to 16 (every MMA row here reads the single input row; MMA rows
/// never mix, and only row 0 is stored). Each step stages the 8 weight rows'
/// next 16*unroll elements through shared memory, so every warp load reads
/// one row's contiguous 128 bytes. Writes f32 `[n]`.
#[cube(launch_unchecked)]
pub fn bf16_linear_row<NA: Size, NC: Size>(
    a: &Array<Vector<bf16, NA>>,
    b: &Array<Vector<bf16, NA>>,
    out: &mut Array<f32>,
    #[comptime] size_k: usize,
    #[comptime] unroll: usize,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(MTILE, NTILE, KTILE);
    let lane = UNIT_POS_PLANE;
    let n_base = CUBE_POS_X as usize * NTILE;
    let vec = b.vector_size();
    // 4-byte elements per row per step, and a stride padded by 4 so a
    // fragment read's 8 rows x 4 lanes land on 32 distinct banks.
    let row = comptime!(KTILE * unroll / 2);
    let stride = comptime!(KTILE * unroll / 2 + 4);
    let mut slab = SharedMemory::<Vector<bf16, NA>>::new(comptime!(8 * (KTILE * unroll / 2 + 4)));
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);
    let mut reg_a = Array::<Vector<bf16, NA>>::new(vc_a);
    let mut reg_b = Array::<Vector<bf16, NA>>::new(vc_b);
    let mut acc = Array::<Vector<f32, NC>>::new(vc_c);
    #[unroll]
    for i in 0..vc_c {
        acc[i] = Vector::<f32, NC>::cast_from(0.0f32);
    }
    let steps = comptime!(size_k / (KTILE * unroll));
    let row_elems = size_k / vec;
    for s in 0..steps {
        let k0 = s * row;
        #[unroll]
        for j in 0..comptime!(KTILE * unroll / 2 * 8 / 32) {
            let e = j * 32usize + lane as usize;
            let r = e / row;
            let c = e % row;
            slab[r * stride + c] = b[(n_base + r) * row_elems + k0 + c];
        }
        sync_cube();
        #[unroll]
        for u in 0..unroll {
            let kbase = (s * unroll + u) * KTILE;
            #[unroll]
            for i in 0..vc_a {
                let (_r, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
                reg_a[i] = a[(col as usize + kbase) / a.vector_size()];
            }
            #[unroll]
            for i in 0..vc_b {
                let (k_in, n_in) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
                reg_b[i] = slab[n_in as usize * stride + (u * KTILE + k_in as usize) / vec];
            }
            let d = def.execute(&reg_a, &reg_b, &acc);
            #[unroll]
            for i in 0..vc_c {
                acc[i] = d[i];
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..vc_c {
        let (r, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
        if r as usize == 0usize {
            let v = acc[i];
            let gc = col as usize + n_base;
            #[unroll]
            for j in 0..vs_c {
                out[gc + j] = v[j];
            }
        }
    }
}

/// K granule of [`bf16_linear_row_launch`].
pub const ROW_UNROLL: usize = 8;

/// One BF16 row `[k]` times `[n, k]` into fresh f32 `[n]`, byte-identical to
/// row 0 of [`bf16_linear_launch`]. Requires n % 8 == 0 and k % (16 * 8) == 0.
pub fn bf16_linear_row_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    k: usize,
    n: usize,
) -> Handle {
    assert_eq!(n % NTILE, 0, "n {n} is not a multiple of {NTILE}");
    assert_eq!(
        k % (KTILE * ROW_UNROLL),
        0,
        "k {k} is not a multiple of {}",
        KTILE * ROW_UNROLL
    );
    let out = client.empty(n * core::mem::size_of::<f32>());
    let vs = 32 / bf16::cube_type().size_bits();
    // SAFETY: a holds k BF16, b the [n, k] weight; every fragment and slab
    // load is inside them by the asserts; each plane owns 8 output columns.
    unsafe {
        bf16_linear_row::launch_unchecked::<R>(
            client,
            CubeCount::new_1d((n / NTILE) as u32),
            CubeDim::new_1d(32),
            vs,
            2,
            ArrayArg::from_raw_parts(a.clone(), k / vs),
            ArrayArg::from_raw_parts(b.clone(), n * k / vs),
            ArrayArg::from_raw_parts(out.clone(), n),
            k,
            ROW_UNROLL,
        );
    }
    out
}

/// [`bf16_linear_row`] generalized to `1 <= m <= MTILE` activation rows in one
/// `m16n8k16` MMA tile: stages each 8-row weight slab once in shared memory and
/// computes all `m` rows in parallel along the exact same K order, so every row
/// `r < m` is byte-identical to [`bf16_linear_row`]. Writes f32 `[m, n]`.
#[cube(launch_unchecked)]
pub fn bf16_linear_rows<NA: Size, NC: Size>(
    a: &Array<Vector<bf16, NA>>,
    b: &Array<Vector<bf16, NA>>,
    out: &mut Array<f32>,
    m: u32,
    #[comptime] size_k: usize,
    #[comptime] size_n: usize,
    #[comptime] unroll: usize,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(MTILE, NTILE, KTILE);
    let lane = UNIT_POS_PLANE;
    let n_base = CUBE_POS_X as usize * NTILE;
    let vec = b.vector_size();
    let last = m as usize - 1usize;
    let row = comptime!(KTILE * unroll / 2);
    let stride = comptime!(KTILE * unroll / 2 + 4);
    let mut slab = SharedMemory::<Vector<bf16, NA>>::new(comptime!(8 * (KTILE * unroll / 2 + 4)));
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);
    let mut reg_a = Array::<Vector<bf16, NA>>::new(vc_a);
    let mut reg_b = Array::<Vector<bf16, NA>>::new(vc_b);
    let mut acc = Array::<Vector<f32, NC>>::new(vc_c);
    #[unroll]
    for i in 0..vc_c {
        acc[i] = Vector::<f32, NC>::cast_from(0.0f32);
    }
    let steps = comptime!(size_k / (KTILE * unroll));
    let row_elems = size_k / vec;
    for s in 0..steps {
        let k0 = s * row;
        #[unroll]
        for j in 0..comptime!(KTILE * unroll / 2 * 8 / 32) {
            let e = j * 32usize + lane as usize;
            let r = e / row;
            let c = e % row;
            slab[r * stride + c] = b[(n_base + r) * row_elems + k0 + c];
        }
        sync_cube();
        #[unroll]
        for u in 0..unroll {
            let kbase = (s * unroll + u) * KTILE;
            #[unroll]
            for i in 0..vc_a {
                let (r, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
                let gr = min(r as usize, last);
                reg_a[i] = a[gr * row_elems + (col as usize + kbase) / vec];
            }
            #[unroll]
            for i in 0..vc_b {
                let (k_in, n_in) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
                reg_b[i] = slab[n_in as usize * stride + (u * KTILE + k_in as usize) / vec];
            }
            let d = def.execute(&reg_a, &reg_b, &acc);
            #[unroll]
            for i in 0..vc_c {
                acc[i] = d[i];
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..vc_c {
        let (r, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
        if (r as usize) < (m as usize) {
            let v = acc[i];
            let gc = col as usize + n_base;
            #[unroll]
            for j in 0..vs_c {
                out[r as usize * size_n + gc + j] = v[j];
            }
        }
    }
}

/// `m` BF16 rows (`1 <= m <= MTILE`) `[m, k]` times `[n, k]` into fresh f32
/// `[m, n]`, byte-identical per row to [`bf16_linear_row_launch`].
/// Requires `1 <= m <= 16`, `n % 8 == 0`, and `k % (16 * 8) == 0`.
pub fn bf16_linear_rows_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Handle {
    assert!((1..=MTILE).contains(&m), "m {m} outside 1..={MTILE}");
    assert_eq!(n % NTILE, 0, "n {n} is not a multiple of {NTILE}");
    assert_eq!(
        k % (KTILE * ROW_UNROLL),
        0,
        "k {k} is not a multiple of {}",
        KTILE * ROW_UNROLL
    );
    let out = client.empty(m * n * core::mem::size_of::<f32>());
    let vs = 32 / bf16::cube_type().size_bits();
    // SAFETY: a holds m*k BF16, b the [n, k] weight; every fragment and slab
    // load is inside them by the asserts; each plane owns 8 output columns.
    unsafe {
        bf16_linear_rows::launch_unchecked::<R>(
            client,
            CubeCount::new_1d((n / NTILE) as u32),
            CubeDim::new_1d(32),
            vs,
            2,
            ArrayArg::from_raw_parts(a.clone(), m * k / vs),
            ArrayArg::from_raw_parts(b.clone(), n * k / vs),
            ArrayArg::from_raw_parts(out.clone(), m * n),
            m as u32,
            k,
            n,
            ROW_UNROLL,
        );
    }
    out
}

/// Maximum activation rows handled by [`bf16_linear_staged_splitk_launch`].
///
/// Covers `m_tiles = m.div_ceil(MTILE)` in `1..=6` (up to 96 rows in one warp
/// pass over each weight slab so `B` is streamed from DRAM once).
pub const STAGED_SPLITK_MAX_M: usize = 6 * MTILE;

/// Default K unroll (in `KTILE = 16` units) for [`bf16_linear_staged_splitk`]:
/// `4 * 16 = 64` BF16 elements (128 bytes = one coalesced 32-lane warp load)
/// per weight row per step.
pub const STAGED_SPLITK_UNROLL: usize = 4;

/// Default target cube count for Split-K along K in
/// [`bf16_linear_staged_splitk_launch`] (8 waves across GB10's 48 SMs).
pub const STAGED_SPLITK_TARGET_CUBES: usize = 384;

/// Resolved launch plan for [`bf16_linear_staged_splitk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedSplitKPlan {
    pub m_tiles: usize,
    pub unroll: usize,
    pub n_cubes: usize,
    pub k_splits: usize,
    pub steps: usize,
}

/// Plan a single-read multi-M + Split-K staged BF16 MMA launch for `[m, k] x [n, k]^T`.
pub fn staged_splitk_plan_with(
    m: usize,
    k: usize,
    n: usize,
    target_cubes: usize,
    unroll: usize,
) -> Option<StagedSplitKPlan> {
    if m == 0 || m > STAGED_SPLITK_MAX_M || n == 0 || n % NTILE != 0 {
        return None;
    }
    if unroll == 0 || unroll % 4 != 0 || k == 0 || k % (KTILE * unroll) != 0 {
        return None;
    }
    let m_tiles = m.div_ceil(MTILE);
    let n_cubes = n / NTILE;
    let steps = k / (KTILE * unroll);
    let k_splits = if target_cubes > n_cubes && steps > 1 {
        target_cubes.div_ceil(n_cubes).min(steps)
    } else {
        1
    };
    Some(StagedSplitKPlan {
        m_tiles,
        unroll,
        n_cubes,
        k_splits,
        steps,
    })
}

/// Default plan for [`Lane::StagedRowsSplitK`].
///
/// At `m <= MTILE` (`m_tiles == 1`), each warp carries a single 16x8x16 MMA
/// accumulator tile, so 4 waves across GB10's 48 SMs (`192` cubes) saturates
/// DRAM without paying an extra Split-K reduction pass on medium-N projections
/// like `n = 2304` (`288` cubes = 6 full waves). Above `MTILE`, keep the
/// 8-wave (`384`) target measured for `image40`.
pub fn staged_splitk_plan(m: usize, k: usize, n: usize) -> Option<StagedSplitKPlan> {
    let target_cubes = if m <= MTILE {
        STAGED_SPLITK_TARGET_CUBES / 2
    } else {
        STAGED_SPLITK_TARGET_CUBES
    };
    staged_splitk_plan_with(m, k, n, target_cubes, STAGED_SPLITK_UNROLL)
}

/// Single-read multi-M + Split-K staged BF16 MMA kernel.
///
/// One 32-thread warp owns `NTILE` (8) output columns and ALL `m_tiles`
/// 16-row tiles of `m`, streaming its K slice of the weight matrix `B` ONCE
/// through a bank-conflict-free shared-memory slab. Each cube staggers its
/// starting K-step by `CUBE_POS_X` to avoid DRAM/L2 partition camping on
/// power-of-two `size_k` (e.g. `k = 4096`). When `k_splits > 1`, each Z-cube
/// computes a disjoint K-step slice into `[k_splits, m, n]` and
/// [`bf16_splitk_reduce`] sums the slices deterministically into `[m, n]`.
#[cube(launch_unchecked)]
pub fn bf16_linear_staged_splitk<NA: Size, NC: Size>(
    a: &Array<Vector<bf16, NA>>,
    b: &Array<Vector<bf16, NA>>,
    out: &mut Array<f32>,
    m: u32,
    #[comptime] size_k: usize,
    #[comptime] size_n: usize,
    #[comptime] m_tiles: usize,
    #[comptime] unroll: usize,
    #[comptime] k_splits: usize,
) {
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(MTILE, NTILE, KTILE);
    let lane = UNIT_POS_PLANE;
    let n_base = CUBE_POS_X as usize * NTILE;
    let vec = b.vector_size();
    let last = m as usize - 1usize;
    let row = comptime!(KTILE * unroll / 2);
    let stride = comptime!(KTILE * unroll / 2 + 4);
    let mut slab =
        SharedMemory::<Vector<bf16, NA>>::new(comptime!(NTILE * (KTILE * unroll / 2 + 4)));
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    let mut reg_a = Array::<Vector<bf16, NA>>::new(vc_a);
    let mut reg_b = Array::<Vector<bf16, NA>>::new(vc_b);
    let mut acc = Array::<Vector<f32, NC>>::new(comptime!(m_tiles * vc_c));
    let mut cur = Array::<Vector<f32, NC>>::new(vc_c);
    #[unroll]
    for i in 0..comptime!(m_tiles * vc_c) {
        acc[i] = Vector::<f32, NC>::cast_from(0.0f32);
    }

    let steps = comptime!(size_k / (KTILE * unroll));
    let row_elems = size_k / vec;
    let split = if comptime!(k_splits > 1) {
        CUBE_POS_Z as usize
    } else {
        usize::new(0)
    };
    // Quotient-remainder split partition avoids `(split + 1) * steps` u32
    // overflow when `steps * k_splits >= 2^32` (e.g. `steps = 131072,
    // k_splits = 32768`) and replaces two runtime divisions with comptime
    // constants: every intermediate stays `<= steps`.
    let q = comptime!(steps / k_splits);
    let rem = comptime!(steps % k_splits);
    let mut step_start = usize::new(0);
    let mut n_steps = usize::new(comptime!(steps as i64));
    if comptime!(k_splits > 1) {
        let mut extra = usize::new(comptime!(rem as i64));
        if split < rem {
            extra = split;
        }
        step_start = split * q + extra;
        n_steps = usize::new(comptime!(q as i64));
        if split < rem {
            n_steps += 1usize;
        }
    }
    let step_off = (CUBE_POS_X as usize) % n_steps;
    let loads = comptime!(NTILE * (KTILE * unroll / 2) / 32);

    for step_i in 0..n_steps {
        let off = step_i + step_off;
        let s = step_start + if off >= n_steps { off - n_steps } else { off };
        let k0 = s * row;
        #[unroll]
        for j in 0..loads {
            let e = j * 32usize + lane as usize;
            let r = e / row;
            let c = e % row;
            slab[r * stride + c] = b[(n_base + r) * row_elems + k0 + c];
        }
        sync_cube();
        #[unroll]
        for u in 0..unroll {
            let kbase = (s * unroll + u) * KTILE;
            #[unroll]
            for i in 0..vc_b {
                let (k_in, n_in) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
                reg_b[i] = slab[n_in as usize * stride + (u * KTILE + k_in as usize) / vec];
            }
            #[unroll]
            for mt in 0..m_tiles {
                let m_base = mt * MTILE;
                #[unroll]
                for i in 0..vc_a {
                    let (r, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
                    let gr = min(m_base + r as usize, last);
                    reg_a[i] = a[gr * row_elems + (col as usize + kbase) / vec];
                }
                let acc_base = mt * vc_c;
                #[unroll]
                for i in 0..vc_c {
                    cur[i] = acc[acc_base + i];
                }
                let d = def.execute(&reg_a, &reg_b, &cur);
                #[unroll]
                for i in 0..vc_c {
                    acc[acc_base + i] = d[i];
                }
            }
        }
        sync_cube();
    }

    let split_off = if comptime!(k_splits > 1) {
        split * (m as usize) * size_n
    } else {
        usize::new(0)
    };
    #[unroll]
    for mt in 0..m_tiles {
        let m_base = mt * MTILE;
        let acc_base = mt * vc_c;
        #[unroll]
        for i in 0..vc_c {
            let (r, col) = def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
            let gr = m_base + r as usize;
            if gr < (m as usize) {
                let v = acc[acc_base + i];
                let gc = n_base + col as usize;
                #[unroll]
                for j in 0..vs_c {
                    out[split_off + gr * size_n + gc + j] = v[j];
                }
            }
        }
    }
}

/// Deterministic FP32 reduction across `k_splits` partial `[k_splits, m, n]`
/// outputs produced by [`bf16_linear_staged_splitk`].
#[cube(launch_unchecked)]
fn bf16_splitk_reduce<NV: Size>(
    partial: &Array<Vector<f32, NV>>,
    out: &mut Array<Vector<f32, NV>>,
    stride_v: usize,
    #[comptime] k_splits: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < stride_v {
        let mut acc = Vector::<f32, NV>::cast_from(0.0f32);
        for s in 0..k_splits {
            acc += partial[s * stride_v + idx];
        }
        out[idx] = acc;
    }
}

fn validate_staged_splitk_plan(m: usize, k: usize, n: usize, plan: StagedSplitKPlan) {
    assert!(
        m > 0 && m <= STAGED_SPLITK_MAX_M,
        "staged split-K m={m} outside 1..={STAGED_SPLITK_MAX_M}"
    );
    assert!(
        plan.m_tiles == m.div_ceil(MTILE),
        "staged split-K plan.m_tiles={} does not match m={m}",
        plan.m_tiles
    );
    assert!(
        n > 0 && n % NTILE == 0 && plan.n_cubes == n / NTILE,
        "staged split-K plan.n_cubes={} does not match n={n}",
        plan.n_cubes
    );
    assert!(
        plan.unroll > 0 && plan.unroll % 4 == 0,
        "staged split-K plan.unroll={} must be a positive multiple of 4",
        plan.unroll
    );
    assert!(
        k > 0 && k % (KTILE * plan.unroll) == 0,
        "staged split-K k={k} must be a positive multiple of {}",
        KTILE * plan.unroll
    );
    let steps = k / (KTILE * plan.unroll);
    assert!(
        plan.k_splits >= 1 && plan.k_splits <= steps,
        "staged split-K plan.k_splits={} outside 1..={steps}",
        plan.k_splits
    );
}

/// Launch [`bf16_linear_staged_splitk`] with an explicit [`StagedSplitKPlan`].
pub fn bf16_linear_staged_splitk_launch_with<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
    plan: StagedSplitKPlan,
) -> Handle {
    validate_staged_splitk_plan(m, k, n, plan);
    let vs = 32 / bf16::cube_type().size_bits();
    if plan.k_splits == 1 {
        let out = client.empty(m * n * core::mem::size_of::<f32>());
        unsafe {
            bf16_linear_staged_splitk::launch_unchecked::<R>(
                client,
                CubeCount::Static(plan.n_cubes as u32, 1, 1),
                CubeDim::new_1d(32),
                vs,
                2,
                ArrayArg::from_raw_parts(a.clone(), m * k / vs),
                ArrayArg::from_raw_parts(b.clone(), n * k / vs),
                ArrayArg::from_raw_parts(out.clone(), m * n),
                m as u32,
                k,
                n,
                plan.m_tiles,
                plan.unroll,
                1,
            );
        }
        return out;
    }

    let partial = client.empty(plan.k_splits * m * n * core::mem::size_of::<f32>());
    unsafe {
        bf16_linear_staged_splitk::launch_unchecked::<R>(
            client,
            CubeCount::Static(plan.n_cubes as u32, 1, plan.k_splits as u32),
            CubeDim::new_1d(32),
            vs,
            2,
            ArrayArg::from_raw_parts(a.clone(), m * k / vs),
            ArrayArg::from_raw_parts(b.clone(), n * k / vs),
            ArrayArg::from_raw_parts(partial.clone(), plan.k_splits * m * n),
            m as u32,
            k,
            n,
            plan.m_tiles,
            plan.unroll,
            plan.k_splits,
        );
    }

    let nv = 4usize;
    debug_assert_eq!((m * n) % nv, 0);
    let stride_v = (m * n) / nv;
    let out = client.empty(m * n * core::mem::size_of::<f32>());
    let threads = 256u32;
    let blocks = stride_v.div_ceil(threads as usize) as u32;
    unsafe {
        bf16_splitk_reduce::launch_unchecked::<R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(threads),
            nv,
            ArrayArg::from_raw_parts(partial, plan.k_splits * stride_v),
            ArrayArg::from_raw_parts(out.clone(), stride_v),
            stride_v,
            plan.k_splits,
        );
    }
    out
}

/// Launch [`bf16_linear_staged_splitk`] with the default [`staged_splitk_plan`].
pub fn bf16_linear_staged_splitk_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Handle {
    let plan = staged_splitk_plan(m, k, n)
        .unwrap_or_else(|| panic!("staged rows splitk does not accept (m,k,n)=({m},{k},{n})"));
    bf16_linear_staged_splitk_launch_with(client, a, b, m, k, n, plan)
}

/// Launch [`to_bf16`] over `n_in` f32 elements into an `n_out`-element BF16
/// buffer, zeroing the tail.
///
/// `n_out == n_in` is the unpadded case and costs the same branch.
pub fn to_bf16_launch<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    n_in: usize,
    n_out: usize,
) -> Handle {
    assert!(n_in <= n_out, "{n_in} f32 do not fit in {n_out} BF16");
    let out = client.empty(n_out * core::mem::size_of::<bf16>());
    let threads = 256u32;
    let blocks = n_out.div_ceil(threads as usize) as u32;
    unsafe {
        to_bf16::launch::<R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(threads),
            ArrayArg::from_raw_parts(x.clone(), n_in),
            ArrayArg::from_raw_parts(out.clone(), n_out),
            n_in,
        )
    };
    out
}

/// Upload an `[rows, k]` f32 host slice, padded to [`MTILE`], as BF16.
///
/// Returns `(bf16 handle, m_pad)`. The padding rows are zero and stay zero: a
/// zero BF16 times anything is a zero product, so the padded output rows are
/// exactly zero and a gate can assert it.
pub fn upload_bf16_act<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    rows: usize,
    k: usize,
) -> (Handle, usize) {
    use cubecl::prelude::CubeElement;
    let m_pad = rows.div_ceil(MTILE) * MTILE;
    let h = client.create_from_slice(f32::as_bytes(&x[..rows * k]));
    (to_bf16_launch(client, &h, rows * k, m_pad * k), m_pad)
}

/// A dense `[out, in]` weight on the device, as the BF16 the pile stores.
///
/// Not a Burn tensor, because Burn's f32 backend cannot hold one without
/// widening it — which is the whole thing this type exists to refuse. It is a
/// handle over BF16 bytes, and where those bytes came from is usually the
/// pile's own mapping with nothing copied at all.
#[derive(Clone)]
pub struct Bf16W {
    pub h: Handle,
    /// Output rows.
    pub n: usize,
    /// Input columns.
    pub k: usize,
    /// Byte alignment of the bound buffer, capped at 16.
    ///
    /// Load-bearing, not bookkeeping. The tuned lane picks its load width from
    /// the SHAPE and never from the pointer, so a `[4096, 4096]` operand gets
    /// 16-byte loads at whatever address it sits at — and this runtime's
    /// weights are ALIASED out of an arena that only promises 4. A 4-aligned
    /// weight on a 16-byte
    /// load is `CUDA_ERROR_MISALIGNED_ADDRESS`, an async fault that takes the
    /// server down with it, so the alignment has to be known BEFORE the launch
    /// and it is only knowable at the bind.
    ///
    /// **Where the 4 comes from.** Not the pile: the startup weight copy packs
    /// its views back to back with `cursor = end + (4 - end % 4) % 4`, twice,
    /// in its layout pass. Sixteen there instead of four costs at most 15 bytes
    /// per view — about 14 KB across an 8-layer share — and it makes every
    /// weight reachable by the tuned lanes. Measured with the startup copy ON,
    /// layers 0:8, 512-token prefill, p50 over 24 warm passes: 438.3 ms at 4,
    /// 332.3 ms at 16, against the 330.1 ms `INK_ALIGN_COPY=1` buys by
    /// duplicating 908 MiB of weight. The change belongs in the startup copy,
    /// not here.
    pub align: usize,
}

impl Bf16W {
    /// Stored bytes this weight spans.
    pub fn bytes(&self) -> usize {
        self.n * self.k * 2
    }

    /// The shapes the `m16n8k16` instruction can tile without a remainder.
    ///
    /// Checked at construction rather than at launch: a weight that cannot be
    /// tiled is a fact about the model, and finding it out on the first token
    /// of a two-node run is finding it out in the worst place.
    pub fn tileable(n: usize, k: usize) -> bool {
        n % NTILE == 0 && k % KTILE == 0
    }
}

/// `x @ Wᵀ` with `x` f32 on the device and `W` the BF16 it is stored as.
///
/// `x_h` is `[m, k]` f32, `m_pad` is `m` rounded up to [`MTILE`], and the
/// return is `[m_pad, n]` f32 — the accumulator's own type. The activation is
/// cast to BF16 on the device by [`to_bf16`], whose rounding is the hardware's
/// round-to-nearest-even and therefore the same one
/// `torch.Tensor.to(torch.bfloat16)` performs, and which now writes the M
/// padding as it goes rather than being handed a buffer somebody else padded.
pub fn linear_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x_h: &Handle,
    w: &Bf16W,
    m: usize,
) -> Handle {
    let rows = rows_for(w.align, m);
    let a = to_bf16_launch(client, x_h, m * w.k, rows * w.k);
    bf16_gemm(client, &a, &w.h, rows, w.k, w.n, w.align)
}

/// A BF16-to-BF16 copy into an `n_out`-element buffer, zeroing the tail.
///
/// [`to_bf16`] is this kernel with a cast in the middle; this is the same
/// padding for an activation that is BF16 already. It exists only for the M
/// padding — when a lane needs none, [`linear_bf16_narrow`] does not call it at
/// all and the activation is handed to the MMA where it lies.
///
/// **The zeros this writes are the ones a consumer may decline to read.**
/// `w4a16gemm::live_row_mask` lets the W4A16 MMA skip the A loads whose fragment
/// row lands in `m..m_pad` and feed the instruction a register zero instead. It
/// is bit-identical for two reasons, and only the FIRST depends on this kernel:
/// the rows are zero, and — independently — A row `r` reaches accumulator row
/// `r` and no other, so the suppressed rows are ones the caller slices away.
/// The second reason is what makes the mask safe rather than merely correct;
/// still, anything that ever left this tail UNZEROED would be relying on the
/// second reason alone, which is a narrower guarantee than it looks. At decode
/// the tail is fifteen of sixteen rows.
///
/// `bf16_linear` has the identical A load and does NOT take the mask, because a
/// real run reports `hand BF16 lane: 0 launches` — every plain-BF16 GEMM reaches
/// a `cubek` tuned lane, and those bounds-check their own tiles and take the
/// true `m` unpadded already (see [`bf16_linear_cubek_launch`]). Masking a
/// kernel nothing launches is dead code.
#[cube(launch)]
pub fn pad_bf16(x: &Array<bf16>, y: &mut Array<bf16>, n_in: usize) {
    let idx = ABSOLUTE_POS as usize;
    if idx < y.len() {
        let mut v = bf16::cast_from(0.0f32);
        if idx < n_in {
            v = x[idx];
        }
        y[idx] = v;
    }
}

/// Launch [`pad_bf16`].
pub fn pad_bf16_launch<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    n_in: usize,
    n_out: usize,
) -> Handle {
    assert!(n_in <= n_out, "{n_in} BF16 do not fit in {n_out}");
    let out = client.empty(n_out * core::mem::size_of::<bf16>());
    let threads = 256u32;
    let blocks = n_out.div_ceil(threads as usize) as u32;
    unsafe {
        pad_bf16::launch::<R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(threads),
            ArrayArg::from_raw_parts(x.clone(), n_in),
            ArrayArg::from_raw_parts(out.clone(), n_out),
            n_in,
        )
    };
    out
}

/// [`linear_bf16`] for an activation that is **already** BF16.
///
/// The narrow lane's normed residual stream is BF16 when it reaches here, and
/// [`linear_bf16`] would then be handed an f32 buffer that only exists to be
/// cast straight back — `[n, 4096]`, 16 KiB a token, allocated, written, read
/// once and freed, several times a layer.
///
/// So this skips the cast. And when the weight's alignment lets the tuned lane
/// take `m` rows unpadded — which [`rows_for`] reports and which is the common
/// case for a prefill — it skips the COPY as well and hands the MMA the
/// residual stream's own buffer. Nothing writes through it: `bf16_gemm` reads A
/// and writes a fresh accumulator.
pub fn linear_bf16_narrow<R: Runtime>(
    client: &ComputeClient<R>,
    x_h: &Handle,
    w: &Bf16W,
    m: usize,
) -> Handle {
    let rows = rows_for(w.align, m);
    if rows == m {
        return bf16_gemm(client, x_h, &w.h, rows, w.k, w.n, w.align);
    }
    let a = pad_bf16_launch(client, x_h, m * w.k, rows * w.k);
    bf16_gemm(client, &a, &w.h, rows, w.k, w.n, w.align)
}

// ---------------------------------------------------------------------------
// The tuned lane.
//
// [`bf16_linear`] above is one 32-thread warp per 16x8 output tile, reading A
// and B straight out of global memory before every `mma`. There is no shared
// memory in it, no `cp.async`, no double buffering and no m-tile reuse, so the
// tile it computes is 16x8 no matter how much of the machine is idle and every
// cube re-reads the whole activation. That is why the forward measured 2.9
// TFLOP/s on a part that does 95.9.
//
// None of that has to be written here. `cubek::matmul` is the matmul burn
// dispatches to for exactly these shapes — staged through shared memory, plane
// (multi-warp) cubes, double-buffered and TMA variants, a gemv lane for skinny
// m — and it takes BINDINGS, not Burn tensors. A raw `Handle` is a binding. So
// the whole of the port is describing the three operands and picking a
// strategy.
//
// The transpose is free and is the reason `b` needs no touching: the weight is
// `[n, k]` row-major, and `[k, n]` with strides `[1, k]` is the same bytes read
// as the column-major B this product wants.

/// Which `cubek` matmul routine to launch.
///
/// Not an implementation detail: the right answer is different for a 512-row
/// prefill GEMM and a 16-row decode one, and the bench binary walks this enum
/// rather than a comment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// The hand-written `mma.sync…bf16` kernel above.
    Hand,
    /// `cubek`'s own dispatch: simple cyclic cmma, falling back to units.
    Auto,
    SimpleCyclicCmma,
    SimpleCyclicMma,
    SimpleTmaCmma,
    SimpleTmaMma,
    DoubleCyclicCmma,
    DoubleCyclicMma,
    DoubleTmaCmma,
    DoubleTmaMma,
    DoubleHybridCmma,
    DoubleHybridMma,
    OrderedDoubleCmma,
    OrderedDoubleMma,
    SpecializedCyclicCmma,
    SpecializedTmaCmma,
    SimpleUnit,
    DoubleUnit,
    SimpleVecMat,
    DoubleVecMat,
    GemvUnitPerpendicular,
    GemvPlaneParallel,
    /// `double tma mma` with the specialized (producer/consumer) schedule.
    DoubleTmaMmaSpec,
    /// `double tma mma` with a forced specialized `64x64x64` stage tile for
    /// underfilled medium-M shapes where `DoubleTmaMmaSpec`'s `256x128` tile
    /// leaves most SMs idle.
    DoubleTmaMmaTile64,
    /// `simple tma mma` with the multi-row selection, i.e. m-tile reuse.
    SimpleTmaMmaMulti,
    /// `simple cyclic mma` with the multi-row selection.
    SimpleCyclicMmaMulti,
    /// `ordered double mma`, k partitioned two ways inside a stage.
    OrderedDoubleMmaPk2,
    /// ...and four.
    OrderedDoubleMmaPk4,
    /// [`bf16_gemv_rows`]: the m = 1 gemv's structure with `m` accumulators.
    ///
    /// The only lane here that is not a `cubek` strategy other than
    /// [`Lane::Hand`] and [`Lane::StagedRowsSplitK`], and the only one written
    /// for the verify band.
    GemvRows,
    /// [`bf16_linear_staged_splitk`]: single-read multi-M staged BF16 MMA with
    /// Split-K along K for underfilled medium-row projections.
    StagedRowsSplitK,
}

impl Lane {
    /// Every lane, in the order the bench should report them.
    pub const ALL: &'static [Lane] = &[
        Lane::Hand,
        Lane::Auto,
        Lane::SimpleCyclicCmma,
        Lane::SimpleCyclicMma,
        Lane::SimpleTmaCmma,
        Lane::SimpleTmaMma,
        Lane::DoubleCyclicCmma,
        Lane::DoubleCyclicMma,
        Lane::DoubleTmaCmma,
        Lane::DoubleTmaMma,
        Lane::DoubleHybridCmma,
        Lane::DoubleHybridMma,
        Lane::OrderedDoubleCmma,
        Lane::OrderedDoubleMma,
        Lane::SpecializedCyclicCmma,
        Lane::SpecializedTmaCmma,
        Lane::SimpleUnit,
        Lane::DoubleUnit,
        Lane::SimpleVecMat,
        Lane::DoubleVecMat,
        Lane::GemvUnitPerpendicular,
        Lane::GemvPlaneParallel,
        Lane::DoubleTmaMmaSpec,
        Lane::DoubleTmaMmaTile64,
        Lane::SimpleTmaMmaMulti,
        Lane::SimpleCyclicMmaMulti,
        Lane::OrderedDoubleMmaPk2,
        Lane::OrderedDoubleMmaPk4,
        Lane::GemvRows,
        Lane::StagedRowsSplitK,
    ];

    /// The name the bench prints.
    pub fn name(&self) -> &'static str {
        match self {
            Lane::Hand => "hand mma",
            Lane::Auto => "cubek auto",
            Lane::SimpleCyclicCmma => "simple cyclic cmma",
            Lane::SimpleCyclicMma => "simple cyclic mma",
            Lane::SimpleTmaCmma => "simple tma cmma",
            Lane::SimpleTmaMma => "simple tma mma",
            Lane::DoubleCyclicCmma => "double cyclic cmma",
            Lane::DoubleCyclicMma => "double cyclic mma",
            Lane::DoubleTmaCmma => "double tma cmma",
            Lane::DoubleTmaMma => "double tma mma",
            Lane::DoubleHybridCmma => "double hybrid cmma",
            Lane::DoubleHybridMma => "double hybrid mma",
            Lane::OrderedDoubleCmma => "ordered double cmma",
            Lane::OrderedDoubleMma => "ordered double mma",
            Lane::SpecializedCyclicCmma => "specialized cyclic cmma",
            Lane::SpecializedTmaCmma => "specialized tma cmma",
            Lane::SimpleUnit => "simple unit",
            Lane::DoubleUnit => "double unit",
            Lane::SimpleVecMat => "simple vecmat",
            Lane::DoubleVecMat => "double vecmat",
            Lane::GemvUnitPerpendicular => "gemv unit perp",
            Lane::GemvPlaneParallel => "gemv plane par",
            Lane::DoubleTmaMmaSpec => "double tma mma spec",
            Lane::DoubleTmaMmaTile64 => "double tma mma tile64",
            Lane::SimpleTmaMmaMulti => "simple tma mma multi",
            Lane::SimpleCyclicMmaMulti => "simple cyclic mma multi",
            Lane::OrderedDoubleMmaPk2 => "ordered double mma pk2",
            Lane::OrderedDoubleMmaPk4 => "ordered double mma pk4",
            Lane::GemvRows => "gemv rows",
            Lane::StagedRowsSplitK => "staged rows splitk",
        }
    }

    fn strategy(&self) -> cubek::matmul::launch::Strategy {
        use cubek::matmul::launch::Strategy;
        match self {
            Lane::Hand => unreachable!("the hand lane is not a cubek strategy"),
            Lane::GemvRows => unreachable!("the gemv-rows lane is not a cubek strategy"),
            Lane::StagedRowsSplitK => {
                unreachable!("the staged-rows-splitk lane is not a cubek strategy")
            }
            Lane::Auto => Strategy::Auto,
            Lane::SimpleCyclicCmma => Strategy::SimpleCyclicCmma(Default::default()),
            Lane::SimpleCyclicMma => Strategy::SimpleCyclicMma(Default::default()),
            Lane::SimpleTmaCmma => Strategy::SimpleTmaCmma(Default::default()),
            Lane::SimpleTmaMma => Strategy::SimpleTmaMma(Default::default()),
            Lane::DoubleCyclicCmma => Strategy::DoubleCyclicCmma(Default::default()),
            Lane::DoubleCyclicMma => Strategy::DoubleCyclicMma(Default::default()),
            Lane::DoubleTmaCmma => Strategy::DoubleTmaCmma(Default::default()),
            Lane::DoubleTmaMma => Strategy::DoubleTmaMma(Default::default()),
            Lane::DoubleHybridCmma => Strategy::DoubleHybridCmma(Default::default()),
            Lane::DoubleHybridMma => Strategy::DoubleHybridMma(Default::default()),
            Lane::OrderedDoubleCmma => Strategy::OrderedDoubleCmma(Default::default()),
            Lane::OrderedDoubleMma => Strategy::OrderedDoubleMma(Default::default()),
            Lane::SpecializedCyclicCmma => Strategy::SpecializedCyclicCmma(Default::default()),
            Lane::SpecializedTmaCmma => Strategy::SpecializedTmaCmma(Default::default()),
            Lane::SimpleUnit => Strategy::SimpleUnit(Default::default()),
            Lane::DoubleUnit => Strategy::DoubleUnit(Default::default()),
            Lane::SimpleVecMat => Strategy::SimpleVecMat(Default::default()),
            Lane::DoubleVecMat => Strategy::DoubleVecMat(Default::default()),
            Lane::GemvUnitPerpendicular => Strategy::GemvUnitPerpendicular(Default::default()),
            Lane::GemvPlaneParallel => Strategy::GemvPlaneParallel(Default::default()),
            Lane::DoubleTmaMmaSpec => {
                use cubek::matmul::components::tile::TileMatmulKind;
                use cubek::matmul::routines::{
                    BlueprintStrategy, double_buffering::DoubleBufferingArgs,
                };
                Strategy::DoubleTmaMma(BlueprintStrategy::Inferred(DoubleBufferingArgs {
                    tile_matmul: TileMatmulKind::Mma,
                    specialized: true,
                }))
            }
            Lane::DoubleTmaMmaTile64 => {
                unreachable!(
                    "forced tile64 blueprint is built per problem in launch_bf16_cubek_inner"
                )
            }
            Lane::SimpleTmaMmaMulti => {
                use cubek::matmul::components::tile::TileMatmulKind;
                use cubek::matmul::routines::{BlueprintStrategy, simple::SimpleArgs};
                Strategy::SimpleTmaMma(BlueprintStrategy::Inferred(SimpleArgs {
                    tile_matmul: TileMatmulKind::Mma,
                    multi_rows: true,
                }))
            }
            Lane::SimpleCyclicMmaMulti => {
                use cubek::matmul::components::tile::TileMatmulKind;
                use cubek::matmul::routines::{BlueprintStrategy, simple::SimpleArgs};
                Strategy::SimpleCyclicMma(BlueprintStrategy::Inferred(SimpleArgs {
                    tile_matmul: TileMatmulKind::Mma,
                    multi_rows: true,
                }))
            }
            Lane::OrderedDoubleMmaPk2 | Lane::OrderedDoubleMmaPk4 => {
                use cubek::matmul::components::tile::TileMatmulKind;
                use cubek::matmul::routines::{
                    BlueprintStrategy, ordered_double_buffering::OrderedSelectionArgs,
                };
                Strategy::OrderedDoubleMma(BlueprintStrategy::Inferred(OrderedSelectionArgs {
                    tile_matmul: TileMatmulKind::Mma,
                    partition_k: Some(if *self == Lane::OrderedDoubleMmaPk2 {
                        2
                    } else {
                        4
                    }),
                    row_count: None,
                    rows_per_plane: None,
                }))
            }
        }
    }
}

/// A `[shape]`-shaped, `[strides]`-strided view of `h`, as the launcher wants it.
fn binding<R: Runtime>(h: &Handle, shape: [usize; 2], strides: [usize; 2]) -> TensorBinding<R> {
    TensorBinding {
        handle: h.clone().binding(),
        strides: strides.into(),
        shape: shape.into(),
        runtime: core::marker::PhantomData,
    }
}

/// Guard against `cubek-matmul`'s odd-stage-count overrun on non-TMA multi-stage
/// routines.
///
/// `TilingBlueprint::builder` disables K bounds checks whenever `k` is a
/// multiple of `stage_k = tiling_scheme.elements_per_stage_along_k()`, while
/// the double-buffered, ordered, and specialized multi-stage matmuls round
/// `needed_stage_matmuls` up to an even count (`needed + needed % 2`). When `k`
/// is an odd multiple of `stage_k`, the extra dummy stage reads `[k, k + stage_k)`
/// with `check_k_bounds == false`: non-TMA loaders wrap into adjacent rows or
/// columns (or read out of bounds under `cp.async`) and corrupt the output.
///
/// Queries `cubek`'s own `Routine::expand_blueprint` with the exact stamped
/// strategy so `stage_k` and `check_k_bounds` match the kernel that would run.
#[allow(clippy::result_large_err)]
fn check_even_stage_k<R, A>(
    client: &ComputeClient<R>,
    problem: &cubek::matmul::definition::MatmulProblem,
    view_vector_sizes: cubek::matmul::definition::MatmulVectorSizes,
    strategy: &cubek::matmul::routines::BlueprintStrategy<(), A>,
    lane: Lane,
) -> Result<(), cubek::matmul::definition::MatmulSetupError>
where
    R: Runtime,
    A: cubek::matmul::routines::Routine<(), Blueprint = cubek::matmul::definition::TilingBlueprint>,
{
    let device_settings = A::device_settings(client, view_vector_sizes);
    let expand = A::expand_blueprint(problem, &device_settings, strategy)?;
    let bp = expand.blueprint;
    let stage_k = bp.tiling_scheme.elements_per_stage_along_k();
    if !bp.check_k_bounds && stage_k > 0 && ((problem.k as u32) / stage_k) % 2 == 1 {
        return Err(cubek::matmul::definition::MatmulSetupError::InvalidConfig(
            Box::new(format!(
                "{} has odd stage count ({} / {stage_k} = {}) with check_k_bounds=false",
                lane.name(),
                problem.k,
                (problem.k as u32) / stage_k,
            )),
        ));
    }
    Ok(())
}

/// Reject non-TMA multi-stage `cubek` lanes whose inferred blueprint would run
/// an unguarded dummy K stage (`!check_k_bounds && (k / stage_k) % 2 == 1`).
#[allow(clippy::result_large_err)]
fn guard_cubek_lane<R: Runtime>(
    client: &ComputeClient<R>,
    lhs: &cubek::std::InputBinding<R>,
    rhs: &cubek::std::InputBinding<R>,
    out: &TensorBinding<R>,
    dtypes: &cubek::matmul::definition::MatmulElems,
    lane: Lane,
) -> Result<(), cubek::matmul::definition::MatmulSetupError> {
    use cubek::matmul::components::{
        global::read::async_partial_cyclic::AsyncPartialCyclicLoading, stage::ColMajorTilingOrder,
        tile::TileMatmulKind,
    };
    use cubek::matmul::definition::{AvailableVectorSizes, MatmulProblem};
    use cubek::matmul::routines::{
        BlueprintStrategy,
        double_buffering::{
            CyclicDoubleBufferingAlgorithm, DoubleBufferingArgs, HybridDoubleBufferingAlgorithm,
        },
        double_unit::{DoubleUnitAlgorithm, DoubleUnitSelectionArgs},
        ordered_double_buffering::{OrderedDoubleBufferingAlgorithm, OrderedSelectionArgs},
        specialized::{SpecializedAlgorithm, SpecializedStrategy},
        vecmat_innerproduct::{DoubleVecMatInnerProductAlgorithm, VecMatInnerProductStrategy},
    };

    // Exhaustive classification so any future `Lane` variant must be checked.
    match lane {
        Lane::Hand
        | Lane::GemvRows
        | Lane::StagedRowsSplitK
        | Lane::Auto
        | Lane::SimpleCyclicCmma
        | Lane::SimpleCyclicMma
        | Lane::SimpleCyclicMmaMulti
        | Lane::SimpleTmaCmma
        | Lane::SimpleTmaMma
        | Lane::SimpleTmaMmaMulti
        | Lane::SimpleUnit
        | Lane::SimpleVecMat
        | Lane::GemvUnitPerpendicular
        | Lane::GemvPlaneParallel
        | Lane::DoubleTmaCmma
        | Lane::DoubleTmaMma
        | Lane::DoubleTmaMmaSpec
        | Lane::DoubleTmaMmaTile64
        | Lane::SpecializedTmaCmma => return Ok(()),
        Lane::DoubleCyclicCmma
        | Lane::DoubleCyclicMma
        | Lane::DoubleHybridCmma
        | Lane::DoubleHybridMma
        | Lane::OrderedDoubleCmma
        | Lane::OrderedDoubleMma
        | Lane::OrderedDoubleMmaPk2
        | Lane::OrderedDoubleMmaPk4
        | Lane::SpecializedCyclicCmma
        | Lane::DoubleUnit
        | Lane::DoubleVecMat => {}
    }

    let address_type = lhs
        .required_address_type()
        .max(rhs.required_address_type())
        .max(out.required_address_type(dtypes.acc_global.size()));

    let problem = MatmulProblem::from_shapes_and_strides(
        lhs.shape().clone(),
        rhs.shape().clone(),
        out.shape.clone(),
        lhs.data().strides.clone(),
        rhs.data().strides.clone(),
        out.strides.clone(),
        dtypes.as_global_elems(),
        address_type,
        lhs.scheme(),
        rhs.scheme(),
    )?;

    let mut vector_sizes = AvailableVectorSizes::from_type_sizes(
        client,
        lhs.data_elem_size(),
        rhs.data_elem_size(),
        dtypes.acc_global.size(),
    )
    .filter_lhs_with_tensor(&problem.lhs_strides, &problem.lhs_shape, problem.lhs_layout)
    .filter_rhs_with_tensor(&problem.rhs_strides, &problem.rhs_shape, problem.rhs_layout)
    .filter_out_with_tensor(&problem.out_strides, &problem.out_shape)
    .pick_max()?;

    if lhs.scale().is_some() {
        vector_sizes.lhs = 1;
    }
    if rhs.scale().is_some() {
        vector_sizes.rhs = 1;
    }

    let mut view_vector_sizes = vector_sizes;
    if let cubek::std::InputBinding::Quantized { scheme, .. } = lhs {
        view_vector_sizes.lhs *= scheme.num_quants();
    }
    if let cubek::std::InputBinding::Quantized { scheme, .. } = rhs {
        view_vector_sizes.rhs *= scheme.num_quants();
    }

    match lane {
        Lane::DoubleCyclicCmma => check_even_stage_k::<R, CyclicDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(DoubleBufferingArgs {
                tile_matmul: TileMatmulKind::Cmma,
                specialized: false,
            }),
            lane,
        ),
        Lane::DoubleCyclicMma => check_even_stage_k::<R, CyclicDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(DoubleBufferingArgs {
                tile_matmul: TileMatmulKind::Mma,
                specialized: false,
            }),
            lane,
        ),
        Lane::DoubleHybridCmma => check_even_stage_k::<R, HybridDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(DoubleBufferingArgs {
                tile_matmul: TileMatmulKind::Cmma,
                specialized: false,
            }),
            lane,
        ),
        Lane::DoubleHybridMma => check_even_stage_k::<R, HybridDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(DoubleBufferingArgs {
                tile_matmul: TileMatmulKind::Mma,
                specialized: false,
            }),
            lane,
        ),
        Lane::OrderedDoubleCmma => check_even_stage_k::<R, OrderedDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(OrderedSelectionArgs {
                tile_matmul: TileMatmulKind::Cmma,
                ..Default::default()
            }),
            lane,
        ),
        Lane::OrderedDoubleMma => check_even_stage_k::<R, OrderedDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(OrderedSelectionArgs {
                tile_matmul: TileMatmulKind::Mma,
                ..Default::default()
            }),
            lane,
        ),
        Lane::OrderedDoubleMmaPk2 => check_even_stage_k::<R, OrderedDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(OrderedSelectionArgs {
                tile_matmul: TileMatmulKind::Mma,
                partition_k: Some(2),
                ..Default::default()
            }),
            lane,
        ),
        Lane::OrderedDoubleMmaPk4 => check_even_stage_k::<R, OrderedDoubleBufferingAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(OrderedSelectionArgs {
                tile_matmul: TileMatmulKind::Mma,
                partition_k: Some(4),
                ..Default::default()
            }),
            lane,
        ),
        Lane::SpecializedCyclicCmma => check_even_stage_k::<
            R,
            SpecializedAlgorithm<AsyncPartialCyclicLoading<ColMajorTilingOrder>>,
        >(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(SpecializedStrategy {
                tile_matmul: TileMatmulKind::Cmma,
            }),
            lane,
        ),
        Lane::DoubleUnit => check_even_stage_k::<R, DoubleUnitAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(DoubleUnitSelectionArgs::default()),
            lane,
        ),
        Lane::DoubleVecMat => check_even_stage_k::<R, DoubleVecMatInnerProductAlgorithm>(
            client,
            &problem,
            view_vector_sizes,
            &BlueprintStrategy::Inferred(VecMatInnerProductStrategy::default()),
            lane,
        ),
        Lane::Hand
        | Lane::GemvRows
        | Lane::StagedRowsSplitK
        | Lane::Auto
        | Lane::SimpleCyclicCmma
        | Lane::SimpleCyclicMma
        | Lane::SimpleCyclicMmaMulti
        | Lane::SimpleTmaCmma
        | Lane::SimpleTmaMma
        | Lane::SimpleTmaMmaMulti
        | Lane::SimpleUnit
        | Lane::SimpleVecMat
        | Lane::GemvUnitPerpendicular
        | Lane::GemvPlaneParallel
        | Lane::DoubleTmaCmma
        | Lane::DoubleTmaMma
        | Lane::DoubleTmaMmaSpec
        | Lane::DoubleTmaMmaTile64
        | Lane::SpecializedTmaCmma => Ok(()),
    }
}

/// Build a forced specialized `64x64x64` TMA double-buffered MMA strategy for
/// shapes whose grid underfills a 48-SM GPU under `DoubleTmaMmaSpec`'s inferred
/// `256x128` stage tile (e.g. ViT `161x4096x1024`: 48 CTAs vs 8 CTAs).
#[allow(clippy::result_large_err)]
fn forced_double_tma_tile64_strategy<R: Runtime>(
    client: &ComputeClient<R>,
    lhs: &cubek::std::InputBinding<R>,
    rhs: &cubek::std::InputBinding<R>,
    out: &TensorBinding<R>,
    dtypes: &cubek::matmul::definition::MatmulElems,
) -> Result<cubek::matmul::launch::Strategy, cubek::matmul::definition::MatmulSetupError> {
    use cubek::matmul::components::{
        global::{InputLoadFlow, LoadFlows},
        stage::PartitionBuffering,
        tile::TileMatmulKind,
    };
    use cubek::matmul::definition::{
        MatmulProblem, MatmulSetupError, TilingBlueprint, TilingScheme,
    };
    use cubek::matmul::launch::Strategy;
    use cubek::matmul::routines::BlueprintStrategy;
    use cubek::std::{
        PartitionSize, StageSize, SwizzleModes, TileSize,
        cube_count::{CubeCountStrategy, GlobalOrder, HypercubeBlueprint, SmAllocation},
        stage::SwizzleMode,
    };

    let plane_dim = client.properties().hardware.plane_size_max;
    if plane_dim != 32 {
        return Err(MatmulSetupError::InvalidConfig(Box::new(format!(
            "double tma mma tile64 requires plane_dim=32, got {plane_dim}"
        ))));
    }

    let address_type = lhs
        .required_address_type()
        .max(rhs.required_address_type())
        .max(out.required_address_type(dtypes.acc_global.size()));

    let problem = MatmulProblem::from_shapes_and_strides(
        lhs.shape().clone(),
        rhs.shape().clone(),
        out.shape.clone(),
        lhs.data().strides.clone(),
        rhs.data().strides.clone(),
        out.strides.clone(),
        dtypes.as_global_elems(),
        address_type,
        lhs.scheme(),
        rhs.scheme(),
    )?;

    if problem.k < 64 || problem.n < 64 {
        return Err(MatmulSetupError::InvalidConfig(Box::new(format!(
            "double tma mma tile64 requires k>=64 and n>=64, got (m,k,n)=({},{},{})",
            problem.m, problem.k, problem.n
        ))));
    }

    let tiling_scheme = TilingScheme::builder()
        .with_tile_size(TileSize::new(16, 8, 16))
        .with_partition_size(PartitionSize::new(1, 8, 4))
        .with_stage_size(StageSize::new(4, 1, 1))
        .build()
        .unwrap();

    let cube_count_strategy = match client.properties().hardware.num_streaming_multiprocessors {
        Some(num_sms) => CubeCountStrategy::Sm {
            num_sms,
            sm_usage: SmAllocation::Exact,
            cubes_first: true,
        },
        None => CubeCountStrategy::FromProblem,
    };
    let hypercube = HypercubeBlueprint::builder()
        .global_order(GlobalOrder::SwizzleRow(4))
        .cube_count_strategy(cube_count_strategy)
        .build();

    let mut builder =
        TilingBlueprint::builder(TileMatmulKind::Mma, tiling_scheme, plane_dim, &problem)
            .partition_buffering(PartitionBuffering::Double)
            .hypercube_blueprint(hypercube)
            .load_specialization_config(LoadFlows {
                lhs: InputLoadFlow::LoadOnly,
                rhs: InputLoadFlow::LoadOnly,
            });
    if TileMatmulKind::Mma.should_swizzle(client) {
        builder = builder.shared_swizzle(SwizzleModes {
            lhs: SwizzleMode::B128,
            rhs: SwizzleMode::B128,
            ..Default::default()
        });
    }

    Ok(Strategy::DoubleTmaMma(BlueprintStrategy::Forced(
        builder.build(),
    )))
}

#[allow(clippy::result_large_err)]
fn strategy_for_lane<R: Runtime>(
    lane: Lane,
    client: &ComputeClient<R>,
    lhs: &cubek::std::InputBinding<R>,
    rhs: &cubek::std::InputBinding<R>,
    out: &TensorBinding<R>,
    dtypes: &cubek::matmul::definition::MatmulElems,
) -> Result<cubek::matmul::launch::Strategy, cubek::matmul::definition::MatmulSetupError> {
    match lane {
        Lane::DoubleTmaMmaTile64 => {
            forced_double_tma_tile64_strategy(client, lhs, rhs, out, dtypes)
        }
        _ => Ok(lane.strategy()),
    }
}

/// Shared launch body for [`try_bf16_linear_cubek_launch`] and already-validated
/// cache hits via [`launch_lane_unchecked`].
#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_arguments)]
fn launch_bf16_cubek_inner<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m_pad: usize,
    k: usize,
    n: usize,
    lane: Lane,
    checked: bool,
) -> Result<Handle, cubek::matmul::definition::MatmulSetupError> {
    use cubecl::ir::{ElemType, FloatKind, StorageType};
    use cubek::matmul::definition::{MatmulElems, MatmulGlobalElems};
    use cubek::std::InputBinding;

    let bf = StorageType::Scalar(ElemType::Float(FloatKind::BF16));
    let f32s = StorageType::Scalar(ElemType::Float(FloatKind::F32));
    let out = client.empty(m_pad * n * core::mem::size_of::<f32>());

    // `[k, n]` strided `[1, k]` over a `[n, k]` row-major buffer: the same
    // bytes, read as the column-major B the product wants. No copy, no kernel.
    let lhs = InputBinding::new(binding::<R>(a, [m_pad, k], [k, 1]), bf);
    let rhs = InputBinding::new(binding::<R>(b, [k, n], [1, k]), bf);
    let outb = binding::<R>(&out, [m_pad, n], [n, 1]);
    let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: bf,
        rhs: bf,
        out: f32s,
    });
    if checked {
        guard_cubek_lane(client, &lhs, &rhs, &outb, &dtypes, lane)?;
    }
    let strategy = strategy_for_lane(lane, client, &lhs, &rhs, &outb, &dtypes)?;
    cubek::matmul::launch::launch_ref::<R>(&strategy, client, lhs, rhs, outb, &mut dtypes)?;
    Ok(out)
}

/// `out = a @ b^T` through `cubek`'s tuned matmul, with `a` and `b` BF16 and
/// `out` f32.
///
/// Same contract as [`bf16_linear_launch`] and deliberately the same signature,
/// so the two are interchangeable at every call site and the bench can A/B them
/// by swapping a function pointer.
///
/// Nothing here is padded. The hand kernel needs `m` a multiple of 16 because
/// its grid IS the tiling; this one bounds-checks its own tiles, so `m_pad` may
/// be the true `m`. It is still accepted as `m_pad` because the caller has one.
pub fn bf16_linear_cubek_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m_pad: usize,
    k: usize,
    n: usize,
    lane: Lane,
) -> Handle {
    try_bf16_linear_cubek_launch(client, a, b, m_pad, k, n, lane)
        .unwrap_or_else(|e| panic!("cubek matmul [{m_pad},{k}]x[{n},{k}]^T on {lane:?}: {e:?}"))
}

/// The same, returning the setup error instead of panicking on it.
///
/// Every `cubek` strategy declines some shapes -- a TMA lane wants alignments a
/// 258-wide router projection does not have, a gemv lane wants a small m -- and
/// "declines" is an answer, not a crash. The bench walks the whole enum and
/// needs to be told which ones answered.
#[allow(clippy::result_large_err)]
pub fn try_bf16_linear_cubek_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m_pad: usize,
    k: usize,
    n: usize,
    lane: Lane,
) -> Result<Handle, cubek::matmul::definition::MatmulSetupError> {
    // The one lane here that is not a `cubek` strategy. It declines the same
    // way they do -- with a setup error -- so the walk in `bf16_gemm` and the
    // bench's enum sweep both see it as just another candidate rather than as
    // a special case each has to know about.
    if lane == Lane::GemvRows {
        if !gemv_rows_takes(m_pad, k, n) {
            return Err(cubek::matmul::definition::MatmulSetupError::InvalidConfig(
                Box::new(format!(
                    "gemv rows takes 2..={GEMV_ROWS_MAX} rows and a k that divides {}, got \
                     (m,k,n)=({m_pad},{k},{n})",
                    GEMV_PLANE * gemv_vec()
                )),
            ));
        }
        return Ok(bf16_gemv_rows_launch(client, a, b, m_pad, k, n));
    }
    if lane == Lane::StagedRowsSplitK {
        let Some(plan) = staged_splitk_plan(m_pad, k, n) else {
            return Err(cubek::matmul::definition::MatmulSetupError::InvalidConfig(
                Box::new(format!(
                    "staged rows splitk takes 1..={STAGED_SPLITK_MAX_M} rows, n % {NTILE} == 0, \
                     k % {} == 0, got (m,k,n)=({m_pad},{k},{n})",
                    KTILE * STAGED_SPLITK_UNROLL
                )),
            ));
        };
        return Ok(bf16_linear_staged_splitk_launch_with(
            client, a, b, m_pad, k, n, plan,
        ));
    }
    launch_bf16_cubek_inner(client, a, b, m_pad, k, n, lane, true)
}

// ---------------------------------------------------------------------------
// The multi-row GEMV, which is the lane the verify band never had.
//
// `gemv plane par` reaches this part's memory roofline on one row (229 GB/s on
// `attn wq` against 149 for the best tiled lane, 240 on the 1.65 GB unembed
// against 168) and `GemvKind::from_problem` DECLINES m > 1. Everything below it
// is an MMA-tiled lane whose grid is `n / 8` cubes, which at `attn wr`'s n = 512
// is 64 cubes of one warp — not enough memory-level parallelism to stream a
// weight at roofline no matter how the tile is shaped. So the band `2 <= m < 16`
// had no lane that reads the weight ONCE at full bandwidth, and a second row
// cost what a whole second pass costs. That is not physics: a decode step is
// bound on WEIGHT BYTES, and a second row does not add any.
//
// This is `gemv plane par`'s own structure with `rows` accumulators instead of
// one. One plane per output column `n`, the plane's 32 units striding the weight
// row in 16-byte vectors so the read coalesces exactly as the gemv's does, and
// the SAME `bv` multiplied into every row of the activation before it is
// dropped. The weight crosses DRAM once for all `rows` rows; the activation is
// `rows * k * 2` bytes — 16 KiB at k = 4096, m = 2 — and is L2-resident for the
// whole launch, so the extra rows cost L2 traffic and FMAs, neither of which is
// the binding constraint.
//
// Arithmetic intensity at rows = 2, vec = 8: 16 FMAs per 16 bytes of DRAM, i.e.
// 0.5 FLOP/byte against a part that does 95.9 TFLOP/s on 273 GB/s (350
// FLOP/byte). It is bandwidth-bound by three orders of magnitude, which is the
// whole claim: row 2 is free if and only if it does not re-read the weight.

/// Units per plane. The hardware's warp on this part.
pub const GEMV_PLANE: usize = 32;

/// The widest `m` this lane will take.
///
/// [`MTILE`] is where [`PREFERENCE`]'s own measurement starts, so the band this
/// answers for is the same one [`PREFERENCE_NARROW`] answers for. Above it the
/// activation stops being L2-resident against the weight and a tiled lane's
/// m-tile reuse is the right structure again.
pub const GEMV_ROWS_MAX: usize = MTILE - 1;

/// `INK_GEMV_PLANES`, planes per cube. Default measured on this box.
fn gemv_planes() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("INK_GEMV_PLANES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8)
    })
}

/// `INK_GEMV_VEC`, BF16 elements per load. 8 is a 16-byte vector.
fn gemv_vec() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("INK_GEMV_VEC")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8)
    })
}

/// `INK_GEMV_ROWS=0` takes this lane out of [`PREFERENCE_NARROW`] entirely.
///
/// The A/B handle. It is the arm `scripts/bench-decode.sh` runs against a bare
/// one, and it is deliberately a removal rather than a reordering: the claim
/// being tested is that this lane exists, not that it is first.
fn gemv_rows_on() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("INK_GEMV_ROWS").as_deref() != Ok("0"))
}

/// Whether [`bf16_gemv_rows`] can take this shape.
///
/// `k` must divide the plane's stride because the k loop is not bounds-checked:
/// a decode step's k is 2048, 4096 or 8192 and every one of them is a multiple
/// of 256, so a check would cost an instruction per segment to protect a case
/// the model does not have. `n` needs nothing — the plane bounds-checks its own
/// column, which is what lets `n = 258` (the router) through.
pub fn gemv_rows_takes(m: usize, k: usize, _n: usize) -> bool {
    gemv_rows_on() && (2..=GEMV_ROWS_MAX).contains(&m) && k % (GEMV_PLANE * gemv_vec()) == 0
}

/// `out = a @ b^T` for `rows` rows, one plane per output column.
///
/// `a` is `[rows, k]` BF16, `b` is `[n, k]` BF16 (the checkpoint's own
/// `[out, in]`), `out` is `[rows, n]` f32.
///
/// The accumulation order is the gemv's: a `Vector<f32, NA>` per row carried
/// across the k segments, summed within the vector, then summed across the
/// plane. It is NOT the MMA lanes' order — those accumulate 16 k at a time in a
/// tensor-core accumulator — so the two disagree in the last bits of the
/// mantissa. There is no exactness requirement between BF16 lanes here and
/// never was; what is checked is that this tracks the tiled lane to the
/// tolerance BF16 inputs allow, in `gemv_rows_tracks_the_tiled_lane`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemv_rows<AB: Scalar + Cast, NA: Size>(
    a: &Array<Vector<AB, NA>>,
    b: &Array<Vector<AB, NA>>,
    out: &mut Array<f32>,
    #[comptime] size_k: usize,
    #[comptime] size_n: usize,
    #[comptime] rows: usize,
    #[comptime] vec: usize,
    #[comptime] planes: usize,
) {
    let lane = UNIT_POS_PLANE as usize;
    let plane = UNIT_POS_Y as usize;
    let n_pos = CUBE_POS_X as usize * planes + plane;

    if n_pos < size_n {
        let segs = comptime!(size_k / (32 * vec));
        let mut acc = Array::<Vector<f32, NA>>::new(rows);
        #[unroll]
        for r in 0..rows {
            acc[r] = Vector::<f32, NA>::cast_from(0.0f32);
        }

        let row_vecs = comptime!(size_k / vec);
        let brow_v = n_pos * row_vecs;
        for s in 0..segs {
            // The planes of a cube start at different k. Without it all eight
            // ask for the same activation vector in the same cycle and the
            // weight rows they stream are `k` apart, which is the access
            // pattern the gemv already swizzles away from.
            let seg = (s + plane) % segs;
            let kvec = seg * 32 + lane;
            let bv = Vector::<f32, NA>::cast_from(b[brow_v + kvec]);
            #[unroll]
            for r in 0..rows {
                let av = Vector::<f32, NA>::cast_from(a[r * row_vecs + kvec]);
                acc[r] += av * bv;
            }
        }

        #[unroll]
        for r in 0..rows {
            // `vector_sum` is scalar-out at the IR level even though its
            // Rust type is still a `Vector`; the cast is what `cubek`s own
            // gemv does with the same pair of calls.
            let total = f32::cast_from(plane_sum(Vector::vector_sum(acc[r])));
            if lane == 0 {
                out[r * size_n + n_pos] = total;
            }
        }
    }
}

/// Launch [`bf16_gemv_rows`] for a `[m, k] x [n, k]^T` product.
pub fn bf16_gemv_rows_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Handle {
    let vec = gemv_vec();
    let planes = gemv_planes();
    assert_eq!(
        k % (GEMV_PLANE * vec),
        0,
        "k {k} is not a multiple of the plane stride {}",
        GEMV_PLANE * vec
    );
    let out = client.empty(m * n * core::mem::size_of::<f32>());
    unsafe {
        bf16_gemv_rows::launch::<bf16, R>(
            client,
            CubeCount::Static(n.div_ceil(planes) as u32, 1, 1),
            CubeDim::new_2d(GEMV_PLANE as u32, planes as u32),
            vec,
            ArrayArg::from_raw_parts(a.clone(), m * k),
            ArrayArg::from_raw_parts(b.clone(), n * k),
            ArrayArg::from_raw_parts(out.clone(), m * n),
            k,
            n,
            m,
            vec,
            planes,
        )
    };
    out
}

// ---------------------------------------------------------------------------
// Which lane the forward actually runs.
//
// Measured on this box with `inkling_bf16_gemm_bench`, over the nine plain-BF16
// shapes a 20-layer node issues, summed per pass (synchronised, 30 iters at
// m=512 and 20 at m=16):
//
//   m = 512 (prefill)             m = 16 (decode)
//     double tma mma      84.8      double tma mma      36.1
//     simple tma mma      86.0      double cyclic mma   38.4
//     double cyclic mma  119.0      simple tma mma      38.6
//     hand mma          1176.3      hand mma            50.0
//
// `double tma mma` wins both ends, so it heads the preference list; the rest is
// a FALLBACK CHAIN, not a tuning surface. A strategy declines a shape it cannot
// tile or align, and declining is an answer -- the walk stops at the first one
// that takes the shape and the hand kernel, which takes every shape the forward
// issues, is the floor.
//
// The choice is cached per `(m, k, n)`: a probe costs a failed setup, and the
// forward issues the same handful of shapes tens of thousands of times.

/// The order [`bf16_gemm`] tries lanes in, unless `INK_GEMM` names one.
///
/// The TMA lanes head it, and they are the reason the alignment gate below is
/// not optional. A `cuTensorMap` requires a 16-byte-aligned global address; the
/// first attempt at this list died on "Tensor pointer must be 16 byte aligned"
/// during the layer uploads, because the weights are ALIASED out of the pile
/// mapping at whatever offset the leaf lies at and that seam only promises 4.
/// It is an ASYNC launch fault that poisons the server, so it cannot be caught
/// and retried -- the alignment has to be decided before the launch. With
/// `Bf16W::align` deciding it, a weight the TMA lane would fault on never
/// reaches this list at all, and the lane is safe on both bind arms.
/// It opens with a GEMV, and that is the decode step's whole story: a decode
/// step feeds ONE row, `gemv plane par` is the only routine here that reaches
/// this part's memory roofline on one row (219 GB/s on `attn wq` against 121
/// for the best tiled lane, 252 GB/s on the 134 MB `dense w13` against 120),
/// and it DECLINES the shape as soon as m grows. That decline used to be
/// described here as costing "a prefill pass one failed setup per shape and
/// nothing else", which is true at m = 512 and badly false at m = 2: the lane
/// below the gemv is the PREFILL lane, so a two-row pass fell all the way past
/// the widths in between and paid a fixed ~23 ms a node for it. That is what
/// [`PREFERENCE_NARROW`] is, and this list is now the m = 1 and m >= MTILE list
/// rather than the only one.
///
/// `simple vecmat` is deliberately NOT on the list: it is a hair slower than the
/// gemv at m=1 and it ACCEPTS m=16, where it is four times slower than the tiled
/// lanes -- a lane that takes a shape it should refuse is worse than one that
/// refuses a shape it could take. It is off [`PREFERENCE_NARROW`] for the same
/// reason, measured there.
///
/// It ends with `simple unit`, not the hand kernel. The hand kernel needs m
/// padded to 16 and the tuned lanes do not, so once [`rows_for`] stops padding
/// there is no unpadded fallback to the hand lane -- `simple unit` is the
/// routine `cubek`'s own `Auto` falls back to and it takes every shape.
const PREFERENCE: &[Lane] = &[
    Lane::GemvPlaneParallel,
    Lane::DoubleTmaMmaSpec,
    Lane::DoubleTmaMma,
    Lane::SimpleTmaMma,
    Lane::DoubleCyclicMma,
    Lane::SimpleCyclicMma,
    Lane::SpecializedCyclicCmma,
    Lane::SimpleCyclicCmma,
    Lane::SimpleUnit,
];

/// The order at `2 <= m < MTILE`, which is the width a speculative verify feeds.
///
/// [`PREFERENCE`] is an ORDER, and an order can only be right for one m. It was
/// written for a decode step, where `gemv plane par` is the answer, and the lane
/// below it -- `double tma mma spec` -- is the answer at a prefill. Between them
/// sits the width a verify pass actually feeds, and neither end of the list is
/// right there: `gemv plane par` DECLINES m > 1 outright
/// (`GemvKind::from_problem` requires m == 1 or n == 1), so the walk fell
/// straight through to the prefill lane and every BF16 weight in the model was
/// streamed at 80-120 GB/s instead of 220-250.
///
/// **That is what capped speculation at break-even.** The cost of the downgrade
/// is proportional to the model's WEIGHT BYTES, which is a constant of the model
/// and not a function of w, so it appeared as a fixed penalty the moment a pass
/// grew a second row -- and a fixed cost that does not scale with the work looks
/// like physics rather than like a list in the wrong order. Measured end to end
/// on this box, `INK_LAYERS=0:21 INK_REPEAT=1`, p50 over 12 warm passes:
///
///     w = 1, gemv lane reachable                73.2 ms
///     w = 1, INK_GEMM=double tma mma spec       98.2 ms   <- the lane, alone
///     w = 2, the order below unheaded          109.2 ms
///
/// 22.8 ms of the 36.0 ms step from w = 1 to w = 2 is that one lane. It is not a
/// property of the uncached lane either: the same A/B on the CACHED decode
/// (`INK_KV=1`, m = 1) costs 70.1 / 73.0 ms with the gemv lane and 96.2 / 93.3
/// without it, so a cached multi-row verify walks into the same wall.
///
/// ## Why this head, measured end to end and not in the harness
///
/// p50 over 12 warm passes, same node, same prompts, one column per head of
/// this list (`INK_GEMM_NARROW`), against the order as written and against a
/// per-shape auto-tuner:
///
///     w   as written   pk4 head   vecmat head   dcm head   per-shape tuner
///     1        73.2      (n/a)         (n/a)      (n/a)             83.4
///     2       109.2      101.0          98.1      104.3             97.2
///     3       115.8      102.0         140.7      110.9            109.7
///     5       125.8      116.3         200.3      123.3            117.3
///     8       134.4      133.6         195.0      131.8            133.8
///
/// Two recorded negatives in that table, and both are the reason this is a list
/// and not something cleverer.
///
/// `simple vecmat` is the best single choice at w = 2 and a disaster from w = 3
/// on, because its cost is linear in m where the tiled lanes' is flat to
/// [`MTILE`]. It is deliberately absent below: a lane that is right for one
/// width of a band and 1.5x wrong for the rest of it is worse than one that is
/// second-best everywhere.
///
/// A per-shape AUTO-TUNER -- time all thirteen candidate lanes on the real
/// operands at first touch, keep the fastest per `(m, k, n)` -- was built and
/// measured worse. It costs 10.2 ms a pass at m = 1 (83.4 against 73.2), where
/// it abandons `gemv plane par` for seven of the nine shapes because in
/// isolation the lanes come out within a percent of each other and the pass says
/// otherwise; and it loses to this list at w = 3 and w = 5. A GEMM timed alone
/// is a GEMM that had the whole device, and four of a layer's projections are
/// independent and overlap. An isolated timer cannot see that, so the selection
/// stays a measured order and the measurement stays end to end.
///
/// The band stops at [`MTILE`] because that is where [`PREFERENCE`]'s own
/// measurement starts (its comment reports m = 512 and m = 16), and starts at 2
/// because m = 1 is the one width [`PREFERENCE`] was written for.
const PREFERENCE_NARROW: &[Lane] = &[
    Lane::GemvRows,
    Lane::StagedRowsSplitK,
    Lane::OrderedDoubleMmaPk4,
    Lane::DoubleCyclicMma,
    Lane::DoubleHybridMma,
    Lane::OrderedDoubleMma,
    Lane::SimpleTmaMma,
    Lane::DoubleTmaMmaSpec,
    Lane::DoubleTmaMma,
    Lane::SimpleCyclicMma,
    Lane::SpecializedCyclicCmma,
    Lane::SimpleCyclicCmma,
    Lane::SimpleUnit,
];

/// `INK_GEMM_NARROW=<lane name>`, parsed once: a lane to put at the head of
/// [`PREFERENCE_NARROW`]. It is how the table in that doc comment was produced
/// without a rebuild per arm, and it is the A/B handle for the next person who
/// wants to move the head.
fn narrow_head() -> Option<Lane> {
    use std::sync::OnceLock;
    static HEAD: OnceLock<Option<Lane>> = OnceLock::new();
    *HEAD.get_or_init(|| {
        let name = std::env::var("INK_GEMM_NARROW").ok()?;
        Some(Lane::from_name(&name).unwrap_or_else(|| {
            panic!(
                "INK_GEMM_NARROW={name} names no lane; the lanes are: {}",
                Lane::ALL
                    .iter()
                    .map(|l| l.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }))
    })
}

/// Narrow rows up to this width prefer [`Lane::GemvRows`] on wide outputs
/// (`n > 128`, `k % 256 == 0`); above it `bf16_gemv_rows`'s scalar-FMA
/// accumulator pressure (`8 * m` f32 regs/thread) trails [`Lane::StagedRowsSplitK`].
const GEMV_ROWS_PREF_MAX: usize = 8;

/// Skinny outputs at or below this width launch `<= 16` CTAs under
/// [`Lane::GemvRows`] (underfilling GB10's 48 SMs), so [`Lane::StagedRowsSplitK`]
/// leads via Split-K even at `m = 2..=8`.
const GEMV_ROWS_SKINNY_N: usize = 128;

/// The order to walk for an `m`-row activation.
///
/// Decode (`m = 1`), narrow verification (`2..=8`), medium rows (`9..=64`),
/// and long prefill (`> 64`) need different orders. Cold-DRAM sweeps on GB10
/// show [`Lane::GemvRows`] stays near roofline (222-250 GB/s) for `m = 2..=8`
/// on wide outputs (`n > 128`, `k % 256 == 0`), while [`Lane::StagedRowsSplitK`]
/// beats it for `m = 9..=16` (1.12x-1.32x at `m = 12`, and 1.21x-8.87x over
/// `DoubleTmaMmaSpec` at `m = 16`), skinny outputs (`n <= 128`, 1.52x-1.89x),
/// and non-256-aligned `k` like `k = 64` (2.34x-2.79x). Returned by value:
/// the walk runs only on a cache MISS, once per distinct `(m, k, n)` in a process.
fn preference(m: usize, n: usize) -> Vec<Lane> {
    if (GEMV_ROWS_PREF_MAX + 1..=4 * MTILE).contains(&m) {
        let mut v = PREFERENCE.to_vec();
        v.insert(0, Lane::OrderedDoubleMmaPk4);
        v.insert(0, Lane::StagedRowsSplitK);
        return v;
    }
    if m > 4 * MTILE && m.div_ceil(256) * n.div_ceil(128) < 48 {
        let mut v = PREFERENCE.to_vec();
        v.insert(0, Lane::DoubleTmaMmaTile64);
        return v;
    }
    if !(2..=GEMV_ROWS_PREF_MAX).contains(&m) {
        return PREFERENCE.to_vec();
    }
    let mut v = PREFERENCE_NARROW.to_vec();
    if n <= GEMV_ROWS_SKINNY_N {
        v.retain(|&l| l != Lane::StagedRowsSplitK);
        v.insert(0, Lane::StagedRowsSplitK);
    }
    if let Some(head) = narrow_head() {
        v.retain(|&l| l != head);
        v.insert(0, head);
    }
    v
}

/// The alignment a weight needs before the tuned lanes may touch it.
pub const MIN_TUNED_ALIGN: usize = 16;

/// How many rows the lane will compute for an `m`-row activation.
///
/// The hand kernel's grid IS its tiling, so it needs `m` rounded up to
/// [`MTILE`] and the caller slices the padding off afterwards. The tuned lanes
/// bounds-check their own tiles and take `m` as it stands — which is not a
/// tidiness point. A decode step feeds ONE row, and padding it to sixteen both
/// multiplied fifteen rows of zeros by every weight in the model and, far worse,
/// HID `m = 1` from the gemv routines: they decline m=16, so the padding was
/// the reason the fastest decode kernel on this box was never reachable.
pub fn rows_for(align: usize, m: usize) -> usize {
    // `INK_GEMM=hand mma` is an A/B arm and it has to get its padding, or the
    // one thing it exists to be compared against cannot run. Asking
    // [`forced_lane`] here rather than assuming is the same discipline the
    // alignment check is: the padding is the LANE's requirement, so the lane
    // decides it.
    if align >= MIN_TUNED_ALIGN && forced_lane() != Some(Lane::Hand) {
        m
    } else {
        m.div_ceil(MTILE) * MTILE
    }
}

impl Lane {
    /// The inverse of [`Lane::name`], for `INK_GEMM`.
    pub fn from_name(s: &str) -> Option<Lane> {
        Lane::ALL.iter().copied().find(|l| l.name() == s)
    }
}

/// `INK_GEMM`, parsed once. `None` means "walk [`PREFERENCE`]".
fn forced_lane() -> Option<Lane> {
    use std::sync::OnceLock;
    static FORCED: OnceLock<Option<Lane>> = OnceLock::new();
    *FORCED.get_or_init(|| {
        let name = std::env::var("INK_GEMM").ok()?;
        Some(Lane::from_name(&name).unwrap_or_else(|| {
            panic!(
                "INK_GEMM={name} names no lane; the lanes are: {}",
                Lane::ALL
                    .iter()
                    .map(|l| l.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }))
    })
}

/// The per-shape decision, read or written through the one map that holds it.
fn lane_cache(shape: (usize, usize, usize), set: Option<Lane>) -> Option<Lane> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize, usize), Lane>>> = OnceLock::new();
    let mut map = CACHE
        .get_or_init(Default::default)
        .lock()
        .expect("lane cache");
    match set {
        Some(lane) => {
            map.insert(shape, lane);
            Some(lane)
        }
        None => map.get(&shape).copied(),
    }
}

// ---------------------------------------------------------------------------
// The TIMED lane choice, and the recorded negative it has to answer for.
//
// The walk above caches the first lane that does not ERROR. That is a
// correctness filter wearing a performance filter's name: nothing in it
// measures, so `bf16_gemm`'s own claim to run "on the fastest lane this box has
// for the shape" was true only where the static order happened to be right.
//
// [`PREFERENCE_NARROW`]'s doc records a per-shape auto-tuner that was built and
// measured WORSE end to end, and this one is not a retry of it -- it is built
// around the three things that table says went wrong:
//
//   * It cost 10.2 ms a pass at m = 1, where it abandoned `gemv plane par` for
//     seven of nine shapes. So [`Autotune::Narrow`] -- what `INK_GEMM_AUTOTUNE=1`
//     turns on -- does not tune m = 1 at all. The m = 1 order is the one width
//     [`PREFERENCE`] was actually measured for; there is nothing to find there
//     and a recorded 10.2 ms to lose. `INK_GEMM_AUTOTUNE=all` opens it anyway,
//     for whoever wants to re-measure that claim rather than inherit it.
//   * "In isolation the lanes come out within a percent of each other and the
//     pass says otherwise." So a win under [`AUTOTUNE_MARGIN`] is not a win: the
//     static head is kept unless the timer beats it by more than the isolated
//     timer's own credibility. A tuner that switches lanes on a 1% isolated
//     margin is reporting its noise floor as a decision.
//   * "A GEMM timed alone is a GEMM that had the whole device, and four of a
//     layer's projections are independent and overlap." That one is NOT fixed
//     here and cannot be from inside a single call. It is why this is default
//     OFF and ablatable: the arbiter is `scripts/bench-decode.sh` with an
//     `INK_GEMM_AUTOTUNE=1` arm against a bare one, not this file.
//
// ## The L2 hazard, which `inkling_bf16_gemm_bench` warns about by name
//
// That binary's doc: "Looping one weight buffer makes anything under a few tens
// of MB L2-resident ... so exactly the shapes with the least grid parallelism --
// the ones an access-pattern change is aimed at -- are the ones this harness
// hands a warm cache." This loop has the same shape and therefore the same
// hazard, and it is worse here because the bias is not uniform across lanes: a
// bandwidth-bound lane gains more from a resident weight than a compute-bound
// one, so a warm cache does not merely inflate every candidate, it REORDERS
// them. Three things narrow it and none of them closes it:
//
//   * Round-robin, not all-iters-of-A-then-B. Every candidate is timed once per
//     round, so whatever the cache and the clocks are doing across the tune is
//     common-mode instead of accruing to whoever went first.
//   * The MEDIAN of the rounds, never the minimum. The minimum sample is the
//     most cache-flattered one by construction.
//   * Round 0 is discarded: it is the round that compiles the kernel.
//
// What survives is that every candidate is judged on a weight the previous
// candidate just streamed. In a real pass 4 GiB of other weights cycle through
// between two touches of the same one, and no timer that runs inside one call
// can reproduce that. So the pick is a WARM-CACHE pick, it is labelled as one,
// and it is only evidence once an end-to-end A/B agrees with it.

// ## What it found, and what that is worth
//
// `inkling_gemm_autotune_gate 2,3,4,5,8 --core`, DGX Spark GB10, 2026-08-25.
// Per shape and width: which lane the static walk takes, which lane a timed
// walk takes. Three shapes that dominate a pass, the five verify widths.
//
// FRAMING: per-GEMM ISOLATED timings, microseconds per call, on a looped
// weight, on a box with no other GPU compute but other agents' build load.
// They rank lanes at one shape. They are NOT a throughput claim, and nothing
// below says a pass gets faster.
//
//     run   rotation  iters  disagreeing pairs   spread of the deltas
//       1   no            2      12 of 15            10% .. 66%
//       2   no            2      15 of 15            12% .. 67%
//       4   YES           8      10 of 15             4% .. 52%
//       5   YES           8       6 of 15             4% .. 14%
//
// Runs 1 and 2 said the static head is wrong everywhere by a wide margin. Runs
// 4 and 5 are the same code as each other and say something much weaker. The
// difference between the two pairs is not the GEMMs, it is TWO INSTRUMENT
// BIASES that runs 1 and 2 contained:
//
//   * Fixed position. The head of the list was always the first candidate
//     timed in a round, and this part idles at 208 MHz and ramps to 2411 --
//     first-in-round is a seat, not a coincidence. Rotating removed it.
//   * A sync divided by two. The timed region ends in a sync whose cost is
//     charged to whatever it closes; over two iterations that overhead sits
//     inside the 45-350 us these GEMMs take. Over eight it does not.
//
// Neither bias was visible in runs 1 and 2. Both produced a large, consistent,
// entirely quotable effect. That is the whole reason this file now carries a
// plausibility guard, a margin, and a doc paragraph instead of a lane swap.
//
// ## Run 4 against run 5: the same code, twice
//
// The honest reading is the INTERSECTION, because 4 and 5 are replicates:
//
//     shape            m   run 4 pick               run 5 pick
//     attn wq          5   ordered double mma       double hybrid mma
//     attn wq          8   double hybrid mma        double tma mma spec
//     shared gate+up   8   double hybrid mma        specialized cyclic cmma
//     shared down      4   double hybrid mma        specialized cyclic cmma
//     shared down      5   ordered double mma       specialized cyclic cmma
//     shared down      8   specialized cyclic cmma  specialized cyclic cmma
//
// Six of fifteen pairs disagree with the static order in BOTH runs. In ONE of
// those six do the two runs name the same replacement. So:
//
//   * That the static head is not the timed winner at some verify widths
//     reproduces -- `shared down` at m = 4, 5, 8 and `attn wq` at m = 5, 8.
//   * WHICH lane should replace it does not reproduce at all. The challengers
//     are within a few percent of each other and of the run-to-run noise,
//     which is precisely what `PREFERENCE_NARROW`'s doc recorded about the
//     previous tuner: "in isolation the lanes come out within a percent of
//     each other and the pass says otherwise".
//   * The margins that survive are 4% to 14%, against 10% to 67% before the
//     instrument was fixed. An effect that shrinks fivefold when you correct
//     the timer is mostly timer.
//
// So a CHANGED row means "the isolated timer disagrees with the order here",
// not "the order is wrong here". `PREFERENCE_NARROW`'s end-to-end table
// measured the `pk4` head BEST at w = 2, 3 and 5 (101.0 / 102.0 / 116.3 ms
// against 109.2 / 115.8 / 125.8 for the list as written), and a lane that
// loses alone and wins in a pass is exactly what that doc predicted: "a GEMM
// timed alone is a GEMM that had the whole device, and four of a layer's
// projections are independent and overlap." Nothing here refutes that table.
// The arbiter is `scripts/bench-decode.sh` with an `INK_GEMM_AUTOTUNE=1` arm
// against a bare one, and until that runs this feature stays off.

/// What `INK_GEMM_AUTOTUNE` turns on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Autotune {
    /// The static orders decide everything. The default, and what every number
    /// recorded in this file was taken on.
    Off,
    /// Time the candidates in the verify band only, `2 <= m < MTILE` --
    /// [`PREFERENCE_NARROW`]'s band, which is the width a speculative verify
    /// feeds and the one nobody measured a per-shape order for.
    Narrow,
    /// Time them at every width, `m = 1` included. Re-opens the case the table
    /// in [`PREFERENCE_NARROW`] closed against.
    All,
}

/// `INK_GEMM_AUTOTUNE`, parsed once.
fn autotune() -> Autotune {
    use std::sync::OnceLock;
    static A: OnceLock<Autotune> = OnceLock::new();
    *A.get_or_init(
        || match std::env::var("INK_GEMM_AUTOTUNE").ok().as_deref() {
            None | Some("") | Some("0") | Some("off") => Autotune::Off,
            Some("1") | Some("on") | Some("narrow") => Autotune::Narrow,
            Some("all") => Autotune::All,
            Some(other) => {
                panic!("INK_GEMM_AUTOTUNE={other}: want 0/off, 1/on/narrow, or all")
            }
        },
    )
}

/// A `usize` knob read straight from the environment.
///
/// Not cached: every caller here runs once per distinct shape in a process, so
/// a `getenv` is free and a `OnceLock` per knob is three lines that buy nothing.
///
/// Zero is a VALUE, not an absence: `INK_GEMM_AUTOTUNE_MARGIN=0` means "take
/// whatever the timer says", which is the ablation that shows what the margin
/// is worth. Filtering it out would have silently substituted the default and
/// made the ablation report the un-ablated arm.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Round-robin rounds, of which the first is discarded. `INK_GEMM_AUTOTUNE_ROUNDS`.
const AUTOTUNE_ROUNDS: usize = 4;
/// Launches per candidate per round. `INK_GEMM_AUTOTUNE_ITERS`.
///
/// Eight and not two, because the timed region ends in a SYNC and the sync's
/// own cost is charged to whatever it closes. The narrow-width GEMMs here run
/// 45-350 us; a fixed sync overhead divided by two iterations sits inside that
/// range and compresses the differences the tune exists to see. Divided by
/// eight it does not.
///
/// It is the wrong direction for the L2 hazard -- eight consecutive touches of
/// one weight are more resident than two -- and that is the trade this knob
/// exists to let the next person re-take. The compression is symmetric and
/// cannot invert a ranking; the cache bias can.
const AUTOTUNE_ITERS: usize = 8;
/// How far under the static head's time a challenger must land to take the
/// shape, as a fraction. `INK_GEMM_AUTOTUNE_MARGIN` (in percent).
///
/// 3% because the recorded failure of the previous tuner was believing a 1%
/// isolated margin. This is not a tuning parameter, it is the isolated timer's
/// declared credibility, and a candidate that cannot clear it has told us
/// nothing the static order did not already say.
const AUTOTUNE_MARGIN: f64 = 0.03;

/// The most weight bandwidth a sample may imply before it is not a sample.
///
/// DRAM on this part tops out near 273 GB/s and L2 is faster than DRAM, so a
/// real number is allowed to exceed the DRAM figure -- that is the whole L2
/// hazard above. Nothing is allowed to exceed SEVEN TIMES it: a sample there
/// means the timer closed before the work did, i.e. the sync did not sync, and
/// the entire tune is measuring enqueue. The autotune declines the shape rather
/// than ranking noise.
const AUTOTUNE_MAX_GBS: f64 = 2000.0;

/// `INK_GEMM_AUTOTUNE_LOG=1`: print the ranking per shape on stderr.
fn autotune_log() -> bool {
    std::env::var("INK_GEMM_AUTOTUNE_LOG").is_ok_and(|v| v == "1" || v == "on")
}

/// The tune's settings as they will actually be used: rounds, iters, margin.
///
/// Exists because a report that states its framing from the ENV -- "or the
/// default, which is 2" -- states the framing of a build it is not running.
/// `inkling_gemm_autotune_gate` printed exactly that: "iters 2 per round" on a
/// run doing eight, on the day the default changed. A framing rule read off a
/// literal in a format string is not a framing rule, it is a guess that looks
/// like one, and it is worse than none because it is quotable.
pub fn autotune_params() -> (usize, usize, f64) {
    (
        env_usize("INK_GEMM_AUTOTUNE_ROUNDS", AUTOTUNE_ROUNDS).max(2),
        env_usize("INK_GEMM_AUTOTUNE_ITERS", AUTOTUNE_ITERS).max(1),
        env_usize(
            "INK_GEMM_AUTOTUNE_MARGIN",
            (AUTOTUNE_MARGIN * 100.0) as usize,
        ) as f64
            / 100.0,
    )
}

/// The candidates for a shape: the static order, minus the lanes that decline it.
///
/// The order is preserved, so `.first()` is exactly what the static walk in
/// [`bf16_gemm`] would have cached.
fn candidates<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<Lane> {
    preference(m, n)
        .into_iter()
        .filter(|&lane| try_bf16_linear_cubek_launch(client, a, b, m, k, n, lane).is_ok())
        .collect()
}

/// The lane the STATIC order takes for this shape: the first one that accepts it.
///
/// Exposed so a gate can print the two picks side by side without re-deriving
/// the walk and without the two derivations being able to drift apart.
pub fn static_lane<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Option<Lane> {
    candidates(client, a, b, m, k, n).first().copied()
}

/// The lane a TIMED walk picks, and every candidate's median seconds, ranked.
///
/// `None` means the tune declined: no candidate accepted the shape, only one
/// did (nothing to choose), or a sample implied more bandwidth than the machine
/// has, which says the timing loop is not measuring the work. Every `None`
/// leaves the caller on the static order, which is the arm all the recorded
/// numbers were taken on.
///
/// Ignores `INK_GEMM_AUTOTUNE` -- the gate decides who calls this, so a gate
/// binary can ask for the tuned pick without turning it on for the forward.
pub fn tuned_lane<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Option<(Lane, Vec<(Lane, f64)>)> {
    let cands = candidates(client, a, b, m, k, n);
    let head = *cands.first()?;
    if cands.len() == 1 {
        return Some((head, vec![(head, f64::NAN)]));
    }
    let (rounds, iters, margin) = autotune_params();

    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); cands.len()];
    for round in 0..rounds {
        // ROTATE the starting candidate every round. Round-robin alone still
        // pins each lane to a fixed POSITION, and position is not neutral: this
        // part idles at 208 MHz and ramps, so whoever is timed first in a round
        // is timed at a lower clock than whoever is timed last. The static head
        // heads the list, so it was always in that seat -- and the first run of
        // `inkling_gemm_autotune_gate` duly reported it losing 12 of 15
        // shape/width pairs, which is exactly what a position bias looks like
        // when the list has a fixed head. Rotating makes position common-mode
        // the same way round-robin makes cache state common-mode.
        for step in 0..cands.len() {
            let slot = (step + round) % cands.len();
            let lane = cands[slot];
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let h = launch_lane_unchecked(client, a, b, m, k, n, lane);
                core::hint::black_box(&h);
            }
            // THE SYNC. Without it this times the enqueue, which is the failure
            // the plausibility guard below exists to catch rather than trust.
            // A four-byte read rather than the output: `read_one` copies the
            // whole buffer back, and the unembed's output is 3.2 MB that would
            // be charged to the GEMM. The read is ordered behind the launches
            // on this thread's stream, which is what makes it a barrier -- the
            // same idiom `inkling_membw` uses to close its upload timer.
            let _ = client.read_one(client.empty(4));
            let secs = t0.elapsed().as_secs_f64() / iters as f64;
            // Round 0 compiled the kernels. It is not a measurement of them.
            if round > 0 {
                samples[slot].push(secs);
            }
        }
    }

    let mut ranked: Vec<(Lane, f64)> = cands
        .iter()
        .zip(samples.iter())
        .map(|(&lane, s)| {
            let mut v = s.clone();
            v.sort_by(|x, y| x.partial_cmp(y).expect("no NaN in a duration"));
            (lane, v[v.len() / 2])
        })
        .collect();

    // The plausibility guard. A weight bandwidth the machine cannot reach is
    // not a fast lane, it is a broken timer, and ranking on it would cache a
    // decision made out of noise for the life of the process.
    let weight_bytes = (n * k * 2) as f64;
    for &(lane, secs) in &ranked {
        let gbs = weight_bytes / secs / 1e9;
        if !secs.is_finite() || secs <= 0.0 || gbs > AUTOTUNE_MAX_GBS {
            eprintln!(
                "  INK_GEMM_AUTOTUNE: [{m},{k}]x[{n},{k}]^T on {} implies {gbs:.0} GB/s of \
                 weight, above the {AUTOTUNE_MAX_GBS:.0} GB/s ceiling -- the timer is not \
                 measuring the work. Falling back to the static order.",
                lane.name()
            );
            return None;
        }
    }

    ranked.sort_by(|x, y| x.1.partial_cmp(&y.1).expect("no NaN in a duration"));
    let (best, best_s) = ranked[0];
    let head_s = ranked
        .iter()
        .find(|(l, _)| *l == head)
        .map(|(_, s)| *s)
        .expect("the head is a candidate");
    // Under the margin the timer has not said anything the static order did not.
    let pick = if best != head && (head_s - best_s) / head_s > margin {
        best
    } else {
        head
    };

    if autotune_log() {
        eprintln!(
            "  INK_GEMM_AUTOTUNE m {m} k {k} n {n}: static `{}` {:.1} us, best `{}` {:.1} us \
             ({:+.1}%), margin {:.0}% -> `{}`{}",
            head.name(),
            head_s * 1e6,
            best.name(),
            best_s * 1e6,
            100.0 * (best_s - head_s) / head_s,
            margin * 100.0,
            pick.name(),
            if pick == head { "" } else { "  CHANGED" },
        );
        for (lane, secs) in &ranked {
            eprintln!(
                "      {:<24} {:>9.1} us   {:>7.1} GB/s of weight",
                lane.name(),
                secs * 1e6,
                weight_bytes / secs / 1e9
            );
        }
    }
    Some((pick, ranked))
}

/// Launch one lane, validating non-TMA multi-stage `cubek` lanes against the
/// odd-stage-K guard before launching.
fn launch_lane<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
    lane: Lane,
) -> Handle {
    match lane {
        Lane::Hand => bf16_linear_launch(client, a, b, m, k, n),
        Lane::GemvRows => bf16_gemv_rows_launch(client, a, b, m, k, n),
        Lane::StagedRowsSplitK => bf16_linear_staged_splitk_launch(client, a, b, m, k, n),
        _ => bf16_linear_cubek_launch(client, a, b, m, k, n, lane),
    }
}

/// Launch one lane already validated for `(m, k, n)` (a [`lane_cache`] hit or a
/// [`tuned_lane`] candidate that already passed [`try_bf16_linear_cubek_launch`]),
/// avoiding per-launch blueprint re-expansion on the hot path.
fn launch_lane_unchecked<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
    lane: Lane,
) -> Handle {
    match lane {
        Lane::Hand => bf16_linear_launch(client, a, b, m, k, n),
        Lane::GemvRows => bf16_gemv_rows_launch(client, a, b, m, k, n),
        Lane::StagedRowsSplitK => bf16_linear_staged_splitk_launch(client, a, b, m, k, n),
        _ => launch_bf16_cubek_inner(client, a, b, m, k, n, lane, false)
            .unwrap_or_else(|e| panic!("cubek matmul [{m},{k}]x[{n},{k}]^T on {lane:?}: {e:?}")),
    }
}

/// `out = a @ b^T` for BF16 operands and an f32 accumulator, on the first lane
/// of the measured ORDER for the shape that accepts it.
///
/// Not "the fastest lane this box has for the shape", which is what this said
/// until 2026-08-25 and was never what it did: [`preference`] is a list whose
/// ORDER was measured end to end at m = 1, m = 2..8 and m = 512, and the walk
/// below caches the first entry that does not return a setup error. That is the
/// right default -- it is the only selection an end-to-end A/B has ever ratified
/// -- but a shape whose right answer differs from the order's is a shape this
/// gets wrong, silently and for the life of the process. `INK_GEMM_AUTOTUNE=1`
/// times the candidates instead; see [`Autotune`] for what that buys and, more
/// to the point, for what it has already been measured to cost.
///
/// `a` is `[m, k]`, `b` is `[n, k]` (the checkpoint's own orientation) and the
/// result is `[m, n]` f32.
pub fn bf16_gemm<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    m: usize,
    k: usize,
    n: usize,
    align: usize,
) -> Handle {
    // A weight the tuned lane would fault on goes to the hand kernel, which
    // loads 4 bytes at a time and takes any 4-aligned address. This is a
    // per-WEIGHT decision and not a per-shape one: two `[4096, 4096]`
    // projections in the same layer land at different offsets in the mapping.
    if align < MIN_TUNED_ALIGN {
        HAND[2].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        return bf16_linear_launch(client, a, b, m, k, n);
    }
    let shape = (m, k, n);
    if let Some(lane) = forced_lane() {
        if lane == Lane::Hand {
            HAND[3].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            return bf16_linear_launch(client, a, b, m, k, n);
        }
        if lane_cache(shape, None) == Some(lane) {
            return launch_lane_unchecked(client, a, b, m, k, n, lane);
        }
        let h = launch_lane(client, a, b, m, k, n, lane);
        lane_cache(shape, Some(lane));
        return h;
    }
    if let Some(lane) = lane_cache(shape, None) {
        return launch_lane_unchecked(client, a, b, m, k, n, lane);
    }
    // First sight of this shape. With `INK_GEMM_AUTOTUNE` on, TIME the order
    // rather than walking it -- see the block above for what that does and does
    // not establish, and for why the band is the verify band by default. The
    // tune costs one burst of launches per distinct `(m, k, n)` in a process and
    // is cached exactly like the static pick, on the same map.
    let tune = match autotune() {
        Autotune::Off => false,
        Autotune::Narrow => (2..MTILE).contains(&m),
        Autotune::All => true,
    };
    if tune {
        if let Some((lane, _ranked)) = tuned_lane(client, a, b, m, k, n) {
            lane_cache(shape, Some(lane));
            return launch_lane_unchecked(client, a, b, m, k, n, lane);
        }
    }
    for lane in preference(m, n) {
        if let Ok(h) = try_bf16_linear_cubek_launch(client, a, b, m, k, n, lane) {
            lane_cache(shape, Some(lane));
            return h;
        }
    }
    unreachable!("every order ends with `simple unit`, which takes every shape")
}

/// `out = a @ b^T` through `cubek`'s tuned matmul with `b` an **NVFP4** weight.
///
/// The hand 4-bit lanes ([`super::w4a16gemm::w4a16_linear`],
/// [`super::fp4gemm::fp4_linear`]) are one warp per 16x8 output tile, so every
/// warp streams its own eight weight rows and the memory system sees 32-byte
/// reads 2048 bytes apart. At the head's shape that measures ~100 GB/s against
/// 170 for a fully coalesced read of the same bytes, and neither occupancy,
/// instruction count nor load width moves it — the record is in
/// `w4a16gemm`'s own header. What moves it is coalescing, and coalescing needs
/// a cooperative stage through shared memory.
///
/// `cubek` already has one, and it already takes a quantised operand:
/// `InputBinding::Quantized` dequantises on the GLOBAL READ, inside the tuned
/// tiling, and writes BF16 into the stage. So the weight crosses DRAM at four
/// bits and the MMA is the ordinary `bf16 x bf16 -> f32` one. There is no
/// four-bit tensor-core math on this path and no shared-memory saving; the win
/// is the DRAM read, which is the whole of decode's cost.
///
/// **Not every lane accepts it.** The TMA and async-copy loaders reject a
/// quantised operand outright ("TMA doesn't support dequantizing on global
/// read"), which retires `double tma mma` — the lane that wins both ends of the
/// plain-BF16 bench. The sync loaders take it: `SimpleCyclicMma`,
/// `DoubleCyclicMma`, `OrderedDoubleMma`, the tilewise and hybrid families, and
/// the unit lanes. `GemvUnitPerpendicular` must be avoided: it wants a
/// contiguous batch layout, a packed weight is not one, and it will silently
/// `into_contiguous` the entire 392 MiB table on every call.
///
/// ## The layout, which is where this goes wrong quietly
///
/// `b` is the checkpoint's own `[n, k/8]` row-major `u32` and `b_sc` its
/// `[n, k/16]` E4M3 — unchanged, uncopied. They are re-described as the
/// column-major `[k, n]` B operand the product wants:
///
/// * `QuantStore::PackedU32(1)` — the argument is a REVERSE dim index, so 1 is
///   the `k` axis of the logical `[k, n]`, and it also *decides* the matrix
///   layout (0 row-major, 1 column-major) rather than the strides deciding it.
/// * `QuantLevel::block([16, 1])` — `[block_row, block_col]` over `[k, n]`. A
///   one-element `block([16])` unsqueezes at the FRONT and means "16 along n",
///   which is the wrong axis and fails silently.
/// * `data` carries the PACKED shape and strides in `u32` words; `scale` the
///   BLOCK shape and strides in E4M3 elements. No fractional stride is needed
///   because the layout divides the logical coordinate by the packing factor
///   before multiplying by the stride.
/// * `MatmulElems` still names `rhs: bf16` — that is the DEQUANTISED type, and
///   it is what makes the stage and the MMA BF16.
///
/// The nibble order matches: `e2m1x2`'s low nibble is the lowest index, which
/// is [`super::nvfp4`]'s convention and the checkpoint's.
///
/// ## What it measures, which is why nothing calls it
///
/// At the head's own shape — `m_pad = 16`, `k = 4096`, `n = 201024`, min of
/// four warm launches, launch + sync, GB10, GPU otherwise idle — in one
/// process, with the hand lanes and a plain-BF16 control on the same tuned
/// strategies:
///
/// ```text
///   lane                              ms      over its own bytes
///   cubek bf16  double tma mma       9.52     173.1 GB/s  (1.53 GiB)
///   cubek bf16  simple cyclic mma   18.19      90.5 GB/s  (1.53 GiB)
///   cubek bf16  auto                17.52      94.0 GB/s  (1.53 GiB)
///   cubek q4    simple cyclic mma   52.32       8.9 GB/s  (0.43 GiB)
///   cubek q4    auto                56.83       8.2 GB/s  (0.43 GiB)
///   cubek q4    double cyclic mma   91.17       5.1 GB/s  (0.43 GiB)
///   cubek q4    double tma mma      DECLINED: "TMA doesn't support dequantizing on global read"
///   hand w4a16_linear                4.70      98.5 GB/s  (0.43 GiB)
///   hand fp4_linear                  4.70      98.5 GB/s  (0.43 GiB)
///   coalesced read, no math          2.72     170.4 GB/s  (0.43 GiB)
/// ```
///
/// Three things fall out and they compound.
///
/// 1. **The tuned lane's 173 GB/s is TMA's**, not the tiling's. The best
///    non-TMA lane on the SAME BF16 weight is 90.5 GB/s — below what the hand
///    four-bit kernel already reaches.
/// 2. **A quantised operand disqualifies TMA**, by an explicit rejection in
///    `cubek`'s loader validation. So the 173 GB/s lane is unreachable with a
///    four-bit weight, by construction, not by tuning.
/// 3. **The dequantising read costs a further 2.9x in wall time** for a quarter
///    of the bytes: 52.3 ms against the BF16 sync lane's 18.2 on the same
///    strategy and shape. `cubek`'s own comment says why — it forces the RHS
///    vector size to 1 because "the large vector size resulting from
///    dequantizing ends up slower", which is a correctness patch, not a tuning.
///
/// So the honest reading of "163 GB/s BF16 against 74 GB/s four-bit" is not
/// that the hand kernels are leaving half the bandwidth on the floor to a lane
/// they could borrow. The hand four-bit head is **2.0x faster in wall time than
/// the tuned BF16 head** (4.70 ms against 9.52) and **11x faster than the best
/// tuned lane that will take its operand**. What it is leaving is the 1.7x
/// between its ~100 GB/s and the 170 GB/s a coalesced read of the same table
/// reaches — and that needs a staged, coalesced four-bit kernel written here,
/// with TMA and shared memory, not a `cubek` strategy.
///
/// Kept, not deleted, because "the tuned path is closed and here is the
/// measurement" is the expensive half of that finding.
///
/// `scale2` is applied by the caller, as it is on the hand lanes.
#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_arguments)]
pub fn try_w4a16_linear_cubek_launch<R: Runtime>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    b_sc: &Handle,
    m_pad: usize,
    k: usize,
    n: usize,
    lane: Lane,
) -> Result<Handle, cubek::matmul::definition::MatmulSetupError> {
    use cubecl::ir::{ElemType, FloatKind, StorageType, UIntKind};
    use cubecl::quant::scheme::{
        QuantLevel, QuantMode, QuantParam, QuantScheme, QuantStore, QuantValue,
    };
    use cubek::matmul::definition::{MatmulElems, MatmulGlobalElems};
    use cubek::std::InputBinding;

    let bf = StorageType::Scalar(ElemType::Float(FloatKind::BF16));
    let f32s = StorageType::Scalar(ElemType::Float(FloatKind::F32));

    let out = client.empty(m_pad * n * core::mem::size_of::<f32>());

    let scheme = QuantScheme::default()
        .with_value(QuantValue::E2M1)
        .with_param(QuantParam::UE4M3)
        .with_store(QuantStore::PackedU32(1))
        .with_level(QuantLevel::block([16u8, 1u8]))
        .with_mode(QuantMode::Symmetric);

    let lhs = InputBinding::new(binding::<R>(a, [m_pad, k], [k, 1]), bf);
    let rhs = InputBinding::Quantized {
        data: binding::<R>(b, [k / 8, n], [1, k / 8]),
        data_dtype: StorageType::Scalar(ElemType::UInt(UIntKind::U32)),
        scale: binding::<R>(b_sc, [k / 16, n], [1, k / 16]),
        scale_dtype: StorageType::Scalar(ElemType::Float(FloatKind::E4M3)),
        shape: [k, n].into(),
        scheme,
    };
    let outb = binding::<R>(&out, [m_pad, n], [n, 1]);

    let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: bf,
        rhs: bf,
        out: f32s,
    });
    guard_cubek_lane(client, &lhs, &rhs, &outb, &dtypes, lane)?;
    let strategy = strategy_for_lane(lane, client, &lhs, &rhs, &outb, &dtypes)?;
    cubek::matmul::launch::launch_ref::<R>(&strategy, client, lhs, rhs, outb, &mut dtypes)?;
    Ok(out)
}

#[cfg(all(test, feature = "inkling-cuda"))]
mod tests {
    use super::*;
    use crate::models::inkling::burn::linear_bf16 as burn_linear_bf16;
    use crate::models::inkling::seam::{Bk, client_of};
    use burn::tensor::{Tensor, TensorData};
    use cubecl::cuda::CudaRuntime;

    /// Deterministic pseudorandom f32 values rounded to BF16, zero-mean in [-1, 1].
    fn pseudo_bf16(len: usize, mut seed: u64) -> (Vec<f32>, Vec<u8>) {
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            // SplitMix64 step.
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            let b = bf16::from_f32(u * 2.0 - 1.0);
            vals.push(b.to_f32());
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        (vals, bytes)
    }

    /// Host f32 reference for `a [m, k] @ w [n, k]^T -> [m, n]`.
    fn host_matmul(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            let a_row = &a[r * k..(r + 1) * k];
            for c in 0..n {
                let w_row = &w[c * k..(c + 1) * k];
                let mut sum = 0.0f64;
                for i in 0..k {
                    sum += a_row[i] as f64 * w_row[i] as f64;
                }
                out[r * n + c] = sum as f32;
            }
        }
        out
    }

    fn row_max_rel(got: &[f32], expected: &[f32], r: usize, n: usize) -> f32 {
        let g = &got[r * n..(r + 1) * n];
        let e = &expected[r * n..(r + 1) * n];
        let row_scale = e.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())).max(1e-6);
        let mut worst = 0.0f32;
        for c in 0..n {
            let diff = (g[c] - e[c]).abs();
            let rel = diff / e[c].abs().max(row_scale * 1e-3);
            if rel > worst {
                worst = rel;
            }
        }
        worst
    }

    fn row_max_abs_over_scale(got: &[f32], expected: &[f32], r: usize, n: usize) -> f32 {
        let g = &got[r * n..(r + 1) * n];
        let e = &expected[r * n..(r + 1) * n];
        let scale = e.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())).max(1e-6);
        g.iter()
            .zip(e)
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()))
            / scale
    }

    fn read_f32(client: &ComputeClient<CudaRuntime>, h: Handle, len: usize) -> Vec<f32> {
        let raw = client.read_one(h).expect("read_one");
        let vals = f32::from_bytes(&raw);
        vals[..len].to_vec()
    }

    #[test]
    fn linear_bf16_matches_host_dot_across_k_and_m() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);

        let mut cases: Vec<(usize, usize, usize, usize)> = Vec::new();
        // Bug shapes: k=64, n in {128, 256}, m in {1, 2, 7, 16, 17}, align=16.
        for &n in &[128usize, 256] {
            for &m in &[1usize, 2, 7, 16, 17] {
                cases.push((m, 64, n, 16));
            }
        }
        // Odd/even multiples of stage_k=16/32/64/256, plus non-multiples.
        for &k in &[32usize, 48, 96, 128, 192, 256] {
            for &m in &[1usize, 2, 7, 16, 17] {
                cases.push((m, k, 128, 16));
            }
        }
        // Release shape control.
        for &m in &[1usize, 2, 7] {
            cases.push((m, 1152, 2304, 16));
        }
        // Medium-row dispatch boundaries, a narrow output, and a long-prefill control.
        for &m in &[17usize, 40, 64, 65] {
            cases.push((m, 2304, 24, 16));
            cases.push((m, 192, 128, 16));
        }
        cases.push((512, 128, 128, 16));
        // Unaligned weight control (hand lane).
        for &m in &[2usize, 7] {
            cases.push((m, 64, 128, 4));
        }

        let mut failures = Vec::new();
        for (idx, &(m, k, n, align)) in cases.iter().enumerate() {
            let (w_f32, w_bytes) = pseudo_bf16(n * k, 0x1000 + idx as u64);
            let (x_f32, x_bytes) = pseudo_bf16(m * k, 0x2000 + idx as u64);
            let expected = host_matmul(&x_f32, &w_f32, m, k, n);

            let w = Bf16W {
                h: client.create_from_slice(&w_bytes),
                n,
                k,
                align,
            };
            let x: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(x_f32.clone(), [m, k]), &dev);
            let y = burn_linear_bf16(x, &w).into_data().convert::<f32>();
            let got = y.as_slice::<f32>().unwrap();
            assert_eq!(got.len(), m * n);

            // Also verify linear_bf16_narrow (BF16 activation path).
            let a_h = client.create_from_slice(&x_bytes);
            let narrow_h = linear_bf16_narrow(&client, &a_h, &w, m);
            let narrow_got = read_f32(&client, narrow_h, m * n);

            let picked = if align < MIN_TUNED_ALIGN {
                Some(Lane::Hand)
            } else {
                static_lane(&client, &a_h, &w.h, m, k, n)
            };

            // Non-256-aligned release shape fast path must stay on StagedRowsSplitK.
            if (m, k, n, align) == (2, 1152, 2304, 16) || (m, k, n, align) == (7, 1152, 2304, 16) {
                assert_eq!(
                    picked,
                    Some(Lane::StagedRowsSplitK),
                    "release shape (m={m},k={k},n={n}) unexpectedly moved off StagedRowsSplitK"
                );
            }

            let mut bad_rows = Vec::new();
            let mut max_rel_all = 0.0f32;
            let mut max_rel_narrow = 0.0f32;
            for r in 0..m {
                let rel = row_max_abs_over_scale(got, &expected, r, n);
                let rel_n = row_max_abs_over_scale(&narrow_got, &expected, r, n);
                max_rel_all = max_rel_all.max(rel);
                max_rel_narrow = max_rel_narrow.max(rel_n);
                if rel > 1e-3 || rel_n > 1e-3 {
                    bad_rows.push((r, rel, rel_n));
                }
            }
            println!(
                "default m={m:<2} k={k:<4} n={n:<4} align={align:<2} lane={:<22} max_rel={max_rel_all:.5} narrow_rel={max_rel_narrow:.5} bad_rows={}",
                picked.map(|l| l.name()).unwrap_or("none"),
                bad_rows.len(),
            );
            if !bad_rows.is_empty() {
                failures.push(format!(
                    "(m={m},k={k},n={n},align={align},lane={:?}): bad_rows={bad_rows:?}",
                    picked.map(|l| l.name())
                ));
            }
        }

        // Autotune (`tuned_lane`) must also skip corrupt lanes on k=64.
        for &m in &[2usize, 7] {
            let (k, n) = (64usize, 128usize);
            let (w_f32, w_bytes) = pseudo_bf16(n * k, 0x5000 + m as u64);
            let (x_f32, x_bytes) = pseudo_bf16(m * k, 0x6000 + m as u64);
            let expected = host_matmul(&x_f32, &w_f32, m, k, n);
            let a_h = client.create_from_slice(&x_bytes);
            let b_h = client.create_from_slice(&w_bytes);
            if let Some((lane, _)) = tuned_lane(&client, &a_h, &b_h, m, k, n) {
                let out_h = launch_lane(&client, &a_h, &b_h, m, k, n, lane);
                let got = read_f32(&client, out_h, m * n);
                for r in 0..m {
                    let rel = row_max_abs_over_scale(&got, &expected, r, n);
                    if rel > 1e-3 {
                        failures.push(format!(
                            "tuned_lane(m={m},k={k},n={n}) picked {}: row {r} rel={rel:.5}",
                            lane.name()
                        ));
                    }
                }
            }
        }

        assert!(
            failures.is_empty(),
            "linear_bf16 disagreed with host f32 reference on {} case(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn every_cubek_lane_is_exact_or_declined_across_odd_stage_k() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);

        let mut shapes: Vec<(usize, usize, usize)> = Vec::new();
        for &k in &[32usize, 48, 64, 96, 128, 192, 256] {
            for &m in &[1usize, 2, 7, 16] {
                shapes.push((m, k, 128));
            }
        }
        shapes.push((2, 64, 256));
        shapes.push((7, 64, 256));

        let mut failures = Vec::new();
        for &(m, k, n) in &shapes {
            let (w_f32, w_bytes) = pseudo_bf16(n * k, 0xA000 + (m * 10000 + k * 10 + n) as u64);
            let (x_f32, x_bytes) = pseudo_bf16(m * k, 0xB000 + (m * 10000 + k * 10 + n) as u64);
            let expected = host_matmul(&x_f32, &w_f32, m, k, n);
            let a_h = client.create_from_slice(&x_bytes);
            let b_h = client.create_from_slice(&w_bytes);

            let m_pad = m.div_ceil(MTILE) * MTILE;
            let mut x_pad_bytes = x_bytes.clone();
            x_pad_bytes.resize(m_pad * k * 2, 0);
            let a_pad_h = client.create_from_slice(&x_pad_bytes);

            for &lane in Lane::ALL {
                let res = if lane == Lane::Hand {
                    Ok(bf16_linear_launch(&client, &a_pad_h, &b_h, m_pad, k, n))
                } else {
                    try_bf16_linear_cubek_launch(&client, &a_h, &b_h, m, k, n, lane)
                };
                match res {
                    Err(_) => {
                        // Declining an unsupported or odd-stage-K shape is valid.
                    }
                    Ok(out_h) => {
                        let got = read_f32(&client, out_h, m * n);
                        let mut max_rel = 0.0f32;
                        let mut bad_rows = Vec::new();
                        for r in 0..m {
                            let rel = row_max_abs_over_scale(&got, &expected, r, n);
                            max_rel = max_rel.max(rel);
                            if rel > 1e-3 {
                                bad_rows.push(r);
                            }
                        }
                        if !bad_rows.is_empty() {
                            let elem_rel0 = row_max_rel(&got, &expected, 0, n);
                            failures.push(format!(
                                "(m={m},k={k},n={n}) {}: max_rel={max_rel:.4} elem_rel0={elem_rel0:.2} bad_rows={bad_rows:?}",
                                lane.name()
                            ));
                        }
                    }
                }
            }
        }

        // Explicitly confirm the known odd-stage-K non-TMA multi-stage pairs are declined,
        // including m=1 (e.g. SpecializedCyclicCmma on k=32).
        let must_decline: &[(Lane, usize, usize, usize)] = &[
            (Lane::OrderedDoubleMmaPk4, 1, 64, 128),
            (Lane::OrderedDoubleMmaPk4, 2, 64, 128),
            (Lane::OrderedDoubleMmaPk4, 2, 192, 128),
            (Lane::DoubleCyclicMma, 2, 32, 128),
            (Lane::DoubleCyclicMma, 2, 96, 128),
            (Lane::DoubleHybridMma, 2, 32, 128),
            (Lane::OrderedDoubleMma, 2, 32, 128),
            (Lane::OrderedDoubleMmaPk2, 2, 96, 128),
            (Lane::SpecializedCyclicCmma, 1, 32, 128),
            (Lane::SpecializedCyclicCmma, 2, 32, 128),
            (Lane::DoubleUnit, 2, 48, 128),
            (Lane::DoubleVecMat, 2, 256, 128),
        ];
        for &(lane, m, k, n) in must_decline {
            let (_, w_bytes) = pseudo_bf16(n * k, 0xC000 + k as u64);
            let (_, x_bytes) = pseudo_bf16(m * k, 0xD000 + k as u64);
            let a_h = client.create_from_slice(&x_bytes);
            let b_h = client.create_from_slice(&w_bytes);
            if try_bf16_linear_cubek_launch(&client, &a_h, &b_h, m, k, n, lane).is_ok() {
                failures.push(format!(
                    "expected {} to decline odd-stage-K shape (m={m},k={k},n={n})",
                    lane.name()
                ));
            }
        }

        assert!(
            failures.is_empty(),
            "per-lane odd-stage-K check had {} failure(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    #[should_panic(expected = "odd stage count")]
    fn bf16_linear_cubek_launch_refuses_odd_stage_k() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);
        let (m, k, n) = (2usize, 64usize, 128usize);
        let (_, w_bytes) = pseudo_bf16(n * k, 0xE000);
        let (_, x_bytes) = pseudo_bf16(m * k, 0xF000);
        let a_h = client.create_from_slice(&x_bytes);
        let b_h = client.create_from_slice(&w_bytes);
        let _ = bf16_linear_cubek_launch(&client, &a_h, &b_h, m, k, n, Lane::OrderedDoubleMmaPk4);
    }

    #[test]
    fn staged_splitk_matches_host_across_mini_shapes_and_edges() {
        // Plan rejection edges and target-cube tiering (192 for m <= 16, 384 above).
        assert_eq!(staged_splitk_plan(0, 2304, 128), None);
        assert_eq!(staged_splitk_plan(STAGED_SPLITK_MAX_M + 1, 2304, 128), None);
        assert_eq!(staged_splitk_plan(40, 2304, 12), None); // n % 8 != 0
        assert_eq!(staged_splitk_plan(40, 96, 128), None); // k % 64 != 0
        assert_eq!(staged_splitk_plan(16, 3072, 2304).unwrap().k_splits, 1);
        assert_eq!(staged_splitk_plan(40, 3072, 2304).unwrap().k_splits, 2);

        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);

        // Cover every Mini projection shape, odd/non-16 row counts, skinny-N Split-K,
        // wide-N single-split, power-of-two k=4096 stagger, k=64 single-step, n=8 minimum-N,
        // and m up to 96.
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            // (m, k, n, target_cubes, unroll)
            (2, 4608, 64, 192, 4),   // narrow msg_down
            (4, 64, 4608, 192, 4),   // narrow msg_up
            (9, 3072, 2304, 192, 4), // narrow m=9 wo
            (12, 2304, 3072, 192, 4),
            (40, 64, 4608, 192, 4),  // messages up_proj (1 K-step, k_splits=1)
            (40, 2304, 24, 192, 4),  // sink (skinny N=24, k_splits=36)
            (40, 2304, 8, 192, 4),   // full k_proj/v_proj (minimum N=8, k_splits=36)
            (40, 2304, 128, 192, 4), // router (k_splits=12)
            (40, 2304, 384, 192, 4), // wr (k_splits=4)
            (40, 2304, 1024, 192, 4), // wk/wv (k_splits=2)
            (40, 2304, 2304, 192, 4), // square
            (40, 2304, 3072, 192, 4), // wq/gate_attn (k_splits=1)
            (40, 3072, 2304, 192, 4), // wo (k_splits=1)
            (40, 4608, 64, 192, 4),  // messages down_proj (k_splits=24)
            (40, 4096, 4096, 192, 4), // vision proj_in (power-of-two K)
            (40, 4096, 2304, 192, 4), // vision proj_out (power-of-two K)
            // Alternative plan knobs: unroll=8, target_cubes=0 (no split-K), target_cubes=384.
            (40, 2304, 3072, 0, 8),
            (40, 3072, 2304, 384, 4),
            (40, 4608, 64, 384, 8),
            // Row boundaries across m_tiles 1..=6.
            (1, 2304, 128, 192, 4),
            (16, 2304, 128, 192, 4),
            (17, 2304, 128, 192, 4),
            (32, 2304, 384, 192, 4),
            (33, 2304, 384, 192, 4),
            (64, 2304, 1024, 192, 4),
            (65, 256, 128, 192, 4),
            (96, 256, 128, 192, 4),
            // Edge K: 2 steps with k_splits=2, plus uneven remainder (5 steps / 3 splits, rem=2).
            (17, 128, 24, 192, 4),
            (1, 320, 8, 3, 4),
            (17, 320, 8, 3, 4),
        ];

        let mut failures = Vec::new();
        for (idx, &(m, k, n, target_cubes, unroll)) in cases.iter().enumerate() {
            let plan =
                staged_splitk_plan_with(m, k, n, target_cubes, unroll).unwrap_or_else(|| {
                    panic!(
                        "expected valid plan for (m={m},k={k},n={n},tc={target_cubes},u={unroll})"
                    )
                });
            let (w_f32, w_bytes) = pseudo_bf16(n * k, 0x7100 + idx as u64);
            let (x_f32, x_bytes) = pseudo_bf16(m * k, 0x8100 + idx as u64);
            let expected = host_matmul(&x_f32, &w_f32, m, k, n);
            let a_h = client.create_from_slice(&x_bytes);
            let b_h = client.create_from_slice(&w_bytes);

            let out1 = read_f32(
                &client,
                bf16_linear_staged_splitk_launch_with(&client, &a_h, &b_h, m, k, n, plan),
                m * n,
            );
            let out2 = read_f32(
                &client,
                bf16_linear_staged_splitk_launch_with(&client, &a_h, &b_h, m, k, n, plan),
                m * n,
            );
            if out1 != out2 {
                failures.push(format!(
                    "(m={m},k={k},n={n},plan={plan:?}): non-deterministic across repeat runs"
                ));
            }
            let mut max_rel = 0.0f32;
            let mut bad_rows = Vec::new();
            for r in 0..m {
                let rel = row_max_abs_over_scale(&out1, &expected, r, n);
                max_rel = max_rel.max(rel);
                if rel > 1e-3 {
                    bad_rows.push((r, rel));
                }
            }
            if !bad_rows.is_empty() {
                failures.push(format!(
                    "(m={m},k={k},n={n},plan={plan:?}): max_rel={max_rel:.5} bad_rows={bad_rows:?}"
                ));
            }
        }

        // Verify static preference resolves to StagedRowsSplitK on M=9..=64,
        // skinny outputs (n <= 128), and non-256-aligned k (e.g. k=64), while
        // keeping GemvRows on wide M=2..=8 shapes.
        for &(m, k, n, expected) in &[
            (2usize, 2304usize, 8576usize, Lane::GemvRows),
            (4, 3072, 2304, Lane::GemvRows),
            (8, 2304, 14336, Lane::GemvRows),
            (2, 4608, 64, Lane::StagedRowsSplitK),
            (4, 4608, 64, Lane::StagedRowsSplitK),
            (8, 4608, 64, Lane::StagedRowsSplitK),
            (4, 64, 4608, Lane::StagedRowsSplitK),
            (8, 2304, 128, Lane::StagedRowsSplitK),
            (9, 2304, 8576, Lane::StagedRowsSplitK),
            (12, 3072, 2304, Lane::StagedRowsSplitK),
            (16, 2304, 8576, Lane::StagedRowsSplitK),
            (16, 3072, 2304, Lane::StagedRowsSplitK),
            (16, 4608, 64, Lane::StagedRowsSplitK),
            (16, 64, 4608, Lane::StagedRowsSplitK),
            (17, 2304, 128, Lane::StagedRowsSplitK),
            (40, 2304, 3072, Lane::StagedRowsSplitK),
            (40, 3072, 2304, Lane::StagedRowsSplitK),
            (40, 4608, 64, Lane::StagedRowsSplitK),
            (64, 2304, 1024, Lane::StagedRowsSplitK),
        ] {
            let (_, w_bytes) = pseudo_bf16(n * k, 0x9100 + m as u64 + n as u64);
            let (_, x_bytes) = pseudo_bf16(m * k, 0x9200 + m as u64 + n as u64);
            let a_h = client.create_from_slice(&x_bytes);
            let b_h = client.create_from_slice(&w_bytes);
            assert_eq!(
                static_lane(&client, &a_h, &b_h, m, k, n),
                Some(expected),
                "expected {expected:?} for (m={m},k={k},n={n})"
            );
        }

        assert!(
            failures.is_empty(),
            "staged_splitk_matches_host had {} failure(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn double_tma_tile64_matches_reference_and_static_preference() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);

        let shapes = [
            (161usize, 1024usize, 1024usize),
            (161, 4096, 1024),
            (161, 1024, 3072),
            (337, 4096, 1024),
        ];
        for &(m, k, n) in &shapes {
            let (_, w_bytes) = pseudo_bf16(n * k, 0xA100 + m as u64 + k as u64 + n as u64);
            let (_, x_bytes) = pseudo_bf16(m * k, 0xA200 + m as u64 + k as u64 + n as u64);
            let a_h = client.create_from_slice(&x_bytes);
            let b_h = client.create_from_slice(&w_bytes);
            let ref_out = read_f32(
                &client,
                bf16_linear_cubek_launch(&client, &a_h, &b_h, m, k, n, Lane::DoubleTmaMmaSpec),
                m * n,
            );
            let got = read_f32(
                &client,
                bf16_linear_cubek_launch(&client, &a_h, &b_h, m, k, n, Lane::DoubleTmaMmaTile64),
                m * n,
            );
            let mut max_rel = 0.0f32;
            for r in 0..m {
                max_rel = max_rel.max(row_max_abs_over_scale(&got, &ref_out, r, n));
            }
            assert!(
                max_rel < 1e-3,
                "{} (m={m},k={k},n={n}): max_rel={max_rel:.6}",
                Lane::DoubleTmaMmaTile64.name()
            );
            assert_eq!(
                static_lane(&client, &a_h, &b_h, m, k, n),
                Some(Lane::DoubleTmaMmaTile64),
                "expected DoubleTmaMmaTile64 for underfilled (m={m},k={k},n={n})"
            );
        }

        // Well-filled shapes stay on DoubleTmaMmaSpec.
        let (m, k, n) = (1024usize, 1024usize, 2048usize);
        let (_, w_bytes) = pseudo_bf16(n * k, 0xA300);
        let (_, x_bytes) = pseudo_bf16(m * k, 0xA400);
        let a_h = client.create_from_slice(&x_bytes);
        let b_h = client.create_from_slice(&w_bytes);
        assert_eq!(
            static_lane(&client, &a_h, &b_h, m, k, n),
            Some(Lane::DoubleTmaMmaSpec),
            "expected DoubleTmaMmaSpec for well-filled (m={m},k={k},n={n})"
        );
    }

    /// Cold-DRAM rotating-buffer sweep on GB10 across Inkling 2 Mini medium-row
    /// BF16 projections (`M = 40`, plus `M = 17` and `M = 64`), comparing the
    /// prior `main` static lane (`OrderedDoubleMmaPk4` / `DoubleTmaMmaSpec`) and
    /// `DoubleCyclicMma` against [`StagedSplitKPlan`] variants in rotated
    /// round-robin order.
    #[test]
    #[ignore = "cold-DRAM GPU benchmark sweep; run explicitly with --ignored --nocapture"]
    fn staged_splitk_cold_dram_sweep() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);

        #[derive(Clone, Copy)]
        enum Arm {
            MainStatic,
            Staged {
                label: &'static str,
                tc: usize,
                unroll: usize,
            },
        }
        impl Arm {
            fn name(self) -> &'static str {
                match self {
                    Arm::MainStatic => "main_static",
                    Arm::Staged { label, .. } => label,
                }
            }
        }

        let arms: &[Arm] = &[
            Arm::MainStatic,
            Arm::Staged {
                label: "staged_u4_tc0",
                tc: 0,
                unroll: 4,
            },
            Arm::Staged {
                label: "staged_u4_tc192",
                tc: 192,
                unroll: 4,
            },
            Arm::Staged {
                label: "staged_u4_tc256",
                tc: 256,
                unroll: 4,
            },
            Arm::Staged {
                label: "staged_u4_tc384",
                tc: 384,
                unroll: 4,
            },
            Arm::Staged {
                label: "staged_u8_tc192",
                tc: 192,
                unroll: 8,
            },
        ];

        // Mini P3 image40 shapes: (label, m, k, n, calls_per_3pass_frame)
        let shapes: &[(&str, usize, usize, usize, usize)] = &[
            ("wq+gate_attn", 40, 2304, 3072, 96),
            ("wo", 40, 3072, 2304, 48),
            ("wk+wv", 40, 2304, 1024, 96),
            ("wr", 40, 2304, 384, 48),
            ("router", 40, 2304, 128, 48),
            ("sink", 40, 2304, 24, 48),
            ("k_v_proj", 40, 2304, 8, 16),
            ("msg_down", 40, 4608, 64, 48),
            ("msg_up", 40, 64, 4608, 48),
            ("vis_proj_in", 40, 4096, 4096, 1),
            ("vis_proj_out", 40, 4096, 2304, 1),
            // Boundary controls: M=17 and M=64 on wide + skinny shapes.
            ("m17_wq", 17, 2304, 3072, 0),
            ("m17_msg_down", 17, 4608, 64, 0),
            ("m64_wq", 64, 2304, 3072, 0),
            ("m64_msg_down", 64, 4608, 64, 0),
        ];

        // Exceed GB10 L2 cache (~24 MiB) comfortably: 96 MiB rotating pool per shape.
        const POOL_BYTES: usize = 96 * 1024 * 1024;
        const ROUNDS: usize = 7;

        let mut totals_ms = vec![0.0f64; arms.len()];

        println!(
            "=== COLD-DRAM BF16 SWEEP (pool={} MiB/shape, {} timed rounds, rotated order) ===",
            POOL_BYTES / (1024 * 1024),
            ROUNDS - 1
        );

        for &(label, m, k, n, calls) in shapes {
            let weight_bytes = n * k * 2;
            let n_bufs = POOL_BYTES.div_ceil(weight_bytes).clamp(8, 256);
            let iters = n_bufs.max(24);
            let (_, x_bytes) = pseudo_bf16(m * k, 0x3300 + (m * 31 + k + n) as u64);
            let a_h = client.create_from_slice(&x_bytes);
            let mut b_bufs = Vec::with_capacity(n_bufs);
            let (_, w_base) = pseudo_bf16(n * k, 0x4400 + (m * 31 + k + n) as u64);
            for _ in 0..n_bufs {
                b_bufs.push(client.create_from_slice(&w_base));
            }

            // Prior main static lane (without StagedRowsSplitK).
            let mut main_order = PREFERENCE.to_vec();
            if (MTILE + 1..=4 * MTILE).contains(&m) {
                main_order.insert(0, Lane::OrderedDoubleMmaPk4);
            }
            let main_lane = main_order
                .into_iter()
                .find(|&l| {
                    try_bf16_linear_cubek_launch(&client, &a_h, &b_bufs[0], m, k, n, l).is_ok()
                })
                .expect("main lane");

            let mut arm_samples: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
            for round in 0..ROUNDS {
                for step in 0..arms.len() {
                    let slot = (step + round) % arms.len();
                    let arm = arms[slot];
                    let valid = match arm {
                        Arm::MainStatic => true,
                        Arm::Staged { tc, unroll, .. } => {
                            staged_splitk_plan_with(m, k, n, tc, unroll).is_some()
                        }
                    };
                    if !valid {
                        continue;
                    }
                    // Pre-sync so timing starts clean.
                    let _ = client.read_one(client.empty(4));
                    let t0 = std::time::Instant::now();
                    for it in 0..iters {
                        let bh = &b_bufs[it % n_bufs];
                        let out = match arm {
                            Arm::MainStatic => {
                                launch_lane_unchecked(&client, &a_h, bh, m, k, n, main_lane)
                            }
                            Arm::Staged { tc, unroll, .. } => {
                                let plan = staged_splitk_plan_with(m, k, n, tc, unroll).unwrap();
                                bf16_linear_staged_splitk_launch_with(
                                    &client, &a_h, bh, m, k, n, plan,
                                )
                            }
                        };
                        core::hint::black_box(&out);
                    }
                    let _ = client.read_one(client.empty(4));
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    if round > 0 {
                        arm_samples[slot].push(us);
                    }
                }
            }

            let mut medians: Vec<Option<f64>> = vec![None; arms.len()];
            for (i, s) in arm_samples.iter().enumerate() {
                if !s.is_empty() {
                    let mut v = s.clone();
                    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                    medians[i] = Some(v[v.len() / 2]);
                }
            }
            let base_us = medians[0].unwrap();
            let dram_floor_us = weight_bytes as f64 / (245.0 * 1e3);
            println!(
                "\nSHAPE {:<14} m={m:<2} k={k:<4} n={n:<4} B={:.2}MB floor={dram_floor_us:.1}us main={} ({base_us:.1}us, calls={calls}) bufs={n_bufs} iters={iters}",
                label,
                weight_bytes as f64 / 1e6,
                main_lane.name()
            );
            for (i, arm) in arms.iter().enumerate() {
                if let Some(us) = medians[i] {
                    let gbs = weight_bytes as f64 / (us * 1e3);
                    let ratio = base_us / us;
                    let plan_info = match *arm {
                        Arm::Staged { tc, unroll, .. } => {
                            let p = staged_splitk_plan_with(m, k, n, tc, unroll).unwrap();
                            format!("nc={} ks={} u={}", p.n_cubes, p.k_splits, p.unroll)
                        }
                        _ => String::new(),
                    };
                    println!(
                        "  {:<22} {:>7.1} us  {:>6.1} GB/s  {:>5.2}x  {plan_info}",
                        arm.name(),
                        us,
                        gbs,
                        ratio
                    );
                    if calls > 0 {
                        totals_ms[i] += us * calls as f64 / 1000.0;
                    }
                } else if calls > 0 {
                    // Fall back to main_static when an arm declines (e.g. unroll=8 on k=64).
                    totals_ms[i] += base_us * calls as f64 / 1000.0;
                }
            }
        }

        println!(
            "\n=== WEIGHTED 3-PASS MINI IMAGE40 BF16 TOTAL (declined shapes fall back to main_static) ==="
        );
        let base_total = totals_ms[0];
        for (i, arm) in arms.iter().enumerate() {
            println!(
                "  {:<22} {:>6.2} ms  (delta {:+.2} ms, {:+.1}%)",
                arm.name(),
                totals_ms[i],
                totals_ms[i] - base_total,
                100.0 * (totals_ms[i] - base_total) / base_total
            );
        }
    }

    /// Cold-DRAM sweep of narrow rows (`m = 2..=16`) covering DSpark dense layers,
    /// Mini speculative verify (`m = 2, 4, 6, 8`), and shared-host batched decode
    /// (`m = 12, 16`).
    #[test]
    #[ignore = "cold-DRAM narrow-M GPU benchmark sweep; run explicitly with --ignored --nocapture"]
    fn narrow_m_cold_dram_sweep() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe: Tensor<Bk, 2> = Tensor::from_data(TensorData::new(vec![0f32], [1, 1]), &dev);
        let client = client_of(&probe);

        #[derive(Clone, Copy)]
        enum Arm {
            MainStatic,
            GemvRows,
            StagedU4Tc384,
            StagedU4Tc192,
            OrderedPk4,
            DoubleTmaSpec,
        }
        impl Arm {
            fn name(self) -> &'static str {
                match self {
                    Arm::MainStatic => "main_static",
                    Arm::GemvRows => "gemv_rows",
                    Arm::StagedU4Tc384 => "staged_u4_tc384",
                    Arm::StagedU4Tc192 => "staged_u4_tc192",
                    Arm::OrderedPk4 => "ordered_pk4",
                    Arm::DoubleTmaSpec => "double_tma_spec",
                }
            }
        }
        let arms: &[Arm] = &[
            Arm::MainStatic,
            Arm::GemvRows,
            Arm::StagedU4Tc384,
            Arm::StagedU4Tc192,
            Arm::OrderedPk4,
            Arm::DoubleTmaSpec,
        ];

        // (label, m, k, n)
        let shapes: &[(&str, usize, usize, usize)] = &[
            // Mini verify / batched decode m=2, 4, 6, 8, 12, 16
            ("m2_packed_attn", 2, 2304, 8576),
            ("m2_wo", 2, 3072, 2304),
            ("m2_router", 2, 2304, 128),
            ("m2_msg_down", 2, 4608, 64),
            ("m2_msg_up", 2, 64, 4608),
            ("m4_packed_attn", 4, 2304, 8576),
            ("m4_wo", 4, 3072, 2304),
            ("m4_router", 4, 2304, 128),
            ("m4_msg_down", 4, 4608, 64),
            ("m4_msg_up", 4, 64, 4608),
            ("m4_unembed_p8", 4, 2304, 200064),
            ("m6_packed_attn", 6, 2304, 8576),
            ("m6_wo", 6, 3072, 2304),
            ("m8_packed_attn", 8, 2304, 8576),
            ("m8_wo", 8, 3072, 2304),
            ("m8_router", 8, 2304, 128),
            ("m8_msg_down", 8, 4608, 64),
            ("m8_msg_up", 8, 64, 4608),
            ("m8_unembed_p8", 8, 2304, 200064),
            // DSpark 3-layer block at m=8
            ("dspark_qkv_m8", 8, 2304, 5120),
            ("dspark_gu_m8", 8, 2304, 14336),
            ("dspark_dn_m8", 8, 7168, 2304),
            ("dspark_rnn_m7", 7, 2304, 768),
            // Shared-host batched decode m=12, 16
            ("m12_packed_attn", 12, 2304, 8576),
            ("m12_wo", 12, 3072, 2304),
            ("m16_packed_attn", 16, 2304, 8576),
            ("m16_wo", 16, 3072, 2304),
            ("m16_router", 16, 2304, 128),
            ("m16_msg_down", 16, 4608, 64),
            ("m16_msg_up", 16, 64, 4608),
            ("m16_unembed_p8", 16, 2304, 200064),
        ];

        const POOL_BYTES: usize = 96 * 1024 * 1024;
        const ROUNDS: usize = 6;

        println!(
            "=== COLD-DRAM NARROW-M BF16 SWEEP (pool={} MiB/shape, {} timed rounds) ===",
            POOL_BYTES / (1024 * 1024),
            ROUNDS - 1
        );

        for &(label, m, k, n) in shapes {
            let weight_bytes = n * k * 2;
            let n_bufs = if weight_bytes >= POOL_BYTES {
                2
            } else {
                POOL_BYTES.div_ceil(weight_bytes).clamp(4, 128)
            };
            let iters = if weight_bytes >= POOL_BYTES {
                6
            } else {
                n_bufs.max(24)
            };
            let (_, x_bytes) = pseudo_bf16(m * k, 0x5500 + (m * 31 + k + n) as u64);
            let a_h = client.create_from_slice(&x_bytes);
            let mut b_bufs = Vec::with_capacity(n_bufs);
            let (_, w_base) = pseudo_bf16(n * k, 0x6600 + (m * 31 + k + n) as u64);
            for _ in 0..n_bufs {
                b_bufs.push(client.create_from_slice(&w_base));
            }

            let main_lane = preference(m, n)
                .into_iter()
                .find(|&l| {
                    try_bf16_linear_cubek_launch(&client, &a_h, &b_bufs[0], m, k, n, l).is_ok()
                })
                .expect("main lane");

            let mut arm_samples: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
            for round in 0..ROUNDS {
                for step in 0..arms.len() {
                    let slot = (step + round) % arms.len();
                    let arm = arms[slot];
                    let valid = match arm {
                        Arm::MainStatic => true,
                        Arm::GemvRows => gemv_rows_takes(m, k, n),
                        Arm::StagedU4Tc384 => staged_splitk_plan_with(m, k, n, 384, 4).is_some(),
                        Arm::StagedU4Tc192 => staged_splitk_plan_with(m, k, n, 192, 4).is_some(),
                        Arm::OrderedPk4 => try_bf16_linear_cubek_launch(
                            &client,
                            &a_h,
                            &b_bufs[0],
                            m,
                            k,
                            n,
                            Lane::OrderedDoubleMmaPk4,
                        )
                        .is_ok(),
                        Arm::DoubleTmaSpec => try_bf16_linear_cubek_launch(
                            &client,
                            &a_h,
                            &b_bufs[0],
                            m,
                            k,
                            n,
                            Lane::DoubleTmaMmaSpec,
                        )
                        .is_ok(),
                    };
                    if !valid {
                        continue;
                    }
                    let _ = client.read_one(client.empty(4));
                    let t0 = std::time::Instant::now();
                    for it in 0..iters {
                        let bh = &b_bufs[it % n_bufs];
                        let out = match arm {
                            Arm::MainStatic => {
                                launch_lane_unchecked(&client, &a_h, bh, m, k, n, main_lane)
                            }
                            Arm::GemvRows => bf16_gemv_rows_launch(&client, &a_h, bh, m, k, n),
                            Arm::StagedU4Tc384 => {
                                let plan = staged_splitk_plan_with(m, k, n, 384, 4).unwrap();
                                bf16_linear_staged_splitk_launch_with(
                                    &client, &a_h, bh, m, k, n, plan,
                                )
                            }
                            Arm::StagedU4Tc192 => {
                                let plan = staged_splitk_plan_with(m, k, n, 192, 4).unwrap();
                                bf16_linear_staged_splitk_launch_with(
                                    &client, &a_h, bh, m, k, n, plan,
                                )
                            }
                            Arm::OrderedPk4 => launch_lane_unchecked(
                                &client,
                                &a_h,
                                bh,
                                m,
                                k,
                                n,
                                Lane::OrderedDoubleMmaPk4,
                            ),
                            Arm::DoubleTmaSpec => launch_lane_unchecked(
                                &client,
                                &a_h,
                                bh,
                                m,
                                k,
                                n,
                                Lane::DoubleTmaMmaSpec,
                            ),
                        };
                        core::hint::black_box(&out);
                    }
                    let _ = client.read_one(client.empty(4));
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    if round > 0 {
                        arm_samples[slot].push(us);
                    }
                }
            }

            let mut medians: Vec<Option<f64>> = vec![None; arms.len()];
            for (i, s) in arm_samples.iter().enumerate() {
                if !s.is_empty() {
                    let mut v = s.clone();
                    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                    medians[i] = Some(v[v.len() / 2]);
                }
            }
            let base_us = medians[0].unwrap();
            let dram_floor_us = weight_bytes as f64 / (245.0 * 1e3);
            println!(
                "\nSHAPE {:<16} m={m:<2} k={k:<4} n={n:<6} B={:.2}MB floor={dram_floor_us:.1}us main={} ({base_us:.1}us)",
                label,
                weight_bytes as f64 / 1e6,
                main_lane.name()
            );
            for (i, arm) in arms.iter().enumerate() {
                if let Some(us) = medians[i] {
                    let gbs = weight_bytes as f64 / (us * 1e3);
                    let ratio = base_us / us;
                    println!(
                        "  {:<18} {:>8.1} us  {:>6.1} GB/s  {:>5.2}x",
                        arm.name(),
                        us,
                        gbs,
                        ratio
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "plan.k_splits=3 outside 1..=2")]
    fn staged_splitk_validator_rejects_k_splits_above_steps() {
        let bad = StagedSplitKPlan {
            m_tiles: 1,
            unroll: 4,
            n_cubes: 1,
            k_splits: 3,
            steps: 2,
        };
        validate_staged_splitk_plan(1, 128, 8, bad);
    }

    #[test]
    fn staged_splitk_validator_accepts_planned_configs() {
        for &(m, k, n) in &[(1, 128, 8), (16, 256, 64), (96, 2048, 256)] {
            let plan = staged_splitk_plan_with(m, k, n, STAGED_SPLITK_TARGET_CUBES, 4).unwrap();
            validate_staged_splitk_plan(m, k, n, plan);
        }
    }

    #[test]
    fn staged_splitk_qrem_partition_exact_without_u32_overflow() {
        // Reproduces the exact u32 overflow case where `(split + 1) * steps`
        // hits 2^32 (`steps = 131072, k_splits = 32768`), plus uneven remainders.
        for &(steps, k_splits) in &[(131_072u32, 32_768u32), (131_073, 32_768), (5, 3), (7, 7)] {
            let q = steps / k_splits;
            let rem = steps % k_splits;
            let mut cursor = 0u32;
            for split in 0..k_splits {
                let extra = split.min(rem);
                let step_start = split
                    .checked_mul(q)
                    .and_then(|v| v.checked_add(extra))
                    .expect("step_start must not overflow u32");
                let n_steps = q + u32::from(split < rem);
                assert!(n_steps >= 1);
                assert_eq!(step_start, cursor);
                cursor = step_start
                    .checked_add(n_steps)
                    .expect("step_end must not overflow u32");
            }
            assert_eq!(cursor, steps);
        }
    }
}
