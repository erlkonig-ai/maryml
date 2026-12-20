//! The routed-expert row plan built ON THE DEVICE, from a decision that never
//! comes back.
//!
//! # What this deletes
//!
//! [`super::routetopk`] already picks the experts where the logits are. What it
//! could not delete is the READ: `inkling_forward` pulled its
//! `[n, 2k + shared + 1]` answer to the host every layer, because the host was
//! the only thing that knew how to turn a decision into a
//! [`super::moegroup::RowPlan`] and a table of weight offsets. That read is the
//! only blocking point left in a decode layer, and a blocking point per layer
//! is a queue that never runs deeper than one layer.
//!
//! Measured on spark-zt at `INK_KV=1 INK_LAYERS=0:16`, nine interleaved rounds
//! of the `INK_ROUTE_STALE=1` probe against the same binary with the probe off:
//! **55.7 -> 51.2 ms per decode pass at p50**, 17.95 -> 19.53 tok/s. That is
//! the CEILING this module aims at and not a fraction of the read's own
//! 19.3 ms bucket: only 4.5 ms of that bucket is serialisation, the rest
//! resurfaces at the one sync after the stack and as launch overhead once the
//! queue runs deep.
//!
//! # What it measured
//!
//! `INK_DEV_PLAN=ab:10` alternates the two arms every ten decode passes inside
//! ONE process, which is the only honest pairing: the difference is about four
//! milliseconds and pass-to-pass drift on this box is two to three. Three runs
//! on spark-zt, `INK_KV=1 INK_LAYERS=0:16`, a five-token prompt grown to 707,
//! 350 decode passes an arm, p50 of the whole pass:
//!
//! ```text
//!   run   host plan   device plan   device against host
//!    1     57.4 ms      52.9 ms       -4.5 ms, +8.5% tok/s
//!    2     55.2 ms      52.3 ms       -2.9 ms, +5.6% tok/s
//!    3     56.5 ms      52.8 ms       -3.7 ms, +7.0% tok/s
//! ```
//!
//! The DEVICE arm is the reproducible one — 52.3 to 52.9 ms across the three,
//! a 0.6 ms spread — and the host arm is what moves, 55.2 to 57.4. That is the
//! expected shape: the arm with a blocking read per layer is the arm whose
//! wall clock depends on when the host gets scheduled.
//!
//! Against the `INK_ROUTE_STALE=1` probe, which is the CEILING for deleting
//! this sync and not a target to beat: 55.7 -> 51.2 ms p50, +8.8%. This lane
//! reaches 52.3-52.9, so it captures roughly four fifths of what the probe said
//! was there, and the 1.1-1.7 ms it does not reach is the fourteen plan
//! launches it adds. Anyone quoting the readback's own 19.3 ms bucket as the
//! win is wrong by a factor of four; only 4.5 ms of that bucket is
//! serialisation and the rest resurfaces at the one sync after the stack.
//!
//! # Why it is possible at `n == 1` and not at a prefill
//!
//! Six of `RowPlan`'s seven fields are a function of `n` and `top_k` ALONE at
//! `n == 1`, and this is measured rather than reasoned: `INK_PLAN_CHECK=1` in
//! `inkling_forward` keeps the first plan it sees at each `n` and compares
//! every later one against it. Over 512 plans of a 40-step decode on this box,
//! `row_tok`, `blk_slot`, `blk_tile0`, `blk_cnt`, `tok_rows`, `tok_cnt` and
//! `kmax` differed from the first plan ZERO times, and `row_wgt` differed 511
//! times. The reason is that one token routes to `top_k` DISTINCT experts of
//! one row each, so every expert occupies exactly one padded
//! [`super::fp4gemm::MTILE`]-row tile and the stacking is the identity.
//!
//! At a prefill it is false in the loudest possible way, and the same check
//! shows it: at `n == 5` the number of distinct experts moved between 17 and
//! 24 from one layer to the next, so `blk_slot` changed LENGTH. A prefill keeps
//! the host lane, and that is a property of the shape rather than a limitation
//! to be lifted.
//!
//! # `n > 1`: what the `n == 1` restriction actually was
//!
//! It was DEDUPLICATION, not width. The sentence above is true of a plan that
//! gives each DISTINCT expert one tile, and at `n == 1` that is automatic
//! because one token's `top_k` picks are distinct by construction. The moment
//! two rows can pick the same expert, the distinct count is data and the shape
//! follows it.
//!
//! So this lane stopped deduplicating. `devroute_new` builds `n * top_k` SLOTS
//! of one token each -- slot `s` is row `s / top_k`'s `s % top_k`-th pick --
//! and every field of `RowPlan` is a function of `n` and `top_k` again, at
//! every width up to [`super::fp4gemm::MTILE`]. Above `MTILE` a slot would need
//! more than one tile and the count would be data-dependent once more, which is
//! where a prefill lives and where the host lane still belongs.
//!
//! **What it costs and what it buys, both measured on spark2-zt (GB10), one
//! node, layers 0:21, a 3772-token prompt grown by 12 cached decode steps,
//! interleaved arms, idle- and memory-gated.** The cost is re-reading a shared
//! expert's plane: the log's own `expert slabs decoded` counter reads 114 a
//! pass at `n = 1`, ~200 at `n = 2` as the router actually routes, and 228
//! without dedup -- so the charge is 28 slabs, about 0.40 GiB a pass, ~2 ms at
//! this part's achievable bandwidth. The purchase is the readback, and its
//! ceiling is what `INK_ROUTE_STALE=1` measures against an interleaved control:
//!
//! ```text
//!   width   base ms/step   probe ms/step   the readback is worth
//!     1         50.7            50.5              0.2 ms
//!     2         72.2            64.1              8.1 ms
//!     3         76.4            70.4              6.0 ms
//! ```
//!
//! Width 1 is 0.2 ms because this lane was ALREADY on there -- there is no
//! readback left to delete, which is the control that says the probe measures
//! what it claims. And note what the 8.1 ms is NOT: the per-layer `BLOCKING
//! read` bucket reads 22.6 ms at width 2, so the bucket overstates the prize by
//! 2.8x for exactly the reason this module already records at `n == 1`. Most of
//! a blocking read is device time the host would have waited for somewhere.
//!
//! `INK_DEV_PLAN_MAXN=1` restores the old gate exactly, which is what makes the
//! widening an A/B rather than a replacement.
//!
//! # The sort, which is the part to get right
//!
//! The host lane's expert order is `BTreeMap` order — ASCENDING expert id — and
//! that order is not a detail. It is the order the scatter accumulates a
//! token's `top_k` contributions in, and floating-point addition is not
//! associative, so a different order is a different sum. [`super::moegroup`]
//! makes the point in its own words: the routing, the gather, the operand order
//! and the accumulation order "are not approximations of anything, so a
//! difference in any of them would be a defect".
//!
//! `router_topk_launch` emits its picks in DESCENDING SCORE order, so the
//! kernel below sorts them ascending by id before it does anything else. It
//! sorts by RANK — each id counts how many of the others are smaller (breaking
//! ties by slot index `q < j` so the rank is always a total bijection `0..top_k`
//! and never leaves an uninitialized hole in `off13`/`off2`/`ids`) — which is
//! `k^2 = 36` comparisons in one thread, needs no swaps, and has no
//! data-dependent control flow to get wrong. Duplicate or out-of-range ids
//! raise distinct out-of-domain fault codes (`FAULT_DUPLICATE_EXPERT` /
//! `FAULT_EXPERT_OUT_OF_RANGE`) that never collide with `routetopk`'s `1..=2048`
//! non-finite logit flags.
//!
//! # What it costs
//!
//! One launch per layer, one unit wide. It writes `top_k * MTILE` floats,
//! `4 * top_k` offsets and `2 * top_k` scales — under a kilobyte — and reads
//! `top_k` rows of a table that was uploaded once for the whole run.

use cubecl::prelude::*;
use cubecl::server::Handle;

/// One layer's weight table, over EVERY routed expert, uploaded once.
///
/// The host lane looked up four numbers per ACTIVE expert per layer per pass,
/// which it could only do because it knew which experts were active. Nothing on
/// the host knows that any more, so the table covers all of them and the kernel
/// indexes it with the ids the device already holds. It is
/// `n_routed * (2 * 8 + 2 * 8 + 4 + 4)` bytes — 10 KiB at 256 experts — held
/// for the run.
pub struct ExpertTable {
    /// `[n_routed * 2]` u64: `w13`'s code and scale plane offsets, per expert.
    pub off13: Handle,
    /// `[n_routed * 2]` u64: `w2`'s, per expert.
    pub off2: Handle,
    /// `[n_routed]` f32: `w13`'s second-level quantisation constant.
    pub sc13: Handle,
    /// `[n_routed]` f32: `w2`'s.
    pub sc2: Handle,
    /// The one registered mapping every plane of this layer lives in.
    pub wmap: Handle,
    /// Its length, which is what the GEMM binds.
    pub wmap_bytes: usize,
    /// Bytes in one expert's four planes. The alias accounting is charged
    /// `top_k` of these a layer, because the host no longer sees the binds it
    /// used to count one at a time. Every expert of a layer has the same shape,
    /// so this is the exact figure and not an average.
    pub expert_bytes: usize,
    /// Routed experts in the layer.
    pub n_routed: usize,
    /// Offset-table entries per expert: TWO on an NVFP4 layer (a code plane
    /// and a scale plane) and ONE on a BF16 layer (nothing quantised it, so
    /// there is no scale plane and no second-level constant either). It is the
    /// stride of both the table and the plan, so the two grouped GEMMs get the
    /// shape each already expects.
    pub stride: usize,
    /// Whether `sc13`/`sc2` mean anything. A BF16 layer fills them with zeros
    /// so the kernel needs no second form, and its GEMM never reads them.
    pub scaled: bool,
}

/// Fault code stored in `fault[0]` when two of a token's `top_k` picks are the
/// same expert (and no non-finite router logit flag was raised). Disjoint from
/// `routetopk`'s `1..=2048` (`1 + expert_index`) non-finite logit codes.
pub const FAULT_DUPLICATE_EXPERT: u32 = 0x8000_0001;

/// Fault code stored in `fault[0]` when a pick's expert index is `>= n_routed`
/// (and no non-finite router logit flag was raised). Clamped to `0` on device so
/// downstream GEMMs never index past the expert table.
pub const FAULT_EXPERT_OUT_OF_RANGE: u32 = 0x8000_0002;

/// Human-readable description of a non-zero `fault[0]` value from
/// [`plan_from_topk`].
pub fn describe_fault(code: u32) -> String {
    match code {
        0 => "no fault".to_string(),
        FAULT_DUPLICATE_EXPERT => "two of a token's top-k picks were the same expert".to_string(),
        FAULT_EXPERT_OUT_OF_RANGE => {
            "a token's top-k pick referenced an expert index outside n_routed".to_string()
        }
        other => format!("a router logit was NaN or infinite (expert index {})", other - 1),
    }
}

/// What one launch of [`plan_from_topk`] produced for one layer of one pass.
///
/// The same five buffers `RowPlan::build` and the offset loop used to upload,
/// with the same contents and without the round trip.
pub struct DevRowPlan {
    /// `[top_k * MTILE]` f32, the routing weight at each stacked row.
    pub row_wgt: Handle,
    /// `[2 * top_k]` u64.
    pub off13: Handle,
    /// `[2 * top_k]` u64.
    pub off2: Handle,
    /// `[top_k]` f32.
    pub sc13: Handle,
    /// `[top_k]` f32.
    pub sc2: Handle,
    /// `[top_k]` u32: the chosen expert ids IN THE ORDER THE PLAN STACKED THEM.
    ///
    /// Written for one reason and it is not the GEMM, which never reads it: it
    /// is the only place the sort's answer exists as INTEGERS. Everything else
    /// this kernel emits is a consequence of the order — offsets, scales,
    /// weights — and a wrong order shows up in those as a permutation you have
    /// to decode. `INK_DEVPLAN_CHECK=1` reads this and compares it to the
    /// host's `BTreeMap` keys directly, so a mis-sort names itself.
    ///
    /// It is six stores in a kernel that already does ninety-six, so it is
    /// written on every pass rather than behind a flag: a debug output that
    /// only exists in debug builds is a debug output that was never tested.
    pub ids: Handle,
}

/// Turn one token's top-k answer into the grouped lane's row plan.
///
/// One unit. `top_k` is six and the whole body is `k^2` comparisons plus
/// `k * MTILE` stores, so a wider cube would spend more on scheduling than the
/// work is worth — and a single unit is what makes the ordering below a plain
/// sequence rather than a race.
///
/// `fault` is a RUN-SCOPED accumulator, not a per-layer output: `1 + expert`
/// (`1..=2048`) when `routetopk` saw a non-finite logit, `FAULT_EXPERT_OUT_OF_RANGE`
/// (`0x8000_0002`) when a pick is `>= n_routed`, or `FAULT_DUPLICATE_EXPERT`
/// (`0x8000_0001`) when two of the picks were the same expert. Non-finite router
/// logit flags take precedence over malformed-pick codes (recording the last
/// non-finite flag across rows/layers, or the first malformed-pick code if no
/// non-finite logit occurred). The host reads `fault` once after the run.
/// Because downstream grouped GEMMs still execute before the host checks `fault`,
/// ties in `(e, j)` are broken by slot index `q < j` and out-of-range `e >= n_routed`
/// clamp to `0`, so every output slot in `off13`/`off2`/`sc13`/`sc2`/`ids` is
/// always written with a valid in-bounds table entry (zero uninitialized arena offsets).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn plan_from_topk(
    topk: &Array<f32>,
    tab_off13: &Array<u64>,
    tab_off2: &Array<u64>,
    tab_sc13: &Array<f32>,
    tab_sc2: &Array<f32>,
    row_wgt: &mut Array<f32>,
    off13: &mut Array<u64>,
    off2: &mut Array<u64>,
    sc13: &mut Array<f32>,
    sc2: &mut Array<f32>,
    ids: &mut Array<u32>,
    fault: &mut Array<u32>,
    #[comptime] top_k: u32,
    #[comptime] mtile: u32,
    #[comptime] width: u32,
    #[comptime] stride: u32,
    #[comptime] rows: u32,
    #[comptime] n_routed: u32,
) {
    // One unit, so no guard and no barrier: the cube is one wide (see
    // [`plan_from_topk_launch`]) and everything below is a plain sequence.
    //
    // The pad rows first, so the scatter below writes over a known field rather
    // than into whatever the allocator last held. `row_wgt` is `top_k * mtile`
    // floats, 96 of them at the shape this lane runs in.
    let m_total = comptime!(rows * top_k * mtile);
    for i in 0..m_total {
        row_wgt[i as usize] = 0.0f32;
    }

    let mut bad = fault[0];

    // ASCENDING EXPERT ID, by rank rather than by swaps. `routetopk` hands the
    // picks over in descending score order and the accumulation order is
    // defined by the id, so this is the whole correctness of the module in a
    // dozen lines. See the module doc.
    for row in 0..rows {
        // The row's own window of `routetopk`'s output, and the row's own run of
        // `top_k` slots. Row `t` owns slots `t * top_k .. (t + 1) * top_k` and no
        // other row's, which is what keeps every SHAPE below a function of `rows`
        // and `top_k` alone -- see the module doc's `n > 1` section.
        let rb = row * comptime!(width);
        let sb = row * comptime!(top_k);
        let flag = u32::cast_from(topk[(rb + comptime!(width - 1)) as usize]);
        let mut row_dup = false;
        let mut row_oob = false;
        for j in 0..top_k {
            let e_raw = u32::cast_from(topk[(rb + j) as usize]);
            let w = topk[(rb + comptime!(top_k) + j) as usize];
            let mut r = u32::new(0);
            for q in 0..top_k {
                let o = u32::cast_from(topk[(rb + q) as usize]);
                if o < e_raw || (o == e_raw && q < j) {
                    r += 1u32;
                }
                if q != j && o == e_raw {
                    row_dup = true;
                }
            }
            let mut e = e_raw;
            if e >= n_routed {
                e = 0u32;
                row_oob = true;
            }
            let es = e as usize;
            let rs = (sb + r) as usize;
            // One entry an expert on a BF16 layer, two on an NVFP4 one. See
            // [`ExpertTable::stride`].
            for q in 0..stride {
                let qs = q as usize;
                off13[stride as usize * rs + qs] = tab_off13[stride as usize * es + qs];
                off2[stride as usize * rs + qs] = tab_off2[stride as usize * es + qs];
            }
            sc13[rs] = tab_sc13[es];
            sc2[rs] = tab_sc2[es];
            ids[rs] = e;
            row_wgt[rs * mtile as usize] = w;
        }
        // Preserve non-finite router logit flags (`1..=2048`) over malformed-pick
        // codes (`0x8000_0001` / `0x8000_0002`); record out-of-range or duplicate
        // only when no earlier fault is set.
        if flag != 0u32 {
            bad = flag;
        } else if row_oob && bad == 0u32 {
            bad = FAULT_EXPERT_OUT_OF_RANGE;
        } else if row_dup && bad == 0u32 {
            bad = FAULT_DUPLICATE_EXPERT;
        }
    }
    fault[0] = bad;
}

/// Launch [`plan_from_topk`] for one layer.
///
/// `topk` is `router_topk_launch`'s own output buffer, unread. `tab` is the
/// layer's [`ExpertTable`]. `fault` is the run-scoped accumulator.
#[allow(clippy::too_many_arguments)]
pub fn plan_from_topk_launch<R: Runtime>(
    client: &ComputeClient<R>,
    topk: &Handle,
    tab: &ExpertTable,
    fault: &Handle,
    top_k: usize,
    mtile: usize,
    width: usize,
    rows: usize,
) -> DevRowPlan {
    assert!(tab.n_routed > 0, "devplan requires at least one routed expert");
    let slots = rows * top_k;
    let m_total = slots * mtile;
    let st = tab.stride;
    let row_wgt = client.empty(m_total * core::mem::size_of::<f32>());
    let off13 = client.empty(st * slots * core::mem::size_of::<u64>());
    let off2 = client.empty(st * slots * core::mem::size_of::<u64>());
    let sc13 = client.empty(slots * core::mem::size_of::<f32>());
    let sc2 = client.empty(slots * core::mem::size_of::<f32>());
    let ids = client.empty(slots * core::mem::size_of::<u32>());
    unsafe {
        plan_from_topk::launch_unchecked::<R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            ArrayArg::from_raw_parts(topk.clone(), rows * width),
            ArrayArg::from_raw_parts(tab.off13.clone(), st * tab.n_routed),
            ArrayArg::from_raw_parts(tab.off2.clone(), st * tab.n_routed),
            ArrayArg::from_raw_parts(tab.sc13.clone(), tab.n_routed),
            ArrayArg::from_raw_parts(tab.sc2.clone(), tab.n_routed),
            ArrayArg::from_raw_parts(row_wgt.clone(), m_total),
            ArrayArg::from_raw_parts(off13.clone(), st * slots),
            ArrayArg::from_raw_parts(off2.clone(), st * slots),
            ArrayArg::from_raw_parts(sc13.clone(), slots),
            ArrayArg::from_raw_parts(sc2.clone(), slots),
            ArrayArg::from_raw_parts(ids.clone(), slots),
            ArrayArg::from_raw_parts(fault.clone(), 1),
            top_k as u32,
            mtile as u32,
            width as u32,
            st as u32,
            rows as u32,
            tab.n_routed as u32,
        )
    };
    DevRowPlan {
        row_wgt,
        off13,
        off2,
        sc13,
        sc2,
        ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA device (GB10 devplan fault-path slot-completeness test)"]
    fn cuda_plan_from_topk_fills_all_slots_without_holes_on_fault() {
        use cubecl::Runtime as _;
        use cubecl::cuda::{CudaDevice, CudaRuntime};

        let client = CudaRuntime::client(&CudaDevice::default());
        let n_routed = 8usize;
        let top_k = 4usize;
        let mtile = 16usize;
        let stride = 2usize;

        let off13_host: Vec<u64> = (0..n_routed)
            .flat_map(|e| [1000u64 + (e as u64) * 16, 2000u64 + (e as u64) * 16])
            .collect();
        let off2_host: Vec<u64> = (0..n_routed)
            .flat_map(|e| [3000u64 + (e as u64) * 16, 4000u64 + (e as u64) * 16])
            .collect();
        let sc13_host: Vec<f32> = (0..n_routed).map(|e| 1.0 + e as f32).collect();
        let sc2_host: Vec<f32> = (0..n_routed).map(|e| 10.0 + e as f32).collect();
        let tab = ExpertTable {
            off13: client.create_from_slice(u64::as_bytes(&off13_host)),
            off2: client.create_from_slice(u64::as_bytes(&off2_host)),
            sc13: client.create_from_slice(f32::as_bytes(&sc13_host)),
            sc2: client.create_from_slice(f32::as_bytes(&sc2_host)),
            wmap: client.empty(16),
            wmap_bytes: 16,
            expert_bytes: 16,
            n_routed,
            stride,
            scaled: true,
        };

        // Case 1: clean distinct picks [5, 1, 7, 2] -> ascending [1, 2, 5, 7], fault == 0.
        let width = 2 * top_k + 1;
        let topk_ok = [5.0f32, 1.0, 7.0, 2.0, 0.4, 0.3, 0.2, 0.1, 0.0];
        let fault = client.create_from_slice(u32::as_bytes(&[0u32]));
        let dp = plan_from_topk_launch(
            &client,
            &client.create_from_slice(f32::as_bytes(&topk_ok)),
            &tab,
            &fault,
            top_k,
            mtile,
            width,
            1,
        );
        let ids: Vec<u32> = u32::from_bytes(&client.read_one_unchecked(dp.ids)).to_vec();
        let f_ok = u32::from_bytes(&client.read_one_unchecked(fault))[0];
        assert_eq!(ids, vec![1, 2, 5, 7]);
        assert_eq!(f_ok, 0);

        // Case 2: duplicate picks [3, 1, 3, 2] (flag = 0) -> every slot written in
        // sorted order [1, 2, 3, 3] with valid table offsets (no hole) and fault == 0xd.
        let topk_dup = [3.0f32, 1.0, 3.0, 2.0, 0.4, 0.3, 0.2, 0.1, 0.0];
        let fault = client.create_from_slice(u32::as_bytes(&[0u32]));
        let dp = plan_from_topk_launch(
            &client,
            &client.create_from_slice(f32::as_bytes(&topk_dup)),
            &tab,
            &fault,
            top_k,
            mtile,
            width,
            1,
        );
        let ids: Vec<u32> = u32::from_bytes(&client.read_one_unchecked(dp.ids)).to_vec();
        let o13: Vec<u64> = u64::from_bytes(&client.read_one_unchecked(dp.off13)).to_vec();
        let o2: Vec<u64> = u64::from_bytes(&client.read_one_unchecked(dp.off2)).to_vec();
        let f_dup = u32::from_bytes(&client.read_one_unchecked(fault))[0];
        assert_eq!(ids, vec![1, 2, 3, 3]);
        assert_eq!(f_dup, FAULT_DUPLICATE_EXPERT);
        assert!(describe_fault(f_dup).contains("same expert"));
        for (slot, &e) in ids.iter().enumerate() {
            let e = e as usize;
            assert_eq!(o13[slot * 2], off13_host[e * 2], "slot {slot} off13[0]");
            assert_eq!(o13[slot * 2 + 1], off13_host[e * 2 + 1], "slot {slot} off13[1]");
            assert_eq!(o2[slot * 2], off2_host[e * 2], "slot {slot} off2[0]");
            assert_eq!(o2[slot * 2 + 1], off2_host[e * 2 + 1], "slot {slot} off2[1]");
        }

        // Case 3: live router_topk_launch with n_routed=16 and a single NaN at
        // expert 12 -> flag == 13 (0xd), distinct picks, and describe_fault reports
        // a non-finite logit at expert 12 (never colliding with FAULT_DUPLICATE_EXPERT).
        let n16 = 16usize;
        let off13_16: Vec<u64> = (0..n16)
            .flat_map(|e| [1000u64 + (e as u64) * 16, 2000u64 + (e as u64) * 16])
            .collect();
        let off2_16: Vec<u64> = (0..n16)
            .flat_map(|e| [3000u64 + (e as u64) * 16, 4000u64 + (e as u64) * 16])
            .collect();
        let sc13_16: Vec<f32> = (0..n16).map(|e| 1.0 + e as f32).collect();
        let sc2_16: Vec<f32> = (0..n16).map(|e| 10.0 + e as f32).collect();
        let tab16 = ExpertTable {
            off13: client.create_from_slice(u64::as_bytes(&off13_16)),
            off2: client.create_from_slice(u64::as_bytes(&off2_16)),
            sc13: client.create_from_slice(f32::as_bytes(&sc13_16)),
            sc2: client.create_from_slice(f32::as_bytes(&sc2_16)),
            wmap: client.empty(16),
            wmap_bytes: 16,
            expert_bytes: 16,
            n_routed: n16,
            stride,
            scaled: true,
        };
        let mut logits16: Vec<f32> = (0..n16).map(|e| e as f32 * 0.1).collect();
        logits16[12] = f32::NAN;
        let bias16 = vec![0.0f32; n16];
        let topk_e12 = super::super::routetopk::router_topk_launch(
            &client,
            &client.create_from_slice(f32::as_bytes(&logits16)),
            &client.create_from_slice(f32::as_bytes(&bias16)),
            1,
            n16,
            n16,
            0,
            top_k,
            1.0,
        );
        let fault = client.create_from_slice(u32::as_bytes(&[0u32]));
        let dp =
            plan_from_topk_launch(&client, &topk_e12, &tab16, &fault, top_k, mtile, width, 1);
        let ids16: Vec<u32> = u32::from_bytes(&client.read_one_unchecked(dp.ids)).to_vec();
        let f_e12 = u32::from_bytes(&client.read_one_unchecked(fault))[0];
        assert_eq!(ids16, vec![11, 13, 14, 15], "finite top-4 picks stay distinct");
        assert_eq!(f_e12, 13, "expert 12 NaN must report flag = 12 + 1 = 13");
        assert_ne!(f_e12, FAULT_DUPLICATE_EXPERT);
        assert!(describe_fault(f_e12).contains("expert index 12"));

        // Case 4: live router_topk_launch with ALL logits NaN -> emits duplicate
        // fallback [0, 0, 0, 0] + deterministic atomic max flag == n_routed (8).
        // Every output slot in devplan receives valid in-bounds expert-0 offsets
        // (zero uninitialized holes) AND fault preserves flag == 8 over duplicate.
        let bias = vec![0.0f32; n_routed];
        let all_nan = vec![f32::NAN; n_routed];
        let topk_all_nan = super::super::routetopk::router_topk_launch(
            &client,
            &client.create_from_slice(f32::as_bytes(&all_nan)),
            &client.create_from_slice(f32::as_bytes(&bias)),
            1,
            n_routed,
            n_routed,
            0,
            top_k,
            1.0,
        );
        let fault = client.create_from_slice(u32::as_bytes(&[0u32]));
        let dp =
            plan_from_topk_launch(&client, &topk_all_nan, &tab, &fault, top_k, mtile, width, 1);
        let ids: Vec<u32> = u32::from_bytes(&client.read_one_unchecked(dp.ids)).to_vec();
        let o13: Vec<u64> = u64::from_bytes(&client.read_one_unchecked(dp.off13)).to_vec();
        let o2: Vec<u64> = u64::from_bytes(&client.read_one_unchecked(dp.off2)).to_vec();
        let f_all_nan = u32::from_bytes(&client.read_one_unchecked(fault))[0];
        assert_eq!(ids, vec![0, 0, 0, 0]);
        assert_eq!(
            f_all_nan, n_routed as u32,
            "atomic fetch_max over all-NaN experts 0..{n_routed} must report {n_routed}"
        );
        for slot in 0..top_k {
            assert_eq!(o13[slot * 2], off13_host[0], "all-NaN slot {slot} off13[0]");
            assert_eq!(o13[slot * 2 + 1], off13_host[1], "all-NaN slot {slot} off13[1]");
            assert_eq!(o2[slot * 2], off2_host[0], "all-NaN slot {slot} off2[0]");
            assert_eq!(o2[slot * 2 + 1], off2_host[1], "all-NaN slot {slot} off2[1]");
        }

        // Case 5: out-of-range expert id (`99 >= n_routed`) clamps safely to 0 with
        // FAULT_EXPERT_OUT_OF_RANGE (distinct from FAULT_DUPLICATE_EXPERT).
        let topk_oob = [99.0f32, 1.0, 2.0, 3.0, 0.4, 0.3, 0.2, 0.1, 0.0];
        let fault = client.create_from_slice(u32::as_bytes(&[0u32]));
        let dp = plan_from_topk_launch(
            &client,
            &client.create_from_slice(f32::as_bytes(&topk_oob)),
            &tab,
            &fault,
            top_k,
            mtile,
            width,
            1,
        );
        let ids: Vec<u32> = u32::from_bytes(&client.read_one_unchecked(dp.ids)).to_vec();
        let o13: Vec<u64> = u64::from_bytes(&client.read_one_unchecked(dp.off13)).to_vec();
        let f_oob = u32::from_bytes(&client.read_one_unchecked(fault))[0];
        assert_eq!(ids, vec![1, 2, 3, 0]);
        assert_eq!(f_oob, FAULT_EXPERT_OUT_OF_RANGE);
        assert!(describe_fault(f_oob).contains("outside n_routed"));
        for (slot, &e) in ids.iter().enumerate() {
            let e = e as usize;
            assert_eq!(o13[slot * 2], off13_host[e * 2], "oob slot {slot} off13[0]");
            assert_eq!(o13[slot * 2 + 1], off13_host[e * 2 + 1], "oob slot {slot} off13[1]");
        }
    }
}
