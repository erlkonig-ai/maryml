//! Inkling 2 Mini's routed experts as one grouped call per projection, with
//! the routing decided and the rows grouped on the device.
//!
//! The per-expert loop this replaces ran, per layer visit, a router GEMM whose
//! `[t, 128]` logits were downloaded so the host could pick the top 8 of 128
//! and build a `BTreeMap` of rows per expert, then about 120 iterations of
//! `select`, gate, up, the softcapped SwiGLU, down, a weight multiply and a
//! `select_assign`, each a handful of launches. Profiled on sky at a
//! 4,096-token chunk (a profile of 2026-11-23): 7-8 s of the loop, 3.9 s
//! of router download and 2.0 s of host routing per chunk.
//!
//! Here one visit is a fixed sequence of launches, whatever the routing:
//!
//! ```text
//! logits  = router(x)                              one BF16 GEMM, stays on the device
//! topk    = router_topk(logits, bias, route_scale) inkling::routetopk, the same rule as
//!                                                  route_from_logits (sigmoid + bias picks,
//!                                                  the normalised sigmoid of the picks
//!                                                  times route_scale weighs)
//! plan    = select, rank, place                    three small kernels, below
//! a       = gather(x, plan.row_src)                [m_max, H] BF16, padding rows zero
//! g, u    = grouped(a, gate), grouped(a, up)       one launch each over every active expert
//! s       = softcapped_swiglu(g, u)                [m_max, I] BF16
//! y       = grouped(s, down)                       one launch
//! out     = scatter(y, plan)                       per row, its picks in ascending expert id
//! ```
//!
//! # The row contract (for a caller batching several contexts)
//!
//! [`Bank::forward`] takes rows, not tokens: `x` is `[rows, H]`, and nothing
//! below knows where a row came from. Each routed row carries the index of its
//! source row in `x` (`row_src`), and the scatter writes each source row's
//! weighted sum back to that row of the `[rows, H]` output. A caller that
//! concatenates the rows of several contexts gets each context's rows back in
//! the same places; the kernels see no context identity.
//!
//! # The plan
//!
//! Rows are stacked by ascending expert id, each expert's rows in ascending
//! source row, and each expert padded to whole 16-row MMA tiles. Those are the
//! order and padding the per-expert loop had (`BTreeMap` order, then
//! `select` in row order), and ascending expert id per source row is also the
//! order the loop's chain of `select_assign(Add)` summed in. The count of
//! active tiles is data, so the GEMMs launch over an upper bound
//! (`max_tiles`) and a tile with no expert (`u32::MAX` in `tile_slot`) ends at
//! once. Nothing about the plan crosses to the host.
//!
//! * `select`: one unit per (row, expert) writes `pick + 1` or 0 into a
//!   `[rows, experts]` table, and the stacked buffer's padding and every
//!   scatter slot (`tok_rows`, to stacked row 0) are initialised.
//! * `rank`: one cube, one unit per expert, walks the rows in order and gives
//!   each pick its place among that expert's rows; then the tile prefix sum
//!   and the per-tile expert table.
//! * `place`: one unit per pick writes its stacked row's source and weight,
//!   and its place in its source row's ascending-id list for the scatter.
//!
//! # Weights
//!
//! A layer's experts are bound as one buffer per projection, experts stacked
//! `[E, n, k]`, so expert `e`'s weight row `r` is global row `e * n + r` and
//! needs no offset table. One copy on the device.
//!
//! # Precision
//!
//! The experts run at the precision they were trained in, and there is no
//! other arm. Stated by the release's `hf_quant_config.json` (layers 0..19):
//! NVFP4 weights, and NVFP4 activations into both products (E2M1, an E4M3
//! scale per 16, round to nearest, an outer scale per token, Four Over Six
//! with the MAE rule). Stated (layers 20..23): MXFP8 weights and activations
//! (E4M3, a UE8M0 scale per 32, round to nearest). Stated by the Four Over Six
//! paper or its reference code: the outer scale `amax / (6 * 256)`, errors
//! summed in f32, a tie keeping 6, E2M1 ties to even.
//!
//! Inferred, with no source that states it for this model: the MXFP8 activation
//! scale (the OCP MX v1.0 rule), BF16 for the values that enter a quantizer,
//! f32 for the MMA accumulator, the SwiGLU and the weighted scatter.
//!
//! On qualified devices the MXFP8 tail uses a block-scaled E4M3 MMA with
//! FP32 accumulators and BF16 gate, up and down stores. The BF16 fallback
//! multiplies dequantized operands and stores FP32. Both keep the routing
//! weight in the final scatter. The release specifies nearest E4M3 with a
//! UE8M0 scale per 32. It does not specify the rule for choosing that scale.
//! Both paths use Mary's same block exponent and saturation at ±448.

use burn::tensor::Tensor;
use cubecl::prelude::*;
use cubecl::server::Handle;
use half::bf16;

use crate::models::inkling::bf16gemm::{
    Bf16W, linear_bf16 as linear_bf16_handle, linear_bf16_narrow,
};
#[cfg(test)]
use crate::models::inkling::fp4quant::quantize_nvfp4_46_bf16;
use crate::models::inkling::fp4quant::{
    gather_pack_mxfp8_bf16, gather_pack_mxfp8_f32, gather_quantize_nvfp4_46_bf16,
    gather_quantize_nvfp4_46_f32, pack_mxfp8_active, qdq_mxfp8_bf16, quantize_nvfp4_46_active_bf16,
};
#[cfg(test)]
use crate::models::inkling::moegroup::scatter_weighted_scaled;
use crate::models::inkling::moegroup::{
    BlockPlanDev, bf16_linear_grouped_launch, gather_grouped_bf16, gather_grouped_bf16_from_bf16,
    scatter_weighted, scatter_weighted_bf16,
};
use crate::models::inkling::routetopk::router_topk_launch;
use crate::models::inkling::seam::{Bk, client_of, handle_of_any, tensor_of};
use crate::models::inkling::w4a16gemm::{GROUP, MTILE};

type Client = ComputeClient<cubecl::cuda::CudaRuntime>;
type Dev = burn::backend::cuda::CudaDevice;

/// The tile-table value of a tile no expert owns (`0xFFFF_FFFF` in the kernels).
pub const NO_EXPERT: u32 = u32::MAX;
const CUBE: u32 = 256;

/// One projection of every expert of a layer, stacked `[E, n, k]`.
pub(super) enum Stack {
    /// NVFP4: codes `E` planes of `[n, k / 2]` bytes, E4M3 scales `E` planes
    /// of `[n, k / 16]`, each plane in MMA-fragment order
    /// ([`crate::models::inkling::fp4gemm::swizzle_b_codes`]), and each
    /// expert's second-level scale `[E]` f32.
    Nvfp4 {
        codes: Handle,
        scales: Handle,
        scale2: Handle,
    },
    /// E4M3 codes and UE8M0 scales in the grouped consumer's fragment order.
    Mxfp8 {
        codes: Handle,
        scales: Handle,
        native: bool,
    },
    /// BF16 (MXFP8 decoded exactly): `[E * n, k]`, and the per-expert element
    /// offsets `[E]` u64 that [`bf16_linear_grouped_launch`] indexes.
    Bf16 { w: Handle, off: Handle },
}

pub(super) struct Proj {
    pub stack: Stack,
    pub n: usize,
    pub k: usize,
}

/// A layer's router and routed experts.
pub struct Bank {
    router: Bf16W,
    /// `[E]` f32 on the device.
    bias: Handle,
    #[cfg(test)]
    bias_host: Vec<f32>,
    gate: Proj,
    up: Proj,
    down: Proj,
    experts: usize,
    top_k: usize,
    hidden: usize,
    inter: usize,
    route_scale: f32,
    gate_softcap: f32,
    up_softcap: f32,
}

/// The routing a visit used, on the device; read it only if you want it.
pub struct Route {
    /// `[rows, E]` f32 router logits.
    pub logits: Tensor<Bk, 2>,
    topk: Handle,
    rows: usize,
    top_k: usize,
}

impl Route {
    pub fn logits(&self) -> Vec<f32> {
        self.logits
            .clone()
            .into_data()
            .to_vec()
            .expect("router logits are f32")
    }

    /// Each row's picks, highest selection score first, and their weights
    /// (route_scale included), as [`crate::models::inkling::block::route_from_logits`]
    /// orders them.
    pub fn picks(&self) -> Vec<(Vec<usize>, Vec<f32>)> {
        let client = client_of(&self.logits);
        let w = 2 * self.top_k + 1;
        let bytes = client
            .read_one(self.topk.clone())
            .expect("read the router's top-k");
        let v = f32::from_bytes(&bytes);
        (0..self.rows)
            .map(|r| {
                let row = &v[r * w..(r + 1) * w];
                let flag = row[w - 1];
                assert!(
                    flag == 0.0,
                    "router logit is non-finite at row {r}, logit {}",
                    flag as usize - 1
                );
                (
                    (0..self.top_k).map(|j| row[j] as usize).collect(),
                    row[self.top_k..2 * self.top_k].to_vec(),
                )
            })
            .collect()
    }
}

/// The device plan of one visit. `m_max = 16 * max_tiles` stacked rows.
pub struct Plan {
    pub row_src: Handle,
    pub row_w: Handle,
    pub tile_slot: Handle,
    pub tok_rows: Handle,
    pub tok_cnt: Handle,
    pub blk: BlockPlanDev,
    pub max_tiles: usize,
}

/// The most 16-row tiles `rows * top_k` picks over `experts` experts can
/// occupy: each active expert pads to a whole tile, and every tile holds at
/// least one pick.
pub fn max_tiles(rows: usize, top_k: usize, experts: usize) -> usize {
    let picks = rows * top_k;
    let active = experts.min(picks);
    picks.min((picks + (MTILE - 1) * active) / MTILE)
}

/// The most multi-tile blocks of up to `m_run` 16-row tiles `rows * top_k`
/// picks over `experts` experts can occupy.
pub fn max_blocks(rows: usize, top_k: usize, experts: usize, m_run: usize) -> usize {
    let picks = rows * top_k;
    let active = experts.min(picks);
    let block_rows = MTILE * m_run;
    picks
        .min((picks + (block_rows - 1) * active) / block_rows)
        .min(max_tiles(rows, top_k, experts))
}

/// Tiles per expert block for `rows` input tokens: each row selects an expert
/// at most once, so `rows <= 16` has at most 1 tile per expert and pays zero
/// multi-tile register overhead; larger batches reuse each expert's B tiles
/// across up to 2 M-tiles in registers.
fn choose_m_run(rows: usize) -> usize {
    if rows <= MTILE { 1 } else { 2 }
}

#[cube(launch_unchecked)]
fn route_select(
    topk: &Array<f32>,
    sel: &mut Array<u32>,
    row_src: &mut Array<i32>,
    row_w: &mut Array<f32>,
    tok_rows: &mut Array<u32>,
    rows: u32,
    m_max: u32,
    #[comptime] experts: u32,
    #[comptime] top_k: u32,
) {
    let p = ABSOLUTE_POS as u32;
    let width = comptime!(2 * top_k + 1);
    // A row with at least `top_k` non-NaN logits has distinct picks, so
    // `route_place` writes every one of its `top_k` scatter slots. A row with
    // fewer repeats expert 0 (`router_topk` never picks a NaN) and leaves
    // slots unwritten; stacked row 0 always exists, so those slots read an
    // in-range row. Such a row is a router fault either way.
    if p < rows * top_k {
        tok_rows[p as usize] = 0u32;
    }
    if p < rows * experts {
        let r = p / experts;
        let e = p % experts;
        let mut s = 0u32;
        for j in 0..top_k {
            if u32::cast_from(topk[(r * width + j) as usize]) == e {
                s = j + 1u32;
            }
        }
        sel[p as usize] = s;
    }
    if p < m_max {
        row_src[p as usize] = -1i32;
        row_w[p as usize] = 0.0f32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn route_rank(
    sel: &Array<u32>,
    rank: &mut Array<u32>,
    tile_base: &mut Array<u32>,
    tile_slot: &mut Array<u32>,
    blk_slot: &mut Array<u32>,
    blk_tile0: &mut Array<u32>,
    blk_cnt: &mut Array<u32>,
    rows: u32,
    max_tiles: u32,
    max_blocks: u32,
    #[comptime] experts: u32,
    #[comptime] m_run: u32,
) {
    let e = UNIT_POS_X;
    let mut tiles = SharedMemory::<u32>::new(comptime!(experts as usize + 1));
    let mut blocks = SharedMemory::<u32>::new(comptime!(experts as usize + 1));
    let mut c = 0u32;
    for r in 0..rows {
        let i = (r * experts + e) as usize;
        if sel[i] != 0u32 {
            rank[i] = c;
            c += 1u32;
        }
    }
    let n_tiles = (c + 15u32) / 16u32;
    tiles[e as usize] = n_tiles;
    blocks[e as usize] = (n_tiles + m_run - 1u32) / m_run;
    sync_cube();
    if e == 0u32 {
        let mut acc_t = 0u32;
        let mut acc_b = 0u32;
        for x in 0..experts {
            let nt = tiles[x as usize];
            tiles[x as usize] = acc_t;
            acc_t += nt;
            let nb = blocks[x as usize];
            blocks[x as usize] = acc_b;
            acc_b += nb;
        }
        tiles[experts as usize] = acc_t;
        blocks[experts as usize] = acc_b;
    }
    sync_cube();
    let base = tiles[e as usize];
    let end = tiles[(e + 1u32) as usize];
    tile_base[e as usize] = base;
    for q in base..end {
        tile_slot[q as usize] = e;
    }
    let b_base = blocks[e as usize];
    let b_end = blocks[(e + 1u32) as usize];
    let n_tiles_e = end - base;
    for bi in b_base..b_end {
        let local_b = bi - b_base;
        let off_t = local_b * m_run;
        let rem = n_tiles_e - off_t;
        blk_slot[bi as usize] = e;
        blk_tile0[bi as usize] = base + off_t;
        blk_cnt[bi as usize] = min(rem, m_run);
    }
    let total_tiles = tiles[experts as usize];
    let t_iters = (max_tiles - total_tiles + experts - 1u32) / experts;
    for i in 0..t_iters {
        let q = total_tiles + e + i * experts;
        if q < max_tiles {
            tile_slot[q as usize] = 0xFFFF_FFFFu32;
        }
    }
    let total_blocks = blocks[experts as usize];
    let b_iters = (max_blocks - total_blocks + experts - 1u32) / experts;
    for i in 0..b_iters {
        let bi = total_blocks + e + i * experts;
        if bi < max_blocks {
            blk_slot[bi as usize] = 0u32;
            blk_tile0[bi as usize] = 0u32;
            blk_cnt[bi as usize] = 0u32;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn place_pick(
    topk: &Array<f32>,
    rank: &Array<u32>,
    tile_base: &Array<u32>,
    row_src: &mut Array<i32>,
    row_w: &mut Array<f32>,
    tok_rows: &mut Array<u32>,
    tok_cnt: &mut Array<u32>,
    rows: u32,
    #[comptime] experts: u32,
    #[comptime] top_k: u32,
) -> u32 {
    let p = ABSOLUTE_POS as u32;
    let width = comptime!(2 * top_k + 1);
    let mut flag = 0u32;
    if p < rows * top_k {
        let r = p / top_k;
        let j = p % top_k;
        let rb = r * width;
        let e = u32::cast_from(topk[(rb + j) as usize]);
        let row = tile_base[e as usize] * 16u32 + rank[(r * experts + e) as usize];
        row_src[row as usize] = i32::cast_from(r);
        row_w[row as usize] = topk[(rb + top_k + j) as usize];
        // this pick's place among its row's picks in ascending expert id: the
        // order the per-expert loop's select_assign chain added them in
        let mut q = 0u32;
        for o in 0..top_k {
            if u32::cast_from(topk[(rb + o) as usize]) < e {
                q += 1u32;
            }
        }
        tok_rows[(r * top_k + q) as usize] = row;
        if j == 0u32 {
            tok_cnt[r as usize] = top_k;
            flag = u32::cast_from(topk[(rb + width - 1u32) as usize]);
        }
    }
    flag
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn route_place(
    topk: &Array<f32>,
    rank: &Array<u32>,
    tile_base: &Array<u32>,
    row_src: &mut Array<i32>,
    row_w: &mut Array<f32>,
    tok_rows: &mut Array<u32>,
    tok_cnt: &mut Array<u32>,
    fault: &mut Array<u32>,
    rows: u32,
    #[comptime] experts: u32,
    #[comptime] top_k: u32,
) {
    let flag = place_pick(
        topk, rank, tile_base, row_src, row_w, tok_rows, tok_cnt, rows, experts, top_k,
    );
    if flag != 0u32 {
        fault[0] = flag;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn route_place_owners(
    topk: &Array<f32>,
    rank: &Array<u32>,
    tile_base: &Array<u32>,
    row_src: &mut Array<i32>,
    row_w: &mut Array<f32>,
    tok_rows: &mut Array<u32>,
    tok_cnt: &mut Array<u32>,
    faults: &mut Sequence<Array<u32>>,
    rows: u32,
    #[comptime] experts: u32,
    #[comptime] top_k: u32,
) {
    let flag = place_pick(
        topk, rank, tile_base, row_src, row_w, tok_rows, tok_cnt, rows, experts, top_k,
    );
    if flag != 0u32 {
        let row = ABSOLUTE_POS as u32 / top_k;
        #[unroll]
        for owner in 0..faults.len() {
            if row == owner as u32 {
                let cell = faults.index_mut(owner);
                cell[0] = flag;
            }
        }
    }
}

/// `out = act(gate) * up` per stacked row, Mini's softcapped SwiGLU, into BF16
/// for the down projection. Rows of tiles no expert owns are zero: no GEMM
/// wrote their `g` and `u`, so those are not read, but the trained precision
/// quantizes every row of `out`, so each must hold a value. When
/// `scaled`, `g` and `u` are first multiplied by their row's `alpha` (the
/// per-token outer scale the W4A4 GEMM leaves out).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn softcapped_swiglu<E: Scalar + Cast>(
    g: &Array<E>,
    u: &Array<E>,
    tile_slot: &Array<u32>,
    alpha: &Array<f32>,
    out: &mut Array<bf16>,
    total: u32,
    gate_cap: f32,
    up_cap: f32,
    #[comptime] inter: u32,
    #[comptime] scaled: bool,
) {
    let p = ABSOLUTE_POS as u32;
    if p < total {
        let tile = p / comptime!(inter * 16);
        if tile_slot[tile as usize] != 0xFFFF_FFFFu32 {
            let mut gv = f32::cast_from(g[p as usize]);
            let mut uv = f32::cast_from(u[p as usize]);
            if comptime!(scaled) {
                // the row's per-token outer scale of its NVFP4 activation
                let a = alpha[(p / comptime!(inter)) as usize];
                gv *= a;
                uv *= a;
            }
            let cg = Tanh::tanh(gv / gate_cap) * gate_cap;
            let cu = Tanh::tanh(uv / up_cap) * up_cap;
            // sigmoid without overflow: e = exp(-|g|), 1 / (1 + e) or e / (1 + e)
            let e = Exp::exp(-Abs::abs(gv));
            let mut s = e / (1.0f32 + e);
            if gv >= 0.0f32 {
                s = 1.0f32 / (1.0f32 + e);
            }
            out[p as usize] = bf16::cast_from(cg * s * cu);
        } else {
            out[p as usize] = bf16::cast_from(0.0f32);
        }
    }
}

fn u32s(client: &Client, v: &[u32]) -> Handle {
    client.create_from_slice(u32::as_bytes(v))
}

impl Bank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        client: &Client,
        router: Bf16W,
        bias: Vec<f32>,
        [gate, up, down]: [Proj; 3],
        top_k: usize,
        route_scale: f32,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> Bank {
        let experts = bias.len();
        Bank {
            router,
            bias: client.create_from_slice(f32::as_bytes(&bias)),
            #[cfg(test)]
            bias_host: bias,
            hidden: gate.k,
            inter: gate.n,
            gate,
            up,
            down,
            experts,
            top_k,
            route_scale,
            gate_softcap,
            up_softcap,
        }
    }

    /// The router, then the experts: `[rows, H]` f32, and the routing on the
    /// device.
    ///
    /// `fault` is the caller's cell ([`fault_cell`]): the plan writes
    /// `1 + logit` into it when a row's router logits are not finite, its form
    /// of `route_from_logits`' panic, and nothing else reads or clears it. The
    /// read is a sync, so it is the caller's to place ([`read_fault`]). The cell belongs to
    /// whoever owns the call's state, never to the bank, so one context's
    /// fault cannot reach another context sharing these weights.
    pub fn forward(&self, x: &Tensor<Bk, 2>, fault: &FaultCell) -> (Tensor<Bk, 2>, Route) {
        let dev = x.device();
        assert!(
            fault.dev == dev,
            "moe: a fault cell on {:?} for x on {dev:?}",
            fault.dev
        );
        let route = super::prof::span("router", &dev, || self.route(x));
        let out = super::prof::span("experts", &dev, || self.experts_grouped(x, &route, fault));
        (out, route)
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub(super) fn top_k(&self) -> usize {
        self.top_k
    }

    pub(super) fn hidden(&self) -> usize {
        self.hidden
    }

    pub(super) fn inter(&self) -> usize {
        self.inter
    }

    pub(super) fn gate_softcap(&self) -> f32 {
        self.gate_softcap
    }

    pub(super) fn up_softcap(&self) -> f32 {
        self.up_softcap
    }

    pub(super) fn router_w(&self) -> &Bf16W {
        &self.router
    }

    pub(super) fn route_scale(&self) -> f32 {
        self.route_scale
    }

    pub(super) fn plan_for_learn(&self, client: &Client, route: &Route, fault: &FaultCell) -> Plan {
        self.plan(client, route, fault)
    }

    pub(super) fn project_mxfp8_pub(
        &self,
        client: &Client,
        proj: &Proj,
        a: &Handle,
        plan: &Plan,
    ) -> Handle {
        self.project_mxfp8(client, proj, a, plan)
    }

    pub(super) fn gate_proj(&self) -> &Proj {
        &self.gate
    }

    pub(super) fn up_proj(&self) -> &Proj {
        &self.up
    }

    pub(super) fn down_proj(&self) -> &Proj {
        &self.down
    }

    pub(super) fn gate_proj_mut(&mut self) -> &mut Proj {
        &mut self.gate
    }

    pub(super) fn up_proj_mut(&mut self) -> &mut Proj {
        &mut self.up
    }

    pub(super) fn down_proj_mut(&mut self) -> &mut Proj {
        &mut self.down
    }

    /// Forward with an already-computed `route` (used by online learning anchor
    /// and frozen-vs-learned comparison without rerunning the router).
    pub(super) fn forward_with_route(
        &self,
        x: &Tensor<Bk, 2>,
        route: &Route,
        fault: &FaultCell,
    ) -> Tensor<Bk, 2> {
        self.experts_grouped(x, route, fault)
    }

    /// Clone ONLY the three packed MXFP8 `codes` GPU handles (device-to-device),
    /// sharing frozen `scales`, `router`, and `bias` zero-copy with the parent `Bank`.
    pub(super) fn clone_mxfp8_for_learning(&self, client: &Client) -> anyhow::Result<Bank> {
        let clone_proj = |p: &Proj, label: &str| -> anyhow::Result<Proj> {
            match &p.stack {
                Stack::Mxfp8 {
                    native,
                    codes,
                    scales,
                } => Ok(Proj {
                    n: p.n,
                    k: p.k,
                    stack: Stack::Mxfp8 {
                        native: *native,
                        codes: super::mxfp8::copy_handle(client, codes),
                        scales: scales.clone(),
                    },
                }),
                _ => anyhow::bail!("layer bank projection {label} is not Stack::Mxfp8"),
            }
        };
        Ok(Bank {
            router: Bf16W {
                h: self.router.h.clone(),
                n: self.router.n,
                k: self.router.k,
                align: self.router.align,
            },
            bias: self.bias.clone(),
            #[cfg(test)]
            bias_host: self.bias_host.clone(),
            gate: clone_proj(&self.gate, "gate")?,
            up: clone_proj(&self.up, "up")?,
            down: clone_proj(&self.down, "down")?,
            experts: self.experts,
            top_k: self.top_k,
            hidden: self.hidden,
            inter: self.inter,
            route_scale: self.route_scale,
            gate_softcap: self.gate_softcap,
            up_softcap: self.up_softcap,
        })
    }

    pub(super) fn mxfp8_handles(&self) -> anyhow::Result<[(&Handle, &Handle); 3]> {
        fn get<'a>(p: &'a Proj, label: &str) -> anyhow::Result<(&'a Handle, &'a Handle)> {
            match &p.stack {
                Stack::Mxfp8 { codes, scales, .. } => Ok((codes, scales)),
                _ => anyhow::bail!("layer bank projection {label} is not Stack::Mxfp8"),
            }
        }
        Ok([
            get(&self.gate, "gate")?,
            get(&self.up, "up")?,
            get(&self.down, "down")?,
        ])
    }

    #[cfg(test)]
    fn client(&self) -> Client {
        client_of(&Tensor::<Bk, 1>::zeros(
            [1],
            &burn::backend::cuda::CudaDevice::default(),
        ))
    }

    /// The router logits and the device top-k of `x` (`[rows, H]`).
    pub fn route(&self, x: &Tensor<Bk, 2>) -> Route {
        let [rows, h] = x.dims();
        assert_eq!(h, self.hidden);
        let client = client_of(x);
        let dev = x.device();
        let (xh, dt) = handle_of_any(x.clone());
        let lh = match dt {
            burn::tensor::DType::BF16 => linear_bf16_narrow(&client, &xh, &self.router, rows),
            burn::tensor::DType::F32 => linear_bf16_handle(&client, &xh, &self.router, rows),
            other => panic!("router: no lane for a {other:?} activation"),
        };
        let stride = self.router.n;
        let lrows = crate::models::inkling::bf16gemm::rows_for(self.router.align, rows);
        let logits = tensor_of(client.clone(), dev, lh.clone(), lrows, stride)
            .slice([0..rows, 0..self.experts]);
        let topk = router_topk_launch(
            &client,
            &lh,
            &self.bias,
            rows,
            stride,
            self.experts,
            0,
            self.top_k,
            self.route_scale,
        );
        Route {
            logits,
            topk,
            rows,
            top_k: self.top_k,
        }
    }

    /// The device plan for `route` (see the module doc). `fault` (one u32)
    /// receives `1 + logit` of a row whose router logits were not finite.
    fn plan(&self, client: &Client, route: &Route, fault: &FaultCell) -> Plan {
        self.plan_with_faults(client, route, fault, None)
    }

    fn plan_with_faults(
        &self,
        client: &Client,
        route: &Route,
        fault: &FaultCell,
        owners: Option<&[&FaultCell]>,
    ) -> Plan {
        self.plan_with_m_run(client, route, fault, owners, choose_m_run(route.rows))
    }

    fn plan_with_m_run(
        &self,
        client: &Client,
        route: &Route,
        fault: &FaultCell,
        owners: Option<&[&FaultCell]>,
        m_run: usize,
    ) -> Plan {
        assert_eq!(
            route.top_k, self.top_k,
            "plan: a route of top {} on a bank of top {}",
            route.top_k, self.top_k
        );
        let (rows, k, e) = (route.rows, self.top_k, self.experts);
        let max_tiles = max_tiles(rows, k, e);
        let max_blocks = max_blocks(rows, k, e, m_run);
        let m_max = max_tiles * MTILE;
        let sel = client.empty(rows * e * 4);
        let rank = client.empty(rows * e * 4);
        let row_src = client.empty(m_max * 4);
        let row_w = client.empty(m_max * 4);
        let tile_base = client.empty(e * 4);
        let tile_slot = client.empty(max_tiles * 4);
        let (bs, bt, bc) = (
            client.empty(max_blocks * 4),
            client.empty(max_blocks * 4),
            client.empty(max_blocks * 4),
        );
        let tok_rows = client.empty(rows * k * 4);
        let tok_cnt = client.empty(rows * 4);
        let width = 2 * k + 1;
        let span = (rows * e).max(m_max);
        unsafe {
            route_select::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::new_1d(span.div_ceil(CUBE as usize) as u32),
                CubeDim::new_1d(CUBE),
                ArrayArg::from_raw_parts(route.topk.clone(), rows * width),
                ArrayArg::from_raw_parts(sel.clone(), rows * e),
                ArrayArg::from_raw_parts(row_src.clone(), m_max),
                ArrayArg::from_raw_parts(row_w.clone(), m_max),
                ArrayArg::from_raw_parts(tok_rows.clone(), rows * k),
                rows as u32,
                m_max as u32,
                e as u32,
                k as u32,
            );
            route_rank::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(e as u32),
                ArrayArg::from_raw_parts(sel.clone(), rows * e),
                ArrayArg::from_raw_parts(rank.clone(), rows * e),
                ArrayArg::from_raw_parts(tile_base.clone(), e),
                ArrayArg::from_raw_parts(tile_slot.clone(), max_tiles),
                ArrayArg::from_raw_parts(bs.clone(), max_blocks),
                ArrayArg::from_raw_parts(bt.clone(), max_blocks),
                ArrayArg::from_raw_parts(bc.clone(), max_blocks),
                rows as u32,
                max_tiles as u32,
                max_blocks as u32,
                e as u32,
                m_run as u32,
            );
            macro_rules! place {
                ($kernel:ident, $destination:expr) => {
                    $kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                        client,
                        CubeCount::new_1d((rows * k).div_ceil(CUBE as usize) as u32),
                        CubeDim::new_1d(CUBE),
                        ArrayArg::from_raw_parts(route.topk.clone(), rows * width),
                        ArrayArg::from_raw_parts(rank.clone(), rows * e),
                        ArrayArg::from_raw_parts(tile_base.clone(), e),
                        ArrayArg::from_raw_parts(row_src.clone(), m_max),
                        ArrayArg::from_raw_parts(row_w.clone(), m_max),
                        ArrayArg::from_raw_parts(tok_rows.clone(), rows * k),
                        ArrayArg::from_raw_parts(tok_cnt.clone(), rows),
                        $destination,
                        rows as u32,
                        e as u32,
                        k as u32,
                    )
                };
            }
            if let Some(owners) = owners {
                assert_eq!(owners.len(), rows);
                let destinations = owners
                    .iter()
                    .map(|cell| ArrayArg::from_raw_parts(cell.handle.clone(), 1))
                    .collect();
                place!(route_place_owners, destinations);
            } else {
                place!(
                    route_place,
                    ArrayArg::from_raw_parts(fault.handle.clone(), 1)
                );
            }
        }
        let blk = BlockPlanDev {
            slot: bs,
            tile0: bt,
            cnt: bc,
            blocks: max_blocks,
            planes: m_run,
            rows_real: rows * k,
        };
        Plan {
            row_src,
            row_w,
            tile_slot,
            tok_rows,
            tok_cnt,
            blk,
            max_tiles,
        }
    }

    /// One MXFP8 projection as the BF16 GEMM multiplies it: `[m, n]` f32 from
    /// the MXFP8-rounded activations `a` (`[m, k]` BF16).
    fn project_mxfp8(&self, client: &Client, p: &Proj, a: &Handle, plan: &Plan) -> Handle {
        let m = plan.max_tiles * MTILE;
        match &p.stack {
            Stack::Mxfp8 { codes, scales, .. } => {
                super::mxfp8::project(client, a, codes, scales, &plan.blk, m, p.n, p.k)
            }
            Stack::Bf16 { w, off } => bf16_linear_grouped_launch(
                client,
                a,
                w,
                self.experts * p.n * p.k * 2,
                &plan.blk,
                off,
                self.experts,
                m,
                p.k,
                p.n,
            ),
            Stack::Nvfp4 { .. } => unreachable!("MXFP8 projection on an NVFP4 bank"),
        }
    }

    /// The grouped experts over `x` (`[rows, H]`) routed by `route`:
    /// `[rows, H]` f32, each row the weighted sum of its picks' outputs.
    /// `fault` as in [`Bank::forward`]. The precision is the module doc's. The
    /// kernels below launch unchecked, so the shapes are checked here.
    fn experts_grouped(
        &self,
        x: &Tensor<Bk, 2>,
        route: &Route,
        fault: &FaultCell,
    ) -> Tensor<Bk, 2> {
        let [rows, h] = x.dims();
        assert_eq!(
            h, self.hidden,
            "experts: x is {h} wide, the bank's hidden size is {}",
            self.hidden
        );
        assert_eq!(
            route.rows, rows,
            "experts: a route of {} rows for {rows} rows of x",
            route.rows
        );
        assert_eq!(
            route.top_k, self.top_k,
            "experts: a route of top {} on a bank of top {}",
            route.top_k, self.top_k
        );
        let client = client_of(x);
        let plan = self.plan(&client, route, fault);
        self.execute_plan(x, client, plan)
    }

    pub(super) fn packed_rows(
        &self,
        x: &Tensor<Bk, 2>,
        faults: &[&FaultCell],
    ) -> (Tensor<Bk, 2>, Route) {
        assert_eq!(x.dims(), [faults.len(), self.hidden]);
        let dev = x.device();
        assert!(faults.iter().all(|cell| cell.dev == dev));
        let client = client_of(x);
        let route = super::prof::span("router", &dev, || self.route(x));
        let plan = self.plan_with_faults(&client, &route, faults[0], Some(faults));
        let out = super::prof::span("experts", &dev, || self.execute_plan(x, client, plan));
        (out, route)
    }

    fn execute_plan(&self, x: &Tensor<Bk, 2>, client: Client, plan: Plan) -> Tensor<Bk, 2> {
        let [rows, h] = x.dims();
        let dev = x.device();
        let m = plan.max_tiles * MTILE;
        let (xh, dt) = handle_of_any(x.clone());
        let out = if let (
            Stack::Nvfp4 {
                codes: gc,
                scales: gs,
                scale2: gs2,
            },
            Stack::Nvfp4 {
                codes: uc,
                scales: us,
                scale2: us2,
            },
            Stack::Nvfp4 {
                codes: dc,
                scales: ds,
                scale2: ds2,
            },
        ) = (&self.gate.stack, &self.up.stack, &self.down.stack)
        {
            // W4A4: fused gather + Four Over Six NVFP4 quantisation -> fused
            // multi-tile gate+up+softcapped SwiGLU -> active-tile quantisation
            // -> multi-tile down -> vectorized alpha-fused weighted scatter.
            let (ac, asc, alpha) = match dt {
                burn::tensor::DType::F32 => gather_quantize_nvfp4_46_f32(
                    &client,
                    &xh,
                    &plan.tile_slot,
                    &plan.row_src,
                    rows,
                    m,
                    h,
                ),
                burn::tensor::DType::BF16 => gather_quantize_nvfp4_46_bf16(
                    &client,
                    &xh,
                    &plan.tile_slot,
                    &plan.row_src,
                    rows,
                    m,
                    h,
                ),
                other => panic!("experts: no lane for a {other:?} activation"),
            };
            let (sc, ssc, alpha2) = if self.gate_softcap > 0.0
                && self.up_softcap > 0.0
                && self.inter.is_multiple_of(16)
            {
                super::nvfp4::gate_up_swiglu_quant(
                    &client,
                    &ac,
                    &asc,
                    &alpha,
                    (gc, gs, gs2),
                    (uc, us, us2),
                    &plan.blk,
                    self.experts,
                    m,
                    h,
                    self.inter,
                    self.gate_softcap,
                    self.up_softcap,
                )
            } else {
                let s = super::nvfp4::gate_up_swiglu(
                    &client,
                    &ac,
                    &asc,
                    &alpha,
                    (gc, gs, gs2),
                    (uc, us, us2),
                    &plan.blk,
                    self.experts,
                    m,
                    h,
                    self.inter,
                    self.gate_softcap,
                    self.up_softcap,
                );
                quantize_nvfp4_46_active_bf16(
                    &client,
                    &s,
                    &plan.tile_slot,
                    &plan.row_src,
                    m,
                    self.inter,
                )
            };
            let y = super::nvfp4::down_project_bf16_scaled(
                &client,
                &sc,
                &ssc,
                &alpha2,
                dc,
                ds,
                ds2,
                &plan.blk,
                self.experts,
                m,
                self.inter,
                h,
            );
            scatter_weighted_bf16(
                &client,
                &y,
                &plan.row_w,
                &plan.tok_rows,
                &plan.tok_cnt,
                m,
                rows,
                h,
                self.top_k,
            )
        } else if let (
            Stack::Mxfp8 {
                codes: gc,
                scales: gs,
                native: true,
            },
            Stack::Mxfp8 {
                codes: uc,
                scales: us,
                native: true,
            },
            Stack::Mxfp8 {
                codes: dc,
                scales: ds,
                native: true,
            },
        ) = (&self.gate.stack, &self.up.stack, &self.down.stack)
        {
            let aq = match dt {
                burn::tensor::DType::F32 => {
                    gather_pack_mxfp8_f32(&client, &xh, &plan.tile_slot, &plan.row_src, rows, m, h)
                }
                burn::tensor::DType::BF16 => {
                    gather_pack_mxfp8_bf16(&client, &xh, &plan.tile_slot, &plan.row_src, rows, m, h)
                }
                other => panic!("experts: no lane for a {other:?} activation"),
            };
            let s = super::mxfp8::scaled_gate_up_swiglu(
                &client,
                &aq,
                (gc, gs),
                (uc, us),
                &plan.blk,
                m,
                self.inter,
                h,
                self.gate_softcap,
                self.up_softcap,
            );
            let sq = pack_mxfp8_active(&client, &s, &plan.tile_slot, &plan.row_src, m, self.inter);
            let y = super::mxfp8::scaled_project(&client, &sq, dc, ds, &plan.blk, m, h, self.inter);
            scatter_weighted_bf16(
                &client,
                &y,
                &plan.row_w,
                &plan.tok_rows,
                &plan.tok_cnt,
                m,
                rows,
                h,
                self.top_k,
            )
        } else {
            // MXFP8 fallback: the activations rounded to MXFP8 and held as BF16,
            // against the decoded MXFP8 weights, in the BF16 GEMM (whose
            // accumulator and order are its own, not shown to be an FP8 MMA's).
            let a = match dt {
                burn::tensor::DType::F32 => {
                    gather_grouped_bf16(&client, &xh, &plan.row_src, rows, m, h)
                }
                burn::tensor::DType::BF16 => {
                    gather_grouped_bf16_from_bf16(&client, &xh, &plan.row_src, rows, m, h)
                }
                other => panic!("experts: no lane for a {other:?} activation"),
            };
            let s = client.empty(m * self.inter * 2);
            let aq = qdq_mxfp8_bf16(&client, &a, m, h);
            let g = self.project_mxfp8(&client, &self.gate, &aq, &plan);
            let u = self.project_mxfp8(&client, &self.up, &aq, &plan);
            self.swiglu::<f32>(&client, g, u, None, &plan, &s);
            let sq = qdq_mxfp8_bf16(&client, &s, m, self.inter);
            let y = self.project_mxfp8(&client, &self.down, &sq, &plan);
            scatter_weighted(
                &client,
                &y,
                &plan.row_w,
                &plan.tok_rows,
                &plan.tok_cnt,
                m,
                rows,
                h,
                self.top_k,
            )
        };
        tensor_of(client, dev, out, rows, h)
    }

    /// [`softcapped_swiglu`] over every stacked row of `plan` into `s` (`[m,
    /// inter]` BF16); `alpha` (`[m]` f32) scales `g` and `u` per row first.
    fn swiglu<E: Scalar + Cast>(
        &self,
        client: &Client,
        g: Handle,
        u: Handle,
        alpha: Option<&Handle>,
        plan: &Plan,
        s: &Handle,
    ) {
        let m = plan.max_tiles * MTILE;
        let total = m * self.inter;
        unsafe {
            softcapped_swiglu::launch_unchecked::<E, cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::new_1d(total.div_ceil(CUBE as usize) as u32),
                CubeDim::new_1d(CUBE),
                ArrayArg::from_raw_parts(g, total),
                ArrayArg::from_raw_parts(u, total),
                ArrayArg::from_raw_parts(plan.tile_slot.clone(), plan.max_tiles),
                ArrayArg::from_raw_parts(
                    alpha.unwrap_or(&plan.row_w).clone(),
                    if alpha.is_some() { m } else { 1 },
                ),
                ArrayArg::from_raw_parts(s.clone(), total),
                total as u32,
                self.gate_softcap,
                self.up_softcap,
                self.inter as u32,
                alpha.is_some(),
            );
        }
    }
}

/// One NVFP4 projection's planes, permuted on the device from row order into
/// the order the grouped GEMM's B fragments read them in: the same bytes in
/// the layout of [`crate::models::inkling::fp4gemm::swizzle_b_codes`] and
/// `swizzle_b_scales`, a whole stack of `[n, k]` planes in one launch. `words`
/// is a plane's 32-bit words (`n * k / 8` codes, `n * k / 64` scales) and
/// `row_words` those of one weight row of one 64-wide `k` tile (8 codes, 1
/// scales).
#[cube(launch_unchecked)]
fn fragment_order(
    src: &Array<u32>,
    dst: &mut Array<u32>,
    words: u32,
    k_tiles: u32,
    #[comptime] row_words: u32,
) {
    let p = ABSOLUTE_POS as u32;
    if p < dst.len() as u32 {
        let plane = p / words;
        let at = p % words;
        let block = comptime!(8 * row_words);
        let tile = at / block;
        let o = at % block;
        // four words of a row per load, 32 words (the whole warp) a load
        let per = comptime!(if row_words == 8 { 4u32 } else { 1u32 });
        let load = o / (8u32 * per);
        let lane = o % (8u32 * per);
        let row = (tile / k_tiles) * 8u32 + lane / per;
        let word = load * per + lane % per;
        dst[p as usize] =
            src[(plane * words + (row * k_tiles + tile % k_tiles) * row_words + word) as usize];
    }
}

/// `bytes` (`planes` of `[n, k]`, `per_word` weights to a 32-bit word: 8 for
/// E2M1 codes, 64 for E4M3 scales of 16) on the device in fragment order.
fn fragment_ordered(
    client: &Client,
    bytes: &[u8],
    planes: usize,
    n: usize,
    k: usize,
    per_word: usize,
) -> Handle {
    assert!(
        n % 8 == 0 && k % 64 == 0,
        "[{n}, {k}] is not whole fragments"
    );
    let words = n * k / per_word;
    assert_eq!(bytes.len(), planes * words * 4);
    let total = planes * words;
    assert!(
        total <= u32::MAX as usize,
        "{total} words are past the 32-bit index"
    );
    let src = client.create_from_slice(bytes);
    let dst = client.empty(bytes.len());
    unsafe {
        fragment_order::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(
                total.div_ceil(CUBE as usize).div_ceil(1 << 12) as u32,
                1 << 12,
                1,
            ),
            CubeDim::new_1d(CUBE),
            ArrayArg::from_raw_parts(src, total),
            ArrayArg::from_raw_parts(dst.clone(), total),
            words as u32,
            (k / 64) as u32,
            (64 / per_word) as u32,
        );
    }
    dst
}

/// Bind helpers: one projection's stack from per-expert host bytes, in row
/// order.
pub(super) fn nvfp4_proj(
    client: &Client,
    codes: &[u8],
    scales: &[u8],
    scale2: Vec<f32>,
    n: usize,
    k: usize,
) -> Proj {
    let experts = scale2.len();
    assert_eq!(codes.len(), experts * n * k / 2);
    assert_eq!(scales.len(), experts * n * k / GROUP);
    Proj {
        stack: Stack::Nvfp4 {
            codes: fragment_ordered(client, codes, experts, n, k, 8),
            scales: fragment_ordered(client, scales, experts, n, k, 64),
            scale2: client.create_from_slice(f32::as_bytes(&scale2)),
        },
        n,
        k,
    }
}

pub(super) fn bf16_proj(client: &Client, bytes: &[u8], experts: usize, n: usize, k: usize) -> Proj {
    assert_eq!(bytes.len(), experts * n * k * 2);
    let off: Vec<u64> = (0..experts).map(|e| (e * n * k) as u64).collect();
    Proj {
        stack: Stack::Bf16 {
            w: client.create_from_slice(bytes),
            off: client.create_from_slice(u64::as_bytes(&off)),
        },
        n,
        k,
    }
}

/// A router fault cell for [`Bank::forward`]: one u32 on one device, `1 +
/// logit` once a row's router logits were not finite. Only [`fault_cell`]
/// builds one, so its buffer is always that one u32; the handle stays in this
/// module, and [`Bank::forward`] checks the device. A clone is the same cell.
#[derive(Clone)]
pub struct FaultCell {
    handle: Handle,
    client: Client,
    dev: Dev,
}

impl FaultCell {
    /// The device the cell lives on.
    pub fn device(&self) -> &Dev {
        &self.dev
    }
}

/// A fresh fault cell on `dev`: one u32, zero.
pub fn fault_cell(dev: &Dev) -> FaultCell {
    let client = client_of(&Tensor::<Bk, 1>::zeros([1], dev));
    FaultCell {
        handle: u32s(&client, &[0]),
        client,
        dev: dev.clone(),
    }
}

/// Read a fault cell: `Some(logit + 1)` if a row's router logits were not
/// finite. The read is a sync.
pub fn read_fault(fault: &FaultCell) -> Option<u32> {
    let b = fault
        .client
        .read_one(fault.handle.clone())
        .expect("read the router fault cell");
    let v = u32::from_bytes(&b)[0];
    (v != 0).then_some(v)
}

#[cfg(test)]
impl Bank {
    pub(super) fn is_nvfp4(&self) -> bool {
        matches!(self.gate.stack, Stack::Nvfp4 { .. })
    }

    /// Identical input, identical bits: row `r` of `x` alone and inside `x`,
    /// under `route`'s routing of it, gives the same activation codes, scales
    /// and outer scale (NVFP4) or rounded values (MXFP8), and the same expert
    /// output, bit for bit. Returns what it counted.
    pub(super) fn row_is_its_own(
        &self,
        x: &Tensor<Bk, 2>,
        route: &Route,
        r: usize,
    ) -> Result<String, String> {
        let [rows, h] = x.dims();
        let client = client_of(x);
        let read = |h: &Handle| client.read_one(h.clone()).expect("read").to_vec();
        let one = x.clone().slice([r..r + 1, 0..h]);
        let quant = |t: Tensor<Bk, 2>, n: usize| -> Vec<(&'static str, Vec<u8>, usize)> {
            let (hd, dt) = handle_of_any(t.cast(burn::tensor::FloatDType::BF16));
            assert_eq!(dt, burn::tensor::DType::BF16);
            if self.is_nvfp4() {
                let (c, s, a) = quantize_nvfp4_46_bf16(&client, &hd, n, h);
                vec![
                    ("codes", read(&c), h / 2),
                    ("scales", read(&s), h / GROUP),
                    ("outer scale", read(&a), 4),
                ]
            } else {
                vec![(
                    "MXFP8 values",
                    read(&qdq_mxfp8_bf16(&client, &hd, n, h)),
                    h * 2,
                )]
            }
        };
        let mut seen = Vec::new();
        for ((name, a, per), (_, b, _)) in quant(one.clone(), 1)
            .into_iter()
            .zip(quant(x.clone(), rows))
        {
            if a[..per] != b[r * per..(r + 1) * per] {
                return Err(format!(
                    "row {r}: its {name} alone are not its {name} among {rows} rows"
                ));
            }
            if a[..per].iter().all(|v| *v == 0) {
                return Err(format!(
                    "row {r}: its {name} are all zero, which shows nothing"
                ));
            }
            seen.push(format!("{per} bytes of {name}"));
        }
        let w = 2 * self.top_k + 1;
        let topk = f32::from_bytes(&read(&route.topk)).to_vec();
        let given = Route {
            logits: route.logits.clone().slice([r..r + 1, 0..self.experts]),
            topk: client.create_from_slice(f32::as_bytes(&topk[r * w..(r + 1) * w])),
            rows: 1,
            top_k: self.top_k,
        };
        let host = |t: Tensor<Bk, 2>| t.into_data().convert::<f32>().to_vec::<f32>().expect("f32");
        let dev = x.device();
        let alone = host(self.experts_grouped(&one, &given, &fault_cell(&dev)));
        let among = host(self.experts_grouped(x, route, &fault_cell(&dev)));
        let same = alone
            .iter()
            .zip(&among[r * h..(r + 1) * h])
            .filter(|(p, q)| p.to_bits() == q.to_bits())
            .count();
        if same != h || !alone.iter().all(|v| v.is_finite()) || alone.iter().all(|v| *v == 0.0) {
            return Err(format!(
                "row {r}: {same} of {h} expert outputs are the bits of the {rows}-row call's"
            ));
        }
        Ok(format!(
            "row {r} of {rows}, alone and beside the others: {} and {h} outputs bit-equal",
            seen.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    //! The grouped experts against the same bank's experts one at a time, on the
    //! same device routing, and the device routing against
    //! `route_from_logits`. Bug detectors for a change that claims the same
    //! math: a wrong tile, row, expert offset or scale is an order-one error.
    use super::*;
    use crate::models::inkling::block::route_from_logits;
    use crate::models::inkling2_loop::one_expert::{
        MXFP8_BOUND, NVFP4_BOUND, combine, qdq_mx, qdq46, swiglu, worst_row,
    };
    use crate::models::inkling2_loop::sliding::Dims;
    use burn::tensor::TensorData;

    fn dev() -> burn::backend::cuda::CudaDevice {
        burn::backend::cuda::CudaDevice::default()
    }

    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self, scale: f32) -> f32 {
            ((self.u() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
        }
        fn byte(&mut self) -> u8 {
            (self.u() >> 32) as u8
        }
    }

    fn dims(h: usize, i: usize, e: usize, k: usize) -> Dims {
        Dims {
            hidden: h,
            heads: 1,
            kv_heads: 1,
            head_dim: 1,
            d_rel: 1,
            rel_extent: 1,
            window: 1,
            kernel: 1,
            experts: e,
            top_k: k,
            inter: i,
            eps: 1e-6,
            qk_clip: 1.0,
            rel_clip: 1.0,
            gate_softcap: 4.0,
            up_softcap: 25.0,
            route_scale: 8.0,
            block: 6,
        }
    }

    fn bf16_bytes(r: &mut Rng, n: usize, scale: f32) -> Vec<u8> {
        (0..n)
            .flat_map(|_| half::bf16::from_f32(r.f(scale)).to_le_bytes())
            .collect()
    }

    /// A bank of random experts: NVFP4 (codes any byte, E4M3 scales 0.25..1)
    /// or BF16, and a random BF16 router.
    fn bank(d: &Dims, nvfp4: bool, seed: u64) -> Bank {
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev()));
        let mut r = Rng(seed);
        let (e, h, i) = (d.experts, d.hidden, d.inter);
        let mut proj = |n: usize, k: usize| -> Proj {
            if nvfp4 {
                let codes: Vec<u8> = (0..e * n * k / 2).map(|_| r.byte()).collect();
                let scales: Vec<u8> = (0..e * n * k / GROUP)
                    .map(|_| 0x28 + r.byte() % 16)
                    .collect();
                let scale2: Vec<f32> = (0..e).map(|_| 0.004 + r.f(0.002).abs()).collect();
                nvfp4_proj(&client, &codes, &scales, scale2, n, k)
            } else {
                bf16_proj(&client, &bf16_bytes(&mut r, e * n * k, 0.03), e, n, k)
            }
        };
        let projs = [proj(i, h), proj(i, h), proj(h, i)];
        let router = Bf16W {
            h: client.create_from_slice(&bf16_bytes(&mut r, e * h, 0.05)),
            n: e,
            k: h,
            align: 16,
        };
        let bias: Vec<f32> = (0..e).map(|_| r.f(0.02)).collect();
        Bank::new(
            &client,
            router,
            bias,
            projs,
            d.top_k,
            d.route_scale,
            d.gate_softcap,
            d.up_softcap,
        )
    }

    fn x(rows: usize, h: usize, seed: u64) -> Tensor<Bk, 2> {
        let mut r = Rng(seed);
        Tensor::from_data(
            TensorData::new(
                (0..rows * h).map(|_| r.f(1.0)).collect::<Vec<_>>(),
                [rows, h],
            ),
            &dev(),
        )
    }

    fn host(t: Tensor<Bk, 2>) -> Vec<f32> {
        t.into_data().convert::<f32>().to_vec().unwrap()
    }

    /// The device top-k against `route_from_logits` on the same logits:
    /// identical sets, except a row whose 8th and 9th selection scores are
    /// within 1e-6, which is reported, not failed. Weights compared on rows
    /// whose sets agree.
    #[test]
    fn device_routing_matches_route_from_logits() {
        let d = dims(2304, 1152, 128, 8);
        let b = bank(&d, true, 0x1234);
        let rows = 300;
        let xs = x(rows, d.hidden, 0x4321);
        let route = b.route(&xs);
        let logits = route.logits();
        let host_routes = route_from_logits(
            &logits,
            &b.bias_host,
            1.0,
            d.route_scale,
            rows,
            d.experts,
            0,
            d.top_k,
        );
        let picks = route.picks();
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let (mut same, mut near_ties, mut worst_w) = (0, 0, 0f32);
        for (row, (hr, (de, dw))) in host_routes.iter().zip(&picks).enumerate() {
            let a: std::collections::BTreeSet<_> = hr.experts.iter().collect();
            let bset: std::collections::BTreeSet<_> = de.iter().collect();
            if a == bset {
                same += 1;
                for (j, e) in de.iter().enumerate() {
                    let hj = hr.experts.iter().position(|x| x == e).unwrap();
                    worst_w = worst_w
                        .max((dw[j] - hr.weights[hj]).abs() / hr.weights[hj].abs().max(1e-6));
                }
                continue;
            }
            let mut s: Vec<f32> = (0..d.experts)
                .map(|e| sig(logits[row * d.experts + e]) + b.bias_host[e])
                .collect();
            s.sort_by(|x, y| y.total_cmp(x));
            let gap = s[d.top_k - 1] - s[d.top_k];
            assert!(
                gap < 1e-6,
                "row {row}: device picks {de:?}, host picks {:?}, 8th-9th gap {gap}",
                hr.experts
            );
            near_ties += 1;
        }
        eprintln!(
            "MOE routing: {same} of {rows} rows identical sets, {near_ties} near ties, worst weight rel diff {worst_w:.3e}"
        );
        assert!(worst_w < 1e-4, "weights differ by {worst_w}");
    }

    fn u32s_of(client: &Client, h: &Handle) -> Vec<u32> {
        u32::from_bytes(&client.read_one(h.clone()).expect("read")).to_vec()
    }

    fn f32s_of(client: &Client, h: &Handle) -> Vec<f32> {
        f32::from_bytes(&client.read_one(h.clone()).expect("read")).to_vec()
    }

    /// A [`Route`] whose top-k buffer is `topk` (host values), over `route`'s logits.
    fn with_topk(client: &Client, route: &Route, topk: &[f32]) -> Route {
        Route {
            logits: route.logits.clone(),
            topk: client.create_from_slice(f32::as_bytes(topk)),
            rows: route.rows,
            top_k: route.top_k,
        }
    }

    /// The fault lands in the cell the call was given and in no other: a
    /// second call on the same bank with its own cell, on finite input, stays
    /// clear and gives the output it gave before the faulted call, bit for bit
    /// (what a second session over the same weights sees). The faulted route
    /// is a real device route with one row's flag column set, so the plan's
    /// picks stay well formed and only the flag path is under test.
    #[test]
    fn a_fault_lands_only_in_the_cell_it_was_given() {
        let d = dims(2304, 1152, 128, 8);
        let b = bank(&d, true, 0xfa17);
        let client = b.client();
        let rows = 37;
        let xs = x(rows, d.hidden, 0x0bad);
        let route = b.route(&xs);
        let before_cell = fault_cell(&dev());
        let before = host(b.experts_grouped(&xs, &route, &before_cell));
        assert_eq!(read_fault(&before_cell), None);

        let mut topk = f32s_of(&client, &route.topk);
        let w = 2 * d.top_k + 1;
        assert!(
            topk.chunks(w).all(|r| r[w - 1] == 0.0),
            "the input route is already flagged"
        );
        topk[5 * w + w - 1] = 42.0;
        let faulted = with_topk(&client, &route, &topk);
        let a = fault_cell(&dev());
        let _ = host(b.experts_grouped(&xs, &faulted, &a));
        assert_eq!(read_fault(&a), Some(42), "the faulted call's cell");
        assert_eq!(read_fault(&before_cell), None, "an earlier call's cell");

        let c = fault_cell(&dev());
        let after = host(b.experts_grouped(&xs, &route, &c));
        assert_eq!(read_fault(&c), None, "a later call's own cell");
        assert_eq!(read_fault(&a), Some(42), "a set cell stays set");
        let same = before
            .iter()
            .zip(&after)
            .filter(|(p, q)| p.to_bits() == q.to_bits())
            .count();
        assert_eq!(
            same,
            before.len(),
            "the bank's output changed after another cell's fault"
        );
        eprintln!(
            "MOE fault: cell A {:?}, earlier and later cells clear, later output {same} of {} equal",
            read_fault(&a),
            before.len()
        );
    }

    /// Non-finite router logits, through the real top-k and the plan: rows
    /// that are finite, partly non-finite (one NaN, one +inf, one -inf,
    /// 121 NaN of 128) and fully NaN. Every index the gather, the GEMMs and
    /// the scatter consume is read back and checked in range; the experts
    /// complete; the cell holds a flag; and a finite call on the same bank
    /// afterwards matches the one before, bit for bit.
    ///
    /// Before each faulted plan, buffers the size of `tok_rows` are filled
    /// with an out-of-range value and dropped, so the pool is likely, not
    /// certain, to hand one back: without the init in `route_select` the
    /// fully-NaN row's unwritten slots then read as that value.
    #[test]
    fn non_finite_router_rows_keep_every_index_in_range() {
        let d = dims(2304, 1152, 128, 8);
        let (e, k) = (d.experts, d.top_k);
        let b = bank(&d, true, 0x7a11);
        let client = b.client();
        let rows = 37;
        let xs = x(rows, d.hidden, 0x1157);
        let good = b.route(&xs);
        let good_cell = fault_cell(&dev());
        let before = host(b.experts_grouped(&xs, &good, &good_cell));
        assert_eq!(read_fault(&good_cell), None);

        let mut logits = good.logits();
        logits[2 * e + 17] = f32::NAN;
        logits[3 * e + 40] = f32::INFINITY;
        logits[4 * e + 90] = f32::NEG_INFINITY;
        for v in &mut logits[6 * e..6 * e + 121] {
            *v = f32::NAN;
        }
        for v in &mut logits[9 * e..10 * e] {
            *v = f32::NAN;
        }
        for v in &mut logits[(rows - 1) * e..rows * e] {
            *v = f32::NAN;
        }
        let lh = client.create_from_slice(f32::as_bytes(&logits));
        let topk = router_topk_launch(&client, &lh, &b.bias, rows, e, e, 0, k, b.route_scale);
        let bad = Route {
            logits: good.logits.clone(),
            topk,
            rows,
            top_k: k,
        };
        let tv = f32s_of(&client, &bad.topk);
        let w = 2 * k + 1;
        let picks_of =
            |r: usize| -> Vec<u32> { tv[r * w..r * w + k].iter().map(|v| *v as u32).collect() };
        assert!(
            picks_of(9).iter().all(|p| *p == 0),
            "a fully NaN row is meant to repeat expert 0: {:?}",
            picks_of(9)
        );
        for r in [0, 2, 3, 4] {
            let mut p = picks_of(r);
            p.sort();
            p.dedup();
            assert_eq!(p.len(), k, "row {r}: picks repeat: {:?}", picks_of(r));
        }

        for round in 0..2 {
            for _ in 0..64 {
                drop(client.create_from_slice(u32::as_bytes(&vec![0x7fff_fff0u32; rows * k])));
            }
            let cell = fault_cell(&dev());
            let plan = b.plan(&client, &bad, &cell);
            let m_max = plan.max_tiles * MTILE;
            let tok_rows = u32s_of(&client, &plan.tok_rows);
            let tok_cnt = u32s_of(&client, &plan.tok_cnt);
            let row_src =
                i32::from_bytes(&client.read_one(plan.row_src.clone()).expect("read")).to_vec();
            let tile_slot = u32s_of(&client, &plan.tile_slot);
            let bad_slots: Vec<(usize, u32)> = tok_rows
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, v)| *v as usize >= m_max)
                .collect();
            assert!(
                bad_slots.is_empty(),
                "round {round}: tok_rows out of range (m_max {m_max}): {:?}",
                &bad_slots[..bad_slots.len().min(8)]
            );
            assert!(tok_cnt.iter().all(|c| *c as usize == k), "tok_cnt");
            assert!(
                row_src
                    .iter()
                    .all(|v| *v >= -1 && (*v as i64) < rows as i64),
                "row_src"
            );
            assert!(
                tile_slot
                    .iter()
                    .all(|v| (*v as usize) < e || *v == NO_EXPERT),
                "tile_slot"
            );
            let out = host(b.experts_grouped(&xs, &bad, &cell));
            let flag = read_fault(&cell);
            assert!(flag.is_some(), "round {round}: no fault recorded");
            let finite_rows = (0..rows)
                .filter(|r| {
                    out[r * d.hidden..(r + 1) * d.hidden]
                        .iter()
                        .all(|v| v.is_finite())
                })
                .count();
            eprintln!(
                "MOE non-finite round {round}: m_max {m_max}, tok_rows max {}, row 6 slots {:?}, row 9 slots {:?}, flag {flag:?}, {finite_rows} of {rows} output rows finite",
                tok_rows.iter().max().unwrap(),
                &tok_rows[6 * k..7 * k],
                &tok_rows[9 * k..10 * k],
            );
        }

        let after_cell = fault_cell(&dev());
        let after = host(b.experts_grouped(&xs, &good, &after_cell));
        assert_eq!(read_fault(&after_cell), None);
        let same = before
            .iter()
            .zip(&after)
            .filter(|(p, q)| p.to_bits() == q.to_bits())
            .count();
        assert_eq!(
            same,
            before.len(),
            "a finite call after the faulted ones changed"
        );
    }

    // ---- the trained expert precision -----------------------------------

    /// E4M3 round to nearest, ties to the even byte, as `cvt.rn` does.
    fn e4m3_rne(v: f32) -> u8 {
        use crate::models::inkling::nvfp4::e4m3_to_f32;
        let (mut best, mut bestd) = (0u8, f32::INFINITY);
        for b in 0u8..=0x7E {
            let d = (e4m3_to_f32(b) - v.abs()).abs();
            if d < bestd || (d == bestd && b % 2 == 0) {
                (best, bestd) = (b, d);
            }
        }
        if v < 0.0 { best | 0x80 } else { best }
    }

    /// E2M1 code of `q`: nearest magnitude, ties to the even code, saturating at 6.
    fn e2m1_rne(q: f32) -> u8 {
        const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let a = q.abs().min(6.0);
        let (mut best, mut bestd) = (0u8, f32::INFINITY);
        for (c, m) in MAG.iter().enumerate() {
            let d = (m - a).abs();
            if d < bestd || (d == bestd && c % 2 == 0) {
                (best, bestd) = (c as u8, d);
            }
        }
        if q.is_sign_negative() { best | 8 } else { best }
    }

    fn e2m1_mag(c: u8) -> f32 {
        let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 != 0 { -m } else { m }
    }

    /// Host twin of `quantize_nvfp4_46_bf16`: (codes bytes, scale bytes, alpha).
    /// `fma`: the candidate errors as `fma(E2M1, a, -x)`, the contraction
    /// the device compiler may apply; the twin is run both ways.
    fn quant46_host(x: &[f32], rows: usize, k: usize, fma: bool) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        use crate::models::inkling::nvfp4::e4m3_to_f32;
        let (mut codes, mut scales, mut alphas) = (
            vec![0u8; rows * k / 2],
            vec![0u8; rows * k / 16],
            vec![0f32; rows],
        );
        for r in 0..rows {
            let row = &x[r * k..(r + 1) * k];
            let alpha = row.iter().fold(0f32, |m, v| m.max(v.abs())) / (6.0 * 256.0);
            alphas[r] = alpha;
            for b in 0..k / 16 {
                let blk = &row[b * 16..(b + 1) * 16];
                let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                if !(alpha > 0.0 && amax > 0.0) {
                    continue;
                }
                let cand = |target: f32| {
                    let se = e4m3_rne(amax / (alpha * target));
                    let a = e4m3_to_f32(se) * alpha;
                    let inv = if a > 0.0 { 1.0 / a } else { 0.0 };
                    let cs: Vec<u8> = blk.iter().map(|v| e2m1_rne(v * inv)).collect();
                    let mut err = 0f32;
                    let d = |c: u8, v: f32| {
                        if fma {
                            e2m1_mag(c).mul_add(a, -v).abs()
                        } else {
                            (e2m1_mag(c) * a - v).abs()
                        }
                    };
                    for i in 0..8 {
                        err += d(cs[i], blk[i]);
                        err += d(cs[8 + i], blk[8 + i]);
                    }
                    (se, cs, err)
                };
                let (s6, c6, e6) = cand(6.0);
                let (s4, c4, e4) = cand(4.0);
                let (se, cs) = if e4 < e6 { (s4, c4) } else { (s6, c6) };
                let gb = r * k / 16 + b;
                scales[gb] = se;
                for i in 0..8 {
                    codes[gb * 8 + i] = cs[2 * i] | (cs[2 * i + 1] << 4);
                }
            }
        }
        (codes, scales, alphas)
    }

    /// BF16 activations whose blocks span six orders of magnitude, so both 4/6
    /// candidates win somewhere, plus a zero row.
    fn spread_rows(rows: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng(seed);
        let mut v = Vec::with_capacity(rows * k);
        for row in 0..rows {
            for b in 0..k / 16 {
                let scale = 10f32.powf(r.f(3.0));
                for _ in 0..16 {
                    let x = if row == 3 { 0.0 } else { r.f(scale) };
                    v.push(half::bf16::from_f32(x).to_f32());
                }
                let _ = b;
            }
        }
        v
    }

    fn bf16_handle(client: &Client, v: &[f32]) -> Handle {
        let b: Vec<u8> = v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect();
        client.create_from_slice(&b)
    }

    /// Known answers of the shared Four Over Six quantizer, computed by hand
    /// from its rule and from nothing else here (no host twin): outer scale
    /// `amax / 1536` per row, block scale E4M3, E2M1 magnitudes
    /// 0 .5 1 1.5 2 3 4 6 as codes 0..7 with the sign in bit 3, the low nibble
    /// first, the target (block max onto 6 or onto 4) with the lower summed
    /// error, 6 on a tie.
    #[test]
    fn four_over_six_quantizer_known_answers() {
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev()));
        let mut v = vec![0f32; 3 * 64];
        // row 0: its largest magnitude is 1536, so alpha = 1.
        // Block 0: every magnitude times 256. Onto 6: scale 256 (E4M3 0x78), no error.
        v[..16].copy_from_slice(&[
            0., 128., 256., 384., 512., 768., 1024., 1536., 0., -128., -256., -384., -512., -768.,
            -1024., -1536.,
        ]);
        // Block 1: magnitudes up to 4, times 64. Onto 4: scale 64 (0x68), no error.
        // Onto 6: 256 / 6 rounds to 44, so 64 reads 66: 4 wins.
        v[16..32].copy_from_slice(&[
            0., 32., 64., 96., 128., 192., 256., 256., 0., -32., -64., -96., -128., -192., -256.,
            -256.,
        ]);
        // Block 2: onto 6 the scale is 1 (0x38) and the first seven values are
        // midpoints, which go to the even code: 0, 2, 2, 4, 4, 6, 6. Its error is
        // .25 * 4 + .5 * 2 + 1 = 3. Onto 4 (scale 1.5) it is 5: 6 wins.
        v[32..48].copy_from_slice(&[
            0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., 6., 4., 4., 4., 4., 2., 2., 1., 1.,
        ]);
        // Block 3: one value, 96: exact onto 6 (scale 16, 0x58, code 7) and onto
        // 4 (scale 24, code 6). A tie keeps 6.
        v[48 + 5] = 96.;
        // row 1: its largest magnitude is 3 (a negative value), alpha = 3 / 1536 = 2^-9.
        // Block 0: onto 6, scale 256. Block 1: 6 * 2^-9, scale 1. A tie each: 6.
        v[64] = -3.;
        v[64 + 16] = 6. / 512.;
        // row 2 is zero: alpha, scales and codes are zero.
        let (c, s, a) = quantize_nvfp4_46_bf16(&client, &bf16_handle(&client, &v), 3, 64);
        let mut codes = vec![0u8; 3 * 32];
        codes[..8].copy_from_slice(&[0x10, 0x32, 0x54, 0x76, 0x90, 0xBA, 0xDC, 0xFE]);
        codes[8..16].copy_from_slice(&[0x10, 0x32, 0x54, 0x66, 0x90, 0xBA, 0xDC, 0xEE]);
        codes[16..24].copy_from_slice(&[0x20, 0x42, 0x64, 0x76, 0x66, 0x66, 0x44, 0x22]);
        codes[24 + 2] = 0x70;
        codes[32] = 0x0F;
        codes[40] = 0x07;
        let mut scales = vec![0u8; 3 * 4];
        scales[..4].copy_from_slice(&[0x78, 0x68, 0x38, 0x58]);
        scales[4..6].copy_from_slice(&[0x78, 0x38]);
        assert_eq!(
            f32s_of(&client, &a)[..3],
            [1.0, 1.0 / 512.0, 0.0],
            "outer scales"
        );
        let got = client.read_one(s).unwrap()[..12].to_vec();
        assert_eq!(
            got, scales,
            "block scales {got:02x?}, by hand {scales:02x?}"
        );
        let got = client.read_one(c).unwrap()[..96].to_vec();
        for b in 0..12 {
            assert_eq!(
                got[b * 8..b * 8 + 8],
                codes[b * 8..b * 8 + 8],
                "row {} block {}: codes {:02x?}",
                b / 4,
                b % 4,
                &got[b * 8..b * 8 + 8]
            );
        }
        eprintln!(
            "QUANT46 known answers: 3 outer scales, 12 block scales, 192 codes as computed by hand"
        );
    }

    #[test]
    fn four_over_six_quantizer_matches_its_host_twin() {
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev()));
        for (rows, k) in [(37, 2304), (5, 1152)] {
            let x = spread_rows(rows, k, 0x46 + k as u64);
            let (c, s, a) = quantize_nvfp4_46_bf16(&client, &bf16_handle(&client, &x), rows, k);
            let (hc, hs, ha) = quant46_host(&x, rows, k, false);
            let (fc, fs, _) = quant46_host(&x, rows, k, true);
            let dc = client.read_one(c).unwrap();
            let ds = client.read_one(s).unwrap();
            let da = f32s_of(&client, &a);
            // a block agrees if it is either twin's block, codes and scale
            let blocks = rows * k / 16;
            let same = |cs: &[u8], ss: &[u8], b: usize| {
                ds[b] == ss[b] && dc[b * 8..b * 8 + 8] == cs[b * 8..b * 8 + 8]
            };
            let bad_b = (0..blocks)
                .filter(|&b| !same(&hc, &hs, b) && !same(&fc, &fs, b))
                .count();
            let fused = (0..blocks)
                .filter(|&b| !same(&hc, &hs, b) && same(&fc, &fs, b))
                .count();
            let bad_a = da
                .iter()
                .zip(&ha)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            let fours = (0..rows * k / 16)
                .filter(|&b| {
                    hs[b] != 0 && {
                        let amax = x[b * 16..b * 16 + 16]
                            .iter()
                            .fold(0f32, |m, v| m.max(v.abs()));
                        let alpha = ha[b / (k / 16)];
                        hs[b] == e4m3_rne(amax / (alpha * 4.0))
                            && hs[b] != e4m3_rne(amax / (alpha * 6.0))
                    }
                })
                .count();
            eprintln!(
                "QUANT46 {rows}x{k}: {bad_b} of {blocks} blocks match neither twin ({fused} match only the fused-error twin), {bad_a} of {rows} alphas differ; {fours} blocks took the 4 candidate"
            );
            assert!(
                fours > 0 && fours < blocks,
                "both candidates should win somewhere"
            );
            assert_eq!((bad_b, bad_a), (0, 0));
            assert!(
                ds[3 * k / 16..4 * k / 16].iter().all(|b| *b == 0) && da[3] == 0.0,
                "the zero row"
            );
        }
    }

    #[test]
    fn mxfp8_qdq_matches_its_host_twin() {
        use crate::models::inkling::nvfp4::e4m3_to_f32;
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev()));
        let x = spread_rows(9, 1152, 0x88);
        let got = client
            .read_one(qdq_mxfp8_bf16(&client, &bf16_handle(&client, &x), 9, 1152))
            .unwrap();
        let got: Vec<f32> = got
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        let mut bad = 0;
        for (bi, blk) in x.chunks_exact(32).enumerate() {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let ex = ((amax.to_bits() >> 23) & 255) as i32;
            let scale = f32::from_bits(((ex - 8).clamp(1, 254) as u32) << 23);
            for (i, v) in blk.iter().enumerate() {
                let want = e4m3_to_f32(e4m3_rne((v * (1.0 / scale)).clamp(-448.0, 448.0))) * scale;
                let g = got[bi * 32 + i];
                if g.to_bits() != want.to_bits() && !(g == 0.0 && want == 0.0) {
                    bad += 1;
                }
            }
        }
        eprintln!(
            "MXFP8 qdq: {bad} of {} values differ from the host twin",
            x.len()
        );
        assert_eq!(bad, 0);
    }

    /// The device permutation against the host one, per plane, byte for byte.
    #[test]
    fn the_stack_is_in_fragment_order() {
        use crate::models::inkling::fp4gemm::{swizzle_b_codes, swizzle_b_scales};
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev()));
        let mut r = Rng(0x5172);
        for (e, n, k) in [(1, 8, 64), (3, 24, 128), (5, 1152, 256), (2, 256, 1152)] {
            let codes: Vec<u8> = (0..e * n * k / 2).map(|_| r.byte()).collect();
            let scales: Vec<u8> = (0..e * n * k / GROUP).map(|_| r.byte()).collect();
            let p = nvfp4_proj(&client, &codes, &scales, vec![1.0; e], n, k);
            let Stack::Nvfp4 {
                codes: c,
                scales: s,
                ..
            } = &p.stack
            else {
                unreachable!()
            };
            let read = |h: &Handle| client.read_one(h.clone()).expect("read").to_vec();
            let want_c: Vec<u8> = codes
                .chunks(n * k / 2)
                .flat_map(|x| swizzle_b_codes(x, n, k))
                .collect();
            let want_s: Vec<u8> = scales
                .chunks(n * k / GROUP)
                .flat_map(|x| swizzle_b_scales(x, n, k))
                .collect();
            assert!(read(c) == want_c, "codes of {e} planes of [{n}, {k}]");
            assert!(read(s) == want_s, "scales of {e} planes of [{n}, {k}]");
            assert!(
                want_c != codes && (e * n * k == 512 || want_s != scales),
                "the order is the row order: the check sees nothing"
            );
        }
    }

    /// Expert `e` of `p` against `x`, alone: the dense GEMM on the expert's
    /// slice of the stacked weights.
    fn linear(b: &Bank, p: &Proj, e: usize, x: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        use crate::models::inkling::burn::{PackedW, linear_bf16, linear_w4a16};
        let slice = |h: &Handle, per: usize| {
            h.clone()
                .offset_start((e * per) as u64)
                .offset_end(((b.experts - 1 - e) * per) as u64)
        };
        match &p.stack {
            Stack::Nvfp4 {
                codes,
                scales,
                scale2,
                ..
            } => {
                // back to row order, which the one-expert GEMM reads
                use crate::models::inkling::fp4gemm::{
                    unswizzle_b_codes_into, unswizzle_b_scales_into,
                };
                let client = b.client();
                let rows = |h: Handle, per: usize, undo: fn(&[u8], &mut [u8], usize, usize)| {
                    let mut out = vec![0u8; per];
                    undo(
                        &client.read_one(slice(&h, per)).expect("read"),
                        &mut out,
                        p.n,
                        p.k,
                    );
                    client.create_from_slice(&out)
                };
                let w = PackedW {
                    codes: rows(codes.clone(), p.n * p.k / 2, unswizzle_b_codes_into),
                    scales: rows(scales.clone(), p.n * p.k / GROUP, unswizzle_b_scales_into),
                    n: p.n,
                    k: p.k,
                    scale2: f32s_of(&b.client(), scale2)[e],
                    swizzled: false,
                };
                linear_w4a16(x, &w)
            }
            Stack::Mxfp8 { .. } => unreachable!("the synthetic dense oracle uses BF16 weights"),
            Stack::Bf16 { w, .. } => linear_bf16(
                x,
                &Bf16W {
                    h: slice(w, p.n * p.k * 2),
                    n: p.n,
                    k: p.k,
                    align: 16,
                },
            ),
        }
    }

    /// The grouped experts against one expert at a time, each fed the same
    /// quantized activations (dequantized), in another GEMM. Synthetic weights. The
    /// picks are the grouped path's own and so are the quantizers, so this
    /// proves dispatch and combine under a supplied route (offset, outer
    /// scale, tile, row), not the router or the quantizers. Returns the worst
    /// row error.
    fn compare(d: &Dims, nvfp4: bool, rows: usize, seed: u64, bound: f32) -> f32 {
        let b = bank(d, nvfp4, seed);
        let xs = x(rows, d.hidden, seed ^ 0x2222);
        let route = b.route(&xs);
        let cell = fault_cell(&dev());
        let grouped = host(b.experts_grouped(&xs, &route, &cell));
        let qdq = |t: Tensor<Bk, 2>| if nvfp4 { qdq46(t) } else { qdq_mx(t) };
        let looped = combine(&xs, &route.picks(), |ex, sel| {
            let [n, _] = sel.dims();
            let (a, alpha) = qdq(sel);
            let lin = |p: &Proj, x: Tensor<Bk, 2>, alpha: Tensor<Bk, 2>| {
                linear(&b, p, ex, x).slice([0..n, 0..p.n]) * alpha
            };
            let (g, u) = (lin(&b.gate, a.clone(), alpha.clone()), lin(&b.up, a, alpha));
            let s_raw = swiglu(g, u, d.gate_softcap, d.up_softcap);
            let (s, alpha) = if nvfp4
                && d.gate_softcap > 0.0
                && d.up_softcap > 0.0
                && d.inter.is_multiple_of(GROUP)
            {
                let out_alpha = (d.gate_softcap * d.up_softcap)
                    / (6.0 * crate::models::inkling::fp4quant::FOUR_OVER_SIX_E4M3_MAX);
                qdq46_fixed(s_raw, out_alpha)
            } else {
                qdq(s_raw)
            };
            lin(&b.down, s, alpha)
        });
        assert_eq!(read_fault(&cell), None);
        let worst = worst_row(&grouped, &looped, d.hidden);
        assert!(
            worst < bound,
            "{rows} rows: grouped vs one expert at a time, worst row rel err {worst}"
        );
        worst
    }

    #[test]
    fn grouped_nvfp4_experts_match_one_at_a_time() {
        // 128 experts at 37 rows: mostly one- or two-row experts, a tile each;
        // 16 experts: about 18 rows each, two tiles; one row: a decode step
        for (e, rows) in [(128, 37), (16, 37), (128, 1)] {
            let worst = compare(
                &dims(2304, 1152, e, 8),
                true,
                rows,
                0x4646 + e as u64,
                NVFP4_BOUND,
            );
            eprintln!(
                "MOE trained nvfp4 E {e} rows {rows}: grouped vs one at a time worst row rel err {worst:.3e}"
            );
        }
    }

    #[test]
    fn grouped_mxfp8_experts_match_one_at_a_time() {
        for (e, rows) in [(128, 37), (16, 37), (128, 1)] {
            let worst = compare(
                &dims(2304, 1152, e, 8),
                false,
                rows,
                0x7f4a + e as u64,
                MXFP8_BOUND,
            );
            eprintln!(
                "MOE trained mxfp8 E {e} rows {rows}: grouped vs one at a time worst row rel err {worst:.3e}"
            );
        }
    }

    /// A row's quantizer codes and output do not depend on the rows beside it
    /// ([`Bank::row_is_its_own`]): one row alone (a decode step) against the
    /// same row inside a 37-row call (a replay), the same input and the same
    /// routing, on both formats. Also printed, not
    /// bounded: how far the output moves when the input moves by a relative
    /// 4e-4, which is what a cached step and a replay differ by at a layer's
    /// expert input. Quantised activations are discontinuous there, so this is
    /// the part of a cached-against-replay distance the experts add.
    #[test]
    fn a_rows_output_is_its_own() {
        let d = dims(2304, 1152, 128, 8);
        let h = d.hidden;
        let rms = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        for nvfp4 in [true, false] {
            let b = bank(&d, nvfp4, 0xa10e);
            let rows = 37;
            let xs = x(rows, h, 0x10e);
            let route = b.route(&xs);
            let whole = host(b.experts_grouped(&xs, &route, &fault_cell(&dev())));
            for r in [0, 5, rows - 1] {
                let line = b
                    .row_is_its_own(&xs, &route, r)
                    .unwrap_or_else(|e| panic!("nvfp4 {nvfp4}: {e}"));
                eprintln!("MOE nvfp4 {nvfp4}: {line}");
            }
            let mut g = Rng(0x7e57);
            let noise: Vec<f32> = (0..rows * h)
                .map(|_| 1.0 + g.f(4e-4 * 3f32.sqrt()))
                .collect();
            let moved = xs.clone() * Tensor::from_data(TensorData::new(noise, [rows, h]), &dev());
            let out = host(b.experts_grouped(&moved, &route, &fault_cell(&dev())));
            let diff: Vec<f32> = out.iter().zip(&whole).map(|(p, q)| p - q).collect();
            eprintln!(
                "MOE nvfp4 {nvfp4}: input moved by rel-L2 4e-4 moves the output by {:.3e}",
                rms(&diff) / rms(&whole)
            );
        }
    }

    /// Tiles no expert owns: two equal rows share their eight experts, so
    /// eight of the sixteen planned tiles are owned and eight are not. The
    /// down projection's input is poisoned before the SwiGLU writes it, and
    /// `g` and `u` are poisoned on the unowned rows, which no GEMM writes.
    /// Both down quantizers read every row, so every row must be defined: zero
    /// on the unowned tiles, hence a zero outer scale, zero codes and scales
    /// and zero MXFP8 values. The owned tiles must not be.
    #[test]
    fn tiles_no_expert_owns_reach_the_down_quantizers_as_zeros() {
        let d = dims(2304, 1152, 128, 8);
        let (i, rows) = (d.inter, 2);
        let b = bank(&d, true, 0x0f0f);
        let client = b.client();
        let one = x(1, d.hidden, 0x77);
        let xs = Tensor::cat(vec![one.clone(), one], 0);
        let route = b.route(&xs);
        let plan = b.plan(&client, &route, &fault_cell(&dev()));
        let m = plan.max_tiles * MTILE;
        let slots = u32s_of(&client, &plan.tile_slot);
        let unowned = |row: usize| slots[row / MTILE] == NO_EXPERT;
        let owned_tiles = slots.iter().filter(|s| **s != NO_EXPERT).count();
        assert_eq!(
            (plan.max_tiles, owned_tiles),
            (16, 8),
            "the plan this test is about"
        );

        let mut r = Rng(0x5a5a);
        let poison = |row: usize, v: f32| if unowned(row) { 1e30 } else { v };
        let gu: Vec<f32> = (0..m * i).map(|p| poison(p / i, r.f(2.0))).collect();
        let ones = client.create_from_slice(f32::as_bytes(&vec![1f32; m]));
        for scaled in [true, false] {
            let g = client.create_from_slice(f32::as_bytes(&gu));
            let s = bf16_handle(&client, &vec![3.0e5f32; m * i]);
            b.swiglu::<f32>(&client, g.clone(), g, scaled.then_some(&ones), &plan, &s);
            let bytes = client.read_one(s.clone()).unwrap();
            let sv: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let (codes, scales, alpha) = quantize_nvfp4_46_bf16(&client, &s, m, i);
            let (codes, scales, alpha) = (
                client.read_one(codes).unwrap(),
                client.read_one(scales).unwrap(),
                f32s_of(&client, &alpha),
            );
            let mx = client.read_one(qdq_mxfp8_bf16(&client, &s, m, i)).unwrap();
            let row = |v: &[u8], at: usize, per: usize| {
                v[at * per..(at + 1) * per].iter().any(|b| *b != 0)
            };
            let mut undefined = 0;
            for at in 0..m {
                let live = sv[at * i..(at + 1) * i].iter().any(|v| *v != 0.0);
                let quantized = alpha[at] != 0.0
                    || row(&codes, at, i / 2)
                    || row(&scales, at, i / GROUP)
                    || row(&mx, at, i * 2);
                if unowned(at) {
                    undefined += (live || quantized) as usize;
                } else {
                    assert!(
                        live && quantized && alpha[at] > 0.0,
                        "owned row {at} is zero"
                    );
                }
            }
            eprintln!(
                "MOE unowned tiles, scaled {scaled}: {undefined} of {} unowned rows undefined",
                m - owned_tiles * MTILE
            );
            assert_eq!(
                undefined, 0,
                "unowned rows reached the down quantizers undefined"
            );
        }
    }

    #[test]
    fn the_tile_bound_holds() {
        assert_eq!(max_tiles(1, 8, 128), 8);
        assert_eq!(max_tiles(4096, 8, 128), (32768 + 15 * 128) / 16);
        assert_eq!(max_tiles(2, 8, 128), 16);
        assert_eq!(max_blocks(1, 8, 128, 1), 8);
        assert_eq!(max_blocks(40, 8, 128, 4), 131);
        assert_eq!(max_blocks(4096, 8, 128, 4), 638);
    }

    fn unfused_nvfp4(b: &Bank, x: &Tensor<Bk, 2>, route: &Route) -> Vec<f32> {
        use crate::models::inkling::moegroup::fp4_linear_grouped_planes_launch_as;
        let [rows, h] = x.dims();
        let client = client_of(x);
        let plan = b.plan_with_m_run(&client, route, &fault_cell(&dev()), None, 1);
        let m = plan.max_tiles * MTILE;
        let (xh, dt) = handle_of_any(x.clone());
        let (ac, asc, alpha) = match dt {
            burn::tensor::DType::F32 => gather_quantize_nvfp4_46_f32(
                &client,
                &xh,
                &plan.tile_slot,
                &plan.row_src,
                rows,
                m,
                h,
            ),
            burn::tensor::DType::BF16 => gather_quantize_nvfp4_46_bf16(
                &client,
                &xh,
                &plan.tile_slot,
                &plan.row_src,
                rows,
                m,
                h,
            ),
            _ => unreachable!(),
        };
        let proj = |p: &Proj, codes: &Handle, scales: &Handle| {
            let Stack::Nvfp4 {
                codes: wc,
                scales: ws,
                scale2,
            } = &p.stack
            else {
                unreachable!()
            };
            let off: Vec<u64> = (0..b.experts)
                .flat_map(|e| [(e * p.n * p.k / 2) as u64, (e * p.n * p.k / GROUP) as u64])
                .collect();
            let off_h = client.create_from_slice(u64::as_bytes(&off));
            fp4_linear_grouped_planes_launch_as::<f32, cubecl::cuda::CudaRuntime>(
                &client,
                true,
                codes,
                scales,
                (wc, b.experts * p.n * p.k / 2),
                (ws, b.experts * p.n * p.k / GROUP),
                &plan.blk,
                &off_h,
                scale2,
                b.experts,
                m,
                p.k,
                p.n,
            )
        };
        let g = proj(&b.gate, &ac, &asc);
        let u = proj(&b.up, &ac, &asc);
        let (sc, ssc, alpha2) =
            if b.gate_softcap > 0.0 && b.up_softcap > 0.0 && b.inter.is_multiple_of(GROUP) {
                let g_host = f32s_of(&client, &g);
                let u_host = f32s_of(&client, &u);
                let a_host = f32s_of(&client, &alpha);
                let mut s_f32 = vec![0.0f32; m * b.inter];
                for r in 0..m {
                    let ar = a_host[r];
                    let off = r * b.inter;
                    for c in 0..b.inter {
                        let gv = g_host[off + c] * ar;
                        let uv = u_host[off + c] * ar;
                        let cg = (gv / b.gate_softcap).tanh() * b.gate_softcap;
                        let cu = (uv / b.up_softcap).tanh() * b.up_softcap;
                        let e = (-gv.abs()).exp();
                        let sig = if gv >= 0.0 {
                            1.0 / (1.0 + e)
                        } else {
                            e / (1.0 + e)
                        };
                        s_f32[off + c] = cg * sig * cu;
                    }
                }
                let out_alpha = (b.gate_softcap * b.up_softcap)
                    / (6.0 * crate::models::inkling::fp4quant::FOUR_OVER_SIX_E4M3_MAX);
                let (codes, scales, _) = host_quant_46_fixed(&s_f32, out_alpha);
                let alpha_vec = vec![out_alpha; m];
                (
                    client.create_from_slice(u32::as_bytes(&codes)),
                    client.create_from_slice(cubecl::e4m3::as_bytes(&scales)),
                    client.create_from_slice(f32::as_bytes(&alpha_vec)),
                )
            } else {
                let s = client.empty(m * b.inter * 2);
                b.swiglu::<f32>(&client, g, u, Some(&alpha), &plan, &s);
                quantize_nvfp4_46_bf16(&client, &s, m, b.inter)
            };
        let y = proj(&b.down, &sc, &ssc);
        let out = scatter_weighted_scaled(
            &client,
            &y,
            &plan.row_w,
            &alpha2,
            &plan.tok_rows,
            &plan.tok_cnt,
            m,
            rows,
            h,
            b.top_k,
        );
        f32s_of(&client, &out)
    }

    fn mxfp8_native_bank(d: &Dims, seed: u64) -> Option<Bank> {
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev()));
        if !super::super::mxfp8::native_supported(&client) {
            return None;
        }
        let mut r = Rng(seed);
        let (e, h, i) = (d.experts, d.hidden, d.inter);
        let mut proj = |n: usize, k: usize| -> Proj {
            let codes: Vec<u8> = (0..e * n * k)
                .map(|_| {
                    let sign = (r.byte() & 1) << 7;
                    let mag = 0x20 + (r.byte() % 0x38);
                    sign | mag
                })
                .collect();
            let scales: Vec<u8> = (0..e * n * k / 32).map(|_| 122 + (r.byte() % 7)).collect();
            super::super::mxfp8::bind(&client, &codes, &scales, e, n, k, 0, 1, true).unwrap()
        };
        let projs = [proj(i, h), proj(i, h), proj(h, i)];
        let router = Bf16W {
            h: client.create_from_slice(&bf16_bytes(&mut r, e * h, 0.05)),
            n: e,
            k: h,
            align: 16,
        };
        let bias: Vec<f32> = (0..e).map(|_| r.f(0.02)).collect();
        Some(Bank::new(
            &client,
            router,
            bias,
            projs,
            d.top_k,
            d.route_scale,
            d.gate_softcap,
            d.up_softcap,
        ))
    }

    #[test]
    fn fused_multitile_nvfp4_and_mxfp8_match_unfused() {
        for (e, rows) in [(16, 256), (128, 40), (128, 1)] {
            let d = dims(2304, 1152, e, 8);
            let b = bank(&d, true, 0x9001 + e as u64 + rows as u64);
            let xs = x(rows, d.hidden, 0x9100 + rows as u64);
            let route = b.route(&xs);
            let ref_out = unfused_nvfp4(&b, &xs, &route);
            let client = b.client();
            let mut out1: Option<Vec<f32>> = None;
            for m_run in [1usize, 2, 4, 8] {
                let cell = fault_cell(&dev());
                let plan = b.plan_with_m_run(&client, &route, &cell, None, m_run);
                let got = host(b.execute_plan(&xs, client.clone(), plan));
                assert_eq!(read_fault(&cell), None);
                let worst = worst_row(&got, &ref_out, d.hidden);
                // `unfused_nvfp4` computes SwiGLU + 4/6 quantisation on host f32
                // and `down` in f32 while `execute_plan` fuses SwiGLU + 4/6 on
                // device and emits bf16 `down`, so a boundary E2M1 code can move
                // across 147k blocks (same mechanism as `NVFP4_BOUND` in
                // `one_expert.rs`; a real bug is order one, and `m_run`
                // invariance below stays bit-exact).
                assert!(
                    worst <= NVFP4_BOUND,
                    "NVFP4 fused E={e} rows={rows} m_run={m_run}: worst_rel={worst:.3e} vs F32 unfused"
                );
                if let Some(base) = &out1 {
                    let diff_bits = base
                        .iter()
                        .zip(&got)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count();
                    eprintln!(
                        "NVFP4 fused E={e} rows={rows} m_run={m_run}: diff_bits_vs_m1={diff_bits}/{}, worst_rel_vs_f32={worst:.3e}",
                        base.len()
                    );
                    assert_eq!(
                        diff_bits, 0,
                        "NVFP4 fused E={e} rows={rows} m_run={m_run}: {diff_bits} elements differ from m_run=1"
                    );
                } else {
                    eprintln!(
                        "NVFP4 fused E={e} rows={rows} m_run=1: worst_rel_vs_f32={worst:.3e}"
                    );
                    out1 = Some(got);
                }
            }
        }

        // Native MXFP8: multi-tile invariance (m_run=1 vs m_run=2 vs m_run=4 bit-exact)
        // and tight agreement with unfused scaled_project + swiglu::<bf16>.
        let d = dims(2304, 1152, 16, 8);
        if let Some(b) = mxfp8_native_bank(&d, 0x8855) {
            use crate::models::inkling::fp4quant::pack_mxfp8;
            let rows = 256;
            let xs = x(rows, d.hidden, 0x8866);
            let route = b.route(&xs);
            let client = b.client();
            let p1 = b.plan_with_m_run(&client, &route, &fault_cell(&dev()), None, 1);
            let m = p1.max_tiles * MTILE;
            let (xh, _) = handle_of_any(xs.clone());
            let a = gather_grouped_bf16(&client, &xh, &p1.row_src, rows, m, d.hidden);
            let aq = pack_mxfp8(&client, &a, m, d.hidden);
            let (
                Stack::Mxfp8 {
                    codes: gc,
                    scales: gs,
                    ..
                },
                Stack::Mxfp8 {
                    codes: uc,
                    scales: us,
                    ..
                },
                Stack::Mxfp8 {
                    codes: dc,
                    scales: ds,
                    ..
                },
            ) = (&b.gate.stack, &b.up.stack, &b.down.stack)
            else {
                unreachable!()
            };
            let g = super::super::mxfp8::scaled_project(
                &client, &aq, gc, gs, &p1.blk, m, d.inter, d.hidden,
            );
            let u = super::super::mxfp8::scaled_project(
                &client, &aq, uc, us, &p1.blk, m, d.inter, d.hidden,
            );
            let s = client.empty(m * d.inter * 2);
            b.swiglu::<bf16>(&client, g, u, None, &p1, &s);
            let sq = pack_mxfp8(&client, &s, m, d.inter);
            let y = super::super::mxfp8::scaled_project(
                &client, &sq, dc, ds, &p1.blk, m, d.hidden, d.inter,
            );
            let unfused = f32s_of(
                &client,
                &scatter_weighted_bf16(
                    &client,
                    &y,
                    &p1.row_w,
                    &p1.tok_rows,
                    &p1.tok_cnt,
                    m,
                    rows,
                    d.hidden,
                    d.top_k,
                ),
            );
            let out1 = host(b.execute_plan(&xs, client.clone(), p1));
            let worst_vs_unfused = worst_row(&out1, &unfused, d.hidden);
            eprintln!(
                "MXFP8 native fused vs unfused (f32 vs bf16 pre-SwiGLU): worst_rel={worst_vs_unfused:.3e}"
            );
            assert!(
                worst_vs_unfused < 1e-2,
                "MXFP8 fused vs unfused diverged: {worst_vs_unfused}"
            );
            for m_run in [2usize, 4, 8] {
                let pm = b.plan_with_m_run(&client, &route, &fault_cell(&dev()), None, m_run);
                let outm = host(b.execute_plan(&xs, client.clone(), pm));
                let diff_bits = out1
                    .iter()
                    .zip(&outm)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                eprintln!(
                    "MXFP8 native m_run={m_run} vs m_run=1: diff_bits={diff_bits}/{}",
                    out1.len()
                );
                assert_eq!(diff_bits, 0, "MXFP8 m_run={m_run} differs from m_run=1");
            }
        }
    }

    #[test]
    #[ignore]
    fn cold_dram_moe_sweep() {
        use std::time::Instant;
        let d = dims(2304, 1152, 128, 8);
        // Two independent 128-expert NVFP4 banks (~1.15 GB total >> 24 MB L2)
        // alternated across timed iterations for true cold-DRAM measurements.
        let banks = [bank(&d, true, 0x1001), bank(&d, true, 0x1002)];
        let client = banks[0].client();
        let sync = || {
            let _ = client.read_one(u32s(&client, &[0]));
        };

        let make_skewed_route = |b: &Bank, xs: &Tensor<Bk, 2>, skewed: bool| -> Route {
            let r = b.route(xs);
            if !skewed {
                return r;
            }
            let [rows, _] = xs.dims();
            let mut logits = r.logits();
            for row in 0..rows {
                // Bias 16 hot experts strongly so image40 gets realistic 2-3 tile experts.
                for e in 0..16 {
                    logits[row * d.experts + e] += 6.0;
                }
            }
            let lh = client.create_from_slice(f32::as_bytes(&logits));
            let topk = router_topk_launch(
                &client,
                &lh,
                &b.bias,
                rows,
                d.experts,
                d.experts,
                0,
                d.top_k,
                b.route_scale,
            );
            Route {
                logits: r.logits,
                topk,
                rows,
                top_k: d.top_k,
            }
        };

        eprintln!("=== NVFP4 Cold-DRAM MoE Sweep (H=2304, I=1152, E=128, K=8) ===");
        for (label, rows, skewed, reps) in [
            ("decode_r1", 1usize, false, 16usize),
            ("image40_unif", 40, false, 12),
            ("image40_skew", 40, true, 12),
            ("prefill_r256", 256, false, 8),
            ("prefill_r1024", 1024, false, 4),
        ] {
            let xs = x(rows, d.hidden, 0x2000 + rows as u64);
            let routes = [
                make_skewed_route(&banks[0], &xs, skewed),
                make_skewed_route(&banks[1], &xs, skewed),
            ];
            let cell = fault_cell(&dev());

            // Warmup & time unfused baseline
            let _ = unfused_nvfp4(&banks[0], &xs, &routes[0]);
            sync();
            let mut times_unfused = Vec::with_capacity(reps);
            for rep in 0..reps {
                let bi = rep & 1;
                sync();
                let t0 = Instant::now();
                let _ = unfused_nvfp4(&banks[bi], &xs, &routes[bi]);
                sync();
                times_unfused.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times_unfused.sort_by(f64::total_cmp);
            let med_unfused = times_unfused[reps / 2];

            let mut row_line = format!("{label:14}: unfused={med_unfused:7.3} ms");
            for m_run in [1usize, 2, 4] {
                let p0 = banks[0].plan_with_m_run(&client, &routes[0], &cell, None, m_run);
                let _ = banks[0].execute_plan(&xs, client.clone(), p0);
                sync();
                let mut times = Vec::with_capacity(reps);
                for rep in 0..reps {
                    let bi = rep & 1;
                    let p = banks[bi].plan_with_m_run(&client, &routes[bi], &cell, None, m_run);
                    sync();
                    let t0 = Instant::now();
                    let _ = banks[bi].execute_plan(&xs, client.clone(), p);
                    sync();
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(f64::total_cmp);
                let med = times[reps / 2];
                row_line.push_str(&format!(
                    " | m{m_run}={med:7.3} ms ({:+.1}%)",
                    (med - med_unfused) / med_unfused * 100.0
                ));
            }
            eprintln!("{row_line}");
        }

        // Kernel config sweep on image40_skew + decode_r1
        for (label, rows, skewed, m_run) in [
            ("decode_r1", 1usize, false, 1usize),
            ("image40_skew", 40, true, 4),
            ("image40_unif", 40, false, 4),
            ("prefill_r256", 256, false, 4),
        ] {
            let xs = x(rows, d.hidden, 0x3000 + rows as u64);
            let routes = [
                make_skewed_route(&banks[0], &xs, skewed),
                make_skewed_route(&banks[1], &xs, skewed),
            ];
            let cell = fault_cell(&dev());
            let plans = [
                banks[0].plan_with_m_run(&client, &routes[0], &cell, None, m_run),
                banks[1].plan_with_m_run(&client, &routes[1], &cell, None, m_run),
            ];
            let m = plans[0].max_tiles * MTILE;
            let (xh, _) = handle_of_any(xs.clone());
            let a0 = gather_quantize_nvfp4_46_f32(
                &client,
                &xh,
                &plans[0].tile_slot,
                &plans[0].row_src,
                rows,
                m,
                d.hidden,
            );
            let a1 = gather_quantize_nvfp4_46_f32(
                &client,
                &xh,
                &plans[1].tile_slot,
                &plans[1].row_src,
                rows,
                m,
                d.hidden,
            );
            let aq = [&a0, &a1];
            eprintln!(
                "--- {label} (m_run={m_run}, max_blocks={}) gate_up_swiglu planes_n ---",
                plans[0].blk.blocks
            );
            for planes_n in [1usize, 2, 4] {
                let mut ts = Vec::new();
                for rep in 0..10 {
                    let bi = rep & 1;
                    let (
                        Stack::Nvfp4 {
                            codes: gc,
                            scales: gs,
                            scale2: gs2,
                        },
                        Stack::Nvfp4 {
                            codes: uc,
                            scales: us,
                            scale2: us2,
                        },
                    ) = (&banks[bi].gate.stack, &banks[bi].up.stack)
                    else {
                        unreachable!()
                    };
                    sync();
                    let t0 = Instant::now();
                    let _ = super::super::nvfp4::gate_up_swiglu_with_planes(
                        &client,
                        &aq[bi].0,
                        &aq[bi].1,
                        &aq[bi].2,
                        (gc, gs, gs2),
                        (uc, us, us2),
                        &plans[bi].blk,
                        d.experts,
                        m,
                        d.hidden,
                        d.inter,
                        d.gate_softcap,
                        d.up_softcap,
                        planes_n,
                    );
                    sync();
                    ts.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ts.sort_by(f64::total_cmp);
                eprintln!("  gate_up_swiglu planes_n={planes_n}: {:.3} ms", ts[5]);
            }
            let s0 = super::super::nvfp4::gate_up_swiglu(
                &client,
                &a0.0,
                &a0.1,
                &a0.2,
                match &banks[0].gate.stack {
                    Stack::Nvfp4 {
                        codes,
                        scales,
                        scale2,
                    } => (codes, scales, scale2),
                    _ => unreachable!(),
                },
                match &banks[0].up.stack {
                    Stack::Nvfp4 {
                        codes,
                        scales,
                        scale2,
                    } => (codes, scales, scale2),
                    _ => unreachable!(),
                },
                &plans[0].blk,
                d.experts,
                m,
                d.hidden,
                d.inter,
                d.gate_softcap,
                d.up_softcap,
            );
            let sq0 = quantize_nvfp4_46_active_bf16(
                &client,
                &s0,
                &plans[0].tile_slot,
                &plans[0].row_src,
                m,
                d.inter,
            );
            let sq1 = quantize_nvfp4_46_active_bf16(
                &client,
                &s0,
                &plans[1].tile_slot,
                &plans[1].row_src,
                m,
                d.inter,
            );
            let sq = [&sq0, &sq1];
            eprintln!("--- {label} down_project (nrep, planes_n) ---");
            for (nrep, planes_n) in [(1usize, 4usize), (2, 4), (2, 2), (1, 2)] {
                let mut ts = Vec::new();
                for rep in 0..10 {
                    let bi = rep & 1;
                    let Stack::Nvfp4 {
                        codes: dc,
                        scales: ds,
                        scale2: ds2,
                    } = &banks[bi].down.stack
                    else {
                        unreachable!()
                    };
                    sync();
                    let t0 = Instant::now();
                    let _ = super::super::nvfp4::down_project_cfg::<f32>(
                        &client,
                        &sq[bi].0,
                        &sq[bi].1,
                        dc,
                        ds,
                        ds2,
                        &plans[bi].blk,
                        d.experts,
                        m,
                        d.inter,
                        d.hidden,
                        nrep,
                        planes_n,
                    );
                    sync();
                    ts.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ts.sort_by(f64::total_cmp);
                eprintln!("  down nrep={nrep} planes_n={planes_n}: {:.3} ms", ts[5]);
            }
        }

        // Native MXFP8 sweep (single 128-expert bank ~1.02 GB >> 24 MB L2)
        drop(banks);
        if let Some(mb) = mxfp8_native_bank(&d, 0x5555) {
            use crate::models::inkling::fp4quant::pack_mxfp8;
            eprintln!("=== MXFP8 Native Cold-DRAM MoE Sweep (H=2304, I=1152, E=128, K=8) ===");
            let (
                Stack::Mxfp8 {
                    codes: gc,
                    scales: gs,
                    ..
                },
                Stack::Mxfp8 {
                    codes: uc,
                    scales: us,
                    ..
                },
                Stack::Mxfp8 {
                    codes: dc,
                    scales: ds,
                    ..
                },
            ) = (&mb.gate.stack, &mb.up.stack, &mb.down.stack)
            else {
                unreachable!()
            };
            for (label, rows, skewed, reps) in [
                ("decode_r1", 1usize, false, 12usize),
                ("image40_unif", 40, false, 8),
                ("image40_skew", 40, true, 8),
                ("prefill_r256", 256, false, 6),
            ] {
                let xs = x(rows, d.hidden, 0x6000 + rows as u64);
                let route = make_skewed_route(&mb, &xs, skewed);
                let cell = fault_cell(&dev());
                let p1 = mb.plan_with_m_run(&client, &route, &cell, None, 1);
                let m = p1.max_tiles * MTILE;
                let (xh, _) = handle_of_any(xs.clone());
                let mut t_unfused = Vec::new();
                for _ in 0..reps {
                    sync();
                    let t0 = Instant::now();
                    let a = gather_grouped_bf16(&client, &xh, &p1.row_src, rows, m, d.hidden);
                    let aq = pack_mxfp8(&client, &a, m, d.hidden);
                    let g = super::super::mxfp8::scaled_project(
                        &client, &aq, gc, gs, &p1.blk, m, d.inter, d.hidden,
                    );
                    let u = super::super::mxfp8::scaled_project(
                        &client, &aq, uc, us, &p1.blk, m, d.inter, d.hidden,
                    );
                    let s = client.empty(m * d.inter * 2);
                    mb.swiglu::<bf16>(&client, g, u, None, &p1, &s);
                    let sq = pack_mxfp8(&client, &s, m, d.inter);
                    let y = super::super::mxfp8::scaled_project(
                        &client, &sq, dc, ds, &p1.blk, m, d.hidden, d.inter,
                    );
                    let _ = scatter_weighted_bf16(
                        &client,
                        &y,
                        &p1.row_w,
                        &p1.tok_rows,
                        &p1.tok_cnt,
                        m,
                        rows,
                        d.hidden,
                        d.top_k,
                    );
                    sync();
                    t_unfused.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                t_unfused.sort_by(f64::total_cmp);
                let med_u = t_unfused[reps / 2];
                let mut line = format!("{label:14}: unfused={med_u:7.3} ms");
                for m_run in [1usize, 2, 4] {
                    let mut ts = Vec::new();
                    for _ in 0..reps {
                        let p = mb.plan_with_m_run(&client, &route, &cell, None, m_run);
                        sync();
                        let t0 = Instant::now();
                        let _ = mb.execute_plan(&xs, client.clone(), p);
                        sync();
                        ts.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    ts.sort_by(f64::total_cmp);
                    let med = ts[reps / 2];
                    line.push_str(&format!(
                        " | m{m_run}={med:7.3} ms ({:+.1}%)",
                        (med - med_u) / med_u * 100.0
                    ));
                }
                eprintln!("{line}");
            }
        }
    }

    #[test]
    #[ignore = "Mini 4096-token MoE pure-register (m_run, nrep) sweep (NVFP4 + MXFP8)"]
    fn moe_prefill_4096_sweep() {
        use std::time::Instant;
        let d = dims(2304, 1152, 128, 8);
        let rows = 4096usize;
        let b = bank(&d, true, 0x4096_0001);
        let client = b.client();
        let sync = || {
            let _ = client.read_one(u32s(&client, &[0]));
        };
        let xs = x(rows, d.hidden, 0x4096_0002).cast(burn::tensor::FloatDType::BF16);
        let route = b.route(&xs);
        let cell = fault_cell(&dev());
        for m_run in [2usize, 4, 8] {
            let p = b.plan_with_m_run(&client, &route, &cell, None, m_run);
            let _ = b.execute_plan(&xs, client.clone(), p);
            sync();
            let mut ts = Vec::new();
            for _ in 0..7 {
                let p = b.plan_with_m_run(&client, &route, &cell, None, m_run);
                sync();
                let t0 = Instant::now();
                let _ = b.execute_plan(&xs, client.clone(), p);
                sync();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(f64::total_cmp);
            eprintln!(
                "NVFP4_4096 m_run={m_run:2} med={:.3} ms min={:.3} ms est44={:.1} ms",
                ts[3],
                ts[0],
                ts[3] * 44.0
            );
        }
        let (
            Stack::Nvfp4 {
                codes: gc,
                scales: gs,
                scale2: gs2,
            },
            Stack::Nvfp4 {
                codes: uc,
                scales: us,
                scale2: us2,
            },
            Stack::Nvfp4 {
                codes: dc,
                scales: ds,
                scale2: ds2,
            },
        ) = (&b.gate.stack, &b.up.stack, &b.down.stack)
        else {
            unreachable!()
        };
        let (xh, _) = handle_of_any(xs.clone());
        for (m_run, nrep, planes_n) in [(2usize, 1usize, 4usize), (2, 2, 4), (2, 3, 4), (4, 2, 4)] {
            let p = b.plan_with_m_run(&client, &route, &cell, None, m_run);
            let m = p.max_tiles * MTILE;
            let (ac, asc, alpha1) = gather_quantize_nvfp4_46_bf16(
                &client,
                &xh,
                &p.tile_slot,
                &p.row_src,
                rows,
                m,
                d.hidden,
            );
            let _ = super::super::nvfp4::gate_up_swiglu_cfg(
                &client,
                &ac,
                &asc,
                &alpha1,
                (gc, gs, gs2),
                (uc, us, us2),
                &p.blk,
                d.experts,
                m,
                d.hidden,
                d.inter,
                b.gate_softcap,
                b.up_softcap,
                nrep,
                planes_n,
            );
            sync();
            let mut ts = Vec::new();
            for _ in 0..7 {
                sync();
                let t0 = Instant::now();
                let _ = super::super::nvfp4::gate_up_swiglu_cfg(
                    &client,
                    &ac,
                    &asc,
                    &alpha1,
                    (gc, gs, gs2),
                    (uc, us, us2),
                    &p.blk,
                    d.experts,
                    m,
                    d.hidden,
                    d.inter,
                    b.gate_softcap,
                    b.up_softcap,
                    nrep,
                    planes_n,
                );
                sync();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(f64::total_cmp);
            eprintln!(
                "  GU_4096   m_run={m_run} nrep={nrep} pn={planes_n}: med={:.3} ms min={:.3} ms est44={:.1} ms",
                ts[3],
                ts[0],
                ts[3] * 44.0
            );
        }
        for (m_run, nrep, planes_n) in [(2usize, 2usize, 4usize), (2, 4, 4), (2, 6, 4), (4, 4, 4)] {
            let p = b.plan_with_m_run(&client, &route, &cell, None, m_run);
            let m = p.max_tiles * MTILE;
            let (ac, asc, alpha1) = gather_quantize_nvfp4_46_bf16(
                &client,
                &xh,
                &p.tile_slot,
                &p.row_src,
                rows,
                m,
                d.hidden,
            );
            let s = super::super::nvfp4::gate_up_swiglu(
                &client,
                &ac,
                &asc,
                &alpha1,
                (gc, gs, gs2),
                (uc, us, us2),
                &p.blk,
                d.experts,
                m,
                d.hidden,
                d.inter,
                b.gate_softcap,
                b.up_softcap,
            );
            let (sc, ssc, alpha2) =
                quantize_nvfp4_46_active_bf16(&client, &s, &p.tile_slot, &p.row_src, m, d.inter);
            let _ = super::super::nvfp4::down_project_bf16_scaled_cfg(
                &client, &sc, &ssc, &alpha2, dc, ds, ds2, &p.blk, d.experts, m, d.inter, d.hidden,
                nrep, planes_n,
            );
            sync();
            let mut ts = Vec::new();
            for _ in 0..7 {
                sync();
                let t0 = Instant::now();
                let _ = super::super::nvfp4::down_project_bf16_scaled_cfg(
                    &client, &sc, &ssc, &alpha2, dc, ds, ds2, &p.blk, d.experts, m, d.inter,
                    d.hidden, nrep, planes_n,
                );
                sync();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(f64::total_cmp);
            eprintln!(
                "  DOWN_4096 m_run={m_run} nrep={nrep} pn={planes_n}: med={:.3} ms min={:.3} ms est44={:.1} ms",
                ts[3],
                ts[0],
                ts[3] * 44.0
            );
        }
        if let Some(mb) = mxfp8_native_bank(&d, 0x4096_0003) {
            let route = mb.route(&xs);
            for m_run in [2usize, 4] {
                let p = mb.plan_with_m_run(&client, &route, &cell, None, m_run);
                let _ = mb.execute_plan(&xs, client.clone(), p);
                sync();
                let mut ts = Vec::new();
                for _ in 0..7 {
                    let p = mb.plan_with_m_run(&client, &route, &cell, None, m_run);
                    sync();
                    let t0 = Instant::now();
                    let _ = mb.execute_plan(&xs, client.clone(), p);
                    sync();
                    ts.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ts.sort_by(f64::total_cmp);
                eprintln!(
                    "MXFP8_4096 m_run={m_run:2} med={:.3} ms min={:.3} ms est4={:.1} ms",
                    ts[3],
                    ts[0],
                    ts[3] * 4.0
                );
            }
            if let (
                Stack::Mxfp8 {
                    codes: gc,
                    scales: gs,
                    ..
                },
                Stack::Mxfp8 {
                    codes: uc,
                    scales: us,
                    ..
                },
                Stack::Mxfp8 {
                    codes: dc,
                    scales: ds,
                    ..
                },
            ) = (&mb.gate.stack, &mb.up.stack, &mb.down.stack)
            {
                let p = mb.plan_with_m_run(&client, &route, &cell, None, 2);
                let m = p.max_tiles * MTILE;
                let aq = gather_pack_mxfp8_bf16(
                    &client,
                    &xh,
                    &p.tile_slot,
                    &p.row_src,
                    rows,
                    m,
                    d.hidden,
                );
                for nrep in [1usize, 2, 3, 4, 6] {
                    let _ = super::super::mxfp8::scaled_gate_up_swiglu_cfg(
                        &client,
                        &aq,
                        (gc, gs),
                        (uc, us),
                        &p.blk,
                        m,
                        d.inter,
                        d.hidden,
                        mb.gate_softcap,
                        mb.up_softcap,
                        nrep,
                    );
                    sync();
                    let mut ts = Vec::new();
                    for _ in 0..7 {
                        sync();
                        let t0 = Instant::now();
                        let _ = super::super::mxfp8::scaled_gate_up_swiglu_cfg(
                            &client,
                            &aq,
                            (gc, gs),
                            (uc, us),
                            &p.blk,
                            m,
                            d.inter,
                            d.hidden,
                            mb.gate_softcap,
                            mb.up_softcap,
                            nrep,
                        );
                        sync();
                        ts.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    ts.sort_by(f64::total_cmp);
                    eprintln!(
                        "  MX_GU_4096   m_run=2 nrep={nrep}: med={:.3} ms min={:.3} ms est4={:.1} ms",
                        ts[3],
                        ts[0],
                        ts[3] * 4.0
                    );
                }
                let s = super::super::mxfp8::scaled_gate_up_swiglu(
                    &client,
                    &aq,
                    (gc, gs),
                    (uc, us),
                    &p.blk,
                    m,
                    d.inter,
                    d.hidden,
                    mb.gate_softcap,
                    mb.up_softcap,
                );
                let sq = pack_mxfp8_active(&client, &s, &p.tile_slot, &p.row_src, m, d.inter);
                for nrep in [1usize, 2, 4, 6, 8] {
                    let _ = super::super::mxfp8::scaled_project_cfg(
                        &client, &sq, dc, ds, &p.blk, m, d.hidden, d.inter, nrep,
                    );
                    sync();
                    let mut ts = Vec::new();
                    for _ in 0..7 {
                        sync();
                        let t0 = Instant::now();
                        let _ = super::super::mxfp8::scaled_project_cfg(
                            &client, &sq, dc, ds, &p.blk, m, d.hidden, d.inter, nrep,
                        );
                        sync();
                        ts.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    ts.sort_by(f64::total_cmp);
                    eprintln!(
                        "  MX_DOWN_4096 m_run=2 nrep={nrep}: med={:.3} ms min={:.3} ms est4={:.1} ms",
                        ts[3],
                        ts[0],
                        ts[3] * 4.0
                    );
                }
            }
        }
    }

    fn host_quant_46_fixed(vals: &[f32], alpha: f32) -> (Vec<u32>, Vec<cubecl::e4m3>, Vec<f32>) {
        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let e2m1_host = |v: f32| -> u8 {
            let sign = if v.is_sign_negative() { 8u8 } else { 0u8 };
            let a = v.abs();
            let mag = if a < 0.25 {
                0
            } else if a <= 0.75 {
                if a == 0.25 {
                    0
                } else if a == 0.75 {
                    2
                } else {
                    1
                }
            } else if a < 1.25 {
                2
            } else if a <= 1.75 {
                if a == 1.25 {
                    2
                } else if a == 1.75 {
                    4
                } else {
                    3
                }
            } else if a < 2.5 {
                4
            } else if a <= 3.5 {
                if a == 2.5 {
                    4
                } else if a == 3.5 {
                    6
                } else {
                    5
                }
            } else if a < 5.0 {
                6
            } else {
                7
            };
            sign | mag
        };
        assert_eq!(vals.len() % GROUP, 0);
        let n_blks = vals.len() / GROUP;
        let mut codes = vec![0u32; n_blks * 2];
        let mut scales = vec![cubecl::e4m3::from_f32(0.0); n_blks];
        let mut deq_unscaled = vec![0.0f32; vals.len()];
        for (bi, (blk, dst)) in vals
            .chunks_exact(GROUP)
            .zip(deq_unscaled.chunks_exact_mut(GROUP))
            .enumerate()
        {
            let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if alpha <= 0.0 || amax <= 0.0 {
                continue;
            }
            let eval = |m_target: f32| -> (f32, cubecl::e4m3, u32, u32, [f32; GROUP]) {
                let inv = 1.0f32 / (alpha * m_target);
                let se = cubecl::e4m3::from_f32(amax * inv);
                let sf = se.to_f32();
                let a = sf * alpha;
                let r = if a > 0.0 { 1.0 / a } else { 0.0 };
                let mut err = 0.0f32;
                let mut w0 = 0u32;
                let mut w1 = 0u32;
                let mut dq = [0.0f32; GROUP];
                for (j, &v) in blk.iter().enumerate() {
                    let c = e2m1_host(v * r);
                    if j < 8 {
                        w0 |= (c as u32) << (j * 4);
                    } else {
                        w1 |= (c as u32) << ((j - 8) * 4);
                    }
                    let uq = if (c & 8) != 0 {
                        -E2M1[(c & 7) as usize]
                    } else {
                        E2M1[(c & 7) as usize]
                    } * sf;
                    dq[j] = uq;
                    err += (uq * alpha - v).abs();
                }
                (err, se, w0, w1, dq)
            };
            let (e6, s6, w06, w16, dq6) = eval(6.0);
            let (e4, s4, w04, w14, dq4) = eval(4.0);
            if e4 < e6 {
                scales[bi] = s4;
                codes[bi * 2] = w04;
                codes[bi * 2 + 1] = w14;
                dst.copy_from_slice(&dq4);
            } else {
                scales[bi] = s6;
                codes[bi * 2] = w06;
                codes[bi * 2 + 1] = w16;
                dst.copy_from_slice(&dq6);
            }
        }
        (codes, scales, deq_unscaled)
    }

    fn qdq46_fixed(x: Tensor<Bk, 2>, out_alpha: f32) -> (Tensor<Bk, 2>, Tensor<Bk, 2>) {
        let [n, k] = x.dims();
        let dev = x.device();
        let vals = host(x);
        let (_, _, deq_unscaled) = host_quant_46_fixed(&vals, out_alpha);
        let deq = Tensor::from_data(TensorData::new(deq_unscaled, [n, k]), &dev);
        let alpha = Tensor::full([n, 1], out_alpha, &dev);
        (deq, alpha)
    }

    #[test]
    fn fused_gu_quant_matches_host_same_alpha() {
        use crate::models::inkling::fp4quant::{FOUR_OVER_SIX_E4M3_MAX, dequantize_nvfp4};
        let host_quant_46 = |vals: &[f32], alpha: f32| -> Vec<f32> {
            let (_, _, deq_unscaled) = host_quant_46_fixed(vals, alpha);
            deq_unscaled.into_iter().map(|v| v * alpha).collect()
        };

        let d = dims(2304, 1152, 128, 8);
        let b = bank(&d, true, 0x5150_0001);
        let client = b.client();
        let cell = fault_cell(&dev());
        let (
            Stack::Nvfp4 {
                codes: gc,
                scales: gs,
                scale2: gs2,
            },
            Stack::Nvfp4 {
                codes: uc,
                scales: us,
                scale2: us2,
            },
            _,
        ) = (&b.gate.stack, &b.up.stack, &b.down.stack)
        else {
            unreachable!()
        };
        let out_alpha = (b.gate_softcap * b.up_softcap) / (6.0 * FOUR_OVER_SIX_E4M3_MAX);

        for rows in [1usize, 37usize] {
            let xs =
                x(rows, d.hidden, 0x5150_0002 + rows as u64).cast(burn::tensor::FloatDType::BF16);
            let route = b.route(&xs);
            let p = b.plan_with_m_run(&client, &route, &cell, None, 2);
            let m = p.max_tiles * MTILE;
            let (xh, _) = handle_of_any(xs);
            let (ac, asc, alpha1) = gather_quantize_nvfp4_46_bf16(
                &client,
                &xh,
                &p.tile_slot,
                &p.row_src,
                rows,
                m,
                d.hidden,
            );
            let s_bf16 = super::super::nvfp4::gate_up_swiglu(
                &client,
                &ac,
                &asc,
                &alpha1,
                (gc, gs, gs2),
                (uc, us, us2),
                &p.blk,
                d.experts,
                m,
                d.hidden,
                d.inter,
                b.gate_softcap,
                b.up_softcap,
            );
            let s_bytes = client.read_one(s_bf16.clone()).unwrap();
            let s_f32: Vec<f32> = s_bytes
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let row_src_bytes = client.read_one(p.row_src.clone()).unwrap();
            let row_src: Vec<u32> = row_src_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let active_rows: Vec<usize> = (0..m).filter(|&r| row_src[r] != u32::MAX).collect();
            let mut row_amax_min = f32::INFINITY;
            let mut row_amax_max = 0.0f32;
            let mut host_fixed = vec![0.0f32; m * d.inter];
            let mut host_per_row = vec![0.0f32; m * d.inter];
            for &r in &active_rows {
                let sl = &s_f32[r * d.inter..(r + 1) * d.inter];
                let ramax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                row_amax_min = row_amax_min.min(ramax);
                row_amax_max = row_amax_max.max(ramax);
                let ra = ramax / (6.0 * FOUR_OVER_SIX_E4M3_MAX);
                host_fixed[r * d.inter..(r + 1) * d.inter]
                    .copy_from_slice(&host_quant_46(sl, out_alpha));
                host_per_row[r * d.inter..(r + 1) * d.inter]
                    .copy_from_slice(&host_quant_46(sl, ra));
            }

            let rel_err = |a: &[f32], b: &[f32]| -> (f64, f64, f32) {
                let (mut dot, mut na, mut nb, mut mabs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
                for &r in &active_rows {
                    let off = r * d.inter;
                    for c in 0..d.inter {
                        let va = a[off + c];
                        let vb = b[off + c];
                        dot += va as f64 * vb as f64;
                        na += va as f64 * va as f64;
                        nb += vb as f64 * vb as f64;
                        mabs = mabs.max((va - vb).abs());
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
                let rl2 = ((na + nb - 2.0 * dot).max(0.0) / nb.max(1e-30)).sqrt();
                (cos, rl2, mabs)
            };

            let (c_pr, r_pr, _) = rel_err(&host_per_row, &s_f32);
            let (c_fx, r_fx, _) = rel_err(&host_fixed, &s_f32);
            eprintln!(
                "SAME_ALPHA_SNR rows={rows} active={} row_amax=[{row_amax_min:.4}, {row_amax_max:.4}] out_alpha={out_alpha:.6}: per_row_vs_s=(cos={c_pr:.6} rel={r_pr:.5}) fixed_vs_s=(cos={c_fx:.6} rel={r_fx:.5})",
                active_rows.len()
            );

            let mut baseline_dq: Option<Vec<f32>> = None;
            for (nrep, pn) in [(2usize, 1usize), (2, 2), (2, 4), (4, 2)] {
                let (sc, ssc, a2) = super::super::nvfp4::gate_up_swiglu_quant_cfg(
                    &client,
                    &ac,
                    &asc,
                    &alpha1,
                    (gc, gs, gs2),
                    (uc, us, us2),
                    &p.blk,
                    d.experts,
                    m,
                    d.hidden,
                    d.inter,
                    b.gate_softcap,
                    b.up_softcap,
                    nrep,
                    pn,
                );
                let a2_vec = f32s_of(&client, &a2);
                for &r in &active_rows {
                    assert_eq!(
                        a2_vec[r].to_bits(),
                        out_alpha.to_bits(),
                        "alpha mismatch row {r}"
                    );
                }
                let dq_h = dequantize_nvfp4(&client, &sc, &ssc, m, d.inter);
                let mut dq = f32s_of(&client, &dq_h);
                for &r in &active_rows {
                    for c in 0..d.inter {
                        dq[r * d.inter + c] *= a2_vec[r];
                    }
                }
                let (cos, rl2, mabs) = rel_err(&dq, &host_fixed);
                eprintln!(
                    "SAME_ALPHA_BUGCHECK rows={rows} nrep={nrep} pn={pn}: fused_vs_host_same_alpha cos={cos:.6} rel_l2={rl2:.5} max_abs={mabs:.5}"
                );
                assert!(
                    cos > 0.999 && rl2 < 0.03,
                    "fused vs host same-alpha mismatch: cos={cos} rel_l2={rl2} max_abs={mabs}"
                );
                if let Some(base) = &baseline_dq {
                    for &r in &active_rows {
                        for c in 0..d.inter {
                            let idx = r * d.inter + c;
                            assert_eq!(
                                dq[idx].to_bits(),
                                base[idx].to_bits(),
                                "tiling invariance mismatch at row={r} col={c} nrep={nrep} pn={pn}"
                            );
                        }
                    }
                } else {
                    baseline_dq = Some(dq);
                }
            }
        }
    }
}
