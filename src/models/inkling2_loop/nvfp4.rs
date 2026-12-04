//! Fused multi-tile NVFP4 routed-expert kernels for Inkling 2 Mini.
//!
//! Two kernel pairs cover the whole NVFP4 expert stack:
//! - [`gate_up_swiglu`]: computes `gate` and `up` in one pass over shared A and
//!   reuses each expert's fragment-ordered B tiles across up to `m_run` M-tiles,
//!   then applies each row's Four Over Six outer scale and Mini's softcapped
//!   SwiGLU before storing BF16 directly to `s` (zero intermediate `g`/`u`
//!   DRAM traffic).
//! - [`down_project_bf16_scaled`]: computes `down` with the same per-expert
//!   multi-tile B-reuse, fusing the Four Over Six outer `alpha` scale and
//!   narrowing to BF16 before weighted scatter.
//!
//! Both kernels preserve the exact `m16n8k64` MMA order, `(acc * scale2) * alpha`
//! parenthesisation, and overflow-safe SwiGLU formula of the unfused path.

use cubecl::ir::MatrixIdent;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::{e2m1x2, e4m3};
use half::bf16;

use crate::models::inkling::fp4gemm::{GROUP, KTILE, MTILE, NTILE};
use crate::models::inkling::moegroup::BlockPlanDev;

type Client = ComputeClient<cubecl::cuda::CudaRuntime>;

const SCALE_VEC: usize = 4;

fn choose_planes_n(n: usize, nrep: usize) -> usize {
    let tiles = n / (NTILE * nrep);
    if tiles % 4 == 0 {
        4
    } else if tiles % 2 == 0 {
        2
    } else {
        1
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn nvfp4_gate_up_swiglu_kernel<NA: Size, NC: Size, NS: Size>(
    a: &Array<Vector<e2m1x2, NA>>,
    a_sc: &Array<Vector<e4m3, NS>>,
    bg: &Array<Vector<e2m1x2, NA>>,
    bg_sc: &Array<Vector<e4m3, NS>>,
    bg_s2: &Array<f32>,
    bu: &Array<Vector<e2m1x2, NA>>,
    bu_sc: &Array<Vector<e4m3, NS>>,
    bu_s2: &Array<f32>,
    alpha: &Array<f32>,
    blk_slot: &Array<u32>,
    blk_tile0: &Array<u32>,
    blk_cnt: &Array<u32>,
    out: &mut Array<Vector<bf16, NC>>,
    gate_cap: f32,
    up_cap: f32,
    #[comptime] size_k: usize,
    #[comptime] size_n: usize,
    #[comptime] m_run: usize,
    #[comptime] nrep: usize,
    #[comptime] planes_n: usize,
) {
    let blk = CUBE_POS_Y as usize;
    let raw_cnt = blk_cnt[blk] as usize;
    if raw_cnt == 0usize {
        terminate!();
    }
    let cnt = min(raw_cnt, m_run);
    let slot = blk_slot[blk] as usize;
    let tile0 = blk_tile0[blk] as usize;
    let col_tile0 = (CUBE_POS_X as usize * planes_n + PLANE_POS as usize) * nrep;

    let def =
        cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(MTILE, NTILE, KTILE, 4usize);
    let lane = UNIT_POS_PLANE;
    let pack = e2m1x2::packing_factor();
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    let k_tiles = comptime!(size_k / KTILE);
    let n_tiles = comptime!(size_n / NTILE);
    let a_row_vecs = comptime!(size_k / 8usize);
    let b_nt0 = slot * n_tiles + col_tile0;

    let sia = def.scales_index(lane, MatrixIdent::A) as usize;
    let sib = def.scales_index(lane, MatrixIdent::B) as usize;

    let mut reg_a = Array::<Vector<e2m1x2, NA>>::new(vc_a);
    let mut regs_bg = Sequence::<Array<Vector<e2m1x2, NA>>>::new();
    let mut regs_bu = Sequence::<Array<Vector<e2m1x2, NA>>>::new();
    #[unroll]
    for _ in 0..nrep {
        regs_bg.push(Array::<Vector<e2m1x2, NA>>::new(vc_b));
        regs_bu.push(Array::<Vector<e2m1x2, NA>>::new(vc_b));
    }
    let mut accs_g = Sequence::<Array<Vector<f32, NC>>>::new();
    let mut accs_u = Sequence::<Array<Vector<f32, NC>>>::new();
    #[unroll]
    for _ in 0..(m_run * nrep) {
        let mut ag = Array::<Vector<f32, NC>>::new(vc_c);
        let mut au = Array::<Vector<f32, NC>>::new(vc_c);
        #[unroll]
        for i in 0..vc_c {
            ag[i] = Vector::<f32, NC>::cast_from(0.0f32);
            au[i] = Vector::<f32, NC>::cast_from(0.0f32);
        }
        accs_g.push(ag);
        accs_u.push(au);
    }

    let mut b_off = Array::<usize>::new(vc_b);
    #[unroll]
    for i in 0..vc_b {
        let (row, col) = def.position_of_nth(lane, (i * vs_b * pack) as u32, MatrixIdent::B);
        let w = row as usize / 8usize;
        b_off[i] = (w / 4usize) * 32usize + col as usize * 4usize + (w % 4usize);
    }

    let mut a_row = Array::<usize>::new(vc_a);
    let mut a_col = Array::<usize>::new(vc_a);
    #[unroll]
    for i in 0..vc_a {
        let (row, col) = def.position_of_nth(lane, (i * vs_a * pack) as u32, MatrixIdent::A);
        a_row[i] = row as usize;
        a_col[i] = col as usize / 8usize;
    }

    for t in 0..k_tiles {
        let mut sbgs = Sequence::<Vector<e4m3, NS>>::new();
        let mut sbus = Sequence::<Vector<e4m3, NS>>::new();
        #[unroll]
        for j in 0..nrep {
            let b_nt = b_nt0 + j;
            let b_t = (b_nt * k_tiles + t) * 64usize;
            let rbg = regs_bg.index_mut(j);
            let rbu = regs_bu.index_mut(j);
            #[unroll]
            for i in 0..vc_b {
                let idx = b_t + b_off[i];
                rbg[i] = bg[idx];
                rbu[i] = bu[idx];
            }
            let bsc_idx = (b_nt * k_tiles + t) * 8usize + sib;
            let vbg = bg_sc[bsc_idx];
            let vbu = bu_sc[bsc_idx];
            let mut sbg = Vector::<e4m3, NS>::empty();
            let mut sbu = Vector::<e4m3, NS>::empty();
            #[unroll]
            for i in 0..SCALE_VEC {
                sbg[i] = vbg[i];
                sbu[i] = vbu[i];
            }
            sbgs.push(sbg);
            sbus.push(sbu);
        }

        let k_vec = t * 8usize;
        #[unroll]
        for ti in 0..m_run {
            if ti < cnt {
                let m_base = (tile0 + ti) * MTILE;
                #[unroll]
                for i in 0..vc_a {
                    reg_a[i] = a[(m_base + a_row[i]) * a_row_vecs + k_vec + a_col[i]];
                }
                let va = a_sc[(sia + m_base) * k_tiles + t];
                let mut sa = Vector::<e4m3, NS>::empty();
                #[unroll]
                for i in 0..SCALE_VEC {
                    sa[i] = va[i];
                }
                #[unroll]
                for j in 0..nrep {
                    let slot_acc = ti * nrep + j;
                    let sbg = *sbgs.index(j);
                    let sbu = *sbus.index(j);
                    let dg = def.execute_scaled(
                        &reg_a,
                        regs_bg.index(j),
                        accs_g.index(slot_acc),
                        sa,
                        sbg,
                    );
                    let du = def.execute_scaled(
                        &reg_a,
                        regs_bu.index(j),
                        accs_u.index(slot_acc),
                        sa,
                        sbu,
                    );
                    let ag = accs_g.index_mut(slot_acc);
                    let au = accs_u.index_mut(slot_acc);
                    #[unroll]
                    for i in 0..vc_c {
                        ag[i] = dg[i];
                        au[i] = du[i];
                    }
                }
            }
        }
    }

    let s2g = bg_s2[slot];
    let s2u = bu_s2[slot];
    #[unroll]
    for ti in 0..m_run {
        if ti < cnt {
            let m_base = (tile0 + ti) * MTILE;
            #[unroll]
            for j in 0..nrep {
                let n_base = (col_tile0 + j) * NTILE;
                let ag = accs_g.index(ti * nrep + j);
                let au = accs_u.index(ti * nrep + j);
                #[unroll]
                for i in 0..vc_c {
                    let (row, col) =
                        def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
                    let gr = m_base + row as usize;
                    let gc = n_base + col as usize;
                    let a_row_val = alpha[gr];
                    let gv_raw = ag[i];
                    let uv_raw = au[i];
                    let mut res = Vector::<bf16, NC>::empty();
                    #[unroll]
                    for v in 0..2usize {
                        let gv = (gv_raw[v] * s2g) * a_row_val;
                        let uv = (uv_raw[v] * s2u) * a_row_val;
                        let cg = Tanh::tanh(gv / gate_cap) * gate_cap;
                        let cu = Tanh::tanh(uv / up_cap) * up_cap;
                        let e = Exp::exp(-Abs::abs(gv));
                        let mut sig = e / (1.0f32 + e);
                        if gv >= 0.0f32 {
                            sig = 1.0f32 / (1.0f32 + e);
                        }
                        res[v] = bf16::cast_from(cg * sig * cu);
                    }
                    out[(gr * size_n + gc) / 2usize] = res;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gate_up_swiglu(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    alpha: &Handle,
    (bg, bg_sc, bg_s2): (&Handle, &Handle, &Handle),
    (bu, bu_sc, bu_s2): (&Handle, &Handle, &Handle),
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
    gate_cap: f32,
    up_cap: f32,
) -> Handle {
    let nrep = if blk.blocks >= 64 && (n / NTILE) % 8 == 0 {
        2
    } else {
        1
    };
    gate_up_swiglu_cfg(
        client,
        a,
        a_sc,
        alpha,
        (bg, bg_sc, bg_s2),
        (bu, bu_sc, bu_s2),
        blk,
        experts,
        m_total,
        k,
        n,
        gate_cap,
        up_cap,
        nrep,
        choose_planes_n(n, nrep),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gate_up_swiglu_with_planes(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    alpha: &Handle,
    (bg, bg_sc, bg_s2): (&Handle, &Handle, &Handle),
    (bu, bu_sc, bu_s2): (&Handle, &Handle, &Handle),
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
    gate_cap: f32,
    up_cap: f32,
    planes_n: usize,
) -> Handle {
    gate_up_swiglu_cfg(
        client,
        a,
        a_sc,
        alpha,
        (bg, bg_sc, bg_s2),
        (bu, bu_sc, bu_s2),
        blk,
        experts,
        m_total,
        k,
        n,
        gate_cap,
        up_cap,
        1,
        planes_n,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gate_up_swiglu_cfg(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    alpha: &Handle,
    (bg, bg_sc, bg_s2): (&Handle, &Handle, &Handle),
    (bu, bu_sc, bu_s2): (&Handle, &Handle, &Handle),
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
    gate_cap: f32,
    up_cap: f32,
    nrep: usize,
    planes_n: usize,
) -> Handle {
    assert_eq!(m_total % MTILE, 0);
    assert_eq!(n % (NTILE * nrep * planes_n), 0);
    assert_eq!(k % KTILE, 0);
    assert!(blk.planes >= 1 && blk.planes <= 8);
    assert!(nrep >= 1 && nrep <= 4);
    let vs = 32 / e2m1x2::cube_type().size_bits();
    let spr = k / GROUP;
    let w_code_bytes = experts * n * k / 2;
    let w_scale_bytes = experts * n * spr;
    let out = client.empty(m_total * n * core::mem::size_of::<bf16>());
    let max_len = w_code_bytes
        .max(w_scale_bytes)
        .max(m_total * n)
        .max(m_total * (k / 2));
    let n_cubes = n / (NTILE * nrep * planes_n);
    unsafe {
        nvfp4_gate_up_swiglu_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(n_cubes as u32, blk.blocks as u32, 1),
            CubeDim::new_1d(32 * planes_n as u32),
            AddressType::from_len(max_len),
            vs,
            2,
            SCALE_VEC,
            ArrayArg::from_raw_parts(a.clone(), m_total * (k / 2)),
            ArrayArg::from_raw_parts(a_sc.clone(), m_total * spr),
            ArrayArg::from_raw_parts(bg.clone(), w_code_bytes),
            ArrayArg::from_raw_parts(bg_sc.clone(), w_scale_bytes),
            ArrayArg::from_raw_parts(bg_s2.clone(), experts),
            ArrayArg::from_raw_parts(bu.clone(), w_code_bytes),
            ArrayArg::from_raw_parts(bu_sc.clone(), w_scale_bytes),
            ArrayArg::from_raw_parts(bu_s2.clone(), experts),
            ArrayArg::from_raw_parts(alpha.clone(), m_total),
            ArrayArg::from_raw_parts(blk.slot.clone(), blk.blocks),
            ArrayArg::from_raw_parts(blk.tile0.clone(), blk.blocks),
            ArrayArg::from_raw_parts(blk.cnt.clone(), blk.blocks),
            ArrayArg::from_raw_parts(out.clone(), m_total * n),
            gate_cap,
            up_cap,
            k,
            n,
            blk.planes,
            nrep,
            planes_n,
        );
    }
    out
}

#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn nvfp4_down_grouped_kernel<O: Scalar + Cast, NA: Size, NC: Size, NS: Size>(
    a: &Array<Vector<e2m1x2, NA>>,
    a_sc: &Array<Vector<e4m3, NS>>,
    b: &Array<Vector<e2m1x2, NA>>,
    b_sc: &Array<Vector<e4m3, NS>>,
    b_s2: &Array<f32>,
    alpha: &Array<f32>,
    blk_slot: &Array<u32>,
    blk_tile0: &Array<u32>,
    blk_cnt: &Array<u32>,
    out: &mut Array<Vector<O, NC>>,
    #[comptime] size_k: usize,
    #[comptime] size_n: usize,
    #[comptime] m_run: usize,
    #[comptime] nrep: usize,
    #[comptime] planes_n: usize,
    #[comptime] apply_alpha: bool,
) {
    let blk = CUBE_POS_Y as usize;
    let raw_cnt = blk_cnt[blk] as usize;
    if raw_cnt == 0usize {
        terminate!();
    }
    let cnt = min(raw_cnt, m_run);
    let slot = blk_slot[blk] as usize;
    let tile0 = blk_tile0[blk] as usize;
    let col_tile0 = (CUBE_POS_X as usize * planes_n + PLANE_POS as usize) * nrep;

    let def =
        cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(MTILE, NTILE, KTILE, 4usize);
    let lane = UNIT_POS_PLANE;
    let pack = e2m1x2::packing_factor();
    let ec_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let vc_a = comptime!(ec_a / vs_a);
    let ec_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let vc_b = comptime!(ec_b / vs_b);
    let ec_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let vc_c = comptime!(ec_c / vs_c);

    let k_tiles = comptime!(size_k / KTILE);
    let n_tiles = comptime!(size_n / NTILE);
    let a_row_vecs = comptime!(size_k / 8usize);
    let b_nt0 = slot * n_tiles + col_tile0;

    let sia = def.scales_index(lane, MatrixIdent::A) as usize;
    let sib = def.scales_index(lane, MatrixIdent::B) as usize;

    let mut reg_a = Array::<Vector<e2m1x2, NA>>::new(vc_a);
    let mut regs_b = Sequence::<Array<Vector<e2m1x2, NA>>>::new();
    #[unroll]
    for _ in 0..nrep {
        regs_b.push(Array::<Vector<e2m1x2, NA>>::new(vc_b));
    }
    let mut accs = Sequence::<Array<Vector<f32, NC>>>::new();
    #[unroll]
    for _ in 0..(m_run * nrep) {
        let mut acc = Array::<Vector<f32, NC>>::new(vc_c);
        #[unroll]
        for i in 0..vc_c {
            acc[i] = Vector::<f32, NC>::cast_from(0.0f32);
        }
        accs.push(acc);
    }

    let mut b_off = Array::<usize>::new(vc_b);
    #[unroll]
    for i in 0..vc_b {
        let (row, col) = def.position_of_nth(lane, (i * vs_b * pack) as u32, MatrixIdent::B);
        let w = row as usize / 8usize;
        b_off[i] = (w / 4usize) * 32usize + col as usize * 4usize + (w % 4usize);
    }
    let mut a_row = Array::<usize>::new(vc_a);
    let mut a_col = Array::<usize>::new(vc_a);
    #[unroll]
    for i in 0..vc_a {
        let (row, col) = def.position_of_nth(lane, (i * vs_a * pack) as u32, MatrixIdent::A);
        a_row[i] = row as usize;
        a_col[i] = col as usize / 8usize;
    }

    for t in 0..k_tiles {
        let mut sbs = Sequence::<Vector<e4m3, NS>>::new();
        #[unroll]
        for j in 0..nrep {
            let b_nt = b_nt0 + j;
            let b_t = (b_nt * k_tiles + t) * 64usize;
            let rb = regs_b.index_mut(j);
            #[unroll]
            for i in 0..vc_b {
                rb[i] = b[b_t + b_off[i]];
            }
            let vb = b_sc[(b_nt * k_tiles + t) * 8usize + sib];
            let mut sb = Vector::<e4m3, NS>::empty();
            #[unroll]
            for i in 0..SCALE_VEC {
                sb[i] = vb[i];
            }
            sbs.push(sb);
        }

        let k_vec = t * 8usize;
        #[unroll]
        for ti in 0..m_run {
            if ti < cnt {
                let m_base = (tile0 + ti) * MTILE;
                #[unroll]
                for i in 0..vc_a {
                    reg_a[i] = a[(m_base + a_row[i]) * a_row_vecs + k_vec + a_col[i]];
                }
                let va = a_sc[(sia + m_base) * k_tiles + t];
                let mut sa = Vector::<e4m3, NS>::empty();
                #[unroll]
                for i in 0..SCALE_VEC {
                    sa[i] = va[i];
                }
                #[unroll]
                for j in 0..nrep {
                    let slot_acc = ti * nrep + j;
                    let sb = *sbs.index(j);
                    let d =
                        def.execute_scaled(&reg_a, regs_b.index(j), accs.index(slot_acc), sa, sb);
                    let ac = accs.index_mut(slot_acc);
                    #[unroll]
                    for i in 0..vc_c {
                        ac[i] = d[i];
                    }
                }
            }
        }
    }

    let scale = Vector::<f32, NC>::cast_from(b_s2[slot]);
    #[unroll]
    for ti in 0..m_run {
        if ti < cnt {
            let m_base = (tile0 + ti) * MTILE;
            #[unroll]
            for j in 0..nrep {
                let n_base = (col_tile0 + j) * NTILE;
                let ac = accs.index(ti * nrep + j);
                #[unroll]
                for i in 0..vc_c {
                    let (row, col) =
                        def.position_of_nth(lane, (i * vs_c) as u32, MatrixIdent::Accumulator);
                    let gr = m_base + row as usize;
                    let gc = n_base + col as usize;
                    let mut val = ac[i] * scale;
                    if comptime!(apply_alpha) {
                        val = val * Vector::<f32, NC>::cast_from(alpha[gr]);
                    }
                    out[(gr * size_n + gc) / 2usize] = Vector::<O, NC>::cast_from(val);
                }
            }
        }
    }
}

/// Fused NVFP4 down-projection with per-row `alpha` scaling and BF16 output
/// (halves the `[m_total, hidden]` buffer written before weighted scatter and
/// matches Mini's trained BF16 expert output precision).
#[allow(clippy::too_many_arguments)]
pub(super) fn down_project_bf16_scaled(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    alpha: &Handle,
    b: &Handle,
    b_sc: &Handle,
    b_s2: &Handle,
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
) -> Handle {
    let nrep = if blk.blocks >= 64 && (n / NTILE) % 16 == 0 {
        4
    } else if (n / NTILE) % 8 == 0 {
        2
    } else {
        1
    };
    let planes_n = choose_planes_n(n, nrep);
    down_project_cfg_inner::<bf16>(
        client,
        a,
        a_sc,
        Some(alpha),
        b,
        b_sc,
        b_s2,
        blk,
        experts,
        m_total,
        k,
        n,
        nrep,
        planes_n,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn down_project_bf16_scaled_cfg(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    alpha: &Handle,
    b: &Handle,
    b_sc: &Handle,
    b_s2: &Handle,
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
    nrep: usize,
    planes_n: usize,
) -> Handle {
    down_project_cfg_inner::<bf16>(
        client,
        a,
        a_sc,
        Some(alpha),
        b,
        b_sc,
        b_s2,
        blk,
        experts,
        m_total,
        k,
        n,
        nrep,
        planes_n,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn down_project_cfg<O: Scalar + Cast + CubeElement>(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    b: &Handle,
    b_sc: &Handle,
    b_s2: &Handle,
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
    nrep: usize,
    planes_n: usize,
) -> Handle {
    down_project_cfg_inner::<O>(
        client, a, a_sc, None, b, b_sc, b_s2, blk, experts, m_total, k, n, nrep, planes_n,
    )
}

#[allow(clippy::too_many_arguments)]
fn down_project_cfg_inner<O: Scalar + Cast + CubeElement>(
    client: &Client,
    a: &Handle,
    a_sc: &Handle,
    alpha: Option<&Handle>,
    b: &Handle,
    b_sc: &Handle,
    b_s2: &Handle,
    blk: &BlockPlanDev,
    experts: usize,
    m_total: usize,
    k: usize,
    n: usize,
    nrep: usize,
    planes_n: usize,
) -> Handle {
    assert_eq!(m_total % MTILE, 0);
    assert_eq!(n % (NTILE * nrep * planes_n), 0);
    assert_eq!(k % KTILE, 0);
    assert!(blk.planes >= 1 && blk.planes <= 8);
    assert!(nrep >= 1 && nrep <= 6);
    let vs = 32 / e2m1x2::cube_type().size_bits();
    let spr = k / GROUP;
    let w_code_bytes = experts * n * k / 2;
    let w_scale_bytes = experts * n * spr;
    let out = client.empty(m_total * n * core::mem::size_of::<O>());
    let max_len = w_code_bytes
        .max(w_scale_bytes)
        .max(m_total * n)
        .max(m_total * (k / 2));
    let n_cubes = n / (NTILE * nrep * planes_n);
    let apply_alpha = alpha.is_some();
    let (alpha_h, alpha_len) = match alpha {
        Some(h) => (h.clone(), m_total),
        None => (b_s2.clone(), experts),
    };
    unsafe {
        nvfp4_down_grouped_kernel::launch_unchecked::<O, cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static(n_cubes as u32, blk.blocks as u32, 1),
            CubeDim::new_1d(32 * planes_n as u32),
            AddressType::from_len(max_len),
            vs,
            2,
            SCALE_VEC,
            ArrayArg::from_raw_parts(a.clone(), m_total * (k / 2)),
            ArrayArg::from_raw_parts(a_sc.clone(), m_total * spr),
            ArrayArg::from_raw_parts(b.clone(), w_code_bytes),
            ArrayArg::from_raw_parts(b_sc.clone(), w_scale_bytes),
            ArrayArg::from_raw_parts(b_s2.clone(), experts),
            ArrayArg::from_raw_parts(alpha_h, alpha_len),
            ArrayArg::from_raw_parts(blk.slot.clone(), blk.blocks),
            ArrayArg::from_raw_parts(blk.tile0.clone(), blk.blocks),
            ArrayArg::from_raw_parts(blk.cnt.clone(), blk.blocks),
            ArrayArg::from_raw_parts(out.clone(), m_total * n),
            k,
            n,
            blk.planes,
            nrep,
            planes_n,
            apply_alpha,
        );
    }
    out
}
