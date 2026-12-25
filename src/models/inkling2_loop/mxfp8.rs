//! Compact E4M3 weights in eight-row warp fragments. Scales retain their
//! checkpoint values for scaled E4M3 MMA or register expansion for BF16 MMA.
use crate::models::inkling::moegroup::BlockPlanDev;
use crate::models::inkling2_loop::experts::{MXFP8_BLOCK, decode_mxfp8_row};
use crate::models::inkling2_loop::moe::{Proj, Stack};
use cubecl::features::TypeUsage;
use cubecl::ir::MatrixIdent;
use cubecl::server::Handle;
use cubecl::{e4m3, prelude::*};
use half::bf16;

type Client = ComputeClient<cubecl::cuda::CudaRuntime>;

pub(super) fn supported(client: &Client) -> bool {
    client
        .properties()
        .features
        .type_usage(e4m3::cube_type())
        .contains(TypeUsage::Conversion)
}

/// These scales have exact BF16 expansion for every finite weight code.
/// Other scales retain the existing per-block validation and BF16 projection.
pub(super) fn ordinary_scale(exponent: u8) -> bool {
    (3..=246).contains(&exponent)
}

fn scaled_instruction() -> cubecl::features::ScaledMmaConfig {
    cubecl::features::ScaledMmaConfig {
        a_type: e4m3::cube_type(),
        b_type: e4m3::cube_type(),
        cd_type: f32::cube_type(),
        scales_type: cubecl::ue8m0::cube_type(),
        m: 16,
        n: 8,
        k: 32,
        scales_factor: 1,
    }
}

fn has_scaled_instruction(features: &cubecl::features::MatmulFeatures) -> bool {
    features.scaled_mma.contains(&scaled_instruction())
}

fn qualified_toolchain(major: i32, minor: i32, driver: i32) -> bool {
    // CUDA 13.0 is the qualified NVRTC/PTX floor. The driver JIT must
    // understand the PTX version emitted by the actually loaded compiler.
    major >= 13 && driver >= major * 1000 + minor * 10
}

pub(super) fn native_supported(client: &Client) -> bool {
    if !has_scaled_instruction(&client.properties().features.matmul) {
        return false;
    }
    let (mut major, mut minor, mut driver) = (0, 0, 0);
    unsafe {
        cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor)
            .result()
            .is_ok()
            && cudarc::driver::sys::cuDriverGetVersion(&mut driver)
                .result()
                .is_ok()
            && qualified_toolchain(major, minor, driver)
    }
}

/// Interleave eight adjacent columns' eight-byte K fragments so each warp
/// loads 64 contiguous codes. W13's alternating gate/up rows are separated
/// while packing. Row selection restarts naturally at each expert boundary.
pub(super) fn bind(
    client: &Client,
    codes: &[u8],
    scales: &[u8],
    experts: usize,
    n: usize,
    k: usize,
    first: usize,
    stride: usize,
    native: bool,
) -> Result<Proj, String> {
    bind_with_overrides(client, codes, scales, &[], experts, n, k, first, stride, native)
}

/// Like [`bind`], substituting per-expert row-major E4M3 override slices
/// (`[n * stride, k]`) wherever `overrides.get(expert)` is `Some`.
#[allow(clippy::too_many_arguments)]
pub(super) fn bind_with_overrides(
    client: &Client,
    codes: &[u8],
    scales: &[u8],
    overrides: &[Option<&[u8]>],
    experts: usize,
    n: usize,
    k: usize,
    first: usize,
    stride: usize,
    native: bool,
) -> Result<Proj, String> {
    let per = n * k;
    let mut packed = vec![0; experts * per];
    let mut exponents = vec![0; experts * per / MXFP8_BLOCK];
    super::sliding::fill_experts(
        experts,
        [&mut packed, &mut exponents],
        |expert, [packed, exponents]| {
            let exp_override = overrides.get(expert).copied().flatten();
            for tile in 0..n / 8 {
                for row in 0..8 {
                    let local_row = (tile * 8 + row) * stride + first;
                    let source_row = (expert * n + tile * 8 + row) * stride + first;
                    for block in 0..k / 32 {
                        let index = source_row * k / 32 + block;
                        let exponent = scales[index];
                        let src = match exp_override {
                            Some(ov) => {
                                let lidx = local_row * (k / 32) + block;
                                &ov[lidx * 32..(lidx + 1) * 32]
                            }
                            None => &codes[index * 32..(index + 1) * 32],
                        };
                        // Every finite E4M3 value at these scales is exactly BF16.
                        // Otherwise apply the original binder's representability test.
                        if !ordinary_scale(exponent) {
                            let mut values = [0f32; 32];
                            decode_mxfp8_row(src, &[exponent], MXFP8_BLOCK, &mut values);
                            if values.iter().any(|&v| {
                                !v.is_nan() && bf16::from_f32(v).to_f32().to_bits() != v.to_bits()
                            }) {
                                return Err(format!(
                                    "MXFP8 block {index} has an inexact BF16 weight"
                                ));
                            }
                        }
                        let group = tile * k / 32 + block;
                        exponents[group * 8 + row] = exponent;
                        for (fragment, bytes) in src.chunks_exact(8).enumerate() {
                            let dst = (group * 4 + fragment) * 64 + row * 8;
                            packed[dst..dst + 8].copy_from_slice(bytes);
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok(Proj {
        n,
        k,
        stack: Stack::Mxfp8 {
            native,
            codes: client.create_from_slice(&packed),
            scales: client.create_from_slice(&exponents),
        },
    })
}

#[cube]
fn expand(pair: u16, exponent: u8) -> Vector<bf16, Const<2>> {
    let exp = u32::cast_from(exponent);
    let mut bits = exp << 23;
    if exp == 0 {
        bits = 0x0040_0000u32;
    }
    if exp == 255 {
        bits = 0x7fc0_0000u32;
    }
    let values = Vector::<f32, Const<2>>::cast_from(Vector::<e4m3, Const<2>>::reinterpret(pair));
    Vector::<bf16, Const<2>>::cast_from(
        values * Vector::<f32, Const<2>>::cast_from(f32::reinterpret(bits)),
    )
}

#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn grouped_compact(
    a: &Array<Vector<bf16, Const<2>>>,
    codes: &Array<u16>,
    scales: &Array<u8>,
    slots: &Array<u32>,
    tile0: &Array<u32>,
    counts: &Array<u32>,
    out: &mut Array<Vector<f32, Const<2>>>,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] m_run: usize,
) {
    let group = CUBE_POS_Y as usize;
    let raw_cnt = counts[group] as usize;
    if raw_cnt == 0usize {
        terminate!();
    }
    let cnt = min(raw_cnt, m_run);
    let t0 = tile0[group] as usize;
    let col_tile = CUBE_POS_X as usize * 4usize + PLANE_POS as usize;
    let expert = slots[group] as usize;
    let tile = expert * (n / 8usize) + col_tile;
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let lane = UNIT_POS_PLANE;
    let mut aa = Array::<Vector<bf16, Const<2usize>>>::new(4usize);
    let mut bb = Array::<Vector<bf16, Const<2usize>>>::new(2usize);
    let mut accs = Sequence::<Array<Vector<f32, Const<2usize>>>>::new();
    #[unroll]
    for _ in 0..m_run {
        let mut acc = Array::<Vector<f32, Const<2usize>>>::new(2usize);
        #[unroll]
        for i in 0usize..2usize {
            acc[i] = Vector::<f32, Const<2usize>>::cast_from(0f32);
        }
        accs.push(acc);
    }
    for block in 0usize..k / 32usize {
        let scale_group = tile * (k / 32usize) + block;
        let (_, bcol) = def.position_of_nth(lane, 0u32, MatrixIdent::B);
        let exponent = scales[scale_group * 8usize + bcol as usize];
        #[unroll]
        for half in 0usize..2usize {
            #[unroll]
            for i in 0usize..2usize {
                let (r, c) = def.position_of_nth(lane, (i * 2usize) as u32, MatrixIdent::B);
                let p = (scale_group * 4usize + half * 2usize + r as usize / 8usize) * 32usize
                    + c as usize * 4usize
                    + (r as usize % 8usize) / 2usize;
                bb[i] = expand(codes[p], exponent);
            }
            #[unroll]
            for ti in 0..m_run {
                if ti < cnt {
                    let row0 = (t0 + ti) * 16usize;
                    #[unroll]
                    for i in 0usize..4usize {
                        let (r, c) = def.position_of_nth(lane, (i * 2usize) as u32, MatrixIdent::A);
                        aa[i] = a[((row0 + r as usize) * k
                            + block * 32usize
                            + half * 16usize
                            + c as usize)
                            / 2usize];
                    }
                    let d = def.execute(&aa, &bb, accs.index(ti));
                    let ac = accs.index_mut(ti);
                    #[unroll]
                    for i in 0usize..2usize {
                        ac[i] = d[i];
                    }
                }
            }
        }
    }
    #[unroll]
    for ti in 0..m_run {
        if ti < cnt {
            let row0 = (t0 + ti) * 16usize;
            let ac = accs.index(ti);
            #[unroll]
            for i in 0usize..2usize {
                let (r, c) =
                    def.position_of_nth(lane, (i * 2usize) as u32, MatrixIdent::Accumulator);
                out[((row0 + r as usize) * n + col_tile * 8usize + c as usize) / 2usize] = ac[i];
            }
        }
    }
}

pub(super) fn project(
    client: &Client,
    a: &Handle,
    codes: &Handle,
    scales: &Handle,
    plan: &BlockPlanDev,
    m: usize,
    n: usize,
    k: usize,
) -> Handle {
    assert!(plan.planes >= 1 && plan.planes <= 8);
    let out = client.empty(m * n * 4);
    unsafe {
        grouped_compact::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static((n / 32) as u32, plan.blocks as u32, 1),
            CubeDim::new_1d(128),
            AddressType::from_len((m * n.max(k)).max(codes.size() as usize)),
            ArrayArg::from_raw_parts(a.clone(), m * k),
            ArrayArg::from_raw_parts(codes.clone(), codes.size() as usize / 2),
            ArrayArg::from_raw_parts(scales.clone(), scales.size() as usize),
            ArrayArg::from_raw_parts(plan.slot.clone(), plan.blocks),
            ArrayArg::from_raw_parts(plan.tile0.clone(), plan.blocks),
            ArrayArg::from_raw_parts(plan.cnt.clone(), plan.blocks),
            ArrayArg::from_raw_parts(out.clone(), m * n),
            k,
            n,
            plan.planes,
        );
    }
    out
}

#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn grouped_scaled(
    a: &Array<Vector<e4m3, Const<4>>>,
    a_scales: &Array<cubecl::ue8m0>,
    b: &Array<Vector<e4m3, Const<4>>>,
    b_scales: &Array<cubecl::ue8m0>,
    slots: &Array<u32>,
    tile0: &Array<u32>,
    counts: &Array<u32>,
    out: &mut Array<Vector<bf16, Const<2>>>,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] m_run: usize,
    #[comptime] nrep: usize,
) {
    let group = CUBE_POS_Y as usize;
    let raw_cnt = counts[group] as usize;
    if raw_cnt == 0usize {
        terminate!();
    }
    let cnt = min(raw_cnt, m_run);
    let t0 = tile0[group] as usize;
    let col_tile0 = (CUBE_POS_X as usize * 4usize + PLANE_POS as usize) * nrep;
    let tile0_b = slots[group] as usize * (n / 8usize) + col_tile0;
    let def = cmma::MmaDefinition::<e4m3, e4m3, f32>::new_scaled::<cubecl::ue8m0>(
        16usize, 8usize, 32usize, 1usize,
    );
    let lane = UNIT_POS_PLANE;
    let mut aa = Array::<Vector<e4m3, Const<4>>>::new(4usize);
    let mut bbs = Sequence::<Array<Vector<e4m3, Const<4>>>>::new();
    #[unroll]
    for _ in 0..nrep {
        bbs.push(Array::<Vector<e4m3, Const<4>>>::new(2usize));
    }
    let mut accs = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    #[unroll]
    for _ in 0..(m_run * nrep) {
        let mut acc = Array::<Vector<f32, Const<2>>>::new(2usize);
        #[unroll]
        for i in 0usize..2usize {
            acc[i] = Vector::cast_from(0f32);
        }
        accs.push(acc);
    }
    let sa_lane = def.scales_index(lane, MatrixIdent::A) as usize;
    let sb_col = def.scales_index(lane, MatrixIdent::B) as usize;
    let k_blocks = comptime!(k / 32usize);
    let a_row_vecs = comptime!(k / 4usize);
    let mut a_row = Array::<usize>::new(4usize);
    let mut a_col = Array::<usize>::new(4usize);
    #[unroll]
    for i in 0usize..4usize {
        let (r, c) = def.position_of_nth(lane, (i * 4usize) as u32, MatrixIdent::A);
        a_row[i] = r as usize;
        a_col[i] = c as usize / 4usize;
    }
    let mut b_off = Array::<usize>::new(2usize);
    #[unroll]
    for i in 0usize..2usize {
        let (r, c) = def.position_of_nth(lane, (i * 4usize) as u32, MatrixIdent::B);
        let r = r as usize;
        b_off[i] = (r / 8usize) * 16usize + c as usize * 2usize + (r % 8usize) / 4usize;
    }
    for block in 0usize..k_blocks {
        let mut sbs = Sequence::<Vector<cubecl::ue8m0, Const<4>>>::new();
        #[unroll]
        for j in 0..nrep {
            let grp = (tile0_b + j) * k_blocks + block;
            let b_base = grp * 64usize;
            let bb = bbs.index_mut(j);
            #[unroll]
            for i in 0usize..2usize {
                bb[i] = b[b_base + b_off[i]];
            }
            let exp_b = b_scales[grp * 8usize + sb_col];
            let mut sb = Vector::<cubecl::ue8m0, Const<4>>::empty();
            #[unroll]
            for byte in 0usize..4usize {
                sb[byte] = exp_b;
            }
            sbs.push(sb);
        }
        let k_vec = block * 8usize;
        #[unroll]
        for ti in 0..m_run {
            if ti < cnt {
                let row0 = (t0 + ti) * 16usize;
                #[unroll]
                for i in 0usize..4usize {
                    aa[i] = a[(row0 + a_row[i]) * a_row_vecs + k_vec + a_col[i]];
                }
                let exp_a = a_scales[(row0 + sa_lane) * k_blocks + block];
                let mut sa = Vector::<cubecl::ue8m0, Const<4>>::empty();
                #[unroll]
                for byte in 0usize..4usize {
                    sa[byte] = exp_a;
                }
                #[unroll]
                for j in 0..nrep {
                    let slot_acc = ti * nrep + j;
                    let sb = *sbs.index(j);
                    let d = def.execute_scaled(&aa, bbs.index(j), accs.index(slot_acc), sa, sb);
                    let ac = accs.index_mut(slot_acc);
                    #[unroll]
                    for i in 0usize..2usize {
                        ac[i] = d[i];
                    }
                }
            }
        }
    }
    #[unroll]
    for ti in 0..m_run {
        if ti < cnt {
            let row0 = (t0 + ti) * 16usize;
            #[unroll]
            for j in 0..nrep {
                let ac = accs.index(ti * nrep + j);
                #[unroll]
                for i in 0usize..2usize {
                    let (r, c) =
                        def.position_of_nth(lane, (i * 2usize) as u32, MatrixIdent::Accumulator);
                    out[((row0 + r as usize) * n + (col_tile0 + j) * 8usize + c as usize)
                        / 2usize] = Vector::<bf16, Const<2>>::cast_from(ac[i]);
                }
            }
        }
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn grouped_scaled_gate_up_swiglu(
    a: &Array<Vector<e4m3, Const<4>>>,
    a_scales: &Array<cubecl::ue8m0>,
    bg: &Array<Vector<e4m3, Const<4>>>,
    bg_scales: &Array<cubecl::ue8m0>,
    bu: &Array<Vector<e4m3, Const<4>>>,
    bu_scales: &Array<cubecl::ue8m0>,
    slots: &Array<u32>,
    tile0: &Array<u32>,
    counts: &Array<u32>,
    out: &mut Array<Vector<bf16, Const<2>>>,
    gate_cap: f32,
    up_cap: f32,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] m_run: usize,
    #[comptime] nrep: usize,
) {
    let group = CUBE_POS_Y as usize;
    let raw_cnt = counts[group] as usize;
    if raw_cnt == 0usize {
        terminate!();
    }
    let cnt = min(raw_cnt, m_run);
    let t0 = tile0[group] as usize;
    let col_tile0 = (CUBE_POS_X as usize * 4usize + PLANE_POS as usize) * nrep;
    let tile0_b = slots[group] as usize * (n / 8usize) + col_tile0;
    let def = cmma::MmaDefinition::<e4m3, e4m3, f32>::new_scaled::<cubecl::ue8m0>(
        16usize, 8usize, 32usize, 1usize,
    );
    let lane = UNIT_POS_PLANE;
    let mut aa = Array::<Vector<e4m3, Const<4>>>::new(4usize);
    let mut bbgs = Sequence::<Array<Vector<e4m3, Const<4>>>>::new();
    let mut bbus = Sequence::<Array<Vector<e4m3, Const<4>>>>::new();
    #[unroll]
    for _ in 0..nrep {
        bbgs.push(Array::<Vector<e4m3, Const<4>>>::new(2usize));
        bbus.push(Array::<Vector<e4m3, Const<4>>>::new(2usize));
    }
    let mut accs_g = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    let mut accs_u = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    #[unroll]
    for _ in 0..(m_run * nrep) {
        let mut ag = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut au = Array::<Vector<f32, Const<2>>>::new(2usize);
        #[unroll]
        for i in 0usize..2usize {
            ag[i] = Vector::cast_from(0f32);
            au[i] = Vector::cast_from(0f32);
        }
        accs_g.push(ag);
        accs_u.push(au);
    }
    let sa_lane = def.scales_index(lane, MatrixIdent::A) as usize;
    let sb_col = def.scales_index(lane, MatrixIdent::B) as usize;
    let k_blocks = comptime!(k / 32usize);
    let a_row_vecs = comptime!(k / 4usize);
    let mut a_row = Array::<usize>::new(4usize);
    let mut a_col = Array::<usize>::new(4usize);
    #[unroll]
    for i in 0usize..4usize {
        let (r, c) = def.position_of_nth(lane, (i * 4usize) as u32, MatrixIdent::A);
        a_row[i] = r as usize;
        a_col[i] = c as usize / 4usize;
    }
    let mut b_off = Array::<usize>::new(2usize);
    #[unroll]
    for i in 0usize..2usize {
        let (r, c) = def.position_of_nth(lane, (i * 4usize) as u32, MatrixIdent::B);
        let r = r as usize;
        b_off[i] = (r / 8usize) * 16usize + c as usize * 2usize + (r % 8usize) / 4usize;
    }
    for block in 0usize..k_blocks {
        let mut sbgs = Sequence::<Vector<cubecl::ue8m0, Const<4>>>::new();
        let mut sbus = Sequence::<Vector<cubecl::ue8m0, Const<4>>>::new();
        #[unroll]
        for j in 0..nrep {
            let grp = (tile0_b + j) * k_blocks + block;
            let b_base = grp * 64usize;
            let bbg = bbgs.index_mut(j);
            let bbu = bbus.index_mut(j);
            #[unroll]
            for i in 0usize..2usize {
                let idx = b_base + b_off[i];
                bbg[i] = bg[idx];
                bbu[i] = bu[idx];
            }
            let exp_bg = bg_scales[grp * 8usize + sb_col];
            let exp_bu = bu_scales[grp * 8usize + sb_col];
            let mut sbg = Vector::<cubecl::ue8m0, Const<4>>::empty();
            let mut sbu = Vector::<cubecl::ue8m0, Const<4>>::empty();
            #[unroll]
            for byte in 0usize..4usize {
                sbg[byte] = exp_bg;
                sbu[byte] = exp_bu;
            }
            sbgs.push(sbg);
            sbus.push(sbu);
        }
        let k_vec = block * 8usize;
        #[unroll]
        for ti in 0..m_run {
            if ti < cnt {
                let row0 = (t0 + ti) * 16usize;
                #[unroll]
                for i in 0usize..4usize {
                    aa[i] = a[(row0 + a_row[i]) * a_row_vecs + k_vec + a_col[i]];
                }
                let exp_a = a_scales[(row0 + sa_lane) * k_blocks + block];
                let mut sa = Vector::<cubecl::ue8m0, Const<4>>::empty();
                #[unroll]
                for byte in 0usize..4usize {
                    sa[byte] = exp_a;
                }
                #[unroll]
                for j in 0..nrep {
                    let slot_acc = ti * nrep + j;
                    let sbg = *sbgs.index(j);
                    let sbu = *sbus.index(j);
                    let dg =
                        def.execute_scaled(&aa, bbgs.index(j), accs_g.index(slot_acc), sa, sbg);
                    let du =
                        def.execute_scaled(&aa, bbus.index(j), accs_u.index(slot_acc), sa, sbu);
                    let ag = accs_g.index_mut(slot_acc);
                    let au = accs_u.index_mut(slot_acc);
                    #[unroll]
                    for i in 0usize..2usize {
                        ag[i] = dg[i];
                        au[i] = du[i];
                    }
                }
            }
        }
    }
    #[unroll]
    for ti in 0..m_run {
        if ti < cnt {
            let row0 = (t0 + ti) * 16usize;
            #[unroll]
            for j in 0..nrep {
                let ag = accs_g.index(ti * nrep + j);
                let au = accs_u.index(ti * nrep + j);
                #[unroll]
                for i in 0usize..2usize {
                    let (r, c) =
                        def.position_of_nth(lane, (i * 2usize) as u32, MatrixIdent::Accumulator);
                    let gv_raw = ag[i];
                    let uv_raw = au[i];
                    let mut res = Vector::<bf16, Const<2>>::empty();
                    #[unroll]
                    for v in 0..2usize {
                        let gv = gv_raw[v];
                        let uv = uv_raw[v];
                        let cg = Tanh::tanh(gv / gate_cap) * gate_cap;
                        let cu = Tanh::tanh(uv / up_cap) * up_cap;
                        let e = Exp::exp(-Abs::abs(gv));
                        let mut sig = e / (1.0f32 + e);
                        if gv >= 0.0f32 {
                            sig = 1.0f32 / (1.0f32 + e);
                        }
                        res[v] = bf16::cast_from(cg * sig * cu);
                    }
                    out[((row0 + r as usize) * n + (col_tile0 + j) * 8usize + c as usize)
                        / 2usize] = res;
                }
            }
        }
    }
}

pub(super) fn scaled_project(
    client: &Client,
    a: &(Handle, Handle),
    codes: &Handle,
    scales: &Handle,
    plan: &BlockPlanDev,
    m: usize,
    n: usize,
    k: usize,
) -> Handle {
    let nrep = if plan.blocks >= 64 && n % 128 == 0 {
        4
    } else if plan.blocks >= 64 && n % 64 == 0 {
        2
    } else {
        1
    };
    scaled_project_cfg(client, a, codes, scales, plan, m, n, k, nrep)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scaled_project_cfg(
    client: &Client,
    a: &(Handle, Handle),
    codes: &Handle,
    scales: &Handle,
    plan: &BlockPlanDev,
    m: usize,
    n: usize,
    k: usize,
    nrep: usize,
) -> Handle {
    assert!(plan.planes >= 1 && plan.planes <= 8);
    assert!(nrep >= 1 && nrep <= 8);
    assert_eq!(n % (32 * nrep), 0);
    let out = client.empty(m * n * size_of::<bf16>());
    unsafe {
        grouped_scaled::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static((n / (32 * nrep)) as u32, plan.blocks as u32, 1),
            CubeDim::new_1d(128),
            AddressType::from_len((m * n.max(k)).max(codes.size() as usize)),
            ArrayArg::from_raw_parts(a.0.clone(), m * k),
            ArrayArg::from_raw_parts(a.1.clone(), m * k / 32),
            ArrayArg::from_raw_parts(codes.clone(), codes.size() as usize),
            ArrayArg::from_raw_parts(scales.clone(), scales.size() as usize),
            ArrayArg::from_raw_parts(plan.slot.clone(), plan.blocks),
            ArrayArg::from_raw_parts(plan.tile0.clone(), plan.blocks),
            ArrayArg::from_raw_parts(plan.cnt.clone(), plan.blocks),
            ArrayArg::from_raw_parts(out.clone(), m * n),
            k,
            n,
            plan.planes,
            nrep,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scaled_gate_up_swiglu(
    client: &Client,
    a: &(Handle, Handle),
    (bg_codes, bg_scales): (&Handle, &Handle),
    (bu_codes, bu_scales): (&Handle, &Handle),
    plan: &BlockPlanDev,
    m: usize,
    n: usize,
    k: usize,
    gate_cap: f32,
    up_cap: f32,
) -> Handle {
    let nrep = if plan.blocks >= 64 && n % 64 == 0 {
        2
    } else {
        1
    };
    scaled_gate_up_swiglu_cfg(
        client,
        a,
        (bg_codes, bg_scales),
        (bu_codes, bu_scales),
        plan,
        m,
        n,
        k,
        gate_cap,
        up_cap,
        nrep,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scaled_gate_up_swiglu_cfg(
    client: &Client,
    a: &(Handle, Handle),
    (bg_codes, bg_scales): (&Handle, &Handle),
    (bu_codes, bu_scales): (&Handle, &Handle),
    plan: &BlockPlanDev,
    m: usize,
    n: usize,
    k: usize,
    gate_cap: f32,
    up_cap: f32,
    nrep: usize,
) -> Handle {
    assert!(plan.planes >= 1 && plan.planes <= 8);
    assert!(nrep >= 1 && nrep <= 6);
    assert_eq!(n % (32 * nrep), 0);
    let out = client.empty(m * n * size_of::<bf16>());
    unsafe {
        grouped_scaled_gate_up_swiglu::launch_unchecked::<cubecl::cuda::CudaRuntime>(
            client,
            CubeCount::Static((n / (32 * nrep)) as u32, plan.blocks as u32, 1),
            CubeDim::new_1d(128),
            AddressType::from_len((m * n.max(k)).max(bg_codes.size() as usize)),
            ArrayArg::from_raw_parts(a.0.clone(), m * k),
            ArrayArg::from_raw_parts(a.1.clone(), m * k / 32),
            ArrayArg::from_raw_parts(bg_codes.clone(), bg_codes.size() as usize),
            ArrayArg::from_raw_parts(bg_scales.clone(), bg_scales.size() as usize),
            ArrayArg::from_raw_parts(bu_codes.clone(), bu_codes.size() as usize),
            ArrayArg::from_raw_parts(bu_scales.clone(), bu_scales.size() as usize),
            ArrayArg::from_raw_parts(plan.slot.clone(), plan.blocks),
            ArrayArg::from_raw_parts(plan.tile0.clone(), plan.blocks),
            ArrayArg::from_raw_parts(plan.cnt.clone(), plan.blocks),
            ArrayArg::from_raw_parts(out.clone(), m * n),
            gate_cap,
            up_cap,
            k,
            n,
            plan.planes,
            nrep,
        );
    }
    out
}


/// Exact inverse of [`bind`] for one expert: unpacks the packed warp-fragment
/// E4M3 codes of `expert` into row-major `[n * stride, k]` at rows `row * stride + first`.
pub(super) fn unpack_expert(
    packed: &[u8],
    expert: usize,
    n: usize,
    k: usize,
    first: usize,
    stride: usize,
    dst: &mut [u8],
) {
    let per = n * k;
    let exp_packed = &packed[expert * per..(expert + 1) * per];
    assert_eq!(dst.len(), n * stride * k);
    for tile in 0..n / 8 {
        for row in 0..8 {
            let local_row = (tile * 8 + row) * stride + first;
            for block in 0..k / 32 {
                let group = tile * (k / 32) + block;
                let row_dst = &mut dst[(local_row * (k / 32) + block) * 32..][..32];
                for fragment in 0..4 {
                    let src = (group * 4 + fragment) * 64 + row * 8;
                    row_dst[fragment * 8..(fragment + 1) * 8]
                        .copy_from_slice(&exp_packed[src..src + 8]);
                }
            }
        }
    }
}

/// Exact mirror of [`unpack_expert`]: packs row-major `[n * stride, k]` E4M3 codes
/// at rows `row * stride + first` directly into `expert`'s slice of `packed`.
pub(super) fn pack_expert_into(
    src_row_major: &[u8],
    expert: usize,
    n: usize,
    k: usize,
    first: usize,
    stride: usize,
    packed: &mut [u8],
) {
    let per = n * k;
    let exp_packed = &mut packed[expert * per..(expert + 1) * per];
    assert_eq!(src_row_major.len(), n * stride * k);
    for tile in 0..n / 8 {
        for row in 0..8 {
            let local_row = (tile * 8 + row) * stride + first;
            for block in 0..k / 32 {
                let group = tile * (k / 32) + block;
                let row_src = &src_row_major[(local_row * (k / 32) + block) * 32..][..32];
                for fragment in 0..4 {
                    let dst = (group * 4 + fragment) * 64 + row * 8;
                    exp_packed[dst..dst + 8]
                        .copy_from_slice(&row_src[fragment * 8..(fragment + 1) * 8]);
                }
            }
        }
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn copy_u32_kernel(src: &Array<u32>, dst: &mut Array<u32>, n: usize) {
    let p = ABSOLUTE_POS as usize;
    if p < n {
        dst[p] = src[p];
    }
}

/// Device-to-device copy of a 4-byte-aligned handle (zero host bounce).
pub(super) fn copy_handle(client: &Client, src: &Handle) -> Handle {
    let bytes = src.size() as usize;
    assert_eq!(bytes % 4, 0, "copy_handle expects 4-byte aligned size");
    let words = bytes / 4;
    let dst = client.empty(bytes);
    if words > 0 {
        const CUBE: usize = 256;
        let cubes = words.div_ceil(CUBE);
        let gx = cubes.min(65535);
        let gy = cubes.div_ceil(gx);
        unsafe {
            copy_u32_kernel::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                client,
                CubeCount::Static(gx as u32, gy as u32, 1),
                CubeDim::new_1d(CUBE as u32),
                AddressType::from_len(words),
                ArrayArg::from_raw_parts(src.clone(), words),
                ArrayArg::from_raw_parts(dst.clone(), words),
                words,
            );
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mxfp8_instruction_and_toolchain() {
        let mut features = cubecl::features::MatmulFeatures::default();
        assert!(!has_scaled_instruction(&features));
        for other in [
            cubecl::features::ScaledMmaConfig {
                scales_type: e4m3::cube_type(),
                ..scaled_instruction()
            },
            cubecl::features::ScaledMmaConfig {
                scales_factor: 2,
                ..scaled_instruction()
            },
            cubecl::features::ScaledMmaConfig {
                k: 64,
                ..scaled_instruction()
            },
        ] {
            features.scaled_mma.insert(other);
        }
        assert!(!has_scaled_instruction(&features));
        features.scaled_mma.insert(scaled_instruction());
        assert!(has_scaled_instruction(&features));
        assert!(!qualified_toolchain(12, 9, 13000));
        assert!(!qualified_toolchain(13, 1, 13000));
        assert!(qualified_toolchain(13, 0, 13000));
    }

    #[test]
    fn mxfp8_native_activation_edges() {
        use crate::models::inkling::fp4quant::pack_mxfp8;
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        if !native_supported(&client) {
            return;
        }
        let (m, n, k) = (16usize, 32usize, 32usize);
        let mut x = vec![bf16::ZERO; m * k];
        for (row, block) in x.chunks_mut(k).enumerate() {
            if row % 2 == 0 {
                block[0] = bf16::from_f32(480.0);
                block[1] = bf16::from_f32(-1.0 / 512.0);
                block[2] = bf16::from_f32(1.0625);
            } else {
                block[1] = bf16::from_bits(1);
            }
        }
        let x = client.create_from_slice(bf16::as_bytes(&x));
        let packed = pack_mxfp8(&client, &x, m, k);
        let codes = client.read_one(packed.0.clone()).unwrap();
        let scales = client.read_one(packed.1.clone()).unwrap();
        for r in 0..m {
            let (exp, prefix) = if r % 2 == 0 {
                (127, [0x7e, 0x81, 0x38])
            } else {
                (1, [0, 4, 0])
            };
            assert_eq!(scales[r], exp);
            assert_eq!(&codes[r * k..r * k + 3], &prefix);
        }

        // Only the tiny input contributes. An amplified product makes a
        // flushed subnormal observable even after the BF16 store.
        let mut weights = vec![0u8; n * k];
        for row in weights.chunks_mut(k) {
            row[1] = 0x38;
        }
        let p = bind(&client, &weights, &vec![227; n], 1, n, k, 0, 1, true).unwrap();
        let Stack::Mxfp8 { codes, scales, .. } = p.stack else {
            unreachable!()
        };
        let words = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
        let plan = BlockPlanDev {
            slot: words(&[0]),
            tile0: words(&[0]),
            cnt: words(&[1]),
            blocks: 1,
            planes: 1,
            rows_real: m,
        };
        let y = scaled_project(&client, &packed, &codes, &scales, &plan, m, n, k);
        let bytes = client.read_one(y).unwrap();
        for (r, row) in bf16::from_bytes(&bytes).chunks_exact(n).enumerate() {
            let expected = if r % 2 == 0 {
                -2f32.powi(91)
            } else {
                2f32.powi(-33)
            };
            assert!(
                row.iter().all(|v| v.to_f32() == expected),
                "row {r}: {:?}",
                row[0]
            );
        }
    }

    #[test]
    fn packed_projection_native_and_exceptional_scale_fallback() {
        use crate::models::inkling::fp4quant::pack_mxfp8;
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        assert!(
            native_supported(&client),
            "this contract exercises native scaled FP8"
        );
        let (m, n, k, experts) = (48, 64, 64, 3);
        let input = vec![bf16::ONE; m * k];
        let a = client.create_from_slice(bf16::as_bytes(&input));
        let words = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
        // Non-sequential expert slots and a dead group exercise grouped addressing.
        let plan = BlockPlanDev {
            slot: words(&[2, 0, 1, 0]),
            tile0: words(&[0, 1, 2, 0]),
            cnt: words(&[1, 1, 1, 0]),
            blocks: 4,
            planes: 1,
            rows_real: m,
        };
        for native in [true, false] {
            let exps = if native {
                [126u8, 127, 128]
            } else {
                [0u8, 1, 2]
            };
            let scales: Vec<u8> = exps
                .into_iter()
                .flat_map(|e| std::iter::repeat_n(e, n * k / 32))
                .collect();
            let codes = vec![0x38; experts * n * k];
            let p = bind(&client, &codes, &scales, experts, n, k, 0, 1, native).unwrap();
            let Stack::Mxfp8 { codes, scales, .. } = p.stack else {
                unreachable!()
            };
            let out = if native {
                scaled_project(
                    &client,
                    &pack_mxfp8(&client, &a, m, k),
                    &codes,
                    &scales,
                    &plan,
                    m,
                    n,
                    k,
                )
            } else {
                project(&client, &a, &codes, &scales, &plan, m, n, k)
            };
            let bytes = client.read_one(out).unwrap();
            let values: Vec<f32> = if native {
                bf16::from_bytes(&bytes)
                    .iter()
                    .map(|x| x.to_f32())
                    .collect()
            } else {
                f32::from_bytes(&bytes).to_vec()
            };
            for (row, values) in values.chunks_exact(n).enumerate() {
                let expert = [2, 0, 1][row / 16];
                // Constant rows give an analytic dot product, no host matmul.
                let expected = k as f32 * super::super::experts::e8m0_to_f32(exps[expert]);
                assert!(
                    values.iter().all(|&v| v == expected),
                    "native={native} row={row}: {} != {expected}",
                    values[0]
                );
            }
            eprintln!(
                "MXFP8 contract native={native}: {m}x{n}x{k}, {experts} experts, scales={exps:?}"
            );
        }
    }

    #[cube(launch_unchecked)]
    fn edge_probe(src: &Array<u16>, exps: &Array<u8>, out: &mut Array<Vector<bf16, Const<2>>>) {
        let i = ABSOLUTE_POS;
        out[i] = expand(src[i], exps[i]);
    }

    #[test]
    fn mxfp8_device_conversion() {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        if !supported(&client) {
            return;
        }
        use crate::models::inkling::nvfp4::e4m3_to_f32;
        use crate::models::inkling2_loop::experts::e8m0_to_f32;
        let pairs: Vec<u16> = (0..256)
            .flat_map(|_| (0..256u16).map(|x| x | ((255 - x) << 8)))
            .collect();
        let scales: Vec<u8> = (0..256)
            .flat_map(|x| std::iter::repeat_n(x as u8, 256))
            .collect();
        let a = client.create_from_slice(u16::as_bytes(&pairs));
        let s = client.create_from_slice(&scales);
        let out = client.empty(pairs.len() * 4);
        unsafe {
            edge_probe::launch_unchecked::<cubecl::cuda::CudaRuntime>(
                &client,
                CubeCount::Static(256, 1, 1),
                CubeDim::new_1d(256),
                ArrayArg::from_raw_parts(a, pairs.len()),
                ArrayArg::from_raw_parts(s, scales.len()),
                ArrayArg::from_raw_parts(out.clone(), pairs.len() * 2),
            );
        }
        let bytes = client.read_one(out).unwrap();
        for (i, bb) in bytes.chunks_exact(2).enumerate() {
            let got = bf16::from_le_bytes([bb[0], bb[1]]);
            let code = pairs[i / 2].to_le_bytes()[i % 2];
            let want = bf16::from_f32(e4m3_to_f32(code) * e8m0_to_f32(scales[i / 2]));
            assert!(
                want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan()),
                "code {code} exponent {}: {got:?} expected {want:?}",
                scales[i / 2]
            );
        }
    }

    #[test]
    fn unpack_expert_inverts_pack_layout_bit_exact() {
        let experts = 2usize;
        let n = 16usize;
        let k = 64usize;
        let stride = 2usize;
        let raw: Vec<u8> = (0..(experts * n * stride * k))
            .map(|idx| ((idx * 37 + 13) % 126) as u8)
            .collect();
        // Pack gate (first=0, stride=2) and up (first=1, stride=2) using exact bind indexing.
        let pack_cpu = |first: usize| -> Vec<u8> {
            let per = n * k;
            let mut packed = vec![0u8; experts * per];
            for expert in 0..experts {
                let ep = &mut packed[expert * per..(expert + 1) * per];
                for tile in 0..n / 8 {
                    for row in 0..8 {
                        let source_row = (expert * n + tile * 8 + row) * stride + first;
                        for block in 0..k / 32 {
                            let src = &raw[(source_row * (k / 32) + block) * 32..][..32];
                            let group = tile * (k / 32) + block;
                            for (fragment, bytes) in src.chunks_exact(8).enumerate() {
                                let dst = (group * 4 + fragment) * 64 + row * 8;
                                ep[dst..dst + 8].copy_from_slice(bytes);
                            }
                        }
                    }
                }
            }
            packed
        };
        let packed_g = pack_cpu(0);
        let packed_u = pack_cpu(1);
        for expert in 0..experts {
            let mut rebuilt = vec![0u8; n * stride * k];
            unpack_expert(&packed_g, expert, n, k, 0, stride, &mut rebuilt);
            unpack_expert(&packed_u, expert, n, k, 1, stride, &mut rebuilt);
            let want = &raw[expert * n * stride * k..(expert + 1) * n * stride * k];
            assert_eq!(rebuilt.as_slice(), want, "expert {expert} mismatch");
        }
    }
}
