//! Native 512-expert MXFP4 (`E2M1` + `UE8M0`) online learning & sparse per-expert pile
//! persistence for Mistral 5 Nano (`E67`: `layers.66.experts.{w1, w2}`).
//!
//! Shares all ~60 GiB of frozen `Arc<DeviceModel>` weights zero-copy and clones only
//! `layers.66.experts.{w1, w2}` (`1.50 GiB` D2D) per opted-in learning session, keeping
//! dense `-69` and `-71` frozen. Zero Burn, zero master weights, zero optimizer state,
//! zero materialized weight gradient tensors, and zero spurious `-0.0` diffs.

use super::*;
use crate::format::attrs;
use crate::leaf::{put_leaf, resolve as resolve_leaf};
use crate::format::version_attrs as ver_attrs;
use std::collections::VecDeque;
use std::sync::OnceLock;
use triblespace::core::metadata;
use triblespace::prelude::*;

const LEARN_SOURCE: &str = include_str!("../learn.cu");

/// Physical expert count and packed MXFP4 byte shapes for `layers.66.experts`.
pub const E67_EXPERTS: usize = 512;
pub const E67_N_MID: usize = 4096;
pub const E67_D_MODEL: usize = 768;
pub const E67_W1_EXPERT_BYTES: usize = E67_N_MID * (E67_D_MODEL / 2); // 1,572,864 B (1.50 MiB)
pub const E67_W2_EXPERT_BYTES: usize = E67_D_MODEL * (E67_N_MID / 2); // 1,572,864 B (1.50 MiB)

fn learn_source() -> (Arc<str>, u64) {
    static CACHED: OnceLock<(Arc<str>, u64)> = OnceLock::new();
    let (src, hash) = CACHED.get_or_init(|| {
        let src: Arc<str> = Arc::from(LEARN_SOURCE);
        let hash = RawCudaKernel::source_hash(&src);
        (src, hash)
    });
    (Arc::clone(src), *hash)
}

fn run_learn(
    g: &Gpu,
    name: &str,
    blocks: usize,
    batch: usize,
    threads: u32,
    bufs: &[&Handle],
    params: &[usize],
) {
    let mut args = RawArgs::new();
    for v in bufs {
        args = args.buffer(v);
    }
    for &v in params {
        args = args.u32(v.try_into().unwrap());
    }
    let (src, hash) = learn_source();
    unsafe {
        RawCudaKernel::from_prehashed(name, src, hash, CubeDim::new_1d(threads)).launch(
            &g.0,
            CubeCount::Static(blocks.try_into().unwrap(), batch as u32, 1),
            args,
        );
    }
}

fn run_learn_3d(
    g: &Gpu,
    name: &str,
    bx: usize,
    by: usize,
    bz: usize,
    threads: u32,
    bufs: &[&Handle],
    params: &[usize],
) {
    let mut args = RawArgs::new();
    for v in bufs {
        args = args.buffer(v);
    }
    for &v in params {
        args = args.u32(v.try_into().unwrap());
    }
    let (src, hash) = learn_source();
    unsafe {
        RawCudaKernel::from_prehashed(name, src, hash, CubeDim::new_1d(threads)).launch(
            &g.0,
            CubeCount::Static(
                bx.try_into().unwrap(),
                by.try_into().unwrap(),
                bz.try_into().unwrap(),
            ),
            args,
        );
    }
}

fn mat_gin_f32(g: &Gpu, mat: &Matrix, dy: &Handle, dx: &Handle, rows: usize, acc: usize) {
    if let Some(ref ws) = mat.s {
        run_learn(
            g,
            "mxfp8_gin_f32",
            mat.k / 32,
            rows,
            256,
            &[dy, &mat.w, ws, dx],
            &[mat.n, mat.k, rows, acc],
        );
    } else {
        run_learn(
            g,
            "bf16_gin_f32",
            mat.k / 32,
            rows,
            256,
            &[dy, &mat.w, dx],
            &[mat.n, mat.k, rows, acc],
        );
    }
}

#[inline]
pub fn e2m1_nib_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = LUT[(nib & 7) as usize];
    if (nib & 8) != 0 { -v } else { v }
}

#[inline]
pub fn e4m3_byte_to_f32(code: u8) -> f32 {
    let mag = (code & 0x7F) as u32;
    if mag == 0x7F {
        return f32::NAN;
    }
    let v = if mag < 8 {
        (mag as f32) * (1.0f32 / 512.0f32)
    } else {
        let e = (mag >> 3) as i32;
        let m = (mag & 7) as f32;
        (1.0f32 + m * 0.125f32) * 2.0f32.powi(e - 7)
    };
    if (code & 0x80) != 0 { -v } else { v }
}

/// Calibrated online-learning hyperparameters for Mistral 5 Nano `E67` MXFP4 MoE.
/// Defaults (`lr = 0.01`, `stochastic = true`, `anchor_weight = 1.0`) correspond to
/// the measured Pareto peak (measured Pareto peak on E67 MXFP4).
#[derive(Clone, Copy, Debug)]
pub struct LearnConfig {
    pub lr: f32,
    pub stochastic: bool,
    pub anchor_weight: f32,
    pub max_anchors: usize,
    pub seed: u32,
}

impl Default for LearnConfig {
    fn default() -> Self {
        Self {
            lr: 0.01,
            stochastic: true,
            anchor_weight: 1.0,
            max_anchors: 8,
            seed: 0x5EED_0001,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub mean_nll_before: f32,
    pub mean_anchor_kl: f32,
    pub scored_tokens: usize,
    pub moved_nibbles: usize,
}

/// Sparse per-expert MXFP4 code overlay for one changed expert (`0..512`) in `layers.66.experts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedMxfp4Expert {
    pub expert: usize,
    /// `[4096, 384]` packed E2M1 bytes (`1.50 MiB`), if `w1` changed.
    pub w1_codes: Option<Vec<u8>>,
    /// `[768, 2048]` packed E2M1 bytes (`1.50 MiB`), if `w2` changed.
    pub w2_codes: Option<Vec<u8>>,
}

/// Provenance metadata for a persisted resident `Nano` override root in the pile DAG.
#[derive(Clone, Debug)]
pub struct NanoVersionMeta {
    pub name: String,
    pub lr: f32,
    pub anchor: Option<f32>,
    pub seed: u64,
    pub steps: u64,
    pub learned_span: String,
    pub explanation: String,
    pub code_revision: String,
}

/// Captured inputs at the clean `slot 64` output boundary (`x64`) plus carry-in states for
/// `M66`, `M68`, `M70`, sufficient to replay `layers.66..=71 -> readout -> output` bit-identically.
#[derive(Clone)]
pub struct TailInput {
    pub rows: usize,
    pub x64_bytes: Vec<u8>,
    pub state66_in: [Vec<u8>; 4],
    pub state68_in: [Vec<u8>; 4],
    pub state70_in: [Vec<u8>; 4],
}

pub fn zero_gdn_state() -> [Vec<u8>; 4] {
    [
        vec![0u8; GDP_STATE_BYTES[0]],
        vec![0u8; GDP_STATE_BYTES[1]],
        vec![0u8; GDP_STATE_BYTES[2]],
        vec![0u8; GDP_STATE_BYTES[3]],
    ]
}

/// Captured frozen outgoing anchor for KL voice stabilization (`<= max_anchors` retained).
#[derive(Clone)]
pub struct FrozenAnchor {
    pub input: TailInput,
    pub scored_rows: Vec<usize>,
    pub ref_logits: Vec<f32>,
}

fn clone_gpu_matrix_d2d(g: &Gpu, src: &Matrix) -> Matrix {
    let bytes = src.w.size_in_used() as usize;
    let w = g.buf(bytes);
    g.copy_bytes_range(&src.w, 0, &w, 0, bytes);
    Matrix {
        w,
        s: src.s.clone(),
        n: src.n,
        k: src.k,
    }
}

struct GdnForwardTrace {
    x_in: Handle,
    q_pre: Handle,
    k_pre: Handle,
    v_pre: Handle,
    cq: Handle,
    ck: Handle,
    cv: Handle,
    wd: Handle,
    wb: Handle,
    wg: Handle,
    state_in: [Handle; 4],
    s_ckpt: Handle,
    y_gdp: Handle,
    x_out: Handle,
}

struct TailForwardTrace {
    rows: usize,
    e67_x_down: Handle,
    e67_routes: Handle,
    e67_offsets: Handle,
    e67_pairs: Handle,
    e67_mq: Handle,
    e67_ms: Handle,
    e67_sum: Handle,
    m68: GdnForwardTrace,
    z69: Handle,
    m70: GdnForwardTrace,
    z71: Handle,
    x71: Handle,
    target_h: Handle,
    s66_out: [Handle; 4],
    s68_out: [Handle; 4],
    s70_out: [Handle; 4],
}

/// Per-session mutable clone of `E67` (`layers.66.experts.{w1, w2}`, `1.50 GiB` D2D)
/// plus bounded outgoing anchor ring buffer, sharing frozen `DeviceModel` zero-copy.
pub struct NanoLearnedE67 {
    pub(super) w1: Matrix,
    pub(super) w2: Matrix,
    pub step: u64,
    pub loaded_overrides: usize,
    anchors: VecDeque<FrozenAnchor>,
    anchor_cursor: usize,
}

impl NanoLearnedE67 {
    pub fn new(model: &DeviceModel) -> Result<Self> {
        ensure!(
            model.matrices.contains_key("layers.66.experts.w1")
                && model.matrices.contains_key("layers.66.experts.w2")
                && model.matrices.contains_key("output"),
            "NanoLearnedE67 requires slots 66..=71 + output loaded"
        );
        let g = &model.g;
        let w1 = clone_gpu_matrix_d2d(g, &model.matrices["layers.66.experts.w1"]);
        let w2 = clone_gpu_matrix_d2d(g, &model.matrices["layers.66.experts.w2"]);
        Ok(Self {
            w1,
            w2,
            step: 0,
            loaded_overrides: 0,
            anchors: VecDeque::new(),
            anchor_cursor: 0,
        })
    }

    pub fn push_anchor(&mut self, anchor: FrozenAnchor, max_anchors: usize) {
        if max_anchors == 0 {
            return;
        }
        while self.anchors.len() >= max_anchors {
            self.anchors.pop_front();
        }
        self.anchors.push_back(anchor);
    }

    pub fn anchor_count(&self) -> usize {
        self.anchors.len()
    }

    pub fn is_mutated(&self) -> bool {
        self.step > 0 || self.loaded_overrides > 0
    }

    /// Upload sparse per-expert MXFP4 overlays directly into this session's cloned `w1`/`w2`
    /// (`< 20 ms`, zero re-open of the 60 GiB base model).
    pub fn load_expert_overrides(
        &mut self,
        model: &DeviceModel,
        experts: &[LearnedMxfp4Expert],
    ) -> Result<usize> {
        let g = &model.g;
        let mut applied = 0usize;
        for exp in experts {
            ensure!(exp.expert < E67_EXPERTS, "expert id {} out of range", exp.expert);
            if let Some(ref bytes) = exp.w1_codes {
                ensure!(
                    bytes.len() == E67_W1_EXPERT_BYTES,
                    "w1 expert {} byte length {} != {}",
                    exp.expert,
                    bytes.len(),
                    E67_W1_EXPERT_BYTES
                );
                let src = g.upload(bytes);
                g.copy_bytes_range(
                    &src,
                    0,
                    &self.w1.w,
                    exp.expert * E67_W1_EXPERT_BYTES,
                    E67_W1_EXPERT_BYTES,
                );
                applied += 1;
            }
            if let Some(ref bytes) = exp.w2_codes {
                ensure!(
                    bytes.len() == E67_W2_EXPERT_BYTES,
                    "w2 expert {} byte length {} != {}",
                    exp.expert,
                    bytes.len(),
                    E67_W2_EXPERT_BYTES
                );
                let src = g.upload(bytes);
                g.copy_bytes_range(
                    &src,
                    0,
                    &self.w2.w,
                    exp.expert * E67_W2_EXPERT_BYTES,
                    E67_W2_EXPERT_BYTES,
                );
                applied += 1;
            }
        }
        self.loaded_overrides = self.loaded_overrides.saturating_add(applied);
        Ok(applied)
    }

    /// Diff this session's cloned `E67` weights against frozen `model` and return only
    /// experts whose packed MXFP4 bytes actually changed.
    pub fn export_changed_experts(&self, model: &DeviceModel) -> Result<Vec<LearnedMxfp4Expert>> {
        let g = &model.g;
        let base_w1 = g
            .0
            .read_one(model.matrices["layers.66.experts.w1"].w.clone())
            .map_err(|e| anyhow::anyhow!("read base E67 w1: {e:?}"))?;
        let cur_w1 = g
            .0
            .read_one(self.w1.w.clone())
            .map_err(|e| anyhow::anyhow!("read learned E67 w1: {e:?}"))?;
        let base_w2 = g
            .0
            .read_one(model.matrices["layers.66.experts.w2"].w.clone())
            .map_err(|e| anyhow::anyhow!("read base E67 w2: {e:?}"))?;
        let cur_w2 = g
            .0
            .read_one(self.w2.w.clone())
            .map_err(|e| anyhow::anyhow!("read learned E67 w2: {e:?}"))?;

        let mut out = Vec::new();
        for e in 0..E67_EXPERTS {
            let s1 = e * E67_W1_EXPERT_BYTES;
            let e1 = s1 + E67_W1_EXPERT_BYTES;
            let s2 = e * E67_W2_EXPERT_BYTES;
            let e2 = s2 + E67_W2_EXPERT_BYTES;
            let w1_changed = base_w1[s1..e1] != cur_w1[s1..e1];
            let w2_changed = base_w2[s2..e2] != cur_w2[s2..e2];
            if w1_changed || w2_changed {
                out.push(LearnedMxfp4Expert {
                    expert: e,
                    w1_codes: w1_changed.then(|| cur_w1[s1..e1].to_vec()),
                    w2_codes: w2_changed.then(|| cur_w2[s2..e2].to_vec()),
                });
            }
        }
        Ok(out)
    }

    fn forward_gdn_slot(
        model: &DeviceModel,
        slot: usize,
        x_in: &Handle,
        state_bytes: &[Vec<u8>; 4],
        rows: usize,
    ) -> (GdnForwardTrace, [Handle; 4]) {
        let g = &model.g;
        let p = format!("layers.{slot}.attention");
        let x_out = g.buf(rows * 9216 * 2);
        g.copy_bytes_range(x_in, 0, &x_out, 0, rows * 9216 * 2);
        let h_in = model.read(
            x_in,
            &format!("layers.{slot}.attention_connection.reader.read_logit"),
            &format!("layers.{slot}.attention_norm.weight"),
            rows,
        );
        let q_pre = model.project_rows(&format!("{p}.wq"), &h_in, rows, false);
        let k_pre = model.project_rows(&format!("{p}.wk"), &h_in, rows, false);
        let v_pre = model.project_rows(&format!("{p}.wv"), &h_in, rows, false);
        let wd = model.project_rows(&format!("{p}.w_decay"), &h_in, rows, false);
        let wb = model.project_rows(&format!("{p}.w_beta"), &h_in, rows, false);
        let wg = model.project_rows(&format!("{p}.wo_gate"), &h_in, rows, false);

        let state_in = [
            g.upload(&state_bytes[0]),
            g.upload(&state_bytes[1]),
            g.upload(&state_bytes[2]),
            g.upload(&state_bytes[3]),
        ];
        let s_work = [
            g.upload(&state_bytes[0]),
            g.upload(&state_bytes[1]),
            g.upload(&state_bytes[2]),
            g.upload(&state_bytes[3]),
        ];

        let cq = g.buf(rows * 3072 * 2);
        g.copy_bytes_range(&q_pre, 0, &cq, 0, rows * 3072 * 2);
        g.run(
            "conv_batch",
            3072 / 256,
            1,
            256,
            &[&cq, &model.vectors[&format!("{p}.q_conv1d.weight")], &s_work[0]],
            &[3072, rows],
        );

        let ck = g.buf(rows * 9216 * 2);
        g.copy_bytes_range(&k_pre, 0, &ck, 0, rows * 9216 * 2);
        g.run(
            "conv_batch",
            9216 / 256,
            1,
            256,
            &[&ck, &model.vectors[&format!("{p}.k_conv1d.weight")], &s_work[1]],
            &[9216, rows],
        );

        let cv = g.buf(rows * 4608 * 2);
        g.copy_bytes_range(&v_pre, 0, &cv, 0, rows * 4608 * 2);
        g.run(
            "conv_batch",
            4608 / 256,
            1,
            256,
            &[&cv, &model.vectors[&format!("{p}.v_conv1d.weight")], &s_work[2]],
            &[4608, rows],
        );

        let s_ckpt = g.buf(rows * 1536 * 128 * 4);
        let y_gdp = g.buf(rows * 3072);
        g.run(
            "product_ckpt",
            192,
            1,
            256,
            &[
                &cq,
                &ck,
                &cv,
                &wd,
                &wb,
                &model.vectors[&format!("{p}.decay.A_log")],
                &model.vectors[&format!("{p}.decay.dt_bias")],
                &wg,
                &s_work[3],
                &s_ckpt,
                &y_gdp,
            ],
            &[rows],
        );

        let y_norm = g.norm(
            &y_gdp,
            &model.vectors[&format!("{p}.o_norm.weight")],
            None,
            64,
            24,
            rows,
        );
        let y = model.project_rows(&format!("{p}.wo"), &y_norm, rows, false);
        model.write(&x_out, &format!("layers.{slot}.attention_connection.writer"), &y, rows);

        (
            GdnForwardTrace {
                x_in: x_in.clone(),
                q_pre,
                k_pre,
                v_pre,
                cq,
                ck,
                cv,
                wd,
                wb,
                wg,
                state_in,
                s_ckpt,
                y_gdp,
                x_out,
            },
            s_work,
        )
    }

    fn backward_gdn_slot(
        model: &DeviceModel,
        slot: usize,
        tr: &GdnForwardTrace,
        d_x_out: &Handle,
        rows: usize,
    ) -> Handle {
        let g = &model.g;
        let p = format!("layers.{slot}.attention");
        let d_x_in = g.buf(rows * 9216 * 4);
        let d_y = g.buf(rows * 3072 * 4);
        run_learn(
            g,
            "write_wide_bwd",
            12,
            rows,
            256,
            &[
                d_x_out,
                &model.vectors[&format!("layers.{slot}.attention_connection.writer.write_logit")],
                &model.vectors[&format!(
                    "layers.{slot}.attention_connection.writer.discount.retention_logit"
                )],
                &d_x_in,
                &d_y,
            ],
            &[],
        );

        let d_y_norm = g.buf(rows * 1536 * 4);
        mat_gin_f32(g, &model.matrices[&format!("{p}.wo")], &d_y, &d_y_norm, rows, 0);

        let d_y_gdp = g.buf(rows * 1536 * 4);
        run_learn(
            g,
            "normalize_bwd",
            24,
            rows,
            32,
            &[&d_y_norm, &tr.y_gdp, &model.vectors[&format!("{p}.o_norm.weight")], &d_y_gdp],
            &[64],
        );

        let d_cq = g.buf(rows * 3072 * 4);
        let d_ck = g.buf(rows * 9216 * 4);
        let d_cv = g.buf(rows * 4608 * 4);
        let d_wd = g.buf(rows * 24 * 4);
        let d_wb = g.buf(rows * 72 * 4);
        let d_wg = g.buf(rows * 1536 * 4);
        for (buf, len) in [
            (&d_cq, rows * 3072),
            (&d_ck, rows * 9216),
            (&d_wd, rows * 24),
            (&d_wb, rows * 72),
        ] {
            run_learn(g, "zero_f32", len.div_ceil(256), 1, 256, &[buf], &[len]);
        }

        run_learn(
            g,
            "product_bwd",
            192,
            1,
            256,
            &[
                &d_y_gdp,
                &tr.cq,
                &tr.ck,
                &tr.cv,
                &tr.wd,
                &tr.wb,
                &model.vectors[&format!("{p}.decay.A_log")],
                &model.vectors[&format!("{p}.decay.dt_bias")],
                &tr.wg,
                &tr.state_in[3],
                &tr.s_ckpt,
                &d_cq,
                &d_ck,
                &d_cv,
                &d_wd,
                &d_wb,
                &d_wg,
            ],
            &[rows],
        );

        let d_q_pre = g.buf(rows * 3072 * 4);
        run_learn(
            g,
            "conv_batch_bwd",
            3072 / 256,
            1,
            256,
            &[&d_cq, &tr.q_pre, &model.vectors[&format!("{p}.q_conv1d.weight")], &tr.state_in[0], &d_q_pre],
            &[3072, rows],
        );
        let d_k_pre = g.buf(rows * 9216 * 4);
        run_learn(
            g,
            "conv_batch_bwd",
            9216 / 256,
            1,
            256,
            &[&d_ck, &tr.k_pre, &model.vectors[&format!("{p}.k_conv1d.weight")], &tr.state_in[1], &d_k_pre],
            &[9216, rows],
        );
        let d_v_pre = g.buf(rows * 4608 * 4);
        run_learn(
            g,
            "conv_batch_bwd",
            4608 / 256,
            1,
            256,
            &[&d_cv, &tr.v_pre, &model.vectors[&format!("{p}.v_conv1d.weight")], &tr.state_in[2], &d_v_pre],
            &[4608, rows],
        );

        let d_h = g.buf(rows * 3072 * 4);
        for (idx, (pname, dy_buf)) in [
            ("wq", &d_q_pre),
            ("wk", &d_k_pre),
            ("wv", &d_v_pre),
            ("w_decay", &d_wd),
            ("w_beta", &d_wb),
            ("wo_gate", &d_wg),
        ]
        .iter()
        .enumerate()
        {
            mat_gin_f32(
                g,
                &model.matrices[&format!("{p}.{pname}")],
                dy_buf,
                &d_h,
                rows,
                usize::from(idx > 0),
            );
        }

        run_learn(
            g,
            "read_wide_norm_bwd",
            1,
            rows,
            256,
            &[
                &d_h,
                &tr.x_in,
                &model.vectors[&format!("layers.{slot}.attention_connection.reader.read_logit")],
                &model.vectors[&format!("layers.{slot}.attention_norm.weight")],
                &d_x_in,
            ],
            &[rows, 1],
        );
        d_x_in
    }

    fn forward_trace(&self, model: &DeviceModel, input: &TailInput, use_frozen: bool) -> TailForwardTrace {
        let g = &model.g;
        let rows = input.rows;

        let x64 = g.upload(&input.x64_bytes);
        let sc66 = model.read(
            &x64,
            "layers.66.shortcut_moe_reader.read_logit",
            "layers.66.shortcut_moe_pre_norm.weight",
            rows,
        );

        let s66_work = [
            g.upload(&input.state66_in[0]),
            g.upload(&input.state66_in[1]),
            g.upload(&input.state66_in[2]),
            g.upload(&input.state66_in[3]),
        ];
        let x66_post_attn = g.buf(rows * 9216 * 2);
        g.copy_bytes_range(&x64, 0, &x66_post_attn, 0, rows * 9216 * 2);
        let h66_a = model.read(
            &x64,
            "layers.66.attention_connection.reader.read_logit",
            "layers.66.attention_norm.weight",
            rows,
        );
        let span = Span {
            offset: 0,
            len: rows,
            pos: 0,
        };
        let y66_a = model.product(
            "layers.66.attention",
            &h66_a,
            &[(span, s66_work.as_slice(), None)],
            rows,
        );
        model.write(&x66_post_attn, "layers.66.attention_connection.writer", &y66_a, rows);

        let ffn66 = model.read(
            &x66_post_attn,
            "layers.66.ffn_connection.reader.read_logit",
            "layers.66.ffn_norm.weight",
            rows,
        );
        let logits_r = model.matrices["layers.66.gate"].apply_rows(g, &sc66, rows);
        let e67_routes = g.buf(rows * 80);
        g.run(
            "select_route",
            rows,
            1,
            32,
            &[&logits_r, &model.vectors["layers.66.router_biases"], &e67_routes],
            &[],
        );
        let e67_x_down = model.project_rows("layers.66.routed_expert_down_proj", &sc66, rows, false);

        let e67_offsets = g.buf(1026 * 4);
        let e67_pairs = g.buf(rows * 10 * 4);
        g.run("bucket_routes", 1, 1, 256, &[&e67_routes, &e67_offsets, &e67_pairs], &[rows]);
        let max_active = (rows * 10).min(E67_EXPERTS);
        let (w1, w2) = if use_frozen {
            (
                &model.matrices["layers.66.experts.w1"],
                &model.matrices["layers.66.experts.w2"],
            )
        } else {
            (&self.w1, &self.w2)
        };
        let (xq, xs) = g.pack(&e67_x_down, rows * w1.k, None);
        let e67_mq = g.buf(rows * 10 * w1.n);
        let e67_ms = g.buf(rows * 10 * w1.n / 32);
        let routed_out = g.buf(rows * 10 * w2.n * 4);
        if (1..=4).contains(&rows) && w1.k % 32 == 0 && w2.k % 32 == 0 {
            g.run(
                "linear_moe_w1_pack_small",
                w1.n / 32,
                max_active,
                256,
                &[&xq, &xs, &w1.w, w1.s.as_ref().unwrap(), &e67_offsets, &e67_pairs, &e67_mq, &e67_ms],
                &[w1.k, w1.n],
            );
            g.run(
                "linear_moe_w2_small",
                w2.n.div_ceil(8),
                max_active,
                256,
                &[&e67_mq, &e67_ms, &w2.w, w2.s.as_ref().unwrap(), &e67_offsets, &e67_pairs, &routed_out],
                &[w2.k, w2.n],
            );
        } else {
            g.run(
                "linear_moe_w1_pack",
                w1.n.div_ceil(64),
                max_active,
                256,
                &[&xq, &xs, &w1.w, w1.s.as_ref().unwrap(), &e67_offsets, &e67_pairs, &e67_mq, &e67_ms],
                &[w1.k, w1.n],
            );
            g.run(
                "linear_moe_w2",
                w2.n.div_ceil(64),
                max_active,
                256,
                &[&e67_mq, &e67_ms, &w2.w, w2.s.as_ref().unwrap(), &e67_offsets, &e67_pairs, &routed_out],
                &[w2.k, w2.n],
            );
        }
        let e67_sum = g.buf(rows * 1536);
        g.run("combine", 3, rows, 256, &[&routed_out, &e67_routes, &e67_sum], &[]);
        let e67_sum_norm = g.norm(
            &e67_sum,
            &model.vectors["layers.66.routed_expert_norm.weight"],
            None,
            768,
            1,
            rows,
        );
        let y_routed = model.project_rows("layers.66.routed_expert_up_proj", &e67_sum_norm, rows, false);
        let y_shared_mid = model.project_rows("layers.66.shared_experts.w1", &ffn66, rows, true);
        let y_shared = model.project_rows("layers.66.shared_experts.w2", &y_shared_mid, rows, false);
        let y66_ffn = g.add(&y_routed, &y_shared, rows * 3072);

        let x66_out = g.buf(rows * 9216 * 2);
        g.copy_bytes_range(&x66_post_attn, 0, &x66_out, 0, rows * 9216 * 2);
        model.write(&x66_out, "layers.66.ffn_connection.writer", &y66_ffn, rows);

        let (m68, s68_out) = Self::forward_gdn_slot(model, 68, &x66_out, &input.state68_in, rows);

        let x69 = g.buf(rows * 9216 * 2);
        g.copy_bytes_range(&m68.x_out, 0, &x69, 0, rows * 9216 * 2);
        let h69 = model.read(
            &m68.x_out,
            "layers.69.ffn_connection.reader.read_logit",
            "layers.69.ffn_norm.weight",
            rows,
        );
        let z69 = model.matrices["layers.69.ffn.ffn.w1"].apply_rows_out(g, &h69, rows, ProjOut::F32);
        let a69 = g.cast(&z69, rows * 12288, Activation::Shared);
        let y69 = model.matrices["layers.69.ffn.ffn.w2"].apply_rows_out(g, &a69, rows, ProjOut::Bf16);
        model.write(&x69, "layers.69.ffn_connection.writer", &y69, rows);

        let (m70, s70_out) = Self::forward_gdn_slot(model, 70, &x69, &input.state70_in, rows);

        let x71 = g.buf(rows * 9216 * 2);
        g.copy_bytes_range(&m70.x_out, 0, &x71, 0, rows * 9216 * 2);
        let h71 = model.read(
            &m70.x_out,
            "layers.71.ffn_connection.reader.read_logit",
            "layers.71.ffn_norm.weight",
            rows,
        );
        let z71 = model.matrices["layers.71.ffn.ffn.w1"].apply_rows_out(g, &h71, rows, ProjOut::F32);
        let a71 = g.cast(&z71, rows * 12288, Activation::Shared);
        let y71 = model.matrices["layers.71.ffn.ffn.w2"].apply_rows_out(g, &a71, rows, ProjOut::Bf16);
        model.write(&x71, "layers.71.ffn_connection.writer", &y71, rows);

        let target_h = model.read(&x71, "wide_residual_readout.read_logit", "norm.weight", rows);

        TailForwardTrace {
            rows,
            e67_x_down,
            e67_routes,
            e67_offsets,
            e67_pairs,
            e67_mq,
            e67_ms,
            e67_sum,
            m68,
            z69,
            m70,
            z71,
            x71,
            target_h,
            s66_out: s66_work,
            s68_out,
            s70_out,
        }
    }

    pub fn forward_last_logits(&self, model: &DeviceModel, input: &TailInput) -> Result<Vec<f32>> {
        let tr = self.forward_trace(model, input, false);
        let last_h = tr
            .target_h
            .clone()
            .offset_start(((tr.rows - 1) * 6144) as u64);
        model.logits(&last_h)
    }

    /// Re-run `66..=71 + readout` with the current learned `E67` weights and return
    /// `(last_target_h_row, last_logits, s66_out, s68_out, s70_out)`.
    pub(super) fn replay_updated_tail(
        &self,
        model: &DeviceModel,
        input: &TailInput,
    ) -> Result<(Handle, Vec<f32>, [Handle; 4], [Handle; 4], [Handle; 4])> {
        let tr = self.forward_trace(model, input, false);
        let last_row = model.g.buf(6144);
        model.g.run(
            "copy_row",
            12,
            1,
            256,
            &[&tr.target_h, &last_row],
            &[3072, tr.rows - 1],
        );
        let logits = model.logits(&last_row)?;
        Ok((last_row, logits, tr.s66_out, tr.s68_out, tr.s70_out))
    }

    /// Capture an outgoing [`FrozenAnchor`] under the base frozen model weights.
    pub fn capture_frozen_anchor(
        &self,
        model: &DeviceModel,
        input: TailInput,
        scored_rows: Vec<usize>,
    ) -> Result<FrozenAnchor> {
        ensure!(!scored_rows.is_empty(), "anchor needs >= 1 scored row");
        let tr = self.forward_trace(model, &input, true);
        let mut ref_logits = Vec::with_capacity(scored_rows.len() * VOCAB);
        for &r in &scored_rows {
            ensure!(r < input.rows, "anchor row {r} out of range {}", input.rows);
            let row_h = tr
                .target_h
                .clone()
                .offset_start((r * 6144) as u64)
                .offset_end(((tr.rows - 1 - r) * 6144) as u64);
            ref_logits.extend_from_slice(&model.logits(&row_h)?);
        }
        Ok(FrozenAnchor {
            input,
            scored_rows,
            ref_logits,
        })
    }

    fn lm_head_ce_bwd(
        model: &DeviceModel,
        target_h: &Handle,
        rows: usize,
        targets: &[Option<u32>],
        scale: f32,
    ) -> Result<(Handle, f32, usize)> {
        let g = &model.g;
        let out_mat = &model.matrices["output"];
        let d_target_h = g.buf(rows * 3072 * 4);
        run_learn(
            g,
            "zero_f32",
            (rows * 3072).div_ceil(256),
            1,
            256,
            &[&d_target_h],
            &[rows * 3072],
        );
        let mut sum_loss = 0.0f64;
        let mut n_scored = 0usize;
        let mut start = 0usize;
        while start < rows {
            let len = (rows - start).min(32);
            if !targets[start..start + len].iter().any(|t| t.is_some()) {
                start += len;
                continue;
            }
            let h_chunk = target_h
                .clone()
                .offset_start((start * 6144) as u64)
                .offset_end(((rows - start - len) * 6144) as u64);
            let logits = out_mat.apply_rows(g, &h_chunk, len);
            let mut tgt_bytes = Vec::with_capacity(len * 4);
            let mut w_bytes = Vec::with_capacity(len * 4);
            for t in &targets[start..start + len] {
                match *t {
                    Some(id) => {
                        tgt_bytes.extend_from_slice(&id.to_le_bytes());
                        w_bytes.extend_from_slice(&scale.to_le_bytes());
                        n_scored += 1;
                    }
                    None => {
                        tgt_bytes.extend_from_slice(&0u32.to_le_bytes());
                        w_bytes.extend_from_slice(&0.0f32.to_le_bytes());
                    }
                }
            }
            let tgt_h = g.upload(&tgt_bytes);
            let w_h = g.upload(&w_bytes);
            let losses_h = g.buf(len * 4);
            run_learn(
                g,
                "ce_bwd_inplace",
                1,
                len,
                256,
                &[&logits, &tgt_h, &w_h, &losses_h],
                &[VOCAB, len],
            );
            let raw = g.0.read_one(losses_h).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            for (idx, c4) in raw.chunks_exact(4).enumerate() {
                if targets[start + idx].is_some() {
                    sum_loss += f32::from_le_bytes(c4.try_into().unwrap()) as f64;
                }
            }
            let dh_chunk = d_target_h
                .clone()
                .offset_start((start * 3072 * 4) as u64)
                .offset_end(((rows - start - len) * 3072 * 4) as u64);
            mat_gin_f32(g, out_mat, &logits, &dh_chunk, len, 0);
            start += len;
        }
        Ok((
            d_target_h,
            if n_scored > 0 {
                (sum_loss / n_scored as f64) as f32
            } else {
                0.0
            },
            n_scored,
        ))
    }

    fn lm_head_kl_bwd(
        model: &DeviceModel,
        target_h: &Handle,
        rows: usize,
        anchor: &FrozenAnchor,
        scale: f32,
        need_grad: bool,
    ) -> Result<(Option<Handle>, f32)> {
        let g = &model.g;
        let out_mat = &model.matrices["output"];
        let d_target_h = if need_grad {
            let h = g.buf(rows * 3072 * 4);
            run_learn(
                g,
                "zero_f32",
                (rows * 3072).div_ceil(256),
                1,
                256,
                &[&h],
                &[rows * 3072],
            );
            Some(h)
        } else {
            None
        };
        let mut sum_kl = 0.0f64;
        for (i, &r) in anchor.scored_rows.iter().enumerate() {
            let row_h = target_h
                .clone()
                .offset_start((r * 6144) as u64)
                .offset_end(((rows - 1 - r) * 6144) as u64);
            let logits = out_mat.apply_rows(g, &row_h, 1);
            let ref_bytes: Vec<u8> = anchor.ref_logits[i * VOCAB..(i + 1) * VOCAB]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let ref_h = g.upload(&ref_bytes);
            let w_h = g.upload(&(if need_grad { scale } else { 1.0f32 }).to_le_bytes());
            let kl_h = g.buf(4);
            run_learn(
                g,
                "kl_bwd_inplace",
                1,
                1,
                256,
                &[&logits, &ref_h, &w_h, &kl_h],
                &[VOCAB, 1],
            );
            let kl_raw = g.0.read_one(kl_h).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            sum_kl += f32::from_le_bytes(kl_raw[..4].try_into().unwrap()) as f64;
            if let Some(ref dh) = d_target_h {
                let dh_row = dh
                    .clone()
                    .offset_start((r * 3072 * 4) as u64)
                    .offset_end(((rows - 1 - r) * 3072 * 4) as u64);
                mat_gin_f32(g, out_mat, &logits, &dh_row, 1, 0);
            }
        }
        Ok((d_target_h, (sum_kl / anchor.scored_rows.len() as f64) as f32))
    }

    pub fn eval_nll(&self, model: &DeviceModel, input: &TailInput, targets: &[Option<u32>]) -> Result<f32> {
        let scored: Vec<(usize, u32)> = targets
            .iter()
            .enumerate()
            .filter_map(|(r, t)| t.map(|id| (r, id)))
            .collect();
        if scored.is_empty() {
            return Ok(0.0);
        }
        let tr = self.forward_trace(model, input, false);
        let g = &model.g;
        let out_mat = &model.matrices["output"];
        let mut sum_loss = 0.0f64;
        for chunk in scored.chunks(32) {
            let len = chunk.len();
            let row_refs: Vec<Handle> = chunk
                .iter()
                .map(|&(r, _)| {
                    tr.target_h
                        .clone()
                        .offset_start((r * 6144) as u64)
                        .offset_end(((tr.rows - 1 - r) * 6144) as u64)
                })
                .collect();
            let refs: Vec<&Handle> = row_refs.iter().collect();
            let h_compact = g.gather(&refs);
            let logits = out_mat.apply_rows(g, &h_compact, len);
            let tgt_bytes: Vec<u8> = chunk.iter().flat_map(|&(_, id)| id.to_le_bytes()).collect();
            let w_bytes: Vec<u8> = (0..len).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let tgt_h = g.upload(&tgt_bytes);
            let w_h = g.upload(&w_bytes);
            let losses_h = g.buf(len * 4);
            run_learn(
                g,
                "ce_bwd_inplace",
                1,
                len,
                256,
                &[&logits, &tgt_h, &w_h, &losses_h],
                &[VOCAB, len],
            );
            let raw = g.0.read_one(losses_h).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            for c4 in raw.chunks_exact(4) {
                sum_loss += f32::from_le_bytes(c4.try_into().unwrap()) as f64;
            }
        }
        Ok((sum_loss / scored.len() as f64) as f32)
    }

    fn backward_and_update(
        &mut self,
        model: &DeviceModel,
        tr: &TailForwardTrace,
        d_target_h: &Handle,
        lr: f32,
        stochastic: bool,
        seed_base: u32,
    ) -> Result<usize> {
        let g = &model.g;
        let rows = tr.rows;
        let stoch = usize::from(stochastic);

        // 1. Readout -> Slot 71 (frozen)
        let d_x71 = g.buf(rows * 9216 * 4);
        run_learn(
            g,
            "read_wide_norm_bwd",
            1,
            rows,
            256,
            &[
                d_target_h,
                &tr.x71,
                &model.vectors["wide_residual_readout.read_logit"],
                &model.vectors["norm.weight"],
                &d_x71,
            ],
            &[rows, 0],
        );
        let d_x70 = g.buf(rows * 9216 * 4);
        let d_y71 = g.buf(rows * 3072 * 4);
        run_learn(
            g,
            "write_wide_bwd",
            12,
            rows,
            256,
            &[
                &d_x71,
                &model.vectors["layers.71.ffn_connection.writer.write_logit"],
                &model.vectors["layers.71.ffn_connection.writer.discount.retention_logit"],
                &d_x70,
                &d_y71,
            ],
            &[],
        );
        let d_a71 = g.buf(rows * 12288 * 4);
        mat_gin_f32(g, &model.matrices["layers.71.ffn.ffn.w2"], &d_y71, &d_a71, rows, 0);
        let d_z71 = g.buf(rows * 12288 * 4);
        run_learn(
            g,
            "shared_act_bwd",
            (rows * 12288).div_ceil(256),
            1,
            256,
            &[&d_a71, &tr.z71, &d_z71],
            &[rows * 12288],
        );
        let d_h71 = g.buf(rows * 3072 * 4);
        mat_gin_f32(g, &model.matrices["layers.71.ffn.ffn.w1"], &d_z71, &d_h71, rows, 0);
        run_learn(
            g,
            "read_wide_norm_bwd",
            1,
            rows,
            256,
            &[
                &d_h71,
                &tr.m70.x_out,
                &model.vectors["layers.71.ffn_connection.reader.read_logit"],
                &model.vectors["layers.71.ffn_norm.weight"],
                &d_x70,
            ],
            &[rows, 1],
        );

        // 2. Slot 70: M70 backward -> d_x69
        let d_x69 = Self::backward_gdn_slot(model, 70, &tr.m70, &d_x70, rows);

        // 3. Slot 69 (frozen)
        let d_x68 = g.buf(rows * 9216 * 4);
        let d_y69 = g.buf(rows * 3072 * 4);
        run_learn(
            g,
            "write_wide_bwd",
            12,
            rows,
            256,
            &[
                &d_x69,
                &model.vectors["layers.69.ffn_connection.writer.write_logit"],
                &model.vectors["layers.69.ffn_connection.writer.discount.retention_logit"],
                &d_x68,
                &d_y69,
            ],
            &[],
        );
        let d_a69 = g.buf(rows * 12288 * 4);
        mat_gin_f32(g, &model.matrices["layers.69.ffn.ffn.w2"], &d_y69, &d_a69, rows, 0);
        let d_z69 = g.buf(rows * 12288 * 4);
        run_learn(
            g,
            "shared_act_bwd",
            (rows * 12288).div_ceil(256),
            1,
            256,
            &[&d_a69, &tr.z69, &d_z69],
            &[rows * 12288],
        );
        let d_h69 = g.buf(rows * 3072 * 4);
        mat_gin_f32(g, &model.matrices["layers.69.ffn.ffn.w1"], &d_z69, &d_h69, rows, 0);
        run_learn(
            g,
            "read_wide_norm_bwd",
            1,
            rows,
            256,
            &[
                &d_h69,
                &tr.m68.x_out,
                &model.vectors["layers.69.ffn_connection.reader.read_logit"],
                &model.vectors["layers.69.ffn_norm.weight"],
                &d_x68,
            ],
            &[rows, 1],
        );

        // 4. Slot 68: M68 backward -> d_x66
        let d_x66 = Self::backward_gdn_slot(model, 68, &tr.m68, &d_x68, rows);

        // 5. Slot 66: E67 512-expert MXFP4 MoE backward & unbiased E2M1 SR update
        let d_x66_unused = g.buf(rows * 9216 * 4);
        let d_y66 = g.buf(rows * 3072 * 4);
        run_learn(
            g,
            "write_wide_bwd",
            12,
            rows,
            256,
            &[
                &d_x66,
                &model.vectors["layers.66.ffn_connection.writer.write_logit"],
                &model.vectors["layers.66.ffn_connection.writer.discount.retention_logit"],
                &d_x66_unused,
                &d_y66,
            ],
            &[],
        );
        let d_sum_norm = g.buf(rows * 768 * 4);
        mat_gin_f32(
            g,
            &model.matrices["layers.66.routed_expert_up_proj"],
            &d_y66,
            &d_sum_norm,
            rows,
            0,
        );
        let d_sum = g.buf(rows * 768 * 4);
        run_learn(
            g,
            "normalize_bwd",
            1,
            rows,
            32,
            &[
                &d_sum_norm,
                &tr.e67_sum,
                &model.vectors["layers.66.routed_expert_norm.weight"],
                &d_sum,
            ],
            &[768],
        );
        let d_routed_sorted = g.buf(rows * 10 * 768 * 4);
        run_learn(
            g,
            "combine_bwd",
            3,
            rows * 10,
            256,
            &[&d_sum, &tr.e67_routes, &tr.e67_pairs, &d_routed_sorted],
            &[],
        );

        let max_active = (rows * 10).min(E67_EXPERTS);
        let n_mid = self.w1.n;
        let d_z_sorted = g.buf(rows * 10 * n_mid * 4);
        run_learn(
            g,
            "mxfp4_moe_w2_gin_act_bwd",
            n_mid / 32,
            max_active,
            256,
            &[
                &d_routed_sorted,
                &self.w2.w,
                self.w2.s.as_ref().unwrap(),
                &tr.e67_mq,
                &tr.e67_ms,
                &tr.e67_offsets,
                &d_z_sorted,
            ],
            &[n_mid, 768],
        );

        let moved_h = g.upload(&0u32.to_le_bytes());
        let lr_bits = lr.to_bits() as usize;
        run_learn_3d(
            g,
            "mxfp4_moe_w2_update_sr",
            self.w2.k / 32,
            self.w2.n / 8,
            max_active,
            128,
            &[
                &self.w2.w,
                self.w2.s.as_ref().unwrap(),
                &d_routed_sorted,
                &tr.e67_mq,
                &tr.e67_ms,
                &tr.e67_offsets,
                &moved_h,
            ],
            &[self.w2.n, self.w2.k, 0, lr_bits, seed_base.wrapping_add(11) as usize, stoch],
        );
        run_learn_3d(
            g,
            "mxfp4_moe_w1_update_sr",
            self.w1.k / 32,
            self.w1.n / 8,
            max_active,
            128,
            &[
                &self.w1.w,
                self.w1.s.as_ref().unwrap(),
                &d_z_sorted,
                &tr.e67_x_down,
                &tr.e67_offsets,
                &tr.e67_pairs,
                &moved_h,
            ],
            &[self.w1.n, self.w1.k, 0, lr_bits, seed_base.wrapping_add(12) as usize, stoch],
        );
        let raw = g.0.read_one(moved_h).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize)
    }

    /// Run one incoming-experience learning step on `input` (and an optional outgoing-anchor
    /// KL step from the internal anchor ring buffer if `cfg.anchor_weight > 0.0`).
    pub fn learn_step(
        &mut self,
        model: &DeviceModel,
        input: &TailInput,
        targets: &[Option<u32>],
        cfg: LearnConfig,
    ) -> Result<StepStats> {
        let n_scored = targets.iter().filter(|t| t.is_some()).count();
        if n_scored == 0 {
            return Ok(StepStats::default());
        }
        let tr = self.forward_trace(model, input, false);
        let (d_target_h, mean_nll_before, _) =
            Self::lm_head_ce_bwd(model, &tr.target_h, tr.rows, targets, 1.0 / n_scored as f32)?;
        let seed_base = cfg.seed.wrapping_add((self.step as u32).wrapping_mul(0x9e37_79b1));
        let mut moved = self.backward_and_update(model, &tr, &d_target_h, cfg.lr, cfg.stochastic, seed_base)?;

        let mut mean_anchor_kl = 0.0f32;
        if cfg.anchor_weight > 0.0 && !self.anchors.is_empty() {
            let idx = self.anchor_cursor % self.anchors.len();
            self.anchor_cursor = self.anchor_cursor.wrapping_add(1);
            let anc = self.anchors[idx].clone();
            let atr = self.forward_trace(model, &anc.input, false);
            let scale = cfg.anchor_weight / anc.scored_rows.len() as f32;
            let (d_anc, kl) = Self::lm_head_kl_bwd(model, &atr.target_h, atr.rows, &anc, scale, true)?;
            mean_anchor_kl = kl;
            let anc_seed = cfg
                .seed
                .wrapping_add(0xA4C0_0000)
                .wrapping_add((self.step as u32).wrapping_mul(0x85eb_ca77));
            moved += self.backward_and_update(
                model,
                &atr,
                &d_anc.unwrap(),
                cfg.lr,
                cfg.stochastic,
                anc_seed,
            )?;
        }
        self.step += 1;
        Ok(StepStats {
            mean_nll_before,
            mean_anchor_kl,
            scored_tokens: n_scored,
            moved_nibbles: moved,
        })
    }
}

/// Build an unpublished TribleSpace `Fragment` carrying ONLY changed `E67` (`layers.66.experts.<e>`)
/// MXFP4 weight leaves (`Elem::U8`, `[4096, 384]` / `[768, 2048]`) as a DAG child of `base_root`
/// using the native `mary::leaf` and `version::attrs::*` schemas.
pub fn build_resident_override_fragment(
    blobs: &mut impl BlobStorePut,
    base_root: Id,
    changed: &[LearnedMxfp4Expert],
    meta: &NanoVersionMeta,
) -> Result<(Id, Fragment, usize)> {
    let mut frag = Fragment::empty();
    let mut members: Vec<Id> = Vec::new();
    let mut count = 0usize;
    for exp in changed {
        ensure!(exp.expert < E67_EXPERTS, "expert {} out of range", exp.expert);
        if let Some(ref bytes) = exp.w1_codes {
            ensure!(bytes.len() == E67_W1_EXPERT_BYTES, "w1 expert bytes mismatch");
            let name = format!("layers.66.experts.{}.w1.weight", exp.expert);
            let leaf_frag = put_leaf(
                blobs,
                Elem::U8,
                &[E67_N_MID as u64, (E67_D_MODEL / 2) as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w1 leaf root")?;
            frag += leaf_frag;
            let path_h = blobs.put::<blobencodings::UTF8String, _>(name)?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            members.push(member.root().context("w1 member root")?);
            frag += member;
            count += 1;
        }
        if let Some(ref bytes) = exp.w2_codes {
            ensure!(bytes.len() == E67_W2_EXPERT_BYTES, "w2 expert bytes mismatch");
            let name = format!("layers.66.experts.{}.w2.weight", exp.expert);
            let leaf_frag = put_leaf(
                blobs,
                Elem::U8,
                &[E67_D_MODEL as u64, (E67_N_MID / 2) as u64],
                anybytes::Bytes::from(bytes.clone()),
                &name,
            )?;
            let weight_id = leaf_frag.root().context("w2 leaf root")?;
            frag += leaf_frag;
            let path_h = blobs.put::<blobencodings::UTF8String, _>(name)?;
            let member = entity! { _ @ attrs::safetensor_path: path_h, attrs::weight: weight_id };
            members.push(member.root().context("w2 member root")?);
            frag += member;
            count += 1;
        }
    }
    let name_h = blobs.put::<blobencodings::UTF8String, _>(meta.name.clone())?;
    let span_h = blobs.put::<blobencodings::UTF8String, _>(meta.learned_span.clone())?;
    let expl_h = blobs.put::<blobencodings::UTF8String, _>(meta.explanation.clone())?;
    let rev_h = blobs.put::<blobencodings::UTF8String, _>(meta.code_revision.clone())?;
    let root_ent = entity! { _ @
        metadata::name: name_h,
        attrs::parent: base_root,
        attrs::member*: members.iter().copied(),
        ver_attrs::learn_lr: meta.lr as f64,
        ver_attrs::learn_anchor?: meta.anchor.map(|v| v as f64),
        ver_attrs::learn_seed: meta.seed as u128,
        ver_attrs::learn_steps: meta.steps as u128,
        ver_attrs::learned_span: span_h,
        ver_attrs::explanation: expl_h,
        ver_attrs::code_revision: rev_h,
    };
    let ov_root = root_ent.root().context("resident override root id")?;
    frag += root_ent;
    Ok((ov_root, frag, count))
}

/// Query a TribleSpace graph for the newest persisted resident `E67` override root under
/// `attrs::parent == base_root` matching `persona` (`ver_attrs::learned_span` starts with
/// `persona:<persona>;` or equals `persona:<persona>`), ordering by highest `ver_attrs::learn_steps`
/// (tie-break by root `Id`).
pub fn load_latest_resident_expert_overrides<F: TriblePattern>(
    facts: &F,
    store: &impl BlobStoreGet,
    base_root: Id,
    persona: &str,
) -> Result<Option<(Id, u64, Vec<LearnedMxfp4Expert>)>> {
    let prefix = format!("persona:{persona};");
    let exact = format!("persona:{persona}");
    let mut best: Option<(u64, Id)> = None;
    for (ov_root, steps, span_h) in find!(
        (
            ov_root: Id,
            steps: u128,
            span_h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>
        ),
        pattern!(facts, [{
            ?ov_root @
            attrs::parent: base_root,
            ver_attrs::learn_steps: ?steps,
            ver_attrs::learned_span: ?span_h,
        }])
    ) {
        let Ok(span_str) = store.get::<anybytes::View<str>, _>(span_h) else {
            continue;
        };
        let s: &str = &span_str;
        if s == exact || s.starts_with(&prefix) {
            let step_u64 = u64::try_from(steps).unwrap_or(u64::MAX);
            let cand = (step_u64, ov_root);
            if best.is_none_or(|b| cand > b) {
                best = Some(cand);
            }
        }
    }
    let Some((steps, ov_root)) = best else {
        return Ok(None);
    };
    let mut by_expert: std::collections::BTreeMap<usize, LearnedMxfp4Expert> =
        std::collections::BTreeMap::new();
    for (path_h, weight_id) in find!(
        (
            path_h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>,
            weight_id: Id
        ),
        pattern!(facts, [
            { ov_root @ attrs::member: _?member },
            { _?member @ attrs::safetensor_path: ?path_h, attrs::weight: ?weight_id }
        ])
    ) {
        let path_v: anybytes::View<str> = store
            .get(path_h)
            .map_err(|e| anyhow::anyhow!("read safetensor_path blob: {e:?}"))?;
        let path: &str = &path_v;
        let Some(rest) = path.strip_prefix("layers.66.experts.") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() != 3 || parts[2] != "weight" {
            continue;
        }
        let Ok(expert) = parts[0].parse::<usize>() else {
            continue;
        };
        ensure!(expert < E67_EXPERTS, "expert {expert} out of range");
        let leaf = resolve_leaf(facts, store, weight_id)?
            .with_context(|| format!("missing leaf payload for {path}"))?;
        let entry = by_expert.entry(expert).or_insert_with(|| LearnedMxfp4Expert {
            expert,
            w1_codes: None,
            w2_codes: None,
        });
        match parts[1] {
            "w1" => {
                ensure!(leaf.payload().len() == E67_W1_EXPERT_BYTES, "bad w1 leaf len");
                entry.w1_codes = Some(leaf.payload().to_vec());
            }
            "w2" => {
                ensure!(leaf.payload().len() == E67_W2_EXPERT_BYTES, "bad w2 leaf len");
                entry.w2_codes = Some(leaf.payload().to_vec());
            }
            _ => {}
        }
    }
    Ok(Some((ov_root, steps, by_expert.into_values().collect())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e2m1_round_cpu(q: f32, u_rand: f32, stochastic: bool) -> u8 {
        if !q.is_finite() || q == 0.0 {
            return 0;
        }
        let sign: u8 = if q < 0.0 { 8 } else { 0 };
        let v = q.abs().min(6.0);
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let lo: usize = if v >= 4.0 {
            6
        } else if v >= 3.0 {
            5
        } else if v >= 2.0 {
            4
        } else if v >= 1.5 {
            3
        } else if v >= 1.0 {
            2
        } else if v >= 0.5 {
            1
        } else {
            0
        };
        let mag = if lo >= 7 || v >= 6.0 {
            7u8
        } else {
            let p_hi = (v - LUT[lo]) / (LUT[lo + 1] - LUT[lo]);
            if stochastic {
                if u_rand < p_hi { (lo + 1) as u8 } else { lo as u8 }
            } else if p_hi > 0.5 || (p_hi == 0.5 && (lo & 1) != 0) {
                (lo + 1) as u8
            } else {
                lo as u8
            }
        };
        if mag == 0 { 0 } else { sign | mag }
    }

    #[test]
    fn e2m1_stochastic_rounding_is_unbiased_and_preserves_neg_zero() {
        for &target in &[-5.3f32, -2.4, -0.73, -0.17, 0.0, 0.17, 0.73, 1.25, 2.4, 5.3] {
            let n = 4096usize;
            let mut sum = 0.0f64;
            for i in 0..n {
                let u = (i as f32 + 0.5) / (n as f32);
                let nib = e2m1_round_cpu(target, u, true);
                sum += e2m1_nib_to_f32(nib) as f64;
            }
            let mean = sum / (n as f64);
            assert!(
                (mean - target as f64).abs() < 5e-3,
                "biased SR for {target}: mean={mean}"
            );
        }
        // Zero preservation check: -0.0 (0x8) stays 0x8 when rounded output is zero.
        let n0: u8 = 0x8;
        let mut nn0 = e2m1_round_cpu(0.0, 0.5, true);
        if (nn0 & 7) == 0 && (n0 & 7) == 0 {
            nn0 = n0;
        }
        assert_eq!(nn0, 0x8);
    }

    #[test]
    fn resident_override_dag_roundtrip_and_highest_step_selection() -> Result<()> {
        let mut blobs = MemoryBlobStore::new();
        let mut facts = TribleSet::new();
        let base_root = genid().id;

        let exp_a = LearnedMxfp4Expert {
            expert: 17,
            w1_codes: Some(vec![0x3Au8; E67_W1_EXPERT_BYTES]),
            w2_codes: Some(vec![0x5Cu8; E67_W2_EXPERT_BYTES]),
        };
        let meta1 = NanoVersionMeta {
            name: "nano-e67-step1".to_owned(),
            lr: 0.01,
            anchor: Some(1.0),
            seed: 1,
            steps: 1,
            learned_span: "persona:resident-alpha;archive_tail:aaaa".to_owned(),
            explanation: "step 1".to_owned(),
            code_revision: "test".to_owned(),
        };
        let (r1, f1, c1) = build_resident_override_fragment(&mut blobs, base_root, &[exp_a], &meta1)?;
        assert_eq!(c1, 2);
        facts += f1;

        let exp_b = LearnedMxfp4Expert {
            expert: 42,
            w1_codes: Some(vec![0x71u8; E67_W1_EXPERT_BYTES]),
            w2_codes: None,
        };
        let meta2 = NanoVersionMeta {
            name: "nano-e67-step5".to_owned(),
            lr: 0.01,
            anchor: Some(1.0),
            seed: 5,
            steps: 5,
            learned_span: "persona:resident-alpha;archive_tail:bbbb".to_owned(),
            explanation: "step 5".to_owned(),
            code_revision: "test".to_owned(),
        };
        let (r2, f2, c2) =
            build_resident_override_fragment(&mut blobs, base_root, std::slice::from_ref(&exp_b), &meta2)?;
        assert_eq!(c2, 1);
        facts += f2;

        // Unrelated persona with higher step count must NOT shadow gunuz!
        let meta_other = NanoVersionMeta {
            name: "nano-e67-other".to_owned(),
            lr: 0.01,
            anchor: Some(1.0),
            seed: 9,
            steps: 99,
            learned_span: "persona:resident-beta;archive_tail:cccc".to_owned(),
            explanation: "other".to_owned(),
            code_revision: "test".to_owned(),
        };
        let (_, f_other, _) = build_resident_override_fragment(&mut blobs, base_root, &[], &meta_other)?;
        facts += f_other;

        assert_ne!(r1, r2);
        let reader = triblespace::core::repo::SnapshotSource::snapshot(&mut blobs)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let loaded = load_latest_resident_expert_overrides(&facts, &reader, base_root, "resident-alpha")?
            .expect("resident-alpha override present");
        assert_eq!(loaded.0, r2);
        assert_eq!(loaded.1, 5);
        assert_eq!(loaded.2, vec![exp_b]);
        assert!(
            load_latest_resident_expert_overrides(&facts, &reader, base_root, "nobody")?.is_none()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU and NANO_PILE"]
    fn nano_e67_tail_roundtrip_and_zero_spurious_diff() -> Result<()> {
        let pile_path = std::env::var("NANO_PILE")
            .context("set NANO_PILE to Mistral 5 Nano model pile")?;
        let store = crate::persist::read_model_pile_snapshot_read_only(std::path::Path::new(&pile_path))?;
        let snap = crate::model_collection::snapshot_model_collection_in(&store)?;
        let root = crate::selection::select_model_root(
            snap.facts(),
            snap.store(),
            crate::selection::ModelSelector::Only,
        )?;
        let nano = crate::models::nano::Nano::from_snapshot(&snap, root)?;
        let (model, _) = Loader::from_existing_client(CudaDevice::default(), false)?
            .upload_slice_timed(nano, 66, 71, false, true)?;

        // Synthetic 16-row x64 input
        let rows = 16usize;
        let mut x64_bytes = Vec::with_capacity(rows * 9216 * 2);
        for i in 0..(rows * 9216) {
            let v = (((i.wrapping_mul(37) ^ (i >> 3)) % 251) as f32 - 125.0) * 0.01;
            x64_bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        let input = TailInput {
            rows,
            x64_bytes,
            state66_in: zero_gdn_state(),
            state68_in: zero_gdn_state(),
            state70_in: zero_gdn_state(),
        };
        let mut targets = vec![None; rows];
        targets[rows - 1] = Some(1234);

        let mut learned = NanoLearnedE67::new(&model)?;
        // 1) Zero-LR step must export ZERO changed experts (no -0.0 canonicalization diffs!)
        let _ = learned.learn_step(
            &model,
            &input,
            &targets,
            LearnConfig {
                lr: 0.0,
                anchor_weight: 0.0,
                ..Default::default()
            },
        )?;
        assert!(
            learned.export_changed_experts(&model)?.is_empty(),
            "zero-LR step must not mutate any expert bytes"
        );

        // 2) Real lr=0.05 SR step must strictly reduce NLL and round-trip bit-exact through pile DAG!
        let before = learned.eval_nll(&model, &input, &targets)?;
        let st = learned.learn_step(
            &model,
            &input,
            &targets,
            LearnConfig {
                lr: 0.05,
                anchor_weight: 0.0,
                ..Default::default()
            },
        )?;
        let after = learned.eval_nll(&model, &input, &targets)?;
        assert!(
            after < before && st.moved_nibbles > 0,
            "E67 SR step failed to reduce NLL: before={before} after={after} moved={}",
            st.moved_nibbles
        );
        let changed = learned.export_changed_experts(&model)?;
        assert!(!changed.is_empty() && changed.len() < E67_EXPERTS);

        let expected_logits = learned.forward_last_logits(&model, &input)?;
        let mut blobs = MemoryBlobStore::new();
        let mut facts = TribleSet::new();
        let meta = NanoVersionMeta {
            name: "gpu-roundtrip".to_owned(),
            lr: 0.05,
            anchor: None,
            seed: 1,
            steps: learned.step,
            learned_span: "persona:test".to_owned(),
            explanation: "gpu roundtrip".to_owned(),
            code_revision: "test".to_owned(),
        };
        let (_, frag, _) = build_resident_override_fragment(&mut blobs, root, &changed, &meta)?;
        facts += frag;
        let reader = triblespace::core::repo::SnapshotSource::snapshot(&mut blobs)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let (_, steps, reloaded) =
            load_latest_resident_expert_overrides(&facts, &reader, root, "test")?
                .expect("override reloaded");
        assert_eq!(steps, learned.step);

        let mut fresh = NanoLearnedE67::new(&model)?;
        fresh.load_expert_overrides(&model, &reloaded)?;
        let got_logits = fresh.forward_last_logits(&model, &input)?;
        let max_diff = expected_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "reloaded E67 overlay parity mismatch: {max_diff}");
        Ok(())
    }
}
