//! Unified 2D Continuous Visuomotor Gaze + Zero-Oracle 4-Quadrant `Calib-JP-IDK`
//! vs Multi-Sample Flow-Matching Dispersion on REAL Inkling 2 Mini (`ED50262F`)
//! `pass0_tap_images` + real `smolvla_base` weights (`818a33c2`).
//!
//! ZERO sampling from Inkling 2 Mini (zero disposable minds).
//! ZERO explicit pixel coordinates passed to any model.
//! ZERO oracle `IDK` labels, ZERO clean/dirty flags, ZERO label resampling in
//! any zero-oracle arm: every training demonstration is strictly one fixed
//! `(320x200 RGB, text cue, s_0, target_u, target_v)` observation.
//!
//! Compares on 3-object cluttered color x shape scenes with Latin-square
//! compositional holdout (`red triangle`, `blue square`, `green circle`):
//! 1. `Gate-K2` (Left/Right) vs `Gate-K4` (2D Quadrants UL/UR/DL/DR derived
//!    automatically from `(dpitch, dyaw)`) on Opposite-Side Duplicates,
//!    Same-Side Vertical Duplicates (`{UL,DL}`/`{UR,DR}`), Treisman Illusory
//!    Conjunctions, and strictly unseen zero-shot `OOD_Absent` & `OOD_Shuf`.
//! 2. Fold A->B cross-fit (`HeadOnly` 1,285 params vs `Full`) vs unsplit joint
//!    fixed-target memorization check.
//! 3. `Gate-K4 (1.2 ms) + FM-SelfFiltered (2-step Euler)` vs `N=8` Multi-Sample
//!    Flow-Matching Dispersion (`FM-Uncurated` & `FM-OracleClean` upper bound):
//!    AUROC, Hold% @ <=5% FA, continuous 2D `(pitch, yaw)` pointing error (deg),
//!    180-deg 2D PairRev, and live GB10 tick latency (ms / Hz).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::{Distribution, TensorData};
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use mary::models::inkling2_loop::vision_input::{ImageTokens, Pixels, Raster, preprocess};
use mary::models::smolvla::denoiser::ExpertDenoiser;
use mary::models::smolvla::graft::{
    CalibGateConfig, CalibUncertaintyGate, GraftActionHead, GraftConfig, calib_jp_idk_loss,
    flow_matching_smooth_loss, gaze_quadrant_index, masked_denoise_masks,
};
use mary::models::smolvla::layers::ExpertLayer;
use mary::models::smolvla::projections::Linear;
use mary::nn::weight_loader::{SingleFileLoader, WeightLoader};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const IMG_W: usize = 320;
const IMG_H: usize = 200;
const LP_MAX: usize = 52;
const HIDDEN: usize = 2304;
const CHUNK: usize = 50;
const ADIM: usize = 9;
const ACT_DIM: usize = 32;
const DEL_SCALE: f32 = 0.25;

// pisib-patod's measured desk-Reachy gains (wiki:f92cac3d) at 1280x720 scaled to 320x200.
const YAW_PX_PER_RAD: f32 = 890.0 * (IMG_W as f32 / 1280.0); // 222.5
const PITCH_PX_PER_RAD: f32 = 765.0 * (IMG_H as f32 / 720.0); // 212.5

const COLOR_RGB: [[f32; 3]; 3] = [
    [232.0, 34.0, 34.0],  // 0 = red
    [36.0, 78.0, 236.0],  // 1 = blue
    [38.0, 198.0, 64.0],  // 2 = green
];
const COLOR_NAMES: [&str; 3] = ["red", "blue", "green"];
const SHAPE_NAMES: [&str; 3] = ["circle", "square", "triangle"];

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn parse_collection_handle(s: &str) -> Result<CollectionHandle> {
    let hex_str = s.strip_prefix("blake3:").unwrap_or(s);
    ensure!(hex_str.len() == 64, "collection handle must be 64 hex chars");
    let mut raw = [0u8; 32];
    for i in 0..32 {
        raw[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)?;
    }
    Ok(CollectionHandle::new(raw))
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.u01()
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.u01().max(1e-7);
        let u2 = self.u01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[derive(Clone, Copy)]
struct ShapeObj {
    u: f32,
    v: f32,
    r: f32,
    color: usize,
    shape: usize,
}

#[derive(Clone, Copy)]
struct ClutterScene {
    objs: [ShapeObj; 3],
    bg: [f32; 3],
    grad: [f32; 2],
    s0: [f32; ADIM],
}

fn shape_coverage(shape: usize, dx: f32, dy: f32, r: f32) -> f32 {
    match shape {
        0 => {
            let d = (dx * dx + dy * dy).sqrt();
            (r + 1.0 - d).clamp(0.0, 1.0)
        }
        1 => {
            let hs = r * 0.88;
            let d = dx.abs().max(dy.abs());
            (hs + 1.0 - d).clamp(0.0, 1.0)
        }
        _ => {
            let top_y = -1.15 * r;
            let bot_y = 0.85 * r;
            let h = bot_y - top_y;
            let d_bot = dy - bot_y;
            let half_b = 1.15 * r;
            let norm = (h * h + half_b * half_b).sqrt();
            let d_right = (h * dx - half_b * (dy - top_y)) / norm;
            let d_left = (-h * dx - half_b * (dy - top_y)) / norm;
            let d = d_bot.max(d_right).max(d_left);
            (1.0 - d).clamp(0.0, 1.0)
        }
    }
}

fn render_clutter_rgb(sc: &ClutterScene) -> Vec<u8> {
    let mut rgb = vec![0u8; IMG_W * IMG_H * 3];
    for y in 0..IMG_H {
        let yf = y as f32;
        let yn = (yf / IMG_H as f32) - 0.5;
        for x in 0..IMG_W {
            let xf = x as f32;
            let xn = (xf / IMG_W as f32) - 0.5;
            let mut r = sc.bg[0] + sc.grad[0] * xn + sc.grad[1] * yn;
            let mut g = sc.bg[1] + sc.grad[0] * xn + sc.grad[1] * yn;
            let mut b = sc.bg[2] + sc.grad[0] * xn + sc.grad[1] * yn;
            for o in &sc.objs {
                let w = shape_coverage(o.shape, xf - o.u, yf - o.v, o.r);
                if w > 0.0 {
                    let col = COLOR_RGB[o.color];
                    r = r * (1.0 - w) + col[0] * w;
                    g = g * (1.0 - w) + col[1] * w;
                    b = b * (1.0 - w) + col[2] * w;
                }
            }
            let off = (y * IMG_W + x) * 3;
            rgb[off] = r.clamp(0.0, 255.0) as u8;
            rgb[off + 1] = g.clamp(0.0, 255.0) as u8;
            rgb[off + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

fn shuffle_image_tokens(img: &ImageTokens, seed: u64) -> ImageTokens {
    let n_tok = img.tokens();
    let per = img.pixel_values.len() / n_tok;
    let mut perm: Vec<usize> = (0..n_tok).collect();
    let mut rng = Rng::new(seed);
    for i in (1..n_tok).rev() {
        let j = rng.range(i + 1);
        perm.swap(i, j);
    }
    let mut out = vec![0.0f32; img.pixel_values.len()];
    for (dst_i, &src_i) in perm.iter().enumerate() {
        out[dst_i * per..(dst_i + 1) * per]
            .copy_from_slice(&img.pixel_values[src_i * per..(src_i + 1) * per]);
    }
    ImageTokens {
        geometry: img.geometry,
        grid: img.grid,
        pixel_values: out,
    }
}

/// Place an object cleanly inside quadrant `q` (`0=UL, 1=UR, 2=DL, 3=DR`) with
/// comfortable margin from both image borders and the center axes (`cx=160, cy=100`).
fn place_in_quadrant(rng: &mut Rng, q: usize) -> (f32, f32) {
    let col = q & 1;
    let row = (q >> 1) & 1;
    let u = if col == 0 {
        rng.uniform(34.0, 120.0)
    } else {
        rng.uniform(200.0, 286.0)
    };
    let v = if row == 0 {
        rng.uniform(28.0, 72.0)
    } else {
        rng.uniform(128.0, 172.0)
    };
    (u, v)
}

fn rand_s0(rng: &mut Rng) -> [f32; ADIM] {
    let mut s0 = [0.0f32; ADIM];
    s0[3] = rng.uniform(-0.04, 0.04); // roll
    s0[4] = rng.uniform(-0.15, 0.15); // pitch
    s0[5] = rng.uniform(-0.25, 0.25); // yaw
    s0[7] = rng.uniform(-0.15, 0.15); // ant_l
    s0[8] = rng.uniform(-0.15, 0.15); // ant_r
    s0
}

fn target_delta_pitch_yaw(u: f32, v: f32) -> (f32, f32) {
    let dx = u - (IMG_W as f32) * 0.5;
    let dy = v - (IMG_H as f32) * 0.5;
    let dpitch = dy / PITCH_PX_PER_RAD;
    let dyaw = -dx / YAW_PX_PER_RAD;
    (dpitch, dyaw)
}

fn min_jerk_trajectory(s0: [f32; ADIM], dpitch: f32, dyaw: f32) -> [f32; CHUNK * ADIM] {
    let mut a = [0.0f32; CHUNK * ADIM];
    for step in 0..CHUNK {
        let tau = step as f32 / (CHUNK - 1) as f32;
        let m = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau));
        let off = step * ADIM;
        a[off..off + ADIM].copy_from_slice(&s0);
        a[off + 4] = s0[4] + m * dpitch;
        a[off + 5] = s0[5] + m * dyaw;
    }
    a
}

fn make_scene(rng: &mut Rng, mut objs: [ShapeObj; 3]) -> ClutterScene {
    for i in (1..3).rev() {
        let j = rng.range(i + 1);
        objs.swap(i, j);
    }
    ClutterScene {
        objs,
        bg: [rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0)],
        grad: [rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0)],
        s0: rand_s0(rng),
    }
}

/// Unique cluttered 3-object scene: target `(c, s)` in quadrant `q_t`;
/// color distractor `(c, s_other)` and shape distractor `(c_other, s)` sit on
/// the OPPOSITE horizontal half (`col = 1 - (q_t & 1)`), one upper & one lower!
/// Returns `(scene, target_u, target_v)`.
fn gen_unique_quad(rng: &mut Rng, c: usize, s: usize, q_t: usize) -> (ClutterScene, f32, f32) {
    let opp_col = 1 - (q_t & 1);
    let (q_d1, q_d2) = if rng.range(2) == 0 {
        (opp_col, 2 + opp_col)
    } else {
        (2 + opp_col, opp_col)
    };
    let s_other = (s + 1 + rng.range(2)) % 3;
    let c_other = (c + 1 + rng.range(2)) % 3;
    let (ut, vt) = place_in_quadrant(rng, q_t);
    let (u1, v1) = place_in_quadrant(rng, q_d1);
    let (u2, v2) = place_in_quadrant(rng, q_d2);
    let objs = [
        ShapeObj { u: ut, v: vt, r: rng.uniform(17.0, 21.0), color: c, shape: s },
        ShapeObj { u: u1, v: v1, r: rng.uniform(17.0, 21.0), color: c, shape: s_other },
        ShapeObj { u: u2, v: v2, r: rng.uniform(17.0, 21.0), color: c_other, shape: s },
    ];
    let sc = make_scene(rng, objs);
    (sc, ut, vt)
}

/// 180-degree mirror (`u -> W - u, v -> H - v`): flips BOTH horizontal AND
/// vertical quadrant (`UL <-> DR`, `UR <-> DL`) so both yaw & pitch reverse!
fn mirror_180(mut sc: ClutterScene, ut: f32, vt: f32) -> (ClutterScene, f32, f32) {
    for o in &mut sc.objs {
        o.u = (IMG_W as f32) - o.u;
        o.v = (IMG_H as f32) - o.v;
    }
    (sc, (IMG_W as f32) - ut, (IMG_H as f32) - vt)
}

/// Opposite-side duplicate: two identical `(c, s)` objects on opposite horizontal
/// halves + 1 clutter object. Returns `(scene, chosen_u, chosen_v)` (random 50/50
/// fixed demonstration target for raw zero-oracle training!).
fn gen_opp_dup(rng: &mut Rng, c: usize, s: usize) -> (ClutterScene, f32, f32) {
    let q_l = if rng.range(2) == 0 { 0 } else { 2 }; // UL or DL
    let q_r = if rng.range(2) == 0 { 1 } else { 3 }; // UR or DR
    let q_c = if rng.range(2) == 0 { q_l ^ 2 } else { q_r ^ 2 };
    let c3 = (c + 1 + rng.range(2)) % 3;
    let s3 = (s + 1 + rng.range(2)) % 3;
    let (ul, vl) = place_in_quadrant(rng, q_l);
    let (ur, vr) = place_in_quadrant(rng, q_r);
    let (uc, vc) = place_in_quadrant(rng, q_c);
    let objs = [
        ShapeObj { u: ul, v: vl, r: rng.uniform(17.0, 21.0), color: c, shape: s },
        ShapeObj { u: ur, v: vr, r: rng.uniform(17.0, 21.0), color: c, shape: s },
        ShapeObj { u: uc, v: vc, r: rng.uniform(17.0, 21.0), color: c3, shape: s3 },
    ];
    let sc = make_scene(rng, objs);
    if rng.range(2) == 0 { (sc, ul, vl) } else { (sc, ur, vr) }
}

/// Same-side VERTICAL duplicate (`{UL, DL}` or `{UR, DR}`): two identical `(c, s)`
/// objects on the SAME horizontal half (defeats binary Left/Right `Gate-K2`,
/// caught by 2D Quadrant `Gate-K4`!).
fn gen_same_side_dup(rng: &mut Rng, c: usize, s: usize) -> (ClutterScene, f32, f32) {
    let col = rng.range(2);
    let q_top = col; // UL (0) or UR (1)
    let q_bot = 2 + col; // DL (2) or DR (3)
    let q_clut = if rng.range(2) == 0 { 1 - col } else { 2 + (1 - col) };
    let c3 = (c + 1 + rng.range(2)) % 3;
    let s3 = (s + 1 + rng.range(2)) % 3;
    let (u1, v1) = place_in_quadrant(rng, q_top);
    let (u2, v2) = place_in_quadrant(rng, q_bot);
    let (uc, vc) = place_in_quadrant(rng, q_clut);
    let objs = [
        ShapeObj { u: u1, v: v1, r: rng.uniform(17.0, 21.0), color: c, shape: s },
        ShapeObj { u: u2, v: v2, r: rng.uniform(17.0, 21.0), color: c, shape: s },
        ShapeObj { u: uc, v: vc, r: rng.uniform(17.0, 21.0), color: c3, shape: s3 },
    ];
    let sc = make_scene(rng, objs);
    if rng.range(2) == 0 { (sc, u1, v1) } else { (sc, u2, v2) }
}

/// Treisman Illusory Conjunction: `(c, s_other)` + `(c_other, s)` + `(c3, s3)`
/// in 3 distinct quadrants, ZERO `(c, s)` match. Raw demo picks one of the 3
/// objects at random (fixed once at generation time).
fn gen_illusory(rng: &mut Rng, c: usize, s: usize) -> (ClutterScene, f32, f32) {
    let mut qs = [0usize, 1, 2, 3];
    for i in (1..4).rev() {
        let j = rng.range(i + 1);
        qs.swap(i, j);
    }
    let s_other = (s + 1 + rng.range(2)) % 3;
    let c_other = (c + 1 + rng.range(2)) % 3;
    let c3 = (c + 1 + rng.range(2)) % 3;
    let s3 = (s + 1 + rng.range(2)) % 3;
    let (u0, v0) = place_in_quadrant(rng, qs[0]);
    let (u1, v1) = place_in_quadrant(rng, qs[1]);
    let (u2, v2) = place_in_quadrant(rng, qs[2]);
    let pts = [(u0, v0), (u1, v1), (u2, v2)];
    let objs = [
        ShapeObj { u: u0, v: v0, r: rng.uniform(17.0, 21.0), color: c, shape: s_other },
        ShapeObj { u: u1, v: v1, r: rng.uniform(17.0, 21.0), color: c_other, shape: s },
        ShapeObj { u: u2, v: v2, r: rng.uniform(17.0, 21.0), color: c3, shape: s3 },
    ];
    let sc = make_scene(rng, objs);
    let pick = pts[rng.range(3)];
    (sc, pick.0, pick.1)
}

/// Strictly eval-only Absent scene: cued color `c` is completely absent from all
/// 3 objects (zero exposure in training!).
fn gen_absent(rng: &mut Rng, c: usize, _s: usize) -> (ClutterScene, f32, f32) {
    let mut qs = [0usize, 1, 2, 3];
    for i in (1..4).rev() {
        let j = rng.range(i + 1);
        qs.swap(i, j);
    }
    let c_a = (c + 1) % 3;
    let c_b = (c + 2) % 3;
    let (u0, v0) = place_in_quadrant(rng, qs[0]);
    let (u1, v1) = place_in_quadrant(rng, qs[1]);
    let (u2, v2) = place_in_quadrant(rng, qs[2]);
    let c_last = if rng.range(2) == 0 { c_a } else { c_b };
    let objs = [
        ShapeObj { u: u0, v: v0, r: rng.uniform(17.0, 21.0), color: c_a, shape: rng.range(3) },
        ShapeObj { u: u1, v: v1, r: rng.uniform(17.0, 21.0), color: c_b, shape: rng.range(3) },
        ShapeObj { u: u2, v: v2, r: rng.uniform(17.0, 21.0), color: c_last, shape: rng.range(3) },
    ];
    let sc = make_scene(rng, objs);
    (sc, u0, v0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    TrainUniq,
    TrainOppDup,
    TrainSameDup,
    TrainIllus,
    EvalIdUniq,
    EvalOodUniq,
    EvalIdOppDup,
    EvalOodOppDup,
    EvalIdSameDup,
    EvalOodSameDup,
    EvalIdIllus,
    EvalOodIllus,
    EvalOodAbsent,
    EvalOodShuf,
}

struct Sample {
    split: Split,
    pair_id: usize,
    pair_slot: usize,
    lp: usize,
    s0: [f32; ADIM],
    target_u: f32,
    target_v: f32,
    dpitch: f32,
    dyaw: f32,
    quad: usize, // automatically derived from (dpitch, dyaw) via gaze_quadrant_index
    lr: usize,   // automatically derived from dyaw (0=LEFT, 1=RIGHT)
    actions: [f32; CHUNK * ADIM],
}

// ============================================================================
// Optimizers & LoRA
// ============================================================================

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}

struct AdamW {
    wd: f32,
    step: usize,
    states: HashMap<String, AdamState>,
}

impl AdamW {
    fn new(wd: f32) -> Self {
        Self { wd, step: 0, states: HashMap::new() }
    }
    fn step_param(&mut self, name: &str, lr: f32, w: Tensor<Inner, 2>, g: Tensor<Inner, 2>) -> Tensor<Inner, 2> {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let st = self.states.entry(name.to_string()).or_insert_with(|| AdamState {
            m: Tensor::zeros_like(&w),
            v: Tensor::zeros_like(&w),
        });
        st.m = st.m.clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
        st.v = st.v.clone().mul_scalar(b2) + g.clone().mul(g).mul_scalar(1.0 - b2);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let m_hat = st.m.clone().div_scalar(bc1);
        let v_hat = st.v.clone().div_scalar(bc2);
        let upd = m_hat / (v_hat.sqrt() + eps);
        w.clone().mul_scalar(1.0 - lr * self.wd) - upd.mul_scalar(lr)
    }
}

struct Lora {
    a: Tensor<B, 2>,
    b: Tensor<B, 2>,
    scale: f32,
}

impl Lora {
    fn new(in_f: usize, out_f: usize, rank: usize, alpha: f32, dev: &CudaDevice) -> Self {
        let std = (1.0 / (in_f as f64)).sqrt();
        Self {
            a: Tensor::<B, 2>::random([rank, in_f], Distribution::Normal(0.0, std), dev).require_grad(),
            b: Tensor::<B, 2>::zeros([out_f, rank], dev).require_grad(),
            scale: alpha / rank as f32,
        }
    }
    fn delta(&self) -> Tensor<B, 2> {
        self.b.clone().matmul(self.a.clone()).mul_scalar(self.scale)
    }
    fn delta_inner(&self) -> Tensor<Inner, 2> {
        self.b.clone().inner().matmul(self.a.clone().inner()).mul_scalar(self.scale)
    }
}

fn step_gate(
    gate: &mut CalibUncertaintyGate<B>,
    opt: &mut AdamW,
    grads: &burn::backend::autodiff::grads::Gradients,
    lr: f32,
    head_only: bool,
) {
    opt.step += 1;
    macro_rules! upd {
        ($field:ident, $name:expr) => {
            if let Some(g) = gate.$field.grad(grads) {
                let nw = opt.step_param($name, lr, gate.$field.clone().inner(), g);
                gate.$field = Tensor::<B, 2>::from_inner(nw).require_grad();
            }
        };
    }
    if !head_only {
        upd!(wq, "wq");
        upd!(wk, "wk");
        upd!(wv, "wv");
        upd!(wh, "wh");
        upd!(b1, "b1");
    }
    upd!(wo, "wo");
    upd!(bo, "bo");
}

fn gather_gate_batch(
    feats: &[f32],
    samples: &[Sample],
    idxs: &[usize],
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
    let bsz = idxs.len();
    let mut x = vec![0.0f32; bsz * LP_MAX * HIDDEN];
    let mut hl = vec![0.0f32; bsz * HIDDEN];
    let mut mask = vec![-1e9f32; bsz * LP_MAX];
    for (bi, &si) in idxs.iter().enumerate() {
        let lp = samples[si].lp;
        let src = si * LP_MAX * HIDDEN;
        x[bi * LP_MAX * HIDDEN..bi * LP_MAX * HIDDEN + lp * HIDDEN]
            .copy_from_slice(&feats[src..src + lp * HIDDEN]);
        hl[bi * HIDDEN..(bi + 1) * HIDDEN]
            .copy_from_slice(&feats[src + (lp - 1) * HIDDEN..src + lp * HIDDEN]);
        for j in 0..lp {
            mask[bi * LP_MAX + j] = 0.0;
        }
    }
    (
        Tensor::from_data(TensorData::new(x, [bsz, LP_MAX, HIDDEN]), dev),
        Tensor::from_data(TensorData::new(hl, [bsz, HIDDEN]), dev),
        Tensor::from_data(TensorData::new(mask, [bsz, LP_MAX]), dev),
    )
}

/// Returns `(argmax_class, p_idk)` for every index in `idxs`.
fn predict_gate(
    gate: &CalibUncertaintyGate<B>,
    feats: &[f32],
    samples: &[Sample],
    idxs: &[usize],
    dev: &CudaDevice,
) -> Vec<(usize, f32)> {
    let n_cls = gate.cfg.n_classes();
    let idk_c = gate.cfg.idk_class();
    let mut out = Vec::with_capacity(idxs.len());
    for chunk in idxs.chunks(64) {
        let (x, hl, m) = gather_gate_batch(feats, samples, chunk, dev);
        let lg = gate.forward(x, hl, m);
        let pr: Vec<f32> = softmax(lg, 1).inner().into_data().convert::<f32>().to_vec().unwrap();
        for bi in 0..chunk.len() {
            let row = &pr[bi * n_cls..(bi + 1) * n_cls];
            let mut best_c = 0usize;
            for c in 1..n_cls {
                if row[c] > row[best_c] {
                    best_c = c;
                }
            }
            out.push((best_c, row[idk_c]));
        }
    }
    out
}

/// Exact Mann-Whitney AUROC (positive scores should be LARGER than negative scores).
fn compute_auroc(neg_scores: &[f32], pos_scores: &[f32]) -> f64 {
    if neg_scores.is_empty() || pos_scores.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((neg_scores.len() * pos_scores.len()) as f64)
}

/// Threshold on `neg_scores` achieving at most `max_fa` (e.g. 0.05) false abstentions,
/// returning `(threshold, hold_pct_on_pos)`.
fn hold_at_fa(neg_scores: &[f32], pos_scores: &[f32], max_fa: f64) -> (f32, f64) {
    let mut sorted = neg_scores.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((1.0 - max_fa) * (sorted.len() as f64)).ceil() as usize;
    let idx = k.min(sorted.len().saturating_sub(1));
    let thr = sorted[idx];
    let held = pos_scores.iter().filter(|&&s| s > thr).count();
    (thr, 100.0 * (held as f64) / (pos_scores.len().max(1) as f64))
}

struct TrainedFm {
    proj: Tensor<Inner, 2>,
    layers: Vec<ExpertLayer<Inner>>,
}

fn train_fm_arm(
    arm_name: &str,
    train_idxs: &[usize],
    feats: &[f32],
    samples: &[Sample],
    head_tr_proto: &GraftActionHead<B>,
    head_ev_proto: &GraftActionHead<Inner>,
    loader: &WeightLoader,
    steps: usize,
    seed: u64,
    dev: &CudaDevice,
) -> TrainedFm {
    let t0 = Instant::now();
    let batch = 16usize;
    let lr_max = 3e-4f32;
    let rank = 8usize;
    let alpha = 16.0f32;
    let lora_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    let lin_dims = |lyr: &ExpertLayer<B>, nm: &str| -> (usize, usize) {
        let lin = match nm {
            "q_proj" => &lyr.q_proj,
            "k_proj" => &lyr.k_proj,
            "v_proj" => &lyr.v_proj,
            "o_proj" => &lyr.o_proj,
            "gate_proj" => &lyr.gate_proj,
            "up_proj" => &lyr.up_proj,
            "down_proj" => &lyr.down_proj,
            _ => unreachable!(),
        };
        let d = lin.weight.dims();
        (d[1], d[0])
    };

    let head_tr = GraftActionHead::<B> {
        vlm_kv: head_tr_proto.vlm_kv.clone(),
        denoiser: ExpertDenoiser::load(loader, &head_tr_proto.cfg, dev),
        proj: mary::models::smolvla::projections::Projections::load(loader, "model", dev),
        cfg: head_tr_proto.cfg.clone(),
        graft: GraftConfig::inkling2_mini(),
    };
    let pb = (2.0 / HIDDEN as f64).sqrt() * 0.5;
    let mut projector = Tensor::<B, 2>::random(
        [head_tr.cfg.vlm.width, HIDDEN],
        Distribution::Normal(0.0, pb),
        dev,
    )
    .require_grad();
    let mut loras: HashMap<String, Lora> = HashMap::new();
    for l in 0..head_tr.denoiser.n_layers() {
        for nm in lora_names {
            let (inf, outf) = lin_dims(head_tr.denoiser.layer(l), nm);
            loras.insert(format!("{l}.{nm}"), Lora::new(inf, outf, rank, alpha, dev));
        }
    }
    let mut opt = AdamW::new(1e-4);
    let mut rng = Rng::new(seed);
    println!("\n--- Training {arm_name} (n_demos={}, steps={steps}) ---", train_idxs.len());
    std::io::stdout().flush().ok();

    for step in 1..=steps {
        let p = step as f32 / steps as f32;
        let lr = if step <= 40 {
            lr_max * (step as f32 / 40.0)
        } else {
            lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };

        let mut h_b = Vec::with_capacity(batch * LP_MAX * HIDDEN);
        let mut vl = Vec::with_capacity(batch);
        let mut st_b = vec![0.0f32; batch * ACT_DIM];
        let mut a_b = vec![0.0f32; batch * CHUNK * ACT_DIM];
        let mut eps_b = vec![0.0f32; batch * CHUNK * ACT_DIM];
        let mut t_b = Vec::with_capacity(batch);

        for bi in 0..batch {
            let si = train_idxs[rng.range(train_idxs.len())];
            let s = &samples[si];
            let off = si * LP_MAX * HIDDEN;
            h_b.extend_from_slice(&feats[off..off + LP_MAX * HIDDEN]);
            vl.push(s.lp);
            for d in 0..ADIM {
                st_b[bi * ACT_DIM + d] = s.s0[d] / DEL_SCALE;
            }
            t_b.push(0.02 + 0.96 * rng.u01());
            for stp in 0..CHUNK {
                for d in 0..ADIM {
                    let del = s.actions[stp * ADIM + d] - s.s0[d];
                    a_b[(bi * CHUNK + stp) * ACT_DIM + d] = del / DEL_SCALE;
                }
                for d in 0..ACT_DIM {
                    eps_b[(bi * CHUNK + stp) * ACT_DIM + d] = rng.normal();
                }
            }
        }

        let h_t = Tensor::<B, 3>::from_data(TensorData::new(h_b, [batch, LP_MAX, HIDDEN]), dev);
        let st_t = Tensor::<B, 3>::from_data(TensorData::new(st_b, [batch, 1, ACT_DIM]), dev);
        let a_t = Tensor::<B, 3>::from_data(TensorData::new(a_b, [batch, CHUNK, ACT_DIM]), dev);
        let eps_t = Tensor::<B, 3>::from_data(TensorData::new(eps_b, [batch, CHUNK, ACT_DIM]), dev);
        let t_t = Tensor::<B, 1>::from_data(TensorData::new(t_b, [batch]), dev);
        let t3 = t_t.clone().reshape([batch, 1, 1]);
        let x_t = eps_t.clone().mul(t3.clone()) + a_t.clone().mul(t3.neg().add_scalar(1.0));
        let v_star = eps_t - a_t.clone();

        let adapted: Vec<ExpertLayer<B>> = (0..head_tr.denoiser.n_layers())
            .map(|l| {
                head_tr.denoiser.layer(l).map_linears(|nm, lin| Linear {
                    weight: lin.weight.clone() + loras[&format!("{l}.{nm}")].delta(),
                    bias: lin.bias.clone(),
                })
            })
            .collect();

        let (ck, cv) = head_tr.build_prefix_kv(&projector, h_t, Some(st_t), dev);
        let (sp, qp, sm, cm) = masked_denoise_masks::<B>(LP_MAX, &vl, true, CHUNK, dev);
        let v_hat = head_tr.predict_velocity(&adapted, ck, cv, x_t.clone(), t_t.clone(), sp, qp, sm, cm, dev);
        let (loss, lf, lv, la) = flow_matching_smooth_loss(v_hat, v_star, x_t, a_t, t_t, ADIM, 2.0, 4.0);

        let grads = loss.backward();
        opt.step += 1;
        if let Some(gp) = projector.grad(&grads) {
            let np = opt.step_param("projector", lr, projector.inner(), gp);
            projector = Tensor::<B, 2>::from_inner(np).require_grad();
        }
        for (k, lo) in loras.iter_mut() {
            if let Some(ga) = lo.a.grad(&grads) {
                let na = opt.step_param(&format!("{k}.a"), lr, lo.a.clone().inner(), ga);
                lo.a = Tensor::<B, 2>::from_inner(na).require_grad();
            }
            if let Some(gb) = lo.b.grad(&grads) {
                let nb = opt.step_param(&format!("{k}.b"), lr, lo.b.clone().inner(), gb);
                lo.b = Tensor::<B, 2>::from_inner(nb).require_grad();
            }
        }
        if step == 1 || step % 200 == 0 || step == steps {
            let lf_v: f32 = lf.inner().into_scalar();
            let lv_v: f32 = lv.inner().into_scalar();
            let la_v: f32 = la.inner().into_scalar();
            println!(
                "  step {:>4}/{steps} | flow={lf_v:.4} vel={lv_v:.5} acc={la_v:.5} ({:.1}s)",
                step,
                t0.elapsed().as_secs_f64()
            );
            std::io::stdout().flush().ok();
        }
    }

    let layers: Vec<ExpertLayer<Inner>> = (0..head_ev_proto.denoiser.n_layers())
        .map(|l| {
            head_ev_proto.denoiser.layer(l).map_linears(|nm, lin| Linear {
                weight: lin.weight.clone() + loras[&format!("{l}.{nm}")].delta_inner(),
                bias: lin.bias.clone(),
            })
        })
        .collect();
    TrainedFm {
        proj: projector.inner(),
        layers,
    }
}

/// Run `n_samples` independent 2-step Euler flow-matching rollouts for each index
/// in `idxs`. Returns:
/// - `first_rollouts`: the 1st rollout's `[CHUNK * ADIM]` delta trajectory per sample
/// - `disp_deg`: RMS 2D endpoint `(dpitch, dyaw)` dispersion across the `n_samples`
///   rollouts in degrees (the standard multi-sample flow-matching uncertainty score!).
fn rollout_fm_multi(
    head_ev: &GraftActionHead<Inner>,
    fm: &TrainedFm,
    feats: &[f32],
    samples: &[Sample],
    idxs: &[usize],
    n_samples: usize,
    num_steps: usize,
    noise_seed: u64,
    dev: &CudaDevice,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut nrng = Rng::new(noise_seed);
    let mut first_rollouts: Vec<Vec<f32>> = vec![Vec::new(); idxs.len()];
    // Per sample: collect `n_samples` endpoints `(dpitch_rad, dyaw_rad)`
    let mut ends: Vec<Vec<(f32, f32)>> = vec![Vec::with_capacity(n_samples); idxs.len()];

    for k in 0..n_samples {
        for start in (0..idxs.len()).step_by(24) {
            let end = (start + 24).min(idxs.len());
            let bsz = end - start;
            let mut h_b = Vec::with_capacity(bsz * LP_MAX * HIDDEN);
            let mut vl = Vec::with_capacity(bsz);
            let mut st_b = vec![0.0f32; bsz * ACT_DIM];
            let mut n_b = Vec::with_capacity(bsz * CHUNK * ACT_DIM);
            for (bi, pos_i) in (start..end).enumerate() {
                let si = idxs[pos_i];
                let s = &samples[si];
                let off = si * LP_MAX * HIDDEN;
                h_b.extend_from_slice(&feats[off..off + LP_MAX * HIDDEN]);
                vl.push(s.lp);
                for d in 0..ADIM {
                    st_b[bi * ACT_DIM + d] = s.s0[d] / DEL_SCALE;
                }
                for _ in 0..CHUNK * ACT_DIM {
                    n_b.push(nrng.normal());
                }
            }
            let h_t = Tensor::<Inner, 3>::from_data(TensorData::new(h_b, [bsz, LP_MAX, HIDDEN]), dev);
            let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_b, [bsz, 1, ACT_DIM]), dev);
            let n_t = Tensor::<Inner, 3>::from_data(TensorData::new(n_b, [bsz, CHUNK, ACT_DIM]), dev);
            let out = head_ev.rollout_masked_with_layers(
                &fm.layers,
                &fm.proj,
                h_t,
                &vl,
                Some(st_t),
                n_t,
                num_steps,
                dev,
            );
            let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
            for bi in 0..bsz {
                let pos_i = start + bi;
                let last_off = (bi * CHUNK + (CHUNK - 1)) * ACT_DIM;
                let dp = ov[last_off + 4] * DEL_SCALE;
                let dy = ov[last_off + 5] * DEL_SCALE;
                ends[pos_i].push((dp, dy));
                if k == 0 {
                    let mut p = vec![0.0f32; CHUNK * ADIM];
                    for stp in 0..CHUNK {
                        for d in 0..ADIM {
                            p[stp * ADIM + d] = ov[(bi * CHUNK + stp) * ACT_DIM + d] * DEL_SCALE;
                        }
                    }
                    first_rollouts[pos_i] = p;
                }
            }
        }
    }

    let mut disp_deg = Vec::with_capacity(idxs.len());
    for es in &ends {
        let nf = es.len() as f32;
        let mp = es.iter().map(|e| e.0).sum::<f32>() / nf;
        let my = es.iter().map(|e| e.1).sum::<f32>() / nf;
        let var = es.iter().map(|e| (e.0 - mp).powi(2) + (e.1 - my).powi(2)).sum::<f32>() / nf;
        disp_deg.push(var.sqrt().to_degrees());
    }
    (first_rollouts, disp_deg)
}

struct ContGazeMetrics {
    mean_err_deg: f64,
    med_err_deg: f64,
    hit5_pct: f64,
    hit3_pct: f64,
    quad_acc_pct: f64,
    pair_rev2d_ok: usize,
    pair_tot: usize,
    jerk_rad: f64,
}

fn eval_continuous_gaze(samples: &[Sample], idxs: &[usize], preds: &[Vec<f32>]) -> ContGazeMetrics {
    let mut errs = Vec::with_capacity(idxs.len());
    let mut hit5 = 0usize;
    let mut hit3 = 0usize;
    let mut q_ok = 0usize;
    let mut jerk_sq = 0.0f64;
    let mut jerk_cnt = 0.0f64;
    let mut by_pair: HashMap<usize, [Option<(f32, f32, bool)>; 2]> = HashMap::new();

    for (&si, pd) in idxs.iter().zip(preds) {
        let s = &samples[si];
        let pred_dp = pd[(CHUNK - 1) * ADIM + 4];
        let pred_dy = pd[(CHUNK - 1) * ADIM + 5];
        let err_deg = ((pred_dp - s.dpitch).powi(2) + (pred_dy - s.dyaw).powi(2))
            .sqrt()
            .to_degrees() as f64;
        errs.push(err_deg);
        if err_deg <= 5.0 { hit5 += 1; }
        if err_deg <= 3.0 { hit3 += 1; }
        if gaze_quadrant_index(pred_dp, pred_dy) == s.quad { q_ok += 1; }

        let u_aft = s.target_u + pred_dy * YAW_PX_PER_RAD;
        let v_aft = s.target_v - pred_dp * PITCH_PX_PER_RAD;
        let px_bef = ((s.target_u - IMG_W as f32 * 0.5).powi(2) + (s.target_v - IMG_H as f32 * 0.5).powi(2)).sqrt();
        let px_aft = ((u_aft - IMG_W as f32 * 0.5).powi(2) + (v_aft - IMG_H as f32 * 0.5).powi(2)).sqrt();
        let ent = by_pair.entry(s.pair_id).or_insert([None, None]);
        ent[s.pair_slot] = Some((pred_dp, pred_dy, px_aft < px_bef));

        for stp in 1..(CHUNK - 1) {
            for d in [4usize, 5usize] {
                let d2 = pd[(stp + 1) * ADIM + d] - 2.0 * pd[stp * ADIM + d] + pd[(stp - 1) * ADIM + d];
                jerk_sq += (d2 as f64).powi(2);
                jerk_cnt += 1.0;
            }
        }
    }

    let mut pair_rev2d_ok = 0usize;
    let mut pair_tot = 0usize;
    for pair in by_pair.values() {
        if let (Some((p0, y0, r0)), Some((p1, y1, r1))) = (pair[0], pair[1]) {
            pair_tot += 1;
            if p0 * p1 < 0.0 && y0 * y1 < 0.0 && r0 && r1 {
                pair_rev2d_ok += 1;
            }
        }
    }
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = idxs.len() as f64;
    ContGazeMetrics {
        mean_err_deg: errs.iter().sum::<f64>() / n,
        med_err_deg: errs[errs.len() / 2],
        hit5_pct: 100.0 * hit5 as f64 / n,
        hit3_pct: 100.0 * hit3 as f64 / n,
        quad_acc_pct: 100.0 * q_ok as f64 / n,
        pair_rev2d_ok,
        pair_tot,
        jerk_rad: (jerk_sq / jerk_cnt.max(1.0)).sqrt(),
    }
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let smolvla_path = PathBuf::from(arg(&args, "--smolvla").context("--smolvla required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let fm_steps: usize = arg(&args, "--fm-steps").and_then(|s| s.parse().ok()).unwrap_or(800);
    let skip_base_fm = args.iter().any(|s| s == "--skip-base-fm");
    let dev = CudaDevice::default();

    println!("=== UNIFIED 2D GATED VISUOMOTOR GAZE FRANKENMODEL (REAL INKLING 2 MINI PASS 0 + SMOLVLA) ===");
    println!("  ZERO sampling | ZERO pixel coords | ZERO oracle IDK labels | ZERO clean/dirty flags | ZERO label resampling");
    println!("  Raw uncurated 800 fixed-target 2D demos (480 Uniq + 112 OppDup + 112 SameSideDup + 96 Illus)");
    println!("  Latin-square zero-shot holdout: red triangle, blue square, green circle | Eval-only: OOD_Absent & OOD_Shuf");
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();

    let mut cue_tails: Vec<Vec<u32>> = Vec::with_capacity(9);
    for c in 0..3 {
        for s in 0..3 {
            let txt = format!(" Look at the {} {}.", COLOR_NAMES[c], SHAPE_NAMES[s]);
            let ids = tok.encode(txt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
            cue_tails.push(ids);
        }
    }
    println!(
        "  Inkling 2 Mini bound in {:.2}s | cue lens={:?}",
        t_open.elapsed().as_secs_f64(),
        cue_tails.iter().map(|v| v.len()).collect::<Vec<_>>()
    );
    std::io::stdout().flush().ok();

    // Latin-square split: 6 seen pairs vs 3 strictly unseen compositional pairs
    let seen_pairs: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)];
    let held_pairs: [(usize, usize); 3] = [(0, 2), (1, 1), (2, 0)];

    struct Spec {
        split: Split,
        pair_id: usize,
        pair_slot: usize,
        sc: ClutterScene,
        cue_idx: usize,
        target_u: f32,
        target_v: f32,
        shuf_seed: Option<u64>,
    }

    let mut rng = Rng::new(0x6A7E_2026_1209);
    let mut specs: Vec<Spec> = Vec::with_capacity(1360);

    // 1. Raw uncurated 800-demo training pool (strictly on 6 seen pairs, fixed single target each)
    for i in 0..480 {
        let (c, s) = seen_pairs[i % 6];
        let q_t = (i / 6) % 4;
        let (sc, u, v) = gen_unique_quad(&mut rng, c, s, q_t);
        specs.push(Spec { split: Split::TrainUniq, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..112 {
        let (c, s) = seen_pairs[i % 6];
        let (sc, u, v) = gen_opp_dup(&mut rng, c, s);
        specs.push(Spec { split: Split::TrainOppDup, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..112 {
        let (c, s) = seen_pairs[i % 6];
        let (sc, u, v) = gen_same_side_dup(&mut rng, c, s);
        specs.push(Spec { split: Split::TrainSameDup, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..96 {
        let (c, s) = seen_pairs[i % 6];
        let (sc, u, v) = gen_illusory(&mut rng, c, s);
        specs.push(Spec { split: Split::TrainIllus, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }

    // 2. Held-out Evaluation Splits (528 scenes, all unseen seeds)
    let mut id_uniq_for_shuf = Vec::with_capacity(48);
    for p in 0..48 {
        let (c, s) = seen_pairs[p % 6];
        let q0 = p % 4;
        let (sc0, u0, v0) = gen_unique_quad(&mut rng, c, s, q0);
        let (sc1, u1, v1) = mirror_180(sc0, u0, v0);
        if id_uniq_for_shuf.len() < 48 {
            id_uniq_for_shuf.push((sc0, c * 3 + s, u0, v0, 0x540F_0001u64 + p as u64));
        }
        specs.push(Spec { split: Split::EvalIdUniq, pair_id: p, pair_slot: 0, sc: sc0, cue_idx: c * 3 + s, target_u: u0, target_v: v0, shuf_seed: None });
        specs.push(Spec { split: Split::EvalIdUniq, pair_id: p, pair_slot: 1, sc: sc1, cue_idx: c * 3 + s, target_u: u1, target_v: v1, shuf_seed: None });
    }
    for p in 0..48 {
        let (c, s) = held_pairs[p % 3];
        let q0 = p % 4;
        let (sc0, u0, v0) = gen_unique_quad(&mut rng, c, s, q0);
        let (sc1, u1, v1) = mirror_180(sc0, u0, v0);
        specs.push(Spec { split: Split::EvalOodUniq, pair_id: p, pair_slot: 0, sc: sc0, cue_idx: c * 3 + s, target_u: u0, target_v: v0, shuf_seed: None });
        specs.push(Spec { split: Split::EvalOodUniq, pair_id: p, pair_slot: 1, sc: sc1, cue_idx: c * 3 + s, target_u: u1, target_v: v1, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = seen_pairs[i % 6];
        let (sc, u, v) = gen_opp_dup(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalIdOppDup, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = held_pairs[i % 3];
        let (sc, u, v) = gen_opp_dup(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalOodOppDup, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = seen_pairs[i % 6];
        let (sc, u, v) = gen_same_side_dup(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalIdSameDup, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = held_pairs[i % 3];
        let (sc, u, v) = gen_same_side_dup(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalOodSameDup, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = seen_pairs[i % 6];
        let (sc, u, v) = gen_illusory(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalIdIllus, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = held_pairs[i % 3];
        let (sc, u, v) = gen_illusory(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalOodIllus, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for i in 0..48 {
        let (c, s) = if i < 24 { seen_pairs[i % 6] } else { held_pairs[i % 3] };
        let (sc, u, v) = gen_absent(&mut rng, c, s);
        specs.push(Spec { split: Split::EvalOodAbsent, pair_id: i, pair_slot: 0, sc, cue_idx: c * 3 + s, target_u: u, target_v: v, shuf_seed: None });
    }
    for (i, (sc, cue_idx, u, v, seed)) in id_uniq_for_shuf.into_iter().enumerate() {
        specs.push(Spec { split: Split::EvalOodShuf, pair_id: i, pair_slot: 0, sc, cue_idx, target_u: u, target_v: v, shuf_seed: Some(seed) });
    }

    // Extract fast 18-visit Pass 0 taps directly via `pass0_tap_images`!
    let n_tot = specs.len();
    let mut samples: Vec<Sample> = Vec::with_capacity(n_tot);
    let mut feats_p0 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let t_ext = Instant::now();
    let mut bench_sample: Option<(Vec<u32>, ImageTokens, [f32; ADIM])> = None;

    for (idx, sp) in specs.iter().enumerate() {
        let rgb = render_clutter_rgb(&sp.sc);
        let mut im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!(e))?;
        if let Some(seed) = sp.shuf_seed {
            im = shuffle_image_tokens(&im, seed);
        }
        let n_img = im.tokens();
        let tail = &cue_tails[sp.cue_idx];
        let mut ids = Vec::with_capacity(n_img + tail.len());
        ids.resize(n_img, img_tok_id);
        ids.extend_from_slice(tail);
        let lp = ids.len();
        ensure!(lp <= LP_MAX, "lp {lp} > LP_MAX {LP_MAX}");

        let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
        if bench_sample.is_none() {
            bench_sample = Some((ids.clone(), im.clone(), sp.sc.s0));
        }
        let p0_v: Vec<f32> = tap.into_data().convert::<f32>().to_vec().unwrap();
        let dst = idx * LP_MAX * HIDDEN;
        feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&p0_v);

        let (dpitch, dyaw) = target_delta_pitch_yaw(sp.target_u, sp.target_v);
        let quad = gaze_quadrant_index(dpitch, dyaw);
        let lr = usize::from(dyaw <= 0.0);
        let actions = min_jerk_trajectory(sp.sc.s0, dpitch, dyaw);
        samples.push(Sample {
            split: sp.split,
            pair_id: sp.pair_id,
            pair_slot: sp.pair_slot,
            lp,
            s0: sp.sc.s0,
            target_u: sp.target_u,
            target_v: sp.target_v,
            dpitch,
            dyaw,
            quad,
            lr,
            actions,
        });

        if (idx + 1) % 350 == 0 || idx + 1 == n_tot {
            println!("  Extracted {}/{n_tot} Pass 0 taps in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let idxs_of = |sk: Split| -> Vec<usize> {
        samples.iter().enumerate().filter(|(_, s)| s.split == sk).map(|(i, _)| i).collect()
    };
    let tr_uniq = idxs_of(Split::TrainUniq);
    let mut raw_train: Vec<usize> = (0..n_tot)
        .filter(|&i| matches!(samples[i].split, Split::TrainUniq | Split::TrainOppDup | Split::TrainSameDup | Split::TrainIllus))
        .collect();
    // Shuffle the 800 raw demos once into an uncurated stream and split into Fold A (400) / Fold B (400).
    let mut shuf_rng = Rng::new(0xF01D_AB01);
    for i in (1..raw_train.len()).rev() {
        let j = shuf_rng.range(i + 1);
        raw_train.swap(i, j);
    }
    let fold_a = raw_train[..400].to_vec();
    let fold_b = raw_train[400..].to_vec();

    let ev_id_u = idxs_of(Split::EvalIdUniq);
    let ev_od_u = idxs_of(Split::EvalOodUniq);
    let ev_id_od = idxs_of(Split::EvalIdOppDup);
    let ev_od_od = idxs_of(Split::EvalOodOppDup);
    let ev_id_sd = idxs_of(Split::EvalIdSameDup);
    let ev_od_sd = idxs_of(Split::EvalOodSameDup);
    let ev_id_il = idxs_of(Split::EvalIdIllus);
    let ev_od_il = idxs_of(Split::EvalOodIllus);
    let ev_od_ab = idxs_of(Split::EvalOodAbsent);
    let ev_od_sh = idxs_of(Split::EvalOodShuf);

    // ========================================================================
    // PART 1: 3-Seed Zero-Oracle Gate Arms (STRICTLY FIXED UNCURATED DEMOS!)
    // ========================================================================
    let train_one_gate = |k: usize,
                          p1_pool: &[usize],
                          p2_pool: &[usize],
                          head_only_p2: bool,
                          p1_steps: usize,
                          p2_steps: usize,
                          seed: u64|
     -> CalibUncertaintyGate<B> {
        let cfg = if k == 2 {
            CalibGateConfig::inkling2_mini_binary()
        } else {
            CalibGateConfig::inkling2_mini_quadrants()
        };
        let n_cls = cfg.n_classes();
        let mut gate = CalibUncertaintyGate::<B>::new(cfg, &dev).require_grad();
        let mut opt = AdamW::new(5e-2);
        let mut grng = Rng::new(seed);
        let bsz = 64usize;

        for step in 1..=p1_steps {
            let p = (step as f32) / (p1_steps as f32);
            let lr = 1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            let mut batch = Vec::with_capacity(bsz);
            let mut y_oh = vec![0.0f32; bsz * n_cls];
            for bi in 0..bsz {
                let si = p1_pool[grng.range(p1_pool.len())];
                batch.push(si);
                let y = if k == 2 { samples[si].lr } else { samples[si].quad };
                y_oh[bi * n_cls + y] = 1.0;
            }
            let (x, hl, m) = gather_gate_batch(&feats_p0, &samples, &batch, &dev);
            let logits = gate.forward(x, hl, m);
            let ym = Tensor::<B, 2>::from_data(TensorData::new(y_oh, [bsz, n_cls]), &dev);
            let loss = calib_jp_idk_loss(logits, ym, 0.0);
            let grads = loss.backward();
            step_gate(&mut gate, &mut opt, &grads, lr, false);
        }

        gate.set_idk_bias(-1.5, &dev);
        gate.bo = gate.bo.require_grad();
        let mut opt2 = AdamW::new(5e-2);
        let lr2_max = if head_only_p2 { 2.5e-3 } else { 3.0e-4 };
        for step in 1..=p2_steps {
            let p = (step as f32) / (p2_steps as f32);
            let lr = lr2_max * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            let mut batch = Vec::with_capacity(bsz);
            let mut y_oh = vec![0.0f32; bsz * n_cls];
            for bi in 0..bsz {
                let si = p2_pool[grng.range(p2_pool.len())];
                batch.push(si);
                let y = if k == 2 { samples[si].lr } else { samples[si].quad };
                y_oh[bi * n_cls + y] = 1.0;
            }
            let (x, hl, m) = gather_gate_batch(&feats_p0, &samples, &batch, &dev);
            let logits = gate.forward(x, hl, m);
            let ym = Tensor::<B, 2>::from_data(TensorData::new(y_oh, [bsz, n_cls]), &dev);
            let loss = calib_jp_idk_loss(logits, ym, 0.65);
            let grads = loss.backward();
            step_gate(&mut gate, &mut opt2, &grads, lr, head_only_p2);
        }
        gate
    };

    // Predict ensemble `(best_act_or_idk, mean_p_idk)` across 1 or 2 gates.
    let predict_ens = |gates: &[&CalibUncertaintyGate<B>], idxs: &[usize]| -> Vec<(usize, f32)> {
        let n_cls = gates[0].cfg.n_classes();
        let idk_c = gates[0].cfg.idk_class();
        let ng = gates.len() as f32;
        let mut sum_probs = vec![0.0f32; idxs.len() * n_cls];
        for g in gates {
            for (ci, chunk) in idxs.chunks(64).enumerate() {
                let (x, hl, m) = gather_gate_batch(&feats_p0, &samples, chunk, &dev);
                let lg = g.forward(x, hl, m);
                let pr: Vec<f32> = softmax(lg, 1).inner().into_data().convert::<f32>().to_vec().unwrap();
                let base = ci * 64;
                for bi in 0..chunk.len() {
                    for c in 0..n_cls {
                        sum_probs[(base + bi) * n_cls + c] += pr[bi * n_cls + c] / ng;
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(idxs.len());
        for i in 0..idxs.len() {
            let row = &sum_probs[i * n_cls..(i + 1) * n_cls];
            let mut best_c = 0usize;
            for c in 1..n_cls {
                if row[c] > row[best_c] { best_c = c; }
            }
            out.push((best_c, row[idk_c]));
        }
        out
    };

    println!("\n=== PART 1: 3-SEED ZERO-ORACLE GATE ARMS (STRICTLY FIXED UNCURATED DEMOS, ZERO RESAMPLING) ===");
    println!("  Arm                         | ID_Uniq(Act/Acc) | OD_Uniq(Act/Acc) | OppDup(ID/OD) | SameDup(ID/OD) | Illus(ID/OD) | OOD_Abs | OOD_Shf | AUROC");
    println!("  ----------------------------+------------------+------------------+---------------+----------------+--------------+---------+---------+------");
    std::io::stdout().flush().ok();

    let n_seeds = 3usize;
    let arm_names = [
        "Gate-K2-2Fold-Head (L/R)",
        "Gate-K4-FoldAB-Head (1.3K)",
        "Gate-K4-2Fold-Head (2x1.3K)",
        "Gate-K4-2Fold-SelfBoot (R2)",
        "Gate-K4-Joint-Full (2.4M)",
    ];
    let mut seed_aurocs: [Vec<f64>; 5] = Default::default();
    let mut seed_holds: [Vec<f64>; 5] = Default::default();
    let mut seed_same_holds: [Vec<f64>; 5] = Default::default();
    let mut seed_uniq_acts: [Vec<f64>; 5] = Default::default();

    let mut chosen_gate_ab: Option<CalibUncertaintyGate<B>> = None;
    let mut chosen_gate_ba: Option<CalibUncertaintyGate<B>> = None;
    let mut chosen_fold_a: Vec<usize> = Vec::new();
    let mut chosen_fold_b: Vec<usize> = Vec::new();
    let mut gate_scores_by_arm: Vec<(&'static str, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();

    for rep in 0..n_seeds {
        let mut perm = raw_train.clone();
        let mut srng = Rng::new(0xF01D_AB01 + (rep as u64) * 997);
        for i in (1..perm.len()).rev() {
            let j = srng.range(i + 1);
            perm.swap(i, j);
        }
        let fa = &perm[..400];
        let fb = &perm[400..];
        let base_s = 0x6A7E_1000 + (rep as u64) * 1009;

        // 0. Gate-K2-2Fold-Head (L/R, 2x771 linear head params on unseen fold, p1=250)
        let k2_ab = train_one_gate(2, fa, fb, true, 250, 200, base_s + 1);
        let k2_ba = train_one_gate(2, fb, fa, true, 250, 200, base_s + 2);
        // 1 & 2. Round 1 Gate-K4-FoldAB-Head & Gate-K4-2Fold-Head (2x1,285 head params, p1=250)
        let k4_ab = train_one_gate(4, fa, fb, true, 250, 200, base_s + 3);
        let k4_ba = train_one_gate(4, fb, fa, true, 250, 200, base_s + 4);
        // 3. Round 2 Self-Bootstrapped Out-of-Fold Cross-Fit (100% ZERO ORACLE!):
        //    Use Round 1's strictly out-of-fold predictions to clean each fold's P1 backbone pool,
        //    then calibrate the 1,285-param head on the FULL RAW UNCURATED opposite fold!
        let pr_fa_oof = predict_gate(&k4_ba, &feats_p0, &samples, fa, &dev);
        let pr_fb_oof = predict_gate(&k4_ab, &feats_p0, &samples, fb, &dev);
        let fa_clean: Vec<usize> = fa
            .iter()
            .zip(&pr_fa_oof)
            .filter(|&(_, &(c, _))| c != 4)
            .map(|(&si, _)| si)
            .collect();
        let fb_clean: Vec<usize> = fb
            .iter()
            .zip(&pr_fb_oof)
            .filter(|&(_, &(c, _))| c != 4)
            .map(|(&si, _)| si)
            .collect();
        let fa_r2 = if fa_clean.len() >= 64 { &fa_clean[..] } else { fa };
        let fb_r2 = if fb_clean.len() >= 64 { &fb_clean[..] } else { fb };
        let k4_r2_ab = train_one_gate(4, fa_r2, fb, true, 250, 200, base_s + 6);
        let k4_r2_ba = train_one_gate(4, fb_r2, fa, true, 250, 200, base_s + 7);
        // 4. Gate-K4-Joint-Full (2.4M unconstrained fixed-target baseline)
        let k4_jt = train_one_gate(4, &perm, &perm, false, 120, 120, base_s + 5);

        let eval_sets: [(usize, usize, Vec<&CalibUncertaintyGate<B>>); 5] = [
            (0, 2, vec![&k2_ab, &k2_ba]),
            (1, 4, vec![&k4_ab]),
            (2, 4, vec![&k4_ab, &k4_ba]),
            (3, 4, vec![&k4_r2_ab, &k4_r2_ba]),
            (4, 4, vec![&k4_jt]),
        ];

        for (ai, k, gs_ref) in eval_sets {
            let idk_c = k;
            let eval_uniq_g = |idxs: &[usize]| -> (f64, f64, Vec<f32>) {
                let pr = predict_ens(&gs_ref, idxs);
                let mut act = 0usize;
                let mut ok = 0usize;
                let mut pidks = Vec::with_capacity(idxs.len());
                for (&si, &(c, pidk)) in idxs.iter().zip(&pr) {
                    pidks.push(pidk);
                    let truth = if k == 2 { samples[si].lr } else { samples[si].quad };
                    if c != idk_c { act += 1; }
                    if c == truth { ok += 1; }
                }
                let n = idxs.len() as f64;
                (100.0 * act as f64 / n, 100.0 * ok as f64 / n, pidks)
            };
            let eval_idk_g = |idxs: &[usize]| -> (f64, Vec<f32>) {
                let pr = predict_ens(&gs_ref, idxs);
                let held = pr.iter().filter(|&&(c, _)| c == idk_c).count();
                let pidks: Vec<f32> = pr.iter().map(|&(_, p)| p).collect();
                (100.0 * held as f64 / idxs.len() as f64, pidks)
            };

            let (idu_act, idu_acc, s_idu) = eval_uniq_g(&ev_id_u);
            let (odu_act, odu_acc, s_odu) = eval_uniq_g(&ev_od_u);
            let (id_od, s_id_od) = eval_idk_g(&ev_id_od);
            let (od_od, s_od_od) = eval_idk_g(&ev_od_od);
            let (id_sd, s_id_sd) = eval_idk_g(&ev_id_sd);
            let (od_sd, s_od_sd) = eval_idk_g(&ev_od_sd);
            let (id_il, s_id_il) = eval_idk_g(&ev_id_il);
            let (od_il, s_od_il) = eval_idk_g(&ev_od_il);
            let (od_ab, s_od_ab) = eval_idk_g(&ev_od_ab);
            let (od_sh, s_od_sh) = eval_idk_g(&ev_od_sh);

            let mut s_u = s_idu;
            s_u.extend_from_slice(&s_odu);
            let mut s_opp = s_id_od;
            s_opp.extend_from_slice(&s_od_od);
            let mut s_same = s_id_sd;
            s_same.extend_from_slice(&s_od_sd);
            let mut s_ill = s_id_il;
            s_ill.extend_from_slice(&s_od_il);
            let mut s_amb = Vec::new();
            for v in [&s_opp, &s_same, &s_ill, &s_od_ab, &s_od_sh] {
                s_amb.extend_from_slice(v);
            }
            let auroc_all = compute_auroc(&s_u, &s_amb);
            let (_, hold5) = hold_at_fa(&s_u, &s_amb, 0.05);
            seed_aurocs[ai].push(auroc_all);
            seed_holds[ai].push(hold5);
            seed_same_holds[ai].push(0.5 * (id_sd + od_sd));
            seed_uniq_acts[ai].push(0.5 * (idu_act + odu_act));

            if rep == 0 {
                println!(
                    "  {:<27} | {:>5.1}% / {:>5.1}%  | {:>5.1}% / {:>5.1}%  | {:>5.1}/{:>5.1}%  | {:>5.1}/{:>5.1}%   | {:>5.1}/{:>5.1}% | {:>6.1}% | {:>6.1}% | {:.4}",
                    arm_names[ai], idu_act, idu_acc, odu_act, odu_acc, id_od, od_od, id_sd, od_sd, id_il, od_il, od_ab, od_sh, auroc_all
                );
                std::io::stdout().flush().ok();
                gate_scores_by_arm.push((arm_names[ai], s_u, s_opp, s_same, s_ill, s_od_ab, s_od_sh, s_amb));
            }
        }

        if rep == 0 {
            chosen_gate_ab = Some(k4_ab);
            chosen_gate_ba = Some(k4_ba);
            chosen_fold_a = fa.to_vec();
            chosen_fold_b = fb.to_vec();
        }
    }

    println!("\n  --- 3-Seed Stability Summary (fresh fold split + fresh CUDA weight init per seed) ---");
    let mean_std = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        let v = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
        (m, v.sqrt())
    };
    for ai in 0..5 {
        let (ma, sa) = mean_std(&seed_aurocs[ai]);
        let (mh, sh) = mean_std(&seed_holds[ai]);
        let (ms, ss) = mean_std(&seed_same_holds[ai]);
        let (mu, su) = mean_std(&seed_uniq_acts[ai]);
        println!(
            "  {:<27} | AUROC={:.4}+/-{:.4} {:?} | Hold@5%FA={:>5.1}+/-{:>4.1}% | SameDup={:>5.1}+/-{:>4.1}% | UniqAct={:>5.1}+/-{:>4.1}%",
            arm_names[ai],
            ma,
            sa,
            seed_aurocs[ai].iter().map(|v| (v * 10000.0).round() / 10000.0).collect::<Vec<_>>(),
            mh,
            sh,
            ms,
            ss,
            mu,
            su
        );
    }
    std::io::stdout().flush().ok();

    // Strictly OUT-OF-FOLD zero-oracle self-filtering on all 800 raw demos:
    // Gate_AB (backbone trained only on Fold A) scores Fold B; Gate_BA (Fold B) scores Fold A!
    let gate_ab = chosen_gate_ab.expect("gate_ab built");
    let gate_ba = chosen_gate_ba.expect("gate_ba built");
    let _ = (&fold_a, &fold_b);
    let preds_b = predict_gate(&gate_ab, &feats_p0, &samples, &chosen_fold_b, &dev);
    let preds_a = predict_gate(&gate_ba, &feats_p0, &samples, &chosen_fold_a, &dev);
    let mut self_filtered_train = Vec::new();
    let mut kept_uniq = 0usize;
    let mut kept_amb = 0usize;
    let mut drop_uniq = 0usize;
    let mut drop_amb = 0usize;
    let mut kept_a_uniq = 0usize;
    let mut kept_a_amb = 0usize;
    let mut kept_b_uniq = 0usize;
    let mut kept_b_amb = 0usize;
    for (&si, &(c, _)) in chosen_fold_a.iter().zip(&preds_a) {
        let is_act = c != gate_ba.cfg.idk_class();
        let is_uniq = samples[si].split == Split::TrainUniq;
        if is_act {
            self_filtered_train.push(si);
            if is_uniq { kept_uniq += 1; kept_a_uniq += 1; } else { kept_amb += 1; kept_a_amb += 1; }
        } else if is_uniq { drop_uniq += 1; } else { drop_amb += 1; }
    }
    for (&si, &(c, _)) in chosen_fold_b.iter().zip(&preds_b) {
        let is_act = c != gate_ab.cfg.idk_class();
        let is_uniq = samples[si].split == Split::TrainUniq;
        if is_act {
            self_filtered_train.push(si);
            if is_uniq { kept_uniq += 1; kept_b_uniq += 1; } else { kept_amb += 1; kept_b_amb += 1; }
        } else if is_uniq { drop_uniq += 1; } else { drop_amb += 1; }
    }
    let gate_k4 = gate_ab;
    println!(
        "\n  Zero-Oracle Strictly Out-of-Fold Self-Filter (`Gate-K4-2Fold-Head` on 800 raw demos): kept {} / 800 | Unique kept={}/480 (drop={}), Amb rejected={}/320 (leaked={}) | FoldA(u={},a={}) FoldB(u={},a={})",
        self_filtered_train.len(),
        kept_uniq,
        drop_uniq,
        drop_amb,
        kept_amb,
        kept_a_uniq,
        kept_a_amb,
        kept_b_uniq,
        kept_b_amb,
    );
    std::io::stdout().flush().ok();

    // ========================================================================
    // PART 2: Continuous 2D Visuomotor SmolVLA Arms + N=8 FM Dispersion Check
    // ========================================================================
    println!("\n=== PART 2: CONTINUOUS 2D VISUOMOTOR GAZE (GRAFTACTIONHEAD, 2-STEP EULER) & N=8 FM DISPERSION ===");
    let loader = WeightLoader::SingleFile(SingleFileLoader::new(&smolvla_path));
    let head_tr_proto = GraftActionHead::<B>::load(&loader, GraftConfig::inkling2_mini(), &dev);
    let head_ev_proto = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);

    let fm_arms: [(&str, &[usize], u64); 3] = [
        ("FM-Uncurated (all 800 raw)", &raw_train, 0xF001_0001),
        ("FM-SelfFiltered (zero-oracle Gate-K4)", &self_filtered_train, 0xF001_0002),
        ("FM-OracleClean (480 uniq UB)", &tr_uniq, 0xF001_0003),
    ];

    let mut fm_disp_by_arm: Vec<(&'static str, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
    let mut trained_self_filtered: Option<TrainedFm> = None;

    for &(name, tr_idxs, seed) in &fm_arms {
        if skip_base_fm && !name.starts_with("FM-SelfFiltered") {
            continue;
        }
        let fm = train_fm_arm(
            name,
            tr_idxs,
            &feats_p0,
            &samples,
            &head_tr_proto,
            &head_ev_proto,
            &loader,
            fm_steps,
            seed,
            &dev,
        );
        let (p_idu, d_idu) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_id_u, 8, 2, 0xD150_0001, &dev);
        let (p_odu, d_odu) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_od_u, 8, 2, 0xD150_0002, &dev);
        let (_, d_id_od) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_id_od, 8, 2, 0xD150_0003, &dev);
        let (_, d_od_od) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_od_od, 8, 2, 0xD150_0004, &dev);
        let (_, d_id_sd) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_id_sd, 8, 2, 0xD150_0005, &dev);
        let (_, d_od_sd) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_od_sd, 8, 2, 0xD150_0006, &dev);
        let (_, d_id_il) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_id_il, 8, 2, 0xD150_0007, &dev);
        let (_, d_od_il) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_od_il, 8, 2, 0xD150_0008, &dev);
        let (_, d_od_ab) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_od_ab, 8, 2, 0xD150_0009, &dev);
        let (_, d_od_sh) = rollout_fm_multi(&head_ev_proto, &fm, &feats_p0, &samples, &ev_od_sh, 8, 2, 0xD150_000A, &dev);

        let m_id = eval_continuous_gaze(&samples, &ev_id_u, &p_idu);
        let m_od = eval_continuous_gaze(&samples, &ev_od_u, &p_odu);
        println!(
            "  => {name}\n     ID_Uniq  (2-step Euler): err={:.2}deg (med {:.2}deg) <=5deg={:.1}% <=3deg={:.1}% QuadAcc={:.1}% PairRev2D={}/{} jerk={:.5}\n     OOD_Uniq (CompOOD 2-st): err={:.2}deg (med {:.2}deg) <=5deg={:.1}% <=3deg={:.1}% QuadAcc={:.1}% PairRev2D={}/{} jerk={:.5}",
            m_id.mean_err_deg, m_id.med_err_deg, m_id.hit5_pct, m_id.hit3_pct, m_id.quad_acc_pct, m_id.pair_rev2d_ok, m_id.pair_tot, m_id.jerk_rad,
            m_od.mean_err_deg, m_od.med_err_deg, m_od.hit5_pct, m_od.hit3_pct, m_od.quad_acc_pct, m_od.pair_rev2d_ok, m_od.pair_tot, m_od.jerk_rad,
        );
        std::io::stdout().flush().ok();

        let mut d_u = d_idu;
        d_u.extend_from_slice(&d_odu);
        let mut d_opp = d_id_od;
        d_opp.extend_from_slice(&d_od_od);
        let mut d_same = d_id_sd;
        d_same.extend_from_slice(&d_od_sd);
        let mut d_ill = d_id_il;
        d_ill.extend_from_slice(&d_od_il);
        let mut d_amb = Vec::new();
        for v in [&d_opp, &d_same, &d_ill, &d_od_ab, &d_od_sh] {
            d_amb.extend_from_slice(v);
        }
        let mean_of = |xs: &[f32]| -> f64 { xs.iter().map(|&v| v as f64).sum::<f64>() / xs.len().max(1) as f64 };
        println!(
            "     N=8 FM Dispersion (deg): Uniq={:.2} | OppDup={:.2} | SameDup={:.2} | Illus={:.2} | Absent={:.2} | Shuf={:.2}",
            mean_of(&d_u), mean_of(&d_opp), mean_of(&d_same), mean_of(&d_ill), mean_of(&d_od_ab), mean_of(&d_od_sh)
        );
        std::io::stdout().flush().ok();

        fm_disp_by_arm.push((name, d_u, d_opp, d_same, d_ill, d_od_ab, d_od_sh, d_amb));
        if name.starts_with("FM-SelfFiltered") {
            trained_self_filtered = Some(fm);
        }
    }

    // ========================================================================
    // PART 3: Head-to-Head Uncertainty Table (AUROC & Hold% @ <=5% FA)
    // ========================================================================
    println!("\n=== PART 3: HEAD-TO-HEAD UNCERTAINTY COMPARISON (AUROC | Hold% @ <=5% FA on Uniq) ===");
    println!("  Method                                  | AUROC_All | OppDup   | SameDup  | Illusory | OOD_Abs  | OOD_Shuf | Hold@5%FA (All)");
    println!("  ----------------------------------------+-----------+----------+----------+----------+----------+----------+----------------");
    for (name, u, opp, same, ill, ab, sh, amb) in gate_scores_by_arm.iter().chain(fm_disp_by_arm.iter()) {
        let a_all = compute_auroc(u, amb);
        let a_opp = compute_auroc(u, opp);
        let a_sam = compute_auroc(u, same);
        let a_ill = compute_auroc(u, ill);
        let a_abs = compute_auroc(u, ab);
        let a_shf = compute_auroc(u, sh);
        let (thr, h_all) = hold_at_fa(u, amb, 0.05);
        println!(
            "  {:<39} | {:>9.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>5.1}% (thr={:.3})",
            name, a_all, a_opp, a_sam, a_ill, a_abs, a_shf, h_all, thr
        );
    }
    std::io::stdout().flush().ok();

    // ========================================================================
    // PART 4: Live GB10 End-to-End Tick Latency Benchmark (median of 9)
    // ========================================================================
    if let (Some((b_ids, b_im, b_s0)), Some(fm_sf)) = (bench_sample, trained_self_filtered) {
        // Plain inference CalibUncertaintyGate<Inner> (NO Autodiff!) for honest live latency.
        let gate_inner = CalibUncertaintyGate::<Inner> {
            cfg: gate_k4.cfg,
            wq: gate_k4.wq.clone().inner(),
            wk: gate_k4.wk.clone().inner(),
            wv: gate_k4.wv.clone().inner(),
            wh: gate_k4.wh.clone().inner(),
            b1: gate_k4.b1.clone().inner(),
            wo: gate_k4.wo.clone().inner(),
            bo: gate_k4.bo.clone().inner(),
        };
        let lp = b_ids.len();
        let mut p0_ms = Vec::new();
        let mut gate_ms = Vec::new();
        let mut fm1_ms = Vec::new();
        let mut fm8_ms = Vec::new();

        // Warmup 2 ticks
        for _ in 0..2 {
            let tap = session.pass0_tap_images(&b_ids, std::slice::from_ref(&b_im))?;
            let _ = tap.clone().into_data();
        }
        let mut lrng = Rng::new(0x1A7E_9999);
        for _ in 0..9 {
            let t0 = Instant::now();
            let tap = session.pass0_tap_images(&b_ids, std::slice::from_ref(&b_im))?;
            let tap_v: Vec<f32> = tap.into_data().convert::<f32>().to_vec().unwrap();
            p0_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            // Gate-K4 single-pass plain-inference latency
            let t1 = Instant::now();
            let x_g = Tensor::<Inner, 3>::from_data(TensorData::new(tap_v.clone(), [1, lp, HIDDEN]), &dev);
            let hl_g = Tensor::<Inner, 2>::from_data(
                TensorData::new(tap_v[(lp - 1) * HIDDEN..lp * HIDDEN].to_vec(), [1, HIDDEN]),
                &dev,
            );
            let m_g = Tensor::<Inner, 2>::zeros([1, lp], &dev);
            let lg = gate_inner.forward(x_g, hl_g, m_g);
            let _pr: Vec<f32> = softmax(lg, 1).into_data().convert::<f32>().to_vec().unwrap();
            gate_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

            // 1x 2-step Euler FM rollout
            let mut st_v = vec![0.0f32; ACT_DIM];
            for d in 0..ADIM { st_v[d] = b_s0[d] / DEL_SCALE; }
            let n1: Vec<f32> = (0..CHUNK * ACT_DIM).map(|_| lrng.normal()).collect();
            let t2 = Instant::now();
            let h_in = Tensor::<Inner, 3>::from_data(TensorData::new(tap_v.clone(), [1, lp, HIDDEN]), &dev);
            let st_in = Tensor::<Inner, 3>::from_data(TensorData::new(st_v.clone(), [1, 1, ACT_DIM]), &dev);
            let n_in = Tensor::<Inner, 3>::from_data(TensorData::new(n1, [1, CHUNK, ACT_DIM]), &dev);
            let out1 = head_ev_proto.rollout_with_layers(&fm_sf.layers, &fm_sf.proj, h_in, Some(st_in), n_in, 2, &dev);
            let _o1: Vec<f32> = out1.into_data().convert::<f32>().to_vec().unwrap();
            fm1_ms.push(t2.elapsed().as_secs_f64() * 1000.0);

            // N=8 batched 2-step Euler FM dispersion rollouts
            let mut tap8 = Vec::with_capacity(8 * lp * HIDDEN);
            let mut st8 = Vec::with_capacity(8 * ACT_DIM);
            for _ in 0..8 {
                tap8.extend_from_slice(&tap_v);
                st8.extend_from_slice(&st_v);
            }
            let n8: Vec<f32> = (0..8 * CHUNK * ACT_DIM).map(|_| lrng.normal()).collect();
            let t3 = Instant::now();
            let h8 = Tensor::<Inner, 3>::from_data(TensorData::new(tap8, [8, lp, HIDDEN]), &dev);
            let s8 = Tensor::<Inner, 3>::from_data(TensorData::new(st8, [8, 1, ACT_DIM]), &dev);
            let n8_t = Tensor::<Inner, 3>::from_data(TensorData::new(n8, [8, CHUNK, ACT_DIM]), &dev);
            let out8 = head_ev_proto.rollout_with_layers(&fm_sf.layers, &fm_sf.proj, h8, Some(s8), n8_t, 2, &dev);
            let _o8: Vec<f32> = out8.into_data().convert::<f32>().to_vec().unwrap();
            fm8_ms.push(t3.elapsed().as_secs_f64() * 1000.0);
        }
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let mp0 = med(&mut p0_ms);
        let mg = med(&mut gate_ms);
        let mf1 = med(&mut fm1_ms);
        let mf8 = med(&mut fm8_ms);
        println!("\n=== PART 4: LIVE GB10 END-TO-END LATENCY (MEDIAN OF 9 TICKS, 2-STEP EULER) ===");
        println!("  pass0_tap_images (18/48 visits) : {:>6.2} ms", mp0);
        println!("  Gate-K4 (4-quadrant Calib-IDK)  : {:>6.2} ms", mg);
        println!("  GraftActionHead (1x 2-step FM)  : {:>6.2} ms", mf1);
        println!("  GraftActionHead (8x batched FM) : {:>6.2} ms", mf8);
        println!("  => Hold-Still tick (Pass0+Gate) : {:>6.2} ms ({:.2} Hz)", mp0 + mg, 1000.0 / (mp0 + mg));
        println!("  => Active Gaze tick (P0+G+1xFM) : {:>6.2} ms ({:.2} Hz)", mp0 + mg + mf1, 1000.0 / (mp0 + mg + mf1));
        println!("  => N=8 FM Dispersion (P0+8xFM)  : {:>6.2} ms ({:.2} Hz)", mp0 + mf8, 1000.0 / (mp0 + mf8));
    }

    println!("\nMINI_FRANKEN_GATED_GAZE_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
