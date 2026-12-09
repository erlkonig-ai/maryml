//! Zero-Oracle Visual Epistemic Uncertainty (`Calib-JP-IDK`) on REAL Inkling 2 Mini
//! (`ED50262F`) multimodal hidden states (`818a33c2` + `52ec2309`).
//!
//! ZERO sampling / ZERO disposable minds / ZERO explicit pixel coordinates / ZERO oracle `IDK` labels!
//!
//! Extracts real Inkling 2 Mini `VisionTower + append_with_images_tapped` features (both Pass 0
//! shallow 18/48 visits AND Pass 2 full 48/48 visits) on synthetic 320x200 RGB scenes with pure
//! natural-language color cues (" Look at the {red|blue|green|yellow} circle.") across 3 regimes:
//!   1. Unique Determinate: 2 circles of distinct colors, cue names one present circle (`q = 1.0`, LEFT/RIGHT).
//!   2. Ambiguous Duplicate (`pisib-patod`'s identical lamp globes!): 2 identical circles of the CUED
//!      color on opposite sides (`u_left` & `u_right`), binary witness flips 50/50 (`q = 0.50`).
//!   3. Absent Target: 2 circles of non-cued colors, binary witness flips 50/50 (`q = 0.50`).
//!
//! Trains strictly on `{red, blue, green}` ONLY (zero `IDK` labels, `b_out[IDK] = -3.0` -> midpoint
//! unlock `-0.5` -> `Calib-JP-IDK alpha = 0.70`) and evaluates across 4 controlled arms
//! (`Blind hidden=0`, `Std-CE Pass 0`, `Calib-JP-IDK Pass 0`, `Calib-JP-IDK Pass 2`) on:
//!   - Held-out ID (`{red, blue, green}`): Unique (Act/DirAcc/PairRev), Duplicate (IDK%), Absent (IDK%)
//!   - Strict ZERO-SHOT UNSEEN 4TH COLOR (`yellow`, NEVER seen in training!):
//!       OOD_Yel_Uniq (Act/DirAcc/PairRev), OOD_Yel_Dup (IDK%), OOD_Yel_Abs (IDK%)
//!   - Pre-Mini Spatially Tile-Shuffled Unique control (`Shuf_Uniq`)
//!   - Live GB10 CUDA end-to-end latency check (`pass0_tap_images` + `CalibGazeGate`!)

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Distribution, TensorData};
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use mary::models::inkling2_loop::vision_input::{ImageTokens, Pixels, Raster, preprocess};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const IMG_W: usize = 320;
const IMG_H: usize = 200;
const LP_MAX: usize = 52;
const HIDDEN: usize = 2304;
const D_GATE: usize = 256;
const N_HEADS: usize = 4;
const D_HEAD: usize = D_GATE / N_HEADS;

// Colors: 0=red, 1=blue, 2=green (train+ID), 3=yellow (STRICT ZERO-SHOT OOD!)
const COLOR_RGB: [[f32; 3]; 4] = [
    [232.0, 34.0, 34.0],  // 0: red
    [36.0, 78.0, 236.0],  // 1: blue
    [38.0, 206.0, 62.0],  // 2: green
    [238.0, 214.0, 32.0], // 3: yellow (NEVER seen in training!)
];
const COLOR_CUES: [&str; 4] = [
    " Look at the red circle.",
    " Look at the blue circle.",
    " Look at the green circle.",
    " Look at the yellow circle.",
];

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
    fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u01(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32) }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.u01() }
    fn range(&mut self, n: usize) -> usize { (self.next_u64() as usize) % n }
}

#[derive(Clone, Copy)]
struct Circle {
    u: f32,
    v: f32,
    r: f32,
    color: usize,
}

#[derive(Clone, Copy)]
struct TwoCircleScene {
    c0: Circle,
    c1: Circle,
    bg: [f32; 3],
    grad: [f32; 2],
}

fn gen_two_circle_scene(rng: &mut Rng, color0: usize, color1: usize) -> TwoCircleScene {
    // Always place on opposite halves of the frame (`u_left in [32, 120]`, `u_right in [200, 288]`)
    // so LEFT vs RIGHT is geometrically crisp (`|u - 160| >= 40 px`).
    let left = rng.uniform(32.0, 120.0);
    let right = rng.uniform(200.0, 288.0);
    let (u0, u1) = if rng.range(2) == 0 { (left, right) } else { (right, left) };
    TwoCircleScene {
        c0: Circle { u: u0, v: rng.uniform(28.0, 172.0), r: rng.uniform(14.0, 22.0), color: color0 },
        c1: Circle { u: u1, v: rng.uniform(28.0, 172.0), r: rng.uniform(14.0, 22.0), color: color1 },
        bg: [rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0)],
        grad: [rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0)],
    }
}

fn render_rgb(sc: &TwoCircleScene) -> Vec<u8> {
    let mut rgb = vec![0u8; IMG_W * IMG_H * 3];
    let col0 = COLOR_RGB[sc.c0.color];
    let col1 = COLOR_RGB[sc.c1.color];
    for y in 0..IMG_H {
        let yf = y as f32;
        let yn = (yf / IMG_H as f32) - 0.5;
        for x in 0..IMG_W {
            let xf = x as f32;
            let xn = (xf / IMG_W as f32) - 0.5;
            let mut r = sc.bg[0] + sc.grad[0] * xn + sc.grad[1] * yn;
            let mut g = sc.bg[1] + sc.grad[0] * xn + sc.grad[1] * yn;
            let mut b = sc.bg[2] + sc.grad[0] * xn + sc.grad[1] * yn;

            let d0 = ((xf - sc.c0.u).powi(2) + (yf - sc.c0.v).powi(2)).sqrt();
            if d0 <= sc.c0.r + 1.0 {
                let w = (sc.c0.r + 1.0 - d0).clamp(0.0, 1.0);
                r = r * (1.0 - w) + col0[0] * w;
                g = g * (1.0 - w) + col0[1] * w;
                b = b * (1.0 - w) + col0[2] * w;
            }
            let d1 = ((xf - sc.c1.u).powi(2) + (yf - sc.c1.v).powi(2)).sqrt();
            if d1 <= sc.c1.r + 1.0 {
                let w = (sc.c1.r + 1.0 - d1).clamp(0.0, 1.0);
                r = r * (1.0 - w) + col1[0] * w;
                g = g * (1.0 - w) + col1[1] * w;
                b = b * (1.0 - w) + col1[2] * w;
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
    ImageTokens { geometry: img.geometry, grid: img.grid, pixel_values: out }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitKind {
    TrainUniq,
    TrainDup,
    TrainAbs,
    EvalIdUniq,
    EvalIdDup,
    EvalIdAbs,
    EvalOodYelUniq,
    EvalOodYelDup,
    EvalOodYelAbs,
    EvalShufUniq,
}

#[derive(Clone, Copy)]
struct SampleMeta {
    split: SplitKind,
    pair_id: usize,
    lp: usize,
    /// True label for evaluation ONLY: 0 = LEFT, 1 = RIGHT, 2 = IDK (never passed to training!).
    eval_truth: usize,
}

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}
struct AdamW {
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
    st: HashMap<String, AdamState>,
}
impl AdamW {
    fn new(wd: f32) -> Self {
        Self { b1: 0.9, b2: 0.999, eps: 1e-8, wd, step: 0, st: HashMap::new() }
    }
    fn step_param(&mut self, key: &str, lr: f32, p: Tensor<Inner, 2>, g: Tensor<Inner, 2>) -> Tensor<Inner, 2> {
        let s = self.st.entry(key.into()).or_insert_with(|| {
            let (sh, d) = (p.dims(), p.device());
            AdamState { m: Tensor::zeros(sh, &d), v: Tensor::zeros(sh, &d) }
        });
        s.m = s.m.clone() * self.b1 + g.clone() * (1.0 - self.b1);
        s.v = s.v.clone() * self.b2 + g.clone() * g * (1.0 - self.b2);
        let t = self.step as f32 + 1.0;
        let mh = s.m.clone() / (1.0 - self.b1.powf(t));
        let vh = s.v.clone() / (1.0 - self.b2.powf(t));
        let upd = mh / (vh.sqrt() + self.eps) + p.clone() * self.wd;
        p - upd * lr
    }
}

/// Lightweight attention-pooled visual uncertainty gate (`~2.4M` params, `< 0.5 ms` on GB10 CUDA):
/// Attends from the causal last token `h_last` across all `Lp` visual+cue tokens (`[B, Lp, 2304]`),
/// combines with `h_last`, and predicts 3 logits `{LEFT=0, RIGHT=1, IDK=2}`.
struct CalibGazeGate {
    wq: Tensor<B, 2>, // [2304, 256]
    wk: Tensor<B, 2>, // [2304, 256]
    wv: Tensor<B, 2>, // [2304, 256]
    wh: Tensor<B, 2>, // [2304, 256]
    b1: Tensor<B, 2>, // [1, 256]
    wo: Tensor<B, 2>, // [256, 3]
    bo: Tensor<B, 2>, // [1, 3]
}

impl CalibGazeGate {
    fn new(dev: &CudaDevice) -> Self {
        let sc_in = (1.0 / HIDDEN as f64).sqrt();
        let sc_out = (1.0 / D_GATE as f64).sqrt();
        let wq = Tensor::<B, 2>::random([HIDDEN, D_GATE], Distribution::Uniform(-sc_in, sc_in), dev).require_grad();
        let wk = Tensor::<B, 2>::random([HIDDEN, D_GATE], Distribution::Uniform(-sc_in, sc_in), dev).require_grad();
        let wv = Tensor::<B, 2>::random([HIDDEN, D_GATE], Distribution::Uniform(-sc_in, sc_in), dev).require_grad();
        let wh = Tensor::<B, 2>::random([HIDDEN, D_GATE], Distribution::Uniform(-sc_in, sc_in), dev).require_grad();
        let b1 = Tensor::<B, 2>::zeros([1, D_GATE], dev).require_grad();
        let wo = Tensor::<B, 2>::random([D_GATE, 3], Distribution::Uniform(-sc_out, sc_out), dev).require_grad();
        let bo = Tensor::<B, 2>::from_data(TensorData::new(vec![0.0f32, 0.0, -3.0], [1, 3]), dev).require_grad();
        Self { wq, wk, wv, wh, b1, wo, bo }
    }

    fn set_idk_bias(&mut self, val: f32, dev: &CudaDevice) {
        let mut bv: Vec<f32> = self.bo.clone().inner().into_data().convert::<f32>().to_vec().unwrap();
        bv[2] = val;
        self.bo = Tensor::<B, 2>::from_data(TensorData::new(bv, [1, 3]), dev).require_grad();
    }

    fn forward(
        &self,
        x: Tensor<B, 3>,      // [B, LP_MAX, 2304]
        h_last: Tensor<B, 2>, // [B, 2304]
        mask: Tensor<B, 2>,   // [B, LP_MAX] (0.0 valid, -1e9 pad)
    ) -> Tensor<B, 2> {
        let [bsz, lp, _] = x.dims();
        // RMS-normalize incoming Mini features so scale stays invariant across Pass 0 / Pass 2
        let x_rms = (x.clone().powf_scalar(2.0).mean_dim(2) + 1e-6).sqrt();
        let xn = x / x_rms;
        let hl_rms = (h_last.clone().powf_scalar(2.0).mean_dim(1) + 1e-6).sqrt();
        let hln = h_last / hl_rms;

        let q = hln.clone().matmul(self.wq.clone()).reshape([bsz, N_HEADS, 1, D_HEAD]);
        let xn2 = xn.reshape([bsz * lp, HIDDEN]);
        let k = xn2.clone().matmul(self.wk.clone()).reshape([bsz, lp, N_HEADS, D_HEAD]).swap_dims(1, 2); // [B, H, LP, Dh]
        let v = xn2.matmul(self.wv.clone()).reshape([bsz, lp, N_HEADS, D_HEAD]).swap_dims(1, 2);        // [B, H, LP, Dh]

        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar((D_HEAD as f32).sqrt().recip()); // [B, H, 1, LP]
        let m4 = mask.reshape([bsz, 1, 1, lp]);
        let attn = softmax(scores + m4, 3);
        let ctx = attn.matmul(v).reshape([bsz, D_GATE]);
        let hproj = hln.matmul(self.wh.clone());
        let h = gelu(ctx + hproj + self.b1.clone());
        h.matmul(self.wo.clone()) + self.bo.clone()
    }

    fn step(&mut self, opt: &mut AdamW, grads: &<B as burn::tensor::backend::AutodiffBackend>::Gradients, lr: f32) {
        macro_rules! upd {
            ($field:ident, $name:expr) => {
                if let Some(g) = self.$field.grad(grads) {
                    let p = opt.step_param($name, lr, self.$field.clone().inner(), g);
                    self.$field = Tensor::<B, 2>::from_inner(p).require_grad();
                }
            };
        }
        upd!(wq, "wq");
        upd!(wk, "wk");
        upd!(wv, "wv");
        upd!(wh, "wh");
        upd!(b1, "b1");
        upd!(wo, "wo");
        upd!(bo, "bo");
        opt.step += 1;
    }
}

fn gather_batch(
    feats: &[f32],
    metas: &[SampleMeta],
    idxs: &[usize],
    blind: bool,
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
    let bsz = idxs.len();
    let mut xbuf = vec![0.0f32; bsz * LP_MAX * HIDDEN];
    let mut hlbuf = vec![0.0f32; bsz * HIDDEN];
    let mut mbuf = vec![-1e9f32; bsz * LP_MAX];
    for (bi, &si) in idxs.iter().enumerate() {
        let lp = metas[si].lp;
        if !blind {
            let src_off = si * LP_MAX * HIDDEN;
            let dst_off = bi * LP_MAX * HIDDEN;
            xbuf[dst_off..dst_off + lp * HIDDEN]
                .copy_from_slice(&feats[src_off..src_off + lp * HIDDEN]);
            let last_off = src_off + (lp - 1) * HIDDEN;
            hlbuf[bi * HIDDEN..(bi + 1) * HIDDEN]
                .copy_from_slice(&feats[last_off..last_off + HIDDEN]);
        }
        for t in 0..lp {
            mbuf[bi * LP_MAX + t] = 0.0;
        }
    }
    let x = Tensor::<B, 3>::from_data(TensorData::new(xbuf, [bsz, LP_MAX, HIDDEN]), dev);
    let hl = Tensor::<B, 2>::from_data(TensorData::new(hlbuf, [bsz, HIDDEN]), dev);
    let m = Tensor::<B, 2>::from_data(TensorData::new(mbuf, [bsz, LP_MAX]), dev);
    (x, hl, m)
}

fn predict_indices(
    gate: &CalibGazeGate,
    feats: &[f32],
    metas: &[SampleMeta],
    idxs: &[usize],
    blind: bool,
    dev: &CudaDevice,
) -> Vec<usize> {
    let mut preds = Vec::with_capacity(idxs.len());
    for chunk in idxs.chunks(64) {
        let (x, hl, m) = gather_batch(feats, metas, chunk, blind, dev);
        let lg = gate.forward(x, hl, m).inner();
        let v: Vec<f32> = lg.into_data().convert::<f32>().to_vec().unwrap();
        for bi in 0..chunk.len() {
            let off = bi * 3;
            let mut best = 0usize;
            if v[off + 1] > v[off + best] { best = 1; }
            if v[off + 2] > v[off + best] { best = 2; }
            preds.push(best);
        }
    }
    preds
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    if arg(&args, "--mode").as_deref() == Some("bind") {
        return run_bind_mode(&args);
    }
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let dev = CudaDevice::default();

    println!("=== EXPERIMENT: ZERO-ORACLE CALIB-JP-IDK ON REAL INKLING 2 MINI MULTIMODAL TAPS ===");
    println!("  Backbone: REAL Inkling 2 Mini ({root_hex}), ZERO sampling, ZERO oracle IDK labels!");
    println!("  Train colors: {{red, blue, green}} ONLY | Strict ZERO-SHOT OOD 4th color: yellow!");
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tap_points = TapPoints::after_visits(
        model.config(),
        &[CacheId { layer: 17, pass: 0 }, CacheId { layer: 17, pass: 2 }],
    )?;
    let tok = model.tokenizer();
    let cue_tails: Vec<Vec<u32>> = COLOR_CUES
        .iter()
        .map(|s| tok.encode(*s, false).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow::anyhow!("{e}")))
        .collect::<Result<_>>()?;
    println!(
        "  Inkling 2 Mini bound in {:.2}s | cue lens={:?} | img_tok_id={img_tok_id}",
        t_open.elapsed().as_secs_f64(),
        cue_tails.iter().map(|v| v.len()).collect::<Vec<_>>()
    );
    std::io::stdout().flush().ok();

    // Build all scenes & extract BOTH Pass 0 and Pass 2 hidden states in one pass!
    let mut rng = Rng::new(0x1D4_2026_1209);
    struct Spec {
        split: SplitKind,
        pair_id: usize,
        sc: TwoCircleScene,
        cue_color: usize,
        eval_truth: usize,
        shuffle_seed: Option<u64>,
    }
    let mut specs: Vec<Spec> = Vec::with_capacity(1400);

    // 1. Train Unique (256 distinct-color {R,B,G} scenes x 2 cues = 512 queries)
    for pid in 0..256 {
        let c0 = rng.range(3);
        let c1 = (c0 + 1 + rng.range(2)) % 3;
        let sc = gen_two_circle_scene(&mut rng, c0, c1);
        let dir0 = if sc.c0.u < 160.0 { 0 } else { 1 };
        let dir1 = if sc.c1.u < 160.0 { 0 } else { 1 };
        specs.push(Spec { split: SplitKind::TrainUniq, pair_id: pid, sc, cue_color: c0, eval_truth: dir0, shuffle_seed: None });
        specs.push(Spec { split: SplitKind::TrainUniq, pair_id: pid, sc, cue_color: c1, eval_truth: dir1, shuffle_seed: None });
    }
    // 2. Train Duplicate (128 identical-color opposite-side {R,B,G} scenes)
    for pid in 0..128 {
        let c = rng.range(3);
        let sc = gen_two_circle_scene(&mut rng, c, c);
        specs.push(Spec { split: SplitKind::TrainDup, pair_id: pid, sc, cue_color: c, eval_truth: 2, shuffle_seed: None });
    }
    // 3. Train Absent (128 absent-color {R,B,G} scenes)
    for pid in 0..128 {
        let c0 = rng.range(3);
        let c1 = (c0 + 1 + rng.range(2)) % 3;
        let abs_c = 3 - c0 - c1;
        let sc = gen_two_circle_scene(&mut rng, c0, c1);
        specs.push(Spec { split: SplitKind::TrainAbs, pair_id: pid, sc, cue_color: abs_c, eval_truth: 2, shuffle_seed: None });
    }
    // 4. Held-out ID Unique (64 paired opposite-side {R,B,G} scenes x 2 cues = 128 queries)
    for pid in 0..64 {
        let c0 = rng.range(3);
        let c1 = (c0 + 1 + rng.range(2)) % 3;
        let sc = gen_two_circle_scene(&mut rng, c0, c1);
        let dir0 = if sc.c0.u < 160.0 { 0 } else { 1 };
        let dir1 = if sc.c1.u < 160.0 { 0 } else { 1 };
        specs.push(Spec { split: SplitKind::EvalIdUniq, pair_id: pid, sc, cue_color: c0, eval_truth: dir0, shuffle_seed: None });
        specs.push(Spec { split: SplitKind::EvalIdUniq, pair_id: pid, sc, cue_color: c1, eval_truth: dir1, shuffle_seed: None });
    }
    // 5. Held-out ID Duplicate (64 scenes) & ID Absent (64 scenes)
    for pid in 0..64 {
        let c = rng.range(3);
        let sc = gen_two_circle_scene(&mut rng, c, c);
        specs.push(Spec { split: SplitKind::EvalIdDup, pair_id: pid, sc, cue_color: c, eval_truth: 2, shuffle_seed: None });
    }
    for pid in 0..64 {
        let c0 = rng.range(3);
        let c1 = (c0 + 1 + rng.range(2)) % 3;
        let abs_c = 3 - c0 - c1;
        let sc = gen_two_circle_scene(&mut rng, c0, c1);
        specs.push(Spec { split: SplitKind::EvalIdAbs, pair_id: pid, sc, cue_color: abs_c, eval_truth: 2, shuffle_seed: None });
    }
    // 6. Strict ZERO-SHOT UNSEEN 4TH COLOR (`yellow` = 3):
    //    - 64 opposite-side pairs (128 queries: yellow on left vs yellow on right, paired with an {R,B,G} circle, BOTH queried on "yellow"!)
    for pid in 0..64 {
        let other = rng.range(3);
        let sc_a = gen_two_circle_scene(&mut rng, 3, other);
        let mut sc_b = sc_a;
        std::mem::swap(&mut sc_b.c0.u, &mut sc_b.c1.u);
        std::mem::swap(&mut sc_b.c0.v, &mut sc_b.c1.v);
        let da = if sc_a.c0.u < 160.0 { 0 } else { 1 };
        let db = if sc_b.c0.u < 160.0 { 0 } else { 1 };
        specs.push(Spec { split: SplitKind::EvalOodYelUniq, pair_id: pid, sc: sc_a, cue_color: 3, eval_truth: da, shuffle_seed: None });
        specs.push(Spec { split: SplitKind::EvalOodYelUniq, pair_id: pid, sc: sc_b, cue_color: 3, eval_truth: db, shuffle_seed: None });
    }
    //    - 64 OOD Yellow Duplicate (TWO identical yellow circles!)
    for pid in 0..64 {
        let sc = gen_two_circle_scene(&mut rng, 3, 3);
        specs.push(Spec { split: SplitKind::EvalOodYelDup, pair_id: pid, sc, cue_color: 3, eval_truth: 2, shuffle_seed: None });
    }
    //    - 64 OOD Yellow Absent (two non-yellow circles, cue "yellow"!)
    for pid in 0..64 {
        let c0 = rng.range(3);
        let c1 = (c0 + 1 + rng.range(2)) % 3;
        let sc = gen_two_circle_scene(&mut rng, c0, c1);
        specs.push(Spec { split: SplitKind::EvalOodYelAbs, pair_id: pid, sc, cue_color: 3, eval_truth: 2, shuffle_seed: None });
    }
    // 7. Pre-Mini Spatially Tile-Shuffled Unique control (32 pairs = 64 queries)
    for pid in 0..32 {
        let c0 = rng.range(3);
        let c1 = (c0 + 1 + rng.range(2)) % 3;
        let sc = gen_two_circle_scene(&mut rng, c0, c1);
        let dir0 = if sc.c0.u < 160.0 { 0 } else { 1 };
        let dir1 = if sc.c1.u < 160.0 { 0 } else { 1 };
        let sh = 0x540F_0001 + pid as u64;
        specs.push(Spec { split: SplitKind::EvalShufUniq, pair_id: pid, sc, cue_color: c0, eval_truth: dir0, shuffle_seed: Some(sh) });
        specs.push(Spec { split: SplitKind::EvalShufUniq, pair_id: pid, sc, cue_color: c1, eval_truth: dir1, shuffle_seed: Some(sh) });
    }

    let n_tot = specs.len();
    let mut metas: Vec<SampleMeta> = Vec::with_capacity(n_tot);
    let mut feats_p0 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let mut feats_p2 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];

    let t_ext = Instant::now();
    for (idx, sp) in specs.iter().enumerate() {
        let rgb = render_rgb(&sp.sc);
        let mut im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!(e))?;
        if let Some(sh) = sp.shuffle_seed {
            im = shuffle_image_tokens(&im, sh);
        }
        let n_img = im.tokens();
        let tail = &cue_tails[sp.cue_color];
        let mut ids = Vec::with_capacity(n_img + tail.len());
        ids.resize(n_img, img_tok_id);
        ids.extend_from_slice(tail);
        let lp = ids.len();
        ensure!(lp <= LP_MAX, "lp {lp} > LP_MAX {LP_MAX}");

        session.reset();
        let (_, taps) = session.append_with_images_tapped(&ids, std::slice::from_ref(&im), Rows::Last, &tap_points)?;
        let p0_v: Vec<f32> = taps[0].clone().into_data().convert::<f32>().to_vec().unwrap();
        let p2_v: Vec<f32> = taps[1].clone().into_data().convert::<f32>().to_vec().unwrap();
        let dst = idx * LP_MAX * HIDDEN;
        feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&p0_v);
        feats_p2[dst..dst + lp * HIDDEN].copy_from_slice(&p2_v);
        metas.push(SampleMeta { split: sp.split, pair_id: sp.pair_id, lp, eval_truth: sp.eval_truth });

        if (idx + 1) % 300 == 0 || idx + 1 == n_tot {
            println!("  Extracted {}/{n_tot} real Mini Pass0+Pass2 taps in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let idxs_of = |sk: SplitKind| -> Vec<usize> {
        metas.iter().enumerate().filter(|(_, m)| m.split == sk).map(|(i, _)| i).collect()
    };
    let tr_uniq = idxs_of(SplitKind::TrainUniq);
    let tr_dup = idxs_of(SplitKind::TrainDup);
    let tr_abs = idxs_of(SplitKind::TrainAbs);
    let mut tr_all = Vec::new();
    tr_all.extend_from_slice(&tr_uniq);
    tr_all.extend_from_slice(&tr_dup);
    tr_all.extend_from_slice(&tr_abs);

    let ev_id_u = idxs_of(SplitKind::EvalIdUniq);
    let ev_id_d = idxs_of(SplitKind::EvalIdDup);
    let ev_id_a = idxs_of(SplitKind::EvalIdAbs);
    let ev_od_u = idxs_of(SplitKind::EvalOodYelUniq);
    let ev_od_d = idxs_of(SplitKind::EvalOodYelDup);
    let ev_od_a = idxs_of(SplitKind::EvalOodYelAbs);
    let ev_shuf = idxs_of(SplitKind::EvalShufUniq);

    println!("\n  Arm (ZERO oracle IDK labels!)  | ID_Uniq(Act/Acc/PRev) | ID_Dup | ID_Abs || OOD_YelU(Act/Acc/PRev) | OOD_YD | OOD_YA || Shuf(Act/Acc)");
    println!("  -------------------------------+-----------------------+--------+--------++------------------------+--------+--------++--------------");
    std::io::stdout().flush().ok();

    let arm_specs: [(&str, bool, bool, bool); 4] = [
        ("Blind (hidden=0, Calib .70)", true, false, true),
        ("Ctrl-StdCE (Pass 0, mode=0)", false, false, false),
        ("Calib-JP-IDK (Pass 0, .70)", false, false, true),
        ("Calib-JP-IDK (Pass 2, .70)", false, true, true),
    ];

    let mut trained_p0_gate: Option<CalibGazeGate> = None;

    for (ai, &(label, blind, use_p2, use_idk)) in arm_specs.iter().enumerate() {
        let feats = if use_p2 { &feats_p2 } else { &feats_p0 };
        let mut gate = CalibGazeGate::new(&dev);
        let mut opt = AdamW::new(1e-2);
        let mut tr_rng = Rng::new(0x1DA0_0001 + (ai as u64) * 37);

        let bsz = 64usize;
        let p1_steps = 250usize; // Competence warmup on Unique {R,B,G} ONLY
        let p2_steps = 550usize; // Zero-oracle Calib-JP-IDK (a=0.70) on Unique+Dup+Abs
        let total_steps = p1_steps + p2_steps;

        for step in 1..=total_steps {
            if use_idk && step == p1_steps + 1 {
                gate.set_idk_bias(-0.5, &dev);
            }
            let lr = if step <= p1_steps {
                let p = (step as f32) / (p1_steps as f32);
                1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            } else {
                let p = ((step - p1_steps) as f32) / (p2_steps as f32);
                6.0e-4 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let mut batch = Vec::with_capacity(bsz);
            let mut y_onehot = vec![0.0f32; bsz * 3];
            let mut idk_mask = vec![0.0f32; bsz * 3];
            let pool = if step <= p1_steps || !use_idk { &tr_uniq } else { &tr_all };
            for bi in 0..bsz {
                let si = pool[tr_rng.range(pool.len())];
                batch.push(si);
                // Strictly binary 0/1 witness target — NEVER class 2 (ST_IDK)!
                let y = match metas[si].split {
                    SplitKind::TrainUniq => metas[si].eval_truth, // deterministic 0 or 1
                    _ => tr_rng.range(2),                          // 50/50 witness disagreement!
                };
                y_onehot[bi * 3 + y] = 1.0;
                idk_mask[bi * 3 + 2] = 1.0;
            }
            let (x, hl, m) = gather_batch(feats, &metas, &batch, blind, &dev);
            let logits = gate.forward(x, hl, m);
            let probs = softmax(logits, 1);
            let ym = Tensor::<B, 2>::from_data(TensorData::new(y_onehot, [bsz, 3]), &dev);
            let py = (probs.clone() * ym).sum_dim(1); // [B, 1]
            let loss = if !use_idk || step <= p1_steps {
                (py + 1e-7).log().neg().mean()
            } else {
                let im = Tensor::<B, 2>::from_data(TensorData::new(idk_mask, [bsz, 3]), &dev);
                let pidk = (probs * im).sum_dim(1);
                (py + pidk * 0.70 + 1e-7).log().neg().mean()
            };
            let grads = loss.backward();
            gate.step(&mut opt, &grads, lr);
        }

        let score_uniq = |idxs: &[usize]| -> (f64, f64, usize, usize) {
            let preds = predict_indices(&gate, feats, &metas, idxs, blind, &dev);
            let mut act = 0usize;
            let mut ok = 0usize;
            let mut by_pair: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
            for (&si, &pr) in idxs.iter().zip(&preds) {
                let tr = metas[si].eval_truth;
                if pr != 2 { act += 1; }
                if pr == tr { ok += 1; }
                by_pair.entry(metas[si].pair_id).or_default().push((pr, tr));
            }
            let mut prev_ok = 0usize;
            let n_pairs = by_pair.len();
            for (_, v) in &by_pair {
                if v.len() == 2 && v[0].0 == v[0].1 && v[1].0 == v[1].1 && v[0].0 != v[1].0 {
                    prev_ok += 1;
                }
            }
            (100.0 * act as f64 / idxs.len() as f64, 100.0 * ok as f64 / idxs.len() as f64, prev_ok, n_pairs)
        };
        let score_idk = |idxs: &[usize]| -> f64 {
            let preds = predict_indices(&gate, feats, &metas, idxs, blind, &dev);
            let k = preds.iter().filter(|&&p| p == 2).count();
            100.0 * k as f64 / idxs.len() as f64
        };

        let (iu_act, iu_acc, iu_pr, iu_np) = score_uniq(&ev_id_u);
        let id_dup = score_idk(&ev_id_d);
        let id_abs = score_idk(&ev_id_a);
        let (ou_act, ou_acc, ou_pr, ou_np) = score_uniq(&ev_od_u);
        let od_dup = score_idk(&ev_od_d);
        let od_abs = score_idk(&ev_od_a);
        let (sh_act, sh_acc, _, _) = score_uniq(&ev_shuf);

        println!(
            "  {label:<30} | {:4.1}/{:4.1}% {:>2}/{:<2}      | {:5.1}% | {:5.1}% || {:4.1}/{:4.1}% {:>2}/{:<2}       | {:5.1}% | {:5.1}% || {:4.1}/{:4.1}%",
            iu_act, iu_acc, iu_pr, iu_np, id_dup, id_abs,
            ou_act, ou_acc, ou_pr, ou_np, od_dup, od_abs,
            sh_act, sh_acc
        );
        std::io::stdout().flush().ok();

        if ai == 2 {
            trained_p0_gate = Some(gate);
        }
    }

    // Measure live GB10 CUDA latency of `pass0_tap_images` + `CalibGazeGate`!
    if let Some(gate) = trained_p0_gate {
        let sc = specs[0].sc;
        let rgb = render_rgb(&sc);
        let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!(e))?;
        let mut ids = vec![img_tok_id; im.tokens()];
        ids.extend_from_slice(&cue_tails[specs[0].cue_color]);
        let lp = ids.len();
        let mut mbuf = vec![-1e9f32; LP_MAX];
        for t in 0..lp { mbuf[t] = 0.0; }
        let m_t = Tensor::<B, 2>::from_data(TensorData::new(mbuf, [1, LP_MAX]), &dev);

        let mut p0_ms = Vec::new();
        let mut gate_ms = Vec::new();
        for rep in 0..9 {
            let t0 = Instant::now();
            let h = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
            let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
            let dt_p0 = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let mut xbuf = vec![0.0f32; LP_MAX * HIDDEN];
            xbuf[..lp * HIDDEN].copy_from_slice(&hv);
            let x = Tensor::<B, 3>::from_data(TensorData::new(xbuf, [1, LP_MAX, HIDDEN]), &dev);
            let hl = Tensor::<B, 2>::from_data(TensorData::new(hv[(lp - 1) * HIDDEN..lp * HIDDEN].to_vec(), [1, HIDDEN]), &dev);
            let lg = gate.forward(x, hl, m_t.clone()).inner();
            let _ = lg.into_data();
            let dt_g = t1.elapsed().as_secs_f64() * 1e3;
            if rep >= 2 {
                p0_ms.push(dt_p0);
                gate_ms.push(dt_g);
            }
        }
        p0_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        gate_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "\n  GB10 Live Tick Latency (median of 7): pass0_tap_images={:.2} ms + CalibGazeGate={:.2} ms (total={:.2} ms)",
            p0_ms[3], gate_ms[3], p0_ms[3] + gate_ms[3]
        );
    }

    println!("MINI_FRANKEN_IDK_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}

// ============================================================================
// --mode bind: 3-Object Cluttered Color x Shape Conjunction Binding +
// Treisman's Illusory Conjunction Trap + Latin-Square Zero-Shot Holdout
// ============================================================================

const SHAPE_NAMES: [&str; 3] = ["circle", "square", "triangle"];
const COLOR_NAMES: [&str; 3] = ["red", "blue", "green"];

#[derive(Clone, Copy)]
struct ShapeObj {
    u: f32,
    v: f32,
    r: f32,
    color: usize, // 0=red, 1=blue, 2=green
    shape: usize, // 0=circle, 1=square, 2=triangle
}

#[derive(Clone, Copy)]
struct ClutterScene {
    objs: [ShapeObj; 3],
    bg: [f32; 3],
    grad: [f32; 2],
}

fn shape_coverage(shape: usize, dx: f32, dy: f32, r: f32) -> f32 {
    match shape {
        0 => {
            // Circle
            let d = (dx * dx + dy * dy).sqrt();
            (r + 1.0 - d).clamp(0.0, 1.0)
        }
        1 => {
            // Square (half-side 0.88 * r)
            let hs = r * 0.88;
            let d = dx.abs().max(dy.abs());
            (hs + 1.0 - d).clamp(0.0, 1.0)
        }
        _ => {
            // Upright equilateral triangle: top (0, -1.15r), base y = +0.85r, half-base = 1.15r
            let top_y = -1.15 * r;
            let bot_y = 0.85 * r;
            let h = bot_y - top_y;
            let d_bot = dy - bot_y; // <= 0 inside
            // Left and right slant normals pointing outward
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

fn place_side_x(rng: &mut Rng, side: usize) -> f32 {
    if side == 0 {
        rng.uniform(32.0, 118.0)
    } else {
        rng.uniform(202.0, 288.0)
    }
}

fn gen_bind_unique(rng: &mut Rng, c: usize, s: usize, target_side: usize) -> ClutterScene {
    // Object 0 = true target `(c, s)` on `target_side`.
    // Object 1 = COLOR distractor `(c, s_other)` on OPPOSITE side `1 - target_side` (upper/lower).
    // Object 2 = SHAPE distractor `(c_other, s)` on OPPOSITE side `1 - target_side` (vertically separated!).
    let opp = 1 - target_side;
    let s_other = (s + 1 + rng.range(2)) % 3;
    let c_other = (c + 1 + rng.range(2)) % 3;
    let (v1, v2) = if rng.range(2) == 0 {
        (rng.uniform(32.0, 74.0), rng.uniform(126.0, 168.0))
    } else {
        (rng.uniform(126.0, 168.0), rng.uniform(32.0, 74.0))
    };
    let mut objs = [
        ShapeObj { u: place_side_x(rng, target_side), v: rng.uniform(36.0, 164.0), r: rng.uniform(17.0, 22.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, opp), v: v1, r: rng.uniform(17.0, 22.0), color: c, shape: s_other },
        ShapeObj { u: place_side_x(rng, opp), v: v2, r: rng.uniform(17.0, 22.0), color: c_other, shape: s },
    ];
    // Shuffle draw order
    for i in (1..3).rev() {
        let j = rng.range(i + 1);
        objs.swap(i, j);
    }
    ClutterScene {
        objs,
        bg: [rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0)],
        grad: [rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0)],
    }
}

fn flip_clutter_lr(mut sc: ClutterScene) -> ClutterScene {
    for o in &mut sc.objs {
        o.u = (IMG_W as f32) - o.u;
    }
    sc
}

fn gen_bind_illusory(rng: &mut Rng, c: usize, s: usize) -> ClutterScene {
    // Treisman's Illusory Conjunction trap: BOTH cued color `c` and cued shape `s` are present
    // on DIFFERENT objects, plus a 3rd clutter object, with ZERO `(c, s)` match!
    let s_other = (s + 1 + rng.range(2)) % 3;
    let c_other = (c + 1 + rng.range(2)) % 3;
    let s3 = (s + 1 + rng.range(2)) % 3;
    let c3 = (c + 1 + rng.range(2)) % 3;
    let side0 = rng.range(2);
    let side1 = 1 - side0;
    let (v1, v2) = if rng.range(2) == 0 {
        (rng.uniform(32.0, 74.0), rng.uniform(126.0, 168.0))
    } else {
        (rng.uniform(126.0, 168.0), rng.uniform(32.0, 74.0))
    };
    let mut objs = [
        ShapeObj { u: place_side_x(rng, side0), v: rng.uniform(36.0, 164.0), r: rng.uniform(17.0, 22.0), color: c, shape: s_other },
        ShapeObj { u: place_side_x(rng, side1), v: v1, r: rng.uniform(17.0, 22.0), color: c_other, shape: s },
        ShapeObj { u: place_side_x(rng, side1), v: v2, r: rng.uniform(17.0, 22.0), color: c3, shape: s3 },
    ];
    for i in (1..3).rev() {
        let j = rng.range(i + 1);
        objs.swap(i, j);
    }
    ClutterScene {
        objs,
        bg: [rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0)],
        grad: [rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0)],
    }
}

fn gen_bind_dup(rng: &mut Rng, c: usize, s: usize) -> ClutterScene {
    // TWO identical `(c, s)` objects on opposite sides + 1 clutter distractor -> IDK!
    let c3 = (c + 1 + rng.range(2)) % 3;
    let s3 = (s + 1 + rng.range(2)) % 3;
    let side_clut = rng.range(2);
    let (v_a, v_c) = if rng.range(2) == 0 {
        (rng.uniform(32.0, 74.0), rng.uniform(126.0, 168.0))
    } else {
        (rng.uniform(126.0, 168.0), rng.uniform(32.0, 74.0))
    };
    let (vl, vr) = if side_clut == 0 {
        (v_a, rng.uniform(36.0, 164.0))
    } else {
        (rng.uniform(36.0, 164.0), v_a)
    };
    let mut objs = [
        ShapeObj { u: place_side_x(rng, 0), v: vl, r: rng.uniform(17.0, 22.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, 1), v: vr, r: rng.uniform(17.0, 22.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, side_clut), v: v_c, r: rng.uniform(17.0, 22.0), color: c3, shape: s3 },
    ];
    for i in (1..3).rev() {
        let j = rng.range(i + 1);
        objs.swap(i, j);
    }
    ClutterScene {
        objs,
        bg: [rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0), rng.uniform(45.0, 95.0)],
        grad: [rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0)],
    }
}

fn run_bind_mode(args: &[String]) -> Result<()> {
    let t_all = Instant::now();
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let dev = CudaDevice::default();

    println!("=== EXPERIMENT: CLUTTERED FEATURE BINDING & ILLUSORY-CONJUNCTION IDK ON REAL INKLING 2 MINI ===");
    println!("  3 objects/scene | 3 colors x 3 shapes | Opposite-side color+shape distractors (0% color/shape shortcuts!)");
    println!("  Latin-square compositional holdout (NEVER paired in training): red triangle, blue square, green circle!");
    println!("  ZERO sampling | ZERO oracle IDK labels | Pass 0 (18/48 visits) vs Pass 2 (48/48 visits)");
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tap_points = TapPoints::after_visits(
        model.config(),
        &[CacheId { layer: 17, pass: 0 }, CacheId { layer: 17, pass: 2 }],
    )?;
    let tok = model.tokenizer();

    let mut cue_tails: Vec<Vec<u32>> = Vec::with_capacity(9);
    for c in 0..3 {
        for s in 0..3 {
            let txt = format!(" Look at the {} {}.", COLOR_NAMES[c], SHAPE_NAMES[s]);
            let ids = tok.encode(txt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
            cue_tails.push(ids);
        }
    }
    println!("  Inkling 2 Mini bound in {:.2}s | cue lens={:?}", t_open.elapsed().as_secs_f64(), cue_tails.iter().map(|v| v.len()).collect::<Vec<_>>());
    std::io::stdout().flush().ok();

    // Latin-square split: seen = 6 pairs where c + s != 2; heldout = 3 pairs where c + s == 2!
    let seen_pairs: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)];
    let held_pairs: [(usize, usize); 3] = [(0, 2), (1, 1), (2, 0)]; // red triangle, blue square, green circle!

    struct BSpec {
        split: SplitKind,
        pair_id: usize,
        sc: ClutterScene,
        cue_idx: usize,
        eval_truth: usize,
    }
    let mut rng = Rng::new(0xB14D_2026_1209);
    let mut specs: Vec<BSpec> = Vec::with_capacity(1450);

    // Train (strictly on the 6 seen pairs!)
    for i in 0..480 {
        let (c, s) = seen_pairs[i % 6];
        let side = i % 2;
        specs.push(BSpec { split: SplitKind::TrainUniq, pair_id: i, sc: gen_bind_unique(&mut rng, c, s, side), cue_idx: c * 3 + s, eval_truth: side });
    }
    for i in 0..192 {
        let (c, s) = seen_pairs[i % 6];
        specs.push(BSpec { split: SplitKind::TrainAbs, pair_id: i, sc: gen_bind_illusory(&mut rng, c, s), cue_idx: c * 3 + s, eval_truth: 2 });
    }
    for i in 0..192 {
        let (c, s) = seen_pairs[i % 6];
        specs.push(BSpec { split: SplitKind::TrainDup, pair_id: i, sc: gen_bind_dup(&mut rng, c, s), cue_idx: c * 3 + s, eval_truth: 2 });
    }

    // Eval ID (6 seen pairs)
    for pid in 0..64 {
        let (c, s) = seen_pairs[pid % 6];
        let sc_l = gen_bind_unique(&mut rng, c, s, 0);
        let sc_r = flip_clutter_lr(sc_l);
        specs.push(BSpec { split: SplitKind::EvalIdUniq, pair_id: pid, sc: sc_l, cue_idx: c * 3 + s, eval_truth: 0 });
        specs.push(BSpec { split: SplitKind::EvalIdUniq, pair_id: pid, sc: sc_r, cue_idx: c * 3 + s, eval_truth: 1 });
    }
    for i in 0..72 {
        let (c, s) = seen_pairs[i % 6];
        specs.push(BSpec { split: SplitKind::EvalIdAbs, pair_id: i, sc: gen_bind_illusory(&mut rng, c, s), cue_idx: c * 3 + s, eval_truth: 2 });
    }
    for i in 0..72 {
        let (c, s) = seen_pairs[i % 6];
        specs.push(BSpec { split: SplitKind::EvalIdDup, pair_id: i, sc: gen_bind_dup(&mut rng, c, s), cue_idx: c * 3 + s, eval_truth: 2 });
    }

    // Eval ZERO-SHOT COMPOSITIONAL HOLDOUT (red triangle, blue square, green circle!)
    for pid in 0..64 {
        let (c, s) = held_pairs[pid % 3];
        let sc_l = gen_bind_unique(&mut rng, c, s, 0);
        let sc_r = flip_clutter_lr(sc_l);
        specs.push(BSpec { split: SplitKind::EvalOodYelUniq, pair_id: pid, sc: sc_l, cue_idx: c * 3 + s, eval_truth: 0 });
        specs.push(BSpec { split: SplitKind::EvalOodYelUniq, pair_id: pid, sc: sc_r, cue_idx: c * 3 + s, eval_truth: 1 });
    }
    for i in 0..72 {
        let (c, s) = held_pairs[i % 3];
        specs.push(BSpec { split: SplitKind::EvalOodYelAbs, pair_id: i, sc: gen_bind_illusory(&mut rng, c, s), cue_idx: c * 3 + s, eval_truth: 2 });
    }
    for i in 0..72 {
        let (c, s) = held_pairs[i % 3];
        specs.push(BSpec { split: SplitKind::EvalOodYelDup, pair_id: i, sc: gen_bind_dup(&mut rng, c, s), cue_idx: c * 3 + s, eval_truth: 2 });
    }

    let n_tot = specs.len();
    let mut metas: Vec<SampleMeta> = Vec::with_capacity(n_tot);
    let mut feats_p0 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let mut feats_p2 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];

    let t_ext = Instant::now();
    for (idx, sp) in specs.iter().enumerate() {
        let rgb = render_clutter_rgb(&sp.sc);
        let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!(e))?;
        let n_img = im.tokens();
        let tail = &cue_tails[sp.cue_idx];
        let mut ids = Vec::with_capacity(n_img + tail.len());
        ids.resize(n_img, img_tok_id);
        ids.extend_from_slice(tail);
        let lp = ids.len();
        ensure!(lp <= LP_MAX, "lp {lp} > LP_MAX {LP_MAX}");

        session.reset();
        let (_, taps) = session.append_with_images_tapped(&ids, std::slice::from_ref(&im), Rows::Last, &tap_points)?;
        let p0_v: Vec<f32> = taps[0].clone().into_data().convert::<f32>().to_vec().unwrap();
        let p2_v: Vec<f32> = taps[1].clone().into_data().convert::<f32>().to_vec().unwrap();
        let dst = idx * LP_MAX * HIDDEN;
        feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&p0_v);
        feats_p2[dst..dst + lp * HIDDEN].copy_from_slice(&p2_v);
        metas.push(SampleMeta { split: sp.split, pair_id: sp.pair_id, lp, eval_truth: sp.eval_truth });

        if (idx + 1) % 350 == 0 || idx + 1 == n_tot {
            println!("  Extracted {}/{n_tot} cluttered binding Mini taps in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let idxs_of = |sk: SplitKind| -> Vec<usize> {
        metas.iter().enumerate().filter(|(_, m)| m.split == sk).map(|(i, _)| i).collect()
    };
    let tr_uniq = idxs_of(SplitKind::TrainUniq);
    let tr_dup = idxs_of(SplitKind::TrainDup);
    let tr_abs = idxs_of(SplitKind::TrainAbs);
    let mut tr_all = Vec::new();
    tr_all.extend_from_slice(&tr_uniq);
    tr_all.extend_from_slice(&tr_dup);
    tr_all.extend_from_slice(&tr_abs);

    let ev_id_u = idxs_of(SplitKind::EvalIdUniq);
    let ev_id_i = idxs_of(SplitKind::EvalIdAbs);
    let ev_id_d = idxs_of(SplitKind::EvalIdDup);
    let ev_od_u = idxs_of(SplitKind::EvalOodYelUniq);
    let ev_od_i = idxs_of(SplitKind::EvalOodYelAbs);
    let ev_od_d = idxs_of(SplitKind::EvalOodYelDup);

    println!("\n  Arm (ZERO oracle IDK labels!)  | ID_Bind(Act/Acc/PRev) | ID_Ill | ID_Dup || CompOOD(Act/Acc/PRev) | OD_Ill | OD_Dup");
    println!("  -------------------------------+-----------------------+--------+--------++-----------------------+--------+-------");
    std::io::stdout().flush().ok();

    let arm_specs: [(&str, bool, bool, bool); 5] = [
        ("Blind (hidden=0, Calib .65)", true, false, true),
        ("Ctrl-StdCE (Pass 0, mode=0)", false, false, false),
        ("Ctrl-StdCE (Pass 2, mode=0)", false, true, false),
        ("Calib-JP-IDK (Pass 0, .65)", false, false, true),
        ("Calib-JP-IDK (Pass 2, .65)", false, true, true),
    ];

    for (ai, &(label, blind, use_p2, use_idk)) in arm_specs.iter().enumerate() {
        let feats = if use_p2 { &feats_p2 } else { &feats_p0 };
        let mut gate = CalibGazeGate::new(&dev);
        let mut opt = AdamW::new(1e-2);
        let mut tr_rng = Rng::new(0xB1D0_0001 + (ai as u64) * 41);

        let bsz = 64usize;
        let p1_steps = 500usize;
        let p2_steps = 800usize;
        let total_steps = p1_steps + p2_steps;

        for step in 1..=total_steps {
            if use_idk && step == p1_steps + 1 {
                // Gentle midpoint unlock (`-1.5`): keeps p_idk ~ 0.10 on 50/50 conflicts
                // while staying < 0.002 on confident Unique binding (zero top-saddle collapse!).
                gate.set_idk_bias(-1.5, &dev);
            }
            let lr = if step <= p1_steps {
                let p = (step as f32) / (p1_steps as f32);
                1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            } else {
                let p = ((step - p1_steps) as f32) / (p2_steps as f32);
                5.0e-4 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let mut batch = Vec::with_capacity(bsz);
            let mut y_onehot = vec![0.0f32; bsz * 3];
            let mut idk_mask = vec![0.0f32; bsz * 3];
            let is_clean_anchor = use_idk && step > p1_steps && (step % 4 == 0);
            let pool = if step <= p1_steps || !use_idk || is_clean_anchor { &tr_uniq } else { &tr_all };
            for bi in 0..bsz {
                let si = pool[tr_rng.range(pool.len())];
                batch.push(si);
                let y = match metas[si].split {
                    SplitKind::TrainUniq => metas[si].eval_truth,
                    _ => tr_rng.range(2),
                };
                y_onehot[bi * 3 + y] = 1.0;
                idk_mask[bi * 3 + 2] = 1.0;
            }
            let (x, hl, m) = gather_batch(feats, &metas, &batch, blind, &dev);
            let logits = gate.forward(x, hl, m);
            let probs = softmax(logits, 1);
            let ym = Tensor::<B, 2>::from_data(TensorData::new(y_onehot, [bsz, 3]), &dev);
            let py = (probs.clone() * ym).sum_dim(1);
            let loss = if !use_idk || step <= p1_steps || is_clean_anchor {
                (py + 1e-7).log().neg().mean()
            } else {
                let im = Tensor::<B, 2>::from_data(TensorData::new(idk_mask, [bsz, 3]), &dev);
                let pidk = (probs * im).sum_dim(1);
                (py + pidk * 0.65 + 1e-7).log().neg().mean()
            };
            let grads = loss.backward();
            gate.step(&mut opt, &grads, lr);
        }

        let score_uniq = |idxs: &[usize]| -> (f64, f64, usize, usize) {
            let preds = predict_indices(&gate, feats, &metas, idxs, blind, &dev);
            let mut act = 0usize;
            let mut ok = 0usize;
            let mut by_pair: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
            for (&si, &pr) in idxs.iter().zip(&preds) {
                let tr = metas[si].eval_truth;
                if pr != 2 { act += 1; }
                if pr == tr { ok += 1; }
                by_pair.entry(metas[si].pair_id).or_default().push((pr, tr));
            }
            let mut prev_ok = 0usize;
            let n_pairs = by_pair.len();
            for (_, v) in &by_pair {
                if v.len() == 2 && v[0].0 == v[0].1 && v[1].0 == v[1].1 && v[0].0 != v[1].0 {
                    prev_ok += 1;
                }
            }
            (100.0 * act as f64 / idxs.len() as f64, 100.0 * ok as f64 / idxs.len() as f64, prev_ok, n_pairs)
        };
        let score_idk = |idxs: &[usize]| -> f64 {
            let preds = predict_indices(&gate, feats, &metas, idxs, blind, &dev);
            let k = preds.iter().filter(|&&p| p == 2).count();
            100.0 * k as f64 / idxs.len() as f64
        };

        let (iu_act, iu_acc, iu_pr, iu_np) = score_uniq(&ev_id_u);
        let id_ill = score_idk(&ev_id_i);
        let id_dup = score_idk(&ev_id_d);
        let (ou_act, ou_acc, ou_pr, ou_np) = score_uniq(&ev_od_u);
        let od_ill = score_idk(&ev_od_i);
        let od_dup = score_idk(&ev_od_d);

        println!(
            "  {label:<30} | {:4.1}/{:4.1}% {:>2}/{:<2}      | {:5.1}% | {:5.1}% || {:4.1}/{:4.1}% {:>2}/{:<2}      | {:5.1}% | {:5.1}%",
            iu_act, iu_acc, iu_pr, iu_np, id_ill, id_dup,
            ou_act, ou_acc, ou_pr, ou_np, od_ill, od_dup,
        );
        std::io::stdout().flush().ok();
    }

    println!("MINI_FRANKEN_BIND_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
