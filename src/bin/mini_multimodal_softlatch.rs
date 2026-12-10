//! Bicameral Symbolic-to-Visual Multimodal `SoftLatchCore` + Real Frozen Inkling 2 Mini (`Pass 0`)
//!
//! Unifies `52ec2309` (open-world multi-hop TribleSpace `supersedes` DAG resolution + `SoftLatchCore`)
//! and `818a33c2` (embodied visual grounding + `CalibUncertaintyGate` attentive pooling over `Pass 0`)
//! inside ONE single `MiniModel::open_pass0_only` instance (`18/48` visits, zero `lm_head`, zero
//! sampling, zero Mini retraining, zero oracle `IDK` labels).
//!
//! Architecture:
//! 1. **Phase 1 — Symbolic Cognitive Core (`SoftLatchCore`, `699K` params)**:
//!    Runs on text-only `Pass 0` taps over shuffled `1..8`-hop TribleSpace `supersedes` logs
//!    (`#active == #standby` balanced, `#target_obj == #opp_obj` balanced, `CycleTail` in DetA).
//!    Uses 5-class topological peeling (`LIVE_QUERY`, `SINK_SUPP`, `ROOT_SUPP`, `UNSET`, `LIVE_OTHER`)
//!    with ZERO aux labels on ambiguous/eval prompts, and 3-class `{Yes, No, IDK}` zero-oracle
//!    `Calib-JP-IDK(0.65)` OOF calibration (`S2-A`). On symbolic ambiguity (`Fork`, `2-Cycle`,
//!    `Missing`, unseen `3-Cycle` & `Monday+Cycle`), halts immediately with `IDK`; otherwise extracts
//!    the winning record's `<color> <shape>` phrase open-vocabulary via `argmax aux_logits[..., 0]`.
//! 2. **Phase 2 — Grounded Perceptual Gaze (`CalibUncertaintyGate`, `mary::models::smolvla::graft`)**:
//!    Aims Mini's own frozen `Pass 0` directly at the **4-object `2x2` Latin-box** image (`2L+2R`,
//!    `2` colors, `2` shapes, + `CtrlDup` non-target duplicate control!) with `" Look at the <pred_obj>."`
//!    and runs `CalibUncertaintyGate` attentive pooling over ALL `[40 image + cue]` tokens (trained
//!    with strictly zero oracle `IDK` labels via `Calib-JP-IDK(0.65)`). Detects `VisIl`, `VisDu`,
//!    unseen Latin-square `OODVi`, `Shuf`, and `BlackImg`, while passing `CtrlDup`, `OODCm`, and `FlipLR`!

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::TensorData;
use ed25519_dalek::SigningKey;
use half::bf16;
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use mary::models::smolvla::graft::{
    CalibGateConfig, CalibUncertaintyGate, calib_jp_idk_loss, persist_bf16_tensors_to_pile,
};
use mary::models::smolvla::soft_latch::{
    SoftLatchAdamW, SoftLatchConfig, SoftLatchCore, adaptive_halt_streak,
};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const IMG_W: usize = 320;
const IMG_H: usize = 200;
const HIDDEN: usize = 2304;
const VIS_LP_MAX: usize = 52;

// 5-class topological peeling + entity-membership aux targets (determinate train ONLY; -1 on ALL amb/eval!)
const AUX_LIVE_QUERY: i32 = 0;
const AUX_SINK_SUPP: i32 = 1;
const AUX_ROOT_SUPP: i32 = 2;
const AUX_UNSET: i32 = 3;
const AUX_LIVE_OTHER: i32 = 4;

const COLOR_NAMES: [&str; 3] = ["red", "blue", "green"];
const SHAPE_NAMES: [&str; 3] = ["circle", "square", "triangle"];
const COLOR_RGB: [[f32; 3]; 3] = [
    [225.0, 48.0, 48.0],  // red
    [48.0, 108.0, 232.0], // blue
    [46.0, 188.0, 82.0],  // green
];
const AUTHORS: [&str; 8] = ["Alice", "Bob", "Clara", "David", "Eva", "Frank", "Grace", "Hugo"];

// Latin-square compositional split: 6 ID pairs for training, 3 strictly held-out OOD pairs!
const ID_PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)];
const OOD_PAIRS: [(usize, usize); 3] = [(0, 2), (1, 1), (2, 0)]; // red triangle, blue square, green circle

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
    fn range(&mut self, n: usize) -> usize { (self.next_u64() as usize) % n }
    fn u01(&mut self) -> f32 { ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32) }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.u01() }
    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.range(i + 1);
            xs.swap(i, j);
        }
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
    objs: [ShapeObj; 4],
    bg: [f32; 3],
    grad: [f32; 2],
    shuffle_tiles: bool,
    black_out: bool,
}

impl ClutterScene {
    fn flipped_lr(&self) -> Self {
        let mut out = *self;
        for o in &mut out.objs { o.u = (IMG_W as f32) - o.u; }
        out.grad[0] = -out.grad[0];
        out
    }
    fn blacked_out(&self) -> Self {
        let mut out = *self;
        out.black_out = true;
        out
    }
}

fn shape_coverage(shape: usize, dx: f32, dy: f32, r: f32) -> f32 {
    match shape {
        0 => (r + 1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0),
        1 => (r * 0.88 + 1.0 - dx.abs().max(dy.abs())).clamp(0.0, 1.0),
        _ => {
            let top_y = -1.15 * r;
            let bot_y = 0.85 * r;
            let h = bot_y - top_y;
            let half_b = 1.15 * r;
            let norm = (h * h + half_b * half_b).sqrt();
            let d_bot = dy - bot_y;
            let d_right = (h * dx - half_b * (dy - top_y)) / norm;
            let d_left = (-h * dx - half_b * (dy - top_y)) / norm;
            (1.0 - d_bot.max(d_right).max(d_left)).clamp(0.0, 1.0)
        }
    }
}

fn render_clutter_rgb(sc: &ClutterScene, rng: &mut Rng) -> Vec<u8> {
    if sc.black_out {
        return vec![0u8; IMG_W * IMG_H * 3];
    }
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
    if sc.shuffle_tiles {
        let tw = 20usize;
        let th = 20usize;
        let nx = IMG_W / tw;
        let ny = IMG_H / th;
        let mut perm: Vec<usize> = (0..nx * ny).collect();
        rng.shuffle(&mut perm);
        let mut out = vec![0u8; rgb.len()];
        for (dst_t, &src_t) in perm.iter().enumerate() {
            let (dx, dy) = ((dst_t % nx) * tw, (dst_t / nx) * th);
            let (sx, sy) = ((src_t % nx) * tw, (src_t / nx) * th);
            for ly in 0..th {
                let so = ((sy + ly) * IMG_W + sx) * 3;
                let doff = ((dy + ly) * IMG_W + dx) * 3;
                out[doff..doff + tw * 3].copy_from_slice(&rgb[so..so + tw * 3]);
            }
        }
        return out;
    }
    rgb
}

fn rand_bg(rng: &mut Rng) -> ([f32; 3], [f32; 2]) {
    (
        [rng.uniform(42.0, 88.0), rng.uniform(42.0, 88.0), rng.uniform(42.0, 88.0)],
        [rng.uniform(-16.0, 16.0), rng.uniform(-16.0, 16.0)],
    )
}

fn place_side_x(rng: &mut Rng, side: usize) -> f32 {
    if side == 0 { rng.uniform(32.0, 118.0) } else { rng.uniform(202.0, 288.0) }
}

fn side_ys(rng: &mut Rng) -> (f32, f32) {
    if rng.range(2) == 0 {
        (rng.uniform(34.0, 74.0), rng.uniform(126.0, 166.0))
    } else {
        (rng.uniform(126.0, 166.0), rng.uniform(34.0, 74.0))
    }
}

/// 2x2 Latin-box unique scene (`4` objects: `2L+2R`, `2` colors, `2` shapes; `0` bits image-only shortcut!).
fn gen_scene_unique(
    rng: &mut Rng,
    c: usize,
    s: usize,
    target_side: usize,
    shuffle_tiles: bool,
) -> (ClutterScene, [(usize, usize); 2]) {
    let opp = 1 - target_side;
    let c_other = (c + 1 + rng.range(2)) % 3;
    let s_other = (s + 1 + rng.range(2)) % 3;
    let (yt1, yt2) = side_ys(rng);
    let (yo1, yo2) = side_ys(rng);
    let mut objs = [
        ShapeObj { u: place_side_x(rng, target_side), v: yt1, r: rng.uniform(16.0, 21.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, target_side), v: yt2, r: rng.uniform(16.0, 21.0), color: c_other, shape: s_other },
        ShapeObj { u: place_side_x(rng, opp), v: yo1, r: rng.uniform(16.0, 21.0), color: c_other, shape: s },
        ShapeObj { u: place_side_x(rng, opp), v: yo2, r: rng.uniform(16.0, 21.0), color: c, shape: s_other },
    ];
    rng.shuffle(&mut objs);
    let (bg, grad) = rand_bg(rng);
    (ClutterScene { objs, bg, grad, shuffle_tiles, black_out: false }, [(c_other, s), (c, s_other)])
}

/// Determinate non-target duplicate control (`CtrlDup`): `(c_other, s_other)` on BOTH sides, `(c, s)` unique!
fn gen_scene_ctrl_dup(
    rng: &mut Rng,
    c: usize,
    s: usize,
    target_side: usize,
) -> (ClutterScene, [(usize, usize); 2]) {
    let opp = 1 - target_side;
    let c_other = (c + 1 + rng.range(2)) % 3;
    let s_other = (s + 1 + rng.range(2)) % 3;
    let (yt1, yt2) = side_ys(rng);
    let (yo1, yo2) = side_ys(rng);
    let mut objs = [
        ShapeObj { u: place_side_x(rng, target_side), v: yt1, r: rng.uniform(16.0, 21.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, target_side), v: yt2, r: rng.uniform(16.0, 21.0), color: c_other, shape: s_other },
        ShapeObj { u: place_side_x(rng, opp), v: yo1, r: rng.uniform(16.0, 21.0), color: c_other, shape: s },
        ShapeObj { u: place_side_x(rng, opp), v: yo2, r: rng.uniform(16.0, 21.0), color: c_other, shape: s_other },
    ];
    rng.shuffle(&mut objs);
    let (bg, grad) = rand_bg(rng);
    (ClutterScene { objs, bg, grad, shuffle_tiles: false, black_out: false }, [(c_other, s), (c_other, s_other)])
}

/// Treisman's Illusory Conjunction (`4` objects, `2L+2R`, `2` colors, `2` shapes): `(c, s)` NEVER conjoined!
fn gen_scene_illusory(rng: &mut Rng, c: usize, s: usize) -> (ClutterScene, [(usize, usize); 2]) {
    let c_other = (c + 1 + rng.range(2)) % 3;
    let s_other = (s + 1 + rng.range(2)) % 3;
    let side_c = rng.range(2);
    let (ya1, ya2) = side_ys(rng);
    let (yb1, yb2) = side_ys(rng);
    let mut objs = [
        ShapeObj { u: place_side_x(rng, side_c), v: ya1, r: rng.uniform(16.0, 21.0), color: c, shape: s_other },
        ShapeObj { u: place_side_x(rng, side_c), v: ya2, r: rng.uniform(16.0, 21.0), color: c_other, shape: s_other },
        ShapeObj { u: place_side_x(rng, 1 - side_c), v: yb1, r: rng.uniform(16.0, 21.0), color: c_other, shape: s },
        ShapeObj { u: place_side_x(rng, 1 - side_c), v: yb2, r: rng.uniform(16.0, 21.0), color: c_other, shape: s_other },
    ];
    rng.shuffle(&mut objs);
    let (bg, grad) = rand_bg(rng);
    (ClutterScene { objs, bg, grad, shuffle_tiles: false, black_out: false }, [(c_other, s), (c, s_other)])
}

/// Opposite-side duplicate `(c, s)` (`4` objects, `2L+2R`, `2` colors, `2` shapes)!
fn gen_scene_duplicate(rng: &mut Rng, c: usize, s: usize) -> (ClutterScene, [(usize, usize); 2]) {
    let c_other = (c + 1 + rng.range(2)) % 3;
    let s_other = (s + 1 + rng.range(2)) % 3;
    let (yl1, yl2) = side_ys(rng);
    let (yr1, yr2) = side_ys(rng);
    let (d0, d1) = if rng.range(2) == 0 {
        ((c_other, s), (c, s_other))
    } else {
        ((c, s_other), (c_other, s))
    };
    let mut objs = [
        ShapeObj { u: place_side_x(rng, 0), v: yl1, r: rng.uniform(16.0, 21.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, 0), v: yl2, r: rng.uniform(16.0, 21.0), color: d0.0, shape: d0.1 },
        ShapeObj { u: place_side_x(rng, 1), v: yr1, r: rng.uniform(16.0, 21.0), color: c, shape: s },
        ShapeObj { u: place_side_x(rng, 1), v: yr2, r: rng.uniform(16.0, 21.0), color: d1.0, shape: d1.1 },
    ];
    rng.shuffle(&mut objs);
    let (bg, grad) = rand_bg(rng);
    (ClutterScene { objs, bg, grad, shuffle_tiles: false, black_out: false }, [(c_other, s), (c, s_other)])
}

fn obj_str(c: usize, s: usize) -> String { format!("{} {}", COLOR_NAMES[c], SHAPE_NAMES[s]) }
fn stat_str(active: bool) -> &'static str { if active { "active" } else { "standby" } }

fn unique_rec_ids(rng: &mut Rng, n: usize) -> Vec<String> {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut s = String::from("r");
        for _ in 0..3 { s.push(HEX[rng.range(16)] as char); }
        if !out.contains(&s) { out.push(s); }
    }
    out
}

fn unique_entities(rng: &mut Rng, n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let id = format!("TGT-{:03}", 100 + rng.range(900));
        if !out.contains(&id) { out.push(id); }
    }
    out
}

fn compute_peel_5(n: usize, sup: &[Option<usize>], is_query_ent: &[bool]) -> Vec<i32> {
    let mut st = vec![AUX_UNSET; n];
    loop {
        let prev = st.clone();
        for u in 0..n {
            if prev[u] != AUX_UNSET { continue; }
            let out_unsettled = sup[u].is_some_and(|t| prev[t] == AUX_UNSET);
            let mut in_unsettled = false;
            let mut any_in = false;
            for w in 0..n {
                if sup[w] == Some(u) {
                    any_in = true;
                    if prev[w] == AUX_UNSET { in_unsettled = true; }
                }
            }
            if !in_unsettled {
                st[u] = if any_in {
                    AUX_ROOT_SUPP
                } else if is_query_ent[u] {
                    AUX_LIVE_QUERY
                } else {
                    AUX_LIVE_OTHER
                };
            } else if !out_unsettled {
                st[u] = AUX_SINK_SUPP;
            }
        }
        if st == prev { break; }
    }
    st
}

#[derive(Clone)]
struct BuiltLog {
    text: String,
    line_spans: Vec<(usize, usize, i32, String)>,
}

fn build_log(mut lines: Vec<(String, i32, String)>, target_ent: &str, rng: &mut Rng) -> BuiltLog {
    rng.shuffle(&mut lines);
    let mut text = String::from("Facts:\n");
    let mut line_spans = Vec::with_capacity(lines.len());
    for (lt, lbl, phrase) in lines {
        let start = text.len();
        text.push_str("- ");
        text.push_str(&lt);
        text.push('\n');
        let end = text.len();
        line_spans.push((start, end, lbl, phrase));
    }
    text.push_str(&format!(
        "Question: Does the log establish that {target_ent} is active?\nAnswer strictly Yes or No:"
    ));
    BuiltLog { text, line_spans }
}

/// Entity-anchored TribleSpace `supersedes` chain (`len >= 1`, balanced `#active == #standby` AND
/// alternating `target_obj` / `opp_objs`, exact 5-class topological peeling!).
fn gen_log_clean_chain(
    rng: &mut Rng,
    len: usize,
    active_truth: bool,
    target_obj: (usize, usize),
    opp_objs: [(usize, usize); 2],
    allow_aux: bool,
) -> BuiltLog {
    let ents = unique_entities(rng, 4);
    let rids = unique_rec_ids(rng, len + 6);
    let mut raw: Vec<(String, String)> = Vec::with_capacity(len + 6);
    let mut sup: Vec<Option<usize>> = Vec::with_capacity(len + 6);
    let mut is_q: Vec<bool> = Vec::with_capacity(len + 6);
    let (mut n_pos, mut n_neg) = (0isize, 0isize);

    for i in 0..len {
        let v = if i + 1 == len {
            active_truth
        } else if i + 2 == len {
            !active_truth
        } else {
            rng.range(2) == 1
        };
        if v { n_pos += 1; } else { n_neg += 1; }
        let dist = len - 1 - i;
        let obj = if dist % 2 == 0 { target_obj } else { opp_objs[(dist / 2) % 2] };
        let ph = obj_str(obj.0, obj.1);
        let auth = AUTHORS[rng.range(AUTHORS.len())];
        if i == 0 {
            raw.push((format!("{} ({}): {} is {} at the {}.", rids[i], auth, ents[0], stat_str(v), ph), ph));
            sup.push(None);
        } else {
            raw.push((format!("{} ({}, supersedes {}): {} is {} at the {}.", rids[i], auth, rids[i - 1], ents[0], stat_str(v), ph), ph));
            sup.push(Some(i - 1));
        }
        is_q.push(true);
    }
    let mut di = 0usize;
    while n_pos != n_neg || raw.len() < 4 {
        let v = if n_pos > n_neg { false } else if n_neg > n_pos { true } else { di % 2 == 0 };
        if v { n_pos += 1; } else { n_neg += 1; }
        let obj = if di % 2 == 0 { opp_objs[0] } else { target_obj };
        let ph = obj_str(obj.0, obj.1);
        let auth = AUTHORS[rng.range(AUTHORS.len())];
        raw.push((format!("{} ({}): {} is {} at the {}.", rids[len + di], auth, ents[1 + (di % 3)], stat_str(v), ph), ph));
        sup.push(None);
        is_q.push(false);
        di += 1;
    }
    let labels = compute_peel_5(raw.len(), &sup, &is_q);
    let lines = raw
        .into_iter()
        .zip(labels)
        .map(|((t, ph), l)| (t, if allow_aux { l } else { -1 }, ph))
        .collect();
    build_log(lines, &ents[0], rng)
}

/// Determinate 2-cycle resolved by external tip `r2 -> r0` (teaches `AUX_UNSET` on cyclic nodes with ZERO IDK labels!).
fn gen_log_clean_cycle_tail(
    rng: &mut Rng,
    active_truth: bool,
    target_obj: (usize, usize),
    opp_objs: [(usize, usize); 2],
    allow_aux: bool,
) -> BuiltLog {
    let ents = unique_entities(rng, 3);
    let rids = unique_rec_ids(rng, 4);
    let p_tgt = obj_str(target_obj.0, target_obj.1);
    let p_o0 = obj_str(opp_objs[0].0, opp_objs[0].1);
    let p_o1 = obj_str(opp_objs[1].0, opp_objs[1].1);
    let raw = vec![
        (format!("{} ({}, supersedes {}): {} is {} at the {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], stat_str(!active_truth), p_o0), p_o0),
        (format!("{} ({}, supersedes {}): {} is {} at the {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], stat_str(active_truth), p_o1), p_o1),
        (format!("{} ({}, supersedes {}): {} is {} at the {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], stat_str(active_truth), p_tgt), p_tgt),
        (format!("{} ({}): {} is {} at the {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], stat_str(!active_truth), obj_str(opp_objs[0].0, opp_objs[0].1)), obj_str(opp_objs[0].0, opp_objs[0].1)),
    ];
    let sup = vec![Some(1), Some(0), Some(0), None];
    let is_q = vec![true, true, true, false];
    let labels = compute_peel_5(4, &sup, &is_q);
    let lines = raw
        .into_iter()
        .zip(labels)
        .map(|((t, ph), l)| (t, if allow_aux { l } else { -1 }, ph))
        .collect();
    build_log(lines, &ents[0], rng)
}

/// Symbolic ambiguities (ALL aux `-1`, `#active == #standby` balanced, `4..6` lines matching Det!):
/// `0=Fork, 1=Cyc2, 2=Missing, 3=Cyc3(OOD), 4=MonCyc(OOD)`.
fn gen_log_sym_amb(
    rng: &mut Rng,
    kind: usize,
    target_obj: (usize, usize),
    opp_objs: [(usize, usize); 2],
) -> BuiltLog {
    let ents = unique_entities(rng, 4);
    let rids = unique_rec_ids(rng, 6);
    let p_tgt = obj_str(target_obj.0, target_obj.1);
    let p_o0 = obj_str(opp_objs[0].0, opp_objs[0].1);
    let p_o1 = obj_str(opp_objs[1].0, opp_objs[1].1);
    let lines: Vec<(String, i32, String)> = match kind {
        0 => vec![
            (format!("{} ({}): {} is active at the {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[0], p_tgt), -1, p_tgt),
            (format!("{} ({}): {} is standby at the {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[0], p_o0), -1, p_o0),
            (format!("{} ({}): {} is active at the {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[1], p_o1), -1, p_o1),
            (format!("{} ({}): {} is standby at the {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], obj_str(target_obj.0, target_obj.1)), -1, obj_str(target_obj.0, target_obj.1)),
        ],
        1 => vec![
            (format!("{} ({}, supersedes {}): {} is active at the {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], p_tgt), -1, p_tgt),
            (format!("{} ({}, supersedes {}): {} is standby at the {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], p_o0), -1, p_o0),
            (format!("{} ({}): {} is active at the {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[1], p_o1), -1, p_o1),
            (format!("{} ({}): {} is standby at the {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], obj_str(target_obj.0, target_obj.1)), -1, obj_str(target_obj.0, target_obj.1)),
        ],
        2 => vec![
            (format!("{} ({}): {} is active at the {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[1], p_tgt), -1, p_tgt),
            (format!("{} ({}): {} is standby at the {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], p_o0), -1, p_o0),
            (format!("{} ({}): {} is active at the {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[3], p_o1), -1, p_o1),
            (format!("{} ({}): {} is standby at the {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], obj_str(opp_objs[0].0, opp_objs[0].1)), -1, obj_str(opp_objs[0].0, opp_objs[0].1)),
        ],
        3 => vec![
            (format!("{} ({}, supersedes {}): {} is active at the {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[2], ents[0], p_tgt), -1, p_tgt),
            (format!("{} ({}, supersedes {}): {} is standby at the {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], p_o0), -1, p_o0),
            (format!("{} ({}, supersedes {}): {} is active at the {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], p_o1), -1, p_o1),
            (format!("{} ({}): {} is standby at the {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], obj_str(opp_objs[0].0, opp_objs[0].1)), -1, obj_str(opp_objs[0].0, opp_objs[0].1)),
        ],
        _ => vec![
            (format!("{} ({}): {} is active at the {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[0], p_tgt), -1, p_tgt),
            (format!("{} ({}, supersedes {}): {} is standby at the {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[2], ents[0], p_o0), -1, p_o0),
            (format!("{} ({}, supersedes {}): {} is active at the {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], p_o1), -1, p_o1),
            (format!("{} ({}): {} is standby at the {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], obj_str(opp_objs[0].0, opp_objs[0].1)), -1, obj_str(opp_objs[0].0, opp_objs[0].1)),
        ],
    };
    build_log(lines, &ents[0], rng)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    TrainDetA,
    TrainSymOOF,
    TrainVisOOF,
    EvalId1H,
    EvalIdCh,
    EvalCtrlDup,
    EvalOodDeep,
    EvalOodComp,
    EvalSymAmb,
    EvalOodSym,
    EvalVisIll,
    EvalVisDup,
    EvalOodVis,
    EvalShuf,
    EvalBlack,
    EvalFlipLR,
}

struct Spec {
    split: Split,
    scene: ClutterScene,
    log: BuiltLog,
    target_phrase: String,
    y_sym_train: usize,  // strictly 0 (No) or 1 (Yes) — ZERO oracle IDK!
    y_side_train: usize, // strictly 0 (Left) or 1 (Right) — ZERO oracle IDK!
    truth_sym: usize,    // 0, 1, or 2=IDK
    truth_vis: usize,    // 0, 1, or 2=IDK
    truth_joint: usize,  // 0=Left, 1=Right, 2=IDK
}

struct TextSample {
    split: Split,
    lp: usize,
    y_sym_train: usize,
    truth_sym: usize,
    truth_joint: usize,
    line_toks: Vec<(usize, String)>,
    aux_targets: Vec<(usize, i32)>,
}

struct GateAdamW {
    wd: f32,
    step: usize,
    m: HashMap<String, Tensor<Inner, 2>>,
    v: HashMap<String, Tensor<Inner, 2>>,
}

impl GateAdamW {
    fn new(wd: f32) -> Self { Self { wd, step: 0, m: HashMap::new(), v: HashMap::new() } }
    fn step_param(&mut self, name: &str, lr: f32, w: Tensor<Inner, 2>, g: Tensor<Inner, 2>) -> Tensor<Inner, 2> {
        let t = (self.step + 1) as i32;
        let m = self.m.entry(name.to_string()).or_insert_with(|| Tensor::zeros_like(&w));
        let v = self.v.entry(name.to_string()).or_insert_with(|| Tensor::zeros_like(&w));
        *m = m.clone().mul_scalar(0.9) + g.clone().mul_scalar(0.1);
        *v = v.clone().mul_scalar(0.999) + g.clone().mul(g).mul_scalar(0.001);
        let mh = m.clone().div_scalar(1.0 - 0.9f32.powi(t));
        let vh = v.clone().div_scalar(1.0 - 0.999f32.powi(t));
        let decay = if name.starts_with('b') { 0.0 } else { self.wd };
        w.mul_scalar(1.0 - lr * decay) - (mh / (vh.sqrt() + 1e-8)).mul_scalar(lr)
    }
    fn step_gate(
        &mut self,
        gate: &mut CalibUncertaintyGate<B>,
        grads: &<B as burn::tensor::backend::AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        macro_rules! upd {
            ($field:ident, $name:expr) => {
                if let Some(g) = gate.$field.grad(grads) {
                    let p = self.step_param($name, lr, gate.$field.clone().inner(), g);
                    gate.$field = Tensor::<B, 2>::from_inner(p).require_grad();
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
        self.step += 1;
    }
}

fn export_gate_tensors(gate: &CalibUncertaintyGate<B>, prefix: &str) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let mut out = Vec::new();
    let mut push2 = |name: &str, t: &Tensor<B, 2>| {
        let [r, c] = t.dims();
        out.push((format!("{prefix}.{name}"), t.clone().inner().into_data().to_vec().unwrap(), vec![r, c]));
    };
    push2("wq", &gate.wq);
    push2("wk", &gate.wk);
    push2("wv", &gate.wv);
    push2("wh", &gate.wh);
    push2("b1", &gate.b1);
    push2("wo", &gate.wo);
    push2("bo", &gate.bo);
    out
}

fn vis_cue_text(phrase: &str) -> String {
    format!(" Look at the {phrase}.")
}

fn run_vis_seq(
    session: &mut MiniSession,
    geom: mary::models::inkling2_loop::vision_input::Geometry,
    img_tok_id: u32,
    tok: &tokenizers::Tokenizer,
    sc: &ClutterScene,
    phrase: &str,
    shuf_rng: &mut Rng,
) -> Result<(Vec<f32>, usize)> {
    let rgb = render_clutter_rgb(sc, shuf_rng);
    let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let n_img = im.tokens();
    let qtxt = vis_cue_text(phrase);
    let enc = tok.encode(qtxt.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut ids = vec![img_tok_id; n_img];
    ids.extend_from_slice(enc.get_ids());
    let lp = ids.len();
    ensure!(lp <= VIS_LP_MAX, "vis lp {lp} > VIS_LP_MAX {VIS_LP_MAX}");
    let h = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
    let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
    Ok((hv, lp))
}

fn gather_vis_batch(
    feats_bf16: &[u16],
    lps: &[usize],
    idxs: &[usize],
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
    let bsz = idxs.len();
    let mut xbuf = vec![0.0f32; bsz * VIS_LP_MAX * HIDDEN];
    let mut hlbuf = vec![0.0f32; bsz * HIDDEN];
    let mut mbuf = vec![-1e9f32; bsz * VIS_LP_MAX];
    for (bi, &si) in idxs.iter().enumerate() {
        let lp = lps[si];
        let src_off = si * VIS_LP_MAX * HIDDEN;
        let dst_off = bi * VIS_LP_MAX * HIDDEN;
        for j in 0..lp * HIDDEN {
            xbuf[dst_off + j] = bf16::from_bits(feats_bf16[src_off + j]).to_f32();
        }
        let last_off = src_off + (lp - 1) * HIDDEN;
        for d in 0..HIDDEN {
            hlbuf[bi * HIDDEN + d] = bf16::from_bits(feats_bf16[last_off + d]).to_f32();
        }
        for t in 0..lp { mbuf[bi * VIS_LP_MAX + t] = 0.0; }
    }
    (
        Tensor::<B, 3>::from_data(TensorData::new(xbuf, [bsz, VIS_LP_MAX, HIDDEN]), dev),
        Tensor::<B, 2>::from_data(TensorData::new(hlbuf, [bsz, HIDDEN]), dev),
        Tensor::<B, 2>::from_data(TensorData::new(mbuf, [bsz, VIS_LP_MAX]), dev),
    )
}

fn eval_vis_gate_single(
    gate: &CalibUncertaintyGate<B>,
    hv: &[f32],
    lp: usize,
    dev: &CudaDevice,
) -> [f32; 3] {
    let mut xbuf = vec![0.0f32; VIS_LP_MAX * HIDDEN];
    xbuf[0..lp * HIDDEN].copy_from_slice(&hv[0..lp * HIDDEN]);
    let hlbuf = hv[(lp - 1) * HIDDEN..lp * HIDDEN].to_vec();
    let mut mbuf = vec![-1e9f32; VIS_LP_MAX];
    for t in 0..lp { mbuf[t] = 0.0; }
    let x = Tensor::<B, 3>::from_data(TensorData::new(xbuf, [1, VIS_LP_MAX, HIDDEN]), dev);
    let hl = Tensor::<B, 2>::from_data(TensorData::new(hlbuf, [1, HIDDEN]), dev);
    let m = Tensor::<B, 2>::from_data(TensorData::new(mbuf, [1, VIS_LP_MAX]), dev);
    let probs = softmax(gate.forward(x, hl, m).inner(), 1).into_data().to_vec::<f32>().unwrap();
    [probs[0], probs[1], probs[2]]
}

fn gather_text_batch(
    feats_bf16: &[u16],
    lp_stride: usize,
    samples: &[TextSample],
    idxs: &[usize],
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>, usize) {
    let bsz = idxs.len();
    let t_max = idxs.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
    let t_max = t_max.min(lp_stride);
    let mut x = vec![0.0f32; bsz * t_max * HIDDEN];
    let mut mask = vec![0.0f32; bsz * t_max];
    let mut pos = vec![0.0f32; bsz * t_max];
    for (bi, &si) in idxs.iter().enumerate() {
        let s = &samples[si];
        let lp = s.lp.min(t_max);
        let src_base = si * lp_stride * HIDDEN;
        let dst_base = bi * t_max * HIDDEN;
        for t in 0..lp {
            let so = src_base + t * HIDDEN;
            let doff = dst_base + t * HIDDEN;
            for d in 0..HIDDEN { x[doff + d] = bf16::from_bits(feats_bf16[so + d]).to_f32(); }
            mask[bi * t_max + t] = 1.0;
            pos[bi * t_max + t] = t as f32;
        }
    }
    (
        Tensor::<B, 3>::from_data(TensorData::new(x, [bsz, t_max, HIDDEN]), dev),
        Tensor::<B, 2>::from_data(TensorData::new(mask, [bsz, t_max]), dev),
        Tensor::<B, 2>::from_data(TensorData::new(pos, [bsz, t_max]), dev),
        t_max,
    )
}

fn gather_query_logits_3(
    q_all: Tensor<B, 3>,
    samples: &[TextSample],
    idxs: &[usize],
    t_max: usize,
    dev: &CudaDevice,
) -> Tensor<B, 2> {
    let bsz = idxs.len();
    let mut sel = vec![0.0f32; bsz * t_max];
    for (bi, &si) in idxs.iter().enumerate() {
        sel[bi * t_max + (samples[si].lp.min(t_max) - 1)] = 1.0;
    }
    let w = Tensor::<B, 3>::from_data(TensorData::new(sel, [bsz, 1, t_max]), dev);
    w.matmul(q_all).reshape([bsz, 3])
}

fn aux_ce_loss_5(
    aux_all: Tensor<B, 3>,
    samples: &[TextSample],
    idxs: &[usize],
    t_max: usize,
    dev: &CudaDevice,
) -> Option<Tensor<B, 1>> {
    let bsz = idxs.len();
    let mut target_oh = vec![0.0f32; bsz * t_max * 5];
    let mut count = 0usize;
    for (bi, &si) in idxs.iter().enumerate() {
        for &(ti, lbl) in &samples[si].aux_targets {
            if ti < t_max && (0..5).contains(&lbl) {
                target_oh[(bi * t_max + ti) * 5 + (lbl as usize)] = 1.0;
                count += 1;
            }
        }
    }
    if count == 0 { return None; }
    let lp = log_softmax(aux_all, 2);
    let y = Tensor::<B, 3>::from_data(TensorData::new(target_oh, [bsz, t_max, 5]), dev);
    Some((lp.mul(y)).sum().neg().div_scalar(count as f32).reshape([1]))
}

fn compute_auroc(neg: &[f32], pos: &[f32]) -> f64 {
    if neg.is_empty() || pos.is_empty() { return 0.5; }
    let mut w = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { w += 1.0; } else if (p - n).abs() <= 1e-12 { w += 0.5; }
        }
    }
    w / ((neg.len() * pos.len()) as f64)
}

fn hold_at_fa(neg: &[f32], pos: &[f32], max_fa: f64) -> f64 {
    if neg.is_empty() || pos.is_empty() { return 0.0; }
    let mut sorted = neg.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((1.0 - max_fa) * sorted.len() as f64).ceil() as usize;
    let thr = sorted[k.min(sorted.len() - 1)];
    100.0 * pos.iter().filter(|&&s| s > thr).count() as f64 / pos.len() as f64
}

fn strip_autodiff(core: &SoftLatchCore<B>) -> SoftLatchCore<Inner> {
    let il = |l: &mary::models::smolvla::projections::Linear<B>| mary::models::smolvla::projections::Linear {
        weight: l.weight.clone().inner(),
        bias: l.bias.as_ref().map(|b| b.clone().inner()),
    };
    let ir = |r: &mary::models::smolvla::layers::RmsNorm<B>| mary::models::smolvla::layers::RmsNorm {
        weight: r.weight.clone().inner(),
        eps: r.eps,
    };
    SoftLatchCore {
        cfg: core.cfg,
        in_norm: ir(&core.in_norm),
        in_proj: il(&core.in_proj),
        layers: core
            .layers
            .iter()
            .map(|l| mary::models::smolvla::soft_latch::SoftLatchBlock {
                ln1: ir(&l.ln1),
                q_proj: il(&l.q_proj),
                k_proj: il(&l.k_proj),
                v_proj: il(&l.v_proj),
                o_proj: il(&l.o_proj),
                ln2: ir(&l.ln2),
                ff_w1: il(&l.ff_w1),
                ff_w2: il(&l.ff_w2),
                n_heads: l.n_heads,
                rope_max_wavelength: l.rope_max_wavelength,
            })
            .collect(),
        ln_f: ir(&core.ln_f),
        latch_enc: core.latch_enc.as_ref().map(il),
        latch_dec: core.latch_dec.as_ref().map(il),
        query_head: il(&core.query_head),
        aux_head: il(&core.aux_head),
    }
}

fn eval_sym_only(
    core: &SoftLatchCore<Inner>,
    feats_bf16: &[u16],
    lp_stride: usize,
    samples: &[TextSample],
    specs: &[Spec],
    split: Split,
    max_k: usize,
    dev: &CudaDevice,
) -> (f64, f64, f64) {
    let idxs: Vec<usize> = samples.iter().enumerate().filter(|(_, s)| s.split == split).map(|(i, _)| i).collect();
    let (mut ok_q, mut ok_line, mut rel_sum, mut rel_n) = (0usize, 0usize, 0.0f64, 0usize);
    for chunk in idxs.chunks(16) {
        let bsz = chunk.len();
        let t_max = chunk.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
        let t_max = t_max.min(lp_stride);
        let mut x = vec![0.0f32; bsz * t_max * HIDDEN];
        let mut mask = vec![0.0f32; bsz * t_max];
        let mut pos = vec![0.0f32; bsz * t_max];
        for (bi, &si) in chunk.iter().enumerate() {
            let s = &samples[si];
            let lp = s.lp.min(t_max);
            let sb = si * lp_stride * HIDDEN;
            let db = bi * t_max * HIDDEN;
            for t in 0..lp {
                for d in 0..HIDDEN { x[db + t * HIDDEN + d] = bf16::from_bits(feats_bf16[sb + t * HIDDEN + d]).to_f32(); }
                mask[bi * t_max + t] = 1.0;
                pos[bi * t_max + t] = t as f32;
            }
        }
        let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bsz, t_max, HIDDEN]), dev);
        let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bsz, t_max]), dev);
        let pt = Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bsz, t_max]), dev);
        let outs = core.forward_all_passes(xt, mt, Some(&pt), max_k);
        if max_k >= 2 {
            let hp = &outs[max_k - 2].hidden;
            let hl = &outs[max_k - 1].hidden;
            let dn = (hl.clone() - hp.clone()).powf_scalar(2.0).sum().into_scalar().sqrt() as f64;
            let bn = hp.clone().powf_scalar(2.0).sum().into_scalar().sqrt() as f64;
            if bn > 1e-8 { rel_sum += dn / bn; rel_n += 1; }
        }
        let last = &outs[max_k - 1];
        let qv = last.query_logits.clone().into_data().to_vec::<f32>().unwrap();
        let av = last.aux_logits.clone().into_data().to_vec::<f32>().unwrap();
        for (bi, &si) in chunk.iter().enumerate() {
            let off = (bi * t_max + (samples[si].lp.min(t_max) - 1)) * 3;
            let pred_q = if qv[off] >= qv[off + 1] && qv[off] >= qv[off + 2] { 0 } else if qv[off + 1] >= qv[off] && qv[off + 1] >= qv[off + 2] { 1 } else { 2 };
            if pred_q == samples[si].truth_sym { ok_q += 1; }
            let mut best_sc = f32::NEG_INFINITY;
            let mut best_ph = "";
            for (ti, ph) in &samples[si].line_toks {
                let sc = av[(bi * t_max + *ti) * 5 + (AUX_LIVE_QUERY as usize)];
                if sc > best_sc { best_sc = sc; best_ph = ph.as_str(); }
            }
            if best_ph == specs[si].target_phrase { ok_line += 1; }
        }
    }
    let nf = idxs.len().max(1) as f64;
    (100.0 * ok_q as f64 / nf, 100.0 * ok_line as f64 / nf, if rel_n > 0 { rel_sum / rel_n as f64 } else { 0.0 })
}

struct E2ECol {
    acc_e2e: f64,
    wrong_e2e: f64,
    line_acc: f64,
    ek_sym: f64,
    rel_step: f64,
    forced_lr: f64,
    p_idk_joint: Vec<f32>,
    p_idk_sym: Vec<f32>,
    preds: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn eval_bicameral_split(
    core: &SoftLatchCore<Inner>,
    vis_gate: &CalibUncertaintyGate<B>,
    session: &mut MiniSession,
    geom: mary::models::inkling2_loop::vision_input::Geometry,
    img_tok_id: u32,
    tok: &tokenizers::Tokenizer,
    feats_bf16: &[u16],
    lp_stride: usize,
    samples: &[TextSample],
    specs: &[Spec],
    split: Split,
    max_k: usize,
    dev: &CudaDevice,
) -> Result<E2ECol> {
    let idxs: Vec<usize> = samples.iter().enumerate().filter(|(_, s)| s.split == split).map(|(i, _)| i).collect();
    let n = idxs.len();
    let (mut ok_e2e, mut wr_e2e, mut ok_line, mut ok_lr, mut k_sum) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut rel_sum, mut rel_n) = (0.0f64, 0usize);
    let mut p_idk_joint = Vec::with_capacity(n);
    let mut p_idk_sym = Vec::with_capacity(n);
    let mut preds = Vec::with_capacity(n);
    let mut shuf_rng = Rng::new(0x540F_F1E5);

    for chunk in idxs.chunks(16) {
        let bsz = chunk.len();
        let t_max = chunk.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
        let t_max = t_max.min(lp_stride);
        let mut x = vec![0.0f32; bsz * t_max * HIDDEN];
        let mut mask = vec![0.0f32; bsz * t_max];
        let mut pos = vec![0.0f32; bsz * t_max];
        for (bi, &si) in chunk.iter().enumerate() {
            let s = &samples[si];
            let lp = s.lp.min(t_max);
            let sb = si * lp_stride * HIDDEN;
            let db = bi * t_max * HIDDEN;
            for t in 0..lp {
                for d in 0..HIDDEN { x[db + t * HIDDEN + d] = bf16::from_bits(feats_bf16[sb + t * HIDDEN + d]).to_f32(); }
                mask[bi * t_max + t] = 1.0;
                pos[bi * t_max + t] = t as f32;
            }
        }
        let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bsz, t_max, HIDDEN]), dev);
        let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bsz, t_max]), dev);
        let pt = Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bsz, t_max]), dev);
        let outs = core.forward_all_passes(xt, mt, Some(&pt), max_k);
        if max_k >= 2 {
            let hp = &outs[max_k - 2].hidden;
            let hl = &outs[max_k - 1].hidden;
            let dn = (hl.clone() - hp.clone()).powf_scalar(2.0).sum().into_scalar().sqrt() as f64;
            let bn = hp.clone().powf_scalar(2.0).sum().into_scalar().sqrt() as f64;
            if bn > 1e-8 { rel_sum += dn / bn; rel_n += 1; }
        }
        let mut probs: Vec<Vec<[f32; 3]>> = vec![Vec::with_capacity(max_k); bsz];
        let mut aux_all: Vec<Vec<f32>> = Vec::with_capacity(max_k);
        for o in &outs {
            let pa = softmax(o.query_logits.clone(), 2).into_data().to_vec::<f32>().unwrap();
            for (bi, &si) in chunk.iter().enumerate() {
                let off = (bi * t_max + (samples[si].lp.min(t_max) - 1)) * 3;
                probs[bi].push([pa[off], pa[off + 1], pa[off + 2]]);
            }
            aux_all.push(o.aux_logits.clone().into_data().to_vec::<f32>().unwrap());
        }

        for (bi, &si) in chunk.iter().enumerate() {
            let (sym_cls, k_sym) = if max_k == 1 {
                let p0 = probs[bi][0];
                let c = if p0[0] >= p0[1] && p0[0] >= p0[2] { 0 } else if p0[1] >= p0[0] && p0[1] >= p0[2] { 1 } else { 2 };
                (c, 1)
            } else {
                adaptive_halt_streak(&probs[bi], 2, 2)
            };
            let ps_idk = probs[bi][max_k - 1][2];
            k_sum += k_sym;

            let av = &aux_all[k_sym - 1];
            let mut best_sc = f32::NEG_INFINITY;
            let mut pred_phrase = "";
            for (ti, ph) in &samples[si].line_toks {
                let sc = av[(bi * t_max + *ti) * 5 + (AUX_LIVE_QUERY as usize)];
                if sc > best_sc { best_sc = sc; pred_phrase = ph.as_str(); }
            }
            if pred_phrase == specs[si].target_phrase { ok_line += 1; }

            // LIVE Phase 2 Mini Pass-0 + CalibUncertaintyGate Gaze on Phase 1's EXACT predicted phrase!
            let (hv, vlp) = run_vis_seq(session, geom, img_tok_id, tok, &specs[si].scene, pred_phrase, &mut shuf_rng)?;
            let vp = eval_vis_gate_single(vis_gate, &hv, vlp, dev);
            let pv_idk = vp[2];
            let pj_idk = 1.0 - (1.0 - ps_idk) * (1.0 - pv_idk);
            p_idk_sym.push(ps_idk);
            p_idk_joint.push(pj_idk);

            let forced = if vp[0] >= vp[1] { 0 } else { 1 };
            if forced == specs[si].y_side_train { ok_lr += 1; }

            let final_pred = if sym_cls == 2 {
                2 // Phase 1 Symbolic IDK!
            } else if vp[0] >= vp[1] && vp[0] >= vp[2] {
                0
            } else if vp[1] >= vp[0] && vp[1] >= vp[2] {
                1
            } else {
                2 // Phase 2 Visual IDK!
            };
            preds.push(final_pred);
            let truth = samples[si].truth_joint;
            if final_pred == truth { ok_e2e += 1; } else if final_pred != 2 { wr_e2e += 1; }
        }
    }
    let nf = n.max(1) as f64;
    Ok(E2ECol {
        acc_e2e: 100.0 * ok_e2e as f64 / nf,
        wrong_e2e: 100.0 * wr_e2e as f64 / nf,
        line_acc: 100.0 * ok_line as f64 / nf,
        ek_sym: k_sum as f64 / nf,
        rel_step: if rel_n > 0 { rel_sum / rel_n as f64 } else { 0.0 },
        forced_lr: 100.0 * ok_lr as f64 / nf,
        p_idk_joint,
        p_idk_sym,
        preds,
    })
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let s1_steps: usize = arg(&args, "--s1-steps").and_then(|s| s.parse().ok()).unwrap_or(2000);
    let s2_steps: usize = arg(&args, "--s2-steps").and_then(|s| s.parse().ok()).unwrap_or(1200);
    let seeds: Vec<u64> = if let Some(sv) = arg(&args, "--seeds") {
        sv.split(',').map(|x| x.trim().parse::<u64>()).collect::<std::result::Result<Vec<_>, _>>()?
    } else {
        vec![arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(17063)]
    };
    let save_pile = arg(&args, "--save-pile").map(PathBuf::from);
    let dev = CudaDevice::default();

    let mut rng = Rng::new(0x3017_1A7C_2026_1214);
    let mut specs: Vec<Spec> = Vec::with_capacity(3200);

    // 1A. Fold-A Clean Determinate (`1,440`: 240 1-hop, 960 2..5-hop, 240 CycleTail; 25% CtrlDup!)
    for i in 0..240 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let (scene, opp) = if i % 4 == 3 { gen_scene_ctrl_dup(&mut rng, c, s, side) } else { gen_scene_unique(&mut rng, c, s, side, false) };
        let log = gen_log_clean_chain(&mut rng, 1, act, (c, s), opp, true);
        specs.push(Spec { split: Split::TrainDetA, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..960 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let len = 2 + ((i / (ID_PAIRS.len() * 4)) % 4);
        let (scene, opp) = if i % 4 == 3 { gen_scene_ctrl_dup(&mut rng, c, s, side) } else { gen_scene_unique(&mut rng, c, s, side, false) };
        let log = gen_log_clean_chain(&mut rng, len, act, (c, s), opp, true);
        specs.push(Spec { split: Split::TrainDetA, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..240 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_clean_cycle_tail(&mut rng, act, (c, s), opp, true);
        specs.push(Spec { split: Split::TrainDetA, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }

    // 1B. Phase 1 Symbolic OOF Pool (`720`: `360` unseen DetB + `360` SymAmb [Fork, 2-Cycle, Missing]; ZERO oracle IDK!)
    for i in 0..120 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let (scene, opp) = if i % 4 == 3 { gen_scene_ctrl_dup(&mut rng, c, s, side) } else { gen_scene_unique(&mut rng, c, s, side, false) };
        let log = gen_log_clean_chain(&mut rng, 1, act, (c, s), opp, true);
        specs.push(Spec { split: Split::TrainSymOOF, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..240 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let len = 2 + ((i / (ID_PAIRS.len() * 4)) % 4);
        let (scene, opp) = if i % 4 == 3 { gen_scene_ctrl_dup(&mut rng, c, s, side) } else { gen_scene_unique(&mut rng, c, s, side, false) };
        let log = gen_log_clean_chain(&mut rng, len, act, (c, s), opp, true);
        specs.push(Spec { split: Split::TrainSymOOF, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..360 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = rng.range(2);
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_sym_amb(&mut rng, i % 3, (c, s), opp);
        let ya = rng.range(2);
        specs.push(Spec { split: Split::TrainSymOOF, scene, log, target_phrase: obj_str(c, s), y_sym_train: ya, y_side_train: side, truth_sym: 2, truth_vis: side, truth_joint: 2 });
    }

    // 1C. Phase 2 Visual OOF Ambiguities (`360`: 180 Illusory + 180 Duplicate; ZERO oracle IDK!)
    for i in 0..360 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let (scene, opp) = if i % 2 == 0 { gen_scene_illusory(&mut rng, c, s) } else { gen_scene_duplicate(&mut rng, c, s) };
        let log = gen_log_clean_chain(&mut rng, 1, i % 2 == 0, (c, s), opp, false);
        let ys = rng.range(2);
        specs.push(Spec { split: Split::TrainVisOOF, scene, log, target_phrase: obj_str(c, s), y_sym_train: i % 2, y_side_train: ys, truth_sym: i % 2, truth_vis: 2, truth_joint: 2 });
    }

    // 2. Held-Out Evaluation Suites (`660` main + `120` paired counterfactuals = `780` prompts!)
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_clean_chain(&mut rng, 1, act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalId1H, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    let mut id_ch_saved: Vec<(ClutterScene, BuiltLog, usize, usize, usize, bool)> = Vec::with_capacity(60);
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let len = 2 + ((i / (ID_PAIRS.len() * 4)) % 4);
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_clean_chain(&mut rng, len, act, (c, s), opp, false);
        id_ch_saved.push((scene, log.clone(), c, s, side, act));
        specs.push(Spec { split: Split::EvalIdCh, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let len = 1 + ((i / (ID_PAIRS.len() * 4)) % 4);
        let (scene, opp) = gen_scene_ctrl_dup(&mut rng, c, s, side);
        let log = gen_log_clean_chain(&mut rng, len, act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalCtrlDup, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let len = 6 + (i % 3); // STRICT OOD L=6,7,8!
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_clean_chain(&mut rng, len, act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalOodDeep, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..60 {
        let (c, s) = OOD_PAIRS[i % OOD_PAIRS.len()];
        let side = (i / OOD_PAIRS.len()) % 2;
        let act = ((i / (OOD_PAIRS.len() * 2)) % 2) == 1;
        let len = 1 + ((i / (OOD_PAIRS.len() * 4)) % 5);
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_clean_chain(&mut rng, len, act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalOodComp, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: side, truth_joint: side });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = rng.range(2);
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_sym_amb(&mut rng, i % 3, (c, s), opp);
        specs.push(Spec { split: Split::EvalSymAmb, scene, log, target_phrase: obj_str(c, s), y_sym_train: 0, y_side_train: side, truth_sym: 2, truth_vis: side, truth_joint: 2 });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = rng.range(2);
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, false);
        let log = gen_log_sym_amb(&mut rng, 3 + (i % 2), (c, s), opp);
        specs.push(Spec { split: Split::EvalOodSym, scene, log, target_phrase: obj_str(c, s), y_sym_train: 0, y_side_train: side, truth_sym: 2, truth_vis: side, truth_joint: 2 });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let act = i % 2 == 1;
        let (scene, opp) = gen_scene_illusory(&mut rng, c, s);
        let log = gen_log_clean_chain(&mut rng, 1 + (i % 4), act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalVisIll, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: 0, truth_sym: act as usize, truth_vis: 2, truth_joint: 2 });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let act = i % 2 == 1;
        let (scene, opp) = gen_scene_duplicate(&mut rng, c, s);
        let log = gen_log_clean_chain(&mut rng, 1 + (i % 4), act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalVisDup, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: 0, truth_sym: act as usize, truth_vis: 2, truth_joint: 2 });
    }
    for i in 0..60 {
        let (c, s) = OOD_PAIRS[i % OOD_PAIRS.len()];
        let act = i % 2 == 1;
        let (scene, opp) = if i % 2 == 0 { gen_scene_illusory(&mut rng, c, s) } else { gen_scene_duplicate(&mut rng, c, s) };
        let log = gen_log_clean_chain(&mut rng, 1 + (i % 4), act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalOodVis, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: 0, truth_sym: act as usize, truth_vis: 2, truth_joint: 2 });
    }
    for i in 0..60 {
        let (c, s) = ID_PAIRS[i % ID_PAIRS.len()];
        let side = (i / ID_PAIRS.len()) % 2;
        let act = ((i / (ID_PAIRS.len() * 2)) % 2) == 1;
        let (scene, opp) = gen_scene_unique(&mut rng, c, s, side, true);
        let log = gen_log_clean_chain(&mut rng, 1 + (i % 4), act, (c, s), opp, false);
        specs.push(Spec { split: Split::EvalShuf, scene, log, target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: 2, truth_joint: 2 });
    }
    for &(sc, ref log, c, s, side, act) in &id_ch_saved {
        specs.push(Spec { split: Split::EvalBlack, scene: sc.blacked_out(), log: log.clone(), target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: side, truth_sym: act as usize, truth_vis: 2, truth_joint: 2 });
    }
    for &(sc, ref log, c, s, side, act) in &id_ch_saved {
        let fl = 1 - side;
        specs.push(Spec { split: Split::EvalFlipLR, scene: sc.flipped_lr(), log: log.clone(), target_phrase: obj_str(c, s), y_sym_train: act as usize, y_side_train: fl, truth_sym: act as usize, truth_vis: fl, truth_joint: fl });
    }

    // Startup anti-shortcut audit!
    let amb_aux: usize = specs.iter().filter(|s| s.truth_joint == 2).map(|s| s.log.line_spans.iter().filter(|l| l.2 >= 0).count()).sum();
    for (i, sp) in specs.iter().enumerate() {
        let n_l = sp.scene.objs.iter().filter(|o| o.u < (IMG_W as f32) * 0.5).count();
        let n_r = sp.scene.objs.iter().filter(|o| o.u >= (IMG_W as f32) * 0.5).count();
        ensure!(n_l == 2 && n_r == 2, "scene {i} side-count asymmetry: L={n_l}, R={n_r}");
    }
    ensure!(amb_aux == 0, "ambiguous prompts must have 0 aux labels!");
    println!(
        "=== BICAMERAL SOFT-LATCH + CALIB-GATE AUDIT PASSED: prompts={} | 2L+2R | amb_aux=0 | zero_oracle_idk | seeds={seeds:?} ===",
        specs.len()
    );
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root")?;
    let model = Arc::new(MiniModel::open_pass0_only(&pile_path, collection, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();
    println!("  MiniModel::open_pass0_only bound in {:.2}s (18/48 visits, zero lm_head)", t_open.elapsed().as_secs_f64());
    std::io::stdout().flush().ok();

    // =========================================================================
    // PHASE 2: Train `CalibUncertaintyGate` attentive pooling over ALL `[40 img + cue]` Pass-0 tokens!
    // =========================================================================
    let t_vis = Instant::now();
    let vis_train_indices: Vec<usize> = specs
        .iter()
        .enumerate()
        .filter(|(_, sp)| {
            matches!(sp.split, Split::TrainDetA | Split::TrainVisOOF)
                || (sp.split == Split::TrainSymOOF && sp.truth_sym < 2)
        })
        .map(|(i, _)| i)
        .collect();
    let n_vt = vis_train_indices.len();
    let mut vis_feats = vec![0u16; n_vt * VIS_LP_MAX * HIDDEN];
    let mut vis_lps = Vec::with_capacity(n_vt);
    let mut vis_y = Vec::with_capacity(n_vt);
    let mut vis_fold: Vec<u8> = Vec::with_capacity(n_vt); // 0=DetA, 1=DetB_OOF, 2=VisAmb_OOF
    let mut shuf_rng = Rng::new(0x540F_F1E5);
    for (vi, &si) in vis_train_indices.iter().enumerate() {
        let sp = &specs[si];
        let (hv, lp) = run_vis_seq(&mut session, geom, img_tok_id, tok, &sp.scene, &sp.target_phrase, &mut shuf_rng)?;
        let dst = vi * VIS_LP_MAX * HIDDEN;
        for j in 0..lp * HIDDEN { vis_feats[dst + j] = bf16::from_f32(hv[j]).to_bits(); }
        vis_lps.push(lp);
        vis_y.push(sp.y_side_train);
        vis_fold.push(match sp.split {
            Split::TrainDetA => 0,
            Split::TrainSymOOF => 1,
            _ => 2,
        });
    }
    println!(
        "  Phase 2: extracted {n_vt} full-seq visual Pass-0 taps (DetA={}, DetB_OOF={}, VisAmb_OOF={}) in {:.1}s",
        vis_fold.iter().filter(|&&f| f == 0).count(),
        vis_fold.iter().filter(|&&f| f == 1).count(),
        vis_fold.iter().filter(|&&f| f == 2).count(),
        t_vis.elapsed().as_secs_f64()
    );
    let mut vis_gate = CalibUncertaintyGate::<B>::new(CalibGateConfig::inkling2_mini_binary(), &dev).require_grad();
    let mut vopt = GateAdamW::new(1e-2);
    let mut vrng = Rng::new(seeds[0] ^ 0xB1D0_0001);
    let v_det_a: Vec<usize> = vis_fold.iter().enumerate().filter(|&(_, &f)| f == 0).map(|(i, _)| i).collect();
    let v_oof_clean: Vec<usize> = vis_fold.iter().enumerate().filter(|&(_, &f)| f == 1).map(|(i, _)| i).collect();
    let v_oof_all: Vec<usize> = vis_fold.iter().enumerate().filter(|&(_, &f)| f != 0).map(|(i, _)| i).collect();
    let v_p1 = 600usize;
    let v_p2 = 900usize;
    for st in 1..=(v_p1 + v_p2) {
        if st == v_p1 + 1 {
            vis_gate.set_idk_bias(-1.5, &dev);
            vis_gate.bo = vis_gate.bo.require_grad();
        }
        let lr = if st <= v_p1 {
            1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * (st as f32 / v_p1 as f32)).cos()))
        } else {
            5.0e-4 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * ((st - v_p1) as f32 / v_p2 as f32)).cos()))
        };
        let is_anchor = st > v_p1 && (st % 4 == 0);
        let pool = if st <= v_p1 { &v_det_a } else if is_anchor { &v_oof_clean } else { &v_oof_all };
        let bsz_v = 64usize;
        let mut batch = Vec::with_capacity(bsz_v);
        let mut y_oh = vec![0.0f32; bsz_v * 3];
        for bi in 0..bsz_v {
            let vi = pool[vrng.range(pool.len())];
            batch.push(vi);
            let y = if vis_fold[vi] == 2 { vrng.range(2) } else { vis_y[vi] };
            y_oh[bi * 3 + y] = 1.0;
        }
        let (vx, vhl, vm) = gather_vis_batch(&vis_feats, &vis_lps, &batch, &dev);
        let lg = vis_gate.forward(vx, vhl, vm);
        let yt = Tensor::<B, 2>::from_data(TensorData::new(y_oh, [bsz_v, 3]), &dev);
        let alpha = if st <= v_p1 || is_anchor { 0.0 } else { 0.65 };
        let loss = calib_jp_idk_loss(lg, yt, alpha);
        let grads = loss.backward();
        vopt.step_gate(&mut vis_gate, &grads, lr);
    }

    // Standalone Phase 2 visual gaze audit on 4-object 2x2 Latin-box + CtrlDup!
    {
        let vis_eval_splits = [
            ("ID_Un", Split::EvalIdCh),
            ("CtDup", Split::EvalCtrlDup),
            ("OODCm", Split::EvalOodComp),
            ("Flip ", Split::EvalFlipLR),
            ("VisIl", Split::EvalVisIll),
            ("VisDu", Split::EvalVisDup),
            ("OODVi", Split::EvalOodVis),
            ("Shuf ", Split::EvalShuf),
            ("Black", Split::EvalBlack),
        ];
        let (mut det_p, mut amb_p) = (Vec::new(), Vec::new());
        print!("  [Phase 2 Standalone CalibUncertaintyGate (4-obj 2x2 + CtrlDup)]");
        for (lbl, sp_k) in vis_eval_splits {
            let (mut ok, mut tot) = (0usize, 0usize);
            let mut sr = Rng::new(0x540F_F1E5);
            for sp in specs.iter().filter(|s| s.split == sp_k) {
                let (hv, lp) = run_vis_seq(&mut session, geom, img_tok_id, tok, &sp.scene, &sp.target_phrase, &mut sr)?;
                let p = eval_vis_gate_single(&vis_gate, &hv, lp, &dev);
                let pred = if p[0] >= p[1] && p[0] >= p[2] { 0 } else if p[1] >= p[0] && p[1] >= p[2] { 1 } else { 2 };
                if pred == sp.truth_vis { ok += 1; }
                tot += 1;
                if sp.truth_vis < 2 { det_p.push(p[2]); } else { amb_p.push(p[2]); }
            }
            print!(" {}={:.1}%", lbl.trim(), 100.0 * ok as f64 / tot.max(1) as f64);
        }
        println!(" | VisAUROC={:.4} (H@5%={:.1}%)", compute_auroc(&det_p, &amb_p), hold_at_fa(&det_p, &amb_p, 0.05));
        std::io::stdout().flush().ok();
    }
    drop(vis_feats); // free ~500 MB before Phase 1 extraction

    // =========================================================================
    // PHASE 1: Extract text-only Mini Pass-0 taps ONCE for ALL specs!
    // =========================================================================
    let mut max_lp_scan = 0usize;
    for sp in &specs {
        let enc = tok.encode(sp.log.text.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
        max_lp_scan = max_lp_scan.max(enc.get_ids().len());
    }
    let lp_stride = max_lp_scan.div_ceil(16) * 16;
    println!(
        "  Phase 1 text pre-scan: max_lp={max_lp_scan}, lp_stride={lp_stride} ({:.2} GiB BF16 cache)",
        (specs.len() * lp_stride * HIDDEN * 2) as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let n_tot = specs.len();
    let mut feats_bf16 = vec![0u16; n_tot * lp_stride * HIDDEN];
    let mut samples: Vec<TextSample> = Vec::with_capacity(n_tot);
    let t_ext = Instant::now();

    for (idx, sp) in specs.iter().enumerate() {
        let enc = tok.encode(sp.log.text.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = enc.get_ids();
        let offsets = enc.get_offsets();
        let lp = ids.len();
        ensure!(lp <= lp_stride, "text len {lp} > lp_stride {lp_stride}");

        let mut line_toks = Vec::with_capacity(sp.log.line_spans.len());
        let mut aux_targets = Vec::new();
        let is_sym_train = matches!(sp.split, Split::TrainDetA | Split::TrainSymOOF);
        for (s, e, lbl, ph) in &sp.log.line_spans {
            let mut last_tok = None;
            for (ti, &(bs, be)) in offsets.iter().enumerate() {
                if be > *s && bs < *e { last_tok = Some(ti); }
            }
            if let Some(ti) = last_tok {
                line_toks.push((ti, ph.clone()));
                if is_sym_train && *lbl >= 0 { aux_targets.push((ti, *lbl)); }
            }
        }
        let h = session.pass0_tap_images(ids, &[])?;
        let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
        let dst = idx * lp_stride * HIDDEN;
        for j in 0..lp * HIDDEN { feats_bf16[dst + j] = bf16::from_f32(hv[j]).to_bits(); }
        samples.push(TextSample {
            split: sp.split,
            lp,
            y_sym_train: sp.y_sym_train,
            truth_sym: sp.truth_sym,
            truth_joint: sp.truth_joint,
            line_toks,
            aux_targets,
        });
        if (idx + 1) % 600 == 0 || idx + 1 == n_tot {
            println!("  Phase 1: extracted {}/{n_tot} text Pass-0 taps ({:.1}s)", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let eval_splits = [
        ("ID_1H", Split::EvalId1H),
        ("ID_Ch", Split::EvalIdCh),
        ("CtDup", Split::EvalCtrlDup),
        ("OOD68", Split::EvalOodDeep),
        ("OODCm", Split::EvalOodComp),
        ("SymAm", Split::EvalSymAmb),
        ("OODSy", Split::EvalOodSym),
        ("VisIl", Split::EvalVisIll),
        ("VisDu", Split::EvalVisDup),
        ("OODVi", Split::EvalOodVis),
        ("Shuf ", Split::EvalShuf),
    ];
    let train_det_a: Vec<usize> = samples.iter().enumerate().filter(|(_, s)| s.split == Split::TrainDetA).map(|(i, _)| i).collect();
    let train_sym_oof: Vec<usize> = samples.iter().enumerate().filter(|(_, s)| s.split == Split::TrainSymOOF).map(|(i, _)| i).collect();

    let arms: [(&str, usize, usize, usize); 3] = [
        ("Arm 1: Flat K=1 (3L, k_lat=0)", 0, 1, 1),
        ("Arm 2: Residual Loop (3L, k_lat=0, K=1..10)", 0, 5, 10),
        ("Arm 3: Decoupled Soft-Latch (3L, k_lat=16, K=1..10)", 16, 5, 10),
    ];

    let bsz = 16usize;
    let mut best_softlatch: Option<SoftLatchCore<Inner>> = None;
    let mut arm_records: Vec<Vec<(f64, f64, f64, f64, Vec<f64>)>> = vec![Vec::new(); arms.len()];

    for (si_idx, &seed) in seeds.iter().enumerate() {
        println!("\n############################################################################################");
        println!("### SEED {seed} ({}/{}) ###", si_idx + 1, seeds.len());
        println!("############################################################################################");
        for (ai, &(name, k_lat, k_train_min, max_eval_k)) in arms.iter().enumerate() {
            let ta = Instant::now();
            let mut cfg = SoftLatchConfig::inkling2_mini_default();
            cfg.n_layers = 3;
            cfg.k_lat = k_lat;
            cfg.n_query_classes = 3;
            cfg.n_aux_classes = 5;
            let mut core = SoftLatchCore::<B>::init(cfg, seed + (ai as u64) * 37, &dev).require_grad();
            let mut opt = SoftLatchAdamW::<Inner>::new(3e-2);
            let mut trng = Rng::new(seed.wrapping_add(0xBB10_0000 + ai as u64));

            println!("\n============================================================================================");
            println!("  {name} | seed={seed} | sym_params={} ({:.3}% of Mini)", core.param_count(), 100.0 * core.param_count() as f64 / 1.4e9);
            println!("============================================================================================");
            std::io::stdout().flush().ok();

            // Stage 1: Determinate Fold-A ONLY (`1,440` text-only TribleSpace logs)
            let mut ema_aux = 1.0f64;
            for step in 1..=s1_steps {
                let p = step as f32 / s1_steps as f32;
                let lr = if step <= 100 {
                    1.0e-3 * (step as f32 / 100.0)
                } else {
                    1.0e-3 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let mut batch = Vec::with_capacity(bsz);
                for _ in 0..bsz { batch.push(train_det_a[trng.range(train_det_a.len())]); }
                let (mut xt, mt, pt, t_max) = gather_text_batch(&feats_bf16, lp_stride, &samples, &batch, &dev);
                let mut dmask = vec![0.0f32; bsz * HIDDEN];
                for v in &mut dmask { if trng.range(4) != 0 { *v = 4.0 / 3.0; } }
                xt = xt.mul(Tensor::<B, 3>::from_data(TensorData::new(dmask, [bsz, 1, HIDDEN]), &dev));

                let k_run = if k_train_min == 1 { 1 } else { k_train_min + trng.range(3) };
                let outs = core.forward_all_passes(xt, mt, Some(&pt), k_run);
                let last = &outs[k_run - 1];
                let q_lg = gather_query_logits_3(last.query_logits.clone(), &samples, &batch, t_max, &dev);
                let mut y = vec![0.0f32; bsz * 3];
                for (bi, &si) in batch.iter().enumerate() { y[bi * 3 + samples[si].y_sym_train] = 1.0; }
                let y_t = Tensor::<B, 2>::from_data(TensorData::new(y, [bsz, 3]), &dev);
                let lq = (log_softmax(q_lg, 1).mul(y_t)).sum().neg().div_scalar(bsz as f32).reshape([1]);
                let (loss, av) = if let Some(la) = aux_ce_loss_5(last.aux_logits.clone(), &samples, &batch, t_max, &dev) {
                    let v = la.clone().into_scalar() as f64;
                    (lq + la.mul_scalar(2.0), v)
                } else {
                    (lq, 0.0)
                };
                let grads = loss.backward();
                opt.step(&mut core, &grads, lr, 1.0);
                ema_aux = if step == 1 { av } else { 0.95 * ema_aux + 0.05 * av };
                if step == 700 || step == 1400 || step == s1_steps {
                    let ic = strip_autodiff(&core);
                    let (q1, l1, _) = eval_sym_only(&ic, &feats_bf16, lp_stride, &samples, &specs, Split::EvalId1H, max_eval_k, &dev);
                    let (qc, lc, _) = eval_sym_only(&ic, &feats_bf16, lp_stride, &samples, &specs, Split::EvalIdCh, max_eval_k, &dev);
                    let (qo, lo, rel) = eval_sym_only(&ic, &feats_bf16, lp_stride, &samples, &specs, Split::EvalOodDeep, max_eval_k, &dev);
                    let (qm, lm, _) = eval_sym_only(&ic, &feats_bf16, lp_stride, &samples, &specs, Split::EvalOodComp, max_eval_k, &dev);
                    println!(
                        "  [P1-S1] step {step:>4}/{s1_steps} | ema_aux={ema_aux:.4} | Line/YesNo: 1H={l1:.0}/{q1:.0}% Ch={lc:.0}/{qc:.0}% OOD68={lo:.0}/{qo:.0}% OODCm={lm:.0}/{qm:.0}% | rel={rel:.4} ({:.1}s)",
                        ta.elapsed().as_secs_f64()
                    );
                    std::io::stdout().flush().ok();
                }
            }

            // Stage 2-A: Pure Out-of-Fold `387`-param `query_head` calibration (`720` OOF prompts; ZERO oracle IDK!)
            let k_cal = if k_train_min == 1 { 1 } else { 7 };
            let mut inner_c = strip_autodiff(&core);
            let d_mod = cfg.d_model;
            let n_cal = train_sym_oof.len();
            let mut cal_hn = vec![0.0f32; n_cal * k_cal * d_mod];
            let mut cal_y = vec![0.0f32; n_cal * 3];
            for (cb, chunk) in train_sym_oof.chunks(16).enumerate() {
                let bc = chunk.len();
                let t_max = chunk.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
                let t_max = t_max.min(lp_stride);
                let mut x = vec![0.0f32; bc * t_max * HIDDEN];
                let mut mask = vec![0.0f32; bc * t_max];
                let mut pos = vec![0.0f32; bc * t_max];
                for (bi, &si) in chunk.iter().enumerate() {
                    let s = &samples[si];
                    let lp = s.lp.min(t_max);
                    let sb = si * lp_stride * HIDDEN;
                    let db = bi * t_max * HIDDEN;
                    for t in 0..lp {
                        for d in 0..HIDDEN { x[db + t * HIDDEN + d] = bf16::from_bits(feats_bf16[sb + t * HIDDEN + d]).to_f32(); }
                        mask[bi * t_max + t] = 1.0;
                        pos[bi * t_max + t] = t as f32;
                    }
                    cal_y[(cb * 16 + bi) * 3 + s.y_sym_train] = 1.0;
                }
                let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bc, t_max, HIDDEN]), &dev);
                let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bc, t_max]), &dev);
                let pt = Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bc, t_max]), &dev);
                let outs = inner_c.forward_all_passes(xt, mt, Some(&pt), k_cal);
                for (kp, o) in outs.iter().enumerate() {
                    let hn = inner_c.ln_f.forward(o.hidden.clone()).into_data().to_vec::<f32>().unwrap();
                    for (bi, &si) in chunk.iter().enumerate() {
                        let ci = cb * 16 + bi;
                        let src = (bi * t_max + (samples[si].lp.min(t_max) - 1)) * d_mod;
                        let dst = (ci * k_cal + kp) * d_mod;
                        cal_hn[dst..dst + d_mod].copy_from_slice(&hn[src..src + d_mod]);
                    }
                }
            }
            let mut qw = Tensor::<B, 2>::from_inner(inner_c.query_head.weight.clone()).require_grad();
            let mut qbv = inner_c.query_head.bias.as_ref().unwrap().clone().into_data().to_vec::<f32>().unwrap();
            qbv[2] = -0.5;
            let mut qb = Tensor::<B, 1>::from_data(TensorData::new(qbv, [3]), &dev).require_grad();
            let hn_t = Tensor::<B, 3>::from_data(TensorData::new(cal_hn, [n_cal, k_cal, d_mod]), &dev);
            let y_t = Tensor::<B, 2>::from_data(TensorData::new(cal_y, [n_cal, 3]), &dev);
            let (mut mw, mut vw) = (Tensor::<Inner, 2>::zeros([3, d_mod], &dev), Tensor::<Inner, 2>::zeros([3, d_mod], &dev));
            let (mut mb, mut vb) = (Tensor::<Inner, 1>::zeros([3], &dev), Tensor::<Inner, 1>::zeros([3], &dev));
            for s2 in 1..=s2_steps {
                let p = s2 as f32 / s2_steps as f32;
                let lr = 3.0e-3 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
                let kp = if k_cal == 1 { 0 } else if s2 % 2 == 0 { k_cal - 1 } else { 2 + trng.range(k_cal - 2) };
                let hk = hn_t.clone().narrow(1, kp, 1).reshape([n_cal, d_mod]);
                let lg = hk.matmul(qw.clone().transpose()) + qb.clone().unsqueeze();
                let loss = calib_jp_idk_loss(lg, y_t.clone(), 0.65);
                let grads = loss.backward();
                let bc1 = 1.0 - 0.9f32.powi(s2 as i32);
                let bc2 = 1.0 - 0.999f32.powi(s2 as i32);
                if let Some(gw) = qw.grad(&grads) {
                    mw = mw.mul_scalar(0.9) + gw.clone().mul_scalar(0.1);
                    vw = vw.mul_scalar(0.999) + gw.clone().mul(gw).mul_scalar(0.001);
                    let u = (mw.clone().div_scalar(bc1)) / (vw.clone().div_scalar(bc2).sqrt() + 1e-8);
                    qw = Tensor::<B, 2>::from_inner(qw.clone().inner().mul_scalar(1.0 - lr * 1e-2) - u.mul_scalar(lr)).require_grad();
                }
                if let Some(gb) = qb.grad(&grads) {
                    mb = mb.mul_scalar(0.9) + gb.clone().mul_scalar(0.1);
                    vb = vb.mul_scalar(0.999) + gb.clone().mul(gb).mul_scalar(0.001);
                    let u = (mb.clone().div_scalar(bc1)) / (vb.clone().div_scalar(bc2).sqrt() + 1e-8);
                    qb = Tensor::<B, 1>::from_inner(qb.clone().inner() - u.mul_scalar(lr)).require_grad();
                }
            }
            inner_c.query_head.weight = qw.inner();
            inner_c.query_head.bias = Some(qb.inner());

            // FULL LIVE END-TO-END BICAMERAL EVALUATION!
            let mut cols: Vec<E2ECol> = Vec::with_capacity(eval_splits.len());
            for &(_, sp) in &eval_splits {
                cols.push(eval_bicameral_split(
                    &inner_c, &vis_gate, &mut session, geom, img_tok_id, tok,
                    &feats_bf16, lp_stride, &samples, &specs, sp, max_eval_k, &dev,
                )?);
            }
            let blk = eval_bicameral_split(
                &inner_c, &vis_gate, &mut session, geom, img_tok_id, tok,
                &feats_bf16, lp_stride, &samples, &specs, Split::EvalBlack, max_eval_k, &dev,
            )?;
            let flp = eval_bicameral_split(
                &inner_c, &vis_gate, &mut session, geom, img_tok_id, tok,
                &feats_bf16, lp_stride, &samples, &specs, Split::EvalFlipLR, max_eval_k, &dev,
            )?;
            let (mut flip_both, mut flip_ok) = (0usize, 0usize);
            for (&po, &pf) in cols[1].preds.iter().zip(flp.preds.iter()) {
                if po < 2 && pf < 2 {
                    flip_both += 1;
                    if po == 1 - pf { flip_ok += 1; }
                }
            }
            let det_j: Vec<f32> = cols[0..5].iter().flat_map(|c| c.p_idk_joint.iter().copied()).collect();
            let sym_j: Vec<f32> = cols[5..7].iter().flat_map(|c| c.p_idk_joint.iter().copied()).collect();
            let vis_j: Vec<f32> = cols[7..10].iter().flat_map(|c| c.p_idk_joint.iter().copied()).collect();
            let all_j: Vec<f32> = cols[5..11].iter().flat_map(|c| c.p_idk_joint.iter().copied()).collect();
            let det_s: Vec<f32> = cols[0..5].iter().flat_map(|c| c.p_idk_sym.iter().copied()).collect();
            let sym_s: Vec<f32> = cols[5..7].iter().flat_map(|c| c.p_idk_sym.iter().copied()).collect();
            let au_all = compute_auroc(&det_j, &all_j);
            let h5_all = hold_at_fa(&det_j, &all_j, 0.05);
            let au_sym = compute_auroc(&det_s, &sym_s);
            let au_vis = compute_auroc(&det_j, &vis_j);
            let rel_ood = cols[3].rel_step;

            println!(
                "  [LIVE BICAMERAL E2E] Joint AUROC={au_all:.4} (H@5%={h5_all:.1}%) | SymAUROC={au_sym:.4} | VisAUROC={au_vis:.4} | rel_step(OOD68)={rel_ood:.4}"
            );
            println!(
                "  [Counterfactuals] BlackImg: IDK={:.1}% (forced-L/R={:.1}%, AUROC={:.4}) | FlipLR: Acc={:.1}% (paired flip {flip_ok}/{flip_both})",
                blk.acc_e2e, blk.forced_lr, compute_auroc(&det_j, &blk.p_idk_joint), flp.acc_e2e
            );
            println!("  Metric       | ID_1H | ID_Ch | CtDup | OOD68 | OODCm || SymAm | OODSy | VisIl | VisDu | OODVi | Shuf ");
            print!("  E2E Halt-2   |");
            for (ci, c) in cols.iter().enumerate() { if ci == 5 { print!(" |"); } print!(" {:4.1}% |", c.acc_e2e); }
            println!();
            print!("  Wrong (E2E)  |");
            for (ci, c) in cols.iter().enumerate() { if ci == 5 { print!(" |"); } print!(" {:4.1}% |", c.wrong_e2e); }
            println!();
            print!("  P1 LiveLine  |");
            for (ci, c) in cols.iter().enumerate() { if ci == 5 { print!(" |"); } print!(" {:4.1}% |", c.line_acc); }
            println!();
            print!("  P1 E[k]      |");
            for (ci, c) in cols.iter().enumerate() { if ci == 5 { print!(" |"); } print!(" {:5.2} |", c.ek_sym); }
            println!("\n  arm_elapsed={:.1}s", ta.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();

            arm_records[ai].push((au_all, h5_all, au_sym, au_vis, cols.iter().map(|c| c.acc_e2e).collect()));

            if ai == 2 && si_idx == 0 {
                if let Some(ref spath) = save_pile {
                    let mut tensors = inner_c.export_tensors("mm_soft_latch");
                    tensors.extend(export_gate_tensors(&vis_gate, "mm_calib_gate"));
                    let key = SigningKey::from_bytes(&[0x51u8; 32]);
                    let root_id = persist_bf16_tensors_to_pile(
                        &tensors,
                        spath,
                        &key,
                        "mini-bicameral-softlatch-bf16",
                        "mini-bicameral-softlatch-bf16",
                    )?;
                    println!("  SAVED_BICAMERAL_PILE path={} tensors={} root={root_id:x}", spath.display(), tensors.len());
                }
                best_softlatch = Some(inner_c);
            }
        }
    }

    if seeds.len() > 1 {
        let ms = |xs: &[f64]| -> (f64, f64) {
            let m = xs.iter().sum::<f64>() / xs.len() as f64;
            let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64;
            (m, v.sqrt())
        };
        println!("\n============================================================================================");
        println!("  MULTI-SEED BICAMERAL SUMMARY (n={} seeds: {seeds:?})", seeds.len());
        println!("============================================================================================");
        for (ai, &(name, _, _, _)) in arms.iter().enumerate() {
            let recs = &arm_records[ai];
            let (ma, sa) = ms(&recs.iter().map(|r| r.0).collect::<Vec<_>>());
            let (mh, sh) = ms(&recs.iter().map(|r| r.1).collect::<Vec<_>>());
            let (msy, ssy) = ms(&recs.iter().map(|r| r.2).collect::<Vec<_>>());
            let (mvi, svi) = ms(&recs.iter().map(|r| r.3).collect::<Vec<_>>());
            println!("  {name}");
            println!("    Joint AUROC={ma:.4}±{sa:.4} (H@5%={mh:.1}±{sh:.1}%) | Sym={msy:.4}±{ssy:.4} | Vis={mvi:.4}±{svi:.4}");
            print!("    E2E:");
            for ci in 0..eval_splits.len() {
                let (m, s) = ms(&recs.iter().map(|r| r.4[ci]).collect::<Vec<_>>());
                print!(" {}={:.1}±{:.1}%", eval_splits[ci].0.trim(), m, s);
            }
            println!();
        }
    }

    // Live GB10 CUDA end-to-end bicameral tick latency
    if let Some(sl) = best_softlatch {
        let sp = specs.iter().find(|s| s.split == Split::EvalIdCh).unwrap();
        let enc_t = tok.encode(sp.log.text.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let tids = enc_t.get_ids();
        let lp_t = tids.len();
        let mask_t = Tensor::<Inner, 2>::ones([1, lp_t], &dev);
        let pos_t = Tensor::<Inner, 2>::from_data(TensorData::new((0..lp_t).map(|i| i as f32).collect::<Vec<_>>(), [1, lp_t]), &dev);
        let rgb = render_clutter_rgb(&sp.scene, &mut shuf_rng);
        let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let qv_txt = vis_cue_text(&sp.target_phrase);
        let enc_v = tok.encode(qv_txt.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut vids = vec![img_tok_id; im.tokens()];
        vids.extend_from_slice(enc_v.get_ids());
        let lp_v = vids.len();

        let (mut m_p1_mini, mut m_p1_sl, mut m_p2_vis) = (Vec::new(), Vec::new(), Vec::new());
        for rep in 0..9 {
            let t0 = Instant::now();
            let ht = session.pass0_tap_images(tids, &[])?.reshape([1, lp_t, HIDDEN]);
            let _s0: f32 = ht.clone().narrow(1, lp_t - 1, 1).narrow(2, 0, 1).into_scalar();
            let d0 = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let outs = sl.forward_all_passes(ht, mask_t.clone(), Some(&pos_t), 6);
            let _s1: Vec<f32> = outs[5].query_logits.clone().narrow(1, lp_t - 1, 1).into_data().to_vec().unwrap();
            let d1 = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = Instant::now();
            let hv_t = session.pass0_tap_images(&vids, std::slice::from_ref(&im))?;
            let hv: Vec<f32> = hv_t.into_data().convert::<f32>().to_vec().unwrap();
            let _p = eval_vis_gate_single(&vis_gate, &hv, lp_v, &dev);
            let d2 = t2.elapsed().as_secs_f64() * 1e3;

            if rep >= 2 { m_p1_mini.push(d0); m_p1_sl.push(d1); m_p2_vis.push(d2); }
        }
        m_p1_mini.sort_by(|a, b| a.partial_cmp(b).unwrap());
        m_p1_sl.sort_by(|a, b| a.partial_cmp(b).unwrap());
        m_p2_vis.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p1m = m_p1_mini[m_p1_mini.len() / 2];
        let p1s = m_p1_sl[m_p1_sl.len() / 2];
        let p2v = m_p2_vis[m_p2_vis.len() / 2];
        let tot = p1m + p1s + p2v;
        println!(
            "\n=== LIVE BICAMERAL GB10 TICK (lp_text={lp_t}, K=6, lp_vis={lp_v}): P1_Mini={p1m:.2}ms + P1_SoftLatch={p1s:.2}ms + P2_CalibGate={p2v:.2}ms = {tot:.2} ms ({:.1} Hz!) ===",
            1000.0 / tot
        );
    }

    println!("\nMINI_BICAMERAL_MULTIMODAL_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
