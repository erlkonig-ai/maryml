//! Goal `63ce11db`: Unified Text + Monochrome SVG Icon Presence & Packed-Toolbar Grounding Study
//! (`Real7` + theme-balanced `Toolbar8` + grid-phase-complete `ToolbarPacked8`).
//!
//! Strictly `MiniModel::open_pass0_only`, zero extra weights, zero sampled tokens.
//! Incorporates:
//! - Pisib (`b601f8fb`, `1e3ce5a0`): theme+phrase-balanced `Toolbar8` (every non-shared icon 2x pos
//!   & 2x neg in BOTH Light and Dark), Light+Dark layout grouping in CV, and 4-way miss split on
//!   `ToolbarPacked8` (`WrongAdjBtn`, `WrongFarBtn`, `GapBetween`, `EmptyOutside`).
//! - Sol (`d18c83cf`, `a92cebbc`): +20 px grid-phase twins for `38 px` pitch vs `40 px` stride
//!   (grouped with originals in CV), matched-training-FA joint threshold selection for dual
//!   `Peak_L5 || Peak_L11h01` vs single-channel `Peak_L5` and `Peak_L11h01`, and full held-out
//!   4-way breakdown (`GatedHit`, `GatedWB`, `GatedEmp`, `PosAbst`, `NegFA`).
//! - Exact per-visit (`sL5`, `sL11`, `L17`, `L11_h01`) row-0 (`y = 10.0`) forensic audit on zoomed
//!   Stage-2 crops.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use image::imageops::FilterType;
use image::RgbImage;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPoint, AttentionPointerConfig, FovealCropRect, causal_aligned_pass0_map,
    centroid_3x3_local, compute_foveal_crop, crop_and_zoom_rgb8, map_foveal_point,
    neutral_subtract_map, readout_pass0_visits, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

const SCR_W: usize = 1280;
const SCR_H: usize = 720;

#[derive(Deserialize)]
struct Real7Manifest {
    screens: Vec<Real7Screen>,
}
#[derive(Deserialize)]
struct Real7Screen {
    id: String,
    file: String,
    targets: Vec<Real7Target>,
    absent: Vec<Real7Absent>,
}
#[derive(Deserialize)]
struct Real7Target {
    name: String,
    #[allow(dead_code)]
    cat: String,
    cue: String,
    bbox: [f32; 4],
}
#[derive(Deserialize)]
struct Real7Absent {
    name: String,
    cue: String,
}

#[derive(Deserialize)]
struct V2Manifest {
    toolbar8: Vec<V2Screen>,
    packed8: Vec<V2Screen>,
}
#[derive(Deserialize)]
struct V2Screen {
    name: String,
    dark: bool,
    set_id: String,
    png: String,
    targets: Vec<V2Target>,
    matched_absents: Vec<V2Absent>,
}
#[derive(Deserialize)]
struct V2Target {
    key: String,
    phrase: String,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}
#[derive(Deserialize)]
struct V2Absent {
    key: String,
    phrase: String,
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn aspect_resize_rgb(img: &RgbImage, max_side: u32) -> (RgbImage, usize, usize) {
    let (w, h) = img.dimensions();
    let long = w.max(h);
    if long <= max_side {
        return (img.clone(), w as usize, h as usize);
    }
    let scale = max_side as f64 / long as f64;
    let nw = ((w as f64 * scale).round() as u32).max(1);
    let nh = ((h as f64 * scale).round() as u32).max(1);
    (image::imageops::resize(img, nw, nh, FilterType::CatmullRom), nw as usize, nh as usize)
}

fn run_pass0_visits(
    model: &Arc<MiniModel>,
    feats: &[f32],
    n_tok: usize,
    prompt: &str,
) -> Result<Vec<AttnVisitMass>> {
    let tok = model.content_tokenizer();
    let sys_ids = tok.encode("Thinking effort level: 0", false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let q_ids = tok.encode(prompt, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 12);
    ids.push(Marker::MessageSystem.id());
    ids.push(Marker::ContentText.id());
    ids.extend_from_slice(&sys_ids);
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentImage.id());
    let key_start = ids.len();
    ids.extend(std::iter::repeat_n(img_id, n_tok));
    let key_end = ids.len();
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentText.id());
    let q_start = ids.len();
    ids.extend_from_slice(&q_ids);
    let q_end = ids.len();
    ids.push(Marker::EndMessage.id());
    model.probe_image_attention_pass0(&ids, feats, key_start..key_end, q_start..q_end)
}

struct Projected {
    feats: Vec<f32>,
    grid: (usize, usize),
    w: usize,
    h: usize,
    tile_px: usize,
    neut: Vec<AttnVisitMass>,
}

fn project_with_neutral(
    model: &Arc<MiniModel>,
    rgb: &[u8],
    w: usize,
    h: usize,
    neutral: &str,
) -> Result<Projected> {
    let geom = model.vision_geometry()?;
    let raster = Raster { width: w, height: h, pixels: Pixels::Rgb8(rgb) };
    let toks = preprocess(geom, raster).map_err(|e| anyhow!("{e}"))?;
    let grid = toks.grid;
    let mut projs = model.project_images(std::slice::from_ref(&toks))?;
    let feats = projs.pop().ok_or_else(|| anyhow!("empty proj"))?.values;
    let n_tok = grid.0 * grid.1;
    let neut = run_pass0_visits(model, &feats, n_tok, neutral)?;
    Ok(Projected { feats, grid, w, h, tile_px: geom.tile(), neut })
}

fn find_layer<'a>(visits: &'a [AttnVisitMass], layer: usize) -> Result<&'a AttnVisitMass> {
    visits.iter().find(|v| v.layer == layer).ok_or_else(|| anyhow!("missing layer {layer}"))
}

#[derive(Clone, Copy, Debug)]
struct VisitPeak {
    row: usize,
    col: usize,
    val: f32,
}

fn argmax_rc(map: &[f32], gw: usize) -> VisitPeak {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in map.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    VisitPeak { row: bi / gw, col: bi % gw, val: bv }
}

#[derive(Clone, Copy, Debug)]
struct DualPoint {
    landed: AttentionPoint,
    h01_u: f32,
    h01_v: f32,
    h01_peak: f32,
    // Alternative readout: landed map with row=0 masked to 0 when y0==0 crop (diagnostic)
    norow0_u: f32,
    norow0_v: f32,
    // Alternative readout: (shift(L11) + L17)/2 without L5 (diagnostic)
    l11_17_u: f32,
    l11_17_v: f32,
    // Per-visit argmax diagnostics
    pk_sl5: VisitPeak,
    pk_sl11: VisitPeak,
    pk_l17: VisitPeak,
    pk_h01: VisitPeak,
    pk_p0: VisitPeak,
}

fn dual_readout(proj: &Projected, visits: &[AttnVisitMass]) -> Result<DualPoint> {
    let v5 = find_layer(visits, 5)?;
    let v11 = find_layer(visits, 11)?;
    let v17 = find_layer(visits, 17)?;
    let n5 = find_layer(&proj.neut, 5)?;
    let n11 = find_layer(&proj.neut, 11)?;
    let n17 = find_layer(&proj.neut, 17)?;
    let landed = readout_pass0_visits(
        &v5.mean_head_mass,
        &v11.mean_head_mass,
        &v17.mean_head_mass,
        Some((&n5.mean_head_mass, &n11.mean_head_mass, &n17.mean_head_mass)),
        proj.grid,
        Some((proj.w, proj.h, proj.tile_px)),
        AttentionPointerConfig::ui_default(),
    )?;
    let d5 = neutral_subtract_map(&v5.mean_head_mass, &n5.mean_head_mass)?;
    let d11 = neutral_subtract_map(&v11.mean_head_mass, &n11.mean_head_mass)?;
    let d17 = neutral_subtract_map(&v17.mean_head_mass, &n17.mean_head_mass)?;
    let sl5 = shift_causal_lag_1(&d5);
    let sl11 = shift_causal_lag_1(&d11);
    let p0 = causal_aligned_pass0_map(&d5, &d11, &d17)?;

    let gw = proj.grid.1;
    let mut p0_norow0 = p0.clone();
    for c in 0..gw {
        p0_norow0[c] = 0.0;
    }
    let (norow0_u, norow0_v, _, _) =
        centroid_3x3_local(&p0_norow0, proj.grid, Some((proj.w, proj.h, proj.tile_px)), 0.40)?;

    let l11_17: Vec<f32> = sl11.iter().zip(d17.iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (l11_17_u, l11_17_v, _, _) =
        centroid_3x3_local(&l11_17, proj.grid, Some((proj.w, proj.h, proj.tile_px)), 0.40)?;

    let d11_h01 = neutral_subtract_map(&v11.per_head_mass[1], &n11.per_head_mass[1])?;
    let s11_h01 = shift_causal_lag_1(&d11_h01);
    let (h01_u, h01_v, h01_peak, _) =
        centroid_3x3_local(&s11_h01, proj.grid, Some((proj.w, proj.h, proj.tile_px)), 0.40)?;

    Ok(DualPoint {
        landed,
        h01_u,
        h01_v,
        h01_peak,
        norow0_u,
        norow0_v,
        l11_17_u,
        l11_17_v,
        pk_sl5: argmax_rc(&sl5, gw),
        pk_sl11: argmax_rc(&sl11, gw),
        pk_l17: argmax_rc(&d17, gw),
        pk_h01: argmax_rc(&s11_h01, gw),
        pk_p0: argmax_rc(&p0, gw),
    })
}

fn run_fov2x(
    model: &Arc<MiniModel>,
    orig_rgb: &[u8],
    screen_w: usize,
    screen_h: usize,
    s1_u: f32,
    s1_v: f32,
    neutral: &str,
    prompt: &str,
) -> Result<(FovealCropRect, DualPoint)> {
    let crop = compute_foveal_crop(screen_w, screen_h, s1_u, s1_v, 640, 360)?;
    let out_w = crop.width * 2;
    let out_h = crop.height * 2;
    let zoomed = crop_and_zoom_rgb8(orig_rgb, screen_w, screen_h, crop, out_w, out_h)?;
    let proj = project_with_neutral(model, &zoomed, out_w, out_h, neutral)?;
    let visits = run_pass0_visits(model, &proj.feats, proj.grid.0 * proj.grid.1, prompt)?;
    let mut dp = dual_readout(&proj, &visits)?;
    let (lu, lv) = map_foveal_point(crop, screen_w, screen_h, dp.landed.u, dp.landed.v)?;
    dp.landed.u = lu;
    dp.landed.v = lv;
    let (hu, hv) = map_foveal_point(crop, screen_w, screen_h, dp.h01_u, dp.h01_v)?;
    dp.h01_u = hu;
    dp.h01_v = hv;
    let (nu, nv) = map_foveal_point(crop, screen_w, screen_h, dp.norow0_u, dp.norow0_v)?;
    dp.norow0_u = nu;
    dp.norow0_v = nv;
    let (mu, mv) = map_foveal_point(crop, screen_w, screen_h, dp.l11_17_u, dp.l11_17_v)?;
    dp.l11_17_u = mu;
    dp.l11_17_v = mv;
    Ok((crop, dp))
}

fn inside_bbox(px: f32, py: f32, b: [f32; 4]) -> bool {
    px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]
}

fn ctr_dist(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let cx = 0.5 * (b[0] + b[2]);
    let cy = 0.5 * (b[1] + b[3]);
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CropCov {
    Full,
    Partial,
    Excl,
}

fn crop_cov(crop: FovealCropRect, b: [f32; 4]) -> CropCov {
    let cx0 = crop.x0 as f32;
    let cy0 = crop.y0 as f32;
    let cx1 = (crop.x0 + crop.width) as f32;
    let cy1 = (crop.y0 + crop.height) as f32;
    if b[0] >= cx0 && b[2] <= cx1 && b[1] >= cy0 && b[3] <= cy1 {
        CropCov::Full
    } else if b[2] <= cx0 || b[0] >= cx1 || b[3] <= cy0 || b[1] >= cy1 {
        CropCov::Excl
    } else {
        CropCov::Partial
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MissKind {
    Hit,
    WrongAdjBtn,
    WrongFarBtn,
    GapBetween,
    EmptyOutside,
}

fn classify_toolbar_pt(
    px: f32,
    py: f32,
    target_slot: usize,
    all_btns: &[[f32; 4]],
) -> MissKind {
    if inside_bbox(px, py, all_btns[target_slot]) {
        return MissKind::Hit;
    }
    for (s, &b) in all_btns.iter().enumerate() {
        if s != target_slot && inside_bbox(px, py, b) {
            return if s.abs_diff(target_slot) == 1 {
                MissKind::WrongAdjBtn
            } else {
                MissKind::WrongFarBtn
            };
        }
    }
    let xmin = all_btns.iter().map(|b| b[0]).fold(f32::INFINITY, f32::min);
    let xmax = all_btns.iter().map(|b| b[2]).fold(f32::NEG_INFINITY, f32::max);
    let ymin = all_btns.iter().map(|b| b[1]).fold(f32::INFINITY, f32::min);
    let ymax = all_btns.iter().map(|b| b[3]).fold(f32::NEG_INFINITY, f32::max);
    if px >= xmin && px <= xmax && py >= ymin && py <= ymax {
        MissKind::GapBetween
    } else {
        MissKind::EmptyOutside
    }
}

fn median(mut xs: Vec<f32>) -> f32 {
    if xs.is_empty() { return 0.0; }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() { return 0.5; }
    let mut w = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { w += 1.0; } else if p == n { w += 0.5; }
        }
    }
    (w / (pos.len() as f64 * neg.len() as f64)) as f32
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Family {
    Real7,
    Toolbar8,
    Packed8,
}

#[derive(Clone)]
struct PosRec {
    family: Family,
    fold_id: usize, // 0..6 Real7, 6..8 Toolbar8 (SetA, SetB), 8..10 Packed8 (SetA, SetB)
    #[allow(dead_code)]
    screen: String,
    #[allow(dead_code)]
    key: String,
    is_matched_phrase: bool,
    l5: f32,
    h01: f32,
    // Outcomes under each localization arm
    out_s1_l: MissKind,
    out_s1_h: MissKind,
    out_f2_l: MissKind,
    out_f2_l_norow0: MissKind,
    out_f2_l_1117: MissKind,
    out_f2_h_both: MissKind,
    out_f2_ls1_h01s2: MissKind,
    out_f2_h01s1_ls2: MissKind,
    ctr_s1_l: f32,
    ctr_s1_h: f32,
    ctr_f2_l: f32,
    ctr_f2_l_norow0: f32,
    ctr_f2_h_both: f32,
    cov_f2_l: CropCov,
    cov_f2_h: CropCov,
}

#[derive(Clone)]
struct NegRec {
    family: Family,
    fold_id: usize,
    l5: f32,
    h01: f32,
}

fn summarize_loc(label: &str, recs: &[PosRec], get_out: fn(&PosRec) -> MissKind, get_ctr: fn(&PosRec) -> f32, base_out: Option<fn(&PosRec) -> MissKind>, get_cov: Option<fn(&PosRec) -> CropCov>) {
    let n = recs.len();
    let hit = recs.iter().filter(|r| get_out(r) == MissKind::Hit).count();
    let adj = recs.iter().filter(|r| get_out(r) == MissKind::WrongAdjBtn).count();
    let far = recs.iter().filter(|r| get_out(r) == MissKind::WrongFarBtn).count();
    let gap = recs.iter().filter(|r| get_out(r) == MissKind::GapBetween).count();
    let out = recs.iter().filter(|r| get_out(r) == MissKind::EmptyOutside).count();
    let med = median(recs.iter().map(get_ctr).collect());
    let mut extra = String::new();
    if let (Some(bo), Some(gc)) = (base_out, get_cov) {
        let f = recs.iter().filter(|r| gc(r) == CropCov::Full).count();
        let p = recs.iter().filter(|r| gc(r) == CropCov::Partial).count();
        let e = recs.iter().filter(|r| gc(r) == CropCov::Excl).count();
        let k = recs.iter().filter(|r| bo(r) == MissKind::Hit && get_out(r) == MissKind::Hit).count();
        let l = recs.iter().filter(|r| bo(r) == MissKind::Hit && get_out(r) != MissKind::Hit).count();
        let re = recs.iter().filter(|r| bo(r) != MissKind::Hit && get_out(r) == MissKind::Hit).count();
        let m = recs.iter().filter(|r| bo(r) != MissKind::Hit && get_out(r) != MissKind::Hit).count();
        extra = format!(" | Crop(F/P/E)={f}/{p}/{e} Trans(K/L/R/M)={k}/{l}/{re}/{m}");
    }
    println!(
        "  {:<22} Hit={:2}/{:2} ({:5.1}%) WAdj={:2} WFar={:2} Gap={:2} Out={:2} Med={:5.1}px{}",
        label,
        hit,
        n,
        100.0 * hit as f32 / n as f32,
        adj,
        far,
        gap,
        out,
        med,
        extra
    );
}

// Fit single-channel threshold on training folds: smallest threshold with train_neg_fa <= max_fa
fn fit_single_thr(train_pos: &[f32], train_neg: &[f32], max_fa: usize) -> f32 {
    let mut cands: Vec<f32> = train_neg.iter().chain(train_pos.iter()).copied().collect();
    cands.push(0.0);
    cands.sort_by(|a, b| a.total_cmp(b));
    let mut best_t = f32::INFINITY;
    let mut best_hits = 0usize;
    let mut best_fa = usize::MAX;
    for &c in &cands {
        let t = c + 1e-6;
        let fa = train_neg.iter().filter(|&&x| x >= t).count();
        if fa <= max_fa {
            let hits = train_pos.iter().filter(|&&x| x >= t).count();
            if hits > best_hits || (hits == best_hits && fa < best_fa) {
                best_hits = hits;
                best_fa = fa;
                best_t = t;
            }
        }
    }
    best_t
}

// Fit joint dual threshold `(t_l5, t_h01)` on training folds maximizing training GatedHit subject to train_neg_fa <= max_fa
fn fit_dual_thr(train_pos: &[&PosRec], train_neg: &[&NegRec], max_fa: usize, get_out: fn(&PosRec) -> MissKind) -> (f32, f32) {
    let mut l5_cands: Vec<f32> = train_neg.iter().map(|r| r.l5).chain(train_pos.iter().map(|r| r.l5)).collect();
    let mut h01_cands: Vec<f32> = train_neg.iter().map(|r| r.h01).chain(train_pos.iter().map(|r| r.h01)).collect();
    l5_cands.push(1.0);
    h01_cands.push(1.0);
    l5_cands.sort_by(|a, b| a.total_cmp(b));
    l5_cands.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
    h01_cands.sort_by(|a, b| a.total_cmp(b));
    h01_cands.dedup_by(|a, b| (*a - *b).abs() < 1e-4);

    let mut best = (1.0f32, 1.0f32);
    let mut best_ghit = 0usize;
    let mut best_fa = usize::MAX;
    for &c5 in &l5_cands {
        let t5 = c5 + 1e-6;
        for &ch in &h01_cands {
            let th = ch + 1e-6;
            let fa = train_neg.iter().filter(|r| r.l5 >= t5 || r.h01 >= th).count();
            if fa <= max_fa {
                let ghit = train_pos
                    .iter()
                    .filter(|r| get_out(r) == MissKind::Hit && (r.l5 >= t5 || r.h01 >= th))
                    .count();
                if ghit > best_ghit || (ghit == best_ghit && fa < best_fa) {
                    best_ghit = ghit;
                    best_fa = fa;
                    best = (t5, th);
                }
            }
        }
    }
    best
}

fn eval_cv_suite(
    title: &str,
    pos: &[PosRec],
    neg: &[NegRec],
    fa_frac: f32,
    get_out: fn(&PosRec) -> MissKind,
) {
    println!("\n--- {title} (Matched Train FA Budget <= {:.0}%) ---", fa_frac * 100.0);
    // 10 grouped folds: 0..6 Real7, 6..8 Toolbar8, 8..10 Packed8
    #[derive(Default, Clone, Copy)]
    struct Tallies {
        n_pos: usize,
        g_hit: usize,
        g_wb: usize,
        g_emp: usize,
        p_abst: usize,
        n_neg: usize,
        neg_fa: usize,
    }
    impl Tallies {
        fn add_pos(&mut self, accepted: bool, out: MissKind) {
            self.n_pos += 1;
            if !accepted {
                self.p_abst += 1;
            } else {
                match out {
                    MissKind::Hit => self.g_hit += 1,
                    MissKind::WrongAdjBtn | MissKind::WrongFarBtn => self.g_wb += 1,
                    MissKind::GapBetween | MissKind::EmptyOutside => self.g_emp += 1,
                }
            }
        }
        fn add_neg(&mut self, accepted: bool) {
            self.n_neg += 1;
            if accepted {
                self.neg_fa += 1;
            }
        }
    }

    let mut l5_fam = [Tallies::default(); 3];
    let mut h01_fam = [Tallies::default(); 3];
    let mut dual_fam = [Tallies::default(); 3];
    let mut l5_thrs = Vec::new();
    let mut h01_thrs = Vec::new();
    let mut dual_thrs = Vec::new();

    for fold in 0..10 {
        let tr_p: Vec<&PosRec> = pos.iter().filter(|r| r.fold_id != fold).collect();
        let tr_n: Vec<&NegRec> = neg.iter().filter(|r| r.fold_id != fold).collect();
        let te_p: Vec<&PosRec> = pos.iter().filter(|r| r.fold_id == fold).collect();
        let te_n: Vec<&NegRec> = neg.iter().filter(|r| r.fold_id == fold).collect();
        let max_fa = ((tr_n.len() as f32 * fa_frac).floor() as usize).max(0);

        let tr_p_l5: Vec<f32> = tr_p.iter().map(|r| r.l5).collect();
        let tr_n_l5: Vec<f32> = tr_n.iter().map(|r| r.l5).collect();
        let t_l5 = fit_single_thr(&tr_p_l5, &tr_n_l5, max_fa);

        let tr_p_h: Vec<f32> = tr_p.iter().map(|r| r.h01).collect();
        let tr_n_h: Vec<f32> = tr_n.iter().map(|r| r.h01).collect();
        let t_h = fit_single_thr(&tr_p_h, &tr_n_h, max_fa);

        let (dt5, dth) = fit_dual_thr(&tr_p, &tr_n, max_fa, get_out);
        l5_thrs.push(t_l5);
        h01_thrs.push(t_h);
        dual_thrs.push((dt5, dth));

        for r in &te_p {
            let fi = match r.family { Family::Real7 => 0, Family::Toolbar8 => 1, Family::Packed8 => 2 };
            let out = get_out(r);
            l5_fam[fi].add_pos(r.l5 >= t_l5, out);
            h01_fam[fi].add_pos(r.h01 >= t_h, out);
            dual_fam[fi].add_pos(r.l5 >= dt5 || r.h01 >= dth, out);
        }
        for r in &te_n {
            let fi = match r.family { Family::Real7 => 0, Family::Toolbar8 => 1, Family::Packed8 => 2 };
            l5_fam[fi].add_neg(r.l5 >= t_l5);
            h01_fam[fi].add_neg(r.h01 >= t_h);
            dual_fam[fi].add_neg(r.l5 >= dt5 || r.h01 >= dth);
        }
    }

    let print_arm = |name: &str, fam: &[Tallies; 3], thr_desc: String| {
        let mut tot = Tallies::default();
        for f in fam {
            tot.n_pos += f.n_pos; tot.g_hit += f.g_hit; tot.g_wb += f.g_wb; tot.g_emp += f.g_emp;
            tot.p_abst += f.p_abst; tot.n_neg += f.n_neg; tot.neg_fa += f.neg_fa;
        }
        println!("  {:<18} ({thr_desc})", name);
        for (lbl, t) in [("Real7", &fam[0]), ("Toolbar8", &fam[1]), ("Packed8", &fam[2]), ("POOLED", &tot)] {
            println!(
                "    {:<9}: GHit={:3}/{:3} ({:5.1}%) GWB={:2} GEmp={:2} PosAbst={:3} | NegFA={:2}/{:2} ({:4.1}%) NegAbst={:2}/{:2}",
                lbl,
                t.g_hit,
                t.n_pos,
                100.0 * t.g_hit as f32 / t.n_pos as f32,
                t.g_wb,
                t.g_emp,
                t.p_abst,
                t.neg_fa,
                t.n_neg,
                100.0 * t.neg_fa as f32 / t.n_neg as f32,
                t.n_neg - t.neg_fa,
                t.n_neg
            );
        }
    };
    let med_dt5 = median(dual_thrs.iter().map(|x| x.0).collect());
    let med_dth = median(dual_thrs.iter().map(|x| x.1).collect());
    print_arm("Peak_L5_only", &l5_fam, format!("med thr={:.4}", median(l5_thrs)));
    print_arm("Peak_L11h01_only", &h01_fam, format!("med thr={:.4}", median(h01_thrs)));
    print_arm("Dual_L5_OR_h01", &dual_fam, format!("med thr=({med_dt5:.4}, {med_dth:.4})"));
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(
        arg(&args, "--pile")
            .or_else(|| std::env::var("MARY_PILE").ok())
            .ok_or_else(|| anyhow!("pass --pile <path> or MARY_PILE"))?,
    );
    let real7_path = PathBuf::from(
        arg(&args, "--real7-manifest")
            .or_else(|| std::env::var("REAL7_MANIFEST").ok())
            .ok_or_else(|| anyhow!("pass --real7-manifest <path>"))?,
    );
    let v2_path = PathBuf::from(
        arg(&args, "--v2-manifest")
            .or_else(|| std::env::var("V2_MANIFEST").ok())
            .ok_or_else(|| anyhow!("pass --v2-manifest <path>"))?,
    );
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let mut all_pos: Vec<PosRec> = Vec::new();
    let mut all_neg: Vec<NegRec> = Vec::new();

    // -----------------------------------------------------------------------
    // 1. REAL7 (7 screens, 75 pos + 28 abs; 6 folds holding GORBIE 01+02 together)
    // -----------------------------------------------------------------------
    let t_r7 = Instant::now();
    let real7: Real7Manifest = serde_json::from_str(&std::fs::read_to_string(&real7_path)?)?;
    let r7_dir = real7_path.parent().unwrap().to_path_buf();
    for (si, scr) in real7.screens.iter().enumerate() {
        let fold_id = if si <= 1 { 0 } else { si - 1 }; // 0..6
        let orig = image::open(r7_dir.join(&scr.file))?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (img1280, rw, rh) = aspect_resize_rgb(&orig, 1280);
        let raw = img1280.as_raw();
        let proj = project_with_neutral(&model, raw, rw, rh, neutral)?;
        let n_tok = proj.grid.0 * proj.grid.1;

        for tgt in &scr.targets {
            let prompt = format!("Locate {} on this screen.", tgt.cue);
            let v1 = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
            let s1 = dual_readout(&proj, &v1)?;
            let (c2l, f2l) = run_fov2x(&model, raw, rw, rh, s1.landed.u, s1.landed.v, neutral, &prompt)?;
            let (c2h, f2h) = run_fov2x(&model, raw, rw, rh, s1.h01_u, s1.h01_v, neutral, &prompt)?;

            let cls = |u: f32, v: f32| {
                let px = u * ow as f32;
                let py = v * oh as f32;
                if inside_bbox(px, py, tgt.bbox) { MissKind::Hit } else { MissKind::EmptyOutside }
            };
            let dst = |u: f32, v: f32| ctr_dist(u * ow as f32, v * oh as f32, tgt.bbox);
            let scale_b = [
                tgt.bbox[0] * rw as f32 / ow as f32,
                tgt.bbox[1] * rh as f32 / oh as f32,
                tgt.bbox[2] * rw as f32 / ow as f32,
                tgt.bbox[3] * rh as f32 / oh as f32,
            ];
            let norow0_pt = if c2l.y0 == 0 { (f2l.norow0_u, f2l.norow0_v) } else { (f2l.landed.u, f2l.landed.v) };
            all_pos.push(PosRec {
                family: Family::Real7,
                fold_id,
                screen: scr.id.clone(),
                key: tgt.name.clone(),
                is_matched_phrase: false,
                l5: s1.landed.peak_l5_mass,
                h01: s1.h01_peak,
                out_s1_l: cls(s1.landed.u, s1.landed.v),
                out_s1_h: cls(s1.h01_u, s1.h01_v),
                out_f2_l: cls(f2l.landed.u, f2l.landed.v),
                out_f2_l_norow0: cls(norow0_pt.0, norow0_pt.1),
                out_f2_l_1117: cls(f2l.l11_17_u, f2l.l11_17_v),
                out_f2_h_both: cls(f2h.h01_u, f2h.h01_v),
                out_f2_ls1_h01s2: cls(f2l.h01_u, f2l.h01_v),
                out_f2_h01s1_ls2: cls(f2h.landed.u, f2h.landed.v),
                ctr_s1_l: dst(s1.landed.u, s1.landed.v),
                ctr_s1_h: dst(s1.h01_u, s1.h01_v),
                ctr_f2_l: dst(f2l.landed.u, f2l.landed.v),
                ctr_f2_l_norow0: dst(norow0_pt.0, norow0_pt.1),
                ctr_f2_h_both: dst(f2h.h01_u, f2h.h01_v),
                cov_f2_l: crop_cov(c2l, scale_b),
                cov_f2_h: crop_cov(c2h, scale_b),
            });
        }
        for ab in &scr.absent {
            let prompt = format!("Locate {} on this screen.", ab.cue);
            let v1 = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
            let s1 = dual_readout(&proj, &v1)?;
            all_neg.push(NegRec {
                family: Family::Real7,
                fold_id,
                l5: s1.landed.peak_l5_mass,
                h01: s1.h01_peak,
            });
        }
    }
    println!("Real7 done ({:.1}s)", t_r7.elapsed().as_secs_f64());

    // -----------------------------------------------------------------------
    // 2. TOOLBAR8 (8 theme+phrase-balanced screens) & TOOLBAR_PACKED8 (8 packed +20px-shifted screens)
    // -----------------------------------------------------------------------
    let v2: V2Manifest = serde_json::from_str(&std::fs::read_to_string(&v2_path)?)?;
    let mut row0_diags: Vec<String> = Vec::new();
    let matched_keys = ["home", "star", "pencil", "download", "plus", "refresh", "heart", "paperclip"];

    let mut run_v2_suite = |fam: Family, base_fold: usize, screens: &[V2Screen]| -> Result<()> {
        let ts = Instant::now();
        for scr in screens {
            let fold_id = base_fold + if scr.set_id == "A" { 0 } else { 1 };
            let img = image::open(&scr.png)?.to_rgb8();
            let raw = img.as_raw();
            let proj = project_with_neutral(&model, raw, SCR_W, SCR_H, neutral)?;
            let n_tok = proj.grid.0 * proj.grid.1;
            let all_btns: Vec<[f32; 4]> = scr
                .targets
                .iter()
                .map(|t| [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32])
                .collect();

            for (slot, tgt) in scr.targets.iter().enumerate() {
                let bbox = all_btns[slot];
                let prompt = format!("Locate the {} on this screen.", tgt.phrase);
                let v1 = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
                let s1 = dual_readout(&proj, &v1)?;
                let (c2l, f2l) = run_fov2x(&model, raw, SCR_W, SCR_H, s1.landed.u, s1.landed.v, neutral, &prompt)?;
                let (c2h, f2h) = run_fov2x(&model, raw, SCR_W, SCR_H, s1.h01_u, s1.h01_v, neutral, &prompt)?;

                let f2l_py = f2l.landed.v * SCR_H as f32;
                if f2l_py <= 22.0 && c2l.y0 == 0 {
                    row0_diags.push(format!(
                        "  ROW0_SINK {:?} {:<24} s{} {:<10} | F2L=({:6.1},{:4.1}) | sL5=(r{:2},c{:2},{:.4}) sL11=(r{:2},c{:2},{:.4}) L17=(r{:2},c{:2},{:.4}) h01=(r{:2},c{:2},{:.4}) P0=(r{:2},c{:2},{:.4}) | noRow0=({:6.1},{:4.1}) {:?} | L11+17=({:6.1},{:4.1}) {:?}",
                        fam,
                        scr.name,
                        slot,
                        tgt.key,
                        f2l.landed.u * SCR_W as f32,
                        f2l_py,
                        f2l.pk_sl5.row, f2l.pk_sl5.col, f2l.pk_sl5.val,
                        f2l.pk_sl11.row, f2l.pk_sl11.col, f2l.pk_sl11.val,
                        f2l.pk_l17.row, f2l.pk_l17.col, f2l.pk_l17.val,
                        f2l.pk_h01.row, f2l.pk_h01.col, f2l.pk_h01.val,
                        f2l.pk_p0.row, f2l.pk_p0.col, f2l.pk_p0.val,
                        f2l.norow0_u * SCR_W as f32, f2l.norow0_v * SCR_H as f32,
                        classify_toolbar_pt(f2l.norow0_u * SCR_W as f32, f2l.norow0_v * SCR_H as f32, slot, &all_btns),
                        f2l.l11_17_u * SCR_W as f32, f2l.l11_17_v * SCR_H as f32,
                        classify_toolbar_pt(f2l.l11_17_u * SCR_W as f32, f2l.l11_17_v * SCR_H as f32, slot, &all_btns),
                    ));
                }

                let cls = |u: f32, v: f32| classify_toolbar_pt(u * SCR_W as f32, v * SCR_H as f32, slot, &all_btns);
                let dst = |u: f32, v: f32| ctr_dist(u * SCR_W as f32, v * SCR_H as f32, bbox);
                let norow0_pt = if c2l.y0 == 0 { (f2l.norow0_u, f2l.norow0_v) } else { (f2l.landed.u, f2l.landed.v) };

                all_pos.push(PosRec {
                    family: fam,
                    fold_id,
                    screen: scr.name.clone(),
                    key: tgt.key.clone(),
                    is_matched_phrase: matched_keys.contains(&tgt.key.as_str()),
                    l5: s1.landed.peak_l5_mass,
                    h01: s1.h01_peak,
                    out_s1_l: cls(s1.landed.u, s1.landed.v),
                    out_s1_h: cls(s1.h01_u, s1.h01_v),
                    out_f2_l: cls(f2l.landed.u, f2l.landed.v),
                    out_f2_l_norow0: cls(norow0_pt.0, norow0_pt.1),
                    out_f2_l_1117: cls(f2l.l11_17_u, f2l.l11_17_v),
                    out_f2_h_both: cls(f2h.h01_u, f2h.h01_v),
                    out_f2_ls1_h01s2: cls(f2l.h01_u, f2l.h01_v),
                    out_f2_h01s1_ls2: cls(f2h.landed.u, f2h.landed.v),
                    ctr_s1_l: dst(s1.landed.u, s1.landed.v),
                    ctr_s1_h: dst(s1.h01_u, s1.h01_v),
                    ctr_f2_l: dst(f2l.landed.u, f2l.landed.v),
                    ctr_f2_l_norow0: dst(norow0_pt.0, norow0_pt.1),
                    ctr_f2_h_both: dst(f2h.h01_u, f2h.h01_v),
                    cov_f2_l: crop_cov(c2l, bbox),
                    cov_f2_h: crop_cov(c2h, bbox),
                });
            }

            for ab in &scr.matched_absents {
                let prompt = format!("Locate the {} on this screen.", ab.phrase);
                let v1 = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
                let s1 = dual_readout(&proj, &v1)?;
                all_neg.push(NegRec {
                    family: fam,
                    fold_id,
                    l5: s1.landed.peak_l5_mass,
                    h01: s1.h01_peak,
                });
            }
        }
        println!("{fam:?} done ({:.1}s)", ts.elapsed().as_secs_f64());
        Ok(())
    };

    run_v2_suite(Family::Toolbar8, 6, &v2.toolbar8)?;
    run_v2_suite(Family::Packed8, 8, &v2.packed8)?;

    // -----------------------------------------------------------------------
    // 3. LOCALIZATION TABLES BY FAMILY
    // -----------------------------------------------------------------------
    for (title, fam) in [
        ("PART A: REAL7 (7 unmodified GORBIE/Erlkonig/Firefox screens, 75 pos + 28 abs)", Family::Real7),
        ("PART B: TOOLBAR8 (Theme+Phrase-Balanced 44x44 SVG, 64 pos + 32 matched neg)", Family::Toolbar8),
        ("PART C: TOOLBAR_PACKED8 (28x28 @ 38px pitch + 20px shift twins, 64 pos + 32 matched neg)", Family::Packed8),
    ] {
        println!("\n============================================================================================");
        println!("{title}");
        println!("============================================================================================");
        let f_pos: Vec<PosRec> = all_pos.iter().filter(|r| r.family == fam).cloned().collect();
        let f_neg: Vec<NegRec> = all_neg.iter().filter(|r| r.family == fam).cloned().collect();
        summarize_loc("S1_Landed_1280", &f_pos, |r| r.out_s1_l, |r| r.ctr_s1_l, None, None);
        summarize_loc("S1_L11h01_1280", &f_pos, |r| r.out_s1_h, |r| r.ctr_s1_h, None, None);
        summarize_loc("Fov2x_Landed", &f_pos, |r| r.out_f2_l, |r| r.ctr_f2_l, Some(|r| r.out_s1_l), Some(|r| r.cov_f2_l));
        summarize_loc("Fov2x_Land_noRow0", &f_pos, |r| r.out_f2_l_norow0, |r| r.ctr_f2_l_norow0, Some(|r| r.out_s1_l), Some(|r| r.cov_f2_l));
        summarize_loc("Fov2x_Land_L11+17", &f_pos, |r| r.out_f2_l_1117, |r| r.ctr_f2_l, Some(|r| r.out_s1_l), Some(|r| r.cov_f2_l));
        summarize_loc("Fov2x_LandS1_h01S2", &f_pos, |r| r.out_f2_ls1_h01s2, |r| r.ctr_f2_h_both, Some(|r| r.out_s1_l), Some(|r| r.cov_f2_l));
        summarize_loc("Fov2x_h01S1_LandS2", &f_pos, |r| r.out_f2_h01s1_ls2, |r| r.ctr_f2_l, Some(|r| r.out_s1_h), Some(|r| r.cov_f2_h));
        summarize_loc("Fov2x_h01_Both", &f_pos, |r| r.out_f2_h_both, |r| r.ctr_f2_h_both, Some(|r| r.out_s1_h), Some(|r| r.cov_f2_h));

        let pos_l5: Vec<f32> = f_pos.iter().map(|r| r.l5).collect();
        let pos_h: Vec<f32> = f_pos.iter().map(|r| r.h01).collect();
        let neg_l5: Vec<f32> = f_neg.iter().map(|r| r.l5).collect();
        let neg_h: Vec<f32> = f_neg.iter().map(|r| r.h01).collect();
        println!(
            "  AUROC (all pos vs neg): Peak_L5={:.4}, Peak_L11h01={:.4}",
            auroc(&pos_l5, &neg_l5),
            auroc(&pos_h, &neg_h)
        );
        if fam != Family::Real7 {
            let m_l5: Vec<f32> = f_pos.iter().filter(|r| r.is_matched_phrase).map(|r| r.l5).collect();
            let m_h: Vec<f32> = f_pos.iter().filter(|r| r.is_matched_phrase).map(|r| r.h01).collect();
            println!(
                "  AUROC (strict theme+phrase-balanced 32 pos vs 32 neg): Peak_L5={:.4}, Peak_L11h01={:.4}",
                auroc(&m_l5, &neg_l5),
                auroc(&m_h, &neg_h)
            );
        }
    }

    // -----------------------------------------------------------------------
    // 4. ROW=0 TOP-EDGE SINK FORENSIC DIAGNOSTICS
    // -----------------------------------------------------------------------
    println!("\n============================================================================================");
    println!("PART D: STAGE-2 ROW=0 (y<=22px, y0==0 crop) SINK FORENSICS ({} events)", row0_diags.len());
    println!("============================================================================================");
    for line in &row0_diags {
        println!("{line}");
    }

    // -----------------------------------------------------------------------
    // 5. UNIFIED 10-FOLD GROUPED OUT-OF-SAMPLE CV PRESENCE GATE (Sol a92cebbc)
    // -----------------------------------------------------------------------
    println!("\n============================================================================================");
    println!("PART E: UNIFIED 10-FOLD GROUPED OUT-OF-SAMPLE CV PRESENCE GATE (203 pos + 92 neg)");
    println!("  Folds: Real7 (6 screen-family folds, GORBIE L+D grouped) + Toolbar8 (SetA, SetB) + Packed8 (SetA, SetB)");
    println!("============================================================================================");
    eval_cv_suite("With Fov2x_Landed coords", &all_pos, &all_neg, 0.05, |r| r.out_f2_l);
    eval_cv_suite("With Fov2x_Landed coords", &all_pos, &all_neg, 0.10, |r| r.out_f2_l);
    eval_cv_suite("With Fov2x_h01_Both coords", &all_pos, &all_neg, 0.05, |r| r.out_f2_h_both);
    eval_cv_suite("With Fov2x_h01_Both coords", &all_pos, &all_neg, 0.10, |r| r.out_f2_h_both);
    eval_cv_suite("With Fov2x_Land_noRow0 coords", &all_pos, &all_neg, 0.05, |r| r.out_f2_l_norow0);
    eval_cv_suite("With S1_L11h01_1280 coords", &all_pos, &all_neg, 0.05, |r| r.out_s1_h);

    println!("\nUI_UNIFIED_PRESENCE_EVAL_OK");
    Ok(())
}
