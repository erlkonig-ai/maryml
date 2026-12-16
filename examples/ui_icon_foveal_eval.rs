//! Goal `63ce11db`: Unlabeled Monochrome Icon & Real SVG Toolbar Grounding (`IconOnly` + `Toolbar4`)
//! under Landed Frozen Pass-0 (`attention_pointer.rs` `9a578fd1`), `Fov2x` (`20 px` stride),
//! `Fov3x` (`13.3 px` stride), and Super-Head `L11_h01` (`dffc80d7`), zero extra weights,
//! strictly zero sampled tokens (`MiniModel::open_pass0_only`).
//!
//! Incorporates pre-run experimental controls from:
//! - Astra (`91475c2b`): 16 cross-theme matched-phrase absent negatives on `Toolbar4`
//!   (`home/star/pencil/download` on dark pair; `plus/refresh/heart/paperclip` on light pair,
//!   exact positive phrases, each phrase present twice and absent twice across themes) kept
//!   separate from the 16 never-present negatives (`scissors/calendar/printer/lock`).
//! - Sol (`be72bd3d`): swap-pair count (`Swap2W`), 4/4 cross-theme icons (`search/bell/settings/trash`),
//!   two-stage crop decomposition (`CropFull`, `CropPartial`, `CropExcl`, `Lost`, `Rescued`),
//!   and uniform prechosen `stage1_min_l5 = 0.0065` abstention reporting independent of raw hits.
//! - Pisib (`f79b44fe`): miss split (`WrongBtn` vs `EmptySpace`) and swapped-pair error tracking
//!   (`SameWrongGlyph` vs `SameSlot` vs `DiffGlyphAndSlot` vs `EmptySpace`), plus full coordinate rows.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use image::imageops::FilterType;
use image::RgbImage;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPoint, AttentionPointerConfig, FovealCropRect, centroid_3x3_local,
    compute_foveal_crop, crop_and_zoom_rgb8, map_foveal_point, neutral_subtract_map,
    readout_pass0_visits, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

const SCR_W: usize = 1280;
const SCR_H: usize = 720;
const PRECHOSEN_L5_MIN: f32 = 0.0065; // Calibrated on Real7 (`da033ee1`), applied target-blind.

#[derive(Deserialize, Clone)]
struct TbScreen {
    name: String,
    dark: bool,
    png: String,
    targets: Vec<TbTarget>,
    absents: Vec<TbAbsent>,
}
#[derive(Deserialize, Clone)]
struct TbTarget {
    key: String,
    phrase: String,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}
#[derive(Deserialize, Clone)]
struct TbAbsent {
    key: String,
    phrase: String,
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

// ---------------------------------------------------------------------------
// Exact `IconOnly` scene generator from `ui_pass0_head_dissection.rs` (`81b38522`)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}
impl Rect {
    fn center(self) -> (f32, f32) {
        (self.x as f32 + self.w as f32 * 0.5, self.y as f32 + self.h as f32 * 0.5)
    }
    fn bbox(self) -> [f32; 4] {
        [self.x as f32, self.y as f32, (self.x + self.w) as f32, (self.y + self.h) as f32]
    }
}
fn fill_rect(rgb: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, col: [u8; 3]) {
    for y in y0..(y0 + h).min(SCR_H) {
        for x in x0..(x0 + w).min(SCR_W) {
            let i = (y * SCR_W + x) * 3;
            rgb[i..i + 3].copy_from_slice(&col);
        }
    }
}
fn stroke_rect(rgb: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, thick: usize, col: [u8; 3]) {
    fill_rect(rgb, x0, y0, w, thick, col);
    fill_rect(rgb, x0, (y0 + h).saturating_sub(thick), w, thick, col);
    fill_rect(rgb, x0, y0, thick, h, col);
    fill_rect(rgb, (x0 + w).saturating_sub(thick), y0, thick, h, col);
}

#[derive(Clone, Copy)]
enum IconKind {
    Search,
    Gear,
    Bell,
    Envelope,
    Trash,
    Plus,
    Home,
    Star,
}

fn draw_icon(rgb: &mut [u8], r: Rect, kind: IconKind, col: [u8; 3]) {
    let (cx, cy) = r.center();
    let rad = (r.w.min(r.h) as f32) * 0.36;
    for y in r.y..(r.y + r.h).min(SCR_H) {
        for x in r.x..(r.x + r.w).min(SCR_W) {
            let dx = (x as f32 - cx) / rad;
            let dy = (y as f32 - cy) / rad;
            let on = match kind {
                IconKind::Search => {
                    let lc = ((dx + 0.25).powi(2) + (dy + 0.25).powi(2)).sqrt();
                    (0.48..=0.72).contains(&lc)
                        || (dx >= 0.18
                            && dy >= 0.18
                            && (dx - dy).abs() <= 0.16
                            && dx <= 0.98
                            && dy <= 0.98)
                }
                IconKind::Gear => {
                    let dist = (dx * dx + dy * dy).sqrt();
                    let tooth = 0.78 + 0.22 * (8.0 * dy.atan2(dx)).cos();
                    dist <= tooth && dist >= 0.34
                }
                IconKind::Bell => {
                    let dome = dy >= -0.85
                        && dy <= 0.45
                        && dx.abs() <= 0.55 + 0.30 * ((dy + 0.85) / 1.30).powi(2);
                    let rim = dy >= 0.40 && dy <= 0.58 && dx.abs() <= 0.92;
                    let clapper = (dx * dx + (dy - 0.75).powi(2)).sqrt() <= 0.20;
                    dome || rim || clapper
                }
                IconKind::Envelope => {
                    let b = dx.abs() <= 0.92 && dy.abs() <= 0.65;
                    (b && (dx.abs() >= 0.76 || dy.abs() >= 0.50))
                        || (b && dy <= 0.10 && (dy - (dx.abs() * 0.68 - 0.55)).abs() <= 0.12)
                }
                IconKind::Trash => {
                    let lid = dy >= -0.85 && dy <= -0.68 && dx.abs() <= 0.85;
                    let handle = dy >= -1.00 && dy <= -0.85 && dx.abs() <= 0.32;
                    let body = dy >= -0.60 && dy <= 0.88 && dx.abs() <= 0.68;
                    lid || handle
                        || (body
                            && (dx.abs() >= 0.52
                                || dy >= 0.72
                                || dx.abs() <= 0.08
                                || (dx.abs() - 0.30).abs() <= 0.07))
                }
                IconKind::Plus => {
                    (dx.abs() <= 0.18 && dy.abs() <= 0.85)
                        || (dy.abs() <= 0.18 && dx.abs() <= 0.85)
                }
                IconKind::Home => {
                    let roof = dy >= -0.92 && dy <= -0.05 && dx.abs() <= (dy + 0.98) * 1.15;
                    let wall = dy >= -0.05 && dy <= 0.85 && dx.abs() <= 0.72;
                    let door = dy >= 0.25 && dy <= 0.85 && dx.abs() <= 0.22;
                    roof || (wall && !door)
                }
                IconKind::Star => {
                    let dist = (dx * dx + dy * dy).sqrt();
                    dist <= 0.62
                        + 0.36 * (5.0 * (dy.atan2(dx) + std::f32::consts::FRAC_PI_2)).cos()
                }
            };
            if on {
                let i = (y * SCR_W + x) * 3;
                rgb[i..i + 3].copy_from_slice(&col);
            }
        }
    }
}

fn render_desktop_shell(seed: usize) -> Vec<u8> {
    let dark = seed.is_multiple_of(2);
    let bg = if dark { [22, 26, 32] } else { [241, 243, 246] };
    let nav = if dark { [32, 38, 46] } else { [255, 255, 255] };
    let card = if dark { [36, 42, 52] } else { [255, 255, 255] };
    let border = if dark { [58, 66, 78] } else { [212, 218, 226] };
    let bar1 = if dark { [72, 82, 96] } else { [186, 194, 204] };
    let bar2 = if dark { [54, 62, 74] } else { [214, 220, 228] };
    let mut rgb = vec![0u8; SCR_W * SCR_H * 3];
    fill_rect(&mut rgb, 0, 0, SCR_W, SCR_H, bg);
    fill_rect(&mut rgb, 0, 0, SCR_W, 60, nav);
    fill_rect(&mut rgb, 0, 59, SCR_W, 2, border);
    fill_rect(&mut rgb, 0, 61, 220, SCR_H - 61, nav);
    fill_rect(&mut rgb, 219, 61, 2, SCR_H - 61, border);
    for row in 0..6 {
        fill_rect(&mut rgb, 26, 92 + row * 48, 130 + (row % 3) * 18, 14, bar2);
    }
    for (cy, ch) in [(84, 180), (284, 195), (499, 195)] {
        fill_rect(&mut rgb, 250, cy, 680, ch, card);
        stroke_rect(&mut rgb, 250, cy, 680, ch, 2, border);
        fill_rect(&mut rgb, 278, cy + 24, 240, 16, bar1);
        fill_rect(&mut rgb, 278, cy + 54, 580, 11, bar2);
        fill_rect(&mut rgb, 278, cy + 74, 520, 11, bar2);
        fill_rect(&mut rgb, 278, cy + 94, 410, 11, bar2);
    }
    for (cy, ch) in [(84, 270), (374, 320)] {
        fill_rect(&mut rgb, 960, cy, 290, ch, card);
        stroke_rect(&mut rgb, 960, cy, 290, ch, 2, border);
        fill_rect(&mut rgb, 984, cy + 24, 160, 14, bar1);
        fill_rect(&mut rgb, 984, cy + 52, 230, 10, bar2);
        fill_rect(&mut rgb, 984, cy + 72, 195, 10, bar2);
    }
    rgb
}

fn draw_icon_button(rgb: &mut [u8], r: Rect, kind: IconKind) {
    fill_rect(rgb, r.x, r.y, r.w, r.h, [58, 66, 78]);
    stroke_rect(rgb, r.x, r.y, r.w, r.h, 2, [180, 190, 205]);
    draw_icon(rgb, r, kind, [255, 255, 255]);
}

// ---------------------------------------------------------------------------
// Pass-0 probing & dual readout (`Landed` equal-thirds + `L11_h01` single head)
// ---------------------------------------------------------------------------
fn run_pass0_visits(
    model: &Arc<MiniModel>,
    feats: &[f32],
    n_tok: usize,
    prompt: &str,
) -> Result<Vec<AttnVisitMass>> {
    let tok = model.content_tokenizer();
    let sys_ids = tok
        .encode("Thinking effort level: 0", false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let q_ids = tok
        .encode(prompt, false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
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
    let raster = Raster {
        width: w,
        height: h,
        pixels: Pixels::Rgb8(rgb),
    };
    let toks = preprocess(geom, raster).map_err(|e| anyhow!("{e}"))?;
    let grid = toks.grid;
    let mut projs = model.project_images(std::slice::from_ref(&toks))?;
    let feats = projs.pop().ok_or_else(|| anyhow!("empty proj"))?.values;
    let n_tok = grid.0 * grid.1;
    let neut = run_pass0_visits(model, &feats, n_tok, neutral)?;
    Ok(Projected {
        feats,
        grid,
        w,
        h,
        tile_px: geom.tile(),
        neut,
    })
}

fn find_layer<'a>(visits: &'a [AttnVisitMass], layer: usize) -> Result<&'a AttnVisitMass> {
    visits
        .iter()
        .find(|v| v.layer == layer)
        .ok_or_else(|| anyhow!("missing layer {layer}"))
}

#[derive(Clone, Copy, Debug)]
struct DualPoint {
    landed: AttentionPoint,
    h01_u: f32,
    h01_v: f32,
    h01_peak: f32,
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
    let d11_h01 = neutral_subtract_map(&v11.per_head_mass[1], &n11.per_head_mass[1])?;
    let s11_h01 = shift_causal_lag_1(&d11_h01);
    let (h01_u, h01_v, h01_peak, _) = centroid_3x3_local(
        &s11_h01,
        proj.grid,
        Some((proj.w, proj.h, proj.tile_px)),
        0.40,
    )?;
    Ok(DualPoint {
        landed,
        h01_u,
        h01_v,
        h01_peak,
    })
}

fn run_stage2_crop(
    model: &Arc<MiniModel>,
    orig_rgb: &[u8],
    screen_w: usize,
    screen_h: usize,
    s1_u: f32,
    s1_v: f32,
    crop_w: usize,
    crop_h: usize,
    out_w: usize,
    out_h: usize,
    neutral: &str,
    prompt: &str,
) -> Result<(FovealCropRect, DualPoint)> {
    let crop = compute_foveal_crop(screen_w, screen_h, s1_u, s1_v, crop_w, crop_h)?;
    let zoomed = crop_and_zoom_rgb8(orig_rgb, screen_w, screen_h, crop, out_w, out_h)?;
    let proj = project_with_neutral(model, &zoomed, out_w, out_h, neutral)?;
    let n_tok = proj.grid.0 * proj.grid.1;
    let visits = run_pass0_visits(model, &proj.feats, n_tok, prompt)?;
    let mut dp = dual_readout(&proj, &visits)?;
    let (lu, lv) = map_foveal_point(crop, screen_w, screen_h, dp.landed.u, dp.landed.v)?;
    dp.landed.u = lu;
    dp.landed.v = lv;
    let (hu, hv) = map_foveal_point(crop, screen_w, screen_h, dp.h01_u, dp.h01_v)?;
    dp.h01_u = hu;
    dp.h01_v = hv;
    Ok((crop, dp))
}

// ---------------------------------------------------------------------------
// Metrics, crop coverage, and Pisib/Sol miss & swap diagnostics
// ---------------------------------------------------------------------------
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

fn crop_coverage(crop: FovealCropRect, b: [f32; 4]) -> CropCov {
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum Outcome {
    Hit,
    WrongBtn { key: String, slot: usize },
    EmptySpace,
}

fn classify_point(px: f32, py: f32, target_slot: usize, all_buttons: &[(String, [f32; 4])]) -> Outcome {
    if inside_bbox(px, py, all_buttons[target_slot].1) {
        return Outcome::Hit;
    }
    for (slot, (k, b)) in all_buttons.iter().enumerate() {
        if slot != target_slot && inside_bbox(px, py, *b) {
            return Outcome::WrongBtn {
                key: k.clone(),
                slot,
            };
        }
    }
    Outcome::EmptySpace
}

fn median(mut xs: Vec<f32>) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if p == n {
                wins += 0.5;
            }
        }
    }
    (wins / (pos.len() as f64 * neg.len() as f64)) as f32
}

struct ArmRow {
    screen: String,
    key: String,
    pair_id: usize, // swap pair index
    swap_i: usize,  // 0 = A, 1 = B
    slot: usize,
    px: f32,
    py: f32,
    ctr: f32,
    s1_l5: f32,
    s1_h01: f32,
    out: Outcome,
    crop_cov: Option<CropCov>,
}

fn summarize_arm(
    name: &str,
    rows: &[ArmRow],
    base_rows: Option<&[ArmRow]>,
    n_pairs: usize,
    cross4_keys: &[&str],
) {
    let n = rows.len();
    let hits = rows.iter().filter(|r| r.out == Outcome::Hit).count();
    let wrong_btn = rows
        .iter()
        .filter(|r| matches!(r.out, Outcome::WrongBtn { .. }))
        .count();
    let empty = rows.iter().filter(|r| r.out == Outcome::EmptySpace).count();
    let med_ctr = median(rows.iter().map(|r| r.ctr).collect());

    // Prechosen L5 gate (`>= 0.0065`)
    let pos_kept_l5 = rows.iter().filter(|r| r.s1_l5 >= PRECHOSEN_L5_MIN).count();
    let pos_abstain_l5 = n - pos_kept_l5;
    let gated_hits = rows
        .iter()
        .filter(|r| r.out == Outcome::Hit && r.s1_l5 >= PRECHOSEN_L5_MIN)
        .count();

    // Swap2W
    let mut pair_ok = vec![[false; 2]; n_pairs];
    for r in rows {
        if r.out == Outcome::Hit {
            pair_ok[r.pair_id][r.swap_i] = true;
        }
    }
    let sw2w = pair_ok.iter().filter(|p| p[0] && p[1]).count();

    // 4/4 cross-theme keys
    let mut cross4_str = String::new();
    if !cross4_keys.is_empty() {
        let mut parts = Vec::new();
        for &ck in cross4_keys {
            let h = rows
                .iter()
                .filter(|r| r.key == ck && r.out == Outcome::Hit)
                .count();
            parts.push(format!("{ck}:{h}/4"));
        }
        cross4_str = format!("  Cross4=[{}]", parts.join(" "));
    }

    // Two-stage breakdown vs Stage-1 base
    let mut stage_str = String::new();
    if let Some(base) = base_rows {
        let mut full = 0usize;
        let mut partial = 0usize;
        let mut excl = 0usize;
        let mut full_wb = 0usize;
        let mut full_emp = 0usize;
        let mut kept = 0usize;
        let mut lost = 0usize;
        let mut rescued = 0usize;
        let mut both_miss = 0usize;
        for (r, b) in rows.iter().zip(base.iter()) {
            match r.crop_cov {
                Some(CropCov::Full) => {
                    full += 1;
                    match r.out {
                        Outcome::WrongBtn { .. } => full_wb += 1,
                        Outcome::EmptySpace => full_emp += 1,
                        Outcome::Hit => {}
                    }
                }
                Some(CropCov::Partial) => partial += 1,
                Some(CropCov::Excl) => excl += 1,
                None => {}
            }
            match (b.out == Outcome::Hit, r.out == Outcome::Hit) {
                (true, true) => kept += 1,
                (true, false) => lost += 1,
                (false, true) => rescued += 1,
                (false, false) => both_miss += 1,
            }
        }
        stage_str = format!(
            " | Crop(F/P/E)={full}/{partial}/{excl} FullMiss(WB/Emp)={full_wb}/{full_emp} Trans(K/L/R/M)={kept}/{lost}/{rescued}/{both_miss}"
        );
    }

    println!(
        "{:<24} Hit={:2}/{:2} ({:5.1}%) Sw2W={:2}/{:2} WB={:2} Emp={:2} Med={:5.1}px | L5>=0.0065: Act={:2}/{:2} Abst={:2} GatedHit={:2}/{:2}{}{}",
        name,
        hits,
        n,
        100.0 * hits as f32 / n as f32,
        sw2w,
        n_pairs,
        wrong_btn,
        empty,
        med_ctr,
        pos_kept_l5,
        n,
        pos_abstain_l5,
        gated_hits,
        n,
        cross4_str,
        stage_str
    );
}

fn print_swap_miss_analysis(arm_name: &str, rows: &[ArmRow], n_pairs: usize) {
    println!("\n--- Swapped-Pair Miss Analysis ({arm_name}) ---");
    let mut same_glyph = 0usize;
    let mut same_slot = 0usize;
    let mut diff_both = 0usize;
    let mut one_hit_one_wb = 0usize;
    let mut one_hit_one_emp = 0usize;
    let mut both_emp = 0usize;
    let mut wb_plus_emp = 0usize;
    let mut both_hit = 0usize;

    for p in 0..n_pairs {
        let ra = rows.iter().find(|r| r.pair_id == p && r.swap_i == 0).unwrap();
        let rb = rows.iter().find(|r| r.pair_id == p && r.swap_i == 1).unwrap();
        match (&ra.out, &rb.out) {
            (Outcome::Hit, Outcome::Hit) => both_hit += 1,
            (Outcome::Hit, Outcome::WrongBtn { key, slot }) => {
                one_hit_one_wb += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=HIT, B=WB({}@s{})",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, key, slot
                );
            }
            (Outcome::WrongBtn { key, slot }, Outcome::Hit) => {
                one_hit_one_wb += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=WB({}@s{}), B=HIT",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, key, slot
                );
            }
            (Outcome::Hit, Outcome::EmptySpace) => {
                one_hit_one_emp += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=HIT, B=EMPTY({:.0},{:.0})",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, rb.px, rb.py
                );
            }
            (Outcome::EmptySpace, Outcome::Hit) => {
                one_hit_one_emp += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=EMPTY({:.0},{:.0}), B=HIT",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, ra.px, ra.py
                );
            }
            (
                Outcome::WrongBtn { key: ka, slot: sa },
                Outcome::WrongBtn { key: kb, slot: sb },
            ) => {
                let tag = if ka == kb {
                    same_glyph += 1;
                    "FOLLOWS_WRONG_GLYPH"
                } else if sa == sb {
                    same_slot += 1;
                    "STAYS_SAME_SLOT"
                } else {
                    diff_both += 1;
                    "DIFF_GLYPH_AND_SLOT"
                };
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=WB({}@s{}), B=WB({}@s{}) => {}",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, ka, sa, kb, sb, tag
                );
            }
            (Outcome::WrongBtn { key, slot }, Outcome::EmptySpace) => {
                wb_plus_emp += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=WB({}@s{}), B=EMPTY({:.0},{:.0})",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, key, slot, rb.px, rb.py
                );
            }
            (Outcome::EmptySpace, Outcome::WrongBtn { key, slot }) => {
                wb_plus_emp += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=EMPTY({:.0},{:.0}), B=WB({}@s{})",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, ra.px, ra.py, key, slot
                );
            }
            (Outcome::EmptySpace, Outcome::EmptySpace) => {
                both_emp += 1;
                println!(
                    "  pair {:2} {:<10} ({:<13} s{} -> {:<13} s{}): A=EMPTY({:.0},{:.0}), B=EMPTY({:.0},{:.0})",
                    p, ra.key, ra.screen, ra.slot, rb.screen, rb.slot, ra.px, ra.py, rb.px, rb.py
                );
            }
        }
    }
    println!(
        "  Totals ({n_pairs} pairs): BothHit={both_hit} OneHit+WB={one_hit_one_wb} OneHit+Emp={one_hit_one_emp} BothWB(SameGlyph={same_glyph}, SameSlot={same_slot}, Diff={diff_both}) WB+Emp={wb_plus_emp} BothEmp={both_emp}"
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(
        arg(&args, "--pile").unwrap_or_else(|| "/home/liora/liora/self.pile".into()),
    );
    let tb_manifest_path = PathBuf::from(arg(&args, "--toolbar-manifest").unwrap_or_else(|| {
        "/home/liora/lanes/ui-icon-foveal-20261216/toolbars/manifest.json".into()
    }));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(
        &arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into()),
    )
    .ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    println!(
        "CHANCE_BASELINES: Toolbar4 8-button conditional = 1/8 (12.5%); uniform screen pixel = 44*44/(1280*720) = 1936/921600 (0.210%); IconOnly 2-button conditional = 1/2 (50.0%), uniform pixel = 54*54/921600 (0.316%)."
    );
    println!("PRECHOSEN_L5_HOLD_RULE: peak_l5_mass >= {PRECHOSEN_L5_MIN:.4} (applied target-blind to all present & absent queries).");
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let tb_screens: Vec<TbScreen> =
        serde_json::from_str(&std::fs::read_to_string(&tb_manifest_path)?)?;
    ensure!(tb_screens.len() == 4, "expected 4 Toolbar4 screens");

    // -----------------------------------------------------------------------
    // 0. Direct parity assertion against landed `MiniModel::pass0_point_foveal_2x`
    // -----------------------------------------------------------------------
    {
        let scr0 = &tb_screens[0];
        let img0 = image::open(&scr0.png)?.to_rgb8();
        let (w, h) = img0.dimensions();
        ensure!(w as usize == SCR_W && h as usize == SCR_H);
        let raw0 = img0.as_raw();
        let geom = model.vision_geometry()?;
        let toks0 = preprocess(
            geom,
            Raster {
                width: SCR_W,
                height: SCR_H,
                pixels: Pixels::Rgb8(raw0),
            },
        )
        .map_err(|e| anyhow!("{e}"))?;
        let api_base = model.pass0_neutral_baseline(&toks0, SCR_W, SCR_H, neutral)?;
        let proj0 = project_with_neutral(&model, raw0, SCR_W, SCR_H, neutral)?;
        let mut max_uv_diff = 0.0f32;
        let mut max_l5_diff = 0.0f32;
        for tgt in &scr0.targets {
            let prompt = format!("Locate the {} on this screen.", tgt.phrase);
            let api_pt = model.pass0_point_foveal_2x(
                &api_base,
                raw0,
                SCR_W,
                SCR_H,
                neutral,
                &prompt,
                AttentionPointerConfig::ui_default(),
                None,
            )?;
            let s1_v = run_pass0_visits(&model, &proj0.feats, proj0.grid.0 * proj0.grid.1, &prompt)?;
            let s1 = dual_readout(&proj0, &s1_v)?;
            let (_, s2) = run_stage2_crop(
                &model,
                raw0,
                SCR_W,
                SCR_H,
                s1.landed.u,
                s1.landed.v,
                640,
                360,
                1280,
                720,
                neutral,
                &prompt,
            )?;
            max_uv_diff = max_uv_diff
                .max((api_pt.u - s2.landed.u).abs())
                .max((api_pt.v - s2.landed.v).abs());
            max_l5_diff = max_l5_diff.max((api_pt.peak_l5_mass - s1.landed.peak_l5_mass).abs());
        }
        println!(
            "API_PARITY_CHECK (tb_01_light_a, 8 targets): max_uv_diff={max_uv_diff:.3e} max_l5_diff={max_l5_diff:.3e}"
        );
        ensure!(
            max_uv_diff < 1e-4 && max_l5_diff < 1e-5,
            "API parity mismatch: uv={max_uv_diff} l5={max_l5_diff}"
        );
    }

    // -----------------------------------------------------------------------
    // PART A: `Toolbar4` (4 real Firefox monochrome SVG toolbars: 32 pos + 16 matched abs + 16 never abs)
    // -----------------------------------------------------------------------
    println!("\n============================================================================================");
    println!("PART A: TOOLBAR4 (Headless Firefox 1280x720, 8 unlabeled 44x44 monochrome SVG icons/screen)");
    println!("============================================================================================");

    let mut tb_s1_landed = Vec::new();
    let mut tb_s1_h01 = Vec::new();
    let mut tb_f2_landed = Vec::new();
    let mut tb_f2_ls1_h01s2 = Vec::new();
    let mut tb_f2_h01s1_ls2 = Vec::new();
    let mut tb_f2_h01_both = Vec::new();
    let mut tb_f3_landed = Vec::new();
    let mut tb_f3_ls1_h01s2 = Vec::new();
    let mut tb_f3_h01s1_ls2 = Vec::new();
    let mut tb_f3_h01_both = Vec::new();

    // Positive peak scores for Astra's matched-phrase 16-vs-16 split + full 32-vs-16 never-present split
    let light_only_keys: [(&str, &str); 4] = [
        ("home", "house home icon"),
        ("star", "star bookmark icon"),
        ("pencil", "pencil edit icon"),
        ("download", "download arrow icon"),
    ];
    let dark_only_keys: [(&str, &str); 4] = [
        ("plus", "plus add icon"),
        ("refresh", "circular refresh reload icon"),
        ("heart", "heart like icon"),
        ("paperclip", "paperclip attachment icon"),
    ];

    let mut tb_pos_all_l5 = Vec::new();
    let mut tb_pos_all_h01 = Vec::new();
    let mut tb_pos_matched_l5 = Vec::new();
    let mut tb_pos_matched_h01 = Vec::new();
    let mut tb_neg_matched_l5 = Vec::new();
    let mut tb_neg_matched_h01 = Vec::new();
    let mut tb_neg_never_l5 = Vec::new();
    let mut tb_neg_never_h01 = Vec::new();
    let mut tb_neg_matched_rows: Vec<(String, String, f32, f32)> = Vec::new();
    let mut tb_neg_never_rows: Vec<(String, String, f32, f32)> = Vec::new();

    // Build stable swap-pair mapping: (is_dark, key) -> pair_id in 0..16
    let mut pair_keys: Vec<(bool, String)> = Vec::new();
    for scr in &tb_screens {
        for tgt in &scr.targets {
            let k = (scr.dark, tgt.key.clone());
            if !pair_keys.contains(&k) {
                pair_keys.push(k);
            }
        }
    }
    ensure!(pair_keys.len() == 16);

    let t_tb = Instant::now();
    for (si, scr) in tb_screens.iter().enumerate() {
        let swap_i = si % 2; // 0 = _a, 1 = _b
        let img = image::open(&scr.png)?.to_rgb8();
        let raw = img.as_raw();
        let proj = project_with_neutral(&model, raw, SCR_W, SCR_H, neutral)?;
        let n_tok = proj.grid.0 * proj.grid.1;
        let all_btns: Vec<(String, [f32; 4])> = scr
            .targets
            .iter()
            .map(|t| (t.key.clone(), [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32]))
            .collect();

        for (slot, tgt) in scr.targets.iter().enumerate() {
            let pair_id = pair_keys
                .iter()
                .position(|k| k.0 == scr.dark && k.1 == tgt.key)
                .unwrap();
            let bbox = all_btns[slot].1;
            let prompt = format!("Locate the {} on this screen.", tgt.phrase);
            let s1_v = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
            let s1 = dual_readout(&proj, &s1_v)?;

            let s1_l5 = s1.landed.peak_l5_mass;
            let s1_h01 = s1.h01_peak;
            tb_pos_all_l5.push(s1_l5);
            tb_pos_all_h01.push(s1_h01);
            let is_matched_key = light_only_keys.iter().any(|(k, _)| *k == tgt.key)
                || dark_only_keys.iter().any(|(k, _)| *k == tgt.key);
            if is_matched_key {
                tb_pos_matched_l5.push(s1_l5);
                tb_pos_matched_h01.push(s1_h01);
            }

            let mk = |px: f32, py: f32, cov: Option<CropCov>| ArmRow {
                screen: scr.name.clone(),
                key: tgt.key.clone(),
                pair_id,
                swap_i,
                slot,
                px,
                py,
                ctr: ctr_dist(px, py, bbox),
                s1_l5,
                s1_h01,
                out: classify_point(px, py, slot, &all_btns),
                crop_cov: cov,
            };

            tb_s1_landed.push(mk(s1.landed.u * SCR_W as f32, s1.landed.v * SCR_H as f32, None));
            tb_s1_h01.push(mk(s1.h01_u * SCR_W as f32, s1.h01_v * SCR_H as f32, None));

            // Fov2x around S1_Landed
            let (c2l, s2l) = run_stage2_crop(
                &model, raw, SCR_W, SCR_H, s1.landed.u, s1.landed.v, 640, 360, 1280, 720, neutral,
                &prompt,
            )?;
            let cov2l = Some(crop_coverage(c2l, bbox));
            tb_f2_landed.push(mk(s2l.landed.u * SCR_W as f32, s2l.landed.v * SCR_H as f32, cov2l));
            tb_f2_ls1_h01s2.push(mk(s2l.h01_u * SCR_W as f32, s2l.h01_v * SCR_H as f32, cov2l));

            // Fov2x around S1_L11h01
            let (c2h, s2h) = run_stage2_crop(
                &model, raw, SCR_W, SCR_H, s1.h01_u, s1.h01_v, 640, 360, 1280, 720, neutral,
                &prompt,
            )?;
            let cov2h = Some(crop_coverage(c2h, bbox));
            tb_f2_h01s1_ls2.push(mk(s2h.landed.u * SCR_W as f32, s2h.landed.v * SCR_H as f32, cov2h));
            tb_f2_h01_both.push(mk(s2h.h01_u * SCR_W as f32, s2h.h01_v * SCR_H as f32, cov2h));

            // Fov3x around S1_Landed (426x240 -> 1280x720, 13.3 px stride)
            let (c3l, s3l) = run_stage2_crop(
                &model, raw, SCR_W, SCR_H, s1.landed.u, s1.landed.v, 426, 240, 1280, 720, neutral,
                &prompt,
            )?;
            let cov3l = Some(crop_coverage(c3l, bbox));
            tb_f3_landed.push(mk(s3l.landed.u * SCR_W as f32, s3l.landed.v * SCR_H as f32, cov3l));
            tb_f3_ls1_h01s2.push(mk(s3l.h01_u * SCR_W as f32, s3l.h01_v * SCR_H as f32, cov3l));

            // Fov3x around S1_L11h01
            let (c3h, s3h) = run_stage2_crop(
                &model, raw, SCR_W, SCR_H, s1.h01_u, s1.h01_v, 426, 240, 1280, 720, neutral,
                &prompt,
            )?;
            let cov3h = Some(crop_coverage(c3h, bbox));
            tb_f3_h01s1_ls2.push(mk(s3h.landed.u * SCR_W as f32, s3h.landed.v * SCR_H as f32, cov3h));
            tb_f3_h01_both.push(mk(s3h.h01_u * SCR_W as f32, s3h.h01_v * SCR_H as f32, cov3h));
        }

        // Astra's matched-phrase absent negatives (exact positive phrases from opposite theme)
        let matched_negs = if scr.dark { &light_only_keys } else { &dark_only_keys };
        for &(k, phrase) in matched_negs {
            let prompt = format!("Locate the {phrase} on this screen.");
            let s1_v = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
            let s1 = dual_readout(&proj, &s1_v)?;
            tb_neg_matched_l5.push(s1.landed.peak_l5_mass);
            tb_neg_matched_h01.push(s1.h01_peak);
            tb_neg_matched_rows.push((
                scr.name.clone(),
                k.into(),
                s1.landed.peak_l5_mass,
                s1.h01_peak,
            ));
        }

        // Original 4 never-present negatives
        for ab in &scr.absents {
            let prompt = format!("Locate the {} on this screen.", ab.phrase);
            let s1_v = run_pass0_visits(&model, &proj.feats, n_tok, &prompt)?;
            let s1 = dual_readout(&proj, &s1_v)?;
            tb_neg_never_l5.push(s1.landed.peak_l5_mass);
            tb_neg_never_h01.push(s1.h01_peak);
            tb_neg_never_rows.push((
                scr.name.clone(),
                ab.key.clone(),
                s1.landed.peak_l5_mass,
                s1.h01_peak,
            ));
        }
    }
    println!("Toolbar4 elapsed: {:.1}s", t_tb.elapsed().as_secs_f64());

    let cross4 = ["search", "bell", "settings", "trash"];
    summarize_arm("S1_Landed_1280", &tb_s1_landed, None, 16, &cross4);
    summarize_arm("S1_L11h01_1280", &tb_s1_h01, None, 16, &cross4);
    summarize_arm("Fov2x_Landed", &tb_f2_landed, Some(&tb_s1_landed), 16, &cross4);
    summarize_arm("Fov2x_LandS1_h01S2", &tb_f2_ls1_h01s2, Some(&tb_s1_landed), 16, &cross4);
    summarize_arm("Fov2x_h01S1_LandS2", &tb_f2_h01s1_ls2, Some(&tb_s1_h01), 16, &cross4);
    summarize_arm("Fov2x_h01_Both", &tb_f2_h01_both, Some(&tb_s1_h01), 16, &cross4);
    summarize_arm("Fov3x_Landed", &tb_f3_landed, Some(&tb_s1_landed), 16, &cross4);
    summarize_arm("Fov3x_LandS1_h01S2", &tb_f3_ls1_h01s2, Some(&tb_s1_landed), 16, &cross4);
    summarize_arm("Fov3x_h01S1_LandS2", &tb_f3_h01s1_ls2, Some(&tb_s1_h01), 16, &cross4);
    summarize_arm("Fov3x_h01_Both", &tb_f3_h01_both, Some(&tb_s1_h01), 16, &cross4);

    // Absent detection summary (Astra matched-phrase 16 vs 16, plus 32 vs 16 never-present)
    let m_pos_act = tb_pos_matched_l5.iter().filter(|&&x| x >= PRECHOSEN_L5_MIN).count();
    let m_neg_fa = tb_neg_matched_l5.iter().filter(|&&x| x >= PRECHOSEN_L5_MIN).count();
    let n_neg_fa = tb_neg_never_l5.iter().filter(|&&x| x >= PRECHOSEN_L5_MIN).count();
    println!("\n--- Toolbar4 Absent-Icon Detection (Target-Blind Prechosen L5 >= {PRECHOSEN_L5_MIN:.4}) ---");
    println!(
        "  Astra Matched-Phrase (16 pos vs 16 neg, same 8 phrases 2x pos / 2x neg): Peak_L5 AUROC={:.4}, L11_h01 AUROC={:.4} | @0.0065: PosAct={}/16 PosAbst={}/16 NegAbst={}/16 NegFA={}/16",
        auroc(&tb_pos_matched_l5, &tb_neg_matched_l5),
        auroc(&tb_pos_matched_h01, &tb_neg_matched_h01),
        m_pos_act,
        16 - m_pos_act,
        16 - m_neg_fa,
        m_neg_fa
    );
    println!(
        "  Never-Present Control (32 pos vs 16 never-present):                      Peak_L5 AUROC={:.4}, L11_h01 AUROC={:.4} | @0.0065: NegAbst={}/16 NegFA={}/16",
        auroc(&tb_pos_all_l5, &tb_neg_never_l5),
        auroc(&tb_pos_all_h01, &tb_neg_never_h01),
        16 - n_neg_fa,
        n_neg_fa
    );
    println!("  Matched-Phrase Negatives (per query):");
    for (sc, k, l5, h1) in &tb_neg_matched_rows {
        println!(
            "    {:<13} {:<10} Peak_L5={:.4} ({}) L11_h01={:.4}",
            sc,
            k,
            l5,
            if *l5 >= PRECHOSEN_L5_MIN { "FA" } else { "ABSTAIN" },
            h1
        );
    }
    println!("  Never-Present Negatives (per query):");
    for (sc, k, l5, h1) in &tb_neg_never_rows {
        println!(
            "    {:<13} {:<10} Peak_L5={:.4} ({}) L11_h01={:.4}",
            sc,
            k,
            l5,
            if *l5 >= PRECHOSEN_L5_MIN { "FA" } else { "ABSTAIN" },
            h1
        );
    }

    print_swap_miss_analysis("S1_Landed_1280", &tb_s1_landed, 16);
    print_swap_miss_analysis("S1_L11h01_1280", &tb_s1_h01, 16);
    print_swap_miss_analysis("Fov2x_Landed", &tb_f2_landed, 16);
    print_swap_miss_analysis("Fov2x_h01_Both", &tb_f2_h01_both, 16);
    print_swap_miss_analysis("Fov3x_h01_Both", &tb_f3_h01_both, 16);

    println!("\n--- Toolbar4 Full Per-Target Coordinates (32 present rows) ---");
    for i in 0..tb_s1_landed.len() {
        let a = &tb_s1_landed[i];
        let b = &tb_s1_h01[i];
        let c = &tb_f2_landed[i];
        let d = &tb_f2_h01_both[i];
        let e = &tb_f3_h01_both[i];
        println!(
            "  {:<13} s{} {:<10} L5={:.4} | S1L=({:6.1},{:5.1}) {:<14} | S1H=({:6.1},{:5.1}) {:<14} | F2L=({:6.1},{:5.1}) {:<14} | F2H=({:6.1},{:5.1}) {:<14} | F3H=({:6.1},{:5.1}) {:<14}",
            a.screen,
            a.slot,
            a.key,
            a.s1_l5,
            a.px,
            a.py,
            fmt_out(&a.out),
            b.px,
            b.py,
            fmt_out(&b.out),
            c.px,
            c.py,
            fmt_out(&c.out),
            d.px,
            d.py,
            fmt_out(&d.out),
            e.px,
            e.py,
            fmt_out(&e.out),
        );
    }

    // -----------------------------------------------------------------------
    // PART B: Exact `IconOnly` (`81b38522`, 12 screens = 6 pairs x 2 swaps, 24 pos + 12 abs)
    // -----------------------------------------------------------------------
    println!("\n============================================================================================");
    println!("PART B: ICONONLY (`81b38522`, 12 paired-swap 54x54 monochrome icon screens, 24 pos + 12 abs)");
    println!("============================================================================================");

    let icon_slots: [(Rect, Rect); 6] = [
        (Rect { x: 278, y: 200, w: 54, h: 54 }, Rect { x: 1160, y: 620, w: 54, h: 54 }),
        (Rect { x: 1160, y: 6, w: 50, h: 48 }, Rect { x: 278, y: 620, w: 54, h: 54 }),
        (Rect { x: 840, y: 200, w: 54, h: 54 }, Rect { x: 64, y: 540, w: 54, h: 54 }),
        (Rect { x: 984, y: 280, w: 54, h: 54 }, Rect { x: 278, y: 410, w: 54, h: 54 }),
        (Rect { x: 840, y: 620, w: 54, h: 54 }, Rect { x: 64, y: 6, w: 50, h: 48 }),
        (Rect { x: 984, y: 580, w: 54, h: 54 }, Rect { x: 840, y: 410, w: 54, h: 54 }),
    ];
    let icon_pairs: [(IconKind, &str, &str, IconKind, &str, &str, &str); 6] = [
        (IconKind::Search, "search", "the magnifying glass search icon", IconKind::Gear, "gear", "the gear settings icon", "the notification bell icon"),
        (IconKind::Bell, "bell", "the notification bell icon", IconKind::Envelope, "mail", "the mail envelope icon", "the trash can delete icon"),
        (IconKind::Trash, "trash", "the trash can delete icon", IconKind::Plus, "plus", "the plus add icon", "the star favorite icon"),
        (IconKind::Home, "home", "the house home icon", IconKind::Star, "star", "the star favorite icon", "the magnifying glass search icon"),
        (IconKind::Search, "search", "the magnifying glass search icon", IconKind::Trash, "trash", "the trash can delete icon", "the house home icon"),
        (IconKind::Envelope, "mail", "the mail envelope icon", IconKind::Gear, "gear", "the gear settings icon", "the plus add icon"),
    ];

    let mut ic_s1_l960 = Vec::new();
    let mut ic_s1_h960 = Vec::new();
    let mut ic_s1_landed = Vec::new();
    let mut ic_s1_h01 = Vec::new();
    let mut ic_f2_landed = Vec::new();
    let mut ic_f2_ls1_h01s2 = Vec::new();
    let mut ic_f2_h01s1_ls2 = Vec::new();
    let mut ic_f2_h01_both = Vec::new();
    let mut ic_f3_landed = Vec::new();
    let mut ic_f3_ls1_h01s2 = Vec::new();
    let mut ic_f3_h01s1_ls2 = Vec::new();
    let mut ic_f3_h01_both = Vec::new();

    let mut ic_pos_l5_1280 = Vec::new();
    let mut ic_pos_h01_1280 = Vec::new();
    let mut ic_neg_l5_1280 = Vec::new();
    let mut ic_neg_h01_1280 = Vec::new();

    let t_ic = Instant::now();
    for (idx, &(ia, ka, cue_a, ib, kb, cue_b, abs_c)) in icon_pairs.iter().enumerate() {
        let (rl, rr) = icon_slots[idx];
        let mut ab_raw = render_desktop_shell(idx);
        draw_icon_button(&mut ab_raw, rl, ia);
        draw_icon_button(&mut ab_raw, rr, ib);
        let mut ba_raw = render_desktop_shell(idx);
        draw_icon_button(&mut ba_raw, rl, ib);
        draw_icon_button(&mut ba_raw, rr, ia);

        for (swap_i, raw) in [ab_raw, ba_raw].into_iter().enumerate() {
            let scr_name = format!("pair{idx}_{}", if swap_i == 0 { "ab" } else { "ba" });
            let full_img = RgbImage::from_raw(SCR_W as u32, SCR_H as u32, raw.clone()).unwrap();
            let img960 = image::imageops::resize(&full_img, 960, 560, FilterType::CatmullRom);
            let proj960 = project_with_neutral(&model, img960.as_raw(), 960, 560, neutral)?;
            let proj1280 = project_with_neutral(&model, &raw, SCR_W, SCR_H, neutral)?;
            let n960 = proj960.grid.0 * proj960.grid.1;
            let n1280 = proj1280.grid.0 * proj1280.grid.1;

            let all_btns: Vec<(String, [f32; 4])> = if swap_i == 0 {
                vec![(ka.into(), rl.bbox()), (kb.into(), rr.bbox())]
            } else {
                vec![(kb.into(), rl.bbox()), (ka.into(), rr.bbox())]
            };
            let targets = if swap_i == 0 {
                [(ka, cue_a, 0usize, idx * 2), (kb, cue_b, 1usize, idx * 2 + 1)]
            } else {
                [(ka, cue_a, 1usize, idx * 2), (kb, cue_b, 0usize, idx * 2 + 1)]
            };

            for (key, cue, slot, pair_id) in targets {
                let bbox = all_btns[slot].1;
                let prompt = format!("Locate {cue} on this screen.");
                let v960 = run_pass0_visits(&model, &proj960.feats, n960, &prompt)?;
                let d960 = dual_readout(&proj960, &v960)?;
                let v1280 = run_pass0_visits(&model, &proj1280.feats, n1280, &prompt)?;
                let d1280 = dual_readout(&proj1280, &v1280)?;

                let s1_l5 = d1280.landed.peak_l5_mass;
                let s1_h01 = d1280.h01_peak;
                ic_pos_l5_1280.push(s1_l5);
                ic_pos_h01_1280.push(s1_h01);

                let mk = |px: f32, py: f32, l5: f32, h1: f32, cov: Option<CropCov>| ArmRow {
                    screen: scr_name.clone(),
                    key: key.into(),
                    pair_id,
                    swap_i,
                    slot,
                    px,
                    py,
                    ctr: ctr_dist(px, py, bbox),
                    s1_l5: l5,
                    s1_h01: h1,
                    out: classify_point(px, py, slot, &all_btns),
                    crop_cov: cov,
                };

                ic_s1_l960.push(mk(
                    d960.landed.u * SCR_W as f32,
                    d960.landed.v * SCR_H as f32,
                    d960.landed.peak_l5_mass,
                    d960.h01_peak,
                    None,
                ));
                ic_s1_h960.push(mk(
                    d960.h01_u * SCR_W as f32,
                    d960.h01_v * SCR_H as f32,
                    d960.landed.peak_l5_mass,
                    d960.h01_peak,
                    None,
                ));
                ic_s1_landed.push(mk(
                    d1280.landed.u * SCR_W as f32,
                    d1280.landed.v * SCR_H as f32,
                    s1_l5,
                    s1_h01,
                    None,
                ));
                ic_s1_h01.push(mk(
                    d1280.h01_u * SCR_W as f32,
                    d1280.h01_v * SCR_H as f32,
                    s1_l5,
                    s1_h01,
                    None,
                ));

                // Fov2x around S1_Landed_1280
                let (c2l, s2l) = run_stage2_crop(
                    &model, &raw, SCR_W, SCR_H, d1280.landed.u, d1280.landed.v, 640, 360, 1280,
                    720, neutral, &prompt,
                )?;
                let cov2l = Some(crop_coverage(c2l, bbox));
                ic_f2_landed.push(mk(s2l.landed.u * SCR_W as f32, s2l.landed.v * SCR_H as f32, s1_l5, s1_h01, cov2l));
                ic_f2_ls1_h01s2.push(mk(s2l.h01_u * SCR_W as f32, s2l.h01_v * SCR_H as f32, s1_l5, s1_h01, cov2l));

                // Fov2x around S1_L11h01_1280
                let (c2h, s2h) = run_stage2_crop(
                    &model, &raw, SCR_W, SCR_H, d1280.h01_u, d1280.h01_v, 640, 360, 1280, 720,
                    neutral, &prompt,
                )?;
                let cov2h = Some(crop_coverage(c2h, bbox));
                ic_f2_h01s1_ls2.push(mk(s2h.landed.u * SCR_W as f32, s2h.landed.v * SCR_H as f32, s1_l5, s1_h01, cov2h));
                ic_f2_h01_both.push(mk(s2h.h01_u * SCR_W as f32, s2h.h01_v * SCR_H as f32, s1_l5, s1_h01, cov2h));

                // Fov3x around S1_Landed_1280
                let (c3l, s3l) = run_stage2_crop(
                    &model, &raw, SCR_W, SCR_H, d1280.landed.u, d1280.landed.v, 426, 240, 1280,
                    720, neutral, &prompt,
                )?;
                let cov3l = Some(crop_coverage(c3l, bbox));
                ic_f3_landed.push(mk(s3l.landed.u * SCR_W as f32, s3l.landed.v * SCR_H as f32, s1_l5, s1_h01, cov3l));
                ic_f3_ls1_h01s2.push(mk(s3l.h01_u * SCR_W as f32, s3l.h01_v * SCR_H as f32, s1_l5, s1_h01, cov3l));

                // Fov3x around S1_L11h01_1280
                let (c3h, s3h) = run_stage2_crop(
                    &model, &raw, SCR_W, SCR_H, d1280.h01_u, d1280.h01_v, 426, 240, 1280, 720,
                    neutral, &prompt,
                )?;
                let cov3h = Some(crop_coverage(c3h, bbox));
                ic_f3_h01s1_ls2.push(mk(s3h.landed.u * SCR_W as f32, s3h.landed.v * SCR_H as f32, s1_l5, s1_h01, cov3h));
                ic_f3_h01_both.push(mk(s3h.h01_u * SCR_W as f32, s3h.h01_v * SCR_H as f32, s1_l5, s1_h01, cov3h));
            }

            let prompt_abs = format!("Locate {abs_c} on this screen.");
            let v1280a = run_pass0_visits(&model, &proj1280.feats, n1280, &prompt_abs)?;
            let d1280a = dual_readout(&proj1280, &v1280a)?;
            ic_neg_l5_1280.push(d1280a.landed.peak_l5_mass);
            ic_neg_h01_1280.push(d1280a.h01_peak);
        }
    }
    println!("IconOnly elapsed: {:.1}s", t_ic.elapsed().as_secs_f64());

    summarize_arm("S1_Landed_960", &ic_s1_l960, None, 12, &[]);
    summarize_arm("S1_L11h01_960", &ic_s1_h960, None, 12, &[]);
    summarize_arm("S1_Landed_1280", &ic_s1_landed, None, 12, &[]);
    summarize_arm("S1_L11h01_1280", &ic_s1_h01, None, 12, &[]);
    summarize_arm("Fov2x_Landed", &ic_f2_landed, Some(&ic_s1_landed), 12, &[]);
    summarize_arm("Fov2x_LandS1_h01S2", &ic_f2_ls1_h01s2, Some(&ic_s1_landed), 12, &[]);
    summarize_arm("Fov2x_h01S1_LandS2", &ic_f2_h01s1_ls2, Some(&ic_s1_h01), 12, &[]);
    summarize_arm("Fov2x_h01_Both", &ic_f2_h01_both, Some(&ic_s1_h01), 12, &[]);
    summarize_arm("Fov3x_Landed", &ic_f3_landed, Some(&ic_s1_landed), 12, &[]);
    summarize_arm("Fov3x_LandS1_h01S2", &ic_f3_ls1_h01s2, Some(&ic_s1_landed), 12, &[]);
    summarize_arm("Fov3x_h01S1_LandS2", &ic_f3_h01s1_ls2, Some(&ic_s1_h01), 12, &[]);
    summarize_arm("Fov3x_h01_Both", &ic_f3_h01_both, Some(&ic_s1_h01), 12, &[]);

    let ic_neg_fa = ic_neg_l5_1280.iter().filter(|&&x| x >= PRECHOSEN_L5_MIN).count();
    println!(
        "\nIconOnly 1280 Absent Detection (24 pos vs 12 neg): Peak_L5 AUROC={:.4}, L11_h01 AUROC={:.4} | @0.0065: NegAbst={}/12 NegFA={}/12",
        auroc(&ic_pos_l5_1280, &ic_neg_l5_1280),
        auroc(&ic_pos_h01_1280, &ic_neg_h01_1280),
        12 - ic_neg_fa,
        ic_neg_fa
    );
    print_swap_miss_analysis("IconOnly Fov2x_Landed", &ic_f2_landed, 12);
    print_swap_miss_analysis("IconOnly Fov2x_h01_Both", &ic_f2_h01_both, 12);
    println!("\nUI_ICON_FOVEAL_EVAL_OK");
    Ok(())
}

fn fmt_out(o: &Outcome) -> String {
    match o {
        Outcome::Hit => "HIT".into(),
        Outcome::WrongBtn { key, slot } => format!("WB({key}@s{slot})"),
        Outcome::EmptySpace => "EMPTY".into(),
    }
}
