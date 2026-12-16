//! Goal `63ce11db`: 48-Head Mechanistic Dissection (`L5`, `L11`, `L17` x `16` heads) of Frozen
//! Inkling 2 Mini Pass-0 UI Grounding (`MiniModel::open_pass0_only`, zero sampled tokens, zero
//! extra FLOPs via `AttnVisitMass::per_head_mass`).
//!
//! Tests whether a small subset of specialized visual-grounding heads beats uniform 16-head
//! averaging (`9ba1725b`) under strict Leave-One-Screen-Out (`LOSO`) on the 7 unmodified real
//! GORBIE/Erlkönig/Firefox screens (`N = 75` + `28` absent), zero-shot `Real7 -> IconOnly`
//! (`24` paired swap `54x54` monochrome icons + `12` absent), Leave-One-Pair-Out on `IconOnly`,
//! and the `04_erlkonig_macos_dialog` blank-input offset audit.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use image::imageops::FilterType;
use image::RgbImage;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    centroid_3x3_local, neutral_subtract_map, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

const SCR_W: usize = 1280;
const SCR_H: usize = 720;
const N_HEADS_TOTAL: usize = 48; // L5 (0..16), L11 (16..32), L17 (32..48)

#[derive(Deserialize)]
struct Manifest {
    screens: Vec<ScreenSpec>,
}
#[derive(Deserialize)]
struct ScreenSpec {
    id: String,
    file: String,
    targets: Vec<TargetSpec>,
    absent: Vec<AbsentSpec>,
}
#[derive(Deserialize)]
struct TargetSpec {
    name: String,
    cat: String,
    cue: String,
    bbox: [f32; 4],
}
#[derive(Deserialize)]
struct AbsentSpec {
    name: String,
    cue: String,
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

#[derive(Clone, Copy)]
struct Rect { x: usize, y: usize, w: usize, h: usize }
impl Rect {
    fn center(self) -> (f32, f32) { (self.x as f32 + self.w as f32 * 0.5, self.y as f32 + self.h as f32 * 0.5) }
    fn bbox(self) -> [f32; 4] { [self.x as f32, self.y as f32, (self.x + self.w) as f32, (self.y + self.h) as f32] }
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
enum IconKind { Search, Gear, Bell, Envelope, Trash, Plus, Home, Star }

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
                    (0.48..=0.72).contains(&lc) || (dx >= 0.18 && dy >= 0.18 && (dx - dy).abs() <= 0.16 && dx <= 0.98 && dy <= 0.98)
                }
                IconKind::Gear => {
                    let dist = (dx * dx + dy * dy).sqrt();
                    let tooth = 0.78 + 0.22 * (8.0 * dy.atan2(dx)).cos();
                    dist <= tooth && dist >= 0.34
                }
                IconKind::Bell => {
                    let dome = dy >= -0.85 && dy <= 0.45 && dx.abs() <= 0.55 + 0.30 * ((dy + 0.85) / 1.30).powi(2);
                    let rim = dy >= 0.40 && dy <= 0.58 && dx.abs() <= 0.92;
                    let clapper = (dx * dx + (dy - 0.75).powi(2)).sqrt() <= 0.20;
                    dome || rim || clapper
                }
                IconKind::Envelope => {
                    let b = dx.abs() <= 0.92 && dy.abs() <= 0.65;
                    (b && (dx.abs() >= 0.76 || dy.abs() >= 0.50)) || (b && dy <= 0.10 && (dy - (dx.abs() * 0.68 - 0.55)).abs() <= 0.12)
                }
                IconKind::Trash => {
                    let lid = dy >= -0.85 && dy <= -0.68 && dx.abs() <= 0.85;
                    let handle = dy >= -1.00 && dy <= -0.85 && dx.abs() <= 0.32;
                    let body = dy >= -0.60 && dy <= 0.88 && dx.abs() <= 0.68;
                    lid || handle || (body && (dx.abs() >= 0.52 || dy >= 0.72 || dx.abs() <= 0.08 || (dx.abs() - 0.30).abs() <= 0.07))
                }
                IconKind::Plus => (dx.abs() <= 0.18 && dy.abs() <= 0.85) || (dy.abs() <= 0.18 && dx.abs() <= 0.85),
                IconKind::Home => {
                    let roof = dy >= -0.92 && dy <= -0.05 && dx.abs() <= (dy + 0.98) * 1.15;
                    let wall = dy >= -0.05 && dy <= 0.85 && dx.abs() <= 0.72;
                    let door = dy >= 0.25 && dy <= 0.85 && dx.abs() <= 0.22;
                    roof || (wall && !door)
                }
                IconKind::Star => {
                    let dist = (dx * dx + dy * dy).sqrt();
                    dist <= 0.62 + 0.36 * (5.0 * (dy.atan2(dx) + std::f32::consts::FRAC_PI_2)).cos()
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
    for row in 0..6 { fill_rect(&mut rgb, 26, 92 + row * 48, 130 + (row % 3) * 18, 14, bar2); }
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

fn edge_dist(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let dx = if px < b[0] { b[0] - px } else if px > b[2] { px - b[2] } else { 0.0 };
    let dy = if py < b[1] { b[1] - py } else if py > b[3] { py - b[3] } else { 0.0 };
    (dx * dx + dy * dy).sqrt()
}

fn median(mut xs: Vec<f32>) -> f32 {
    if xs.is_empty() { return 0.0; }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() { return 0.5; }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { wins += 1.0; } else if p == n { wins += 0.5; }
        }
    }
    (wins / (pos.len() as f64 * neg.len() as f64)) as f32
}

fn run_pass0_visits(model: &Arc<MiniModel>, feats: &[f32], n_tok: usize, prompt: &str) -> Result<Vec<AttnVisitMass>> {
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

fn project_img(model: &Arc<MiniModel>, img: &RgbImage) -> Result<(Vec<f32>, (usize, usize), usize, usize, usize)> {
    let geom = model.vision_geometry()?;
    let (w, h) = img.dimensions();
    let raster = Raster { width: w as usize, height: h as usize, pixels: Pixels::Rgb8(img.as_raw()) };
    let toks = preprocess(geom, raster).map_err(|e| anyhow!("{e}"))?;
    let grid = toks.grid;
    let mut projs = model.project_images(std::slice::from_ref(&toks))?;
    let feats = projs.pop().ok_or_else(|| anyhow!("empty proj"))?.values;
    Ok((feats, grid, w as usize, h as usize, geom.tile()))
}

fn extract_48_lag1_deltas(visits: &[AttnVisitMass], neut: &[AttnVisitMass]) -> Result<Vec<Vec<f32>>> {
    let mut out = vec![Vec::new(); N_HEADS_TOTAL];
    for (v, nv) in visits.iter().zip(neut) {
        let base = match v.layer {
            5 => 0,
            11 => 16,
            17 => 32,
            _ => continue,
        };
        for h in 0..16 {
            let d = neutral_subtract_map(&v.per_head_mass[h], &nv.per_head_mass[h])?;
            out[base + h] = shift_causal_lag_1(&d);
        }
    }
    Ok(out)
}

fn head_name(idx: usize) -> String {
    let (ly, h) = match idx / 16 {
        0 => (5, idx % 16),
        1 => (11, idx % 16),
        _ => (17, idx % 16),
    };
    format!("L{ly:02}_h{h:02}")
}

struct Sample {
    group_id: usize, // screen idx (0..7 for Real7) or pair idx (0..6 for IconOnly)
    pair_key: usize, // for IconOnly 2-way swap tracking (0..12)
    swap_i: usize,
    name: String,
    cat: String,
    bbox: [f32; 4],
    grid: (usize, usize),
    iw: usize,
    ih: usize,
    tile_px: usize,
    orig_w: f32,
    orig_h: f32,
    heads48: Vec<Vec<f32>>, // [48][n_tok] lag-1 neutral-subtracted
}

struct AbsSample {
    group_id: usize,
    heads48: Vec<Vec<f32>>,
}

fn eval_subset_on_samples(samples: &[&Sample], head_idxs: &[usize]) -> (usize, f32, Vec<f32>) {
    let mut hits = 0usize;
    let mut ctrs = Vec::with_capacity(samples.len());
    let mut peaks = Vec::with_capacity(samples.len());
    let inv = 1.0 / head_idxs.len() as f32;
    for s in samples {
        let n = s.heads48[0].len();
        let mut combined = vec![0.0f32; n];
        for &hi in head_idxs {
            for i in 0..n { combined[i] += s.heads48[hi][i] * inv; }
        }
        let (u, v, pk, _) = centroid_3x3_local(&combined, s.grid, Some((s.iw, s.ih, s.tile_px)), 0.40).unwrap();
        let px = u * s.orig_w;
        let py = v * s.orig_h;
        if edge_dist(px, py, s.bbox) == 0.0 { hits += 1; }
        let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
        ctrs.push(((px - cx).powi(2) + (py - cy).powi(2)).sqrt());
        peaks.push(pk);
    }
    (hits, median(ctrs), peaks)
}

fn eval_abs_peaks(abs_samples: &[&AbsSample], head_idxs: &[usize]) -> Vec<f32> {
    let inv = 1.0 / head_idxs.len() as f32;
    let mut peaks = Vec::with_capacity(abs_samples.len());
    for s in abs_samples {
        let n = s.heads48[0].len();
        let mut combined = vec![0.0f32; n];
        for &hi in head_idxs {
            for i in 0..n { combined[i] += s.heads48[hi][i] * inv; }
        }
        let pk = combined.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        peaks.push(pk);
    }
    peaks
}

fn rank_heads_loc(samples: &[&Sample]) -> Vec<usize> {
    let mut scored: Vec<(usize, usize, f32)> = (0..N_HEADS_TOTAL)
        .map(|h| {
            let (hits, med_c, _) = eval_subset_on_samples(samples, &[h]);
            (h, hits, med_c)
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.total_cmp(&b.2)));
    scored.into_iter().map(|x| x.0).collect()
}

fn rank_heads_abs(pos: &[&Sample], neg: &[&AbsSample]) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = (0..N_HEADS_TOTAL)
        .map(|h| {
            let (_, _, pp) = eval_subset_on_samples(pos, &[h]);
            let np = eval_abs_peaks(neg, &[h]);
            (h, auroc(&pp, &np))
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().map(|x| x.0).collect()
}

fn eval_icon_swap2w(samples: &[Sample], head_idxs: &[usize]) -> (usize, usize, f32, Vec<f32>) {
    let mut hits = 0usize;
    let mut pair_ok = vec![[false; 2]; 12];
    let mut ctrs = Vec::new();
    let mut peaks = Vec::new();
    let inv = 1.0 / head_idxs.len() as f32;
    for s in samples {
        let n = s.heads48[0].len();
        let mut combined = vec![0.0f32; n];
        for &hi in head_idxs {
            for i in 0..n { combined[i] += s.heads48[hi][i] * inv; }
        }
        let (u, v, pk, _) = centroid_3x3_local(&combined, s.grid, Some((s.iw, s.ih, s.tile_px)), 0.40).unwrap();
        let px = u * s.orig_w;
        let py = v * s.orig_h;
        if edge_dist(px, py, s.bbox) == 0.0 {
            hits += 1;
            pair_ok[s.pair_key][s.swap_i] = true;
        }
        let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
        let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
        ctrs.push(((px - cx).powi(2) + (py - cy).powi(2)).sqrt());
        peaks.push(pk);
    }
    let sw2w = pair_ok.iter().filter(|p| p[0] && p[1]).count();
    (hits, sw2w, median(ctrs), peaks)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/liora/self.pile".into()));
    let manifest_path = PathBuf::from(arg(&args, "--manifest").unwrap_or_else(|| "/home/liora/lanes/ui-real-app-eval-20261215/manifest.json".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into()))
        .ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let base_dir = manifest_path.parent().unwrap().to_path_buf();

    // 1. Collect all 48 head maps on Real7 (N = 75 present + 28 absent)
    let mut real_pos: Vec<Sample> = Vec::new();
    let mut real_abs: Vec<AbsSample> = Vec::new();
    for (si, scr) in manifest.screens.iter().enumerate() {
        let orig = image::open(base_dir.join(&scr.file))?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (img1280, _, _) = aspect_resize_rgb(&orig, 1280);
        let (feats, grid, iw, ih, tile_px) = project_img(&model, &img1280)?;
        let n_tok = grid.0 * grid.1;
        let neut = run_pass0_visits(&model, &feats, n_tok, neutral)?;

        for tgt in &scr.targets {
            let prompt = format!("Locate {} on this screen.", tgt.cue);
            let visits = run_pass0_visits(&model, &feats, n_tok, &prompt)?;
            let heads48 = extract_48_lag1_deltas(&visits, &neut)?;
            real_pos.push(Sample {
                group_id: si,
                pair_key: 0,
                swap_i: 0,
                name: format!("{}/{}", scr.id, tgt.name),
                cat: tgt.cat.clone(),
                bbox: tgt.bbox,
                grid,
                iw,
                ih,
                tile_px,
                orig_w: ow as f32,
                orig_h: oh as f32,
                heads48,
            });
        }
        for ab in &scr.absent {
            let prompt = format!("Locate {} on this screen.", ab.cue);
            let visits = run_pass0_visits(&model, &feats, n_tok, &prompt)?;
            let heads48 = extract_48_lag1_deltas(&visits, &neut)?;
            real_abs.push(AbsSample { group_id: si, heads48 });
        }
    }

    // 2. Collect all 48 head maps on IconOnly (N = 24 paired swaps + 12 absent)
    let icon_slots: [(Rect, Rect); 6] = [
        (Rect { x: 278, y: 200, w: 54, h: 54 }, Rect { x: 1160, y: 620, w: 54, h: 54 }),
        (Rect { x: 1160, y: 6, w: 50, h: 48 }, Rect { x: 278, y: 620, w: 54, h: 54 }),
        (Rect { x: 840, y: 200, w: 54, h: 54 }, Rect { x: 64, y: 540, w: 54, h: 54 }),
        (Rect { x: 984, y: 280, w: 54, h: 54 }, Rect { x: 278, y: 410, w: 54, h: 54 }),
        (Rect { x: 840, y: 620, w: 54, h: 54 }, Rect { x: 64, y: 6, w: 50, h: 48 }),
        (Rect { x: 984, y: 580, w: 54, h: 54 }, Rect { x: 840, y: 410, w: 54, h: 54 }),
    ];
    let icon_pairs: [(IconKind, &str, IconKind, &str, &str); 6] = [
        (IconKind::Search, "the magnifying glass search icon", IconKind::Gear, "the gear settings icon", "the notification bell icon"),
        (IconKind::Bell, "the notification bell icon", IconKind::Envelope, "the mail envelope icon", "the trash can delete icon"),
        (IconKind::Trash, "the trash can delete icon", IconKind::Plus, "the plus add icon", "the star favorite icon"),
        (IconKind::Home, "the house home icon", IconKind::Star, "the star favorite icon", "the magnifying glass search icon"),
        (IconKind::Search, "the magnifying glass search icon", IconKind::Trash, "the trash can delete icon", "the house home icon"),
        (IconKind::Envelope, "the mail envelope icon", IconKind::Gear, "the gear settings icon", "the plus add icon"),
    ];
    let mut icon_pos: Vec<Sample> = Vec::new();
    let mut icon_abs: Vec<AbsSample> = Vec::new();
    for (idx, &(ia, cue_a, ib, cue_b, abs_c)) in icon_pairs.iter().enumerate() {
        let (rl, rr) = icon_slots[idx];
        let mut ab_raw = render_desktop_shell(idx);
        draw_icon_button(&mut ab_raw, rl, ia);
        draw_icon_button(&mut ab_raw, rr, ib);
        let mut ba_raw = render_desktop_shell(idx);
        draw_icon_button(&mut ba_raw, rl, ib);
        draw_icon_button(&mut ba_raw, rr, ia);
        for (swap_i, raw) in [ab_raw, ba_raw].into_iter().enumerate() {
            let full_img = RgbImage::from_raw(SCR_W as u32, SCR_H as u32, raw).unwrap();
            let img960 = image::imageops::resize(&full_img, 960, 560, FilterType::CatmullRom);
            let (feats, grid, iw, ih, tile_px) = project_img(&model, &img960)?;
            let n_tok = grid.0 * grid.1;
            let neut = run_pass0_visits(&model, &feats, n_tok, neutral)?;
            let target_list = if swap_i == 0 {
                [(cue_a, rl, idx * 2), (cue_b, rr, idx * 2 + 1)]
            } else {
                [(cue_a, rr, idx * 2), (cue_b, rl, idx * 2 + 1)]
            };
            for (cue, rect, pair_key) in target_list {
                let prompt = format!("Locate {cue} on this screen.");
                let visits = run_pass0_visits(&model, &feats, n_tok, &prompt)?;
                let heads48 = extract_48_lag1_deltas(&visits, &neut)?;
                icon_pos.push(Sample {
                    group_id: idx,
                    pair_key,
                    swap_i,
                    name: format!("pair{idx}_{swap_i}_{cue}"),
                    cat: "IconOnly".into(),
                    bbox: rect.bbox(),
                    grid,
                    iw,
                    ih,
                    tile_px,
                    orig_w: SCR_W as f32,
                    orig_h: SCR_H as f32,
                    heads48,
                });
            }
            let prompt_abs = format!("Locate {abs_c} on this screen.");
            let visits = run_pass0_visits(&model, &feats, n_tok, &prompt_abs)?;
            let heads48 = extract_48_lag1_deltas(&visits, &neut)?;
            icon_abs.push(AbsSample { group_id: idx, heads48 });
        }
    }

    let rp_refs: Vec<&Sample> = real_pos.iter().collect();
    let ra_refs: Vec<&AbsSample> = real_abs.iter().collect();
    let ip_refs: Vec<&Sample> = icon_pos.iter().collect();
    let ia_refs: Vec<&AbsSample> = icon_abs.iter().collect();

    println!("\n============================================================================================");
    println!("1. UNIFORM LAYER BASELINES (16 heads each, lag-1 neutral-subtracted, zero extra FLOPs)");
    println!("============================================================================================");
    let l5_all: Vec<usize> = (0..16).collect();
    let l11_all: Vec<usize> = (16..32).collect();
    let l17_all: Vec<usize> = (32..48).collect();
    let all48: Vec<usize> = (0..48).collect();
    for (lbl, idxs) in [("L05_mean(16)", &l5_all), ("L11_mean(16) [landed]", &l11_all), ("L17_mean(16)", &l17_all), ("All48_mean(48)", &all48)] {
        let (rh, rmed, rpp) = eval_subset_on_samples(&rp_refs, idxs);
        let rnp = eval_abs_peaks(&ra_refs, idxs);
        let (ih, isw, imed, ipp) = eval_icon_swap2w(&icon_pos, idxs);
        let inp = eval_abs_peaks(&ia_refs, idxs);
        println!(
            "  {:<22} | Real7: {:2}/75 ({:5.1}%) Med={:5.1}px AbsAUC={:.4} | IconOnly: {:2}/24 ({:5.1}%) Sw2W={:2}/12 Med={:5.1}px AbsAUC={:.4}",
            lbl, rh, 100.0 * rh as f32 / 75.0, rmed, auroc(&rpp, &rnp), ih, 100.0 * ih as f32 / 24.0, isw, imed, auroc(&ipp, &inp)
        );
    }

    println!("\n============================================================================================");
    println!("2. SINGLE-HEAD MAP (Top-12 on Real7 & Top-10 on IconOnly, out of 48 heads)");
    println!("============================================================================================");
    let mut r_single: Vec<(usize, usize, f32, f32)> = (0..N_HEADS_TOTAL)
        .map(|h| {
            let (hits, med, pp) = eval_subset_on_samples(&rp_refs, &[h]);
            let np = eval_abs_peaks(&ra_refs, &[h]);
            (h, hits, med, auroc(&pp, &np))
        })
        .collect();
    r_single.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.total_cmp(&b.2)));
    println!("  --- Top-12 Single Heads on Real7 (N=75) ---");
    for &(h, hits, med, auc) in r_single.iter().take(12) {
        let (ih, isw, imed, _) = eval_icon_swap2w(&icon_pos, &[h]);
        println!("    {} | Real7: {:2}/75 ({:5.1}%) Med={:5.1}px AbsAUC={:.4} | IconOnly: {:2}/24 ({:5.1}%) Sw2W={:2}/12 Med={:5.1}px",
            head_name(h), hits, 100.0 * hits as f32 / 75.0, med, auc, ih, 100.0 * ih as f32 / 24.0, isw, imed);
    }
    println!("  --- Bottom-4 Single Heads on Real7 (N=75) ---");
    for &(h, hits, med, auc) in r_single.iter().rev().take(4) {
        println!("    {} | Real7: {:2}/75 ({:5.1}%) Med={:5.1}px AbsAUC={:.4}", head_name(h), hits, 100.0 * hits as f32 / 75.0, med, auc);
    }
    let mut i_single: Vec<(usize, usize, usize, f32, f32)> = (0..N_HEADS_TOTAL)
        .map(|h| {
            let (hits, sw2, med, pp) = eval_icon_swap2w(&icon_pos, &[h]);
            let np = eval_abs_peaks(&ia_refs, &[h]);
            (h, hits, sw2, med, auroc(&pp, &np))
        })
        .collect();
    i_single.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.3.total_cmp(&b.3)));
    println!("  --- Top-10 Single Heads on IconOnly (N=24) ---");
    for &(h, hits, sw2, med, auc) in i_single.iter().take(10) {
        let (rh, rmed, _) = eval_subset_on_samples(&rp_refs, &[h]);
        println!("    {} | IconOnly: {:2}/24 ({:5.1}%) Sw2W={:2}/12 Med={:5.1}px AbsAUC={:.4} | Real7: {:2}/75 ({:5.1}%) Med={:5.1}px",
            head_name(h), hits, 100.0 * hits as f32 / 24.0, sw2, med, auc, rh, 100.0 * rh as f32 / 75.0, rmed);
    }

    println!("\n============================================================================================");
    println!("3. STRICT 6-FOLD GROUPED LOSO (01+02 light/dark GORBIE dropdown held out TOGETHER per Sol fd726c7b)");
    println!("============================================================================================");
    let fold_groups: [&[usize]; 6] = [&[0, 1], &[2], &[3], &[4], &[5], &[6]];
    let mut best_k_g = (0usize, 0usize);
    for k in [1usize, 2, 3, 4, 6, 8, 12, 16] {
        let mut tot_hits = 0usize;
        let mut all_ctrs = Vec::new();
        let mut all_pos_pk = Vec::new();
        let mut all_neg_pk = Vec::new();
        let mut per_scr_delta = Vec::new();
        for &held_slice in &fold_groups {
            let tr_p: Vec<&Sample> = real_pos.iter().filter(|s| !held_slice.contains(&s.group_id)).collect();
            let te_p: Vec<&Sample> = real_pos.iter().filter(|s| held_slice.contains(&s.group_id)).collect();
            let tr_a: Vec<&AbsSample> = real_abs.iter().filter(|s| !held_slice.contains(&s.group_id)).collect();
            let te_a: Vec<&AbsSample> = real_abs.iter().filter(|s| held_slice.contains(&s.group_id)).collect();

            let loc_rank = rank_heads_loc(&tr_p);
            let abs_rank = rank_heads_abs(&tr_p, &tr_a);
            let sel_loc = &loc_rank[..k];
            let sel_abs = &abs_rank[..k];

            let (h_te, _, _) = eval_subset_on_samples(&te_p, sel_loc);
            let (h_base, _, _) = eval_subset_on_samples(&te_p, &l11_all);
            tot_hits += h_te;
            per_scr_delta.push(format!("{:?}:{:+}", held_slice, h_te as isize - h_base as isize));
            let inv = 1.0 / k as f32;
            for s in &te_p {
                let n = s.heads48[0].len();
                let mut comb = vec![0.0f32; n];
                for &hi in sel_loc { for i in 0..n { comb[i] += s.heads48[hi][i] * inv; } }
                let (u, v, _, _) = centroid_3x3_local(&comb, s.grid, Some((s.iw, s.ih, s.tile_px)), 0.40)?;
                let cx = 0.5 * (s.bbox[0] + s.bbox[2]);
                let cy = 0.5 * (s.bbox[1] + s.bbox[3]);
                all_ctrs.push(((u * s.orig_w - cx).powi(2) + (v * s.orig_h - cy).powi(2)).sqrt());
            }
            let (_, _, pp) = eval_subset_on_samples(&te_p, sel_abs);
            let np = eval_abs_peaks(&te_a, sel_abs);
            all_pos_pk.extend(pp);
            all_neg_pk.extend(np);
        }
        if tot_hits > best_k_g.1 { best_k_g = (k, tot_hits); }
        println!(
            "  GrpLOSO Top-{:2} | Held-Out: {:2}/75 ({:5.1}%) MedCtr={:5.1}px | AbsAUC={:.4} | ΔvsL11: {}",
            k, tot_hits, 100.0 * tot_hits as f32 / 75.0, median(all_ctrs), auroc(&all_pos_pk, &all_neg_pk), per_scr_delta.join(" ")
        );
    }
    let _ = best_k_g;

    println!("\n============================================================================================");
    println!("4. ZERO-SHOT TRANSFER (Real7 Top-K -> IconOnly, ZERO icon labels) & 6-FOLD LOPO ON IconOnly");
    println!("============================================================================================");
    let real_full_rank = rank_heads_loc(&rp_refs);
    for k in [1usize, 2, 3, 4, 6, 8, 12] {
        let sel = &real_full_rank[..k];
        let (ih, isw, imed, ipp) = eval_icon_swap2w(&icon_pos, sel);
        let inp = eval_abs_peaks(&ia_refs, sel);
        // 6-fold Leave-One-Pair-Out on IconOnly
        let mut lopo_hits = 0usize;
        let mut lopo_pair = vec![[false; 2]; 12];
        for held_g in 0..6 {
            let tr_i: Vec<&Sample> = icon_pos.iter().filter(|s| s.group_id != held_g).collect();
            let te_i: Vec<&Sample> = icon_pos.iter().filter(|s| s.group_id == held_g).collect();
            let rk = rank_heads_loc(&tr_i);
            let sl = &rk[..k];
            let inv = 1.0 / k as f32;
            for s in te_i {
                let n = s.heads48[0].len();
                let mut comb = vec![0.0f32; n];
                for &hi in sl { for i in 0..n { comb[i] += s.heads48[hi][i] * inv; } }
                let (u, v, _, _) = centroid_3x3_local(&comb, s.grid, Some((s.iw, s.ih, s.tile_px)), 0.40)?;
                if edge_dist(u * s.orig_w, v * s.orig_h, s.bbox) == 0.0 {
                    lopo_hits += 1;
                    lopo_pair[s.pair_key][s.swap_i] = true;
                }
            }
        }
        let lopo_sw = lopo_pair.iter().filter(|p| p[0] && p[1]).count();
        println!(
            "  Top-{:2} | Zero-Shot Real7->IconOnly: {:2}/24 ({:5.1}%) Sw2W={:2}/12 Med={:5.1}px AbsAUC={:.4} | 6-Fold LOPO IconOnly: {:2}/24 ({:5.1}%) Sw2W={:2}/12",
            k, ih, 100.0 * ih as f32 / 24.0, isw, imed, auroc(&ipp, &inp), lopo_hits, 100.0 * lopo_hits as f32 / 24.0, lopo_sw
        );
    }

    println!("\n============================================================================================");
    println!("5. BLANK UNLABELED INPUT AUDIT (04_erlkonig_macos_dialog): WHICH OF 48 HEADS HIT THE BOX?");
    println!("============================================================================================");
    for s in real_pos.iter().filter(|s| s.name.contains("04_erlkonig_macos_dialog") && s.cat == "Input") {
        let mut hitters = Vec::new();
        for h in 0..N_HEADS_TOTAL {
            let (u, v, _, _) = centroid_3x3_local(&s.heads48[h], s.grid, Some((s.iw, s.ih, s.tile_px)), 0.40)?;
            if edge_dist(u * s.orig_w, v * s.orig_h, s.bbox) == 0.0 {
                hitters.push(head_name(h));
            }
        }
        println!("  {} -> {}/48 heads hit box: {:?}", s.name, hitters.len(), hitters);
    }

    println!("\nUI_HEAD_DISSECTION_OK");
    Ok(())
}
