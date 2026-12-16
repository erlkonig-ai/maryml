//! Part 2: Full-Depth Loop Pass (p0/p1/p2/p3 + Post) Ablation for Unlabeled Monochrome Icons
//! (`IconOnly`) and Relational Blank Inputs (`04_erlkonig_macos_dialog`) on Frozen Inkling 2 Mini
//! (Goal `63ce11db`).
//!
//! Strictly non-sampling (0 generated tokens, 0 extra weights, zero live screen/input control).
//! Uses `MiniModel::open` + `probe_image_attention` to test whether Inkling 2 Mini's recurrent
//! loop depth (`pass 1, 2, 3` + post-core layers) resolves the two remaining Pass-0 semantic limits:
//!   (A) `IconOnly`: 24 paired position-swap `54x54` unlabeled monochrome icons + 12 absent negatives,
//!   (B) Relational blank inputs (`Input_ApiToken`, `Input_ProjUrl` on `04_erlkonig_macos_dialog`,
//!       plus `Link_Saved` on `06_browser_feed_composer`),
//! comparing neutral-subtracted `lag = 0` vs `lag = 1` across every `(layer, pass)` visit.

use std::collections::BTreeMap;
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
use triblespace::prelude::Id;

const SCR_W: usize = 1280;
const SCR_H: usize = 720;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

#[derive(Clone, Copy, Debug)]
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
    let x1 = (x0 + w).min(SCR_W);
    let y1 = (y0 + h).min(SCR_H);
    for y in y0..y1 {
        for x in x0..x1 {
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

#[derive(Clone, Copy, Debug)]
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
                    let ring = (0.48..=0.72).contains(&lc);
                    let handle = dx >= 0.18 && dy >= 0.18 && (dx - dy).abs() <= 0.16 && dx <= 0.98 && dy <= 0.98;
                    ring || handle
                }
                IconKind::Gear => {
                    let dist = (dx * dx + dy * dy).sqrt();
                    let ang = dy.atan2(dx);
                    let tooth = 0.78 + 0.22 * (8.0 * ang).cos();
                    dist <= tooth && dist >= 0.34
                }
                IconKind::Bell => {
                    let dome = dy >= -0.85 && dy <= 0.45 && dx.abs() <= 0.55 + 0.30 * ((dy + 0.85) / 1.30).powi(2);
                    let rim = dy >= 0.40 && dy <= 0.58 && dx.abs() <= 0.92;
                    let clapper = (dx * dx + (dy - 0.75).powi(2)).sqrt() <= 0.20;
                    dome || rim || clapper
                }
                IconKind::Envelope => {
                    let box_b = dx.abs() <= 0.92 && dy.abs() <= 0.65;
                    let border = box_b && (dx.abs() >= 0.76 || dy.abs() >= 0.50);
                    let flap = box_b && dy <= 0.10 && (dy - (dx.abs() * 0.68 - 0.55)).abs() <= 0.12;
                    border || flap
                }
                IconKind::Trash => {
                    let lid = dy >= -0.85 && dy <= -0.68 && dx.abs() <= 0.85;
                    let handle = dy >= -1.00 && dy <= -0.85 && dx.abs() <= 0.32;
                    let body = dy >= -0.60 && dy <= 0.88 && dx.abs() <= 0.68;
                    let stripe = body && (dx.abs() >= 0.52 || dy >= 0.72 || dx.abs() <= 0.08 || (dx.abs() - 0.30).abs() <= 0.07);
                    lid || handle || stripe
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
                    let ang = dy.atan2(dx) + std::f32::consts::FRAC_PI_2;
                    let r_star = 0.62 + 0.36 * (5.0 * ang).cos();
                    dist <= r_star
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

fn run_all_visits(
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

    model.probe_image_attention(&ids, feats, key_start..key_end, q_start..q_end)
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

fn point_from_delta(
    delta: &[f32],
    grid: (usize, usize),
    img_w: usize,
    img_h: usize,
    tile_px: usize,
    orig_w: f32,
    orig_h: f32,
    lag1: bool,
) -> Result<(f32, f32, f32)> {
    let m = if lag1 { shift_causal_lag_1(delta) } else { delta.to_vec() };
    let (u, v, peak, _) = centroid_3x3_local(&m, grid, Some((img_w, img_h, tile_px)), 0.40)?;
    Ok((u * orig_w, v * orig_h, peak))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/liora/self.pile".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into()))
        .ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open(&pile, handle, root).context("MiniModel::open full")?);
    println!("MINI_FULL_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";

    // ========================================================================
    // BENCH A: IconOnly (6 swapped pairs = 12 screens, 24 present + 12 absent)
    // ========================================================================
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

    // Map key: (arm_name) -> (hits, near20, pair_flags [pair_idx][2], ctrs, dxs, dys, pos_peaks, neg_peaks)
    #[derive(Default)]
    struct ArmStats {
        hits: usize,
        near20: usize,
        pair_hits: Vec<[bool; 2]>, // 12 pairs (6 cases x 2 cues)
        ctrs: Vec<f32>,
        dxs: Vec<f32>,
        dys: Vec<f32>,
        pos_peaks: Vec<f32>,
        neg_peaks: Vec<f32>,
    }
    let mut stats: BTreeMap<String, ArmStats> = BTreeMap::new();
    let mut visit_labels: Vec<(usize, usize)> = Vec::new();
    let mut call_ms_sum = 0.0f64;
    let mut call_cnt = 0usize;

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
            let neut_visits = run_all_visits(&model, &feats, n_tok, neutral)?;
            if visit_labels.is_empty() {
                visit_labels = neut_visits.iter().map(|v| (v.layer, v.pass)).collect();
                println!("FULL_MODEL_VISITS (count={}): {:?}", visit_labels.len(), visit_labels);
                let _ = std::io::stdout().flush();
            }

            let target_list = if swap_i == 0 {
                [(cue_a, rl, idx * 2), (cue_b, rr, idx * 2 + 1)]
            } else {
                [(cue_a, rr, idx * 2), (cue_b, rl, idx * 2 + 1)]
            };

            for (cue, rect, pair_id) in target_list {
                let prompt = format!("Locate {cue} on this screen.");
                let tc = Instant::now();
                let visits = run_all_visits(&model, &feats, n_tok, &prompt)?;
                call_ms_sum += tc.elapsed().as_secs_f64() * 1e3;
                call_cnt += 1;

                let deltas: Vec<Vec<f32>> = visits
                    .iter()
                    .zip(&neut_visits)
                    .map(|(v, nv)| neutral_subtract_map(&v.mean_head_mass, &nv.mean_head_mass))
                    .collect::<Result<Vec<_>>>()?;

                let bbox = rect.bbox();
                let (tcx, tcy) = rect.center();

                // Evaluate every individual (layer, pass) at lag=0 and lag=1
                for (vi, (ly, ps)) in visit_labels.iter().enumerate() {
                    for lag1 in [false, true] {
                        let key = format!("L{ly:02}_p{ps}_lag{}", if lag1 { 1 } else { 0 });
                        let (px, py, pk) = point_from_delta(&deltas[vi], grid, iw, ih, tile_px, SCR_W as f32, SCR_H as f32, lag1)?;
                        let ed = edge_dist(px, py, bbox);
                        let st = stats.entry(key).or_default();
                        if st.pair_hits.len() <= pair_id { st.pair_hits.resize(12, [false; 2]); }
                        if ed == 0.0 { st.hits += 1; st.pair_hits[pair_id][swap_i] = true; }
                        if ed <= 20.0 { st.near20 += 1; }
                        let dx = px - tcx;
                        let dy = py - tcy;
                        st.ctrs.push((dx * dx + dy * dy).sqrt());
                        if ed <= 80.0 { st.dxs.push(dx); st.dys.push(dy); }
                        st.pos_peaks.push(pk);
                    }
                }

                // Evaluate per-pass averages (lag=0 and lag=1 for passes 0..=3)
                for p_num in 0..=3usize {
                    let idxs: Vec<usize> = visit_labels.iter().enumerate().filter(|(_, (_, p))| *p == p_num).map(|(i, _)| i).collect();
                    if idxs.is_empty() { continue; }
                    for lag1 in [false, true] {
                        let mut avg = vec![0.0f32; n_tok];
                        for &vi in &idxs {
                            let m = if lag1 { shift_causal_lag_1(&deltas[vi]) } else { deltas[vi].clone() };
                            for j in 0..n_tok { avg[j] += m[j] / idxs.len() as f32; }
                        }
                        let (px, py, pk) = point_from_delta(&avg, grid, iw, ih, tile_px, SCR_W as f32, SCR_H as f32, false)?;
                        let ed = edge_dist(px, py, bbox);
                        let key = format!("AVG_p{p_num}_lag{}", if lag1 { 1 } else { 0 });
                        let st = stats.entry(key).or_default();
                        if st.pair_hits.len() <= pair_id { st.pair_hits.resize(12, [false; 2]); }
                        if ed == 0.0 { st.hits += 1; st.pair_hits[pair_id][swap_i] = true; }
                        if ed <= 20.0 { st.near20 += 1; }
                        let dx = px - tcx;
                        let dy = py - tcy;
                        st.ctrs.push((dx * dx + dy * dy).sqrt());
                        if ed <= 80.0 { st.dxs.push(dx); st.dys.push(dy); }
                        st.pos_peaks.push(pk);
                    }
                }
            }

            // Absent cue for this screen
            let abs_prompt = format!("Locate {abs_c} on this screen.");
            let visits = run_all_visits(&model, &feats, n_tok, &abs_prompt)?;
            let deltas: Vec<Vec<f32>> = visits
                .iter()
                .zip(&neut_visits)
                .map(|(v, nv)| neutral_subtract_map(&v.mean_head_mass, &nv.mean_head_mass))
                .collect::<Result<Vec<_>>>()?;
            for (vi, (ly, ps)) in visit_labels.iter().enumerate() {
                for lag1 in [false, true] {
                    let key = format!("L{ly:02}_p{ps}_lag{}", if lag1 { 1 } else { 0 });
                    let (_, _, pk) = point_from_delta(&deltas[vi], grid, iw, ih, tile_px, SCR_W as f32, SCR_H as f32, lag1)?;
                    stats.entry(key).or_default().neg_peaks.push(pk);
                }
            }
            for p_num in 0..=3usize {
                let idxs: Vec<usize> = visit_labels.iter().enumerate().filter(|(_, (_, p))| *p == p_num).map(|(i, _)| i).collect();
                if idxs.is_empty() { continue; }
                for lag1 in [false, true] {
                    let mut avg = vec![0.0f32; n_tok];
                    for &vi in &idxs {
                        let m = if lag1 { shift_causal_lag_1(&deltas[vi]) } else { deltas[vi].clone() };
                        for j in 0..n_tok { avg[j] += m[j] / idxs.len() as f32; }
                    }
                    let (_, _, pk) = point_from_delta(&avg, grid, iw, ih, tile_px, SCR_W as f32, SCR_H as f32, false)?;
                    stats.entry(format!("AVG_p{p_num}_lag{}", if lag1 { 1 } else { 0 })).or_default().neg_peaks.push(pk);
                }
            }
        }
    }

    println!("\n================================================================================");
    println!("BENCH A: IconOnly (24 paired swap 54x54 monochrome icons + 12 absent, 960x560)");
    println!("Mean full-model probe latency: {:.1} ms/query", call_ms_sum / call_cnt.max(1) as f64);
    println!("================================================================================");
    println!("  Visit/Arm        | BBoxHit     | Swap2W  | Near20  | MedCtr  | Inlier(dx,dy) | AbsAUC");
    println!("  --------------------------------------------------------------------------------------");
    let mut ranked: Vec<(&String, &ArmStats)> = stats.iter().collect();
    ranked.sort_by(|a, b| b.1.hits.cmp(&a.1.hits).then(b.1.near20.cmp(&a.1.near20)));
    for (k, s) in &ranked {
        let sw = s.pair_hits.iter().filter(|p| p[0] && p[1]).count();
        println!(
            "  {:<16} | {:2}/24 ({:4.1}%) | {:2}/12   | {:2}/24   | {:6.1}px | ({:+5.1},{:+5.1}) | {:.4}",
            k, s.hits, 100.0 * s.hits as f32 / 24.0, sw, s.near20,
            median(s.ctrs.clone()), median(s.dxs.clone()), median(s.dys.clone()),
            auroc(&s.pos_peaks, &s.neg_peaks)
        );
    }

    // ========================================================================
    // BENCH B: 04_erlkonig_macos_dialog Relational Blank Inputs + Link_Saved
    // ========================================================================
    println!("\n================================================================================");
    println!("BENCH B: Relational Blank Inputs (04_erlkonig_macos_dialog) & Link_Saved (06_browser)");
    println!("================================================================================");
    let dlg = image::open("/home/liora/lanes/ui-real-app-eval-20261215/inputs/04_erlkonig_macos_dialog.png")?.to_rgb8();
    let (dw, dh) = dlg.dimensions();
    let (d_feats, d_grid, diw, dih, d_tile) = project_img(&model, &dlg)?;
    let d_neut = run_all_visits(&model, &d_feats, d_grid.0 * d_grid.1, neutral)?;

    let rel_cases: [(&str, &str, [f32; 4]); 4] = [
        ("ApiToken_orig", "Locate the API token text input field.", [31.0, 374.0, 874.0, 424.0]),
        ("ApiToken_rel", "Locate the blank dark text input box directly below the API token label.", [31.0, 374.0, 874.0, 424.0]),
        ("ProjUrl_orig", "Locate the Project URL text input field.", [31.0, 509.0, 874.0, 560.0]),
        ("ProjUrl_rel", "Locate the blank dark text input box directly below the Project URL label.", [31.0, 509.0, 874.0, 560.0]),
    ];
    for (cname, prompt, bbox) in rel_cases {
        let visits = run_all_visits(&model, &d_feats, d_grid.0 * d_grid.1, prompt)?;
        let deltas: Vec<Vec<f32>> = visits.iter().zip(&d_neut).map(|(v, nv)| neutral_subtract_map(&v.mean_head_mass, &nv.mean_head_mass)).collect::<Result<Vec<_>>>()?;
        println!("\n  TARGET {cname} bbox=[{:.0},{:.0},{:.0},{:.0}] prompt={prompt:?}", bbox[0], bbox[1], bbox[2], bbox[3]);
        for (vi, (ly, ps)) in visit_labels.iter().enumerate() {
            let (px0, py0, pk0) = point_from_delta(&deltas[vi], d_grid, diw, dih, d_tile, dw as f32, dh as f32, false)?;
            let (px1, py1, _) = point_from_delta(&deltas[vi], d_grid, diw, dih, d_tile, dw as f32, dh as f32, true)?;
            let e0 = edge_dist(px0, py0, bbox);
            let e1 = edge_dist(px1, py1, bbox);
            if e0 == 0.0 || e1 == 0.0 || *ly == 17 || *ly == 11 || *ly >= 20 {
                println!(
                    "    L{ly:02}_p{ps} | lag0=({px0:5.0},{py0:5.0}) edge={e0:5.1}px{} | lag1=({px1:5.0},{py1:5.0}) edge={e1:5.1}px{} | pk={pk0:.4}",
                    if e0 == 0.0 { " HIT!" } else { "" },
                    if e1 == 0.0 { " HIT!" } else { "" }
                );
            }
        }
    }

    let brw = image::open("/home/liora/lanes/ui-real-app-eval-20261215/inputs/06_browser_feed_composer.png")?.to_rgb8();
    let (bw, bh) = brw.dimensions();
    let (b_feats, b_grid, biw, bih, b_tile) = project_img(&model, &brw)?;
    let b_neut = run_all_visits(&model, &b_feats, b_grid.0 * b_grid.1, neutral)?;
    let saved_bbox = [52.0f32, 270.0, 150.0, 290.0];
    let saved_prompt = "Locate the Saved link in the left navigation sidebar.";
    let visits = run_all_visits(&model, &b_feats, b_grid.0 * b_grid.1, saved_prompt)?;
    let deltas: Vec<Vec<f32>> = visits.iter().zip(&b_neut).map(|(v, nv)| neutral_subtract_map(&v.mean_head_mass, &nv.mean_head_mass)).collect::<Result<Vec<_>>>()?;
    println!("\n  TARGET Link_Saved bbox=[52,270,150,290] prompt={saved_prompt:?}");
    for (vi, (ly, ps)) in visit_labels.iter().enumerate() {
        let (px0, py0, pk0) = point_from_delta(&deltas[vi], b_grid, biw, bih, b_tile, bw as f32, bh as f32, false)?;
        let (px1, py1, _) = point_from_delta(&deltas[vi], b_grid, biw, bih, b_tile, bw as f32, bh as f32, true)?;
        let e0 = edge_dist(px0, py0, saved_bbox);
        let e1 = edge_dist(px1, py1, saved_bbox);
        if e0 <= 25.0 || e1 <= 25.0 || *ly == 17 || *ly >= 20 {
            println!(
                "    L{ly:02}_p{ps} | lag0=({px0:5.0},{py0:5.0}) edge={e0:5.1}px{} | lag1=({px1:5.0},{py1:5.0}) edge={e1:5.1}px{} | pk={pk0:.4}",
                if e0 == 0.0 { " HIT!" } else { "" },
                if e1 == 0.0 { " HIT!" } else { "" }
            );
        }
    }

    println!("\nUI_PASS1_SEMANTIC_PROBE_OK");
    Ok(())
}
