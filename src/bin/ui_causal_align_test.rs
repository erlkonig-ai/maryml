//! Causal-Lag Alignment & Absent-Target Gate Generalization Test across:
//!   (1) 7 Frozen Real-App & Real-Browser Screenshots (`manifest.json`, N=75 present, 28 absent)
//!   (2) Held-Out Synthetic Dense16 16-Control Screens (`960x560` & `1280x720`, N=64 present, 32 absent)
//!
//! Strictly non-sampling (0 generated tokens, 0 extra weights, `open_pass0_only` 18/48 visits,
//! zero live input). Tests whether aligning causal Pass-0 visits `L5 p0` and `L11 p0` back by
//! 1 raster-order token (`out[i] = in[i + 1]`) before averaging with `L17 p0` generalizes
//! out-of-sample across completely independent UI regimes, and compares `L5` vs `P0(3v)` delta
//! peak for absent-target rejection.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{centroid_3x3_local, neutral_subtract_map};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::MiniModel;
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

const SCR_W: usize = 1280;
const SCR_H: usize = 720;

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

#[derive(Clone)]
struct Res {
    screen: String,
    name: String,
    cat: String,
    bbox: [f32; 4],
    pred: [f32; 2],
    hit: bool,
    near12: bool,
    edge_err: f32,
    ctr_err: f32,
    dx: f32,
    dy: f32,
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

fn fa_at_90r(pos: &[f32], neg: &[f32]) -> (f32, f32) {
    let mut sp = pos.to_vec();
    sp.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sp.len() as f64 * 0.10).floor() as usize).min(sp.len() - 1);
    let thr = sp[idx];
    let fa = neg.iter().filter(|&&n| n >= thr).count() as f32 / neg.len() as f32;
    (fa, thr)
}

/// 1D causal raster-order shift: token `i` pulls the summary mass sitting at token `i + 1`.
fn shift_seq1(m: &[f32]) -> Vec<f32> {
    let n = m.len();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = if i + 1 < n { m[i + 1] } else { m[i] };
    }
    out
}

/// Within-row column shift: `(r, c)` pulls `(r, c + 1)`; rightmost col keeps `(r, c)`.
fn shift_row1(m: &[f32], grid: (usize, usize)) -> Vec<f32> {
    let (gh, gw) = grid;
    let mut out = vec![0.0f32; gh * gw];
    for r in 0..gh {
        for c in 0..gw {
            let src_c = if c + 1 < gw { c + 1 } else { c };
            out[r * gw + c] = m[r * gw + src_c];
        }
    }
    out
}

fn mean2(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(&x, &y)| 0.5 * (x + y)).collect()
}
fn mean3(a: &[f32], b: &[f32], c: &[f32]) -> Vec<f32> {
    a.iter().zip(b).zip(c).map(|((&x, &y), &z)| (x + y + z) / 3.0).collect()
}

fn run_visits(
    model: &Arc<MiniModel>,
    feats: &[f32],
    n_tok: usize,
    prompt_text: &str,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let sys_ids = model.content_tokenizer().encode("Thinking effort level: 0", false)
        .map_err(|e| anyhow!("encode sys: {e}"))?.get_ids().to_vec();
    let q_ids = model.content_tokenizer().encode(prompt_text, false)
        .map_err(|e| anyhow!("encode q: {e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 10);
    ids.push(Marker::MessageSystem.id());
    ids.push(Marker::ContentText.id());
    ids.extend_from_slice(&sys_ids);
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentImage.id());
    let ks = ids.len();
    ids.extend(std::iter::repeat_n(img_id, n_tok));
    let ke = ids.len();
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentText.id());
    let qs = ids.len();
    ids.extend_from_slice(&q_ids);
    let qe = ids.len();
    ids.push(Marker::EndMessage.id());

    let visits = model.probe_image_attention_pass0(&ids, feats, ks..ke, qs..qe)?;
    let (mut l5, mut l11, mut l17) = (None, None, None);
    for v in visits {
        match v.layer {
            5 => l5 = Some(v.mean_head_mass),
            11 => l11 = Some(v.mean_head_mass),
            17 => l17 = Some(v.mean_head_mass),
            _ => {}
        }
    }
    Ok((
        l5.ok_or_else(|| anyhow!("missing L5"))?,
        l11.ok_or_else(|| anyhow!("missing L11"))?,
        l17.ok_or_else(|| anyhow!("missing L17"))?,
    ))
}

// --- Exact Dense16 renderer from probe 25dae810 ---
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        _ => [0; 7],
    }
}
#[derive(Clone, Copy)]
struct Rect { x: usize, y: usize, w: usize, h: usize }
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
fn draw_text_centered(rgb: &mut [u8], r: Rect, text: &str, scale: usize, col: [u8; 3]) {
    let n = text.chars().count();
    let total_w = n * 6 * scale - scale;
    let total_h = 7 * scale;
    let start_x = r.x + r.w.saturating_sub(total_w) / 2;
    let start_y = r.y + r.h.saturating_sub(total_h) / 2;
    for (ci, ch) in text.chars().enumerate() {
        let g = glyph_5x7(ch);
        let gx = start_x + ci * 6 * scale;
        for (row_i, &bits) in g.iter().enumerate() {
            for col_i in 0..5 {
                if (bits >> (4 - col_i)) & 1 == 1 {
                    fill_rect(rgb, gx + col_i * scale, start_y + row_i * scale, scale, scale, col);
                }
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
fn build_dense16_screens() -> Vec<(String, RgbImage, Vec<TargetSpec>, Vec<AbsentSpec>)> {
    let dense_slots: [Rect; 16] = [
        Rect { x: 24, y: 12, w: 112, h: 36 },
        Rect { x: 250, y: 12, w: 220, h: 36 },
        Rect { x: 960, y: 12, w: 120, h: 36 },
        Rect { x: 1110, y: 12, w: 130, h: 36 },
        Rect { x: 24, y: 90, w: 168, h: 38 },
        Rect { x: 24, y: 152, w: 168, h: 38 },
        Rect { x: 24, y: 214, w: 168, h: 38 },
        Rect { x: 24, y: 276, w: 168, h: 38 },
        Rect { x: 278, y: 205, w: 124, h: 40 },
        Rect { x: 422, y: 205, w: 124, h: 40 },
        Rect { x: 778, y: 205, w: 124, h: 40 },
        Rect { x: 278, y: 420, w: 124, h: 40 },
        Rect { x: 778, y: 632, w: 124, h: 40 },
        Rect { x: 984, y: 290, w: 116, h: 40 },
        Rect { x: 1116, y: 290, w: 116, h: 40 },
        Rect { x: 984, y: 632, w: 240, h: 40 },
    ];
    let catalog: [(&str, [u8; 3], &str); 16] = [
        ("HOME", [66, 74, 86], "the HOME button"),
        ("SEARCH", [52, 58, 68], "the SEARCH bar"),
        ("INBOX", [66, 74, 86], "the INBOX button"),
        ("POST", [34, 112, 224], "the blue POST button"),
        ("FEED", [66, 74, 86], "the FEED tab"),
        ("DRAFTS", [66, 74, 86], "the DRAFTS tab"),
        ("ALERTS", [66, 74, 86], "the ALERTS tab"),
        ("PROFILE", [66, 74, 86], "the PROFILE tab"),
        ("LIKE", [66, 74, 86], "the LIKE button"),
        ("REPLY", [66, 74, 86], "the REPLY button"),
        ("SHARE", [34, 168, 78], "the green SHARE button"),
        ("EDIT", [134, 64, 208], "the purple EDIT button"),
        ("DELETE", [214, 48, 48], "the red DELETE button"),
        ("SAVE", [34, 168, 78], "the green SAVE button"),
        ("CANCEL", [66, 74, 86], "the CANCEL button"),
        ("EXPORT", [224, 128, 28], "the orange EXPORT button"),
    ];
    let absent_pool: [&str; 8] = [
        "the PRINT button", "the UPLOAD button", "the LOGOUT button", "the BILLING tab",
        "the ARCHIVE button", "the RETRY button", "the MUTE button", "the HELP button",
    ];
    let mut out = Vec::new();
    for perm in 0..4usize {
        let mut rgb = render_desktop_shell(perm);
        let mut targets = Vec::new();
        for slot_i in 0..16 {
            let cat_i = (slot_i + perm * 4) % 16;
            let (label, bg, cue) = catalog[cat_i];
            let r = dense_slots[slot_i];
            fill_rect(&mut rgb, r.x, r.y, r.w, r.h, bg);
            stroke_rect(&mut rgb, r.x, r.y, r.w, r.h, 2, [255, 255, 255]);
            draw_text_centered(&mut rgb, r, label, 2, [255, 255, 255]);
            let cat = if bg == [66, 74, 86] || bg == [52, 58, 68] { "Mono" } else { "Color" };
            targets.push(TargetSpec {
                name: label.to_string(),
                cat: cat.to_string(),
                cue: format!("Locate {cue} on this screen."),
                bbox: [r.x as f32, r.y as f32, (r.x + r.w) as f32, (r.y + r.h) as f32],
            });
        }
        let absents: Vec<AbsentSpec> = absent_pool
            .iter()
            .map(|c| AbsentSpec { name: c.to_string(), cue: format!("Locate {c} on this screen.") })
            .collect();
        let img = RgbImage::from_raw(SCR_W as u32, SCR_H as u32, rgb).unwrap();
        out.push((format!("dense16_p{perm}"), img, targets, absents));
    }
    out
}

fn draw_rect(img: &mut RgbImage, b: [f32; 4], col: Rgb<u8>, thick: i32) {
    let (w, h) = img.dimensions();
    let x0 = (b[0].round() as i32).clamp(0, w as i32 - 1);
    let y0 = (b[1].round() as i32).clamp(0, h as i32 - 1);
    let x1 = (b[2].round() as i32).clamp(0, w as i32 - 1);
    let y1 = (b[3].round() as i32).clamp(0, h as i32 - 1);
    for t in 0..thick {
        for x in x0..=x1 {
            for y in [y0 + t, y1 - t] {
                if y >= 0 && y < h as i32 { img.put_pixel(x as u32, y as u32, col); }
            }
        }
        for y in y0..=y1 {
            for x in [x0 + t, x1 - t] {
                if x >= 0 && x < w as i32 { img.put_pixel(x as u32, y as u32, col); }
            }
        }
    }
}
fn draw_line(img: &mut RgbImage, x0: f32, y0: f32, x1: f32, y1: f32, col: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let steps = ((x1 - x0).abs().max((y1 - y0).abs()).ceil() as i32).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x0 + (x1 - x0) * t).round() as i32;
        let y = (y0 + (y1 - y0) * t).round() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (xx, yy) = (x + dx, y + dy);
                if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                    img.put_pixel(xx as u32, yy as u32, col);
                }
            }
        }
    }
}
fn draw_crosshair(img: &mut RgbImage, px: f32, py: f32, col: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let (cx, cy) = (px.round() as i32, py.round() as i32);
    for d in -10..=10 {
        for t in -1..=1 {
            let (x1, y1) = (cx + d, cy + t);
            if x1 >= 0 && x1 < w as i32 && y1 >= 0 && y1 < h as i32 { img.put_pixel(x1 as u32, y1 as u32, col); }
            let (x2, y2) = (cx + t, cy + d);
            if x2 >= 0 && x2 < w as i32 && y2 >= 0 && y2 < h as i32 { img.put_pixel(x2 as u32, y2 as u32, col); }
        }
    }
}

fn eval_suite(
    title: &str,
    model: &Arc<MiniModel>,
    screens: &[(String, RgbImage, Vec<TargetSpec>, Vec<AbsentSpec>)],
    max_side: u32,
    save_vis_dir: Option<&PathBuf>,
) -> Result<()> {
    let geom = model.vision_geometry()?;
    let tile_px = geom.tile();
    let arm_names = [
        "NSub_L17_t60",
        "NSub_P0_t60",
        "NSub_L5_seq1_t60",
        "NSub_L11_seq1_t60",
        "NSub_CausalP0_seq1_t60",
        "NSub_CausalP0_row1_t60",
        "NSub_CausalP0_seq1_t40",
        "NSub_Causal11_17_seq1_t60",
    ];
    let mut t_res: Vec<Vec<Res>> = vec![Vec::new(); arm_names.len()];
    // Absent peaks for L5, L11, L17, P0(3v), CausalP0_seq1
    let peak_names = ["Peak_L5", "Peak_L11", "Peak_L17", "Peak_P0(3v)", "Peak_CausalP0"];
    let mut pos_peaks: Vec<Vec<f32>> = vec![Vec::new(); peak_names.len()];
    let mut neg_peaks: Vec<Vec<f32>> = vec![Vec::new(); peak_names.len()];

    for (sid, orig, targets, absents) in screens {
        let (ow, oh) = orig.dimensions();
        let (resized, rw, rh) = aspect_resize_rgb(orig, max_side);
        let tok = preprocess(geom, Raster { width: rw, height: rh, pixels: Pixels::Rgb8(resized.as_raw()) })
            .map_err(|e| anyhow!("preprocess: {e}"))?;
        ensure!(geom.grid(rw, rh) == tok.grid, "grid mismatch");
        let mut projs = model.project_images(std::slice::from_ref(&tok))?;
        let feats = projs.pop().context("empty projs")?.values;
        let n_tok = tok.grid.0 * tok.grid.1;

        let (n5, n11, n17) = run_visits(model, &feats, n_tok, "Describe this screen.")?;
        let np0 = mean3(&n5, &n11, &n17);
        let mut vis = save_vis_dir.map(|_| orig.clone());

        for t in targets {
            let (c5, c11, c17) = run_visits(model, &feats, n_tok, &t.cue)?;
            let cp0 = mean3(&c5, &c11, &c17);
            let d5 = neutral_subtract_map(&c5, &n5)?;
            let d11 = neutral_subtract_map(&c11, &n11)?;
            let d17 = neutral_subtract_map(&c17, &n17)?;
            let dp0 = neutral_subtract_map(&cp0, &np0)?;

            let d5_s1 = shift_seq1(&d5);
            let d11_s1 = shift_seq1(&d11);
            let d5_r1 = shift_row1(&d5, tok.grid);
            let d11_r1 = shift_row1(&d11, tok.grid);

            let cp0_s1 = mean3(&d5_s1, &d11_s1, &d17);
            let cp0_r1 = mean3(&d5_r1, &d11_r1, &d17);
            let c11_17_s1 = mean2(&d11_s1, &d17);

            let pmaps: [&[f32]; 5] = [&d5, &d11, &d17, &dp0, &cp0_s1];
            for (pi, &pm) in pmaps.iter().enumerate() {
                pos_peaks[pi].push(pm.iter().copied().fold(0.0f32, f32::max));
            }

            let maps: [(&[f32], f32); 8] = [
                (&d17, 0.60),
                (&dp0, 0.60),
                (&d5_s1, 0.60),
                (&d11_s1, 0.60),
                (&cp0_s1, 0.60),
                (&cp0_r1, 0.60),
                (&cp0_s1, 0.40),
                (&c11_17_s1, 0.60),
            ];
            let cx = 0.5 * (t.bbox[0] + t.bbox[2]);
            let cy = 0.5 * (t.bbox[1] + t.bbox[3]);

            for (ai, &(m, thr)) in maps.iter().enumerate() {
                let (u, v, _, _) = centroid_3x3_local(m, tok.grid, Some((rw, rh, tile_px)), thr)?;
                let px = u * ow as f32;
                let py = v * oh as f32;
                let ee = edge_dist(px, py, t.bbox);
                let ce = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                let hit = ee <= 0.0;
                t_res[ai].push(Res {
                    screen: sid.clone(),
                    name: t.name.clone(),
                    cat: t.cat.clone(),
                    bbox: t.bbox,
                    pred: [px, py],
                    hit,
                    near12: ee <= 12.0,
                    edge_err: ee,
                    ctr_err: ce,
                    dx: px - cx,
                    dy: py - cy,
                });
                if ai == 4
                    && let Some(ref mut vimg) = vis
                {
                    draw_rect(vimg, t.bbox, Rgb([0, 200, 60]), 2);
                    if hit {
                        draw_crosshair(vimg, px, py, Rgb([0, 210, 255]));
                    } else {
                        draw_line(vimg, px, py, cx, cy, Rgb([255, 40, 200]));
                        draw_crosshair(vimg, px, py, Rgb([255, 40, 200]));
                    }
                }
            }
        }
        if let (Some(dir), Some(vimg)) = (save_vis_dir, vis) {
            vimg.save(dir.join(format!("pred_causal_{sid}.png")))?;
        }

        for a in absents {
            let (c5, c11, c17) = run_visits(model, &feats, n_tok, &a.cue)?;
            let cp0 = mean3(&c5, &c11, &c17);
            let d5 = neutral_subtract_map(&c5, &n5)?;
            let d11 = neutral_subtract_map(&c11, &n11)?;
            let d17 = neutral_subtract_map(&c17, &n17)?;
            let dp0 = neutral_subtract_map(&cp0, &np0)?;
            let cp0_s1 = mean3(&shift_seq1(&d5), &shift_seq1(&d11), &d17);
            let pmaps: [&[f32]; 5] = [&d5, &d11, &d17, &dp0, &cp0_s1];
            for (pi, &pm) in pmaps.iter().enumerate() {
                neg_peaks[pi].push(pm.iter().copied().fold(0.0f32, f32::max));
            }
        }
    }

    println!("\n================================================================================");
    println!("SUITE: {title} (max_side={max_side}, N_present={}, N_absent={})", t_res[0].len(), neg_peaks[0].len());
    println!("================================================================================");
    println!(
        "  {:<26} | {:>12} | {:>12} | {:>8} | {:>13}",
        "Arm", "BBoxHit", "Near12px", "MedCtr", "Inlier(dx,dy)"
    );
    println!("  {}", "-".repeat(82));
    for (ai, &name) in arm_names.iter().enumerate() {
        let rs = &t_res[ai];
        let n = rs.len();
        let h = rs.iter().filter(|r| r.hit).count();
        let nr = rs.iter().filter(|r| r.near12).count();
        let mc = median(rs.iter().map(|r| r.ctr_err).collect());
        let mdx = median(rs.iter().filter(|r| r.edge_err < 80.0).map(|r| r.dx).collect());
        let mdy = median(rs.iter().filter(|r| r.edge_err < 80.0).map(|r| r.dy).collect());
        println!(
            "  {:<26} | {:2}/{:2} ({:5.1}%) | {:2}/{:2} ({:5.1}%) | {:6.1}px | ({:+5.1},{:+5.1})",
            name, h, n, 100.0 * h as f64 / n as f64, nr, n, 100.0 * nr as f64 / n as f64, mc, mdx, mdy
        );
        let mut by_cat: BTreeMap<&str, Vec<&Res>> = BTreeMap::new();
        for r in rs { by_cat.entry(r.cat.as_str()).or_default().push(r); }
        if ai == 0 || ai == 4 || ai == 5 || ai == 6 {
            print!("    CATS:");
            for (cat, crs) in &by_cat {
                let ch = crs.iter().filter(|r| r.hit).count();
                print!("  {}={}/{}({:.0}%)", cat, ch, crs.len(), 100.0 * ch as f64 / crs.len() as f64);
            }
            println!();
        }
    }
    println!("\n  ABSENT-TARGET HOLD GATE (global threshold across all screens in suite):");
    for (pi, &pname) in peak_names.iter().enumerate() {
        let auc = auroc(&pos_peaks[pi], &neg_peaks[pi]);
        let (fa90, thr) = fa_at_90r(&pos_peaks[pi], &neg_peaks[pi]);
        println!("    {:<16}  AbsAUC={:.4}  FA@90R={:5.1}%  (thr={:.4})", pname, auc, 100.0 * fa90 as f64, thr);
    }
    if save_vis_dir.is_some() {
        println!("\n  MISSES for NSub_CausalP0_seq1_t60:");
        for r in t_res[4].iter().filter(|r| !r.hit) {
            println!(
                "    MISS {:26} {:18} [{}] pred=({:.0},{:.0}) bbox=[{:.0},{:.0},{:.0},{:.0}] edge={:.1}px ctr={:.1}px",
                r.screen, r.name, r.cat, r.pred[0], r.pred[1],
                r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3], r.edge_err, r.ctr_err
            );
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("PILE").ok()).context("pass --pile")?);
    let manifest_path = PathBuf::from(arg(&args, "--manifest").context("pass --manifest")?);
    let out_dir = PathBuf::from(arg(&args, "--out-dir").context("pass --out-dir")?);
    std::fs::create_dir_all(&out_dir)?;

    let model_col = parse_collection_handle(&arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    }))?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).context("parse root id")?;
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile_path, model_col, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1000.0);

    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let mut real_screens = Vec::new();
    for sc in manifest.screens {
        let img = image::open(&sc.file)?.to_rgb8();
        real_screens.push((sc.id, img, sc.targets, sc.absent));
    }
    let dense_screens = build_dense16_screens();

    eval_suite("REAL_APPS_AND_BROWSER (7 unmodified screens)", &model, &real_screens, 1280, Some(&out_dir))?;
    eval_suite("HELD_OUT_DENSE16_960", &model, &dense_screens, 960, None)?;
    eval_suite("HELD_OUT_DENSE16_1280", &model, &dense_screens, 1280, None)?;
    println!("\nCAUSAL_ALIGN_EVAL_OK");
    Ok(())
}
