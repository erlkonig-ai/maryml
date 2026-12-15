//! Zero-Shot Pass-0 Attention & 2-Stage Foveal UI Grounding Study on Frozen Inkling 2 Mini.
//!
//! Tests Part (1) of Goal `63ce11db` ("Remote-control faculty: see and act on a computer screen,
//! sharing the Reachy's vision and action interfaces") using ONLY frozen `MiniModel::open_pass0_only`
//! (`18/48` visits, zero extra weights, zero training, strictly zero sampled tokens, zero live input).
//!
//! Evaluates `1280x720` desktop web-app UI screens across paired Position-Swap & Cue-Swap trials in
//! three regimes (`Color+Text` buttons, `MonoText` identical grey buttons, `IconOnly` toolbar icons)
//! plus matched `AbsentButton` abstention (`Pass0_max_patch` AUROC), comparing single-stage
//! `400x240`, `640x360`, and `960x560` glances against 2-stage native-resolution foveal crops
//! (`Foveal_400+400` and `Foveal_640+400`).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::MiniModel;
use mary::models::inkling2_loop::vision_input::{Geometry, Pixels, Raster, preprocess};
use triblespace::prelude::Id;

const SCR_W: usize = 1280;
const SCR_H: usize = 720;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn encode_str(model: &MiniModel, s: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("encode {s:?}: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

// ============================================================================
// Crisp 5x7 Bitmap Font + Vector Icons + Realistic 1280x720 Desktop UI Renderer
// ============================================================================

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
    fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x as f32
            && px <= (self.x + self.w) as f32
            && py >= self.y as f32
            && py <= (self.y + self.h) as f32
    }
}

fn fill_rect(rgb: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, col: [u8; 3]) {
    let x1 = (x0 + w).min(SCR_W);
    let y1 = (y0 + h).min(SCR_H);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * SCR_W + x) * 3;
            rgb[i] = col[0];
            rgb[i + 1] = col[1];
            rgb[i + 2] = col[2];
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
                    fill_rect(
                        rgb,
                        gx + col_i * scale,
                        start_y + row_i * scale,
                        scale,
                        scale,
                        col,
                    );
                }
            }
        }
    }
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
    let set_px = |buf: &mut [u8], x: i32, y: i32| {
        if x >= 0 && x < SCR_W as i32 && y >= 0 && y < SCR_H as i32 {
            let i = (y as usize * SCR_W + x as usize) * 3;
            buf[i] = col[0];
            buf[i + 1] = col[1];
            buf[i + 2] = col[2];
        }
    };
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
                IconKind::Plus => {
                    (dx.abs() <= 0.18 && dy.abs() <= 0.85) || (dy.abs() <= 0.18 && dx.abs() <= 0.85)
                }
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
                set_px(rgb, x as i32, y as i32);
            }
        }
    }
}

/// Realistic cluttered desktop web-app backdrop (nav bar, sidebar, feed cards, neutral text bars).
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
    // Top nav bar
    fill_rect(&mut rgb, 0, 0, SCR_W, 60, nav);
    fill_rect(&mut rgb, 0, 59, SCR_W, 2, border);
    // Left sidebar
    fill_rect(&mut rgb, 0, 61, 220, SCR_H - 61, nav);
    fill_rect(&mut rgb, 219, 61, 2, SCR_H - 61, border);
    for row in 0..6 {
        fill_rect(&mut rgb, 26, 92 + row * 48, 130 + (row % 3) * 18, 14, bar2);
    }
    // Main content cards (3 stacked cards)
    for (cy, ch) in [(84, 180), (284, 195), (499, 195)] {
        fill_rect(&mut rgb, 250, cy, 680, ch, card);
        stroke_rect(&mut rgb, 250, cy, 680, ch, 2, border);
        fill_rect(&mut rgb, 278, cy + 24, 240, 16, bar1);
        fill_rect(&mut rgb, 278, cy + 54, 580, 11, bar2);
        fill_rect(&mut rgb, 278, cy + 74, 520, 11, bar2);
        fill_rect(&mut rgb, 278, cy + 94, 410, 11, bar2);
    }
    // Right widget column
    for (cy, ch) in [(84, 270), (374, 320)] {
        fill_rect(&mut rgb, 960, cy, 290, ch, card);
        stroke_rect(&mut rgb, 960, cy, 290, ch, 2, border);
        fill_rect(&mut rgb, 984, cy + 24, 160, 14, bar1);
        fill_rect(&mut rgb, 984, cy + 52, 230, 10, bar2);
        fill_rect(&mut rgb, 984, cy + 72, 195, 10, bar2);
    }
    rgb
}

fn draw_text_button(rgb: &mut [u8], r: Rect, bg: [u8; 3], fg: [u8; 3], label: &str) {
    fill_rect(rgb, r.x, r.y, r.w, r.h, bg);
    stroke_rect(rgb, r.x, r.y, r.w, r.h, 2, [255, 255, 255]);
    draw_text_centered(rgb, r, label, 2, fg);
}

fn draw_icon_button(rgb: &mut [u8], r: Rect, bg: [u8; 3], fg: [u8; 3], kind: IconKind) {
    fill_rect(rgb, r.x, r.y, r.w, r.h, bg);
    stroke_rect(rgb, r.x, r.y, r.w, r.h, 2, [180, 190, 205]);
    draw_icon(rgb, r, kind, fg);
}

// ============================================================================
// Resize & Crop Helpers + Pass-0 Attention Pointer (Matches frankenmodel_reflex)
// ============================================================================

fn resize_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = (((y as f32 + 0.5) / dh as f32) * sh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx =
                (((x as f32 + 0.5) / dw as f32) * sw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let dst = (y * dw + x) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p01 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p10 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = p00 * (1.0 - fx) + p01 * fx;
                let bot = p10 * (1.0 - fx) + p11 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn crop_rgb_1to1(src: &[u8], sw: usize, sh: usize, cx: f32, cy: f32, cw: usize, ch: usize) -> (Vec<u8>, usize, usize) {
    let x0 = ((cx - cw as f32 * 0.5).round() as isize).clamp(0, (sw - cw) as isize) as usize;
    let y0 = ((cy - ch as f32 * 0.5).round() as isize).clamp(0, (sh - ch) as isize) as usize;
    let mut out = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        let s_off = ((y0 + y) * sw + x0) * 3;
        let d_off = (y * cw) * 3;
        out[d_off..d_off + cw * 3].copy_from_slice(&src[s_off..s_off + cw * 3]);
    }
    (out, x0, y0)
}

/// `3x3` local centroid readout with configurable relative peak threshold `rel_thr`
/// (`0.25` = standard broad gaze centroid; `0.60` = tight UI button/icon centroid; `1.0` = pure argmax).
fn centroid_3x3_thr(scores: &[f32], gh: usize, gw: usize, rel_thr: f32) -> (f32, f32, f32, f32) {
    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    let mut sum_s = 0.0f32;
    for (i, &s) in scores.iter().enumerate() {
        sum_s += s;
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    let br = best_i / gw;
    let bc = best_i % gw;
    if rel_thr >= 0.999 {
        return (
            (bc as f32 + 0.5) / gw as f32,
            (br as f32 + 0.5) / gh as f32,
            best_s,
            sum_s,
        );
    }
    let thr = rel_thr * best_s.max(0.0);
    let mut wsum = 0.0f64;
    let mut usum = 0.0f64;
    let mut vsum = 0.0f64;
    for r in br.saturating_sub(1)..=(br + 1).min(gh - 1) {
        for c in bc.saturating_sub(1)..=(bc + 1).min(gw - 1) {
            let s = scores[r * gw + c];
            if s >= thr {
                let w = s.max(1e-8) as f64;
                wsum += w;
                usum += w * ((c as f64 + 0.5) / gw as f64);
                vsum += w * ((r as f64 + 0.5) / gh as f64);
            }
        }
    }
    if wsum > 0.0 {
        ((usum / wsum) as f32, (vsum / wsum) as f32, best_s, sum_s)
    } else {
        (
            (bc as f32 + 0.5) / gw as f32,
            (br as f32 + 0.5) / gh as f32,
            best_s,
            sum_s,
        )
    }
}

fn pass0_attention_map(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    rgb: &[u8],
    w: usize,
    h: usize,
    prompt_text: &str,
    l17_only: bool,
) -> Result<(Vec<f32>, usize, usize, f64)> {
    let t0 = Instant::now();
    let tok = preprocess(
        *geom,
        Raster {
            width: w,
            height: h,
            pixels: Pixels::Rgb8(rgb),
        },
    )
    .map_err(|e| anyhow::anyhow!("preprocess {w}x{h}: {e}"))?;
    let (gh, gw) = tok.grid;
    let n_tok = gh * gw;
    let mut projs = model.project_images(std::slice::from_ref(&tok))?;
    let feats = projs.pop().context("empty project_images")?.values;

    let full_ids = encode_str(model, prompt_text)?;
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_prefix.len() + n_tok + full_ids.len() + 8);
    ids.extend_from_slice(sys_prefix);
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentImage.id());
    let key_start = ids.len();
    ids.extend(std::iter::repeat_n(img_id, n_tok));
    let key_end = ids.len();
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentText.id());
    let q_start = ids.len();
    ids.extend_from_slice(&full_ids);
    let q_end = ids.len();
    ids.push(Marker::EndMessage.id());

    let visits = model.probe_image_attention_pass0(&ids, &feats, key_start..key_end, q_start..q_end)?;
    let mut avg = vec![0.0f32; n_tok];
    let mut cnt = 0usize;
    for v in &visits {
        if l17_only && v.layer != 17 {
            continue;
        }
        for (d, &s) in avg.iter_mut().zip(&v.mean_head_mass) {
            *d += s;
        }
        cnt += 1;
    }
    let inv = 1.0 / cnt.max(1) as f32;
    for x in &mut avg {
        *x *= inv;
    }
    Ok((avg, gh, gw, t0.elapsed().as_secs_f64() * 1000.0))
}

fn pass0_point_on_rgb(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    rgb: &[u8],
    w: usize,
    h: usize,
    cue_text: &str,
    rel_thr: f32,
) -> Result<(f32, f32, f32, f32, f64)> {
    let prompt = format!("Locate {cue_text} on this screen.");
    let (avg, gh, gw, ms) = pass0_attention_map(model, geom, sys_prefix, rgb, w, h, &prompt, false)?;
    let (u, v, max_patch, mass_sum) = centroid_3x3_thr(&avg, gh, gw, rel_thr);
    Ok((u, v, max_patch, mass_sum, ms))
}

fn pass0_point_neutral_sub(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    rgb: &[u8],
    w: usize,
    h: usize,
    cue_text: &str,
    neutral_map: &[f32],
    l17_only: bool,
    rel_thr: f32,
) -> Result<(f32, f32, f32, f64)> {
    let prompt = format!("Locate {cue_text} on this screen.");
    let (avg, gh, gw, ms) = pass0_attention_map(model, geom, sys_prefix, rgb, w, h, &prompt, l17_only)?;
    let delta: Vec<f32> = avg
        .iter()
        .zip(neutral_map.iter())
        .map(|(&a, &b)| (a - b).max(0.0))
        .collect();
    let (u, v, max_patch, _) = centroid_3x3_thr(&delta, gh, gw, rel_thr);
    Ok((u * SCR_W as f32, v * SCR_H as f32, max_patch, ms))
}

#[derive(Clone, Copy, Debug)]
enum Strategy {
    Single640Tight,
    Single960Broad,
    Single960Tight,
    Foveal640Tight,
    Foveal960Broad,
    Foveal960Tight,
}

impl Strategy {
    const ALL: [Self; 6] = [
        Self::Single640Tight,
        Self::Single960Broad,
        Self::Single960Tight,
        Self::Foveal640Tight,
        Self::Foveal960Broad,
        Self::Foveal960Tight,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::Single640Tight => "Single_640_t60",
            Self::Single960Broad => "Single_960_t25",
            Self::Single960Tight => "Single_960_t60",
            Self::Foveal640Tight => "Fov_640+400_t60",
            Self::Foveal960Broad => "Fov_960+400_t25",
            Self::Foveal960Tight => "Fov_960+400_t60",
        }
    }
}

fn run_strategy(
    strat: Strategy,
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    screen_rgb: &[u8],
    cue_text: &str,
) -> Result<(f32, f32, f32, f64)> {
    match strat {
        Strategy::Single640Tight => {
            let small = resize_rgb(screen_rgb, SCR_W, SCR_H, 640, 360);
            let (u, v, max_p, _, ms) =
                pass0_point_on_rgb(model, geom, sys_prefix, &small, 640, 360, cue_text, 0.60)?;
            Ok((u * SCR_W as f32, v * SCR_H as f32, max_p, ms))
        }
        Strategy::Single960Broad => {
            let small = resize_rgb(screen_rgb, SCR_W, SCR_H, 960, 560);
            let (u, v, max_p, _, ms) =
                pass0_point_on_rgb(model, geom, sys_prefix, &small, 960, 560, cue_text, 0.25)?;
            Ok((u * SCR_W as f32, v * SCR_H as f32, max_p, ms))
        }
        Strategy::Single960Tight => {
            let small = resize_rgb(screen_rgb, SCR_W, SCR_H, 960, 560);
            let (u, v, max_p, _, ms) =
                pass0_point_on_rgb(model, geom, sys_prefix, &small, 960, 560, cue_text, 0.60)?;
            Ok((u * SCR_W as f32, v * SCR_H as f32, max_p, ms))
        }
        Strategy::Foveal640Tight => {
            let small = resize_rgb(screen_rgb, SCR_W, SCR_H, 640, 360);
            let (u1, v1, max_p1, _, ms1) =
                pass0_point_on_rgb(model, geom, sys_prefix, &small, 640, 360, cue_text, 0.60)?;
            let (crop, x0, y0) =
                crop_rgb_1to1(screen_rgb, SCR_W, SCR_H, u1 * SCR_W as f32, v1 * SCR_H as f32, 400, 240);
            let (u2, v2, _max_p2, _, ms2) =
                pass0_point_on_rgb(model, geom, sys_prefix, &crop, 400, 240, cue_text, 0.60)?;
            // Keep Stage-1 global max_p1 for absent-button abstention (unconfounded by empty crop zoom)
            Ok((x0 as f32 + u2 * 400.0, y0 as f32 + v2 * 240.0, max_p1, ms1 + ms2))
        }
        Strategy::Foveal960Broad | Strategy::Foveal960Tight => {
            let thr = if matches!(strat, Strategy::Foveal960Tight) { 0.60 } else { 0.25 };
            let small = resize_rgb(screen_rgb, SCR_W, SCR_H, 960, 560);
            let (u1, v1, max_p1, _, ms1) =
                pass0_point_on_rgb(model, geom, sys_prefix, &small, 960, 560, cue_text, thr)?;
            let (crop, x0, y0) =
                crop_rgb_1to1(screen_rgb, SCR_W, SCR_H, u1 * SCR_W as f32, v1 * SCR_H as f32, 400, 240);
            let (u2, v2, _max_p2, _, ms2) =
                pass0_point_on_rgb(model, geom, sys_prefix, &crop, 400, 240, cue_text, thr)?;
            Ok((x0 as f32 + u2 * 400.0, y0 as f32 + v2 * 240.0, max_p1, ms1 + ms2))
        }
    }
}

struct PairedUiCase {
    regime: &'static str,
    screen_ab: Vec<u8>,
    screen_ba: Vec<u8>,
    rect_left: Rect,
    rect_right: Rect,
    cue_a: String,
    cue_b: String,
    absent_cue: String,
}

fn build_ui_cases() -> Vec<PairedUiCase> {
    let mut cases = Vec::new();
    let slots: [(Rect, Rect); 6] = [
        (Rect { x: 278, y: 205, w: 124, h: 42 }, Rect { x: 1090, y: 625, w: 124, h: 42 }),
        (Rect { x: 1090, y: 12, w: 124, h: 38 }, Rect { x: 278, y: 625, w: 124, h: 42 }),
        (Rect { x: 780, y: 205, w: 124, h: 42 }, Rect { x: 48, y: 540, w: 124, h: 42 }),
        (Rect { x: 984, y: 280, w: 124, h: 42 }, Rect { x: 278, y: 410, w: 124, h: 42 }),
        (Rect { x: 780, y: 625, w: 124, h: 42 }, Rect { x: 48, y: 12, w: 124, h: 38 }),
        (Rect { x: 984, y: 580, w: 124, h: 42 }, Rect { x: 780, y: 410, w: 124, h: 42 }),
    ];

    // Regime 1: Color + Text buttons (6 swapped pairs = 24 present evals)
    let color_pairs: [(&str, [u8; 3], &str, &str, [u8; 3], &str, &str); 6] = [
        ("POST", [34, 112, 224], "the blue POST button", "SAVE", [34, 168, 78], "the green SAVE button", "the red DELETE button"),
        ("DELETE", [214, 48, 48], "the red DELETE button", "SHARE", [34, 112, 224], "the blue SHARE button", "the green ACCEPT button"),
        ("ACCEPT", [34, 168, 78], "the green ACCEPT button", "DRAFT", [224, 128, 28], "the orange DRAFT button", "the purple EDIT button"),
        ("EDIT", [134, 64, 208], "the purple EDIT button", "CANCEL", [214, 48, 48], "the red CANCEL button", "the blue SEND button"),
        ("SEND", [34, 112, 224], "the blue SEND button", "EXPORT", [34, 168, 78], "the green EXPORT button", "the orange RETRY button"),
        ("RETRY", [224, 128, 28], "the orange RETRY button", "OPEN", [34, 112, 224], "the blue OPEN button", "the red CANCEL button"),
    ];
    for (idx, &(la, ca, cue_a, lb, cb, cue_b, abs_c)) in color_pairs.iter().enumerate() {
        let (rl, rr) = slots[idx];
        let mut ab = render_desktop_shell(idx);
        draw_text_button(&mut ab, rl, ca, [255, 255, 255], la);
        draw_text_button(&mut ab, rr, cb, [255, 255, 255], lb);
        let mut ba = render_desktop_shell(idx);
        draw_text_button(&mut ba, rl, cb, [255, 255, 255], lb);
        draw_text_button(&mut ba, rr, ca, [255, 255, 255], la);
        cases.push(PairedUiCase {
            regime: "Color+Text",
            screen_ab: ab,
            screen_ba: ba,
            rect_left: rl,
            rect_right: rr,
            cue_a: cue_a.into(),
            cue_b: cue_b.into(),
            absent_cue: abs_c.into(),
        });
    }

    // Regime 2: Monochrome Text-only buttons (identical grey fill, ONLY text label differs!)
    let mono_bg = [70, 78, 90];
    let mono_pairs: [(&str, &str, &str); 6] = [
        ("POST", "CANCEL", "the EXPORT button"),
        ("SAVE", "DELETE", "the SEARCH button"),
        ("SEARCH", "EXPORT", "the PROFILE button"),
        ("DRAFTS", "SETTINGS", "the REPLY button"),
        ("SHARE", "REPLY", "the DRAFTS button"),
        ("INBOX", "PROFILE", "the DELETE button"),
    ];
    for (idx, &(la, lb, abs_c)) in mono_pairs.iter().enumerate() {
        let (rl, rr) = slots[idx];
        let mut ab = render_desktop_shell(idx + 1);
        draw_text_button(&mut ab, rl, mono_bg, [255, 255, 255], la);
        draw_text_button(&mut ab, rr, mono_bg, [255, 255, 255], lb);
        let mut ba = render_desktop_shell(idx + 1);
        draw_text_button(&mut ba, rl, mono_bg, [255, 255, 255], lb);
        draw_text_button(&mut ba, rr, mono_bg, [255, 255, 255], la);
        cases.push(PairedUiCase {
            regime: "MonoText",
            screen_ab: ab,
            screen_ba: ba,
            rect_left: rl,
            rect_right: rr,
            cue_a: format!("the {la} button"),
            cue_b: format!("the {lb} button"),
            absent_cue: abs_c.into(),
        });
    }

    // Regime 3: Icon-only toolbar controls (identical 52x52 grey square buttons, pure shape/icon!)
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
    for (idx, &(ia, cue_a, ib, cue_b, abs_c)) in icon_pairs.iter().enumerate() {
        let (rl, rr) = icon_slots[idx];
        let mut ab = render_desktop_shell(idx);
        draw_icon_button(&mut ab, rl, [58, 66, 78], [255, 255, 255], ia);
        draw_icon_button(&mut ab, rr, [58, 66, 78], [255, 255, 255], ib);
        let mut ba = render_desktop_shell(idx);
        draw_icon_button(&mut ba, rl, [58, 66, 78], [255, 255, 255], ib);
        draw_icon_button(&mut ba, rr, [58, 66, 78], [255, 255, 255], ia);
        cases.push(PairedUiCase {
            regime: "IconOnly",
            screen_ab: ab,
            screen_ba: ba,
            rect_left: rl,
            rect_right: rr,
            cue_a: cue_a.into(),
            cue_b: cue_b.into(),
            absent_cue: abs_c.into(),
        });
    }
    cases
}

fn auroc(pos: &[f32], neg: &[f32]) -> f64 {
    let mut wins = 0.0f64;
    let total = (pos.len() * neg.len()) as f64;
    if total == 0.0 {
        return 0.5;
    }
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / total
}

fn median_f32(vals: &[f32]) -> f32 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(
        arg(&args, "--pile")
            .or_else(|| std::env::var("PILE").ok())
            .context("pass --pile <path> or set PILE")?,
    );
    let model_col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex =
        arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let sample_png = arg(&args, "--sample-png");

    let t0 = Instant::now();
    println!("=== ZERO-SHOT PASS-0 & 2-STAGE FOVEAL UI GROUNDING STUDY ON FROZEN INKLING 2 MINI (63ce11db) ===");
    println!("  Strictly non-sampling (0 generated tokens, 0 extra weights, open_pass0_only 18/48 visits)");

    let cases = build_ui_cases();
    let dense16_mode = args.iter().any(|a| a == "--dense16");
    if !dense16_mode
        && let Some(ref p) = sample_png
    {
        // Save a 3-panel sample (Color+Text, MonoText, IconOnly) stacked? Or just first Color+Text + IconOnly
        let img = image::RgbImage::from_raw(SCR_W as u32, SCR_H as u32, cases[0].screen_ab.clone())
            .context("build sample RgbImage")?;
        img.save(&p)?;
        let p_mono = p.replace(".png", "_mono.png");
        let img_m = image::RgbImage::from_raw(SCR_W as u32, SCR_H as u32, cases[6].screen_ab.clone())
            .context("build sample mono RgbImage")?;
        img_m.save(&p_mono)?;
        let p_icon = p.replace(".png", "_icon.png");
        let img_i = image::RgbImage::from_raw(SCR_W as u32, SCR_H as u32, cases[12].screen_ab.clone())
            .context("build sample icon RgbImage")?;
        img_i.save(&p_icon)?;
        println!("  Saved visual inspection PNGs: {p}, {p_mono}, {p_icon}");
    }

    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile_path, model_col, root)?);
    let geom = model.vision_geometry()?;
    println!(
        "MINI_PASS0_OPENED ms={:.1} hidden={} img_tok_id={}",
        t_open.elapsed().as_secs_f64() * 1000.0,
        model.config().hidden_size,
        model.image_token_id()
    );

    let mut sys_prefix = Vec::new();
    sys_prefix.push(Marker::MessageSystem.id());
    sys_prefix.push(Marker::ContentText.id());
    sys_prefix.extend(encode_str(&model, "Thinking effort level: 0")?);
    sys_prefix.push(Marker::EndMessage.id());

    if dense16_mode {
        // Stress-test on dense 16-control 1280x720 desktop screens (random button = 6.25%)
        // across 4 layout permutations (dark/light + rotated button assignments = 64 present + 32 absent).
        let dense_slots: [Rect; 16] = [
            // Top nav bar (4 controls)
            Rect { x: 24, y: 12, w: 112, h: 36 },
            Rect { x: 250, y: 12, w: 220, h: 36 }, // Search bar
            Rect { x: 960, y: 12, w: 120, h: 36 },
            Rect { x: 1110, y: 12, w: 130, h: 36 },
            // Left sidebar nav items (4 controls)
            Rect { x: 24, y: 90, w: 168, h: 38 },
            Rect { x: 24, y: 152, w: 168, h: 38 },
            Rect { x: 24, y: 214, w: 168, h: 38 },
            Rect { x: 24, y: 276, w: 168, h: 38 },
            // Main feed card buttons (5 controls across 3 cards)
            Rect { x: 278, y: 205, w: 124, h: 40 },
            Rect { x: 422, y: 205, w: 124, h: 40 },
            Rect { x: 778, y: 205, w: 124, h: 40 },
            Rect { x: 278, y: 420, w: 124, h: 40 },
            Rect { x: 778, y: 632, w: 124, h: 40 },
            // Right column controls (3 controls)
            Rect { x: 984, y: 290, w: 116, h: 40 },
            Rect { x: 1116, y: 290, w: 116, h: 40 },
            Rect { x: 984, y: 632, w: 240, h: 40 },
        ];
        // Mix of colored CTA buttons and identical neutral-grey controls (realistic web app!)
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
            "the PRINT button",
            "the UPLOAD button",
            "the LOGOUT button",
            "the BILLING tab",
            "the ARCHIVE button",
            "the RETRY button",
            "the MUTE button",
            "the HELP button",
        ];

        let mut screens: Vec<(Vec<u8>, Vec<(Rect, String, bool)>)> = Vec::new();
        for perm in 0..4usize {
            let mut rgb = render_desktop_shell(perm);
            let mut items = Vec::with_capacity(16);
            for slot_i in 0..16 {
                // Rotate assignments cleanly across the 16 slots so every button moves across all 4 quadrants!
                let cat_i = (slot_i + perm * 4) % 16;
                let (label, bg, cue) = catalog[cat_i];
                let r = dense_slots[slot_i];
                draw_text_button(&mut rgb, r, bg, [255, 255, 255], label);
                let is_mono = bg == [66, 74, 86] || bg == [52, 58, 68];
                items.push((r, cue.to_string(), is_mono));
            }
            if perm == 0 {
                if let Some(p) = sample_png.as_deref() {
                    let img = image::RgbImage::from_raw(SCR_W as u32, SCR_H as u32, rgb.clone())
                        .context("build dense16 RgbImage")?;
                    img.save(p)?;
                    println!("  Saved dense16 sample PNG: {p}");
                }
            }
            screens.push((rgb, items));
        }

        println!("\n=== DENSE 16-CONTROL 1280x720 WEB-APP STRESS TEST (4 permutations = 64 present + 32 absent, chance=6.25%) ===");
        println!(
            "\n  {:<18} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7}",
            "Dense16 Arm", "AllBBox", "ColBBox", "MonoBBox", "Near40px", "MedErrPx", "P0AbsAUC", "FA@90R", "MedMs"
        );
        println!("  {}", "-".repeat(104));
        let configs: [(&str, usize, usize, bool); 4] = [
            ("NSub_640_L17_t60", 640, 360, true),
            ("NSub_960_P0_t60", 960, 560, false),
            ("NSub_960_L17_t60", 960, 560, true),
            ("NSub_1280_L17_t60", 1280, 720, true),
        ];
        for (name, rw, rh, l17_only) in configs {
            let mut all_hit = 0usize;
            let mut col_hit = 0usize;
            let mut col_tot = 0usize;
            let mut mono_hit = 0usize;
            let mut mono_tot = 0usize;
            let mut near_hit = 0usize;
            let mut errs = Vec::new();
            let mut ms_list = Vec::new();
            let mut pos_p0_peaks = Vec::new();
            let mut neg_p0_peaks = Vec::new();

            for (rgb, items) in &screens {
                let s_rgb = if rw == SCR_W && rh == SCR_H {
                    rgb.clone()
                } else {
                    resize_rgb(rgb, SCR_W, SCR_H, rw, rh)
                };
                // Compute once-per-screen neutral Pass0(3v) AND L17_p0 maps in one single call!
                let (n_p0, _, _, _) = pass0_attention_map(&model, &geom, &sys_prefix, &s_rgb, rw, rh, "Describe this screen.", false)?;
                let (n_l17, _, _, _) = if l17_only {
                    pass0_attention_map(&model, &geom, &sys_prefix, &s_rgb, rw, rh, "Describe this screen.", true)?
                } else {
                    (n_p0.clone(), 0, 0, 0.0)
                };

                for (r, cue, is_mono) in items {
                    let prompt = format!("Locate {cue} on this screen.");
                    // One single Pass-0 forward pass returns BOTH L17_p0 and Pass0(3v)!
                    let t_q = Instant::now();
                    let tok = preprocess(geom, Raster { width: rw, height: rh, pixels: Pixels::Rgb8(&s_rgb) })
                        .map_err(|e| anyhow::anyhow!("preprocess: {e}"))?;
                    let (gh, gw) = tok.grid;
                    let n_tok = gh * gw;
                    let mut projs = model.project_images(std::slice::from_ref(&tok))?;
                    let feats = projs.pop().context("empty")?.values;
                    let full_ids = encode_str(&model, &prompt)?;
                    let img_id = model.image_token_id();
                    let mut ids = Vec::with_capacity(sys_prefix.len() + n_tok + full_ids.len() + 8);
                    ids.extend_from_slice(&sys_prefix);
                    ids.push(Marker::MessageUser.id());
                    ids.push(Marker::ContentImage.id());
                    let key_start = ids.len();
                    ids.extend(std::iter::repeat_n(img_id, n_tok));
                    let key_end = ids.len();
                    ids.push(Marker::EndMessage.id());
                    ids.push(Marker::MessageUser.id());
                    ids.push(Marker::ContentText.id());
                    let q_start = ids.len();
                    ids.extend_from_slice(&full_ids);
                    let q_end = ids.len();
                    ids.push(Marker::EndMessage.id());
                    let visits = model.probe_image_attention_pass0(&ids, &feats, key_start..key_end, q_start..q_end)?;
                    let ms = t_q.elapsed().as_secs_f64() * 1000.0;

                    let mut p0_map = vec![0.0f32; n_tok];
                    let mut l17_map = vec![0.0f32; n_tok];
                    for v in &visits {
                        for (d, &s) in p0_map.iter_mut().zip(&v.mean_head_mass) { *d += s; }
                        if v.layer == 17 {
                            l17_map.copy_from_slice(&v.mean_head_mass);
                        }
                    }
                    let inv = 1.0 / visits.len().max(1) as f32;
                    for x in &mut p0_map { *x *= inv; }

                    let p0_delta: Vec<f32> = p0_map.iter().zip(n_p0.iter()).map(|(&a, &b)| (a - b).max(0.0)).collect();
                    let loc_delta: Vec<f32> = if l17_only {
                        l17_map.iter().zip(n_l17.iter()).map(|(&a, &b)| (a - b).max(0.0)).collect()
                    } else {
                        p0_delta.clone()
                    };
                    let (u, v, _, _) = centroid_3x3_thr(&loc_delta, gh, gw, 0.60);
                    let p0_pk = p0_delta.iter().copied().fold(0.0f32, f32::max);
                    let (px, py) = (u * SCR_W as f32, v * SCR_H as f32);
                    let (cx, cy) = r.center();
                    let err = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                    let hit = r.contains(px, py);
                    if hit { all_hit += 1; }
                    if *is_mono {
                        mono_tot += 1;
                        if hit { mono_hit += 1; }
                    } else {
                        col_tot += 1;
                        if hit { col_hit += 1; }
                    }
                    if err <= 40.0 { near_hit += 1; }
                    errs.push(err);
                    ms_list.push(ms as f32);
                    pos_p0_peaks.push(p0_pk);
                }
                for abs_cue in absent_pool {
                    let (_, _, pk, _) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &s_rgb, rw, rh, abs_cue, &n_p0, false, 0.60)?;
                    neg_p0_peaks.push(pk);
                }
            }
            let abs_auc = auroc(&pos_p0_peaks, &neg_p0_peaks);
            let mut sp = pos_p0_peaks.clone();
            sp.sort_by(|a, b| a.total_cmp(b));
            let thr_90r = sp[((sp.len() as f64 * 0.10).floor() as usize).min(sp.len() - 1)];
            let fa_at_90r = neg_p0_peaks.iter().filter(|&&x| x >= thr_90r).count() as f64 / neg_p0_peaks.len().max(1) as f64;
            println!(
                "  {:<18} | {:>7.1}% | {:>7.1}% | {:>7.1}% | {:>7.1}% | {:>6.1}px | {:>8.4} | {:>6.1}% | {:>6.1}",
                name,
                100.0 * all_hit as f64 / 64.0,
                100.0 * col_hit as f64 / col_tot.max(1) as f64,
                100.0 * mono_hit as f64 / mono_tot.max(1) as f64,
                100.0 * near_hit as f64 / 64.0,
                median_f32(&errs),
                abs_auc,
                100.0 * fa_at_90r,
                median_f32(&ms_list),
            );
            std::io::stdout().flush().ok();
        }
        println!("\nUI_DENSE16_PROBE_OK total_elapsed_s={:.1}", t0.elapsed().as_secs_f64());
        return Ok(());
    }

    let neutral_sub_mode = args.iter().any(|a| a == "--neutral-sub");
    if neutral_sub_mode {
        println!("\n=== NEUTRAL-SUBTRACTED PASS-0 REGISTER-SINK ABLATION (mass(cue) - mass(\"Describe this screen.\")) ===");
        println!(
            "\n  {:<18} | {:<10} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7} | {:>7}",
            "NSub Arm", "Regime", "BBoxHit", "Near40px", "Swap2Way", "MedErrPx", "AbsAUC", "FA@90R", "MedMs"
        );
        println!("  {}", "-".repeat(106));
        let configs: [(&str, usize, usize, bool, f32); 4] = [
            ("NSub_640_P0_t60", 640, 360, false, 0.60),
            ("NSub_640_L17_t60", 640, 360, true, 0.60),
            ("NSub_960_P0_t60", 960, 560, false, 0.60),
            ("NSub_960_L17_t60", 960, 560, true, 0.60),
        ];
        for (name, rw, rh, l17_only, rel_thr) in configs {
            for regime in ["Color+Text", "MonoText", "IconOnly"] {
                let mut bbox_hits = 0usize;
                let mut near_hits = 0usize;
                let mut total_evals = 0usize;
                let mut swap_both = 0usize;
                let mut swap_pairs = 0usize;
                let mut errs = Vec::new();
                let mut ms_list = Vec::new();
                let mut pos_peaks = Vec::new();
                let mut neg_peaks = Vec::new();

                for (ci, c) in cases.iter().filter(|c| c.regime == regime).enumerate() {
                    let ab_s = resize_rgb(&c.screen_ab, SCR_W, SCR_H, rw, rh);
                    let ba_s = resize_rgb(&c.screen_ba, SCR_W, SCR_H, rw, rh);
                    let (n_ab, _, _, _) = pass0_attention_map(&model, &geom, &sys_prefix, &ab_s, rw, rh, "Describe this screen.", l17_only)?;
                    let (n_ba, _, _, _) = pass0_attention_map(&model, &geom, &sys_prefix, &ba_s, rw, rh, "Describe this screen.", l17_only)?;

                    let (xa1, ya1, pa1, ma1) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &ab_s, rw, rh, &c.cue_a, &n_ab, l17_only, rel_thr)?;
                    let (xa2, ya2, pa2, ma2) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &ba_s, rw, rh, &c.cue_a, &n_ba, l17_only, rel_thr)?;
                    let (xb1, yb1, pb1, mb1) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &ab_s, rw, rh, &c.cue_b, &n_ab, l17_only, rel_thr)?;
                    let (xb2, yb2, pb2, mb2) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &ba_s, rw, rh, &c.cue_b, &n_ba, l17_only, rel_thr)?;
                    let (_, _, na1, _) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &ab_s, rw, rh, &c.absent_cue, &n_ab, l17_only, rel_thr)?;
                    let (_, _, na2, _) = pass0_point_neutral_sub(&model, &geom, &sys_prefix, &ba_s, rw, rh, &c.absent_cue, &n_ba, l17_only, rel_thr)?;
                    neg_peaks.push(na1);
                    neg_peaks.push(na2);

                    let evals = [
                        (xa1, ya1, pa1, ma1, c.rect_left),
                        (xa2, ya2, pa2, ma2, c.rect_right),
                        (xb1, yb1, pb1, mb1, c.rect_right),
                        (xb2, yb2, pb2, mb2, c.rect_left),
                    ];
                    let mut hits_arr = [false; 4];
                    for (ei, &(px, py, pk, ms, r)) in evals.iter().enumerate() {
                        let (cx, cy) = r.center();
                        let err = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                        let in_box = r.contains(px, py);
                        hits_arr[ei] = in_box;
                        if in_box { bbox_hits += 1; }
                        if err <= 40.0 { near_hits += 1; }
                        total_evals += 1;
                        errs.push(err);
                        ms_list.push(ms as f32);
                        pos_peaks.push(pk);
                    }
                    if hits_arr[0] && hits_arr[1] { swap_both += 1; }
                    if hits_arr[2] && hits_arr[3] { swap_both += 1; }
                    swap_pairs += 2;
                    if regime == "IconOnly" && name == "NSub_960_L17_t60" {
                        let (cx, cy) = c.rect_left.center();
                        let (dx, dy) = c.rect_right.center();
                        let err_t = ((xa1 - cx).powi(2) + (ya1 - cy).powi(2)).sqrt();
                        let err_d = ((xa1 - dx).powi(2) + (ya1 - dy).powi(2)).sqrt();
                        println!("    [DIAG_NSUB_ICON #{}] cue={:?} pred=({:.0},{:.0}) tgt=({:.0},{:.0}) err_t={:.0}px err_dist={:.0}px pk={:.4}", ci, c.cue_a, xa1, ya1, cx, cy, err_t, err_d, pa1);
                    }
                }
                let abs_auc = auroc(&pos_peaks, &neg_peaks);
                let mut sp = pos_peaks.clone();
                sp.sort_by(|a, b| a.total_cmp(b));
                let thr_90r = sp[((sp.len() as f64 * 0.10).floor() as usize).min(sp.len() - 1)];
                let fa_at_90r = neg_peaks.iter().filter(|&&x| x >= thr_90r).count() as f64 / neg_peaks.len().max(1) as f64;
                println!(
                    "  {:<18} | {:<10} | {:>6.1}% | {:>7.1}% | {:>7.1}% | {:>6.1}px | {:>7.4} | {:>6.1}% | {:>6.1}",
                    name, regime,
                    100.0 * bbox_hits as f64 / total_evals as f64,
                    100.0 * near_hits as f64 / total_evals as f64,
                    100.0 * swap_both as f64 / swap_pairs as f64,
                    median_f32(&errs),
                    abs_auc,
                    100.0 * fa_at_90r,
                    median_f32(&ms_list),
                );
                std::io::stdout().flush().ok();
            }
            println!("  {}", "-".repeat(106));
        }
        println!("\nUI_FOVEAL_NSUB_PROBE_OK total_elapsed_s={:.1}", t0.elapsed().as_secs_f64());
        return Ok(());
    }

    println!(
        "\n  {:<15} | {:<10} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7} | {:>7}",
        "Strategy", "Regime", "BBoxHit", "Near40px", "Swap2Way", "MedErrPx", "AbsAUC", "FA@90R", "MedMs"
    );
    println!("  {}", "-".repeat(103));
    std::io::stdout().flush().ok();

    for strat in Strategy::ALL {
        for regime in ["Color+Text", "MonoText", "IconOnly"] {
            let mut bbox_hits = 0usize;
            let mut near_hits = 0usize;
            let mut total_evals = 0usize;
            let mut swap_both = 0usize;
            let mut swap_pairs = 0usize;
            let mut errs = Vec::new();
            let mut ms_list = Vec::new();
            let mut pos_peaks = Vec::new();
            let mut neg_peaks = Vec::new();

            for c in cases.iter().filter(|c| c.regime == regime) {
                // Evaluate Cue A on AB (target=left) and BA (target=right)
                let (xa1, ya1, pa1, ma1) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ab, &c.cue_a)?;
                let (xa2, ya2, pa2, ma2) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ba, &c.cue_a)?;
                // Evaluate Cue B on AB (target=right) and BA (target=left)
                let (xb1, yb1, pb1, mb1) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ab, &c.cue_b)?;
                let (xb2, yb2, pb2, mb2) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ba, &c.cue_b)?;
                // Absent button on AB and BA
                let (_, _, na1, _) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ab, &c.absent_cue)?;
                let (_, _, na2, _) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ba, &c.absent_cue)?;
                neg_peaks.push(na1);
                neg_peaks.push(na2);

                let evals = [
                    (xa1, ya1, pa1, ma1, c.rect_left),
                    (xa2, ya2, pa2, ma2, c.rect_right),
                    (xb1, yb1, pb1, mb1, c.rect_right),
                    (xb2, yb2, pb2, mb2, c.rect_left),
                ];
                let mut hits_arr = [false; 4];
                for (ei, &(px, py, pk, ms, r)) in evals.iter().enumerate() {
                    let (cx, cy) = r.center();
                    let err = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                    let in_box = r.contains(px, py);
                    hits_arr[ei] = in_box;
                    if in_box {
                        bbox_hits += 1;
                    }
                    if err <= 40.0 {
                        near_hits += 1;
                    }
                    total_evals += 1;
                    errs.push(err);
                    ms_list.push(ms as f32);
                    pos_peaks.push(pk);
                }
                if hits_arr[0] && hits_arr[1] {
                    swap_both += 1;
                }
                if hits_arr[2] && hits_arr[3] {
                    swap_both += 1;
                }
                swap_pairs += 2;
            }

            let abs_auc = auroc(&pos_peaks, &neg_peaks);
            // False-click rate on absent buttons at 90% present recall
            let mut sp = pos_peaks.clone();
            sp.sort_by(|a, b| a.total_cmp(b));
            let thr_90r = sp[((sp.len() as f64 * 0.10).floor() as usize).min(sp.len() - 1)];
            let fa_at_90r = neg_peaks.iter().filter(|&&x| x >= thr_90r).count() as f64 / neg_peaks.len().max(1) as f64;

            println!(
                "  {:<15} | {:<10} | {:>6.1}% | {:>7.1}% | {:>7.1}% | {:>6.1}px | {:>7.4} | {:>6.1}% | {:>6.1}",
                strat.name(),
                regime,
                100.0 * bbox_hits as f64 / total_evals as f64,
                100.0 * near_hits as f64 / total_evals as f64,
                100.0 * swap_both as f64 / swap_pairs as f64,
                median_f32(&errs),
                abs_auc,
                100.0 * fa_at_90r,
                median_f32(&ms_list),
            );
            if regime == "IconOnly" && matches!(strat, Strategy::Foveal640Tight | Strategy::Foveal960Tight) {
                for (ci, c) in cases.iter().filter(|c| c.regime == "IconOnly").enumerate() {
                    let (xa, ya, pa, _) = run_strategy(strat, &model, &geom, &sys_prefix, &c.screen_ab, &c.cue_a)?;
                    let (cx, cy) = c.rect_left.center();
                    let (dx, dy) = c.rect_right.center();
                    let err_t = ((xa - cx).powi(2) + (ya - cy).powi(2)).sqrt();
                    let err_d = ((xa - dx).powi(2) + (ya - dy).powi(2)).sqrt();
                    println!(
                        "    [DIAG_ICON {} #{}] cue={:?} pred=({:.0},{:.0}) tgt=({:.0},{:.0}) err_t={:.0}px err_dist={:.0}px pk={:.4}",
                        strat.name(), ci, c.cue_a, xa, ya, cx, cy, err_t, err_d, pa
                    );
                }
            }
            std::io::stdout().flush().ok();
        }
        println!("  {}", "-".repeat(103));
    }

    println!(
        "\nUI_FOVEAL_POINTER_PROBE_OK total_elapsed_s={:.1}",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
