//! Streaming Visual Novelty & Sparse Delta-Patch Compression Study on Frozen Inkling 2 Mini.
//!
//! Bridges Horizon `16e4791c` ("Watch Her with JP in real time") and Horizon `82065a08`
//! ("Sit with JP in the living room 24/7") using ONLY frozen Inkling 2 Mini ViT + decoder
//! weights (zero extra weights, zero trained heads, strictly zero sampled/generated tokens).
//!
//! - Part A (Real-Room Exposure-Invariant Change Gating on unmodified historical `KIND_GAZE`
//!   desk photos): compares Pixel MSE vs frozen Mini ViT patch cosine change (`400x240`,
//!   `6x10 = 60` patches) on global exposure/gamma shifts, monitor-glow gradients, sensor
//!   noise, localized object appearances/moves, and real shot cuts.
//! - Part B (Zero-Sampling Multi-Frame Temporal QA on Frozen Full `MiniModel`, `n = 48`
//!   deconfounded 6-frame clips with continuous lighting drift): tests whether frozen Mini
//!   understands sparse temporal delta-patch streams (`Keyframe + top-k changed ViT patches`)
//!   across `EventWhatWhere` (transient object appearance: Color, Shape, Quadrant),
//!   `MotionDir` (object translation: End Quadrant, Direction), and `SceneCutOrder` (two-shot
//!   cut: First-shot vs Second-shot recall), comparing `Full_360`, `KeyframeOnly_60`,
//!   matched-budget `UniformPool_36`, `DeltaSparse_4`, `DeltaSparse_8`, `DeltaSparse_4_NVFP4`,
//!   and `DeltaSparse_4_FullKF`.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use anybytes::{Bytes, View};
use mary::model_collection::{
    open_model_collection, parse_collection_handle, snapshot_model_collection_for,
};
use mary::models::inkling2_loop::chat::{
    ChatCodec, Effort, History, ImagePart, Marker, Message, Part, Tools,
};
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows};
use mary::models::inkling2_loop::vision_input::{Geometry, Pixels, Raster, preprocess};
use mary::models::inkling2_loop::visual_memory::{
    ImpressionConfig, select_top_k_raster, spatial_pool,
};
use mary::persist::read_model_pile_snapshot_read_only;
use triblespace::core::attribute::Attribute;
use triblespace::core::metadata;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");
const FRAME_W: usize = 400;
const FRAME_H: usize = 240;

fn pinned_foreign<S: triblespace::core::inline::InlineEncoding>(id: Id) -> Attribute<S> {
    Attribute::<S>::from_fragment_unchecked(triblespace::core::trible::Fragment::rooted(
        id,
        TribleSet::new(),
    ))
}

mod body_capture {
    use super::*;
    use std::sync::LazyLock;
    #[allow(non_upper_case_globals)]
    pub static frame: LazyLock<Attribute<Handle<RawBytes>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("FC033C3E4E74105D83E8C44004AD8EB7")));
    #[allow(non_upper_case_globals)]
    pub static note: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("4E12AEBAB07830F8EEEF997957EA27D4")));
}

mod body_gaze {
    use super::*;
    use std::sync::LazyLock;
    #[allow(non_upper_case_globals)]
    pub static aimed_in: LazyLock<Attribute<GenId>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("35A2E6E4E5867735C9E325B50305FA91")));
    #[allow(non_upper_case_globals)]
    pub static u: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("4978742E89B52D0749B49B2C09C84DC7")));
    #[allow(non_upper_case_globals)]
    pub static v: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("96EA6B952DC6B90BD9A403254FED1713")));
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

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

fn project_rgb(
    model: &MiniModel,
    geom: &Geometry,
    rgb: &[u8],
    w: usize,
    h: usize,
) -> Result<(Vec<f32>, (usize, usize), f64)> {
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
    let grid = tok.grid;
    let feats = model.project_images(&[tok])?;
    let f = feats.into_iter().next().context("project_images returned empty")?;
    Ok((f.values, grid, t0.elapsed().as_secs_f64() * 1000.0))
}

// ============================================================================
// Change Metrics: Pixel MSE vs Frozen Mini ViT Patch Cosine Change
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct ChangeScores {
    pixel_mse: f32,
    pixel_max_patch: f32,
    vit_mean_cos: f32,
    vit_max_cos: f32,
    vit_top4_cos: f32,
    vit_p90_cos: f32,
    vit_max_rel_l2: f32,
}

fn patch_cos_distances(a: &[f32], b: &[f32], hidden: usize) -> (Vec<f32>, f32) {
    let n = a.len() / hidden;
    let mut dists = Vec::with_capacity(n);
    let mut max_rel_l2 = 0.0f32;
    for p in 0..n {
        let va = &a[p * hidden..(p + 1) * hidden];
        let vb = &b[p * hidden..(p + 1) * hidden];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut diff2 = 0.0f64;
        for d in 0..hidden {
            let x = va[d] as f64;
            let y = vb[d] as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
            let e = x - y;
            diff2 += e * e;
        }
        let cos = (dot / (na.sqrt() * nb.sqrt() + 1e-12)).clamp(-1.0, 1.0);
        dists.push((1.0 - cos) as f32);
        let rel_l2 = (diff2.sqrt() / (na.sqrt() + 1e-12)) as f32;
        if rel_l2 > max_rel_l2 {
            max_rel_l2 = rel_l2;
        }
    }
    (dists, max_rel_l2)
}

fn compute_change_scores(
    rgb_ref: &[u8],
    rgb_cur: &[u8],
    feat_ref: &[f32],
    feat_cur: &[f32],
    grid: (usize, usize),
    hidden: usize,
) -> ChangeScores {
    let (gh, gw) = grid;
    let mut mse_sum = 0.0f64;
    for (&x, &y) in rgb_ref.iter().zip(rgb_cur.iter()) {
        let d = (x as f64 - y as f64) / 255.0;
        mse_sum += d * d;
    }
    let pixel_mse = (mse_sum / rgb_ref.len() as f64) as f32;

    let pw = FRAME_W / gw;
    let ph = FRAME_H / gh;
    let mut pixel_max_patch = 0.0f32;
    for r in 0..gh {
        for c in 0..gw {
            let mut s = 0.0f64;
            let mut cnt = 0usize;
            for y in (r * ph)..((r + 1) * ph).min(FRAME_H) {
                for x in (c * pw)..((c + 1) * pw).min(FRAME_W) {
                    let idx = (y * FRAME_W + x) * 3;
                    for ch in 0..3 {
                        let d = (rgb_ref[idx + ch] as f64 - rgb_cur[idx + ch] as f64) / 255.0;
                        s += d * d;
                        cnt += 1;
                    }
                }
            }
            let pm = (s / cnt.max(1) as f64) as f32;
            if pm > pixel_max_patch {
                pixel_max_patch = pm;
            }
        }
    }

    let (mut dists, vit_max_rel_l2) = patch_cos_distances(feat_ref, feat_cur, hidden);
    let vit_mean_cos = dists.iter().sum::<f32>() / dists.len().max(1) as f32;
    dists.sort_by(|a, b| a.total_cmp(b));
    let n = dists.len();
    let vit_max_cos = dists[n - 1];
    let top4 = 4.min(n);
    let vit_top4_cos = dists[n - top4..].iter().sum::<f32>() / top4 as f32;
    let p90_idx = ((n as f32 * 0.90).floor() as usize).min(n - 1);
    let vit_p90_cos = dists[p90_idx];

    ChangeScores {
        pixel_mse,
        pixel_max_patch,
        vit_mean_cos,
        vit_max_cos,
        vit_top4_cos,
        vit_p90_cos,
        vit_max_rel_l2,
    }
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

fn recall_and_thr_at_5pct_fa(pos: &[f32], neg: &[f32]) -> (f64, f32) {
    let mut sn = neg.to_vec();
    sn.sort_by(|a, b| a.total_cmp(b));
    // Allow at most 5% of negatives above threshold
    let idx = (((sn.len() as f64) * 0.95).ceil() as usize).saturating_sub(1).min(sn.len() - 1);
    let thr = sn[idx];
    let rec = pos.iter().filter(|&&x| x > thr).count() as f64 / pos.len().max(1) as f64;
    (rec, thr)
}

fn percentile_f32(vals: &[f32], q: f64) -> f32 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len().saturating_sub(1) as f64) * q).round() as usize;
    s[idx.min(s.len().saturating_sub(1))]
}

fn median_f32(vals: &[f32]) -> f32 {
    percentile_f32(vals, 0.5)
}

// ============================================================================
// Part A Transforms on Real Unmodified Desk Photos
// ============================================================================

fn apply_exposure(rgb: &[u8], gain: f32) -> Vec<u8> {
    rgb.iter()
        .map(|&v| ((v as f32) * gain).round().clamp(0.0, 255.0) as u8)
        .collect()
}

fn apply_monitor_glow(rgb: &[u8], w: usize, h: usize, seed: usize) -> Vec<u8> {
    let mut out = rgb.to_vec();
    let warm = seed.is_multiple_of(2);
    for y in 0..h {
        for x in 0..w {
            let fx = 1.0 - (x as f32 / w as f32);
            let fy = 1.0 - 0.5 * (y as f32 / h as f32);
            let boost = 42.0 * fx * fy;
            let idx = (y * w + x) * 3;
            let (dr, dg, db) = if warm {
                (boost, boost * 0.85, boost * 0.45)
            } else {
                (boost * 0.50, boost * 0.78, boost)
            };
            out[idx] = (out[idx] as f32 + dr).round().clamp(0.0, 255.0) as u8;
            out[idx + 1] = (out[idx + 1] as f32 + dg).round().clamp(0.0, 255.0) as u8;
            out[idx + 2] = (out[idx + 2] as f32 + db).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn apply_sensor_noise(rgb: &[u8], seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut out = Vec::with_capacity(rgb.len());
    for &v in rgb {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u1 = ((state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u2 = ((state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        let delta = (u1 + u2) * 7.0;
        out.push((v as f32 + delta).round().clamp(0.0, 255.0) as u8);
    }
    out
}

fn draw_realistic_object(rgb: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, rad: i32, color: [u8; 3], shape: usize) {
    for y in (cy - rad).max(0)..=(cy + rad).min(h as i32 - 1) {
        for x in (cx - rad).max(0)..=(cx + rad).min(w as i32 - 1) {
            let dx = (x - cx) as f32 / rad as f32;
            let dy = (y - cy) as f32 / rad as f32;
            let inside = match shape % 4 {
                0 => dx * dx + dy * dy <= 1.0,                                // circle
                1 => dx.abs() <= 0.88 && dy.abs() <= 0.88,                    // square
                2 => dy >= -0.9 && dy <= 0.9 && dx.abs() <= (dy + 0.9) * 0.55, // triangle
                _ => dx.abs() + dy.abs() <= 1.05,                             // diamond
            };
            if inside {
                // Mild 3D shading so object looks crisp and non-flat
                let shade = (1.0 - 0.22 * dx - 0.22 * dy).clamp(0.65, 1.15);
                let idx = (y as usize * w + x as usize) * 3;
                for c in 0..3 {
                    rgb[idx + c] = (color[c] as f32 * shade).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

// ============================================================================
// Part B Synthetic Deconfounded 6-Frame Video Clips (Zero Sampling)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorId {
    Red = 0,
    Blue = 1,
    Green = 2,
    Yellow = 3,
}

impl ColorId {
    const ALL: [Self; 4] = [Self::Red, Self::Blue, Self::Green, Self::Yellow];
    fn name(self) -> &'static str {
        match self {
            Self::Red => "red",
            Self::Blue => "blue",
            Self::Green => "green",
            Self::Yellow => "yellow",
        }
    }
    fn rgb(self) -> [u8; 3] {
        match self {
            Self::Red => [215, 42, 42],
            Self::Blue => [42, 92, 220],
            Self::Green => [42, 185, 72],
            Self::Yellow => [228, 198, 38],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShapeId {
    Circle = 0,
    Square = 1,
    Triangle = 2,
    Diamond = 3,
}

impl ShapeId {
    const ALL: [Self; 4] = [Self::Circle, Self::Square, Self::Triangle, Self::Diamond];
    fn name(self) -> &'static str {
        match self {
            Self::Circle => "circle",
            Self::Square => "square",
            Self::Triangle => "triangle",
            Self::Diamond => "diamond",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuadId {
    TopLeft = 0,
    TopRight = 1,
    BottomLeft = 2,
    BottomRight = 3,
}

impl QuadId {
    const ALL: [Self; 4] = [
        Self::TopLeft,
        Self::TopRight,
        Self::BottomLeft,
        Self::BottomRight,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::TopLeft => "top-left",
            Self::TopRight => "top-right",
            Self::BottomLeft => "bottom-left",
            Self::BottomRight => "bottom-right",
        }
    }
    fn center(self) -> (i32, i32) {
        match self {
            Self::TopLeft => (100, 62),
            Self::TopRight => (300, 62),
            Self::BottomLeft => (100, 178),
            Self::BottomRight => (300, 178),
        }
    }
}

fn render_room_bg(w: usize, h: usize, warm_shot: bool, lighting_gain: f32) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let (base_r, base_g, base_b) = if warm_shot {
                // Warm wood/cream room backdrop with subtle shelf horizon
                if fy > 0.52 {
                    (145.0 - 15.0 * fy, 118.0 - 10.0 * fy, 92.0 - 8.0 * fy)
                } else {
                    (178.0 - 12.0 * fx, 166.0 - 10.0 * fy, 148.0 - 8.0 * fx)
                }
            } else {
                // Cool slate/blue studio backdrop for shot-cut contrast
                if fy > 0.48 {
                    (86.0 + 12.0 * fx, 98.0 + 10.0 * fy, 118.0 + 14.0 * fy)
                } else {
                    (108.0 + 10.0 * fx, 128.0 + 14.0 * fy, 156.0 + 10.0 * fx)
                }
            };
            let idx = (y * w + x) * 3;
            rgb[idx] = (base_r * lighting_gain).round().clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = (base_g * lighting_gain).round().clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = (base_b * lighting_gain).round().clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

struct VideoQuestion {
    tag: &'static str,
    prompt: String,
    n_options: usize, // 4 (A..D) or 2 (A..B)
    correct_idx: usize,
}

struct VideoClip {
    task: &'static str,
    frames_rgb: Vec<Vec<u8>>, // 6 frames of 400x240 RGB
    questions: Vec<VideoQuestion>,
}

fn build_part_b_clips(real_photos: &[(String, Vec<u8>)]) -> Vec<VideoClip> {
    let mut clips = Vec::new();
    // Realistic continuous exposure drift across the 6 frames (+-6%) on REAL cluttered KIND_GAZE desk photos
    let drift = [1.00f32, 1.06, 0.95, 1.05, 0.94, 1.04];
    let np = real_photos.len();

    // ── Task 1: EventWhatWhere (n = 16) on real cluttered desk photos ───────
    // 2 persistent background objects + 1 transient colored shape at t_ev in {2,3,4} that vanishes on t_ev+1
    for i in 0..16usize {
        let ev_c = ColorId::ALL[i % 4];
        let ev_s = ShapeId::ALL[(i / 4) % 4];
        let ev_q = QuadId::ALL[(i + i / 4) % 4];
        let bg1_c = ColorId::ALL[(i + 1) % 4];
        let bg1_s = ShapeId::ALL[(i / 4 + 1) % 4];
        let bg1_q = QuadId::ALL[(ev_q as usize + 1) % 4];
        let bg2_c = ColorId::ALL[(i + 2) % 4];
        let bg2_s = ShapeId::ALL[(i / 4 + 2) % 4];
        let bg2_q = QuadId::ALL[(ev_q as usize + 2) % 4];
        let t_ev = 2 + (i % 3); // 2, 3, or 4 (never frame 0, never frame 5)
        let bg_photo = &real_photos[i % np].1;

        let mut frames = Vec::with_capacity(6);
        for t in 0..6 {
            let mut rgb = apply_exposure(bg_photo, drift[t]);
            let (x1, y1) = bg1_q.center();
            draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, x1, y1, 26, bg1_c.rgb(), bg1_s as usize);
            let (x2, y2) = bg2_q.center();
            draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, x2, y2, 26, bg2_c.rgb(), bg2_s as usize);
            if t == t_ev {
                let (xe, ye) = ev_q.center();
                draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, xe, ye, 28, ev_c.rgb(), ev_s as usize);
            }
            frames.push(rgb);
        }

        let questions = vec![
            VideoQuestion {
                tag: "EvColor",
                prompt: "In this 6-frame desk video clip, two colored shapes stay fixed while one new colored shape briefly appears in a middle frame and then disappears. What color was the shape that briefly appeared?\nA) red\nB) blue\nC) green\nD) yellow\nAnswer with one letter (A, B, C, or D):".into(),
                n_options: 4,
                correct_idx: ev_c as usize,
            },
            VideoQuestion {
                tag: "EvShape",
                prompt: "In this 6-frame desk video clip, two colored shapes stay fixed while one new colored shape briefly appears in a middle frame and then disappears. What shape was the object that briefly appeared?\nA) circle\nB) square\nC) triangle\nD) diamond\nAnswer with one letter (A, B, C, or D):".into(),
                n_options: 4,
                correct_idx: ev_s as usize,
            },
            VideoQuestion {
                tag: "EvQuad",
                prompt: "In this 6-frame desk video clip, two colored shapes stay fixed while one new colored shape briefly appears in a middle frame and then disappears. In which corner did the brief shape appear?\nA) top-left\nB) top-right\nC) bottom-left\nD) bottom-right\nAnswer with one letter (A, B, C, or D):".into(),
                n_options: 4,
                correct_idx: ev_q as usize,
            },
        ];
        clips.push(VideoClip {
            task: "EventWhatWhere",
            frames_rgb: frames,
            questions,
        });
    }

    // ── Task 2: MotionDir (n = 16) on real cluttered desk photos ────────────
    let paths: [(QuadId, QuadId, &str, &str, usize); 8] = [
        (QuadId::TopLeft, QuadId::TopRight, "rightward", "leftward", 0),
        (QuadId::TopRight, QuadId::TopLeft, "rightward", "leftward", 1),
        (QuadId::BottomLeft, QuadId::BottomRight, "rightward", "leftward", 0),
        (QuadId::BottomRight, QuadId::BottomLeft, "rightward", "leftward", 1),
        (QuadId::TopLeft, QuadId::BottomLeft, "downward", "upward", 0),
        (QuadId::BottomLeft, QuadId::TopLeft, "downward", "upward", 1),
        (QuadId::TopRight, QuadId::BottomRight, "downward", "upward", 0),
        (QuadId::BottomRight, QuadId::TopRight, "downward", "upward", 1),
    ];
    for i in 0..16usize {
        let (sq, eq, dir_a, dir_b, dir_correct) = paths[i % 8];
        let mv_c = ColorId::ALL[i % 4];
        let mv_s = ShapeId::ALL[(i / 4) % 4];
        let st_c = ColorId::ALL[(i + 2) % 4];
        let st_s = ShapeId::ALL[(i / 4 + 2) % 4];
        let st_q = QuadId::ALL
            .iter()
            .copied()
            .find(|&q| q != sq && q != eq)
            .unwrap();
        let (sx, sy) = sq.center();
        let (ex, ey) = eq.center();
        let bg_photo = &real_photos[(i + 3) % np].1;

        let mut frames = Vec::with_capacity(6);
        for t in 0..6 {
            let mut rgb = apply_exposure(bg_photo, drift[t]);
            let (dx, dy) = st_q.center();
            draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, dx, dy, 24, st_c.rgb(), st_s as usize);
            let frac = if t == 0 { 0.0 } else { (t as f32) / 5.0 };
            let mx = (sx as f32 + (ex - sx) as f32 * frac).round() as i32;
            let my = (sy as f32 + (ey - sy) as f32 * frac).round() as i32;
            draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, mx, my, 28, mv_c.rgb(), mv_s as usize);
            frames.push(rgb);
        }

        let questions = vec![
            VideoQuestion {
                tag: "MotEndQuad",
                prompt: format!(
                    "In this 6-frame desk video clip, the {} {} moves steadily while the {} {} stays still. In which corner does the moving {} {} finish at the end of the clip?\nA) top-left\nB) top-right\nC) bottom-left\nD) bottom-right\nAnswer with one letter (A, B, C, or D):",
                    mv_c.name(),
                    mv_s.name(),
                    st_c.name(),
                    st_s.name(),
                    mv_c.name(),
                    mv_s.name()
                ),
                n_options: 4,
                correct_idx: eq as usize,
            },
            VideoQuestion {
                tag: "MotDir",
                prompt: format!(
                    "In this 6-frame desk video clip, which direction did the moving {} {} travel?\nA) {dir_a}\nB) {dir_b}\nAnswer with one letter (A or B):",
                    mv_c.name(),
                    mv_s.name()
                ),
                n_options: 2,
                correct_idx: dir_correct,
            },
        ];
        clips.push(VideoClip {
            task: "MotionDir",
            frames_rgb: frames,
            questions,
        });
    }

    // ── Task 3: SceneCutOrder (n = 16) between TWO DIFFERENT real desk photos ─
    for i in 0..16usize {
        let c1 = ColorId::ALL[i % 4];
        let s1 = ShapeId::ALL[(i / 4) % 4];
        let q1 = QuadId::ALL[i % 4];
        let c2 = ColorId::ALL[(i + 1 + (i / 4) % 3) % 4];
        let s2 = ShapeId::ALL[(i / 4 + 1) % 4];
        let q2 = QuadId::ALL[(i + 2) % 4];
        let p1 = &real_photos[i % np].1;
        let p2 = &real_photos[(i + 3) % np].1;

        let mut frames = Vec::with_capacity(6);
        for t in 0..6 {
            let is_first = t < 3;
            let mut rgb = apply_exposure(if is_first { p1 } else { p2 }, drift[t]);
            if is_first {
                let (x, y) = q1.center();
                draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, x, y, 28, c1.rgb(), s1 as usize);
            } else {
                let (x, y) = q2.center();
                draw_realistic_object(&mut rgb, FRAME_W, FRAME_H, x, y, 28, c2.rgb(), s2 as usize);
            }
            frames.push(rgb);
        }

        let questions = vec![
            VideoQuestion {
                tag: "Cut1Color",
                prompt: "This 6-frame clip has two shots separated by a scene cut in the middle. What color was the synthetic shape in the FIRST shot (before the scene cut)?\nA) red\nB) blue\nC) green\nD) yellow\nAnswer with one letter (A, B, C, or D):".into(),
                n_options: 4,
                correct_idx: c1 as usize,
            },
            VideoQuestion {
                tag: "Cut2Color",
                prompt: "This 6-frame clip has two shots separated by a scene cut in the middle. What color was the synthetic shape in the SECOND shot (after the scene cut)?\nA) red\nB) blue\nC) green\nD) yellow\nAnswer with one letter (A, B, C, or D):".into(),
                n_options: 4,
                correct_idx: c2 as usize,
            },
        ];
        clips.push(VideoClip {
            task: "SceneCutOrder",
            frames_rgb: frames,
            questions,
        });
    }
    clips
}

// ============================================================================
// Autonomous Streaming Visual Encoders (Zero Extra Weights)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum StreamArm {
    Full360,
    KeyframeOnly60,
    CutGatedKf16,
    UniformPool36,
    DeltaSparse4,
    DeltaSparse8,
    DeltaSparse4Nvfp4,
    DeltaSparse4FullKf,
    Delta4Gist2x2Fkf,
    Delta4CoordsFkf,
    Delta4HybridKf16Coords,
    Delta4HybridKf16Gist2x2,
    Delta4CoordsFkfFp4,
}

impl StreamArm {
    const ALL: [Self; 8] = [
        Self::Full360,
        Self::KeyframeOnly60,
        Self::CutGatedKf16,
        Self::UniformPool36,
        Self::DeltaSparse4,
        Self::DeltaSparse8,
        Self::DeltaSparse4Nvfp4,
        Self::DeltaSparse4FullKf,
    ];
    const SPATIAL_ABLATION: [Self; 6] = [
        Self::DeltaSparse4FullKf,
        Self::Delta4Gist2x2Fkf,
        Self::Delta4CoordsFkf,
        Self::Delta4CoordsFkfFp4,
        Self::Delta4HybridKf16Coords,
        Self::Delta4HybridKf16Gist2x2,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::Full360 => "Full_360",
            Self::KeyframeOnly60 => "KeyframeOnly_60",
            Self::CutGatedKf16 => "CutGatedKF_16",
            Self::UniformPool36 => "UniformPool_36",
            Self::DeltaSparse4 => "DeltaSparse_4",
            Self::DeltaSparse8 => "DeltaSparse_8",
            Self::DeltaSparse4Nvfp4 => "DeltaSparse_4_FP4",
            Self::DeltaSparse4FullKf => "DeltaSparse_4_FKF",
            Self::Delta4Gist2x2Fkf => "Del4_Gist2x2_FKF",
            Self::Delta4CoordsFkf => "Del4_Coords_FKF",
            Self::Delta4CoordsFkfFp4 => "Del4_CoordsFKF_FP4",
            Self::Delta4HybridKf16Coords => "Del4_HybKF16_Coord",
            Self::Delta4HybridKf16Gist2x2 => "Del4_HybKF16_Gist",
        }
    }
}

/// Pure ViT-only salient-deviation keyframe (`2x2` gist + `k_sal` patches with highest
/// cosine distance from the frame's own mean patch embedding, emitted in raster order).
/// Zero decoder passes, zero extra weights.
fn hybrid_vit_salient_kf(
    feats: &[f32],
    grid: (usize, usize),
    hidden: usize,
    k_sal: usize,
) -> Result<(usize, Vec<f32>)> {
    let n = grid.0 * grid.1;
    let gist = spatial_pool(feats, grid, hidden, (2, 2))?;
    let mut mean = vec![0.0f64; hidden];
    for p in 0..n {
        let row = &feats[p * hidden..(p + 1) * hidden];
        for d in 0..hidden {
            mean[d] += row[d] as f64;
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    let mut norm_m = 0.0f64;
    for d in 0..hidden {
        mean[d] *= inv;
        norm_m += mean[d] * mean[d];
    }
    norm_m = norm_m.sqrt().max(1e-12);
    let mut dev_scores = Vec::with_capacity(n);
    for p in 0..n {
        let row = &feats[p * hidden..(p + 1) * hidden];
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        for d in 0..hidden {
            let v = row[d] as f64;
            dot += v * mean[d];
            nr += v * v;
        }
        let cos = (dot / (nr.sqrt().max(1e-12) * norm_m)).clamp(-1.0, 1.0);
        dev_scores.push((1.0 - cos) as f32);
    }
    let (sal_rows, _) = select_top_k_raster(feats, &dev_scores, hidden, k_sal)?;
    let mut out = Vec::with_capacity((4 + k_sal) * hidden);
    out.extend_from_slice(&gist);
    out.extend_from_slice(&sal_rows);
    Ok((4 + k_sal, out))
}

struct EncodedStream {
    /// `(frame_idx, kind_label, n_tokens, rows_flat)`
    emitted: Vec<(usize, String, usize, Vec<f32>)>,
    keyframes: usize,
    deltas: usize,
    dropped: usize,
}

fn encode_clip_stream(
    arm: StreamArm,
    model: &Arc<MiniModel>,
    frame_feats: &[Vec<f32>],
    grid: (usize, usize),
    hidden: usize,
    tau_delta: f32,
    tau_cut: f32,
) -> Result<EncodedStream> {
    let n_full = grid.0 * grid.1;
    let mut emitted = Vec::new();
    let mut keyframes = 0usize;
    let mut deltas = 0usize;
    let mut dropped = 0usize;

    match arm {
        StreamArm::Full360 => {
            for (t, f) in frame_feats.iter().enumerate() {
                emitted.push((t, "frame".into(), n_full, f.clone()));
                keyframes += 1;
            }
        }
        StreamArm::KeyframeOnly60 => {
            emitted.push((0, "frame".into(), n_full, frame_feats[0].clone()));
            keyframes = 1;
            dropped = frame_feats.len().saturating_sub(1);
        }
        StreamArm::UniformPool36 => {
            for (t, f) in frame_feats.iter().enumerate() {
                let pooled = spatial_pool(f, grid, hidden, (2, 3))?;
                emitted.push((t, "frame".into(), 6, pooled));
                keyframes += 1;
            }
        }
        StreamArm::CutGatedKf16
        | StreamArm::DeltaSparse4
        | StreamArm::DeltaSparse8
        | StreamArm::DeltaSparse4Nvfp4
        | StreamArm::DeltaSparse4FullKf
        | StreamArm::Delta4Gist2x2Fkf
        | StreamArm::Delta4CoordsFkf
        | StreamArm::Delta4CoordsFkfFp4
        | StreamArm::Delta4HybridKf16Coords
        | StreamArm::Delta4HybridKf16Gist2x2 => {
            let k_delta = match arm {
                StreamArm::CutGatedKf16 => 0,
                StreamArm::DeltaSparse8 => 8,
                _ => 4,
            };
            let full_kf = matches!(
                arm,
                StreamArm::DeltaSparse4FullKf
                    | StreamArm::Delta4Gist2x2Fkf
                    | StreamArm::Delta4CoordsFkf
                    | StreamArm::Delta4CoordsFkfFp4
            );
            let hybrid_kf = matches!(
                arm,
                StreamArm::Delta4HybridKf16Coords | StreamArm::Delta4HybridKf16Gist2x2
            );
            let use_fp4 = matches!(
                arm,
                StreamArm::DeltaSparse4Nvfp4 | StreamArm::Delta4CoordsFkfFp4
            );
            let delta_gist_2x2 = matches!(
                arm,
                StreamArm::Delta4Gist2x2Fkf | StreamArm::Delta4HybridKf16Gist2x2
            );
            let delta_numeric_coords = matches!(
                arm,
                StreamArm::Delta4CoordsFkf
                    | StreamArm::Delta4CoordsFkfFp4
                    | StreamArm::Delta4HybridKf16Coords
            );

            let make_kf = |f: &[f32]| -> Result<(usize, Vec<f32>)> {
                let (k, raw) = if full_kf {
                    (n_full, f.to_vec())
                } else if hybrid_kf {
                    hybrid_vit_salient_kf(f, grid, hidden, 12)?
                } else {
                    (16, spatial_pool(f, grid, hidden, (4, 4))?)
                };
                if use_fp4 {
                    let cfg = ImpressionConfig {
                        max_tokens: k,
                        gist_grid: (1, 1),
                    };
                    let imp = model.extract_visual_impression_from_rows(&raw, (1, k), None, cfg)?;
                    let dec = model.decode_visual_impression(&imp)?;
                    Ok((k, dec))
                } else {
                    Ok((k, raw))
                }
            };

            let (k0, rows0) = make_kf(&frame_feats[0])?;
            emitted.push((0, "keyframe".into(), k0, rows0));
            keyframes += 1;
            let mut ref_idx = 0usize;

            for t in 1..frame_feats.len() {
                let (dists, _) = patch_cos_distances(&frame_feats[ref_idx], &frame_feats[t], hidden);
                let mean_d = dists.iter().sum::<f32>() / dists.len().max(1) as f32;
                let max_d = dists.iter().copied().fold(0.0f32, f32::max);

                if mean_d >= tau_cut {
                    let (k, rows) = make_kf(&frame_feats[t])?;
                    emitted.push((t, "keyframe".into(), k, rows));
                    keyframes += 1;
                    ref_idx = t;
                } else if k_delta > 0 && max_d >= tau_delta {
                    let (sel_raw, idxs) = select_top_k_raster(&frame_feats[t], &dists, hidden, k_delta)?;
                    let (k_out, raw) = if delta_gist_2x2 {
                        let gist = spatial_pool(&frame_feats[t], grid, hidden, (2, 2))?;
                        let mut v = Vec::with_capacity((4 + k_delta) * hidden);
                        v.extend_from_slice(&gist);
                        v.extend_from_slice(&sel_raw);
                        (4 + k_delta, v)
                    } else {
                        (k_delta, sel_raw)
                    };
                    let rows = if use_fp4 {
                        let cfg = ImpressionConfig {
                            max_tokens: k_out,
                            gist_grid: (1, 1),
                        };
                        let imp = model.extract_visual_impression_from_rows(&raw, (1, k_out), None, cfg)?;
                        model.decode_visual_impression(&imp)?
                    } else {
                        raw
                    };
                    let label = if delta_numeric_coords {
                        // Weighted normalized centroid (x in [0=left..1=right], y in [0=top..1=bottom])
                        // computed purely from the changed patch grid indices (no semantic corner words!).
                        let (gh, gw) = grid;
                        let mut wsum = 0.0f32;
                        let mut xsum = 0.0f32;
                        let mut ysum = 0.0f32;
                        for &p in &idxs {
                            let r = p / gw;
                            let c = p % gw;
                            let w = dists[p].max(1e-4);
                            wsum += w;
                            xsum += w * ((c as f32 + 0.5) / gw as f32);
                            ysum += w * ((r as f32 + 0.5) / gh as f32);
                        }
                        format!("delta x={:.2},y={:.2}", xsum / wsum, ysum / wsum)
                    } else {
                        "delta".into()
                    };
                    emitted.push((t, label, k_out, rows));
                    deltas += 1;
                    ref_idx = t;
                } else {
                    dropped += 1;
                }
            }
        }
    }

    Ok(EncodedStream {
        emitted,
        keyframes,
        deltas,
        dropped,
    })
}

fn score_forced_choice_options(
    session: &mut MiniSession,
    codec: &ChatCodec,
    stream: &EncodedStream,
    question: &VideoQuestion,
    option_ids: &[u32; 4],
    print_top3: bool,
) -> Result<(bool, f64, f64)> {
    let mut user_parts: Vec<Part> = Vec::new();
    let mut flat_rows: Vec<f32> = Vec::new();
    for (idx, (t, kind, n_tok, rows)) in stream.emitted.iter().enumerate() {
        user_parts.push(Part::Text(format!("t={t} ({kind}):")));
        let mut origin = [0u8; 32];
        origin[0] = idx as u8;
        origin[1] = *t as u8;
        user_parts.push(Part::Image(ImagePart::new(origin, (1, *n_tok))?));
        flat_rows.extend_from_slice(rows);
    }
    user_parts.push(Part::Text(format!("\n{}", question.prompt)));

    let history = History {
        system: "You are an accurate visual observer answering multiple-choice questions about short image sequences with a single letter.".into(),
        messages: vec![Message::UserParts(user_parts)],
        rendered_opening: None,
    };
    let rendered = codec.render(&history)?;
    let mut ids = rendered.token_ids;
    // With Effort::None, Mini emits empty thinking or goes directly to content_text;
    // open the assistant text frame cleanly for exact next-token forced-choice logits.
    ids.push(Marker::MessageModel.id());
    ids.push(Marker::ContentText.id());

    let t0 = Instant::now();
    session.reset();
    let logits = session.append_with_image_rows(&ids, &flat_rows, Rows::Last)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let last = logits.last();

    if print_top3 {
        let mut top: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(5);
        let tok_desc: Vec<String> = top
            .iter()
            .map(|(tid, v)| {
                let s = session
                    .model()
                    .tokenizer()
                    .decode(&[*tid as u32], false)
                    .unwrap_or_else(|_| format!("#{tid}"));
                format!("{s:?}:{v:.2}")
            })
            .collect();
        println!("  [SANITY_TOP5_LOGITS {}] {}", question.tag, tok_desc.join(", "));
    }

    let k = question.n_options;
    let mut opt_logits = Vec::with_capacity(k);
    for &oid in &option_ids[..k] {
        opt_logits.push(last[oid as usize] as f64);
    }
    let max_l = opt_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_z = max_l + opt_logits.iter().map(|&v| (v - max_l).exp()).sum::<f64>().ln();
    let best_i = opt_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let nll = -(opt_logits[question.correct_idx] - log_z);
    Ok((best_i == question.correct_idx, nll, ms))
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
    let body_col_str = arg(&args, "--body-collection").unwrap_or_else(|| {
        "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80".into()
    });
    let root_hex =
        arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());

    let t_start = Instant::now();
    println!("=== STREAMING VISUAL NOVELTY & SPARSE DELTA-PATCH STUDY ON FROZEN INKLING 2 MINI (16e4791c / 82065a08) ===");
    println!("  Strictly non-sampling (0 generated tokens, 0 extra weights, 0 live robot/camera)");
    std::io::stdout().flush().ok();

    // 1. Open pile ONCE read-only -> load historical KIND_GAZE desk photos AND open MiniModel from the SAME store.
    let store = read_model_pile_snapshot_read_only(&pile_path)?;
    let body_handle = parse_collection_handle(&body_col_str)?;
    let opened = open_model_collection(&store, body_handle)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
    let facts = snap.facts();

    let mut gaze_rows: Vec<(Id, Id)> = find!(
        (g: Id, aim: Id),
        pattern!(facts, [{
            ?g @ metadata::tag: &KIND_GAZE,
            body_gaze::aimed_in: ?aim,
        }])
    )
    .collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));

    let mut real_photos: Vec<(String, Vec<u8>)> = Vec::new();
    let mut seen_aims = HashSet::new();
    for (g_id, aim_id) in &gaze_rows {
        if !seen_aims.insert(*aim_id) {
            continue;
        }
        let Some((fh,)) = find!(
            (h: Inline<Handle<RawBytes>>),
            pattern!(facts, [{ *aim_id @ body_capture::frame: ?h }])
        )
        .next() else {
            continue;
        };
        let Ok(raw) = store.get::<Bytes, RawBytes>(fh) else {
            continue;
        };
        let Ok(img) = image::load_from_memory(raw.as_ref()) else {
            continue;
        };
        let rgb_full = img.to_rgb8();
        let rgb_400 = resize_rgb(
            rgb_full.as_raw(),
            rgb_full.width() as usize,
            rgb_full.height() as usize,
            FRAME_W,
            FRAME_H,
        );
        real_photos.push((format!("{:x}", g_id)[..8].to_string(), rgb_400));
        if real_photos.len() >= 10 {
            break;
        }
    }
    drop(snap);
    ensure!(
        real_photos.len() >= 6,
        "expected >= 6 historical KIND_GAZE desk photos, got {}",
        real_photos.len()
    );
    println!(
        "LOADED_REAL_DESK_PHOTOS n={} res={}x{} elapsed_s={:.2}",
        real_photos.len(),
        FRAME_W,
        FRAME_H,
        t_start.elapsed().as_secs_f64()
    );

    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open_from_store(store, model_col, root)?);
    let geom: Geometry = model.vision_geometry()?;
    let hidden = model.config().hidden_size;
    let codec = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        Tools::default(),
        Effort::None,
    )?;
    println!(
        "MINI_OPENED_SINGLE_SNAPSHOT ms={:.1} hidden={} img_tok_id={}",
        t_open.elapsed().as_secs_f64() * 1000.0,
        hidden,
        model.image_token_id()
    );

    let mut option_ids = [0u32; 4];
    for (i, ch) in ["A", "B", "C", "D"].iter().enumerate() {
        let ids = codec.encode_content(ch)?;
        ensure!(ids.len() == 1, "option {ch:?} encoded to {} tokens", ids.len());
        option_ids[i] = ids[0];
    }

    // ========================================================================
    // PART A: Real-Room Exposure-Invariant Change Gating (KIND_GAZE Photos)
    // ========================================================================
    println!("\n=== PART A: REAL-ROOM EXPOSURE-INVARIANT CHANGE GATING (n={} unmodified KIND_GAZE photos, {}x{}) ===", real_photos.len(), FRAME_W, FRAME_H);
    let mut base_feats: Vec<Vec<f32>> = Vec::with_capacity(real_photos.len());
    let mut grid = (0usize, 0usize);
    let mut vit_ms_samples = Vec::new();
    for (_id, rgb) in &real_photos {
        let (f, g, ms) = project_rgb(&model, &geom, rgb, FRAME_W, FRAME_H)?;
        grid = g;
        vit_ms_samples.push(ms);
        base_feats.push(f);
    }
    println!(
        "  ViT grid={}x{} ({} patches) | warm median projection={:.2} ms/frame",
        grid.0,
        grid.1,
        grid.0 * grid.1,
        median_f32(&vit_ms_samples.iter().map(|&x| x as f32).collect::<Vec<_>>())
    );

    let mut nuisance_scores: Vec<ChangeScores> = Vec::new();
    let mut local_scores: Vec<ChangeScores> = Vec::new();
    let mut cut_scores: Vec<ChangeScores> = Vec::new();

    for (i, (_id, rgb0)) in real_photos.iter().enumerate() {
        let f0 = &base_feats[i];
        // 1. Nuisance: 4 global exposure shifts (0.55x, 0.75x, 1.35x, 1.65x)
        for &gain in &[0.55f32, 0.75, 1.35, 1.65] {
            let rgb1 = apply_exposure(rgb0, gain);
            let (f1, _, _) = project_rgb(&model, &geom, &rgb1, FRAME_W, FRAME_H)?;
            nuisance_scores.push(compute_change_scores(rgb0, &rgb1, f0, &f1, grid, hidden));
        }
        // 2. Nuisance: local monitor-glow illumination gradient
        {
            let rgb1 = apply_monitor_glow(rgb0, FRAME_W, FRAME_H, i);
            let (f1, _, _) = project_rgb(&model, &geom, &rgb1, FRAME_W, FRAME_H)?;
            nuisance_scores.push(compute_change_scores(rgb0, &rgb1, f0, &f1, grid, hidden));
        }
        // 3. Nuisance: camera sensor noise
        {
            let rgb1 = apply_sensor_noise(rgb0, 100 + i as u64);
            let (f1, _, _) = project_rgb(&model, &geom, &rgb1, FRAME_W, FRAME_H)?;
            nuisance_scores.push(compute_change_scores(rgb0, &rgb1, f0, &f1, grid, hidden));
        }

        // 4. Localized Event: medium object appearance (r=28, ~56x56 px)
        {
            let mut rgb1 = rgb0.clone();
            let (cx, cy) = QuadId::ALL[i % 4].center();
            draw_realistic_object(
                &mut rgb1,
                FRAME_W,
                FRAME_H,
                cx,
                cy,
                28,
                ColorId::ALL[i % 4].rgb(),
                i % 4,
            );
            let (f1, _, _) = project_rgb(&model, &geom, &rgb1, FRAME_W, FRAME_H)?;
            local_scores.push(compute_change_scores(rgb0, &rgb1, f0, &f1, grid, hidden));
        }
        // 5. Localized Event: small object appearance (r=16, ~32x32 px)
        {
            let mut rgb1 = rgb0.clone();
            let (cx, cy) = QuadId::ALL[(i + 1) % 4].center();
            draw_realistic_object(
                &mut rgb1,
                FRAME_W,
                FRAME_H,
                cx,
                cy,
                16,
                ColorId::ALL[(i + 2) % 4].rgb(),
                (i + 1) % 4,
            );
            let (f1, _, _) = project_rgb(&model, &geom, &rgb1, FRAME_W, FRAME_H)?;
            local_scores.push(compute_change_scores(rgb0, &rgb1, f0, &f1, grid, hidden));
        }
        // 6. Localized Event: object motion (same object shifted 100px horizontally across desk!)
        {
            let mut rgb_a = rgb0.clone();
            let mut rgb_b = rgb0.clone();
            let y = if i.is_multiple_of(2) { 75 } else { 165 };
            draw_realistic_object(
                &mut rgb_a,
                FRAME_W,
                FRAME_H,
                125,
                y,
                24,
                ColorId::ALL[(i + 1) % 4].rgb(),
                (i + 2) % 4,
            );
            draw_realistic_object(
                &mut rgb_b,
                FRAME_W,
                FRAME_H,
                255,
                y,
                24,
                ColorId::ALL[(i + 1) % 4].rgb(),
                (i + 2) % 4,
            );
            let (fa, _, _) = project_rgb(&model, &geom, &rgb_a, FRAME_W, FRAME_H)?;
            let (fb, _, _) = project_rgb(&model, &geom, &rgb_b, FRAME_W, FRAME_H)?;
            local_scores.push(compute_change_scores(&rgb_a, &rgb_b, &fa, &fb, grid, hidden));
        }
    }
    // 7. Shot cuts: all distinct pairs of real desk photos
    for i in 0..real_photos.len() {
        for j in (i + 1)..real_photos.len() {
            cut_scores.push(compute_change_scores(
                &real_photos[i].1,
                &real_photos[j].1,
                &base_feats[i],
                &base_feats[j],
                grid,
                hidden,
            ));
        }
    }

    let any_event_scores: Vec<ChangeScores> =
        local_scores.iter().chain(cut_scores.iter()).copied().collect();

    let metrics: [(&str, fn(&ChangeScores) -> f32); 7] = [
        ("Pixel_MSE", |s| s.pixel_mse),
        ("Pixel_MaxPatch", |s| s.pixel_max_patch),
        ("ViT_MeanCos", |s| s.vit_mean_cos),
        ("ViT_MaxCos", |s| s.vit_max_cos),
        ("ViT_Top4Cos", |s| s.vit_top4_cos),
        ("ViT_P90Cos", |s| s.vit_p90_cos),
        ("ViT_MaxRelL2", |s| s.vit_max_rel_l2),
    ];

    println!(
        "  {:<15} | {:>16} | {:>16} | {:>16} | {:>24}",
        "Signal",
        "A1:Any vs Nuis",
        "A2:Loc vs Nuis",
        "A3:Cut vs Loc",
        "Med Nuis / Loc / Cut"
    );
    println!("  {}", "-".repeat(97));
    let mut tau_delta_calib = 0.30f32;
    let mut tau_cut_calib = 0.22f32;
    for (name, ext) in metrics {
        let nuis: Vec<f32> = nuisance_scores.iter().map(ext).collect();
        let loc: Vec<f32> = local_scores.iter().map(ext).collect();
        let cut: Vec<f32> = cut_scores.iter().map(ext).collect();
        let any: Vec<f32> = any_event_scores.iter().map(ext).collect();
        let a1 = auroc(&any, &nuis);
        let (r1, _t1) = recall_and_thr_at_5pct_fa(&any, &nuis);
        let a2 = auroc(&loc, &nuis);
        let (r2, _t2) = recall_and_thr_at_5pct_fa(&loc, &nuis);
        let a3 = auroc(&cut, &loc);
        let (r3, _t3) = recall_and_thr_at_5pct_fa(&cut, &loc);
        if name == "ViT_MaxCos" {
            let lo = percentile_f32(&nuis, 0.95).max(1e-4);
            let hi = percentile_f32(&loc, 0.05).max(lo);
            tau_delta_calib = (lo * hi).sqrt();
        }
        if name == "ViT_MeanCos" {
            let lo = percentile_f32(&loc, 0.95).max(1e-4);
            let hi = percentile_f32(&cut, 0.05).max(lo);
            tau_cut_calib = (lo * hi).sqrt();
        }
        println!(
            "  {:<15} | {:>6.4} ({:>5.1}%) | {:>6.4} ({:>5.1}%) | {:>6.4} ({:>5.1}%) | {:>6.4} / {:>6.4} / {:>6.4} [p95N={:.4} p05L={:.4} p95L={:.4} p05C={:.4}]",
            name,
            a1,
            r1 * 100.0,
            a2,
            r2 * 100.0,
            a3,
            r3 * 100.0,
            median_f32(&nuis),
            median_f32(&loc),
            median_f32(&cut),
            percentile_f32(&nuis, 0.95),
            percentile_f32(&loc, 0.05),
            percentile_f32(&loc, 0.95),
            percentile_f32(&cut, 0.05),
        );
    }
    println!(
        "  Calibrated autonomous real-room gate thresholds (geometric cliff midpoints, zero Part B peeking): tau_delta(MaxCos)={:.4}, tau_cut(MeanCos)={:.4}",
        tau_delta_calib, tau_cut_calib
    );
    std::io::stdout().flush().ok();

    // ========================================================================
    // PART B: Multi-Frame Temporal Understanding on Frozen Full MiniModel
    // ========================================================================
    let clips = build_part_b_clips(&real_photos);
    println!(
        "\n=== PART B: ZERO-SAMPLING MULTI-FRAME TEMPORAL QA ON REAL CLUTTERED DESK PHOTOS (n={} clips, 6 frames @ {}x{} w/ +-6% exposure drift) ===",
        clips.len(),
        FRAME_W,
        FRAME_H
    );

    // Pre-project all 48 * 6 = 288 frames ONCE through frozen Mini ViT
    let mut clip_feats: Vec<Vec<Vec<f32>>> = Vec::with_capacity(clips.len());
    let t_proj = Instant::now();
    for clip in &clips {
        let mut ff = Vec::with_capacity(clip.frames_rgb.len());
        for rgb in &clip.frames_rgb {
            let (f, _, _) = project_rgb(&model, &geom, rgb, FRAME_W, FRAME_H)?;
            ff.push(f);
        }
        clip_feats.push(ff);
    }
    println!(
        "  Projected {} clip frames in {:.2} s ({:.2} ms/frame)",
        clips.len() * 6,
        t_proj.elapsed().as_secs_f64(),
        t_proj.elapsed().as_secs_f64() * 1000.0 / (clips.len() * 6) as f64
    );

    let mut session = MiniSession::new(Arc::clone(&model));
    let mut printed_sanity = false;

    println!(
        "\n  {:<18} | {:>6} | {:>7} | {:>13} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>6}",
        "Stream Arm",
        "Tok/Cl",
        "Comp",
        "KF/Del/Drop",
        "EvColor",
        "EvShape",
        "EvQuad",
        "MotEndQ",
        "MotDir",
        "Cut1Clr",
        "Cut2Clr",
        "MeanAcc",
        "PrefMs"
    );
    println!("  {}", "-".repeat(138));

    let q_tags = [
        "EvColor",
        "EvShape",
        "EvQuad",
        "MotEndQuad",
        "MotDir",
        "Cut1Color",
        "Cut2Color",
    ];

    let spatial_only = args.iter().any(|a| a == "--spatial-ablation");
    let arms: &[StreamArm] = if spatial_only {
        &StreamArm::SPATIAL_ABLATION
    } else {
        &StreamArm::ALL
    };
    for &arm in arms {
        let mut total_toks = 0usize;
        let mut total_kf = 0usize;
        let mut total_del = 0usize;
        let mut total_drop = 0usize;
        let mut tag_hits: HashMap<&'static str, (usize, usize)> = HashMap::new();
        let mut total_nll = 0.0f64;
        let mut total_q = 0usize;
        let mut prefill_ms_list = Vec::new();

        let mut task_gate: HashMap<&'static str, (usize, usize, usize)> = HashMap::new();
        for (ci, clip) in clips.iter().enumerate() {
            let enc = encode_clip_stream(
                arm,
                &model,
                &clip_feats[ci],
                grid,
                hidden,
                tau_delta_calib,
                tau_cut_calib,
            )?;
            let clip_tok: usize = enc.emitted.iter().map(|e| e.2).sum();
            total_toks += clip_tok;
            total_kf += enc.keyframes;
            total_del += enc.deltas;
            total_drop += enc.dropped;
            let tg = task_gate.entry(clip.task).or_insert((0, 0, 0));
            tg.0 += enc.keyframes;
            tg.1 += enc.deltas;
            tg.2 += enc.dropped;

            for q in &clip.questions {
                let show_top3 = !printed_sanity && matches!(arm, StreamArm::Full360) && ci == 0;
                let (ok, nll, ms) =
                    score_forced_choice_options(&mut session, &codec, &enc, q, &option_ids, show_top3)?;
                if show_top3 {
                    printed_sanity = true;
                }
                let e = tag_hits.entry(q.tag).or_insert((0, 0));
                if ok {
                    e.0 += 1;
                }
                e.1 += 1;
                total_nll += nll;
                total_q += 1;
                prefill_ms_list.push(ms);
            }
        }

        let avg_tok = total_toks as f64 / clips.len() as f64;
        let comp = 360.0 / avg_tok.max(1.0);
        let pct = |tag: &'static str| -> f64 {
            let (h, n) = tag_hits.get(tag).copied().unwrap_or((0, 1));
            100.0 * h as f64 / n.max(1) as f64
        };
        let mean_acc = q_tags.iter().map(|&t| pct(t)).sum::<f64>() / q_tags.len() as f64;
        let med_ms = median_f32(&prefill_ms_list.iter().map(|&x| x as f32).collect::<Vec<_>>());
        println!(
            "  {:<18} | {:>6.1} | {:>6.1}x | {:>3}/{:>3}/{:>3}   | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}",
            arm.name(),
            avg_tok,
            comp,
            total_kf,
            total_del,
            total_drop,
            pct("EvColor"),
            pct("EvShape"),
            pct("EvQuad"),
            pct("MotEndQuad"),
            pct("MotDir"),
            pct("Cut1Color"),
            pct("Cut2Color"),
            mean_acc,
            med_ms,
        );
        println!(
            "    -> mean_choice_nll={:.4} (total_q={}) | gate by task: Ev={:?} Mot={:?} Cut={:?}",
            total_nll / total_q.max(1) as f64,
            total_q,
            task_gate.get("EventWhatWhere").copied().unwrap_or((0, 0, 0)),
            task_gate.get("MotionDir").copied().unwrap_or((0, 0, 0)),
            task_gate.get("SceneCutOrder").copied().unwrap_or((0, 0, 0)),
        );
        std::io::stdout().flush().ok();
    }

    println!(
        "\nVIDEO_DELTA_STREAM_PROBE_OK total_elapsed_s={:.1}",
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}
